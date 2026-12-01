"""CPU check of tools/xsquant.py's weight decoding against llama.cpp's dequantization, on real UD-IQ4_XS blocks.

For sampled blocks of the four native expert formats (Q4_K, IQ4_XS gate-up; Q5_0, IQ4_NL down) it runs, under
loom-test, the code as it is in program/llm-xs-q8.loom:
  - decode helpers (g_q4_k_icodes, g_iq4_xs_icodes, g_q5_0_icodes, g_iq4_nl_icodes): f32(code) * scale - minimum
    must equal llama.cpp's dequantize_row_* value bit for bit, for every value of the group;
  - the prefill prefetch (xsquant.prefetch, wrapped in a function): its int8 codes, f16 scale and f16 -minimum
    must equal the reference codes and the reference f32 scale/minimum rounded to f16.
It also reports how far the prefill's f16 dequantization lands from the f32 value (informational).

python3 tests/xsquant_check.py [--gguf parameter/Inkling-2-Mini-UD-IQ4_XS.gguf] [--loom-test PATH] [--samples N]
"""
import argparse
import json
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import xsquant  # noqa: E402

KV = np.array(xsquant.IQ4NL, dtype=np.int8)
TENSORS = {  # format -> tensor holding it in UD-IQ4_XS, block bytes, values per block
    "q4_k": ("blk.22.ffn_gate_up_exps.weight", 144, 256),
    "iq4_xs": ("blk.23.ffn_gate_up_exps.weight", 136, 256),
    "q5_0": ("blk.20.ffn_down_exps.weight", 22, 32),
    "iq4_nl": ("blk.23.ffn_down_exps.weight", 18, 32),
}


# ---------------------------------------------------------------------------------------------
# GGUF access and llama.cpp reference dequantization (f32 throughout, as ggml-quants.c).

def gguf_offsets(path):
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def rstr():
            n, = rd("Q")
            return f.read(n).decode()

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                et, n = rd("IQ")
                for _ in range(n):
                    skip(et)
            else:
                f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t])
        _, _, nt, nkv = rd("4sIQQ")
        align = 32
        for _ in range(nkv):
            key = rstr()
            t, = rd("I")
            if key == "general.alignment":
                align, = rd("I")
            else:
                skip(t)
        info = {}
        for _ in range(nt):
            name = rstr()
            nd, = rd("I")
            rd("Q" * nd)
            _, off = rd("IQ")
            info[name] = off
        data = (f.tell() + align - 1) // align * align
    return {k: data + v for k, v in info.items()}


def f16(raw, at):
    return np.frombuffer(raw[at:at + 2], dtype=np.float16)[0].astype(np.float32)


def k_scale_min(scales, j):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)


def reference(fmt, block, group):
    """(codes, scale, minimum, values) of one 32-value group, values exactly as llama.cpp computes them."""
    if fmt == "q4_k":
        d, dmin = f16(block, 0), f16(block, 2)
        sc, m = k_scale_min(block[4:16], group)
        scale, minimum = np.float32(d * np.float32(sc)), np.float32(dmin * np.float32(m))
        qs = np.frombuffer(block[16 + group // 2 * 32:16 + group // 2 * 32 + 32], dtype=np.uint8)
        codes = (qs >> (4 * (group % 2))) & 15
        values = scale * codes.astype(np.float32) - minimum
    elif fmt == "iq4_xs":
        d = f16(block, 0)
        scales_h, = struct.unpack("<H", block[2:4])
        ls = ((block[4 + group // 2] >> 4 * (group % 2)) & 0xF) | (((scales_h >> 2 * group) & 3) << 4)
        scale, minimum = np.float32(d * np.float32(ls - 32)), np.float32(0)
        qs = np.frombuffer(block[8 + 16 * group:24 + 16 * group], dtype=np.uint8)
        codes = KV[np.concatenate([qs & 15, qs >> 4])]
        values = scale * codes.astype(np.float32)
    elif fmt == "q5_0":
        d = f16(block, 0)
        qh, = struct.unpack("<I", block[2:6])
        qs = np.frombuffer(block[6:22], dtype=np.uint8)
        nib = np.concatenate([qs & 15, qs >> 4]).astype(np.int32)
        hb = np.array([(qh >> j) & 1 for j in range(32)], dtype=np.int32)
        codes = ((nib | (hb << 4)) - 16).astype(np.int8)
        scale, minimum = d, np.float32(0)
        values = codes.astype(np.float32) * d
    else:  # iq4_nl
        d = f16(block, 0)
        qs = np.frombuffer(block[2:18], dtype=np.uint8)
        codes = KV[np.concatenate([qs & 15, qs >> 4])]
        scale, minimum = d, np.float32(0)
        values = d * codes.astype(np.float32)
    return codes.astype(np.int8), np.float32(scale), np.float32(minimum), values.astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Loom module.

def definitions(source):
    defs, lines, i = {}, source.split("\n"), 0
    while i < len(lines):
        m = re.match(r"(func\.def(?: \w+)* |global\.rodata\.def )@(\w+)", lines[i])
        if not m:
            i += 1
            continue
        if lines[i].startswith("func.def"):
            j = i
            while lines[j] != "}":
                j += 1
            defs[m.group(2)] = "\n".join(lines[i:j + 1])
            i = j + 1
        else:
            defs[m.group(2)] = lines[i]
            i += 1
    return defs


def closure(defs, roots):
    need, todo = set(), list(roots)
    while todo:
        name = todo.pop()
        if name not in need:
            need.add(name)
            todo += [r for r in re.findall(r"@(\w+)", defs[name]) if r in defs and r != name]
    return need


def prefetch_function(fmt):
    lines = xsquant.prefetch(fmt, "t", "col", "ro", "w")
    unit = 256 if fmt in ("q4_k", "iq4_xs") else 32
    negmin = "" if fmt == "q4_k" else "  %t_negmin = scalar.constant 0.0 : f16\n"
    return (f"func.def @pf_{fmt}(%w: buffer, %ro: offset, %col: index) -> (f16, vector<16xi8>, f16) {{\n"
            "  %c16 = index.constant 16 : index\n  %c32 = index.constant 32 : index\n"
            "  %c256 = index.constant 256 : index\n"
            f"  %block_bytes = index.constant {xsquant.row_bytes(fmt, unit)} : offset\n"
            + "".join(f"  {l}\n" for l in lines) + negmin
            + "  func.return %t_scale_half, %t_codes, %t_negmin : f16, vector<16xi8>, f16\n}")


def mismatches_i32(a, b, n, name):
    return (f"  %{name}_ne = vector.cmpi ne, %{a}, %{b} : vector<{n}xi32> -> vector<{n}xi1>\n"
            f"  %{name}_one = vector.splati 1 : vector<{n}xi32>\n  %{name}_zero = vector.splati 0 : vector<{n}xi32>\n"
            f"  %{name}_flags = vector.select %{name}_ne, %{name}_one, %{name}_zero : vector<{n}xi32>\n"
            f"  %{name}_z = scalar.constant 0 : i32\n"
            f"  %{name} = vector.reduce<addi> %{name}_flags, %{name}_z : vector<{n}xi32>, i32\n")


def build(program, samples, seed, gguf):
    offsets = gguf_offsets(gguf)
    rng = random.Random(seed)
    defs = definitions(program)
    helpers = [f"g_{fmt}_icodes" for fmt in TENSORS] + ["g_iq4_xs_scale", "g_iq4_lookup16", "g_q5_0_codes16", "g_k_metadata"]
    parts = [defs[n] for n in sorted(closure(defs, helpers), key=lambda n: program.index(defs[n]))]
    parts += [prefetch_function(fmt) for fmt in TENSORS]
    cases, info = [], []
    with open(gguf, "rb") as f:
        for fmt, (tensor, size, per) in TENSORS.items():
            n_blocks = {"q4_k": xsquant.gu_sizes("q4_k")[2], "iq4_xs": xsquant.gu_sizes("iq4_xs")[2],
                        "q5_0": xsquant.dn_sizes("q5_0")[1], "iq4_nl": xsquant.dn_sizes("iq4_nl")[1]}[fmt] // size
            picks = sorted(rng.sample(range(n_blocks), samples))
            blob, expect_dc, expect_pf, errors = bytearray(), bytearray(), bytearray(), []
            for k, b in enumerate(picks):
                f.seek(offsets[tensor] + b * size)
                block = f.read(size)
                blob += block
                for g in range(per // 32):
                    codes, scale, minimum, values = reference(fmt, block, g)
                    expect_dc += values.tobytes()
                    cases.append(("dc", fmt, k * size, g, len(expect_dc) - 128))
                    for half in (0, 16):
                        col = g * 32 + half
                        hc = codes[half:half + 16]
                        sc16 = np.float16(scale)
                        nm16 = np.float16(-minimum) if fmt == "q4_k" else np.float16(0)
                        expect_pf += sc16.tobytes() + nm16.tobytes() + hc.astype(np.int8).tobytes()
                        cases.append(("pf", fmt, k * size, col, len(expect_pf) - 20))
                        approx = (hc.astype(np.float16) * sc16 + nm16).astype(np.float32)
                        exact = values[half:half + 16]
                        err = np.abs(approx - exact) / np.maximum(np.abs(exact).max(), 1e-30)
                        errors.append(err.max())
            blob += bytes(256)   # padding: the bounds checker cannot see that reads stay inside the last block
            parts.append(f'global.rodata.def @blk_{fmt} = align(16) bytes("{bytes(blob).hex()}")')
            parts.append(f'global.rodata.def @dc_{fmt} = align(16) bytes("{bytes(expect_dc).hex()}")')
            parts.append(f'global.rodata.def @pf_{fmt}_want = align(16) bytes("{bytes(expect_pf).hex()}")')
            info.append(f"{fmt}: {samples} blocks of {tensor}; prefill f16 dequant max error "
                        f"{max(errors):.2e} of the group's largest value")
    for i, (kind, fmt, origin, arg, at) in enumerate(cases):
        if kind == "dc":
            three = fmt in ("q4_k", "iq4_xs")
            res = "%codes, %scale, %minimum" if three else "%codes, %scale"
            types = "(vector<32xi8>, f32, f32)" if three else "(vector<32xi8>, f32)"
            sub = "  %mins = vector.splat %minimum : vector<32xf32>\n  %v = vector.subf %v0, %mins : vector<32xf32>\n"
            body = (f"  %w = global.load @blk_{fmt} : buffer\n  %o = index.constant {origin} : offset\n"
                    f"  %g = index.constant {arg} : index\n"
                    f"  {res} = func.call @g_{fmt}_icodes(%w, %o, %g) : (buffer, offset, index) -> {types}\n"
                    "  %cf = vector.sitofp %codes : vector<32xi8> to vector<32xf32>\n"
                    "  %sv = vector.splat %scale : vector<32xf32>\n  %v0 = vector.mulf %cf, %sv : vector<32xf32>\n"
                    + (sub if fmt == "q4_k" else "") +
                    "  %bits = vector.bitcast %v : vector<32xf32> to vector<32xi32>\n"
                    f"  %e = global.load @dc_{fmt} : buffer\n  %eo = index.constant {at} : offset\n"
                    "  %ev = buffer.view %e[%eo] : buffer -> view<32xi32>\n"
                    "  %want = vector.load %ev[0] : view<32xi32> -> vector<32xi32>\n"
                    + mismatches_i32("bits", "want", 32, "bad") + "  func.return %bad : i32\n")
            if fmt != "q4_k":
                body = body.replace("%bits = vector.bitcast %v :", "%bits = vector.bitcast %v0 :")
        else:
            body = (f"  %w = global.load @blk_{fmt} : buffer\n  %ro = index.constant {origin} : offset\n"
                    f"  %col = index.constant {arg} : index\n"
                    f"  %s, %c, %m = func.call @pf_{fmt}(%w, %ro, %col) : (buffer, offset, index) -> (f16, vector<16xi8>, f16)\n"
                    f"  %e = global.load @pf_{fmt}_want : buffer\n  %eo = index.constant {at} : offset\n"
                    "  %ev = buffer.view %e[%eo] : buffer -> view<20xi8>\n"
                    "  %wantb = vector.load %ev[0] : view<20xi8> -> vector<20xi8>\n"
                    "  %sb = scalar.bitcast %s : f16 to i16\n  %mb = scalar.bitcast %m : f16 to i16\n"
                    "  %head = vector.from_elements %sb, %mb : vector<2xi16>\n"
                    "  %headw = vector.bitcast %head : vector<2xi16> to vector<1xi32>\n"
                    "  %cw = vector.bitcast %c : vector<16xi8> to vector<4xi32>\n"
                    "  %got = vector.concat<0> %headw, %cw : vector<1xi32>, vector<4xi32> -> vector<5xi32>\n"
                    "  %want = vector.bitcast %wantb : vector<20xi8> to vector<5xi32>\n"
                    + mismatches_i32("got", "want", 5, "bad") + "  func.return %bad : i32\n")
        parts.append(f"func.def @run_{i}() -> (i32) {{\n{body}}}\n"
                     f"check.case @{kind}_{fmt}_{i} {{\n  %actual = func.call @run_{i}() : () -> (i32)\n"
                     "  %expected = check.literal value(0) : i32\n"
                     "  check.expect.equal actual(%actual) expected(%expected) : i32\n  check.return\n}")
    return "\n\n".join(parts) + "\n", len(cases), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", default=str(ROOT / "parameter/Inkling-2-Mini-UD-IQ4_XS.gguf"))
    p.add_argument("--program", default=str(ROOT / "program/llm-xs-q8.loom"))
    p.add_argument("--loom-test", default=shutil.which("loom-test") or "loom-test")
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--keep")
    args = p.parse_args()
    module, total, info = build(Path(args.program).read_text(), args.samples, args.seed, args.gguf)
    out = Path(args.keep) if args.keep else Path(tempfile.mkdtemp()) / "xsquant_check.loom"
    out.write_text(module)
    run = subprocess.run([args.loom_test, str(out)], capture_output=True, text=True)
    print("\n".join(info))
    try:
        report = json.loads(run.stdout[run.stdout.index("{"):])
        failed = [x["case"] for x in report["samples"] if not x["passed"]]
        print(f"loom-test: {report['case_count'] - len(failed)}/{report['case_count']} cases passed"
              + (f"; failed: {', '.join(failed[:12])}" for _ in [0]).__next__() * bool(failed))
    except ValueError:
        print("\n".join((run.stdout + run.stderr).strip().split("\n")[-12:]))
    print(f"loom-test exit {run.returncode}; {total} cases; module {out}")
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
