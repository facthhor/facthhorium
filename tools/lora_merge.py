#!/usr/bin/env python3
"""Merge a llama.cpp LoRA adapter (GGUF) into a target GGUF without changing its layout.

    python3 tools/lora_merge.py BASE.gguf ADAPTER.gguf OUT.gguf --source SOURCE.gguf [--scale S] [--report]
        [--retype blk.1.attn_q.weight=q6_k,...]

Every tensor the adapter touches must be Q8_0, F32, F16 or BF16 in the base. Inkling 2 Mini's adapters
touch the attention projections, which both UD-Q4_K_M and UD-Q4_K_XL store as Q8_0, byte-identical to
ggml-org's Q8_0. The merged tensor is W + s * B @ A with s = scale * alpha / rank, the same delta
llama.cpp adds at run time for `--lora` (`--lora-scaled` for another scale), computed in F32 and
quantized to the base's type with llama.cpp's reference Q8_0 rounding. Every other byte of the base is
kept, so tensor types, shapes and offsets do not move and the Loom programs run the merged file unchanged.

W comes from SOURCE (tools/fetch_tensors.py: the BF16 originals of the attention projections) for every
quantized tensor. An adapter changes a weight by about 0.15%, less than one Q8_0 step, and Q8_0 values
already sit on the Q8_0 grid, so adding the change to them and rounding again keeps only about 4% of it;
from BF16 the rounding is unbiased and keeps all of it on average. The tool checks that SOURCE quantizes
to exactly the base's bytes, so a wrong or mismatched source fails instead of silently changing weights.
(The published Inkling-2-Mini-pi-adapted-Q8_0.gguf was merged through a BF16 intermediate, which rounds
away about 30% of the change; it is byte-identical to quantizing BF16(W + delta) with this tool's math.)

UD-IQ4_XS stores some of the adapted projections as Q6_K/Q5_K, which the XS programs convert to Q8_0 when
they load. With --retype NAME=q6_k,... (the server passes tools/xsquant.py's XS_PREP) those tensors are written
as Q8_0 instead: the adapted ones as Q8_0(SOURCE + delta), the others as Q8_0 of their own dequantized values,
which is what the load-time conversion makes of them. The XS programs then read every one of them as Q8_0, with
the K_M weight policy (program/prepare-xs-lora.loom). Retyped files are rewritten, not reflinked (tensor sizes
change), so they take the full size of the base on disk.

The output is a copy of the base (a reflink on filesystems that share extents, such as btrfs, so
only the rewritten tensors take new space) with the merged tensors written in place, then renamed
into position. A JSON sidecar (OUT.json) records the inputs. Needs numpy.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOL_VERSION = 2
Q8_0, F32, F16, BF16, Q5_K, Q6_K = 8, 0, 1, 30, 13, 14
TYPE_NAMES = {Q8_0: "Q8_0", F32: "F32", F16: "F16", BF16: "BF16", Q5_K: "Q5_K", Q6_K: "Q6_K"}
K_BLOCK = {Q5_K: 176, Q6_K: 210}
# GGUF metadata value types: scalar sizes; 8 = string, 9 = array.
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Gguf:
    """Header of a GGUF v2/v3 file: metadata and tensor infos (name -> type, dims, absolute offset)."""

    def __init__(self, path):
        self.path = Path(path)
        with open(path, "rb") as f:
            magic, version = struct.unpack("<4sI", f.read(8))
            if magic != b"GGUF" or version not in (2, 3):
                raise SystemExit(f"{path}: not a GGUF v2/v3 file")
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            self.version, self.n_kv = version, n_kv
            self.meta = {}
            for _ in range(n_kv):
                key = self._string(f)
                self.meta[key] = self._value(f, struct.unpack("<I", f.read(4))[0])
            kv_end = f.tell()
            f.seek(24)
            self.kv_raw = f.read(kv_end - 24)
            infos = []
            for _ in range(n_tensors):
                name = self._string(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", f.read(12))
                infos.append((name, dims, ggml_type, offset))
            alignment = int(self.meta.get("general.alignment", 32))
            start = f.tell()
            self.data_start = (start + alignment - 1) // alignment * alignment
        self.alignment = alignment
        self.infos = infos
        self.size = self.path.stat().st_size
        self.tensors = {name: (dims, t, self.data_start + off) for name, dims, t, off in infos}

    @staticmethod
    def _string(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def _value(self, f, kind):
        if kind == 8:
            return self._string(f)
        if kind == 9:
            item, n = struct.unpack("<IQ", f.read(12))
            return [self._value(f, item) for _ in range(n)]
        fmt = SCALAR[kind]
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

    def read(self, name):
        """The tensor as float32, shape (rows, ne0) with ne0 contiguous, plus its raw bytes."""
        dims, ggml_type, offset = self.tensors[name]
        ne0, rows = dims[0], int(np.prod(dims[1:]))
        if ggml_type == Q8_0:
            nbytes = rows * ne0 // 32 * 34
        elif ggml_type in (F16, BF16):
            nbytes = rows * ne0 * 2
        elif ggml_type == F32:
            nbytes = rows * ne0 * 4
        elif ggml_type in K_BLOCK:
            nbytes = rows * ne0 // 256 * K_BLOCK[ggml_type]
        else:
            raise SystemExit(f"{self.path.name}: {name} is {ggml_type}; only Q8_0, F32, F16 and BF16 are supported")
        raw = np.fromfile(self.path, dtype=np.uint8, count=nbytes, offset=offset)
        if ggml_type == Q8_0:
            values = dequantize_q8_0(raw, rows, ne0)
        elif ggml_type == Q6_K:
            values = dequantize_q6_k(raw).reshape(rows, ne0)
        elif ggml_type == Q5_K:
            values = dequantize_q5_k(raw).reshape(rows, ne0)
        elif ggml_type == F16:
            values = raw.view(np.float16).astype(np.float32).reshape(rows, ne0)
        elif ggml_type == BF16:
            values = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, ne0)
        else:
            values = raw.view(np.float32).reshape(rows, ne0).copy()
        return values, raw, ggml_type


def dequantize_q8_0(raw, rows, ne0):
    blocks = raw.reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, ne0)


def dequantize_q6_k(raw):
    """llama.cpp dequantize_row_q6_K (f32 math: d * scale * q)."""
    b = raw.reshape(-1, 210)
    ql, qh = b[:, :128].astype(np.int32), b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1)
    y = np.empty((b.shape[0], 256), np.float32)
    for n in range(2):
        l0, h0, s0, y0 = 64 * n, 32 * n, 8 * n, 128 * n
        for part, (lo_off, shift, h_shift) in enumerate(((0, 0, 0), (32, 0, 2), (0, 4, 4), (32, 4, 6))):
            q = (((ql[:, l0 + lo_off:l0 + lo_off + 32] >> shift) & 0xF)
                 | (((qh[:, h0:h0 + 32] >> h_shift) & 3) << 4)) - 32
            for half in range(2):
                scale = d * sc[:, s0 + 2 * part + half]
                y[:, y0 + 32 * part + 16 * half:y0 + 32 * part + 16 * half + 16] = (
                    scale[:, None] * q[:, 16 * half:16 * half + 16].astype(np.float32))
    return y.reshape(-1)


def dequantize_q5_k(raw):
    """llama.cpp dequantize_row_q5_K."""
    b = raw.reshape(-1, 176)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = b[:, 4:16].astype(np.int32)
    qh, qs = b[:, 16:48].astype(np.int32), b[:, 48:176].astype(np.int32)

    def scale_min(j):
        if j < 4:
            return q[:, j] & 63, q[:, j + 4] & 63
        return (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4), (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    y = np.empty((b.shape[0], 256), np.float32)
    for j in range(4):
        ql = qs[:, 32 * j:32 * j + 32]
        for half in range(2):
            sc, m = scale_min(2 * j + half)
            nib = (ql >> (4 * half)) & 0xF
            hi = ((qh >> (2 * j + half)) & 1) << 4
            y[:, 64 * j + 32 * half:64 * j + 32 * half + 32] = (
                (d * sc.astype(np.float32))[:, None] * (nib + hi).astype(np.float32) - (dmin * m.astype(np.float32))[:, None])
    return y.reshape(-1)


def quantize_q8_0(values):
    """llama.cpp quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d), d stored as FP16."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    v = x * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).reshape(-1, 1).view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def encode(values, ggml_type):
    if ggml_type == Q8_0:
        return quantize_q8_0(values)
    if ggml_type == F16:
        return values.astype(np.float16).view(np.uint8).reshape(-1)
    if ggml_type == BF16:
        bits = values.astype(np.float32).view(np.uint32)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        return rounded.astype(np.uint16).view(np.uint8).reshape(-1)
    return values.astype(np.float32).view(np.uint8).reshape(-1)


def adapter_pairs(base, adapter):
    """(base tensor, lora_a, lora_b) for every adapted tensor; fails on anything that does not match."""
    if adapter.meta.get("general.type") != "adapter" or adapter.meta.get("adapter.type") != "lora":
        raise SystemExit(f"{adapter.path.name} is not a LoRA adapter (general.type/adapter.type)")
    pairs = []
    for name in sorted(adapter.tensors):
        if not name.endswith(".lora_a"):
            continue
        target = name[: -len(".lora_a")]
        b_name = target + ".lora_b"
        if b_name not in adapter.tensors:
            raise SystemExit(f"{adapter.path.name}: {name} has no {b_name}")
        if target not in base.tensors:
            raise SystemExit(f"{adapter.path.name}: {target} is not a tensor of {base.path.name}")
        (a_dims, _, _), (b_dims, _, _), (w_dims, _, _) = adapter.tensors[name], adapter.tensors[b_name], base.tensors[target]
        # ggml shapes: A is [in, rank], B is [rank, out], W is [in, out].
        if a_dims[0] != w_dims[0] or b_dims[1] != w_dims[1] or a_dims[1] != b_dims[0]:
            raise SystemExit(f"{target}: adapter shapes {a_dims}/{b_dims} do not fit {w_dims}")
        pairs.append((target, name, b_name))
    stray = set(adapter.tensors) - {n for p in pairs for n in p[1:]}
    if stray:
        raise SystemExit(f"{adapter.path.name}: tensors this tool does not merge: {sorted(stray)[:4]}")
    if not pairs:
        raise SystemExit(f"{adapter.path.name} has no lora_a/lora_b tensors")
    return pairs


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reflink_copy(source, destination):
    try:
        subprocess.run(["cp", "--reflink=auto", str(source), str(destination)], check=True)
    except (OSError, subprocess.CalledProcessError):
        shutil.copyfile(source, destination)


def merge(base_path, adapter_path, out_path, source_path=None, scale=1.0, report=False, log=print, retype=None):
    base, adapter = Gguf(base_path), Gguf(adapter_path)
    source = Gguf(source_path) if source_path else None
    pairs = adapter_pairs(base, adapter)
    if retype:
        return merge_retyped(base, adapter, source, pairs, dict(retype), Path(out_path), scale, log)
    for target, _, _ in pairs:
        if base.tensors[target][1] == Q8_0 and (source is None or target not in source.tensors):
            raise SystemExit(f"{target} is Q8_0 in {base.path.name}: merging needs its BF16 original "
                             f"(--source; tools/fetch_tensors.py downloads it)")
    alpha = float(adapter.meta.get("adapter.lora.alpha", 0.0))
    out_path = Path(out_path)
    partial = out_path.with_name(out_path.name + ".partial")
    log(f"lora_merge: {len(pairs)} tensors of {base.path.name} + {adapter.path.name} (alpha {alpha:g}, scale {scale:g})")
    reflink_copy(base.path, partial)
    stats = []
    try:
        with open(partial, "r+b") as out:
            for target, a_name, b_name in pairs:
                w, raw, ggml_type = base.read(target)
                if ggml_type == Q8_0:
                    original, _, _ = source.read(target)
                    if original.shape != w.shape or not np.array_equal(encode(original, ggml_type), raw):
                        raise SystemExit(f"{target}: {source.path.name} does not quantize to the bytes of "
                                         f"{base.path.name}; it is not this base's original")
                    w = original
                a, _, _ = adapter.read(a_name)  # (rank, in)
                b, _, _ = adapter.read(b_name)  # (out, rank)
                rank = a.shape[0]
                s = scale * alpha / rank if alpha else scale
                delta = np.float32(s) * (b.astype(np.float32) @ a.astype(np.float32))
                merged = encode(w + delta, ggml_type)
                out.seek(base.tensors[target][2])
                out.write(merged.tobytes())
                if report:
                    kept = (merged_values(merged, ggml_type, w.shape) - merged_values(raw, ggml_type, w.shape)).astype(np.float64)
                    dd = delta.astype(np.float64)
                    stats.append((target, float((kept * dd).sum() / (dd * dd).sum()),
                                  float(np.linalg.norm(kept - dd) / np.linalg.norm(dd)),
                                  float(np.linalg.norm(dd) / np.linalg.norm(w.astype(np.float64)))))
        os.replace(partial, out_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    record = {"tool": "tools/lora_merge.py", "tool_version": TOOL_VERSION, "base": base.path.name,
              "source": source.path.name if source else None,
              "adapter": adapter.path.name, "adapter_sha256": sha256(adapter.path), "alpha": alpha,
              "scale": scale, "tensors": len(pairs),
              "types": sorted({TYPE_NAMES.get(base.tensors[t][1], str(base.tensors[t][1])) for t, _, _ in pairs})}
    Path(str(out_path) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    if report:
        kept = np.array([s[1] for s in stats]); err = np.array([s[2] for s in stats]); rel = np.array([s[3] for s in stats])
        log(f"delta kept (projection) min {kept.min():.4f} median {np.median(kept):.4f}; "
            f"rounding error / |delta| median {np.median(err):.4f} max {err.max():.4f}; "
            f"|delta| / |W| median {np.median(rel):.4f}")
        for name, k, e, r in sorted(stats, key=lambda s: s[1])[:4]:
            log(f"  lowest kept: {name} kept {k:.4f} err {e:.4f} |delta|/|W| {r:.4f}")
    return record


def merge_retyped(base, adapter, source, pairs, retype, out_path, scale, log):
    """As merge(), but the tensors named in retype (name -> 'q6_k'/'q5_k') are written as Q8_0; the file is rewritten."""
    adapted = {t: (a, b) for t, a, b in pairs}
    for name, fmt in retype.items():
        if name not in base.tensors:
            raise SystemExit(f"--retype {name}: no such tensor in {base.path.name}")
        want = {"q6_k": Q6_K, "q5_k": Q5_K}[fmt]
        if base.tensors[name][1] != want:
            raise SystemExit(f"--retype {name}={fmt}: it is {TYPE_NAMES.get(base.tensors[name][1])} in {base.path.name}")
    for target in adapted:
        t = base.tensors[target][1]
        if (t == Q8_0 or target in retype) and (source is None or target not in source.tensors):
            raise SystemExit(f"{target}: merging needs its BF16 original (--source; tools/fetch_tensors.py downloads it)")
        if t in K_BLOCK and target not in retype:
            raise SystemExit(f"{target} is {TYPE_NAMES[t]}: pass it in --retype")
    alpha = float(adapter.meta.get("adapter.lora.alpha", 0.0))
    log(f"lora_merge: {len(pairs)} tensors of {base.path.name} + {adapter.path.name} (alpha {alpha:g}, scale {scale:g}), "
        f"{len(retype)} retyped to Q8_0; rewriting the file")
    order = sorted(base.infos, key=lambda i: i[3])
    ends = [i[3] for i in order[1:]] + [base.size - base.data_start]
    span = {i[0]: (i[3], end - i[3]) for i, end in zip(order, ends)}   # relative offset, bytes incl. padding
    al = base.alignment

    def payload(name):
        dims, t, _ = base.tensors[name]
        if name not in adapted and name not in retype:
            return None
        w, raw, _ = base.read(name)
        if name in adapted:
            original, _, _ = source.read(name) if (t == Q8_0 or name in retype) else (w, None, None)
            if t == Q8_0 and not np.array_equal(encode(original, Q8_0), raw):
                raise SystemExit(f"{name}: {source.path.name} does not quantize to the bytes of {base.path.name}")
            if name in retype:
                err = np.linalg.norm(w - original) / np.linalg.norm(original)
                if original.shape != w.shape or not err < 0.08:
                    raise SystemExit(f"{name}: {source.path.name} is not this base's original (relative error {err:.3f})")
            a_name, b_name = adapted[name]
            a, _, _ = adapter.read(a_name)
            b, _, _ = adapter.read(b_name)
            s = scale * alpha / a.shape[0] if alpha else scale
            w = original + np.float32(s) * (b.astype(np.float32) @ a.astype(np.float32))
        return encode(w, Q8_0 if name in retype else t)

    partial = out_path.with_name(out_path.name + ".partial")
    try:
        sizes = {name: (int(np.prod(dims)) // 32 * 34 if name in retype else span[name][1])
                 for name, dims, t, _ in base.infos}
        offsets, rel = {}, 0
        for name, dims, t, off in order:                       # data in the base's on-disk order
            offsets[name] = rel
            rel += (sizes[name] + al - 1) // al * al
        with open(partial, "wb") as out, open(base.path, "rb") as src_f:
            out.write(struct.pack("<4sIQQ", b"GGUF", base.version, len(base.infos), base.n_kv))
            out.write(base.kv_raw)
            for name, dims, t, _ in base.infos:                # tensor infos in the base's order
                raw_name = name.encode("utf-8")
                out.write(struct.pack("<Q", len(raw_name)) + raw_name + struct.pack("<I", len(dims)))
                out.write(struct.pack(f"<{len(dims)}Q", *dims))
                out.write(struct.pack("<IQ", Q8_0 if name in retype else t, offsets[name]))
            out.write(b"\0" * ((-out.tell()) % al))
            data_start = out.tell()
            for name, dims, t, off in order:
                assert out.tell() - data_start == offsets[name]
                data = payload(name)
                if data is None:
                    src_f.seek(base.data_start + off)
                    left = span[name][1]
                    while left:
                        chunk = src_f.read(min(left, 64 << 20))
                        out.write(chunk)
                        left -= len(chunk)
                else:
                    out.write(data.tobytes())
                out.write(b"\0" * ((-(out.tell() - data_start)) % al))
        os.replace(partial, out_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    check = Gguf(out_path)
    for name in retype:
        assert check.tensors[name][1] == Q8_0
    record = {"tool": "tools/lora_merge.py", "tool_version": TOOL_VERSION, "base": base.path.name,
              "source": source.path.name if source else None, "adapter": adapter.path.name,
              "adapter_sha256": sha256(adapter.path), "alpha": alpha, "scale": scale, "tensors": len(pairs),
              "retyped_to_q8_0": sorted(retype),
              "types": sorted({TYPE_NAMES.get(base.tensors[t][1], str(base.tensors[t][1])) for t in adapted})}
    Path(str(out_path) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def merged_values(encoded, ggml_type, shape):
    if ggml_type == Q8_0:
        return dequantize_q8_0(encoded, *shape)
    if ggml_type == F16:
        return encoded.view(np.float16).astype(np.float32).reshape(shape)
    if ggml_type == BF16:
        return (encoded.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return encoded.view(np.float32).reshape(shape)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("base"); p.add_argument("adapter"); p.add_argument("out")
    p.add_argument("--source", help="GGUF with the unquantized originals of the adapted tensors (tools/fetch_tensors.py)")
    p.add_argument("--scale", type=float, default=1.0, help="adapter scale, as llama.cpp --lora-scaled (default 1)")
    p.add_argument("--report", action="store_true", help="print how much of the delta survives re-quantization")
    p.add_argument("--retype", default="", help="NAME=q6_k|q5_k,...: write these tensors as Q8_0 (UD-IQ4_XS, see above)")
    args = p.parse_args()
    if Path(args.out).resolve() in (Path(args.base).resolve(), Path(args.adapter).resolve()):
        raise SystemExit("OUT must be a new file")
    retype = dict(x.split("=", 1) for x in args.retype.split(",") if x)
    merge(args.base, args.adapter, args.out, args.source, args.scale, args.report, retype=retype)


if __name__ == "__main__":
    main()
