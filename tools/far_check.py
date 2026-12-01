"""GPU check + timing of the far-key attention kernels on synthetic Q8 global-KV pages (no engine needed).

Builds fixtures (one layer slot of random Q8 K/V pages behind a shuffled page table, span metadata, queries), a
numpy reference of the far partials (m in ln units, l, unnormalised o, per split), and a Loom test module that
launches far_attn.py's kernel (v1) and far_attn2.py's (v2) on the same inputs and compares both to the
reference. With --bench it also times each kernel alone through loom-benchmark.

python3 tools/far_check.py OUTDIR [--bench] [--cases small,part,c32k,f8]
(--bench adds per-kernel check.benchmark records: loom-benchmark OUTDIR/far_check.loom --device=amdgpu
 --measure=dispatch_complete --compare=@b1_c32k,@b2_c32k --interleave=ABABA)
"""
import argparse
import json
import shutil
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import far_attn  # noqa: E402
import far_attn2  # noqa: E402

LOOM_TEST = shutil.which('loom-test') or 'loom-test'        # the Loom tools on PATH (hrx-loom)
SRC = HERE.parent / 'program/llm-km-q8.loom'                # for @g_gdn_span
PHYS = 2112                     # physical pages in the slot
BLOCKS = 2048                   # logical pages of the sequence
POOL = PHYS * 16
QSCALE = 0.12751743082459868
CASES = {   # name: (nq kernel, span length, start position)
    'small': (4, 4, 1700),      # fb 42: one page per split, 22 idle splits
    'part': (4, 3, 5000),       # 3-row span (row 3 not written)
    'c32k': (4, 4, 32000),      # fb 1936: 31 pages per split
    'f8': (8, 8, 20000),
}


def fixtures(out, rng):
    codes = rng.integers(-127, 128, size=(PHYS, 2, 16, 8, 128), dtype=np.int8)       # [page][K/V][pos][kh][dim]
    scales = rng.uniform(0.004, 0.03, size=(PHYS, 2, 16, 8, 4)).astype(np.float16)
    page = np.zeros((PHYS, 34816), np.uint8)
    for kv in range(2):
        base = kv * 17408
        page[:, base:base + 16384] = codes[:, kv].reshape(PHYS, -1).view(np.uint8)
        page[:, base + 16384:base + 17408] = scales[:, kv].reshape(PHYS, -1).view(np.uint8)
    arena = page.reshape(-1)
    assert arena.size == POOL * 2176
    perm = rng.permutation(PHYS)[:BLOCKS].astype(np.int32)
    orig = np.zeros(64 + 4 * BLOCKS, np.uint8)
    orig[:40] = np.array([0, 0, 0, 0, 64], np.int64).view(np.uint8)
    orig[64:] = perm.view(np.uint8)
    np.save(out / 'arena.npy', arena.view(np.int8))
    np.save(out / 'orig.npy', orig.view(np.int8))
    # dequantised as the kernels do: f16(code) * f16(scale) in f16, then f32
    deq = (codes.astype(np.float16) * np.repeat(scales, 32, axis=-1)).astype(np.float32)   # [phys][kv][pos][kh][128]
    return deq, perm


def reference(deq, perm, q, length, start):
    """Far partials per (token, head, split) as the kernels define them."""
    fb = (max(start, 1023) - 1023) // 16 if start >= 1024 else 0
    chunk = (fb + 63) // 64
    tokens = q.shape[0]
    pm = np.full((tokens, 24, 64), -3.40282347e+38, np.float32)
    pl = np.zeros((tokens, 24, 64), np.float32)
    po = np.zeros((tokens, 24, 64, 128), np.float32)
    for sp in range(64):
        p0 = min(sp * chunk, fb)
        p1 = min(p0 + chunk, fb)
        if p0 >= p1:
            continue
        ph = perm[p0:p1]
        k = deq[ph, 0].reshape(-1, 8, 128)        # [keys][kh][128]
        v = deq[ph, 1].reshape(-1, 8, 128)
        for t in range(min(length, tokens)):
            for hd in range(24):
                kh = hd // 3
                qs = (q[t, hd] * np.float32(QSCALE)).astype(np.float32)
                s = k[:, kh] @ qs
                m = s.max()
                e = np.exp2(s - m)
                pm[t, hd, sp] = m * np.float32(0.6931471805599453)
                pl[t, hd, sp] = e.sum()
                po[t, hd, sp] = e @ v[:, kh]
    for arr in (pm, pl, po):
        arr[length:] = 5.0                # rows past the span are not written (test fill value)
    return pm, pl, po


def module(out, cases, bench):
    src = SRC.read_text()
    st = re.search(r'^func\.def [^\n]*?@g_gdn_span\(', src, re.M).start()
    parts = [src[st:src.index('\n}\n', st) + 2]]
    for nq in sorted({CASES[c][0] for c in cases}):
        parts.append(far_attn.far_kernel(nq).replace(f'"g_ink_attn_far{nq}") @g_ink_attn_far{nq}(',
                                                     f'"v1_far{nq}") @v1_far{nq}('))
        parts.append(far_attn2.far_kernel2(nq, f'v2_far{nq}'))
    A = POOL * 2176
    O = 64 + 4 * BLOCKS
    for c in cases:
        nq, length, start = CASES[c]
        T = max(length, 4)
        ty = (f'[index](index, index, index, index, index, tensor<{4 + 16 * 9}xi32>, tensor<{O}xi8>, tensor<{T}x24x128xf32>, '
              f'tensor<{A}xi8>, tensor<{T}x24x64xf32>, tensor<{T}x24x64xf32>, tensor<{T}x24x64x128xf32>)')
        head = [f'  %tokens = check.literal value({T}) : index',
                '  %spans = check.literal value(16) : index',
                f'  %blocks = check.literal value({BLOCKS}) : index',
                f'  %pool = check.literal value({POOL}) : index',
                '  %layer = check.literal value(0) : index',
                f'  %meta = check.file.read.npy path("meta_{c}.npy") : tensor<{4 + 16 * 9}xi32>',
                f'  %orig = check.file.read.npy path("orig.npy") : tensor<{O}xi8>',
                f'  %q = check.file.read.npy path("q_{c}.npy") : tensor<{T}x24x128xf32>',
                f'  %arena = check.file.read.npy path("arena.npy") : tensor<{A}xi8>']
        outs = [f'  %pm{v} = check.generate.fill value(5.0) : tensor<{T}x24x64xf32>\n'
                f'  %pl{v} = check.generate.fill value(5.0) : tensor<{T}x24x64xf32>\n'
                f'  %po{v} = check.generate.fill value(5.0) : tensor<{T}x24x64x128xf32>' for v in (1, 2)]
        refs = [f'  %pm_r = check.file.read.npy path("pm_{c}.npy") : tensor<{T}x24x64xf32>',
                f'  %pl_r = check.file.read.npy path("pl_{c}.npy") : tensor<{T}x24x64xf32>',
                f'  %po_r = check.file.read.npy path("po_{c}.npy") : tensor<{T}x24x64x128xf32>']
        launch = (lambda v: f'  kernel.launch @v{v}_far{nq}[%spans](%tokens, %spans, %blocks, %pool, %layer, %meta, '
                            f'%orig, %q, %arena, %pm{v}, %pl{v}, %po{v}) : {ty}')
        exp = []
        for v in (1, 2):
            for nm, tol in (('pm', '1.0e-4'), ('pl', '1.0e-4'), ('po', '1.0e-4')):
                shape = f'{T}x24x64' + ('x128' if nm == 'po' else '')
                exp.append(f'  check.expect.approximate actual(%{nm}{v}) expected(%{nm}_r) atol({tol}) rtol(2.0e-4) '
                           f'nan(same) : tensor<{shape}xf32>, tensor<{shape}xf32>')
        body = head + outs + [launch(1), launch(2)] + refs + exp
        parts.append(f'check.case public @{c} {{\n' + '\n'.join(body) + '\n  check.return\n}')
        if bench:
            for v in (1, 2):
                parts.append(f'check.case public @t{v}_{c} {{\n' + '\n'.join(head + [outs[v - 1], launch(v)])
                             + '\n  check.return\n}')
                parts.append(f'check.benchmark<@t{v}_{c}> @b{v}_{c}')
    (out / 'far_check.loom').write_text('\n\n'.join(parts) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--no-run', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cases = a.cases.split(',')
    rng = np.random.default_rng(7)
    deq, perm = fixtures(a.out, rng)
    for c in cases:
        nq, length, start = CASES[c]
        T = max(length, 4)
        meta = np.zeros(4 + 16 * 9, np.int32)
        meta[0] = 1                                   # one live span of 16 grid slots
        meta[4:13] = [length, start, 0, 0, 0, 0, 0, 0, 0]
        q = rng.standard_normal((T, 24, 128)).astype(np.float32)
        # a few far keys aligned with queries so softmax is peaked somewhere (needle-like)
        np.save(a.out / f'meta_{c}.npy', meta)
        np.save(a.out / f'q_{c}.npy', q)
        pm, pl, po = reference(deq, perm, q, length, start)
        np.save(a.out / f'pm_{c}.npy', pm)
        np.save(a.out / f'pl_{c}.npy', pl)
        np.save(a.out / f'po_{c}.npy', po)
    module(a.out, cases, a.bench)
    if a.no_run:
        return
    r = subprocess.run([LOOM_TEST, str(a.out / 'far_check.loom'), '--device=amdgpu',
                        '--target=amdgpu:gfx1151'],
                       capture_output=True, text=True)
    (a.out / 'test.json').write_text(r.stdout)
    (a.out / 'test.err').write_text(r.stderr)
    try:
        rep = json.loads(r.stdout)
    except json.JSONDecodeError:
        print('loom-test failed:', r.returncode, r.stderr[-3000:])
        sys.exit(1)
    for s in rep.get('samples', []):
        fails = s.get('expectations', {}).get('failures') or s.get('failures')
        print(s.get('case'), 'PASS' if s.get('passed') else 'FAIL', json.dumps(fails)[:1500] if fails else '')
    print({k: v for k, v in rep.items() if not isinstance(v, (list, dict))})


if __name__ == '__main__':
    main()
