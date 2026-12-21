#!/usr/bin/env python3
"""Add a shortlist head to Muse Glimmer's DFlash2 drafter.

The drafter reads the whole 202,048-row LM head at each of its 16 positions to find 16 candidates. This script fits a rank-1024
approximation, logits ~= shortlist_head * (shortlist_proj * hidden), on hidden states of the drafter and stores both matrices as
uniform INT4 (Q4_K blocks). The engine picks about 300 candidates per position with it and scores those with the real head.

1. Record hidden states while the server answers varied prompts (about 400 KB per draft):
     G0LDEN_SHORTLIST_DUMP=fit.f32 GGML_CUDA_DISABLE_GRAPHS=1 llama-server ... -md DRAFTER_WITH_A_SHORTLIST
   The hook sits in the shortlisted product, so the first file comes from --bootstrap (no recorded states, poor on its own).
2. make-shortlist.py --target TARGET.gguf --drafter DRAFTER.gguf --out OUT.gguf --states fit.f32 [--check held-out.f32]

Needs numpy and llama.cpp's gguf-py (PYTHONPATH). About 10 GB of RAM and two minutes."""
import argparse
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType, quants

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--target", required=True); ap.add_argument("--drafter", required=True); ap.add_argument("--out")
ap.add_argument("--states", nargs="*", default=[]); ap.add_argument("--bootstrap", action="store_true")
ap.add_argument("--check"); ap.add_argument("--rank", type=int, default=1024); ap.add_argument("--ridge", type=float, default=0.01)
a = ap.parse_args()
if not a.states and not a.bootstrap:
    ap.error("--states or --bootstrap")
R, CAP = a.rank, 320

t = next(t for t in GGUFReader(a.target).tensors if t.name == "output.weight")
K, V = (int(x) for x in t.shape)
W = np.empty((V, K), np.float32)
for i in range(0, V, 8192):
    W[i:i + 8192] = quants.dequantize(t.data[i:i + 8192], t.tensor_type)
mean = W.mean(0)  # the same shift for every token: no effect on the ranking


def states(path):  # position 0 of a draft is the known token
    return np.fromfile(path, np.float32).reshape(-1, 16, K)[:, 1:].reshape(-1, K)


G = np.zeros((K, K), np.float32)
for i in range(0, V, 16384):
    c = W[i:i + 16384] - mean
    G += c.T @ c
C = np.zeros((K, K), np.float32)
n = 0
for p in a.states:
    x = states(p); C += x.T @ x; n += len(x); del x
C = C / n if n else np.eye(K, dtype=np.float32)
C += np.eye(K, dtype=np.float32) * (a.ridge * float(np.trace(C)) / K)
# best rank-R approximation of the logits under the states' second moments: SVD of (W - mean) C^(1/2)
e, Q = np.linalg.eigh(C); s = np.sqrt(e)
H, Hi = (Q * s) @ Q.T, (Q / s) @ Q.T
w, U = np.linalg.eigh(H @ G @ H); U = U[:, ::-1][:, :R].copy()
print(f"{n} states, logit energy kept {w[::-1][:R].sum() / w.sum():.4f}", flush=True)
del G, C, Q
# rotate inside each group of 256 columns: the groups share a scale, so their columns should have equal energy
rng = np.random.default_rng(1); rot = np.zeros((R, R), np.float32)
for i in range(0, R, 256):
    rot[i:i + 256, i:i + 256] = np.linalg.qr(rng.standard_normal((256, 256)))[0]
B = (H @ U @ rot).astype(np.float32); P = ((U @ rot).T @ Hi).astype(np.float32); del H, Hi, U
head = W @ B - mean @ B
head *= 8 / np.abs(head).max(); P *= 1 / np.abs(P).max()


def int4(x):
    """Q4_K blocks with eight equal scales and minimums; the clip range minimizes the squared error"""
    b = x.reshape(-1, 256); lo0, hi0 = np.minimum(b.min(1), 0), np.maximum(b.max(1), 0); best = None
    half = lambda v: v.astype(np.float16)
    for clip in np.linspace(0.6, 1.0, 17):
        lo, hi = lo0 * clip, hi0 * clip
        d, m = half((hi - lo) / 15 / 63), half(-lo / 63)
        S, L = np.maximum(d.astype(np.float32) * 63, 1e-12), m.astype(np.float32) * 63
        q = np.clip(np.rint((b + L[:, None]) / S[:, None]), 0, 15)
        err = ((q * S[:, None] - L[:, None] - b) ** 2).sum(1)
        new = [err, d, m, q.astype(np.uint8)]
        if best is None:
            best = new
        else:
            i = err < best[0]
            for k in range(4): best[k][i] = new[k][i]
    _, d, m, q = best
    out = np.full((len(b), 144), 0xFF, np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2); out[:, 2:4] = m.view(np.uint8).reshape(-1, 2)
    q = q.reshape(-1, 4, 64); out[:, 16:] = (q[:, :, :32] | (q[:, :, 32:] << 4)).reshape(-1, 128)
    return out.reshape(x.shape[0], -1)


qp = int4(P); qh = np.concatenate([int4(head[i:i + 16384]) for i in range(0, V, 16384)])
if a.check:
    Q4 = GGMLQuantizationType.Q4_K
    dp, dh = quants.dequantize(qp, Q4), quants.dequantize(qh, Q4)

    def int8(x):
        y = x.reshape(len(x), -1, 256); s = np.maximum(np.abs(y).max(2, keepdims=True), 1e-20) / 127
        return (np.rint(y / s) * s).reshape(x.shape).astype(np.float32)
    x = states(a.check); kept = []; first = []
    for i in range(0, len(x), 512):
        y = x[i:i + 512]; L = y @ W.T; S = int8(int8(y) @ dp.T) @ dh.T
        top = np.argpartition(-L, 16, 1)[:, :16]; v = np.take_along_axis(L, top, 1)
        p = np.exp(v - v.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        cut = -np.partition(-S, 256, 1)[:, 256:257]  # the engine keeps up to CAP; count 256
        hit = np.take_along_axis(S, top, 1) > cut
        kept.append((p * hit).sum(1)); first.append(hit[np.arange(len(y)), v.argmax(1)])
    kept, first = np.concatenate(kept), np.concatenate(first)
    print(f"check: {len(x)} states, 256 candidates hold {100 * kept.mean():.3f}% of the top-16 probability; top-1 kept {100 * first.mean():.3f}%")
    for i, c in enumerate(np.array_split(kept, 8)): print(f"  part {i}: {100 * c.mean():.2f}%", end="")
    print()

if a.out:
    rd = GGUFReader(a.drafter); wr = GGUFWriter(a.out, rd.fields["general.architecture"].contents(), endianess=rd.endianess)
    for k, f in rd.fields.items():
        if not k.startswith("GGUF.") and k != "general.architecture":
            kind = f.types[0]
            wr.add_key_value(k, f.contents(), kind, sub_type=f.types[-1] if kind == GGUFValueType.ARRAY else None)
    data = [(x.name, x.data, x.tensor_type) for x in rd.tensors if not x.name.startswith("shortlist_")]
    data += [("shortlist_proj.weight", qp, GGMLQuantizationType.Q4_K), ("shortlist_head.weight", qh, GGMLQuantizationType.Q4_K)]
    for name, d, q in data: wr.add_tensor_info(name, d.shape, d.dtype, d.nbytes, q)
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
    for _, d, _ in data: wr.write_tensor_data(d)
    wr.close(); print("written", a.out)
