"""Mask the drafter's unwritten tail-page values (Facthhorium v0.4).

The DSpark drafter's full-attention layer (g_dsp_attn_split_full_v2) keeps its K/V in FP16 pages and loads
the last, partly written context page whole. Keys past the written count get probability 0, but their
values still enter o = fma(v, p, o). The runtime re-backs released cache memory from a shared pool without
clearing it. If those bytes read as FP16 Inf or NaN (as stale Q8 KV bytes can), 0 x Inf = NaN reaches the
drafter's output. Bad drafts never change which tokens are accepted, but they change the verification batch
shapes, and with them near-tie greedy picks. This forces those values to 0. With finite stale bytes (an FP16
cache) the result is bit-identical to the unmasked kernel.

python3 tools/dmask.py IN_LLM OUT_LLM"""
import re
import sys

KERNEL = re.compile(r'^kernel\.def export\("g_dsp_attn_split_full_v2"\).*?^}\n', re.S | re.M)


def mask(text):
    """Return (masked program text, number of masked value loads)."""
    m = KERNEL.search(text)
    assert m, 'g_dsp_attn_split_full_v2 not found'
    body = m.group(0)
    assert '%vfm_tl_' not in body, 'already masked'
    assert '%zero8 = vector.splatf 0.0 : vector<8xf32>' in body
    for j in range(8):
        ext = f'%vf_tl_{j} = vector.extf %vh_tl_{j} : vector<8xf16> to vector<8xf32>\n'
        assert body.count(ext) == 1, j
        indent = re.search(r'^( *)' + re.escape(ext), body, re.M).group(1)
        # %vk_tl_j: page position 2j + hf holds a key written by this request (< rem_k).
        body = body.replace(ext, ext + f'{indent}%vfm_tl_{j} = scf.select %vk_tl_{j}, %vf_tl_{j}, %zero8 : vector<8xf32>\n')
        assert body.count(f'vector.fmaf %vf_tl_{j}, ') == 4, j
        body = body.replace(f'vector.fmaf %vf_tl_{j}, ', f'vector.fmaf %vfm_tl_{j}, ')
    return text[:m.start()] + body + text[m.end():], 8


if __name__ == '__main__':
    out, n = mask(open(sys.argv[1]).read())
    open(sys.argv[2], 'w').write(out)
    print('dmask:', n, 'masked drafter tail value loads')
