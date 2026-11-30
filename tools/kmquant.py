"""Run Facthhorium on Unsloth's UD-Q4_K_M instead of UD-Q4_K_XL (1.02 GB less weight memory).
Works on the v0.3 (FP16 KV) and v0.4 (Q8 KV) programs; the expert kernels are the same in both.

The two GGUFs differ in one tensor family only: blk.20-23.ffn_gate_up_exps (the last four coda layers,
program layers 44-47) is Q5_K in K_M and Q8_0 in XL. Everything else is byte-for-byte the same format.

This patch, applied to an XL program (program/llm-xl-q8.loom or program/llm-xl-f16.loom):
  1. adds g_moe_ggu_q5_k_fused_f16o_k2304_m128i / _s64i: upstream's bucketed prefill gate-up GEMMs with the
     Q8_0 weight loader replaced by v0.2's software-pipelined 16-value Q5_K loader (same carried
     header/qs/qh words, same f16 fma dequant as v0.2's g_moe_ggu_q5_k_fused_k2304);
  2. adds v0.2's decode kernel g_moe_gu_q5_k_fused_q8_k2304_r4 (tools/kmquant_q5k_r4.loom; same arguments as
     the Q8_0 r2 kernel it replaces) and points layers 44-47 (llm_advance and llm_verify) at the Q5_K kernels;
  3. declares the four tensors at their K_M size (721944576 -> 467140608 bytes).

If the program already carries g_moe_gu_q5_k_fused_q8_k2304_r4 (the v0.4 program keeps v0.2.1's K_M expert
kernels), the existing copy is used; it is identical to tools/kmquant_q5k_r4.loom.
The card must also point at the K_M GGUF (parameters.model.files[0].path and origin).

python3 tools/kmquant.py IN_LLM OUT_LLM"""
import os
import re
import sys

Q8_SIZE, Q5_SIZE = 721944576, 467140608
NAMES = ('g_moe_ggu_q8_0_fused_f16o_k2304_m128i', 'g_moe_ggu_q8_0_fused_f16o_k2304_s64i')


def kernel_span(lines, name):
    start = next(i for i, l in enumerate(lines) if l.startswith(f'kernel.def export("{name}")'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == '}')
    return start, end


def prefetch(p, col, row_origin, buf, ind):
    """Q5_K replacement for one Q8_0 prefetch (scale half + 16 codes) of the 16 values at column `col`."""
    return [ind + l for l in f'''%{p}_super = index.div %{col}, %c256 : index
%{p}_within = index.rem %{col}, %c256 : index
%{p}_group_value = index.div %{p}_within, %c32 : index
%{p}_group = index.assume %{p}_group_value [range(%{p}_group_value, 0, 7)] : index
%{p}_in_group = index.rem %{p}_within, %c32 : index
%{p}_half = index.div %{p}_in_group, %c16 : index
%{p}_block_add = index.scale %{p}_super, %block_bytes : index, offset -> offset
%{p}_block_origin = index.add %{row_origin}, %{p}_block_add : offset
%{p}_header_view = buffer.view %{buf}[%{p}_block_origin] : buffer -> view<4xi32>
%{p}_header = vector.load %{p}_header_view[0] : view<4xi32> -> vector<4xi32>
%{p}_page = index.div %{p}_group, %c2 : index
%{p}_word_page = index.mul %{p}_page, %c8 : index
%{p}_word_half = index.mul %{p}_half, %c4 : index
%{p}_word = index.add %{p}_word_page, %{p}_word_half : index
%{p}_qs_bytes = index.constant 48 : offset
%{p}_payload = index.add %{p}_block_origin, %{p}_qs_bytes : offset
%{p}_words = buffer.view %{buf}[%{p}_payload] : buffer -> view<32xi32>
%{p}_packed = vector.load %{p}_words[%{p}_word] : view<32xi32> -> vector<4xi32>
%{p}_qh_half = index.mul %{p}_half, %c16 : index
%{p}_qh_half_bytes = index.cast %{p}_qh_half : index to offset
%{p}_qh_origin = index.add %{p}_block_origin, %sixteen : offset
%{p}_qh_at = index.add %{p}_qh_origin, %{p}_qh_half_bytes : offset
%{p}_qh_view = buffer.view %{buf}[%{p}_qh_at] : buffer -> view<4xi32>
%{p}_qh = vector.load %{p}_qh_view[0] : view<4xi32> -> vector<4xi32>'''.split('\n')]


def dequant(d, col, ind):
    """Q5_K replacement for one in-loop Q8_0 dequant: 16 f16 values %d from the carried words %cr_d_*."""
    cr = f'cr_{d}'
    return [ind + l for l in f'''%{d}_within = index.rem %{col}, %c256 : index
%{d}_group_value = index.div %{d}_within, %c32 : index
%{d}_group = index.assume %{d}_group_value [range(%{d}_group_value, 0, 7)] : index
%{d}_scale, %{d}_minimum = func.call @g_k_metadata(%{cr}_header, %{d}_group) : (vector<4xi32>, index) -> (f32, f32)
%{d}_nibble = index.rem %{d}_group, %c2 : index
%{d}_shift_bits = index.mul %{d}_nibble, %c4 : index
%{d}_shift_i32 = index.cast %{d}_shift_bits : index to i32
%{d}_shift = vector.splat %{d}_shift_i32 : vector<4xi32>
%{d}_shifted = vector.shrui %{cr}_packed, %{d}_shift : vector<4xi32>
%{d}_lw = vector.andi %{d}_shifted, %nibble_mask : vector<4xi32>
%{d}_g32 = index.cast %{d}_group : index to i32
%{d}_gv = vector.splat %{d}_g32 : vector<4xi32>
%{d}_one = vector.splati 16843009 : vector<4xi32>
%{d}_four = vector.splati 4 : vector<4xi32>
// Word-wide: bit g of every qh byte (0x01010101 after the shift) moved to bit 4 of the code byte (as v0.2).
%{d}_hb_s = vector.shrui %{cr}_qh, %{d}_gv : vector<4xi32>
%{d}_hb = vector.andi %{d}_hb_s, %{d}_one : vector<4xi32>
%{d}_hi = vector.shli %{d}_hb, %{d}_four : vector<4xi32>
%{d}_bw = vector.ori %{d}_lw, %{d}_hi : vector<4xi32>
%{d}_bytes = vector.bitcast %{d}_bw : vector<4xi32> to vector<16xi8>
%{d}_codes = vector.uitofp %{d}_bytes : vector<16xi8> to vector<16xf16>
%{d}_scale_h = scalar.fptrunc %{d}_scale : f32 to f16
%{d}_neg_min = scalar.negf %{d}_minimum : f32
%{d}_neg_min_h = scalar.fptrunc %{d}_neg_min : f32 to f16
%{d}_scales = vector.splat %{d}_scale_h : vector<16xf16>
%{d}_minima = vector.splat %{d}_neg_min_h : vector<16xf16>
%{d} = vector.fmaf %{d}_codes, %{d}_scales, %{d}_minima : vector<16xf16>'''.split('\n')]


TRIPLE = 'vector<4xi32>, vector<4xi32>, vector<4xi32>'


def convert(body):
    """Q8_0 bucketed gate-up kernel text -> Q5_K kernel text."""
    out, i, segs = [], 0, set()
    sub = [('_q8_0_fused_f16o_', '_q5_k_fused_f16o_'),
           ('%block_bytes = index.constant 34 : offset', '%block_bytes = index.constant 176 : offset'),
           ('%blocks = index.div %k, %c32 : index', '%blocks = index.div %k, %c256 : index'),
           ('%expert_bytes = index.constant 5640192 : offset', '%expert_bytes = index.constant 3649536 : offset'),
           ('%up_bytes = index.constant 2820096 : offset', '%up_bytes = index.constant 1824768 : offset')]
    counts = {a: 0 for a, _ in sub}
    while i < len(body):
        line = body[i]
        m = re.match(r'(\s*)%(dq\d+_\d+)(p|n)?_block = index\.div %(\w+), %c32 : index$', line)
        if m:
            ind, d, sfx, col = m.groups()
            end_pat = f'%{d}{sfx}_codes = vector.load' if sfx else f'%{d} = vector.mulf'
            j = next(k for k in range(i, len(body)) if body[k].strip().startswith(end_pat))
            block = '\n'.join(body[i:j + 1])
            if sfx:
                ro = re.search(rf'%{d}{sfx}_block_origin = index\.add %(\w+), %{d}{sfx}_block_add', block).group(1)
                buf = re.search(rf'buffer\.view %(\w+)\[%{d}{sfx}_block_origin\]', block).group(1)
                out += prefetch(d + sfx, col, ro, buf, ind)
            else:
                out += dequant(d, col, ind)
                segs.add(d)
            i = j + 1
            continue
        for a, b in sub:
            if a in line:
                line = line.replace(a, b); counts[a] += 1
        if 'scf.for %step' in line and '_scale_half' in line:
            for d in re.findall(r'%cr_(dq\d+_\d+)_scale_half', line):
                line = line.replace(f'%cr_{d}_scale_half = %{d}p_scale_half : f16, %cr_{d}_codes = %{d}p_codes : vector<16xi8>',
                                    f'%cr_{d}_header = %{d}p_header : vector<4xi32>, %cr_{d}_packed = %{d}p_packed : vector<4xi32>, %cr_{d}_qh = %{d}p_qh : vector<4xi32>')
            n_seg = line.count('%cr_dq') // 3
            head, rest = line.split(' = scf.for', 1)
            line = head + ''.join(f', %unused_km_{k}' for k in range(n_seg)) + ' = scf.for' + rest
            line = line.replace('f16, vector<16xi8>', TRIPLE)
        if line.strip().startswith('scf.yield') and '_scale_half' in line:
            for d in re.findall(r'%(dq\d+_\d+)n_scale_half', line):
                line = line.replace(f'%{d}n_scale_half, %{d}n_codes', f'%{d}n_header, %{d}n_packed, %{d}n_qh')
            line = line.replace('f16, vector<16xi8>', TRIPLE)
        out.append(line)
        i += 1
    assert all(v >= 1 for v in counts.values()), counts
    text = '\n'.join(out)
    assert '_scale_half' not in text and 'vector<16xi8>, f16' not in text, 'unconverted Q8_0 carry left'
    return out, sorted(segs)


src = open(sys.argv[1]).read()
assert 'g_moe_ggu_q5_k_fused_f16o_k2304_m128i' not in src, 'already patched'
lines = src.split('\n')
new_kernels = []
for name in NAMES:
    s, e = kernel_span(lines, name)
    k, segs = convert(lines[s:e + 1])
    new_kernels += [f'// tools/kmquant.py: Q5_K (UD-Q4_K_M) version of {name}; segments {segs}.'] + k + ['']

# Dispatch: layers 44-47 (blk.20-23) gate-up in every command.
swap = {'@g_moe_ggu_q8_0_fused_f16o_k2304_m128i[': '@g_moe_ggu_q5_k_fused_f16o_k2304_m128i[',
        '@g_moe_ggu_q8_0_fused_f16o_k2304_s64i[': '@g_moe_ggu_q5_k_fused_f16o_k2304_s64i[',
        '@g_moe_gu_q8_0_fused_q8_k2304_r2[': '@g_moe_gu_q5_k_fused_q8_k2304_r4['}
n_param = n_launch = 0
for i, l in enumerate(lines):
    if re.search(r'%m_gu_4[4-7]\b', l):
        if 'command.parameter' in l:
            assert f'view<{Q8_SIZE}xi8>' in l, l
            lines[i] = l.replace(f'view<{Q8_SIZE}xi8>', f'view<{Q5_SIZE}xi8>'); n_param += 1
        elif 'kernel.launch' in l:
            hit = [a for a in swap if a in l]
            assert len(hit) == 1, l
            l = l.replace(hit[0], swap[hit[0]])
            lines[i] = l.replace(f'view<{Q8_SIZE}xi8>', f'view<{Q5_SIZE}xi8>'); n_launch += 1
assert Q8_SIZE not in [int(x) for x in re.findall(r'view<(\d+)xi8>', '\n'.join(l for l in lines if '%m_gu_4' in l))]
if 'kernel.def export("g_moe_gu_q5_k_fused_q8_k2304_r4")' not in src:
    new_kernels += open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kmquant_q5k_r4.loom')).read().rstrip('\n').split('\n') + ['']
text = '\n'.join(lines)
at = text.index('\ncommand.def ')
text = text[:at] + '\n' + '\n'.join(new_kernels) + text[at:]
open(sys.argv[2], 'w').write(text)
print(f'kmquant: 2 Q5_K prefill kernels added, {n_param} parameters resized, {n_launch} launches switched')
