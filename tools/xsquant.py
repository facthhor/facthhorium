"""Run Facthhorium on Unsloth's UD-IQ4_XS (Old_Support layout) instead of UD-Q4_K_M (0.88 GB smaller file).

UD-IQ4_XS keeps K_M's NVFP4 experts (blk.0-19), embeddings and every other Q8_0 tensor. It differs in:
  - the last four coda layers' experts (blk.20-23 = program layers 44-47):
        gate-up  Q5_K, Q5_K, Q4_K, IQ4_XS   (K_M: Q5_K x4)
        down     Q5_0, Q5_0, Q5_0, IQ4_NL   (K_M: Q8_0 x4)
    These run natively: decode and prefill kernels are derived from the K_M program's own expert kernels with
    the weight decode swapped (helpers g_q5_0_icodes, g_iq4_nl_icodes, g_iq4_xs_icodes; the prefill kernels
    decode codes and the f16 group scale with their software-pipelined prefetch).
  - 19 small Q6_K/Q5_K attention projections (q, k, gate, rel of blk.1, 2, 5, 7, 13, 18-23) and the Q6_K output
    head. The XS weight policy (weights-xs.loom) re-quantizes them to Q8_0 at load (llm_prep_q6_k_q8_0g /
    llm_prep_q5_k_q8_0g: d = amax / 127, q = round(v / d), as llama.cpp's quantize_row_q8_0), so the program
    keeps its Q8_0 attention and head kernels. This costs 134 MB of the 1.9 GB saving and adds Q8_0 rounding
    (about a quarter of Q6_K's own step) to those tensors. The DSpark proposal head is built from the Q6_K head
    at load (llm_prep_q6_kg_q4_0s, head_weights-xs.loom).

python3 tools/xsquant.py KM_LLM OUT_LLM      (program/llm-km-q8.loom or program/llm-km-f16.loom)
python3 tools/xsquant.py --policies ROOT     writes ROOT/weights-xs.loom, ROOT/head_weights-xs.loom and
                                             ROOT/program/prepare-xs.loom from the K_M ones
"""
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------
# Formats and per-layer plan (program layer -> GGUF block = layer - 24).

K = 2304            # model width = gate-up K
KD = 1152           # expert width = down K
EXPERTS = 128


def row_bytes(fmt, k):
    unit, size = {'q8_0': (32, 34), 'q5_0': (32, 22), 'iq4_nl': (32, 18), 'q4_k': (256, 144),
                  'q5_k': (256, 176), 'iq4_xs': (256, 136)}[fmt]
    return k // unit * size


def gu_sizes(fmt):
    row = row_bytes(fmt, K)
    return row * 2 * KD, row * KD, row * 2 * KD * EXPERTS   # expert bytes, up offset, tensor bytes


def dn_sizes(fmt):
    row = row_bytes(fmt, KD)
    return row * K, row * K * EXPERTS                       # expert bytes, tensor bytes


GATE_UP = {44: 'q5_k', 45: 'q5_k', 46: 'q4_k', 47: 'iq4_xs'}
DOWN = {44: 'q5_0', 45: 'q5_0', 46: 'q5_0', 47: 'iq4_nl'}
KM_GU, KM_DN = 'q5_k', 'q8_0'

# ---------------------------------------------------------------------------------------------------------------
# Weight decode helpers.

IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]   # ggml kvalues_iq4nl

HELPERS = '''
// tools/xsquant.py (UD-IQ4_XS). The IQ4_NL codebook (ggml kvalues_iq4nl) applied to 16 four-bit indices.
func.def inline @g_iq4_lookup16(%indices: vector<16xi8>) -> (vector<16xi8>) {
''' + ''.join(f'  %k{i} = scalar.constant {v} : i8\n' for i, v in enumerate(IQ4NL)) + '''\
  %codebook = vector.from_elements ''' + ', '.join(f'%k{i}' for i in range(16)) + ''' : vector<16xi8>
  %codes = vector.table.lookup %codebook[%indices] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  func.return %codes : vector<16xi8>
}

// 32 IQ4 codes from 16 packed bytes: low nibbles are values 0-15, high nibbles values 16-31.
func.def inline @g_iq4_codes32(%packed: vector<16xi8>) -> (vector<32xi8>) {
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %packed, %mask : vector<16xi8>
  %shifted = vector.shrui %packed, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %lo = func.call @g_iq4_lookup16(%lower) : (vector<16xi8>) -> (vector<16xi8>)
  %hi = func.call @g_iq4_lookup16(%upper) : (vector<16xi8>) -> (vector<16xi8>)
  %codes = vector.concat<0> %lo, %hi : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  func.return %codes : vector<32xi8>
}

// IQ4_NL (18-byte block): F16 d, 16 packed index bytes; value = d * kvalues_iq4nl[index].
func.def inline @g_iq4_nl_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32) {
  %two = index.constant 2 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %code_origin = index.add %origin, %two : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %packed = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %codes = func.call @g_iq4_codes32(%packed) : (vector<16xi8>) -> (vector<32xi8>)
  func.return %codes, %scale : vector<32xi8>, f32
}

// IQ4_XS (136-byte superblock): F16 d, 16-bit scales_h, 4 bytes scales_l, then 8 groups of 16 packed index bytes.
// Group g's multiplier: d * ((((scales_l >> 4g) & 15) | (((scales_h >> 2g) & 3) << 4)) - 32).
func.def inline @g_iq4_xs_scale(%header: vector<2xi32>, %group: index) -> (f32) {
  %halves = vector.bitcast %header : vector<2xi32> to vector<4xf16>
  %d_half = vector.extract %halves[0] : vector<4xf16> -> f16
  %d = scalar.extf %d_half : f16 to f32
  %first = vector.extract %header[0] : vector<2xi32> -> i32
  %second = vector.extract %header[1] : vector<2xi32> -> i32
  %bounded = index.assume %group [range(%group, 0, 7)] : index
  %g = index.cast %bounded : index to i32
  %c2 = scalar.constant 2 : i32
  %c3 = scalar.constant 3 : i32
  %c4 = scalar.constant 4 : i32
  %c15 = scalar.constant 15 : i32
  %c16 = scalar.constant 16 : i32
  %c32 = scalar.constant 32 : i32
  %low_shift = scalar.muli %g, %c4 : i32
  %low_shifted = scalar.shrui %second, %low_shift : i32
  %low = scalar.andi %low_shifted, %c15 : i32
  %high_pair = scalar.muli %g, %c2 : i32
  %high_shift = scalar.addi %high_pair, %c16 : i32
  %high_shifted = scalar.shrui %first, %high_shift : i32
  %high_bits = scalar.andi %high_shifted, %c3 : i32
  %high = scalar.shli %high_bits, %c4 : i32
  %code = scalar.ori %low, %high : i32
  %signed = scalar.subi %code, %c32 : i32
  %signed_float = scalar.sitofp %signed : i32 to f32
  %scale = scalar.mulf %d, %signed_float : f32
  func.return %scale : f32
}

// Group `group` of an IQ4_XS superblock as signed codes and multiplier (no minimum: the third result is 0).
func.def inline @g_iq4_xs_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %eight = index.constant 8 : offset
  %sixteen = index.constant 16 : offset
  %bounded = index.assume %group [range(%group, 0, 7)] : index
  %header_view = buffer.view %w[%origin] : buffer -> view<2xi32>
  %header = vector.load %header_view[0] : view<2xi32> -> vector<2xi32>
  %scale = func.call @g_iq4_xs_scale(%header, %bounded) : (vector<2xi32>, index) -> (f32)
  %payload = index.add %origin, %eight : offset
  %group_add = index.scale %bounded, %sixteen : index, offset -> offset
  %code_origin = index.add %payload, %group_add : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %packed = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %codes = func.call @g_iq4_codes32(%packed) : (vector<16xi8>) -> (vector<32xi8>)
  %zero = scalar.constant 0.0 : f32
  func.return %codes, %scale, %zero : vector<32xi8>, f32, f32
}

// 16 signed Q5_0 codes: one nibble per byte, bit i of %bits as bit 4 of byte i, minus 16. The high bits are
// spread word by word as ggml's vec_dot_q5_0 does (bit 0 -> 4, 1 -> 12, 2 -> 20, 3 -> 28).
func.def inline @g_q5_0_codes16(%nibbles: vector<16xi8>, %bits: i32) -> (vector<16xi8>) {
  %c0 = scalar.constant 0 : i32
  %c4 = scalar.constant 4 : i32
  %splat = vector.splat %bits : vector<4xi32>
  %shifts = vector.iota %c0 step %c4 : vector<4xi32>
  %word_bits = vector.shrui %splat, %shifts : vector<4xi32>
  %one = vector.splati 1 : vector<4xi32>
  %two = vector.splati 2 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
  %eight = vector.splati 8 : vector<4xi32>
  %s11 = vector.splati 11 : vector<4xi32>
  %s18 = vector.splati 18 : vector<4xi32>
  %s25 = vector.splati 25 : vector<4xi32>
  %b0 = vector.andi %word_bits, %one : vector<4xi32>
  %h0 = vector.shli %b0, %four : vector<4xi32>
  %b1 = vector.andi %word_bits, %two : vector<4xi32>
  %h1 = vector.shli %b1, %s11 : vector<4xi32>
  %b2 = vector.andi %word_bits, %four : vector<4xi32>
  %h2 = vector.shli %b2, %s18 : vector<4xi32>
  %b3 = vector.andi %word_bits, %eight : vector<4xi32>
  %h3 = vector.shli %b3, %s25 : vector<4xi32>
  %h01 = vector.ori %h0, %h1 : vector<4xi32>
  %h23 = vector.ori %h2, %h3 : vector<4xi32>
  %high = vector.ori %h01, %h23 : vector<4xi32>
  %words = vector.bitcast %nibbles : vector<16xi8> to vector<4xi32>
  %combined = vector.ori %words, %high : vector<4xi32>
  %bytes = vector.bitcast %combined : vector<4xi32> to vector<16xi8>
  %sixteen = vector.splati 16 : vector<16xi8>
  %codes = vector.subi %bytes, %sixteen : vector<16xi8>
  func.return %codes : vector<16xi8>
}

// Q5_0 (22-byte block): F16 d, 32 high bits (qh, little endian), 16 packed low-nibble bytes;
// value j = d * (((qs[j % 16] >> 4 (j / 16)) & 15 | ((qh >> j) & 1) << 4) - 16). Blocks are 2-byte aligned.
func.def inline @g_q5_0_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32) {
  %two = index.constant 2 : offset
  %six = index.constant 6 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %qh_origin = index.add %origin, %two : offset
  %qh_view = buffer.view %w[%qh_origin] : buffer -> view<4xi8>
  %qh_bytes = vector.load %qh_view[0] : view<4xi8> -> vector<4xi8>
  %qh_word = vector.bitcast %qh_bytes : vector<4xi8> to vector<1xi32>
  %qh = vector.extract %qh_word[0] : vector<1xi32> -> i32
  %code_origin = index.add %origin, %six : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %packed = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %packed, %mask : vector<16xi8>
  %shifted = vector.shrui %packed, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %c16 = scalar.constant 16 : i32
  %qh_upper = scalar.shrui %qh, %c16 : i32
  %lo = func.call @g_q5_0_codes16(%lower, %qh) : (vector<16xi8>, i32) -> (vector<16xi8>)
  %hi = func.call @g_q5_0_codes16(%upper, %qh_upper) : (vector<16xi8>, i32) -> (vector<16xi8>)
  %codes = vector.concat<0> %lo, %hi : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  func.return %codes, %scale : vector<32xi8>, f32
}
'''

# ---------------------------------------------------------------------------------------------------------------
# Load-time re-quantization (weights-xs.loom / head_weights-xs.loom roots).

PREP_KERNEL = '''
// Load-time weight preparation (tools/xsquant.py, weights-xs.loom): staged {SRC} tensor (input + llm.prep_input) ->
// Q8_0 blocks in output, one lane per 32-value group (8 per 256-value superblock): d = amax / 127 stored as F16,
// q = round(v * (1 / d)), as llama.cpp's quantize_row_q8_0_ref.
kernel.def export("g_prep_{src}_q8_0g") @g_prep_{src}_q8_0g(%blocks: index) {{
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %groups = index.mul %blocks, %c8 : index
  %rounded = index.add %groups, %c63 : index
  %workgroups = index.div %rounded, %c64 : index
  kernel.launch.config workgroups(%workgroups, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%blocks_arg: index, %in64: i64, %output: buffer, %input: buffer) {{
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 134217728)] : index
  %in_bound = scalar.assume %in64 [range(%in64, 0, 9223372036854775807)] : i64
  %in_origin = index.cast %in_bound : i64 to offset
  %c8 = index.constant 8 : index
  %c64 = index.constant 64 : index
  %groups = index.mul %blocks, %c8 : index
  %wg = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %base = index.mul %wg, %c64 : index
  %g = index.add %base, %lane : index
  %live = index.cmp ult, %g, %groups : index
  scf.if %live {{
    %super = index.div %g, %c8 : index
    %group = index.rem %g, %c8 : index
    %super_bytes = index.constant {SIZE} : offset
    %super_add = index.scale %super, %super_bytes : index, offset -> offset
    %origin = index.add %in_origin, %super_add : offset
    %v = func.call @g_{src}_values(%input, %origin, %group) : (buffer, offset, index) -> (vector<32xf32>)
    %zero_f = scalar.constant 0.0 : f32
    %one_f = scalar.constant 1.0 : f32
    %c127 = scalar.constant 127.0 : f32
    %magnitudes = vector.absf %v : vector<32xf32>
    %amax = vector.reduce<maxnumf> %magnitudes, %zero_f : vector<32xf32>, f32
    %d = scalar.divf %amax, %c127 : f32
    %nonzero = scalar.cmpf one, %d, %zero_f : f32
    %inverse = scalar.divf %one_f, %d : f32
    %id = scf.select %nonzero, %inverse, %zero_f : f32
    %ids = vector.splat %id : vector<32xf32>
    %scaled = vector.mulf %v, %ids : vector<32xf32>
    %rounded = vector.roundf %scaled : vector<32xf32>
    %q = vector.fptosi %rounded : vector<32xf32> to vector<32xi8>
    %dh = scalar.fptrunc %d : f32 to f16
    %block_bytes = index.constant 34 : offset
    %block_at = index.scale %g, %block_bytes : index, offset -> offset
    %d_view = buffer.view %output[%block_at] : buffer -> view<1xf16>
    view.store %dh, %d_view[0] : f16, view<1xf16>
    %two = index.constant 2 : offset
    %codes_at = index.add %block_at, %two : offset
    %q_view = buffer.view %output[%codes_at] : buffer -> view<32xi8>
    vector.store %q, %q_view[0] : vector<32xi8>, view<32xi8>
  }}
  kernel.return
}}
'''

PREP_COMMAND = '''
command.def public target(@device) @llm_prep_{src}_q8_0g() launch(%output: buffer, %input: buffer) {{
  %b64 = config.get @llm.prep_blocks : i64
  %blocks = index.cast %b64 : i64 to index
  %in64 = config.get @llm.prep_input : i64
  kernel.launch @g_prep_{src}_q8_0g[%blocks](%blocks, %in64, %output, %input) : [index](index, i64, buffer, buffer)
  command.return
}}
'''

PREP_SOURCES = {'q6_k': ('Q6_K', 210), 'q5_k': ('Q5_K', 176)}


def head_prep(llm):
    """g_prep_q6_kg_q4_0s + llm_prep_q6_kg_q4_0s: the DSpark proposal head from a Q6_K output.weight."""
    kernel = extract(llm, 'kernel', 'g_prep_q8_0g_q4_0s')
    old = kernel[kernel.index('    %sbo = index.scale'):kernel.index('    %zero_f = scalar.constant 0.0 : f32')]
    new = ('    %c8q6 = index.constant 8 : index\n'
           '    %q6_super = index.div %sg, %c8q6 : index\n'
           '    %q6_group = index.rem %sg, %c8q6 : index\n'
           '    %q6_bytes = index.constant 210 : offset\n'
           '    %sbo = index.scale %q6_super, %q6_bytes : index, offset -> offset\n'
           '    %origin = index.add %in_origin, %sbo : offset\n'
           '    %v = func.call @g_q6_k_values(%input, %origin, %q6_group) : (buffer, offset, index) -> (vector<32xf32>)\n')
    assert '%v = vector.mulf %sqf, %sdv' in old
    kernel = sub1(kernel, old, new).replace('g_prep_q8_0g_q4_0s', 'g_prep_q6_kg_q4_0s')
    kernel = sub1(kernel, '  %sb_bytes = index.constant 34 : offset\n', '')
    assert 'sb_bytes' not in kernel
    command = extract(llm, 'command', 'llm_prep_q8_0g_q4_0s').replace('q8_0g_q4_0s', 'q6_kg_q4_0s')
    note = ('// tools/xsquant.py: g_prep_q8_0g_q4_0s reading a staged Q6_K tensor (head_weights-xs.loom); the source\n'
            '// 32-value group sg is group sg % 8 of superblock sg / 8.\n')
    return note + kernel, command


# ---------------------------------------------------------------------------------------------------------------
# Native Q6_K output head (the head kernels with Q6_K weight decode).

HEAD = ('g_head_mv_q8', 'g_head_mv_t4_q8', 'g_head_mv_t8_q8', 'g_head_mv_t16_q8')
HEAD_Q8, HEAD_Q6 = 201024 * 72 * 34, 201024 * 9 * 210


def head_q6k(src, name):
    """A head matvec with Q6_K rows: 8 groups per 210-byte superblock, each group's int8 dot split into its two
    16-value halves (g_q6_k_icodes returns one scale per half): value = act * (s0 * dot_lo + s1 * dot_hi)."""
    k = extract(src, 'kernel', name).replace(name, name.replace('_q8', '_q6k_q8'))
    k = sub1(k, '%row_bytes = index.constant 2448 : offset', '%row_bytes = index.constant 1890 : offset')
    k = sub1(k, '%block_bytes = index.constant 34 : offset', '%block_bytes = index.constant 210 : offset')
    k = sub1(k, '%cgpb = index.constant 1 : index', '%cgpb = index.constant 8 : index')
    k, n = re.subn(r'%wq(\d+), %sc(\d+) = scf\.if (%\w+) -> \(vector<32xi8>, f32\) \{\n(\s*)%v, %a = func\.call @g_q8_0_icodes\((.*?)\) : \(buffer, offset, index\) -> \(vector<32xi8>, f32\)\n(\s*)scf\.yield %v, %a : vector<32xi8>, f32\n(\s*)\} else \{\n(\s*)scf\.yield %zero32i8, %zero_f : vector<32xi8>, f32',
                   lambda m: (f'%wq{m[1]}, %sc{m[2]}, %sh{m[2]} = scf.if {m[3]} -> (vector<32xi8>, f32, f32) {{\n'
                              f'{m[4]}%v, %a, %a_hi = func.call @g_q6_k_icodes({m[5]}) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)\n'
                              f'{m[6]}scf.yield %v, %a, %a_hi : vector<32xi8>, f32, f32\n{m[7]}}} else {{\n'
                              f'{m[8]}scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32'), k)
    assert n >= 1 and 'g_q8_0_icodes' not in k, n
    k, n_split = re.subn(r'(%ac(\d+)_4_(\d+) = vector\.dot4i<s8s8> %\w+, %\w+, )%ac\2_3_\3 :', r'\1%zero1i :', k)
    lines, out, n_scale = k.split('\n'), [], 0
    i = 0
    while i < len(lines):
        m = re.match(r'(\s*)%ie(\w+) = vector\.extract %ac(\d+)_7_(\d+)\[0\] : vector<1xi32> -> i32$', lines[i])
        if m:
            ind, x, a, b = m.groups()
            df = re.match(rf'\s*%df{x} = scalar\.sitofp %ie{x} : i32 to f32$', lines[i + 1])
            wd = re.match(rf'\s*%wd{x} = scalar\.mulf %sc(\d+), (%\w+) : f32$', lines[i + 2])
            assert df and wd, lines[i:i + 3]
            rr, da = wd.groups()
            out += [lines[i],
                    f'{ind}%dfhi{x} = scalar.sitofp %ie{x} : i32 to f32',
                    f'{ind}%ielo{x} = vector.extract %ac{a}_3_{b}[0] : vector<1xi32> -> i32',
                    f'{ind}%dflo{x} = scalar.sitofp %ielo{x} : i32 to f32',
                    f'{ind}%dlo{x} = scalar.mulf %sc{rr}, %dflo{x} : f32',
                    f'{ind}%df{x} = scalar.fmaf %sh{rr}, %dfhi{x}, %dlo{x} : f32',
                    f'{ind}%wd{x} = scalar.addf {da}, %zero_f : f32']
            n_scale += 1
            i += 3
            continue
        out.append(lines[i])
        i += 1
    assert n_split == n_scale and n_scale >= 1, (n_split, n_scale)
    return f'// tools/xsquant.py: {name} reading UD-IQ4_XS\'s Q6_K output.weight; {n_scale} dot chains split into halves.\n' + '\n'.join(out)


# ---------------------------------------------------------------------------------------------------------------
# Expert kernels.

def extract(text, kind, name):
    if kind == 'kernel':
        start = text.index(f'kernel.def export("{name}")')
    else:
        start = re.search(rf'^command\.def [^\n]*@{name}\(', text, re.M).start()
    return text[start:text.index('\n}\n', start) + 2]


def sub1(text, old, new, count=1):
    n = text.count(old)
    assert n == count, (old, n, count)
    return text.replace(old, new)


def decode_gu(llm, fmt):
    """Gate-up decode kernel (K_M Q5_K r4 structure, 8 groups per superblock) for a 256-value format."""
    k = extract(llm, 'kernel', 'g_moe_gu_q5_k_fused_q8_k2304_r4')
    expert, up, _ = gu_sizes(fmt)
    e5, u5, _ = gu_sizes('q5_k')
    k = k.replace('g_moe_gu_q5_k_fused_q8_k2304_r4', f'g_moe_gu_{fmt}_fused_q8_k2304_r4')
    k = sub1(k, f'%row_bytes = index.constant {row_bytes("q5_k", K)} : offset', f'%row_bytes = index.constant {row_bytes(fmt, K)} : offset')
    k = sub1(k, f'%expert_bytes = index.constant {e5} : offset', f'%expert_bytes = index.constant {expert} : offset')
    k = sub1(k, '%block_bytes = index.constant 176 : offset', f'%block_bytes = index.constant {row_bytes(fmt, 256)} : offset')
    k = sub1(k, f'%up_bytes = index.constant {u5} : offset', f'%up_bytes = index.constant {up} : offset')
    k = sub1(k, '@g_q5_k_icodes', f'@g_{fmt}_icodes', 2)
    return k


def decode_dn(llm, fmt):
    """Down decode kernel (Q8_0 r2 structure, one group per block) for a 32-value block format."""
    k = extract(llm, 'kernel', 'g_moe_dn_q8_0_q8_k1152_r2')
    expert, _ = dn_sizes(fmt)
    e8, _ = dn_sizes('q8_0')
    k = k.replace('g_moe_dn_q8_0_q8_k1152_r2', f'g_moe_dn_{fmt}_q8_k1152_r2')
    k = sub1(k, f'%row_bytes = index.constant {row_bytes("q8_0", KD)} : offset', f'%row_bytes = index.constant {row_bytes(fmt, KD)} : offset')
    k = sub1(k, f'%expert_bytes = index.constant {e8} : offset', f'%expert_bytes = index.constant {expert} : offset')
    k = sub1(k, '%block_bytes = index.constant 34 : offset', f'%block_bytes = index.constant {row_bytes(fmt, 32)} : offset')
    k = sub1(k, '@g_q8_0_icodes', f'@g_{fmt}_icodes')
    return k


def nibble_select(p, half, buf, origin, result='nibbles'):
    """16 packed bytes at `origin` -> the nibble of half `half` (0 or 16) of each byte, as %{p}_{result}."""
    return f'''%{p}_c4 = index.constant 4 : index
%{p}_nibble_index = index.div %{half}, %{p}_c4 : index
%{p}_nibble_i32 = index.cast %{p}_nibble_index : index to i32
%{p}_nibble_i8 = scalar.trunci %{p}_nibble_i32 : i32 to i8
%{p}_nibble_shift = vector.splat %{p}_nibble_i8 : vector<16xi8>
%{p}_nibble_mask = vector.splati 15 : vector<16xi8>
%{p}_packed_view = buffer.view %{buf}[%{origin}] : buffer -> view<16xi8>
%{p}_packed = vector.load %{p}_packed_view[0] : view<16xi8> -> vector<16xi8>
%{p}_shifted = vector.shrui %{p}_packed, %{p}_nibble_shift : vector<16xi8>
%{p}_{result} = vector.andi %{p}_shifted, %{p}_nibble_mask : vector<16xi8>'''


def super_head(p, col, ro):
    return f'''%{p}_block = index.div %{col}, %c256 : index
%{p}_within = index.rem %{col}, %c256 : index
%{p}_group_value = index.div %{p}_within, %c32 : index
%{p}_group = index.assume %{p}_group_value [range(%{p}_group_value, 0, 7)] : index
%{p}_half = index.rem %{p}_within, %c32 : index
%{p}_block_add = index.scale %{p}_block, %block_bytes : index, offset -> offset
%{p}_block_origin = index.add %{ro}, %{p}_block_add : offset'''


def prefetch(fmt, p, col, ro, buf):
    """Decode the 16 values at column `col` into %{p}_scale_half (f16), %{p}_codes (16 x i8) [, %{p}_negmin]."""
    if fmt in ('q5_0', 'iq4_nl'):
        text = f'''%{p}_block = index.div %{col}, %c32 : index
%{p}_half = index.rem %{col}, %c32 : index
%{p}_block_add = index.scale %{p}_block, %block_bytes : index, offset -> offset
%{p}_block_origin = index.add %{ro}, %{p}_block_add : offset
%{p}_scale_view = buffer.view %{buf}[%{p}_block_origin] : buffer -> view<1xf16>
%{p}_scale_half = view.load %{p}_scale_view[0] : view<1xf16> -> f16
'''
        if fmt == 'iq4_nl':
            text += f'''%{p}_qs_skip = index.constant 2 : offset
%{p}_qs_origin = index.add %{p}_block_origin, %{p}_qs_skip : offset
{nibble_select(p, p + '_half', buf, p + '_qs_origin')}
%{p}_codes = func.call @g_iq4_lookup16(%{p}_nibbles) : (vector<16xi8>) -> (vector<16xi8>)'''
        else:
            text += f'''%{p}_qh_skip = index.constant 2 : offset
%{p}_qh_origin = index.add %{p}_block_origin, %{p}_qh_skip : offset
%{p}_qh_view = buffer.view %{buf}[%{p}_qh_origin] : buffer -> view<4xi8>
%{p}_qh_bytes = vector.load %{p}_qh_view[0] : view<4xi8> -> vector<4xi8>
%{p}_qh_word = vector.bitcast %{p}_qh_bytes : vector<4xi8> to vector<1xi32>
%{p}_qh = vector.extract %{p}_qh_word[0] : vector<1xi32> -> i32
%{p}_half_i32 = index.cast %{p}_half : index to i32
%{p}_bits = scalar.shrui %{p}_qh, %{p}_half_i32 : i32
%{p}_qs_skip = index.constant 6 : offset
%{p}_qs_origin = index.add %{p}_block_origin, %{p}_qs_skip : offset
{nibble_select(p, p + '_half', buf, p + '_qs_origin')}
%{p}_codes = func.call @g_q5_0_codes16(%{p}_nibbles, %{p}_bits) : (vector<16xi8>, i32) -> (vector<16xi8>)'''
    elif fmt == 'iq4_xs':
        text = super_head(p, col, ro) + f'''
%{p}_header_view = buffer.view %{buf}[%{p}_block_origin] : buffer -> view<2xi32>
%{p}_header = vector.load %{p}_header_view[0] : view<2xi32> -> vector<2xi32>
%{p}_scale = func.call @g_iq4_xs_scale(%{p}_header, %{p}_group) : (vector<2xi32>, index) -> (f32)
%{p}_scale_half = scalar.fptrunc %{p}_scale : f32 to f16
%{p}_qs_skip = index.constant 8 : offset
%{p}_qs_group_bytes = index.constant 16 : offset
%{p}_qs_base = index.add %{p}_block_origin, %{p}_qs_skip : offset
%{p}_qs_add = index.scale %{p}_group, %{p}_qs_group_bytes : index, offset -> offset
%{p}_qs_origin = index.add %{p}_qs_base, %{p}_qs_add : offset
{nibble_select(p, p + '_half', buf, p + '_qs_origin')}
%{p}_codes = func.call @g_iq4_lookup16(%{p}_nibbles) : (vector<16xi8>) -> (vector<16xi8>)'''
    elif fmt == 'q4_k':
        text = super_head(p, col, ro) + f'''
%{p}_header_view = buffer.view %{buf}[%{p}_block_origin] : buffer -> view<4xi32>
%{p}_header = vector.load %{p}_header_view[0] : view<4xi32> -> vector<4xi32>
%{p}_scale, %{p}_minimum = func.call @g_k_metadata(%{p}_header, %{p}_group) : (vector<4xi32>, index) -> (f32, f32)
%{p}_scale_half = scalar.fptrunc %{p}_scale : f32 to f16
%{p}_neg_minimum = scalar.negf %{p}_minimum : f32
%{p}_negmin = scalar.fptrunc %{p}_neg_minimum : f32 to f16
%{p}_c2 = index.constant 2 : index
%{p}_page = index.div %{p}_group, %{p}_c2 : index
%{p}_odd = index.rem %{p}_group, %{p}_c2 : index
%{p}_odd16 = index.mul %{p}_odd, %c16 : index
%{p}_qs_skip = index.constant 16 : offset
%{p}_page_bytes = index.constant 32 : offset
%{p}_qs_base = index.add %{p}_block_origin, %{p}_qs_skip : offset
%{p}_page_add = index.scale %{p}_page, %{p}_page_bytes : index, offset -> offset
%{p}_half_bytes = index.cast %{p}_half : index to offset
%{p}_qs_page = index.add %{p}_qs_base, %{p}_page_add : offset
%{p}_qs_origin = index.add %{p}_qs_page, %{p}_half_bytes : offset
{nibble_select(p, p + '_odd16', buf, p + '_qs_origin', 'codes')}'''
    else:
        raise ValueError(fmt)
    return text.split('\n')


def dequant(fmt, d):
    text = f'''// tools/xsquant.py: codes and the f16 group scale were decoded with the prefetch.
%{d}_values = vector.sitofp %cr_{d}_codes : vector<16xi8> to vector<16xf16>
%{d}_scales = vector.splat %cr_{d}_scale_half : vector<16xf16>'''
    if fmt == 'q4_k':
        text += f'''
%{d}_minima = vector.splat %cr_{d}_negmin : vector<16xf16>
%{d} = vector.fmaf %{d}_values, %{d}_scales, %{d}_minima : vector<16xf16>'''
    else:
        text += f'''
%{d} = vector.mulf %{d}_values, %{d}_scales : vector<16xf16>'''
    return text.split('\n')


def dense_store(k):
    """Store the output tile through one [rows] x [n] view with absolute indices instead of a strided tile view.
    Same addresses (row_origin * n + out_origin + r * n + c); it avoids an encoding.layout value, and the
    compiler rejects a module with more than 50 of those (ENCODING/004 on unrelated kernels)."""
    k = sub1(k, '  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>\n', '')
    k = sub1(k, '  %tile_first = index.madd %row_origin, %n, %out_origin : index\n', '')
    k = sub1(k, '  %tile_offset = index.scale %tile_first, %two : index, offset -> offset\n', '')
    k, n = re.subn(r'  %y_view = buffer\.view %y\[%tile_offset\] : buffer -> view<\d+x\d+xf16, %y_layout>\n',
                   '  %y_view = buffer.view %y[%origin] : buffer -> view<[%rows]x[%n]xf16>\n'
                   '  // A 16-row fragment starts at most 16 rows before the end: the tile lies inside y, as the strided\n'
                   '  // tile view of the Q8_0 kernel assumed.\n'
                   '  %y_c15 = index.constant 15 : index\n'
                   '  %y_row_limit = index.sub %rows, %y_c15 : index\n', k)
    assert n == 1
    count = [0]

    def store(m):
        ind, v, r, c, shape = m.groups()
        i = count[0]; count[0] += 1
        return (f'{ind}%y_row_value{i} = index.add %row_origin, %{r} : index\n'
                f'{ind}%y_row{i} = index.assume %y_row_value{i} [lt(%y_row_value{i}, %y_row_limit)] : index\n'
                f'{ind}%y_col{i} = index.add %out_origin, %{c} : index\n'
                f'{ind}vector.fragment.store<result> %{v}, %y_view[%y_row{i}, %y_col{i}] shape {shape} : vector<8xf32>, view<[%rows]x[%n]xf16>')
    k = re.sub(r'^(\s*)vector\.fragment\.store<result> %(\w+), %y_view\[%(\w+), %(\w+)\] shape (\[[^\]]*\]) : vector<8xf32>, view<\d+x\d+xf16, %y_layout>',
               store, k, flags=re.M)
    assert count[0] >= 2 and '%y_layout' not in k, count
    return k


SEG = re.compile(r'(\s*)%(dq\d+_\d+)(p|n)?_block = index\.div %(\w+), %c32 : index$')
PAIR = 'f16, vector<16xi8>'


def prefill(llm, family, fmt):
    """Q8_0 bucketed prefill GEMM (gate-up or down) -> `fmt`: prefetch decodes, the loop multiplies."""
    out_kernels = []
    for bucket in ('m128i', 's64i'):
        if family == 'gu':
            name = f'g_moe_ggu_q8_0_fused_f16o_k2304_{bucket}'
            expert, up, _ = gu_sizes(fmt)
            e8, u8, _ = gu_sizes('q8_0')
        else:
            name = f'g_moe_gdn_q8_0_f16o_k1152_{bucket}'
            expert, _ = dn_sizes(fmt)
            e8, _ = dn_sizes('q8_0')
        body = extract(llm, 'kernel', name).rstrip('\n').split('\n')
        out, i, segs = [], 0, []
        while i < len(body):
            line = body[i]
            m = SEG.match(line)
            if m:
                ind, d, sfx, col = m.groups()
                end = f'%{d}{sfx}_codes = vector.load' if sfx else f'%{d} = vector.mulf'
                j = next(t for t in range(i, len(body)) if body[t].strip().startswith(end))
                block = '\n'.join(body[i:j + 1])
                if sfx:
                    ro = re.search(rf'%{d}{sfx}_block_origin = index\.add %(\w+), %{d}{sfx}_block_add', block).group(1)
                    buf = re.search(rf'buffer\.view %(\w+)\[%{d}{sfx}_block_origin\]', block).group(1)
                    out += [ind + t for t in prefetch(fmt, d + sfx, col, ro, buf)]
                else:
                    out += [ind + t for t in dequant(fmt, d)]
                    segs.append(d)
                i = j + 1
                continue
            if fmt == 'q4_k' and ' = scf.for %step' in line and '%cr_dq' in line:
                for d in re.findall(r'%cr_(dq\d+_\d+)_codes = ', line):
                    line = sub1(line, f'%cr_{d}_codes = %{d}p_codes : vector<16xi8>',
                                f'%cr_{d}_codes = %{d}p_codes : vector<16xi8>, %cr_{d}_negmin = %{d}p_negmin : f16')
                head, rest = line.split(' = scf.for', 1)
                n_seg = rest.count('_negmin = ')
                args, results = rest.rsplit(') -> (', 1)
                line = head + ''.join(f', %unused_xs_{t}' for t in range(n_seg)) + ' = scf.for' + args + ') -> (' + results.replace(PAIR, PAIR + ', f16')
            if fmt == 'q4_k' and line.strip().startswith('scf.yield') and 'n_codes' in line:
                for d in re.findall(r'%(dq\d+_\d+)n_codes', line):
                    line = sub1(line, f'%{d}n_codes,', f'%{d}n_codes, %{d}n_negmin,')
                values, types = line.split(' : ', 1)
                line = values + ' : ' + types.replace(PAIR, PAIR + ', f16')
            out.append(line)
            i += 1
        k = '\n'.join(out) + '\n'
        assert len(segs) == 2, segs
        k = k.replace(name, name.replace('_q8_0_', f'_{fmt}_'))
        k = sub1(k, '%block_bytes = index.constant 34 : offset', f'%block_bytes = index.constant {row_bytes(fmt, 256 if fmt in ("q4_k", "iq4_xs") else 32)} : offset')
        k = sub1(k, f'%expert_bytes = index.constant {e8} : offset', f'%expert_bytes = index.constant {expert} : offset')
        if family == 'gu':
            k = sub1(k, f'%up_bytes = index.constant {u8} : offset', f'%up_bytes = index.constant {up} : offset')
        if fmt in ('q4_k', 'iq4_xs'):
            k = sub1(k, '%blocks = index.div %k, %c32 : index', '%blocks = index.div %k, %c256 : index')
        assert '_scale_half = view.load' not in k or fmt in ('q5_0', 'iq4_nl')
        k = dense_store(k)
        if fmt == 'q4_k':
            assert k.count('_negmin = %dq') == 2 and k.count('n_negmin,') == 2, 'negmin carry'
        out_kernels.append(f'// tools/xsquant.py: {fmt.upper()} (UD-IQ4_XS) version of {name}; segments {segs}.\n' + k)
    return out_kernels


# ---------------------------------------------------------------------------------------------------------------
# Program patch.

def patch_program(src):
    assert 'g_moe_gu_q5_k_fused_q8_k2304_r4' in src and 'g_moe_ggu_q5_k_fused_f16o_k2304_m128i' in src, 'needs a K_M program'
    assert '@g_iq4_xs_icodes' not in src, 'already patched'
    new = [decode_gu(src, 'q4_k'), decode_gu(src, 'iq4_xs'), decode_dn(src, 'q5_0'), decode_dn(src, 'iq4_nl')]
    for family, fmt in (('gu', 'q4_k'), ('gu', 'iq4_xs'), ('dn', 'q5_0'), ('dn', 'iq4_nl')):
        new += prefill(src, family, fmt)
    for s, (name, size) in PREP_SOURCES.items():
        new.append(PREP_KERNEL.format(src=s, SRC=name, SIZE=size))
    new += [head_q6k(src, name) for name in HEAD]
    head_kernel, head_command = head_prep(src)
    new.append(head_kernel)
    commands = [PREP_COMMAND.format(src=s) for s in PREP_SOURCES] + [head_command]

    lines = src.split('\n')
    _, _, gu_km = gu_sizes(KM_GU)
    _, dn_km = dn_sizes(KM_DN)
    n_param = n_launch = 0
    for i, l in enumerate(lines):
        m = re.search(r'%m_(gu|dn)_(4[4-7])\b', l)
        if not m:
            continue
        family, layer = m.group(1), int(m.group(2))
        fmt = (GATE_UP if family == 'gu' else DOWN)[layer]
        old_fmt, old_size = (KM_GU, gu_km) if family == 'gu' else (KM_DN, dn_km)
        if fmt == old_fmt:
            continue
        size = gu_sizes(fmt)[2] if family == 'gu' else dn_sizes(fmt)[1]
        assert f'view<{old_size}xi8>' in l, l
        l = l.replace(f'view<{old_size}xi8>', f'view<{size}xi8>')
        if 'command.parameter' in l:
            n_param += 1
        elif 'kernel.launch' in l:
            names = re.findall(r'kernel\.launch @(\w+)\[', l)
            assert len(names) == 1 and f'_{old_fmt}_' in names[0], l
            assert names[0] in ('g_moe_ggu_q5_k_fused_f16o_k2304_m128i', 'g_moe_ggu_q5_k_fused_f16o_k2304_s64i',
                                'g_moe_gu_q5_k_fused_q8_k2304_r4', 'g_moe_gdn_q8_0_f16o_k1152_m128i',
                                'g_moe_gdn_q8_0_f16o_k1152_s64i', 'g_moe_dn_q8_0_q8_k1152_r2'), names
            l = l.replace(f'@{names[0]}[', '@' + names[0].replace(f'_{old_fmt}_', f'_{fmt}_') + '[')
            n_launch += 1
        else:
            raise AssertionError(l)
        lines[i] = l
    n_head = 0
    for i, l in enumerate(lines):
        if re.search(r'%head\b', l) and (('"output.weight"' in l and 'command.parameter %weights,' in l) or 'kernel.launch @g_head_mv' in l):
            assert f'view<{HEAD_Q8}xi8>' in l, l
            l = l.replace(f'view<{HEAD_Q8}xi8>', f'view<{HEAD_Q6}xi8>')
            for name in HEAD:
                l = l.replace(f'@{name}[', f'@{name.replace("_q8", "_q6k_q8")}[')
            assert 'command.parameter' in l or '_q6k_q8[' in l, l
            lines[i] = l
            n_head += 1
    assert n_head == 10, n_head   # 2 parameters + 8 launches (advance and verify)
    text = '\n'.join(lines)
    # helpers after the K-quant integer-code helpers
    at = text.index('func.def inline @g_q6_k_icodes')
    at = text.index('\n}\n', at) + 3
    text = text[:at] + HELPERS + text[at:]
    at = text.index('\ncommand.def ')
    text = text[:at] + '\n' + '\n'.join(new) + text[at:]
    text = text.rstrip('\n') + '\n' + ''.join(commands)
    return text, n_param, n_launch


# ---------------------------------------------------------------------------------------------------------------
# Weight policies.

XS_PREP = {   # tensors re-quantized to Q8_0 at load: name -> source format (the Q6_K head runs natively)
    **{f'blk.{b}.attn_q.weight': 'q6_k' for b in (1, 18, 19, 20, 21, 23)},
    'blk.22.attn_q.weight': 'q5_k',
    **{f'blk.{b}.attn_k.weight': 'q6_k' for b in (20, 21, 22, 23)},
    **{f'blk.{b}.attn_gate.weight': 'q6_k' for b in (20, 22, 23)},
    **{f'blk.{b}.attn_rel.weight': 'q6_k' for b in (2, 5, 7, 13, 23)},
}
SHAPES = {'attn_q': 2304 * 3072, 'attn_gate': 2304 * 3072,
          'attn_k': 2304 * 1024, 'attn_rel': 2304 * 384}
HEAD_ROWS = 200058   # rows of output.weight the K_M head policy stages (489741984 bytes of Q8_0)


def elements(name):
    return SHAPES[name.split('.')[2]]


def weights_policy(text):
    """weights.loom (kind 0: f32e -> bf16c) + kinds 1 (q6_k -> q8_0g) and 2 (q5_k -> q8_0g)."""
    n = len(re.findall(r'^global\.rodata\.def @k\d+ = ', text, re.M))
    last = text.index(f'global.rodata.def @k{n - 1} = ')
    last = text.index('\n', last) + 1
    keys, entries = '', ''
    kinds = {'q6_k': 1, 'q5_k': 2}
    for j, (name, src) in enumerate(sorted(XS_PREP.items())):
        i = n + j
        keys += f'\n// "{name}"\nglobal.rodata.def @k{i} = bytes("{name.encode().hex()}")\n'
        blocks = elements(name) // 256
        entries += f'''  %name{i} = global.load @k{i} : buffer
  %is{i} = func.call @same(%key, %name{i}) : (buffer, buffer) -> (i1)
  %nb{i} = scalar.constant {blocks} : i64
  %nk{i} = scalar.constant {kinds[src]} : i64
  %ni{i} = scalar.constant {PREP_SOURCES[src][1]} : i64
  %no{i} = scalar.constant 272 : i64
  %blocks_{i + 1} = scf.select %is{i}, %nb{i}, %blocks_{i} : i64
  %kind_{i + 1} = scf.select %is{i}, %nk{i}, %kind_{i} : i64
  %inb_{i + 1} = scf.select %is{i}, %ni{i}, %inb_{i} : i64
  %outb_{i + 1} = scf.select %is{i}, %no{i}, %outb_{i} : i64
'''
    total = n + len(XS_PREP)
    text = text[:last] + keys + text[last:]
    roots = ''.join(f'\nglobal.rodata.def @root{k} = bytes("{("llm_prep_" + s + "_q8_0g").encode().hex()}")\n'
                    for s, k in kinds.items())
    at = text.index('\n', text.index('global.rodata.def @root0 = ')) + 1
    text = text[:at] + roots + text[at:]
    at = text.index(f'  %found = scalar.cmpi ne, %blocks_{n}, %zero : i64')
    suffix = text[at:]
    for v in ('blocks', 'kind', 'inb', 'outb'):
        suffix = suffix.replace(f'%{v}_{n}', f'%{v}_{total}')
    dispatch = ''
    for s, k in kinds.items():
        dispatch += f'''    %want{k} = scalar.constant {k} : i64
    %this{k} = scalar.cmpi eq, %kind_{total}, %want{k} : i64
    scf.if %this{k} {{
      %root{k} = global.load @root{k} : buffer
      %stage{k} = func.call @stage(%root{k}, %zero) : (buffer, i64) -> (i32)
      %bk{k} = global.load @blocks_key : buffer
      %ik{k} = global.load @input_key : buffer
      func.call @config_i64(%stage{k}, %bk{k}, %blocks_{total}) : (i32, buffer, i64)
      func.call @config_i64(%stage{k}, %ik{k}, %first) : (i32, buffer, i64)
    }}
'''
    suffix = sub1(suffix, '    %prepared = ', dispatch + '    %prepared = ')
    text = text[:at] + entries + suffix
    text = sub1(text, '// Weight policy (', '// Weight policy (UD-IQ4_XS, tools/xsquant.py: kinds 1 and 2 re-quantize the Q6_K/Q5_K attention projections and output head to Q8_0; ')
    return text


def head_policy(text):
    text = sub1(text, 'llm_prep_q8_0g_q4_0s'.encode().hex(), 'llm_prep_q6_kg_q4_0s'.encode().hex())
    text = sub1(text, '%ni0 = scalar.constant 272 : i64', '%ni0 = scalar.constant 210 : i64')
    q8_len = HEAD_ROWS * 72 * 34
    text = sub1(text, f'%nl0 = scalar.constant {q8_len} : i64', f'%nl0 = scalar.constant {HEAD_ROWS * 9 * 210} : i64')
    text = sub1(text, '// Weight policy (the proposal head;', '// Weight policy (the proposal head from UD-IQ4_XS\'s Q6_K output.weight, tools/xsquant.py;')
    return text


def prepare_program(text):
    text = sub1(text, 'bytes("' + b'head_weights.loom'.hex() + '")', 'bytes("' + b'head_weights-xs.loom'.hex() + '")')
    text = sub1(text, 'global.rodata.def @policy = bytes("' + b'weights.loom'.hex() + '")',
                'global.rodata.def @policy = bytes("' + b'weights-xs.loom'.hex() + '")')
    return text


if __name__ == '__main__':
    if sys.argv[1] == '--policies':
        root = Path(sys.argv[2])
        (root / 'weights-xs.loom').write_text(weights_policy((root / 'weights.loom').read_text()))
        (root / 'head_weights-xs.loom').write_text(head_policy((root / 'head_weights.loom').read_text()))
        (root / 'program/prepare-xs.loom').write_text(prepare_program((root / 'program/prepare.loom').read_text()))
        print(f'xsquant: weights-xs.loom (+{len(XS_PREP)} Q8_0 re-quantized tensors), head_weights-xs.loom, program/prepare-xs.loom')
    else:
        text, n_param, n_launch = patch_program(open(sys.argv[1]).read())
        open(sys.argv[2], 'w').write(text)
        print(f'xsquant: 12 expert + 4 Q6_K head kernels + 3 load-time prep kernels added, {n_param} expert parameters resized, {n_launch} launches switched')
