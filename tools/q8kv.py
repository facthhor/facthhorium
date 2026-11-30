"""Build the Q8 global-KV program (Facthhorium v0.4) from the FP16 program.

The eight global attention layers store K and V as int8 codes with one FP16 scale per 32 channels:
16-position pages of K codes (16,384 bytes), K scales (1,024), V codes (16,384) and V scales (1,024).
Every global-KV view in the attention kernels becomes a call to a generated helper that maps the FP16
logical address to the compact page (global_kv_address) and quantizes on store / dequantizes on load.
The sliding-window rings and the drafter cache keep their FP16 layouts.

The span readers used by speculative verification (g_ink_attn_split_span_q1/_q2/_q4) load whole
16-position pages. Their near-page value loads go through a variant that zeroes the scale for keys past
the span's last query: those slots have not been written by the current request, and on reused KV
backing their bytes can decode as Inf/NaN scales (0 x Inf = NaN in o = fma(v, p, o)).

The drafter's full-attention layer (g_dsp_attn_split_full_v2) has the same pattern on its FP16 pages: it
loads the last, partly written context page whole and masks only the probabilities. Its pages are re-backed
from the same pool, so in this build they can hold Q8 bytes that read as FP16 Inf/NaN. Its tail-page values
are forced to 0 for keys past the written count (tools/dmask.py, which the FP16 programs also use).

python3 tools/q8kv.py IN_LLM IN_STORAGE OUT_DIR    (writes OUT_DIR/llm-xl-q8.loom and OUT_DIR/storage-q8.loom)"""
import os
import re
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from defdiff import defs
import dmask
kv = True
src = Path(sys.argv[1])
defs0 = defs(src)
llm = src.read_text()
storage = Path(sys.argv[2]).read_text()
K=1088 if kv else 2048
V=1088
stride=K+V
storage=storage.replace('// KV geometry: 16 planes (K and V per attention layer) of pool x 2048 bytes (F16 KV heads x head_dim).',
  '// Each of the eight global layers owns a plane of 16-position pages.\n// A page contains K then V. Each Q8 payload has a separate contiguous array of F16 scales.')
for a,b in [('kv_position_bytes = scalar.constant 2048',f'kv_position_bytes = scalar.constant {stride}'),('plane_count = scalar.constant 16','plane_count = scalar.constant 8'),('  %block_bytes = scalar.constant 32768',f'  %block_bytes = scalar.constant {16*stride}')]:
    assert storage.count(a)==1
    storage=storage.replace(a,b)
helpers={}
def address():
    # Relative F16 byte offsets fit in i64 even for a large physical pool.
    return f'''// Translate the generated kernels' logical F16 address to a compact target page.
func.def inline @global_kv_address(%logical: offset, %layer: index, %pool: index, %value: i1) -> (offset, offset) {{
  %l = index.cast %layer : index to i64
  %p = index.cast %pool : index to i64
  %addr = index.cast %logical : offset to i64
  %one = scalar.constant 1 : i64
  %two = scalar.constant 2 : i64
  %zero = scalar.constant 0 : i64
  %v = scalar.extui %value : i1 to i64
  %even = scalar.muli %l, %two : i64
  %plane = scalar.addi %even, %v : i64
  %f16_stride = scalar.constant 2048 : i64
  %plane_size = scalar.muli %p, %f16_stride : i64
  %base = scalar.muli %plane, %plane_size : i64
  %relative = scalar.subi %addr, %base : i64
  %page_shift = scalar.constant 15 : i64
  %mask = scalar.constant 32767 : i64
  %page = scalar.shrui %relative, %page_shift : i64
  %in_page = scalar.andi %relative, %mask : i64
  %layer_stride = scalar.constant {stride} : i64
  %page_stride = scalar.constant {16*stride} : i64
  %value_start = scalar.constant {16*K} : i64
  %layer_size = scalar.muli %p, %layer_stride : i64
  %layer_base = scalar.muli %l, %layer_size : i64
  %page_base = scalar.muli %page, %page_stride : i64
  %part = scf.select %value, %value_start, %zero : i64
  %start0 = scalar.addi %layer_base, %page_base : i64
  %start = scalar.addi %start0, %part : i64
  %element = scalar.shrui %in_page, %one : i64
  %data_offset = {('scalar.addi %element, %zero : i64' if kv else 'scf.select %value, %element, %in_page : i64')}
  %data = scalar.addi %start, %data_offset : i64
  %scale_start = scalar.constant 16384 : i64
  %five = scalar.constant 5 : i64
  %group = scalar.shrui %element, %five : i64
  %scale_off = scalar.muli %group, %two : i64
  %scales = scalar.addi %start, %scale_start : i64
  %scale = scalar.addi %scales, %scale_off : i64
  %data_bound = scalar.assume %data [range(%data, 0, 1125899906842623)] : i64
  %d = index.cast %data_bound : i64 to offset
  %scale_bound = scalar.assume %scale [range(%scale, 0, 1125899906842623)] : i64
  %s = index.cast %scale_bound : i64 to offset
  func.return %d, %s : offset, offset
}}
'''
helpers['address']=address()
def access(shape,width,write=False):
    dims=tuple(map(int,shape.split('x')))
    name='global_kv_'+('store' if write else 'load')+'_'+shape
    if name in helpers:return name
    assert dims[-1]>=width and width in (4,8,16)
    args=', '.join(f'%i{i}: index' for i in range(len(dims)))
    typ=f'vector<{width}xf16>'
    extra=f', %x: {typ}' if write else ''
    result='' if write else f' -> ({typ})'
    lines=[f'func.def inline @{name}(%arena: buffer, %base: offset, %layer: index, %pool: index, %value: i1, {args}{extra}){result} {{']
    def emit(s): lines.extend('  '+l for l in s.splitlines())
    prev='%i0'
    for i,dim in enumerate(dims[1:],1):
        emit(f'%stride{i} = index.constant {dim} : index\n%at{i} = index.madd {prev}, %stride{i}, %i{i} : index')
        prev=f'%at{i}'
    emit(f'''%two_bytes = index.constant 2 : offset
%delta = index.scale {prev}, %two_bytes : index, offset -> offset
%logical = index.add %base, %delta : offset
%d, %s = func.call @global_kv_address(%logical, %layer, %pool, %value) : (offset, index, index, i1) -> (offset, offset)
%zero = index.constant 0 : index''')
    if not kv:
        emit('scf.if %value {' if write else f'%out = scf.if %value -> ({typ}) {{')
    q=[]
    if write:
        q=['%f = vector.extf %x : vector<4xf16> to vector<4xf32>',
           '%abs = vector.absf %f : vector<4xf32>', '%z = scalar.constant 0.0 : f32',
           '%m0 = vector.reduce<maxnumf> %abs, %z : vector<4xf32>, f32',
           '%wave = scalar.constant 32 : i32']
        for bit in [1,2,4]:
            prev={1:0,2:1,4:2}[bit]
            q += [f'%step{bit} = scalar.constant {bit} : i32',
                  f'%other{bit}, %valid{bit} = kernel.subgroup.shuffle<xor> %m{prev}, %step{bit}, %wave : f32, i32, i32',
                  f'%m{bit} = scalar.maxnumf %m{prev}, %other{bit} : f32']
        q+='''%limit = scalar.constant 127.0 : f32
%scale = scalar.divf %m4, %limit : f32
%sh = scalar.fptrunc %scale : f32 to f16
%one = scalar.constant 1.0 : f32
%empty = scalar.cmpf oeq, %scale, %z : f32
%safe = scf.select %empty, %one, %scale : f32
%scales = vector.splat %safe : vector<4xf32>
%normalized = vector.divf %f, %scales : vector<4xf32>
%rounded = vector.roundf %normalized : vector<4xf32>
%codes = vector.fptosi %rounded : vector<4xf32> to vector<4xi8>
%bytes = buffer.view %arena[%d] : buffer -> view<4xi8>
vector.store %codes, %bytes[%zero] : vector<4xi8>, view<4xi8>
%eight = index.constant 8 : index
%lane_in_block = index.rem %i1, %eight : index
%leader = index.cmp eq, %lane_in_block, %zero : index
scf.if %leader {
  %sv = buffer.view %arena[%s] : buffer -> view<1xf16>
  view.store %sh, %sv[0] : f16, view<1xf16>
}'''.splitlines()
    else:
        q=[f'%bytes = buffer.view %arena[%d] : buffer -> view<{width}xi8>',
           f'%codes = vector.load %bytes[%zero] : view<{width}xi8> -> vector<{width}xi8>',
           f'%f = vector.sitofp %codes : vector<{width}xi8> to {typ}',
           '%sv = buffer.view %arena[%s] : buffer -> view<1xf16>',
           '%sh = view.load %sv[0] : view<1xf16> -> f16',
           f'%scales = vector.splat %sh : {typ}',f'%dequant = vector.mulf %f, %scales : {typ}']
    if not kv:
        if not write:q.append(f'scf.yield %dequant : {typ}')
        emit('\n'.join('  '+l for l in q))
        emit('} else {')
        emit(f'  %fp = buffer.view %arena[%d] : buffer -> view<{width}xf16>')
        if write:emit(f'  vector.store %x, %fp[%zero] : {typ}, view<{width}xf16>')
        else:emit(f'  %raw = vector.load %fp[%zero] : view<{width}xf16> -> {typ}\n  scf.yield %raw : {typ}')
        emit('}')
    else:emit('\n'.join(q))
    emit('func.return' if write else f'func.return '+('%dequant' if kv else '%out')+f' : {typ}')
    helpers[name]='\n'.join(lines+['}',''])
    return name

for name,s in defs0.items():
    # All target-global attention reads and stores. Draft and ring buffers have their own layouts.
    if not (('att' in name or 'kv' in name) and 'swa' not in name and 'dsp' not in name and 'dfl' not in name):continue
    pattern=r'^( *)%(\w+) = buffer.view %arena\[(%\w+)\] : buffer -> view<([\dx]+)xf16>\n'
    views=re.findall(pattern,s,re.M)
    if not views:continue
    original=s
    # The helper needs the global KV slot (0-7) that the kernel's K plane is built from.
    # Some kernels also receive the model layer (0-47) as %layer; never use that here.
    slots=set(re.findall(r'%k_plane\w* = index.mul (%\w+), %c2 : index',s))
    assert len(slots)==1,(name,slots)
    slot=slots.pop()
    for indent,var,base,shape in dict.fromkeys(views):
        if var.startswith('lv'):
            # The unified loader picks the plane with %is_k, so every wave from 8 up reads V.
            flag='%ge_8'
        else:
            assert var[0] in 'kv',(name,var)
            flag='%is_value_'+var
        def view(m):
            return '' if var.startswith('lv') else m[1]+flag+' = scalar.constant '+('true' if var.startswith('v') else 'false')+' : i1\n'
        s=re.sub(r'^( *)%'+var+r' = buffer.view %arena\['+base+r'\] : buffer -> view<'+shape+'xf16>\n',view,s,flags=re.M)
        def op(m):
            ind,dest,val,args,sz=m.groups()
            width=int(sz)
            args=args.split(', ')
            w=val is not None
            h=access(shape,width,w)
            call=f'func.call @{h}(%arena, {base}, {slot}, %pool, {flag}, '+', '.join(args)
            sig='(buffer, offset, index, index, i1, '+', '.join(['index']*len(args))
            if w:return ind+call+f', {val}) : '+sig+f', vector<{width}xf16>)'
            return ind+dest+' = '+call+') : '+sig+f') -> (vector<{width}xf16>)'
        pat=r'^( *)(?:(%\w+) = vector.load |vector.store (%\w+), )%'+var+r'\[([^\]]+)\] : [^\n]*?vector<(\d+)xf16>[^\n]*$'
        s,n=re.subn(pat,op,s,flags=re.M)
        assert n,(name,var)
    assert 'buffer.view %arena[' not in '\n'.join(l for l in s.splitlines() if 'xf16>' in l),(name,'unconverted')
    llm=llm.replace(original,s)
pos=llm.index('// Q4_K / Q5_K')
llm=llm[:pos]+'\n'.join(helpers.values())+'\n'+llm[pos:]

# Span readers: zero the V scale of near-page keys past the span's last query (never written by this request).
text = llm
mask_k = False
m = re.search(r'^func\.def inline @global_kv_load_8x2x8x16x8\(.*?^}\n', text, re.S | re.M)
helper = m.group(0)
masked = helper.replace('@global_kv_load_8x2x8x16x8(', '@global_kv_load_8x2x8x16x8_m(', 1)
masked = masked.replace('%i4: index) -> (vector<8xf16>) {', '%i4: index, %ok: i1) -> (vector<8xf16>) {', 1)
old = '  %sh = view.load %sv[0] : view<1xf16> -> f16\n  %scales = vector.splat %sh : vector<8xf16>\n'
assert masked.count(old) == 1
masked = masked.replace(old, '  %sh0 = view.load %sv[0] : view<1xf16> -> f16\n  %zh = scalar.constant 0.0 : f16\n'
                        '  %sh = scf.select %ok, %sh0, %zh : f16\n  %scales = vector.splat %sh : vector<8xf16>\n')
text = text.replace(helper, helper + '\n// tools/q8kv.py: V scale forced to 0 when the key is past the last query (never-stored slot).\n' + masked, 1)

lines = text.split('\n')
out, n_loads, n_bases, kern = [], 0, 0, None
call = re.compile(r'^(\s*)(%[kv]h_nr_(\d)) = func\.call @global_kv_load_8x2x8x16x8\((.*)\) : \((.*)\) -> \(vector<8xf16>\)$')
for l in lines:
    if l.startswith('kernel.def '):
        k = re.search(r'export\("([^"]+)"\)', l)
        kern = k.group(1) if k else None
    in_span = kern in ('g_ink_attn_split_span_q1', 'g_ink_attn_split_span_q2', 'g_ink_attn_split_span_q4')
    mc = call.match(l) if in_span else None
    if mc and mc.group(2).startswith('%kh'):
        mc = None
    if mc:
        ind, name, j, args, types = mc.groups()
        kv = 'k' if name[1] == 'k' else ''
        out.append(f'{ind}%vmk{kv}_r_{j} = index.constant {2 * int(j)} : index')  # row j = page positions 2j, 2j+1 (8x2 layout)
        out.append(f'{ind}%vmk{kv}_i_{j} = index.add %vmk{kv}_r_{j}, %hf : index')
        out.append(f'{ind}%vmk{kv}_kp_{j} = index.add %p_base_nr, %vmk{kv}_i_{j} : index')
        out.append(f'{ind}%vmk{kv}_ok_{j} = index.cmp ule, %vmk{kv}_kp_{j}, %pos_last : index')
        out.append(f'{ind}{name} = func.call @global_kv_load_8x2x8x16x8_m({args}, %vmk{kv}_ok_{j}) : ({types}, i1) -> (vector<8xf16>)')
        n_loads += 1
        continue
    out.append(l)
assert n_loads == 24, n_loads
llm = '\n'.join(out)

# Drafter full layer: zero the tail-page V of keys past the written count (tools/dmask.py).
llm, n_dsp = dmask.mask(llm)
out_dir = Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / 'llm-xl-q8.loom').write_text(llm)
(out_dir / 'storage-q8.loom').write_text(storage)
print('q8kv:', len(helpers), 'access helpers,', n_loads, 'masked span value loads,', n_dsp, 'masked drafter tail value loads')
