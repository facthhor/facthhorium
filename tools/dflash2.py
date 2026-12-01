"""Generate DFlash2 in a private copy of the fixed v0.4 single-preset KM package.

Usage: python tools/dflash2.py BASE_PACKAGE NEW_PACKAGE DRAFT_GGUF
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

ASSETS = Path(__file__).with_suffix('')
WINDOW = 2048
PLANE_BYTES = WINDOW * 1024 * 2
CARRY_BYTES = 10 * PLANE_BYTES
SHAPES = {'fc': (9216,2304), 'selector_hidden':(2304,256)}
for layer in range(5):
    for name, dims in {'attn_conv_proj':(2304,576), 'ffn_conv_proj':(2304,576),
                       'attn_q':(2304,4096), 'attn_k':(2304,1024), 'attn_v':(2304,1024),
                       'attn_output':(4096,2304), 'ffn_up':(2304,6912),
                       'ffn_gate':(2304,6912), 'ffn_down':(6912,2304)}.items():
        SHAPES[f'blk.{layer}.{name}'] = dims


def extract(s, kind, name):
    marker = f'kernel.def export("{name}")' if kind == 'kernel' else f'command.def public target(@device) @{name}('
    start = s.index(marker)
    return s[start:s.index('\n}\n',start)+2]


def head_shape(s):
    return s.replace('constant 24 : index','constant 32 : index').replace('x24x','x32x').replace(', 0, 23)]',', 0, 31)]')


def kernels(src):
    def clone(old,new):
        return extract(src,'kernel',old).replace(old,new)
    embed = clone('g_dsp_embed','g_df2_embed')
    start = embed.index('  %raw = scf.if')
    end = embed.index('    %av =',start)
    embed = embed[:start] + embed[end:]
    start = embed.index('    scf.yield %tn_out')
    end = embed.index('  %sq2 =',start)
    embed = (embed[:start]+embed[end:]).replace('%tn_out','%raw').replace('%id_r = view.load','%aid = view.load').replace('    %c0_i32', '    %mask_id = scalar.constant 200056 : i32\n    %id_r = scf.select %is_anchor, %aid, %mask_id : i32\n    %c0_i32',1).replace('%mask_embd: buffer, ','')
    yield embed
    rope = head_shape(clone('g_dsp_qk_rope','g_df2_rope')).replace('workgroups(%tokens, %c32,','workgroups(%tokens, %c40,').replace('  %w32 =','  %c40 = index.constant 40 : index\n  %w32 =')
    yield rope.replace('-0.21586735246819178',str(-math.log(10000)/64))
    store = clone('g_dsp_kv_store_swa','g_df2_store').replace('8404992',str(CARRY_BYTES)).replace('constant 1024 : index','constant 2048 : index').replace('constant 2097152 : offset',f'constant {PLANE_BYTES} : offset').replace('-0.21586735246819178',str(-math.log(10000)/64))
    # A prefill may contain multiple full ring turns. Only the latest write
    # to each physical slot may execute; each row owns one contiguous span.
    store = store.replace('  scf.if %live {','''  %later = index.add %tok, %cWIN : index
  %within = index.cmp ult, %later, %tokens : index
  %overwritten = scf.if %within -> (i1) {
    %i = index.assume %later [lt(%later, %tokens)] : index
    %here = view.load %iv[%tok, 0] : view<[%tokens]x4xi32> -> i32
    %there = view.load %iv[%i, 0] : view<[%tokens]x4xi32> -> i32
    %flag = view.load %iv[%i, 2] : view<[%tokens]x4xi32> -> i32
    %same = scalar.cmpi eq, %here, %there : i32
    %valid = scalar.cmpi ne, %flag, %c0_i32 : i32
    %both = scalar.andi %same, %valid : i1
    scf.yield %both : i1
  } else {
    %false = scalar.constant false : i1
    scf.yield %false : i1
  }
  %true = scalar.constant true : i1
  %keep = scalar.xori %overwritten, %true : i1
  %write = scalar.andi %live, %keep : i1
  scf.if %write {''')
    yield store
    att = head_shape(clone('g_dsp_attn_split_swa','g_df2_attention'))
    att = att.replace('%cG = index.constant 3','%cG = index.constant 4').replace('8404992',str(CARRY_BYTES)).replace('%cWIN = index.constant 1024','%cWIN = index.constant 2048').replace('2097152 : offset',f'{PLANE_BYTES} : offset').replace('view<1024x8','view<2048x8').replace('range(%rp_v, 0, 1023)','range(%rp_v, 0, 2047)')
    # One shared key loop for four queries, whose left boundaries differ.
    # The cache loop only loads written positions. Also zero V on a query's
    # excluded boundary keys before FMA (including any nonfinite value).
    for j in range(4):
        marker = f'        %sc_{j} = kernel.subgroup.reduce'
        att = att.replace(marker, f'''        %rel{j} = index.rem %t{j}, %cBS : index
        %query{j} = index.add %anchor_pos, %rel{j} : index
        %key{j} = index.add %w_low, %k : index
        %right{j} = index.add %key{j}, %cWIN : index
        %valid{j} = index.cmp ult, %query{j}, %right{j} : index
        %vm{j} = vector.splat %valid{j} : vector<4xi1>
        %vv{j} = vector.select %vm{j}, %v4, %zero4 : vector<4xf32>
        %raw_sc_{j} = kernel.subgroup.reduce''')
        marker = f'        %nm_{j} ='
        att = att.replace(marker,f'        %sc_{j} = scf.select %valid{j}, %raw_sc_{j}, %neg_inf : f32\n'+marker)
        att = att.replace(f'%bw_{j} = scalar.expf',f'%raw_bw_{j} = scalar.expf').replace(f'        %la_{j} =',f'        %bw_{j} = scf.select %valid{j}, %raw_bw_{j}, %zero_f : f32\n        %la_{j} =').replace(f'vector.fmaf %v4, %bw4_{j}',f'vector.fmaf %vv{j}, %bw4_{j}')
    yield att
    yield head_shape(clone('g_dsp_attn_combine','g_df2_combine'))
    for k in (4096,6912):
        mv = clone('g_mv_q8_0_k2304_t8_q8',f'g_mv_q8_0_k{k}_t8_q8')
        groups = k//32
        waves = (groups+31)//32
        for a,b in [('x72x',f'x{groups}x'),(' 72 : index',f' {groups} : index'),(' 71 : index',f' {groups-1} : index'),('0, 71)]',f'0, {groups-1})]'),('2448 : offset',f'{34*groups} : offset'),('2304 : offset',f'{k} : offset'),('96 : index',f'{32*waves} : index'),('0, 95)]',f'0, {32*waves-1})]'),('0, 2)]',f'0, {waves-1})]'),('1x3x16',f'1x{waves}x16'),('1536 : offset',f'{512*waves} : offset'),('%cW = index.constant 3',f'%cW = index.constant {waves}')]:
            mv = mv.replace(a,b)
        yield mv
    head = clone('g_dsp_head_mv_q8_p4s','g_df2_head')
    head = head.replace('range(%spans_arg, 1, 1024)','range(%spans_arg, 1, 8192)').replace('%live = index.cmp ult, %span, %cnt', '%rows = index.mul %cnt, %c8 : index\n  %live = index.cmp ult, %span, %rows')
    head = head.replace('  scf.if %live {', '''  %rel = index.rem %span, %c8 : index
  %draft = index.cmp ne, %rel, %c0 : index
  %wanted = scalar.andi %live, %draft : i1
  scf.if %wanted {''')
    start = head.index('    %wg_best =')
    writes = ['    scf.if %is_lg0 {','      %dest = buffer.view %partials[%zero] : buffer -> view<[%spans]x65536xf32>']
    for j in range(8):
        writes.append(f'      view.store %tot_{j}, %dest[%span, %r{j}] : f32, view<[%spans]x65536xf32>')
    yield head[:start]+'\n'.join(writes)+'\n    }\n  }\n  kernel.return\n}'
    select = clone('g_dsp_head_select_commit','g_df2_select')
    select = select.replace('%partials: buffer','%cands: buffer, %pr: buffer, %pred_book: buffer, %succ_book: buffer')
    select = select.replace('constant 256 : index','constant 32 : index').replace('range(%lane_id, 0, 255)','range(%lane_id, 0, 31)')
    start = select.index('    %pv = buffer.view %partials')
    end = select.index('      %eos =',start)
    yield select[:start]+(ASSETS/'selector.inc').read_text()+select[end:]
    for f in ('conv.loom','quant.loom','top16.loom'):
        yield (ASSETS/f).read_text()


class Command:
    def __init__(self,src,name):
        self.lines = [extract(src,'command',name).split('\n')[0]]
        self.types = {key:'buffer' for key in re.findall(r'%(\w+): buffer',self.lines[0])}
        for key,config in [('t','tokens'),('spans','spans')]:
            self.add(key,f'config.get @llm.{config} : index','index')
        self.constants = {}
        self.weight_vars = {}

    def add(self,var,expr,typ):
        self.lines.append(f'  %{var} = {expr}')
        self.types[var] = typ
        return var

    def const(self,n):
        if n not in self.constants:
            self.constants[n] = self.add(f'c{n}',f'index.constant {n} : index','index')
        return self.constants[n]

    def scratch(self,key,n,rows='t'):
        b = self.add(key+'_bytes',f'index.constant {n} : offset','offset')
        size = self.add(key+'_size',f'index.scale %{rows}, %{b} : index, offset -> offset','offset')
        return self.add(key,f'buffer.alloca<global> align(256) %{size} : buffer','buffer')

    def weight(self,key,n=None,dtype='i8',scope='w_draft'):
        if key in self.weight_vars: return self.weight_vars[key]
        if n is None:
            k,out = SHAPES[key.removesuffix('.weight')]
            n = k*out//32*34
        typ = f'view<{n}x{dtype}>'
        var = self.add('w_'+key.replace('.','_'),f'command.parameter %{scope}, "{key}" : {typ}',typ)
        self.weight_vars[key] = var
        return var

    def call(self,name,grid,args):
        workload = '['+', '.join('%'+a for a in grid)+']' if grid else ''
        sig = '['+', '.join('index' for a in grid)+']' if grid else ''
        self.lines.append(f'  kernel.launch @{name}{workload}('+', '.join('%'+a for a in args)+') : '+sig+'('+', '.join(self.types[a] for a in args)+')')

    def quant(self,k,src,dst):
        width = self.const(k)
        self.call('g_quant_q8',['t',width],['t',width,src,dst])

    def mv(self,key,q,dst):
        k,n = SHAPES[key]
        w = self.weight(key+'.weight')
        dim = self.const(n)
        self.call(f'g_mv_q8_0_k{k}_t8_q8',[dim,'t'],[dim,'t','zero32',q,w,dst])

    def finish(self):
        return '\n'.join(self.lines+['  command.return','}'])


def warm(src):
    c = Command(src,'llm_dflash_warm')
    c.add('zero32','scalar.constant 0 : i32','i32')
    for name,size in [('info',16),('fq',18432),('ctx',9216),('h',9216),('hq',4608),('k',4096),('v',4096)]:
        c.scratch(name,size)
    c.call('g_token_info',['t'],['t','spans','metadata','info'])
    c.quant(9216,'features','fq')
    c.mv('fc','fq','ctx')
    n = c.weight('enc.output_norm.weight',2304,'f32')
    c.call('g_ink_rms_norm_plane',['t'],['t',c.const(1),c.const(0),'ctx',n,'h'])
    c.quant(2304,'h','hq')
    for i in range(5):
        p = f'blk.{i}.attn_'
        c.mv(p+'k','hq','k')
        c.mv(p+'v','hq','v')
        norm = c.weight(p+'k_norm.weight',128,'f32')
        c.call('g_df2_store',['t'],['t',c.const(i*2*PLANE_BYTES),'k','v',norm,'info','carry'])
    return c.finish()


def propose(src):
    c = Command(src,'llm_dflash_propose')
    c.add('zero32','scalar.constant 0 : i32','i32')
    for key in ('epoch_spans','epoch_tokens','width'):
        c.add(key,f'config.get @llm.{key} : index','index')
    for key,size in [('metadata',52),('step_meta',52),('anchor_ids',4),('prev_tok',4),('slots',4)]:
        c.scratch(key,size,'spans')
    for key,size in [('info',16),('x',9216),('h',9216),('hq',4608),('delta',2304),('conv',9216),
                     ('q',16384),('k',4096),('v',4096),('o',16384),('wideq',13824),('y',9216),
                     ('ff',27648),('pm',2048),('pl',2048),('po',262144),('logits',262144),
                     ('tiles',32768),('cands',128),('pr',1024)]:
        c.scratch(key,size)
    c.call('g_dsp_prepare',[],['epoch_spans','spans','epoch_tokens','epoch','target_tokens','metadata','anchor_ids','prev_tok','slots','step_meta'])
    c.call('g_token_info',['t'],['t','spans','metadata','info'])
    embedding = c.weight('token_embd.weight',492106752,scope='w_embed')
    tok_norm = c.weight('token_embd_norm.weight',2304,'f32','w_embed')
    n0 = c.weight('blk.0.attn_norm.weight',2304,'f32')
    c.call('g_df2_embed',['t'],['t','spans','anchor_ids',embedding,tok_norm,n0,'x','h'])
    for i in range(5):
        for sub in ('attn','ffn'):
            p = f'blk.{i}.{sub}_'
            c.quant(2304,'h','hq')
            c.mv(p+'conv_proj','hq','delta')
            base = c.weight(p+'conv_base',9216,'f32')
            c.call('g_df2_conv',['t'],['t',c.const(0),'h','delta',base,'conv'])
            c.quant(2304,'conv','hq')
            if sub == 'attn':
                for key in ('q','k','v'): c.mv(p+key,'hq',key)
                norms = [c.weight(p+key+'_norm.weight',128,'f32') for key in ('q','k')]
                c.call('g_df2_rope',['t'],['t','q','k',*norms,'info'])
                c.call('g_df2_attention',['t'],['t','spans',c.const(i*2*PLANE_BYTES),'metadata','info','q','k','v','carry','pm','pl','po'])
                c.call('g_df2_combine',['t'],['t','pm','pl','po','o'])
                c.quant(4096,'o','wideq')
                c.mv(p+'output','wideq','y')
                next_norm = f'blk.{i}.ffn_norm'
            else:
                dims = c.const(6912)
                w = [c.weight(p+key+'.weight') for key in ('gate','up')]
                c.call('g_mv_q8_0_k2304_swiglu_t8_q8',[dims,'t'],[dims,'t','zero32','hq',*w,'ff'])
                c.quant(6912,'ff','wideq')
                c.mv(p+'down','wideq','y')
                next_norm = f'blk.{i+1}.attn_norm' if i<4 else 'output_norm'
            c.call('g_df2_conv',['t'],['t',c.const(1),'y','delta',base,'conv'])
            n = c.weight(next_norm+'.weight',2304,'f32')
            c.call('g_dsp_add_norm',['t'],['t','conv','x',n,'h'])
    c.quant(2304,'h','hq')
    c.mv('selector_hidden','hq','pr')
    head = c.weight('output.weight',84934656,scope='w_phead')
    c.call('g_df2_head',['t'],['t','metadata','hq',head,'logits'])
    c.call('g_df2_top_tiles',['t'],['t','metadata','logits','tiles'])
    c.call('g_df2_top_merge',['t'],['t','metadata','tiles','cands'])
    books = [c.weight('selector_'+s+'.weight',201024*256*2) for s in ('predecessor','successor')]
    for step in range(1,8):
        step_var = c.const(step)
        flag = c.add(f'emit{step}',f'index.cmp ult, %{step_var}, %width : index','i1')
        c.lines.append(f'  scf.if %{flag} {{')
        c.call('g_df2_select',['spans'],['spans','epoch_tokens',step_var,'epoch','metadata','cands','pr',*books,'slots','prev_tok','target_tokens'])
        c.lines.append('  }')
    return c.finish()


def policy(head):
    src = head[:head.index('func.def public @prepare_weight')]
    src = src.replace('llm_prep_q8_0g_q4_0s'.encode().hex(),'llm_prep_df2_pack'.encode().hex())
    lines = []
    for i,(key,(k,n)) in enumerate(SHAPES.items()):
        src += f'global.rodata.def @df{i} = bytes("{(key+".weight").encode().hex()}")\n'
        lines.extend([f'  %key{i} = global.load @df{i} : buffer', f'  %match{i} = func.call @same(%key, %key{i}) : (buffer, buffer) -> (i1)',f'  %count{i} = scalar.constant {k*n//32} : i64',f'  %blocks{i} = scf.select %match{i}, %count{i}, '+ ('%zero' if i==0 else f'%blocks{i-1}')+' : i64'])
    suffix = head[head.index('  %found ='):]
    suffix = suffix[:suffix.index('    %want0')] + suffix[suffix.index('      %root0'):suffix.index('      %spk0')] + suffix[suffix.index('    %prepared ='):]
    suffix = suffix.replace('%blocks_1',f'%blocks{i}').replace('%outb_1','%outb').replace('%length = scalar.addi %len_1, %zero','%length = scalar.muli %inb, '+f'%blocks{i}')
    return src+'\nfunc.def public @prepare_weight(%key: buffer) -> (i64) {\n  %zero = scalar.constant 0 : i64\n  %outb = scalar.constant 34 : i64\n  %inb = scalar.constant 64 : i64\n'+'\n'.join(lines)+'\n'+suffix


def generate(base,out,draft):
    if out.exists(): raise FileExistsError(out)
    card = json.loads((base/'facthhorium.json').read_text())
    if set(card['presets']) != {'chat'}: raise ValueError('expected a single chat preset')
    llm = (base/'program/llm.loom').read_text()
    if not draft.is_file(): raise FileNotFoundError(draft)
    extra = '\n\n'.join(kernels(llm))
    for name,fn in [('llm_dflash_warm',warm),('llm_dflash_propose',propose)]:
        llm = llm.replace(extract(llm,'command',name),fn(llm))
    llm += '\n'+extra+'\n'
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)/'pkg'
        shutil.copytree(base,root,symlinks=True)
        params=root/'parameter'
        if params.is_symlink():
            original=params.resolve()
            params.unlink()
            params.mkdir()
            for f in original.iterdir(): (params/f.name).symlink_to(f.resolve())
        (params/draft.name).symlink_to(draft.resolve())
        (root/'program/llm.loom').write_text(llm)
        path=root/'program/storage.loom'
        storage = path.read_text().replace('8404992',str(CARRY_BYTES))
        # Keep the runner's draft binding valid. DFlash2 stores every K/V
        # plane in the per-row carry ring and needs no paged draft arena.
        a=storage.index('  %draft_planes =')
        b=storage.index('  %carry_on =',a)
        storage=storage[:a]+'  %draft_bytes = scalar.constant 256 : i64\n'+storage[b:]
        a=storage.index('  %geometry_one =')
        b=storage.index('  %geometry =',a)
        storage=storage[:a]+'  %geometry_bytes = index.constant 104 : offset\n'+storage[b:]
        a=storage.index('    %region_at =')
        b=storage.index('    // the draft page table',a)
        storage=storage[:a]+storage[b:]
        path.write_text(storage.replace("// second cache region: the drafter's K/V planes (allocation 9), same page geometry", "// K/V is entirely in carry; the draft origins binding retains the runner ABI."))
        path=root/'program/prepare.loom'
        prep=path.read_text().replace('global.rodata.def @head_policy_name',f'global.rodata.def @df_policy_name = bytes("{b"df2_weights.loom".hex()}")\n\nglobal.rodata.def @head_policy_name')
        # Loom groups roots by files and policy name. Warm and propose have
        # overlapping K/V tensors at different offsets in their stage layouts.
        prep = prep.replace('global.rodata.def @head_policy_name', f'global.rodata.def @df_warm_name = bytes("{b"df2_warm_weights.loom".hex()}")\n\nglobal.rodata.def @head_policy_name')
        prep = prep.replace('  %head_policy =', '  %warm_policy = global.load @df_warm_name : buffer\n  %head_policy =')
        prep = re.sub(r'(@parameter\(%wstage[^\n]+%draft_source, )%policy',r'\1%warm_policy',prep)
        path.write_text(prep.replace('  %head_policy =','  %df_policy = global.load @df_policy_name : buffer\n  %head_policy =').replace('%draft_source, %policy)', '%draft_source, %df_policy)'))
        (root/'df2_weights.loom').write_text(policy((root/'head_weights.loom').read_text()))
        (root/'df2_warm_weights.loom').write_text((root/'df2_weights.loom').read_text())
        card['programs']['source']['inputs'][0]['data'].extend(['df2_weights.loom','df2_warm_weights.loom'])
        card['variants']['gguf']['services']['chat']['parameters']['draft']['files']=[dict(path='parameter/'+draft.name,format='gguf')]
        card['presets']['chat']['execution']['draft_depth']=7
        (root/'facthhorium.json').write_text(json.dumps(card,indent=2))
        root.rename(out)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','out','draft'): parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    generate(args.base.resolve(),args.out.absolute(),args.draft.resolve())
