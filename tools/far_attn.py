"""Bandwidth-oriented far-key attention for the Q8 global KV (Inkling 2 / Facthhorium verify).

Generates two kernels (Loom IR text):

g_ink_attn_far{NQ}[spans, 8 kv heads, 64 splits], 96 lanes (one wave per q head of the kv head's group
of 3): for one span (up to NQ consecutive verify rows of one sequence), every page that lies entirely
more than 1024 positions behind the span's first row (FB = (start - 1023) // 16 pages, start >= 1024).
Those keys need no relative bias and no mask. Per 16-position page:
  A. one lane per (key, query parity): full 128-dim dot products against queries kept in LDS;
  B. one 16-lane max per query per page (online softmax, exp2 domain, per-lane partial sums);
  C. one lane per 4 dims: o[q] += p[q, key] * v[key] for all queries, p broadcast from LDS.
K/V dequantize like global_kv_load (f16 code * f16 scale, then f32). Writes partials (m in ln units,
l, o) to its own pm/pl/po-shaped buffers; idle splits write -inf/0/0.

g_ink_attn_far_merge[tokens, 24 heads]: log-sum-exp merge of the far partials into the near ones
(pm/pl/po written by the span readers over pages >= FB), per split, live tokens only.

Q8 layout per global slot: pages of 34816 B = K [16 pos][8 kh][128] int8 + K scales [16][8][4] f16,
then V the same at +17408; slot base = fslot * pool * 2176, page base = phys * 34816.
"""

SCALE = '0.12751743082459868'   # log2(e) / sqrt(128), as the span readers


def far_kernel(nq):
    assert nq in (4, 8)
    per = nq // 2                       # queries per lane in phase A: parity qs, qs+2, ...
    L = []
    a = L.append
    a(f'kernel.def export("g_ink_attn_far{nq}") @g_ink_attn_far{nq}(%spans: index) {{')
    a('  %c1 = index.constant 1 : index')
    a('  %cKH = index.constant 8 : index')
    a('  %cS = index.constant 64 : index')
    a('  %lanes = index.constant 96 : index')
    a('  kernel.launch.config workgroups(%spans, %cKH, %cS) workgroup_size(%lanes, %c1, %c1) : index')
    a('} launch(%tokens_arg: index, %spans_arg: index, %blocks_arg: index, %pool_arg: index, %layer_arg: index, '
      '%metadata: buffer, %origins: buffer, %q_in: buffer, %arena: buffer, %pm: buffer, %pl: buffer, %po: buffer) {')
    a('  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index')
    a('  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index')
    a('  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 131072)] : index')
    a('  %pool = index.assume %pool_arg [range(%pool_arg, 1, 2147483584)] : index')
    a('  %layer = index.assume %layer_arg [range(%layer_arg, 0, 7)] : index')
    a('  %span_id = kernel.workgroup.id<x> : index')
    a('  %span = index.assume %span_id [lt(%span_id, %spans)] : index')
    a('  %kh_id = kernel.workgroup.id<y> : index')
    a('  %kh = index.assume %kh_id [range(%kh_id, 0, 7)] : index')
    a('  %sp_id = kernel.workgroup.id<z> : index')
    a('  %sp = index.assume %sp_id [range(%sp_id, 0, 63)] : index')
    a('  %wave_raw = kernel.subgroup.id : index')
    a('  %wave = index.assume %wave_raw [range(%wave_raw, 0, 2)] : index')
    a('  %lane_raw = kernel.subgroup.lane.id : index')
    a('  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index')
    for n in (0, 1, 2, 3, 4, 8, 15, 16, 32, 64, 128, 1023, 1024):
        a(f'  %c{n}x = index.constant {n} : index')
    for n in (1, 2, 4, 8, 16, 32):
        a(f'  %i{n} = scalar.constant {n} : i32')
    a('  %zero = index.constant 0 : offset')
    a('  %zf = scalar.constant 0.0 : f32')
    a('  %neg = scalar.constant -3.40282347e+38 : f32')
    a('  %ln2 = scalar.constant 0.6931471805599453 : f32')
    a(f'  %qscale = scalar.constant {SCALE} : f32')
    a('  %zero4 = vector.splatf 0.0 : vector<4xf32>')
    a('  %hd_base = index.mul %kh, %c3x : index')
    a('  %hd_v = index.add %hd_base, %wave : index')
    a('  %hd = index.assume %hd_v [range(%hd_v, 0, 23)] : index')
    a('  %kp_v = index.rem %lane, %c16x : index')
    a('  %kp = index.assume %kp_v [range(%kp_v, 0, 15)] : index')      # key slot in page (phase A)
    a('  %qs_v = index.div %lane, %c16x : index')
    a('  %qs = index.assume %qs_v [range(%qs_v, 0, 1)] : index')       # query parity (phase A)
    a('  %is_l0 = index.cmp eq, %lane, %c0x : index')
    # LDS: q [3 waves][NQ][128] f32, p [3][16 keys][NQ] f32, alpha [3][NQ] f32
    a(f'  %qlds_b = index.constant {3 * nq * 128 * 4} : offset')
    a('  %qlds = buffer.alloca<workgroup> align(16) %qlds_b : buffer')
    a(f'  %qv_l = buffer.view %qlds[%zero] : buffer -> view<3x{nq}x128xf32>')
    a(f'  %plds_b = index.constant {3 * 16 * nq * 4} : offset')
    a('  %plds = buffer.alloca<workgroup> align(16) %plds_b : buffer')
    a(f'  %pv_l = buffer.view %plds[%zero] : buffer -> view<3x16x{nq}xf32>')
    a(f'  %alds_b = index.constant {3 * nq * 4} : offset')
    a('  %alds = buffer.alloca<workgroup> align(16) %alds_b : buffer')
    a(f'  %av_l = buffer.view %alds[%zero] : buffer -> view<3x{nq}xf32>')
    a('  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)')
    a(f'  %cNQ = index.constant {nq} : index')
    a(f'  %len_cap = index.min %length, %cNQ : index')
    a('  %start_b = scalar.assume %start32 [range(%start32, 0, 1048575)] : i32')
    a('  %start = index.cast %start_b : i32 to index')
    a('  %has_far = index.cmp uge, %start, %c1024x : index')
    a('  %st_c = index.max %start, %c1023x : index')
    a('  %fb_s = index.sub %st_c, %c1023x : index')
    a('  %fb_v0 = index.assume %fb_s [range(%fb_s, 0, 1048575)] : index')
    a('  %fb_v = index.div %fb_v0, %c16x : index')
    a('  %fb0 = scf.select %has_far, %fb_v, %c0x : index')
    a('  %fb = index.assume %fb0 [range(%fb0, 0, 131072)] : index')
    # this split's page range of [0, fb)
    a('  %pgn0 = index.add %fb, %c64x : index')
    a('  %pgn = index.sub %pgn0, %c1x : index')
    a('  %pg_chunk = index.div %pgn, %c64x : index')
    a('  %pg0_r = index.mul %sp, %pg_chunk : index')
    a('  %pg0_u = index.min %pg0_r, %fb : index')
    a('  %pg0 = index.assume %pg0_u [range(%pg0_u, 0, 131072)] : index')
    a('  %pg1_r = index.add %pg0, %pg_chunk : index')
    a('  %pg1_u = index.min %pg1_r, %fb : index')
    a('  %pg1 = index.assume %pg1_u [range(%pg1_u, 0, 131072)] : index')
    a('  %has_pg = index.cmp ult, %pg0, %pg1 : index')
    if nq == 4:
        a('  %in_rng = index.cmp ule, %length, %c4x : index')
    else:
        a('  %in_rng = index.cmp ugt, %length, %c4x : index')
    a('  %act_r = scalar.andi %active, %in_rng : i1')
    a('  %run = scalar.andi %act_r, %has_pg : i1')
    a('  %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x64xf32>')
    a('  %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x64xf32>')
    a('  %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x64x32x4xf32>')
    # token index of each query (clamped to the span; writes are gated by j < len)
    a('  %len_m1 = index.sub %len_cap, %c1x : index')
    for j in range(nq):
        a(f'  %jc{j} = index.constant {j} : index')
        a(f'  %jj{j} = index.min %jc{j}, %len_m1 : index')
        a(f'  %tk{j}_v = index.add %first, %jj{j} : index')
        a(f'  %tk{j} = index.assume %tk{j}_v [range(%tk{j}_v, 0, 8191), lt(%tk{j}_v, %tokens)] : index')
        a(f'  %ok{j} = index.cmp ult, %jc{j}, %len_cap : index')
    a('  scf.if %run {')
    # load queries: lane owns dims 4l..4l+3 of each query; q view [tokens][24][32][4]
    a('    %qg = buffer.view %q_in[%zero] : buffer -> view<[%tokens]x24x32x4xf32>')
    a('    %qsc4 = vector.splat %qscale : vector<4xf32>')
    a('    %d4 = index.mul %lane, %c4x : index')
    a('    %d4b = index.assume %d4 [range(%d4, 0, 124)] : index')
    for j in range(nq):
        a(f'    %qr{j} = vector.load %qg[%tk{j}, %hd, %lane, %c0x] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>')
        a(f'    %qx{j} = vector.mulf %qr{j}, %qsc4 : vector<4xf32>')
        a(f'    vector.store %qx{j}, %qv_l[%wave, %jc{j}, %d4b] : vector<4xf32>, view<3x{nq}x128xf32>')
    a('    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    # page table and slot base
    a('    %brow = index.assume %row [range(%row, 0, 2147483646)] : index')
    a('    %rec_stride = index.constant 40 : offset')
    a('    %rec_off = index.scale %brow, %rec_stride : index, offset -> offset')
    a('    %recs = buffer.view %origins[%rec_off] : buffer -> view<5xi64>')
    a('    %map64 = view.load %recs[4] : view<5xi64> -> i64')
    a('    %map_b = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64')
    a('    %map_org = index.cast %map_b : i64 to offset')
    a('    %map = buffer.view %origins[%map_org] : buffer -> view<[%blocks]xi32>')
    a('    %slot_bytes = index.constant 2176 : offset')
    a('    %pool_bytes = index.scale %pool, %slot_bytes : index, offset -> offset')
    a('    %slot_base = index.scale %layer, %pool_bytes : index, offset -> offset')
    a('    %page_bytes = index.constant 34816 : offset')
    a('    %last_blk = index.sub %blocks, %c1x : index')
    # phase-A constant offsets for this lane: K row of key kp, head kh
    a('    %krow_i = index.mul %kp, %c1024x : index')
    a('    %kh128 = index.mul %kh, %c128x : index')
    a('    %krow_e = index.add %krow_i, %kh128 : index')
    a('    %krow_o = index.cast %krow_e : index to offset')
    a('    %c2o = index.constant 2 : offset')
    a('    %kp32 = index.mul %kp, %c32x : index')
    a('    %kh4 = index.mul %kh, %c4x : index')
    a('    %ksc_e = index.add %kp32, %kh4 : index')
    a('    %ksc_o0 = index.scale %ksc_e, %c2o : index, offset -> offset')
    a('    %c16384o = index.constant 16384 : offset')
    a('    %ksc_o = index.add %ksc_o0, %c16384o : offset')
    a('    %c17408o = index.constant 17408 : offset')
    # phase-C: lane's 4 dims of V for key p: p*1024 + kh*128 + 4*lane ; scale group lane/8
    a('    %vlane_e = index.add %kh128, %d4b : index')
    a('    %lg = index.div %lane, %c8x : index')
    a('    %vsc_e0 = index.add %kh4, %lg : index')
    # loop-carried state: per query j: m_j (uniform per parity group, but carried by all lanes for all j),
    # lsum_j (per-lane partial, only meaningful for the lane's parity queries), o_j (vector<4xf32>, phase C dims)
    carried = []
    init = []
    types = []
    for j in range(nq):
        carried += [f'%m{j}', f'%s{j}', f'%o{j}']
        init += ['%neg', '%zf', '%zero4']
        types += ['f32', 'f32', 'vector<4xf32>']
    args = ', '.join(f'{c}_in = {i} : {t}' for c, i, t in zip(carried, init, types))
    outs = ', '.join(f'{c}_out' for c in carried)
    a(f'    {outs} = scf.for %pg = [%pg0 to %pg1 step %c1x]({args}) -> ({", ".join(types)}) {{')
    a('      %pgb = index.assume %pg [range(%pg, 0, %last_blk), lt(%pg, %blocks)] : index')
    a('      %phys32 = view.load %map[%pgb] : view<[%blocks]xi32> -> i32')
    a('      %phys_b = scalar.assume %phys32 [range(%phys32, 0, 134217727)] : i32')
    a('      %phys = index.cast %phys_b : i32 to index')
    a('      %pg_off = index.scale %phys, %page_bytes : index, offset -> offset')
    a('      %kbase = index.add %slot_base, %pg_off : offset')
    # ---- phase A: K row (128 int8) + 4 scales
    a('      %krow_at = index.add %kbase, %krow_o : offset')
    a('      %kbytes = buffer.view %arena[%krow_at] : buffer -> view<128xi8>')
    a('      %ksc_at = index.add %kbase, %ksc_o : offset')
    a('      %kscv = buffer.view %arena[%ksc_at] : buffer -> view<4xf16>')
    for g in range(4):
        a(f'      %ks{g} = view.load %kscv[{g}] : view<4xf16> -> f16')
        a(f'      %ks{g}v = vector.splat %ks{g} : vector<8xf16>')
    # dequantized key as 16 x vector<8xf32>
    for c in range(16):
        g = c // 4
        a(f'      %kc{c} = vector.load %kbytes[%c{c*8}k] : view<128xi8> -> vector<8xi8>'.replace(f'%c{c*8}k', f'%kof{c}'))
    # (offset constants are emitted before the loop; see fixup below)
    for c in range(16):
        g = c // 4
        a(f'      %kh{c} = vector.sitofp %kc{c} : vector<8xi8> to vector<8xf16>')
        a(f'      %kd{c} = vector.mulf %kh{c}, %ks{g}v : vector<8xf16>')
        a(f'      %kf{c} = vector.extf %kd{c} : vector<8xf16> to vector<8xf32>')
    for i in range(per):
        jq = f'%jq{i}'
        a(f'      %jq{i}_v = index.add %qs, %c{2*i}x : index'.replace(f'%c{2*i}x', f'%cq{2*i}'))
        a(f'      %jq{i} = index.assume %jq{i}_v [range(%jq{i}_v, 0, {nq-1})] : index')
        acc = '%zf'
        for c in range(16):
            a(f'      %qq{i}_{c} = vector.load %qv_l[%wave, %jq{i}, %qo{c}] : view<3x{nq}x128xf32> -> vector<8xf32>')
            a(f'      %dt{i}_{c} = vector.dotf<reassoc|contract> %qq{i}_{c}, %kf{c}, {acc} : vector<8xf32>, vector<8xf32>, f32')
            acc = f'%dt{i}_{c}'
        a(f'      %sc{i} = scalar.addf {acc}, %zf : f32')
    # ---- phase B: per lane-query: page max over the 16 lanes of the parity group, online update
    for i in range(per):
        v = f'%sc{i}'
        for sh, nm in ((1, 'a'), (2, 'b'), (4, 'c'), (8, 'd')):
            a(f'      %mx{i}{nm}_s, %mx{i}{nm}_u = kernel.subgroup.shuffle<xor> {v}, %i{sh}, %i32 : f32, i32, i32')
            a(f'      %mx{i}{nm} = scalar.maxnumf {v}, %mx{i}{nm}_s : f32')
            v = f'%mx{i}{nm}'
        a(f'      %pmax{i} = scalar.addf {v}, %zf : f32')
    # each lane carries m for all queries; the lane's own parity queries update from pmax, others are
    # refreshed from LDS after phase B. Select the lane's current m for query jq_i.
    for i in range(per):
        # m for query jq_i from the carried values
        sel = '%neg'
        for j in range(nq):
            if j % 2 == 0 and True:
                pass
        # jq_i = qs + 2i: j = 2i (qs=0) or 2i+1 (qs=1)
        a(f'      %is_odd = index.cmp ne, %qs, %c0x : index') if i == 0 else None
        a(f'      %mo{i} = scf.select %is_odd, %m{2*i+1}_in, %m{2*i}_in : f32')
        a(f'      %so{i} = scf.select %is_odd, %s{2*i+1}_in, %s{2*i}_in : f32')
        a(f'      %mn{i} = scalar.maxnumf %mo{i}, %pmax{i} : f32')
        a(f'      %ad{i} = scalar.subf %mo{i}, %mn{i} : f32')
        a(f'      %al{i} = scalar.exp2f<afn> %ad{i} : f32')
        a(f'      %pd{i} = scalar.subf %sc{i}, %mn{i} : f32')
        a(f'      %pp{i} = scalar.exp2f<afn> %pd{i} : f32')
        a(f'      %ls{i} = scalar.fmaf %so{i}, %al{i}, %pp{i} : f32')
        a(f'      view.store %pp{i}, %pv_l[%wave, %kp, %jq{i}] : f32, view<3x16x{nq}xf32>')
    a('      %is_k0 = index.cmp eq, %kp, %c0x : index')
    a('      scf.if %is_k0 {')
    for i in range(per):
        a(f'        view.store %mn{i}, %av_l[%wave, %jq{i}] : f32, view<3x{nq}xf32>')
    a('      }')
    a('      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    # new m for every query (all lanes), alpha_j = exp2(m_old_j - m_new_j)
    for j in range(nq):
        a(f'      %mN{j} = view.load %av_l[%wave, %jc{j}] : view<3x{nq}xf32> -> f32')
        a(f'      %aD{j} = scalar.subf %m{j}_in, %mN{j} : f32')
        a(f'      %aL{j} = scalar.exp2f<afn> %aD{j} : f32')
        a(f'      %aL4_{j} = vector.splat %aL{j} : vector<4xf32>')
        a(f'      %oS{j} = vector.mulf %o{j}_in, %aL4_{j} : vector<4xf32>')
    # per-lane partial sums: only the lane's own parity queries change; others keep their value
    for j in range(nq):
        i = j // 2
        par = j % 2
        cond = '%is_odd' if par else '%is_even'
        if j == 0:
            a('      %true_c = scalar.constant true : i1')
            a('      %is_even = scalar.xori %is_odd, %true_c : i1')
        a(f'      %sN{j} = scf.select {cond}, %ls{i}, %s{j}_in : f32')
    # ---- phase C: o[j] += p[j, key] * v[key] over the 16 keys of the page
    a('      %vbase = index.add %kbase, %c17408o : offset')
    o_cur = [f'%oS{j}' for j in range(nq)]
    for p in range(16):
        a(f'      %vat{p} = index.add %vbase, %vro{p} : offset')
        a(f'      %vb{p} = buffer.view %arena[%vat{p}] : buffer -> view<4xi8>')
        a(f'      %vc{p} = vector.load %vb{p}[%c0x] : view<4xi8> -> vector<4xi8>')
        a(f'      %vsat{p} = index.add %vbase, %vso{p} : offset')
        a(f'      %vsv{p} = buffer.view %arena[%vsat{p}] : buffer -> view<1xf16>')
        a(f'      %vs{p} = view.load %vsv{p}[0] : view<1xf16> -> f16')
        a(f'      %vs4_{p} = vector.splat %vs{p} : vector<4xf16>')
        a(f'      %vh{p} = vector.sitofp %vc{p} : vector<4xi8> to vector<4xf16>')
        a(f'      %vd{p} = vector.mulf %vh{p}, %vs4_{p} : vector<4xf16>')
        a(f'      %vf{p} = vector.extf %vd{p} : vector<4xf16> to vector<4xf32>')
        a(f'      %pr{p} = vector.load %pv_l[%wave, %kpc{p}, %c0x] : view<3x16x{nq}xf32> -> vector<{nq}xf32>')
        for j in range(nq):
            a(f'      %pe{p}_{j} = vector.extract %pr{p}[%jc{j}] : vector<{nq}xf32> -> f32')
            a(f'      %pe4_{p}_{j} = vector.splat %pe{p}_{j} : vector<4xf32>')
            a(f'      %oa{p}_{j} = vector.fmaf %vf{p}, %pe4_{p}_{j}, {o_cur[j]} : vector<4xf32>')
            o_cur[j] = f'%oa{p}_{j}'
    a('      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    ys = []
    for j in range(nq):
        ys += [f'%mN{j}', f'%sN{j}', o_cur[j]]
    a(f'      scf.yield {", ".join(ys)} : {", ".join(types)}')
    a('    }')
    # ---- final: l_j = sum of the 16 lanes of query j's parity group; write partials
    a('    %is_odd_f = index.cmp ne, %qs, %c0x : index')
    for j in range(nq):
        par = j % 2
        v = f'%s{j}_out'
        for sh, nm in ((1, 'a'), (2, 'b'), (4, 'c'), (8, 'd')):
            a(f'    %ls{j}{nm}_s, %ls{j}{nm}_u = kernel.subgroup.shuffle<xor> {v}, %i{sh}, %i32 : f32, i32, i32')
            a(f'    %ls{j}{nm} = scalar.addf {v}, %ls{j}{nm}_s : f32')
            v = f'%ls{j}{nm}'
        # value lives in lanes of parity par (lanes 0-15 for even, 16-31 for odd): take it from lane par*16
        a(f'    %lt{j}_s, %lt{j}_u = kernel.subgroup.shuffle<xor> {v}, %i16, %i32 : f32, i32, i32'
          if par else f'    %lt{j}_s = scalar.addf {v}, %zf : f32')
        a(f'    %lt{j} = scalar.addf %lt{j}_s, %zf : f32')
        a(f'    %mln{j} = scalar.mulf %m{j}_out, %ln2 : f32')
        a(f'    scf.if %ok{j} {{')
        a(f'      vector.store %o{j}_out, %po_v[%tk{j}, %hd, %sp, %lane, %c0x] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>')
        a('      scf.if %is_l0 {')
        a(f'        view.store %mln{j}, %pm_v[%tk{j}, %hd, %sp] : f32, view<[%tokens]x24x64xf32>')
        a(f'        view.store %lt{j}, %pl_v[%tk{j}, %hd, %sp] : f32, view<[%tokens]x24x64xf32>')
        a('      }')
        a('    }')
    a('  } else {')
    a('    scf.if %act_r {')
    for j in range(nq):
        a(f'      scf.if %ok{j} {{')
        a(f'        vector.store %zero4, %po_v[%tk{j}, %hd, %sp, %lane, %c0x] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>')
        a('        scf.if %is_l0 {')
        a(f'          view.store %neg, %pm_v[%tk{j}, %hd, %sp] : f32, view<[%tokens]x24x64xf32>')
        a(f'          view.store %zf, %pl_v[%tk{j}, %hd, %sp] : f32, view<[%tokens]x24x64xf32>')
        a('        }')
        a('      }')
    a('    }')
    a('  }')
    a('  kernel.return')
    a('}')
    text = '\n'.join(x for x in L if x is not None)
    # constants used inside the loop, emitted once before scf.if %run
    consts = []
    for c in range(16):
        consts.append(f'  %kof{c} = index.constant {c * 8} : index')
        consts.append(f'  %qo{c} = index.constant {c * 8} : index')
    for i in range(per):
        consts.append(f'  %cq{2*i} = index.constant {2*i} : index')
    for p in range(16):
        consts.append(f'  %kpc{p} = index.constant {p} : index')
    text = text.replace('  scf.if %run {', '\n'.join(consts) + '\n  scf.if %run {', 1)
    # per-key V offsets need runtime pieces (kh, lane): emitted right after their inputs exist
    vo = []
    for p in range(16):
        vo.append(f'    %vre{p} = index.add %vlane_e, %c{p}k1024 : index'.replace(f'%c{p}k1024', f'%k1024_{p}'))
        vo.append(f'    %vro{p} = index.cast %vre{p} : index to offset')
        vo.append(f'    %vse{p} = index.add %vsc_e0, %k32_{p} : index')
        vo.append(f'    %vso0_{p} = index.scale %vse{p}, %c2o : index, offset -> offset')
        vo.append(f'    %vso{p} = index.add %vso0_{p}, %c16384o : offset')
    kc = []
    for p in range(16):
        kc.append(f'  %k1024_{p} = index.constant {p * 1024} : index')
        kc.append(f'  %k32_{p} = index.constant {p * 32} : index')
    text = text.replace('  scf.if %run {', '\n'.join(kc) + '\n  scf.if %run {', 1)
    anchor = '    %vsc_e0 = index.add %kh4, %lg : index\n'
    text = text.replace(anchor, anchor + '\n'.join(vo) + '\n', 1)
    return text


MERGE = '''kernel.def export("g_ink_attn_far_merge") @g_ink_attn_far_merge(%tokens: index) {
  %c1 = index.constant 1 : index
  %cQH = index.constant 24 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%tokens, %cQH, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %pm: buffer, %pl: buffer, %po: buffer, %fm: buffer, %fl: buffer, %fo: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %hd_id = kernel.workgroup.id<y> : index
  %hd = index.assume %hd_id [range(%hd_id, 0, 23)] : index
  %sp_raw = kernel.workitem.id<x> : index
  %sp = index.assume %sp_raw [range(%sp_raw, 0, 63)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c0_i32 = scalar.constant 0 : i32
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %iv[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {
    %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x64xf32>
    %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x64xf32>
    %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x64x32x4xf32>
    %fm_v = buffer.view %fm[%zero] : buffer -> view<[%tokens]x24x64xf32>
    %fl_v = buffer.view %fl[%zero] : buffer -> view<[%tokens]x24x64xf32>
    %fo_v = buffer.view %fo[%zero] : buffer -> view<[%tokens]x24x64x32x4xf32>
    %m1 = view.load %pm_v[%tok, %hd, %sp] : view<[%tokens]x24x64xf32> -> f32
    %m2 = view.load %fm_v[%tok, %hd, %sp] : view<[%tokens]x24x64xf32> -> f32
    %l1 = view.load %pl_v[%tok, %hd, %sp] : view<[%tokens]x24x64xf32> -> f32
    %l2 = view.load %fl_v[%tok, %hd, %sp] : view<[%tokens]x24x64xf32> -> f32
    %far = scalar.cmpf ogt, %l2, %zf_m : f32
    scf.if %far {
      %m = scalar.maxnumf %m1, %m2 : f32
      %d1 = scalar.subf %m1, %m : f32
      %d2 = scalar.subf %m2, %m : f32
      %a1 = scalar.expf<afn> %d1 : f32
      %a2 = scalar.expf<afn> %d2 : f32
      %la = scalar.mulf %l1, %a1 : f32
      %l = scalar.fmaf %l2, %a2, %la : f32
      view.store %m, %pm_v[%tok, %hd, %sp] : f32, view<[%tokens]x24x64xf32>
      view.store %l, %pl_v[%tok, %hd, %sp] : f32, view<[%tokens]x24x64xf32>
      %a14 = vector.splat %a1 : vector<4xf32>
      %a24 = vector.splat %a2 : vector<4xf32>
      scf.for %d = [%c0 to %c32 step %c1] {
        %db = index.assume %d [range(%d, 0, 31)] : index
        %o1 = vector.load %po_v[%tok, %hd, %sp, %db, %c0] : view<[%tokens]x24x64x32x4xf32> -> vector<4xf32>
        %o2 = vector.load %fo_v[%tok, %hd, %sp, %db, %c0] : view<[%tokens]x24x64x32x4xf32> -> vector<4xf32>
        %oa = vector.mulf %o1, %a14 : vector<4xf32>
        %o = vector.fmaf %o2, %a24, %oa : vector<4xf32>
        vector.store %o, %po_v[%tok, %hd, %sp, %db, %c0] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>
      }
    }
  }
  kernel.return
}
'''.replace('%zf : f32\n    scf.if %far', '%zf_m : f32\n    scf.if %far').replace(
    '  %c0_i32 = scalar.constant 0 : i32\n  %iv', '  %c0_i32 = scalar.constant 0 : i32\n  %zf_m = scalar.constant 0.0 : f32\n  %iv')


if __name__ == '__main__':
    import sys
    print(far_kernel(int(sys.argv[1]) if len(sys.argv) > 1 else 8))
