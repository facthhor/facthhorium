"""Far-key attention v2 (latency-oriented rewrite of far_attn.py; same launch ABI, same outputs).

v1 (far_attn.py) ran at ~64 GB/s on gfx1151 (1.11 ms per layer at 32K, profiled 2026-12-01): every page was a
serial chain map -> K -> workgroup barrier -> V -> workgroup barrier with ~53 small loads per lane, and the three
waves of a workgroup waited for each other. v2 keeps v1's math and grid ([spans, 8 kv heads, 64 splits], one wave
per q head of the kv head's group of 3) and changes the schedule:

  - waves are independent: all shared memory is per wave, synchronised with subgroup-scope barriers only;
  - software prefetch: page pg+1's K/V bytes and scales are loaded while page pg is computed (loop-carried,
    unconditional: the last page loads itself again), and the page-table entry is read two pages ahead;
  - wider loads: K row as 8 x 16 B, K and V scales as one 8 B load each, V as 8 B per lane per key
    (phase C: lane = 8 dims x one of two 8-key groups), 18 loads per lane per page instead of ~53;
  - K is dequantized per 16-dim chunk (no 128-float key in registers).
Numerics as v1: K/V code (int8 -> f16) * f16 scale in f16, then f32; scores scaled q (log2 domain), exp2 online
softmax; partials m (ln units), l, o (unnormalised). Only the f32 summation order of o differs (two key groups).

Q8 layout per global slot: pages of 34816 B = K [16 pos][8 kh][128] int8 + K scales [16][8][4] f16, then V the same
at +17408; slot base = layer * pool * 2176, page base = phys * 34816.
"""

SCALE = '0.12751743082459868'   # log2(e) / sqrt(128), as the span readers


def far_kernel2(nq, name=None):
    assert nq in (4, 8)
    per = nq // 2                       # phase A: queries per lane (parity qs, qs+2, ...)
    name = name or f'g_ink_attn_far{nq}'
    L = []
    a = L.append
    a(f'kernel.def export("{name}") @{name}(%spans: index) {{')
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
    for n in (0, 1, 2, 4, 8, 16, 32):
        a(f'  %i{n} = scalar.constant {n} : i32')
    a('  %zero = index.constant 0 : offset')
    a('  %zf = scalar.constant 0.0 : f32')
    a('  %neg = scalar.constant -3.40282347e+38 : f32')
    a('  %ln2 = scalar.constant 0.6931471805599453 : f32')
    a(f'  %qscale = scalar.constant {SCALE} : f32')
    a('  %zero4 = vector.splatf 0.0 : vector<4xf32>')
    a('  %zero8 = vector.splatf 0.0 : vector<8xf32>')
    a('  %hd_base = index.mul %kh, %c3x : index')
    a('  %hd_v = index.add %hd_base, %wave : index')
    a('  %hd = index.assume %hd_v [range(%hd_v, 0, 23)] : index')
    a('  %kp_v = index.rem %lane, %c16x : index')
    a('  %kp = index.assume %kp_v [range(%kp_v, 0, 15)] : index')      # phase A key slot; phase C 8-dim column
    a('  %qs_v = index.div %lane, %c16x : index')
    a('  %qs = index.assume %qs_v [range(%qs_v, 0, 1)] : index')       # phase A query parity; phase C key group
    a('  %is_l0 = index.cmp eq, %lane, %c0x : index')
    a('  %is_odd = index.cmp ne, %qs, %c0x : index')
    a('  %true_c = scalar.constant true : i1')
    a('  %is_even = scalar.xori %is_odd, %true_c : i1')
    # per-wave shared memory: q [3][NQ][128] f32, p [3][16 keys][NQ] f32, V scales [3][16 keys][4] f16
    a(f'  %qlds_b = index.constant {3 * nq * 128 * 4} : offset')
    a('  %qlds = buffer.alloca<workgroup> align(16) %qlds_b : buffer')
    a(f'  %qv_l = buffer.view %qlds[%zero] : buffer -> view<3x{nq}x128xf32>')
    a(f'  %plds_b = index.constant {3 * 16 * nq * 4} : offset')
    a('  %plds = buffer.alloca<workgroup> align(16) %plds_b : buffer')
    a(f'  %pv_l = buffer.view %plds[%zero] : buffer -> view<3x16x{nq}xf32>')
    a(f'  %slds_b = index.constant {3 * 16 * 4 * 2} : offset')
    a('  %slds = buffer.alloca<workgroup> align(16) %slds_b : buffer')
    a('  %sv_l = buffer.view %slds[%zero] : buffer -> view<3x16x4xf16>')
    a('  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)')
    a(f'  %cNQ = index.constant {nq} : index')
    a('  %len_cap = index.min %length, %cNQ : index')
    a('  %start_b = scalar.assume %start32 [range(%start32, 0, 1048575)] : i32')
    a('  %start = index.cast %start_b : i32 to index')
    a('  %has_far = index.cmp uge, %start, %c1024x : index')
    a('  %st_c = index.max %start, %c1023x : index')
    a('  %fb_s = index.sub %st_c, %c1023x : index')
    a('  %fb_v0 = index.assume %fb_s [range(%fb_s, 0, 1048575)] : index')
    a('  %fb_v = index.div %fb_v0, %c16x : index')
    a('  %fb0 = scf.select %has_far, %fb_v, %c0x : index')
    a('  %fb = index.assume %fb0 [range(%fb0, 0, 131072)] : index')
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
    a('  %in_rng = index.cmp ' + ('ule' if nq == 4 else 'ugt') + ', %length, %c4x : index')
    a('  %act_r = scalar.andi %active, %in_rng : i1')
    a('  %run = scalar.andi %act_r, %has_pg : i1')
    a('  %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x64xf32>')
    a('  %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x64xf32>')
    a('  %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x64x32x4xf32>')
    a('  %len_m1 = index.sub %len_cap, %c1x : index')
    for j in range(nq):
        a(f'  %jc{j} = index.constant {j} : index')
        a(f'  %jj{j} = index.min %jc{j}, %len_m1 : index')
        a(f'  %tk{j}_v = index.add %first, %jj{j} : index')
        a(f'  %tk{j} = index.assume %tk{j}_v [range(%tk{j}_v, 0, 8191), lt(%tk{j}_v, %tokens)] : index')
        a(f'  %ok{j} = index.cmp ult, %jc{j}, %len_cap : index')
    for c in range(16):
        a(f'  %qo{c} = index.constant {c * 8} : index')
    for i in range(per):
        a(f'  %cq{2 * i} = index.constant {2 * i} : index')
    for i in range(8):
        a(f'  %ki{i} = index.constant {i} : index')
    a('  scf.if %run {')
    # ---- queries to this wave's LDS (lane owns dims 4l..4l+3 of each query)
    a('    %qg = buffer.view %q_in[%zero] : buffer -> view<[%tokens]x24x32x4xf32>')
    a('    %qsc4 = vector.splat %qscale : vector<4xf32>')
    a('    %d4 = index.mul %lane, %c4x : index')
    a('    %d4b = index.assume %d4 [range(%d4, 0, 124)] : index')
    for j in range(nq):
        a(f'    %qr{j} = vector.load %qg[%tk{j}, %hd, %lane, %c0x] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>')
        a(f'    %qx{j} = vector.mulf %qr{j}, %qsc4 : vector<4xf32>')
        a(f'    vector.store %qx{j}, %qv_l[%wave, %jc{j}, %d4b] : vector<4xf32>, view<3x{nq}x128xf32>')
    a('    kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)')
    # ---- page table, slot base, per-lane byte offsets inside a page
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
    a('    %pg_last = index.sub %pg1, %c1x : index')
    a('    %c2o = index.constant 2 : offset')
    a('    %kh128 = index.mul %kh, %c128x : index')
    a('    %kh4 = index.mul %kh, %c4x : index')
    # phase A: K row of key kp (128 B) and its 4 K scales; V scales of key kp
    a('    %krow_i = index.mul %kp, %c1024x : index')
    a('    %krow_e = index.add %krow_i, %kh128 : index')
    a('    %krow_o = index.cast %krow_e : index to offset')
    a('    %kp32 = index.mul %kp, %c32x : index')
    a('    %ksc_e = index.add %kp32, %kh4 : index')
    a('    %ksc_o0 = index.scale %ksc_e, %c2o : index, offset -> offset')
    a('    %c16384o = index.constant 16384 : offset')
    a('    %ksc_o = index.add %ksc_o0, %c16384o : offset')
    a('    %c33792o = index.constant 33792 : offset')
    a('    %vsc_o = index.add %ksc_o0, %c33792o : offset')
    # phase C: lane = 8 dims (column kp) x key group qs (keys 8*qs .. 8*qs+7); V scale group of the lane
    a('    %c17408o = index.constant 17408 : offset')
    a('    %d8 = index.mul %kp, %c8x : index')
    a('    %vcol_e = index.add %kh128, %d8 : index')
    a('    %kg8 = index.mul %qs, %c8x : index')
    a('    %vg_v = index.div %kp, %c4x : index')
    a('    %vg = index.assume %vg_v [range(%vg_v, 0, 3)] : index')
    for i in range(8):
        a(f'    %vk{i}_v = index.add %kg8, %ki{i} : index')
        a(f'    %vk{i} = index.assume %vk{i}_v [range(%vk{i}_v, 0, 15)] : index')
        a(f'    %vr{i}_i = index.mul %vk{i}, %c1024x : index')
        a(f'    %vr{i}_e = index.add %vr{i}_i, %vcol_e : index')
        a(f'    %vr{i}_c = index.cast %vr{i}_e : index to offset')
        a(f'    %vro{i} = index.add %vr{i}_c, %c17408o : offset')
    raw_types = ['vector<16xi8>'] * 8 + ['vector<4xf16>', 'vector<4xf16>'] + ['vector<8xi8>'] * 8

    def load_page(ind, phys32, sfx):
        """Loads of one page for this lane; returns the 18 value names (types raw_types)."""
        o = []
        b = ind
        o.append(f'{b}%phb{sfx} = scalar.assume {phys32} [range({phys32}, 0, 134217727)] : i32')
        o.append(f'{b}%phi{sfx} = index.cast %phb{sfx} : i32 to index')
        o.append(f'{b}%pgo{sfx} = index.scale %phi{sfx}, %page_bytes : index, offset -> offset')
        o.append(f'{b}%kb{sfx} = index.add %slot_base, %pgo{sfx} : offset')
        o.append(f'{b}%kra{sfx} = index.add %kb{sfx}, %krow_o : offset')
        o.append(f'{b}%krv{sfx} = buffer.view %arena[%kra{sfx}] : buffer -> view<128xi8>')
        names = []
        for c in range(8):
            o.append(f'{b}%rk{c}{sfx} = vector.load %krv{sfx}[%kc16_{c}] : view<128xi8> -> vector<16xi8>')
            names.append(f'%rk{c}{sfx}')
        o.append(f'{b}%ksa{sfx} = index.add %kb{sfx}, %ksc_o : offset')
        o.append(f'{b}%ksv{sfx} = buffer.view %arena[%ksa{sfx}] : buffer -> view<4xf16>')
        o.append(f'{b}%rks{sfx} = vector.load %ksv{sfx}[%c0x] : view<4xf16> -> vector<4xf16>')
        o.append(f'{b}%vsa{sfx} = index.add %kb{sfx}, %vsc_o : offset')
        o.append(f'{b}%vsv{sfx} = buffer.view %arena[%vsa{sfx}] : buffer -> view<4xf16>')
        o.append(f'{b}%rvs{sfx} = vector.load %vsv{sfx}[%c0x] : view<4xf16> -> vector<4xf16>')
        names += [f'%rks{sfx}', f'%rvs{sfx}']
        for i in range(8):
            o.append(f'{b}%vra{i}{sfx} = index.add %kb{sfx}, %vro{i} : offset')
            o.append(f'{b}%vrv{i}{sfx} = buffer.view %arena[%vra{i}{sfx}] : buffer -> view<8xi8>')
            o.append(f'{b}%rv{i}{sfx} = vector.load %vrv{i}{sfx}[%c0x] : view<8xi8> -> vector<8xi8>')
            names.append(f'%rv{i}{sfx}')
        return o, names

    for c in range(8):
        a(f'    %kc16_{c} = index.constant {16 * c} : index')
    # ---- prologue: page pg0's data, page-table entry of pg0 + 1
    a('    %pg0b = index.assume %pg0 [range(%pg0, 0, %last_blk), lt(%pg0, %blocks)] : index')
    a('    %ph0 = view.load %map[%pg0b] : view<[%blocks]xi32> -> i32')
    lines, raw0 = load_page('    ', '%ph0', '_p')
    L.extend(lines)
    a('    %pgn1_r = index.add %pg0, %c1x : index')
    a('    %pgn1_u = index.min %pgn1_r, %pg_last : index')
    a('    %pgn1 = index.assume %pgn1_u [range(%pgn1_u, 0, %last_blk), lt(%pgn1_u, %blocks)] : index')
    a('    %phn0 = view.load %map[%pgn1] : view<[%blocks]xi32> -> i32')
    # ---- loop: carried m_j, s_j (lane partial), o_j (vector<8xf32>: 8 dims x this lane's key group), raw page, next phys
    carried, init, types = [], [], []
    for j in range(nq):
        carried += [f'%m{j}', f'%s{j}', f'%o{j}']
        init += ['%neg', '%zf', '%zero8']
        types += ['f32', 'f32', 'vector<8xf32>']
    rnames = [f'%cr{k}' for k in range(len(raw_types))]
    carried += rnames + ['%phn']
    init += raw0 + ['%phn0']
    types += raw_types + ['i32']
    args = ', '.join(f'{c}_in = {i} : {t}' for c, i, t in zip(carried, init, types))
    outs = ', '.join(f'{c}_out' for c in carried)
    a(f'    {outs} = scf.for %pg = [%pg0 to %pg1 step %c1x]({args}) -> ({", ".join(types)}) {{')
    cur = [f'{n}_in' for n in rnames]
    # prefetch page pg + 1 (uniform branch), page-table entry of pg + 2
    # unconditional: on the last page this reloads it (page-table index is clamped); a scf.if here makes the
    # join wait for every load (s_waitcnt vmcnt(0) before the compute), which defeats the prefetch
    lines, nxt = load_page('      ', '%phn_in', '_n')
    L.extend(lines)
    a('      %pgp2_r = index.add %pg, %c2x : index')
    a('      %pgp2_u = index.min %pgp2_r, %pg_last : index')
    a('      %pgp2 = index.assume %pgp2_u [range(%pgp2_u, 0, %last_blk), lt(%pgp2_u, %blocks)] : index')
    a('      %phnn = view.load %map[%pgp2] : view<[%blocks]xi32> -> i32')
    # ---- phase A: scores of key kp for this lane's queries, K dequantized per 16-dim chunk
    rk = cur[0:8]
    rks, rvs = cur[8], cur[9]
    rv = cur[10:18]
    for g in range(4):
        a(f'      %ks{g} = vector.extract {rks}[%c{g}x] : vector<4xf16> -> f16'.replace('%c3x]', '%c3x]'))
        a(f'      %ks{g}v = vector.splat %ks{g} : vector<16xf16>')
    for i in range(per):
        a(f'      %jq{i}_v = index.add %qs, %cq{2 * i} : index')
        a(f'      %jq{i} = index.assume %jq{i}_v [range(%jq{i}_v, 0, {nq - 1})] : index')
    acc = ['%zf'] * per
    for c in range(8):
        g = c // 2
        a(f'      %kx{c} = vector.sitofp {rk[c]} : vector<16xi8> to vector<16xf16>')
        a(f'      %kd{c} = vector.mulf %kx{c}, %ks{g}v : vector<16xf16>')
        a(f'      %kf{c} = vector.extf %kd{c} : vector<16xf16> to vector<16xf32>')
        a(f'      %kl{c} = vector.slice %kf{c}[0] : vector<16xf32> -> vector<8xf32>')
        a(f'      %ku{c} = vector.slice %kf{c}[8] : vector<16xf32> -> vector<8xf32>')
        for i in range(per):
            for h, part in ((0, 'kl'), (1, 'ku')):
                q8 = 2 * c + h
                a(f'      %qq{i}_{q8} = vector.load %qv_l[%wave, %jq{i}, %qo{q8}] : view<3x{nq}x128xf32> -> vector<8xf32>')
                a(f'      %dt{i}_{q8} = vector.dotf<reassoc|contract> %qq{i}_{q8}, %{part}{c}, {acc[i]} : vector<8xf32>, vector<8xf32>, f32')
                acc[i] = f'%dt{i}_{q8}'
    for i in range(per):
        a(f'      %sc{i} = scalar.addf {acc[i]}, %zf : f32')
    # ---- phase B: page max per query over the 16 lanes of its parity, online update, p to LDS
    for i in range(per):
        v = f'%sc{i}'
        for sh, nm in ((1, 'a'), (2, 'b'), (4, 'c'), (8, 'd')):
            a(f'      %mx{i}{nm}_s, %mx{i}{nm}_u = kernel.subgroup.shuffle<xor> {v}, %i{sh}, %i32 : f32, i32, i32')
            a(f'      %mx{i}{nm} = scalar.maxnumf {v}, %mx{i}{nm}_s : f32')
            v = f'%mx{i}{nm}'
        a(f'      %mo{i} = scf.select %is_odd, %m{2 * i + 1}_in, %m{2 * i}_in : f32')
        a(f'      %so{i} = scf.select %is_odd, %s{2 * i + 1}_in, %s{2 * i}_in : f32')
        a(f'      %mn{i} = scalar.maxnumf %mo{i}, {v} : f32')
        a(f'      %ad{i} = scalar.subf %mo{i}, %mn{i} : f32')
        a(f'      %al{i} = scalar.exp2f<afn> %ad{i} : f32')
        a(f'      %pd{i} = scalar.subf %sc{i}, %mn{i} : f32')
        a(f'      %pp{i} = scalar.exp2f<afn> %pd{i} : f32')
        a(f'      %ls{i} = scalar.fmaf %so{i}, %al{i}, %pp{i} : f32')
        a(f'      view.store %pp{i}, %pv_l[%wave, %kp, %jq{i}] : f32, view<3x16x{nq}xf32>')
    a(f'      vector.store {rvs}, %sv_l[%wave, %kp, %c0x] : vector<4xf16>, view<3x16x4xf16>')
    # new m of every query for every lane: lane 0 holds the even queries' value, lane 16 the odd ones'
    for j in range(nq):
        i, par = j // 2, j % 2
        a(f'      %mN{j} = kernel.subgroup.broadcast %mn{i} from %i{16 * par} : f32, i32')
        a(f'      %aD{j} = scalar.subf %m{j}_in, %mN{j} : f32')
        a(f'      %aL{j} = scalar.exp2f<afn> %aD{j} : f32')
        a(f'      %aL8_{j} = vector.splat %aL{j} : vector<8xf32>')
        a(f'      %oS{j} = vector.mulf %o{j}_in, %aL8_{j} : vector<8xf32>')
        cond = '%is_odd' if par else '%is_even'
        a(f'      %sN{j} = scf.select {cond}, %ls{i}, %s{j}_in : f32')
    a('      kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)')
    # ---- phase C: o[j] += p[j, key] * v[key] over this lane's 8 keys, 8 dims
    o_cur = [f'%oS{j}' for j in range(nq)]
    for i in range(8):
        a(f'      %vs{i} = view.load %sv_l[%wave, %vk{i}, %vg] : view<3x16x4xf16> -> f16')
        a(f'      %vs8_{i} = vector.splat %vs{i} : vector<8xf16>')
        a(f'      %vh{i} = vector.sitofp {rv[i]} : vector<8xi8> to vector<8xf16>')
        a(f'      %vd{i} = vector.mulf %vh{i}, %vs8_{i} : vector<8xf16>')
        a(f'      %vf{i} = vector.extf %vd{i} : vector<8xf16> to vector<8xf32>')
        a(f'      %pr{i} = vector.load %pv_l[%wave, %vk{i}, %c0x] : view<3x16x{nq}xf32> -> vector<{nq}xf32>')
        for j in range(nq):
            a(f'      %pe{i}_{j} = vector.extract %pr{i}[%jc{j}] : vector<{nq}xf32> -> f32')
            a(f'      %pe8_{i}_{j} = vector.splat %pe{i}_{j} : vector<8xf32>')
            a(f'      %oa{i}_{j} = vector.fmaf %vf{i}, %pe8_{i}_{j}, {o_cur[j]} : vector<8xf32>')
            o_cur[j] = f'%oa{i}_{j}'
    a('      kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)')
    ys = []
    for j in range(nq):
        ys += [f'%mN{j}', f'%sN{j}', o_cur[j]]
    ys += nxt + ['%phnn']
    a(f'      scf.yield {", ".join(ys)} : {", ".join(types)}')
    a('    }')
    # ---- final: l_j over the 16 lanes of query j's parity; o_j = both key groups; write partials
    for j in range(nq):
        par = j % 2
        v = f'%s{j}_out'
        for sh, nm in ((1, 'a'), (2, 'b'), (4, 'c'), (8, 'd')):
            a(f'    %ls{j}{nm}_s, %ls{j}{nm}_u = kernel.subgroup.shuffle<xor> {v}, %i{sh}, %i32 : f32, i32, i32')
            a(f'    %ls{j}{nm} = scalar.addf {v}, %ls{j}{nm}_s : f32')
            v = f'%ls{j}{nm}'
        if par:
            a(f'    %lt{j}, %lt{j}_u = kernel.subgroup.shuffle<xor> {v}, %i16, %i32 : f32, i32, i32')
        else:
            a(f'    %lt{j} = scalar.addf {v}, %zf : f32')
        a(f'    %mln{j} = scalar.mulf %m{j}_out, %ln2 : f32')
        # lane (column kp, group qs) keeps dims 8kp + 4qs .. +3: own half + the partner's (lane ^ 16) same half
        a(f'    %oL{j} = vector.slice %o{j}_out[0] : vector<8xf32> -> vector<4xf32>')
        a(f'    %oH{j} = vector.slice %o{j}_out[4] : vector<8xf32> -> vector<4xf32>')
        a(f'    %keep{j} = scf.select %is_odd, %oH{j}, %oL{j} : vector<4xf32>')
        a(f'    %send{j} = scf.select %is_odd, %oL{j}, %oH{j} : vector<4xf32>')
        parts = []
        for e in range(4):
            a(f'    %se{j}_{e} = vector.extract %send{j}[%c{e}x] : vector<4xf32> -> f32'.replace('%c3x', '%c3x'))
            a(f'    %re{j}_{e}, %re{j}_{e}_u = kernel.subgroup.shuffle<xor> %se{j}_{e}, %i16, %i32 : f32, i32, i32')
            parts.append(f'%re{j}_{e}')
        a(f'    %rcv{j} = vector.from_elements {", ".join(parts)} : vector<4xf32>')
        a(f'    %ot{j} = vector.addf %keep{j}, %rcv{j} : vector<4xf32>')
    a('    %c2l = index.mul %kp, %c2x : index')
    a('    %ocol_v = index.add %c2l, %qs : index')
    a('    %ocol = index.assume %ocol_v [range(%ocol_v, 0, 31)] : index')
    for j in range(nq):
        a(f'    scf.if %ok{j} {{')
        a(f'      vector.store %ot{j}, %po_v[%tk{j}, %hd, %sp, %ocol, %c0x] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>')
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
    return '\n'.join(L)


def merge2(name='g_ink_attn_far_merge'):
    """Log-sum-exp merge of far partials into the near ones: one lane per (split, 4 dims) instead of a
    32-step loop per split lane. Grid [tokens, 24 heads, 8 split groups], 256 lanes = 8 splits x 32 columns;
    one split is one wave32, so its lanes read m/l before lane 0 rewrites them (program order, no barrier)."""
    return f'''kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %cQH = index.constant 24 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %cQH, %c8) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %pm: buffer, %pl: buffer, %po: buffer, %fm: buffer, %fl: buffer, %fo: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %hd_id = kernel.workgroup.id<y> : index
  %hd = index.assume %hd_id [range(%hd_id, 0, 23)] : index
  %sg_id = kernel.workgroup.id<z> : index
  %sg = index.assume %sg_id [range(%sg_id, 0, 7)] : index
  %wi_raw = kernel.workitem.id<x> : index
  %wi = index.assume %wi_raw [range(%wi_raw, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %c0_i32 = scalar.constant 0 : i32
  %zf_m = scalar.constant 0.0 : f32
  %sl_v = index.div %wi, %c32 : index
  %sl = index.assume %sl_v [range(%sl_v, 0, 7)] : index
  %col_v = index.rem %wi, %c32 : index
  %col = index.assume %col_v [range(%col_v, 0, 31)] : index
  %sg8 = index.mul %sg, %c8 : index
  %sp_v = index.add %sg8, %sl : index
  %sp = index.assume %sp_v [range(%sp_v, 0, 63)] : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %iv[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {{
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
    scf.if %far {{
      %m = scalar.maxnumf %m1, %m2 : f32
      %d1 = scalar.subf %m1, %m : f32
      %d2 = scalar.subf %m2, %m : f32
      %a1 = scalar.expf<afn> %d1 : f32
      %a2 = scalar.expf<afn> %d2 : f32
      %o1 = vector.load %po_v[%tok, %hd, %sp, %col, %c0] : view<[%tokens]x24x64x32x4xf32> -> vector<4xf32>
      %o2 = vector.load %fo_v[%tok, %hd, %sp, %col, %c0] : view<[%tokens]x24x64x32x4xf32> -> vector<4xf32>
      %a14 = vector.splat %a1 : vector<4xf32>
      %a24 = vector.splat %a2 : vector<4xf32>
      %oa = vector.mulf %o1, %a14 : vector<4xf32>
      %o = vector.fmaf %o2, %a24, %oa : vector<4xf32>
      vector.store %o, %po_v[%tok, %hd, %sp, %col, %c0] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>
      %is_c0 = index.cmp eq, %col, %c0 : index
      scf.if %is_c0 {{
        %la = scalar.mulf %l1, %a1 : f32
        %l = scalar.fmaf %l2, %a2, %la : f32
        view.store %m, %pm_v[%tok, %hd, %sp] : f32, view<[%tokens]x24x64xf32>
        view.store %l, %pl_v[%tok, %hd, %sp] : f32, view<[%tokens]x24x64xf32>
      }}
    }}
  }}
  kernel.return
}}
'''


if __name__ == '__main__':
    import sys
    print(far_kernel2(int(sys.argv[1]) if len(sys.argv) > 1 else 4))
