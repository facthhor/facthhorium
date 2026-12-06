"""Confidence-cut verify for the DFlash2 package (post-processes a tools/dflash2.py package).

Usage: python tools/dflash2_fast.py SRC_PACKAGE OUT_PACKAGE [--theta-a 0.30] [--theta-b 0.0]
                                     [--cap4 0] [--no-cut] [--no-skip]

1. g_df2_select also computes the chosen candidate's probability over its 16 candidates (softmax of
   the soft-capped selector scores) and keeps the running product per span. When the product falls
   below theta(pos) = A + B * pos / 65536 at draft k (or k + 1 rows would pass the row cap), the
   span's length in the epoch plan becomes k: verify sees rows 0..k-1 live, the rest dead. The
   plan copy lives in the epoch metadata buffer, which verify reads; the host rewrites it next epoch.
   Verify already derives everything from the span length (g_token_info live flags, span attention
   readers, g_spec_rows, g_spec_accept), so a shorter span is an exact shorter verify.
2. In llm_verify only (not advance/prefill), the MoE router writes expert id -1 for dead tokens and
   the expert matvecs (NVFP4 gate-up/down, Q5_K gate-up, Q8_0 down; for UD-IQ4_XS also Q4_K and IQ4_XS
   gate-up, Q5_0 and IQ4_NL down) skip id -1 assignments: dead
   rows read no expert weights. The span-capped combine never reads dead rows.
--cap4 P: from position P on, at most 4 rows (one span_q4 chunk). 0 = no cap.
"""
import argparse, re, shutil, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from pathlib import Path


def kernel_span(s, name):
    a = s.index(f'kernel.def export("{name}")')
    b = s.index('\n}\n', a) + 3
    return a, b


def command_span(s, name):
    a = s.index(f'command.def public target(@device) @{name}(')
    b = s.index('\n}\n', a) + 3
    return a, b


def lv_kernel(src, name, new):
    """Copy of an expert kernel that returns early for assignment id < 0."""
    a, b = kernel_span(src, name)
    k = src[a:b].replace(name, new)
    eid = re.search(r'\n  %eid = view.load %ids_view\[%a\][^\n]*\n', k)
    assert eid, name
    # Insert the guard after the last top-level workgroup allocation + view (allocas must stay top-level).
    cut = eid.end()
    for m in re.finditer(r'\n  (%\w+) = buffer.alloca<workgroup>[^\n]*\n', k):
        v = re.search(r'\n  %\w+ = buffer.view ' + re.escape(m.group(1)) + r'\[[^\n]*\n', k[m.end()-1:])
        end = m.end() - 1 + v.end() if v else m.end()
        cut = max(cut, end)
    guard = ('  %lv_c0_i32 = scalar.constant 0 : i32\n'
             '  %lv_alive = scalar.cmpi sge, %eid, %lv_c0_i32 : i32\n'
             '  scf.if %lv_alive {\n')
    tail = k.rindex('  kernel.return\n}')
    assert tail > cut
    return k[:cut] + guard + k[cut:tail] + '  }\n' + k[tail:]


def topk_lv(src):
    a, b = kernel_span(src, 'g_ink_moe_topk')
    k = src[a:b].replace('g_ink_moe_topk', 'g_ink_moe_topk_dk')
    k = k.replace('%ids: buffer, %wts: buffer)', '%ids: buffer, %wts: buffer, %info: buffer)')
    anchor = '  %wv = buffer.view %wts[%zero] : buffer -> view<[%tokens]x8xf32>\n'
    assert anchor in k
    dead = anchor + '''  %lv_info = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %lv_live = view.load %lv_info[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %lv_c0 = scalar.constant 0 : i32
  %lv_dead = scalar.cmpi eq, %lv_live, %lv_c0 : i32
  %lv_c8 = index.constant 8 : index
  %lv_low = index.cmp ult, %e, %lv_c8 : index
  %lv_clear = scalar.andi %lv_dead, %lv_low : i1
  scf.if %lv_clear {
    %lv_m1 = scalar.constant -1 : i32
    %lv_zf = scalar.constant 0.0 : f32
    %lv_eb = index.assume %e [range(%e, 0, 7)] : index
    view.store %lv_m1, %iv[%tok, %lv_eb] : i32, view<[%tokens]x8xi32>
    view.store %lv_zf, %wv[%tok, %lv_eb] : f32, view<[%tokens]x8xf32>
  }
  %lv_true = scalar.constant true : i1
  %lv_alive = scalar.xori %lv_dead, %lv_true : i1
  scf.if %lv_alive {
'''
    k = k.replace(anchor, dead)
    tail = k.rindex('  kernel.return\n}')
    return k[:tail] + '  }\n' + k[tail:]


SELECT_P = '''    %lv_c16 = index.constant 16 : index
    %lv_lane_ok = index.cmp ult, %lane, %lv_c16 : index
    %lv_d = scalar.subf %cap, %best : f32
    %lv_e = scalar.expf<afn> %lv_d : f32
    %lv_zf = scalar.constant 0.0 : f32
    %lv_em = scf.select %lv_lane_ok, %lv_e, %lv_zf : f32
    %lv_sum = kernel.workgroup.reduce<addf> %lv_em : f32
    %lv_one = scalar.constant 1.0 : f32
    %lv_p = scalar.divf %lv_one, %lv_sum : f32
'''

SELECT_NOLK = '''      %lv_win = scalar.addi %winner, %c0_i32 : i32
      %lv_pe = scalar.addf %lv_p, %lv_zf : f32
'''

# Lookup drafts (g_df2_lookup): used from step 1 when the lookup's first token equals DFlash2's own
# step-1 choice, then for as many steps as the lookup continuation has; probability P_LK each.
SELECT_LK = '''      %lk_v = buffer.view %lk[%zero] : buffer -> view<[%spans]x8xi32>
      %lk_len = view.load %lk_v[%span, %c0] : view<[%spans]x8xi32> -> i32
      %lk_tok = view.load %lk_v[%span, %step] : view<[%spans]x8xi32> -> i32
      %lk_st32 = index.cast %step : index to i32
      %lk_has = scalar.cmpi sle, %lk_st32, %lk_len : i32
      %lk_agree = scalar.cmpi eq, %lk_tok, %winner : i32
      %lk_fv = buffer.view %conf[%zero] : buffer -> view<[%spans]x4xi32>
      %lk_c2 = index.constant 2 : index
      %lk_prev = view.load %lk_fv[%span, %lk_c2] : view<[%spans]x4xi32> -> i32
      %lk_on = scalar.cmpi ne, %lk_prev, %c0_i32 : i32
      %lk_first = index.cmp eq, %step, %c1 : index
      %lk_start = scalar.andi %lk_has, %lk_agree : i1
      %lk_cont = scalar.andi %lk_has, %lk_on : i1
      %lv_use = scf.select %lk_first, %lk_start, %lk_cont : i1
      %lk_u32 = scalar.extui %lv_use : i1 to i32
      view.store %lk_u32, %lk_fv[%span, %lk_c2] : i32, view<[%spans]x4xi32>
      %lv_win = scf.select %lv_use, %lk_tok, %winner : i32
      %lk_p = scalar.constant P_LK : f32
      %lv_pe = scf.select %lv_use, %lk_p, %lv_p : f32
'''

SELECT_CUT = '''      %lv_cv = buffer.view %conf[%zero] : buffer -> view<[%spans]x4xf32>
      %lv_fv = buffer.view %conf[%zero] : buffer -> view<[%spans]x4xi32>
      %lv_is1 = index.cmp eq, %step, %c1 : index
      %lv_cprev_raw = view.load %lv_cv[%span, %c0] : view<[%spans]x4xf32> -> f32
      %lv_fprev_raw = view.load %lv_fv[%span, %c1] : view<[%spans]x4xi32> -> i32
      %lv_cprev = scf.select %lv_is1, %lv_one, %lv_cprev_raw : f32
      %lv_fprev = scf.select %lv_is1, %c0_i32, %lv_fprev_raw : i32
      %lv_cum = scalar.mulf %lv_cprev, %lv_pe : f32
      view.store %lv_cum, %lv_cv[%span, %c0] : f32, view<[%spans]x4xf32>
      %lv_open = scalar.cmpi eq, %lv_fprev, %c0_i32 : i32
      %lv_flag = scf.if %lv_open -> (i32) {
        %lv_sv = buffer.view %slots[%zero] : buffer -> view<[%spans]xi32>
        %lv_base = view.load %lv_sv[%span] : view<[%spans]xi32> -> i32
        %lv_eh = buffer.view %epoch[%zero] : buffer -> view<4xi32>
        %lv_cnt32 = view.load %lv_eh[0] : view<4xi32> -> i32
        %lv_cnt_b = scalar.assume %lv_cnt32 [range(%lv_cnt32, 0, 8192)] : i32
        %lv_cnt = index.cast %lv_cnt_b : i32 to index
        %lv_c16o = index.constant 16 : offset
        %lv_recs = buffer.view %epoch[%lv_c16o] : buffer -> view<[%lv_cnt]x9xi32>
        %lv_step32 = index.cast %step : index to i32
        %lv_c4 = index.constant 4 : index
        %lv_one32 = scalar.constant 1 : i32
        %lv_cut = scf.for %lv_s = [%c0 to %lv_cnt step %c1](%lv_acc = %c0_i32 : i32) -> (i32) {
          %lv_sb = index.assume %lv_s [lt(%lv_s, %lv_cnt)] : index
          %lv_cur = view.load %lv_recs[%lv_sb, %lv_c4] : view<[%lv_cnt]x9xi32> -> i32
          %lv_mine = scalar.cmpi eq, %lv_cur, %lv_base : i32
          %lv_r = scf.if %lv_mine -> (i32) {
            %lv_pos32 = view.load %lv_recs[%lv_sb, %c1] : view<[%lv_cnt]x9xi32> -> i32
            %lv_posf = scalar.sitofp %lv_pos32 : i32 to f32
            %lv_ta = scalar.constant THETA_A : f32
            %lv_tb = scalar.constant THETA_B : f32
            %lv_k = scalar.constant 0.0000152587890625 : f32
            %lv_x = scalar.mulf %lv_posf, %lv_k : f32
            %lv_theta_r = scalar.fmaf %lv_tb, %lv_x, %lv_ta : f32
            %lv_tmax = scalar.constant THETA_MAX : f32
            %lv_theta = scalar.minnumf %lv_theta_r, %lv_tmax : f32
            %lv_low = scalar.cmpf olt, %lv_cum, %lv_theta : f32
            %lv_cap4 = scalar.constant CAP4 : i32
            %lv_capon = scalar.cmpi sgt, %lv_cap4, %c0_i32 : i32
            %lv_far = scalar.cmpi sge, %lv_pos32, %lv_cap4 : i32
            %lv_c4_32 = scalar.constant 4 : i32
            %lv_deep = scalar.cmpi sge, %lv_step32, %lv_c4_32 : i32
            %lv_c1 = scalar.andi %lv_capon, %lv_far : i1
            %lv_c2 = scalar.andi %lv_c1, %lv_deep : i1
            %lv_go = scalar.ori %lv_low, %lv_c2 : i1
            %lv_w = scf.if %lv_go -> (i32) {
              %lv_len = view.load %lv_recs[%lv_sb, %c0] : view<[%lv_cnt]x9xi32> -> i32
              %lv_new = scalar.minsi %lv_len, %lv_step32 : i32
              view.store %lv_new, %lv_recs[%lv_sb, %c0] : i32, view<[%lv_cnt]x9xi32>
              scf.yield %lv_one32 : i32
            } else {
              scf.yield %c0_i32 : i32
            }
            scf.yield %lv_w : i32
          } else {
            scf.yield %lv_acc : i32
          }
          scf.yield %lv_r : i32
        }
        scf.yield %lv_cut : i32
      } else {
        scf.yield %lv_fprev : i32
      }
      view.store %lv_flag, %lv_fv[%span, %c1] : i32, view<[%spans]x4xi32>
'''


def patch_select(s, a_val, b_val, cap4, cut, p_lk=0.0, t_max=1.0):
    a, b = kernel_span(s, 'g_df2_select')
    k = s[a:b]
    k = k.replace('%prev_tok: buffer, %target_tokens: buffer)', '%prev_tok: buffer, %target_tokens: buffer, %conf: buffer, %lk: buffer)')
    anchor = '    %winner = kernel.workgroup.reduce<minsi> %choice : i32\n'
    assert anchor in k
    if cut:
        k = k.replace(anchor, anchor + SELECT_P)
        first = '    scf.if %first {\n'
        assert k.count(first) == 1
        lk = SELECT_LK.replace('P_LK', f'{p_lk:.6e}') if p_lk > 0 else SELECT_NOLK
        for o in ('%eis0 = scalar.cmpi eq, %winner, %eid0 : i32', '%token = scf.select %terminal_1, %eos, %winner : i32'):
            assert k.count(o) == 1, o
            k = k.replace(o, o.replace('%winner', '%lv_win'))
        body = lk + SELECT_CUT.replace('THETA_A', f'{a_val:.6e}').replace('THETA_B', f'{b_val:.6e}').replace('THETA_MAX', f'{t_max:.6e}').replace('CAP4', str(int(cap4)))
        k = k.replace(first, first + body)
    s = s[:a] + k + s[b:]
    # propose: one 8-byte record per span, passed to every select launch
    pa, pb = command_span(s, 'llm_dflash_propose')
    cmd = s[pa:pb]
    decl = '  %slots_bytes = index.constant 4 : offset\n'
    assert decl in cmd
    cmd = cmd.replace(decl, '''  %conf_bytes = index.constant 16 : offset
  %conf_size = index.scale %spans, %conf_bytes : index, offset -> offset
  %conf = buffer.alloca<global> align(256) %conf_size : buffer
''' + decl)
    n = cmd.count('kernel.launch @g_df2_select[')
    assert n >= 1
    cmd = re.sub(r'(kernel.launch @g_df2_select\[%spans\]\([^)]*%target_tokens)\) : \[index\]\(([^)]*), buffer\)',
                 r'\1, %conf, %lk) : [index](\2, buffer, buffer, buffer)', cmd)
    assert cmd.count('%target_tokens, %conf, %lk)') == n
    cmd = cmd.replace(decl, '''  %lk_bytes = index.constant 32 : offset
  %lk_size = index.scale %spans, %lk_bytes : index, offset -> offset
  %lk = buffer.alloca<global> align(256) %lk_size : buffer
''' + decl)
    first_sel = cmd.index('  %c1 = index.constant 1 : index\n') if False else None
    # lookup runs once before the select chain (or zeroes lk when disabled)
    m = re.search(r'\n(  %emit1 = )', cmd)
    assert m
    lk_call = ('  kernel.launch @g_df2_lookup[%spans](%spans, %metadata, %anchor_ids, %carry, %lk, %c' +
               ('1' if p_lk > 0 else '0') + ') : [index](index, buffer, buffer, buffer, buffer, index)\n')
    cmd = cmd[:m.start() + 1] + lk_call + cmd[m.start() + 1:]
    return s[:pa] + cmd + s[pb:]


RING = 41943040          # 10 K/V planes of 2048 x 1024 F16 per owner (tools/dflash2.py CARRY_BYTES)
HIST = 262144 * 4        # token id per absolute position (context <= 262144)
STRIDE = RING + HIST

LOOKUP = """kernel.def export("g_df2_lookup") @g_df2_lookup(%spans: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%spans_arg: index, %metadata: buffer, %anchor_ids: buffer, %carry: buffer, %lk: buffer, %enable_arg: index) {
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 1024)] : index
  %enable = index.assume %enable_arg [range(%enable_arg, 0, 1)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c5 = index.constant 5 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c7_i32 = scalar.constant 7 : i32
  %m1 = scalar.constant -1 : i32
  %first = index.cmp eq, %lane, %c0 : index
  %true_lk = scalar.constant true : i1
  %false_lk = scalar.constant false : i1
  %lkv = buffer.view %lk[%zero] : buffer -> view<[%spans]x8xi32>
  %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32
  %cnt_b = scalar.assume %cnt32 [range(%cnt32, 0, 1024)] : i32
  %cnt = index.cast %cnt_b : i32 to index
  %live = index.cmp ult, %span, %cnt : index
  %en = index.cmp ne, %enable, %c0 : index
  %go0 = scalar.andi %live, %en : i1
  %c16o = index.constant 16 : offset
  %recs = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %pos_raw = view.load %recs[%span, %c1] : view<[%spans]x9xi32> -> i32
  %pos_lo = scalar.maxsi %pos_raw, %c0_i32 : i32
  %pos_cap = scalar.constant 262143 : i32
  %pos32 = scalar.minsi %pos_lo, %pos_cap : i32
  %pos_b = scalar.assume %pos32 [range(%pos32, 0, 262143)] : i32
  %pos = index.cast %pos_b : i32 to index
  %enough = index.cmp uge, %pos, %c5 : index
  %go = scalar.andi %go0, %enough : i1
  scf.if %go {
    %row32 = view.load %recs[%span, %c3] : view<[%spans]x9xi32> -> i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 1023)] : i32
    %row = index.cast %row_b : i32 to index
    %stride = index.constant STRIDE : offset
    %row_at = index.scale %row, %stride : index, offset -> offset
    %hoff = index.constant RING : offset
    %hb = index.add %row_at, %hoff : offset
    %hv = buffer.view %carry[%hb] : buffer -> view<262144xi32>
    %av = buffer.view %anchor_ids[%zero] : buffer -> view<[%spans]xi32>
    %anc = view.load %av[%span] : view<[%spans]xi32> -> i32
    %p1v = index.sub %pos, %c1 : index
    %p1 = index.assume %p1v [range(%p1v, 4, 262142)] : index
    %p2v = index.sub %pos, %c2 : index
    %p2 = index.assume %p2v [range(%p2v, 3, 262141)] : index
    %p3v = index.sub %pos, %c3 : index
    %p3 = index.assume %p3v [range(%p3v, 2, 262140)] : index
    %g3 = view.load %hv[%p1] : view<262144xi32> -> i32
    %g2 = view.load %hv[%p2] : view<262144xi32> -> i32
    %g1 = view.load %hv[%p3] : view<262144xi32> -> i32
    %start = index.add %lane, %c3 : index
    %mine = scf.for %e = [%start to %p1 step %c256](%acc = %m1 : i32) -> (i32) {
      %eb = index.assume %e [range(%e, 3, 262141)] : index
      %t0 = view.load %hv[%eb] : view<262144xi32> -> i32
      %h0 = scalar.cmpi eq, %t0, %anc : i32
      %res = scf.if %h0 -> (i32) {
        %e1v = index.sub %eb, %c1 : index
        %e1 = index.assume %e1v [range(%e1v, 2, 262140)] : index
        %e2v = index.sub %eb, %c2 : index
        %e2 = index.assume %e2v [range(%e2v, 1, 262139)] : index
        %e3v = index.sub %eb, %c3 : index
        %e3 = index.assume %e3v [range(%e3v, 0, 262138)] : index
        %t1 = view.load %hv[%e1] : view<262144xi32> -> i32
        %t2 = view.load %hv[%e2] : view<262144xi32> -> i32
        %t3 = view.load %hv[%e3] : view<262144xi32> -> i32
        %o1 = scalar.cmpi eq, %t1, %g3 : i32
        %o2 = scalar.cmpi eq, %t2, %g2 : i32
        %o3 = scalar.cmpi eq, %t3, %g1 : i32
        %o12 = scalar.andi %o1, %o2 : i1
        %ok = scalar.andi %o12, %o3 : i1
        %e32 = index.cast %eb : index to i32
        %v = scf.if %ok -> (i32) {
          // match length: extend backwards past the 4-gram, up to EXT more tokens (score = len<<20 | e)
          %c4i = index.constant 4 : index
          %cext = index.constant EXT : index
          %ext, %stop = scf.for %x = [%c4i to %cext step %c1](%n = %c4i : index, %done = %false_lk : i1) -> (index, i1) {
            %a_ok = index.cmp ule, %x, %e3 : index
            %live_x = scalar.xori %done, %true_lk : i1
            %try = scalar.andi %a_ok, %live_x : i1
            %rn, %rd = scf.if %try -> (index, i1) {
              %ia = index.sub %eb, %x : index
              %ib = index.sub %p1, %x : index
              %iab = index.assume %ia [range(%ia, 0, 262143)] : index
              %ibb = index.assume %ib [range(%ib, 0, 262143)] : index
              %ta = view.load %hv[%iab] : view<262144xi32> -> i32
              %tb = view.load %hv[%ibb] : view<262144xi32> -> i32
              %same = scalar.cmpi eq, %ta, %tb : i32
              %nn = index.add %n, %c1 : index
              %n2 = scf.select %same, %nn, %n : index
              %d2 = scalar.xori %same, %true_lk : i1
              scf.yield %n2, %d2 : index, i1
            } else {
              scf.yield %n, %true_lk : index, i1
            }
            scf.yield %rn, %rd : index, i1
          }
          %ext32 = index.cast %ext : index to i32
          %sh = scalar.constant 20 : i32
          %hi = scalar.shli %ext32, %sh : i32
          %score = scalar.ori %hi, %e32 : i32
          %better = scalar.cmpi sgt, %score, %acc : i32
          %vv = scf.select %better, %score, %acc : i32
          scf.yield %vv : i32
        } else {
          scf.yield %acc : i32
        }
        scf.yield %v : i32
      } else {
        scf.yield %acc : i32
      }
      scf.yield %res : i32
    }
    %best_s = kernel.workgroup.reduce<maxsi> %mine : i32
    %emask = scalar.constant 1048575 : i32
    %best_e = scalar.andi %best_s, %emask : i32
    %nf = scalar.cmpi slt, %best_s, %c0_i32 : i32
    %best = scf.select %nf, %m1, %best_e : i32
    scf.if %first {
      %found = scalar.cmpi sge, %best, %c0_i32 : i32
      %bb = scalar.maxsi %best, %c0_i32 : i32
      %room = scalar.subi %pos32, %bb : i32
      %c1_i32 = scalar.constant 1 : i32
      %room1 = scalar.subi %room, %c1_i32 : i32
      %len0 = scalar.minsi %room1, %c7_i32 : i32
      %len = scf.select %found, %len0, %c0_i32 : i32
      view.store %len, %lkv[%span, %c0] : i32, view<[%spans]x8xi32>
      %bbb = scalar.assume %bb [range(%bb, 0, 262143)] : i32
      %bi = index.cast %bbb : i32 to index
      scf.for %j = [%c1 to %c8 step %c1] {
        %jb = index.assume %j [range(%j, 1, 7)] : index
        %j32 = index.cast %jb : index to i32
        %in = scalar.cmpi sle, %j32, %len : i32
        scf.if %in {
          %qv = index.add %bi, %jb : index
          %q = index.assume %qv [range(%qv, 1, 262143)] : index
          %tk = view.load %hv[%q] : view<262144xi32> -> i32
          view.store %tk, %lkv[%span, %jb] : i32, view<[%spans]x8xi32>
        }
      }
    }
  } else {
    scf.if %first {
      view.store %c0_i32, %lkv[%span, %c0] : i32, view<[%spans]x8xi32>
    }
  }
  kernel.return
}
""".replace('STRIDE', str(STRIDE)).replace('RING', str(RING)).replace('EXT', '32')

HISTK = """kernel.def export("g_df2_hist") @g_df2_hist(%tokens: index) {
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%tokens_arg: index, %metadata: buffer, %info: buffer, %ids: buffer, %carry: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c0_i32 = scalar.constant 0 : i32
  %first = index.cmp eq, %lane, %c0 : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %iv[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %go = scalar.andi %first, %live : i1
  scf.if %go {
    %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
    %mixed_w = view.load %hdr[2] : view<4xi32> -> i32
    %mixed = scalar.cmpi ne, %mixed_w, %c0_i32 : i32
    %step = scf.select %mixed, %c8, %c1 : index
    %n = index.mul %tokens, %step : index
    %flat = buffer.view %ids[%zero] : buffer -> view<[%n]xi32>
    %ev = index.mul %tok, %step : index
    %e = index.assume %ev [lt(%ev, %n)] : index
    %id = view.load %flat[%e] : view<[%n]xi32> -> i32
    %row32 = view.load %iv[%tok, 0] : view<[%tokens]x4xi32> -> i32
    %pos_raw = view.load %iv[%tok, 1] : view<[%tokens]x4xi32> -> i32
    %pos_lo = scalar.maxsi %pos_raw, %c0_i32 : i32
    %pos_cap = scalar.constant 262143 : i32
    %pos32 = scalar.minsi %pos_lo, %pos_cap : i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 1023)] : i32
    %pos_b = scalar.assume %pos32 [range(%pos32, 0, 262143)] : i32
    %row = index.cast %row_b : i32 to index
    %pos = index.cast %pos_b : i32 to index
    %stride = index.constant STRIDE : offset
    %row_at = index.scale %row, %stride : index, offset -> offset
    %hoff = index.constant RING : offset
    %hb = index.add %row_at, %hoff : offset
    %hv = buffer.view %carry[%hb] : buffer -> view<262144xi32>
    view.store %id, %hv[%pos] : i32, view<262144xi32>
  }
  kernel.return
}
""".replace('STRIDE', str(STRIDE)).replace('RING', str(RING))


def patch_lookup(s, storage_path):
    """Token history in the carry (after the K/V ring) + g_df2_lookup/g_df2_hist kernels."""
    old = f'%cstride = index.constant {RING} : offset'
    assert s.count(old) == 2, s.count(old)
    s = s.replace(old, f'%cstride = index.constant {STRIDE} : offset')
    wa, wb = command_span(s, 'llm_dflash_warm')
    w = s[wa:wb]
    info = '  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)\n'
    assert w.count(info) == 1
    w = w.replace(info, info + '  kernel.launch @g_df2_hist[%t](%t, %metadata, %info, %tokens, %carry) : [index](index, buffer, buffer, buffer, buffer)\n')
    s = s[:wa] + w + s[wb:]
    st = storage_path.read_text()
    old = f'  %carry_stride = scalar.constant {RING} : i64\n'
    assert st.count(old) == 1
    storage_path.write_text(st.replace(old, f'  %carry_stride = scalar.constant {STRIDE} : i64\n'))
    return s + '\n' + HISTK + '\n'


def patch_far(s, v2=False):
    """Far-key attention (tools/far_attn.py, or far_attn2.py with v2) at the 8 global sites of llm_verify;
    near-only reader copies."""
    import far_attn
    import far_attn2
    near = {}
    for q in ('q1', 'q2', 'q4'):
        name = f'g_ink_attn_split_span_{q}'
        a, b = kernel_span(s, name)
        k = s[a:b].replace(name, name + '_nf')
        old_start = '      %pg_num0 = index.add %n_pages, %s_eff : index\n'
        old_end = '      %pg0_u = index.min %pg0_raw, %n_pages : index\n'
        i, j = k.index(old_start), k.index(old_end) + len(old_end)
        new = """      %nf_c1023 = index.constant 1023 : index
      %nf_c1024 = index.constant 1024 : index
      %nf_has = index.cmp uge, %start, %nf_c1024 : index
      %nf_st = index.max %start, %nf_c1023 : index
      %nf_s = index.sub %nf_st, %nf_c1023 : index
      %nf_s0 = index.assume %nf_s [range(%nf_s, 0, 1048575)] : index
      %nf_d = index.div %nf_s0, %c16 : index
      %nf_fb0 = scf.select %nf_has, %nf_d, %c0 : index
      %nf_fb1 = index.min %nf_fb0, %n_pages : index
      %nf_fb = index.assume %nf_fb1 [range(%nf_fb1, 0, 131072)] : index
      %nf_np0 = index.sub %n_pages, %nf_fb : index
      %nf_np = index.assume %nf_np0 [range(%nf_np0, 0, 131072)] : index
      %pg_num0 = index.add %nf_np, %s_eff : index
      %pg_num = index.sub %pg_num0, %c1 : index
      %pg_chunk = index.div %pg_num, %s_eff : index
      %pg0_rel = index.mul %sp, %pg_chunk : index
      %pg0_relm = index.min %pg0_rel, %nf_np : index
      %pg0_u = index.add %nf_fb, %pg0_relm : index
"""
        assert k[i:j].count('%pg_chunk =') == 1
        k = k[:i] + new + k[j:]
        near[q] = k
    a, b = command_span(s, 'llm_verify')
    v = s[a:b]
    alloc = '  %po = buffer.alloca<global> align(256) %po_size : buffer\n'
    assert v.count(alloc) == 1
    v = v.replace(alloc, alloc + '  %fm = buffer.alloca<global> align(256) %pm_size : buffer\n'
                  '  %fl = buffer.alloca<global> align(256) %pm_size : buffer\n'
                  '  %fo = buffer.alloca<global> align(256) %po_size : buffer\n')
    lines = v.split('\n')
    out, sites, i = [], 0, 0
    rx = re.compile(r'kernel.launch @g_ink_attn_split_span_q4\[%spans\]\(%t, %spans, %blocks, %pool, (%fslot_\d+), %metadata, %origins, %q, ')
    while i < len(lines):
        line = lines[i]
        m = rx.search(line)
        if m and lines[i - 1].strip().startswith('kernel.launch @g_ink_attn_split_span_q1[') and lines[i - 2].strip().startswith('kernel.launch @g_ink_attn_split_span_q2['):
            fs = m.group(1)
            out[-2] = out[-2].replace('@g_ink_attn_split_span_q2[', '@g_ink_attn_split_span_q2_nf[')
            out[-1] = out[-1].replace('@g_ink_attn_split_span_q1[', '@g_ink_attn_split_span_q1_nf[')
            out.append(line.replace('@g_ink_attn_split_span_q4[', '@g_ink_attn_split_span_q4_nf['))
            ind = line[:len(line) - len(line.lstrip())]
            for nq in (4, 8):
                out.append(f'{ind}kernel.launch @g_ink_attn_far{nq}[%spans](%t, %spans, %blocks, %pool, {fs}, %metadata, %origins, %q, %arena, %fm, %fl, %fo) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)')
            assert lines[i + 1].strip() == '}', lines[i + 1]
            out.append(lines[i + 1])
            ind2 = lines[i + 1][:len(lines[i + 1]) - len(lines[i + 1].lstrip())]
            out.append(f'{ind2}kernel.launch @g_ink_attn_far_merge[%t](%t, %info, %pm, %pl, %po, %fm, %fl, %fo) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)')
            sites += 1
            i += 2
            continue
        out.append(line)
        i += 1
    assert sites == 8, sites
    v = '\n'.join(out)
    s = s[:a] + v + s[b:]
    if v2:
        kernels = far_attn2.far_kernel2(4) + '\n\n' + far_attn2.far_kernel2(8) + '\n\n' + far_attn2.merge2()
    else:
        kernels = far_attn.far_kernel(4) + '\n\n' + far_attn.far_kernel(8) + '\n\n' + far_attn.MERGE
    return s + '\n' + '\n'.join(near.values()) + '\n' + kernels + '\n', sites


XS_EXPERTS = ('g_moe_gu_q4_k_fused_q8_k2304_r4', 'g_moe_gu_iq4_xs_fused_q8_k2304_r4',
              'g_moe_dn_q5_0_q8_k1152_r2', 'g_moe_dn_iq4_nl_q8_k1152_r2')


def patch_verify(s):
    a, b = command_span(s, 'llm_verify')
    v = s[a:b]
    counts = {}
    for old in ('g_ink_moe_gu_nvfp4_w1_q8o_k2304_r4', 'g_ink_moe_dn_nvfp4_w1_k1152_r4',
                'g_moe_gu_q5_k_fused_q8_k2304_r4', 'g_moe_dn_q8_0_q8_k1152_r2'):
        counts[old] = v.count(f'kernel.launch @{old}[')
        v = v.replace(f'kernel.launch @{old}[', f'kernel.launch @{old}_dk[')
    # UD-IQ4_XS's coda experts (tools/xsquant.py): only present in the xs program, so km is unchanged.
    for old in XS_EXPERTS:
        n = v.count(f'kernel.launch @{old}[')
        if n:
            counts[old] = n
            v = v.replace(f'kernel.launch @{old}[', f'kernel.launch @{old}_dk[')
    # The router launch right before a dead-skipping gate-up launch (the small-t path; the GEMM
    # path's router feeds the bucket split and stays unchanged).
    lines = v.split('\n')
    n_topk = 0
    rx = re.compile(r'kernel.launch @g_ink_moe_topk\[%t\]\((%t, %\w+, [^)]*)\) : \[index\]\(([^)]*)\)')
    for i, line in enumerate(lines[:-1]):
        if '@g_ink_moe_topk[' in line and re.search(r'kernel.launch @g_\w+_gu_\w+_dk\[', lines[i + 1]):
            lines[i], k = rx.subn(r'kernel.launch @g_ink_moe_topk_dk[%t](\1, %info) : [index](\2, buffer)', line)
            assert k == 1, line
            n_topk += 1
    v = '\n'.join(lines)
    gu = sum(n for k, n in counts.items() if '_gu_' in k)
    assert n_topk == gu and n_topk > 0, (n_topk, gu)
    s = s[:a] + v + s[b:]
    extra = [topk_lv(s)] + [lv_kernel(s, k, k + '_dk') for k in counts]
    return s + '\n' + '\n'.join(extra) + '\n', n_topk, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--theta-a', type=float, default=0.30)
    ap.add_argument('--theta-b', type=float, default=0.0)
    ap.add_argument('--theta-max', type=float, default=1.0,
                    help='cap on theta(pos): with --theta-b > 0 theta passes 1 at some position and every draft is cut '
                         '(0.45 + 0.2 * pos/65536 does at ~180K: 260K-token decode fell to 0 accepted drafts, 12-01)')
    ap.add_argument('--cap4', type=int, default=0)
    ap.add_argument('--no-cut', action='store_true')
    ap.add_argument('--far', action='store_true', help='far-key attention kernels at the global verify sites')
    ap.add_argument('--far2', action='store_true', help='as --far with the far_attn2.py kernels (prefetch, wave-local)')
    ap.add_argument('--lookup', type=float, default=0.0,
                    help='n-gram lookup drafts from a token history, with this probability per draft (0 = off)')
    ap.add_argument('--no-skip', action='store_true')
    ap.add_argument('--keep-adapt', action='store_true', help='keep the host adaptive d1/full switch')
    ap.add_argument('--stage4-from', type=int, default=0,
                    help='from this position on, verify/propose/warm with compiled 4-token stages (0 = off)')
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    shutil.copytree(a.src, a.out, symlinks=True)
    p = a.out / 'program/llm.loom'
    s = p.read_text()
    s = patch_select(s, a.theta_a, a.theta_b, a.cap4, not a.no_cut, a.lookup, a.theta_max)
    s += '\n' + LOOKUP + '\n'
    if a.lookup > 0:
        s = patch_lookup(s, a.out / 'program/storage.loom')
    info = ''
    if not a.no_skip:
        s, n, counts = patch_verify(s)
        info = f'topk_dk x{n}, ' + ', '.join(f'{k} x{v}' for k, v in counts.items())
    if a.far or a.far2:
        s, nsites = patch_far(s, v2=a.far2)
        info += f', far x{nsites}'
    p.write_text(s)
    # test hook: extra loom-serve flags from FACTHHORIUM_LOOM_EXTRA (profiling); no-op when unset
    sp = a.out / 'server.py'
    ss = sp.read_text()
    old = '        "--state_slab_bytes=8mib",\n        *resource_options,\n    ])'
    if old in ss:
        sp.write_text(ss.replace(old, '        "--state_slab_bytes=8mib",\n        *resource_options,\n'
                                      '        *os.environ.get("FACTHHORIUM_LOOM_EXTRA", "").split(),\n    ])'))
    if a.stage4_from:
        # Reuse the host's adaptive-d1 stage slot as a 4-token stage, selected by position instead of
        # the acceptance EMA: past stage4_from the epoch verifies at most 4 rows with t=4 kernels
        # (dense t4 matvecs, one span_q4 chunk); the device cut still shortens it further.
        pp = a.out / 'program/prepare.loom'
        ps = pp.read_text()
        old = '      %c2_a64 = scalar.constant 2 : i64\n'
        assert ps.count(old) == 1 and ps.count('%c2_a64') == 5
        pp.write_text(ps.replace(old, '      %c2_a64 = scalar.constant 4 : i64\n'))
        cp = a.out / 'program/control.loom'
        cs = cp.read_text()
        old = '  %c2_ad_i32 = scalar.constant 2 : i32\n'
        assert cs.count(old) == 1
        cs = cs.replace(old, old + '  %c4_ad_i32 = scalar.constant 4 : i32\n')
        for o in ('    %length = scf.select %adapt_d1, %c2_ad_i32, %length_g : i32\n',
                  '    %ad_c2_min = scalar.minui %credit, %c2_ad_i32 : i32\n',
                  '    %length32 = scf.select %adapt_d1, %c2_ad_i32, %length32_g : i32\n'):
            assert cs.count(o) == 1, o
            cs = cs.replace(o, o.replace('%c2_ad_i32', '%c4_ad_i32'))
        o = '      %auto_d1 = scalar.cmpi eq, %eff_mode, %c0_i32 : i32\n'
        assert cs.count(o) == 1
        cs = cs.replace(o, f'      %s4_from = scalar.constant {a.stage4_from} : i32\n'
                           '      %auto_d1 = scalar.cmpi sge, %ad_pos, %s4_from : i32\n')
        cp.write_text(cs)
    elif not a.keep_adapt:
        # The device cut chooses the verify length per step; the host's EMA d1/full switch would only
        # cap it at 2 rows. adapt_view[0] = 0 disables it (control.loom reads the enable word).
        pp = a.out / 'program/prepare.loom'
        ps = pp.read_text()
        old = '      view.store %c1_ad, %adapt_view[0] : i32, view<5xi32>\n'
        assert ps.count(old) == 1
        pp.write_text(ps.replace(old, '      view.store %c0_i32, %adapt_view[0] : i32, view<5xi32>\n'))
    print(f'{a.out}: cut={not a.no_cut} theta=min({a.theta_a}+{a.theta_b}*pos/65536, {a.theta_max}) cap4={a.cap4} adapt={a.keep_adapt} stage4={a.stage4_from} lookup={a.lookup} far={a.far} far2={a.far2}; {info}')


if __name__ == '__main__':
    main()
