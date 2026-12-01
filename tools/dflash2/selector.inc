    %c16 = index.constant 16 : index
    %bt = index.madd %span, %c8, %step : index
    %nt = index.mul %spans, %c8 : index
    %t = index.assume %bt [lt(%bt, %nt)] : index
    %pv = buffer.view %prev_tok[%zero] : buffer -> view<[%spans]xi32>
    %pid32 = view.load %pv[%span] : view<[%spans]xi32> -> i32
    %pb = scalar.assume %pid32 [range(%pid32, 0, 200057)] : i32
    %pred = index.cast %pb : i32 to index
    %cv = buffer.view %cands[%zero] : buffer -> view<[%nt]x16x2xi32>
    %hi = index.constant 15 : index
    %l = index.min %lane, %hi : index
    %c = index.assume %l [range(%l, 0, 15)] : index
    %cid32 = view.load %cv[%t, %c, 1] : view<[%nt]x16x2xi32> -> i32
    %cb = scalar.assume %cid32 [range(%cid32, 0, 200057)] : i32
    %cid = index.cast %cb : i32 to index
    %bits = view.load %cv[%t, %c, 0] : view<[%nt]x16x2xi32> -> i32
    %unary = scalar.bitcast %bits : i32 to f32
    %av = buffer.view %pred_book[%zero] : buffer -> view<201024x8x32xbf16>
    %bv = buffer.view %succ_book[%zero] : buffer -> view<201024x8x32xbf16>
    %hv = buffer.view %pr[%zero] : buffer -> view<[%nt]x8x32xf32>
    %score = scf.for %chunk = [%c0 to %c8 step %c1](%acc = %unary : f32) -> (f32) {
      %a = vector.load %av[%pred, %chunk, %c0] : view<201024x8x32xbf16> -> vector<32xbf16>
      %b = vector.load %bv[%cid, %chunk, %c0] : view<201024x8x32xbf16> -> vector<32xbf16>
      %h = vector.load %hv[%t, %chunk, %c0] : view<[%nt]x8x32xf32> -> vector<32xf32>
      %af = vector.extf %a : vector<32xbf16> to vector<32xf32>
      %bf = vector.extf %b : vector<32xbf16> to vector<32xf32>
      %ah = vector.mulf %af, %h : vector<32xf32>
      %next = vector.dotf<reassoc|contract> %ah, %bf, %acc : vector<32xf32>, vector<32xf32>, f32
      scf.yield %next : f32
    }
    %sf = scalar.constant -0.06666666666666667 : f32
    %sx = scalar.mulf %score, %sf : f32
    %ex = scalar.expf<afn> %sx : f32
    %one = scalar.constant 1.0 : f32
    %den = scalar.addf %ex, %one : f32
    %sixty = scalar.constant 60.0 : f32
    %thirty = scalar.constant 30.0 : f32
    %sig = scalar.divf %sixty, %den : f32
    %cap = scalar.subf %sig, %thirty : f32
    %best = kernel.workgroup.reduce<maxnumf> %cap : f32
    %match = scalar.cmpf oeq, %cap, %best : f32
    %choice = scf.select %match, %cid32, %big : i32
    %winner = kernel.workgroup.reduce<minsi> %choice : i32
    scf.if %first {
