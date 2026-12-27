//! One-term per-token W4A4 launches for the Muse Glimmer DFlash-2 drafter (Pair1, FSK, fused top-16).
const std = @import("std");
const cuda = @import("cuda");
const w4a4 = @import("w4a4.zig");

const Args = cuda.Args;
const Stream = cuda.Stream;
const W4a4 = w4a4.W4a4;

fn int(x: usize) c_int {
    return @intCast(x);
}

/// One-term per-token row quantization (drafter W4A4).
pub fn quantize1(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, rows: usize, codes: u64, sf: u64, inv: u64) !void {
    var a: Args = .{};
    a.add(x);
    a.add(int(ldx));
    a.add(int(k));
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(q.quant_row, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
}

/// One-pass one-term per-token row quant using precomputed bit-exact row_amax (uint32_t abs max).
pub fn quantize1Amax(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, row_amax: u64, rows: usize, codes: u64, sf: u64, inv: u64) !void {
    var a: Args = .{};
    a.add(x);
    a.add(int(ldx));
    a.add(int(k));
    for ([_]u64{ row_amax, codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(q.quant_row_amax, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
}

/// One-term GEMM on quantized rows: Pair1/Pair1Ks2 (BN=128) for smaller shapes, Narrow (BN=192) for wide/deep.
pub fn rows1Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
    const b: usize = if (w.k > 8192) 4 else W4a4.band;
    if (w.k % 128 == 0 and (w.k > 8192 or w.n > 8192)) {
        try W4a4.productEx(s, q.gemm_narrow, W4a4.threads, W4a4.smem_narrow, 192, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
    } else if (w.k % 128 == 0 and rows > 128 and rows <= 256 and w.n >= 3072 and w.n <= 8192) {
        const n_chunks: usize = @min((w.n + 127) / 128, 24);
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(out);
        for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
        try w4a4.goCl2(q.gemm_p1_ks2_pers_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem_p1_ks2_pers, &a, true);
    } else if (w.k % 128 == 0 and w.n >= 1664 and (rows <= 192 or w.n <= 2048)) {
        try W4a4.productEx(s, q.gemm_p1_ks2, W4a4.threads2, W4a4.smem_p1_ks2, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
    } else {
        try W4a4.productEx(s, q.gemm_p1, W4a4.threads2, W4a4.smem_p1, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
    }
}

/// out [rows, w.n] = x w^T on one-term per-token rows (drafter W4A4).
pub fn rows1(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
    try quantize1(q, s, x, w.k, w.k, rows, codes, sf, inv);
    try rows1Pre(q, s, w, codes, sf, inv, w.scale, out, rows);
}

/// One-term GEMM on quantized rows with Fixed-Zone Split-K on drafter shapes (down, o).
pub fn rows1SkPre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize) !void {
    const fsk: ?struct { usize, usize } = if (partials == 0)
        null
    else if (w.n == 6656 and w.k == 19968)
        .{ 6144, 6 }
    else if (w.n == 6656 and w.k == 4096)
        .{ 6144, 4 }
    else
        null;
    if (fsk) |cfg| {
        const z_col: usize = cfg[0];
        const splits: usize = cfg[1];
        const c0 = z_col / 128;
        const c1 = (w.n - z_col + 127) / 128;
        const split_w = w.n - z_col;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += 256) {
            const n = @min(256, rows - r0);
            const rows_t = (n + 127) / 128;
            const c_ptr = codes + r0 * (w.k / 2);
            const s_ptr = sf + r0 * (w.k / 16);
            const i_ptr: u64 = if (inv != 0) inv + r0 * 4 else 0;
            const o_ptr = out + r0 * w.n * 2;
            var a: Args = .{};
            for ([_]u64{ c_ptr, s_ptr, i_ptr, w.codes, w.scales }) |v| a.add(v);
            a.add(alpha);
            a.add(o_ptr);
            a.add(partials);
            for ([_]usize{ n, w.n, w.k, z_col, splits }) |v| a.add(int(v));
            try w4a4.goDep(q.gemm_p1_fsk, s, .{ rows_t * (c0 + c1 * splits), 1, 1 }, W4a4.threads2, W4a4.smem_p1, &a, true);
            var fa: Args = .{};
            for ([_]u64{ partials, i_ptr }) |v| fa.add(v);
            fa.add(alpha);
            fa.add(o_ptr);
            for ([_]usize{ n, w.n, z_col, splits }) |v| fa.add(int(v));
            try w4a4.goDep(q.fixup_fsk, s, .{ (n * (split_w / 2) + 255) / 256, 1, 1 }, 256, 0, &fa, true);
        }
        return;
    }
    try rows1Pre(q, s, w, codes, sf, inv, alpha, out, rows);
}

/// One-term per-token GEMM with Fixed-Zone Split-K on drafter shapes (down, o_proj).
pub fn rows1Sk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, partials: u64, rows: usize) !void {
    try quantize1(q, s, x, w.k, w.k, rows, codes, sf, inv);
    try rows1SkPre(q, s, w, codes, sf, inv, w.scale, out, partials, rows);
}

/// One-term FSK GEMM using precomputed bit-exact row_amax (1-pass quant of x).
pub fn rows1AmaxSk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, out: u64, partials: u64, rows: usize) !void {
    try quantize1Amax(q, s, x, w.k, w.k, row_amax, rows, codes, sf, inv);
    try rows1SkPre(q, s, w, codes, sf, inv, w.scale, out, partials, rows);
}

/// Persistent / 2-CTA cluster-locked KS=2 SwiGLU + bit-exact per-row abs max into `row_amax` (u32[rows]).
pub fn gateUp1PreAmax(q: *const W4a4, d: *const cuda.Driver, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
    try d.check(d.api.cuMemsetD32Async(row_amax, 0, rows, s.handle), "cuMemsetD32Async");
    const n_tiles = (gate.n + 63) / 64;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
    a.add(gate.scale);
    a.add(up.codes);
    a.add(up.scales);
    a.add(up.scale);
    a.add(y);
    if (rows <= 64) {
        const n_chunks: usize = @min(n_tiles, 48);
        for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
        a.add(row_amax);
        try w4a4.goDep(q.gemm_swiglu_p1_d64_amax, s, .{ n_chunks, 1, 1 }, W4a4.threads2, W4a4.smem_p1_d64_amax, &a, true);
    } else if (rows <= 128) {
        const n_chunks: usize = @min(n_tiles, 24);
        for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
        a.add(row_amax);
        try w4a4.goCl2(q.gemm_swiglu_p1_d64_amax_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem_p1_d64_amax, &a, true);
    } else if (rows <= 256) {
        const n_chunks: usize = @min(n_tiles, 24);
        for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
        a.add(row_amax);
        try w4a4.goCl2(q.gemm_swiglu_p1_d128_amax_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem_p1_d128_amax, &a, true);
    } else {
        const rows_t = (rows + 127) / 128;
        for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, W4a4.band) }) |v| a.add(int(v));
        a.add(row_amax);
        try w4a4.goDep(q.gemm_swiglu_p1_ks2_amax, s, .{ rows_t * n_tiles, 1, 1 }, W4a4.threads2, W4a4.smem_p1_ks2, &a, false);
    }
}

/// y [rows, inter] = swiglu(gate x, up x) on already-quantized one-term rows (drafter W4A4).
pub fn gateUp1Pre(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
    if (gate.k % 64 == 0) {
        try W4a4.productEx(s, q.gemm_swiglu_p1, W4a4.threads2, W4a4.smem_p1_swi, 64, W4a4.band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
    } else {
        try W4a4.productEx(s, q.gemm_swiglu, W4a4.threads, W4a4.smem, 128, W4a4.band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
    }
}

/// Fused conv_vec8(side) + quantize1: bit-exact to launchConv + quantize1.
pub fn convQuant1(q: *const W4a4, s: Stream, x: u64, dyn: u64, base: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, codes: u64, sf: u64, inv: u64) !void {
    return convQuantFn(q.draft_conv_quant1, s, x, dyn, base, rows, width, blk, groups, side, taps, codes, sf, inv);
}

/// Fused conv_vec8(side) + quantize2: bit-exact to launchConv + quantize2.
pub fn convQuant2(q: *const W4a4, s: Stream, x: u64, dyn: u64, base: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, codes: u64, sf: u64, inv: u64) !void {
    return convQuantFn(q.draft_conv_quant2, s, x, dyn, base, rows, width, blk, groups, side, taps, codes, sf, inv);
}

fn convQuantFn(f: cuda.Function, s: Stream, x: u64, dyn: u64, base: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, codes: u64, sf: u64, inv: u64) !void {
    var a: Args = .{};
    for ([_]u64{ x, dyn, base }) |v| a.add(v);
    for ([_]usize{ rows, width, blk, groups, side, taps }) |v| a.add(int(v));
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(f, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, rows <= 256);
}

/// Fused optional conv_vec8(y_in, side) + tf_rcd_add_norm + optional quantize1; bit-exact.
pub fn convAddNormQuant1(q: *const W4a4, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w: u64, x_out: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    return convAddNormQuantFn(q.draft_conv_add_norm_quant1, s, resid, y_in, dyn, base, w, x_out, rows, width, blk, groups, side, taps, eps, codes, sf, inv);
}

/// Fused optional conv_vec8(y_in, side) + tf_rcd_add_norm + optional quantize2; bit-exact.
pub fn convAddNormQuant2(q: *const W4a4, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w: u64, x_out: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    return convAddNormQuantFn(q.draft_conv_add_norm_quant2, s, resid, y_in, dyn, base, w, x_out, rows, width, blk, groups, side, taps, eps, codes, sf, inv);
}

fn convAddNormQuantFn(f: cuda.Function, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w: u64, x_out: u64, rows: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    var a: Args = .{};
    for ([_]u64{ resid, y_in, dyn, base, w, x_out }) |v| a.add(v);
    for ([_]usize{ rows, width, blk, groups, side, taps }) |v| a.add(int(v));
    a.add(eps);
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(f, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, rows <= 256);
}

/// y [rows, inter] = swiglu(gate x, up x) on one-term per-token rows (drafter W4A4).
pub fn gateUp1(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
    try quantize1(q, s, x, gate.k, gate.k, rows, codes, sf, inv);
    try gateUp1Pre(q, s, gate, up, y, codes, sf, inv, rows);
}

/// Fused drafter tail: conv(y_in) + resid -> pack rows 1..blk-1 -> tk_sel (bf16 norm) + head (f32 norm) -> quant1.
pub fn tailDualNormQuant1(q: *const W4a4, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w_sel: u64, w_head: u64, tk_sel: u64, streams: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    return tailDualNormQuantFn(q.draft_tail_dual_norm_quant1, s, resid, y_in, dyn, base, w_sel, w_head, tk_sel, streams, width, blk, groups, side, taps, eps, codes, sf, inv);
}

/// Fused drafter tail: conv(y_in) + resid -> pack rows 1..blk-1 -> tk_sel (bf16 norm) + head (f32 norm) -> quant2.
pub fn tailDualNormQuant2(q: *const W4a4, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w_sel: u64, w_head: u64, tk_sel: u64, streams: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    return tailDualNormQuantFn(q.draft_tail_dual_norm_quant2, s, resid, y_in, dyn, base, w_sel, w_head, tk_sel, streams, width, blk, groups, side, taps, eps, codes, sf, inv);
}

fn tailDualNormQuantFn(f: cuda.Function, s: Stream, resid: u64, y_in: u64, dyn: u64, base: u64, w_sel: u64, w_head: u64, tk_sel: u64, streams: usize, width: usize, blk: usize, groups: usize, side: usize, taps: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    const n1 = streams * (blk - 1);
    if (n1 == 0) return;
    var a: Args = .{};
    for ([_]u64{ resid, y_in, dyn, base, w_sel, w_head, tk_sel }) |v| a.add(v);
    for ([_]usize{ streams, width, blk, groups, side, taps }) |v| a.add(int(v));
    a.add(eps);
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(f, s, .{ n1, 1, 1 }, 256, @intCast(width * 2), &a, n1 <= 256);
}

/// Fused Pair1/Pair1Ks2 lm_head + optional softcap(cap > 0) + exact top-16 on pre-quantized rows.
pub fn rows1Topk16Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, scratch: u64, vals: u64, ids: u64, rows: usize) !void {
    if (rows == 0) return;
    const rows_t = (rows + 127) / 128;
    const n_tiles = (w.n + 127) / 128;
    const use_ks2 = w.k % 128 == 0 and rows_t == 1;
    const use_ks2_cl = w.k % 128 == 0 and rows > 128 and rows <= 256;
    const use_cl = !use_ks2_cl and rows > 128 and rows <= 176;
    const n_chunks: usize = @min(n_tiles, if (use_ks2) @as(usize, 48) else if (use_ks2_cl) @as(usize, 24) else if (rows_t == 1) @as(usize, 96) else @as(usize, 48));
    const pv = scratch;
    const pi = std.mem.alignForward(usize, pv + rows * n_chunks * 16 * 4, 256);
    const pbad = std.mem.alignForward(usize, pi + rows * n_chunks * 16 * 4, 256);
    const pdl = rows <= 256;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    a.add(cap);
    for ([_]u64{ pv, pi, pbad }) |v| a.add(v);
    for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
    if (use_ks2_cl) {
        try w4a4.goCl2(q.gemm_p1_topk16_ks2_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem_p1_topk_ks2_cl, &a, pdl);
    } else if (use_cl) {
        try w4a4.goCl2(q.gemm_p1_topk16_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem_p1_topk, &a, pdl);
    } else {
        const f = if (use_ks2) q.gemm_p1_topk16_ks2 else q.gemm_p1_topk16;
        const sm: u32 = if (use_ks2) W4a4.smem_p1_topk_ks2 else W4a4.smem_p1_topk;
        try w4a4.goDep(f, s, .{ rows_t * n_chunks, 1, 1 }, W4a4.threads2, sm, &a, pdl);
    }
    var ma: Args = .{};
    for ([_]u64{ pv, pi, pbad }) |v| ma.add(v);
    ma.add(int(n_chunks));
    ma.add(vals);
    ma.add(ids);
    try w4a4.goDep(q.topk16_merge, s, .{ rows, 1, 1 }, 256, 0, &ma, pdl);
}

/// Fused Pair1 lm_head + optional softcap(cap > 0) + exact top-16 into (vals, ids), staging chunk winners in `scratch`.
pub fn rows1Topk16(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, cap: f32, scratch: u64, vals: u64, ids: u64, rows: usize) !void {
    if (rows == 0) return;
    try quantize1(q, s, x, w.k, w.k, rows, codes, sf, inv);
    try rows1Topk16Pre(q, s, w, codes, sf, inv, cap, scratch, vals, ids, rows);
}

/// Fused two-term Geo16LmKs2 lm_head + optional softcap(cap > 0) + exact top-16 on pre-quantized rows (M <= 16).
pub fn rows2Topk16Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, scratch: u64, vals: u64, ids: u64, rows: usize) !void {
    if (rows == 0) return;
    const rows_t = (rows + 15) / 16;
    const n_tiles = (w.n + 127) / 128;
    const n_chunks: usize = @min(n_tiles, 48);
    const pv = scratch;
    const pi = std.mem.alignForward(usize, pv + rows * n_chunks * 16 * 4, 256);
    const pbad = std.mem.alignForward(usize, pi + rows * n_chunks * 16 * 4, 256);
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    a.add(cap);
    for ([_]u64{ pv, pi, pbad }) |v| a.add(v);
    for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
    try w4a4.goDep(q.gemm2_d16_topk16, s, .{ rows_t * n_chunks, 1, 1 }, 160, W4a4.smem2_d16_topk16, &a, rows <= 256);
    var ma: Args = .{};
    for ([_]u64{ pv, pi, pbad }) |v| ma.add(v);
    ma.add(int(n_chunks));
    ma.add(vals);
    ma.add(ids);
    try w4a4.goDep(q.topk16_merge, s, .{ rows, 1, 1 }, 256, 0, &ma, rows <= 256);
}
