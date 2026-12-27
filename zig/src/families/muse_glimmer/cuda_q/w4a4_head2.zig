//! Per-head (128-col) two-term NVFP4 o_proj launches for Muse Glimmer 1.5 W4A4.
const cuda = @import("cuda");
const w4a4 = @import("w4a4.zig");

const Args = cuda.Args;
const Stream = cuda.Stream;
const W4a4 = w4a4.W4a4;

fn int(x: usize) c_int {
    return @intCast(x);
}

/// Fused output gate (when gate != 0) + per-head 128-col two-term W4A4 o_proj; bit-exact across row counts.
pub fn oHead2(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, rows: usize) !void {
    return oHead2Sk(q, s, att, gate, gate_ld, w, codes, sf, inv_head, out, 0, rows);
}

/// Per-head 128-col two-term W4A4 o_proj with Fixed-Zone Split-K (z_col=6144, splits=8) when `partials != 0`.
pub fn oHead2Sk(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, partials: u64, rows: usize) !void {
    _ = try oHead2SkDefer(q, s, att, gate, gate_ld, w, codes, sf, inv_head, out, partials, rows, false);
}

/// oHead2Sk that skips fixup_fsk when `defer_fixup` holds (rows <= 256) and returns the pending FSK slice.
pub fn oHead2SkDefer(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, partials: u64, rows: usize, defer_fixup: bool) !?W4a4.FskPending {
    if (rows == 0) return null;
    const pdl = rows <= 256;
    var qa: Args = .{};
    qa.add(att);
    qa.add(gate);
    qa.add(int(gate_ld));
    qa.add(int(w.k));
    for ([_]u64{ codes, sf, inv_head }) |v| qa.add(v);
    const head_blocks = (w.k / 128 + 7) / 8;
    try w4a4.goDep(q.gate_quant2_head128, s, .{ rows, head_blocks, 1 }, 256, 0, &qa, pdl);
    if (partials != 0 and w.n == 6656 and w.k == 4096) {
        const z_col: usize = 6144;
        const splits: usize = 8;
        const split_w = w.n - z_col;
        const n_heads = w.k / 128;
        const defer_now = defer_fixup and rows <= 256;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += 256) {
            const n = @min(256, rows - r0);
            const c_ptr = codes + r0 * w.k;
            const s_ptr = sf + r0 * (w.k / 8);
            const ih_ptr = inv_head + r0 * n_heads * 4;
            const o_ptr = out + r0 * w.n * 2;
            var ga: Args = .{};
            for ([_]u64{ c_ptr, s_ptr, ih_ptr, w.codes, w.scales }) |v| ga.add(v);
            ga.add(w.scale);
            ga.add(o_ptr);
            ga.add(partials);
            for ([_]usize{ n, w.n, w.k, z_col, splits }) |v| ga.add(int(v));
            const use_16 = n <= 16;
            const use_96 = n > 128 and n <= 192;
            const bm_t: usize = if (use_16) 16 else if (n <= 64) 64 else if (use_96) 96 else 128;
            const bn_t: usize = if (use_96) 128 else 64;
            const thr: usize = if (n <= 64) 128 else W4a4.threads2;
            const sm: u32 = if (use_16) W4a4.smem2_h16_64 else if (n <= 64) W4a4.smem2_h64_64 else if (use_96) W4a4.smem2_h96_128 else W4a4.smem2_h128_64;
            const f = if (use_16) q.gemm2_head128_16_fsk else if (n <= 64) q.gemm2_head128_64_fsk else if (use_96) q.gemm2_head128_96_fsk else q.gemm2_head128_128_fsk;
            const rows_t = (n + bm_t - 1) / bm_t;
            const c0 = z_col / bn_t;
            const c1 = (w.n - z_col + bn_t - 1) / bn_t;
            try w4a4.goDep(f, s, .{ rows_t * (c0 + c1 * splits), 1, 1 }, thr, sm, &ga, true);
            if (defer_now) return .{ .partials = partials, .inv = 0, .alpha = w.scale, .z_col = z_col, .splits = splits };
            var fa: Args = .{};
            fa.add(partials);
            fa.add(@as(u64, 0));
            fa.add(w.scale);
            fa.add(o_ptr);
            for ([_]usize{ n, w.n, z_col, splits }) |v| fa.add(int(v));
            try w4a4.goDep(q.fixup_fsk, s, .{ (n * (split_w / 2) + 255) / 256, 1, 1 }, 256, 0, &fa, true);
        }
        return null;
    }
    const use_n192 = rows > 64 and rows <= 128;
    const bm_t: usize = if (use_n192) 128 else 64;
    const bn_t: usize = if (use_n192) 192 else 128;
    const rows_t = (rows + bm_t - 1) / bm_t;
    var ga: Args = .{};
    for ([_]u64{ codes, sf, inv_head, w.codes, w.scales }) |v| ga.add(v);
    ga.add(w.scale);
    ga.add(out);
    for ([_]usize{ rows, w.n, w.k, @min(rows_t, W4a4.band) }) |v| ga.add(int(v));
    const f = if (rows <= 64) q.gemm2_head128_s3 else if (use_n192) q.gemm2_head128_n192 else q.gemm2_head128_s4;
    const sm = if (rows <= 64) W4a4.smem2_h64s3 else if (use_n192) W4a4.smem2_h128n192 else W4a4.smem2_h64s4;
    try w4a4.goDep(f, s, .{ rows_t * ((w.n + bn_t - 1) / bn_t), 1, 1 }, W4a4.threads, sm, &ga, pdl);
    return null;
}
