//! Fused two-term W4A4 target lm_head + softcap (+ argmax) launches for Muse Glimmer 1.5.
const cuda = @import("cuda");
const w4a4 = @import("w4a4.zig");

const Args = cuda.Args;
const Stream = cuda.Stream;
const W4a4 = w4a4.W4a4;

fn int(x: usize) c_int {
    return @intCast(x);
}

/// Fused lm_head + softcap + argmax on pre-quantized two-term rows into Pick[rows].
pub fn rows2ArgmaxSoftcapPre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, scratch_tp: u64, picks: u64, rows: usize) !void {
    if (rows == 0) return;
    const k128 = w.k % 128 == 0;
    const n_tiles = (w.n + 127) / 128;
    const pdl = rows <= 256;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    a.add(cap);
    a.add(scratch_tp);
    const merge_n: usize = blk: {
        if (rows <= 64 and k128) {
            const n_chunks: usize = @min(n_tiles, 48);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try w4a4.goDep(q.gemm2_argmax_sc_d64, s, .{ n_chunks, 1, 1 }, W4a4.threads2, W4a4.smem2_lm64_argmax, &a, pdl);
            break :blk n_chunks;
        } else if (rows <= 128 and k128) {
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try w4a4.goCl2(q.gemm2_argmax_sc_d64_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_lm64_argmax, &a, pdl);
            break :blk n_chunks;
        } else if (rows <= 192 and k128) {
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try w4a4.goCl2(q.gemm2_argmax_sc_d96, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_lm96_argmax, &a, pdl);
            break :blk n_chunks;
        } else if (rows <= 256 and k128) {
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try w4a4.goCl2(q.gemm2_argmax_sc_p2_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_lm128_argmax, &a, pdl);
            break :blk n_chunks;
        } else {
            const rows_t = (rows + W4a4.bm - 1) / W4a4.bm;
            for ([_]usize{ rows, w.n, w.k, @min(rows_t, W4a4.band) }) |v| a.add(int(v));
            try w4a4.goDep(q.gemm2_argmax_sc, s, .{ rows_t * n_tiles, 1, 1 }, W4a4.threads2, W4a4.smem2, &a, pdl);
            break :blk n_tiles;
        }
    };
    var ma: Args = .{};
    ma.add(scratch_tp);
    ma.add(picks);
    ma.add(int(merge_n));
    try w4a4.goDep(q.argmax_merge, s, .{ rows, 1, 1 }, 256, 0, &ma, pdl);
}

/// Fused lm_head + softcap + argmax into Pick[rows], staging TilePick in `scratch_tp`.
pub fn rows2ArgmaxSoftcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, cap: f32, scratch_tp: u64, picks: u64, rows: usize) !void {
    if (rows == 0) return;
    try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
    try rows2ArgmaxSoftcapPre(q, s, w, codes, sf, inv, cap, scratch_tp, picks, rows);
}

/// Fused lm_head + softcap(cap) into bf16 logits (rows > 16): persistent d64/d64_cl, Geo96Ks2, Pair2 else.
pub fn rows2PreSoftcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, out: u64, rows: usize) !void {
    const k128 = w.k % 128 == 0;
    const n_tiles = (w.n + 127) / 128;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    a.add(cap);
    a.add(out);
    if (rows <= 64 and k128) {
        const n_chunks: usize = @min(n_tiles, 48);
        for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
        try w4a4.goDep(q.gemm2_d64_pers_sc, s, .{ n_chunks, 1, 1 }, W4a4.threads2, W4a4.smem2_d64_pers_cl, &a, true);
        return;
    } else if (rows <= 128 and k128) {
        const n_chunks: usize = @min(n_tiles, 24);
        for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
        try w4a4.goCl2(q.gemm2_d64_pers_cl_sc, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_d64_pers_cl, &a, true);
        return;
    }
    const d96 = rows <= 192 and k128;
    const rows_t = (rows + (if (d96) @as(usize, 96) else W4a4.bm) - 1) / (if (d96) @as(usize, 96) else W4a4.bm);
    const grp = @min(rows_t, if (!d96 and w.k > 8192) @as(usize, 4) else W4a4.band);
    for ([_]usize{ rows, w.n, w.k, grp }) |v| a.add(int(v));
    try w4a4.goDep(if (d96) q.gemm2_d96_sc else q.gemm2_sc, s, .{ rows_t * n_tiles, 1, 1 }, W4a4.threads2, if (d96) W4a4.smem2_d96 else W4a4.smem2, &a, rows <= 256);
}

pub fn rows2Softcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, cap: f32, out: u64, rows: usize) !void {
    try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
    try rows2PreSoftcap(q, s, w, codes, sf, inv, cap, out, rows);
}
