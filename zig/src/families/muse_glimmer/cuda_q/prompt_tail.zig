//! Muse Glimmer 1.5 last-layer prompt tail: KV-only exit for unread chunks and head-only slice for final chunks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");

const Stream = cuda.Stream;
const Model = mdl.Model;

/// How the last layer executes for a prompt chunk.
pub const Mode = enum { all, unread, slice };

/// Choose last-layer execution mode: unread chunks stop after KV writes; final chunks slice post-KV work to `heads`.
pub fn mode(prompt: bool, last_layer: bool, rows: usize, heads: usize, n_taps: usize, kv_only_fast: bool) Mode {
    if (!prompt or !last_layer) return .all;
    if (core.prompt_tail.unread(.{ .logits = heads != 0, .readers = n_taps != 0 })) return .unread;
    if (heads > 0 and heads < rows and n_taps == 0 and kv_only_fast) return .slice;
    return .all;
}

/// Write only K and V for all `rows` into a global NoPE FP8 WHT layer's paged cache (bit-exact with qkvg2Full).
pub fn writeKvOnlyFp8(m: *const Model, k: *const kern.Kernels, s: Stream, kv_proj: cuda.qmmf.Weight, full_at: usize, slot: usize, rows: usize) !void {
    const x = m.s;
    const w = m.w;
    const kvw = w.kv_width;
    const pl = m.cacheI8(full_at);
    const pt = m.tableOf(slot);
    const pb = m.pageBytes();
    try k.w4a4.?.rows2Pre(s, kv_proj, x.q4_codes, x.q4_scales, x.q4_inv, kv_proj.scale, x.wide, rows);
    var sg = std.mem.zeroes(kern.AttnSegsI8);
    sg.kc[0] = pl.kc;
    sg.vc[0] = pl.vc;
    sg.meta[0] = x.meta;
    sg.pt[0] = pt;
    sg.ps = @intCast(pb);
    sg.n = 1;
    const kv_src: cuda.qk_rows.Src = .{
        .q = 0,
        .q_ld = 0,
        .q_hs = 0,
        .k = x.wide,
        .k_ld = @intCast(2 * kvw),
        .k_hs = c.head_dim,
        .v = x.wide + kvw * 2,
        .v_ld = @intCast(2 * kvw),
        .v_hs = c.head_dim,
    };
    try k.kv8.qkKvFp8(s, kv_src, w.qk_norms, sg, 0, rows, 0, w.kv_heads, w.config.rms_norm_eps, false);
}

/// Record tapped layer `layer_idx` into each chain's tap ring (or staged tap_out when capturing a CUDA graph).
pub fn recordTap(m: *const Model, s: Stream, chains: []const mdl.Chain, layer_idx: usize, h: u64, rows: usize, graphed: bool) !void {
    const ti = std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(layer_idx)) orelse return;
    const h_bytes: usize = c.hidden * 2;
    const dst_pitch: usize = m.tapRowBytes();
    const col_off: usize = ti * h_bytes;
    if (graphed) {
        const cp: cuda.abi.Memcpy2D = .{ .src = h, .src_pitch = h_bytes, .dst = m.s.tap_out + col_off, .dst_pitch = dst_pitch, .width = h_bytes, .height = rows };
        return m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
    }
    var row0: usize = 0;
    for (chains) |ch| {
        const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
        var done: usize = 0;
        while (done < ch.tokens.len) {
            const at = (ch.p0 + done) % mdl.tap_rows;
            const n = @min(ch.tokens.len - done, mdl.tap_rows - at);
            const cp: cuda.abi.Memcpy2D = .{ .src = h + (row0 + done) * h_bytes, .src_pitch = h_bytes, .dst = ring_base + at * dst_pitch + col_off, .dst_pitch = dst_pitch, .width = h_bytes, .height = n };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
            done += n;
        }
        row0 += ch.tokens.len;
    }
}

/// Copy staged tap_out [rows, n_taps * hidden] into slot tapRing at positions [p0, p0 + rows).
pub fn scatterTaps(m: *const Model, s: Stream, ch: mdl.Chain) !void {
    if (m.n_taps == 0) return;
    const row_bytes = m.tapRowBytes();
    const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
    var done: usize = 0;
    while (done < ch.tokens.len) {
        const at = (ch.p0 + done) % mdl.tap_rows;
        const n = @min(ch.tokens.len - done, mdl.tap_rows - at);
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(ring_base + at * row_bytes, m.s.tap_out + done * row_bytes, n * row_bytes, s.handle), "cuMemcpyDtoDAsync");
        done += n;
    }
}

test "muse_glimmer prompt tail: unread, slice, and refusal cases" {
    try std.testing.expectEqual(Mode.unread, mode(true, true, 6144, 0, 0, true));
    try std.testing.expectEqual(Mode.unread, mode(true, true, 6144, 0, 0, false));
    try std.testing.expectEqual(Mode.slice, mode(true, true, 4096, 1, 0, true));
    try std.testing.expectEqual(Mode.all, mode(true, true, 4096, 1, 0, false));
    try std.testing.expectEqual(Mode.all, mode(true, true, 4096, 4096, 0, true));
    try std.testing.expectEqual(Mode.all, mode(true, true, 6144, 0, 1, true));
    try std.testing.expectEqual(Mode.all, mode(true, true, 4096, 1, 1, true));
    try std.testing.expectEqual(Mode.all, mode(true, false, 6144, 0, 0, true));
    try std.testing.expectEqual(Mode.all, mode(false, true, 16, 1, 0, true));
}
