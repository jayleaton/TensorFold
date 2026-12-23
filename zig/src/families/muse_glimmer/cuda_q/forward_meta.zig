//! Muse Glimmer 1.5 forward metadata upload and tap recording helpers.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const mdl = @import("model.zig");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const round_rows = mdl.round_rows;
const tap_rows = mdl.tap_rows;

/// Upload token ids, physical positions, slots, segment starts, and (for trees) logical positions/masks/depths.
pub fn uploadMeta(m: *const Model, s: Stream, chains: []const Chain, rows: usize, any_tree: bool) !void {
    const buf = try m.gpa.alloc(i32, 3 * rows + chains.len);
    defer m.gpa.free(buf);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            buf[at + i] = @intCast(t);
            buf[rows + at + i] = @intCast(ch.p0 + i);
            buf[2 * rows + at + i] = @intCast(ch.slot);
        }
        buf[3 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    const x = m.s;
    try cuda.copy_source.enqueue(m.d, x.ids, std.mem.sliceAsBytes(buf[0..rows]), s);
    try cuda.copy_source.enqueue(m.d, x.pos, std.mem.sliceAsBytes(buf[rows .. 2 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.slot, std.mem.sliceAsBytes(buf[2 * rows .. 3 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.meta, std.mem.sliceAsBytes(buf[3 * rows .. 3 * rows + chains.len]), s);
    if (any_tree) {
        var rpos: [round_rows]i32 = undefined;
        var amask: [round_rows]u16 = undefined;
        var depths: [round_rows]u8 = undefined;
        at = 0;
        for (chains) |ch| {
            const n = ch.tokens.len;
            if (ch.parents) |ps| {
                if (ps.len != n) return error.BadChain;
                for (0..n) |i| {
                    if (i == 0) {
                        if (ps[0] != -1) return error.BadChain;
                        depths[at] = 0;
                        amask[at] = 1;
                    } else {
                        if (ps[i] < 0 or ps[i] >= @as(i32, @intCast(i))) return error.BadChain;
                        const pi: usize = @intCast(ps[i]);
                        depths[at + i] = depths[at + pi] + 1;
                        amask[at + i] = amask[at + pi] | (@as(u16, 1) << @intCast(i));
                    }
                    rpos[at + i] = @intCast(ch.p0 + depths[at + i]);
                }
            } else {
                for (0..n) |i| {
                    depths[at + i] = @intCast(i);
                    amask[at + i] = @intCast((@as(u32, 1) << @intCast(i + 1)) - 1);
                    rpos[at + i] = @intCast(ch.p0 + i);
                }
            }
            at += n;
        }
        try cuda.copy_source.enqueue(m.d, x.rope_pos, std.mem.sliceAsBytes(rpos[0..rows]), s);
        try cuda.copy_source.enqueue(m.d, x.anc_mask, std.mem.sliceAsBytes(amask[0..rows]), s);
        try cuda.copy_source.enqueue(m.d, x.depth, std.mem.sliceAsBytes(depths[0..rows]), s);
    }
}

/// Record tapped hidden states for each chain into its per-slot tap ring.
pub fn recordTap(m: *const Model, s: Stream, chains: []const Chain, layer_idx: usize, h: u64) !void {
    const ti = std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(layer_idx)) orelse return;
    const h_bytes: usize = c.hidden * 2;
    const dst_pitch: usize = m.tapRowBytes();
    const col_off: usize = ti * h_bytes;
    var row0: usize = 0;
    for (chains) |ch| {
        const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
        var done: usize = 0;
        while (done < ch.tokens.len) {
            const at = (ch.p0 + done) % tap_rows;
            const n = @min(ch.tokens.len - done, tap_rows - at);
            const cp: cuda.abi.Memcpy2D = .{
                .src = h + (row0 + done) * h_bytes,
                .src_pitch = h_bytes,
                .dst = ring_base + at * dst_pitch + col_off,
                .dst_pitch = dst_pitch,
                .width = h_bytes,
                .height = n,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
            done += n;
        }
        row0 += ch.tokens.len;
    }
}

/// Copy staged tap_out [rows, n_taps * hidden] into slot tapRing at positions [p0, p0 + rows).
pub fn scatterTaps(m: *const Model, s: Stream, ch: Chain) !void {
    if (m.n_taps == 0) return;
    const row_bytes = m.tapRowBytes();
    const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
    var done: usize = 0;
    while (done < ch.tokens.len) {
        const at = (ch.p0 + done) % tap_rows;
        const n = @min(ch.tokens.len - done, tap_rows - at);
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(
            ring_base + at * row_bytes,
            m.s.tap_out + done * row_bytes,
            n * row_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
        done += n;
    }
}
