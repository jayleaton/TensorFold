//! Single-chunk fused E4M3 decode/verify launches for Muse Glimmer attention (muse_glimmer/attention_q8.hpp).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const mg = @import("mg_attention.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// attention_abi.hpp's DecodeQ8Args: single-chunk decode/verify directly to E4M3 (xq, xsc).
pub const DecodeQ8Args = extern struct {
    q: u64,
    kpool: u64,
    vpool: u64,
    kscale: u64 = 0,
    vscale: u64 = 0,
    tables: u64,
    meta: u64,
    groups: u64 = 0,
    gate: u64 = 0,
    xq: u64,
    xsc: u64,
    q_ld: c_int,
    g_ld: c_int,
    table_ld: c_int,
    wrap: c_int,
    count: c_uint,
    window: c_int,
    rows: c_int,
    scale_log2: f32,
};

comptime {
    std.debug.assert(@sizeOf(DecodeQ8Args) == 120);
    std.debug.assert(@offsetOf(DecodeQ8Args, "q_ld") == 88 and @offsetOf(DecodeQ8Args, "scale_log2") == 116);
}

fn aligned(p: u64, by: u64) bool {
    return p != 0 and p % by == 0;
}

fn rowsOk(p: u64, ld: u32, width: u32) bool {
    return aligned(p, 16) and ld >= width and ld % 8 == 0 and ld <= std.math.maxInt(c_int);
}

fn decodeQ8Ok(pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, span: u32, max_chunks: u32) bool {
    if (r.rows == 0 or r.rows > 65535 or r.max_chunks == 0 or r.max_chunks > max_chunks) return false;
    if (r.window > 0 and r.window < 256) return false;
    if (r.window > std.math.maxInt(c_int) or r.table_ld == 0 or r.table_ld > std.math.maxInt(c_int)) return false;
    if (!rowsOk(r.q, r.q_ld, mg.q_width) or !aligned(r.meta, 8) or !aligned(r.tables, 4)) return false;
    if (!aligned(m.xq, 16) or !aligned(m.xsc, 4) or (m.gate != 0 and !rowsOk(m.gate, m.g_ld, mg.q_width))) return false;
    return mg.poolOk(pool, r.window, span);
}

fn decodeQ8Args(pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, groups: u64, scale: f32) DecodeQ8Args {
    return .{
        .q = r.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .kscale = pool.kscale,
        .vscale = pool.vscale,
        .tables = r.tables,
        .meta = r.meta,
        .groups = groups,
        .gate = m.gate,
        .xq = m.xq,
        .xsc = m.xsc,
        .q_ld = @intCast(r.q_ld),
        .g_ld = @intCast(m.g_ld),
        .table_ld = @intCast(r.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .window = @intCast(r.window),
        .rows = @intCast(r.rows),
        .scale_log2 = mg.scaleLog2(scale),
    };
}

/// Exact verify grid x for `groups` (each group's `first` is an index into `meta`).
pub fn verifySupersForGroups(meta: []const mg.RowMeta, groups: []const mg.Group, window: u32) u32 {
    var most: u32 = 0;
    for (groups) |g| {
        const first: u32 = @intCast(meta[@intCast(g.first)].pos);
        const last: u32 = @intCast(meta[@intCast(g.first + g.rows - 1)].pos);
        const sk = mg.superKeysFor(window, last);
        most = @max(most, last / sk - mg.rowLo(first, window) / sk + 1);
    }
    return most;
}

/// Largest group size across `groups` (1..group_rows).
pub fn maxGroupRows(groups: []const mg.Group) u32 {
    var most: u32 = 0;
    for (groups) |g| most = @max(most, @as(u32, @intCast(g.rows)));
    return most;
}

/// 1-4 chunk BF16/i8_wht decode directly to E4M3 `(xq, xsc)` (skips part_o/part_ml and merge256_q8[_wht]).
pub fn decodeQ8(l: *const Launcher, pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !decodeQ8Ok(pool, r, m, 1, 4))
        return invalid("mg_attention decode_q8");
    const f, const threads: u32 = switch (pool.cache) {
        .bf16 => if (r.max_chunks == 1) .{ l.mg_attention.decode_q8, 32 } else .{ l.mg_attention.decode_4c_q8, 128 },
        .i8_wht => .{ l.mg_attention.decode_4c_i8_q8, 128 },
        .fp8 => return invalid("mg_attention decode_q8"),
    };
    var a: Args = .{};
    try a.add(decodeQ8Args(pool, r, m, 0, scale));
    try l.go(f, dim(1, mg.kv_heads, r.rows), dim(threads, 1, 1), 0, s, &a);
}

/// Single-chunk verify directly to E4M3 `(xq, xsc)` (BF16 and i8_wht caches; skips part_o/part_ml and merge256_q8).
pub fn verifyQ8(l: *const Launcher, pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, groups: u64, group_count: u32, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !decodeQ8Ok(pool, r, m, mg.group_rows, 1) or !aligned(groups, 8) or group_count == 0 or group_count > r.rows or group_count > 65535)
        return invalid("mg_attention verify_q8");
    const f = switch (pool.cache) {
        .bf16 => l.mg_attention.verify_q8,
        .i8_wht => l.mg_attention.verify_i8_q8,
        .fp8 => return invalid("mg_attention verify_q8"),
    };
    var a: Args = .{};
    try a.add(decodeQ8Args(pool, r, m, groups, scale));
    try l.go(f, dim(1, mg.kv_heads, group_count), dim(512, 1, 1), 0, s, &a);
}

test "mg attention workspace and ring sizes" {
    try std.testing.expectEqual(@as(usize, 16 * 32 * 12 * 128 * 4), mg.partOBytes(16, 12));
    try std.testing.expectEqual(@as(usize, 16 * 32 * 12 * 2 * 4), mg.partMlBytes(16, 12));
    try std.testing.expectEqual(@as(u32, 33), mg.ringPages(2048, 1));
    try std.testing.expectEqual(@as(u32, 34), mg.ringPages(2048, 16));
    try std.testing.expectEqual(@as(u32, 8), mg.spanPages(0, 512, 2048));
    try std.testing.expectEqual(@as(u32, 32), mg.spanPages(0, 2048, 2048));
    try std.testing.expectEqual(@as(u32, 3), mg.spanPages(168, 2, 2048));
    try std.testing.expectEqual(@as(u32, 37), mg.spanPages(5000, 256, 2048));
    try std.testing.expectEqual(@as(usize, 2 * 10 * 16384), mg.poolBytes(10, .bf16));
    try std.testing.expectEqual(@as(usize, 2 * 10 * 8192), mg.poolBytes(10, .fp8));
    try std.testing.expectEqual(@as(usize, 2 * 10 * 256), mg.scaleBytes(10));
    const fp8: mg.Pool = .{ .k = 256, .v = 512, .count = 1, .cache = .fp8 };
    try std.testing.expect(!mg.poolOk(fp8, 0, 1) and mg.poolOk(.{ .k = 256, .v = 512, .count = 1 }, 0, 1));
    var both = fp8;
    both.kscale = 1024;
    both.vscale = 2048;
    try std.testing.expect(mg.poolOk(both, 0, 1) and !mg.poolOk(.{ .k = 256, .v = 512, .count = 1, .kscale = 1024 }, 0, 1));
}

test "mg attention DecodeQ8Args ABI matches attention_abi.hpp" {
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(DecodeQ8Args));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(DecodeQ8Args, "q_ld"));
    try std.testing.expectEqual(@as(usize, 116), @offsetOf(DecodeQ8Args, "scale_log2"));
}

test "mg attention chunks: 256 keys at fixed positions, 1,024 on full layers from 64K" {
    try std.testing.expectEqual(@as(u32, 1), mg.rowChunks(0, 0));
    try std.testing.expectEqual(@as(u32, 12), mg.rowChunks(2999, 0));
    try std.testing.expectEqual(@as(u32, 65), mg.rowChunks(65536, 0));
    try std.testing.expectEqual(@as(u32, 9), mg.rowChunks(5000, 2048));
    try std.testing.expectEqual(@as(u32, 3), mg.rowLo(2050, 2048));
    const meta = [_]mg.RowMeta{ .{ .pos = 65530, .seq = 0 }, .{ .pos = 65545, .seq = 0 } };
    try std.testing.expectEqual(@as(u32, 256), mg.maxChunks(&meta, 0));
    try std.testing.expectEqual(@as(u32, 257), mg.verifySupers(&meta, 0));
    var g2: [2]mg.Group = undefined;
    const gn2 = try mg.buildGroups(&meta, &g2);
    try std.testing.expectEqual(@as(u32, 256), mg.verifySupersForGroups(&meta, g2[0..gn2], 0));
    var consec: [13]mg.RowMeta = undefined;
    for (&consec, 0..) |*m, i| m.* = .{ .pos = @intCast(65533 + i), .seq = 0 };
    var gc: [2]mg.Group = undefined;
    const gnc = try mg.buildGroups(&consec, &gc);
    try std.testing.expectEqual(@as(usize, 1), gnc);
    try std.testing.expectEqual(@as(u32, 65), mg.verifySupersForGroups(&consec, gc[0..gnc], 0));
    try std.testing.expectEqual(@as(u32, 13), mg.maxGroupRows(gc[0..gnc]));
}

test "mg attention groups: consecutive rows of one sequence, at most 16" {
    var meta: [40]mg.RowMeta = undefined;
    for (&meta, 0..) |*m, i| m.* = .{ .pos = @intCast(100 + i), .seq = if (i < 20) 0 else if (i < 21) 1 else 2 };
    var out: [8]mg.Group = undefined;
    const n = try mg.buildGroups(&meta, &out);
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqual(mg.Group{ .first = 0, .rows = 16 }, out[0]);
    try std.testing.expectEqual(mg.Group{ .first = 16, .rows = 4 }, out[1]);
    try std.testing.expectEqual(mg.Group{ .first = 20, .rows = 1 }, out[2]);
    try std.testing.expectEqual(mg.Group{ .first = 21, .rows = 16 }, out[3]);
    try std.testing.expectEqual(mg.Group{ .first = 37, .rows = 3 }, out[4]);
    try std.testing.expectError(error.NoSpaceLeft, mg.buildGroups(&meta, out[0..2]));
}
