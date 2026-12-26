//! Fused QK norm + RoPE + KV write launches inside Muse Glimmer decode/verify attention (attention_qk.hpp).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const mg = @import("mg_attention.zig");
const q8 = @import("mg_attention_q8.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// attention_abi.hpp's QkParams: raw K, V, optional RoPE inv_freq, qk_scale and eps.
pub const QkParams = extern struct {
    k: u64,
    v: u64,
    inv: u64 = 0,
    qk_scale: f32,
    eps: f32,
};

comptime {
    std.debug.assert(@sizeOf(QkParams) == 32);
    std.debug.assert(@offsetOf(QkParams, "inv") == 16 and @offsetOf(QkParams, "qk_scale") == 24 and @offsetOf(QkParams, "eps") == 28);
}

/// Fused QK+attention entry points for BF16 and i8_wht caches (loaded as part of mg_attention.Kernels).
pub const QkKernels = struct {
    decode_q8: Function,
    decode_i8_q8: Function,
    decode_4c_q8: Function,
    decode_4c_i8_q8: Function,
    decode: Function,
    decode_i8: Function,
    verify_q8: Function,
    verify_i8_q8: Function,
    verify: Function,
    verify_8w: Function,
    verify_i8: Function,
    verify_i8_8w: Function,
    verify_i8_4w: Function,

    pub fn load(m: Module) Error!QkKernels {
        return .{
            .decode_q8 = try m.function("tf_mg_attn_decode_bf16_q8_qk"),
            .decode_i8_q8 = try m.function("tf_mg_attn_decode_i8_q8_qk"),
            .decode_4c_q8 = try m.function("tf_mg_attn_decode_4c_bf16_q8_qk"),
            .decode_4c_i8_q8 = try m.function("tf_mg_attn_decode_4c_i8_q8_qk"),
            .decode = try m.function("tf_mg_attn_decode_bf16_qk"),
            .decode_i8 = try m.function("tf_mg_attn_decode_i8_qk"),
            .verify_q8 = try m.function("tf_mg_attn_verify_bf16_q8_qk"),
            .verify_i8_q8 = try m.function("tf_mg_attn_verify_i8_q8_qk"),
            .verify = try m.function("tf_mg_attn_verify_bf16_qk"),
            .verify_8w = try m.function("tf_mg_attn_verify_bf16_8w_qk"),
            .verify_i8 = try m.function("tf_mg_attn_verify_i8_qk"),
            .verify_i8_8w = try m.function("tf_mg_attn_verify_i8_8w_qk"),
            .verify_i8_4w = try m.function("tf_mg_attn_verify_i8_4w_qk"),
        };
    }
};

fn aligned(p: u64, by: u64) bool {
    return p != 0 and p % by == 0;
}

fn qkOk(qk: QkParams) bool {
    return aligned(qk.k, 16) and aligned(qk.v, 16) and (qk.inv == 0 or aligned(qk.inv, 4));
}

fn decodeQ8Args(pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, groups: u64, scale: f32) q8.DecodeQ8Args {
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

fn decodeArgs(pool: mg.Pool, r: mg.Rows, groups: u64, scale: f32) mg.DecodeArgs {
    return .{
        .q = r.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .kscale = pool.kscale,
        .vscale = pool.vscale,
        .tables = r.tables,
        .meta = r.meta,
        .groups = groups,
        .part_o = r.part_o,
        .part_ml = r.part_ml,
        .q_ld = @intCast(r.q_ld),
        .table_ld = @intCast(r.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .window = @intCast(r.window),
        .max_chunks = @intCast(r.max_chunks),
        .scale_log2 = mg.scaleLog2(scale),
    };
}

/// Fused QK+KV+decode directly to E4M3 `(xq, xsc)` for 1-4 chunks (distinct sequences per row).
pub fn decodeQ8Qk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, qk: QkParams, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !qkOk(qk) or r.rows == 0 or r.rows > 65535 or r.max_chunks == 0 or r.max_chunks > 4 or !mg.poolOk(pool, r.window, 1))
        return invalid("mg_attention decode_q8_qk");
    const k = l.mg_attention.qk;
    const f, const threads: u32 = switch (pool.cache) {
        .bf16 => if (r.max_chunks == 1) .{ k.decode_q8, 160 } else .{ k.decode_4c_q8, 128 },
        .i8_wht => if (r.max_chunks == 1) .{ k.decode_i8_q8, 160 } else .{ k.decode_4c_i8_q8, 128 },
        .fp8 => return invalid("mg_attention decode_q8_qk"),
    };
    var a: Args = .{};
    try a.add(decodeQ8Args(pool, r, m, 0, scale));
    try a.add(qk);
    try l.go(f, dim(1, mg.kv_heads, r.rows), dim(threads, 1, 1), 0, s, &a);
}

/// Fused QK+KV+verify directly to E4M3 `(xq, xsc)` for 1 chunk (distinct sequences per group).
pub fn verifyQ8Qk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, m: mg.MergeQ8, qk: QkParams, groups: u64, group_count: u32, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !qkOk(qk) or r.rows == 0 or r.rows > 65535 or r.max_chunks != 1 or !aligned(groups, 8) or group_count == 0 or group_count > r.rows or group_count > 65535 or !mg.poolOk(pool, r.window, mg.group_rows))
        return invalid("mg_attention verify_q8_qk");
    const k = l.mg_attention.qk;
    const f = switch (pool.cache) {
        .bf16 => k.verify_q8,
        .i8_wht => k.verify_i8_q8,
        .fp8 => return invalid("mg_attention verify_q8_qk"),
    };
    var a: Args = .{};
    try a.add(decodeQ8Args(pool, r, m, groups, scale));
    try a.add(qk);
    try l.go(f, dim(1, mg.kv_heads, group_count), dim(512, 1, 1), 0, s, &a);
}

/// Fused QK+KV+multi-chunk decode partials (distinct sequences per row); followed by `mergeQ8For`.
pub fn decodeQk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, qk: QkParams, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !qkOk(qk) or r.rows == 0 or r.rows > 65535 or r.max_chunks == 0 or !mg.poolOk(pool, r.window, 1))
        return invalid("mg_attention decode_qk");
    const k = l.mg_attention.qk;
    const f, const grid_x: u32, const blk: u32 = switch (pool.cache) {
        .bf16 => .{ k.decode, @intCast(util.cdiv(r.max_chunks, 4)), 128 },
        .i8_wht => .{ k.decode_i8, r.max_chunks, 160 },
        .fp8 => return invalid("mg_attention decode_qk"),
    };
    var a: Args = .{};
    try a.add(decodeArgs(pool, r, 0, scale));
    try a.add(qk);
    try l.go(f, dim(grid_x, mg.kv_heads, r.rows), dim(blk, 1, 1), 0, s, &a);
}

/// Fused QK+KV+multi-chunk verify partials (4/8/16 waves, distinct sequences per group); followed by `mergeQ8For`.
pub fn verifyForQk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, qk: QkParams, groups: u64, group_count: u32, supers: u32, max_group: u32, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !qkOk(qk) or max_group == 0 or max_group > mg.group_rows or !aligned(groups, 8) or group_count == 0 or group_count > r.rows or group_count > 65535 or supers == 0 or !mg.poolOk(pool, r.window, mg.group_rows))
        return invalid("mg_attention verify_qk");
    const k = l.mg_attention.qk;
    const picked: struct { f: Function, blk: u32 } = switch (pool.cache) {
        .bf16 => if (max_group <= 8 and supers <= 2) .{ .f = k.verify_8w, .blk = 256 } else .{ .f = k.verify, .blk = 512 },
        .i8_wht => if (max_group <= 4)
            .{ .f = k.verify_i8_4w, .blk = 128 }
        else if (max_group <= 8)
            .{ .f = k.verify_i8_8w, .blk = 256 }
        else
            .{ .f = k.verify_i8, .blk = 512 },
        .fp8 => return invalid("mg_attention verify_qk"),
    };
    var a: Args = .{};
    try a.add(decodeArgs(pool, r, groups, scale));
    try a.add(qk);
    try l.go(picked.f, dim(supers, mg.kv_heads, group_count), dim(picked.blk, 1, 1), 0, s, &a);
}

test "mg attention QkParams ABI matches attention_abi.hpp" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(QkParams));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(QkParams, "inv"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(QkParams, "qk_scale"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(QkParams, "eps"));
}
