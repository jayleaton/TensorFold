//! EXL3 products: a trellis projection (rot_in, then the linear), a routed stack's pairs, a checkpoint's fp16 linears.
const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const collective = @import("../collective.zig");
const counting = @import("../launches/util.zig").counting;
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
pub const TpError = Error || collective.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

const most_yz = @import("../launch.zig").most_yz;

/// matmul(x, proj) on a whole trellis matrix (refuses K-sharded `proj.partial`; use `projectTp`).
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or proj.partial or h.experts != 1 or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const xh = try o.arena.take(m * k * 2);
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, k, o.stream);
    var tr = launch.stored(h.trellis, h.halves, n);
    tr.waves = h.waves;
    if (m > 16) {
        try launch.linearGrid(o.l, xh, tr, h.svh, out.ptr, @backingInt(kind), n, m, k, n, false, o.stream);
    } else {
        try launch.linear(o.l, xh, tr, h.svh, out.ptr, @backingInt(kind), m, k, n, o.stream);
    }
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// K-sharded TP matmul(x, proj): gathers unrotated wave partials across ranks, sums in wave order, finishes once.
pub fn projectTp(o: Ops, c: collective.Comm, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) TpError!Tensor {
    if (m == 0 or !proj.partial or c.world < 2 or h.experts != 1 or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const full_k = std.math.mul(usize, k, c.world) catch return error.BadShape;
    const wk = launch.waves(full_k, n);
    if (wk % c.world != 0) return error.BadShape;
    const lw: u32 = @intCast(wk / c.world);
    const need_cast = !f32_out and x.kind == .f16;
    const finish_kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const result: Tensor = .{ .ptr = try o.arena.take(m * n * (if (need_cast) x.kind.size() else finish_kind.size())), .kind = if (need_cast) x.kind else finish_kind };
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const mn = std.math.mul(usize, m, n) catch return error.BadShape;
    const local_n = std.math.mul(usize, lw, mn) catch return error.BadShape;
    const all_n = std.math.mul(usize, wk, mn) catch return error.BadShape;
    const xh = try o.arena.take(m * k * 2);
    const local_parts = try o.arena.of(f32, local_n);
    const all_parts = try o.arena.of(f32, all_n);
    const finish_out: Tensor = if (need_cast) .{ .ptr = try o.arena.take(m * n * 4), .kind = .f32 } else result;
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, k, o.stream);
    try launch.partial.linearPartial(o.l, xh, launch.stored(h.trellis, h.halves, n), local_parts, m, k, n, lw, o.stream);
    if (o.stream != counting) try c.allGather(local_parts, all_parts, local_n, .f32, o.stream);
    try launch.partial.finishWaves(o.l, all_parts, h.svh, finish_out.ptr, @backingInt(finish_kind), m, n, wk, o.stream);
    if (need_cast) try o.cast(finish_out, result, m * n);
    return result;
}

/// Batched single-expert trellis linear into strided fp32 `y` (`WK=4`, 0-ULP bit-exact with `routed`).
pub fn sharedStrided(o: Ops, x: Tensor, proj: Projection, rows: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    if (rows == 0 or h.experts != 1 or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const xh = try o.arena.take(rows * k * 2);
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, rows, k, o.stream);
    try launch.linearGrid(o.l, xh, launch.stored(h.trellis, h.halves, n), h.svh, y, 0, y_stride, rows, k, n, true, o.stream);
}

/// Grouped routed trellis linear over compacted (items, members) into strided fp32 y.
pub fn grouped(o: Ops, x: Tensor, x_div: usize, proj: Projection, items: u64, members: u64, count: usize, pairs: usize, max_rows: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    const k: usize = proj.k;
    if (x_div == 0 or count == 0 or h.mul24 or h.packed_nb) return error.BadShape;
    const xh = try o.arena.take(pairs * k * 2);
    var it0: usize = 0;
    while (it0 < count) : (it0 += most_yz) {
        const g: launch.GroupPlan = .{
            .items = items + it0 * 3 * 4,
            .members = members,
            .count = @min(most_yz, count - it0),
            .experts = h.experts,
            .pairs = pairs,
            .max_rows = max_rows,
        };
        try launch.rotInGrouped(o.l, x.ptr, @backingInt(x.kind), x_div, h.suh, g, xh, k, o.stream);
        try launch.linearGrouped(o.l, xh, h.trellis, h.halves, h.svh, g, y, 0, y_stride, k, proj.n, o.stream);
    }
}

/// Each pair's product by its expert of a stack (`ids` int32 a pair, 0: expert 0 alone), fp32 at `y_stride` a row.
pub fn routed(o: Ops, x: Tensor, x_div: usize, proj: Projection, ids: u64, pairs: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    const k: usize = proj.k;
    if (x_div == 0 or h.mul24 or h.packed_nb) return error.BadShape;
    const xh = try o.arena.take(pairs * k * 2);
    // a pair a grid row: slabs within the grid's y limit, whole input rows each so p / x_div stays the slab's
    const step = slab(x_div);
    var p0: usize = 0;
    while (p0 < pairs) : (p0 += step) {
        const r: launch.Route = .{ .ids = slabIds(ids, p0), .experts = h.experts, .pairs = @min(step, pairs - p0) };
        const at = xh + p0 * k * 2;
        try launch.rotInRouted(o.l, x.ptr + p0 / x_div * k * x.kind.size(), @backingInt(x.kind), x_div, h.suh, r, at, k, o.stream);
        try launch.linearRouted(o.l, at, h.trellis, h.halves, h.svh, r, y + p0 * y_stride * 4, 0, y_stride, k, proj.n, o.stream);
    }
}

/// The most pairs one routed launch takes: whole input rows of `x_div` pairs within the grid's y limit.
fn slab(x_div: usize) usize {
    return @max(1, most_yz / x_div) * x_div;
}

/// A slab's route pointer: zero stays zero for a single-expert stack so later slabs never invent an address.
fn slabIds(ids: u64, p0: usize) u64 {
    return if (ids == 0) 0 else ids + p0 * 4;
}

/// matmul(x, w) on a checkpoint's fp16 matrix [N, K] as stored: fp32 when `f32_out`, else x's kind.
pub fn plain(o: Ops, x: Tensor, proj: Projection, w: u64, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or proj.partial) return error.BadShape;
    const kind: t.Kind = if (f32_out) .f32 else x.kind;
    const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * kind.size()), .kind = kind };
    if (m >= 32) {
        try launch.plainRows(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    } else {
        try launch.plain(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    }
    return out;
}

test "routed slabs keep whole input rows inside the grid's y limit and preserve zero ids" {
    try std.testing.expectEqual(@as(usize, 65529), slab(9));
    try std.testing.expectEqual(@as(usize, 65535), slab(1));
    try std.testing.expect(slab(9) % 9 == 0 and slab(9) <= most_yz);
    try std.testing.expectEqual(@as(u64, 0), slabIds(0, 65535));
    try std.testing.expectEqual(@as(u64, 0x1000 + 65529 * 4), slabIds(0x1000, 65529));
}

test "exl3.project refuses K-sharded partials and projectTp refuses non-partial or non-dividing wave counts" {
    var arena = @import("../arena.zig").Arena.counting();
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = counting, .arena = &arena };
    const x: Tensor = .{ .ptr = 0x1000, .kind = .bf16 };
    const h: Matrix = .{ .trellis = 0x2000, .suh = 0x3000, .svh = 0x4000, .halves = 8 };
    const partial_p: Projection = .{ .n = 256, .k = 128, .partial = true, .exl3 = h };
    const whole_p: Projection = .{ .n = 256, .k = 256, .partial = false, .exl3 = h };
    const dummy_vt: collective.Comm.VTable = .{
        .all_reduce = undefined,
        .all_gather = undefined,
        .broadcast = undefined,
        .close = undefined,
    };
    const c2: collective.Comm = .{ .ptr = undefined, .vtable = &dummy_vt, .rank = 0, .world = 2 };
    const c8: collective.Comm = .{ .ptr = undefined, .vtable = &dummy_vt, .rank = 0, .world = 8 };
    try std.testing.expectError(error.BadShape, project(o, x, partial_p, h, 1, false));
    try std.testing.expectError(error.BadShape, project(o, x, partial_p, h, 1, true));
    try std.testing.expectError(error.BadShape, projectTp(o, c2, x, whole_p, h, 1, false));
    try std.testing.expectError(error.BadShape, projectTp(o, c8, x, partial_p, h, 1, false));
}
