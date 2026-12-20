//! Whole-block hold costs by stream count, for the depth rule's per-round price.
const std = @import("std");
const lanes = @import("lanes");
const draft = @import("draft.zig");

const dr = lanes.drafter;
const Draft = draft.Draft;
const Ctx = draft.context.Ctx;

/// Stream counts a whole-block hold is timed at.
pub const counts = [_]usize{ 1, 2, 4, 8, 16 };

/// Whole-block holds of 1, 2, 4, 8 and 16 pooled contexts at once (as many as the pool and a frame hold), timed.
pub fn time(d: *Draft) !void {
    if (!d.t.full_block) return;
    var items: [counts[counts.len - 1]]dr.Hold = undefined;
    var contexts: [items.len]*Ctx = undefined;
    d.n_holds = 0;
    for (counts) |n| {
        if (n > d.pool.items.len or n > d.frame_streams) break;
        for (items[0..n], contexts[0..n], d.pool.items[0..n]) |*it, *ctx, o| {
            ctx.* = &o.ctx;
            o.ctx.clear();
            try d.absorbRows(&o.ctx, d.blank.base(), 1, 0, 1, null);
            it.* = .{ .stream = undefined, .pending = 0, .position = 2, .depth = @intCast(d.c.block - 1) };
        }
        var quickest = std.math.inf(f64);
        for (0..4) |_| {
            const t0 = std.Io.Clock.awake.now(d.io);
            try d.frames(items[0..n], contexts[0..n]);
            quickest = @min(quickest, draft.ms(d.io, t0));
        }
        for (d.pool.items[0..n]) |o| o.ctx.clear();
        d.holds[d.n_holds] = .{ .streams = @intCast(n), .depth = @intCast(d.c.block - 1), .ms = quickest };
        d.n_holds += 1;
        std.log.info("dflash2 hip: whole-block hold of {d} streams {d:.2} ms", .{ n, quickest });
    }
}
