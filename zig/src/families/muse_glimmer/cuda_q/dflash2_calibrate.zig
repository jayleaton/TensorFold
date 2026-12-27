//! Muse Glimmer 1.5 DFlash-2 startup calibration: draft block and target verify cost curves.
const std = @import("std");
const lanes = @import("lanes");
const mdl = @import("model.zig");
const dc = @import("dflash2_config.zig");
const df = @import("dflash2.zig");
const run = @import("dflash2_run.zig");

const dr = lanes.drafter;
const Drafter = df.Drafter;
const Lane = dc.Lane;
const draft_depth = dc.draft_depth;
const max_batch = dc.max_batch;
const windows = dc.windows;

/// Warm drafter kernels and time draft block + target verify windows 1..16 on slot 0.
pub fn calibrate(self: *Drafter) !dr.Facts {
    if (self.pool.items.len == 0) try self.reserve(1);
    const l = self.pool.items[0];
    const one = [_]*Lane{l};
    const p = [_]u32{0};
    const a = [_]u64{0};
    var block_ms_samples: [2]f64 = undefined;
    for (0..3) |run_i| {
        const t0 = nowNs(self.io);
        try run.runBlock(self, &one, &p, &a);
        try self.s.synchronize();
        if (run_i > 0) block_ms_samples[run_i - 1] = msSince(self.io, t0);
    }
    const block_ms = @min(block_ms_samples[0], block_ms_samples[1]);
    // The block's graph at every stream count, so no round waits for a capture
    const same: [max_batch]*Lane = @splat(l);
    const none: [max_batch]u32 = @splat(0);
    const at0: [max_batch]u64 = @splat(0);
    for (2..@min(max_batch, self.m.slots) + 1) |n| try run.runBlock(self, same[0..n], none[0..n], at0[0..n]);
    try self.s.synchronize();
    try l.ring.fill8(0, self.s.handle);
    self.step_ms = block_ms / @as(f64, @floatFromInt(draft_depth));

    // Time target verify window at widest (16 rows) on slot 0 (temporarily mapping page 0 if paged);
    // verify windows 1..16 stream the same weights and are priced uniformly at the widest.
    const mapped = self.m.paged and self.m.caps[0] == 0;
    if (mapped) try self.m.mapPages(self.s, 0, &.{0}, 0);
    defer if (mapped) self.m.unmapPages(self.s, 0);

    const ids: [windows]u32 = @splat(0);
    var widest_ms: [2]f64 = undefined;
    for (0..3) |run_i| {
        const t0 = nowNs(self.io);
        try mdl.forward(self.m, self.tk, self.s, &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..windows] }}, false, 0, windows);
        try self.s.synchronize();
        if (run_i > 0) widest_ms[run_i - 1] = msSince(self.io, t0);
    }
    const widest = @min(widest_ms[0], widest_ms[1]);
    for (1..windows + 1) |w| self.costs[w - 1] = .{ .width = @intCast(w), .ms = widest };
    self.n_costs = windows;

    // Rows past the windows: <=16-row chains matching a shared round, bounded by attn_po_rows per segment group.
    // Measure tile-boundary anchors (warm on each new tile regime), linearly interpolate flat interior points.
    const wide: [dc.shared_widths[dc.shared_widths.len - 1]]u32 = @splat(0);
    var chs: [max_batch]mdl.Chain = undefined;
    var measured: [dc.shared_widths.len]bool = @splat(false);
    for (dc.shared_widths, &self.shared, &measured) |w, *cost, *done| {
        const warm_anchor = (w == 17 or w == 65 or w == 129 or w == 193);
        const direct = warm_anchor or (w == 64 or w == 128 or w == 192 or w == 256);
        if (!direct) {
            cost.* = .{ .width = w, .ms = 0 };
            continue;
        }
        var nc: usize = 0;
        var at: usize = 0;
        while (at < w) : (nc += 1) {
            const n = @min(@as(usize, windows), w - at);
            chs[nc] = .{ .slot = 0, .p0 = at, .tokens = wide[at .. at + n] };
            at += n;
        }
        const reps: usize = if (warm_anchor) 2 else 1;
        var ms: f64 = 0;
        for (0..reps) |_| {
            const t0 = nowNs(self.io);
            try mdl.forward(self.m, self.tk, self.s, chs[0..nc], false, 0, w);
            try self.s.synchronize();
            ms = msSince(self.io, t0);
        }
        cost.* = .{ .width = w, .ms = ms };
        done.* = true;
    }
    for (dc.shared_widths, 0..) |w, i| {
        if (measured[i]) continue;
        var lo = i;
        while (lo > 0 and !measured[lo]) lo -= 1;
        var hi = i;
        while (hi + 1 < dc.shared_widths.len and !measured[hi]) hi += 1;
        const w_lo: f64 = @floatFromInt(dc.shared_widths[lo]);
        const w_hi: f64 = @floatFromInt(dc.shared_widths[hi]);
        const t = (@as(f64, @floatFromInt(w)) - w_lo) / (w_hi - w_lo);
        self.shared[i] = .{ .width = w, .ms = self.shared[lo].ms + t * (self.shared[hi].ms - self.shared[lo].ms) };
    }
    self.n_shared = dc.shared_widths.len;
    std.log.info("Muse Glimmer 1.5 DFlash-2 shared verify: 17/24/32/48/64/65/96/128/129/192/193/256 rows in {d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2} ms", .{
        self.shared[0].ms, self.shared[1].ms, self.shared[2].ms, self.shared[3].ms, self.shared[4].ms,  self.shared[5].ms,
        self.shared[6].ms, self.shared[7].ms, self.shared[8].ms, self.shared[9].ms, self.shared[10].ms, self.shared[11].ms,
    });
    std.log.info("Muse Glimmer 1.5 DFlash-2 calibrated: verify 1..16 rows in {d:.2}..{d:.2} ms, draft block {d:.2} ms ({d:.3} ms/draft)", .{
        self.costs[0].ms, self.costs[windows - 1].ms, block_ms, self.step_ms,
    });
    return self.facts();
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn msSince(io: std.Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
}
