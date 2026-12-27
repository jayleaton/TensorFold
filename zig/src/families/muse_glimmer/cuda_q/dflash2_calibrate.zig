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
    var block_ms_samples: [3]f64 = undefined;
    for (0..4) |run_i| {
        const t0 = nowNs(self.io);
        try run.runBlock(self, &one, &p, &a);
        try self.s.synchronize();
        if (run_i > 0) block_ms_samples[run_i - 1] = msSince(self.io, t0);
    }
    std.mem.sort(f64, &block_ms_samples, {}, std.sort.asc(f64));
    const block_ms = block_ms_samples[1];
    // The block's graph at every stream count, so no round waits for a capture
    const same: [max_batch]*Lane = @splat(l);
    const none: [max_batch]u32 = @splat(0);
    const at0: [max_batch]u64 = @splat(0);
    for (2..@min(max_batch, self.m.slots) + 1) |n| try run.runBlock(self, same[0..n], none[0..n], at0[0..n]);
    try self.s.synchronize();
    try l.ring.fill8(0, self.s.handle);
    self.step_ms = block_ms / @as(f64, @floatFromInt(draft_depth));

    // Time target verify windows 1..16 on slot 0 (temporarily mapping page 0 if paged)
    const mapped = self.m.paged and self.m.caps[0] == 0;
    if (mapped) try self.m.mapPages(self.s, 0, &.{0}, 0);
    defer if (mapped) self.m.unmapPages(self.s, 0);

    const ids: [windows]u32 = @splat(0);
    for (1..windows + 1) |w| {
        var ms: [3]f64 = undefined;
        for (0..4) |run_i| {
            const t0 = nowNs(self.io);
            try mdl.forward(self.m, self.tk, self.s, &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..w] }}, false, 0, w);
            try self.s.synchronize();
            if (run_i > 0) ms[run_i - 1] = msSince(self.io, t0);
        }
        std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
        self.costs[w - 1] = .{ .width = @intCast(w), .ms = ms[1] };
    }
    self.n_costs = windows;
    // Verify windows 1..16 stream the same weights; price each at the widest so noise cannot shorten drafts.
    const widest = std.mem.max(f64, blk: {
        var ms: [windows]f64 = undefined;
        for (self.costs[0..windows], &ms) |cc, *o| o.* = cc.ms;
        break :blk &ms;
    });
    for (self.costs[0..windows]) |*cc| cc.ms = widest;

    // Rows past the windows: <=16-row chains matching a shared round, bounded by attn_po_rows per segment group
    const wide: [dc.shared_widths[dc.shared_widths.len - 1]]u32 = @splat(0);
    var chs: [max_batch]mdl.Chain = undefined;
    for (dc.shared_widths, &self.shared) |w, *cost| {
        var nc: usize = 0;
        var at: usize = 0;
        while (at < w) : (nc += 1) {
            const n = @min(@as(usize, windows), w - at);
            chs[nc] = .{ .slot = 0, .p0 = at, .tokens = wide[at .. at + n] };
            at += n;
        }
        var ms: [3]f64 = undefined;
        for (0..4) |run_i| {
            const t0 = nowNs(self.io);
            try mdl.forward(self.m, self.tk, self.s, chs[0..nc], false, 0, w);
            try self.s.synchronize();
            if (run_i > 0) ms[run_i - 1] = msSince(self.io, t0);
        }
        std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
        cost.* = .{ .width = w, .ms = ms[1] };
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
