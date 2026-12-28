//! DFlash-2 on Muse Glimmer's HIP engine: per-slot tap rings, their features, and the embedding and head it shares.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const snap = @import("snap.zig");

const quant = core.quant;
const dcfg = serve.draft_config;

/// A tap ring's rows: the drafter's window and the rows of one forward past it (a prompt chunk keeps its last ones).
pub fn ringRows(chunk: usize) usize {
    return dcfg.tap_window + chunk;
}

/// One ring row: every tapped layer's residual, bf16.
pub fn rowBytes(taps: usize) usize {
    return taps * c.hidden * 2;
}

/// Device bytes a stream's tap ring takes.
pub fn streamBytes(taps: usize, chunk: usize) usize {
    return ringRows(chunk) * rowBytes(taps);
}

/// The drafter's geometry against this target.
pub fn spec() dcfg.Target {
    return .{ .hidden = c.hidden, .layers = c.layers, .vocab = c.vocab };
}

/// Device bytes the drafter in `dir` takes before any stream: its checkpoint, the widened embedding table, scratch.
pub fn spareBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !usize {
    const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(path);
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    const file: usize = @intCast(stat.size);
    const tables = c.vocab * (c.hidden / quant.nvfp4.group) * 2;
    return file + file / 8 + tables + (512 << 20);
}

/// Acceptance by depth before a stream has its own: the assistant's chains accept about 0.78 a step at every depth.
pub const prior: [15]f64 = @splat(0.78);

pub const Taps = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    spec: dcfg.Taps,
    rings: []hip.DeviceBuffer,
    plan_desc: u64 = 0,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    embed: hip.quant.Projection,
    head: hip.quant.Projection,

    /// Rings for `e`'s slots at `layers`; the engine's embedding codes (scales widened on GPU) and head records.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, dir: []const u8, layers: []const u32) !*Taps {
        _ = io;
        _ = dir;
        if (layers.len == 0 or layers.len > dcfg.max_layers) return error.BadTaps;
        const t = try gpa.create(Taps);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .e = e, .spec = .{ .n = layers.len, .rows = ringRows(eng.round_rows) }, .rings = &.{}, .embed = undefined, .head = undefined };
        errdefer t.freeBuffers();
        for (layers, 0..) |l, i| {
            if (l >= c.layers) return error.BadTaps;
            t.spec.layers[i] = l;
        }
        // Widen the engine's E4M3 embedding group scales to BF16 directly on GPU (exact, zero checkpoint reopen).
        const n_scales = c.vocab * (c.hidden / quant.nvfp4.group);
        var scale_buf = try hip.DeviceBuffer.alloc(&e.driver, n_scales * 2);
        errdefer scale_buf.free();
        try e.ops.e4m3ToBf16(e.stream, e.w.embed.scales, scale_buf.base(), n_scales);
        try t.buffers.append(gpa, scale_buf);
        t.embed = .{ .n = c.vocab, .k = c.hidden, .nvfp4 = .{ .codes = e.w.embed.codes, .scale = scale_buf.base(), .tables = .bf16, .global = e.w.embed.global } };
        // the head is the engine's own WMMA records and FP8 column folds, read in place
        const h = e.w.head;
        t.head = .{ .n = @intCast(h.n), .k = @intCast(h.k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = h.global, .records = h.pack, .col_fold = h.cfold } };
        t.rings = try gpa.alloc(hip.DeviceBuffer, e.streams());
        var made: usize = 0;
        errdefer {
            for (t.rings[0..made]) |*r| r.free();
            gpa.free(t.rings);
        }
        for (t.rings) |*r| {
            r.* = try hip.DeviceBuffer.alloc(&e.driver, t.spec.ringBytes(c.hidden));
            made += 1;
        }
        const n = t.rings.len;
        var pb = try hip.DeviceBuffer.alloc(&e.driver, n * 2 * @sizeOf(u64));
        errdefer pb.free();
        const host = try gpa.alloc(u64, n * 2);
        defer gpa.free(host);
        for (0..n) |i| {
            host[i] = pb.base() + (n + i) * @sizeOf(u64);
            host[n + i] = t.rings[i].base();
        }
        try pb.upload(0, std.mem.sliceAsBytes(host));
        try t.buffers.append(gpa, pb);
        t.plan_desc = pb.base();
        try e.stream.synchronize();
        return t;
    }

    fn freeBuffers(t: *Taps) void {
        for (t.buffers.items) |*b| b.free();
        t.buffers.deinit(t.gpa);
    }

    pub fn deinit(t: *Taps) void {
        if (t.e.taps) |s| if (s.ctx == @as(*anyopaque, @ptrCast(t))) {
            t.e.taps = null;
        };
        t.e.stream.synchronize() catch {};
        for (t.rings) |*r| r.free();
        t.gpa.free(t.rings);
        t.freeBuffers();
        t.gpa.destroy(t);
    }

    /// The engine's hook: every forward then writes its tapped layers' rows into their slots' rings.
    pub fn sink(t: *Taps) eng.TapSink {
        return .{ .ctx = t, .layers = t.spec.layers[0..t.spec.n], .take = take, .takePlan = takePlan };
    }

    /// Slot `slot`'s ring as a kept state reads and writes it.
    pub fn ring(t: *const Taps, slot: usize) snap.TapRing {
        return .{ .base = t.rings[slot].base(), .rows = t.spec.rows, .row = rowBytes(t.spec.n) };
    }

    fn takePlan(ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        // a prompt chunk wider than the ring writes only the rows the ring keeps, so no two rows share one
        const skip = rows -| t.spec.rows;
        const x: hip.ops.Tensor = .{ .ptr = h + skip * c.hidden * 2, .kind = .bf16 };
        const p: hip.plan_ops.Plan = .{
            .args = .{ .pos = pos + skip * 4, .slot = slot + skip * 4, .desc = t.plan_desc, .pages = 1 },
            .rows = rows - skip,
            .slots = t.rings.len,
        };
        try hip.plan_ops.tap(o, x, p, c.hidden, index, t.spec.n, t.spec.rows);
    }

    fn take(ctx: *anyopaque, layer: u32, h: u64, segments: []const eng.Segment, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        var at: usize = 0;
        for (segments) |s| {
            // a prompt chunk wider than the ring writes only the rows the ring keeps, so no two rows share one
            const skip = s.tokens.len -| t.spec.rows;
            const x: hip.ops.Tensor = .{ .ptr = h + (at + skip) * c.hidden * 2, .kind = .bf16 };
            try hip.plan_ops.tapRows(o, x, t.rings[s.slot].base(), s.tokens.len - skip, c.hidden, index, t.spec.n, t.spec.rows, s.p0 + skip);
            at += s.tokens.len;
        }
    }

    /// The handles the drafter shares with the target.
    pub fn target(t: *Taps) serve.draft.Target {
        return .{
            .driver = &t.e.driver,
            .lib = &t.e.launcher,
            .stream = t.e.stream,
            .blas = &t.e.blas,
            .act = .bf16,
            .spec = spec(),
            .embed = t.embed,
            .head = t.head,
            .taps = &t.spec,
            .graphs = t.e.graphs_on,
            .prior = &prior,
            // the assistant's noise block is always 16 rows: a shorter one changes even its first drafts
            .full_block = true,
        };
    }

    /// Rows [start, start + count) of slot `slot`'s ring, `written` the positions it holds (every row a forward wrote).
    pub fn features(t: *const Taps, slot: usize, layers: []const u32, start: u64, count: u32, written: usize) !lanes.backend.Features {
        if (!std.mem.eql(u32, layers, t.spec.layers[0..t.spec.n])) return error.TapsMismatch;
        const end = start + count;
        if (count == 0 or end > written or @max(start, end -| serve.draft_config.tap_window) + t.spec.rows < written) return error.RowsNotHeld;
        return .{
            .buffer = t.rings[slot].base(),
            .offset = start,
            .rows = count,
            .row_bytes = @intCast(rowBytes(t.spec.n)),
            .space = .device,
            .dtype = .bf16,
        };
    }
};

/// Verify forwards timed on the engine's first cache slots before any stream opens: what drafts are priced against.
const Rig = struct {
    e: *eng.Engine,
    t0_ev: hip.Event,
    t1_ev: hip.Event,
    tokens: [eng.round_rows]u32 = @splat(1),

    const Run = struct { r: *Rig, segments: []const eng.Segment, rows: usize };

    fn init(e: *eng.Engine) !Rig {
        var t0_ev = try hip.Event.init(&e.driver, true);
        errdefer t0_ev.deinit();
        const t1_ev = try hip.Event.init(&e.driver, true);
        return .{ .e = e, .t0_ev = t0_ev, .t1_ev = t1_ev };
    }

    fn deinit(r: *Rig) void {
        r.t1_ev.deinit();
        r.t0_ev.deinit();
    }

    /// One verify forward timed with GPU hardware events (immune to host scheduling / futex wakeup jitter).
    fn onceTimed(x: Run) anyerror!f64 {
        const host_t0 = std.Io.Clock.awake.now(x.r.e.io).toNanoseconds();
        try x.r.t0_ev.record(x.r.e.stream);
        _ = try x.r.e.forwardWithArgmax(x.segments, false, x.rows, true);
        try x.r.t1_ev.record(x.r.e.stream);
        try x.r.t1_ev.synchronize();
        x.r.e.meta_used = .{ false, false };
        const host_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(x.r.e.io).toNanoseconds() - host_t0)) / 1e6;
        const gpu_ms: f64 = @floatCast(try hip.Event.elapsedMs(x.r.t0_ev, x.r.t1_ev));
        return if (std.math.isFinite(gpu_ms) and gpu_ms > 0) gpu_ms else host_ms;
    }

    pub fn time(r: *Rig, widths: []const usize) !f64 {
        var segments: [eng.round_rows]eng.Segment = undefined;
        if (widths.len > segments.len or widths.len > r.e.streams()) return error.WindowTooWide;
        var rows: usize = 0;
        for (widths, 0..) |w, i| {
            segments[i] = .{ .slot = i, .tokens = r.tokens[0..w], .p0 = 0 };
            rows += w;
        }
        const run: Run = .{ .r = r, .segments = segments[0..widths.len], .rows = rows };
        // Under calibrating mode, runGraph captures on hit 1: 1 capture+warm run, then steady-state adaptive sampling.
        const warm: usize = if (r.e.calibrating) 1 else @max(serve.costs.runs(rows).warm, 2);
        for (0..warm) |_| _ = try onceTimed(run);
        return sampleSteady(run, onceTimed);
    }
};

/// Adaptive steady-state sampler: takes 2..5 timed runs, stopping once two consecutive runs agree within 1.5%,
/// or taking the median of 5 runs if noisy. Rejects both transient KFD stalls and cold/210W PPT boost spikes.
pub const steady_tol: f64 = 0.015;
pub const max_steady_reps: usize = 5;

pub fn sampleSteady(ctx: anytype, comptime runOnce: fn (@TypeOf(ctx)) anyerror!f64) !f64 {
    var samples: [max_steady_reps]f64 = undefined;
    for (0..max_steady_reps) |i| {
        samples[i] = try runOnce(ctx);
        if (i >= 1) {
            const a = samples[i - 1];
            const b = samples[i];
            const lo = @min(a, b);
            if (lo > 0 and @abs(b - a) <= steady_tol * lo) {
                return 0.5 * (a + b);
            }
        }
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    return samples[max_steady_reps / 2];
}

/// Backward-min monotonicity clamp: if a wider row count finished faster than a narrower one, clamp the inflated
/// narrower entry down rather than propagating an upward stall across wider anchors.
pub fn sanitizeMonotonic(costs: []serve.costs.Cost) void {
    if (costs.len < 2) return;
    var i = costs.len - 1;
    while (i > 0) : (i -= 1) {
        if (costs[i - 1].ms > costs[i].ms) costs[i - 1].ms = costs[i].ms;
    }
}

fn sanitizeSliceMonotonic(vals: []f64) void {
    if (vals.len < 2) return;
    var i = vals.len - 1;
    while (i > 0) : (i -= 1) {
        if (vals[i - 1] > vals[i]) vals[i - 1] = vals[i];
    }
}

/// True when a lone verify window anchor (<=16 rows, memory-bandwidth bound) inverted or spiked implausibly.
pub fn windowAnchorSuspicious(anchor_ms: []const f64, i: usize) bool {
    if (i == 0 or i >= anchor_ms.len) return false;
    const prev = anchor_ms[i - 1];
    const cur = anchor_ms[i];
    if (prev <= 0 or cur <= 0) return true;
    return cur < prev * 0.995 or cur > prev * 1.15;
}

/// True when a shared verify anchor inverted against a wider anchor or spiked super-linearly above its predecessor.
pub fn sharedAnchorSuspicious(shared: []const serve.costs.Cost, i: usize, base_w1_ms: f64) bool {
    if (i >= shared.len) return false;
    const cur = shared[i];
    if (cur.ms <= 0) return true;
    if (i + 1 < shared.len and cur.ms > shared[i + 1].ms * 1.005) return true;
    if (i == 0) return base_w1_ms > 0 and cur.ms > base_w1_ms * 1.15;
    const prev = shared[i - 1];
    if (prev.ms <= 0) return true;
    const width_ratio = @as(f64, @floatFromInt(cur.width)) / @as(f64, @floatFromInt(@max(prev.width, 1)));
    const max_step = @max(1.30, width_ratio * 1.25);
    return cur.ms > prev.ms * max_step;
}

/// Minimum and maximum clock-ramp warmup duration (ms) before timing the first verify anchor.
const min_warm_ms = 300;
const max_warm_ms = 1000;
const warm_tol: f64 = 0.02;
/// Shared-round totals timed across up to `streams` lanes, including 64-row WMMA tile-step edges through 256 rows.
const shared_anchors = [_]u32{ 2, 4, 8, 12, 16, 24, 32, 48, 64, 65, 96, 97, 128, 129, 192, 193, 256 };
/// Anchors timed directly during startup calibration; intermediate flat-tile widths interpolate linearly.
const measure_window_anchors = [_]usize{ 1, 4, 8, 16 };
const measure_shared_anchors = [_]u32{ 2, 16, 32, 64, 65, 96, 97, 128, 129, 192, 193, 256 };

fn splitSharedWidths(lanes_n: usize, total: u32, widths: *[serve.draft.max_streams]usize) usize {
    const n = @min(lanes_n, total);
    for (widths[0..n], 0..) |*w, i| w.* = total / n + @intFromBool(i < total % n);
    return n;
}

/// Time lone verify windows to `widest` and shared anchor totals up to `eng.round_rows` over `streams` lanes.
pub fn measureShared(r: anytype, widest: usize, streams: usize, out: *serve.costs.Costs) !void {
    try serve.costs.windows(r, widest, out);
    out.shareds = 0;
    const lanes_n = @min(streams, serve.draft.max_streams);
    if (lanes_n == 0) return;
    for (shared_anchors) |total| {
        if (total > eng.round_rows or total > lanes_n * widest) break;
        var widths: [serve.draft.max_streams]usize = undefined;
        const n = splitSharedWidths(lanes_n, total, &widths);
        out.shared[out.shareds] = .{ .width = total, .ms = try r.time(widths[0..n]) };
        out.shareds += 1;
    }
}

/// Anchor-based calibration with self-healing spike re-measurement and guaranteed monotonicity.
pub fn measureAnchors(r: anytype, widest: usize, streams: usize, out: *serve.costs.Costs) !void {
    const lim = @min(widest, out.window.len);
    out.windows = lim;
    var anchor_w: [measure_window_anchors.len + 1]usize = undefined;
    var anchor_ms: [measure_window_anchors.len + 1]f64 = undefined;
    var na: usize = 0;
    for (measure_window_anchors) |aw| {
        if (aw > lim) break;
        anchor_w[na] = aw;
        anchor_ms[na] = try r.time(&.{aw});
        na += 1;
    }
    if (na == 0 or anchor_w[na - 1] < lim) {
        anchor_w[na] = lim;
        anchor_ms[na] = try r.time(&.{lim});
        na += 1;
    }
    var win_bad = false;
    for (0..na) |ai| {
        if (windowAnchorSuspicious(anchor_ms[0..na], ai)) {
            win_bad = true;
            break;
        }
    }
    if (win_bad) {
        for (0..na) |ai| anchor_ms[ai] = try r.time(&.{anchor_w[ai]});
    }
    sanitizeSliceMonotonic(anchor_ms[0..na]);
    for (0..lim) |idx| {
        const w = idx + 1;
        var ms_val: f64 = anchor_ms[na - 1];
        for (0..na) |ai| {
            if (w == anchor_w[ai]) {
                ms_val = anchor_ms[ai];
                break;
            }
            if (ai + 1 < na and w > anchor_w[ai] and w < anchor_w[ai + 1]) {
                const frac = @as(f64, @floatFromInt(w - anchor_w[ai])) / @as(f64, @floatFromInt(anchor_w[ai + 1] - anchor_w[ai]));
                ms_val = anchor_ms[ai] + frac * (anchor_ms[ai + 1] - anchor_ms[ai]);
                break;
            }
        }
        out.window[idx] = .{ .width = @intCast(w), .ms = ms_val };
    }
    serve.costs.poolWindowRows(out.window[0..out.windows]);
    out.shareds = 0;
    const lanes_n = @min(streams, serve.draft.max_streams);
    if (lanes_n > 0) {
        for (measure_shared_anchors) |total| {
            if (total > eng.round_rows or total > lanes_n * widest) break;
            var widths: [serve.draft.max_streams]usize = undefined;
            const n = splitSharedWidths(lanes_n, total, &widths);
            out.shared[out.shareds] = .{ .width = total, .ms = try r.time(widths[0..n]) };
            out.shareds += 1;
        }
        const base_w1 = if (na > 0) anchor_ms[0] else 0;
        for (0..2) |_| {
            var any_bad = false;
            for (0..out.shareds) |si| {
                if (!sharedAnchorSuspicious(out.shared[0..out.shareds], si, base_w1)) continue;
                any_bad = true;
                var widths: [serve.draft.max_streams]usize = undefined;
                const n = splitSharedWidths(lanes_n, out.shared[si].width, &widths);
                out.shared[si].ms = try r.time(widths[0..n]);
            }
            if (!any_bad) break;
        }
        sanitizeMonotonic(out.shared[0..out.shareds]);
    }
}

/// Lone verify windows to `widest` rows and shared rounds over the engine's slots, timed into `out`.
pub fn measure(e: *eng.Engine, widest: usize, out: *serve.costs.Costs) !void {
    const slots = @min(e.streams(), serve.draft.max_streams);
    var opened: usize = 0;
    defer for (0..opened) |i| e.kv.close(i);
    while (opened < slots) : (opened += 1) try e.kv.open(opened, eng.round_rows);
    e.calibrating = true;
    defer e.calibrating = false;
    var r = try Rig.init(e);
    defer r.deinit();
    // Ramp card clocks to steady state on widest-row rounds until min_warm_ms has elapsed AND consecutive runs converge.
    const warm_seg = [_]eng.Segment{.{ .slot = 0, .tokens = r.tokens[0..widest], .p0 = 0 }};
    const warm_run: Rig.Run = .{ .r = &r, .segments = &warm_seg, .rows = widest };
    const warm_start = std.Io.Clock.awake.now(e.io).toNanoseconds();
    var prev_warm_ms: f64 = 0;
    var warm_iters: usize = 0;
    while (true) : (warm_iters += 1) {
        const dt = try Rig.onceTimed(warm_run);
        const elapsed_ns = std.Io.Clock.awake.now(e.io).toNanoseconds() - warm_start;
        if (elapsed_ns >= max_warm_ms * std.time.ns_per_ms) break;
        if (warm_iters >= 2 and elapsed_ns >= min_warm_ms * std.time.ns_per_ms) {
            const lo = @min(prev_warm_ms, dt);
            if (lo > 0 and @abs(dt - prev_warm_ms) <= warm_tol * lo) break;
        }
        prev_warm_ms = dt;
    }
    try measureAnchors(&r, widest, slots, out);
}

/// The timed costs as the lane core reads them: lone windows guard plain decode, shared rounds price shared drafts.
pub fn applyCosts(m: *lanes.Model, costs: *const serve.costs.Costs) void {
    if (costs.windows > 0) {
        m.window_costs = costs.window[0..costs.windows];
        m.plain_guard = true;
    }
    if (costs.shareds > 0) {
        m.shared_costs = costs.shared[0..costs.shareds];
        m.window_costs_lone = true;
    }
}

test "muse_glimmer hip draft: a ring holds the drafter's window and a chunk; features hold only written rows" {
    try std.testing.expectEqual(@as(usize, 2048 + 1024), ringRows(1024));
    try std.testing.expectEqual(@as(usize, 5 * 6656 * 2), rowBytes(5));
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(1024) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    try std.testing.expectError(error.TapsMismatch, t.features(0, &.{1}, 0, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 8, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 0, 4, 4000));
    const long = try t.features(0, &.{ 1, 13 }, 0, 4000, 4000);
    try std.testing.expectEqual(@as(u32, 4000), long.rows);
    const f = try t.features(0, &.{ 1, 13 }, 6, 4, 10);
    try std.testing.expectEqual(@as(u64, 6), f.offset);
    try std.testing.expectEqual(@as(u32, 2 * 6656 * 2), f.row_bytes);
}

test "muse_glimmer hip draft: shared cost anchors span 2..256 rows across 16 streams" {
    const Fake = struct {
        pub fn time(_: @This(), widths: []const usize) !f64 {
            var rows: usize = 0;
            for (widths) |w| rows += w;
            return @floatFromInt(rows);
        }
    };
    var out: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 16, &out);
    try std.testing.expectEqual(@as(usize, 16), out.windows);
    try std.testing.expectEqual(shared_anchors.len, out.shareds);
    try std.testing.expectEqual(@as(u32, 256), out.shared[out.shareds - 1].width);
    try std.testing.expectApproxEqAbs(@as(f64, 256), out.shared[out.shareds - 1].ms, 1e-12);
    var narrow: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 4, &narrow);
    try std.testing.expectEqual(@as(u32, 64), narrow.shared[narrow.shareds - 1].width);
}

test "muse_glimmer hip draft: a long prompt's absorb asks only the drafter's reach, which the ring holds" {
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(eng.round_rows) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    var cfg: dcfg.Config = undefined;
    cfg.window = dcfg.tap_window; // the assistant's sliding_window, the most a config takes
    const reach = cfg.promptReach();
    // lanes' absorbPrompt asks rows [len - 1 - reach, len - 1): lane E's 5,744-token repro, OpenCode's 10K, 128K
    for ([_]u64{ 3073, 5744, 10240, 131072 }) |len| {
        const from = (len - 1) - reach;
        const f = try t.features(0, &.{ 1, 13 }, from, reach, len);
        try std.testing.expectEqual(from, f.offset);
        try std.testing.expectEqual(reach, f.rows);
    }
}

test "muse_glimmer hip draft: sampleSteady converges on clean pairs, 210W PPT settle, preemption spikes, and noisy medians" {
    const Seq = struct {
        vals: []const f64,
        idx: *usize,
        fn run(s: @This()) anyerror!f64 {
            const v = s.vals[s.idx.*];
            s.idx.* += 1;
            return v;
        }
    };
    // Clean pair stops after 2 calls.
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 25.5, 25.6, 99.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 2), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 25.55), got, 1e-9);
    }
    // 210W PPT boost on rep 0 then steady settle on reps 1..2.
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 84.0, 87.3, 87.5 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 87.4), got, 1e-9);
    }
    // Preemption spike on rep 0 rejected cleanly.
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 314.0, 54.1, 54.2 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 54.15), got, 1e-9);
    }
    // Noisy 5 reps falls back to median.
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 60.0, 34.0, 48.0, 35.0, 42.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 5), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 42.0), got, 1e-9);
    }
}

test "muse_glimmer hip draft: measureAnchors re-measures spiked anchors and guarantees monotonic costs" {
    const FaultyRig = struct {
        calls: [257]usize = @splat(0),
        spike_w16: bool = false,
        spike_s64: bool = false,
        spike_s192: bool = false,
        persistent_s64: bool = false,

        fn trueCost(rows: usize) f64 {
            return switch (rows) {
                1 => 25.5,
                2 => 25.6,
                4 => 25.7,
                8 => 25.9,
                16 => 26.3,
                32 => 27.4,
                64 => 30.0,
                65 => 30.8,
                96 => 34.2,
                97 => 34.8,
                128 => 39.7,
                129 => 40.5,
                192 => 54.0,
                193 => 55.2,
                256 => 67.5,
                else => 25.5 + @as(f64, @floatFromInt(rows)) * 0.16,
            };
        }

        pub fn time(self: *@This(), widths: []const usize) !f64 {
            var rows: usize = 0;
            for (widths) |w| rows += w;
            const call = self.calls[rows];
            self.calls[rows] += 1;
            const base = trueCost(rows);
            if (self.spike_w16 and rows == 16 and widths.len == 1 and call == 0) return 41.49;
            if (self.spike_s64 and rows == 64 and call == 0) return 60.40;
            if (self.spike_s192 and rows == 192 and call == 0) return 314.08;
            if (self.persistent_s64 and rows == 64) return 60.40;
            return base;
        }
    };
    // Reproduces 300W #2 (w16 spike), 210W #4 (s64 spike), and 300W #3 (s192 6x spike): all self-heal on re-measure.
    {
        var rig: FaultyRig = .{ .spike_w16 = true, .spike_s64 = true, .spike_s192 = true };
        var out: serve.costs.Costs = .{};
        try measureAnchors(&rig, 16, 16, &out);
        try std.testing.expectApproxEqAbs(@as(f64, 26.3), out.window[15].ms, 1e-6);
        for (out.shared[0..out.shareds]) |sc| {
            if (sc.width == 64) try std.testing.expectApproxEqAbs(@as(f64, 30.0), sc.ms, 1e-6);
            if (sc.width == 192) try std.testing.expectApproxEqAbs(@as(f64, 54.0), sc.ms, 1e-6);
        }
        for (1..out.shareds) |i| try std.testing.expect(out.shared[i - 1].ms <= out.shared[i].ms);
    }
    // Even if a stall persists across retries, backward-min monotonicity prevents inversions (s64 <= s65).
    {
        var rig: FaultyRig = .{ .persistent_s64 = true };
        var out: serve.costs.Costs = .{};
        try measureAnchors(&rig, 16, 16, &out);
        for (1..out.shareds) |i| try std.testing.expect(out.shared[i - 1].ms <= out.shared[i].ms);
        for (out.shared[0..out.shareds]) |sc| {
            if (sc.width == 64) try std.testing.expectApproxEqAbs(@as(f64, 30.8), sc.ms, 1e-6);
        }
    }
}
