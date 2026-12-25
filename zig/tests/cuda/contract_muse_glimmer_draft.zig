//! Muse Glimmer 1.5's DFlash-2 block attention and top-16 partials under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const bfr = core.bf16_round;
const Iv = ref.Iv;
const Sums = ref.Sums;
const unit = ref.unit;

const D = 128;
const heads = 32;
const kv_heads = 8;
const group = heads / kv_heads;
const block = 16;
const span = 2048;
const ring_rows = 2176;
const chunk = 128;
const chunks = (span + block - 1 + 2 * (chunk - 1)) / chunk;
const width = heads * D;
const half = ring_rows * kv_heads * D;
const attn_shared = chunk * D * 2 + group * block * (D * 2 + 8);
const attn_1pass_shared = 2 * 64 * D * 2 + group * block * (64 * 2 + 16);
const scale: f32 = 1.0 / @sqrt(@as(f32, D));

const Segment = extern struct { ring: u64, anchor: i32, from: i32, span: i32, rows: i32 };
const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };

fn int(x: usize) c_int {
    return @intCast(x);
}

// --- block attention ---

const AttnEntry = struct { name: []const u8, part: [:0]const u8, control: bool = true, one_pass: bool = false };

const attn_entries = [_]AttnEntry{
    .{ .name = "cuda muse_glimmer tf_mg_draft_attn_part (16-row blocks over a 2,048-key window, merged)", .part = "tf_mg_draft_attn_part", .control = false },
    .{ .name = "control: muse_glimmer tf_mg_draft_attn_part's window starts one key low", .part = "tf_ctl_mg_draft_attn_floor" },
    .{ .name = "control: muse_glimmer tf_mg_draft_attn_part leaves the block's own rows out", .part = "tf_ctl_mg_draft_attn_no_block" },
    .{ .name = "cuda muse_glimmer tf_mg_draft_attn_1pass (16-row blocks over a 2,048-key window, single pass)", .part = "tf_mg_draft_attn_1pass", .control = false, .one_pass = true },
    .{ .name = "control: muse_glimmer tf_mg_draft_attn_1pass's window starts one key low", .part = "tf_ctl_mg_draft_attn_1pass_floor", .one_pass = true },
    .{ .name = "control: muse_glimmer tf_mg_draft_attn_1pass leaves the block's own rows out", .part = "tf_ctl_mg_draft_attn_1pass_no_block", .one_pass = true },
};

/// Rows: streams; k: stream 0's end. 16 short streams, 4 past a wrapped ring, the first block, window edges.
const attn_served = [_]c.Shape{
    .{ .rows = 16, .n = width, .k = 616 }, .{ .rows = 4, .n = width, .k = 9999 },  .{ .rows = 1, .n = width, .k = 16 },
    .{ .rows = 1, .n = width, .k = 2064 }, .{ .rows = 1, .n = width, .k = 20016 },
};

/// A score's 8 mma steps and its scale, a value's 8 over a chunk, then the chunks.
fn attnDepth(_: c.Shape) usize {
    return 32 + 32 + chunks;
}

/// Stream i's block at anchor(0) >> i plus 37 i; odd streams see from a floor above their window's start.
fn segmentOf(k: usize, i: usize) Segment {
    const anchor = ((k - block) >> @intCast(i)) + 37 * i;
    const from = if (i % 2 == 0) 0 else if (anchor > span / 2) anchor - span / 2 else anchor / 2;
    return .{ .ring = 0, .anchor = @intCast(anchor), .from = @intCast(from), .span = span, .rows = ring_rows };
}

/// Row r's keys: max(p + 1 - span, from) to anchor + 16, p = anchor + r.
fn keysOf(s: Segment, r: usize) struct { lo: usize, hi: usize } {
    const lo = @max(@as(i64, s.anchor) + @as(i64, @intCast(r)) + 1 - s.span, s.from);
    return .{ .lo = @intCast(@max(lo, 0)), .hi = @intCast(s.anchor + block) };
}

const Attn = struct {
    entry: AttnEntry,
    part: cuda.Function,
    merge: cuda.Function,
    streams: usize = 0,
    segs: []Segment = &.{},
    q: []u16 = &.{},
    rings: []u16 = &.{}, // stream s's ring at 2 s half: K then V
    dev: [6]u64 = undefined, // q, segs, pm, pl, po, out

    pub const sums = {};

    pub fn spec(self: *const Attn) c.Spec {
        return .{ .name = self.entry.name, .accum = .f32, .depth = attnDepth, .out = .bf16, .served = &attn_served, .sums = .{} };
    }

    pub fn control(self: *const Attn) ?g.Gate {
        return if (self.entry.control) .shapes else null;
    }

    pub fn free(self: *Attn, a: std.mem.Allocator) void {
        a.free(self.segs);
        self.segs = &.{};
        a.free(self.q);
        self.q = &.{};
        a.free(self.rings);
        self.rings = &.{};
    }

    fn slot(pos: usize, kv: usize) usize {
        return (pos % ring_rows * kv_heads + kv) * D;
    }

    fn at(self: *Attn, s: usize, row: usize, kv: usize, d: usize, v: bool) *u16 {
        const pos = @as(usize, @intCast(self.segs[s].anchor)) + row;
        return &self.rings[2 * s * half + (if (v) @as(usize, half) else 0) + slot(pos, kv) + d];
    }

    pub fn prepare(self: *Attn, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != width or shape.k < block) return false;
        self.free(a);
        self.streams = shape.rows;
        self.segs = try a.alloc(Segment, shape.rows);
        for (self.segs, 0..) |*s, i| s.* = segmentOf(shape.k, i);
        self.q = try a.alloc(u16, shape.rows * block * width);
        self.rings = try a.alloc(u16, shape.rows * 2 * half);
        for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32));
        for (0..shape.rows) |s| {
            const ks = self.rings[2 * s * half ..][0..half];
            const vs = self.rings[(2 * s + 1) * half ..][0..half];
            for (ks) |*x| x.* = c.toBf16(rng.floatNorm(f32));
            if (fill == .stress) { // one key everywhere: every weight exactly 1, the sums integers
                for (1..ring_rows) |row| @memcpy(ks[row * kv_heads * D ..][0 .. kv_heads * D], ks[0 .. kv_heads * D]);
                stressValues(vs, self.segs[s], rng);
            } else for (vs, 0..) |*x, i| {
                x.* = c.toBf16(if (i % D < D / 2) 1 + 0.25 * rng.floatNorm(f32) else rng.floatNorm(f32));
            }
        }
        if (fill == .nonfinite and shape.rows >= 3) {
            self.at(0, 3, 0, 11, false).* = c.toBf16(ref.nan);
            self.at(1, 5, 3, 7, true).* = c.toBf16(-ref.inf);
            self.q[((2 * block + 4) * heads + 25) * D + 40] = c.toBf16(ref.inf);
        }
        for (self.segs, 0..) |*s, i| s.ring = try ref.input(rig, self.rings[2 * i * half ..][0 .. 2 * half]);
        self.dev[0] = try ref.input(rig, self.q);
        self.dev[1] = try ref.input(rig, self.segs);
        const parts = shape.rows * block * heads * chunks;
        self.dev[2] = try rig.scratch(parts * 4);
        self.dev[3] = try rig.scratch(parts * 4);
        self.dev[4] = try rig.scratch(parts * D * 4);
        self.dev[5] = try rig.output(shape.rows * block * width * 2);
        return true;
    }

    /// Gate 4's values: odd integers to 255, then negated (+1 on 8): small exact sums, big partials, all exact in fp32.
    fn stressValues(v: []u16, s: Segment, rng: std.Random) void {
        @memset(v, 0);
        const lo = keysOf(s, 0).lo;
        const n = keysOf(s, 0).hi - lo;
        for (0..kv_heads * D) |e| for (0..n) |j| {
            const to = &v[slot(lo + j, 0) + e];
            if (j < n / 2) {
                to.* = c.toBf16(@floatFromInt(2 * rng.uintLessThan(u32, 128) + 1));
            } else if (j < 2 * (n / 2)) {
                to.* = c.toBf16((if (j - n / 2 < 8) @as(f32, 1) else 0) - c.fromBf16(v[slot(lo + j - n / 2, 0) + e]));
            } else to.* = c.toBf16(1);
        };
    }

    pub fn run(self: *Attn, rig: *rig_.Rig) !void {
        if (self.entry.one_pass) {
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[5] }) |v| a.add(v);
            a.add(int(kv_heads));
            a.add(scale);
            try cuda.launch.launch(self.part, .{ .grid = .{ .x = kv_heads, .y = @intCast(self.streams), .z = 1 }, .block = .{ .x = 256 }, .shared = attn_1pass_shared }, rig.s, &a);
            return;
        }
        var a: cuda.Args = .{};
        for (self.dev[0..5]) |v| a.add(v);
        a.add(int(kv_heads));
        a.add(int(chunks));
        a.add(scale);
        try cuda.launch.launch(self.part, .{ .grid = .{ .x = kv_heads, .y = @intCast(self.streams), .z = chunks }, .block = .{ .x = 256 }, .shared = attn_shared }, rig.s, &a);
        var b: cuda.Args = .{};
        for (self.dev[2..6]) |v| b.add(v);
        b.add(int(self.streams * block));
        b.add(int(heads));
        b.add(int(chunks));
        try cuda.launch.launch(self.merge, .{ .grid = .{ .x = @intCast(self.streams * block * heads / 8) }, .block = .{ .x = 256 } }, rig.s, &b);
    }

    pub fn count(self: *Attn) usize {
        return self.streams * block * width;
    }

    /// Each (stream, row, head) in float64, and the range the fp32 dots and the bf16 weights allow.
    pub fn solve(self: *Attn, a: std.mem.Allocator, how: Sums, out: []Iv) !void {
        const most = span + block;
        const w = try a.alloc(f64, most);
        defer a.free(w);
        const slab = try a.alloc(f64, if (how.sim != null) D * most else 0);
        defer a.free(slab);
        for (self.segs, 0..) |seg, s| {
            const ks = self.rings[2 * s * half ..][0..half];
            const vs = self.rings[(2 * s + 1) * half ..][0..half];
            for (0..block) |r| {
                const keys = keysOf(seg, r);
                const nk = keys.hi - keys.lo;
                const row_out = out[(s * block + r) * width ..][0..width];
                if (how.sim) |sim| {
                    for (0..kv_heads) |kv| {
                        for (keys.lo..keys.hi, 0..) |p, j| for (vs[slot(p, kv)..][0..D], 0..) |v, d| {
                            slab[d * most + j] = c.fromBf16(v);
                        };
                        for (0..D) |d| {
                            const m = core.contract.rows.sumIn(sim.acc, sim.order, slab[d * most ..][0..nk]) / @as(f64, @floatFromInt(nk));
                            for (0..group) |hh| row_out[(kv * group + hh) * D + d] = Iv.of(m);
                        }
                    }
                    continue;
                }
                for (0..heads) |h| {
                    const q = self.q[((s * block + r) * heads + h) * D ..][0..D];
                    try solveHead(q, ks, vs, h / group, keys.lo, keys.hi, w, how.exact, row_out[h * D ..][0..D]);
                }
            }
        }
    }

    fn solveHead(q: *const [D]u16, ks: []const u16, vs: []const u16, kv: usize, lo: usize, hi: usize, w: []f64, exact: bool, out: *[D]Iv) !void {
        var qs: [D]f64 = undefined;
        for (&qs, q) |*x, b| x.* = @as(f64, scale) * c.fromBf16(b);
        var top: f64 = -std.math.inf(f64);
        var low: f64 = std.math.inf(f64);
        var amax: f64 = 0;
        for (lo..hi, 0..) |p, j| {
            var dot: f64 = 0;
            var abs: f64 = 0;
            for (qs, ks[slot(p, kv)..][0..D]) |x, kb| {
                const t = x * c.fromBf16(kb);
                dot += t;
                abs += @abs(t);
            }
            w[j] = dot;
            if (dot > top) top = dot; // fmaxf: a NaN score is never the max
            if (dot < low) low = dot;
            if (abs > amax) amax = abs;
        }
        var total: f64 = 0;
        var num: [D]f64 = @splat(0);
        var mag: [D]f64 = @splat(0);
        var vmax: [D]f64 = @splat(0);
        for (lo..hi, w[0 .. hi - lo]) |p, *x| {
            x.* = @exp(x.* - top);
            total += x.*;
            for (vs[slot(p, kv)..][0..D], 0..) |vb, d| {
                const v: f64 = c.fromBf16(vb);
                num[d] += x.* * v;
                mag[d] += x.* * @abs(v);
                vmax[d] = @max(vmax[d], @abs(v));
            }
        }
        // E: a score's error, its 8 mma steps at two truncations each and its scale's rounding
        const E = c.gamma(34, unit) * amax;
        // a weight: its exp's argument and 2 ulps, the chunk's rescale the same, its bf16 rounding
        const eps = std.math.pow(f64, @exp(unit * (top - low + 2 * E)) * (1 + 4 * unit), 2) * (1 + 0x1p-9);
        // a chunk's 8 mma steps, the merge's products and sums, the division
        const delta = @exp(2 * E) * eps * (1 + c.gamma(34 + 2 * chunks, unit)) * (1 + 4 * unit) - 1;
        for (out, num, mag, vmax) |*x, nm, mg, vm| {
            const m = nm / total;
            if (!std.math.isFinite(m)) {
                x.* = Iv.of(m);
                continue;
            }
            const dev = if (exact) 0 else 2 * delta * (mg / total) / (1 - delta);
            const tiny = @as(f64, @floatFromInt(hi - lo)) * 0x1p-133 * (1 + vm) / total;
            const B = dev + unit * (@abs(m) + dev) + tiny;
            x.* = .{ .m = m, .lo = bfr.bf16(m - B), .hi = bfr.bf16(m + B) };
        }
    }
};

// --- top-16 partials ---

const keep = 16;
const parts_row = 16;

const top_served = [_]c.Shape{ .{ .rows = 240, .n = 202048, .k = 1 }, .{ .rows = 15, .n = 202048, .k = 1 }, .{ .rows = 5, .n = 202048, .k = 1 } };

const P = struct { v: f32, id: u32 };

fn first(_: void, a: P, b: P) bool {
    return a.v > b.v or (a.v == b.v and a.id < b.id);
}

const Top = struct {
    control_: bool,
    part: cuda.Function,
    shape: c.Shape = undefined,
    l: []u16 = &.{},
    dev: [4]u64 = undefined, // logits, values, ids, nonfinite flags

    pub fn spec(self: *const Top) c.Spec {
        return .{
            .name = if (self.control_) "control: muse_glimmer tf_mg_draft_topk_part orders ties by the higher id" else "cuda muse_glimmer tf_mg_draft_topk_part (a row's 16 vocabulary chunks, 16 best each)",
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "a chunk's 16 largest (value desc, id asc) as a host sort gives them; a chunk holding a NaN or infinity sets its flag and its places are not read" },
            .tiles = .{ .{}, .{ .size = 256 * 8 * parts_row, .step = 8, .min = 8 }, .{} },
            .served = &top_served,
        };
    }

    pub fn control(self: *const Top) ?g.Gate {
        return if (self.control_) .shapes else null;
    }

    pub fn free(self: *Top, a: std.mem.Allocator) void {
        a.free(self.l);
        self.l = &.{};
    }

    /// Rows in turn: normal; 1/16 steps (ties by id); 3 levels (more ties than the list holds); one value.
    pub fn prepare(self: *Top, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 8 != 0 or shape.n > 256 * 8 * 7 * parts_row) return false;
        self.free(a);
        self.shape = shape;
        self.l = try a.alloc(u16, shape.rows * shape.n);
        for (0..shape.rows) |r| for (self.l[r * shape.n ..][0..shape.n]) |*x| {
            x.* = c.toBf16(switch (r % 4) {
                0 => 4 * rng.floatNorm(f32),
                1 => @as(f32, @floatFromInt(rng.uintLessThan(u32, 512))) / 16 - 16,
                2 => @floatFromInt(rng.uintLessThan(u32, 3)),
                else => -2,
            });
        };
        if (fill == .nonfinite) for ([_]f32{ ref.nan, ref.inf, -ref.inf, ref.nan }, 0..) |x, k| {
            self.l[(k % shape.rows) * shape.n + (k * 37) % shape.n] = c.toBf16(x);
        };
        const places = shape.rows * parts_row;
        self.dev = .{ try ref.input(rig, self.l), try rig.output(places * keep * 4), try rig.output(places * keep * 4), try rig.output(places * 4) };
        return true;
    }

    pub fn run(self: *Top, rig: *rig_.Rig) !void {
        const n: u32 = @intCast(self.shape.n);
        var a: cuda.Args = .{};
        a.add(self.dev[0]);
        a.add(TopkArgs{ .rows = @intCast(self.shape.rows), .vocab = n, .k = keep, .stride = n });
        for (self.dev[1..]) |v| a.add(v);
        try cuda.launch.launch(self.part, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = parts_row }, .block = .{ .x = 256 } }, rig.s, &a);
    }

    pub fn count(self: *Top) usize {
        return self.shape.rows * parts_row * (2 * keep + 1) * 4;
    }

    pub fn check(self: *Top, a: std.mem.Allocator, got: []const u8, msg: *[200]u8) !?[]const u8 {
        const n = self.shape.n;
        const len = (n + parts_row - 1) / parts_row;
        const buf = try a.alloc(P, len + keep);
        defer a.free(buf);
        const places = self.shape.rows * parts_row;
        const ids = got[places * keep * 4 ..];
        const flags = got[2 * places * keep * 4 ..];
        for (0..places) |i| {
            const r = i / parts_row;
            const lo = @min(n, i % parts_row * len);
            const row = self.l[r * n ..][lo..@min(n, lo + len)];
            var bad = false;
            for (buf[0..row.len], row, 0..) |*x, h, j| {
                x.* = .{ .v = c.fromBf16(h), .id = @intCast(lo + j) };
                bad = bad or !std.math.isFinite(x.v);
            }
            if ((ref.readI32(flags, i) != 0) != bad) return try std.fmt.bufPrint(msg, "row {d} chunk {d}: flag {d}", .{ r, i % parts_row, ref.readI32(flags, i) });
            if (bad) continue;
            for (buf[row.len..][0..keep]) |*x| x.* = .{ .v = -std.math.inf(f32), .id = 0x7fffffff };
            std.sort.pdq(P, buf[0..row.len], {}, first);
            for (buf[0..keep], 0..) |want, k| {
                const v = ref.readF32(got, i * keep + k);
                const id: u32 = @bitCast(ref.readI32(ids, i * keep + k));
                if (v != want.v or id != want.id) return try std.fmt.bufPrint(msg, "row {d} chunk {d} place {d}: ({d}, {d}) where the host has ({d}, {d})", .{ r, i % parts_row, k, v, id, want.v, want.id });
            }
        }
        return null;
    }
};

// --- selector edges ---

const sel_rank = 256;
const sel_served = [_]c.Shape{
    .{ .rows = 16, .n = 15, .k = 256 },
    .{ .rows = 1, .n = 15, .k = 128 },
    .{ .rows = 4, .n = 3, .k = 64 },
};

fn selDepth(_: c.Shape) usize {
    return sel_rank;
}

const SelEdges = struct {
    control_: bool,
    f: cuda.Function,
    streams: usize = 0,
    depth: usize = 0,
    vocab: usize = 0,
    ids: []i32 = &.{},
    top_ids: []u32 = &.{},
    hid: []u16 = &.{},
    pred_cb: []u16 = &.{},
    succ_cb: []u16 = &.{},
    dev: [6]u64 = undefined, // ids, top_ids, hid, pred_cb, succ_cb, edges

    pub const sums = {};

    pub fn spec(self: *const SelEdges) c.Spec {
        return .{
            .name = if (self.control_) "control: muse_glimmer tf_mg_draft_sel_edges uses anchor sender on every depth" else "cuda muse_glimmer tf_mg_draft_sel_edges (bilinear selector edges [S, depth, 16, 16] f32)",
            .accum = .f32,
            .depth = selDepth,
            .out = .f32,
            .served = &sel_served,
            .sums = .{},
        };
    }

    pub fn control(self: *const SelEdges) ?g.Gate {
        return if (self.control_) .shapes else null;
    }

    pub fn free(self: *SelEdges, a: std.mem.Allocator) void {
        a.free(self.ids);
        self.ids = &.{};
        a.free(self.top_ids);
        self.top_ids = &.{};
        a.free(self.hid);
        self.hid = &.{};
        a.free(self.pred_cb);
        self.pred_cb = &.{};
        a.free(self.succ_cb);
        self.succ_cb = &.{};
    }

    pub fn prepare(self: *SelEdges, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.n > 15 or shape.k < 32) return false;
        self.free(a);
        self.streams = shape.rows;
        self.depth = shape.n;
        self.vocab = shape.k;
        const rows = self.streams * self.depth;
        self.ids = try a.alloc(i32, self.streams * block);
        self.top_ids = try a.alloc(u32, rows * keep);
        self.hid = try a.alloc(u16, rows * sel_rank);
        self.pred_cb = try a.alloc(u16, self.vocab * sel_rank);
        self.succ_cb = try a.alloc(u16, self.vocab * sel_rank);
        for (self.ids) |*x| x.* = @intCast(rng.uintLessThan(usize, self.vocab));
        for (self.top_ids) |*x| x.* = @intCast(rng.uintLessThan(usize, self.vocab));
        if (fill == .stress) {
            for (self.hid) |*x| x.* = c.toBf16(16.0);
            for (self.pred_cb) |*x| x.* = c.toBf16(16.0);
            for (0..self.vocab) |v| {
                const row = self.succ_cb[v * sel_rank ..][0..sel_rank];
                for (0..sel_rank / 2) |k| {
                    const rv = c.toBf16(@floatFromInt(2 * rng.uintLessThan(u32, 64) + 1));
                    row[k] = rv;
                    row[sel_rank / 2 + k] = c.toBf16((if (k < 4) @as(f32, 1) else 0) - c.fromBf16(rv));
                }
            }
        } else {
            for (self.hid) |*x| x.* = c.toBf16(0.5 * rng.floatNorm(f32));
            for (self.pred_cb) |*x| x.* = c.toBf16(0.5 * rng.floatNorm(f32));
            for (self.succ_cb) |*x| x.* = c.toBf16(0.5 * rng.floatNorm(f32));
        }
        if (fill == .nonfinite) {
            self.ids[0] = @intCast(self.vocab); // out-of-range anchor -> NAN
            self.top_ids[3] = @intCast(self.vocab + 7); // out-of-range candidate -> NAN
            if (rows > 1) self.hid[sel_rank + 11] = c.toBf16(ref.nan);
        }
        self.dev = .{
            try ref.input(rig, self.ids),
            try ref.input(rig, self.top_ids),
            try ref.input(rig, self.hid),
            try ref.input(rig, self.pred_cb),
            try ref.input(rig, self.succ_cb),
            try rig.output(rows * keep * keep * 4),
        };
        return true;
    }

    pub fn run(self: *SelEdges, rig: *rig_.Rig) !void {
        var a: cuda.Args = .{};
        for (self.dev) |v| a.add(v);
        a.add(int(self.depth));
        a.add(int(block));
        a.add(int(self.vocab));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.streams), .y = @intCast(self.depth) }, .block = .{ .x = 256 } }, rig.s, &a);
    }

    pub fn count(self: *SelEdges) usize {
        return self.streams * self.depth * keep * keep;
    }

    pub fn solve(self: *SelEdges, _: std.mem.Allocator, how: Sums, out: []Iv) !void {
        var terms: [sel_rank]f64 = undefined;
        for (0..self.streams) |s| {
            for (0..self.depth) |d| {
                const row = s * self.depth + d;
                const h = self.hid[row * sel_rank ..][0..sel_rank];
                for (0..keep) |p| {
                    const ptok: u32 = if (d == 0) @bitCast(self.ids[s * block]) else self.top_ids[(row - 1) * keep + p];
                    for (0..keep) |c_idx| {
                        const out_i = (row * keep + p) * keep + c_idx;
                        const ctok = self.top_ids[row * keep + c_idx];
                        if (ptok >= self.vocab or ctok >= self.vocab) {
                            out[out_i] = Iv.of(ref.nan);
                            continue;
                        }
                        const pr = self.pred_cb[@as(usize, ptok) * sel_rank ..][0..sel_rank];
                        const sr = self.succ_cb[@as(usize, ctok) * sel_rank ..][0..sel_rank];
                        var dot: f64 = 0;
                        var abs_sum: f64 = 0;
                        for (0..sel_rank) |k| {
                            const t = c.fromBf16(pr[k]) * c.fromBf16(h[k]) * c.fromBf16(sr[k]);
                            terms[k] = t;
                            dot += t;
                            abs_sum += @abs(t);
                        }
                        if (how.sim) |sim| {
                            out[out_i] = Iv.of(core.contract.rows.sumIn(sim.acc, sim.order, &terms));
                            continue;
                        }
                        if (!std.math.isFinite(dot)) {
                            out[out_i] = Iv.of(dot);
                            continue;
                        }
                        const B = if (how.exact) 0 else c.gamma(sel_rank, unit) * abs_sum + unit * @abs(dot);
                        out[out_i] = .{ .m = dot, .lo = dot - B, .hi = dot + B };
                    }
                }
            }
        }
    }
};

const bf16_mm = @import("contract_muse_glimmer_draft_bf16.zig");

/// The registrations; the family set holds them in place, since the gates keep pointers.
pub const Set = struct {
    mods: [2]?cuda.Module = .{ null, null },
    attn: [attn_entries.len]ref.Gated(Attn) = undefined,
    tops: [2]ref.Checked(Top) = undefined,
    sels: [2]ref.Gated(SelEdges) = undefined,
    bf16s: [2]ref.Gated(bf16_mm.Bf16MmSk) = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, ctl_mod: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mods[0] = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_draft);
        self.mods[1] = try cuda.Module.load(gpu.d, cuda.kernels.ricursive_dflash2_attn);
        const merge = try self.mods[1].?.function("tf_rcd_attn_merge");
        for (&self.attn, attn_entries) |*x, e| {
            const part = try (if (e.control) ctl_mod else self.mods[0].?).function(e.part);
            try part.allowDynamicShared(if (e.one_pass) attn_1pass_shared else attn_shared);
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .entry = e, .part = part, .merge = merge } };
        }
        for (&self.tops, [_]bool{ false, true }) |*x, ctl| {
            const part = if (ctl) try ctl_mod.function("tf_ctl_mg_draft_topk_ties") else try self.mods[0].?.function("tf_mg_draft_topk_part");
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .control_ = ctl, .part = part } };
        }
        for (&self.sels, [_]bool{ false, true }) |*x, ctl| {
            const f = if (ctl) try ctl_mod.function("tf_ctl_mg_draft_sel_edges_sender") else try self.mods[0].?.function("tf_mg_draft_sel_edges");
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .control_ = ctl, .f = f } };
        }
        const mm = try self.mods[0].?.function("tf_mg_draft_bf16_mm_sk");
        try mm.allowDynamicShared(bf16_mm.bf16_mm_shared);
        const fix = try self.mods[0].?.function("tf_mg_draft_bf16_sk_fixup");
        for (&self.bf16s, [_]bool{ false, true }) |*x, ctl| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .control_ = ctl, .mm = mm, .fix = fix } };
        }
        self.used = true;
        for (&self.attn) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.tops) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.sels) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.bf16s) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.bf16s) |*x| x.deinit();
            for (&self.sels) |*x| x.deinit();
            for (&self.tops) |*x| x.deinit();
            for (&self.attn) |*x| x.deinit();
        }
        for (&self.mods) |*m| if (m.*) |*x| x.unload();
    }
};
