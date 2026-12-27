//! Muse Glimmer 1.5 fused DFlash-2 drafter W4A4 kernels (conv+q1, conv+add_norm+q1) under the CUDA contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn noSums(_: c.Shape) usize {
    return 0;
}
fn int(v: usize) c_int {
    return @intCast(v);
}
fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

fn fillBf16(rng: std.Random, buf: []u16, scale: f32) void {
    for (buf) |*x| x.* = c.toBf16(rng.floatNorm(f32) * scale);
}

fn launchConvRef(f: cuda.Function, s: cuda.Stream, x_d: u64, d_d: u64, b_d: u64, out_d: u64, x: c.Shape, side: usize) !void {
    var ca: cuda.Args = .{};
    for ([_]u64{ x_d, d_d, b_d, out_d }) |p| ca.add(p);
    for ([_]usize{ x.rows, x.n, 16, x.n / 16, side, 2 }) |v| ca.add(int(v));
    try cuda.launch.launch(f, .{ .grid = .{ .x = ceil(x.n / 8, 256), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, s, &ca);
}

fn launchQuantRowRef(f: cuda.Function, s: cuda.Stream, x_d: u64, c_d: u64, s_d: u64, i_d: u64, x: c.Shape) !void {
    var qa: cuda.Args = .{};
    qa.add(x_d);
    qa.add(int(x.n));
    qa.add(int(x.n));
    for ([_]u64{ c_d, s_d, i_d }) |p| qa.add(p);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, s, &qa);
}

fn checkQuant1(
    rig: *rig_.Rig,
    x: c.Shape,
    got_c: []const u8,
    got_s: []const u8,
    got_i: []const u8,
    ref_c_d: u64,
    ref_s_d: u64,
    ref_i_d: u64,
    nans: *usize,
    msg: []u8,
) !?[]const u8 {
    const gpa = rig.gpu.gpa;
    const ref_c = try gpa.dupe(u8, try rig.bytes(ref_c_d, got_c.len));
    defer gpa.free(ref_c);
    const ref_s = try gpa.dupe(u8, try rig.bytes(ref_s_d, got_s.len));
    defer gpa.free(ref_s);
    const ref_i = try gpa.dupe(u8, try rig.bytes(ref_i_d, got_i.len));
    defer gpa.free(ref_i);
    for (0..x.rows) |r| {
        const gi = std.mem.bytesToValue(f32, got_i[r * 4 ..][0..4]);
        const ri = std.mem.bytesToValue(f32, ref_i[r * 4 ..][0..4]);
        if (std.math.isNan(gi)) nans.* += 1;
        const eq = (std.math.isNan(gi) and std.math.isNan(ri)) or (@as(u32, @bitCast(gi)) == @as(u32, @bitCast(ri)));
        if (!eq) return try std.fmt.bufPrint(msg, "row {d} inv 0x{x:0>8} vs 0x{x:0>8}", .{ r, @as(u32, @bitCast(gi)), @as(u32, @bitCast(ri)) });
        for (0..x.n / 16) |blk| {
            const co = quant.codeAt(r, blk, x.n);
            const so = quant.scaleAt(r, blk, x.n);
            if (got_s[so] == 0x7f) nans.* += 1;
            if (got_s[so] != ref_s[so] or !std.mem.eql(u8, got_c[co..][0..8], ref_c[co..][0..8])) {
                return try std.fmt.bufPrint(msg, "row {d} blk {d}: sf {x:0>2} vs {x:0>2}", .{ r, blk, got_s[so], ref_s[so] });
            }
        }
    }
    return null;
}

// --- 1. tf_mg4_draft_conv_quant1 ---

const conv_q1_rule = "bit-equal codes, scales, inv to tf_mg_draft_conv_vec8 + tf_mg4_quant_row; NaN propagates";
const conv_q1_served = [_]c.Shape{ .{ .rows = 16, .n = 6656, .k = 1 }, .{ .rows = 48, .n = 6656, .k = 1 }, .{ .rows = 256, .n = 6656, .k = 1 } };

pub const DraftConvQuant1Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_conv_f: cuda.Function,
    ref_q1_f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    side: usize = 0,
    dev_x: u64 = 0,
    dev_d: u64 = 0,
    dev_base: u64 = 0,
    dev_codes: u64 = 0,
    dev_sf: u64 = 0,
    dev_inv: u64 = 0,
    dev_xc: u64 = 0,
    dev_ref_c: u64 = 0,
    dev_ref_s: u64 = 0,
    dev_ref_i: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(DraftConvQuant1Case);

    pub fn kernel(self: *DraftConvQuant1Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_draft_conv_quant1 wrong side" else "cuda muse_glimmer tf_mg4_draft_conv_quant1 (fused conv + quant_row)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = conv_q1_rule },
                .tiles = .{ .{ .size = 16 }, .{ .size = 2048, .step = 64, .min = 64 }, .{} },
                .served = &conv_q1_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *DraftConvQuant1Case) void {
        self.rig.deinit();
    }

    fn outSizes(self: *const DraftConvQuant1Case) [3]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ p * self.shape.n / 2, p * self.shape.n / 16, self.shape.rows * 4 };
    }

    pub fn count(self: *const DraftConvQuant1Case) usize {
        const sz = self.outSizes();
        return sz[0] + sz[1] + sz[2];
    }

    pub fn reference(_: *DraftConvQuant1Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *DraftConvQuant1Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.n > 8192) return false;
        self.rig.reset();
        self.shape = shape;
        self.side = @intCast(seed & 1);
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const groups = shape.n / 16;
        const x = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(x);
        const d = try a.alloc(u16, shape.rows * 2 * 2 * groups);
        defer a.free(d);
        const base = try a.alloc(u16, 2 * 2 * shape.n);
        defer a.free(base);
        const sc: f32 = if (fill == .stress) 100.0 else 1.0;
        fillBf16(rng, x, sc);
        fillBf16(rng, d, 0.5);
        fillBf16(rng, base, 0.5);
        if (fill == .nonfinite and shape.rows >= 2) {
            x[0] = c.toBf16(std.math.nan(f32));
            x[shape.n + 17] = c.toBf16(std.math.inf(f32));
        }
        self.dev_x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.dev_d = try self.rig.input(std.mem.sliceAsBytes(d));
        self.dev_base = try self.rig.input(std.mem.sliceAsBytes(base));
        const sz = self.outSizes();
        self.dev_codes = try self.rig.output(sz[0]);
        self.dev_sf = try self.rig.output(sz[1]);
        self.dev_inv = try self.rig.output(sz[2]);
        self.dev_xc = try self.rig.scratch(shape.rows * shape.n * 2);
        self.dev_ref_c = try self.rig.scratch(sz[0]);
        self.dev_ref_s = try self.rig.scratch(sz[1]);
        self.dev_ref_i = try self.rig.scratch(sz[2]);
        return true;
    }

    pub fn run(self: *DraftConvQuant1Case) !void {
        const x = self.shape;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_x, self.dev_d, self.dev_base }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, 16, x.n / 16, if (self.control) self.side ^ 1 else self.side, 2 }) |v| a.add(int(v));
        for ([_]u64{ self.dev_codes, self.dev_sf, self.dev_inv }) |p| a.add(p);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .shared = @intCast(x.n * 2) }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *DraftConvQuant1Case, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        try launchConvRef(self.ref_conv_f, self.rig.s, self.dev_x, self.dev_d, self.dev_base, self.dev_xc, x, self.side);
        try launchQuantRowRef(self.ref_q1_f, self.rig.s, self.dev_xc, self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, x);
        try self.rig.s.synchronize();
        const sz = self.outSizes();
        const got = try self.rig.gpu.gpa.dupe(u8, try self.rig.outputBytes());
        defer self.rig.gpu.gpa.free(got);
        var nans: usize = 0;
        if (try checkQuant1(&self.rig, x, got[0..sz[0]], got[sz[0]..][0..sz[1]], got[sz[0] + sz[1] ..][0..sz[2]], self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, &nans, &self.msg)) |e| return e;
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no NaN propagated", .{});
        return null;
    }
};

// --- 3. tf_mg4_draft_conv_add_norm_quant1 ---

const canq_rule = "bit-equal R, X, codes, scales, inv to tf_mg_draft_conv_vec8 + tf_rcd_add_norm + tf_mg4_quant_row";
const canq_served = [_]c.Shape{ .{ .rows = 16, .n = 6656, .k = 1 }, .{ .rows = 48, .n = 6656, .k = 2 }, .{ .rows = 256, .n = 6656, .k = 1 } };

pub const DraftConvAddNormQuant1Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_conv_f: cuda.Function,
    ref_an_f: cuda.Function,
    ref_q1_f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    side: usize = 1,
    with_y: bool = true,
    with_q: bool = true,
    eps: f32 = 1e-6,
    r_init: []u16 = &.{},
    dev_r: u64 = 0,
    dev_y: u64 = 0,
    dev_d: u64 = 0,
    dev_base: u64 = 0,
    dev_w: u64 = 0,
    dev_x: u64 = 0,
    dev_codes: u64 = 0,
    dev_sf: u64 = 0,
    dev_inv: u64 = 0,
    dev_ref_r: u64 = 0,
    dev_ref_yc: u64 = 0,
    dev_ref_x: u64 = 0,
    dev_ref_c: u64 = 0,
    dev_ref_s: u64 = 0,
    dev_ref_i: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(DraftConvAddNormQuant1Case);

    pub fn kernel(self: *DraftConvAddNormQuant1Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_draft_conv_add_norm_quant1 wrong eps" else "cuda muse_glimmer tf_mg4_draft_conv_add_norm_quant1 (fused conv+add_norm+q1)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = canq_rule },
                .tiles = .{ .{ .size = 16 }, .{ .size = 2048, .step = 64, .min = 64 }, .{} },
                .served = &canq_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *DraftConvAddNormQuant1Case) void {
        if (self.r_init.len > 0) self.rig.gpu.gpa.free(self.r_init);
        self.rig.deinit();
    }

    fn outSizes(self: *const DraftConvAddNormQuant1Case) [5]usize {
        const rb = self.shape.rows * self.shape.n * 2;
        const p = quant.padRows(self.shape.rows);
        return .{ rb, rb, p * self.shape.n / 2, p * self.shape.n / 16, self.shape.rows * 4 };
    }

    pub fn count(self: *const DraftConvAddNormQuant1Case) usize {
        const sz = self.outSizes();
        return sz[0] + sz[1] + sz[2] + sz[3] + sz[4];
    }

    pub fn reference(_: *DraftConvAddNormQuant1Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *DraftConvAddNormQuant1Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.n > 8192) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.r_init.len > 0) a.free(self.r_init);
        self.shape = shape;
        self.side = @intCast(seed & 1);
        // Exercise both full fused path (k=1) and final conv+add_norm without quant (k=2).
        self.with_y = !(shape.rows == 16 and fill == .random and (seed & 2) != 0);
        self.with_q = (shape.k != 2);
        self.eps = 1e-6;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const groups = shape.n / 16;
        self.r_init = try a.alloc(u16, shape.rows * shape.n);
        const y = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(y);
        const d = try a.alloc(u16, shape.rows * 2 * 2 * groups);
        defer a.free(d);
        const base = try a.alloc(u16, 2 * 2 * shape.n);
        defer a.free(base);
        const w = try a.alloc(u16, shape.n);
        defer a.free(w);
        const sc: f32 = if (fill == .stress) 64.0 else 1.0;
        fillBf16(rng, self.r_init, sc);
        fillBf16(rng, y, sc);
        fillBf16(rng, d, 0.5);
        fillBf16(rng, base, 0.5);
        for (w) |*v| v.* = c.toBf16(0.5 + rng.float(f32));
        if (fill == .nonfinite and shape.rows >= 2) {
            self.r_init[0] = c.toBf16(std.math.nan(f32));
            y[shape.n + 7] = c.toBf16(std.math.inf(f32));
        }
        self.dev_y = try self.rig.input(std.mem.sliceAsBytes(y));
        self.dev_d = try self.rig.input(std.mem.sliceAsBytes(d));
        self.dev_base = try self.rig.input(std.mem.sliceAsBytes(base));
        self.dev_w = try self.rig.input(std.mem.sliceAsBytes(w));
        const sz = self.outSizes();
        self.dev_r = try self.rig.output(sz[0]);
        self.dev_x = try self.rig.output(sz[1]);
        self.dev_codes = try self.rig.output(sz[2]);
        self.dev_sf = try self.rig.output(sz[3]);
        self.dev_inv = try self.rig.output(sz[4]);
        self.dev_ref_r = try self.rig.scratch(sz[0]);
        self.dev_ref_yc = try self.rig.scratch(sz[0]);
        self.dev_ref_x = try self.rig.scratch(sz[1]);
        self.dev_ref_c = try self.rig.scratch(sz[2]);
        self.dev_ref_s = try self.rig.scratch(sz[3]);
        self.dev_ref_i = try self.rig.scratch(sz[4]);
        return true;
    }

    pub fn run(self: *DraftConvAddNormQuant1Case) !void {
        const rb = std.mem.sliceAsBytes(self.r_init);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev_r, .len = rb.len }).upload(0, rb);
        const x = self.shape;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_r, if (self.with_y) self.dev_y else 0, self.dev_d, self.dev_base, self.dev_w, self.dev_x }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, 16, x.n / 16, self.side, 2 }) |v| a.add(int(v));
        a.add(if (self.control) @as(f32, 0.25) else self.eps);
        for ([_]u64{
            if (self.with_q) self.dev_codes else 0,
            if (self.with_q) self.dev_sf else 0,
            if (self.with_q) self.dev_inv else 0,
        }) |p| a.add(p);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .shared = @intCast(x.n * 2) }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *DraftConvAddNormQuant1Case, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rb = std.mem.sliceAsBytes(self.r_init);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev_ref_r, .len = rb.len }).upload(0, rb);
        if (self.with_y) try launchConvRef(self.ref_conv_f, self.rig.s, self.dev_y, self.dev_d, self.dev_base, self.dev_ref_yc, x, self.side);
        var na: cuda.Args = .{};
        for ([_]u64{ self.dev_ref_r, if (self.with_y) self.dev_ref_yc else 0, self.dev_w, self.dev_ref_x }) |p| na.add(p);
        for ([_]usize{ x.rows, x.n }) |v| na.add(int(v));
        na.add(self.eps);
        try cuda.launch.launch(self.ref_an_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, self.rig.s, &na);
        if (self.with_q) try launchQuantRowRef(self.ref_q1_f, self.rig.s, self.dev_ref_x, self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, x);
        try self.rig.s.synchronize();

        const sz = self.outSizes();
        const gpa = self.rig.gpu.gpa;
        const got = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got);
        const got_r = got[0..sz[0]];
        const got_x = got[sz[0]..][0..sz[1]];
        const ref_r = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_r, sz[0]));
        defer gpa.free(ref_r);
        const ref_x = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_x, sz[1]));
        defer gpa.free(ref_x);
        if (std.mem.indexOfDiff(u8, got_r, ref_r)) |pos| return try std.fmt.bufPrint(&self.msg, "R byte {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ pos, got_r[pos], ref_r[pos] });
        if (std.mem.indexOfDiff(u8, got_x, ref_x)) |pos| return try std.fmt.bufPrint(&self.msg, "X byte {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ pos, got_x[pos], ref_x[pos] });
        var nans: usize = 0;
        for (std.mem.bytesAsSlice(u16, got_x)) |h| if (std.math.isNan(c.fromBf16(h))) {
            nans += 1;
        };
        if (self.with_q) {
            const o2 = sz[0] + sz[1];
            if (try checkQuant1(&self.rig, x, got[o2..][0..sz[2]], got[o2 + sz[2] ..][0..sz[3]], got[o2 + sz[2] + sz[3] ..][0..sz[4]], self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, &nans, &self.msg)) |e| return e;
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no NaN propagated", .{});
        return null;
    }
};

// --- 4. tf_mg4_draft_tail_dual_norm_quant1 ---

const tail_rule = "bit-equal tk_sel, codes, scales, inv to conv+add_norm+rms_bf16+pack15+quant_row";
const tail_served = [_]c.Shape{ .{ .rows = 1, .n = 6656, .k = 1 }, .{ .rows = 3, .n = 6656, .k = 1 }, .{ .rows = 16, .n = 6656, .k = 1 } };

pub const DraftTailDualNormQuant1Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_conv_f: cuda.Function,
    ref_an_f: cuda.Function,
    ref_rms_f: cuda.Function,
    ref_q1_f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    eps: f32 = 1e-5,
    r_init: []u16 = &.{},
    dev_r: u64 = 0,
    dev_y: u64 = 0,
    dev_d: u64 = 0,
    dev_base: u64 = 0,
    dev_ws: u64 = 0,
    dev_wh: u64 = 0,
    dev_sel: u64 = 0,
    dev_codes: u64 = 0,
    dev_sf: u64 = 0,
    dev_inv: u64 = 0,
    dev_ref_r: u64 = 0,
    dev_ref_yc: u64 = 0,
    dev_ref_x: u64 = 0,
    dev_ref_yh: u64 = 0,
    dev_ref_sel: u64 = 0,
    dev_ref_head: u64 = 0,
    dev_ref_c: u64 = 0,
    dev_ref_s: u64 = 0,
    dev_ref_i: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(DraftTailDualNormQuant1Case);

    pub fn kernel(self: *DraftTailDualNormQuant1Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_draft_tail_dual_norm_quant1 wrong eps" else "cuda muse_glimmer tf_mg4_draft_tail_dual_norm_quant1 (fused tail dual norm+pack+q1)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = tail_rule },
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 2048, .step = 64, .min = 64 }, .{} },
                .served = &tail_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *DraftTailDualNormQuant1Case) void {
        if (self.r_init.len > 0) self.rig.gpu.gpa.free(self.r_init);
        self.rig.deinit();
    }

    fn inRows(self: *const DraftTailDualNormQuant1Case) usize {
        return self.shape.rows * 16;
    }
    fn n1(self: *const DraftTailDualNormQuant1Case) usize {
        return self.shape.rows * 15;
    }

    fn outSizes(self: *const DraftTailDualNormQuant1Case) [4]usize {
        const m = self.n1();
        const p = quant.padRows(m);
        return .{ m * self.shape.n * 2, p * self.shape.n / 2, p * self.shape.n / 16, m * 4 };
    }

    pub fn count(self: *const DraftTailDualNormQuant1Case) usize {
        const sz = self.outSizes();
        return sz[0] + sz[1] + sz[2] + sz[3];
    }

    pub fn reference(_: *DraftTailDualNormQuant1Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *DraftTailDualNormQuant1Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.n < 64 or shape.n % 64 != 0 or shape.n > 8192) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.r_init.len > 0) a.free(self.r_init);
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const groups = shape.n / 16;
        const rows = self.inRows();
        self.r_init = try a.alloc(u16, rows * shape.n);
        const y = try a.alloc(u16, rows * shape.n);
        defer a.free(y);
        const d = try a.alloc(u16, rows * 2 * 2 * groups);
        defer a.free(d);
        const base = try a.alloc(u16, 2 * 2 * shape.n);
        defer a.free(base);
        const ws = try a.alloc(u16, shape.n);
        defer a.free(ws);
        const wh = try a.alloc(f32, shape.n);
        defer a.free(wh);
        const sc: f32 = if (fill == .stress) 64.0 else 1.0;
        fillBf16(rng, self.r_init, sc);
        fillBf16(rng, y, sc);
        fillBf16(rng, d, 0.5);
        fillBf16(rng, base, 0.5);
        for (ws, wh) |*v, *f| {
            const wv = 0.5 + rng.float(f32);
            v.* = c.toBf16(wv);
            f.* = c.fromBf16(v.*) * 0.75;
        }
        if (fill == .nonfinite) {
            self.r_init[shape.n] = c.toBf16(std.math.nan(f32));
            y[2 * shape.n + 7] = c.toBf16(std.math.inf(f32));
        }
        self.dev_r = try self.rig.input(std.mem.sliceAsBytes(self.r_init));
        self.dev_y = try self.rig.input(std.mem.sliceAsBytes(y));
        self.dev_d = try self.rig.input(std.mem.sliceAsBytes(d));
        self.dev_base = try self.rig.input(std.mem.sliceAsBytes(base));
        self.dev_ws = try self.rig.input(std.mem.sliceAsBytes(ws));
        self.dev_wh = try self.rig.input(std.mem.sliceAsBytes(wh));
        const sz = self.outSizes();
        const full_rb = rows * shape.n * 2;
        self.dev_sel = try self.rig.output(sz[0]);
        self.dev_codes = try self.rig.output(sz[1]);
        self.dev_sf = try self.rig.output(sz[2]);
        self.dev_inv = try self.rig.output(sz[3]);
        self.dev_ref_r = try self.rig.scratch(full_rb);
        self.dev_ref_yc = try self.rig.scratch(full_rb);
        self.dev_ref_x = try self.rig.scratch(full_rb);
        self.dev_ref_yh = try self.rig.scratch(full_rb);
        self.dev_ref_sel = try self.rig.scratch(sz[0]);
        self.dev_ref_head = try self.rig.scratch(sz[0]);
        self.dev_ref_c = try self.rig.scratch(sz[1]);
        self.dev_ref_s = try self.rig.scratch(sz[2]);
        self.dev_ref_i = try self.rig.scratch(sz[3]);
        return true;
    }

    pub fn run(self: *DraftTailDualNormQuant1Case) !void {
        const x = self.shape;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_r, self.dev_y, self.dev_d, self.dev_base, self.dev_ws, self.dev_wh, self.dev_sel }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, 16, x.n / 16, 1, 2 }) |v| a.add(int(v));
        a.add(if (self.control) @as(f32, 0.25) else self.eps);
        for ([_]u64{ self.dev_codes, self.dev_sf, self.dev_inv }) |p| a.add(p);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.n1()) }, .block = .{ .x = 256 }, .shared = @intCast(x.n * 2) }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *DraftTailDualNormQuant1Case, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows = self.inRows();
        const fx: c.Shape = .{ .rows = rows, .n = x.n, .k = 1 };
        const rb = std.mem.sliceAsBytes(self.r_init);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev_ref_r, .len = rb.len }).upload(0, rb);
        try launchConvRef(self.ref_conv_f, self.rig.s, self.dev_y, self.dev_d, self.dev_base, self.dev_ref_yc, fx, 1);
        var na: cuda.Args = .{};
        for ([_]u64{ self.dev_ref_r, self.dev_ref_yc, self.dev_ws, self.dev_ref_x }) |p| na.add(p);
        for ([_]usize{ rows, x.n }) |v| na.add(int(v));
        na.add(self.eps);
        try cuda.launch.launch(self.ref_an_f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &na);
        var ra: cuda.Args = .{};
        for ([_]u64{ self.dev_ref_r, self.dev_wh, self.dev_ref_yh }) |p| ra.add(p);
        ra.add(int(x.n));
        ra.add(self.eps);
        try cuda.launch.launch(self.ref_rms_f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &ra);
        const h_bytes = x.n * 2;
        const cp_s: cuda.abi.Memcpy2D = .{ .src = self.dev_ref_x + h_bytes, .src_pitch = 16 * h_bytes, .dst = self.dev_ref_sel, .dst_pitch = 15 * h_bytes, .width = 15 * h_bytes, .height = x.rows };
        const cp_h: cuda.abi.Memcpy2D = .{ .src = self.dev_ref_yh + h_bytes, .src_pitch = 16 * h_bytes, .dst = self.dev_ref_head, .dst_pitch = 15 * h_bytes, .width = 15 * h_bytes, .height = x.rows };
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpy2DAsync_v2(&cp_s, self.rig.s.handle), "cuMemcpy2DAsync");
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpy2DAsync_v2(&cp_h, self.rig.s.handle), "cuMemcpy2DAsync");
        const qx: c.Shape = .{ .rows = self.n1(), .n = x.n, .k = 1 };
        try launchQuantRowRef(self.ref_q1_f, self.rig.s, self.dev_ref_head, self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, qx);
        try self.rig.s.synchronize();

        const sz = self.outSizes();
        const gpa = self.rig.gpu.gpa;
        const got = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got);
        const got_sel = got[0..sz[0]];
        const ref_sel = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_sel, sz[0]));
        defer gpa.free(ref_sel);
        if (std.mem.indexOfDiff(u8, got_sel, ref_sel)) |pos| return try std.fmt.bufPrint(&self.msg, "sel byte {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ pos, got_sel[pos], ref_sel[pos] });
        var nans: usize = 0;
        for (std.mem.bytesAsSlice(u16, got_sel)) |h| if (std.math.isNan(c.fromBf16(h))) {
            nans += 1;
        };
        if (try checkQuant1(&self.rig, qx, got[sz[0]..][0..sz[1]], got[sz[0] + sz[1] ..][0..sz[2]], got[sz[0] + sz[1] + sz[2] ..][0..sz[3]], self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, &nans, &self.msg)) |e| return e;
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no NaN propagated", .{});
        return null;
    }
};

pub const Set = struct {
    mod_w4: ?cuda.Module = null,
    mod_dr: ?cuda.Module = null,
    mod_rcd: ?cuda.Module = null,
    mod_nrm: ?cuda.Module = null,
    conv: [2]DraftConvQuant1Case = undefined,
    canq: [2]DraftConvAddNormQuant1Case = undefined,
    tail: [2]DraftTailDualNormQuant1Case = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_w4 = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_dr = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_draft);
        self.mod_rcd = try cuda.Module.load(gpu.d, cuda.kernels.ricursive_dflash2);
        self.mod_nrm = try cuda.Module.load(gpu.d, cuda.kernels.norms);
        const f_qr = try self.mod_w4.?.function("tf_mg4_quant_row");
        const f_cq1 = try self.mod_w4.?.function("tf_mg4_draft_conv_quant1");
        const f_canq = try self.mod_w4.?.function("tf_mg4_draft_conv_add_norm_quant1");
        const f_tail = try self.mod_w4.?.function("tf_mg4_draft_tail_dual_norm_quant1");
        const f_conv = try self.mod_dr.?.function("tf_mg_draft_conv_vec8");
        const f_an = try self.mod_rcd.?.function("tf_rcd_add_norm");
        const f_rms = try self.mod_nrm.?.function("tf_rms_rows_bf16");
        for (0..2) |ci| {
            self.conv[ci] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_cq1, .ref_conv_f = f_conv, .ref_q1_f = f_qr, .control = ci == 1 };
            try kernels.append(gpu.gpa, self.conv[ci].kernel());
            self.canq[ci] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_canq, .ref_conv_f = f_conv, .ref_an_f = f_an, .ref_q1_f = f_qr, .control = ci == 1 };
            try kernels.append(gpu.gpa, self.canq[ci].kernel());
            self.tail[ci] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_tail, .ref_conv_f = f_conv, .ref_an_f = f_an, .ref_rms_f = f_rms, .ref_q1_f = f_qr, .control = ci == 1 };
            try kernels.append(gpu.gpa, self.tail[ci].kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.conv) |*x| x.deinit();
            for (&self.canq) |*x| x.deinit();
            for (&self.tail) |*x| x.deinit();
        }
        if (self.mod_nrm) |*m| m.unload();
        if (self.mod_rcd) |*m| m.unload();
        if (self.mod_dr) |*m| m.unload();
        if (self.mod_w4) |*m| m.unload();
    }
};
