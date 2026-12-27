//! Muse Glimmer 1.5 Fixed-Zone Split-K (FSK) W4A4 GEMMs and fused softcap+argmax under the CUDA kernel contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");
const head_fsk = @import("contract_muse_glimmer_head_fsk.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const tr = cuda.tree_round;
const threads = contract.reference_threads;
const fp4 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

pub const FskKind = enum { d16, d64, d64_cl, d192, pair2 };

fn fskBm(kind: FskKind) usize {
    return switch (kind) {
        .d16 => 16,
        .d64, .d64_cl => 64,
        .d192 => 192,
        .pair2 => 128,
    };
}
fn fskBn(kind: FskKind) usize {
    return if (kind == .d16 or kind == .d64) 64 else 128;
}
fn fskThreads(kind: FskKind) u32 {
    return switch (kind) {
        .d16, .d64 => 128,
        .d64_cl => 256,
        .pair2 => 288,
        .d192 => 416,
    };
}
fn fskSmem(kind: FskKind) u32 {
    return switch (kind) {
        .d16, .d64 => 27712,
        .d64_cl => 36928,
        .d192 => 92240,
        .pair2 => 41520,
    };
}
fn fskSymbol(kind: FskKind) [:0]const u8 {
    return switch (kind) {
        .d16 => "tf_mg4_gemm2_d16_fsk",
        .d64 => "tf_mg4_gemm2_d64_fsk",
        .d64_cl => "tf_mg4_gemm2_d64_fsk_cl",
        .d192 => "tf_mg4_gemm2_d192_fsk",
        .pair2 => "tf_mg4_gemm2_fsk",
    };
}

const FskPlan = struct { z_col: usize, splits: usize };

fn planFor(n: usize, k: usize) FskPlan {
    if (n == 6656 and k == 19968) return .{ .z_col = 6144, .splits = 6 };
    if (n == 8704 and k == 6656) return .{ .z_col = 6144, .splits = 2 };
    const z_col = if (n > 128) ((n - 128) / 128) * 128 else 0;
    return .{ .z_col = z_col, .splits = 2 };
}

fn stepDepthFsk(s: c.Shape) usize {
    return 2 * s.k / 64 + 72;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

fn dot(x: []const f32, y: []const f32) [2]f64 {
    const V = @Vector(8, f64);
    var s: V = @splat(0);
    var m: V = @splat(0);
    var i: usize = 0;
    while (i < x.len) : (i += 8) {
        const a: @Vector(8, f32) = x[i..][0..8].*;
        const b: @Vector(8, f32) = y[i..][0..8].*;
        const p = @as(V, @floatCast(a)) * @as(V, @floatCast(b));
        s += p;
        m += @abs(p);
    }
    return .{ @reduce(.Add, s), @reduce(.Add, m) };
}

fn putNibble(codes: []u8, i: usize, v: u8) void {
    const b = &codes[i / 2];
    b.* = if (i % 2 == 0) (b.* & 0xf0) | v else (b.* & 0x0f) | (v << 4);
}

const fsk_rule = "FP4 codes hold no NaN: NaN, +Inf, -Inf in inv and 0x7f e4m3 scale in a row and weight column; output class matches float64";
const fsk_d16_served = [_]c.Shape{ .{ .rows = 1, .n = 6656, .k = 19968 }, .{ .rows = 16, .n = 6656, .k = 19968 }, .{ .rows = 16, .n = 8704, .k = 6656 } };
const fsk_d64_served = [_]c.Shape{ .{ .rows = 24, .n = 6656, .k = 19968 }, .{ .rows = 64, .n = 6656, .k = 19968 }, .{ .rows = 64, .n = 8704, .k = 6656 } };
const fsk_d64_cl_served = [_]c.Shape{ .{ .rows = 65, .n = 6656, .k = 19968 }, .{ .rows = 96, .n = 6656, .k = 19968 }, .{ .rows = 128, .n = 6656, .k = 19968 } };
const fsk_d192_served = [_]c.Shape{ .{ .rows = 129, .n = 8704, .k = 6656 }, .{ .rows = 192, .n = 8704, .k = 6656 }, .{ .rows = 160, .n = 8704, .k = 6656 } };
const fsk_p2_served = [_]c.Shape{ .{ .rows = 128, .n = 6656, .k = 19968 }, .{ .rows = 192, .n = 6656, .k = 19968 }, .{ .rows = 256, .n = 8704, .k = 6656 } };

const FskJob = struct {
    t: *const FskCase,
    j0: usize,
    j1: usize,
    sim: ?struct { acc: c.Accum, order: g.Order } = null,
    out: []f64,
    mag: []f64,
    col: []f32 = &.{},
    terms: []f64 = &.{},

    pub fn run(job: *FskJob) void {
        job.t.part(job);
    }
};

pub const FskCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    base_f: cuda.Function,
    fixup_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    kind: FskKind,
    control: bool = false,
    shape: c.Shape = undefined,
    plan: FskPlan = .{ .z_col = 0, .splits = 2 },
    token: bool = false,
    xc: []u8 = &.{},
    xs: []u8 = &.{},
    wc: []u8 = &.{},
    ws: []u8 = &.{},
    alpha: f32 = 1,
    inv: []f32 = &.{},
    deq: []f32 = &.{},
    lut: [256]f32 = undefined,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_part: u64 = 0,
    dev_out: u64 = 0,
    dev_base: u64 = 0,

    const vt = g.hooks(FskCase);

    pub fn kernel(self: *FskCase) g.Kernel {
        const names = [5][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_gemm2_d16_fsk (batch-invariant FSK 16x64)", "control: muse_glimmer tf_mg4_gemm2_d16_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d64_fsk (batch-invariant FSK 64x64)", "control: muse_glimmer tf_mg4_gemm2_d64_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d64_fsk_cl (batch-invariant FSK 64x128 cl2)", "control: muse_glimmer tf_mg4_gemm2_d64_fsk_cl missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d192_fsk (batch-invariant FSK 192x128)", "control: muse_glimmer tf_mg4_gemm2_d192_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_fsk (batch-invariant FSK Pair2 128x128)", "control: muse_glimmer tf_mg4_gemm2_fsk missing last split" },
        };
        const base_name = if (self.kind == .pair2) "tf_mg4_gemm2_d64_fsk (cross-tile batch invariance)" else "tf_mg4_gemm2_fsk (cross-tile batch invariance)";
        return .{
            .spec = .{
                .name = names[@backingInt(self.kind)][@intFromBool(self.control)],
                .accum = .f32,
                .depth = stepDepthFsk,
                .ops = 2,
                .out = .bf16,
                .nan = .{ .stated = fsk_rule },
                .replaces = if (self.control) null else base_name,
                .tiles = .{ .{ .size = fskBm(self.kind) }, .{ .size = fskBn(self.kind), .step = 64, .min = 64 }, .{ .size = 256, .step = 256, .min = 256 } },
                .served = switch (self.kind) {
                    .d16 => &fsk_d16_served,
                    .d64 => &fsk_d64_served,
                    .d64_cl => &fsk_d64_cl_served,
                    .d192 => &fsk_d192_served,
                    .pair2 => &fsk_p2_served,
                },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *FskCase) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *FskCase) void {
        const a = self.rig.gpu.gpa;
        for ([_][]u8{ self.xc, self.xs, self.wc, self.ws }) |s| a.free(s);
        a.free(self.inv);
        a.free(self.deq);
        self.xc = &.{};
        self.xs = &.{};
        self.wc = &.{};
        self.ws = &.{};
        self.inv = &.{};
        self.deq = &.{};
    }

    fn slot(i: usize, h: usize) usize {
        return (i / 64 * 2 + h) * 64 + i % 64;
    }

    fn value(self: *const FskCase, codes: []const u8, scales: []const u8, i: usize) f32 {
        const b = codes[i / 2];
        return fp4[if (i % 2 == 0) b & 0xf else b >> 4] * self.lut[scales[i / 16]];
    }

    pub fn prepare(self: *FskCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 256 or shape.k % 256 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.plan = planFor(shape.n, shape.k);
        self.token = fill == .nonfinite or shape.rows % 2 == 1;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const pk = 2 * k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&self.lut, 0..) |*v, i| v.* = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
        self.xc = try a.alloc(u8, rows * pk / 2);
        self.xs = try a.alloc(u8, rows * pk / 16);
        self.wc = try a.alloc(u8, n * k / 2);
        self.ws = try a.alloc(u8, n * k / 16);
        self.inv = try a.alloc(f32, rows);
        if (fill == .stress) {
            const e = std.math.clamp(@as(i32, std.math.log2_int(usize, (1 << 24) / (18 * pk))) - 2, -6, 8);
            @memset(self.xs, @intCast((e + 7) * 8));
            self.alpha = 1;
            @memset(self.inv, 1);
            @memset(self.ws, 0x48);
            for (0..rows) |r| for (0..2) |h| for (0..k / 2) |i| {
                const v: u8 = 6 + rng.uintLessThan(u8, 2);
                putNibble(self.xc[r * pk / 2 ..], slot(i, h), v);
                putNibble(self.xc[r * pk / 2 ..], slot(k / 2 + i, h), if (i < 8) v - 1 else v);
            };
            for (0..n) |j| for (0..k / 2) |i| {
                const v: u8 = 6 + rng.uintLessThan(u8, 2);
                putNibble(self.wc[j * k / 2 ..], i, v);
                putNibble(self.wc[j * k / 2 ..], k / 2 + i, v | 8);
            };
        } else {
            rng.bytes(self.xc);
            for (self.xs) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            rng.bytes(self.wc);
            for (self.ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            self.alpha = 0.005 + rng.float(f32) * 0.03;
            for (self.inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        }
        if (fill == .nonfinite and rows >= 4) {
            self.inv[0] = std.math.nan(f32);
            self.inv[1] = std.math.inf(f32);
            self.inv[2] = -std.math.inf(f32);
            self.xs[3 * pk / 16 + 4] = 0x7f;
            self.ws[(n - 1) * k / 16 + 1] = 0x7f;
        }
        self.deq = try a.alloc(f32, rows * pk);
        for (self.deq, 0..) |*v, i| v.* = self.value(self.xc, self.xs, i);
        const p = quant.padRows(rows);
        const words = cuda.modelopt.padded(n) / 64 * (k / 64) * 2048;
        const tiles = cuda.modelopt.padded(n) * k / 16;
        const zeros = try a.alloc(u8, @max(p * pk / 2, words));
        defer a.free(zeros);
        @memset(zeros, 0);
        const codes = try a.dupe(u8, zeros[0 .. p * pk / 2]);
        defer a.free(codes);
        const scales = try a.dupe(u8, zeros[0 .. p * pk / 16]);
        defer a.free(scales);
        for (0..rows) |r| for (0..pk / 16) |b| {
            @memcpy(codes[quant.codeAt(r, b, pk)..][0..8], self.xc[(r * pk / 16 + b) * 8 ..][0..8]);
            scales[quant.scaleAt(r, b, pk)] = self.xs[r * pk / 16 + b];
        };
        self.dev_xc = try self.rig.input(codes);
        self.dev_xs = try self.rig.input(scales);
        self.dev_inv = if (self.token) try self.rig.input(std.mem.sliceAsBytes(self.inv)) else 0;
        self.dev_w = try self.rig.input(zeros[0..words]);
        self.dev_ws = try self.rig.input(zeros[0..tiles]);
        const src = [2]u64{ try self.rig.scratch(self.wc.len), try self.rig.scratch(self.ws.len) };
        for (src, [2][]const u8{ self.wc, self.ws }) |ptr, h| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
        }
        try self.pack.fp4Lane(self.rig.s, src[0], src[1], self.dev_w, self.dev_ws, n, k);
        try self.rig.s.synchronize();
        self.dev_part = try self.rig.scratch(rows * (n - self.plan.z_col) * self.plan.splits * 4);
        self.dev_out = try self.rig.output(rows * n * 2);
        self.dev_base = try self.rig.scratch(rows * n * 2);
        return true;
    }

    fn launchFsk(self: *FskCase, f: cuda.Function, kind: FskKind, out: u64, plant: bool) !void {
        const x = self.shape;
        const bm_t = fskBm(kind);
        const bn_t = fskBn(kind);
        const rows_t = (x.rows + bm_t - 1) / bm_t;
        const c0 = self.plan.z_col / bn_t;
        const c1 = (x.n - self.plan.z_col + bn_t - 1) / bn_t;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(out);
        a.add(self.dev_part);
        for ([_]usize{ x.rows, x.n, x.k, self.plan.z_col, self.plan.splits }) |v| a.add(@as(c_int, @intCast(v)));
        if (kind == .d64_cl) {
            const rt_pairs = (rows_t + 1) / 2;
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(2 * rt_pairs * (c0 + self.plan.splits * c1)) }, .block = .{ .x = fskThreads(kind) }, .shared = fskSmem(kind), .cluster = .{ .x = 2 } }, self.rig.s, &a);
        } else {
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((c0 + self.plan.splits * c1) * rows_t) }, .block = .{ .x = fskThreads(kind) }, .shared = fskSmem(kind) }, self.rig.s, &a);
        }
        const fix_splits = if (plant) self.plan.splits - 1 else self.plan.splits;
        const total_pairs = x.rows * ((x.n - self.plan.z_col) / 2);
        var fa: cuda.Args = .{};
        fa.add(self.dev_part);
        fa.add(self.dev_inv);
        fa.add(self.alpha);
        fa.add(out);
        for ([_]usize{ x.rows, x.n, self.plan.z_col, fix_splits }) |v| fa.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fixup_fsk_fn(), .{ .grid = .{ .x = @intCast((total_pairs + 255) / 256) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &fa);
        try self.rig.s.synchronize();
    }

    fn fixup_fsk_fn(self: *const FskCase) cuda.Function {
        return self.fixup_f;
    }

    pub fn run(self: *FskCase) !void {
        try self.launchFsk(self.f, self.kind, self.dev_out, self.control);
    }

    pub fn replaced(self: *FskCase) ![]const u8 {
        const bk: FskKind = if (self.kind == .pair2) .d64 else .pair2;
        try self.launchFsk(self.base_f, bk, self.dev_base, false);
        return self.rig.bytes(self.dev_base, self.shape.rows * self.shape.n * 2);
    }

    pub fn count(self: *FskCase) usize {
        return self.shape.rows * self.shape.n;
    }

    fn column(self: *const FskCase, j: usize, out: []f32) void {
        const k = self.shape.k;
        for (out, 0..) |*v, i| v.* = self.value(self.wc[j * k / 2 ..], self.ws[j * k / 16 ..], i / 128 * 64 + i % 64);
    }

    fn part(self: *const FskCase, job: *FskJob) void {
        const pk = 2 * self.shape.k;
        var j = job.j0;
        while (j < job.j1) : (j += 8) {
            for (0..8) |q| self.column(j + q, job.col[q * pk ..][0..pk]);
            for (0..self.shape.rows) |r| for (0..8) |q| {
                const xr = self.deq[r * pk ..][0..pk];
                const wr = job.col[q * pk ..][0..pk];
                const iv: f64 = if (self.token) self.inv[r] else 1;
                const o = r * self.shape.n + j + q;
                if (job.sim) |how| {
                    for (job.terms, xr, wr) |*t, u, v| t.* = @as(f64, u) * v;
                    job.out[o] = self.alpha * iv * contract.rows.sumIn(how.acc, how.order, job.terms);
                } else {
                    const d = dot(xr, wr);
                    job.out[o] = self.alpha * iv * d[0];
                    job.mag[o] = @abs(self.alpha * iv) * d[1];
                }
            };
        }
    }

    pub fn reference(self: *FskCase, want: []f64, mag: []f64) !void {
        return self.jobs(null, want, mag);
    }

    pub fn simulate(self: *FskCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.jobs(.{ .acc = acc, .order = order }, out, &.{});
    }

    fn jobs(self: *FskCase, sim: @FieldType(FskJob, "sim"), out: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const pk = 2 * self.shape.k;
        const groups = self.shape.n / 8;
        const cnt = threads.count(threads.maximum, groups);
        const per = (groups + cnt - 1) / cnt * 8;
        var list: [threads.maximum]FskJob = undefined;
        const bufs = try a.alloc(f32, cnt * 8 * pk);
        defer a.free(bufs);
        const terms = try a.alloc(f64, if (sim != null) cnt * pk else 0);
        defer a.free(terms);
        var used: usize = 0;
        for (0..cnt) |i| {
            const j0 = i * per;
            if (j0 >= self.shape.n) break;
            list[i] = .{ .t = self, .j0 = j0, .j1 = @min(j0 + per, self.shape.n), .sim = sim, .out = out, .mag = mag, .col = bufs[i * 8 * pk ..][0 .. 8 * pk], .terms = if (sim != null) terms[i * pk ..][0..pk] else &.{} };
            used += 1;
        }
        threads.run(FskJob, list[0..used], .normal);
    }
};

const argmax_rule = "softcap_bf16(+-Inf) = +-cap (finite); any NaN flags nonfinite=1 and token=0xffffffff; ties pick lowest id";
const argmax_served = [_]c.Shape{ .{ .rows = 128, .n = 4096, .k = 6656 }, .{ .rows = 192, .n = 8192, .k = 6656 }, .{ .rows = 256, .n = 16384, .k = 6656 } };

pub const ArgmaxScCase = struct {
    rig: rig_.Rig,
    fused_f: cuda.Function,
    merge_f: cuda.Function,
    ref_gemm_f: cuda.Function,
    round_k: *const tr.Kernels,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.05,
    cap: f32 = 30.0,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_tp: u64 = 0,
    dev_logits: u64 = 0,
    dev_out: u64 = 0,
    dev_ref: u64 = 0,
    msg: [200]u8 = undefined,

    const vt = g.hooks(ArgmaxScCase);

    pub fn kernel(self: *ArgmaxScCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_argmax_sc wrong cap" else "cuda muse_glimmer tf_mg4_gemm2_argmax_sc + tf_mg4_argmax_merge",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = argmax_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &argmax_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *ArgmaxScCase) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *ArgmaxScCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const pk = 2 * k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const xc = try a.alloc(u8, rows * pk / 2);
        defer a.free(xc);
        const xs = try a.alloc(u8, rows * pk / 16);
        defer a.free(xs);
        const wc = try a.alloc(u8, n * k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, n * k / 16);
        defer a.free(ws);
        const inv = try a.alloc(f32, rows);
        defer a.free(inv);
        rng.bytes(xc);
        for (xs) |*v| v.* = 0x28 + rng.uintLessThan(u8, 0x20);
        rng.bytes(wc);
        for (ws) |*v| v.* = 0x28 + rng.uintLessThan(u8, 0x20);
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) 5.0 else 0.05;
        if (fill == .nonfinite and rows >= 4) {
            inv[0] = std.math.nan(f32);
            inv[1] = std.math.inf(f32);
            inv[2] = -std.math.inf(f32);
            xs[3 * pk / 16 + 4] = 0x7f;
        }
        const p = quant.padRows(rows);
        const words = cuda.modelopt.padded(n) / 64 * (k / 64) * 2048;
        const tiles = cuda.modelopt.padded(n) * k / 16;
        const zeros = try a.alloc(u8, @max(p * pk / 2, words));
        defer a.free(zeros);
        @memset(zeros, 0);
        const codes = try a.dupe(u8, zeros[0 .. p * pk / 2]);
        defer a.free(codes);
        const scales = try a.dupe(u8, zeros[0 .. p * pk / 16]);
        defer a.free(scales);
        for (0..rows) |r| for (0..pk / 16) |b| {
            @memcpy(codes[quant.codeAt(r, b, pk)..][0..8], xc[(r * pk / 16 + b) * 8 ..][0..8]);
            scales[quant.scaleAt(r, b, pk)] = xs[r * pk / 16 + b];
        };
        self.dev_xc = try self.rig.input(codes);
        self.dev_xs = try self.rig.input(scales);
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(inv));
        self.dev_w = try self.rig.input(zeros[0..words]);
        self.dev_ws = try self.rig.input(zeros[0..tiles]);
        const src = [2]u64{ try self.rig.scratch(wc.len), try self.rig.scratch(ws.len) };
        for (src, [2][]const u8{ wc, ws }) |ptr, h| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
        }
        try self.pack.fp4Lane(self.rig.s, src[0], src[1], self.dev_w, self.dev_ws, n, k);
        try self.rig.s.synchronize();
        const n_tiles = (n + 127) / 128;
        self.dev_tp = try self.rig.scratch(rows * n_tiles * 12);
        self.dev_logits = try self.rig.scratch(rows * n * 2);
        self.dev_out = try self.rig.output(rows * @sizeOf(tr.Pick));
        self.dev_ref = try self.rig.scratch(rows * @sizeOf(tr.Pick));
        return true;
    }

    pub fn run(self: *ArgmaxScCase) !void {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const n_tiles = (x.n + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) @as(f32, 0.25) else self.cap);
        a.add(self.dev_tp);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fused_f, .{ .grid = .{ .x = @intCast(rows_t * n_tiles) }, .block = .{ .x = 288 }, .shared = 41520 }, self.rig.s, &a);
        var ma: cuda.Args = .{};
        ma.add(self.dev_tp);
        ma.add(self.dev_out);
        ma.add(@as(c_int, @intCast(n_tiles)));
        try cuda.launch.launch(self.merge_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &ma);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *ArgmaxScCase) usize {
        return self.shape.rows * @sizeOf(tr.Pick);
    }

    pub fn reference(_: *ArgmaxScCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *ArgmaxScCase, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const n_tiles = (x.n + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(self.dev_logits);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_gemm_f, .{ .grid = .{ .x = @intCast(rows_t * n_tiles) }, .block = .{ .x = 288 }, .shared = 41520 }, self.rig.s, &a);
        try self.round_k.argmaxSoftcap(self.rig.s, self.dev_logits, self.dev_ref, x.rows, x.n, x.n, self.cap);
        try self.rig.s.synchronize();
        const got = try self.rig.outputBytes();
        const want = try self.rig.bytes(self.dev_ref, got.len);
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "pick byte {d} of {d} is 0x{x:0>2} where Pair2+argmaxSoftcap gives 0x{x:0>2}", .{ at, got.len, got[at], want[at] });
        }
        return null;
    }
};

pub const Set = struct {
    mod: ?cuda.Module = null,
    round_mod: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    round_k: ?tr.Kernels = null,
    fsk: [10]FskCase = undefined,
    head_fsk: [8]head_fsk.HeadFskCase = undefined,
    argmax: [2]ArgmaxScCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.round_mod = try cuda.Module.load(gpu.d, cuda.kernels.tree_round);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        self.round_k = try tr.Kernels.resolve(self.round_mod.?);
        const m = &self.mod.?;
        const fixup_f = try m.function("tf_mg4_fixup_fsk");
        const p2_f = try m.function("tf_mg4_gemm2_fsk");
        const d64_f = try m.function("tf_mg4_gemm2_d64_fsk");
        try p2_f.allowDynamicShared(41520);
        try d64_f.allowDynamicShared(27712);
        for (&self.fsk, 0..) |*x, i| {
            const kind: FskKind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(fskSymbol(kind));
            try f.allowDynamicShared(fskSmem(kind));
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .base_f = if (kind == .pair2) d64_f else p2_f, .fixup_f = fixup_f, .pack = &self.pack.?, .kind = kind, .control = i % 2 == 1 };
        }
        const h64_f = try m.function("tf_mg4_gemm2_head128_64_fsk");
        const h128_f = try m.function("tf_mg4_gemm2_head128_128_fsk");
        try h64_f.allowDynamicShared(27712);
        try h128_f.allowDynamicShared(46144);
        for (&self.head_fsk, 0..) |*x, i| {
            const kind: head_fsk.HeadFskKind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(head_fsk.headSymbol(kind));
            try f.allowDynamicShared(head_fsk.headSmem(kind));
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .base_f = if (kind == .h128) h64_f else h128_f, .fixup_f = fixup_f, .pack = &self.pack.?, .kind = kind, .control = i % 2 == 1 };
        }
        const fused_f = try m.function("tf_mg4_gemm2_argmax_sc");
        const merge_f = try m.function("tf_mg4_argmax_merge");
        const ref_f = try m.function("tf_mg4_gemm2");
        try fused_f.allowDynamicShared(41520);
        try ref_f.allowDynamicShared(41520);
        for (&self.argmax, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fused_f = fused_f, .merge_f = merge_f, .ref_gemm_f = ref_f, .round_k = &self.round_k.?, .pack = &self.pack.?, .control = i == 1 };
        }
        self.used = true;
        for (&self.fsk) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.head_fsk) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.argmax) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.fsk) |*x| x.deinit();
            for (&self.head_fsk) |*x| x.deinit();
            for (&self.argmax) |*x| x.deinit();
        }
        if (self.round_mod) |*r| r.unload();
        if (self.pack) |*p| p.unload();
        if (self.mod) |*m| m.unload();
    }
};
