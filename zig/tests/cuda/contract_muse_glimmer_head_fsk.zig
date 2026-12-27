//! Muse Glimmer 1.5 Fixed-Zone Split-K per-head (128-col) two-term W4A4 o_proj kernels under the CUDA kernel contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const threads = contract.reference_threads;
const fp4 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

pub const HeadFskKind = enum { h16, h64, h96, h128, h192 };

pub fn headBm(kind: HeadFskKind) usize {
    return switch (kind) {
        .h16 => 16,
        .h64 => 64,
        .h96 => 96,
        .h128 => 128,
        .h192 => 192,
    };
}

pub fn headBn(kind: HeadFskKind) usize {
    return if (kind == .h96) 128 else 64;
}

pub fn headThreads(kind: HeadFskKind) u32 {
    return switch (kind) {
        .h16, .h64 => 128,
        .h96, .h128 => 288,
        .h192 => 416,
    };
}

pub fn headSmem(kind: HeadFskKind) u32 {
    return switch (kind) {
        .h16 => 27712,
        .h64 => 41520,
        .h96 => 92224,
        .h128 => 46144,
        .h192 => 80720,
    };
}

pub fn headSymbol(kind: HeadFskKind) [:0]const u8 {
    return switch (kind) {
        .h16 => "tf_mg4_gemm2_head128_16_fsk",
        .h64 => "tf_mg4_gemm2_head128_64_fsk",
        .h96 => "tf_mg4_gemm2_head128_96_fsk",
        .h128 => "tf_mg4_gemm2_head128_128_fsk",
        .h192 => "tf_mg4_gemm2_head128_192_fsk",
    };
}

const FskPlan = struct { z_col: usize, splits: usize };

fn headPlanFor(n: usize, k: usize) FskPlan {
    if (n == 6656 and k == 4096) return .{ .z_col = 6144, .splits = 8 };
    const z_col = if (n > 128) ((n - 128) / 128) * 128 else 0;
    const splits: usize = if (k >= 512 and (k / 128) % 4 == 0) 4 else 2;
    return .{ .z_col = z_col, .splits = splits };
}

fn stepDepthHead(s: c.Shape) usize {
    return 2 * s.k / 64 + 72;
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

const fsk_rule = "FP4 codes hold no NaN: NaN, +Inf, -Inf in inv_head and 0x7f e4m3 scale in a row and weight column; output class matches float64";
const head_16_served = [_]c.Shape{ .{ .rows = 1, .n = 6656, .k = 4096 }, .{ .rows = 16, .n = 6656, .k = 4096 } };
const head_64_served = [_]c.Shape{ .{ .rows = 17, .n = 6656, .k = 4096 }, .{ .rows = 64, .n = 6656, .k = 4096 } };
const head_128_served = [_]c.Shape{ .{ .rows = 65, .n = 6656, .k = 4096 }, .{ .rows = 128, .n = 6656, .k = 4096 }, .{ .rows = 256, .n = 6656, .k = 4096 } };
const head_192_served = [_]c.Shape{ .{ .rows = 129, .n = 6656, .k = 4096 }, .{ .rows = 192, .n = 6656, .k = 4096 } };

const HeadFskJob = struct {
    t: *const HeadFskCase,
    j0: usize,
    j1: usize,
    sim: ?struct { acc: c.Accum, order: g.Order } = null,
    out: []f64,
    mag: []f64,
    col: []f32 = &.{},
    terms: []f64 = &.{},

    pub fn run(job: *HeadFskJob) void {
        job.t.part(job);
    }
};

pub const HeadFskCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    base_f: cuda.Function,
    fixup_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    kind: HeadFskKind,
    control: bool = false,
    shape: c.Shape = undefined,
    plan: FskPlan = .{ .z_col = 0, .splits = 4 },
    xc: []u8 = &.{},
    xs: []u8 = &.{},
    wc: []u8 = &.{},
    ws: []u8 = &.{},
    alpha: f32 = 1,
    inv_head: []f32 = &.{},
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

    const vt = g.hooks(HeadFskCase);

    pub fn kernel(self: *HeadFskCase) g.Kernel {
        const names = [5][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_gemm2_head128_16_fsk (batch-invariant FSK head128 16x64 KS=2)", "control: muse_glimmer tf_mg4_gemm2_head128_16_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_head128_64_fsk (batch-invariant FSK head128 64x64 KS=2)", "control: muse_glimmer tf_mg4_gemm2_head128_64_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_head128_96_fsk (batch-invariant FSK head128 96x128 KS=2)", "control: muse_glimmer tf_mg4_gemm2_head128_96_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_head128_128_fsk (batch-invariant FSK head128 128x64)", "control: muse_glimmer tf_mg4_gemm2_head128_128_fsk missing last split" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_head128_192_fsk (batch-invariant FSK head128 192x64)", "control: muse_glimmer tf_mg4_gemm2_head128_192_fsk missing last split" },
        };
        const base_name = if (self.kind == .h128) "tf_mg4_gemm2_head128_64_fsk (cross-tile batch invariance)" else "tf_mg4_gemm2_head128_128_fsk (cross-tile batch invariance)";
        const bn = headBn(self.kind);
        return .{
            .spec = .{
                .name = names[@intFromEnum(self.kind)][@intFromBool(self.control)],
                .accum = .f32,
                .depth = stepDepthHead,
                .ops = 2,
                .out = .bf16,
                .nan = .{ .stated = fsk_rule },
                .replaces = if (self.control) null else base_name,
                .tiles = .{ .{ .size = headBm(self.kind) }, .{ .size = bn, .step = bn, .min = bn }, .{ .size = 256, .step = 256, .min = 256 } },
                .served = switch (self.kind) {
                    .h16 => &head_16_served,
                    .h64 => &head_64_served,
                    .h96, .h192 => &head_192_served,
                    .h128 => &head_128_served,
                },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *HeadFskCase) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *HeadFskCase) void {
        const a = self.rig.gpu.gpa;
        for ([_][]u8{ self.xc, self.xs, self.wc, self.ws }) |s| a.free(s);
        a.free(self.inv_head);
        a.free(self.deq);
        self.xc = &.{};
        self.xs = &.{};
        self.wc = &.{};
        self.ws = &.{};
        self.inv_head = &.{};
        self.deq = &.{};
    }

    fn slot(i: usize, h: usize) usize {
        return (i / 64 * 2 + h) * 64 + i % 64;
    }

    fn value(self: *const HeadFskCase, codes: []const u8, scales: []const u8, i: usize) f32 {
        const b = codes[i / 2];
        return fp4[if (i % 2 == 0) b & 0xf else b >> 4] * self.lut[scales[i / 16]];
    }

    pub fn prepare(self: *HeadFskCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const bn = headBn(self.kind);
        if (shape.rows == 0 or shape.n < bn or shape.n % bn != 0 or shape.k < 256 or shape.k % 256 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.plan = headPlanFor(shape.n, shape.k);
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const pk = 2 * k;
        const n_heads = k / 128;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&self.lut, 0..) |*v, i| v.* = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
        self.xc = try a.alloc(u8, rows * pk / 2);
        self.xs = try a.alloc(u8, rows * pk / 16);
        self.wc = try a.alloc(u8, n * k / 2);
        self.ws = try a.alloc(u8, n * k / 16);
        self.inv_head = try a.alloc(f32, rows * n_heads);
        if (fill == .stress) {
            const e = std.math.clamp(@as(i32, std.math.log2_int(usize, (1 << 24) / (18 * pk))) - 2, -6, 8);
            @memset(self.xs, @intCast((e + 7) * 8));
            self.alpha = 1;
            @memset(self.inv_head, 1);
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
            for (self.inv_head) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        }
        if (fill == .nonfinite and rows >= 4) {
            self.inv_head[0 * n_heads + 0] = std.math.nan(f32);
            self.inv_head[1 * n_heads + 0] = std.math.inf(f32);
            self.inv_head[2 * n_heads + 0] = -std.math.inf(f32);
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
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(self.inv_head));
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

    fn launchHeadFsk(self: *HeadFskCase, f: cuda.Function, kind: HeadFskKind, out: u64, plant: bool) !void {
        const x = self.shape;
        const bm_t = headBm(kind);
        const bn_t = headBn(kind);
        const rows_t = (x.rows + bm_t - 1) / bm_t;
        const c0 = self.plan.z_col / bn_t;
        const c1 = (x.n - self.plan.z_col + bn_t - 1) / bn_t;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(out);
        a.add(self.dev_part);
        for ([_]usize{ x.rows, x.n, x.k, self.plan.z_col, self.plan.splits }) |v| a.add(@as(c_int, @intCast(v)));
        const grid: u32 = @intCast((c0 + self.plan.splits * c1) * rows_t);
        try cuda.launch.launch(f, .{ .grid = .{ .x = grid }, .block = .{ .x = headThreads(kind) }, .shared = headSmem(kind) }, self.rig.s, &a);
        const fix_splits = if (plant) self.plan.splits - 1 else self.plan.splits;
        const total_pairs = x.rows * ((x.n - self.plan.z_col) / 2);
        var fa: cuda.Args = .{};
        fa.add(self.dev_part);
        fa.add(@as(u64, 0));
        fa.add(self.alpha);
        fa.add(out);
        for ([_]usize{ x.rows, x.n, self.plan.z_col, fix_splits }) |v| fa.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fixup_f, .{ .grid = .{ .x = @intCast((total_pairs + 255) / 256) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &fa);
        try self.rig.s.synchronize();
    }

    pub fn run(self: *HeadFskCase) !void {
        try self.launchHeadFsk(self.f, self.kind, self.dev_out, self.control);
    }

    pub fn replaced(self: *HeadFskCase) ![]const u8 {
        const bk: HeadFskKind = if (self.kind == .h128) .h64 else .h128;
        try self.launchHeadFsk(self.base_f, bk, self.dev_base, false);
        return self.rig.bytes(self.dev_base, self.shape.rows * self.shape.n * 2);
    }

    pub fn count(self: *HeadFskCase) usize {
        return self.shape.rows * self.shape.n;
    }

    fn column(self: *const HeadFskCase, j: usize, out: []f32) void {
        const k = self.shape.k;
        for (out, 0..) |*v, i| v.* = self.value(self.wc[j * k / 2 ..], self.ws[j * k / 16 ..], i / 128 * 64 + i % 64);
    }

    fn part(self: *const HeadFskCase, job: *HeadFskJob) void {
        const pk = 2 * self.shape.k;
        const n_heads = self.shape.k / 128;
        var j = job.j0;
        while (j < job.j1) : (j += 8) {
            for (0..8) |q| self.column(j + q, job.col[q * pk ..][0..pk]);
            for (0..self.shape.rows) |r| for (0..8) |q| {
                const xr = self.deq[r * pk ..][0..pk];
                const wr = job.col[q * pk ..][0..pk];
                const o = r * self.shape.n + j + q;
                if (job.sim) |how| {
                    for (0..n_heads) |kh| {
                        const sc: f64 = self.inv_head[r * n_heads + kh];
                        const base = kh * 256;
                        for (0..256) |p| job.terms[base + p] = @as(f64, xr[base + p]) * wr[base + p] * sc;
                    }
                    job.out[o] = self.alpha * contract.rows.sumIn(how.acc, how.order, job.terms);
                } else {
                    var sum: f64 = 0;
                    var mag: f64 = 0;
                    for (0..n_heads) |kh| {
                        const sc: f64 = self.inv_head[r * n_heads + kh];
                        const d = dot(xr[kh * 256 ..][0..256], wr[kh * 256 ..][0..256]);
                        sum += sc * d[0];
                        mag += @abs(sc) * d[1];
                    }
                    job.out[o] = self.alpha * sum;
                    job.mag[o] = @abs(self.alpha) * mag;
                }
            };
        }
    }

    pub fn reference(self: *HeadFskCase, want: []f64, mag: []f64) !void {
        return self.jobs(null, want, mag);
    }

    pub fn simulate(self: *HeadFskCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.jobs(.{ .acc = acc, .order = order }, out, &.{});
    }

    fn jobs(self: *HeadFskCase, sim: @FieldType(HeadFskJob, "sim"), out: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const pk = 2 * self.shape.k;
        const groups = self.shape.n / 8;
        const cnt = threads.count(threads.maximum, groups);
        const per = (groups + cnt - 1) / cnt * 8;
        var list: [threads.maximum]HeadFskJob = undefined;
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
        threads.run(HeadFskJob, list[0..used], .normal);
    }
};
