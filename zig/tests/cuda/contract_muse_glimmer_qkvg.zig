//! Contracts for fused Pair2 QKVG prompt kernels (`tf_mg4_rope_cs`, `qkvg_sliding`, `qkvg_full`) + planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");
const fp8_ref = @import("contract_muse_glimmer_kv8_fp8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;
const bm = quant.bm;
const head_dim: usize = 128;
const kv_heads: usize = 2;
const smem2: u32 = 41520;
const threads2: u32 = 288;
const qk_eps: f32 = 1e-6;

fn noSums(_: c.Shape) usize {
    return 0;
}
fn qkDepth(_: c.Shape) usize {
    return head_dim;
}

/// Contract for `tf_mg4_rope_cs` (precomputed prompt RoPE cos/sin table) + planted shifted-p0 red control.
pub const RopeCs = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    inv: []f32 = &.{},
    dev: [3]u64 = @splat(0),

    const vt = g.hooks(RopeCs);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = 64, .k = 0 },
        .{ .rows = 129, .n = 64, .k = 513 },
        .{ .rows = 300, .n = 64, .k = 4096 },
    };

    pub fn kernel(self: *RopeCs) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_rope_cs shifted p0" else "cuda muse_glimmer tf_mg4_rope_cs",
                .accum = .none,
                .depth = noSums,
                .ops = 4,
                .out = .f32,
                .tiles = .{ .{ .size = 4 }, .{}, .{ .size = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *RopeCs) void {
        self.rig.gpu.gpa.free(self.inv);
        self.inv = &.{};
        self.rig.deinit();
    }
    pub fn count(self: *const RopeCs) usize {
        return 2 * self.shape.rows * 64;
    }

    pub fn prepare(self: *RopeCs, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 512 or shape.n != 64) return false;
        self.rig.reset();
        self.rig.gpu.gpa.free(self.inv);
        self.inv = &.{};
        self.shape = shape;
        self.inv = try self.rig.gpu.gpa.alloc(f32, 64);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.inv, 0..) |*v, i| {
            const base = std.math.pow(f64, 500000.0, -@as(f64, @floatFromInt(2 * i)) / 128.0);
            v.* = @floatCast(if (fill == .stress) base * 100.0 else base * (0.5 + rng.float(f64)));
        }
        if (fill == .nonfinite) {
            self.inv[0] = std.math.nan(f32);
            self.inv[1] = std.math.inf(f32);
            self.inv[2] = -std.math.inf(f32);
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.inv));
        self.dev[1] = try self.rig.output(shape.rows * 64 * 4);
        self.dev[2] = try self.rig.output(shape.rows * 64 * 4);
        return true;
    }

    pub fn run(self: *RopeCs) !void {
        const p0 = self.shape.k + @as(usize, if (self.control) 1 else 0);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2] }) |v| a.add(v);
        a.add(@as(c_int, @intCast(p0)));
        a.add(@as(c_int, @intCast(self.shape.rows)));
        a.add(@as(u64, 0));
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast((self.shape.rows * 64 + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *RopeCs, want: []f64, mag: []f64) !void {
        const rows = self.shape.rows;
        for (0..rows) |r| {
            const pf: f32 = @floatFromInt(self.shape.k + r);
            for (0..64) |d| {
                const ang: f64 = @floatCast(pf * self.inv[d]);
                want[r * 64 + d] = @cos(ang);
                mag[r * 64 + d] = 1.0;
                want[rows * 64 + r * 64 + d] = @sin(ang);
                mag[rows * 64 + r * 64 + d] = 1.0;
            }
        }
    }
};

fn uploadQkvgInputs(rig: *rig_.Rig, pack: *const cuda.modelopt.Packer, rows: usize, h: usize, k: usize, fill: g.Fill, rng: std.Random, alpha: *f32, dev: *[9]u64, q_norm: *[]f32, k_norm: *[]f32) !void {
    const a = rig.gpu.gpa;
    const n = (2 * h + 2 * kv_heads) * head_dim;
    const pk = 2 * k;
    const p = quant.padRows(rows);
    const xc = try a.alloc(u8, p * pk / 2);
    defer a.free(xc);
    const xs = try a.alloc(u8, p * pk / 16);
    defer a.free(xs);
    @memset(xc, 0);
    @memset(xs, 0);
    rng.bytes(xc[0 .. rows * pk / 2]);
    for (xs[0 .. rows * pk / 16]) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
    const inv = try a.alloc(f32, rows);
    defer a.free(inv);
    for (inv) |*v| v.* = if (fill == .stress) 64.0 else 0.5 + rng.float(f32) * 1.5;
    if (fill == .nonfinite and rows >= 3) {
        inv[0] = std.math.nan(f32);
        inv[1] = std.math.inf(f32);
        inv[2] = -std.math.inf(f32);
    }
    dev[0] = try rig.input(xc);
    dev[1] = try rig.input(xs);
    dev[2] = try rig.input(std.mem.sliceAsBytes(inv));
    alpha.* = 0.005 + rng.float(f32) * 0.03;
    const wwords = cuda.modelopt.padded(n) / 64 * (k / 64) * 2048;
    const wtiles = cuda.modelopt.padded(n) * k / 16;
    const wc = try a.alloc(u8, n * k / 2);
    defer a.free(wc);
    const ws = try a.alloc(u8, n * k / 16);
    defer a.free(ws);
    rng.bytes(wc);
    for (ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
    if (fill == .nonfinite) {
        ws[5 * (k / 16) + 1] = 0x7f;
        ws[(h * head_dim + 3) * (k / 16) + 1] = 0x7f;
        ws[(2 * h * head_dim + 1) * (k / 16) + 1] = 0x7f;
        ws[((2 * h + kv_heads) * head_dim + 1) * (k / 16) + 1] = 0x7f;
    }
    const swc = try rig.scratch(wc.len);
    const sws = try rig.scratch(ws.len);
    try (cuda.DeviceBuffer{ .d = rig.gpu.d, .ptr = swc, .len = wc.len }).upload(0, wc);
    try (cuda.DeviceBuffer{ .d = rig.gpu.d, .ptr = sws, .len = ws.len }).upload(0, ws);
    dev[3] = try rig.scratch(wwords);
    dev[4] = try rig.scratch(wtiles);
    dev[5] = try rig.scratch(wwords);
    dev[6] = try rig.scratch(wtiles);
    try pack.fp4LaneIn(rig.s, swc, sws, dev[3], dev[4], n, k, true);
    try pack.fp4LaneIn(rig.s, swc, sws, dev[5], dev[6], n, k, false);
    q_norm.* = try a.alloc(f32, head_dim);
    k_norm.* = try a.alloc(f32, head_dim);
    for (q_norm.*) |*v| v.* = 0.7 + rng.float(f32) * 0.6;
    for (k_norm.*) |*v| v.* = 0.7 + rng.float(f32) * 0.6;
    const norms = try a.alloc(f32, 2 * head_dim);
    defer a.free(norms);
    @memcpy(norms[0..head_dim], q_norm.*);
    @memcpy(norms[head_dim..], k_norm.*);
    dev[7] = try rig.input(std.mem.sliceAsBytes(norms));
    dev[8] = try rig.scratch(rows * n * 2);
}

fn runBaseGemm(s: cuda.Stream, base_gemm: cuda.Function, dev: [9]u64, alpha: f32, rows: usize, n: usize, k: usize) !void {
    const rows_t = (rows + bm - 1) / bm;
    var ga: cuda.Args = .{};
    for ([_]u64{ dev[0], dev[1], dev[2], dev[5], dev[6] }) |v| ga.add(v);
    ga.add(alpha);
    for ([_]u64{ 0, 0 }) |v| ga.add(v);
    ga.add(@as(f32, 0.0));
    ga.add(dev[8]);
    for ([_]usize{ rows, n, k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(base_gemm, .{ .grid = .{ .x = @intCast(rows_t * (n / 128)) }, .block = .{ .x = threads2 }, .shared = smem2 }, s, &ga);
}

fn normRopeF64(src: []const u16, nw: []const f32, cs: []const f32, sn: []const f32, acc: ?c.Accum, order: g.Order, out_w: []f64, out_m: ?[]f64) void {
    var x: [head_dim]f64 = undefined;
    var sq: [head_dim]f64 = undefined;
    var s: f64 = 0.0;
    for (0..head_dim) |d| {
        x[d] = c.fromBf16(src[d]);
        sq[d] = x[d] * x[d];
        s += sq[d];
    }
    if (acc) |a| s = rows_.sumIn(a, order, &sq);
    const rstd = 1.0 / @sqrt(s / @as(f64, head_dim) + @as(f64, qk_eps));
    var y: [head_dim]f64 = undefined;
    for (0..head_dim) |d| y[d] = x[d] * rstd * @as(f64, nw[d]);
    for (0..64) |d| {
        const cv: f64 = cs[d];
        const sv: f64 = sn[d];
        out_w[d] = y[d] * cv - y[d + 64] * sv;
        out_w[d + 64] = y[d + 64] * cv + y[d] * sv;
        if (out_m) |m| {
            m[d] = @abs(y[d] * cv) + @abs(y[d + 64] * sv);
            m[d + 64] = @abs(y[d + 64] * cv) + @abs(y[d] * sv);
        }
    }
}

/// Contract for `tf_mg4_gemm2_qkvg_sliding` vs unfused `tf_mg4_gemm2` + f64 QK-norm/RoPE/ring reference.
pub const QkvgSliding = struct {
    rig: rig_.Rig,
    frag_fn: cuda.Function,
    base_gemm: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.015,
    p0: usize = 0,
    ring_len: usize = 1,
    q_norm: []f32 = &.{},
    k_norm: []f32 = &.{},
    rope_cos: []f32 = &.{},
    rope_sin: []f32 = &.{},
    wide: []u16 = &.{},
    dev: [9]u64 = @splat(0),
    rope_dev: [2]u64 = @splat(0),
    out_dev: [4]u64 = @splat(0),

    const vt = g.hooks(QkvgSliding);
    const served = [_]c.Shape{ .{ .rows = 129, .n = 32, .k = 6656 }, .{ .rows = 300, .n = 32, .k = 6656 } };

    pub fn kernel(self: *QkvgSliding) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_qkvg_sliding told one row fewer" else "cuda muse_glimmer tf_mg4_gemm2_qkvg_sliding",
                .accum = .f32,
                .depth = qkDepth,
                .ops = 8,
                .out = .bf16,
                .sums = .{ .bf16 = 0, .why = "bf16 output follows ss^-1/2 so a bf16 sum error is a few output ulps", .exact = false },
                .tiles = .{ .{ .size = bm }, .{ .size = 4, .step = 4, .min = 4 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *QkvgSliding) void {
        self.freeHost();
        self.rig.deinit();
    }

    fn freeHost(self: *QkvgSliding) void {
        const a = self.rig.gpu.gpa;
        for ([_][]f32{ self.q_norm, self.k_norm, self.rope_cos, self.rope_sin }) |s| a.free(s);
        a.free(self.wide);
        self.q_norm = &.{};
        self.k_norm = &.{};
        self.rope_cos = &.{};
        self.rope_sin = &.{};
        self.wide = &.{};
    }

    pub fn count(self: *const QkvgSliding) usize {
        return (2 * self.shape.rows * self.shape.n + 2 * self.ring_len * kv_heads) * head_dim;
    }

    pub fn prepare(self: *QkvgSliding, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 320 or shape.n < 4 or shape.n > 32 or shape.n % 4 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.freeHost();
        self.shape = shape;
        self.ring_len = shape.rows;
        self.p0 = if (shape.rows >= 6) 5 else if (shape.rows >= 2) 1 else 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try uploadQkvgInputs(&self.rig, self.pack, shape.rows, shape.n, shape.k, fill, rng, &self.alpha, &self.dev, &self.q_norm, &self.k_norm);
        const a = self.rig.gpu.gpa;
        self.rope_cos = try a.alloc(f32, shape.rows * 64);
        self.rope_sin = try a.alloc(f32, shape.rows * 64);
        for (0..shape.rows) |r| {
            const pf: f64 = @floatFromInt(self.p0 + r);
            for (0..64) |d| {
                const ang = pf * std.math.pow(f64, 500000.0, -@as(f64, @floatFromInt(2 * d)) / 128.0);
                self.rope_cos[r * 64 + d] = @floatCast(@cos(ang));
                self.rope_sin[r * 64 + d] = @floatCast(@sin(ang));
            }
        }
        self.rope_dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.rope_cos));
        self.rope_dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.rope_sin));
        try self.rig.s.synchronize();
        const qw = shape.n * head_dim;
        const kvw = kv_heads * head_dim;
        self.out_dev[0] = try self.rig.output(shape.rows * qw * 2);
        self.out_dev[1] = try self.rig.output(shape.rows * qw * 2);
        self.out_dev[2] = try self.rig.output(self.ring_len * kvw * 2);
        self.out_dev[3] = try self.rig.output(self.ring_len * kvw * 2);
        return true;
    }

    pub fn run(self: *QkvgSliding) !void {
        const x = self.shape;
        const rows = if (self.control) x.rows - 1 else x.rows;
        if (rows > 0) {
            const rows_t = (rows + bm - 1) / bm;
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |v| a.add(v);
            a.add(self.alpha);
            for ([_]u64{ self.dev[7], self.dev[7] + head_dim * 4, self.rope_dev[0], self.rope_dev[1], self.out_dev[0], self.out_dev[1], self.out_dev[2], self.out_dev[3] }) |v| a.add(v);
            for ([_]usize{ self.p0, self.ring_len, rows, x.n, kv_heads, x.k }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(qk_eps);
            a.add(@as(c_int, @intCast(@min(rows_t, 12))));
            a.add(@as(c_int, 0));
            a.add(@as(u64, 0));
            a.add(@as(u64, 0));
            try cuda.launch.launch(self.frag_fn, .{ .grid = .{ .x = @intCast(rows_t * (2 * x.n + 2 * kv_heads)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    fn evalWide(self: *const QkvgSliding, acc: ?c.Accum, order: g.Order, out_w: []f64, out_m: ?[]f64) void {
        const x = self.shape;
        const qw = x.n * head_dim;
        const kvw = kv_heads * head_dim;
        const n = 2 * qw + 2 * kvw;
        const off_gate = x.rows * qw;
        const off_kr = 2 * x.rows * qw;
        const off_vr = off_kr + self.ring_len * kvw;
        for (0..x.rows) |r| {
            const row_w = self.wide[r * n ..][0..n];
            const pos = self.p0 + r;
            const r_ring = if (pos < self.ring_len) pos else pos % self.ring_len;
            for (0..qw) |j| {
                const v = c.fromBf16(row_w[qw + j]);
                out_w[off_gate + r * qw + j] = v;
                if (out_m) |m| m[off_gate + r * qw + j] = @abs(v);
            }
            for (0..x.n) |hd| {
                const at = r * qw + hd * head_dim;
                normRopeF64(row_w[hd * head_dim ..][0..head_dim], self.q_norm, self.rope_cos[r * 64 ..][0..64], self.rope_sin[r * 64 ..][0..64], acc, order, out_w[at..][0..head_dim], if (out_m) |m| m[at..][0..head_dim] else null);
            }
            for (0..kv_heads) |kh| {
                const k_at = off_kr + (r_ring * kv_heads + kh) * head_dim;
                normRopeF64(row_w[2 * qw + kh * head_dim ..][0..head_dim], self.k_norm, self.rope_cos[r * 64 ..][0..64], self.rope_sin[r * 64 ..][0..64], acc, order, out_w[k_at..][0..head_dim], if (out_m) |m| m[k_at..][0..head_dim] else null);
                const v_src = row_w[2 * qw + kvw + kh * head_dim ..][0..head_dim];
                const v_at = off_vr + (r_ring * kv_heads + kh) * head_dim;
                for (0..head_dim) |d| {
                    const v = c.fromBf16(v_src[d]);
                    out_w[v_at + d] = v;
                    if (out_m) |m| m[v_at + d] = @abs(v);
                }
            }
        }
    }

    pub fn reference(self: *QkvgSliding, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const x = self.shape;
        const n = 2 * x.n * head_dim + 2 * kv_heads * head_dim;
        try runBaseGemm(self.rig.s, self.base_gemm, self.dev, self.alpha, x.rows, n, x.k);
        try self.rig.s.synchronize();
        a.free(self.wide);
        self.wide = try a.alloc(u16, x.rows * n);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev[8], .len = self.wide.len * 2 }).download(0, std.mem.sliceAsBytes(self.wide));
        self.evalWide(null, .sequential, want, mag);
    }

    pub fn simulate(self: *QkvgSliding, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.evalWide(acc, order, out, null);
    }
};

const AttnSegsI8 = extern struct {
    kc: [8]u64,
    vc: [8]u64,
    ks: [8]u64,
    vs: [8]u64,
    meta: [8]u64,
    pt: [8]u64,
    ps: i64,
    row0: [8]c_int,
    n: c_int,
};
const QkW = extern struct { q: u64, k: u64, bf16: i32 };

/// Bit-exact contract for `tf_mg4_gemm2_qkvg_full` vs unfused `tf_mg4_gemm2` + `tf_mg_qk_kv_fp8_wht`.
pub const QkvgFull = struct {
    rig: rig_.Rig,
    frag_fn: cuda.Function,
    base_gemm: cuda.Function,
    base_qk_fp8: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.015,
    p0: usize = 505,
    np: usize = 2,
    q_norm: []f32 = &.{},
    k_norm: []f32 = &.{},
    dev: [9]u64 = @splat(0),
    pt_dev: u64 = 0,
    meta_dev: u64 = 0,
    out_dev: [3]u64 = @splat(0),
    base_q: u64 = 0,
    base_arena: u64 = 0,
    want: std.ArrayList(u8) = .empty,
    msg: [240]u8 = undefined,

    const vt = g.hooks(QkvgFull);
    const served = [_]c.Shape{ .{ .rows = 129, .n = 32, .k = 6656 }, .{ .rows = 300, .n = 32, .k = 6656 } };

    pub fn kernel(self: *QkvgFull) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_qkvg_full told one row fewer" else "cuda muse_glimmer tf_mg4_gemm2_qkvg_full (frag bit-exact)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = "tf_mg4_gemm2 then tf_mg_qk_kv_fp8_wht",
                .nan = .{ .stated = "NaN/+Inf/-Inf inv and 0x7f e4m3 weight scale match unfused gemm2 + qk_kv_fp8_wht bytes" },
                .tiles = .{ .{ .size = bm }, .{ .size = 4, .step = 4, .min = 4 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *QkvgFull) void {
        self.rig.gpu.gpa.free(self.q_norm);
        self.rig.gpu.gpa.free(self.k_norm);
        self.q_norm = &.{};
        self.k_norm = &.{};
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn arenaBytes(self: *const QkvgFull) usize {
        return self.np * fp8_ref.fp8_layer_page_bytes;
    }
    pub fn count(self: *const QkvgFull) usize {
        return 2 * self.shape.rows * self.shape.n * head_dim * 2 + self.arenaBytes();
    }
    pub fn reference(_: *QkvgFull, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *QkvgFull, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 320 or shape.n < 4 or shape.n > 32 or shape.n % 4 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.rig.gpu.gpa.free(self.q_norm);
        self.rig.gpu.gpa.free(self.k_norm);
        self.q_norm = &.{};
        self.k_norm = &.{};
        self.shape = shape;
        self.p0 = 505;
        self.np = (self.p0 + shape.rows + fp8_ref.page_tokens - 1) / fp8_ref.page_tokens;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try uploadQkvgInputs(&self.rig, self.pack, shape.rows, shape.n, shape.k, fill, rng, &self.alpha, &self.dev, &self.q_norm, &self.k_norm);
        const a = self.rig.gpu.gpa;
        const pt = try a.alloc(i32, self.np);
        defer a.free(pt);
        for (pt, 0..) |*v, i| v.* = @intCast(self.np - 1 - i);
        const meta = [_]i32{@intCast(self.p0)};
        self.pt_dev = try self.rig.input(std.mem.sliceAsBytes(pt));
        self.meta_dev = try self.rig.input(std.mem.sliceAsBytes(&meta));
        try self.rig.s.synchronize();
        const q_bytes = shape.rows * shape.n * head_dim * 2;
        const ab = self.arenaBytes();
        self.out_dev[0] = try self.rig.output(q_bytes);
        self.out_dev[1] = try self.rig.output(q_bytes);
        self.out_dev[2] = try self.rig.output(ab);
        self.base_q = try self.rig.scratch(q_bytes);
        self.base_arena = try self.rig.scratch(ab);
        return true;
    }

    pub fn run(self: *QkvgFull) !void {
        try self.rig.zero(self.out_dev[2], self.arenaBytes());
        const x = self.shape;
        const rows = if (self.control) x.rows - 1 else x.rows;
        if (rows > 0) {
            const rows_t = (rows + bm - 1) / bm;
            const cb = fp8_ref.page_tokens * fp8_ref.kv_width;
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |v| a.add(v);
            a.add(self.alpha);
            for ([_]u64{ self.dev[7], self.dev[7] + head_dim * 4, self.out_dev[0], self.out_dev[1], self.out_dev[2], self.out_dev[2] + cb, self.pt_dev }) |v| a.add(v);
            a.add(@as(i64, @intCast(fp8_ref.fp8_layer_page_bytes)));
            for ([_]usize{ self.p0, rows, x.n, kv_heads, x.k }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(qk_eps);
            a.add(@as(c_int, @intCast(@min(rows_t, 8))));
            a.add(@as(c_int, 0));
            a.add(@as(u64, 0));
            a.add(@as(u64, 0));
            a.add(@as(c_int, 0));
            try cuda.launch.launch(self.frag_fn, .{ .grid = .{ .x = @intCast(rows_t * (2 * x.n + 2 * kv_heads)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *QkvgFull) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const x = self.shape;
        const qw = x.n * head_dim;
        const kvw = kv_heads * head_dim;
        const n = 2 * qw + 2 * kvw;
        try runBaseGemm(self.rig.s, self.base_gemm, self.dev, self.alpha, x.rows, n, x.k);
        try self.rig.zero(self.base_arena, self.arenaBytes());
        const cb = fp8_ref.page_tokens * fp8_ref.kv_width;
        const src: cuda.qk_rows.Src = .{
            .q = self.dev[8],
            .q_ld = @intCast(n),
            .q_hs = head_dim,
            .k = self.dev[8] + 2 * qw * 2,
            .k_ld = @intCast(n),
            .k_hs = head_dim,
            .v = self.dev[8] + (2 * qw + kvw) * 2,
            .v_ld = @intCast(n),
            .v_hs = head_dim,
        };
        const nw: QkW = .{ .q = self.dev[7], .k = self.dev[7] + head_dim * 4, .bf16 = 0 };
        var sg = std.mem.zeroes(AttnSegsI8);
        sg.kc[0] = self.base_arena;
        sg.vc[0] = self.base_arena + cb;
        sg.meta[0] = self.meta_dev;
        sg.pt[0] = self.pt_dev;
        sg.ps = @intCast(fp8_ref.fp8_layer_page_bytes);
        sg.n = 1;
        var qa: cuda.Args = .{};
        qa.add(src);
        qa.add(nw);
        qa.add(sg);
        qa.add(self.base_q);
        qa.add(@as(i64, @intCast(qw)));
        qa.add(@as(c_int, @intCast(x.n)));
        qa.add(@as(c_int, @intCast(kv_heads)));
        qa.add(qk_eps);
        try cuda.launch.launch(self.base_qk_fp8, .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast((x.n + 2 * kv_heads + 3) / 4) }, .block = .{ .x = 128 } }, self.rig.s, &qa);
        try self.rig.s.synchronize();
        const q_bytes = x.rows * qw * 2;
        const ab = self.arenaBytes();
        self.want.clearRetainingCapacity();
        try self.want.resize(a, 2 * q_bytes + ab);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_q, .len = q_bytes }).download(0, self.want.items[0..q_bytes]);
        const wide = try a.alloc(u8, x.rows * n * 2);
        defer a.free(wide);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev[8], .len = wide.len }).download(0, wide);
        for (0..x.rows) |r| @memcpy(self.want.items[q_bytes + r * qw * 2 ..][0 .. qw * 2], wide[(r * n + qw) * 2 ..][0 .. qw * 2]);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_arena, .len = ab }).download(0, self.want.items[2 * q_bytes ..][0..ab]);
        return self.want.items;
    }

    pub fn check(self: *QkvgFull, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from unfused gemm2 + qk_kv_fp8_wht", .{at});
        }
        const q_bytes = self.shape.rows * self.shape.n * head_dim * 2;
        for (got[2 * q_bytes ..]) |b| if (b == 0x7f) return null;
        return try std.fmt.bufPrint(&self.msg, "no fp8 cache byte is 0x7f: gate-4 NaN plant did not reach output", .{});
    }
};

pub const Set = struct {
    mod_base: ?cuda.Module = null,
    mod_frag: ?cuda.Module = null,
    mod_kv8: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    rope: [2]RopeCs = undefined,
    sliding: [2]QkvgSliding = undefined,
    full: [2]QkvgFull = undefined,
    has_sm12: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_base = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_frag = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4_frag);
        self.mod_kv8 = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_kv8);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const fn_rope = try self.mod_frag.?.function("tf_mg4_rope_cs");
        const fg_sl = try self.mod_frag.?.function("tf_mg4_gemm2_qkvg_sliding");
        const fg_fl = try self.mod_frag.?.function("tf_mg4_gemm2_qkvg_full");
        const bs_g2 = try self.mod_base.?.function("tf_mg4_gemm2");
        const bs_qk = try self.mod_kv8.?.function("tf_mg_qk_kv_fp8_wht");
        try fg_sl.allowDynamicShared(smem2);
        try fg_fl.allowDynamicShared(smem2);
        try bs_g2.allowDynamicShared(smem2);
        for (&self.rope, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = fn_rope, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.sliding, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_fn = fg_sl, .base_gemm = bs_g2, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.full, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_fn = fg_fl, .base_gemm = bs_g2, .base_qk_fp8 = bs_qk, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.has_sm12 = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.has_sm12) {
            for (&self.full) |*x| x.deinit();
            for (&self.sliding) |*x| x.deinit();
            for (&self.rope) |*x| x.deinit();
        }
        if (self.pack) |*p| p.unload();
        if (self.mod_kv8) |*m| m.unload();
        if (self.mod_frag) |*m| m.unload();
        if (self.mod_base) |*m| m.unload();
    }
};
