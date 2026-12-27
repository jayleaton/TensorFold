//! Muse Glimmer 1.5 fused gate|up SwiGLU + two-term NVFP4 quant (static g_out) under the CUDA kernel contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;

pub const Kind = enum { d16, d64, d64_pers, d64_cl, d96, pair2 };

fn bmOf(k: Kind) usize {
    return switch (k) {
        .d16 => 16,
        .d64, .d64_pers, .d64_cl => 64,
        .d96 => 96,
        .pair2 => 128,
    };
}
fn thrOf(k: Kind) u32 {
    return switch (k) {
        .d16 => 128,
        .d64 => 256,
        .d64_pers, .d64_cl, .d96, .pair2 => 288,
    };
}
fn smemOf(k: Kind) u32 {
    return switch (k) {
        .d16 => 46144,
        .d64 => 46160,
        .d64_pers => 97888,
        .d64_cl => 96864,
        .d96 => 100176,
        .pair2 => 41520,
    };
}
fn symOf(k: Kind) [:0]const u8 {
    return switch (k) {
        .d16 => "tf_mg4_gemm2_swiglu_d16_q2",
        .d64 => "tf_mg4_gemm2_swiglu_d64_q2",
        .d64_pers => "tf_mg4_gemm2_swiglu_d64_q2_pers",
        .d64_cl => "tf_mg4_gemm2_swiglu_d64_q2_cl",
        .d96 => "tf_mg4_gemm2_swiglu_d96_q2",
        .pair2 => "tf_mg4_gemm2_swiglu_q2",
    };
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "bit-equal codes and scales to tf_mg4_gemm2_swiglu + tf_mg4_quant_row2_amax(g = g_out); NaN propagates to 0x7f";
const d16_served = [_]c.Shape{ .{ .rows = 1, .n = 256, .k = 256 }, .{ .rows = 16, .n = 512, .k = 256 } };
const d64_served = [_]c.Shape{ .{ .rows = 17, .n = 256, .k = 256 }, .{ .rows = 64, .n = 512, .k = 256 }, .{ .rows = 128, .n = 512, .k = 256 } };
const d64_pers_served = [_]c.Shape{ .{ .rows = 17, .n = 256, .k = 256 }, .{ .rows = 32, .n = 3584, .k = 256 }, .{ .rows = 64, .n = 512, .k = 768 } };
const d64_cl_served = [_]c.Shape{ .{ .rows = 65, .n = 256, .k = 256 }, .{ .rows = 96, .n = 1792, .k = 256 }, .{ .rows = 128, .n = 512, .k = 768 } };
const d96_served = [_]c.Shape{ .{ .rows = 129, .n = 256, .k = 256 }, .{ .rows = 160, .n = 1664, .k = 256 }, .{ .rows = 192, .n = 512, .k = 768 } };
const p2_served = [_]c.Shape{ .{ .rows = 129, .n = 256, .k = 256 }, .{ .rows = 192, .n = 512, .k = 256 }, .{ .rows = 256, .n = 512, .k = 256 } };

pub const SwigluQ2Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_swi_f: cuda.Function,
    ref_q2_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    silu_lut: u64,
    kind: Kind,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: [2]f32 = .{ 0.02, 0.02 },
    g_out: f32 = 32.0,
    amax_ref: f32 = 84.0,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: [2]u64 = .{ 0, 0 },
    dev_ws: [2]u64 = .{ 0, 0 },
    dev_amax: u64 = 0,
    dev_y: u64 = 0,
    dev_codes: u64 = 0,
    dev_sf: u64 = 0,
    dev_ref_codes: u64 = 0,
    dev_ref_sf: u64 = 0,
    dev_ref_inv: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(SwigluQ2Case);

    pub fn kernel(self: *SwigluQ2Case) g.Kernel {
        const names = [6][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d16_q2 (fused SwiGLU + q2 16x64)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d16_q2 wrong g_out" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d64_q2 (fused SwiGLU + q2 64x64)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d64_q2 wrong g_out" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d64_q2_pers (fused SwiGLU + q2 64x64 pers)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d64_q2_pers wrong g_out" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d64_q2_cl (fused SwiGLU + q2 64x64 cl2)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d64_q2_cl wrong g_out" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_d96_q2 (fused SwiGLU + q2 96x64)", "control: muse_glimmer tf_mg4_gemm2_swiglu_d96_q2 wrong g_out" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_swiglu_q2 (fused SwiGLU + q2 Pair2)", "control: muse_glimmer tf_mg4_gemm2_swiglu_q2 wrong g_out" },
        };
        return .{
            .spec = .{
                .name = names[@backingInt(self.kind)][@intFromBool(self.control)],
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = rule },
                .tiles = .{ .{ .size = bmOf(self.kind) }, .{ .size = 64, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = switch (self.kind) {
                    .d16 => &d16_served,
                    .d64 => &d64_served,
                    .d64_pers => &d64_pers_served,
                    .d64_cl => &d64_cl_served,
                    .d96 => &d96_served,
                    .pair2 => &p2_served,
                },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *SwigluQ2Case) void {
        self.rig.deinit();
    }

    fn outSizes(self: *const SwigluQ2Case) [2]usize {
        const p = quant.padRows(self.shape.rows);
        const pk = 2 * self.shape.n;
        return .{ p * pk / 2, p * pk / 16 };
    }

    pub fn prepare(self: *SwigluQ2Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        const inv = try a.alloc(f32, rows);
        defer a.free(inv);
        rng.bytes(xc);
        for (xs) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) .{ 1.5, 1.5 } else .{ 0.015 + rng.float(f32) * 0.02, 0.015 + rng.float(f32) * 0.02 };
        // Exact fp32 pair: 2688 / 84 == 32 (and 2688 / 42 == 64 for stress).
        self.amax_ref = if (fill == .stress) 42.0 else 84.0;
        self.g_out = 2688.0 / self.amax_ref;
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
        self.dev_inv = if (fill == .nonfinite or rows % 2 == 1) try self.rig.input(std.mem.sliceAsBytes(inv)) else 0;
        for (0..2) |s| {
            const wc = try a.alloc(u8, n * k / 2);
            defer a.free(wc);
            const ws = try a.alloc(u8, n * k / 16);
            defer a.free(ws);
            rng.bytes(wc);
            for (ws) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
            if (fill == .nonfinite and s == 0) ws[k / 16 + 1] = 0x7f;
            self.dev_w[s] = try self.rig.input(zeros[0..words]);
            self.dev_ws[s] = try self.rig.input(zeros[0..tiles]);
            const src = [2]u64{ try self.rig.scratch(wc.len), try self.rig.scratch(ws.len) };
            for (src, [2][]const u8{ wc, ws }) |ptr, h| {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
            }
            try self.pack.fp4Lane(self.rig.s, src[0], src[1], self.dev_w[s], self.dev_ws[s], n, k);
        }
        const amax_bits = try a.alloc(u32, rows);
        defer a.free(amax_bits);
        @memset(amax_bits, @bitCast(self.amax_ref));
        self.dev_amax = try self.rig.input(std.mem.sliceAsBytes(amax_bits));
        try self.rig.s.synchronize();
        const sz = self.outSizes();
        self.dev_codes = try self.rig.output(sz[0]);
        self.dev_sf = try self.rig.output(sz[1]);
        self.dev_y = try self.rig.scratch(rows * n * 2);
        self.dev_ref_codes = try self.rig.scratch(sz[0]);
        self.dev_ref_sf = try self.rig.scratch(sz[1]);
        self.dev_ref_inv = try self.rig.scratch(rows * 4);
        return true;
    }

    pub fn run(self: *SwigluQ2Case) !void {
        const x = self.shape;
        const bm_t = bmOf(self.kind);
        const rows_t = (x.rows + bm_t - 1) / bm_t;
        const n_tiles = (x.n + 63) / 64;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| a.add(p);
        a.add(self.alpha[0]);
        a.add(self.dev_w[1]);
        a.add(self.dev_ws[1]);
        a.add(self.alpha[1]);
        a.add(if (self.control) self.g_out * 0.5 else self.g_out);
        a.add(self.dev_codes);
        a.add(self.dev_sf);
        if (self.kind == .d96 or self.kind == .d64_cl) {
            const rt_pairs = (rows_t + 1) / 2;
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.silu_lut);
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(2 * rt_pairs * n_chunks) },
                .block = .{ .x = thrOf(self.kind) },
                .shared = smemOf(self.kind),
                .cluster = .{ .x = 2 },
            }, self.rig.s, &a);
        } else if (self.kind == .d64_pers) {
            const n_chunks: usize = @min(n_tiles, 48);
            for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.silu_lut);
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(rows_t * n_chunks) },
                .block = .{ .x = thrOf(self.kind) },
                .shared = smemOf(self.kind),
            }, self.rig.s, &a);
        } else {
            for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(rows_t * n_tiles) },
                .block = .{ .x = thrOf(self.kind) },
                .shared = smemOf(self.kind),
            }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *SwigluQ2Case) usize {
        const sz = self.outSizes();
        return sz[0] + sz[1];
    }

    pub fn reference(_: *SwigluQ2Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *SwigluQ2Case, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| ga.add(p);
        ga.add(self.alpha[0]);
        ga.add(self.dev_w[1]);
        ga.add(self.dev_ws[1]);
        ga.add(self.alpha[1]);
        ga.add(self.dev_y);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_swi_f, .{
            .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) },
            .block = .{ .x = 288 },
            .shared = 41520,
        }, self.rig.s, &ga);
        var qa: cuda.Args = .{};
        qa.add(self.dev_y);
        qa.add(@as(c_int, @intCast(x.n)));
        qa.add(@as(c_int, @intCast(x.n)));
        for ([_]u64{ self.dev_amax, self.dev_ref_codes, self.dev_ref_sf, self.dev_ref_inv }) |p| qa.add(p);
        try cuda.launch.launch(self.ref_q2_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, self.rig.s, &qa);
        try self.rig.s.synchronize();

        const sz = self.outSizes();
        const gpa = self.rig.gpu.gpa;
        const got_all = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got_all);
        const got_c = got_all[0..sz[0]];
        const got_s = got_all[sz[0]..][0..sz[1]];
        const ref_c = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_codes, sz[0]));
        defer gpa.free(ref_c);
        const ref_s = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_sf, sz[1]));
        defer gpa.free(ref_s);

        const pk = 2 * x.n;
        var nans: usize = 0;
        for (0..x.rows) |r| {
            for (0..x.n / 16) |b| {
                const blks = [2]usize{ (b / 4) * 8 + (b % 4), (b / 4) * 8 + (b % 4) + 4 };
                for (blks, 0..) |blk, term| {
                    const co = quant.codeAt(r, blk, pk);
                    const so = quant.scaleAt(r, blk, pk);
                    if (got_s[so] == 0x7f) nans += 1;
                    if (got_s[so] != ref_s[so] or !std.mem.eql(u8, got_c[co..][0..8], ref_c[co..][0..8])) {
                        return try std.fmt.bufPrint(&self.msg, "row {d} blk {d} term {d}: sf {x:0>2} vs {x:0>2}, codes {x} vs {x}", .{
                            r, b, term, got_s[so], ref_s[so], got_c[co..][0..8], ref_c[co..][0..8],
                        });
                    }
                }
            }
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no block came out NaN from planted NaN", .{});
        return null;
    }
};

pub const ScKind = enum { pair2, d64_pers, d64_cl, d96 };
const sc_rule = "bit-equal bf16 logits to tf_mg4_gemm2 + tf_softcap_rows(cap); NaN propagates to bf16 qNaN";
const sc_p2_served = [_]c.Shape{ .{ .rows = 128, .n = 256, .k = 128 }, .{ .rows = 129, .n = 512, .k = 256 }, .{ .rows = 256, .n = 512, .k = 256 } };
const sc_d64_served = [_]c.Shape{ .{ .rows = 17, .n = 256, .k = 256 }, .{ .rows = 32, .n = 3584, .k = 256 }, .{ .rows = 64, .n = 512, .k = 256 } };
const sc_d64_cl_served = [_]c.Shape{ .{ .rows = 65, .n = 256, .k = 256 }, .{ .rows = 96, .n = 3584, .k = 256 }, .{ .rows = 128, .n = 512, .k = 256 } };
const sc_d96_served = [_]c.Shape{ .{ .rows = 129, .n = 256, .k = 256 }, .{ .rows = 165, .n = 512, .k = 256 }, .{ .rows = 192, .n = 512, .k = 256 } };

pub const GemmScCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_gemm_f: cuda.Function,
    act: *const cuda.act_rows.ActRows,
    pack: *const cuda.modelopt.Packer,
    kind: ScKind,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.4,
    cap: f32 = 30.0,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_out: u64 = 0,
    dev_raw: u64 = 0,
    dev_ref: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(GemmScCase);

    pub fn kernel(self: *GemmScCase) g.Kernel {
        const names = [4][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_gemm2_sc (fused lm_head + softcap Pair2)", "control: muse_glimmer tf_mg4_gemm2_sc wrong cap" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d64_pers_sc (fused lm_head + softcap 64x128 pers)", "control: muse_glimmer tf_mg4_gemm2_d64_pers_sc wrong cap" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d64_pers_cl_sc (fused lm_head + softcap 64x128 cl2)", "control: muse_glimmer tf_mg4_gemm2_d64_pers_cl_sc wrong cap" },
            .{ "cuda muse_glimmer tf_mg4_gemm2_d96_sc (fused lm_head + softcap 96x128)", "control: muse_glimmer tf_mg4_gemm2_d96_sc wrong cap" },
        };
        const bm_t: usize = switch (self.kind) {
            .pair2 => 128,
            .d64_pers, .d64_cl => 64,
            .d96 => 96,
        };
        const kstep: usize = if (self.kind == .pair2) 64 else 128;
        return .{
            .spec = .{
                .name = names[@backingInt(self.kind)][@intFromBool(self.control)],
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = sc_rule },
                .tiles = .{ .{ .size = bm_t }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = kstep, .step = kstep, .min = kstep } },
                .served = switch (self.kind) {
                    .pair2 => &sc_p2_served,
                    .d64_pers => &sc_d64_served,
                    .d64_cl => &sc_d64_cl_served,
                    .d96 => &sc_d96_served,
                },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *GemmScCase) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *GemmScCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const kstep: usize = if (self.kind == .pair2) 64 else 128;
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.k < kstep or shape.k % kstep != 0) return false;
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
        const inv = try a.alloc(f32, rows);
        defer a.free(inv);
        rng.bytes(xc);
        for (xs) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) 2.5 else 0.35 + rng.float(f32) * 0.25;
        self.cap = 30.0;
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
        self.dev_inv = if (fill == .nonfinite or rows % 2 == 1) try self.rig.input(std.mem.sliceAsBytes(inv)) else 0;
        const wc = try a.alloc(u8, n * k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, n * k / 16);
        defer a.free(ws);
        rng.bytes(wc);
        for (ws) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        if (fill == .nonfinite) ws[k / 16 + 1] = 0x7f;
        self.dev_w = try self.rig.input(zeros[0..words]);
        self.dev_ws = try self.rig.input(zeros[0..tiles]);
        const src = [2]u64{ try self.rig.scratch(wc.len), try self.rig.scratch(ws.len) };
        for (src, [2][]const u8{ wc, ws }) |ptr, h| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
        }
        try self.pack.fp4Lane(self.rig.s, src[0], src[1], self.dev_w, self.dev_ws, n, k);
        try self.rig.s.synchronize();
        self.dev_out = try self.rig.output(rows * n * 2);
        self.dev_raw = try self.rig.scratch(rows * n * 2);
        self.dev_ref = try self.rig.scratch(rows * n * 2);
        return true;
    }

    pub fn run(self: *GemmScCase) !void {
        const x = self.shape;
        const bm_t: usize = switch (self.kind) {
            .pair2 => 128,
            .d64_pers, .d64_cl => 64,
            .d96 => 96,
        };
        const rows_t = (x.rows + bm_t - 1) / bm_t;
        const n_tiles = (x.n + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) self.cap * 0.5 else self.cap);
        a.add(self.dev_out);
        switch (self.kind) {
            .d64_pers => {
                const n_chunks: usize = @min(n_tiles, 48);
                for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows_t * n_chunks) }, .block = .{ .x = 288 }, .shared = 92256 }, self.rig.s, &a);
            },
            .d64_cl => {
                const rt_pairs = (rows_t + 1) / 2;
                const n_chunks: usize = @min(n_tiles, 24);
                for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(2 * rt_pairs * n_chunks) }, .block = .{ .x = 288 }, .shared = 92256, .cluster = .{ .x = 2 } }, self.rig.s, &a);
            },
            .pair2, .d96 => {
                for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows_t * n_tiles) }, .block = .{ .x = 288 }, .shared = if (self.kind == .d96) 92224 else 41520 }, self.rig.s, &a);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *GemmScCase) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn reference(_: *GemmScCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *GemmScCase, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| ga.add(p);
        ga.add(self.alpha);
        ga.add(@as(u64, 0));
        ga.add(@as(u64, 0));
        ga.add(@as(f32, 0));
        ga.add(self.dev_raw);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_gemm_f, .{
            .grid = .{ .x = @intCast(rows_t * ((x.n + 127) / 128)) },
            .block = .{ .x = 288 },
            .shared = 41520,
        }, self.rig.s, &ga);
        try self.act.softcap(self.rig.s, self.dev_raw, self.dev_ref, x.rows, x.n, self.cap);
        try self.rig.s.synchronize();

        const gpa = self.rig.gpu.gpa;
        const bytes = x.rows * x.n * 2;
        const got_b = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got_b);
        const ref_b = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref, bytes));
        defer gpa.free(ref_b);
        const got = std.mem.bytesAsSlice(u16, got_b[0..bytes]);
        const ref = std.mem.bytesAsSlice(u16, ref_b);
        var nans: usize = 0;
        for (got, ref, 0..) |gv, rv, idx| {
            if ((gv & 0x7fff) > 0x7f80) nans += 1;
            if (gv != rv) {
                return try std.fmt.bufPrint(&self.msg, "row {d} col {d}: got 0x{x:0>4} vs ref 0x{x:0>4}", .{
                    idx / x.n, idx % x.n, gv, rv,
                });
            }
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no bf16 NaN from planted NaN", .{});
        return null;
    }
};

pub const Set = struct {
    mod: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    act: ?cuda.act_rows.ActRows = null,
    silu_lut: ?cuda.DeviceBuffer = null,
    cases: [12]SwigluQ2Case = undefined,
    sc_cases: [8]GemmScCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        self.act = try cuda.act_rows.ActRows.load(gpu.d);
        const m = &self.mod.?;
        self.silu_lut = try cuda.DeviceBuffer.alloc(gpu.d, 65536 * 4);
        const init_silu = try m.function("tf_mg4_init_silu_lut");
        var ia: cuda.Args = .{};
        ia.add(self.silu_lut.?.ptr);
        try cuda.launch.launch(init_silu, .{ .grid = .{ .x = 256 }, .block = .{ .x = 256 } }, s, &ia);
        try s.synchronize();
        const ref_swi_f = try m.function("tf_mg4_gemm2_swiglu");
        const ref_q2_f = try m.function("tf_mg4_quant_row2_amax");
        const ref_gemm_f = try m.function("tf_mg4_gemm2");
        try ref_swi_f.allowDynamicShared(41520);
        try ref_gemm_f.allowDynamicShared(41520);
        for (&self.cases, 0..) |*x, i| {
            const kind: Kind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(symOf(kind));
            try f.allowDynamicShared(smemOf(kind));
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .ref_swi_f = ref_swi_f, .ref_q2_f = ref_q2_f, .pack = &self.pack.?, .silu_lut = self.silu_lut.?.ptr, .kind = kind, .control = i % 2 == 1 };
        }
        const sc_syms = [4][:0]const u8{ "tf_mg4_gemm2_sc", "tf_mg4_gemm2_d64_pers_sc", "tf_mg4_gemm2_d64_pers_cl_sc", "tf_mg4_gemm2_d96_sc" };
        const sc_smem = [4]u32{ 41520, 92256, 92256, 92224 };
        for (&self.sc_cases, 0..) |*x, i| {
            const kind: ScKind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(sc_syms[@backingInt(kind)]);
            try f.allowDynamicShared(sc_smem[@backingInt(kind)]);
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .ref_gemm_f = ref_gemm_f, .act = &self.act.?, .pack = &self.pack.?, .kind = kind, .control = i % 2 == 1 };
        }
        self.used = true;
        for (&self.cases) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.sc_cases) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.cases) |*x| x.deinit();
            for (&self.sc_cases) |*x| x.deinit();
        }
        if (self.silu_lut) |*b| b.free();
        if (self.act) |*a| a.unload();
        if (self.pack) |*p| p.unload();
        if (self.mod) |*m| m.unload();
    }
};
