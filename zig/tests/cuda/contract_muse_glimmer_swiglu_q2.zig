//! Bit-exact contract for fused `tf_mg4_gemm2_swiglu_q2` (direct two-term NVFP4 epilogue) + planted red control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const bm = quant.bm;
const smem2: u32 = 41520;
const threads2: u32 = 288;

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Bit-exact: `tf_mg4_gemm2_swiglu_q2` (frag) vs unfused `tf_mg4_gemm2_swiglu` (lane) + host two-term static quant.
pub const Q2Fuse = struct {
    rig: rig_.Rig,
    frag_q2: cuda.Function,
    base_swiglu: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: [2]f32 = .{ 0.015, 0.02 },
    g_out: f32 = 5.5,
    // xc, xs, inv, fw0, fs0, fw1, fs1, bw0, bs0, bw1, bs1
    dev: [11]u64 = @splat(0),
    out_dev: [2]u64 = @splat(0), // codes_out, scales_out
    base_y: u64 = 0, // unfused bf16 y [rows, n]
    want: std.ArrayList(u8) = .empty,
    msg: [240]u8 = undefined,

    const vt = g.hooks(Q2Fuse);
    const served = [_]c.Shape{
        .{ .rows = 129, .n = 19968, .k = 6656 },
        .{ .rows = 300, .n = 19968, .k = 6656 },
    };

    pub fn kernel(self: *Q2Fuse) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_swiglu_q2 told one row fewer" else "cuda muse_glimmer tf_mg4_gemm2_swiglu_q2 (frag direct two-term NVFP4)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = "tf_mg4_gemm2_swiglu then static two-term NVFP4 quant",
                .nan = .{ .stated = "NaN/+Inf/-Inf inv and 0x7f e4m3 weight scale match unfused SwiGLU + block4f bytes" },
                .tiles = .{ .{ .size = bm }, .{ .size = 64, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *Q2Fuse) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn sizes(self: *const Q2Fuse) [2]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ p * self.shape.n, p * self.shape.n / 8 };
    }

    pub fn count(self: *const Q2Fuse) usize {
        const sz = self.sizes();
        return sz[0] + sz[1];
    }

    pub fn reference(_: *Q2Fuse, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *Q2Fuse, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pk = 2 * shape.k;
        const p = quant.padRows(shape.rows);
        const xc = try a.alloc(u8, p * pk / 2);
        defer a.free(xc);
        const xs = try a.alloc(u8, p * pk / 16);
        defer a.free(xs);
        @memset(xc, 0);
        @memset(xs, 0);
        rng.bytes(xc[0 .. shape.rows * pk / 2]);
        for (xs[0 .. shape.rows * pk / 16]) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
        const inv = try a.alloc(f32, shape.rows);
        defer a.free(inv);
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        if (fill == .nonfinite and shape.rows >= 3) {
            inv[0] = std.math.nan(f32);
            inv[1] = std.math.inf(f32);
            inv[2] = -std.math.inf(f32);
        }
        self.dev[0] = try self.rig.input(xc);
        self.dev[1] = try self.rig.input(xs);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(inv));
        self.alpha = .{ 0.005 + rng.float(f32) * 0.03, 0.005 + rng.float(f32) * 0.03 };
        self.g_out = 2.0 + rng.float(f32) * 16.0;
        const wwords = cuda.modelopt.padded(shape.n) / 64 * (shape.k / 64) * 2048;
        const wtiles = cuda.modelopt.padded(shape.n) * shape.k / 16;
        const wc = try a.alloc(u8, shape.n * shape.k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, shape.n * shape.k / 16);
        defer a.free(ws);
        for (0..2) |s| {
            rng.bytes(wc);
            for (ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
            if (fill == .nonfinite and s == 0 and shape.n >= 6) ws[5 * shape.k / 16 + 1] = 0x7f;
            const swc = try self.rig.scratch(wc.len);
            const sws = try self.rig.scratch(ws.len);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = swc, .len = wc.len }).upload(0, wc);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = sws, .len = ws.len }).upload(0, ws);
            self.dev[3 + 2 * s] = try self.rig.scratch(wwords);
            self.dev[4 + 2 * s] = try self.rig.scratch(wtiles);
            self.dev[7 + 2 * s] = try self.rig.scratch(wwords);
            self.dev[8 + 2 * s] = try self.rig.scratch(wtiles);
            try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[3 + 2 * s], self.dev[4 + 2 * s], shape.n, shape.k, true);
            try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[7 + 2 * s], self.dev[8 + 2 * s], shape.n, shape.k, false);
        }
        try self.rig.s.synchronize();
        const sz = self.sizes();
        for (&self.out_dev, sz) |*ptr, len| ptr.* = try self.rig.output(len);
        self.base_y = try self.rig.scratch(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *Q2Fuse) !void {
        const x = self.shape;
        const rows = if (self.control) x.rows - 1 else x.rows;
        if (rows > 0) {
            const rows_t = (rows + bm - 1) / bm;
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |v| a.add(v);
            a.add(self.alpha[0]);
            for ([_]u64{ self.dev[5], self.dev[6] }) |v| a.add(v);
            a.add(self.alpha[1]);
            a.add(self.g_out);
            for ([_]u64{ self.out_dev[0], self.out_dev[1] }) |v| a.add(v);
            for ([_]usize{ rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(self.frag_q2, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Q2Fuse) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const x = self.shape;
        const sz = self.sizes();
        const rows_t = (x.rows + bm - 1) / bm;
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[7], self.dev[8] }) |v| ga.add(v);
        ga.add(self.alpha[0]);
        for ([_]u64{ self.dev[9], self.dev[10] }) |v| ga.add(v);
        ga.add(self.alpha[1]);
        ga.add(self.base_y);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.base_swiglu, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &ga);
        try self.rig.s.synchronize();
        const y_raw = try a.alloc(u16, x.rows * x.n);
        defer a.free(y_raw);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_y, .len = y_raw.len * 2 }).download(0, std.mem.sliceAsBytes(y_raw));
        self.want.clearRetainingCapacity();
        try self.want.resize(a, sz[0] + sz[1]);
        @memset(self.want.items, 0);
        const codes = self.want.items[0..sz[0]];
        const scales = self.want.items[sz[0]..];
        const nb = x.n / 16;
        for (0..x.rows) |r| {
            for (0..nb) |blk| {
                var f: [16]f32 = undefined;
                for (0..16) |j| f[j] = @floatCast(c.fromBf16(y_raw[r * x.n + blk * 16 + j]));
                const at = (blk >> 2) * 8 + (blk & 3);
                var q0: [8]u8 = undefined;
                var q1: [8]u8 = undefined;
                const sf0 = quant.block4f(&f, self.g_out, true, &q0);
                const sf1 = quant.block4f(&f, self.g_out, false, &q1);
                @memcpy(codes[quant.codeAt(r, at, 2 * x.n)..][0..8], &q0);
                scales[quant.scaleAt(r, at, 2 * x.n)] = sf0;
                @memcpy(codes[quant.codeAt(r, at + 4, 2 * x.n)..][0..8], &q1);
                scales[quant.scaleAt(r, at + 4, 2 * x.n)] = sf1;
            }
        }
        return self.want.items;
    }

    pub fn check(self: *Q2Fuse, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from unfused gemm2_swiglu + block4f", .{at});
        }
        const sz = self.sizes();
        for (got[sz[0]..]) |sf| if (sf == 0x7f) return null;
        return try std.fmt.bufPrint(&self.msg, "no scale byte is 0x7f: gate-4 NaN plant did not reach output", .{});
    }
};

pub const Set = struct {
    mod_base: ?cuda.Module = null,
    mod_frag: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    q2: [2]Q2Fuse = undefined,
    has_sm12: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_base = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_frag = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4_frag);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const fg_q2 = try self.mod_frag.?.function("tf_mg4_gemm2_swiglu_q2");
        try fg_q2.allowDynamicShared(smem2);
        const bs_s = try self.mod_base.?.function("tf_mg4_gemm2_swiglu");
        try bs_s.allowDynamicShared(smem2);
        for (&self.q2, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_q2 = fg_q2, .base_swiglu = bs_s, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.has_sm12 = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.has_sm12) for (&self.q2) |*x| x.deinit();
        if (self.pack) |*p| p.unload();
        if (self.mod_frag) |*m| m.unload();
        if (self.mod_base) |*m| m.unload();
    }
};
