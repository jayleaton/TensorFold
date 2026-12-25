//! Bit-exact contract for fused `tf_mg4_gemm2_rms_add_rms_quant2` (Last-K inline norm + self-reset) + planted control.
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

/// Bit-exact: `tf_mg4_gemm2_rms_add_rms_quant2` (frag, 2x self-reset, in-place r==h) vs unfused gemm2 + norm.
pub const FusedNorm = struct {
    rig: rig_.Rig,
    frag_fused: cuda.Function,
    base_gemm2: cuda.Function,
    base_norm: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.015,
    eps_b: f32 = 1e-8,
    eps_next: f32 = 1e-6,
    // xc, xs, inv, fw, fs, bw, bs, wb, w_next, r_init
    dev: [10]u64 = @splat(0),
    // out_dev: h, codes_out, scales_out, inv_out
    out_dev: [4]u64 = @splat(0),
    // scratch: o_fused, row_state, o_base, h_base, codes_base, scales_base, inv_base
    scr: [7]u64 = @splat(0),
    want: std.ArrayList(u8) = .empty,
    msg: [240]u8 = undefined,

    const vt = g.hooks(FusedNorm);
    const served = [_]c.Shape{
        .{ .rows = 129, .n = 6656, .k = 4096 },
        .{ .rows = 300, .n = 6656, .k = 4096 },
        .{ .rows = 600, .n = 6656, .k = 640 },
    };

    pub fn kernel(self: *FusedNorm) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm2_rms_add_rms_quant2 told one row fewer" else "cuda muse_glimmer tf_mg4_gemm2_rms_add_rms_quant2 (frag Last-K inline norm)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .replaces = "tf_mg4_gemm2 then tf_mg4_rms_add_rms_quant2",
                .nan = .{ .stated = "NaN/+Inf/-Inf inv and 0x7f e4m3 weight scale match unfused gemm2 + rms_add_rms_quant2 bytes" },
                .tiles = .{ .{ .size = bm }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 64, .step = 64, .min = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *FusedNorm) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn sizes(self: *const FusedNorm) [4]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ self.shape.rows * self.shape.n * 2, p * self.shape.n, p * self.shape.n / 8, self.shape.rows * 4 };
    }

    pub fn count(self: *const FusedNorm) usize {
        const sz = self.sizes();
        return sz[0] + sz[1] + sz[2] + sz[3];
    }

    pub fn reference(_: *FusedNorm, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *FusedNorm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16384 or shape.n == 0 or shape.n % 64 != 0 or shape.n > 8192 or shape.k == 0 or shape.k % 64 != 0) return false;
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
        self.alpha = 0.005 + rng.float(f32) * 0.03;

        const wwords = cuda.modelopt.padded(shape.n) / 64 * (shape.k / 64) * 2048;
        const wtiles = cuda.modelopt.padded(shape.n) * shape.k / 16;
        const wc = try a.alloc(u8, shape.n * shape.k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, shape.n * shape.k / 16);
        defer a.free(ws);
        rng.bytes(wc);
        for (ws) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
        if (fill == .nonfinite and shape.n >= 6) ws[5 * shape.k / 16 + 1] = 0x7f;
        const swc = try self.rig.scratch(wc.len);
        const sws = try self.rig.scratch(ws.len);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = swc, .len = wc.len }).upload(0, wc);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = sws, .len = ws.len }).upload(0, ws);
        self.dev[3] = try self.rig.scratch(wwords);
        self.dev[4] = try self.rig.scratch(wtiles);
        self.dev[5] = try self.rig.scratch(wwords);
        self.dev[6] = try self.rig.scratch(wtiles);
        try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[3], self.dev[4], shape.n, shape.k, true);
        try self.pack.fp4LaneIn(self.rig.s, swc, sws, self.dev[5], self.dev[6], shape.n, shape.k, false);

        const wb = try a.alloc(f32, shape.n);
        defer a.free(wb);
        const wn = try a.alloc(f32, shape.n);
        defer a.free(wn);
        for (wb) |*v| v.* = 0.5 + rng.float(f32);
        for (wn) |*v| v.* = 0.5 + rng.float(f32);
        self.dev[7] = try self.rig.input(std.mem.sliceAsBytes(wb));
        self.dev[8] = try self.rig.input(std.mem.sliceAsBytes(wn));

        const r_in = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(r_in);
        for (r_in) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 4.0);
        self.dev[9] = try self.rig.input(std.mem.sliceAsBytes(r_in));

        const sz = self.sizes();
        for (&self.out_dev, sz) |*ptr, len| ptr.* = try self.rig.output(len);
        self.scr[0] = try self.rig.scratch(sz[0]); // o_fused
        self.scr[1] = try self.rig.scratch(256 * 4); // row_state
        self.scr[2] = try self.rig.scratch(sz[0]); // o_base
        self.scr[3] = try self.rig.scratch(sz[0]); // h_base
        self.scr[4] = try self.rig.scratch(sz[1]); // codes_base
        self.scr[5] = try self.rig.scratch(sz[2]); // scales_base
        self.scr[6] = try self.rig.scratch(sz[3]); // inv_base
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD32Async(self.scr[1], 0, 256, self.rig.s.handle), "cuMemsetD32Async");
        try self.rig.s.synchronize();
        return true;
    }

    pub fn run(self: *FusedNorm) !void {
        const x = self.shape;
        const rows = if (self.control) x.rows - 1 else x.rows;
        const sz = self.sizes();
        const d = self.rig.gpu.d;
        // Run twice back-to-back without clearing row_state to prove self-reset + in-place r == h safety.
        for (0..2) |_| {
            try d.check(d.api.cuMemcpyDtoDAsync_v2(self.out_dev[0], self.dev[9], sz[0], self.rig.s.handle), "cuMemcpyDtoDAsync");
            try d.check(d.api.cuMemsetD8Async(self.out_dev[1], 0, sz[1], self.rig.s.handle), "cuMemsetD8Async");
            try d.check(d.api.cuMemsetD8Async(self.out_dev[2], 0, sz[2], self.rig.s.handle), "cuMemsetD8Async");
            try d.check(d.api.cuMemsetD8Async(self.out_dev[3], 0, sz[3], self.rig.s.handle), "cuMemsetD8Async");
            if (rows > 0) {
                const rows_t = (rows + bm - 1) / bm;
                const grp: usize = @min(rows_t, 4);
                var a: cuda.Args = .{};
                for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4] }) |v| a.add(v);
                a.add(self.alpha);
                a.add(self.scr[0]);
                for ([_]usize{ rows, x.n, x.k, grp }) |v| a.add(@as(c_int, @intCast(v)));
                a.add(self.dev[7]);
                a.add(self.eps_b);
                for ([_]u64{ self.out_dev[0], self.dev[8], self.out_dev[0] }) |v| a.add(v);
                a.add(self.eps_next);
                for ([_]u64{ self.out_dev[1], self.out_dev[2], self.out_dev[3], self.scr[1] }) |v| a.add(v);
                for ([_]usize{ 2, 4, 8 }) |v| a.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(self.frag_fused, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 127) / 128)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &a);
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *FusedNorm) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const d = self.rig.gpu.d;
        const x = self.shape;
        const sz = self.sizes();
        const rows_t = (x.rows + bm - 1) / bm;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(self.scr[3], self.dev[9], sz[0], self.rig.s.handle), "cuMemcpyDtoDAsync");
        try d.check(d.api.cuMemsetD8Async(self.scr[4], 0, sz[1], self.rig.s.handle), "cuMemsetD8Async");
        try d.check(d.api.cuMemsetD8Async(self.scr[5], 0, sz[2], self.rig.s.handle), "cuMemsetD8Async");
        try d.check(d.api.cuMemsetD8Async(self.scr[6], 0, sz[3], self.rig.s.handle), "cuMemsetD8Async");
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[5], self.dev[6] }) |v| ga.add(v);
        ga.add(self.alpha);
        for ([_]u64{ 0, 0 }) |v| ga.add(v);
        ga.add(@as(f32, 0.0));
        ga.add(self.scr[2]);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 4) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.base_gemm2, .{ .grid = .{ .x = @intCast(rows_t * ((x.n + 127) / 128)) }, .block = .{ .x = threads2 }, .shared = smem2 }, self.rig.s, &ga);
        var na: cuda.Args = .{};
        na.add(self.scr[2]);
        na.add(self.dev[7]);
        na.add(self.eps_b);
        for ([_]u64{ self.scr[3], self.dev[8], self.scr[3], 0 }) |v| na.add(v);
        na.add(@as(c_int, @intCast(x.n)));
        na.add(self.eps_next);
        for ([_]u64{ self.scr[4], self.scr[5], self.scr[6] }) |v| na.add(v);
        try cuda.launch.launch(self.base_norm, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .shared = @intCast(x.n * 2) }, self.rig.s, &na);
        try self.rig.s.synchronize();

        self.want.clearRetainingCapacity();
        try self.want.resize(a, sz[0] + sz[1] + sz[2] + sz[3]);
        var off: usize = 0;
        for ([_]u64{ self.scr[3], self.scr[4], self.scr[5], self.scr[6] }, sz) |ptr, len| {
            try (cuda.DeviceBuffer{ .d = d, .ptr = ptr, .len = len }).download(0, self.want.items[off..][0..len]);
            off += len;
        }
        return self.want.items;
    }

    pub fn check(self: *FusedNorm, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} differs from unfused gemm2 + rms_add_rms_quant2", .{at});
        }
        const sz = self.sizes();
        const scales = got[sz[0] + sz[1] ..][0..sz[2]];
        for (scales) |sf| if (sf == 0x7f) return null;
        return try std.fmt.bufPrint(&self.msg, "no scale byte is 0x7f: gate-4 NaN plant did not reach output", .{});
    }
};

pub const Set = struct {
    mod_base: ?cuda.Module = null,
    mod_frag: ?cuda.Module = null,
    pack: ?cuda.modelopt.Packer = null,
    cases: [2]FusedNorm = undefined,
    has_sm12: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_base = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_frag = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4_frag);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const fg_fused = try self.mod_frag.?.function("tf_mg4_gemm2_rms_add_rms_quant2");
        try fg_fused.allowDynamicShared(smem2);
        const bs_g2 = try self.mod_base.?.function("tf_mg4_gemm2");
        try bs_g2.allowDynamicShared(smem2);
        const bs_nm = try self.mod_base.?.function("tf_mg4_rms_add_rms_quant2");
        for (&self.cases, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .frag_fused = fg_fused, .base_gemm2 = bs_g2, .base_norm = bs_nm, .pack = &self.pack.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.has_sm12 = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.has_sm12) for (&self.cases) |*x| x.deinit();
        if (self.pack) |*p| p.unload();
        if (self.mod_frag) |*m| m.unload();
        if (self.mod_base) |*m| m.unload();
    }
};
