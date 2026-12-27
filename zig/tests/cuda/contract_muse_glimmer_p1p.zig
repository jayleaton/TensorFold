//! Muse Glimmer 1.5 drafter persistent SwiGLU+amax and cluster-locked top-16 KS=2 kernels under the CUDA contract.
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

fn packAct1(a: std.mem.Allocator, xc: []const u8, xs: []const u8, rows: usize, k: usize) !struct { c: []u8, s: []u8 } {
    const p = quant.padRows(rows);
    const codes = try a.alloc(u8, p * k / 2);
    errdefer a.free(codes);
    const scales = try a.alloc(u8, p * k / 16);
    errdefer a.free(scales);
    @memset(codes, 0);
    @memset(scales, 0);
    for (0..rows) |r| for (0..k / 16) |b| {
        @memcpy(codes[quant.codeAt(r, b, k)..][0..8], xc[(r * k / 16 + b) * 8 ..][0..8]);
        scales[quant.scaleAt(r, b, k)] = xs[r * k / 16 + b];
    };
    return .{ .c = codes, .s = scales };
}

fn packWeight(rig: *rig_.Rig, pack: *const cuda.modelopt.Packer, wc: []const u8, ws: []const u8, n: usize, k: usize) ![2]u64 {
    const a = rig.gpu.gpa;
    const words = cuda.modelopt.padded(n) / 64 * (k / 64) * 2048;
    const tiles = cuda.modelopt.padded(n) * k / 16;
    const zeros = try a.alloc(u8, @max(words, tiles));
    defer a.free(zeros);
    @memset(zeros, 0);
    const dev_w = try rig.input(zeros[0..words]);
    const dev_ws = try rig.input(zeros[0..tiles]);
    const src = [2]u64{ try rig.scratch(wc.len), try rig.scratch(ws.len) };
    for (src, [2][]const u8{ wc, ws }) |ptr, h| {
        try (cuda.DeviceBuffer{ .d = rig.gpu.d, .ptr = ptr, .len = h.len }).upload(0, h);
    }
    try pack.fp4Lane(rig.s, src[0], src[1], dev_w, dev_ws, n, k);
    return .{ dev_w, dev_ws };
}

pub const Kind = enum { d64, d64_cl, d128_cl };

fn bmOf(k: Kind) usize {
    return switch (k) {
        .d64, .d64_cl => 64,
        .d128_cl => 128,
    };
}
fn smemOf(k: Kind) u32 {
    return switch (k) {
        .d64, .d64_cl => 97920,
        .d128_cl => 94304,
    };
}
fn symOf(k: Kind) [:0]const u8 {
    return switch (k) {
        .d64 => "tf_mg4_gemm_swiglu_p1_d64_amax",
        .d64_cl => "tf_mg4_gemm_swiglu_p1_d64_amax_cl",
        .d128_cl => "tf_mg4_gemm_swiglu_p1_d128_amax_cl",
    };
}

const swi_rule = "bit-equal bf16 output and u32 row_amax to tf_mg4_gemm_swiglu_p1; NaN -> 0x7fc00000";
const d64_served = [_]c.Shape{ .{ .rows = 32, .n = 256, .k = 256 }, .{ .rows = 64, .n = 3584, .k = 256 } };
const d64_cl_served = [_]c.Shape{ .{ .rows = 80, .n = 256, .k = 256 }, .{ .rows = 128, .n = 1792, .k = 256 } };
const d128_cl_served = [_]c.Shape{ .{ .rows = 144, .n = 256, .k = 256 }, .{ .rows = 256, .n = 1792, .k = 256 } };

pub const SwigluP1AmaxCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_swi_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    kind: Kind,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: [2]f32 = .{ 0.02, 0.025 },
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: [2]u64 = .{ 0, 0 },
    dev_ws: [2]u64 = .{ 0, 0 },
    dev_out: u64 = 0,
    dev_amax: u64 = 0,
    dev_ref_y: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(SwigluP1AmaxCase);

    pub fn kernel(self: *SwigluP1AmaxCase) g.Kernel {
        const names = [3][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_gemm_swiglu_p1_d64_amax (persistent SwiGLU + amax 64x64)", "control: muse_glimmer tf_mg4_gemm_swiglu_p1_d64_amax wrong alpha" },
            .{ "cuda muse_glimmer tf_mg4_gemm_swiglu_p1_d64_amax_cl (persistent SwiGLU + amax 64x64 cl2)", "control: muse_glimmer tf_mg4_gemm_swiglu_p1_d64_amax_cl wrong alpha" },
            .{ "cuda muse_glimmer tf_mg4_gemm_swiglu_p1_d128_amax_cl (persistent SwiGLU + amax 128x64 cl2)", "control: muse_glimmer tf_mg4_gemm_swiglu_p1_d128_amax_cl wrong alpha" },
        };
        return .{
            .spec = .{
                .name = names[@backingInt(self.kind)][@intFromBool(self.control)],
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = swi_rule },
                .tiles = .{ .{ .size = bmOf(self.kind) }, .{ .size = 64, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = switch (self.kind) {
                    .d64 => &d64_served,
                    .d64_cl => &d64_cl_served,
                    .d128_cl => &d128_cl_served,
                },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *SwigluP1AmaxCase) void {
        self.rig.deinit();
    }

    pub fn count(self: *const SwigluP1AmaxCase) usize {
        return self.shape.rows * self.shape.n * 2 + self.shape.rows * 4;
    }

    pub fn reference(_: *SwigluP1AmaxCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *SwigluP1AmaxCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const xc = try a.alloc(u8, shape.rows * shape.k / 2);
        defer a.free(xc);
        const xs = try a.alloc(u8, shape.rows * shape.k / 16);
        defer a.free(xs);
        const inv = try a.alloc(f32, shape.rows);
        defer a.free(inv);
        rng.bytes(xc);
        for (xs) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) .{ 1.5, 1.5 } else .{ 0.02, 0.025 };
        if (fill == .nonfinite and shape.rows >= 4) {
            inv[0] = std.math.nan(f32);
            inv[1] = std.math.inf(f32);
            inv[2] = -std.math.inf(f32);
            xs[3 * shape.k / 16 + 2] = 0x7f;
        }
        const pa = try packAct1(a, xc, xs, shape.rows, shape.k);
        defer {
            a.free(pa.c);
            a.free(pa.s);
        }
        self.dev_xc = try self.rig.input(pa.c);
        self.dev_xs = try self.rig.input(pa.s);
        self.dev_inv = if (fill == .nonfinite or shape.rows % 2 == 1) try self.rig.input(std.mem.sliceAsBytes(inv)) else 0;
        for (0..2) |s| {
            const wc = try a.alloc(u8, shape.n * shape.k / 2);
            defer a.free(wc);
            const ws = try a.alloc(u8, shape.n * shape.k / 16);
            defer a.free(ws);
            rng.bytes(wc);
            for (ws) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
            if (fill == .nonfinite and s == 0) ws[shape.k / 16 + 1] = 0x7f;
            const pw = try packWeight(&self.rig, self.pack, wc, ws, shape.n, shape.k);
            self.dev_w[s] = pw[0];
            self.dev_ws[s] = pw[1];
        }
        try self.rig.s.synchronize();
        self.dev_out = try self.rig.output(shape.rows * shape.n * 2);
        self.dev_amax = try self.rig.output(shape.rows * 4);
        self.dev_ref_y = try self.rig.scratch(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *SwigluP1AmaxCase) !void {
        const x = self.shape;
        const rows_t = (x.rows + bmOf(self.kind) - 1) / bmOf(self.kind);
        const n_tiles = (x.n + 63) / 64;
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD32Async(self.dev_amax, 0, x.rows, self.rig.s.handle), "cuMemsetD32Async");
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| a.add(p);
        a.add(if (self.control) self.alpha[0] * 0.5 else self.alpha[0]);
        a.add(self.dev_w[1]);
        a.add(self.dev_ws[1]);
        a.add(self.alpha[1]);
        a.add(self.dev_out);
        if (self.kind == .d64) {
            const n_chunks: usize = @min(n_tiles, 48);
            for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.dev_amax);
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(rows_t * n_chunks) },
                .block = .{ .x = 288 },
                .shared = smemOf(self.kind),
            }, self.rig.s, &a);
        } else {
            const rt_pairs = (rows_t + 1) / 2;
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(self.dev_amax);
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(2 * rt_pairs * n_chunks) },
                .block = .{ .x = 288 },
                .shared = smemOf(self.kind),
                .cluster = .{ .x = 2 },
            }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn check(self: *SwigluP1AmaxCase, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        var ga: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| ga.add(p);
        ga.add(self.alpha[0]);
        ga.add(self.dev_w[1]);
        ga.add(self.dev_ws[1]);
        ga.add(self.alpha[1]);
        ga.add(self.dev_ref_y);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| ga.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_swi_f, .{
            .grid = .{ .x = @intCast(rows_t * ((x.n + 63) / 64)) },
            .block = .{ .x = 288 },
            .shared = 36928,
        }, self.rig.s, &ga);
        try self.rig.s.synchronize();

        const y_bytes = x.rows * x.n * 2;
        const gpa = self.rig.gpu.gpa;
        const got_all = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got_all);
        const got_y = got_all[0..y_bytes];
        const got_am = std.mem.bytesAsSlice(u32, got_all[y_bytes..][0 .. x.rows * 4]);
        const ref_y = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_y, y_bytes));
        defer gpa.free(ref_y);

        if (std.mem.indexOfDiff(u8, got_y, ref_y)) |idx| {
            return try std.fmt.bufPrint(&self.msg, "y byte {d} of {d} is 0x{x:0>2} where Pair1 gives 0x{x:0>2}", .{ idx, y_bytes, got_y[idx], ref_y[idx] });
        }
        const ref_u16 = std.mem.bytesAsSlice(u16, ref_y);
        var nans: usize = 0;
        for (0..x.rows) |r| {
            var m: u32 = 0;
            for (0..x.n) |col| {
                const a: u32 = ref_u16[r * x.n + col] & 0x7fff;
                if (a > m) m = a;
            }
            const want_m: u32 = if (m > 0x7f80) 0x7fc00000 else (m << 16);
            if (want_m == 0x7fc00000) nans += 1;
            if (got_am[r] != want_m) {
                return try std.fmt.bufPrint(&self.msg, "row {d} amax 0x{x:0>8} vs 0x{x:0>8}", .{ r, got_am[r], want_m });
            }
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no row came out NaN from planted NaN", .{});
        return null;
    }
};

const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
const topk_rule = "bit-equal (vals, ids) to tf_mg4_gemm_p1 + optional softcap + tf_fn_df2_topk16; nonfinite -> (-inf, 0xffffffff)";
const topk_cl_served = [_]c.Shape{ .{ .rows = 135, .n = 640, .k = 128 }, .{ .rows = 195, .n = 3200, .k = 256 }, .{ .rows = 240, .n = 2048, .k = 256 } };

pub const P1TopkKs2ClCase = struct {
    rig: rig_.Rig,
    fused_f: cuda.Function,
    merge_f: cuda.Function,
    ref_gemm_f: cuda.Function,
    ref_topk_f: cuda.Function,
    act: *const cuda.act_rows.ActRows,
    pack: *const cuda.modelopt.Packer,
    cap: f32 = 15.0,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.05,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_pv: u64 = 0,
    dev_pi: u64 = 0,
    dev_pbad: u64 = 0,
    dev_logits: u64 = 0,
    dev_out: u64 = 0,
    dev_ref: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(P1TopkKs2ClCase);

    pub fn kernel(self: *P1TopkKs2ClCase) g.Kernel {
        const name = if (self.control)
            "control: muse_glimmer tf_mg4_gemm_p1_topk16_ks2_cl wrong cap"
        else if (self.cap > 0.0)
            "cuda muse_glimmer tf_mg4_gemm_p1_topk16_ks2_cl (fused softcap + top16 cl2)"
        else
            "cuda muse_glimmer tf_mg4_gemm_p1_topk16_ks2_cl (fused top16 cl2)";
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = topk_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &topk_cl_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *P1TopkKs2ClCase) void {
        self.rig.deinit();
    }
    pub fn count(self: *const P1TopkKs2ClCase) usize {
        return self.shape.rows * 16 * 8;
    }
    pub fn reference(_: *P1TopkKs2ClCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *P1TopkKs2ClCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const xc = try a.alloc(u8, shape.rows * shape.k / 2);
        defer a.free(xc);
        const xs = try a.alloc(u8, shape.rows * shape.k / 16);
        defer a.free(xs);
        const wc = try a.alloc(u8, shape.n * shape.k / 2);
        defer a.free(wc);
        const ws = try a.alloc(u8, shape.n * shape.k / 16);
        defer a.free(ws);
        const inv = try a.alloc(f32, shape.rows);
        defer a.free(inv);
        rng.bytes(xc);
        for (xs) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        rng.bytes(wc);
        for (ws) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x24);
        if (shape.n >= 192) {
            @memcpy(wc[128 * (shape.k / 2) ..][0 .. 8 * (shape.k / 2)], wc[0 .. 8 * (shape.k / 2)]);
            @memcpy(ws[128 * (shape.k / 16) ..][0 .. 8 * (shape.k / 16)], ws[0 .. 8 * (shape.k / 16)]);
        }
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) 4.0 else 0.05;
        if (fill == .nonfinite and shape.rows >= 4) {
            inv[0] = std.math.nan(f32);
            inv[1] = std.math.inf(f32);
            inv[2] = -std.math.inf(f32);
            xs[3 * shape.k / 16 + 2] = 0x7f;
        }
        const pa = try packAct1(a, xc, xs, shape.rows, shape.k);
        defer {
            a.free(pa.c);
            a.free(pa.s);
        }
        self.dev_xc = try self.rig.input(pa.c);
        self.dev_xs = try self.rig.input(pa.s);
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(inv));
        const pw = try packWeight(&self.rig, self.pack, wc, ws, shape.n, shape.k);
        self.dev_w = pw[0];
        self.dev_ws = pw[1];
        try self.rig.s.synchronize();
        const n_chunks: usize = @min((shape.n + 127) / 128, 24);
        self.dev_pv = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pi = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pbad = try self.rig.scratch(shape.rows * n_chunks * 4);
        self.dev_logits = try self.rig.scratch(shape.rows * shape.n * 2);
        self.dev_out = try self.rig.output(self.count());
        self.dev_ref = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *P1TopkKs2ClCase) !void {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const rt_pairs = (rows_t + 1) / 2;
        const n_chunks: usize = @min((x.n + 127) / 128, 24);
        const vals_out = self.dev_out;
        const ids_out = self.dev_out + x.rows * 16 * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) @as(f32, 0.25) else self.cap);
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fused_f, .{
            .grid = .{ .x = @intCast(2 * rt_pairs * n_chunks) },
            .block = .{ .x = 288 },
            .shared = 96272,
            .cluster = .{ .x = 2 },
        }, self.rig.s, &a);
        var ma: cuda.Args = .{};
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| ma.add(p);
        ma.add(@as(c_int, @intCast(n_chunks)));
        ma.add(vals_out);
        ma.add(ids_out);
        try cuda.launch.launch(self.merge_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &ma);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *P1TopkKs2ClCase, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const n_tiles = (x.n + 127) / 128;
        const ref_vals = self.dev_ref;
        const ref_ids = self.dev_ref + x.rows * 16 * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(self.dev_logits);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_gemm_f, .{ .grid = .{ .x = @intCast(rows_t * n_tiles) }, .block = .{ .x = 288 }, .shared = 46160 }, self.rig.s, &a);
        if (self.cap > 0.0) try self.act.softcap(self.rig.s, self.dev_logits, self.dev_logits, x.rows, x.n, self.cap);
        const ta: TopkArgs = .{ .rows = @intCast(x.rows), .vocab = @intCast(x.n), .k = 16, .stride = @intCast(x.n) };
        var ka: cuda.Args = .{};
        ka.add(self.dev_logits);
        ka.add(ta);
        ka.add(ref_vals);
        ka.add(ref_ids);
        try cuda.launch.launch(self.ref_topk_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, self.rig.s, &ka);
        try self.rig.s.synchronize();
        const got = try self.rig.outputBytes();
        const want = try self.rig.bytes(self.dev_ref, got.len);
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} is 0x{x:0>2} where Pair1+topk16 gives 0x{x:0>2}", .{ at, got.len, got[at], want[at] });
        }
        return null;
    }
};

pub const Set = struct {
    mod: ?cuda.Module = null,
    df_mod: ?cuda.Module = null,
    act: ?cuda.act_rows.ActRows = null,
    pack: ?cuda.modelopt.Packer = null,
    swi: [6]SwigluP1AmaxCase = undefined,
    topk: [3]P1TopkKs2ClCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.df_mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_dflash2);
        self.act = try cuda.act_rows.ActRows.load(gpu.d);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const m = &self.mod.?;
        const ref_swi_f = try m.function("tf_mg4_gemm_swiglu_p1");
        const topk_cl_f = try m.function("tf_mg4_gemm_p1_topk16_ks2_cl");
        const merge_f = try m.function("tf_mg4_topk16_merge");
        const p1_f = try m.function("tf_mg4_gemm_p1");
        const df_topk = try self.df_mod.?.function("tf_fn_df2_topk16");
        try ref_swi_f.allowDynamicShared(36928);
        try topk_cl_f.allowDynamicShared(96272);
        try p1_f.allowDynamicShared(46160);
        for (&self.swi, 0..) |*x, i| {
            const kind: Kind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(symOf(kind));
            try f.allowDynamicShared(smemOf(kind));
            x.* = .{
                .rig = .{ .gpu = gpu, .s = s },
                .f = f,
                .ref_swi_f = ref_swi_f,
                .pack = &self.pack.?,
                .kind = kind,
                .control = i % 2 == 1,
            };
        }
        for (&self.topk, 0..) |*x, i| {
            x.* = .{
                .rig = .{ .gpu = gpu, .s = s },
                .fused_f = topk_cl_f,
                .merge_f = merge_f,
                .ref_gemm_f = p1_f,
                .ref_topk_f = df_topk,
                .act = &self.act.?,
                .pack = &self.pack.?,
                .cap = if (i == 0) 0.0 else 15.0,
                .control = i == 2,
            };
        }
        self.used = true;
        for (&self.swi) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.topk) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.swi) |*x| x.deinit();
            for (&self.topk) |*x| x.deinit();
        }
        if (self.pack) |*p| p.unload();
        if (self.act) |*a| a.unload();
        if (self.df_mod) |*d| d.unload();
        if (self.mod) |*m| m.unload();
    }
};
