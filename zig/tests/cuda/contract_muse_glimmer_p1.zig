//! Muse Glimmer 1.5 one-term W4A4 drafter kernels (SwiGLU Pair1, FSK Pair1, fused top-16) under the CUDA contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const fp4 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

fn noSums(_: c.Shape) usize {
    return 0;
}
fn stepDepthP1(s: c.Shape) usize {
    return s.k / 64 + 72;
}

fn fillE4m3Lut(lut: *[256]f32) void {
    for (lut, 0..) |*v, i| v.* = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
}
fn putNibble(codes: []u8, i: usize, v: u8) void {
    const b = &codes[i / 2];
    b.* = if (i % 2 == 0) (b.* & 0xf0) | v else (b.* & 0x0f) | (v << 4);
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

const swi_rule = "bit-equal bf16 to tf_mg4_gemm_swiglu (Wide) on one-term rows; NaN propagates";
const swi_served = [_]c.Shape{ .{ .rows = 48, .n = 256, .k = 256 }, .{ .rows = 128, .n = 256, .k = 256 }, .{ .rows = 256, .n = 256, .k = 256 } };

pub const SwigluP1Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: [2]f32 = .{ 0.02, 0.02 },
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: [2]u64 = .{ 0, 0 },
    dev_ws: [2]u64 = .{ 0, 0 },
    dev_out: u64 = 0,
    dev_ref: u64 = 0,
    msg: [200]u8 = undefined,

    const vt = g.hooks(SwigluP1Case);

    pub fn kernel(self: *SwigluP1Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm_swiglu_p1 wrong up alpha" else "cuda muse_glimmer tf_mg4_gemm_swiglu_p1 (Pair1Swi 2 blk/SM)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = swi_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 64, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &swi_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *SwigluP1Case) void {
        self.rig.deinit();
    }
    pub fn count(self: *const SwigluP1Case) usize {
        return self.shape.rows * self.shape.n * 2;
    }
    pub fn reference(_: *SwigluP1Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *SwigluP1Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 128 or shape.n % 128 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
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
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(inv));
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
        self.dev_out = try self.rig.output(self.count());
        self.dev_ref = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *SwigluP1Case) !void {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| a.add(p);
        a.add(self.alpha[0]);
        a.add(self.dev_w[1]);
        a.add(self.dev_ws[1]);
        a.add(if (self.control) self.alpha[1] * 1.1 else self.alpha[1]);
        a.add(self.dev_out);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows_t * (x.n / 64)) }, .block = .{ .x = 288 }, .shared = 36928 }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *SwigluP1Case, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w[0], self.dev_ws[0] }) |p| a.add(p);
        a.add(self.alpha[0]);
        a.add(self.dev_w[1]);
        a.add(self.dev_ws[1]);
        a.add(self.alpha[1]);
        a.add(self.dev_ref);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.ref_f, .{ .grid = .{ .x = @intCast(rows_t * (x.n / 128)) }, .block = .{ .x = 256 }, .shared = 82992 }, self.rig.s, &a);
        try self.rig.s.synchronize();
        const got = try self.rig.outputBytes();
        const want = try self.rig.bytes(self.dev_ref, got.len);
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} is 0x{x:0>2} where Wide gives 0x{x:0>2}", .{ at, got.len, got[at], want[at] });
        }
        return null;
    }
};

const fsk_rule = "FP4 codes hold no NaN: NaN, +Inf, -Inf in inv and 0x7f e4m3 scale; output class matches float64";
const fsk_served = [_]c.Shape{ .{ .rows = 48, .n = 256, .k = 256 }, .{ .rows = 128, .n = 6656, .k = 19968 }, .{ .rows = 256, .n = 256, .k = 256 } };

pub const P1FskCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    fixup_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    z_col: usize = 0,
    splits: usize = 2,
    alpha: f32 = 1.0,
    xc: []u8 = &.{},
    xs: []u8 = &.{},
    wc: []u8 = &.{},
    ws: []u8 = &.{},
    inv: []f32 = &.{},
    lut: [256]f32 = undefined,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_part: u64 = 0,
    dev_out: u64 = 0,

    const vt = g.hooks(P1FskCase);

    pub fn kernel(self: *P1FskCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm_p1_fsk missing last split" else "cuda muse_glimmer tf_mg4_gemm_p1_fsk (one-term FSK Pair1)",
                .accum = .f32,
                .depth = stepDepthP1,
                .out = .bf16,
                .nan = .{ .stated = fsk_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 128, .min = 256 }, .{ .size = 128, .step = 128, .min = 256 } },
                .served = &fsk_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *P1FskCase) void {
        const a = self.rig.gpu.gpa;
        if (self.xc.len > 0) a.free(self.xc);
        if (self.xs.len > 0) a.free(self.xs);
        if (self.wc.len > 0) a.free(self.wc);
        if (self.ws.len > 0) a.free(self.ws);
        if (self.inv.len > 0) a.free(self.inv);
        self.rig.deinit();
    }

    pub fn count(self: *const P1FskCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *P1FskCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 256 or shape.n < 256 or shape.n % 128 != 0 or shape.k < 256 or shape.k % 128 != 0) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.xc.len > 0) a.free(self.xc);
        if (self.xs.len > 0) a.free(self.xs);
        if (self.wc.len > 0) a.free(self.wc);
        if (self.ws.len > 0) a.free(self.ws);
        if (self.inv.len > 0) a.free(self.inv);
        self.shape = shape;
        if (shape.n == 6656 and shape.k == 19968) {
            self.z_col = 6144;
            self.splits = 6;
        } else {
            self.z_col = ((shape.n - 128) / 128) * 128;
            self.splits = 2;
        }
        fillE4m3Lut(&self.lut);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.xc = try a.alloc(u8, shape.rows * shape.k / 2);
        self.xs = try a.alloc(u8, shape.rows * shape.k / 16);
        self.wc = try a.alloc(u8, shape.n * shape.k / 2);
        self.ws = try a.alloc(u8, shape.n * shape.k / 16);
        self.inv = try a.alloc(f32, shape.rows);
        if (fill == .stress) {
            const e = std.math.clamp(@as(i32, std.math.log2_int(usize, (1 << 24) / (18 * shape.k))) - 2, -6, 8);
            @memset(self.xs, @intCast((e + 7) * 8));
            self.alpha = 1;
            @memset(self.inv, 1);
            @memset(self.ws, 0x48);
            for (0..shape.rows) |r| for (0..shape.k / 2) |i| {
                const v: u8 = 6 + rng.uintLessThan(u8, 2);
                putNibble(self.xc[r * shape.k / 2 ..], i, v);
                putNibble(self.xc[r * shape.k / 2 ..], shape.k / 2 + i, if (i < 8) v - 1 else v);
            };
            for (0..shape.n) |j| for (0..shape.k / 2) |i| {
                const v: u8 = 6 + rng.uintLessThan(u8, 2);
                putNibble(self.wc[j * shape.k / 2 ..], i, v);
                putNibble(self.wc[j * shape.k / 2 ..], shape.k / 2 + i, v | 8);
            };
        } else {
            rng.bytes(self.xc);
            for (self.xs) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x20);
            rng.bytes(self.wc);
            for (self.ws) |*v| v.* = 0x24 + rng.uintLessThan(u8, 0x20);
            for (self.inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
            self.alpha = 0.025;
        }
        if (fill == .nonfinite and shape.rows >= 4) {
            self.inv[0] = std.math.nan(f32);
            self.inv[1] = std.math.inf(f32);
            self.inv[2] = -std.math.inf(f32);
            self.xs[3 * shape.k / 16 + 2] = 0x7f;
            self.ws[self.z_col * (shape.k / 16) + 1] = 0x7f;
        }
        const pa = try packAct1(a, self.xc, self.xs, shape.rows, shape.k);
        defer {
            a.free(pa.c);
            a.free(pa.s);
        }
        self.dev_xc = try self.rig.input(pa.c);
        self.dev_xs = try self.rig.input(pa.s);
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(self.inv));
        const pw = try packWeight(&self.rig, self.pack, self.wc, self.ws, shape.n, shape.k);
        self.dev_w = pw[0];
        self.dev_ws = pw[1];
        try self.rig.s.synchronize();
        const split_w = shape.n - self.z_col;
        self.dev_part = try self.rig.scratch(self.splits * shape.rows * split_w * 4);
        self.dev_out = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *P1FskCase) !void {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const c0 = self.z_col / 128;
        const c1 = (x.n - self.z_col + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(self.dev_out);
        a.add(self.dev_part);
        for ([_]usize{ x.rows, x.n, x.k, self.z_col, self.splits }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(rows_t * (c0 + c1 * self.splits)) }, .block = .{ .x = 288 }, .shared = 46160 }, self.rig.s, &a);
        const split_w = x.n - self.z_col;
        var fa: cuda.Args = .{};
        for ([_]u64{ self.dev_part, self.dev_inv }) |p| fa.add(p);
        fa.add(self.alpha);
        fa.add(self.dev_out);
        for ([_]usize{ x.rows, x.n, self.z_col, if (self.control) self.splits - 1 else self.splits }) |v| fa.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fixup_f, .{ .grid = .{ .x = @intCast((x.rows * (split_w / 2) + 255) / 256) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &fa);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *P1FskCase, want: []f64, mag: []f64) !void {
        return self.eval(null, want, mag);
    }
    pub fn simulate(self: *P1FskCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.eval(.{ .acc = acc, .order = order }, out, &.{});
    }

    fn eval(self: *P1FskCase, sim: ?struct { acc: c.Accum, order: g.Order }, out: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const x_deq = try a.alloc(f64, rows * k);
        defer a.free(x_deq);
        for (0..rows) |r| for (0..k / 16) |b| {
            const sc: f64 = self.lut[self.xs[r * (k / 16) + b]];
            for (0..8) |bi| {
                const byte = self.xc[(r * (k / 16) + b) * 8 + bi];
                x_deq[r * k + b * 16 + bi * 2] = @as(f64, fp4[byte & 0xf]) * sc;
                x_deq[r * k + b * 16 + bi * 2 + 1] = @as(f64, fp4[byte >> 4]) * sc;
            }
        };
        const col = try a.alloc(f64, k);
        defer a.free(col);
        const terms: []f64 = if (sim != null) try a.alloc(f64, k) else &.{};
        defer if (sim != null) a.free(terms);
        for (0..n) |j| {
            for (0..k / 16) |b| {
                const sc: f64 = self.lut[self.ws[j * (k / 16) + b]];
                for (0..8) |bi| {
                    const byte = self.wc[(j * (k / 16) + b) * 8 + bi];
                    col[b * 16 + bi * 2] = @as(f64, fp4[byte & 0xf]) * sc;
                    col[b * 16 + bi * 2 + 1] = @as(f64, fp4[byte >> 4]) * sc;
                }
            }
            for (0..rows) |r| {
                const sc: f64 = @as(f64, self.alpha) * @as(f64, self.inv[r]);
                if (sim) |how| {
                    for (0..k) |t| terms[t] = x_deq[r * k + t] * col[t];
                    out[r * n + j] = sc * core.contract.rows.sumIn(how.acc, how.order, terms);
                } else {
                    var sum: f64 = 0;
                    var m: f64 = 0;
                    for (0..k) |t| {
                        const p = x_deq[r * k + t] * col[t];
                        sum += p;
                        m += @abs(p);
                    }
                    out[r * n + j] = sum * sc;
                    mag[r * n + j] = m * @abs(sc);
                }
            }
        }
    }
};

const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
const topk_rule = "bit-equal (vals, ids) to tf_mg4_gemm_p1 + optional softcap + tf_fn_df2_topk16; nonfinite -> (-inf, 0xffffffff)";
const topk_served = [_]c.Shape{ .{ .rows = 45, .n = 640, .k = 128 }, .{ .rows = 128, .n = 192, .k = 128 }, .{ .rows = 240, .n = 2048, .k = 256 } };

pub const P1TopkCase = struct {
    rig: rig_.Rig,
    fused_f: cuda.Function,
    merge_f: cuda.Function,
    ref_gemm_f: cuda.Function,
    ref_topk_f: cuda.Function,
    act: *const cuda.act_rows.ActRows,
    pack: *const cuda.modelopt.Packer,
    cap: f32 = 0.0,
    ks2: bool = false,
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

    const vt = g.hooks(P1TopkCase);

    pub fn kernel(self: *P1TopkCase) g.Kernel {
        const name = if (self.ks2)
            (if (self.cap > 0.0) "cuda muse_glimmer tf_mg4_gemm_p1_topk16_ks2 (fused softcap + top16)" else "cuda muse_glimmer tf_mg4_gemm_p1_topk16_ks2 (fused top16)")
        else if (self.cap > 0.0)
            (if (self.control) "control: muse_glimmer tf_mg4_gemm_p1_topk16 softcap wrong cap" else "cuda muse_glimmer tf_mg4_gemm_p1_topk16 (fused softcap + top16)")
        else
            (if (self.control) "control: muse_glimmer tf_mg4_gemm_p1_topk16 raw wrong cap" else "cuda muse_glimmer tf_mg4_gemm_p1_topk16 (fused top16)");
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = topk_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &topk_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *P1TopkCase) void {
        self.rig.deinit();
    }
    pub fn count(self: *const P1TopkCase) usize {
        return self.shape.rows * 16 * 8;
    }
    pub fn reference(_: *P1TopkCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *P1TopkCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        // Duplicate several columns to exercise exact lowest-id tie breaking across tiles and within tiles.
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
        const rows_t = (shape.rows + 127) / 128;
        const n_tiles = (shape.n + 127) / 128;
        const n_chunks = @min(n_tiles, if (rows_t == 1) @as(usize, 96) else @as(usize, 48));
        self.dev_pv = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pi = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pbad = try self.rig.scratch(shape.rows * n_chunks * 4);
        self.dev_logits = try self.rig.scratch(shape.rows * shape.n * 2);
        self.dev_out = try self.rig.output(self.count());
        self.dev_ref = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *P1TopkCase) !void {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const n_tiles = (x.n + 127) / 128;
        const n_chunks = @min(n_tiles, if (self.ks2) (if (rows_t == 1) @as(usize, 48) else @as(usize, 24)) else (if (rows_t == 1) @as(usize, 96) else @as(usize, 48)));
        const vals_out = self.dev_out;
        const ids_out = self.dev_out + x.rows * 16 * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) @as(f32, 0.25) else self.cap);
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fused_f, .{ .grid = .{ .x = @intCast(rows_t * n_chunks) }, .block = .{ .x = 288 }, .shared = if (self.ks2) 96256 else 48640 }, self.rig.s, &a);
        var ma: cuda.Args = .{};
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| ma.add(p);
        ma.add(@as(c_int, @intCast(n_chunks)));
        ma.add(vals_out);
        ma.add(ids_out);
        try cuda.launch.launch(self.merge_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &ma);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *P1TopkCase, _: g.Gate) !?[]const u8 {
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
    swi: [2]SwigluP1Case = undefined,
    fsk: [2]P1FskCase = undefined,
    topk: [6]P1TopkCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.df_mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_dflash2);
        self.act = try cuda.act_rows.ActRows.load(gpu.d);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const m = &self.mod.?;
        const swi_f = try m.function("tf_mg4_gemm_swiglu_p1");
        const swi_ref = try m.function("tf_mg4_gemm_swiglu");
        const fsk_f = try m.function("tf_mg4_gemm_p1_fsk");
        const fixup_f = try m.function("tf_mg4_fixup_fsk");
        const topk_f = try m.function("tf_mg4_gemm_p1_topk16");
        const topk_ks2_f = try m.function("tf_mg4_gemm_p1_topk16_ks2");
        const merge_f = try m.function("tf_mg4_topk16_merge");
        const p1_f = try m.function("tf_mg4_gemm_p1");
        const df_topk = try self.df_mod.?.function("tf_fn_df2_topk16");
        try swi_f.allowDynamicShared(36928);
        try swi_ref.allowDynamicShared(82992);
        try fsk_f.allowDynamicShared(46160);
        try topk_f.allowDynamicShared(48640);
        try topk_ks2_f.allowDynamicShared(96256);
        try p1_f.allowDynamicShared(46160);
        for (&self.swi, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = swi_f, .ref_f = swi_ref, .pack = &self.pack.?, .control = i == 1 };
        for (&self.fsk, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = fsk_f, .fixup_f = fixup_f, .pack = &self.pack.?, .control = i == 1 };
        for (&self.topk, 0..) |*x, i| {
            const ks2 = i >= 4;
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fused_f = if (ks2) topk_ks2_f else topk_f, .merge_f = merge_f, .ref_gemm_f = p1_f, .ref_topk_f = df_topk, .act = &self.act.?, .pack = &self.pack.?, .cap = if (i == 2 or i == 3 or i == 5) 15.0 else 0.0, .ks2 = ks2, .control = !ks2 and i % 2 == 1 };
        }
        self.used = true;
        for (&self.swi) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.fsk) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.topk) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.swi) |*x| x.deinit();
            for (&self.fsk) |*x| x.deinit();
            for (&self.topk) |*x| x.deinit();
        }
        if (self.pack) |*p| p.unload();
        if (self.act) |*a| a.unload();
        if (self.df_mod) |*d| d.unload();
        if (self.mod) |*m| m.unload();
    }
};
