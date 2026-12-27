//! Kernel contracts for M8d persistent CL, Geo16LmKs2 top-16, and drafter quant2 fused kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
fn noSums(_: c.Shape) usize {
    return 0;
}
fn int(v: usize) c_int {
    return @intCast(v);
}
fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

fn packAct(a: std.mem.Allocator, xc: []const u8, xs: []const u8, rows: usize, pk: usize) !struct { c: []u8, s: []u8 } {
    const p = quant.padRows(rows);
    const codes = try a.alloc(u8, p * pk / 2);
    errdefer a.free(codes);
    const scales = try a.alloc(u8, p * pk / 16);
    errdefer a.free(scales);
    @memset(codes, 0);
    @memset(scales, 0);
    for (0..rows) |r| for (0..pk / 16) |b| {
        @memcpy(codes[quant.codeAt(r, b, pk)..][0..8], xc[(r * pk / 16 + b) * 8 ..][0..8]);
        scales[quant.scaleAt(r, b, pk)] = xs[r * pk / 16 + b];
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

// --- 1. tf_mg4_gemm_p1_ks2_pers_cl ---

const p1_rule = "bit-equal bf16 output to tf_mg4_gemm_p1_ks2; NaN/Inf propagates";
const p1_served = [_]c.Shape{ .{ .rows = 129, .n = 512, .k = 256 }, .{ .rows = 193, .n = 512, .k = 256 }, .{ .rows = 256, .n = 6144, .k = 256 } };

pub const P1Ks2PersClCase = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_f: cuda.Function,
    pack: *const cuda.modelopt.Packer,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.05,
    dev_xc: u64 = 0,
    dev_xs: u64 = 0,
    dev_inv: u64 = 0,
    dev_w: u64 = 0,
    dev_ws: u64 = 0,
    dev_out: u64 = 0,
    dev_ref: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(P1Ks2PersClCase);

    pub fn kernel(self: *P1Ks2PersClCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg4_gemm_p1_ks2_pers_cl wrong alpha" else "cuda muse_glimmer tf_mg4_gemm_p1_ks2_pers_cl (persistent CL2 Pair1Ks2)",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = p1_rule },
                .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &p1_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *P1Ks2PersClCase) void {
        self.rig.deinit();
    }
    pub fn count(self: *const P1Ks2PersClCase) usize {
        return self.shape.rows * self.shape.n * 2;
    }
    pub fn reference(_: *P1Ks2PersClCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *P1Ks2PersClCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 256 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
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
        for (inv) |*v| v.* = 0.5 + rng.float(f32) * 1.5;
        self.alpha = if (fill == .stress) 4.0 else 0.05;
        if (fill == .nonfinite and shape.rows >= 4) {
            inv[0] = std.math.nan(f32);
            inv[1] = std.math.inf(f32);
            inv[2] = -std.math.inf(f32);
            xs[3 * shape.k / 16 + 2] = 0x7f;
        }
        const pa = try packAct(a, xc, xs, shape.rows, shape.k);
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
        self.dev_out = try self.rig.output(self.count());
        self.dev_ref = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *P1Ks2PersClCase) !void {
        const x = self.shape;
        const n_chunks: usize = @min((x.n + 127) / 128, 24);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(if (self.control) self.alpha * 0.5 else self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(self.dev_out);
        for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(int(v));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(2 * n_chunks) }, .block = .{ .x = 288 }, .shared = 92256, .cluster = .{ .x = 2 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *P1Ks2PersClCase, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows_t = (x.rows + 127) / 128;
        const n_tiles = (x.n + 127) / 128;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(self.dev_ref);
        for ([_]usize{ x.rows, x.n, x.k, @min(rows_t, 8) }) |v| a.add(int(v));
        try cuda.launch.launch(self.ref_f, .{ .grid = .{ .x = @intCast(rows_t * n_tiles) }, .block = .{ .x = 288 }, .shared = 92240 }, self.rig.s, &a);
        try self.rig.s.synchronize();
        const got = try self.rig.outputBytes();
        const want = try self.rig.bytes(self.dev_ref, got.len);
        if (std.mem.indexOfDiff(u8, got, want)) |at| {
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ at, got.len, got[at], want[at] });
        }
        return null;
    }
};

// --- 2. tf_mg4_gemm2_d16_topk16 ---

const topk2_rule = "bit-equal top-16 (vals, ids) to gemm2_d16 + optional softcap + topk16; NaN flags bad";
const topk2_served = [_]c.Shape{ .{ .rows = 1, .n = 256, .k = 256 }, .{ .rows = 15, .n = 256, .k = 256 }, .{ .rows = 15, .n = 4096, .k = 6656 } };

pub const LmD16Topk16Case = struct {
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

    const vt = g.hooks(LmD16Topk16Case);

    pub fn kernel(self: *LmD16Topk16Case) g.Kernel {
        const name = if (self.control)
            "control: muse_glimmer tf_mg4_gemm2_d16_topk16 wrong cap"
        else if (self.cap > 0.0)
            "cuda muse_glimmer tf_mg4_gemm2_d16_topk16 (fused softcap + top16 two-term)"
        else
            "cuda muse_glimmer tf_mg4_gemm2_d16_topk16 (fused top16 two-term)";
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = topk2_rule },
                .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &topk2_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *LmD16Topk16Case) void {
        self.rig.deinit();
    }
    pub fn count(self: *const LmD16Topk16Case) usize {
        return self.shape.rows * 16 * 8;
    }
    pub fn reference(_: *LmD16Topk16Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *LmD16Topk16Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const pk = 2 * shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const xc = try a.alloc(u8, shape.rows * pk / 2);
        defer a.free(xc);
        const xs = try a.alloc(u8, shape.rows * pk / 16);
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
            xs[3 * pk / 16 + 2] = 0x7f;
        }
        const pa = try packAct(a, xc, xs, shape.rows, pk);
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
        const n_chunks: usize = @min((shape.n + 127) / 128, 48);
        self.dev_pv = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pi = try self.rig.scratch(shape.rows * n_chunks * 16 * 4);
        self.dev_pbad = try self.rig.scratch(shape.rows * n_chunks * 4);
        self.dev_logits = try self.rig.scratch(shape.rows * shape.n * 2);
        self.dev_out = try self.rig.output(self.count());
        self.dev_ref = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *LmD16Topk16Case) !void {
        const x = self.shape;
        const n_chunks: usize = @min((x.n + 127) / 128, 48);
        const vals_out = self.dev_out;
        const ids_out = self.dev_out + x.rows * 16 * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) @as(f32, 0.25) else self.cap);
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| a.add(p);
        for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(int(v));
        try cuda.launch.launch(self.fused_f, .{ .grid = .{ .x = @intCast(n_chunks) }, .block = .{ .x = 160 }, .shared = 75312 }, self.rig.s, &a);
        var ma: cuda.Args = .{};
        for ([_]u64{ self.dev_pv, self.dev_pi, self.dev_pbad }) |p| ma.add(p);
        ma.add(int(n_chunks));
        ma.add(vals_out);
        ma.add(ids_out);
        try cuda.launch.launch(self.merge_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &ma);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *LmD16Topk16Case, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const n_tiles = (x.n + 63) / 64;
        const ref_vals = self.dev_ref;
        const ref_ids = self.dev_ref + x.rows * 16 * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(self.dev_logits);
        for ([_]usize{ x.rows, x.n, x.k, 1 }) |v| a.add(int(v));
        try cuda.launch.launch(self.ref_gemm_f, .{ .grid = .{ .x = @intCast(n_tiles) }, .block = .{ .x = 128 }, .shared = 27712 }, self.rig.s, &a);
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
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ at, got.len, got[at], want[at] });
        }
        return null;
    }
};

pub const Set = struct {
    mod_w4: ?cuda.Module = null,
    mod_df: ?cuda.Module = null,
    act: ?cuda.act_rows.ActRows = null,
    pack: ?cuda.modelopt.Packer = null,
    p1: [2]P1Ks2PersClCase = undefined,
    topk2: [3]LmD16Topk16Case = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_w4 = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_df = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_dflash2);
        self.act = try cuda.act_rows.ActRows.load(gpu.d);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        const m = &self.mod_w4.?;
        const f_p1_cl = try m.function("tf_mg4_gemm_p1_ks2_pers_cl");
        const f_p1 = try m.function("tf_mg4_gemm_p1_ks2");
        const f_t16 = try m.function("tf_mg4_gemm2_d16_topk16");
        const f_tm = try m.function("tf_mg4_topk16_merge");
        const f_d16 = try m.function("tf_mg4_gemm2_d16");
        const f_df_tk = try self.mod_df.?.function("tf_fn_df2_topk16");
        for ([_]struct { cuda.Function, u32 }{ .{ f_p1_cl, 92256 }, .{ f_p1, 92240 }, .{ f_t16, 75312 }, .{ f_d16, 27712 } }) |e| try e[0].allowDynamicShared(e[1]);
        for (0..2) |ci| {
            self.p1[ci] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_p1_cl, .ref_f = f_p1, .pack = &self.pack.?, .control = ci == 1 };
            try kernels.append(gpu.gpa, self.p1[ci].kernel());
        }
        for (0..3) |ci| {
            self.topk2[ci] = .{ .rig = .{ .gpu = gpu, .s = s }, .fused_f = f_t16, .merge_f = f_tm, .ref_gemm_f = f_d16, .ref_topk_f = f_df_tk, .act = &self.act.?, .pack = &self.pack.?, .cap = if (ci == 0) 0.0 else 15.0, .control = ci == 2 };
            try kernels.append(gpu.gpa, self.topk2[ci].kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.p1) |*x| x.deinit();
            for (&self.topk2) |*x| x.deinit();
        }
        if (self.pack) |*p| p.unload();
        if (self.act) |*a| a.unload();
        if (self.mod_df) |*m| m.unload();
        if (self.mod_w4) |*m| m.unload();
    }
};
