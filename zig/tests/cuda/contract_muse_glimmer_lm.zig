//! Kernel contracts for persistent KS=2 & 2-CTA cluster-locked target verify lm_head + softcap + argmax kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const tr = cuda.tree_round;

const argmax_rule = "softcap_bf16(+-Inf) = +-cap (finite); any NaN flags nonfinite=1 and token=0xffffffff; ties pick lowest id";
const d64_served = [_]c.Shape{ .{ .rows = 16, .n = 4096, .k = 6656 }, .{ .rows = 32, .n = 8192, .k = 6656 }, .{ .rows = 64, .n = 16384, .k = 6656 } };
const d64_cl_served = [_]c.Shape{ .{ .rows = 65, .n = 4096, .k = 6656 }, .{ .rows = 96, .n = 8192, .k = 6656 }, .{ .rows = 128, .n = 16384, .k = 6656 } };
const d96_served = [_]c.Shape{ .{ .rows = 129, .n = 4096, .k = 6656 }, .{ .rows = 160, .n = 8192, .k = 6656 }, .{ .rows = 192, .n = 16384, .k = 6656 } };
const p2_cl_served = [_]c.Shape{ .{ .rows = 193, .n = 4096, .k = 6656 }, .{ .rows = 224, .n = 8192, .k = 6656 }, .{ .rows = 256, .n = 16384, .k = 6656 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

const LmKind = enum { d64, d64_cl, d96, p2_cl };

fn lmSymbol(k: LmKind) [:0]const u8 {
    return switch (k) {
        .d64 => "tf_mg4_gemm2_argmax_sc_d64",
        .d64_cl => "tf_mg4_gemm2_argmax_sc_d64_cl",
        .d96 => "tf_mg4_gemm2_argmax_sc_d96",
        .p2_cl => "tf_mg4_gemm2_argmax_sc_p2_cl",
    };
}

fn lmSmem(k: LmKind) u32 {
    return switch (k) {
        .d64, .d64_cl => 95216,
        .d96 => 96672,
        .p2_cl => 88912,
    };
}

fn lmBm(k: LmKind) usize {
    return switch (k) {
        .d64, .d64_cl => 64,
        .d96 => 96,
        .p2_cl => 128,
    };
}

fn lmName(k: LmKind, ctl: bool) []const u8 {
    return switch (k) {
        .d64 => if (ctl) "control: muse_glimmer tf_mg4_gemm2_argmax_sc_d64 wrong cap" else "cuda muse_glimmer tf_mg4_gemm2_argmax_sc_d64 + tf_mg4_argmax_merge",
        .d64_cl => if (ctl) "control: muse_glimmer tf_mg4_gemm2_argmax_sc_d64_cl wrong cap" else "cuda muse_glimmer tf_mg4_gemm2_argmax_sc_d64_cl + tf_mg4_argmax_merge",
        .d96 => if (ctl) "control: muse_glimmer tf_mg4_gemm2_argmax_sc_d96 wrong cap" else "cuda muse_glimmer tf_mg4_gemm2_argmax_sc_d96 + tf_mg4_argmax_merge",
        .p2_cl => if (ctl) "control: muse_glimmer tf_mg4_gemm2_argmax_sc_p2_cl wrong cap" else "cuda muse_glimmer tf_mg4_gemm2_argmax_sc_p2_cl + tf_mg4_argmax_merge",
    };
}

fn lmServed(k: LmKind) []const c.Shape {
    return switch (k) {
        .d64 => &d64_served,
        .d64_cl => &d64_cl_served,
        .d96 => &d96_served,
        .p2_cl => &p2_cl_served,
    };
}

pub const LmArgmaxCase = struct {
    rig: rig_.Rig,
    fused_f: cuda.Function,
    merge_f: cuda.Function,
    ref_gemm_f: cuda.Function,
    round_k: *const tr.Kernels,
    pack: *const cuda.modelopt.Packer,
    kind: LmKind,
    control: bool = false,
    shape: c.Shape = undefined,
    alpha: f32 = 0.05,
    cap: f32 = 20.0,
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

    const vt = g.hooks(LmArgmaxCase);

    pub fn kernel(self: *LmArgmaxCase) g.Kernel {
        return .{
            .spec = .{
                .name = lmName(self.kind, self.control),
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = argmax_rule },
                .tiles = .{ .{ .size = lmBm(self.kind) }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = lmServed(self.kind),
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *LmArgmaxCase) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *LmArgmaxCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        const max_chunks: usize = if (self.kind == .d64) 48 else 24;
        const n_chunks: usize = @min(n_tiles, max_chunks);
        self.dev_tp = try self.rig.scratch(rows * n_chunks * 12);
        self.dev_logits = try self.rig.scratch(rows * n * 2);
        self.dev_out = try self.rig.output(rows * @sizeOf(tr.Pick));
        self.dev_ref = try self.rig.scratch(rows * @sizeOf(tr.Pick));
        return true;
    }

    pub fn run(self: *LmArgmaxCase) !void {
        const x = self.shape;
        const bm_t = lmBm(self.kind);
        const rows_t = (x.rows + bm_t - 1) / bm_t;
        const n_tiles = (x.n + 127) / 128;
        const max_chunks: usize = if (self.kind == .d64) 48 else 24;
        const n_chunks: usize = @min(n_tiles, max_chunks);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_xc, self.dev_xs, self.dev_inv, self.dev_w, self.dev_ws }) |p| a.add(p);
        a.add(self.alpha);
        a.add(if (self.control) @as(f32, 0.25) else self.cap);
        a.add(self.dev_tp);
        for ([_]usize{ x.rows, x.n, x.k, n_chunks }) |v| a.add(@as(c_int, @intCast(v)));
        if (self.kind == .d64) {
            try cuda.launch.launch(self.fused_f, .{ .grid = .{ .x = @intCast(rows_t * n_chunks) }, .block = .{ .x = 288 }, .shared = lmSmem(self.kind) }, self.rig.s, &a);
        } else {
            const rt_pairs = (rows_t + 1) / 2;
            try cuda.launch.launch(self.fused_f, .{ .grid = .{ .x = @intCast(2 * rt_pairs * n_chunks) }, .block = .{ .x = 288 }, .shared = lmSmem(self.kind), .cluster = .{ .x = 2 } }, self.rig.s, &a);
        }
        var ma: cuda.Args = .{};
        ma.add(self.dev_tp);
        ma.add(self.dev_out);
        ma.add(@as(c_int, @intCast(n_chunks)));
        try cuda.launch.launch(self.merge_f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 }, .pdl = true }, self.rig.s, &ma);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *LmArgmaxCase) usize {
        return self.shape.rows * @sizeOf(tr.Pick);
    }

    pub fn reference(_: *LmArgmaxCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *LmArgmaxCase, _: g.Gate) !?[]const u8 {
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
    cases: [8]LmArgmaxCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.round_mod = try cuda.Module.load(gpu.d, cuda.kernels.tree_round);
        self.pack = try cuda.modelopt.Packer.load(gpu.d);
        self.round_k = try tr.Kernels.resolve(self.round_mod.?);
        const m = &self.mod.?;
        const merge_f = try m.function("tf_mg4_argmax_merge");
        const ref_f = try m.function("tf_mg4_gemm2");
        try ref_f.allowDynamicShared(41520);
        for (&self.cases, 0..) |*x, i| {
            const kind: LmKind = @fromBackingInt(@intCast(i / 2));
            const f = try m.function(lmSymbol(kind));
            try f.allowDynamicShared(lmSmem(kind));
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fused_f = f, .merge_f = merge_f, .ref_gemm_f = ref_f, .round_k = &self.round_k.?, .pack = &self.pack.?, .kind = kind, .control = i % 2 == 1 };
        }
        self.used = true;
        for (&self.cases) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.cases) |*x| x.deinit();
        }
        if (self.round_mod) |*r| r.unload();
        if (self.pack) |*p| p.unload();
        if (self.mod) |*m| m.unload();
    }
};
