//! Muse Glimmer's NVFP4 prompt GEMMs on gfx12 (muse_glimmer/nvfp4_prefill.hip); FP8 arm opt-in, lossy, needs KL.

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const caps = @import("../caps.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

pub const Error = runtime.Error;

/// nvfp4_prefill.hpp's Seg: one projection, columns [n0, n0 + n) of the launch's.
pub const Seg = extern struct {
    /// Codes (n, k/2), or the projection's records.
    w: u64,
    /// Group scales (n, k/16) e4m3; unused with records.
    s: u64 = 0,
    /// FP8 arm: (n) fp32 power-of-two column folds; unused by the exact arm.
    c: u64 = 0,
    /// (m, ldy) bf16, or fp32 when `Args.y_f32`.
    y: u64,
    s2: f32,
    ldy: c_int,
    n0: c_int,
    n: c_int,
};

/// nvfp4_prefill.hpp's Args.
pub const Args = extern struct {
    /// (m, ldx) bf16; FP8 arm: (m, k) e4m3 from `quantRows`.
    x: u64,
    /// FP8 arm: (m) row scales from `quantRows`.
    xsc: u64 = 0,
    seg: [4]Seg,
    ldx: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    nseg: c_int,
    y_f32: c_int = 0,
    rec: c_int = 0,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Seg) == 48);
    std.debug.assert(@sizeOf(Args) == 240);
}

/// Output columns and rows a block, and its threads.
pub const block_n: c_int = 128;
pub const q128_n: c_int = 256;
pub const block_m: c_int = 256;
pub const threads: c_int = 256;
/// The exact arm's tall block, for launches of `tall_from` rows or more in whole blocks: the same bytes, fewer unpacks.
pub const tall_m: c_int = 512;
pub const tall_threads: c_int = 512;
pub const q128_threads: c_int = 1024;
pub const tall_from: c_int = 4096;
/// Threads a row of `quantRows` and `quantI8_128`.
pub const quant_threads: c_int = 256;
pub const quant_i8_threads: c_int = 512;
/// K a staged step, both arms; the decode lane's records hold 256 K a column tile; i8 groups hold 128 K.
pub const k_step: c_int = 64;
pub const k_i8_group: c_int = 128;
pub const k_record: c_int = 256;

/// Which arm and epilogue a launch runs; the default is the exact arm, and FP8/I8 are reached only by asking for them.
pub const Mode = struct { pair: bool = false, fp8: bool = false, i8: bool = false, w128: bool = false, tall: bool = false, q128: bool = false };

/// The modes of the exact launchers `gemm` and `swiglu`, below `tall_from` rows.
pub const gemm_mode: Mode = .{};
pub const swiglu_mode: Mode = .{ .pair = true };

/// The exact mode of a launch of `m` rows.
pub fn exactMode(pair: bool, m: c_int) Mode {
    return .{ .pair = pair, .tall = m >= tall_from and @rem(m, tall_m) == 0 };
}

/// The symbol a mode launches, which `Kernels.load` resolves it from.
pub fn symbol(mode: Mode) [:0]const u8 {
    if (mode.i8) {
        if (mode.w128) return if (mode.pair) "tf_mg_pre_swiglu_i8_w128" else "tf_mg_pre_gemm_i8_w128";
        return if (mode.pair) "tf_mg_pre_swiglu_i8" else "tf_mg_pre_gemm_i8";
    }
    if (mode.fp8) {
        if (mode.q128) return "tf_mg_pre_swiglu_fp8_q128";
        if (mode.tall) return "tf_mg_pre_swiglu_fp8_tall";
        return if (mode.pair) "tf_mg_pre_swiglu_fp8" else "tf_mg_pre_gemm_fp8";
    }
    if (mode.tall) return if (mode.pair) "tf_mg_pre_swiglu_bf16_tall" else "tf_mg_pre_gemm_bf16_tall";
    return if (mode.pair) "tf_mg_pre_swiglu_bf16" else "tf_mg_pre_gemm_bf16";
}

/// Why a launch is refused, by name.
pub const Refusal = error{
    NotGfx12,
    RowsBelowOne,
    ColumnsNotTiles,
    KNotSteps,
    RecordsKNot256,
    SegmentCount,
    SegmentNotTiles,
    SegmentsNotContiguous,
    SegmentOutput,
    PairNotGateAndUp,
    PairOutputNotBf16,
    ActivationStride,
    Fp8Scales,
    Fp8RowsOdd,
    Fp8Tall,
    Fp8Q128,
    I8Scales,
    I8KNot128,
    I8Conflict,
};

/// Every rule of the kernel's shapes, before a launch.
pub fn validate(a: Args, mode: Mode) Refusal!void {
    if (mode.fp8 and mode.tall and !mode.pair) return error.Fp8Tall;
    if (mode.q128 and (!mode.fp8 or !mode.pair or mode.tall or mode.i8 or mode.w128)) return error.Fp8Q128;
    if (mode.i8 and (mode.fp8 or mode.tall)) return error.I8Conflict;
    if (mode.w128 and !mode.i8) return error.I8Conflict;
    if (a.m < 1) return error.RowsBelowOne;
    const cols = if (mode.q128) q128_n else block_n;
    if (a.n < cols or @rem(a.n, cols) != 0) return error.ColumnsNotTiles;
    if (a.k < k_step or @rem(a.k, k_step) != 0) return error.KNotSteps;
    if (mode.i8 and (a.k < k_i8_group or @rem(a.k, k_i8_group) != 0)) return error.I8KNot128;
    if (a.rec != 0 and @rem(a.k, k_record) != 0) return error.RecordsKNot256;
    if (a.nseg < 1 or a.nseg > 4) return error.SegmentCount;
    const unit: c_int = if (mode.fp8 or mode.i8) 16 else 8; // 16-byte activation loads
    if (a.ldx < a.k or @rem(a.ldx, unit) != 0) return error.ActivationStride;
    if (mode.fp8 and a.xsc == 0) return error.Fp8Scales;
    if (mode.i8 and a.xsc == 0) return error.I8Scales;
    if (mode.pair) {
        const half = @divTrunc(a.n, 2);
        const gate = a.seg[0];
        const up = a.seg[1];
        if (a.nseg != 2 or gate.n != half or up.n != half or gate.n0 != 0 or up.n0 != 0) return error.PairNotGateAndUp;
        if (gate.y == 0 or (mode.q128 and up.y == 0) or gate.ldy < half or ((mode.i8 or (mode.fp8 and (mode.tall or mode.q128))) and @rem(gate.ldy, 8) != 0)) return error.SegmentOutput;
        if (a.y_f32 != 0) return error.PairOutputNotBf16;
        if (mode.fp8 and (gate.c == 0 or up.c == 0)) return error.Fp8Scales;
        if (mode.i8 and (gate.c == 0 or up.c == 0)) return error.I8Scales;
        return;
    }
    var n0: c_int = 0;
    for (a.seg[0..@intCast(a.nseg)]) |s| {
        if (s.n < block_n or @rem(s.n, block_n) != 0) return error.SegmentNotTiles;
        if (s.n0 != n0) return error.SegmentsNotContiguous;
        if (s.y == 0 or s.ldy < s.n or (mode.i8 and a.y_f32 == 0 and @rem(s.ldy, 8) != 0)) return error.SegmentOutput;
        if (mode.fp8 and s.c == 0) return error.Fp8Scales;
        if (mode.i8 and s.c == 0) return error.I8Scales;
        n0 += s.n;
    }
    if (n0 != a.n) return error.SegmentsNotContiguous;
}

/// The launch's grid: a block a 128 columns (256 for fused q128 = 128 features) by 256 rows, or 512 for tall/q128/i8 (!w128) modes.
pub fn grid(a: Args, mode: Mode) hl.Dim3 {
    const rows = if (mode.tall or mode.q128 or (mode.i8 and !mode.w128)) tall_m else block_m;
    const cols = if (mode.q128) q128_n else block_n;
    return .{ .x = @intCast(@divTrunc(a.n, cols)), .y = @intCast(@divTrunc(a.m + rows - 1, rows)) };
}

pub const Kernels = struct {
    gemm_bf16: Function,
    swiglu_bf16: Function,
    gemm_tall: Function,
    swiglu_tall: Function,
    gemm_fp8: Function,
    swiglu_fp8: Function,
    swiglu_fp8_tall: Function,
    swiglu_fp8_q128: Function,
    quant_rows: Function,
    gemm_i8: Function,
    swiglu_i8: Function,
    gemm_i8_w128: Function,
    swiglu_i8_w128: Function,
    quant_i8_128: Function,
    /// Built for a gfx12 chip; elsewhere every symbol has an empty body and each launch is refused.
    gfx12: bool,

    /// `mod` is the mg_prefill group's module, built for `arch`.
    pub fn load(mod: Module, arch: []const u8) Error!Kernels {
        const chip = caps.Caps.of(arch) orelse return error.Invalid;
        return .{
            .gemm_bf16 = try mod.function(symbol(gemm_mode)),
            .swiglu_bf16 = try mod.function(symbol(swiglu_mode)),
            .gemm_tall = try mod.function(symbol(.{ .tall = true })),
            .swiglu_tall = try mod.function(symbol(.{ .pair = true, .tall = true })),
            .gemm_fp8 = try mod.function(symbol(.{ .fp8 = true })),
            .swiglu_fp8 = try mod.function(symbol(.{ .pair = true, .fp8 = true })),
            .swiglu_fp8_tall = try mod.function(symbol(.{ .pair = true, .fp8 = true, .tall = true })),
            .swiglu_fp8_q128 = try mod.function(symbol(.{ .pair = true, .fp8 = true, .q128 = true })),
            .quant_rows = try mod.function("tf_mg_pre_quant_rows"),
            .gemm_i8 = try mod.function(symbol(.{ .i8 = true })),
            .swiglu_i8 = try mod.function(symbol(.{ .pair = true, .i8 = true })),
            .gemm_i8_w128 = try mod.function(symbol(.{ .i8 = true, .w128 = true })),
            .swiglu_i8_w128 = try mod.function(symbol(.{ .pair = true, .i8 = true, .w128 = true })),
            .quant_i8_128 = try mod.function("tf_mg_pre_quant_i8_128"),
            .gfx12 = chip.matrix == .wmma12,
        };
    }

    /// The function `symbol(mode)` loaded as.
    pub fn function(k: *const Kernels, mode: Mode) Function {
        if (mode.i8) {
            if (mode.w128) return if (mode.pair) k.swiglu_i8_w128 else k.gemm_i8_w128;
            return if (mode.pair) k.swiglu_i8 else k.gemm_i8;
        }
        if (mode.fp8) {
            if (mode.q128) return k.swiglu_fp8_q128;
            if (mode.tall) return k.swiglu_fp8_tall;
            return if (mode.pair) k.swiglu_fp8 else k.gemm_fp8;
        }
        if (mode.tall) return if (mode.pair) k.swiglu_tall else k.gemm_tall;
        return if (mode.pair) k.swiglu_bf16 else k.gemm_bf16;
    }

    /// Exact arm: up to four projections of the rows, each into its own `Seg.y`.
    pub fn gemm(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        const mode = exactMode(false, a.m);
        return k.with(r, k.function(mode), a, mode, s);
    }

    /// Exact arm: SwiGLU of seg[0] (gate) and seg[1] (up), `n` their columns together, bf16 out into seg[0].y.
    pub fn swiglu(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        const mode = exactMode(true, a.m);
        return k.with(r, k.function(mode), a, mode, s);
    }

    /// Opt-in, lossy: `gemm` on `quantRows`' e4m3 rows (`x`, `xsc`, ldx = k) and e4m3-folded weights (`Seg.c`).
    pub fn gemmFp8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.gemm_fp8, a, .{ .fp8 = true }, s);
    }

    /// Opt-in, lossy: `swiglu` on the FP8 arm's operands.
    pub fn swigluFp8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_fp8, a, .{ .pair = true, .fp8 = true }, s);
    }

    /// Opt-in, lossy: 512-row tall `swiglu` on the FP8 arm's operands (16 waves, bit-exact with `swigluFp8`).
    pub fn swigluFp8Tall(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_fp8_tall, a, .{ .pair = true, .fp8 = true, .tall = true }, s);
    }

    /// Opt-in, lossy: fused FP8 SwiGLU + G=128 INT8 quantizer (seg[0].y = q_out int8, seg[1].y = xsc_t fp32).
    pub fn swigluFp8Q128(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_fp8_q128, a, .{ .pair = true, .fp8 = true, .q128 = true }, s);
    }

    /// W4A8 INT8 arm: `gemm` on `quantI8_128`'s G=128 int8 activations (`x`, `xsc`, ldx = k) and column scales (`Seg.c`).
    pub fn gemmI8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.gemm_i8, a, .{ .i8 = true }, s);
    }

    /// W4A8 INT8 arm: `swiglu` on `quantI8_128`'s G=128 int8 activations and column scales (`Seg.c`).
    pub fn swigluI8(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_i8, a, .{ .pair = true, .i8 = true }, s);
    }

    /// W4A8 INT8 per-G128 arm: `gemm` on `quantI8_128`'s activations and per-group weight scales `Seg.c` `[k/128, n]`.
    pub fn gemmI8W128(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.gemm_i8_w128, a, .{ .i8 = true, .w128 = true }, s);
    }

    /// W4A8 INT8 per-G128 arm: `swiglu` on `quantI8_128`'s activations and per-group weight scales `Seg.c` `[k/128, n]`.
    pub fn swigluI8W128(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        return k.with(r, k.swiglu_i8_w128, a, .{ .pair = true, .i8 = true, .w128 = true }, s);
    }

    /// Opt-in, lossy: rows of bf16 `x` (m, ldx) to e4m3 `q` (m, kdim) and fp32 `sc` (m), sc = amax / 448.
    pub fn quantRows(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: c_int, m: c_int, kdim: c_int, q: u64, sc: u64, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        if (m < 1) return error.RowsBelowOne;
        if (kdim < 2 or @rem(kdim, 2) != 0) return error.Fp8RowsOdd;
        if (ldx < kdim) return error.ActivationStride;
        var args: hl.Args = .{};
        try args.add(x);
        try args.add(ldx);
        try args.add(kdim);
        try args.add(q);
        try args.add(sc);
        try go(r, k.quant_rows, .{ .x = @intCast(m) }, .{ .x = @intCast(quant_threads) }, s, &args);
    }

    /// W4A8 INT8 activations: rows of bf16 `x` (m, ldx) to symmetric int8 `q` (m, kdim) and fp32 `xsc_t` (kdim/128, m).
    pub fn quantI8_128(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: c_int, m: c_int, kdim: c_int, q: u64, xsc_t: u64, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        if (m < 1) return error.RowsBelowOne;
        if (kdim < k_i8_group or @rem(kdim, k_i8_group) != 0) return error.I8KNot128;
        if (ldx < kdim or @rem(ldx, 8) != 0) return error.ActivationStride;
        var args: hl.Args = .{};
        try args.add(x);
        try args.add(ldx);
        try args.add(m);
        try args.add(kdim);
        try args.add(q);
        try args.add(xsc_t);
        try go(r, k.quant_i8_128, .{ .x = @intCast(m) }, .{ .x = @intCast(quant_i8_threads) }, s, &args);
    }

    /// `f` (a served symbol, or a contract control built on the same tile) at the launch's geometry, after its rules.
    pub fn with(k: *const Kernels, r: *const runtime.Runtime, f: Function, a: Args, mode: Mode, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        try validate(a, mode);
        var args: hl.Args = .{};
        try args.add(a);
        const block = if (mode.q128 or (mode.i8 and !mode.w128)) q128_threads else if (mode.tall or mode.i8) tall_threads else threads;
        try go(r, f, grid(a, mode), .{ .x = @intCast(block) }, s, &args);
    }

    /// Launches on `s`; the counting stream runs nothing.
    fn go(r: *const runtime.Runtime, f: Function, g: hl.Dim3, b: hl.Dim3, s: abi.Stream, args: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = g, .block = b }, .{ .r = r, .handle = s }, args);
    }
};

fn testArgs(n: []const c_int, m: c_int, k: c_int) Args {
    var a: Args = .{ .x = 1, .seg = undefined, .ldx = k, .m = m, .n = 0, .k = k, .nseg = @intCast(n.len) };
    for (&a.seg, 0..) |*s, i| {
        const w = if (i < n.len) n[i] else 0;
        s.* = .{ .w = 1, .y = 1, .s2 = 1, .ldy = w, .n0 = if (i < n.len) a.n else 0, .n = w };
        a.n += w;
    }
    return a;
}

test "mg_prefill refuses each invalid shape by name" {
    const v = validate;
    try v(testArgs(&.{ 4096, 256, 256, 4096 }, 8192, 6656), .{});
    try v(testArgs(&.{19968}, 1, 19968), .{});
    var a = testArgs(&.{ 128, 256 }, 300, 320);
    a.rec = 1;
    try std.testing.expectError(error.RecordsKNot256, v(a, .{}));
    a.k = 768;
    a.ldx = 768;
    try v(a, .{});
    try std.testing.expectError(error.RowsBelowOne, v(testArgs(&.{128}, 0, 256), .{}));
    try std.testing.expectError(error.KNotSteps, v(testArgs(&.{128}, 1, 48), .{}));
    try std.testing.expectError(error.KNotSteps, v(testArgs(&.{128}, 1, 96), .{ .fp8 = true }));
    try std.testing.expectError(error.SegmentNotTiles, v(testArgs(&.{ 64, 192 }, 1, 256), .{}));
    var bad = testArgs(&.{128}, 1, 256);
    bad.nseg = 5;
    try std.testing.expectError(error.SegmentCount, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.seg[1].n0 = 0;
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.n = 384;
    try std.testing.expectError(error.ColumnsNotTiles, v(testArgs(&.{}, 1, 256), .{}));
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.ldx = 260;
    try std.testing.expectError(error.ActivationStride, v(bad, .{}));
    try std.testing.expectError(error.Fp8Scales, v(testArgs(&.{128}, 1, 256), .{ .fp8 = true }));
}

test "mg_prefill's SwiGLU takes gate and up of equal width, bf16 out" {
    var a = testArgs(&.{ 19968, 19968 }, 8192, 6656);
    for (&a.seg) |*s| s.n0 = 0;
    try validate(a, .{ .pair = true });
    try std.testing.expectEqual(hl.Dim3{ .x = 312, .y = 32 }, grid(a, .{ .pair = true }));
    try std.testing.expectEqual(hl.Dim3{ .x = 312, .y = 16 }, grid(a, exactMode(true, a.m)));
    a.y_f32 = 1;
    try std.testing.expectError(error.PairOutputNotBf16, validate(a, .{ .pair = true }));
    a.y_f32 = 0;
    a.seg[1].n = 128;
    try std.testing.expectError(error.PairNotGateAndUp, validate(a, .{ .pair = true }));
}

test "mg_prefill's grid is a block a 128 columns by 256 rows" {
    const a = testArgs(&.{ 4096, 256, 256, 4096 }, 8191, 6656);
    try std.testing.expectEqual(hl.Dim3{ .x = 68, .y = 32 }, grid(a, .{}));
}

test "mg_prefill's tall block takes whole 512-row launches from 4096 rows, exact arm only" {
    for ([_]c_int{ 1, 512, 3584, 4095, 4097, 4352 }) |m| try std.testing.expect(!exactMode(false, m).tall);
    for ([_]c_int{ 4096, 4608, 8192 }) |m| try std.testing.expect(exactMode(true, m).tall and !exactMode(true, m).fp8);
    var a = testArgs(&.{128}, 4096, 256);
    a.xsc = 1;
    a.seg[0].c = 1;
    try validate(a, .{ .tall = true });
    try std.testing.expectError(error.Fp8Tall, validate(a, .{ .fp8 = true, .tall = true }));
}

test "mg_prefill's default path reaches only the exact symbols; FP8 takes an explicit opt-in" {
    const default: Mode = .{};
    try std.testing.expect(!default.fp8 and !gemm_mode.fp8 and !swiglu_mode.fp8);
    try std.testing.expectEqualStrings("tf_mg_pre_gemm_bf16", symbol(gemm_mode));
    try std.testing.expectEqualStrings("tf_mg_pre_swiglu_bf16", symbol(swiglu_mode));
    for ([_]bool{ false, true }) |pair| {
        try std.testing.expect(std.mem.indexOf(u8, symbol(.{ .pair = pair }), "fp8") == null);
        try std.testing.expect(std.mem.indexOf(u8, symbol(exactMode(pair, tall_from)), "fp8") == null);
        try std.testing.expect(std.mem.indexOf(u8, symbol(.{ .pair = pair, .fp8 = true }), "fp8") != null);
    }
    // function(mode) and load agree field for field, so a launcher's mode is the symbol it runs
    var k: Kernels = undefined;
    k.gemm_bf16.handle = @ptrFromInt(1);
    k.swiglu_bf16.handle = @ptrFromInt(2);
    k.gemm_fp8.handle = @ptrFromInt(3);
    k.swiglu_fp8.handle = @ptrFromInt(4);
    k.swiglu_fp8_tall.handle = @ptrFromInt(11);
    k.swiglu_fp8_q128.handle = @ptrFromInt(12);
    k.gemm_tall.handle = @ptrFromInt(5);
    k.swiglu_tall.handle = @ptrFromInt(6);
    k.gemm_i8.handle = @ptrFromInt(7);
    k.swiglu_i8.handle = @ptrFromInt(8);
    k.gemm_i8_w128.handle = @ptrFromInt(9);
    k.swiglu_i8_w128.handle = @ptrFromInt(10);
    try std.testing.expectEqual(k.gemm_tall.handle, k.function(exactMode(false, tall_from)).handle);
    try std.testing.expectEqual(k.swiglu_tall.handle, k.function(exactMode(true, tall_from)).handle);
    try std.testing.expectEqual(k.gemm_bf16.handle, k.function(gemm_mode).handle);
    try std.testing.expectEqual(k.swiglu_bf16.handle, k.function(swiglu_mode).handle);
    try std.testing.expectEqual(k.gemm_fp8.handle, k.function(.{ .fp8 = true }).handle);
    try std.testing.expectEqual(k.swiglu_fp8.handle, k.function(.{ .pair = true, .fp8 = true }).handle);
    try std.testing.expectEqual(k.swiglu_fp8_tall.handle, k.function(.{ .pair = true, .fp8 = true, .tall = true }).handle);
    try std.testing.expectEqual(k.swiglu_fp8_q128.handle, k.function(.{ .pair = true, .fp8 = true, .q128 = true }).handle);
    var aq = testArgs(&.{ 128, 128 }, 4096, 6656);
    aq.seg[0].n0 = 0;
    aq.seg[1].n0 = 0;
    aq.xsc = 1;
    aq.seg[0].c = 1;
    aq.seg[1].c = 1;
    try validate(aq, .{ .pair = true, .fp8 = true, .q128 = true });
    try std.testing.expectEqual(hl.Dim3{ .x = 1, .y = 8 }, grid(aq, .{ .pair = true, .fp8 = true, .q128 = true }));
    try std.testing.expectError(error.Fp8Q128, validate(aq, .{ .fp8 = true, .q128 = true }));
    try std.testing.expectError(error.Fp8Q128, validate(aq, .{ .pair = true, .fp8 = true, .tall = true, .q128 = true }));
    aq.seg[1].y = 0;
    try std.testing.expectError(error.SegmentOutput, validate(aq, .{ .pair = true, .fp8 = true, .q128 = true }));
    try std.testing.expectEqual(k.gemm_i8.handle, k.function(.{ .i8 = true }).handle);
    try std.testing.expectEqual(k.swiglu_i8.handle, k.function(.{ .pair = true, .i8 = true }).handle);
    try std.testing.expectEqual(k.gemm_i8_w128.handle, k.function(.{ .i8 = true, .w128 = true }).handle);
    try std.testing.expectEqual(k.swiglu_i8_w128.handle, k.function(.{ .pair = true, .i8 = true, .w128 = true }).handle);
    var a8 = testArgs(&.{128}, 4096, 128);
    try std.testing.expectError(error.I8Scales, validate(a8, .{ .i8 = true }));
    a8.xsc = 1;
    a8.seg[0].c = 1;
    try validate(a8, .{ .i8 = true });
    try validate(a8, .{ .i8 = true, .w128 = true });
    try std.testing.expectEqual(hl.Dim3{ .x = 1, .y = 8 }, grid(a8, .{ .i8 = true }));
    try std.testing.expectEqual(hl.Dim3{ .x = 1, .y = 16 }, grid(a8, .{ .i8 = true, .w128 = true }));
    try std.testing.expectError(error.I8Conflict, validate(a8, .{ .w128 = true }));
    try std.testing.expectError(error.I8Conflict, validate(a8, .{ .i8 = true, .fp8 = true }));
    try std.testing.expectError(error.I8Conflict, validate(a8, .{ .i8 = true, .tall = true }));
    a8.k = 64;
    a8.ldx = 64;
    try std.testing.expectError(error.I8KNot128, validate(a8, .{ .i8 = true }));
}
