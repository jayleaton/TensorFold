//! ModelOpt NVFP4 W4A8 FP8 WMMA on gfx12 over load-time records (quant/nvfp4_fp8.hpp).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const wmma = @import("nvfp4_wmma.zig");

const Error = runtime.Error;

pub const block = wmma.block;
pub const most_parts = wmma.most_parts;
pub const Epi = wmma.Epi;
pub const fits = wmma.fits;

/// quant/nvfp4_fp8.hpp's Nv4Fp8Member.
pub const Member = extern struct {
    pack: u64,
    cfold: u64,
    out: u64,
    global: f32,
    n: c_int,
    ldo: c_int,
    tiles: c_int,
};

/// quant/nvfp4_fp8.hpp's Nv4Fp8Args.
pub const Args = extern struct {
    x: u64,
    xsc: u64,
    m: c_int,
    k: c_int,
    members: c_int,
    epi: c_int,
    tiles: c_int,
    softcap: f32 = 0,
    mem: [most_parts]Member,
};

comptime {
    std.debug.assert(@sizeOf(Member) == 40);
    std.debug.assert(@sizeOf(Args) == 200);
}

/// One projection of an FP8 launch: its records, column folds, out (m, ldo), global scale and columns.
pub const Part = struct {
    pack: u64,
    cfold: u64,
    out: u64,
    global: f32,
    n: usize,
    ldo: usize,
};

pub const Kind = enum {
    f16,
    f16_pair,
    f32,
    f32_pair,
    f64,
    f64_w32,
    f64_4w,
    f64_w128,
    f64_w128_16w,
    f64_pair,
    f64_w128_pair,
    f64_w128_16w_pair,
    f32_b144_18w,
    f96,
    f96_pair,
    f96_b144_18w,
    f128_b144_24w,
    f160_b144_10w,
    f192_b144_12w,
    f224_b144_14w,
    f256_b144_16w,
    f128_b96_8w,
    f192_b96_12w,
    f256_b96_16w_rr,
    f128_b112_16w,
    f192_b112_12w,
    f224_b112_14w,
    f256_b112_16w,
    f256_b112_16w_rr,
    f96_w128_12w,
    f96_w128_12w_pair,
    f128,
    f128_w32,
    f128_2x2,
    f128_k256_2x2,
    f128_k256_1x4,
    f128_pair,
    f128_w128,
    f128_w128_16w,
    f128_w128_pair,
    f128_w128_16w_pair,
    f192,
    f192_pair,
    f192_w128,
    f192_w128_pair,
    f256,
    f256_pair,
    f256_w128_16w,
    f256_w128_16w_pair,
    f16_b256,
    f32_b256,
    f64_b256_w32,
    f64_b256,
    f64_b64_8w_b256,
    f64_w128_b256,
    f64_w128_16w_b256,
    f128_b256,
    f128_b256_w64,
    f128_b256_k256,
    f160_b112_10w_b256,
    f192_b112_12w_b256,
    f224_b112_14w_b256,
    f256_b112_16w_b256,
    f128_w128_16w_b256,
};

/// Picks pipelined 128-K A-in-LDS for narrow non-pair M<=32 and BN=128 LUT DTVB for wide projections.
pub fn choose(m: usize, epi: Epi) Kind {
    const pair = epi == .swiglu;
    if (pair) {
        if (m <= 20) return .f64_w128_16w_pair;
        if (m <= 32) return .f128_w128_16w_pair;
        if (m <= 64) return .f64_w128_pair;
        if (m <= 128) return .f128_w128_16w_pair;
        return .f256_w128_16w_pair;
    }
    if (m <= 16) return .f16;
    if (m <= 32) return .f32;
    if (m <= 64) return .f64_w128;
    if (m <= 128) return .f128_w128;
    return .f256_w128_16w;
}

/// Picks row-scaled FP8 WMMA kernel, specializing narrow non-pair projections for exact CU fill.
pub fn chooseForK(m: usize, epi: Epi, tiles: u32, kdim: usize) Kind {
    if (epi != .swiglu) {
        // Full-vocab lm_head (N=202048): f16/f32 hit a ~240 us post-kernel stall; w128 avoids it.
        if (tiles > 8192) {
            if (m <= 32) return .f128_w128_16w;
            if (m <= 128) return .f128_w128;
        }
        // Shortlist head (N=82176): streaming ONE_LOAD 16-wave BN=128 wins at M=17..64.
        if (tiles > 2048 and tiles <= 8192) {
            if (m > 16 and m <= 64) return .f64_w128_16w;
        }
        // qkvg (N=8704): 18-wave BN=144 exact-CU-fill wins at M=17..32.
        if (m > 16 and m <= 32 and tiles > 448 and tiles <= 640) return .f32_b144_18w;
    }
    if (epi != .swiglu and m > 32 and m <= 512) {
        if (tiles <= 384) {
            if (m <= 64) return .f64_w32;
            if (m <= 256) return .f256_b96_16w_rr;
            return .f128_b96_8w;
        }
        if (tiles <= 448) {
            if (m <= 64) return .f64_w32;
            if (kdim <= 8192) {
                if (m <= 224) return .f224_b112_14w;
                if (m <= 256) return .f256_b112_16w;
                return .f256_w128_16w;
            }
            if (m <= 96) return .f256_w128_16w;
            if (m <= 224) return .f224_b112_14w;
            return .f256_b112_16w;
        }
        if (tiles <= 640) {
            if (m <= 96) return .f96_b144_18w;
            if (m <= 160) return .f224_b144_14w;
            if (m <= 192) return .f192_b96_12w;
            if (m <= 224) return .f224_b144_14w;
            return .f256_b144_16w;
        }
    }
    return choose(m, epi);
}

/// Picks row-scaled FP8 WMMA kernel for deep-K projections.
pub fn chooseFor(m: usize, epi: Epi, tiles: u32) Kind {
    return chooseForK(m, epi, tiles, 19968);
}

/// Picks block-256 activation-scaled FP8 WMMA kernel for row count `m` and K dimension `kdim`.
pub fn chooseBlk256For(m: usize, kdim: usize) Kind {
    if (m <= 16) return .f16_b256;
    if (m <= 32) return if (kdim > 8192) .f64_w128_16w_b256 else .f32_b256;
    if (m <= 48) return if (kdim > 8192) .f224_b112_14w_b256 else .f64_w128_16w_b256;
    if (m <= 64) return if (kdim > 8192) .f64_b256_w32 else .f64_b64_8w_b256;
    if (m <= 224) return .f224_b112_14w_b256;
    if (m <= 256) return .f256_b112_16w_b256;
    return if (kdim <= 8192) .f64_b256 else .f256_b112_16w_b256;
}

/// Picks default block-256 activation-scaled FP8 WMMA kernel for deep-K projections.
pub fn chooseBlk256(m: usize) Kind {
    return chooseBlk256For(m, 19968);
}

pub const Kernels = struct {
    fns: std.EnumArray(Kind, Function),
    col_fold_fn: Function,
    quant_x_fn: Function,
    quant_x_blk256_fn: Function,
    /// Only gfx12 builds carry the FP8 WMMA bodies; elsewhere every launch is refused.
    wmma12: bool,

    /// `mod` is quant/nvfp4_fp8.hip's module.
    pub fn load(mod: Module, wmma12: bool) Error!Kernels {
        return .{
            .fns = .init(.{
                .f16 = try mod.function("tf_nv4_f16"),
                .f16_pair = try mod.function("tf_nv4_f16_pair"),
                .f32 = try mod.function("tf_nv4_f32"),
                .f32_pair = try mod.function("tf_nv4_f32_pair"),
                .f64 = try mod.function("tf_nv4_f64"),
                .f64_w32 = try mod.function("tf_nv4_f64_w32"),
                .f64_4w = try mod.function("tf_nv4_f64_4w"),
                .f64_w128 = try mod.function("tf_nv4_f64_w128"),
                .f64_w128_16w = try mod.function("tf_nv4_f64_w128_16w"),
                .f64_pair = try mod.function("tf_nv4_f64_pair"),
                .f64_w128_pair = try mod.function("tf_nv4_f64_w128_pair"),
                .f64_w128_16w_pair = try mod.function("tf_nv4_f64_w128_16w_pair"),
                .f32_b144_18w = try mod.function("tf_nv4_f32_b144_18w"),
                .f96 = try mod.function("tf_nv4_f96"),
                .f96_pair = try mod.function("tf_nv4_f96_pair"),
                .f96_b144_18w = try mod.function("tf_nv4_f96_b144_18w"),
                .f128_b144_24w = try mod.function("tf_nv4_f128_b144_24w"),
                .f160_b144_10w = try mod.function("tf_nv4_f160_b144_10w"),
                .f192_b144_12w = try mod.function("tf_nv4_f192_b144_12w"),
                .f224_b144_14w = try mod.function("tf_nv4_f224_b144_14w"),
                .f256_b144_16w = try mod.function("tf_nv4_f256_b144_16w"),
                .f128_b96_8w = try mod.function("tf_nv4_f128_b96_8w"),
                .f192_b96_12w = try mod.function("tf_nv4_f192_b96_12w"),
                .f256_b96_16w_rr = try mod.function("tf_nv4_f256_b96_16w_rr"),
                .f128_b112_16w = try mod.function("tf_nv4_f128_b112_16w"),
                .f192_b112_12w = try mod.function("tf_nv4_f192_b112_12w"),
                .f224_b112_14w = try mod.function("tf_nv4_f224_b112_14w"),
                .f256_b112_16w = try mod.function("tf_nv4_f256_b112_16w"),
                .f256_b112_16w_rr = try mod.function("tf_nv4_f256_b112_16w_rr"),
                .f96_w128_12w = try mod.function("tf_nv4_f96_w128_12w"),
                .f96_w128_12w_pair = try mod.function("tf_nv4_f96_w128_12w_pair"),
                .f128 = try mod.function("tf_nv4_f128"),
                .f128_w32 = try mod.function("tf_nv4_f128_w32"),
                .f128_2x2 = try mod.function("tf_nv4_f128_2x2"),
                .f128_k256_2x2 = try mod.function("tf_nv4_f128_k256_2x2"),
                .f128_k256_1x4 = try mod.function("tf_nv4_f128_k256_1x4"),
                .f128_pair = try mod.function("tf_nv4_f128_pair"),
                .f128_w128 = try mod.function("tf_nv4_f128_w128"),
                .f128_w128_16w = try mod.function("tf_nv4_f128_w128_16w"),
                .f128_w128_pair = try mod.function("tf_nv4_f128_w128_pair"),
                .f128_w128_16w_pair = try mod.function("tf_nv4_f128_w128_16w_pair"),
                .f192 = try mod.function("tf_nv4_f192"),
                .f192_pair = try mod.function("tf_nv4_f192_pair"),
                .f192_w128 = try mod.function("tf_nv4_f192_w128"),
                .f192_w128_pair = try mod.function("tf_nv4_f192_w128_pair"),
                .f256 = try mod.function("tf_nv4_f256"),
                .f256_pair = try mod.function("tf_nv4_f256_pair"),
                .f256_w128_16w = try mod.function("tf_nv4_f256_w128_16w"),
                .f256_w128_16w_pair = try mod.function("tf_nv4_f256_w128_16w_pair"),
                .f16_b256 = try mod.function("tf_nv4_f16_b256"),
                .f32_b256 = try mod.function("tf_nv4_f32_b256"),
                .f64_b256_w32 = try mod.function("tf_nv4_f64_b256_w32"),
                .f64_b256 = try mod.function("tf_nv4_f64_b256"),
                .f64_b64_8w_b256 = try mod.function("tf_nv4_f64_b64_8w_b256"),
                .f64_w128_b256 = try mod.function("tf_nv4_f64_w128_b256"),
                .f64_w128_16w_b256 = try mod.function("tf_nv4_f64_w128_16w_b256"),
                .f128_b256 = try mod.function("tf_nv4_f128_b256"),
                .f128_b256_w64 = try mod.function("tf_nv4_f128_b256_w64"),
                .f128_b256_k256 = try mod.function("tf_nv4_f128_b256_k256"),
                .f160_b112_10w_b256 = try mod.function("tf_nv4_f160_b112_10w_b256"),
                .f192_b112_12w_b256 = try mod.function("tf_nv4_f192_b112_12w_b256"),
                .f224_b112_14w_b256 = try mod.function("tf_nv4_f224_b112_14w_b256"),
                .f256_b112_16w_b256 = try mod.function("tf_nv4_f256_b112_16w_b256"),
                .f128_w128_16w_b256 = try mod.function("tf_nv4_f128_w128_16w_b256"),
            }),
            .col_fold_fn = try mod.function("tf_nv4_col_fold"),
            .quant_x_fn = try mod.function("tf_nv4_quant_x"),
            .quant_x_blk256_fn = try mod.function("tf_nv4_quant_x_blk256"),
            .wmma12 = wmma12,
        };
    }

    /// Computes per-column power-of-two scale folds into `cfold` (`n * 4` bytes) from packed 2304-byte records.
    pub fn colFold(k: *const Kernels, r: *const runtime.Runtime, pack: u64, n: usize, kdim: usize, cfold: u64, s: abi.Stream) Error!void {
        if (!k.wmma12 or !fits(n, kdim) or n > std.math.maxInt(c_int)) return error.Invalid;
        if (pack % 16 != 0 or cfold % 4 != 0) return error.Invalid;
        var la: hl.Args = .{};
        try la.add(pack);
        try la.add(@as(c_int, @intCast(n)));
        try la.add(@as(c_int, @intCast(kdim)));
        try la.add(cfold);
        try go_(r, k.col_fold_fn, .{ .x = ceilDiv(@intCast(n), 256) }, .{ .x = 256 }, s, &la);
    }

    /// Quantizes BF16 `x` (m, ldx) into tightly packed E4M3 `q` (m, kdim) and f32 row scales `sc` (m).
    pub fn quantX(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: usize, m: usize, kdim: usize, q: u64, sc: u64, s: abi.Stream) Error!void {
        if (!k.wmma12 or m == 0 or m > std.math.maxInt(c_int) or kdim == 0 or kdim % 2 != 0 or ldx < kdim or ldx % 2 != 0) return error.Invalid;
        if (x % 4 != 0 or q % 16 != 0 or sc % 4 != 0) return error.Invalid;
        var la: hl.Args = .{};
        try la.add(x);
        try la.add(@as(c_int, @intCast(ldx)));
        try la.add(@as(c_int, @intCast(kdim)));
        try la.add(q);
        try la.add(sc);
        try go_(r, k.quant_x_fn, .{ .x = @intCast(m) }, .{ .x = 256 }, s, &la);
    }

    /// Quantizes BF16 `x` (m, ldx) into E4M3 `q` (m, kdim) with per-256-K block scales `sc` (m, kdim / 256).
    pub fn quantXBlk256(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: usize, m: usize, kdim: usize, q: u64, sc: u64, s: abi.Stream) Error!void {
        if (!k.wmma12 or m == 0 or m > 65535 or kdim == 0 or kdim % block != 0 or ldx < kdim or ldx % 8 != 0) return error.Invalid;
        if (x % 16 != 0 or q % 16 != 0 or sc % 4 != 0) return error.Invalid;
        var la: hl.Args = .{};
        try la.add(x);
        try la.add(@as(c_int, @intCast(ldx)));
        try la.add(@as(c_int, @intCast(kdim)));
        try la.add(q);
        try la.add(sc);
        try go_(r, k.quant_x_blk256_fn, .{ .x = ceilDiv(@intCast(kdim / block), 2), .y = @intCast(m) }, .{ .x = 64 }, s, &la);
    }

    /// FP8 WMMA product over quantized E4M3 `x` (m, kdim) and packed NVFP4 records with column folds.
    pub fn go(k: *const Kernels, r: *const runtime.Runtime, x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi, s: abi.Stream) Error!void {
        return k.goSoftcap(r, x, xsc, m, kdim, parts, epi, 0, s);
    }

    /// Block-256 activation-scaled FP8 WMMA product (`xsc` has shape `[m, kdim / 256]`, `epi != .swiglu`).
    pub fn goBlk256(k: *const Kernels, r: *const runtime.Runtime, x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi, s: abi.Stream) Error!void {
        if (!k.wmma12 or epi == .swiglu) return error.Invalid;
        const a = try args(x, xsc, m, kdim, parts, epi);
        const tiles: u32 = @intCast(a.tiles);
        const kind = chooseBlk256For(m, kdim);
        var la: hl.Args = .{};
        try la.add(a);
        const g: hl.Dim3 = switch (kind) {
            .f16_b256 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 16) },
            .f32_b256 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 32) },
            .f64_b256_w32 => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 64) },
            .f64_b256, .f64_b64_8w_b256 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 64) },
            .f64_w128_b256, .f64_w128_16w_b256 => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 64) },
            .f128_b256 => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 128) },
            .f128_b256_w64, .f128_b256_k256 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 128) },
            .f160_b112_10w_b256 => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 160) },
            .f192_b112_12w_b256 => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 192) },
            .f224_b112_14w_b256 => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 224) },
            .f256_b112_16w_b256 => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 256) },
            .f128_w128_16w_b256 => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 128) },
            else => unreachable,
        };
        const blk: hl.Dim3 = .{ .x = switch (kind) {
            .f64_b256_w32 => 128,
            .f160_b112_10w_b256 => 320,
            .f192_b112_12w_b256 => 384,
            .f224_b112_14w_b256 => 448,
            .f256_b112_16w_b256, .f128_w128_16w_b256, .f64_w128_16w_b256 => 512,
            else => 256,
        } };
        try go_(r, k.fns.get(kind), g, blk, s, &la);
    }

    /// FP8 WMMA product with optional BF16 tanh softcap (`softcap > 0`) fused into the epilogue.
    pub fn goSoftcap(k: *const Kernels, r: *const runtime.Runtime, x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi, softcap: f32, s: abi.Stream) Error!void {
        if (!k.wmma12) return error.Invalid;
        var a = try args(x, xsc, m, kdim, parts, epi);
        a.softcap = softcap;
        const tiles: u32 = @intCast(a.tiles);
        const kind = chooseForK(m, epi, tiles, kdim);
        var la: hl.Args = .{};
        try la.add(a);
        const g: hl.Dim3 = switch (kind) {
            .f16 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 16) },
            .f16_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 16) },
            .f32 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 32) },
            .f32_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 32) },
            .f64, .f64_4w => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 64) },
            .f64_w32 => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 64) },
            .f64_w128, .f64_w128_16w => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 64) },
            .f64_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 64) },
            .f64_w128_pair, .f64_w128_16w_pair => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 64) },
            .f32_b144_18w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 32) },
            .f96 => .{ .x = ceilDiv(tiles, 8) * ceilDiv(@intCast(m), 96) },
            .f96_pair => .{ .x = ceilDiv(tiles, 4) * ceilDiv(@intCast(m), 96) },
            .f96_b144_18w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 96) },
            .f128_b144_24w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 128) },
            .f160_b144_10w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 160) },
            .f192_b144_12w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 192) },
            .f224_b144_14w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 224) },
            .f256_b144_16w => .{ .x = ceilDiv(tiles, 9), .y = ceilDiv(@intCast(m), 256) },
            .f128_b96_8w => .{ .x = ceilDiv(tiles, 6), .y = ceilDiv(@intCast(m), 128) },
            .f192_b96_12w => .{ .x = ceilDiv(tiles, 6), .y = ceilDiv(@intCast(m), 192) },
            .f256_b96_16w_rr => .{ .x = ceilDiv(tiles, 6), .y = ceilDiv(@intCast(m), 256) },
            .f128_b112_16w => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 128) },
            .f192_b112_12w => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 192) },
            .f224_b112_14w => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 224) },
            .f256_b112_16w, .f256_b112_16w_rr => .{ .x = ceilDiv(tiles, 7), .y = ceilDiv(@intCast(m), 256) },
            .f96_w128_12w => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 96) },
            .f96_w128_12w_pair => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 96) },
            .f128, .f128_2x2, .f128_k256_2x2, .f128_k256_1x4 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 128) },
            .f128_w32 => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 128) },
            .f128_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 128) },
            .f128_w128, .f128_w128_16w => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 128) },
            .f128_w128_pair, .f128_w128_16w_pair => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 128) },
            .f192 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 192) },
            .f192_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 192) },
            .f192_w128 => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 192) },
            .f192_w128_pair => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 192) },
            .f256 => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 256) },
            .f256_pair => .{ .x = ceilDiv(tiles, 2), .y = ceilDiv(@intCast(m), 256) },
            .f256_w128_16w => .{ .x = ceilDiv(tiles, 8), .y = ceilDiv(@intCast(m), 256) },
            .f256_w128_16w_pair => .{ .x = ceilDiv(tiles, 4), .y = ceilDiv(@intCast(m), 256) },
            else => unreachable,
        };
        const blk: hl.Dim3 = .{ .x = switch (kind) {
            .f64_w32, .f64_4w => 128,
            .f160_b144_10w => 320,
            .f96_w128_12w, .f96_w128_12w_pair, .f192_b144_12w, .f192_b96_12w, .f192_b112_12w => 384,
            .f224_b144_14w, .f224_b112_14w => 448,
            .f256_b144_16w, .f256_b96_16w_rr, .f128_b112_16w, .f256_b112_16w, .f256_b112_16w_rr, .f64_w128_16w, .f64_w128_16w_pair, .f128_w128_16w, .f128_w128_16w_pair, .f256_w128_16w, .f256_w128_16w_pair => 512,
            .f32_b144_18w, .f96_b144_18w => 576,
            .f128_b144_24w => 768,
            else => 256,
        } };
        try go_(r, k.fns.get(kind), g, blk, s, &la);
    }

    fn go_(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, blk: hl.Dim3, s: abi.Stream, a: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = blk }, .{ .r = r, .handle = s }, a);
    }
};

pub fn args(x: u64, xsc: u64, m: usize, kdim: usize, parts: []const Part, epi: Epi) Error!Args {
    if (m == 0 or m > std.math.maxInt(c_int) or parts.len == 0 or parts.len > most_parts or x % 16 != 0 or xsc % 4 != 0) return error.Invalid;
    if (epi == .swiglu and (parts.len != 2 or parts[0].n != parts[1].n)) return error.Invalid;
    var a: Args = .{
        .x = x,
        .xsc = xsc,
        .m = @intCast(m),
        .k = @intCast(kdim),
        .members = @intCast(parts.len),
        .epi = @backingInt(epi),
        .tiles = 0,
        .mem = undefined,
    };
    for (&a.mem) |*mem| mem.* = .{ .pack = 0, .cfold = 0, .out = 0, .global = 0, .n = 0, .ldo = 0, .tiles = 0 };
    var total: usize = 0;
    for (parts, 0..) |p, i| {
        if (!fits(p.n, kdim) or p.ldo < p.n or p.pack % 16 != 0 or p.cfold == 0 or p.cfold % 4 != 0) return error.Invalid;
        if (!(epi == .swiglu and i == 1)) total += p.n / 16;
        a.mem[i] = .{
            .pack = p.pack,
            .cfold = p.cfold,
            .out = p.out,
            .global = p.global,
            .n = @intCast(p.n),
            .ldo = @intCast(p.ldo),
            .tiles = @intCast(total),
        };
    }
    a.tiles = @intCast(total);
    return a;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

test "nvfp4_fp8 ABI matches quant/nvfp4_fp8.hpp" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Member));
    try std.testing.expectEqual(@as(usize, 200), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Args, "m"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(Args, "mem"));
}

test "nvfp4_fp8 chooses pipelined A-in-LDS and LUT DTVB across all row counts" {
    try std.testing.expectEqual(Kind.f16, choose(1, .bf16));
    try std.testing.expectEqual(Kind.f64_w128_16w_pair, choose(16, .swiglu));
    try std.testing.expectEqual(Kind.f64_w128_16w_pair, choose(20, .swiglu));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(24, .swiglu));
    try std.testing.expectEqual(Kind.f32, choose(17, .f32));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(32, .swiglu));
    try std.testing.expectEqual(Kind.f64_w128, choose(48, .bf16));
    try std.testing.expectEqual(Kind.f64_w128_pair, choose(48, .swiglu));
    try std.testing.expectEqual(Kind.f64_w128_pair, choose(64, .swiglu));
    try std.testing.expectEqual(Kind.f128_w128, choose(96, .f32));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(80, .swiglu));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(96, .swiglu));
    try std.testing.expectEqual(Kind.f128_w128, choose(128, .bf16));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(112, .swiglu));
    try std.testing.expectEqual(Kind.f128_w128_16w_pair, choose(128, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w, choose(160, .bf16));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(129, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(160, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(192, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(193, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(224, .swiglu));
    try std.testing.expectEqual(Kind.f256_w128_16w, choose(208, .bf16));
    try std.testing.expectEqual(Kind.f256_w128_16w, choose(240, .bf16));
    try std.testing.expectEqual(Kind.f256_w128_16w_pair, choose(256, .swiglu));
    try std.testing.expectEqual(Kind.f64_w32, chooseForK(64, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f256_b96_16w_rr, chooseForK(128, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f256_b96_16w_rr, chooseForK(192, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f256_b96_16w_rr, chooseForK(256, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f128_b96_8w, chooseForK(320, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f256_w128_16w, chooseForK(96, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f224_b112_14w, chooseForK(128, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f224_b112_14w, chooseForK(192, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f224_b112_14w, chooseForK(224, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f256_b112_16w, chooseForK(256, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f224_b112_14w, chooseForK(128, .bf16, 416, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w, chooseForK(192, .bf16, 416, 4096));
    try std.testing.expectEqual(Kind.f256_b112_16w, chooseForK(256, .bf16, 416, 4096));
    try std.testing.expectEqual(Kind.f16, chooseForK(16, .bf16, 384, 6656));
    try std.testing.expectEqual(Kind.f32, chooseForK(32, .bf16, 416, 19968));
    try std.testing.expectEqual(Kind.f16, chooseFor(16, .bf16, 544));
    try std.testing.expectEqual(Kind.f32_b144_18w, chooseFor(32, .bf16, 544));
    try std.testing.expectEqual(Kind.f96_b144_18w, chooseFor(48, .bf16, 544));
    try std.testing.expectEqual(Kind.f96_b144_18w, chooseFor(65, .bf16, 544));
    try std.testing.expectEqual(Kind.f96_b144_18w, chooseFor(80, .bf16, 544));
    try std.testing.expectEqual(Kind.f96_b144_18w, chooseFor(96, .bf16, 544));
    try std.testing.expectEqual(Kind.f224_b144_14w, chooseFor(112, .bf16, 544));
    try std.testing.expectEqual(Kind.f224_b144_14w, chooseFor(128, .bf16, 544));
    try std.testing.expectEqual(Kind.f224_b144_14w, chooseFor(160, .bf16, 544));
    try std.testing.expectEqual(Kind.f192_b96_12w, chooseFor(192, .bf16, 544));
    try std.testing.expectEqual(Kind.f224_b144_14w, chooseFor(193, .bf16, 544));
    try std.testing.expectEqual(Kind.f16, chooseFor(1, .bf16, 5136));
    try std.testing.expectEqual(Kind.f16, chooseFor(15, .bf16, 5136));
    try std.testing.expectEqual(Kind.f64_w128_16w, chooseFor(30, .bf16, 5136));
    try std.testing.expectEqual(Kind.f64_w128_16w, chooseFor(48, .bf16, 5136));
    try std.testing.expectEqual(Kind.f64_w128_16w, chooseFor(64, .bf16, 5136));
    try std.testing.expectEqual(Kind.f128_w128_16w, chooseFor(16, .bf16, 12628));
    try std.testing.expectEqual(Kind.f128_w128_16w, chooseFor(32, .bf16, 12628));
    try std.testing.expectEqual(Kind.f128_w128, chooseFor(64, .bf16, 12628));
    try std.testing.expectEqual(Kind.f128_w128, chooseFor(96, .f32, 12628));
    try std.testing.expectEqual(Kind.f256_b144_16w, chooseFor(256, .bf16, 544));
    try std.testing.expectEqual(Kind.f256_b144_16w, chooseFor(512, .bf16, 544));
    try std.testing.expectEqual(Kind.f256_w128_16w, chooseFor(1024, .bf16, 544));
    try std.testing.expectEqual(Kind.f16_b256, chooseBlk256(16));
    try std.testing.expectEqual(Kind.f64_w128_16w_b256, chooseBlk256(32));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(48));
    try std.testing.expectEqual(Kind.f64_b256_w32, chooseBlk256(64));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(65));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(96));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(128));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(160));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(192));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256(193));
    try std.testing.expectEqual(Kind.f256_b112_16w_b256, chooseBlk256(256));
    try std.testing.expectEqual(Kind.f16_b256, chooseBlk256For(16, 4096));
    try std.testing.expectEqual(Kind.f32_b256, chooseBlk256For(32, 4096));
    try std.testing.expectEqual(Kind.f64_w128_16w_b256, chooseBlk256For(48, 4096));
    try std.testing.expectEqual(Kind.f64_b64_8w_b256, chooseBlk256For(64, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(65, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(96, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(128, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(144, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(160, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(176, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(192, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(193, 4096));
    try std.testing.expectEqual(Kind.f224_b112_14w_b256, chooseBlk256For(224, 4096));
    try std.testing.expectEqual(Kind.f256_b112_16w_b256, chooseBlk256For(256, 4096));
    try std.testing.expectEqual(Kind.f64_b256, chooseBlk256For(2048, 4096));
}

test "nvfp4_fp8 refuses missing column folds and invalid shapes" {
    const p: Part = .{ .pack = 64, .cfold = 64, .out = 64, .global = 1, .n = 202048, .ldo = 202048 };
    const ok = try args(64, 64, 240, 6656, &.{p}, .bf16);
    try std.testing.expectEqual(@as(c_int, 202048 / 16), ok.tiles);
    var no_cf = p;
    no_cf.cfold = 0;
    try std.testing.expectError(error.Invalid, args(64, 64, 64, 6656, &.{no_cf}, .bf16));
    try std.testing.expectError(error.Invalid, args(64, 64, 0, 6656, &.{p}, .bf16));
    try std.testing.expectError(error.Invalid, args(64, 64, 64, 6656, &.{p}, .swiglu));
}
