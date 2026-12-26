//! Gate 5's records of Muse Glimmer's NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hip), served on gfx12 only.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;
const off: U = .{ .vgprs = 0, .served = false };

/// A launch and its gfx1201 (VGPRs, SGPRs, static LDS bytes, bound); the other chips keep empty bodies.
fn launch(comptime symbol: []const u8, threads: u32, u: [4]u32) Record {
    const l: limits.HipLaunch = .{ .name = "mg_prefill " ++ symbol, .symbol = symbol, .image = "mg_prefill", .threads = threads };
    return .{ .launch = l, .usage = .{ off, off, off, .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .bound = u[3] } } };
}

pub const records = [_]Record{
    // 256 x 128 outputs a 256-thread block, <=192 VGPRs, conflict-free LDS (32 KiB BF16 / 16 KiB FP8), 2 WG/CU
    launch("tf_mg_pre_gemm_bf16", 256, .{ 192, 31, 32768, 256 }),
    launch("tf_mg_pre_swiglu_bf16", 256, .{ 192, 40, 32768, 256 }),
    // the exact arm's 512 rows on 16 waves, a block a WGP
    launch("tf_mg_pre_gemm_bf16_tall", 512, .{ 189, 28, 32768, 512 }),
    launch("tf_mg_pre_swiglu_bf16_tall", 512, .{ 192, 40, 32768, 512 }),
    launch("tf_mg_pre_gemm_fp8", 256, .{ 187, 30, 16384, 256 }),
    launch("tf_mg_pre_swiglu_fp8", 256, .{ 191, 42, 16384, 256 }),
    launch("tf_mg_pre_swiglu_fp8_tall", 512, .{ 191, 47, 16384, 512 }),
    launch("tf_mg_pre_swiglu_fp8_q128", 1024, .{ 192, 58, 32768, 1024 }),
    // the FP8 arm's activations: a 256-thread block a row, eight wave maxima in LDS
    launch("tf_mg_pre_quant_rows", 256, .{ 10, 16, 32, 256 }),
    // the W4A8 INT8 arm: 512 x 128 on 32 waves (16x2, 16 KiB LDS) for !w128, 256 x 128 on 16 waves (20 KiB LDS) for w128
    launch("tf_mg_pre_gemm_i8", 1024, .{ 191, 44, 16384, 1024 }),
    launch("tf_mg_pre_swiglu_i8", 1024, .{ 191, 53, 16384, 1024 }),
    launch("tf_mg_pre_gemm_i8_w128", 512, .{ 191, 45, 20480, 512 }),
    launch("tf_mg_pre_swiglu_i8_w128", 512, .{ 191, 65, 20480, 512 }),
    launch("tf_mg_pre_quant_i8_128", 512, .{ 25, 22, 0, 512 }),
};
