//! Muse Glimmer 1.5 CUDA kernel records: NVFP4 embedding, prompt attention, fused norms, W4A4 prompt MLP (nvcc 13.0).
const std = @import("std");
const registry = @import("registry.zig");
const R = registry.CudaRecord;

pub const cuda = [_]R{
    .{
        .launch = .{ .name = "muse_glimmer tf_mg_embed_nvfp4", .image = "muse_glimmer", .symbol = "tf_mg_embed_nvfp4", .threads = 256 },
        .usage = .{
            .{ .regs = 31, .static = 0, .bound = 256 },
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 39, .static = 0, .bound = 256 },
            .{ .regs = 39, .static = 0, .bound = 256 },
        },
    },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 39, .static = 128, .bound = 256 }, .{ .regs = 39, .static = 128, .bound = 256 }, .{ .regs = 39, .static = 128, .bound = 256 }, .{ .regs = 39, .static = 128, .bound = 256 }, .{ .regs = 39, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm", .threads = 256, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 230, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_narrow", .threads = 256, .dynamic = 92224, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 198, .static = 0, .bound = 256 }, .{ .regs = 198, .static = 0, .bound = 256 }, .{ .regs = 198, .static = 0, .bound = 256 }, .{ .regs = 198, .static = 0, .bound = 256 }, .{ .regs = 198, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_swiglu", .threads = 256, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 215, .static = 0, .bound = 256 }, .{ .regs = 215, .static = 0, .bound = 256 }, .{ .regs = 215, .static = 0, .bound = 256 }, .{ .regs = 215, .static = 0, .bound = 256 }, .{ .regs = 215, .static = 0, .bound = 256 } } },
    .{
        .launch = .{ .name = "muse_glimmer tf_pattn_gqa_128", .image = "prefill_attention", .symbol = "tf_pattn_gqa_128", .threads = 128, .dynamic = 32768 },
        .usage = .{
            .{ .regs = 219, .static = 0, .bound = 128 },
            .{ .regs = 219, .static = 0, .bound = 128 },
            .{ .regs = 219, .static = 0, .bound = 128 },
            .{ .regs = 252, .static = 0, .bound = 128 },
            .{ .regs = 252, .static = 0, .bound = 128 },
        },
    },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 63, .static = 128, .bound = 256 }, .{ .regs = 63, .static = 128, .bound = 256 }, .{ .regs = 63, .static = 128, .bound = 256 }, .{ .regs = 63, .static = 128, .bound = 256 }, .{ .regs = 63, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2", .threads = 256, .dynamic = 73792, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_narrow", .threads = 256, .dynamic = 80720, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 187, .static = 0, .bound = 256 }, .{ .regs = 187, .static = 0, .bound = 256 }, .{ .regs = 187, .static = 0, .bound = 256 }, .{ .regs = 187, .static = 0, .bound = 256 }, .{ .regs = 187, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu", .threads = 256, .dynamic = 73792, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 208, .static = 0, .bound = 256 }, .{ .regs = 208, .static = 0, .bound = 256 }, .{ .regs = 208, .static = 0, .bound = 256 }, .{ .regs = 208, .static = 0, .bound = 256 }, .{ .regs = 208, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_d16", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_d16", .threads = 128, .dynamic = 27712, .min_sm = 120 }, .usage = .{ .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_d64", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_d64", .threads = 128, .dynamic = 27712, .min_sm = 120 }, .usage = .{ .{ .regs = 100, .static = 0, .bound = 128 }, .{ .regs = 100, .static = 0, .bound = 128 }, .{ .regs = 100, .static = 0, .bound = 128 }, .{ .regs = 100, .static = 0, .bound = 128 }, .{ .regs = 100, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d16", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d16", .threads = 128, .dynamic = 46144, .min_sm = 120 }, .usage = .{ .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d64", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d64", .threads = 256, .dynamic = 36928, .min_sm = 120 }, .usage = .{ .{ .regs = 103, .static = 0, .bound = 256 }, .{ .regs = 103, .static = 0, .bound = 256 }, .{ .regs = 103, .static = 0, .bound = 256 }, .{ .regs = 103, .static = 0, .bound = 256 }, .{ .regs = 103, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d256", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d256", .threads = 256, .dynamic = 92224, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 }, .{ .regs = 216, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_add_rms_quant2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_rms_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_rms_add_rms_quant2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{
        .launch = .{ .name = "muse_glimmer norms tf_rms_add_rms_rows_bf16h_f32w", .image = "norms", .symbol = "tf_rms_add_rms_rows_bf16h_f32w", .threads = 256 },
        .usage = .{
            .{ .regs = 140, .static = 64, .bound = 256 },
            .{ .regs = 140, .static = 64, .bound = 256 },
            .{ .regs = 140, .static = 64, .bound = 256 },
            .{ .regs = 124, .static = 64, .bound = 256 },
            .{ .regs = 124, .static = 64, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer tf_wattn_gqa_128", .image = "window_attention", .symbol = "tf_wattn_gqa_128", .threads = 128, .dynamic = 32768 },
        .usage = .{
            .{ .regs = 255, .static = 0, .bound = 128 },
            .{ .regs = 255, .static = 0, .bound = 128 },
            .{ .regs = 255, .static = 0, .bound = 128 },
            .{ .regs = 245, .static = 0, .bound = 128 },
            .{ .regs = 245, .static = 0, .bound = 128 },
        },
    },
};

test "Muse Glimmer records: each launch fits every SM by its measured record" {
    for (cuda) |r| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
}
