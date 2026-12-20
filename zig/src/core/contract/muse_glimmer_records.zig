//! Muse Glimmer 1.5 CUDA kernel records: NVFP4 embedding lookup (sm_80..sm_121), W4A4 prompt MLP (sm_12xa, nvcc 13.0).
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
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm", .threads = 544, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_narrow", .threads = 544, .dynamic = 92224, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_swiglu", .threads = 544, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 43, .static = 128, .bound = 256 }, .{ .regs = 43, .static = 128, .bound = 256 }, .{ .regs = 43, .static = 128, .bound = 256 }, .{ .regs = 43, .static = 128, .bound = 256 }, .{ .regs = 43, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_narrow", .threads = 544, .dynamic = 80720, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 }, .{ .regs = 96, .static = 0, .bound = 544 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_add_rms_quant2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 79, .static = 128, .bound = 256 }, .{ .regs = 79, .static = 128, .bound = 256 }, .{ .regs = 79, .static = 128, .bound = 256 }, .{ .regs = 79, .static = 128, .bound = 256 }, .{ .regs = 79, .static = 128, .bound = 256 } } },
};

test "Muse Glimmer records: each launch fits every SM by its measured record" {
    for (cuda) |r| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
}
