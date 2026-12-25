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
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 }, .{ .regs = 38, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm", .threads = 256, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 222, .static = 0, .bound = 256 }, .{ .regs = 222, .static = 0, .bound = 256 }, .{ .regs = 222, .static = 0, .bound = 256 }, .{ .regs = 222, .static = 0, .bound = 256 }, .{ .regs = 222, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_narrow", .threads = 256, .dynamic = 92224, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 197, .static = 0, .bound = 256 }, .{ .regs = 197, .static = 0, .bound = 256 }, .{ .regs = 197, .static = 0, .bound = 256 }, .{ .regs = 197, .static = 0, .bound = 256 }, .{ .regs = 197, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm_swiglu", .threads = 256, .dynamic = 82992, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 219, .static = 0, .bound = 256 }, .{ .regs = 219, .static = 0, .bound = 256 }, .{ .regs = 219, .static = 0, .bound = 256 }, .{ .regs = 219, .static = 0, .bound = 256 }, .{ .regs = 219, .static = 0, .bound = 256 } } },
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
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 47, .static = 128, .bound = 256 }, .{ .regs = 47, .static = 128, .bound = 256 }, .{ .regs = 47, .static = 128, .bound = 256 }, .{ .regs = 46, .static = 128, .bound = 256 }, .{ .regs = 47, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_quant_row2_amax", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_quant_row2_amax", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 48, .static = 0, .bound = 256 }, .{ .regs = 48, .static = 0, .bound = 256 }, .{ .regs = 48, .static = 0, .bound = 256 }, .{ .regs = 46, .static = 0, .bound = 256 }, .{ .regs = 48, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_narrow", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_narrow", .threads = 256, .dynamic = 80720, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 184, .static = 0, .bound = 256 }, .{ .regs = 184, .static = 0, .bound = 256 }, .{ .regs = 184, .static = 0, .bound = 256 }, .{ .regs = 184, .static = 0, .bound = 256 }, .{ .regs = 184, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_amax", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_amax", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_q2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_q2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_rms_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_rms_add_rms_quant2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_rope_cs", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_rope_cs", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_qkvg_sliding", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_qkvg_sliding", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_qkvg_full", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_qkvg_full", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 }, .{ .regs = 96, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2_swiglu_amax", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2_swiglu_amax", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2_swiglu_q2", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2_swiglu_q2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2_rms_add_rms_quant2", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2_rms_add_rms_quant2", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 }, .{ .regs = 94, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_rope_cs", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_rope_cs", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2_qkvg_sliding", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2_qkvg_sliding", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4_frag tf_mg4_gemm2_qkvg_full", .image = "muse_glimmer_w4a4_frag", .symbol = "tf_mg4_gemm2_qkvg_full", .threads = 288, .dynamic = 41520, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 }, .{ .regs = 95, .static = 0, .bound = 288 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_add_rms_quant2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_rms_add_rms_quant2", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_rms_add_rms_quant2", .threads = 256, .min_sm = 120 }, .usage = .{ .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 }, .{ .regs = 80, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "modelopt_pack tf_pack_fp4_frag", .image = "modelopt_pack", .symbol = "tf_pack_fp4_frag", .threads = 256 }, .usage = .{ .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 15, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_d16", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_d16", .threads = 128, .dynamic = 27712, .min_sm = 120 }, .usage = .{ .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 }, .{ .regs = 68, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_d64", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_d64", .threads = 128, .dynamic = 27712, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d16", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d16", .threads = 128, .dynamic = 46144, .min_sm = 120 }, .usage = .{ .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 88, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d64", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d64", .threads = 256, .dynamic = 36928, .min_sm = 120 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 256 }, .{ .regs = 96, .static = 0, .bound = 256 }, .{ .regs = 96, .static = 0, .bound = 256 }, .{ .regs = 96, .static = 0, .bound = 256 }, .{ .regs = 96, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_w4a4 tf_mg4_gemm2_swiglu_d256", .image = "muse_glimmer_w4a4", .symbol = "tf_mg4_gemm2_swiglu_d256", .threads = 256, .dynamic = 92224, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 202, .static = 0, .bound = 256 }, .{ .regs = 202, .static = 0, .bound = 256 }, .{ .regs = 202, .static = 0, .bound = 256 }, .{ .regs = 202, .static = 0, .bound = 256 }, .{ .regs = 202, .static = 0, .bound = 256 } } },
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
        .launch = .{ .name = "muse_glimmer tf_pattn_gqa_128_gate", .image = "prefill_attention", .symbol = "tf_pattn_gqa_128_gate", .threads = 128, .dynamic = 32768 },
        .usage = .{
            .{ .regs = 250, .static = 0, .bound = 128 },
            .{ .regs = 250, .static = 0, .bound = 128 },
            .{ .regs = 250, .static = 0, .bound = 128 },
            .{ .regs = 250, .static = 0, .bound = 128 },
            .{ .regs = 250, .static = 0, .bound = 128 },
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
    .{
        .launch = .{ .name = "muse_glimmer tf_wattn_gqa_128_gate", .image = "window_attention", .symbol = "tf_wattn_gqa_128_gate", .threads = 128, .dynamic = 32768 },
        .usage = .{
            .{ .regs = 248, .static = 0, .bound = 128 },
            .{ .regs = 248, .static = 0, .bound = 128 },
            .{ .regs = 248, .static = 0, .bound = 128 },
            .{ .regs = 248, .static = 0, .bound = 128 },
            .{ .regs = 248, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_qk_kv_i8_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_qk_kv_i8_wht", .threads = 128 },
        .usage = .{
            .{ .regs = 26, .static = 0, .bound = 128 },
            .{ .regs = 29, .static = 0, .bound = 128 },
            .{ .regs = 29, .static = 0, .bound = 128 },
            .{ .regs = 28, .static = 0, .bound = 128 },
            .{ .regs = 28, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_pattn_gqa_128_i8_wht", .threads = 128, .dynamic = 33792 },
        .usage = .{
            .{ .regs = 255, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_pattn_gqa_128_i8_wht_gate", .image = "muse_glimmer_kv8", .symbol = "tf_mg_pattn_gqa_128_i8_wht_gate", .threads = 128, .dynamic = 33792 },
        .usage = .{
            .{ .regs = 255, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
            .{ .regs = 254, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_attn_chunk_segs_i8", .image = "muse_glimmer_kv8", .symbol = "tf_mg_attn_chunk_segs_i8", .threads = 256 },
        .usage = .{
            .{ .regs = 50, .static = 29440, .bound = 256 },
            .{ .regs = 80, .static = 29440, .bound = 256 },
            .{ .regs = 80, .static = 29440, .bound = 256 },
            .{ .regs = 80, .static = 29440, .bound = 256 },
            .{ .regs = 80, .static = 29440, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_attn_merge_segs_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_attn_merge_segs_wht", .threads = 256 },
        .usage = .{
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
            .{ .regs = 35, .static = 0, .bound = 256 },
            .{ .regs = 35, .static = 0, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_qk_kv_fp8_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_qk_kv_fp8_wht", .threads = 128, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 29, .static = 0, .bound = 128 },
            .{ .regs = 29, .static = 0, .bound = 128 },
            .{ .regs = 29, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_pattn_gqa_128_fp8_wht", .threads = 256, .dynamic = 99344, .opt_in = true, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 234, .static = 0, .bound = 256 },
            .{ .regs = 254, .static = 0, .bound = 256 },
            .{ .regs = 254, .static = 0, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_pattn_gqa_128_fp8_wht_gate", .image = "muse_glimmer_kv8", .symbol = "tf_mg_pattn_gqa_128_fp8_wht_gate", .threads = 256, .dynamic = 99344, .opt_in = true, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 234, .static = 0, .bound = 256 },
            .{ .regs = 254, .static = 0, .bound = 256 },
            .{ .regs = 254, .static = 0, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_attn_chunk_segs_fp8", .image = "muse_glimmer_kv8", .symbol = "tf_mg_attn_chunk_segs_fp8", .threads = 256, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 4, .static = 0, .bound = 256 },
            .{ .regs = 78, .static = 28928, .bound = 256 },
            .{ .regs = 80, .static = 28928, .bound = 256 },
            .{ .regs = 80, .static = 28928, .bound = 256 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_wattn_prep_kv_fp8", .image = "muse_glimmer_kv8", .symbol = "tf_mg_wattn_prep_kv_fp8", .threads = 128, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 45, .static = 8224, .bound = 128 },
            .{ .regs = 54, .static = 8224, .bound = 128 },
            .{ .regs = 54, .static = 8224, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht", .image = "muse_glimmer_kv8", .symbol = "tf_mg_wattn_gqa_128_fp8_wht", .threads = 128, .dynamic = 32800, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 164, .static = 0, .bound = 128 },
            .{ .regs = 167, .static = 0, .bound = 128 },
            .{ .regs = 167, .static = 0, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht_gate", .image = "muse_glimmer_kv8", .symbol = "tf_mg_wattn_gqa_128_fp8_wht_gate", .threads = 128, .dynamic = 32800, .min_sm = 89 },
        .usage = .{
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 4, .static = 0, .bound = 128 },
            .{ .regs = 164, .static = 0, .bound = 128 },
            .{ .regs = 167, .static = 0, .bound = 128 },
            .{ .regs = 167, .static = 0, .bound = 128 },
        },
    },
    .{ .launch = .{ .name = "muse_glimmer_kv8_q2 tf_mg_pattn_gqa_128_fp8_wht_gate_q2", .image = "muse_glimmer_kv8_q2", .symbol = "tf_mg_pattn_gqa_128_fp8_wht_gate_q2", .threads = 256, .dynamic = 99344, .opt_in = true, .min_sm = 120 }, .usage = .{ .{ .regs = 254, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "muse_glimmer_kv8_q2 tf_mg_wattn_gqa_128_fp8_wht_gate_q2", .image = "muse_glimmer_kv8_q2", .symbol = "tf_mg_wattn_gqa_128_fp8_wht_gate_q2", .threads = 128, .dynamic = 32800, .min_sm = 120 }, .usage = .{ .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 } } },
};

test "Muse Glimmer records: each launch fits every SM by its measured record" {
    for (cuda) |r| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
}
