//! Muse Glimmer 1.5 W4A4 CUDA launches (muse_glimmer_w4a4.cu): quant, one- and two-term Pair2 GEMMs, fused norms, fused QKVG.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
    return goDep(f, s, grid, block, smem, a, false);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// go() as a dependent launch when `pdl`: the kernel waits on its predecessor itself (griddepcontrol.wait).
pub fn goDep(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

/// 2-CTA cluster-locked launch (`__cluster_dims__(2, 1, 1)`), with optional PDL.
pub fn goCl2(f: Function, s: Stream, gx: usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(gx) }, .block = .{ .x = @intCast(block) }, .shared = smem, .cluster = .{ .x = 2 }, .pdl = pdl }, s, a);
}

/// TF_MG_DOWN4: prompt down on W4A16, one-term per-token or two-term (hi + lo) W4A4 rows (default with MLP4 two).
pub const Down4 = enum(u32) { off, one, two };

/// muse_glimmer_w4a4.cu: the prompt MLP as trained, NVFP4 rows x NVFP4 weights on the block-scaled FP4 mma.
pub const W4a4 = struct {
    mod: cuda.Module,
    silu_lut: cuda.DeviceBuffer,
    quant: Function,
    quant_row: Function,
    quant_row_amax: Function,
    gemm: Function,
    gemm_narrow: Function,
    gemm_swiglu: Function,
    gemm_p1: Function,
    gemm_p1_fsk: Function,
    gemm_p1_ks2: Function,
    gemm_p1_ks2_fsk: Function,
    gemm_p1_ks2_pers_cl: Function,
    gemm_swiglu_p1_ks2_amax: Function,
    gemm_p1_topk16: Function,
    gemm_p1_topk16_cl: Function,
    gemm_p1_topk16_ks2: Function,
    gemm_p1_topk16_ks2_cl: Function,
    gemm2_d16_topk16: Function,
    topk16_merge: Function,
    gemm_swiglu_p1: Function,
    gemm_swiglu_p1_d64_amax: Function,
    gemm_swiglu_p1_d64_amax_cl: Function,
    gemm_swiglu_p1_d128_amax_cl: Function,
    draft_conv_quant1: Function,
    draft_conv_add_norm_quant1: Function,
    draft_tail_dual_norm_quant1: Function,
    draft_conv_quant2: Function,
    draft_conv_add_norm_quant2: Function,
    draft_tail_dual_norm_quant2: Function,
    quant_row2: Function,
    quant_row2_amax: Function,
    gemm2: Function,
    gemm2_narrow: Function,
    gemm_swiglu_decode: Function,
    gemm2_swiglu: Function,
    gemm2_swiglu_amax: Function,
    gemm2_swiglu_q2: Function,
    gemm2_rms_add_rms_quant2: Function,
    rope_cs: Function,
    gemm2_qkvg_sliding: Function,
    gemm2_qkvg_full: Function,
    gemm2_swiglu_d16: Function,
    gemm2_swiglu_d16_q2: Function,
    gemm2_swiglu_d64: Function,
    gemm2_swiglu_d64_amax: Function,
    gemm2_swiglu_d64_q2: Function,
    gemm2_swiglu_d64_q2_pers: Function,
    gemm2_swiglu_d64_q2_cl: Function,
    gemm2_swiglu_d96_q2: Function,
    gemm2_swiglu_d256: Function,
    gemm2_d16: Function,
    gemm2_d64: Function,
    gemm2_d64w: Function,
    gemm2_ks2_pers_cl: Function,
    gemm2_d64_pers_sc: Function,
    gemm2_d64_pers_cl_sc: Function,
    gemm2_d128_n64_ks2: Function,
    gemm2_d96: Function,
    gemm2_d96_sc: Function,
    gemm2_sc: Function,
    gemm2_ks2: Function,
    gemm2_d192_n192: Function,
    gate_quant2_head128: Function,
    gemm2_head128_s3: Function,
    gemm2_head128_s4: Function,
    gemm2_head128_n192: Function,
    gemm2_head128_16_fsk: Function,
    gemm2_head128_64_fsk: Function,
    gemm2_head128_128_fsk: Function,
    gemm2_head128_96_fsk: Function,
    gemm2_head128_192_fsk: Function,
    gemm2_d16_fsk: Function,
    gemm2_d64_fsk: Function,
    gemm2_d64_fsk_cl: Function,
    gemm2_fsk: Function,
    fixup_fsk: Function,
    gemm2_argmax_sc: Function,
    gemm2_argmax_sc_d64: Function,
    gemm2_argmax_sc_d64_cl: Function,
    gemm2_argmax_sc_d96: Function,
    gemm2_argmax_sc_p2_cl: Function,
    argmax_merge: Function,
    add_rms_quant2: Function,
    rms_add_rms_quant2: Function,
    rms_add_rms_quant2_fsk: Function,
    sm_count: usize,

    /// Activation scales: the package's static input_scale, or the QAT recipe's per-token 2688 / row amax.
    pub const Scales = enum { static, token };
    pub const bm = 128;
    pub const threads = 256;
    pub const threads2 = 288;
    /// Row tiles a band of the raster, so a wave of tiles shares its weight and row loads in L2.
    pub const band = 8;
    /// Down takes 192-column tiles up to this many row tiles, where they fill the waves better than 256.
    const narrow_rows_t = 8;
    /// muse_glimmer_w4a4.cu stages of 2 steps: 128 rows (32 + 4 B), `tiles` weight tiles (2048 + 256 B), 2 mbarriers.
    fn shared(stages: u32, tiles: u32) u32 {
        return stages * 2 * (bm * 32 + bm * 4 + tiles * (2048 + 256)) + stages * 16;
    }
    /// Wide (gate|up, down) and Narrow (down at few row tiles).
    pub const smem: u32 = shared(3, 4);
    pub const smem_narrow: u32 = shared(4, 3);
    /// One-term per-token rows, Pair1 (5-stage) / Pair1Swi (4-stage) (2 blocks/SM, 128-col tile) and Pair1Topk.
    pub const smem_p1: u32 = 5 * (bm * 32 + bm * 4 + 2 * (2048 + 256)) + 5 * 16;
    pub const smem_p1_swi: u32 = 4 * (bm * 32 + bm * 4 + 2 * (2048 + 256)) + 4 * 16;
    pub const smem_p1_ks2: u32 = 5 * 2 * (bm * 32 + bm * 4 + 2 * (2048 + 256)) + 5 * 16;
    pub const smem_p1_ks2_pers: u32 = smem_p1_ks2 + 16;
    pub const smem_p1_topk: u32 = 48640;
    pub const smem_p1_topk_ks2: u32 = 96256;
    pub const smem_p1_topk_ks2_cl: u32 = 96272;
    pub const smem2_d16_topk16: u32 = 75312;
    pub const smem_p1_d64_amax: u32 = 97920;
    pub const smem_p1_d128_amax: u32 = 94304;
    /// Two-term rows, stages of `ks` steps: 2 x `bm_t` rows (36 B/row), `tiles` weights (2304 B), 2 mbarriers.
    fn shared2BM(bm_t: u32, stages: u32, ks: u32, tiles: u32) u32 {
        return stages * ks * (2 * (bm_t * 32 + bm_t * 4) + tiles * (2048 + 256)) + stages * 16;
    }
    /// Pair2 (2 blocks/SM, 128-col tile) and Narrow2: projections on two-term rows.
    pub const smem2: u32 = shared2BM(bm, 3, 1, 2);
    pub const smem2_narrow: u32 = shared2BM(bm, 5, 1, 3);
    /// Decode and verify tiles for 1 to 256 rows: the same bits as Pair2 and Narrow2.
    pub const smem2_d16: u32 = shared2BM(16, 4, 2, 2);
    pub const smem2_d64: u32 = shared2BM(64, 5, 1, 2);
    pub const smem2_d64_pers: u32 = shared2BM(64, 5, 2, 2);
    pub const smem2_d64_pers_cl: u32 = smem2_d64_pers + 16;
    pub const smem2_d64_swi_cl: u32 = smem2_d64_pers_cl + 64 * 2 * 4 * 9;
    pub const smem2_d64_swi_q2: u32 = smem2_d64_swi_cl + 1024;
    pub const smem2_d64_fsk_cl: u32 = shared2BM(64, 4, 1, 2);
    pub const smem2_d96: u32 = shared2BM(96, 4, 2, 2);
    pub const smem2_d96_pers: u32 = smem2_d96 + 16;
    pub const smem2_d96_swi: u32 = smem2_d96_pers + 96 * 2 * 4 * 9 + 1024;
    pub const smem2_lm64_argmax: u32 = 95216;
    pub const smem2_lm96_argmax: u32 = 96672;
    pub const smem2_lm128_argmax: u32 = 88912;
    pub const smem2_d128_n64_ks2: u32 = shared2BM(128, 4, 2, 1);
    pub const smem2_ks2: u32 = shared2BM(128, 3, 2, 2);
    pub const smem2_ks2_pers: u32 = smem2_ks2 + 16;
    pub const smem2_d192_n192: u32 = shared2BM(192, 4, 1, 3);
    pub const smem2_d256: u32 = shared2BM(256, 4, 1, 2);
    pub const smem2_d16n: u32 = shared2BM(16, 4, 2, 1);
    pub const smem2_d64n: u32 = shared2BM(64, 4, 1, 1);
    pub const smem2_h64s3: u32 = shared2BM(64, 3, 1, 2);
    pub const smem2_h64s4: u32 = shared2BM(64, 4, 1, 2);
    pub const smem2_h128n192: u32 = shared2BM(128, 3, 1, 3);
    pub const smem2_h16_64: u32 = shared2BM(16, 4, 2, 1);
    pub const smem2_h64_64: u32 = shared2BM(64, 3, 2, 1);
    pub const smem2_h128_64: u32 = shared2BM(128, 4, 1, 1);
    pub const smem2_h96_128: u32 = shared2BM(96, 4, 2, 2);
    pub const smem2_h192_64: u32 = shared2BM(192, 5, 1, 1);
    /// Decode gate|up: 128-column tiles (64 SwiGLU features), three stages.
    pub const smem_decode: u32 = shared(3, 2);

    /// Load the default muse_glimmer_w4a4 image.
    pub fn load(d: *const cuda.Driver) !W4a4 {
        return loadImage(d, cuda.kernels.muse_glimmer_w4a4);
    }

    pub fn loadImage(d: *const cuda.Driver, image: []const u8) !W4a4 {
        var dev: cuda.abi.Device = undefined;
        var sms: c_int = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        var silu_lut = try cuda.DeviceBuffer.alloc(d, 65536 * 4);
        errdefer silu_lut.free();
        const init_silu = try mod.function("tf_mg4_init_silu_lut");
        var ia: Args = .{};
        ia.add(silu_lut.ptr);
        const init_s = Stream.borrowed(d, null);
        try go(init_silu, init_s, .{ 256, 1, 1 }, 256, 0, &ia);
        try init_s.synchronize();
        const q: W4a4 = .{
            .mod = mod,
            .silu_lut = silu_lut,
            .quant = try mod.function("tf_mg4_quant"),
            .quant_row = try mod.function("tf_mg4_quant_row"),
            .quant_row_amax = try mod.function("tf_mg4_quant_row_amax"),
            .gemm = try mod.function("tf_mg4_gemm"),
            .gemm_narrow = try mod.function("tf_mg4_gemm_narrow"),
            .gemm_swiglu = try mod.function("tf_mg4_gemm_swiglu"),
            .gemm_p1 = try mod.function("tf_mg4_gemm_p1"),
            .gemm_p1_fsk = try mod.function("tf_mg4_gemm_p1_fsk"),
            .gemm_p1_ks2 = try mod.function("tf_mg4_gemm_p1_ks2"),
            .gemm_p1_ks2_fsk = try mod.function("tf_mg4_gemm_p1_ks2_fsk"),
            .gemm_p1_ks2_pers_cl = try mod.function("tf_mg4_gemm_p1_ks2_pers_cl"),
            .gemm_swiglu_p1_ks2_amax = try mod.function("tf_mg4_gemm_swiglu_p1_ks2_amax"),
            .gemm_p1_topk16 = try mod.function("tf_mg4_gemm_p1_topk16"),
            .gemm_p1_topk16_cl = try mod.function("tf_mg4_gemm_p1_topk16_cl"),
            .gemm_p1_topk16_ks2 = try mod.function("tf_mg4_gemm_p1_topk16_ks2"),
            .gemm_p1_topk16_ks2_cl = try mod.function("tf_mg4_gemm_p1_topk16_ks2_cl"),
            .gemm2_d16_topk16 = try mod.function("tf_mg4_gemm2_d16_topk16"),
            .topk16_merge = try mod.function("tf_mg4_topk16_merge"),
            .gemm_swiglu_p1 = try mod.function("tf_mg4_gemm_swiglu_p1"),
            .gemm_swiglu_p1_d64_amax = try mod.function("tf_mg4_gemm_swiglu_p1_d64_amax"),
            .gemm_swiglu_p1_d64_amax_cl = try mod.function("tf_mg4_gemm_swiglu_p1_d64_amax_cl"),
            .gemm_swiglu_p1_d128_amax_cl = try mod.function("tf_mg4_gemm_swiglu_p1_d128_amax_cl"),
            .draft_conv_quant1 = try mod.function("tf_mg4_draft_conv_quant1"),
            .draft_conv_add_norm_quant1 = try mod.function("tf_mg4_draft_conv_add_norm_quant1"),
            .draft_tail_dual_norm_quant1 = try mod.function("tf_mg4_draft_tail_dual_norm_quant1"),
            .draft_conv_quant2 = try mod.function("tf_mg4_draft_conv_quant2"),
            .draft_conv_add_norm_quant2 = try mod.function("tf_mg4_draft_conv_add_norm_quant2"),
            .draft_tail_dual_norm_quant2 = try mod.function("tf_mg4_draft_tail_dual_norm_quant2"),
            .quant_row2 = try mod.function("tf_mg4_quant_row2"),
            .quant_row2_amax = try mod.function("tf_mg4_quant_row2_amax"),
            .gemm2 = try mod.function("tf_mg4_gemm2"),
            .gemm2_narrow = try mod.function("tf_mg4_gemm2_narrow"),
            .gemm_swiglu_decode = try mod.function("tf_mg4_gemm_swiglu_decode"),
            .gemm2_swiglu = try mod.function("tf_mg4_gemm2_swiglu"),
            .gemm2_swiglu_amax = try mod.function("tf_mg4_gemm2_swiglu_amax"),
            .gemm2_swiglu_q2 = try mod.function("tf_mg4_gemm2_swiglu_q2"),
            .gemm2_rms_add_rms_quant2 = try mod.function("tf_mg4_gemm2_rms_add_rms_quant2"),
            .rope_cs = try mod.function("tf_mg4_rope_cs"),
            .gemm2_qkvg_sliding = try mod.function("tf_mg4_gemm2_qkvg_sliding"),
            .gemm2_qkvg_full = try mod.function("tf_mg4_gemm2_qkvg_full"),
            .gemm2_swiglu_d16 = try mod.function("tf_mg4_gemm2_swiglu_d16"),
            .gemm2_swiglu_d16_q2 = try mod.function("tf_mg4_gemm2_swiglu_d16_q2"),
            .gemm2_swiglu_d64 = try mod.function("tf_mg4_gemm2_swiglu_d64"),
            .gemm2_swiglu_d64_amax = try mod.function("tf_mg4_gemm2_swiglu_d64_amax"),
            .gemm2_swiglu_d64_q2 = try mod.function("tf_mg4_gemm2_swiglu_d64_q2"),
            .gemm2_swiglu_d64_q2_pers = try mod.function("tf_mg4_gemm2_swiglu_d64_q2_pers"),
            .gemm2_swiglu_d64_q2_cl = try mod.function("tf_mg4_gemm2_swiglu_d64_q2_cl"),
            .gemm2_swiglu_d96_q2 = try mod.function("tf_mg4_gemm2_swiglu_d96_q2"),
            .gemm2_swiglu_d256 = try mod.function("tf_mg4_gemm2_swiglu_d256"),
            .gemm2_d16 = try mod.function("tf_mg4_gemm2_d16"),
            .gemm2_d64 = try mod.function("tf_mg4_gemm2_d64"),
            .gemm2_d64w = try mod.function("tf_mg4_gemm2_d64w"),
            .gemm2_ks2_pers_cl = try mod.function("tf_mg4_gemm2_ks2_pers_cl"),
            .gemm2_d64_pers_sc = try mod.function("tf_mg4_gemm2_d64_pers_sc"),
            .gemm2_d64_pers_cl_sc = try mod.function("tf_mg4_gemm2_d64_pers_cl_sc"),
            .gemm2_d128_n64_ks2 = try mod.function("tf_mg4_gemm2_d128_n64_ks2"),
            .gemm2_d96 = try mod.function("tf_mg4_gemm2_d96"),
            .gemm2_d96_sc = try mod.function("tf_mg4_gemm2_d96_sc"),
            .gemm2_sc = try mod.function("tf_mg4_gemm2_sc"),
            .gemm2_ks2 = try mod.function("tf_mg4_gemm2_ks2"),
            .gemm2_d192_n192 = try mod.function("tf_mg4_gemm2_d192_n192"),
            .gate_quant2_head128 = try mod.function("tf_mg4_gate_quant2_head128"),
            .gemm2_head128_s3 = try mod.function("tf_mg4_gemm2_head128_s3"),
            .gemm2_head128_s4 = try mod.function("tf_mg4_gemm2_head128_s4"),
            .gemm2_head128_n192 = try mod.function("tf_mg4_gemm2_head128_n192"),
            .gemm2_head128_16_fsk = try mod.function("tf_mg4_gemm2_head128_16_fsk"),
            .gemm2_head128_64_fsk = try mod.function("tf_mg4_gemm2_head128_64_fsk"),
            .gemm2_head128_128_fsk = try mod.function("tf_mg4_gemm2_head128_128_fsk"),
            .gemm2_head128_96_fsk = try mod.function("tf_mg4_gemm2_head128_96_fsk"),
            .gemm2_head128_192_fsk = try mod.function("tf_mg4_gemm2_head128_192_fsk"),
            .gemm2_d16_fsk = try mod.function("tf_mg4_gemm2_d16_fsk"),
            .gemm2_d64_fsk = try mod.function("tf_mg4_gemm2_d64_fsk"),
            .gemm2_d64_fsk_cl = try mod.function("tf_mg4_gemm2_d64_fsk_cl"),
            .gemm2_fsk = try mod.function("tf_mg4_gemm2_fsk"),
            .fixup_fsk = try mod.function("tf_mg4_fixup_fsk"),
            .gemm2_argmax_sc = try mod.function("tf_mg4_gemm2_argmax_sc"),
            .gemm2_argmax_sc_d64 = try mod.function("tf_mg4_gemm2_argmax_sc_d64"),
            .gemm2_argmax_sc_d64_cl = try mod.function("tf_mg4_gemm2_argmax_sc_d64_cl"),
            .gemm2_argmax_sc_d96 = try mod.function("tf_mg4_gemm2_argmax_sc_d96"),
            .gemm2_argmax_sc_p2_cl = try mod.function("tf_mg4_gemm2_argmax_sc_p2_cl"),
            .argmax_merge = try mod.function("tf_mg4_argmax_merge"),
            .add_rms_quant2 = try mod.function("tf_mg4_add_rms_quant2"),
            .rms_add_rms_quant2 = try mod.function("tf_mg4_rms_add_rms_quant2"),
            .rms_add_rms_quant2_fsk = try mod.function("tf_mg4_rms_add_rms_quant2_fsk"),
            .sm_count = if (sms > 0) @intCast(sms) else 1,
        };
        for ([_]struct { Function, u32 }{
            .{ q.gemm, smem },                                 .{ q.gemm_narrow, smem_narrow },                     .{ q.gemm_swiglu, smem },
            .{ q.gemm_p1, smem_p1 },                           .{ q.gemm_p1_fsk, smem_p1 },                         .{ q.gemm_p1_ks2, smem_p1_ks2 },
            .{ q.gemm_p1_ks2_fsk, smem_p1_ks2 },               .{ q.gemm_p1_ks2_pers_cl, smem_p1_ks2_pers },        .{ q.gemm_swiglu_p1_ks2_amax, smem_p1_ks2 },
            .{ q.gemm_p1_topk16, smem_p1_topk },               .{ q.gemm_p1_topk16_cl, smem_p1_topk },              .{ q.gemm_p1_topk16_ks2, smem_p1_topk_ks2 },
            .{ q.gemm_p1_topk16_ks2_cl, smem_p1_topk_ks2_cl }, .{ q.gemm2_d16_topk16, smem2_d16_topk16 },           .{ q.gemm_swiglu_p1, smem_p1_swi },
            .{ q.gemm_swiglu_p1_d64_amax, smem_p1_d64_amax },  .{ q.gemm_swiglu_p1_d64_amax_cl, smem_p1_d64_amax }, .{ q.gemm_swiglu_p1_d128_amax_cl, smem_p1_d128_amax },
            .{ q.gemm2, smem2 },                               .{ q.gemm2_narrow, smem2_narrow },                   .{ q.gemm_swiglu_decode, smem_decode },
            .{ q.gemm2_swiglu, smem2 },                        .{ q.gemm2_swiglu_amax, smem2 },                     .{ q.gemm2_swiglu_q2, smem2 },
            .{ q.gemm2_rms_add_rms_quant2, smem2 },            .{ q.gemm2_qkvg_sliding, smem2 },                    .{ q.gemm2_qkvg_full, smem2 },
            .{ q.gemm2_swiglu_d16, smem2_d16 },                .{ q.gemm2_swiglu_d16_q2, smem2_d16 },               .{ q.gemm2_swiglu_d64, smem2_d64 },
            .{ q.gemm2_swiglu_d64_amax, smem2_d64 },           .{ q.gemm2_swiglu_d64_q2, smem2_d64 },               .{ q.gemm2_swiglu_d64_q2_pers, smem2_d64_swi_q2 },
            .{ q.gemm2_swiglu_d64_q2_cl, smem2_d64_swi_cl },   .{ q.gemm2_swiglu_d96_q2, smem2_d96_swi },           .{ q.gemm2_swiglu_d256, smem2_d256 },
            .{ q.gemm2_d16, smem2_d16n },                      .{ q.gemm2_d64, smem2_d64n },                        .{ q.gemm2_d64w, smem2_d64 },
            .{ q.gemm2_ks2_pers_cl, smem2_ks2_pers },          .{ q.gemm2_d64_pers_sc, smem2_d64_pers_cl },         .{ q.gemm2_d64_pers_cl_sc, smem2_d64_pers_cl },
            .{ q.gemm2_d128_n64_ks2, smem2_d128_n64_ks2 },     .{ q.gemm2_d96, smem2_d96_pers },                    .{ q.gemm2_d96_sc, smem2_d96 },
            .{ q.gemm2_sc, smem2 },                            .{ q.gemm2_ks2, smem2_ks2 },                         .{ q.gemm2_d192_n192, smem2_d192_n192 },
            .{ q.gemm2_head128_s3, smem2_h64s3 },              .{ q.gemm2_head128_s4, smem2_h64s4 },                .{ q.gemm2_head128_n192, smem2_h128n192 },
            .{ q.gemm2_head128_16_fsk, smem2_h16_64 },         .{ q.gemm2_head128_64_fsk, smem2_h64_64 },           .{ q.gemm2_head128_128_fsk, smem2_h128_64 },
            .{ q.gemm2_head128_96_fsk, smem2_h96_128 },        .{ q.gemm2_head128_192_fsk, smem2_h192_64 },         .{ q.gemm2_d16_fsk, smem2_d16n },
            .{ q.gemm2_d64_fsk, smem2_d64n },                  .{ q.gemm2_d64_fsk_cl, smem2_d64_fsk_cl },           .{ q.gemm2_fsk, smem2 },
            .{ q.gemm2_argmax_sc, smem2 },                     .{ q.gemm2_argmax_sc_d64, smem2_lm64_argmax },       .{ q.gemm2_argmax_sc_d64_cl, smem2_lm64_argmax },
            .{ q.gemm2_argmax_sc_d96, smem2_lm96_argmax },     .{ q.gemm2_argmax_sc_p2_cl, smem2_lm128_argmax },
        }) |entry| try entry[0].allowDynamicShared(entry[1]);
        return q;
    }

    pub fn unload(q: *W4a4) void {
        q.silu_lut.free();
        q.mod.unload();
    }

    /// Whether the MLP weights take this path: NVFP4 with input scales, 128-input stages, 128-feature tiles.
    pub fn eligible(gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, down: cuda.qmmf.Weight) bool {
        return gate.mode == .fp4 and up.mode == .fp4 and down.mode == .fp4 and gate.act > 0 and up.act == gate.act and
            down.act > 0 and gate.n == up.n and gate.k == up.k and gate.k % 128 == 0 and down.k == gate.n and
            down.k % 128 == 0 and gate.n % 128 == 0 and down.n % 64 == 0;
    }

    /// Whether `w` takes two-term rows: NVFP4 qmm.pack, 64-input steps, 64-feature tiles.
    pub fn eligible2(w: cuda.qmmf.Weight) bool {
        return w.mode == .fp4 and w.k % 64 == 0 and w.n % 64 == 0;
    }

    /// Whether `w` takes per-head (128-col) two-term rows (o_proj): NVFP4, 128-input heads, 64-feature tiles.
    pub fn eligibleHead2(w: cuda.qmmf.Weight) bool {
        return w.mode == .fp4 and w.k % 128 == 0 and w.n % 64 == 0;
    }

    pub const head2 = @import("w4a4_head2.zig");

    /// Fused output gate (when gate != 0) + per-head 128-col two-term W4A4 o_proj; bit-exact across row counts.
    pub fn oHead2(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, rows: usize) !void {
        return head2.oHead2(q, s, att, gate, gate_ld, w, codes, sf, inv_head, out, rows);
    }

    /// Per-head 128-col two-term W4A4 o_proj with Fixed-Zone Split-K (z_col=6144, splits=8) when `partials != 0`.
    pub fn oHead2Sk(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, partials: u64, rows: usize) !void {
        _ = try head2.oHead2SkDefer(q, s, att, gate, gate_ld, w, codes, sf, inv_head, out, partials, rows, false);
    }

    /// oHead2Sk that skips fixup_fsk when `defer_fixup` holds (rows <= 256) and returns the pending FSK slice.
    pub fn oHead2SkDefer(q: *const W4a4, s: Stream, att: u64, gate: u64, gate_ld: usize, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv_head: u64, out: u64, partials: u64, rows: usize, defer_fixup: bool) !?FskPending {
        return head2.oHead2SkDefer(q, s, att, gate, gate_ld, w, codes, sf, inv_head, out, partials, rows, defer_fixup);
    }

    /// x [rows, k] bf16 to two-term per-token rows (hi + lo on one g) in gemm2's tiles; codes, sf: rows to 128 x k.
    pub fn quantize2(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        for ([_]u64{x}) |v| a.add(v);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.quant_row2, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
    }
    /// Fixed-Zone Split-K plan and deferred fixup state for fusion into rms_add_rms_quant2_fsk.
    pub const FskPlan = struct { z_col: usize, splits: usize };
    pub const FskPending = struct { partials: u64, inv: u64, alpha: f32, z_col: usize, splits: usize };
    pub fn fskPlan(w: cuda.qmmf.Weight, rows: usize) ?FskPlan {
        if (w.n == 6656 and w.k == 19968) return .{ .z_col = 6144, .splits = 6 };
        if (w.n == 1664 and w.k == 6656 and rows <= 16) return .{ .z_col = 0, .splits = 2 };
        return null;
    }

    fn rows2PreFskChunk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize, pl: FskPlan, defer_fixup: bool) !void {
        const use_cl64 = rows > 64 and rows <= 128;
        const bm_t: usize = if (rows <= 16) 16 else if (rows <= 128) 64 else bm;
        const bn_t: usize = if (rows <= 64) 64 else 128;
        const thr: usize = if (rows <= 64) 128 else if (use_cl64) threads else threads2;
        const sm: u32 = if (rows <= 16) smem2_d16n else if (rows <= 64) smem2_d64n else if (use_cl64) smem2_d64_fsk_cl else smem2;
        const f = if (rows <= 16) q.gemm2_d16_fsk else if (rows <= 64) q.gemm2_d64_fsk else if (use_cl64) q.gemm2_d64_fsk_cl else q.gemm2_fsk;
        const rows_t = (rows + bm_t - 1) / bm_t;
        const c0 = pl.z_col / bn_t;
        const c1 = (w.n - pl.z_col + bn_t - 1) / bn_t;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(out);
        a.add(partials);
        for ([_]usize{ rows, w.n, w.k, pl.z_col, pl.splits }) |v| a.add(int(v));
        if (use_cl64) {
            try goCl2(f, s, 2 * (c0 + c1 * pl.splits), thr, sm, &a, true);
        } else try goDep(f, s, .{ rows_t * (c0 + c1 * pl.splits), 1, 1 }, thr, sm, &a, true);
        if (defer_fixup) return;
        const split_w = w.n - pl.z_col;
        var fa: Args = .{};
        for ([_]u64{ partials, inv }) |v| fa.add(v);
        fa.add(alpha);
        fa.add(out);
        for ([_]usize{ rows, w.n, pl.z_col, pl.splits }) |v| fa.add(int(v));
        try goDep(q.fixup_fsk, s, .{ (rows * (split_w / 2) + 255) / 256, 1, 1 }, 256, 0, &fa, true);
    }

    /// Two-term GEMM on quantized rows, using Fixed-Zone Split-K when `partials != 0` and shape has a plan.
    pub fn rows2PreSk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize) !void {
        _ = try q.rows2PreSkDefer(s, w, codes, sf, inv, alpha, out, partials, rows, false);
    }

    /// rows2PreSk that skips fixup_fsk when `defer_fixup` holds (rows <= 256) and returns the pending FSK slice.
    pub fn rows2PreSkDefer(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize, defer_fixup: bool) !?FskPending {
        if (partials != 0) if (fskPlan(w, rows)) |pl| {
            if (defer_fixup and rows <= 256) {
                try q.rows2PreFskChunk(s, w, codes, sf, inv, alpha, out, partials, rows, pl, true);
                return .{ .partials = partials, .inv = inv, .alpha = alpha, .z_col = pl.z_col, .splits = pl.splits };
            }
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 256) {
                const n = @min(256, rows - r0);
                const inv_r: u64 = if (inv != 0) inv + r0 * 4 else 0;
                try q.rows2PreFskChunk(s, w, codes + r0 * w.k, sf + r0 * (w.k / 8), inv_r, alpha, out + r0 * w.n * 2, partials, n, pl, false);
            }
            return null;
        };
        try q.rows2Pre(s, w, codes, sf, inv, alpha, out, rows);
        return null;
    }

    pub fn rows2Sk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, partials: u64, rows: usize) !void {
        try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
        try q.rows2PreSk(s, w, codes, sf, inv, w.scale, out, partials, rows);
    }

    pub fn rows2AmaxSk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, out: u64, partials: u64, rows: usize) !void {
        try q.quantize2Amax(s, x, w.k, w.k, row_amax, rows, codes, sf, inv);
        try q.rows2PreSk(s, w, codes, sf, inv, w.scale, out, partials, rows);
    }

    pub const lm = @import("w4a4_lm.zig");

    /// Fused lm_head + softcap + argmax on pre-quantized two-term rows into Pick[rows].
    pub fn rows2ArgmaxSoftcapPre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, scratch_tp: u64, picks: u64, rows: usize) !void {
        return lm.rows2ArgmaxSoftcapPre(q, s, w, codes, sf, inv, cap, scratch_tp, picks, rows);
    }

    /// Fused lm_head + softcap + argmax into Pick[rows], staging TilePick in `scratch_tp`.
    pub fn rows2ArgmaxSoftcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, cap: f32, scratch_tp: u64, picks: u64, rows: usize) !void {
        return lm.rows2ArgmaxSoftcap(q, s, w, x, codes, sf, inv, cap, scratch_tp, picks, rows);
    }

    /// Fused lm_head + softcap(cap) into bf16 logits (rows > 64): Geo96Ks2 for 129..192, Pair2 else.
    pub fn rows2PreSoftcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, cap: f32, out: u64, rows: usize) !void {
        return lm.rows2PreSoftcap(q, s, w, codes, sf, inv, cap, out, rows);
    }

    pub fn rows2Softcap(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, cap: f32, out: u64, rows: usize) !void {
        return lm.rows2Softcap(q, s, w, x, codes, sf, inv, cap, out, rows);
    }

    /// Precompute [rows, 64] cos and sin tables for prompt positions once per chunk (single or multi-chain via pos_arr).
    pub fn ropeCs(q: *const W4a4, s: Stream, inv: u64, cos_out: u64, sin_out: u64, p0: usize, rows: usize, pos_arr: u64) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ inv, cos_out, sin_out }) |v| a.add(v);
        a.add(int(p0));
        a.add(int(rows));
        a.add(pos_arr);
        try go(q.rope_cs, s, .{ (rows * 64 + 255) / 256, 1, 1 }, 256, 0, &a);
    }

    /// Fused Pair2 [Q|Gate|K|V] + sliding QK-norm + RoPE (+ optional FP8 WHT-128 Q) + compact gate + ring K/V write.
    pub fn qkvg2Sliding(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, rope_cos: u64, rope_sin: u64, q_out: u64, gate_out: u64, kr: u64, vr: u64, p0: usize, ring_len: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool, pos_arr: u64, slot_arr: u64) !void {
        if (rows == 0) return;
        const rows_t = (rows + bm - 1) / bm;
        const nq = norms orelse 0;
        const nk = if (nq != 0) nq + c.head_dim * 4 else 0;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(w.scale);
        for ([_]u64{ nq, nk, rope_cos, rope_sin, q_out, gate_out, kr, vr }) |v| a.add(v);
        for ([_]usize{ p0, ring_len, rows, h, hk, w.k }) |v| a.add(int(v));
        a.add(eps);
        a.add(int(chooseBand(rows_t, band)));
        a.add(int(@intFromBool(q_fp8)));
        a.add(pos_arr);
        a.add(slot_arr);
        try goDep(q.gemm2_qkvg_sliding, s, .{ rows_t * (w.n / 128), 1, 1 }, threads2, smem2, &a, false);
    }

    /// Fused Pair2 [Q|Gate|K|V] + global NoPE QK-norm + WHT-128 (+ optional FP8 Q) + compact gate + paged FP8 K/V.
    pub fn qkvg2Full(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, q_out: u64, gate_out: u64, kc: u64, vc: u64, pt: u64, page_bytes: usize, p0: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool, pos_arr: u64, slot_arr: u64, per_slot: usize) !void {
        if (rows == 0) return;
        const rows_t = (rows + bm - 1) / bm;
        const nq = norms orelse 0;
        const nk = if (nq != 0) nq + c.head_dim * 4 else 0;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(w.scale);
        for ([_]u64{ nq, nk, q_out, gate_out, kc, vc, pt }) |v| a.add(v);
        a.add(@as(i64, @intCast(page_bytes)));
        for ([_]usize{ p0, rows, h, hk, w.k }) |v| a.add(int(v));
        a.add(eps);
        a.add(int(chooseBand(rows_t, band)));
        a.add(int(@intFromBool(q_fp8)));
        a.add(pos_arr);
        a.add(slot_arr);
        a.add(int(per_slot));
        try goDep(q.gemm2_qkvg_full, s, .{ rows_t * (w.n / 128), 1, 1 }, threads2, smem2, &a, false);
    }

    /// out [rows, w.n] = x w^T on two-term rows: Pair2 (2 blocks/SM, 128-col tile; band 4 at K > 8192 for L2 fit).
    pub fn rows2(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
        try q.rows2Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// Two-term GEMM on quantized rows: persistent KS=2 / 2-CTA cluster verify tiles (17..256), Pair2 past; bit-exact.
    pub fn rows2Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
        const k128 = w.k % 128 == 0;
        if (rows <= 16 and k128) {
            try productTile(s, q.gemm2_d16, 16, 128, smem2_d16n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 64) {
            try productTile(s, q.gemm2_d64, 64, 128, smem2_d64n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 128 and w.n <= 9216 and k128) {
            try productTile(s, q.gemm2_d128_n64_ks2, bm, threads2, smem2_d128_n64_ks2, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 128 and w.n <= 9216) {
            try productTile(s, q.gemm2_narrow, bm, threads, smem2_narrow, 192, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 192 and (w.n <= 9216 or w.n > 16384) and k128) {
            const n_chunks: usize = @min((w.n + 127) / 128, 24);
            var a: Args = .{};
            for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
            a.add(alpha);
            a.add(@as(u64, 0));
            a.add(@as(u64, 0));
            a.add(@as(f32, 0));
            a.add(out);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try goCl2(q.gemm2_d96, s, 2 * n_chunks, threads2, smem2_d96_pers, &a, true);
        } else if (rows <= 192 and w.n <= 9216) {
            try productTile(s, q.gemm2_d192_n192, 192, 512, smem2_d192_n192, 192, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 192 and w.n <= 16384) {
            try productTile(s, q.gemm2_d64w, 64, threads, smem2_d64, 128, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 256 and w.n <= 9216 and k128) {
            const n_chunks: usize = @min((w.n + 127) / 128, 24);
            var a: Args = .{};
            for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
            a.add(alpha);
            a.add(@as(u64, 0));
            a.add(@as(u64, 0));
            a.add(@as(f32, 0));
            a.add(out);
            for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
            try goCl2(q.gemm2_ks2_pers_cl, s, 2 * n_chunks, threads2, smem2_ks2_pers, &a, true);
        } else {
            const b: usize = if (w.k > 8192) 4 else band;
            try productEx(s, q.gemm2, threads2, smem2, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
        }
    }

    /// y [rows, inter] = swiglu(gate x, up x) on two-term rows, tf_swiglu_rows' epilogue; codes, sf: rows to 128 x k.
    pub fn gateUp2(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try q.quantize2(s, x, gate.k, gate.k, rows, codes, sf, inv);
        try gateUp2Rows(q, s, gate, up, y, codes, sf, inv, rows);
    }

    /// gateUp2 on quantized rows (addRmsQuant2): Dec2Swi64 through 128, Pair2 past.
    pub fn gateUp2Rows(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        if (rows <= 16 and gate.k % 128 == 0) {
            try productTile(s, q.gemm2_swiglu_d16, 16, 128, smem2_d16, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 128) {
            try productTile(s, q.gemm2_swiglu_d64, 64, threads, smem2_d64, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else {
            const grp: usize = if (rows <= 256) band else 16;
            try productEx(s, q.gemm2_swiglu, threads2, smem2, 64, grp, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
        }
    }

    /// One-pass two-term per-token quant using precomputed bit-exact row_amax (uint32_t order-preserving abs max).
    pub fn quantize2Amax(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, row_amax: u64, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ row_amax, codes, sf, inv }) |v| a.add(v);
        try go(q.quant_row2_amax, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Two-term GEMM on rows quantized via precomputed bit-exact `row_amax` (1-pass DRAM read of `x`).
    pub fn rows2Amax(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize2Amax(s, x, w.k, w.k, row_amax, rows, codes, sf, inv);
        try q.rows2Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// Pick M-band height up to `target`, stepping down by 2 when `rows_t % target == 1` to avoid a 1-tile tail band.
    fn chooseBand(rows_t: usize, target: usize) usize {
        if (rows_t <= target) return rows_t;
        if (target > 2 and rows_t % target == 1) return target - 2;
        return target;
    }

    /// Fused gate|up + SwiGLU + two-term NVFP4 quant (static g_out) into down's 128-row tiles; bit-exact across M.
    pub fn gateUp2RowsQ2(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, g_out: f32, codes_out: u64, sf_out: u64, rows: usize) !void {
        const k128 = gate.k % 128 == 0;
        const n_tiles = (gate.n + 63) / 64;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        a.add(up.codes);
        a.add(up.scales);
        a.add(up.scale);
        a.add(g_out);
        for ([_]u64{ codes_out, sf_out }) |v| a.add(v);
        if (rows > 16 and rows <= 64 and k128) {
            const n_chunks: usize = @min(n_tiles, 48);
            for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
            a.add(q.silu_lut.ptr);
            try goDep(q.gemm2_swiglu_d64_q2_pers, s, .{ n_chunks, 1, 1 }, threads2, smem2_d64_swi_q2, &a, true);
            return;
        } else if (rows > 64 and rows <= 192 and k128) {
            const n_chunks: usize = @min(n_tiles, 24);
            for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
            a.add(q.silu_lut.ptr);
            const f = if (rows <= 128) q.gemm2_swiglu_d64_q2_cl else q.gemm2_swiglu_d96_q2;
            const sm: u32 = if (rows <= 128) smem2_d64_swi_cl else smem2_d96_swi;
            try goCl2(f, s, 2 * n_chunks, threads2, sm, &a, true);
            return;
        }
        const use_d16 = rows <= 16 and k128;
        const use_d64 = !use_d16 and rows <= 128;
        const bm_t: usize = if (use_d16) 16 else if (use_d64) 64 else bm;
        const rows_t = (rows + bm_t - 1) / bm_t;
        const grp: usize = if (rows <= 256) @min(rows_t, band) else chooseBand(rows_t, 12);
        for ([_]usize{ rows, gate.n, gate.k, grp }) |v| a.add(int(v));
        const f = if (use_d16) q.gemm2_swiglu_d16_q2 else if (use_d64) q.gemm2_swiglu_d64_q2 else q.gemm2_swiglu_q2;
        const thr: usize = if (use_d16) 128 else if (use_d64) threads else threads2;
        const sm: u32 = if (use_d16) smem2_d16 else if (use_d64) smem2_d64 else smem2;
        try goDep(f, s, .{ rows_t * n_tiles, 1, 1 }, thr, sm, &a, rows <= 256);
    }

    /// gateUp2Rows plus bit-exact per-row abs max into `row_amax` (u32[rows]) for 1-pass down quantization.
    pub fn gateUp2RowsAmax(q: *const W4a4, d: *const cuda.Driver, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try d.check(d.api.cuMemsetD32Async(row_amax, 0, rows, s.handle), "cuMemsetD32Async");
        const use_d64 = rows <= 128;
        const bm_t: usize = if (use_d64) 64 else bm;
        const rows_t = (rows + bm_t - 1) / bm_t;
        const grp: usize = if (rows <= 256) band else 16;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        a.add(up.codes);
        a.add(up.scales);
        a.add(up.scale);
        a.add(y);
        for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, grp) }) |v| a.add(int(v));
        a.add(row_amax);
        const f = if (use_d64) q.gemm2_swiglu_d64_amax else q.gemm2_swiglu_amax;
        try goDep(f, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, if (use_d64) threads else threads2, if (use_d64) smem2_d64 else smem2, &a, rows <= 256);
    }

    pub const draft = @import("w4a4_draft.zig");

    /// norms.addRmsH (f32 weights) and quantize2 of its output in one launch, the same bytes; y stored unless null.
    pub fn addRmsQuant2(q: *const W4a4, s: Stream, x: u64, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ x, r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.add_rms_quant2, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, true);
    }

    /// rms(o, wb, eps_b) as norms.rms stores it, then addRmsQuant2(that branch, r, ...) in one launch, the same bytes.
    pub fn rmsAddRmsQuant2(q: *const W4a4, s: Stream, o: u64, wb: u64, eps_b: f32, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        a.add(o);
        a.add(wb);
        a.add(eps_b);
        for ([_]u64{ r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.rms_add_rms_quant2, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, true);
    }

    /// Fused Pair2 BF16 GEMM + Last-K cooperative inline rmsAddRmsQuant2 (bit-exact vs rows2Pre + rmsAddRmsQuant2).
    pub fn rows2PreRmsAddRmsQuant2(
        q: *const W4a4,
        s: Stream,
        w: cuda.qmmf.Weight,
        codes: u64,
        sf: u64,
        inv: u64,
        alpha: f32,
        o: u64,
        wb: u64,
        eps_b: f32,
        r: u64,
        w_next: u64,
        h: u64,
        rows: usize,
        eps_next: f32,
        codes_out: u64,
        scales_out: u64,
        inv_out: u64,
        row_state: u64,
    ) !void {
        if (w.n % 64 != 0 or w.n > 8192 or rows > 32768) return error.RowShape;
        if (rows == 0) return;
        const rows_t = (rows + bm - 1) / bm;
        const grp: usize = @min(rows_t, if (w.k > 8192) @as(usize, 4) else 2);
        const max_k: usize = if (q.sm_count < 12) 1 else @min(@as(usize, 24), (2 * q.sm_count - 16) / grp + 1);
        const k_early: usize = @min(max_k, if (w.k > 8192) @as(usize, 3) else 10);
        const k_mid: usize = @min(max_k, if (w.k > 8192) @as(usize, 4) else 12);
        const k_last: usize = @min(max_k, if (w.k > 8192) @as(usize, 20) else 24);
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(o);
        for ([_]usize{ rows, w.n, w.k, grp }) |v| a.add(int(v));
        a.add(wb);
        a.add(eps_b);
        for ([_]u64{ r, w_next, h }) |v| a.add(v);
        a.add(eps_next);
        for ([_]u64{ codes_out, scales_out, inv_out, row_state }) |v| a.add(v);
        for ([_]usize{ k_early, k_mid, k_last }) |v| a.add(int(v));
        try goDep(q.gemm2_rms_add_rms_quant2, s, .{ rows_t * ((w.n + 127) / 128), 1, 1 }, threads2, smem2, &a, false);
    }

    /// Fused fixup_fsk + rmsAddRmsQuant2 (NT=512, bit-exact) consuming deferred FSK partials on cols [z_col, width).
    pub fn rmsAddRmsQuant2Fsk(q: *const W4a4, s: Stream, o: u64, fsk: FskPending, wb: u64, eps_b: f32, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        a.add(o);
        a.add(fsk.partials);
        a.add(fsk.inv);
        a.add(fsk.alpha);
        a.add(int(fsk.z_col));
        a.add(int(fsk.splits));
        a.add(wb);
        a.add(eps_b);
        for ([_]u64{ r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.rms_add_rms_quant2_fsk, s, .{ rows, 1, 1 }, 512, @intCast(width * 2), &a, true);
    }

    /// x [rows, k] bf16 to NVFP4 codes and e4m3 scales in the GEMMs' 128-row tiles, and (token) fp32 inv [rows].
    fn quantize(q: *const W4a4, s: Stream, scales: Scales, x: u64, rows: usize, k: usize, act: f32, codes: u64, sf: u64, inv: u64) !void {
        return q.quantizeDep(s, scales, x, rows, k, act, codes, sf, inv, false);
    }

    fn quantizeDep(q: *const W4a4, s: Stream, scales: Scales, x: u64, rows: usize, k: usize, act: f32, codes: u64, sf: u64, inv: u64, pdl: bool) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(k));
        switch (scales) {
            .static => {
                a.add(int(rows));
                a.add(int(k));
                a.add(1.0 / act);
                a.add(codes);
                a.add(sf);
                try goDep(q.quant, s, .{ (rows * (k / 16) + 127) / 128, 1, 1 }, 128, 0, &a, pdl);
            },
            .token => {
                a.add(int(k));
                a.add(codes);
                a.add(sf);
                a.add(inv);
                try go(q.quant_row, s, .{ rows, 1, 1 }, 256, 0, &a);
            },
        }
    }

    fn product(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize) !void {
        return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, false);
    }

    fn productDep(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl);
    }

    pub fn productEx(s: Stream, f: Function, block_threads: usize, shared_bytes: u32, cols: usize, grp_band: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        return productTile(s, f, bm, block_threads, shared_bytes, cols, grp_band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl);
    }

    fn productTile(s: Stream, f: Function, bm_t: usize, block_threads: usize, shared_bytes: u32, cols: usize, grp_band: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void {
        const rows_t = (rows + bm_t - 1) / bm_t;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(if (w2) |u| u.codes else 0);
        a.add(if (w2) |u| u.scales else 0);
        a.add(alpha2);
        a.add(out);
        for ([_]usize{ rows, w.n, w.k, @min(rows_t, grp_band) }) |v| a.add(int(v));
        try goDep(f, s, .{ rows_t * ((w.n + cols - 1) / cols), 1, 1 }, block_threads, shared_bytes, &a, pdl);
    }

    /// y [rows, inter] = swiglu(gate x, up x) on static scales; one row's bits whatever the row count (decode too).
    pub fn gateUp(q: *const W4a4, s: Stream, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, rows: usize) !void {
        const dec = rows <= bm; // decode rows: the narrower tile, dependent launches (prompt rows: Wide, its bits too)
        try q.quantizeDep(s, .static, x, rows, gate.k, gate.act, codes, sf, 0, dec);
        const f = if (dec) q.gemm_swiglu_decode else q.gemm_swiglu;
        try productDep(s, f, if (dec) smem_decode else smem, if (dec) 64 else 128, codes, sf, 0, gate, gate.scale * gate.act, up, up.scale * up.act, y, rows, dec);
    }

    /// y = swiglu(gate x, up x) on `scales`, then out = down(y) unless `d` is null; codes, sf: rows to 128.
    pub fn mlp(q: *const W4a4, s: Stream, scales: Scales, x: u64, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, d: ?cuda.qmmf.Weight, down4: Down4, y: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        const tok = scales == .token;
        const row_inv: u64 = if (tok) inv else 0;
        try q.quantize(s, scales, x, rows, gate.k, gate.act, codes, sf, inv);
        const ag = if (tok) gate.scale else gate.scale * gate.act;
        const au = if (tok) up.scale else up.scale * up.act;
        try product(s, q.gemm_swiglu, smem, 128, codes, sf, row_inv, gate, ag, up, au, y, rows);
        try q.downRows(s, d orelse return, down4, y, codes, sf, inv, out, rows);
    }

    /// out = down(y) on one-term per-token or two-term W4A4 rows (`down4` not off); codes, sf: rows to 128.
    pub fn downRows(q: *const W4a4, s: Stream, dw: cuda.qmmf.Weight, down4: Down4, y: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        if (down4 == .two) return q.rows2(s, dw, y, codes, sf, inv, out, rows);
        // down's rows on per-token scales: last-row KL 0.020 / 0.012 vs static's 0.028 / 0.013 (24 / 72 prompts)
        try q.quantize(s, .token, y, rows, dw.k, dw.act, codes, sf, inv);
        const ad = dw.scale;
        if ((rows + bm - 1) / bm <= narrow_rows_t) {
            try product(s, q.gemm_narrow, smem_narrow, 192, codes, sf, inv, dw, ad, null, 0, out, rows);
        } else try product(s, q.gemm, smem, 256, codes, sf, inv, dw, ad, null, 0, out, rows);
    }
};
