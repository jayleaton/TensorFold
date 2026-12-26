//! Muse Glimmer 1.5 W4A4 CUDA launches (muse_glimmer_w4a4.cu): quant, two-term Pair2 GEMMs, fused norms, fused QKVG.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

fn int(x: usize) c_int { return @intCast(x); }
fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void { return goDep(f, s, grid, block, smem, a, false); }
fn goDep(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

/// TF_MG_DOWN4: prompt down on W4A16, one-term per-token or two-term (hi + lo) W4A4 rows (default with MLP4 two).
pub const Down4 = enum(u32) { off, one, two };

/// muse_glimmer_w4a4.cu: the prompt MLP as trained, NVFP4 rows x NVFP4 weights on the block-scaled FP4 mma.
pub const W4a4 = struct {
    mod: cuda.Module,
    quant: Function,
    quant_row: Function,
    gemm: Function,
    gemm_narrow: Function,
    gemm_swiglu: Function,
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
    gemm2_swiglu_d64: Function,
    gemm2_swiglu_d256: Function,
    gemm2_d16: Function,
    gemm2_d64: Function,
    add_rms_quant2: Function,
    rms_add_rms_quant2: Function,
    sm_count: usize,

    /// Activation scales: the package's static input_scale, or the QAT recipe's per-token 2688 / row amax.
    pub const Scales = enum { static, token };
    const bm = 128;
    const threads = 256;
    const threads2 = 288;
    /// Row tiles a band of the raster, so a wave of tiles shares its weight and row loads in L2.
    const band = 8;
    /// Down takes 192-column tiles up to this many row tiles, where they fill the waves better than 256.
    const narrow_rows_t = 8;
    /// muse_glimmer_w4a4.cu stages of 2 steps: 128 rows (32 + 4 B), `tiles` weight tiles (2048 + 256 B), 2 mbarriers.
    fn shared(stages: u32, tiles: u32) u32 {
        return stages * 2 * (bm * 32 + bm * 4 + tiles * (2048 + 256)) + stages * 16;
    }
    /// Wide (gate|up, down) and Narrow (down at few row tiles).
    pub const smem: u32 = shared(3, 4);
    pub const smem_narrow: u32 = shared(4, 3);
    /// Two-term rows, stages of `ks` steps: 2 x `bm_t` rows (36 B/row), `tiles` weights (2304 B), 2 mbarriers.
    fn shared2BM(bm_t: u32, stages: u32, ks: u32, tiles: u32) u32 {
        return stages * ks * (2 * (bm_t * 32 + bm_t * 4) + tiles * (2048 + 256)) + stages * 16;
    }
    /// Pair2 (2 blocks/SM, 128-col tile) and Narrow2: projections on two-term rows.
    pub const smem2: u32 = shared2BM(bm, 3, 1, 2);
    pub const smem2_narrow: u32 = shared2BM(bm, 5, 1, 3);
    /// Decode and verify tiles for 1 to 256 rows: the same bits as Pair2 and Narrow2.
    pub const smem2_d16: u32 = shared2BM(16, 4, 2, 2);
    pub const smem2_d64: u32 = shared2BM(64, 4, 1, 2);
    pub const smem2_d256: u32 = shared2BM(256, 4, 1, 2);
    pub const smem2_d16n: u32 = shared2BM(16, 4, 2, 1);
    pub const smem2_d64n: u32 = shared2BM(64, 4, 1, 1);
    /// Decode gate|up: 128-column tiles (64 SwiGLU features), three stages.
    pub const smem_decode: u32 = shared(3, 2);

    /// Load the default muse_glimmer_w4a4 image.
    pub fn load(d: *const cuda.Driver) !W4a4 { return loadImage(d, cuda.kernels.muse_glimmer_w4a4); }

    pub fn loadImage(d: *const cuda.Driver, image: []const u8) !W4a4 {
        var dev: cuda.abi.Device = undefined;
        var sms: c_int = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        const q: W4a4 = .{
            .mod = mod,
            .quant = try mod.function("tf_mg4_quant"),
            .quant_row = try mod.function("tf_mg4_quant_row"),
            .gemm = try mod.function("tf_mg4_gemm"),
            .gemm_narrow = try mod.function("tf_mg4_gemm_narrow"),
            .gemm_swiglu = try mod.function("tf_mg4_gemm_swiglu"),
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
            .gemm2_swiglu_d64 = try mod.function("tf_mg4_gemm2_swiglu_d64"),
            .gemm2_swiglu_d256 = try mod.function("tf_mg4_gemm2_swiglu_d256"),
            .gemm2_d16 = try mod.function("tf_mg4_gemm2_d16"),
            .gemm2_d64 = try mod.function("tf_mg4_gemm2_d64"),
            .add_rms_quant2 = try mod.function("tf_mg4_add_rms_quant2"),
            .rms_add_rms_quant2 = try mod.function("tf_mg4_rms_add_rms_quant2"),
            .sm_count = if (sms > 0) @intCast(sms) else 1,
        };
        try q.gemm.allowDynamicShared(smem);
        try q.gemm_narrow.allowDynamicShared(smem_narrow);
        try q.gemm_swiglu.allowDynamicShared(smem);
        try q.gemm2.allowDynamicShared(smem2);
        try q.gemm2_narrow.allowDynamicShared(smem2_narrow);
        try q.gemm_swiglu_decode.allowDynamicShared(smem_decode);
        try q.gemm2_swiglu.allowDynamicShared(smem2);
        try q.gemm2_swiglu_amax.allowDynamicShared(smem2);
        try q.gemm2_swiglu_q2.allowDynamicShared(smem2);
        try q.gemm2_rms_add_rms_quant2.allowDynamicShared(smem2);
        try q.gemm2_qkvg_sliding.allowDynamicShared(smem2);
        try q.gemm2_qkvg_full.allowDynamicShared(smem2);
        try q.gemm2_swiglu_d16.allowDynamicShared(smem2_d16);
        try q.gemm2_swiglu_d64.allowDynamicShared(smem2_d64);
        try q.gemm2_swiglu_d256.allowDynamicShared(smem2_d256);
        try q.gemm2_d16.allowDynamicShared(smem2_d16n);
        try q.gemm2_d64.allowDynamicShared(smem2_d64n);
        return q;
    }

    /// Whether the MLP weights take this path: NVFP4 with input scales, 128-input stages, 128-feature tiles.
    pub fn eligible(gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, down: cuda.qmmf.Weight) bool {
        return gate.mode == .fp4 and up.mode == .fp4 and down.mode == .fp4 and gate.act > 0 and up.act == gate.act and
            down.act > 0 and gate.n == up.n and gate.k == up.k and gate.k % 128 == 0 and down.k == gate.n and
            down.k % 128 == 0 and gate.n % 128 == 0 and down.n % 64 == 0;
    }

    /// Whether `w` takes two-term rows: NVFP4 qmm.pack, 64-input steps, 64-feature tiles.
    pub fn eligible2(w: cuda.qmmf.Weight) bool { return w.mode == .fp4 and w.k % 64 == 0 and w.n % 64 == 0; }

    /// x [rows, k] bf16 to two-term per-token rows (hi + lo on one g) in gemm2's tiles; codes, sf: rows to 128 x k.
    pub fn quantize2(q: *const W4a4, s: Stream, x: u64, ldx: usize, k: usize, rows: usize, codes: u64, sf: u64, inv: u64) !void {
        var a: Args = .{};
        a.add(x);
        a.add(int(ldx));
        a.add(int(k));
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.quant_row2, s, .{ rows, 1, 1 }, 256, 0, &a, rows <= 256);
    }

    /// Precompute [rows, 64] cos and sin tables for prompt positions [p0, p0 + rows) once per chunk.
    pub fn ropeCs(q: *const W4a4, s: Stream, inv: u64, cos_out: u64, sin_out: u64, p0: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ inv, cos_out, sin_out }) |v| a.add(v);
        a.add(int(p0));
        a.add(int(rows));
        try go(q.rope_cs, s, .{ (rows * 64 + 255) / 256, 1, 1 }, 256, 0, &a);
    }

    /// Fused Pair2 [Q|Gate|K|V] + sliding QK-norm + RoPE (+ optional FP8 WHT-128 Q) + compact gate + ring K/V write.
    pub fn qkvg2Sliding(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, rope_cos: u64, rope_sin: u64, q_out: u64, gate_out: u64, kr: u64, vr: u64, p0: usize, ring_len: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool) !void {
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
        try goDep(q.gemm2_qkvg_sliding, s, .{ rows_t * (w.n / 128), 1, 1 }, threads2, smem2, &a, false);
    }

    /// Fused Pair2 [Q|Gate|K|V] + global NoPE QK-norm + WHT-128 (+ optional FP8 Q) + compact gate + paged FP8 K/V.
    pub fn qkvg2Full(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, q_out: u64, gate_out: u64, kc: u64, vc: u64, pt: u64, page_bytes: usize, p0: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool) !void {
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
        try goDep(q.gemm2_qkvg_full, s, .{ rows_t * (w.n / 128), 1, 1 }, threads2, smem2, &a, false);
    }

    /// out [rows, w.n] = x w^T on two-term rows: Pair2 (2 blocks/SM, 128-col tile; band 4 at K > 8192 for L2 fit).
    pub fn rows2(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, x: u64, codes: u64, sf: u64, inv: u64, out: u64, rows: usize) !void {
        try q.quantize2(s, x, w.k, w.k, rows, codes, sf, inv);
        try q.rows2Pre(s, w, codes, sf, inv, w.scale, out, rows);
    }

    /// Two-term GEMM on quantized rows: 1-row-tile kernels to 256 rows, Pair2 past; the same bits either way.
    pub fn rows2Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
        if (rows <= 16 and w.k % 128 == 0) {
            try productTile(s, q.gemm2_d16, 16, 128, smem2_d16n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 64) {
            try productTile(s, q.gemm2_d64, 64, 128, smem2_d64n, 64, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
        } else if (rows <= 256 and w.n <= 16384) {
            try productTile(s, q.gemm2_narrow, bm, threads, smem2_narrow, 192, band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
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

    /// gateUp2 on quantized rows (addRmsQuant2): 1-row-tile kernels to 256 rows, Pair2 64-feature tiles past.
    pub fn gateUp2Rows(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        if (rows <= 16 and gate.k % 128 == 0) {
            try productTile(s, q.gemm2_swiglu_d16, 16, 128, smem2_d16, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 192) {
            try productTile(s, q.gemm2_swiglu_d64, 64, 256, smem2_d64, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else if (rows <= 256) {
            try productTile(s, q.gemm2_swiglu_d256, 256, 256, smem2_d256, 64, band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
        } else try productEx(s, q.gemm2_swiglu, threads2, smem2, 64, 16, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, false);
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

    /// gateUp2Rows plus bit-exact per-row abs max into `row_amax` (u32[rows]) for 1-pass down quantization.
    pub fn gateUp2RowsAmax(q: *const W4a4, d: *const cuda.Driver, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        try d.check(d.api.cuMemsetD32Async(row_amax, 0, rows, s.handle), "cuMemsetD32Async");
        const rows_t = (rows + bm - 1) / bm;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        a.add(up.codes);
        a.add(up.scales);
        a.add(up.scale);
        a.add(y);
        for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, 16) }) |v| a.add(int(v));
        a.add(row_amax);
        try goDep(q.gemm2_swiglu_amax, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, threads2, smem2, &a, false);
    }

    /// Pick M-band height up to `target`, stepping down by 2 when `rows_t % target == 1` to avoid a 1-tile tail band.
    fn chooseBand(rows_t: usize, target: usize) usize {
        if (rows_t <= target) return rows_t;
        if (target > 2 and rows_t % target == 1) return target - 2;
        return target;
    }

    /// gateUp2Rows quantized directly into two-term NVFP4 tiles (codes_out, scales_out) under static scale g_out.
    pub fn gateUp2RowsQ2(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, codes_out: u64, scales_out: u64, g_out: f32, codes: u64, sf: u64, inv: u64, rows: usize) !void {
        const rows_t = (rows + bm - 1) / bm;
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
        a.add(gate.scale);
        for ([_]u64{ up.codes, up.scales }) |v| a.add(v);
        a.add(up.scale);
        for ([_]u64{ codes_out, scales_out }) |v| a.add(v);
        a.add(g_out);
        for ([_]usize{ rows, gate.n, gate.k, chooseBand(rows_t, 12) }) |v| a.add(int(v));
        try goDep(q.gemm2_swiglu_q2, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, threads2, smem2, &a, false);
    }

    /// norms.addRmsH (f32 weights) and quantize2 of its output in one launch, the same bytes; y stored unless null.
    pub fn addRmsQuant2(q: *const W4a4, s: Stream, x: u64, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
        if (width % 64 != 0 or width > 8192) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ x, r, w, h, y orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        for ([_]u64{ codes, sf, inv }) |v| a.add(v);
        try goDep(q.add_rms_quant2, s, .{ rows, 1, 1 }, 256, 0, &a, true);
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
        try goDep(q.rms_add_rms_quant2, s, .{ rows, 1, 1 }, 256, 0, &a, true);
    }

    /// Fused Pair2 BF16 GEMM + Last-K cooperative inline rmsAddRmsQuant2 (bit-exact vs rows2Pre + rmsAddRmsQuant2).
    pub fn rows2PreRmsAddRmsQuant2(
        q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, o: u64,
        wb: u64, eps_b: f32, r: u64, w_next: u64, h: u64, rows: usize, eps_next: f32,
        codes_out: u64, scales_out: u64, inv_out: u64, row_state: u64,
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

    fn quantize(q: *const W4a4, s: Stream, scales: Scales, x: u64, rows: usize, k: usize, act: f32, codes: u64, sf: u64, inv: u64) !void { return q.quantizeDep(s, scales, x, rows, k, act, codes, sf, inv, false); }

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

    fn product(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize) !void { return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, false); }
    fn productDep(s: Stream, f: Function, shared_bytes: u32, cols: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void { return productTile(s, f, bm, threads, shared_bytes, cols, band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl); }
    fn productEx(s: Stream, f: Function, block_threads: usize, shared_bytes: u32, cols: usize, grp_band: usize, codes: u64, sf: u64, inv: u64, w: cuda.qmmf.Weight, alpha: f32, w2: ?cuda.qmmf.Weight, alpha2: f32, out: u64, rows: usize, pdl: bool) !void { return productTile(s, f, bm, block_threads, shared_bytes, cols, grp_band, codes, sf, inv, w, alpha, w2, alpha2, out, rows, pdl); }

    /// One launch over `bm_t`-row tiles x `cols`-output tiles, `grp_band` row tiles a raster band.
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
        const dec = rows <= bm;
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
        try q.quantize(s, .token, y, rows, dw.k, dw.act, codes, sf, inv);
        const ad = dw.scale;
        if ((rows + bm - 1) / bm <= narrow_rows_t) {
            try product(s, q.gemm_narrow, smem_narrow, 192, codes, sf, inv, dw, ad, null, 0, out, rows);
        } else try product(s, q.gemm, smem, 256, codes, sf, inv, dw, ad, null, 0, out, rows);
    }
};
