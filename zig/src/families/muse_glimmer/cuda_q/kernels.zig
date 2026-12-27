//! Muse Glimmer 1.5 CUDA launches: shared operators (linears, norms, QK rows, attention, gates, softcap) + NVFP4 embed.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
pub const kv8_mod = @import("kv8.zig");
pub const w4a4_mod = @import("w4a4.zig");
pub const KvFmt = kv8_mod.KvFmt;
pub const AttnSegsI8 = kv8_mod.AttnSegsI8;
pub const Down4 = w4a4_mod.Down4;
pub const W4a4 = w4a4_mod.W4a4;

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// prefill_attention.cu tf_pattn_gqa_128 over paged caches: pattn_kernel<128, 8, 8, 8>'s bits, 4 heads a block.
pub const pattn_sym = "tf_pattn_gqa_128";
pub const pattn_gate_sym = "tf_pattn_gqa_128_gate";
pub const pattn_smem: u32 = 2 * 64 * 128 * 2; // 32768
pub const pattn_rows: usize = 16;
pub const pattn_heads: usize = 4;
pub const pattn_threads: usize = 128;
/// Positions a full-attention KV page holds (nemotron_attention.cu PAGE and prefill_attention_rows.cuh 512).
pub const page: usize = 512;
/// Streams one shared-window attention launch takes (nemotron_attention.cu MAXSEG).
pub const max_segs: usize = 8;
/// Attention softmax scale: head_dim^-0.5.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

/// nemotron_attention.cu AttnSegs: each stream caches, position, page table and first row.
pub const AttnSegs = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

const images = .{ "sample", "tree_round", "prefill_attention", "nemotron_attention", "muse_glimmer" };

fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
    return goDep(f, s, grid, block, smem, a, false);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// go() as a dependent launch when `pdl`: the kernel waits on its predecessor itself (griddepcontrol.wait).
fn goDep(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args, pdl: bool) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem, .pdl = pdl }, s, a);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    lane: cuda.qmmf.Lane,
    prompt16: cuda.nvfp4.Prompt,
    pack: cuda.modelopt.Packer,
    draws: cuda.sample.Draws,
    grammar_mask: Function, // sample.cu's tf_grammar_mask: structured output's disallowed tokens to -inf
    round: cuda.tree_round.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    win: cuda.window_attention.WindowAttention,
    pattn: Function,
    pattn_gate: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    embed_nvfp4: Function,
    keep_swa: Function,
    keep_i8: Function,
    keep_swa_batch: Function,
    keep_i8_batch: Function,
    tap_scatter: Function,
    tap_gather: Function,
    kv8: kv8_mod.Kv8,
    kv_fmt: KvFmt = .i8_wht,
    w4a4: ?W4a4 = null,
    frag: bool = false,
    down4: Down4 = .two, // TF_MG_DOWN4 at load: how prompt MLP down takes its rows
    mlp4: Mlp4 = .two, // TF_MG_MLP4 at load: which MLP rows take W4A4
    attn4: Attn4 = .off, // TF_MG_ATTN4 at load: whether prompt qkvg and o take two-term W4A4 rows

    pub fn load(ctx: *const cuda.Context, precision: ?Precision) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        const m = &k.mods;
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.grammar_mask = try m[0].function("tf_grammar_mask");
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.pattn = try m[2].function(pattn_sym);
        try k.pattn.allowDynamicShared(pattn_smem);
        k.pattn_gate = try m[2].function(pattn_gate_sym);
        try k.pattn_gate.allowDynamicShared(pattn_smem);
        k.kv_write = try m[3].function("tf_nemo_kv_write_segs");
        k.chunk = try m[3].function("tf_nemo_attn_chunk_segs");
        k.merge = try m[3].function("tf_nemo_attn_merge_segs");
        k.embed_nvfp4 = try m[4].function("tf_mg_embed_nvfp4");
        k.keep_swa = try m[4].function("tf_mg_keep_swa");
        k.keep_i8 = try m[4].function("tf_mg_keep_i8");
        k.keep_swa_batch = try m[4].function("tf_mg_keep_swa_batch");
        k.keep_i8_batch = try m[4].function("tf_mg_keep_i8_batch");
        k.tap_scatter = try m[4].function("tf_mg_tap_scatter");
        k.tap_gather = try m[4].function("tf_mg_tap_gather");
        const cap = try ctx.capability();
        const cap_major = cap / 10;
        k.frag = cap_major == 12;
        k.lane = try cuda.qmmf.Lane.loadImage(d, cap_major, if (k.frag) cuda.kernels.qmmf_frag else cuda.kernels.qmmf);
        k.lane.pdl = true;
        errdefer k.lane.unload();
        try cuda.qmmf.fix.enable(&k.lane, d);
        try cuda.qmmf.rows.enable(&k.lane);
        k.prompt16 = try cuda.nvfp4.Prompt.loadImage(d, if (k.frag) cuda.kernels.prompt16_frag else cuda.kernels.prompt16);
        errdefer k.prompt16.unload();
        k.pack = try cuda.modelopt.Packer.load(d);
        errdefer k.pack.unload();
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.win = try cuda.window_attention.WindowAttention.load(d);
        k.win.pdl = cap_major >= 9;
        k.norms.pdl = true;
        k.act.pdl = true;
        k.qk.pdl = true;
        errdefer k.win.unload();
        k.w4a4 = if (cap_major == 12) try W4a4.loadImage(d, if (k.frag) cuda.kernels.muse_glimmer_w4a4_frag else cuda.kernels.muse_glimmer_w4a4) else null;
        errdefer if (k.w4a4) |*q| q.unload();
        k.kv8 = try kv8_mod.Kv8.load(d, cap_major);
        k.kv8.pdl = cap_major >= 9;
        const env = @import("sys").environment;
        k.kv_fmt = kv8_mod.selectKvFmt(try env.read(?u32, "TF_MG_CUDA_KV", null), cap);
        const ffn = promptFfn(precision, try env.read(?u32, "TF_MG_MLP4", null), try env.read(?u32, "TF_MG_DOWN4", null));
        k.mlp4 = ffn.mlp4;
        k.down4 = ffn.down4;
        k.attn4 = promptAttn(precision, k.mlp4, try env.read(?u32, "TF_MG_ATTN4", null));
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.kv8.deinit();
        if (k.w4a4) |*q| q.unload();
        k.win.unload();
        k.act.unload();
        k.qk.unload();
        k.norms.unload();
        k.embed.unload();
        k.pack.unload();
        k.prompt16.unload();
        k.lane.unload();
        for (&k.mods) |*m| m.unload();
    }

    pub fn linear(k: *const Kernels) cuda.qlinear.Linear {
        return .{ .lane = &k.lane, .nvfp4_prompt = &k.prompt16 };
    }

    /// W4A16 NVFP4 embedding lookup: ids[rows] -> out[rows, d] bf16, d % 16 == 0.
    pub fn embedNvfp4(k: *const Kernels, s: Stream, ids: u64, codes: u64, scales: u64, scale2: f32, out: u64, rows: usize, d: usize) !void {
        if (d % 16 != 0) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ ids, codes, scales }) |v| a.add(v);
        a.add(scale2);
        a.add(out);
        a.add(int(d));
        try go(k.embed_nvfp4, s, .{ rows, (d / 16 + 255) / 256, 1 }, 256, 0, &a);
    }

    pub const KeepPath = extern struct { r: [16]u32 = @splat(0) };

    pub const KeepSwaBatch = extern struct {
        slot: [16]c_int = @splat(0),
        base: [16]c_int = @splat(0),
        keep_len: [16]c_int = @splat(0),
        r: [16][16]u8 = @splat(@splat(0)),
    };

    pub const KeepI8Batch = extern struct {
        pt: [16]u64 = @splat(0),
        base: [16]c_int = @splat(0),
        keep_len: [16]c_int = @splat(0),
        r: [16][16]u8 = @splat(@splat(0)),
    };

    /// Forward in-place compaction of sliding-window KV rings across all (layer, K/V) planes for one slot.
    pub fn keepSwa(k: *const Kernels, s: Stream, rings: u64, slots: usize, ring_len: usize, kv_w: usize, slot: usize, base: usize, path: KeepPath, keep_len: usize, sliding_layers: usize) !void {
        if (keep_len == 0) return;
        var a: Args = .{};
        a.add(rings);
        for ([_]usize{ slots, ring_len, kv_w, slot, base }) |v| a.add(int(v));
        a.add(path);
        a.add(int(keep_len));
        try go(k.keep_swa, s, .{ 2 * sliding_layers, 1, 1 }, 32, 0, &a);
    }

    /// Batched forward in-place compaction of sliding-window KV rings for up to 16 streams.
    pub fn keepSwaBatch(k: *const Kernels, s: Stream, rings: u64, slots: usize, ring_len: usize, kv_w: usize, batch: KeepSwaBatch, n_items: usize, sliding_layers: usize) !void {
        if (n_items == 0) return;
        var a: Args = .{};
        a.add(rings);
        for ([_]usize{ slots, ring_len, kv_w }) |v| a.add(int(v));
        a.add(batch);
        try go(k.keep_swa_batch, s, .{ 2 * sliding_layers, n_items, 1 }, 32, 0, &a);
    }

    /// Forward in-place compaction of paged i8_wht global KV caches across all full layers for one stream.
    pub fn keepI8(k: *const Kernels, s: Stream, arena: u64, pt: u64, page_bytes: usize, layer_page_bytes: usize, page_len: usize, kv_w: usize, kv_h: usize, base: usize, path: KeepPath, keep_len: usize, full_layers: usize) !void {
        if (keep_len == 0) return;
        var a: Args = .{};
        for ([_]u64{ arena, pt }) |v| a.add(v);
        a.add(@as(i64, @intCast(page_bytes)));
        a.add(@as(i64, @intCast(layer_page_bytes)));
        for ([_]usize{ page_len, kv_w, kv_h, base }) |v| a.add(int(v));
        a.add(path);
        a.add(int(keep_len));
        try go(k.keep_i8, s, .{ full_layers, 1, 1 }, 32, 0, &a);
    }

    /// Batched forward in-place compaction of paged i8_wht global KV caches for up to 16 streams.
    pub fn keepI8Batch(k: *const Kernels, s: Stream, arena: u64, page_bytes: usize, layer_page_bytes: usize, page_len: usize, kv_w: usize, kv_h: usize, batch: KeepI8Batch, n_items: usize, full_layers: usize) !void {
        if (n_items == 0) return;
        var a: Args = .{};
        a.add(arena);
        a.add(@as(i64, @intCast(page_bytes)));
        a.add(@as(i64, @intCast(layer_page_bytes)));
        for ([_]usize{ page_len, kv_w, kv_h }) |v| a.add(int(v));
        a.add(batch);
        try go(k.keep_i8_batch, s, .{ full_layers, n_items, 1 }, 32, 0, &a);
    }

    /// Scatter tapped hidden rows h[rows, hidden] into tap_buf[slot, pos % tap_rows, ti, :].
    pub fn tapScatter(k: *const Kernels, s: Stream, h: u64, slot_ptr: u64, pos_ptr: u64, tap_buf: u64, rows: usize, hidden: usize, tap_rows: usize, n_taps: usize, ti: usize) !void {
        if (hidden % 8 != 0) return error.RowShape;
        if (rows == 0) return;
        const vecs = hidden / 8;
        const gy: usize = if (rows >= 48) 1 else @min((vecs + 255) / 256, 4);
        var a: Args = .{};
        for ([_]u64{ h, slot_ptr, pos_ptr, tap_buf }) |v| a.add(v);
        for ([_]usize{ hidden, tap_rows, n_taps, ti }) |v| a.add(int(v));
        try go(k.tap_scatter, s, .{ rows, gy, 1 }, 256, 0, &a);
    }

    /// Gather tapped rows tap_buf[src_rows[r], :] into out[r, :], width in bf16 elements.
    pub fn tapGather(k: *const Kernels, s: Stream, tap_buf: u64, src_rows: u64, out: u64, rows: usize, width: usize) !void {
        if (width % 8 != 0) return error.RowShape;
        if (rows == 0) return;
        const vecs = width / 8;
        const gy: usize = @min((vecs + 255) / 256, 4);
        var a: Args = .{};
        for ([_]u64{ tap_buf, src_rows, out }) |v| a.add(v);
        a.add(int(width));
        try go(k.tap_gather, s, .{ rows, gy, 1 }, 256, 0, &a);
    }

    /// Write rows of interleaved [k, v] (width 2 * kv_width) into paged KV caches.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize, kv_w: usize) !void {
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kv_w));
        a.add(@as(c_int, 0));
        a.add(int(kv_w));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Decode attention over paged KV caches (G=8 or 16, head_dim=128).
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, h: usize, hk: usize, nch: usize, z: usize) !void {
        const g = h / hk;
        const q_w = h * c.head_dim;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ q_w, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk, s, .{ rows, hk, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b);
    }

    /// Prompt attention over paged KV caches (tf_pattn_gqa_128, G a multiple of 4).
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a);
    }

    /// Prompt attention over paged KV caches with fused output sigmoid gate (`tf_pattn_gqa_128_gate`).
    pub fn promptGate(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, gate: u64, gate_ld: usize, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, gate }) |v| a.add(v);
        a.add(int(gate_ld));
        a.add(out);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn_gate, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / pattn_heads), 1 }, pattn_threads, pattn_smem, &a);
    }
};

/// --precision: checkpoint, one-term W4A4 gate|up as the checkpoint's input_scale gives it; full, W4A16 throughout.
pub const Precision = enum { checkpoint, full };

/// The prompt FFN's modes: --precision when given, else TF_MG_MLP4 (default two) with TF_MG_DOWN4 following it.
pub fn promptFfn(precision: ?Precision, mlp4_env: ?u32, down4_env: ?u32) struct { mlp4: Mlp4, down4: Down4 } {
    if (precision) |p| return switch (p) {
        .checkpoint => .{ .mlp4 = .prompt, .down4 = .off },
        .full => .{ .mlp4 = .off, .down4 = .off },
    };
    const mlp4: Mlp4 = if (mlp4_env) |v| @fromBackingInt(v) else .two;
    const down4: Down4 = if (down4_env) |v| @fromBackingInt(v) else if (mlp4 == .two) .two else .off;
    return .{ .mlp4 = mlp4, .down4 = down4 };
}

test "prompt FFN: two-term by default, --precision over the environment, unset down follows gate|up" {
    const two = promptFfn(null, null, null);
    try std.testing.expect(two.mlp4 == .two and two.down4 == .two);
    const ck = promptFfn(.checkpoint, @backingInt(Mlp4.two), @backingInt(Down4.two));
    try std.testing.expect(ck.mlp4 == .prompt and ck.down4 == .off);
    const full = promptFfn(.full, null, null);
    try std.testing.expect(full.mlp4 == .off and full.down4 == .off);
    try std.testing.expectEqual(Down4.off, promptFfn(null, @backingInt(Mlp4.prompt), null).down4);
    const off_two = promptFfn(null, @backingInt(Mlp4.off), @backingInt(Down4.two));
    try std.testing.expect(off_two.mlp4 == .off and off_two.down4 == .two);
}

/// TF_MG_MLP4: W4A4 prompt MLPs; W4A4 gate|up on all rows, W4A16 down; W4A16; or two-term prompt gate|up (default).
pub const Mlp4 = enum(u32) { prompt, gate_up, off, two };
/// Prompt attention mode: --precision keeps W4A16; otherwise unset TF_MG_ATTN4 follows two-term MLP into `qkvg_head2`.
pub fn promptAttn(precision: ?Precision, mlp4: Mlp4, attn4_env: ?u32) Attn4 {
    if (precision != null) return .off;
    if (attn4_env) |v| return @fromBackingInt(v);
    return if (mlp4 == .two) .qkvg_head2 else .off;
}

test "prompt attention: qkvg_head2 follows two-term MLP, --precision keeps W4A16" {
    try std.testing.expectEqual(Attn4.qkvg_head2, promptAttn(null, .two, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(null, .prompt, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(.full, .two, @backingInt(Attn4.qkvg_head2)));
    try std.testing.expectEqual(Attn4.off, promptAttn(.checkpoint, .two, null));
    try std.testing.expectEqual(Attn4.off, promptAttn(null, .two, @backingInt(Attn4.off)));
    try std.testing.expect(Attn4.qg.splits() and !Attn4.two.splits() and !Attn4.qkvg_head2.splits());
    try std.testing.expect(Attn4.two.takes(false) and Attn4.two.takes(true) and Attn4.qkvg_head2.takes(false) and Attn4.qkvg_head2.takes(true));
}

/// TF_MG_ATTN4: W4A16; prompt two-term qkvg+o/qkvg/o; qg+head2 o; or fused qkvg two-term + head2 o.
pub const Attn4 = enum(u32) {
    off,
    two,
    qkvg,
    o,
    qg,
    qkvg_head2,

    /// Whether the prompt's q|gate projection takes two-term rows and k|v W4A16.
    pub fn splits(a: Attn4) bool {
        return a == .qg;
    }

    /// Whether the qkvg (else the o) projection takes two-term rows.
    pub fn takes(a: Attn4, qkvg_proj: bool) bool {
        return a == .two or a == .qkvg_head2 or a == (if (qkvg_proj) Attn4.qkvg else Attn4.o);
    }
};

test "W4A4 prompt tile shared bytes match muse_glimmer_w4a4.cu" {
    const W = W4a4;
    const got = [_]u32{ W.smem, W.smem_narrow, W.smem_p1, W.smem_p1_swi, W.smem_p1_topk, W.smem2, W.smem2_narrow, W.smem2_d16, W.smem2_d64, W.smem2_d16n, W.smem2_d64n, W.smem2_d256, W.smem2_h64s3, W.smem2_h64s4, W.smem2_h128n192, W.smem_decode };
    try std.testing.expectEqualSlices(u32, &.{ 82992, 92224, 46160, 36928, 48640, 41520, 80720, 46144, 46160, 27712, 27712, 92224, 27696, 36928, 48432, 55344 }, &got);
    try std.testing.expectEqual(@as(usize, 16), c.query_heads / c.kv_heads);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(usize, 448), @sizeOf(Kernels.KeepSwaBatch));
    try std.testing.expectEqual(@as(usize, 512), @sizeOf(Kernels.KeepI8Batch));
    try std.testing.expectEqual(@as(u32, 32768), pattn_smem);
    try std.testing.expectEqual(@as(usize, 0), (c.query_heads / c.kv_heads) % pattn_heads);
    try std.testing.expectEqual(@as(usize, 0), c.hidden % 64);
    try std.testing.expectEqual(@as(usize, 0), c.intermediate % 64);
}
