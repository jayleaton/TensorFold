//! Muse Glimmer 1.5 weights on CUDA: BF16 and ModelOpt NVFP4 (W4A16) text decoder + lm_head, skipping vision tower.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const c = @import("config.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Checkpoint = core.checkpoint.Checkpoint;
const bfr = core.bf16_round;
pub const Proj = cuda.qlinear.Weight;

pub const Nvfp4Embed = struct {
    codes: u64, // u8 [vocab, hidden / 2]
    scales: u64, // fp8_e4m3 [vocab, hidden / 16]
    scale2: f32,
};

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1.0 + w
    post_attn_norm: u64, // f32 [hidden] = 1.0 + w
    pre_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    post_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
    qkvg: ?Proj = null, // NVFP4 [q | gate | k | v] rows in one buffer (shared weight_scale_2): one prompt GEMM
    qg: ?Proj = null, // NVFP4 [q | gate] slice of the same buffer (two-term W4A4 prompt GEMM)
    kv: ?Proj = null, // NVFP4 [k | v] slice of the same buffer (W4A16 prompt GEMM)
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    q_heads: usize = c.query_heads,
    kv_heads: usize = c.kv_heads,
    q_width: usize = c.q_width,
    kv_width: usize = c.kv_width,
    inter: usize = c.intermediate,
    embed_bf16: u64 = 0,
    embed_nvfp4: ?Nvfp4Embed = null,
    head: Proj = undefined,
    final_norm_scaled: u64 = 0, // f32 [hidden] = norm.weight * output_multiplier
    qk_norms: u64 = 0, // f32 [2 * head_dim]: [0..128] = qk_scale_factor, [128..256] = 1.0
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += @max(bytes, 256);
        return b.ptr;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }
};

/// Reusable pinned host staging buffer + completion event for async H2D weight uploads.
pub const HostStage = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    host: cuda.HostBuffer,
    ev: cuda.Event,
    busy: bool = false,

    pub fn init(d: *const cuda.Driver, s: cuda.Stream, cap: usize) !HostStage {
        var h = try cuda.HostBuffer.alloc(d, cap);
        errdefer h.free();
        var ev = try cuda.Event.init(d, false);
        errdefer ev.deinit();
        return .{ .d = d, .s = s, .host = h, .ev = ev };
    }

    pub fn wait(st: *HostStage) !void {
        if (st.busy) {
            try st.ev.synchronize();
            st.busy = false;
        }
    }

    pub fn mark(st: *HostStage) !void {
        try st.ev.record(st.s);
        st.busy = true;
    }

    pub fn deinit(st: *HostStage) void {
        if (st.busy) {
            st.ev.synchronize() catch {
                cuda.copy_source.retainPinned(st.d, st.host, st.s);
                st.ev.deinit();
                st.* = undefined;
                return;
            };
        }
        st.ev.deinit();
        st.host.free();
    }
};

/// Largest non-lm_head projection staged during load: BF16 mlp_gate [19968, 6656] (~266 MB).
const bf16_stage_bytes: usize = c.intermediate * c.hidden * 2 + 4096;
/// Largest non-lm_head NVFP4 projection: mlp_gate/up/down [19968, 6656] (~75 MB).
const nvfp4_stage_bytes: usize = c.intermediate * (c.hidden / 2 + c.hidden / 16) + 4096;

fn scalarSpan(ck: *Checkpoint, name: []const u8) !Checkpoint.Span {
    const m = ck.meta(name) orelse return error.MissingTensor;
    if (m.dtype != .f32 or m.len != 4) return error.UnexpectedTensor;
    return ck.expectSpan(name, .f32, m.shape[0..m.rank]);
}

fn readScalar(ck: *Checkpoint, name: []const u8) !f32 {
    const sp = try scalarSpan(ck, name);
    var raw: [4]u8 = undefined;
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = &raw }}, 1);
    return @bitCast(std.mem.readInt(u32, &raw, .little));
}

fn streamSpanToDev(ck: *const Checkpoint, sp: Checkpoint.Span, dst: u64, stages: []*HostStage) !void {
    var at: usize = 0;
    var turn: usize = 0;
    while (at < sp.len) {
        const st = stages[turn % stages.len];
        turn += 1;
        try st.wait();
        const n = @min(st.host.bytes.len, sp.len - at);
        try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + at, .dest = st.host.bytes[0..n] }}, 8);
        try st.d.check(st.d.api.cuMemcpyHtoDAsync_v2(dst + at, st.host.bytes.ptr, n, st.s.handle), "cuMemcpyHtoDAsync");
        try st.mark();
        at += n;
    }
}

/// Load one unsharded linear weight (ModelOpt NVFP4 if `<name>.weight_scale` exists, else BF16), using `hst` when given.
pub fn loadProj(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
) !Proj {
    return loadProjIntoStaged(gpa, d, s, k, ck, stage, null, name, n, k_in, buffers, total_bytes, null);
}

/// Like `loadProj`, optionally packing NVFP4 weights into caller-allocated `(words, tiles)` buffers.
pub fn loadProjInto(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
    into: ?[2]u64,
) !Proj {
    return loadProjIntoStaged(gpa, d, s, k, ck, stage, null, name, n, k_in, buffers, total_bytes, into);
}

pub fn loadProjStaged(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *Checkpoint,
    stage: *DeviceBuffer,
    hst: ?*HostStage,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
) !Proj {
    return loadProjIntoStaged(gpa, d, s, k, ck, stage, hst, name, n, k_in, buffers, total_bytes, null);
}

pub fn loadProjIntoStaged(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *Checkpoint,
    stage: *DeviceBuffer,
    hst: ?*HostStage,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
    into: ?[2]u64,
) !Proj {
    var w: Weights = .{ .gpa = gpa, .config = undefined, .buffers = buffers.*, .bytes = total_bytes.* };
    errdefer {
        buffers.* = w.buffers;
        total_bytes.* = w.bytes;
    }
    var sb: [256]u8 = undefined;
    const is_nvfp4 = ck.has(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{name}));
    const out = if (is_nvfp4) blk: {
        const codes_sp = try ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight", .{name}), .u8, &.{ n, k_in / 2 });
        const scales_sp = try ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ n, k_in / 16 });
        const g_sp = try scalarSpan(ck, try std.fmt.bufPrint(&sb, "{s}.weight_scale_2", .{name}));
        const act_name = try std.fmt.bufPrint(&sb, "{s}.input_scale", .{name});
        const has_act = ck.has(act_name);
        const act_sp: ?Checkpoint.Span = if (has_act) try scalarSpan(ck, act_name) else null;

        const codes_bytes = codes_sp.len;
        const scales_bytes = scales_sp.len;
        if (codes_bytes + scales_bytes > stage.len) return error.StageTooSmall;

        var g_raw: [4]u8 = undefined;
        var act_raw: [4]u8 = @splat(0);
        if (hst) |hs| if (codes_bytes + scales_bytes <= hs.host.bytes.len) {
            try hs.wait();
            var jobs_buf: [4]Checkpoint.ReadJob = undefined;
            var nj: usize = 0;
            jobs_buf[nj] = .{ .file_idx = codes_sp.file_idx, .offset = codes_sp.offset, .dest = hs.host.bytes[0..codes_bytes] };
            nj += 1;
            jobs_buf[nj] = .{ .file_idx = scales_sp.file_idx, .offset = scales_sp.offset, .dest = hs.host.bytes[codes_bytes..][0..scales_bytes] };
            nj += 1;
            jobs_buf[nj] = .{ .file_idx = g_sp.file_idx, .offset = g_sp.offset, .dest = &g_raw };
            nj += 1;
            if (act_sp) |asp| {
                jobs_buf[nj] = .{ .file_idx = asp.file_idx, .offset = asp.offset, .dest = &act_raw };
                nj += 1;
            }
            try ck.readParallel(jobs_buf[0..nj], 8);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(stage.ptr, hs.host.bytes.ptr, codes_bytes + scales_bytes, s.handle), "cuMemcpyHtoDAsync");
            try hs.mark();
        } else {
            var one = [_]*HostStage{hs};
            try streamSpanToDev(ck, codes_sp, stage.ptr, &one);
            try streamSpanToDev(ck, scales_sp, stage.ptr + codes_bytes, &one);
            try ck.readParallel(&.{.{ .file_idx = g_sp.file_idx, .offset = g_sp.offset, .dest = &g_raw }}, 1);
            if (act_sp) |asp| try ck.readParallel(&.{.{ .file_idx = asp.file_idx, .offset = asp.offset, .dest = &act_raw }}, 1);
        } else {
            const c_tmp = try gpa.alloc(u8, codes_bytes);
            defer gpa.free(c_tmp);
            const s_tmp = try gpa.alloc(u8, scales_bytes);
            defer gpa.free(s_tmp);
            try ck.readParallel(&.{
                .{ .file_idx = codes_sp.file_idx, .offset = codes_sp.offset, .dest = c_tmp },
                .{ .file_idx = scales_sp.file_idx, .offset = scales_sp.offset, .dest = s_tmp },
                .{ .file_idx = g_sp.file_idx, .offset = g_sp.offset, .dest = &g_raw },
            }, 8);
            if (act_sp) |asp| try ck.readParallel(&.{.{ .file_idx = asp.file_idx, .offset = asp.offset, .dest = &act_raw }}, 1);
            try stage.upload(0, c_tmp);
            try stage.upload(codes_bytes, s_tmp);
        }
        const g: f32 = @bitCast(std.mem.readInt(u32, &g_raw, .little));
        const words = if (into) |dst| dst[0] else try w.alloc(d, cuda.modelopt.padded(n) * (k_in / 2));
        const tiles = if (into) |dst| dst[1] else try w.alloc(d, cuda.modelopt.padded(n) * (k_in / 16));
        try k.pack.fp4LaneIn(s, stage.ptr, stage.ptr + codes_bytes, words, tiles, n, k_in, k.frag);
        if (hst == null) try s.synchronize();
        var q = cuda.nvfp4.weight(words, tiles, g, n, k_in);
        if (has_act) q.act = @bitCast(std.mem.readInt(u32, &act_raw, .little));
        break :blk Proj{ .nvfp4 = q };
    } else blk: {
        const sp = try ck.expectSpan(try std.fmt.bufPrint(&sb, "{s}.weight", .{name}), .bf16, &.{ n, k_in });
        if (sp.len > stage.len) return error.StageTooSmall;
        if (hst) |hs| {
            var one = [_]*HostStage{hs};
            try streamSpanToDev(ck, sp, stage.ptr, &one);
        } else {
            const raw = try gpa.alloc(u8, sp.len);
            defer gpa.free(raw);
            try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = raw }}, 8);
            try stage.upload(0, raw);
        }
        const out_ptr = try w.alloc(d, cuda.modelopt.padded(n) * k_in * 2);
        try k.pack.bf16Lane(s, stage.ptr, out_ptr, n, k_in);
        if (hst == null) try s.synchronize();
        break :blk Proj{ .bf16 = cuda.modelopt.bf16Weight(out_ptr, n, k_in) };
    };
    buffers.* = w.buffers;
    total_bytes.* = w.bytes;
    return out;
}

const ProjDesc = struct {
    n: usize,
    k: usize,
    codes: Checkpoint.Span,
    scales: Checkpoint.Span,
    g_span: Checkpoint.Span,
    act_span: ?Checkpoint.Span,
    codes_off: usize,
    scales_off: usize,
    g_off: usize,
    act_off: usize,
};

const LayerPlan = struct {
    norms: [4]Checkpoint.Span,
    norms_off: [4]usize,
    projs: [8]ProjDesc, // q, gate, k, v, o, mlp_gate, mlp_up, mlp_down
    total_bytes: usize,
};

fn planNvfp4Layer(ck: *Checkpoint, pre: []const u8, layer_idx: usize) !LayerPlan {
    var lp_buf: [128]u8 = undefined;
    const lp = try std.fmt.bufPrint(&lp_buf, "{s}layers.{d}.", .{ pre, layer_idx });
    var b: [256]u8 = undefined;
    var plan: LayerPlan = undefined;
    var off: usize = 0;

    const norm_names = [4][]const u8{
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
    };
    for (norm_names, 0..) |nm, ni| {
        const sp = try ck.expectSpan(try std.fmt.bufPrint(&b, "{s}{s}", .{ lp, nm }), .bf16, &.{c.hidden});
        off = std.mem.alignForward(usize, off, 16);
        plan.norms[ni] = sp;
        plan.norms_off[ni] = off;
        off += sp.len;
    }

    const Spec = struct { suffix: []const u8, n: usize, k: usize };
    const specs = [8]Spec{
        .{ .suffix = "self_attn.q_proj", .n = c.q_width, .k = c.hidden },
        .{ .suffix = "self_attn.gate_proj", .n = c.q_width, .k = c.hidden },
        .{ .suffix = "self_attn.k_proj", .n = c.kv_width, .k = c.hidden },
        .{ .suffix = "self_attn.v_proj", .n = c.kv_width, .k = c.hidden },
        .{ .suffix = "self_attn.o_proj", .n = c.hidden, .k = c.q_width },
        .{ .suffix = "mlp.gate_proj", .n = c.intermediate, .k = c.hidden },
        .{ .suffix = "mlp.up_proj", .n = c.intermediate, .k = c.hidden },
        .{ .suffix = "mlp.down_proj", .n = c.hidden, .k = c.intermediate },
    };
    for (specs, 0..) |sp_spec, pi| {
        const codes = try ck.expectSpan(try std.fmt.bufPrint(&b, "{s}{s}.weight", .{ lp, sp_spec.suffix }), .u8, &.{ sp_spec.n, sp_spec.k / 2 });
        const scales = try ck.expectSpan(try std.fmt.bufPrint(&b, "{s}{s}.weight_scale", .{ lp, sp_spec.suffix }), .f8_e4m3, &.{ sp_spec.n, sp_spec.k / 16 });
        const g_sp = try scalarSpan(ck, try std.fmt.bufPrint(&b, "{s}{s}.weight_scale_2", .{ lp, sp_spec.suffix }));
        const act_name = try std.fmt.bufPrint(&b, "{s}{s}.input_scale", .{ lp, sp_spec.suffix });
        const act_sp: ?Checkpoint.Span = if (ck.has(act_name)) try scalarSpan(ck, act_name) else null;

        off = std.mem.alignForward(usize, off, 256);
        const codes_off = off;
        off += codes.len;
        const scales_off = off;
        off += scales.len;
        off = std.mem.alignForward(usize, off, 4);
        const g_off = off;
        off += 4;
        const act_off = off;
        if (act_sp != null) off += 4;
        plan.projs[pi] = .{
            .n = sp_spec.n,
            .k = sp_spec.k,
            .codes = codes,
            .scales = scales,
            .g_span = g_sp,
            .act_span = act_sp,
            .codes_off = codes_off,
            .scales_off = scales_off,
            .g_off = g_off,
            .act_off = act_off,
        };
    }
    // Reserve tail space in the pinned host buffer for 4 converted f32 norms (4 * hidden * 4 bytes).
    off = std.mem.alignForward(usize, off, 256);
    plan.total_bytes = off + 4 * c.hidden * 4;
    return plan;
}

fn fillNvfp4Layer(ck: *const Checkpoint, plan: *const LayerPlan, dst: []u8) !void {
    var jobs: [4 + 8 * 4]Checkpoint.ReadJob = undefined;
    var nj: usize = 0;
    for (0..4) |ni| {
        const sp = plan.norms[ni];
        jobs[nj] = .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[plan.norms_off[ni]..][0..sp.len] };
        nj += 1;
    }
    for (plan.projs) |pr| {
        jobs[nj] = .{ .file_idx = pr.codes.file_idx, .offset = pr.codes.offset, .dest = dst[pr.codes_off..][0..pr.codes.len] };
        nj += 1;
        jobs[nj] = .{ .file_idx = pr.scales.file_idx, .offset = pr.scales.offset, .dest = dst[pr.scales_off..][0..pr.scales.len] };
        nj += 1;
        jobs[nj] = .{ .file_idx = pr.g_span.file_idx, .offset = pr.g_span.offset, .dest = dst[pr.g_off..][0..4] };
        nj += 1;
        if (pr.act_span) |asp| {
            jobs[nj] = .{ .file_idx = asp.file_idx, .offset = asp.offset, .dest = dst[pr.act_off..][0..4] };
            nj += 1;
        }
    }
    try ck.readParallel(jobs[0..nj], 8);
}

fn uploadBf16NormF32(w: *Weights, d: *const cuda.Driver, ck: *Checkpoint, hst: *HostStage, name: []const u8, add_one: bool, mult: f32) !u64 {
    const sp = try ck.expectSpan(name, .bf16, &.{c.hidden});
    const raw = try w.gpa.alloc(u8, sp.len);
    defer w.gpa.free(raw);
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = raw }}, 1);
    try hst.wait();
    const out: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hst.host.bytes[0 .. c.hidden * 4]));
    for (out, 0..) |*o, i| {
        const v = bfr.value(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        o.* = (if (add_one) 1.0 + v else v) * mult;
    }
    const dst = try w.alloc(d, c.hidden * 4);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, hst.host.bytes.ptr, c.hidden * 4, hst.s.handle), "cuMemcpyHtoDAsync");
    try hst.mark();
    return dst;
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, max_layers: ?usize) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .q_heads = c.query_heads,
        .kv_heads = c.kv_heads,
        .q_width = c.q_width,
        .kv_width = c.kv_width,
        .inter = c.intermediate,
    };
    errdefer w.deinit();
    var ck = try Checkpoint.openModelLazy(gpa, io, dir);
    defer ck.close();

    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    const nvfp4 = cfg.scheme == .nvfp4;
    if (!@import("builtin").is_test) {
        if (nvfp4) {
            std.log.info("Muse Glimmer 1.5 NVFP4 on CUDA: W4A16 decode and attention, W4A4 prompt MLP gate|up on sm_12x (vision tower skipped)", .{});
        } else {
            std.log.info("Muse Glimmer 1.5 BF16 on CUDA (vision tower skipped)", .{});
        }
    }

    const n = @min(max_layers orelse c.layers, c.layers);
    var b1: [256]u8 = undefined;

    if (!nvfp4) {
        var stage = try DeviceBuffer.alloc(d, bf16_stage_bytes);
        defer stage.free();
        var hst = try HostStage.init(d, s, 64 << 20);
        defer {
            s.synchronize() catch {};
            hst.deinit();
        }
        var one = [_]*HostStage{&hst};

        const eb_sp = try ck.expectSpan(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .bf16, &.{ c.vocab, c.hidden });
        w.embed_bf16 = try w.alloc(d, eb_sp.len);
        try streamSpanToDev(&ck, eb_sp, w.embed_bf16, &one);

        {
            const head_stage_bytes: usize = c.vocab * c.hidden * 2 + 4096;
            var head_stage = try DeviceBuffer.alloc(d, head_stage_bytes);
            defer head_stage.free();
            w.head = try loadProjStaged(gpa, d, s, k, &ck, &head_stage, &hst, "lm_head", c.vocab, c.hidden, &w.buffers, &w.bytes);
            try s.synchronize();
        }

        w.final_norm_scaled = try uploadBf16NormF32(&w, d, &ck, &hst, try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
        var qkn: [2 * c.head_dim]f32 = undefined;
        @memset(qkn[0..c.head_dim], cfg.qk_scale_factor);
        @memset(qkn[c.head_dim..], 1.0);
        w.qk_norms = try w.upload(d, std.mem.sliceAsBytes(&qkn));

        w.layers = try gpa.alloc(Layer, n);
        for (0..n) |i| {
            const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
            var b2: [256]u8 = undefined;
            w.layers[i] = .{
                .sliding = !c.isFull(i),
                .input_norm = try uploadBf16NormF32(&w, d, &ck, &hst, try std.fmt.bufPrint(&b2, "{s}input_layernorm.weight", .{lp}), true, 1.0),
                .post_attn_norm = try uploadBf16NormF32(&w, d, &ck, &hst, try std.fmt.bufPrint(&b2, "{s}post_attention_layernorm.weight", .{lp}), true, 1.0),
                .pre_ffn_norm = try uploadBf16NormF32(&w, d, &ck, &hst, try std.fmt.bufPrint(&b2, "{s}pre_feedforward_layernorm.weight", .{lp}), true, 1.0),
                .post_ffn_norm = try uploadBf16NormF32(&w, d, &ck, &hst, try std.fmt.bufPrint(&b2, "{s}post_feedforward_layernorm.weight", .{lp}), true, 1.0),
                .q = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}self_attn.q_proj", .{lp}), c.q_width, c.hidden, &w.buffers, &w.bytes),
                .k = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}self_attn.k_proj", .{lp}), c.kv_width, c.hidden, &w.buffers, &w.bytes),
                .v = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}self_attn.v_proj", .{lp}), c.kv_width, c.hidden, &w.buffers, &w.bytes),
                .gate = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}self_attn.gate_proj", .{lp}), c.q_width, c.hidden, &w.buffers, &w.bytes),
                .o = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}self_attn.o_proj", .{lp}), c.hidden, c.q_width, &w.buffers, &w.bytes),
                .mlp_gate = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}mlp.gate_proj", .{lp}), c.intermediate, c.hidden, &w.buffers, &w.bytes),
                .mlp_up = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}mlp.up_proj", .{lp}), c.intermediate, c.hidden, &w.buffers, &w.bytes),
                .mlp_down = try loadProjStaged(gpa, d, s, k, &ck, &stage, &hst, try std.fmt.bufPrint(&b2, "{s}mlp.down_proj", .{lp}), c.hidden, c.intermediate, &w.buffers, &w.bytes),
            };
        }
        try s.synchronize();
        return w;
    }

    // NVFP4 fast path: double-buffered pinned host staging + background multi-threaded reader overlapping I/O with async H2D + GPU pack.
    const plans = try gpa.alloc(LayerPlan, n);
    defer gpa.free(plans);
    var host_cap: usize = 64 << 20;
    for (0..n) |i| {
        plans[i] = try planNvfp4Layer(&ck, pre, i);
        host_cap = @max(host_cap, std.mem.alignForward(usize, plans[i].total_bytes, 4096));
    }

    var stage = try DeviceBuffer.alloc(d, nvfp4_stage_bytes);
    defer stage.free();
    var hst0 = try HostStage.init(d, s, host_cap);
    defer {
        s.synchronize() catch {};
        hst0.deinit();
    }
    var hst1 = try HostStage.init(d, s, host_cap);
    defer {
        s.synchronize() catch {};
        hst1.deinit();
    }
    var both = [_]*HostStage{ &hst0, &hst1 };

    // 1. Embeddings (NVFP4)
    {
        const ec = try ck.expectSpan(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .u8, &.{ c.vocab, c.hidden / 2 });
        const es = try ck.expectSpan(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale", .{pre}), .f8_e4m3, &.{ c.vocab, c.hidden / 16 });
        const s2 = try readScalar(&ck, try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale_2", .{pre}));
        const codes_ptr = try w.alloc(d, ec.len);
        const scales_ptr = try w.alloc(d, es.len);
        try streamSpanToDev(&ck, ec, codes_ptr, &both);
        try streamSpanToDev(&ck, es, scales_ptr, &both);
        w.embed_nvfp4 = .{ .codes = codes_ptr, .scales = scales_ptr, .scale2 = s2 };
    }

    // 2. lm_head (temporary staging buffer freed immediately after packing)
    {
        const codes_sp = try ck.expectSpan("lm_head.weight", .u8, &.{ c.vocab, c.hidden / 2 });
        const scales_sp = try ck.expectSpan("lm_head.weight_scale", .f8_e4m3, &.{ c.vocab, c.hidden / 16 });
        const g = try readScalar(&ck, "lm_head.weight_scale_2");
        const has_act = ck.has("lm_head.input_scale");
        const act_val: f32 = if (has_act) try readScalar(&ck, "lm_head.input_scale") else 0;

        const head_stage_bytes: usize = codes_sp.len + scales_sp.len + 4096;
        var head_stage = try DeviceBuffer.alloc(d, head_stage_bytes);
        defer head_stage.free();
        try streamSpanToDev(&ck, codes_sp, head_stage.ptr, &both);
        try streamSpanToDev(&ck, scales_sp, head_stage.ptr + codes_sp.len, &both);
        const words = try w.alloc(d, cuda.modelopt.padded(c.vocab) * (c.hidden / 2));
        const tiles = try w.alloc(d, cuda.modelopt.padded(c.vocab) * (c.hidden / 16));
        try k.pack.fp4LaneIn(s, head_stage.ptr, head_stage.ptr + codes_sp.len, words, tiles, c.vocab, c.hidden, k.frag);
        try s.synchronize();
        hst0.busy = false;
        hst1.busy = false;
        var q = cuda.nvfp4.weight(words, tiles, g, c.vocab, c.hidden);
        if (has_act) q.act = act_val;
        w.head = .{ .nvfp4 = q };
    }

    // 3. Final norm + QK norm scales
    w.final_norm_scaled = try uploadBf16NormF32(&w, d, &ck, &hst0, try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
    var qkn: [2 * c.head_dim]f32 = undefined;
    @memset(qkn[0..c.head_dim], cfg.qk_scale_factor);
    @memset(qkn[c.head_dim..], 1.0);
    w.qk_norms = try w.upload(d, std.mem.sliceAsBytes(&qkn));
    try hst0.wait();

    // 4. Decoder layers: background reader fills slot (i+1)&1 while main thread enqueues GPU H2D + pack from slot i&1.
    w.layers = try gpa.alloc(Layer, n);
    if (n > 0) {
        const SlotState = enum(u8) { free, ready, failed };
        const Pipe = struct {
            io: std.Io,
            ck: *const Checkpoint,
            plans: []const LayerPlan,
            bufs: [2][]u8,
            mutex: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            state: [2]SlotState = .{ .free, .free },
            stop: bool = false,

            fn reader(p: *@This()) void {
                for (p.plans, 0..) |*plan, idx| {
                    const sl = idx & 1;
                    p.mutex.lockUncancelable(p.io);
                    while (p.state[sl] != .free and !p.stop) p.cond.waitUncancelable(p.io, &p.mutex);
                    const abort = p.stop;
                    p.mutex.unlock(p.io);
                    if (abort) return;

                    fillNvfp4Layer(p.ck, plan, p.bufs[sl]) catch {
                        p.mutex.lockUncancelable(p.io);
                        p.state[sl] = .failed;
                        p.cond.broadcast(p.io);
                        p.mutex.unlock(p.io);
                        return;
                    };

                    p.mutex.lockUncancelable(p.io);
                    p.state[sl] = .ready;
                    p.cond.broadcast(p.io);
                    p.mutex.unlock(p.io);
                }
            }
        };

        var pipe: Pipe = .{
            .io = io,
            .ck = &ck,
            .plans = plans,
            .bufs = .{ hst0.host.bytes, hst1.host.bytes },
        };
        const reader_th = std.Thread.spawn(.{}, Pipe.reader, .{&pipe}) catch null;
        defer {
            pipe.mutex.lockUncancelable(io);
            pipe.stop = true;
            pipe.cond.broadcast(io);
            pipe.mutex.unlock(io);
            if (reader_th) |th| th.join();
        }

        const attn_widths = [4]usize{ c.q_width, c.q_width, c.kv_width, c.kv_width };
        const attn_total_n = 2 * c.q_width + 2 * c.kv_width;
        if (c.q_width % 128 != 0 or c.kv_width % 128 != 0) return error.UnexpectedTensor;

        for (0..n) |i| {
            const sl = i & 1;
            const st = both[sl];
            const plan = &plans[i];

            if (reader_th != null) {
                pipe.mutex.lockUncancelable(io);
                while (pipe.state[sl] == .free) pipe.cond.waitUncancelable(io, &pipe.mutex);
                const st_val = pipe.state[sl];
                pipe.mutex.unlock(io);
                if (st_val == .failed) return error.ShortRead;
            } else {
                try st.wait();
                try fillNvfp4Layer(&ck, plan, st.host.bytes);
            }

            const hbytes = st.host.bytes;
            // Convert 4 BF16 norms -> f32 into the reserved tail of this pinned slot and upload in 1 async H2D.
            const norm_f32_off = plan.total_bytes - 4 * c.hidden * 4;
            const norm_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, hbytes[norm_f32_off..][0 .. 4 * c.hidden * 4]));
            for (0..4) |ni| {
                const src = hbytes[plan.norms_off[ni]..][0 .. c.hidden * 2];
                const dst_n = norm_f32[ni * c.hidden ..][0..c.hidden];
                for (dst_n, 0..) |*o, j| o.* = 1.0 + bfr.value(std.mem.readInt(u16, src[2 * j ..][0..2], .little));
            }
            const norms_dev = try w.alloc(d, 4 * c.hidden * 4);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(norms_dev, hbytes.ptr + norm_f32_off, 4 * c.hidden * 4, s.handle), "cuMemcpyHtoDAsync");

            // Pack [q | gate | k | v] into one contiguous buffer, then o, mlp_gate, mlp_up, mlp_down.
            const attn_words = try w.alloc(d, attn_total_n * (c.hidden / 2));
            const attn_tiles = try w.alloc(d, attn_total_n * (c.hidden / 16));
            var parts: [8]Proj = undefined;
            var attn_row: usize = 0;
            for (0..8) |pi| {
                const pr = plan.projs[pi];
                const words = if (pi < 4) attn_words + attn_row * (c.hidden / 2) else try w.alloc(d, cuda.modelopt.padded(pr.n) * (pr.k / 2));
                const tiles = if (pi < 4) attn_tiles + attn_row * (c.hidden / 16) else try w.alloc(d, cuda.modelopt.padded(pr.n) * (pr.k / 16));
                if (pi < 4) attn_row += attn_widths[pi];

                // codes_off and scales_off are contiguous in hbytes -> 1 async H2D copy per projection!
                const copy_len = pr.codes.len + pr.scales.len;
                try d.check(d.api.cuMemcpyHtoDAsync_v2(stage.ptr, hbytes.ptr + pr.codes_off, copy_len, s.handle), "cuMemcpyHtoDAsync");
                try k.pack.fp4LaneIn(s, stage.ptr, stage.ptr + pr.codes.len, words, tiles, pr.n, pr.k, k.frag);

                const g: f32 = @bitCast(std.mem.readInt(u32, hbytes[pr.g_off..][0..4], .little));
                var q = cuda.nvfp4.weight(words, tiles, g, pr.n, pr.k);
                if (pr.act_span != null) q.act = @bitCast(std.mem.readInt(u32, hbytes[pr.act_off..][0..4], .little));
                parts[pi] = .{ .nvfp4 = q };
            }
            try st.mark();

            const g_qg = parts[0].nvfp4.scale;
            const qg_ok = parts[1].nvfp4.scale == g_qg;
            const g_kv = parts[2].nvfp4.scale;
            const kv_ok = parts[3].nvfp4.scale == g_kv;
            const shared = qg_ok and kv_ok and g_qg == g_kv;
            const qg_rows = 2 * c.q_width;
            const kv_rows = 2 * c.kv_width;
            w.layers[i] = .{
                .sliding = !c.isFull(i),
                .input_norm = norms_dev,
                .post_attn_norm = norms_dev + 1 * c.hidden * 4,
                .pre_ffn_norm = norms_dev + 2 * c.hidden * 4,
                .post_ffn_norm = norms_dev + 3 * c.hidden * 4,
                .q = parts[0],
                .gate = parts[1],
                .k = parts[2],
                .v = parts[3],
                .o = parts[4],
                .mlp_gate = parts[5],
                .mlp_up = parts[6],
                .mlp_down = parts[7],
                .qkvg = if (shared) .{ .nvfp4 = cuda.nvfp4.weight(attn_words, attn_tiles, g_qg, attn_total_n, c.hidden) } else null,
                .qg = if (qg_ok) .{ .nvfp4 = cuda.nvfp4.weight(attn_words, attn_tiles, g_qg, qg_rows, c.hidden) } else null,
                .kv = if (kv_ok) .{ .nvfp4 = cuda.nvfp4.weight(attn_words + qg_rows * (c.hidden / 2), attn_tiles + qg_rows * (c.hidden / 16), g_kv, kv_rows, c.hidden) } else null,
            };

            // Release the previous slot (whose GPU H2D is now done) so the reader can overlap layer i+1 into it!
            if (reader_th != null and i > 0) {
                const prev = (i - 1) & 1;
                try both[prev].wait();
                pipe.mutex.lockUncancelable(io);
                pipe.state[prev] = .free;
                pipe.cond.broadcast(io);
                pipe.mutex.unlock(io);
            }
        }
        // Release the last two slots so reader exits cleanly before join.
        if (reader_th != null) {
            try s.synchronize();
            hst0.busy = false;
            hst1.busy = false;
            pipe.mutex.lockUncancelable(io);
            pipe.state = .{ .free, .free };
            pipe.cond.broadcast(io);
            pipe.mutex.unlock(io);
        } else {
            try s.synchronize();
        }
    } else {
        try s.synchronize();
    }
    return w;
}
