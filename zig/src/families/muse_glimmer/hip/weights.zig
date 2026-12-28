//! Muse Glimmer 1.5's ModelOpt NVFP4 text checkpoint on one HIP device: projections as WMMA records, f32 norms.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");

const Proj = ops.Proj;
const wmma = hip.nvfp4_wmma;
const bfr = core.bf16_round;
const Checkpoint = core.checkpoint.Checkpoint;
const Span = Checkpoint.Span;
const ReadJob = Checkpoint.ReadJob;

const read_threads: usize = 8;

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1 + w
    post_attn_norm: u64,
    pre_ffn_norm: u64,
    post_ffn_norm: u64,
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: usize = 0,
    /// The embedding stays as stored: the gather reads one row's codes and scales.
    embed: ops.Table = undefined,
    head: Proj = undefined,
    /// f32 [hidden] = norm.weight * output_multiplier: the final RMSNorm with the head's multiplier folded in.
    final_norm: u64 = 0,
    /// f32 [64]: RoPE inverse frequencies of the sliding layers, as transformers computes them.
    inv: u64 = 0,
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, r: *const hip.Runtime, bytes: []const u8) !u64 {
        var b = try hip.DeviceBuffer.fromHost(r, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.base();
    }

    fn keep(w: *Weights, b: hip.DeviceBuffer) !u64 {
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.base();
    }
};

/// RoPE inverse frequencies 1 / theta^(2i / 128) in f32, as transformers' default rope computes them.
pub fn inverseFrequencies(theta: f64) [ops.head_dim / 2]f32 {
    var out: [ops.head_dim / 2]f32 = undefined;
    const base: f32 = @floatCast(theta);
    for (&out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(ops.head_dim));
        v.* = 1.0 / std.math.pow(f32, base, e);
    }
    return out;
}

const ScaleKind = enum { none, col, g128, fp8_col };

const ProjSpan = struct {
    codes: Span,
    scales: Span,
    global: Span,
    n: usize,
    k: usize,
    scale_kind: ScaleKind,
};

const LayerPlan = struct {
    norms: [4]Span,
    projs: [8]ProjSpan,
};

const LayerSlotLayout = struct {
    norm_bf16_off: [4]usize,
    norm_f32_off: usize,
    codes_off: [8]usize,
    scales_off: [8]usize,
    global_off: [8]usize,
    total_bytes: usize,
    max_proj_stage_bytes: usize,

    fn compute() LayerSlotLayout {
        const a = std.mem.alignForward;
        var out: LayerSlotLayout = undefined;
        var off: usize = 0;
        for (0..4) |j| {
            out.norm_bf16_off[j] = off;
            off = a(usize, off + c.hidden * 2, 256);
        }
        out.norm_f32_off = off;
        off = a(usize, off + 4 * c.hidden * 4, 256);
        const shapes = [8][2]usize{
            .{ c.q_width, c.hidden },
            .{ c.kv_width, c.hidden },
            .{ c.kv_width, c.hidden },
            .{ c.q_width, c.hidden },
            .{ c.hidden, c.q_width },
            .{ c.intermediate, c.hidden },
            .{ c.intermediate, c.hidden },
            .{ c.hidden, c.intermediate },
        };
        var max_stage: usize = 0;
        for (shapes, 0..) |sh, j| {
            const c_len = sh[0] * (sh[1] / 2);
            const s_len = sh[0] * (sh[1] / 16);
            out.codes_off[j] = off;
            off = a(usize, off + c_len, 256);
            out.scales_off[j] = off;
            off = a(usize, off + s_len, 256);
            out.global_off[j] = off;
            off = a(usize, off + 4, 256);
            const stage_need = a(usize, c_len, 256) + s_len;
            max_stage = @max(max_stage, stage_need);
        }
        out.total_bytes = off;
        out.max_proj_stage_bytes = max_stage;
        return out;
    }
};

fn expectProj(ck: *Checkpoint, name: []const u8, n: usize, k: usize, scale_kind: ScaleKind) !ProjSpan {
    if (!wmma.fits(n, k)) return error.UnexpectedMuseGlimmerShape;
    var buf: [192]u8 = undefined;
    const codes = try ck.expectSpan(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ n, k / 2 });
    const scales = try ck.expectSpan(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ n, k / 16 });
    const gname = try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name});
    const gmeta = ck.meta(gname) orelse return error.MissingTensor;
    if (gmeta.dtype != .f32 or gmeta.len != 4) return error.UnexpectedMuseGlimmerTensor;
    const global = try ck.expectSpan(gname, .f32, gmeta.shape[0..gmeta.rank]);
    return .{ .codes = codes, .scales = scales, .global = global, .n = n, .k = k, .scale_kind = scale_kind };
}

fn readScalar(ck: *const Checkpoint, sp: Span) !f32 {
    var raw: [4]u8 = undefined;
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = &raw }}, 1);
    const v: f32 = @bitCast(std.mem.readInt(u32, &raw, .little));
    if (!std.math.isFinite(v) or v <= 0) return error.UnexpectedMuseGlimmerTensor;
    return v;
}

fn checkNoE4m3Nan(bytes: []const u8) !void {
    const V = 32;
    const mask: @Vector(V, u8) = @splat(0x7f);
    var i: usize = 0;
    while (i + V <= bytes.len) : (i += V) {
        const v: @Vector(V, u8) = bytes[i..][0..V].*;
        if (@reduce(.Or, (v & mask) == mask)) return error.UnexpectedMuseGlimmerTensor;
    }
    while (i < bytes.len) : (i += 1) {
        if ((bytes[i] & 0x7f) == 0x7f) return error.UnexpectedMuseGlimmerTensor;
    }
}

const StageBuf = struct {
    bytes: []u8,
    pinned: ?hip.HostBuffer = null,
    heap: ?[]align(64) u8 = null,

    fn alloc(gpa: std.mem.Allocator, r: *const hip.Runtime, n: usize) !StageBuf {
        if (hip.HostBuffer.alloc(r, n)) |hb| {
            return .{ .bytes = hb.bytes, .pinned = hb };
        } else |_| {
            const mem = try gpa.alignedAlloc(u8, .@"64", n);
            return .{ .bytes = mem, .heap = mem };
        }
    }

    fn free(self: *StageBuf, gpa: std.mem.Allocator) void {
        if (self.pinned) |*hb| hb.free();
        if (self.heap) |mem| gpa.free(mem);
        self.* = undefined;
    }
};

/// Streams `sp` from disk into `dev_dst` using the two host staging buffers in chunks with multi-threaded pread.
fn streamSpanToDevice(
    r: *const hip.Runtime,
    stream: hip.Stream,
    ck: *const Checkpoint,
    sp: Span,
    dev_dst: u64,
    hosts: *[2]StageBuf,
    done: *[2]hip.Event,
    busy: *[2]bool,
    check_e4m3_nan: bool,
) !void {
    const chunk_cap = hosts[0].bytes.len;
    var off: usize = 0;
    var slot: usize = 0;
    while (off < sp.len) : (slot ^= 1) {
        const n = @min(chunk_cap, sp.len - off);
        if (busy[slot]) {
            try done[slot].synchronize();
            busy[slot] = false;
        }
        try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + off, .dest = hosts[slot].bytes[0..n] }}, read_threads);
        if (check_e4m3_nan) try checkNoE4m3Nan(hosts[slot].bytes[0..n]);
        try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_dst + off), hosts[slot].bytes.ptr, n, stream.handle));
        try done[slot].record(stream);
        busy[slot] = true;
        off += n;
    }
}

fn readLayerInto(ck: *const Checkpoint, plan: *const LayerPlan, layout: LayerSlotLayout, dst: []u8) !void {
    var jobs: [4 + 8 * 3]ReadJob = undefined;
    var n: usize = 0;
    for (plan.norms, 0..) |sp, j| {
        jobs[n] = .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[layout.norm_bf16_off[j]..][0..sp.len] };
        n += 1;
    }
    for (plan.projs, 0..) |p, j| {
        jobs[n] = .{ .file_idx = p.codes.file_idx, .offset = p.codes.offset, .dest = dst[layout.codes_off[j]..][0..p.codes.len] };
        n += 1;
        jobs[n] = .{ .file_idx = p.scales.file_idx, .offset = p.scales.offset, .dest = dst[layout.scales_off[j]..][0..p.scales.len] };
        n += 1;
        jobs[n] = .{ .file_idx = p.global.file_idx, .offset = p.global.offset, .dest = dst[layout.global_off[j]..][0..4] };
        n += 1;
    }
    try ck.readParallel(jobs[0..n], read_threads);
}

const BgRead = struct {
    ck: *const Checkpoint,
    plan: *const LayerPlan,
    layout: LayerSlotLayout,
    dst: []u8,
    err: ?anyerror = null,

    fn run(self: *BgRead) void {
        readLayerInto(self.ck, self.plan, self.layout, self.dst) catch |e| {
            self.err = e;
        };
    }
};

fn enqueueProj(
    w: *Weights,
    r: *const hip.Runtime,
    stream: hip.Stream,
    kernels: *const wmma.Kernels,
    fp8: *const hip.nvfp4_fp8.Kernels,
    mg_ops: *const ops.Ops,
    dev_stage: u64,
    host_codes: [*]const u8,
    host_scales: [*]const u8,
    host_global: *const [4]u8,
    p: ProjSpan,
) !Proj {
    const global: f32 = @bitCast(std.mem.readInt(u32, host_global, .little));
    if (!std.math.isFinite(global) or global <= 0) return error.UnexpectedMuseGlimmerTensor;
    const scales_dev_off = std.mem.alignForward(usize, p.codes.len, 256);
    const dev_codes = dev_stage;
    const dev_scales = dev_stage + scales_dev_off;
    try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_codes), host_codes, p.codes.len, stream.handle));
    try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_scales), host_scales, p.scales.len, stream.handle));
    var pack = try hip.DeviceBuffer.alloc(r, wmma.packBytes(p.n, p.k));
    errdefer pack.free();
    try kernels.pack(r, dev_codes, dev_scales, pack.base(), p.n, p.k, stream.handle);
    var cf = try hip.DeviceBuffer.alloc(r, p.n * @sizeOf(f32));
    errdefer cf.free();
    try fp8.colFold(r, pack.base(), p.n, p.k, cf.base(), stream.handle);
    const col_scale: u64 = switch (p.scale_kind) {
        .none => 0,
        .col, .fp8_col, .g128 => blk: {
            const count: usize = if (p.scale_kind == .g128) (p.k / 128) * p.n else p.n;
            const mode: c_int = switch (p.scale_kind) {
                .col => 0,
                .fp8_col => 1,
                .g128 => 2,
                .none => unreachable,
            };
            var cs = try hip.DeviceBuffer.alloc(r, count * @sizeOf(f32));
            errdefer cs.free();
            try mg_ops.colScale(stream, dev_codes, dev_scales, cs.base(), p.n, p.k, mode);
            break :blk try w.keep(cs);
        },
    };
    return .{
        .pack = try w.keep(pack),
        .cfold = try w.keep(cf),
        .col_scale = col_scale,
        .global = global,
        .n = p.n,
        .k = p.k,
    };
}

/// The NVFP4 text decoder and head; a BF16 checkpoint is refused (this family serves the ModelOpt one on HIP).
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    r: *const hip.Runtime,
    dir: []const u8,
    kernels: *const wmma.Kernels,
    fp8: *const hip.nvfp4_fp8.Kernels,
    mg_ops: *const ops.Ops,
    stream: hip.Stream,
) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    if (cfg.scheme != .nvfp4) return error.MuseGlimmerHipNeedsNvfp4;
    var w: Weights = .{ .gpa = gpa, .config = cfg };
    errdefer w.deinit();

    var ck = try Checkpoint.openModelLazy(gpa, io, dir);
    defer ck.close();

    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;

    // Validate every tensor header upfront before allocating device/pinned staging buffers.
    const embed_sp = try expectProj(&ck, try std.fmt.bufPrint(&b1, "{s}embed_tokens", .{pre}), c.vocab, c.hidden, .none);
    const head_sp = try expectProj(&ck, "lm_head", c.vocab, c.hidden, .none);
    const final_norm_sp = try ck.expectSpan(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), .bf16, &.{c.hidden});

    const plans = try gpa.alloc(LayerPlan, c.layers);
    defer gpa.free(plans);
    for (plans, 0..) |*pl, i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        const n = struct {
            fn at(buf: []u8, p: []const u8, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "{s}{s}", .{ p, s });
            }
        }.at;
        pl.* = .{
            .norms = .{
                try ck.expectSpan(try n(&b2, lp, "input_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "post_attention_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "pre_feedforward_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "post_feedforward_layernorm.weight"), .bf16, &.{c.hidden}),
            },
            .projs = .{
                try expectProj(&ck, try n(&b2, lp, "self_attn.q_proj"), c.q_width, c.hidden, .none),
                try expectProj(&ck, try n(&b2, lp, "self_attn.k_proj"), c.kv_width, c.hidden, .none),
                try expectProj(&ck, try n(&b2, lp, "self_attn.v_proj"), c.kv_width, c.hidden, .none),
                try expectProj(&ck, try n(&b2, lp, "self_attn.gate_proj"), c.q_width, c.hidden, .col),
                try expectProj(&ck, try n(&b2, lp, "self_attn.o_proj"), c.hidden, c.q_width, .none),
                try expectProj(&ck, try n(&b2, lp, "mlp.gate_proj"), c.intermediate, c.hidden, if (i >= 4 and i + 1 < c.layers) .fp8_col else .col),
                try expectProj(&ck, try n(&b2, lp, "mlp.up_proj"), c.intermediate, c.hidden, if (i >= 4 and i + 1 < c.layers) .fp8_col else .col),
                try expectProj(&ck, try n(&b2, lp, "mlp.down_proj"), c.hidden, c.intermediate, if (i >= 4 and i + 1 < c.layers) .col else if (i >= 2 and i < 4) .g128 else .none),
            },
        };
    }

    const layout = LayerSlotLayout.compute();
    var hosts: [2]StageBuf = undefined;
    hosts[0] = try StageBuf.alloc(gpa, r, layout.total_bytes);
    errdefer hosts[0].free(gpa);
    hosts[1] = try StageBuf.alloc(gpa, r, layout.total_bytes);
    errdefer hosts[1].free(gpa);
    if (hosts[0].pinned == null or hosts[1].pinned == null) {
        std.log.info("muse_glimmer hip: pinned staging unavailable, falling back to pageable host buffer ({d} MiB)", .{layout.total_bytes >> 20});
    }
    defer {
        stream.synchronize() catch {};
        hosts[1].free(gpa);
        hosts[0].free(gpa);
    }
    var done: [2]hip.Event = undefined;
    done[0] = try hip.Event.init(r, false);
    errdefer done[0].deinit();
    done[1] = try hip.Event.init(r, false);
    errdefer done[1].deinit();
    defer {
        done[1].deinit();
        done[0].deinit();
    }
    var busy: [2]bool = .{ false, false };

    // Embedding: stream codes & scales directly into permanent device buffers (and check E4M3 NaN for drafter Taps).
    {
        var emb_c = try hip.DeviceBuffer.alloc(r, embed_sp.codes.len);
        errdefer emb_c.free();
        var emb_s = try hip.DeviceBuffer.alloc(r, embed_sp.scales.len);
        errdefer emb_s.free();
        try streamSpanToDevice(r, stream, &ck, embed_sp.codes, emb_c.base(), &hosts, &done, &busy, false);
        try streamSpanToDevice(r, stream, &ck, embed_sp.scales, emb_s.base(), &hosts, &done, &busy, true);
        const emb_g = try readScalar(&ck, embed_sp.global);
        w.embed = .{ .codes = try w.keep(emb_c), .scales = try w.keep(emb_s), .global = emb_g, .k = c.hidden };
    }

    // lm_head: stream into temporary device buffers, pack + colFold, sync & release temporaries before layer stage.
    {
        var hc = try hip.DeviceBuffer.alloc(r, head_sp.codes.len);
        defer hc.free();
        var hs = try hip.DeviceBuffer.alloc(r, head_sp.scales.len);
        defer hs.free();
        errdefer stream.synchronize() catch {};
        try streamSpanToDevice(r, stream, &ck, head_sp.codes, hc.base(), &hosts, &done, &busy, false);
        try streamSpanToDevice(r, stream, &ck, head_sp.scales, hs.base(), &hosts, &done, &busy, false);
        const hg = try readScalar(&ck, head_sp.global);
        var pack = try hip.DeviceBuffer.alloc(r, wmma.packBytes(c.vocab, c.hidden));
        errdefer pack.free();
        try kernels.pack(r, hc.base(), hs.base(), pack.base(), c.vocab, c.hidden, stream.handle);
        var cf = try hip.DeviceBuffer.alloc(r, c.vocab * @sizeOf(f32));
        errdefer cf.free();
        try fp8.colFold(r, pack.base(), c.vocab, c.hidden, cf.base(), stream.handle);
        try stream.synchronize();
        busy = .{ false, false };
        w.head = .{ .pack = try w.keep(pack), .cfold = try w.keep(cf), .col_scale = 0, .global = hg, .n = c.vocab, .k = c.hidden };
    }

    // Final norm + RoPE inverse frequencies.
    {
        var raw_fn: [c.hidden * 2]u8 = undefined;
        try ck.readParallel(&.{.{ .file_idx = final_norm_sp.file_idx, .offset = final_norm_sp.offset, .dest = &raw_fn }}, 1);
        var out_fn: [c.hidden]f32 = undefined;
        for (&out_fn, 0..) |*o, j| o.* = bfr.value(std.mem.readInt(u16, raw_fn[2 * j ..][0..2], .little)) * cfg.output_multiplier;
        w.final_norm = try w.upload(r, std.mem.sliceAsBytes(&out_fn));
        const inv = inverseFrequencies(cfg.rope_theta);
        w.inv = try w.upload(r, std.mem.sliceAsBytes(&inv));
    }

    // Reusable single-projection device staging buffer for all 52 layers.
    var dev_stage = try hip.DeviceBuffer.alloc(r, layout.max_proj_stage_bytes);
    defer {
        stream.synchronize() catch {};
        dev_stage.free();
    }

    w.layers = try gpa.alloc(Layer, c.layers);
    // Prime slot 0 with layer 0.
    try readLayerInto(&ck, &plans[0], layout, hosts[0].bytes);

    for (w.layers, 0..) |*l, i| {
        const cur: usize = i & 1;
        const nxt: usize = 1 - cur;
        var bg: BgRead = undefined;
        var bg_thread: ?std.Thread = null;
        errdefer if (bg_thread) |th| th.join();

        if (i + 1 < c.layers) {
            if (busy[nxt]) {
                try done[nxt].synchronize();
                busy[nxt] = false;
            }
            bg = .{ .ck = &ck, .plan = &plans[i + 1], .layout = layout, .dst = hosts[nxt].bytes };
            bg_thread = std.Thread.spawn(.{}, BgRead.run, .{&bg}) catch null;
            if (bg_thread == null) try readLayerInto(&ck, &plans[i + 1], layout, hosts[nxt].bytes);
        }

        const hb = hosts[cur].bytes;
        // Convert all 4 layer norms to f32 inside pinned memory and upload in one async transfer.
        const norms_f32: [*]f32 = @ptrCast(@alignCast(hb.ptr + layout.norm_f32_off));
        for (0..4) |nj| {
            const raw = hb[layout.norm_bf16_off[nj]..][0 .. c.hidden * 2];
            const dst_f32 = norms_f32[nj * c.hidden ..][0..c.hidden];
            for (dst_f32, 0..) |*o, k| o.* = 1.0 + bfr.value(std.mem.readInt(u16, raw[2 * k ..][0..2], .little));
        }
        var norm_buf = try hip.DeviceBuffer.alloc(r, 4 * c.hidden * @sizeOf(f32));
        errdefer norm_buf.free();
        try hip.runtime.check(r.api.hipMemcpyHtoDAsync(norm_buf.ptr, hb.ptr + layout.norm_f32_off, 4 * c.hidden * @sizeOf(f32), stream.handle));
        const norm_base = try w.keep(norm_buf);
        const norm_stride = c.hidden * @sizeOf(f32);

        const pl = &plans[i];
        var projs: [8]Proj = undefined;
        for (pl.projs, 0..) |p, pj| {
            projs[pj] = try enqueueProj(
                &w,
                r,
                stream,
                kernels,
                fp8,
                mg_ops,
                dev_stage.base(),
                hb.ptr + layout.codes_off[pj],
                hb.ptr + layout.scales_off[pj],
                hb[layout.global_off[pj]..][0..4],
                p,
            );
        }
        try done[cur].record(stream);
        busy[cur] = true;
        l.* = .{
            .sliding = !c.isFull(i),
            .input_norm = norm_base,
            .post_attn_norm = norm_base + norm_stride,
            .pre_ffn_norm = norm_base + 2 * norm_stride,
            .post_ffn_norm = norm_base + 3 * norm_stride,
            .q = projs[0],
            .k = projs[1],
            .v = projs[2],
            .gate = projs[3],
            .o = projs[4],
            .mlp_gate = projs[5],
            .mlp_up = projs[6],
            .mlp_down = projs[7],
        };

        if (bg_thread) |th| {
            th.join();
            bg_thread = null;
            if (bg.err) |e| return e;
        }
    }

    try stream.synchronize();
    return w;
}

test "muse_glimmer hip: rope inverse frequencies start at one and fall to theta^(-126/128)" {
    const inv = inverseFrequencies(500000.0);
    try std.testing.expectEqual(@as(f32, 1), inv[0]);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(std.math.pow(f64, 500000.0, -126.0 / 128.0))), inv[63], 1e-5);
}
