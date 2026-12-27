//! Muse Glimmer 1.5 on one HIP device: weights, the paged KV, scratch, and the forward over row segments.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
pub const kv = @import("kv.zig");
const plan = @import("plan.zig");
const Scratch = plan.Scratch;
const Round = plan.Round;
const Part = plan.Part;

const Allocator = std.mem.Allocator;
const DeviceBuffer = hip.DeviceBuffer;
const attn = hip.mg_attention;
const pre = hip.mg_prefill;

/// Rows a decode or verify forward takes at most (all streams' windows together).
pub const round_rows = 256;
/// Default prompt chunk on gfx12 (fills 64 CUs on prefill attention); narrows if VRAM is tight.
pub const default_chunk: usize = 4096;
/// Device bytes kept free past the planned buffers.
const reserve: usize = 768 << 20;
/// What `grow` leaves free past the reserve: a full load's transients (prefill, drafts, images) still leave this much.
const floor: usize = 256 << 20;

/// Rows of one stream in a forward: its page table row, its tokens and the position of the first.
pub const Segment = struct {
    slot: usize,
    tokens: []const u32,
    p0: usize,
    /// Image rows (bf16 [n, hidden], already normed) replacing placeholder rows after the embedding norm.
    splice: ?Splice = null,
};

/// Vision splice hook: `spans` copy rows of `rows` over the segment's rows.
pub const Splice = struct {
    rows: u64,
    spans: []const Span,
    pub const Span = struct { at: usize, from: usize, n: usize };
};

/// DFlash-2 taps: `h` is bf16 [rows, hidden], the output of layer `layer` for the forward's rows in segment order.
pub const TapSink = struct {
    ctx: *anyopaque,
    layers: []const u32,
    take: *const fn (ctx: *anyopaque, layer: u32, h: u64, segments: []const Segment, stream: hip.Stream) anyerror!void,
    takePlan: ?*const fn (ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, stream: hip.Stream) anyerror!void = null,
};

pub const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    blas: hip.blas.Blas,
    ops: ops.Ops,
    w: wts.Weights,
    launcher: hip.Launcher,
    pre_mod: hip.Module,
    pre: pre.Kernels,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    scratch: Scratch,
    meta: [2]hip.HostBuffer,
    meta_done: [2]hip.abi.Event = .{ null, null },
    meta_used: [2]bool = .{ false, false },
    meta_idx: u1 = 0,
    kv: kv.Kv,
    /// Whether `size` has made the scratch, the metadata buffer and the pages.
    sized: bool = false,
    /// The round's verify groups and, per layer kind, its partials' chunk stride and verify blocks.
    round: Round = .{},
    graphs: Graphs,
    graphs_on: bool = true,
    calibrating: bool = false,
    post_q8_max_m: usize = 1,
    chunk: usize,
    window: usize,
    taps: ?TapSink = null,
    /// The prompt cache's device bytes and the states it keeps at most (0: any number).
    cache_bytes: usize = 0,
    cache_slots: usize = 0,
    /// What the global pages were sized in, for the startup line.
    budget: Budget = .{},

    /// Device bytes the global pages could take, and the bytes held back from them.
    pub const Budget = struct { room: usize = 0, reserve: usize = 0 };

    /// `cache_gib`: --prompt-cache-gib (null: at most 1 GiB past the rings); `spare`, `stream_spare`: drafter bytes.
    pub const Options = struct { window: usize, streams: usize, chunk: usize = default_chunk, fixed: bool = false, narrow: bool = false, cache_gib: ?f64 = null, cache_slots: usize = 0, spare: usize = 0, stream_spare: usize = 0 };

    /// `open` then `size`: the weights, then the pages in what the device has left.
    pub fn load(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: Options) !*Engine {
        const e = try open(a, io, dev, dir);
        errdefer e.deinit();
        try e.size(o);
        return e;
    }

    /// The device, kernels and weights; no pages until `size` (what else the device holds loads in between).
    pub fn open(a: Allocator, io: std.Io, dev: hip.Device, dir: []const u8) !*Engine {
        const e = try a.create(Engine);
        errdefer a.destroy(e);
        e.gpa = a;
        e.io = io;
        e.chunk = 0;
        e.window = 0;
        e.sized = false;
        e.meta_done = .{ null, null };
        e.meta_used = .{ false, false };
        e.meta_idx = 0;
        e.cache_bytes = 0;
        e.cache_slots = 0;
        e.budget = .{};
        e.taps = null;
        e.graphs = Graphs.init(a);
        errdefer e.graphs.deinit();
        e.graphs_on = dev.policy.graphsOn();
        e.calibrating = false;
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        _ = try hip.Device.kernelCaps(&e.driver, dev.index);
        e.ctx = try hip.Context.init(&e.driver, dev.index);
        errdefer e.ctx.deinit();
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.blas = try hip.blas.Blas.open(e.stream);
        errdefer e.blas.close();
        e.ops = try ops.Ops.load(&e.driver, dev.index);
        errdefer e.ops.unload();
        e.launcher = try hip.Launcher.load(&e.driver, dev.policy.choices(), hip.kernels.images);
        errdefer e.launcher.unload();
        if (!e.launcher.nvfp4_wmma.wmma12 or !e.launcher.nvfp4_fp8.wmma12) return error.MuseGlimmerHipNeedsGfx12;
        e.pre_mod = try hip.Module.load(&e.driver, hip.kernels.images[@backingInt(hip.kernels.Group.mg_prefill)]);
        errdefer e.pre_mod.unload();
        e.pre = try pre.Kernels.load(e.pre_mod, hip.kernels.arch);
        if (!e.pre.gfx12) return error.MuseGlimmerHipNeedsGfx12;
        e.post_q8_max_m = postQ8Limit(&e.driver, &e.ctx, &e.launcher.nvfp4_fp8);
        e.w = try wts.load(a, io, &e.driver, dir, &e.launcher.nvfp4_wmma, &e.launcher.nvfp4_fp8, &e.ops, e.stream);
        errdefer e.w.deinit();
        e.arena = try hip.Arena.init(&e.driver, 8 << 20);
        errdefer e.arena.deinit();
        e.drawer = try serve.draw.Drawer.init(a, &e.driver, .bf16, c.vocab, round_rows);
        errdefer e.drawer.deinit();
        e.round = .{};
        return e;
    }

    /// The scratch, a ring a stream, the wide ring and the prompt cache, then every byte left as shared global pages.
    pub fn size(e: *Engine, o: Options) !void {
        if (e.sized) return error.Invalid;
        if (o.window == 0 or o.streams == 0 or o.chunk < round_rows) return error.Invalid;
        try e.ctx.makeCurrent();
        kv.full_cache = try parseFullCache();
        const free = (try e.ctx.memInfo()).free -| reserve -| o.spare;
        // kept prompt states live in pinned host memory (snap.zig): the device gives them nothing
        const room = free;
        const chunk = plan.pickChunk(room, o.window, o.streams, o.chunk, o.narrow, o.stream_spare);
        const fit = plan.fitStreams(room, o.window, o.streams, chunk, o.stream_spare);
        if (fit == 0 or (o.fixed and fit != o.streams)) return error.MuseGlimmerCachesDoNotFit;
        const left = room - plan.fixedBytes(o.window, fit, chunk, o.stream_spare);
        const cache = try cacheAsked(o.cache_gib) orelse default_cache;
        const pages = @min(left / kv.fullPageBytes(), fit * kv.pagesFor(o.window), plan.max_pages);
        e.budget = .{ .room = left, .reserve = reserve };
        e.chunk = chunk;
        e.window = o.window;
        e.scratch.buffer = try DeviceBuffer.alloc(&e.driver, Scratch.bytes(chunk, o.window));
        errdefer e.scratch.buffer.free();
        _ = try Scratch.plan(chunk, o.window, &e.scratch);
        try check(&e.driver, e.driver.api.hipMemset(@ptrFromInt(e.scratch.post_ticket), 0, 2 * @sizeOf(u32)));
        try check(&e.driver, e.driver.api.hipMemset(@ptrFromInt(e.scratch.pair_ticket), 0, Scratch.pairTicketBytes(chunk)));
        e.meta[0] = try hip.HostBuffer.alloc(&e.driver, plan.metaBytes(chunk));
        errdefer e.meta[0].free();
        e.meta[1] = try hip.HostBuffer.alloc(&e.driver, plan.metaBytes(chunk));
        errdefer e.meta[1].free();
        e.meta_done = .{ null, null };
        e.meta_used = .{ false, false };
        e.meta_idx = 0;
        try check(&e.driver, e.driver.api.hipEventCreateWithFlags(&e.meta_done[0], hip.abi.event_disable_timing));
        errdefer _ = e.driver.api.hipEventDestroy(e.meta_done[0]);
        try check(&e.driver, e.driver.api.hipEventCreateWithFlags(&e.meta_done[1], hip.abi.event_disable_timing));
        errdefer _ = e.driver.api.hipEventDestroy(e.meta_done[1]);
        e.cache_bytes = cache;
        e.cache_slots = o.cache_slots;
        e.kv = try kv.Kv.init(e.gpa, &e.driver, kv.Plan.of(o.window, chunk, round_rows, fit, pages));
        e.sized = true;
    }

    /// Once all else has loaded: the free bytes past `keep`, the reserve and the floor become more pages.
    pub fn grow(e: *Engine, keep: usize) !usize {
        const free = (try e.ctx.memInfo()).free;
        const fit = e.kv.plan.streams;
        const most = @min(fit * kv.pagesFor(e.window), plan.max_pages);
        const extra = (free -| reserve -| floor -| keep) / kv.fullPageBytes();
        const pages = @min(e.kv.plan.pages + extra, most);
        e.budget = .{ .room = e.kv.plan.poolBytes() + (free -| reserve -| floor -| keep), .reserve = reserve + floor };
        if (pages <= e.kv.plan.pages) return 0;
        const had = e.kv.plan.pages;
        try e.stream.synchronize();
        e.meta_used = .{ false, false };
        try e.kv.grow(e.gpa, &e.driver, @intCast(pages));
        // captured graphs hold the old pages' addresses
        e.graphs.deinit();
        e.graphs = Graphs.init(e.gpa);
        return pages - had;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        if (e.graphs.rounds > 0) {
            std.log.info("muse_glimmer HIP graphs: captured={d} replayed={d} rounds={d}", .{ e.graphs.captured, e.graphs.replayed, e.graphs.rounds });
        }
        e.graphs.deinit();
        if (e.sized) {
            e.kv.deinit(e.gpa);
            for (e.meta_done) |ev| if (ev != null) {
                _ = e.driver.api.hipEventDestroy(ev);
            };
            e.meta[1].free();
            e.meta[0].free();
            e.scratch.buffer.free();
        }
        e.drawer.deinit();
        e.arena.deinit();
        e.pre_mod.unload();
        e.launcher.unload();
        e.w.deinit();
        e.ops.unload();
        e.blas.close();
        e.stream.deinit();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    /// Streams the pages were planned for: one page table row each.
    pub fn streams(e: *const Engine) usize {
        return e.kv.plan.streams;
    }

    pub fn drawOps(e: *Engine) hip.ops.Ops {
        return .{ .l = &e.launcher, .bf16 = true, .stream = e.stream.handle, .arena = &e.arena };
    }

    /// out = (xq, xsc) times the records via batch-invariant W4A8 FP8 WMMA for decode/verify rows.
    fn projectDecode(e: *Engine, xq: u64, xsc: u64, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        var fp: [hip.nvfp4_fp8.most_parts]hip.nvfp4_fp8.Part = undefined;
        for (ps, outs, 0..) |p, o, i| fp[i] = p.partFp8(o);
        return e.launcher.nvfp4_fp8.go(&e.driver, xq, xsc, rows, k, fp[0..ps.len], epi, e.stream.handle);
    }

    /// Hidden E4M3 scratch in `d.x` (disjoint from `d.xq`/`d.xsc` for fused post-add and SwiGLU-q256 tails).
    fn hiddenQ8(e: *const Engine, prompt: bool) Scratch.Q8 {
        return if (prompt) e.scratch.promptHiddenQ8(e.chunk) else e.scratch.decodeHiddenQ8();
    }

    /// o = x . p via BLK256 FP8 WMMA, then h += rms(o)*pw and fused next-projection E4M3 quantization into `next_q8`.
    fn projectAddDecode(e: *Engine, x: u64, in_q8: Scratch.Q8, next_q8: Scratch.Q8, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64, prequant: bool) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        if (!prequant) try e.launcher.nvfp4_fp8.quantXBlk256(&e.driver, x, k, rows, k, in_q8.xq, in_q8.xsc, e.stream.handle);
        if (rows <= e.post_q8_max_m and (k <= 8192 or rows <= 48) and p.n == hip.nvfp4_fp8.post_q8_width) {
            return e.launcher.nvfp4_fp8.goBlk256PostQ8(&e.driver, in_q8.xq, in_q8.xsc, rows, k, p.partFp8(d.o), .{
                .h = d.h,
                .pw = pw,
                .nw = nw,
                .xq = next_q8.xq,
                .xsc = next_q8.xsc,
                .ticket = d.post_ticket,
                .peps = cfg.post_norm_eps,
                .neps = cfg.rms_norm_eps,
            }, e.stream.handle);
        }
        const fp = [_]hip.nvfp4_fp8.Part{p.partFp8(d.o)};
        try e.launcher.nvfp4_fp8.goBlk256(&e.driver, in_q8.xq, in_q8.xsc, rows, k, &fp, .bf16, e.stream.handle);
        return e.ops.postAddRmsQ8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, next_q8.xq, next_q8.xsc, rows, c.hidden);
    }

    /// out = x times the records via exact BF16 prompt GEMM.
    fn projectPrompt(e: *Engine, x: u64, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        return e.projectPromptLd(x, k, ps, outs, k, rows, epi);
    }

    fn projectPromptLd(e: *Engine, x: u64, ldx: usize, ps: []const ops.Proj, outs: []const u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !void {
        var wp: [hip.nvfp4_wmma.most_parts]hip.nvfp4_wmma.Part = undefined;
        for (ps, outs, 0..) |p, o, i| wp[i] = p.part(o);
        var a = try plan.gemmArgs(x, wp[0..ps.len], k, rows, epi);
        a.ldx = @intCast(ldx);
        if (epi == .swiglu) return e.pre.swiglu(&e.driver, a, e.stream.handle);
        try e.pre.gemm(&e.driver, a, e.stream.handle);
    }

    /// Prompt attention output stride: +32 bf16 (+64 B) avoids 4 KiB-aliased DRAM/L2 banking in attend and o_proj
    /// by reusing dead `d.k + d.v` immediately after `d.att` (0 B extra VRAM).
    fn attStride(e: *const Engine, rows: usize, prompt: bool) usize {
        if (!prompt) return c.q_width;
        const pad = c.q_width + 32;
        return if (rows * pad * 2 <= e.scratch.act - e.scratch.att) pad else c.q_width;
    }

    fn i8Scratch(e: *const Engine, k: usize, rows: usize) struct { q: u64, xsc: u64 } {
        const q_buf = e.scratch.q;
        const xsc_buf = std.mem.alignForward(u64, q_buf + rows * k, 256);
        const need = (xsc_buf - q_buf) + (k / @as(usize, @intCast(pre.k_i8_group))) * rows * 4;
        // During l.o (`k <= hidden`), only `d.q` is dead (`d.att` is still read); during `mlp_down`, `d.q..d.att` are all dead.
        const cap = if (k <= c.hidden) e.chunk * c.q_width * 2 else e.scratch.k - e.scratch.q;
        std.debug.assert(need <= cap);
        return .{ .q = q_buf, .xsc = xsc_buf };
    }

    fn i8ActScratch(e: *const Engine, rows: usize) struct { q: u64, xsc: u64 } {
        const q_buf = e.scratch.act;
        const xsc_buf = std.mem.alignForward(u64, q_buf + rows * c.hidden, 256);
        const need = (xsc_buf - q_buf) + (c.hidden / @as(usize, @intCast(pre.k_i8_group))) * rows * 4;
        std.debug.assert(need <= e.chunk * c.intermediate * 2);
        return .{ .q = q_buf, .xsc = xsc_buf };
    }

    /// Intermediate G=128 int8 activations `(q, xsc_t)` in `d.act` (84.35 MB <= 163.58 MB at chunk=4096, 0 B extra VRAM).
    fn i8ActInterScratch(e: *const Engine, rows: usize) struct { q: u64, xsc: u64 } {
        const q_buf = e.scratch.act;
        const xsc_buf = std.mem.alignForward(u64, q_buf + rows * c.intermediate, 256);
        const need = (xsc_buf - q_buf) + (c.intermediate / @as(usize, @intCast(pre.k_i8_group))) * rows * 4;
        std.debug.assert(need <= e.chunk * c.intermediate * 2);
        return .{ .q = q_buf, .xsc = xsc_buf };
    }

    /// W4A8 INT8 prompt projection over pre-quantized `(q_buf, xsc_buf)` with per-column (`!w128`) or per-G=128 (`w128`) weight scales.
    fn projectI8At(e: *Engine, projs: []const ops.Proj, out: u64, q_buf: u64, xsc_buf: u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi, w128: bool) !void {
        var parts: [2]hip.nvfp4_wmma.Part = undefined;
        for (projs, 0..) |p, i| parts[i] = p.part(out);
        var a = try plan.gemmArgs(q_buf, parts[0..projs.len], k, rows, epi);
        a.xsc = xsc_buf;
        for (projs, 0..) |p, i| a.seg[i].c = p.col_scale;
        if (w128) {
            if (epi == .swiglu) return e.pre.swigluI8W128(&e.driver, a, e.stream.handle);
            return e.pre.gemmI8W128(&e.driver, a, e.stream.handle);
        }
        if (epi == .swiglu) return e.pre.swigluI8(&e.driver, a, e.stream.handle);
        try e.pre.gemmI8(&e.driver, a, e.stream.handle);
    }

    /// W4A8 INT8 prompt projection over pre-quantized `(q_buf, xsc_buf)` in dead `d.q..d.att` scratch.
    fn projectI8Quantized(e: *Engine, projs: []const ops.Proj, out: u64, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi, w128: bool) !void {
        const s = e.i8Scratch(k, rows);
        try e.projectI8At(projs, out, s.q, s.xsc, k, rows, epi, w128);
    }

    /// o = x . p (exact BF16 prompt GEMM) then h += rms(o)*pw, writing bf16 `d.x` and G=128 int8 into dead `d.act`.
    fn projectAddDual(e: *Engine, x: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const act_s = e.i8ActScratch(rows);
        try e.projectPrompt(x, &.{p}, &.{d.o}, k, rows, .bf16);
        try e.ops.postAddRmsQuantI8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, act_s.q, act_s.xsc, rows);
    }

    /// W4A8 INT8 prompt `mlp_down`: quantize `x` into dead `d.q..d.att`, run `gemmI8`/`gemmI8W128`, then fused dual norm into `d.x` + dead `d.act`.
    fn projectAddI8Dual(e: *Engine, x: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64, w128: bool) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const s = e.i8Scratch(k, rows);
        const act_s = e.i8ActScratch(rows);
        try e.pre.quantI8_128(&e.driver, x, @intCast(k), @intCast(rows), @intCast(k), s.q, s.xsc, e.stream.handle);
        try e.projectI8At(&.{p}, d.o, s.q, s.xsc, k, rows, .bf16, w128);
        try e.ops.postAddRmsQuantI8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, act_s.q, act_s.xsc, rows);
    }

    /// W4A8 INT8 prompt `mlp_down` over already-quantized `(q_buf, xsc_buf)` (from fused SwiGLU+Q128 in `d.act`),
    /// then fused dual norm into `d.x` + next layer's `d.act` scratch.
    fn projectAddI8PreQuantized(e: *Engine, q_buf: u64, xsc_buf: u64, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const act_s = e.i8ActScratch(rows);
        try e.projectI8At(&.{p}, d.o, q_buf, xsc_buf, k, rows, .bf16, false);
        try e.ops.postAddRmsQuantI8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, d.x, act_s.q, act_s.xsc, rows);
    }

    /// o = x . p then fused h += rms(o)*pw and G=128 int8 quantization of rms(h)*nw into dead `d.q` scratch.
    fn projectAddQuantI8(e: *Engine, x: u64, ldx: usize, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const s = e.i8Scratch(c.hidden, rows);
        try e.projectPromptLd(x, ldx, &.{p}, &.{d.o}, k, rows, .bf16);
        try e.ops.postAddRmsQuantI8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, 0, s.q, s.xsc, rows);
    }

    /// o = x . p then fused h += rms(o)*pw and per-row FP8 e4m3 quantization of rms(h)*nw into dead `d.q` scratch.
    fn projectAddQuantFp8(e: *Engine, x: u64, ldx: usize, p: ops.Proj, k: usize, rows: usize, pw: u64, nw: u64) !void {
        const d = e.scratch;
        const cfg = &e.w.config;
        const s = e.i8Scratch(c.hidden, rows);
        try e.projectPromptLd(x, ldx, &.{p}, &.{d.o}, k, rows, .bf16);
        try e.ops.postAddRmsQuantFp8(e.stream, d.o, d.h, pw, cfg.post_norm_eps, nw, cfg.rms_norm_eps, 0, s.q, s.xsc, rows);
    }

    /// Fused W4A8 FP8 SwiGLU + G=128 INT8 quantizer over pre-quantized FP8 `(q, xsc)` in `d.q`, writing `(q_out, xsc_t)` to `d.act`.
    fn projectFp8SwigluQ128(e: *Engine, projs: []const ops.Proj, q_out: u64, xsc_out: u64, k: usize, rows: usize) !void {
        const s = e.i8Scratch(k, rows);
        const parts = [_]hip.nvfp4_wmma.Part{ projs[0].part(q_out), projs[1].part(xsc_out) };
        var a = try plan.gemmArgs(s.q, &parts, k, rows, .swiglu);
        a.xsc = s.xsc;
        a.seg[0].c = projs[0].col_scale;
        a.seg[1].c = projs[1].col_scale;
        try e.pre.swigluFp8Q128(&e.driver, a, e.stream.handle);
    }

    /// Whether `seg`'s prompt rows and their sliding window fit in `seg.slot`'s own ring without aliasing.
    pub fn fitsRing(e: *const Engine, seg: Segment) bool {
        return attn.spanPages(@intCast(seg.p0), @intCast(seg.tokens.len), c.sliding_window) <= e.kv.plan.wrap;
    }

    /// The rows' ids, positions, table rows and verify groups to the device; the round's plan per layer kind.
    fn uploadMeta(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool) !void {
        // Double-buffered pinned host staging: wait only on this slot's previous HtoD copy event, never draining GPU compute.
        const idx = e.meta_idx;
        e.meta_idx ^= 1;
        if (e.meta_used[idx]) try check(&e.driver, e.driver.api.hipEventSynchronize(e.meta_done[idx]));
        const host = e.meta[idx].slice(u8);
        const cap = if (prompt) e.chunk else round_rows;
        const m = plan.metaViews(host, cap);
        var at: usize = 0;
        for (segments) |s| {
            for (s.tokens, 0..) |t, i| {
                m.ids[at + i] = @intCast(t);
                m.pos[at + i] = @intCast(s.p0 + i);
                m.slot[at + i] = @intCast(s.slot);
                m.rows[at + i] = .{ .pos = @intCast(s.p0 + i), .seq = if (use_wide) 0 else @intCast(s.slot) };
            }
            at += s.tokens.len;
        }
        const d = e.scratch;
        const h = host.ptr;
        if (prompt) {
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.ids), h, rows * 4, e.stream.handle));
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.pos), h + cap * 4, rows * 4, e.stream.handle));
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.slot), h + cap * 8, rows * 4, e.stream.handle));
            try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.meta), h + cap * 12, rows * 8, e.stream.handle));
            try check(&e.driver, e.driver.api.hipEventRecord(e.meta_done[idx], e.stream.handle));
            e.meta_used[idx] = true;
            return;
        }
        const n = try attn.buildGroups(m.rows[0..rows], m.groups);
        e.round = .{ .groups = @intCast(n), .verify = n < rows, .distinct_seqs = n == segments.len };
        e.round.chunks, e.round.supers, e.round.max_group = plan.plansFor(m.rows[0..rows], m.groups[0..n]);
        e.round.split = rows * @max(e.round.chunks[0], e.round.chunks[1]) > Scratch.units(e.window);
        if (e.round.split) e.round.subs = try plan.splitRound(m.rows[0..rows], m.groups[0..n], Scratch.units(e.window), &e.round.parts);
        try check(&e.driver, e.driver.api.hipMemcpyHtoDAsync(@ptrFromInt(d.rmeta), h, Scratch.round_meta_groups + n * 8, e.stream.handle));
        try check(&e.driver, e.driver.api.hipEventRecord(e.meta_done[idx], e.stream.handle));
        e.meta_used[idx] = true;
    }

    /// QK norms and RoPE into `qn` and layer `li`'s pages; a prompt chunk (`at`: its stream) into the wide ring.
    fn qkKv(e: *Engine, li: usize, inv: u64, rows: usize, prompt: bool, at: ?usize) !void {
        const d = e.scratch;
        const ma = d.metaAddrs(prompt);
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, at != null);
        const cfg = &e.w.config;
        const tables = if (at) |slot| e.kv.promptRow(kind, slot) else e.kv.table(kind);
        const table_ld: c_int = @intCast(if (at != null and kind == .ring) e.kv.plan.wide else e.kv.plan.ld(kind));
        switch (pool.cache) {
            .bf16 => return e.ops.qkKv(e.stream, .{ .q = d.q, .k = d.k, .v = d.v, .meta = ma.meta, .inv = inv, .q_out = d.qn, .tables = tables, .kpool = pool.k, .vpool = pool.v, .qk_scale = cfg.qk_scale_factor, .eps = cfg.rms_norm_eps, .table_ld = table_ld, .wrap = @intCast(pool.wrap), .count = pool.count }, rows),
            .i8_wht => return e.ops.qkKvI8Wht(e.stream, .{ .q = d.q, .k = d.k, .v = d.v, .meta = ma.meta, .inv = inv, .q_out = d.qn, .tables = tables, .kpool = pool.k, .vpool = pool.v, .kscale = pool.kscale, .vscale = pool.vscale, .qk_scale = cfg.qk_scale_factor, .eps = cfg.rms_norm_eps, .table_ld = table_ld, .wrap = @intCast(pool.wrap), .count = pool.count }, rows),
            .fp8 => {
                try e.ops.qk(e.stream, d.q, d.k, ma.pos, inv, cfg.qk_scale_factor, cfg.rms_norm_eps, d.qn, d.k, rows);
                const w: attn.Write = .{ .k = d.k, .v = d.v, .meta = ma.meta, .tables = tables, .table_ld = @intCast(e.kv.plan.ld(kind)), .rows = @intCast(rows) };
                return attn.kvWrite(&e.launcher, pool, w, e.stream.handle);
            },
        }
    }

    /// Prefill (wide ring or per-slot segments) or decode/verify and merge over the pages qkKv filled (or fused QK).
    fn attend(e: *Engine, li: usize, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, slot: usize, qk: ?attn.QkParams) !void {
        const d = e.scratch;
        const s = e.stream.handle;
        const kind = kv.kindOf(li);
        const pool = e.kv.pool(li, use_wide);
        const table = e.kv.table(kind);
        const ld = e.kv.plan.ld(kind);
        const window = kv.windowOf(kind);
        const rows32: u32 = @intCast(rows);
        if (prompt) {
            const o_ld: u32 = @intCast(e.attStride(rows, true));
            if (use_wide) {
                const row = e.kv.promptRow(kind, slot);
                const chunk: attn.Chunk = .{ .q = d.qn, .gate = d.g, .out = d.att, .o_ld = o_ld, .table = row, .rows = rows32, .p0 = 0, .p0_dev = d.pos, .window = window };
                return attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
            }
            var row_off: usize = 0;
            for (segments) |seg| {
                const q_off = @as(u64, row_off) * c.q_width * 2;
                const o_off = @as(u64, row_off) * o_ld * 2;
                const chunk: attn.Chunk = .{ .q = d.qn + q_off, .gate = d.g + q_off, .out = d.att + o_off, .o_ld = o_ld, .table = e.kv.slotRow(kind, seg.slot), .rows = @intCast(seg.tokens.len), .p0 = @intCast(seg.p0), .window = window };
                try attn.prefill(&e.launcher, pool, chunk, softmax_scale, s);
                row_off += seg.tokens.len;
            }
            return;
        }
        const ma = d.metaAddrs(false);
        const k = @backingInt(kind);
        const q_src = if (qk != null) d.q else d.qn;
        const whole: Part = .{ .r0 = 0, .r1 = rows32, .g0 = 0, .g1 = e.round.groups, .max_group = e.round.max_group, .chunks = e.round.chunks, .supers = e.round.supers };
        // a round past the partials' rows times chunks runs as row parts, whole verify groups each, one after another
        for (if (e.round.split) e.round.parts[0..e.round.subs] else (&whole)[0..1]) |p| {
            const q = @as(u64, p.r0) * c.q_width * 2;
            const r: attn.Rows = .{ .q = q_src + q, .meta = ma.meta + @as(u64, p.r0) * 8, .tables = table, .table_ld = ld, .rows = p.r1 - p.r0, .window = window, .max_chunks = p.chunks[k], .part_o = d.part_o, .part_ml = d.part_ml };
            const mq8: attn.MergeQ8 = .{ .gate = d.g + q, .xq = d.xq + @as(u64, p.r0) * c.q_width, .xsc = d.xsc + @as(u64, p.r0) * (c.q_width / 256) * 4 };
            const is_verify = p.g1 - p.g0 < p.r1 - p.r0;
            const can_q8 = (pool.cache == .bf16 or pool.cache == .i8_wht) and (window == 0 or window >= 256);
            if (is_verify and p.chunks[k] == 1 and can_q8 and (pool.cache != .i8_wht or p.g1 - p.g0 > 8)) {
                if (qk) |qp| try attn.verifyQ8Qk(&e.launcher, pool, r, mq8, qp, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, softmax_scale, s) else try attn.verifyQ8(&e.launcher, pool, r, mq8, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, softmax_scale, s);
            } else if (!is_verify and p.chunks[k] >= 1 and p.chunks[k] <= 4 and can_q8 and !(pool.cache == .i8_wht and qk != null and p.chunks[k] > 1 and @as(u64, r.rows) * p.chunks[k] <= 32)) {
                if (qk) |qp| try attn.decodeQ8Qk(&e.launcher, pool, r, mq8, qp, softmax_scale, s) else try attn.decodeQ8(&e.launcher, pool, r, mq8, softmax_scale, s);
            } else {
                if (is_verify) {
                    if (qk) |qp| try attn.verifyForQk(&e.launcher, pool, r, qp, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, p.supers[k], p.max_group, softmax_scale, s) else try attn.verifyFor(&e.launcher, pool, r, ma.groups + @as(u64, p.g0) * 8, p.g1 - p.g0, p.supers[k], p.max_group, softmax_scale, s);
                } else if (qk) |qp| try attn.decodeQk(&e.launcher, pool, r, qp, softmax_scale, s) else try attn.decode(&e.launcher, pool, r, softmax_scale, s);
                try attn.mergeQ8For(&e.launcher, pool.cache, r, mq8, s);
            }
        }
    }

    /// Checks the segments: distinct slots, positions inside the window, tokens in the vocabulary, rows in range.
    pub fn validate(e: *const Engine, segments: []const Segment, prompt: bool) !usize {
        if (segments.len == 0) return error.Invalid;
        var rows: usize = 0;
        for (segments, 0..) |s, i| {
            if (s.tokens.len == 0 or s.slot >= e.streams() or s.p0 + s.tokens.len > e.window) return error.Invalid;
            if (s.p0 + s.tokens.len > e.kv.covered(s.slot)) return error.PastLease;
            for (segments[0..i]) |prev| if (prev.slot == s.slot) return error.Invalid;
            for (s.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
            rows += s.tokens.len;
        }
        if (rows > (if (prompt) e.chunk else round_rows)) return error.Invalid;
        if (prompt and segments.len > 1) {
            for (segments) |s| if (!e.fitsRing(s)) return error.Invalid;
        }
        return rows;
    }

    fn graphKey(e: *const Engine, rows: usize, prompt: bool, slot: usize) GraphKey {
        if (prompt) {
            return .{
                .rows = @intCast(rows),
                .groups = 0,
                .verify_w = 0,
                .chunks = .{ 0, 0 },
                .supers = .{ 0, 0 },
                .taps = e.taps != null,
                .prompt = true,
                .slot = @intCast(slot),
                .fused_qk = false,
            };
        }
        const vw: u8 = if (!e.round.verify) 0 else if (e.round.max_group <= 4) 4 else if (e.round.max_group <= 8) 8 else 16;
        return .{
            .rows = @intCast(rows),
            .groups = @intCast(e.round.groups),
            .verify_w = vw,
            .chunks = .{ @intCast(e.round.chunks[0]), @intCast(e.round.chunks[1]) },
            .supers = .{ @intCast(e.round.supers[0]), @intCast(e.round.supers[1]) },
            .taps = e.taps != null,
            .prompt = false,
            .slot = 0,
            .fused_qk = e.round.distinct_seqs,
        };
    }

    const Capture = struct {
        e: *Engine,
        rows: usize,
        prompt: bool,
        slot: usize,
        fn run(x: Capture) anyerror!void {
            return x.e.forwardLayers(&.{}, x.rows, x.prompt, x.prompt, x.slot);
        }
    };

    /// The 52 decoder layers + taps: graph-capturable without splice (wide prompt uses p0_dev + takePlan).
    fn forwardLayers(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, use_wide: bool, slot: usize) !void {
        const d = e.scratch;
        const ma = d.metaAddrs(prompt);
        const s = e.stream;
        const cfg = &e.w.config;
        const hidden = c.hidden;
        try e.ops.embedNorm(s, ma.ids, e.w.embed, d.h, rows, cfg.rms_norm_eps);
        var at: usize = 0;
        for (segments) |seg| {
            if (seg.splice) |sp| for (sp.spans) |span| {
                if (span.at + span.n > seg.tokens.len) return error.Invalid;
                try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.h + (at + span.at) * hidden * 2), @ptrFromInt(sp.rows + span.from * hidden * 2), span.n * hidden * 2, s.handle));
            };
            at += seg.tokens.len;
        }
        const hq = e.hiddenQ8(prompt);
        const oq: Scratch.Q8 = .{ .xq = d.xq, .xsc = d.xsc };
        const mq: Scratch.Q8 = .{ .xq = d.xq, .xsc = d.xsc };
        if (prompt) {
            try e.ops.rms(s, d.h, e.w.layers[0].input_norm, d.x, rows, hidden, cfg.rms_norm_eps);
            const act_s = e.i8ActScratch(rows);
            try e.pre.quantI8_128(&e.driver, d.x, @intCast(hidden), @intCast(rows), @intCast(hidden), act_s.q, act_s.xsc, s.handle);
        } else {
            try e.ops.rmsQ8(s, d.h, e.w.layers[0].input_norm, hq.xq, hq.xsc, rows, hidden, cfg.rms_norm_eps);
        }
        for (e.w.layers, 0..) |l, li| {
            if (prompt) {
                try e.projectPrompt(d.x, &.{ l.q, l.k, l.v }, &.{ d.q, d.k, d.v }, hidden, rows, .bf16);
                const act_s = e.i8ActScratch(rows);
                try e.projectI8At(&.{l.gate}, d.g, act_s.q, act_s.xsc, hidden, rows, .bf16, false);
            } else {
                try e.projectDecode(hq.xq, hq.xsc, &.{ l.q, l.k, l.v, l.gate }, &.{ d.q, d.k, d.v, d.g }, hidden, rows, .bf16);
            }
            const inv = if (l.sliding) e.w.inv else 0;
            const cache = e.kv.pool(li, use_wide).cache;
            const qk: ?attn.QkParams = if (!prompt and !e.round.split and e.round.distinct_seqs and (cache == .bf16 or cache == .i8_wht)) .{ .k = d.k, .v = d.v, .inv = inv, .qk_scale = cfg.qk_scale_factor, .eps = cfg.rms_norm_eps } else null;
            if (qk == null) try e.qkKv(li, inv, rows, prompt, if (use_wide) slot else null);
            try e.attend(li, segments, rows, prompt, use_wide, slot, qk);
            const next = if (li + 1 < c.layers) e.w.layers[li + 1].input_norm else e.w.final_norm;
            if (prompt) {
                const o_ld = e.attStride(rows, true);
                // Edge layers (0..3, 51) keep per-column W4A8 INT8 SwiGLU; interior layers (4..50) fuse FP8 SwiGLU + G=128 INT8 quantizer
                // directly into d.act so mlp_down skips the separate quantI8_128 pass and BF16 d.act traffic.
                if (li >= 4 and li + 1 < c.layers) {
                    const act_i8 = e.i8ActInterScratch(rows);
                    try e.projectAddQuantFp8(d.att, o_ld, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm);
                    try e.projectFp8SwigluQ128(&.{ l.mlp_gate, l.mlp_up }, act_i8.q, act_i8.xsc, hidden, rows);
                    try e.projectAddI8PreQuantized(act_i8.q, act_i8.xsc, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next);
                } else {
                    try e.projectAddQuantI8(d.att, o_ld, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm);
                    try e.projectI8Quantized(&.{ l.mlp_gate, l.mlp_up }, d.act, hidden, rows, .swiglu, false);
                    // Edge layers (0, 1, 51) keep exact BF16 mlp_down; layers 2..3 use per-G=128 W4A8 INT8.
                    // Layers 0..50 fuse post-ffn norm with G=128 int8 quant into dead d.act for next layer's gate_proj; layer 51 emits Q8 for forwardHead.
                    if (li >= 2 and li + 1 < c.layers) {
                        try e.projectAddI8Dual(d.act, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next, li < 4);
                    } else if (li + 1 < c.layers) {
                        try e.projectAddDual(d.act, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next);
                    } else {
                        try e.projectPrompt(d.act, &.{l.mlp_down}, &.{d.o}, c.intermediate, rows, .bf16);
                        try e.ops.postAddRmsQ8(s, d.o, d.h, l.post_ffn_norm, cfg.post_norm_eps, next, cfg.rms_norm_eps, hq.xq, hq.xsc, rows, hidden);
                    }
                }
            } else {
                try e.projectAddDecode(d.att, oq, hq, l.o, c.q_width, rows, l.post_attn_norm, l.pre_ffn_norm, true);
                const fused_pair = rows <= 20 or rows > 64;
                if (fused_pair) {
                    try e.launcher.nvfp4_fp8.goPairQ256(&e.driver, hq.xq, hq.xsc, rows, hidden, .{ l.mlp_gate.partFp8(d.act), l.mlp_up.partFp8(d.act) }, .{ .xq = mq.xq, .xsc = mq.xsc, .ticket = d.pair_ticket }, s.handle);
                } else {
                    try e.projectDecode(hq.xq, hq.xsc, &.{ l.mlp_gate, l.mlp_up }, &.{ d.act, d.act }, hidden, rows, .swiglu);
                }
                try e.projectAddDecode(d.act, mq, hq, l.mlp_down, c.intermediate, rows, l.post_ffn_norm, next, fused_pair);
            }
            if (e.taps) |t| if (std.mem.indexOfScalar(u32, t.layers, @intCast(li)) != null) {
                if (t.takePlan != null and (!prompt or segments.len <= 1)) {
                    try t.takePlan.?(t.ctx, @intCast(li), d.h, ma.pos, ma.slot, rows, s);
                } else {
                    try t.take(t.ctx, @intCast(li), d.h, segments, s);
                }
            };
        }
    }

    /// Output projection + optional greedy argmax, launched eagerly outside the HIP graph.
    fn forwardHead(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, heads: usize, argmax: bool) !void {
        if (heads == 0) return;
        const d = e.scratch;
        const s = e.stream;
        const cfg = &e.w.config;
        const hidden = c.hidden;
        const hq = e.hiddenQ8(prompt);
        const head_part = [_]hip.nvfp4_fp8.Part{e.w.head.partFp8(d.logits)};
        if (!prompt or segments.len == 1) {
            const off = rows - heads;
            try e.launcher.nvfp4_fp8.goSoftcap(&e.driver, hq.xq + off * hidden, hq.xsc + off * 4, heads, hidden, &head_part, .bf16, cfg.final_logit_softcapping, s.handle);
            if (argmax) {
                e.arena.reset();
                try e.drawOps().argmaxRows(.{ .ptr = d.logits, .kind = .bf16 }, heads, c.vocab, e.drawer.argmaxAt());
            }
            return;
        }
        var end: usize = 0;
        for (segments, 0..) |seg, i| {
            end += seg.tokens.len;
            try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.xq + i * hidden), @ptrFromInt(hq.xq + (end - 1) * hidden), hidden, s.handle));
            try check(&e.driver, e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(d.xsc + i * 4), @ptrFromInt(hq.xsc + (end - 1) * 4), 4, s.handle));
        }
        try e.launcher.nvfp4_fp8.goSoftcap(&e.driver, d.xq, d.xsc, heads, hidden, &head_part, .bf16, cfg.final_logit_softcapping, s.handle);
    }

    fn runGraph(e: *Engine, segments: []const Segment, rows: usize, prompt: bool, slot: usize) !void {
        const entry = try e.graphs.find(e.graphKey(rows, prompt, slot));
        e.graphs.rounds += 1;
        const min_hits: u32 = if (prompt or e.calibrating) 1 else 3;
        switch (entry.state) {
            .ready => {
                try entry.exec.?.launchOn(e.stream);
                e.graphs.replayed += 1;
            },
            .seen => {
                if (entry.hits < min_hits) {
                    try e.forwardLayers(segments, rows, prompt, prompt, slot);
                } else {
                    try e.stream.synchronize();
                    e.meta_used = .{ false, false };
                    if (try Graphs.record(e.stream, Capture{ .e = e, .rows = rows, .prompt = prompt, .slot = slot }, Capture.run)) |rec| {
                        if (e.graphs.keep(entry, rec.graph, e.stream, {})) {
                            try entry.exec.?.launchOn(e.stream);
                        } else |_| try e.forwardLayers(segments, rows, prompt, prompt, slot);
                    } else {
                        entry.state = .failed;
                        try e.forwardLayers(segments, rows, prompt, prompt, slot);
                    }
                }
            },
            .failed => try e.forwardLayers(segments, rows, prompt, prompt, slot),
        }
    }

    /// Decoder forward over segments: K/V written; logits [heads, vocab] of the last rows (or one per prompt seg).
    pub fn forward(e: *Engine, segments: []const Segment, prompt: bool, heads: usize) !?u64 {
        return e.forwardWithArgmax(segments, prompt, heads, false);
    }

    /// Like `forward`, launching `lm_head` + optional greedy `argmaxRows` eagerly after the graphed 52-layer body.
    pub fn forwardWithArgmax(e: *Engine, segments: []const Segment, prompt: bool, heads: usize, argmax: bool) !?u64 {
        const rows = try e.validate(segments, prompt);
        if (heads > rows or heads > round_rows) return error.Invalid;
        if (prompt and segments.len > 1 and heads != 0 and heads != segments.len) return error.Invalid;
        const do_argmax = !prompt and heads > 0 and argmax;
        const use_wide = prompt and segments.len == 1 and !e.fitsRing(segments[0]);
        try e.uploadMeta(segments, rows, prompt, use_wide);
        const graph_ok = e.graphs_on and !hasSplice(segments) and (e.taps == null or e.taps.?.takePlan != null);
        if (prompt) {
            if (use_wide) {
                // a prompt chunk's sliding layers stay in the wide ring across consecutive chunks; flushed lazily before decode, save, or re-stage
                const seg = segments[0];
                try e.kv.stage(e.stream, seg.slot, seg.p0);
                errdefer {
                    e.kv.wide_slot = null;
                    e.kv.wide_dirty = false;
                }
                // only full-chunk prompts capture so variable-length tails do not churn the graph cache
                if (graph_ok and rows == e.chunk) {
                    try e.runGraph(segments, rows, true, seg.slot);
                } else {
                    try e.forwardLayers(segments, rows, true, true, seg.slot);
                }
                try e.forwardHead(segments, rows, true, heads, false);
                e.kv.markWide(seg.slot, seg.p0 + rows);
            } else {
                try e.kv.flushWide(e.stream);
                for (segments) |seg| if (e.kv.wide_slot == seg.slot) {
                    e.kv.wide_slot = null;
                };
                try e.forwardLayers(segments, rows, true, false, 0);
                try e.forwardHead(segments, rows, true, heads, false);
            }
        } else {
            try e.kv.flushWide(e.stream);
            for (segments) |seg| if (e.kv.wide_slot == seg.slot) {
                e.kv.wide_slot = null;
            };
            if (graph_ok and !e.round.split) {
                try e.runGraph(segments, rows, false, 0);
            } else {
                try e.forwardLayers(segments, rows, false, false, 0);
            }
            try e.forwardHead(segments, rows, false, heads, do_argmax);
        }
        return if (heads == 0) null else e.scratch.logits;
    }
};

/// Max rows whose 52-CTA fused post-add tail can stay co-resident on the device (1 always safe: no spin-wait).
fn postQ8Limit(r: *const hip.Runtime, ctx: *const hip.Context, k: *const hip.nvfp4_fp8.Kernels) usize {
    const mp: i64 = ctx.attribute(.multiprocessor_count) catch return 1;
    const grid = hip.nvfp4_fp8.post_q8_grid;
    var b16: c_int = 0;
    if (r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b16, k.f16_b256_post_q8_fn.handle, 256, 0) != 0 or mp * b16 < grid) return 1;
    var b64: c_int = 0;
    if (r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b64, k.f64_w128_16w_b256_post_q8_fn.handle, 512, 0) != 0 or mp * b64 < grid) return 16;
    return hip.nvfp4_fp8.post_q8_max_m;
}

/// The global KV cache format TF_MG_HIP_KV names (i8_wht when unset).
fn parseFullCache() !attn.Cache {
    const at = try @import("sys").environment.read(u32, "TF_MG_HIP_KV", 2);
    return ([_]attn.Cache{ .bf16, .fp8, .i8_wht })[at];
}

/// The prompt cache's pinned host bytes when --prompt-cache-gib is not given: a 450K-position state and short ones.
const default_cache: usize = 8 << 30;

/// The bytes --prompt-cache-gib asks for (null: not given).
pub fn cacheAsked(gib: ?f64) !?usize {
    const g = gib orelse return null;
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 32) return error.BadCacheBudget;
    return @intFromFloat(g * (1 << 30));
}

const GraphKey = struct { rows: u16, groups: u16, verify_w: u8, chunks: [2]u16, supers: [2]u16, taps: bool, prompt: bool, slot: u16, fused_qk: bool };
const Graphs = hip.graph_cache.Cache(GraphKey, void);

fn hasSplice(segments: []const Segment) bool {
    for (segments) |seg| if (seg.splice != null) return true;
    return false;
}

const softmax_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ops.head_dim)));

fn check(r: *const hip.Runtime, res: hip.abi.Result) !void {
    if (res != 0) {
        std.log.err("muse_glimmer hip: {s}", .{r.errorName(res)});
        return error.HipFailed;
    }
}

test "muse_glimmer hip: the prompt cache budget is finite and nonnegative" {
    try std.testing.expectEqual(@as(?usize, null), try cacheAsked(null));
    try std.testing.expectEqual(@as(?usize, 0), try cacheAsked(0));
    try std.testing.expectEqual(@as(?usize, 3 << 29), try cacheAsked(1.5));
    for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64), 1 << 32 }) |g| try std.testing.expectError(error.BadCacheBudget, cacheAsked(g));
}
