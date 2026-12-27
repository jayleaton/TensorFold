//! Muse Glimmer 1.5 DFlash-2 execution: tap absorb, batched draft block, CUDA graphs, calibration.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const dc = @import("dflash2_config.zig");
const df = @import("dflash2.zig");

const dr = lanes.drafter;
const Drafter = df.Drafter;
const Lane = dc.Lane;
const PrepSeg = dc.PrepSeg;
const AttnSeg = dc.AttnSeg;
const TopkArgs = dc.TopkArgs;
const block = dc.block;
const draft_depth = dc.draft_depth;
const head_dim = dc.head_dim;
const num_layers = dc.num_layers;
const num_taps = dc.num_taps;
const attn_shared = dc.attn_shared;
const attn_1pass_shared = dc.attn_1pass_shared;
const max_batch = dc.max_batch;
const absorb_rows = dc.absorb_rows;
const max_pieces = dc.max_pieces;
const windows = dc.windows;
const int = dc.int;
const ceil = dc.ceil;
const selWalk = dc.selWalk;

fn canW4a4(self: *const Drafter, w: cuda.qmmf.Weight, rows: usize) bool {
    if (self.tk.w4a4 == null or !kern.W4a4.eligible2(w)) return false;
    return ((rows + 127) / 128) * 128 * w.k <= mdl.prompt_rows * self.m.w.inter;
}

fn canW4a41(self: *const Drafter, w: cuda.qmmf.Weight, rows: usize) bool {
    if (self.tk.w4a4 == null or !kern.W4a4.eligible2(w)) return false;
    return ((rows + 127) / 128) * 128 * w.k <= 2 * mdl.prompt_rows * self.m.w.inter;
}

fn project1(self: *const Drafter, w: wts.Proj, x_in: u64, out: u64, rows: usize) !void {
    if (w == .nvfp4 and canW4a41(self, w.nvfp4, rows)) {
        const ms = self.m.s;
        return kern.W4a4.draft.rows1Sk(&self.tk.w4a4.?, self.s, w.nvfp4, x_in, ms.q4_codes, ms.q4_scales, ms.q4_inv, out, ms.q4_sk, rows);
    }
    try project(self, w, x_in, out, rows, true);
}

fn project2(self: *const Drafter, w: wts.Proj, x_in: u64, out: u64, rows: usize) !void {
    if (w == .nvfp4 and canW4a4(self, w.nvfp4, rows)) {
        const ms = self.m.s;
        return self.tk.w4a4.?.rows2(self.s, w.nvfp4, x_in, ms.q4_codes, ms.q4_scales, ms.q4_inv, out, rows);
    }
    try project(self, w, x_in, out, rows, true);
}

fn project(self: *const Drafter, w: wts.Proj, x_in: u64, out: u64, rows: usize, prompt_mode: bool) !void {
    const lin = self.tk.linear();
    if (prompt_mode and w == .nvfp4 and rows > 16) {
        return lin.prompt(self.s, w, .{ .x = x_in, .part = self.part }, out, rows);
    }
    try lin.decode(self.s, w, .{ .x = x_in, .part = self.part }, out, rows);
}

fn projectMany(self: *const Drafter, ws: []const wts.Proj, x_in: u64, outs: []const u64, rows: usize) !void {
    const lin = self.tk.linear();
    try lin.decodeMany(self.s, ws, .{ .x = x_in, .part = self.part }, outs, rows);
}

fn launchAddNorm(self: *const Drafter, resid: u64, branch: u64, w: u64, out: u64, rows: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ resid, branch, w, out }) |v| a.add(v);
    for ([_]usize{ rows, self.cfg.hidden }) |v| a.add(int(v));
    a.add(self.cfg.eps);
    try cuda.launch.launch(self.dk.add_norm, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

fn launchConv(self: *const Drafter, x_in: u64, base: u64, out: u64, rows: usize, side: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x_in, self.dyn, base, out }) |v| a.add(v);
    for ([_]usize{ rows, self.cfg.hidden, self.cfg.block_size, self.cfg.hidden / self.cfg.conv_g, side, self.cfg.conv_k }) |v| a.add(int(v));
    const vec8 = self.cfg.hidden % 8 == 0 and self.cfg.conv_g % 8 == 0;
    const gx = ceil(if (vec8) self.cfg.hidden / 8 else self.cfg.hidden, 256);
    try cuda.launch.launch(if (vec8) self.dk.conv_vec8 else self.dk.conv, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

fn packKv(self: *const Drafter, k_src: u64, v_src: u64, rows: usize) !void {
    const w: usize = self.kv_heads * head_dim * 2;
    const cp_k: cuda.abi.Memcpy2D = .{ .src = k_src, .src_pitch = w, .dst = self.kv_pack, .dst_pitch = 2 * w, .width = w, .height = rows };
    const cp_v: cuda.abi.Memcpy2D = .{ .src = v_src, .src_pitch = w, .dst = self.kv_pack + w, .dst_pitch = 2 * w, .width = w, .height = rows };
    try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_k, self.s.handle), "cuMemcpy2DAsync");
    try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_v, self.s.handle), "cuMemcpy2DAsync");
}

fn launchPrep(self: *const Drafter, src: u64, qw: u64, kw: u64, segs: u64, nsegs: usize, q_out: u64, rows: usize, heads: usize, kv_heads: usize, stride: usize, q_off: usize, k_off: usize, v_off: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ src, qw, kw, self.inv, segs }) |v| a.add(v);
    a.add(int(nsegs));
    a.add(q_out);
    for ([_]usize{ rows, heads, kv_heads, stride, q_off, k_off, v_off, self.cfg.ringRows(), 1 }) |v| a.add(int(v));
    a.add(self.cfg.eps);
    try cuda.launch.launch(self.dk.prep, .{ .grid = .{ .x = ceil(heads + kv_heads, 8), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.s, &a);
}

pub fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
    const self = Drafter.cast(ptr);
    const width: usize = num_taps * self.cfg.hidden * 2;
    const tap_base = if (self.m.tap_buf) |b| b.ptr else return error.NoTaps;
    const ring_stride = mdl.tap_rows * width;
    for (items) |it| {
        const l = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        if (it.offered > 0 and l.grown > 0) {
            var prefix: [block]u32 = undefined;
            for (prefix[0..@min(it.follow.len, prefix.len)], 0..) |*x, i| x.* = @intCast(i);
            const kept = it.rows orelse prefix[0..@min(it.follow.len, prefix.len)];
            self.landing.observeTree(it.stream.sampling != null, l.parents[0..l.grown], l.own[0..l.grown], it.offered, kept);
        }
        l.grown = 0;
        const f = it.features;
        if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
        if (it.start > l.end or l.end == 0) l.from = it.start;
        const slot: u32 = @intCast((f.buffer - tap_base) / ring_stride);
        _ = self.m.tapRing(slot) orelse return error.NoTaps;
        if (it.rows) |rs| {
            if (rs.len > block) return error.DraftFeaturesUnsupported;
            if (rs.len > 0) {
                if (self.abs_rows + rs.len > absorb_rows or self.pieces.items.len == max_pieces) try flushAbsorb(self);
                const piece_begin = self.abs_rows;
                for (rs) |r| {
                    const row: u32 = @intCast((f.offset + r) % mdl.tap_rows);
                    self.abs_src[self.abs_rows] = slot * @as(u32, mdl.tap_rows) + row;
                    self.abs_rows += 1;
                }
                self.pieces.appendAssumeCapacity(.{ .lane = l, .begin = piece_begin, .pos = it.start });
            }
            l.end = it.start + rs.len;
            l.held_len = 0;
            continue;
        }
        const end = it.start + f.rows;
        var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| (self.cfg.window + self.cfg.block_size)) else it.start;
        if (f.rows > mdl.tap_rows) keep_from = @max(keep_from, end - mdl.tap_rows);
        if (keep_from > it.start) l.from = @max(l.from, keep_from);
        var at: u64 = keep_from;
        while (at < end) {
            const row: usize = @intCast((f.offset + (at - it.start)) % mdl.tap_rows);
            const n: usize = @intCast(@min(end - at, @min(mdl.tap_rows - row, absorb_rows)));
            if (self.abs_rows + n > absorb_rows or self.pieces.items.len == max_pieces) try flushAbsorb(self);
            for (0..n) |k| {
                self.abs_src[self.abs_rows + k] = slot * @as(u32, mdl.tap_rows) + @as(u32, @intCast(row + k));
            }
            self.pieces.appendAssumeCapacity(.{ .lane = l, .begin = self.abs_rows, .pos = at });
            self.abs_rows += n;
            at += n;
        }
        l.end = end;
        l.held_len = 0;
    }
    try flushAbsorb(self);
}

fn flushAbsorb(self: *Drafter) !void {
    const rows = self.abs_rows;
    if (rows == 0) return;
    const tap_base = if (self.m.tap_buf) |b| b.ptr else return error.NoTaps;
    try cuda.copy_source.enqueue(self.d, self.tap_gather_idx, std.mem.sliceAsBytes(self.abs_src[0..rows]), self.s);
    try self.tk.tapGather(self.s, tap_base, self.tap_gather_idx, self.tap_in, rows, num_taps * self.cfg.hidden);
    const ps = self.pieces.items;
    if (rows > 32) {
        try project1(self, self.fc, self.tap_in, self.fcx, rows);
    } else if (rows >= 16) {
        try project2(self, self.fc, self.tap_in, self.fcx, rows);
    } else try project(self, self.fc, self.tap_in, self.fcx, rows, false);
    try launchAddNorm(self, self.fcx, 0, self.hidden_norm, self.hctx, rows);
    var h_csegs: [num_layers * max_pieces]PrepSeg = undefined;
    for (0..self.cfg.layers) |i| {
        for (ps, 0..) |p, j| {
            h_csegs[i * ps.len + j] = .{ .k = self.ringK(p.lane, i), .v = self.ringV(p.lane, i), .begin = @intCast(p.begin), .pos = @intCast(p.pos) };
        }
    }
    try cuda.copy_source.enqueue(self.d, self.csegs, std.mem.sliceAsBytes(h_csegs[0 .. self.cfg.layers * ps.len]), self.s);
    const kvw = self.kv_heads * head_dim;
    const abs_q1 = rows > 32 and self.tk.w4a4 != null and blk: {
        for (0..self.cfg.layers) |i| {
            const kv = self.layers[i].kv orelse break :blk false;
            if (kv != .nvfp4 or !canW4a41(self, kv.nvfp4, rows)) break :blk false;
        }
        break :blk true;
    };
    if (abs_q1) {
        const ms = self.m.s;
        try kern.W4a4.draft.quantize1(&self.tk.w4a4.?, self.s, self.hctx, self.cfg.hidden, self.cfg.hidden, rows, ms.q4_codes, ms.q4_scales, ms.q4_inv);
    }
    for (0..self.cfg.layers) |i| {
        const L = &self.layers[i];
        if (abs_q1) {
            const ms = self.m.s;
            const kvw_w = L.kv.?.nvfp4;
            try kern.W4a4.draft.rows1SkPre(&self.tk.w4a4.?, self.s, kvw_w, ms.q4_codes, ms.q4_scales, ms.q4_inv, kvw_w.scale, self.kv_pack, ms.q4_sk, rows);
        } else {
            if (rows <= 256) {
                try projectMany(self, &.{ L.k, L.v }, self.hctx, &.{ self.k_abs, self.v_abs }, rows);
            } else {
                try project(self, L.k, self.hctx, self.k_abs, rows, true);
                try project(self, L.v, self.hctx, self.v_abs, rows, true);
            }
            try packKv(self, self.k_abs, self.v_abs, rows);
        }
        const seg_ptr = self.csegs + i * ps.len * @sizeOf(PrepSeg);
        try launchPrep(self, self.kv_pack, L.q_norm, L.k_norm, seg_ptr, ps.len, 0, rows, 0, self.kv_heads, 2 * kvw, 0, 0, kvw);
    }
    self.pieces.clearRetainingCapacity();
    self.abs_rows = 0;
}

pub fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
    const self = Drafter.cast(ptr);
    var at: usize = 0;
    while (at < items.len) {
        const batch = items[at..@min(items.len, at + max_batch)];
        try holdBatch(self, batch);
        at += batch.len;
    }
}

fn holdBatch(self: *Drafter, items: []const dr.Hold) !void {
    var ls: [max_batch]*Lane = undefined;
    var pending: [max_batch]u32 = undefined;
    var anchors: [max_batch]u64 = undefined;
    for (items, 0..) |it, j| {
        if (it.lanes != null and self.tree_nodes == 0) return error.DraftTreesUnsupported;
        if (it.depth > draft_depth) return error.DraftDepthTooLarge;
        if (it.position == 0) return error.DraftDepthTooLarge;
        ls[j] = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
        pending[j] = it.pending;
        anchors[j] = it.position - 1;
    }
    const S = items.len;
    const n1 = S * draft_depth;
    try runBlock(self, ls[0..S], pending[0..S], anchors[0..S]);

    const vals = self.h_vals;
    const ids = self.h_ids;
    const hid = self.h_hid;
    const edges = self.h_edges;
    try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(vals[0 .. n1 * 16].ptr, self.vals, n1 * 16 * 4, self.s.handle), "cuMemcpyDtoHAsync");
    try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(ids[0 .. n1 * 16].ptr, self.top_ids, n1 * 16 * 4, self.s.handle), "cuMemcpyDtoHAsync");
    if (self.tree_nodes > 0) {
        try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(edges[0 .. n1 * 256].ptr, self.sel_edges, n1 * 256 * 4, self.s.handle), "cuMemcpyDtoHAsync");
    } else {
        try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(hid[0 .. n1 * 256].ptr, self.hid, n1 * 256 * 2, self.s.handle), "cuMemcpyDtoHAsync");
    }
    try self.s.synchronize();

    for (items, ls[0..S], 0..) |it, l, j| {
        const off = j * draft_depth;
        l.grown = 0;
        l.greedy = it.sampling == null;
        if (it.lanes != null or self.tree_nodes > 0) {
            const cand: lanes.draft_tree.Candidates = .{
                .topk = self.cfg.sel_top_k,
                .rank = self.cfg.sel_rank,
                .predecessor = &.{},
                .successor = &.{},
                .sampling = it.sampling,
                .position = it.position,
                .apart = .{
                    .ids = ids[off * 16 ..][0 .. draft_depth * 16],
                    .logits = vals[off * 16 ..][0 .. draft_depth * 16],
                    .projected = &.{},
                },
                .edges = edges[off * 256 ..][0 .. draft_depth * 256],
            };
            if (it.lanes) |shape| {
                if (shape.parents.len > l.held.len) return error.DraftDepthTooLarge;
                try lanes.draft_tree.lanesOf(cand, it.pending, draft_depth, shape, l.held[0..shape.parents.len]);
                l.held_len = shape.parents.len;
            } else {
                const limit = if (it.depth == 0) 0 else self.tree_nodes;
                l.grown = if (limit == 0) 0 else try lanes.draft_tree.grow(block, cand, it.pending, draft_depth, limit, &l.held, &l.parents, &l.own);
                l.held_len = l.grown;
            }
            continue;
        }
        const got = selWalk(
            self.cfg.sel_top_k,
            self.cfg.sel_rank,
            self.cfg.vocab,
            vals[off * 16 ..][0 .. draft_depth * 16],
            ids[off * 16 ..][0 .. draft_depth * 16],
            hid[off * 256 ..][0 .. draft_depth * 256],
            self.pred_cb,
            self.succ_cb,
            it.pending,
            l.held[0..it.depth],
            l.probs[0..it.depth],
        );
        if (got < it.depth) return error.DraftNonfinite;
        l.held_len = it.depth;
    }
}

pub fn runBlock(self: *Drafter, ls: []const *Lane, pending: []const u32, anchors: []const u64) !void {
    const S = ls.len;
    var froms: [max_batch]u64 = undefined;
    for (ls, 0..) |l, j| froms[j] = l.from;
    try runBlockImpl(self, ls, pending, anchors, froms[0..S]);
}

fn runBlockImpl(self: *Drafter, ls: []const *Lane, pending: []const u32, anchors: []const u64, froms: []const u64) !void {
    const cfg = self.cfg;
    const S = ls.len;
    const rows = S * block;

    var h_ids: [max_batch * block]i32 = undefined;
    var h_psegs: [num_layers * max_batch]PrepSeg = undefined;
    var h_asegs: [num_layers * max_batch]AttnSeg = undefined;
    for (ls, pending, anchors, froms, 0..) |l, p, a, fr, j| {
        h_ids[j * block] = @intCast(p);
        for (1..block) |r| h_ids[j * block + r] = @intCast(cfg.mask_id);
        for (0..cfg.layers) |i| {
            h_psegs[i * S + j] = .{ .k = self.ringK(l, i), .v = self.ringV(l, i), .begin = @intCast(j * block), .pos = @intCast(a) };
            h_asegs[i * S + j] = .{ .ring = self.ringK(l, i), .anchor = @intCast(a), .from = @intCast(fr), .span = @intCast(cfg.window), .rows = @intCast(cfg.ringRows()) };
        }
    }
    try cuda.copy_source.enqueue(self.d, self.ids, std.mem.sliceAsBytes(h_ids[0..rows]), self.s);
    try cuda.copy_source.enqueue(self.d, self.psegs, std.mem.sliceAsBytes(h_psegs[0 .. cfg.layers * S]), self.s);
    try cuda.copy_source.enqueue(self.d, self.asegs, std.mem.sliceAsBytes(h_asegs[0 .. cfg.layers * S]), self.s);

    const use_graph = true;
    if (use_graph) {
        if (self.graphs[S]) |ex| {
            try ex.launchOn(self.s);
            return;
        }
        // Warm up once, then capture graph for stream count S
        try runBlockBody(self, S);
        try self.s.synchronize();
        try cuda.graph.beginCapture(self.s, .thread_local);
        runBlockBody(self, S) catch |err| {
            if (cuda.graph.endCapture(self.s)) |g| {
                var gg = g;
                gg.deinit();
            } else |_| {}
            return err;
        };
        var g = try cuda.graph.endCapture(self.s);
        defer g.deinit();
        self.graphs[S] = try g.instantiate();
        return;
    }
    try runBlockBody(self, S);
}

fn runConvAddNormProj(self: *const Drafter, use_dfuse: bool, use_dfuse2: bool, y_in: u64, base: u64, norm: u64, proj: wts.Proj, rows: usize, groups: usize) !void {
    const cfg = self.cfg;
    if (use_dfuse or use_dfuse2) {
        const ms = self.m.s;
        const q4 = &self.tk.w4a4.?;
        const ok = proj == .nvfp4 and (if (use_dfuse) canW4a41(self, proj.nvfp4, rows) else canW4a4(self, proj.nvfp4, rows));
        const c: u64 = if (ok) ms.q4_codes else 0;
        const sf: u64 = if (ok) ms.q4_scales else 0;
        const iv: u64 = if (ok) ms.q4_inv else 0;
        if (use_dfuse) {
            try kern.W4a4.draft.convAddNormQuant1(q4, self.s, self.resid, y_in, self.dyn, base, norm, self.x, rows, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, c, sf, iv);
            if (ok) {
                try kern.W4a4.draft.rows1SkPre(q4, self.s, proj.nvfp4, c, sf, iv, proj.nvfp4.scale, self.dyn, ms.q4_sk, rows);
            } else try project1(self, proj, self.x, self.dyn, rows);
        } else {
            try kern.W4a4.draft.convAddNormQuant2(q4, self.s, self.resid, y_in, self.dyn, base, norm, self.x, rows, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, c, sf, iv);
            if (ok) {
                try q4.rows2PreSk(self.s, proj.nvfp4, c, sf, iv, proj.nvfp4.scale, self.dyn, ms.q4_sk, rows);
            } else try project2(self, proj, self.x, self.dyn, rows);
        }
        return;
    }
    if (y_in != 0) try launchConv(self, y_in, base, self.yc, rows, 1);
    try launchAddNorm(self, self.resid, if (y_in != 0) self.yc else 0, norm, self.x, rows);
    if (rows >= 32) {
        try project1(self, proj, self.x, self.dyn, rows);
    } else if (rows >= 16) {
        try project2(self, proj, self.x, self.dyn, rows);
    } else try project(self, proj, self.x, self.dyn, rows, false);
}

fn runBlockBody(self: *Drafter, S: usize) !void {
    const cfg = self.cfg;
    const rows = S * block;
    const n1 = S * draft_depth;

    // Raw un-normed target embeddings
    if (self.m.w.embed_nvfp4) |e| {
        try self.tk.embedNvfp4(self.s, self.ids, e.codes, e.scales, e.scale2, self.resid, rows, cfg.hidden);
    } else {
        try self.tk.embed.bf16(self.s, self.ids, self.m.w.embed_bf16, self.resid, rows, cfg.hidden);
    }

    const q_w = self.heads * head_dim;
    const kv_w = self.kv_heads * head_dim;
    const chunks = cfg.attnChunks();
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    const groups = cfg.hidden / cfg.conv_g;
    const dfuse_ok = self.tk.w4a4 != null and cfg.hidden % 64 == 0 and cfg.conv_g % 8 == 0 and cfg.hidden <= 8192;
    const use_dfuse = rows >= 32 and dfuse_ok;
    const use_dfuse2 = rows >= 16 and rows < 32 and dfuse_ok;

    for (0..cfg.layers) |i| {
        const L = &self.layers[i];
        try runConvAddNormProj(self, use_dfuse, use_dfuse2, if (i > 0) self.y else 0, if (i > 0) self.layers[i - 1].mconv.base else 0, L.in_norm, L.aconv.proj, rows, groups);

        const pseg = self.psegs + i * S * @sizeOf(PrepSeg);
        const qkv_q1 = use_dfuse and L.qkv != null and L.qkv.? == .nvfp4 and canW4a41(self, L.qkv.?.nvfp4, rows);
        const qkv_q2 = use_dfuse2 and L.qkv != null and L.qkv.? == .nvfp4 and canW4a4(self, L.qkv.?.nvfp4, rows);
        const q_k_v_q1 = !qkv_q1 and use_dfuse and L.q == .nvfp4 and L.k == .nvfp4 and L.v == .nvfp4 and
            canW4a41(self, L.q.nvfp4, rows) and canW4a41(self, L.k.nvfp4, rows) and canW4a41(self, L.v.nvfp4, rows);
        if (qkv_q1 or qkv_q2) {
            const ms = self.m.s;
            const q4 = &self.tk.w4a4.?;
            if (qkv_q1) {
                try kern.W4a4.draft.convQuant1(q4, self.s, self.x, self.dyn, L.aconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
                try kern.W4a4.draft.rows1SkPre(q4, self.s, L.qkv.?.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, L.qkv.?.nvfp4.scale, self.qkv_raw, ms.q4_sk, rows);
            } else {
                try kern.W4a4.draft.convQuant2(q4, self.s, self.x, self.dyn, L.aconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
                try q4.rows2Pre(self.s, L.qkv.?.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, L.qkv.?.nvfp4.scale, self.qkv_raw, rows);
            }
            try launchPrep(self, self.qkv_raw, L.q_norm, L.k_norm, pseg, S, self.q_rot, rows, self.heads, self.kv_heads, q_w + 2 * kv_w, 0, q_w, q_w + kv_w);
        } else if (q_k_v_q1) {
            const ms = self.m.s;
            const q4 = &self.tk.w4a4.?;
            try kern.W4a4.draft.convQuant1(q4, self.s, self.x, self.dyn, L.aconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.rows1Pre(q4, self.s, L.q.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, L.q.nvfp4.scale, self.q_raw, rows);
            try kern.W4a4.draft.rows1Pre(q4, self.s, L.k.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, L.k.nvfp4.scale, self.k_raw, rows);
            try kern.W4a4.draft.rows1Pre(q4, self.s, L.v.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, L.v.nvfp4.scale, self.v_raw, rows);
            try launchPrep(self, self.q_raw, L.q_norm, L.k_norm, pseg, S, self.q_rot, rows, self.heads, 0, q_w, 0, 0, 0);
            try packKv(self, self.k_raw, self.v_raw, rows);
            try launchPrep(self, self.kv_pack, L.q_norm, L.k_norm, pseg, S, 0, rows, 0, self.kv_heads, 2 * kv_w, 0, 0, kv_w);
        } else {
            try launchConv(self, self.x, L.aconv.base, self.xc, rows, 0);
            if (rows >= 16 and rows < 32 and L.qkv != null and L.qkv.? == .nvfp4 and canW4a4(self, L.qkv.?.nvfp4, rows)) {
                try project2(self, L.qkv.?, self.xc, self.qkv_raw, rows);
                try launchPrep(self, self.qkv_raw, L.q_norm, L.k_norm, pseg, S, self.q_rot, rows, self.heads, self.kv_heads, q_w + 2 * kv_w, 0, q_w, q_w + kv_w);
            } else {
                if (rows > 32) {
                    try project1(self, L.q, self.xc, self.q_raw, rows);
                    try project1(self, L.k, self.xc, self.k_raw, rows);
                    try project1(self, L.v, self.xc, self.v_raw, rows);
                } else {
                    try project(self, L.q, self.xc, self.q_raw, rows, false);
                    try projectMany(self, &.{ L.k, L.v }, self.xc, &.{ self.k_raw, self.v_raw }, rows);
                }
                try launchPrep(self, self.q_raw, L.q_norm, L.k_norm, pseg, S, self.q_rot, rows, self.heads, 0, q_w, 0, 0, 0);
                try packKv(self, self.k_raw, self.v_raw, rows);
                try launchPrep(self, self.kv_pack, L.q_norm, L.k_norm, pseg, S, 0, rows, 0, self.kv_heads, 2 * kv_w, 0, 0, kv_w);
            }
        }

        // Bidirectional block + sliding context attention
        const aseg = self.asegs + i * S * @sizeOf(AttnSeg);
        if (S >= 3) {
            var a: cuda.Args = .{};
            for ([_]u64{ self.q_rot, aseg, self.att }) |v| a.add(v);
            a.add(int(self.kv_heads));
            a.add(attn_scale);
            try cuda.launch.launch(self.dk.attn_1pass, .{ .grid = .{ .x = @intCast(self.kv_heads), .y = @intCast(S), .z = 1 }, .block = .{ .x = 128 }, .shared = attn_1pass_shared }, self.s, &a);
        } else {
            var a: cuda.Args = .{};
            for ([_]u64{ self.q_rot, aseg, self.pm, self.pl, self.po }) |v| a.add(v);
            a.add(int(self.kv_heads));
            a.add(int(chunks));
            a.add(attn_scale);
            try cuda.launch.launch(self.dk.attn_part, .{ .grid = .{ .x = @intCast(self.kv_heads), .y = @intCast(S), .z = @intCast(chunks) }, .block = .{ .x = 256 }, .shared = attn_shared }, self.s, &a);
            var b: cuda.Args = .{};
            for ([_]u64{ self.pm, self.pl, self.po, self.att }) |v| b.add(v);
            b.add(int(rows));
            b.add(int(self.heads));
            b.add(int(chunks));
            try cuda.launch.launch(self.dk.attn_merge, .{ .grid = .{ .x = ceil(rows * self.heads, 8) }, .block = .{ .x = 256 } }, self.s, &b);
        }

        if (rows >= 32) {
            try project1(self, L.o, self.att, self.y, rows);
        } else if (rows >= 16) {
            try project2(self, L.o, self.att, self.y, rows);
        } else try project(self, L.o, self.att, self.y, rows, false);

        try runConvAddNormProj(self, use_dfuse, use_dfuse2, self.y, L.aconv.base, L.post_norm, L.mconv.proj, rows, groups);

        const gu_q1 = rows >= 32 and L.gate == .nvfp4 and L.up == .nvfp4 and canW4a41(self, L.gate.nvfp4, rows) and canW4a41(self, L.up.nvfp4, rows) and L.gate.nvfp4.n == L.up.nvfp4.n and L.gate.nvfp4.n % 128 == 0;
        const gu_q2 = use_dfuse2 and L.gate == .nvfp4 and L.up == .nvfp4 and canW4a4(self, L.gate.nvfp4, rows) and canW4a4(self, L.up.nvfp4, rows) and L.gate.nvfp4.n == L.up.nvfp4.n and L.gate.nvfp4.n % 128 == 0;
        const down_q1 = rows >= 32 and L.down == .nvfp4 and canW4a41(self, L.down.nvfp4, rows);
        const use_ks2_amax = use_dfuse and gu_q1 and down_q1 and L.gate.nvfp4.k % 128 == 0;
        if (use_ks2_amax) {
            const ms = self.m.s;
            const q4 = &self.tk.w4a4.?;
            try kern.W4a4.draft.convQuant1(q4, self.s, self.x, self.dyn, L.mconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.gateUp1PreAmax(q4, self.d, self.s, L.gate.nvfp4, L.up.nvfp4, self.act, ms.xs, ms.q4_codes, ms.q4_scales, ms.q4_inv, rows);
            try kern.W4a4.draft.rows1AmaxSk(q4, self.s, L.down.nvfp4, self.act, ms.xs, ms.q4_codes, ms.q4_scales, ms.q4_inv, self.y, ms.q4_sk, rows);
            continue;
        }
        if ((use_dfuse and gu_q1) or gu_q2) {
            const ms = self.m.s;
            const q4 = &self.tk.w4a4.?;
            if (gu_q1) {
                try kern.W4a4.draft.convQuant1(q4, self.s, self.x, self.dyn, L.mconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
                try kern.W4a4.draft.gateUp1Pre(q4, self.s, L.gate.nvfp4, L.up.nvfp4, self.act, ms.q4_codes, ms.q4_scales, ms.q4_inv, rows);
            } else {
                try kern.W4a4.draft.convQuant2(q4, self.s, self.x, self.dyn, L.mconv.base, rows, cfg.hidden, cfg.block_size, groups, 0, cfg.conv_k, ms.q4_codes, ms.q4_scales, ms.q4_inv);
                try q4.gateUp2Rows(self.s, L.gate.nvfp4, L.up.nvfp4, self.act, ms.q4_codes, ms.q4_scales, ms.q4_inv, rows);
            }
        } else {
            try launchConv(self, self.x, L.mconv.base, self.xc, rows, 0);
            if (gu_q1) {
                const ms = self.m.s;
                try kern.W4a4.draft.gateUp1(&self.tk.w4a4.?, self.s, self.xc, L.gate.nvfp4, L.up.nvfp4, self.act, ms.q4_codes, ms.q4_scales, ms.q4_inv, rows);
            } else if (L.gate == .nvfp4 and L.up == .nvfp4 and canW4a4(self, L.gate.nvfp4, rows) and canW4a4(self, L.up.nvfp4, rows) and L.gate.nvfp4.n == L.up.nvfp4.n and L.gate.nvfp4.n % 128 == 0) {
                const ms = self.m.s;
                try self.tk.w4a4.?.gateUp2(self.s, self.xc, L.gate.nvfp4, L.up.nvfp4, self.act, ms.q4_codes, ms.q4_scales, ms.q4_inv, rows);
            } else {
                try projectMany(self, &.{ L.gate, L.up }, self.xc, &.{ self.mg, self.mu }, rows);
                try self.tk.act.swiglu(self.s, self.mg, self.inter, self.mu, self.inter, self.act, null, rows, self.inter);
            }
        }
        if (down_q1) {
            const ms = self.m.s;
            try kern.W4a4.draft.rows1Sk(&self.tk.w4a4.?, self.s, L.down.nvfp4, self.act, ms.q4_codes, ms.q4_scales, ms.q4_inv, self.y, ms.q4_sk, rows);
        } else if (rows > 32) {
            try project1(self, L.down, self.act, self.y, rows);
        } else try project2(self, L.down, self.act, self.y, rows);
    }

    // Final residual add + dual norm (selector + scaled lm_head) + pack 15 draft rows + lm_head top-16
    const head_topk = n1 >= 30 and self.m.w.head == .nvfp4 and canW4a41(self, self.m.w.head.nvfp4, n1) and cfg.sel_top_k == 16;
    const head_topk2 = !head_topk and n1 > 0 and n1 <= 16 and self.m.w.head == .nvfp4 and canW4a4(self, self.m.w.head.nvfp4, n1) and cfg.sel_top_k == 16;
    if ((use_dfuse and head_topk) or (use_dfuse2 and head_topk2)) {
        const ms = self.m.s;
        const q4 = &self.tk.w4a4.?;
        if (head_topk) {
            try kern.W4a4.draft.tailDualNormQuant1(q4, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.norm_head_f32, self.tk_sel, S, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.rows1Topk16Pre(q4, self.s, self.m.w.head.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        } else {
            try kern.W4a4.draft.tailDualNormQuant2(q4, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.norm_head_f32, self.tk_sel, S, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.rows2Topk16Pre(q4, self.s, self.m.w.head.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        }
    } else {
        if (use_dfuse) {
            try kern.W4a4.draft.convAddNormQuant1(&self.tk.w4a4.?, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.x, rows, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, 0, 0, 0);
        } else {
            try launchConv(self, self.y, self.layers[cfg.layers - 1].mconv.base, self.yc, rows, 1);
            try launchAddNorm(self, self.resid, self.yc, self.norm_bf16, self.x, rows);
        }
        try self.tk.norms.rms(self.s, self.resid, .bf16, self.norm_head_f32, self.y, .bf16, rows, cfg.hidden, cfg.eps);
        const h_bytes = cfg.hidden * 2;
        const cp_sel: cuda.abi.Memcpy2D = .{ .src = self.x + h_bytes, .src_pitch = block * h_bytes, .dst = self.tk_sel, .dst_pitch = draft_depth * h_bytes, .width = draft_depth * h_bytes, .height = S };
        const cp_head: cuda.abi.Memcpy2D = .{ .src = self.y + h_bytes, .src_pitch = block * h_bytes, .dst = self.tk_head, .dst_pitch = draft_depth * h_bytes, .width = draft_depth * h_bytes, .height = S };
        try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_sel, self.s.handle), "cuMemcpy2DAsync");
        try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_head, self.s.handle), "cuMemcpy2DAsync");
        if (head_topk) {
            const ms = self.m.s;
            try kern.W4a4.draft.rows1Topk16(&self.tk.w4a4.?, self.s, self.m.w.head.nvfp4, self.tk_head, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        } else {
            if (n1 > 30) {
                try project1(self, self.m.w.head, self.tk_head, self.logits, n1);
            } else try project(self, self.m.w.head, self.tk_head, self.logits, n1, false);
            if (cfg.softcap) |cap| try self.tk.act.softcap(self.s, self.logits, self.logits, n1, cfg.vocab, cap);
            const ta: TopkArgs = .{ .rows = @intCast(n1), .vocab = @intCast(cfg.vocab), .k = @intCast(cfg.sel_top_k), .stride = @intCast(cfg.vocab) };
            var a: cuda.Args = .{};
            a.add(self.logits);
            a.add(ta);
            for ([_]u64{ self.topk_v, self.topk_i, self.topk_bad }) |v| a.add(v);
            try cuda.launch.launch(self.dk.topk_part, .{ .grid = .{ .x = @intCast(n1), .y = dc.topk_chunks }, .block = .{ .x = 256 } }, self.s, &a);
            var b: cuda.Args = .{};
            for ([_]u64{ self.topk_v, self.topk_i, self.topk_bad }) |v| b.add(v);
            b.add(ta);
            b.add(self.vals);
            b.add(self.top_ids);
            try cuda.launch.launch(self.dk.topk_merge, .{ .grid = .{ .x = @intCast(n1) }, .block = .{ .x = 256 } }, self.s, &b);
        }
    }
    const tail_pdl = self.tk.w4a4 != null and (head_topk or head_topk2);
    if (self.sel_proj_raw != 0 and n1 >= 64 and cfg.sel_rank % 64 == 0 and cfg.hidden % 64 == 0) {
        try self.dk.launchBf16MmSk(self.s, self.tk_sel, self.sel_proj_raw, self.part, self.hid, n1, cfg.sel_rank, cfg.hidden, 3, tail_pdl);
    } else try project(self, self.sel_proj, self.tk_sel, self.hid, n1, false);
    if (self.tree_nodes > 0) {
        var ea: cuda.Args = .{};
        for ([_]u64{ self.ids, self.top_ids, self.hid, self.pred_cb_d, self.succ_cb_d, self.sel_edges }) |v| ea.add(v);
        ea.add(int(draft_depth));
        ea.add(int(block));
        ea.add(int(cfg.vocab));
        try cuda.launch.launch(self.dk.sel_edges, .{ .grid = .{ .x = @intCast(S), .y = @intCast(draft_depth) }, .block = .{ .x = 256 }, .pdl = tail_pdl }, self.s, &ea);
    }
}
