//! Muse Glimmer 1.5 batched chain/tree verify and KV compaction helpers for lanes.Backend.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const c = @import("config.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const bmod = @import("backend.zig");

const be = lanes.backend;
const Backend = bmod.Backend;
const Pick = cuda.tree_round.Pick;

pub fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
    const x = Backend.self(ptr);
    const chains = try x.gpa.alloc(mdl.Chain, windows.len);
    defer x.gpa.free(chains);
    var total: usize = 0;
    for (windows, chains) |w, *ch| {
        if (w.held != 0) return error.NoHeldDrafts;
        if (w.parents != null and x.m.kv_fmt == .bf16) return error.ChainsOnly;
        if (w.masks.len != 0 and w.masks.len != w.rows() * bmod.words) return error.InvalidGrammarMasks;
        const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
        if (w.rows() > bmod.max_window) return error.WindowTooWide;
        l.base = l.len;
        l.rows.clearRetainingCapacity();
        try l.rows.append(x.gpa, w.pending);
        try l.rows.appendSlice(x.gpa, w.tokens);
        if (w.parents) |ps| {
            if (ps.len != l.rows.items.len or w.positions.len != l.rows.items.len) return error.PositionMismatch;
            var depths: [bmod.max_window]u64 = undefined;
            for (ps, w.positions, 0..) |p, pos, r| {
                if (r == 0) {
                    if (p != -1) return error.PositionMismatch;
                    depths[0] = 0;
                } else {
                    if (p < 0 or p >= @as(i32, @intCast(r))) return error.PositionMismatch;
                    depths[r] = depths[@intCast(p)] + 1;
                }
                if (pos != l.base + depths[r] + 1) return error.PositionMismatch;
            }
        } else {
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
        }
        ch.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items, .parents = w.parents };
        total += l.rows.items.len;
    }
    if (total > bmod.round_rows) return error.RoundTooWide;
    const fuse_sc = windows.len > 0 and blk: {
        for (windows) |w| {
            const l = x.lanes.getPtr(w.stream).?;
            if (l.sampled or w.masks.len != 0) break :blk false;
        }
        break :blk true;
    };
    const fuse_head_argmax = fuse_sc and total > 0 and x.k.mlp4 == .two and x.k.w4a4 != null and x.m.w.head == .nvfp4 and kern.W4a4.eligible2(x.m.w.head.nvfp4);
    const picks_dst = x.picks.ptr + bmod.ring * @sizeOf(Pick);
    try mdl.forwardEx(x.m, x.k, x.s, chains, false, 0, total, fuse_sc, if (fuse_head_argmax) picks_dst else 0);
    var at: usize = 0;
    if (fuse_sc) {
        @memset(x.greedy[bmod.ring..][0..total], true);
        if (!fuse_head_argmax) {
            const v = c.vocab;
            try x.k.round.argmaxSoftcap(x.s, x.m.s.logits, picks_dst, total, v, v, x.m.w.config.final_logit_softcapping);
        }
    } else {
        var i: usize = 0;
        while (i < windows.len) {
            const l = x.lanes.getPtr(windows[i].stream).?;
            if (!l.sampled and windows[i].masks.len == 0) {
                const start = at;
                while (i < windows.len) : (i += 1) {
                    const wl = x.lanes.getPtr(windows[i].stream).?;
                    if (wl.sampled or windows[i].masks.len != 0) break;
                    at += wl.rows.items.len;
                }
                const run_n = at - start;
                @memset(x.greedy[bmod.ring + start ..][0..run_n], true);
                const v = c.vocab;
                try x.k.round.argmax(x.s, x.m.s.logits + start * v * 2, x.picks.ptr + (bmod.ring + start) * @sizeOf(Pick), run_n, v, v);
            } else if (l.sampled and windows[i].masks.len == 0) {
                const start = at;
                var pos_m: [bmod.round_rows]i32 = undefined;
                var rule_m: [bmod.round_rows]cuda.sample.Rule = undefined;
                const v = c.vocab;
                const slices = (v + cuda.sample.Draws.draw_slice - 1) / cuda.sample.Draws.draw_slice;
                var any_sliced = false;
                while (i < windows.len) : (i += 1) {
                    const wl = x.lanes.getPtr(windows[i].stream).?;
                    if (!wl.sampled or windows[i].masks.len != 0) break;
                    const rv = wl.rule_val.?;
                    if (rv.top_k != 0 and rv.top_k <= 32 and slices * rv.top_k <= 1024) any_sliced = true;
                    for (windows[i].positions) |pos| {
                        pos_m[at - start] = @intCast(pos - 1);
                        rule_m[at - start] = rv;
                        at += 1;
                    }
                }
                const run_n = at - start;
                @memset(x.greedy[bmod.ring + start ..][0..run_n], false);
                const mp = x.meta.ptr + start * 4;
                const rp = x.rules.ptr + start * @sizeOf(cuda.sample.Rule);
                const sp: ?u64 = if (any_sliced) x.draw_scratch.ptr + start * cuda.sample.Draws.row_scratch else null;
                try x.upload(mp, std.mem.sliceAsBytes(pos_m[0..run_n]));
                try x.upload(rp, std.mem.sliceAsBytes(rule_m[0..run_n]));
                try x.k.draws.drawRows(x.s, x.m.s.logits + start * v * 2, v, rp, mp, x.tok.ptr + (bmod.ring + start) * 4, run_n, sp);
            } else {
                try x.drawRows(l, x.m.s.logits, at, windows[i].positions, bmod.ring + at, at, windows[i].masks, at);
                at += l.rows.items.len;
                i += 1;
            }
        }
    }
    var got: [bmod.round_rows]u32 = undefined;
    try x.tokens(bmod.ring, got[0..total]);
    at = 0;
    for (windows, out) |w, o| {
        const l = x.lanes.getPtr(w.stream).?;
        const n = l.rows.items.len;
        @memcpy(o.sampled[0..n], got[at..][0..n]);
        @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
        l.len = l.base + n;
        l.hi = @max(l.hi, l.len);
        at += n;
    }
}

pub fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
    const x = Backend.self(ptr);
    var swa_b: kern.Kernels.KeepSwaBatch = .{};
    var i8_b: kern.Kernels.KeepI8Batch = .{};
    var n_b: usize = 0;
    for (windows, paths) |w, path| {
        const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
        if (path.len == 0 or path.len > l.rows.items.len) return error.BadKeepPath;
        var is_prefix = true;
        for (path, 0..) |idx, i| {
            if (idx >= l.rows.items.len) return error.BadKeepPath;
            if (i == 0) {
                if (idx != 0) return error.BadKeepPath;
            } else if (idx <= path[i - 1]) return error.BadKeepPath;
            if (idx != i) is_prefix = false;
        }
        if (!is_prefix) {
            if (x.m.kv_fmt == .bf16) return error.ChainsOnly;
            const i8_kv_h = if (x.m.kv_fmt == .fp8_wht) 0 else x.m.w.kv_heads;
            if (n_b == 16) {
                try x.k.keepSwaBatch(x.s, x.m.rings, x.m.slots, mdl.ring, x.m.w.kv_width, swa_b, n_b, mdl.sliding_layers);
                try x.k.keepI8Batch(x.s, x.m.arena, x.m.pageBytes(), x.m.layerPageBytes(), kern.page, x.m.w.kv_width, i8_kv_h, i8_b, n_b, mdl.full_layers);
                n_b = 0;
            }
            swa_b.slot[n_b] = @intCast(l.slot);
            swa_b.base[n_b] = @intCast(l.base);
            swa_b.keep_len[n_b] = @intCast(path.len);
            i8_b.pt[n_b] = x.m.tableOf(l.slot);
            i8_b.base[n_b] = @intCast(l.base);
            i8_b.keep_len[n_b] = @intCast(path.len);
            for (path, 0..) |idx, i| {
                swa_b.r[n_b][i] = @intCast(idx);
                i8_b.r[n_b][i] = @intCast(idx);
            }
            n_b += 1;
        }
        l.len = l.base + path.len;
    }
    if (n_b > 0) {
        const i8_kv_h = if (x.m.kv_fmt == .fp8_wht) 0 else x.m.w.kv_heads;
        try x.k.keepSwaBatch(x.s, x.m.rings, x.m.slots, mdl.ring, x.m.w.kv_width, swa_b, n_b, mdl.sliding_layers);
        try x.k.keepI8Batch(x.s, x.m.arena, x.m.pageBytes(), x.m.layerPageBytes(), kern.page, x.m.w.kv_width, i8_kv_h, i8_b, n_b, mdl.full_layers);
    }
}
