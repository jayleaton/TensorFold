//! Persistent helper threads for parallel per-stream candidate widening and selector walking in DFlash2 frames.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const context = @import("context.zig");
const select = @import("select.zig");
const util = @import("util.zig");

const dr = lanes.drafter;
const Ctx = context.Ctx;

pub const Job = struct {
    act: hip.ops.Kind,
    topk: usize,
    rank: usize,
    tree_nodes: usize,
    predecessor: []const u16,
    successor: []const u16,
    logits: []f32,
    projected: []f32,
    items: []const dr.Hold,
    contexts: []const *Ctx,
    top_ids: []align(1) const u32,
    top_vals_raw: []align(1) const u16,
    hp_raw: []align(1) const u16,
    per: usize,

    pub fn runRange(j: Job, lo: usize, hi: usize) !void {
        if (lo >= hi) return;
        const per = j.per;
        const k_lo = lo * per * j.topk;
        const k_hi = hi * per * j.topk;
        const r_lo = lo * per * j.rank;
        const r_hi = hi * per * j.rank;
        util.widen(j.act, j.top_vals_raw[k_lo..k_hi], j.logits[k_lo..k_hi]);
        util.widen(j.act, j.hp_raw[r_lo..r_hi], j.projected[r_lo..r_hi]);
        for (lo..hi) |i| {
            const it = j.items[i];
            const ctx = j.contexts[i];
            const cand: select.Candidates = .{
                .apart = .{
                    .ids = @alignCast(j.top_ids[i * per * j.topk ..][0 .. per * j.topk]),
                    .logits = j.logits[i * per * j.topk ..][0 .. per * j.topk],
                    .projected = j.projected[i * per * j.rank ..][0 .. per * j.rank],
                },
                .topk = j.topk,
                .rank = j.rank,
                .predecessor = j.predecessor,
                .successor = j.successor,
                .sampling = it.sampling,
                .position = it.position,
            };
            if (j.tree_nodes > 0) {
                const limit = if (it.depth == 0) 0 else j.tree_nodes;
                ctx.grown = if (limit > 0) try select.grow(context.most_held + 1, cand, it.pending, per, limit, &ctx.held, &ctx.parents, &ctx.own) else 0;
                ctx.held_n = ctx.grown;
            } else {
                ctx.held_n = @min(it.depth, per);
                try select.chainProbs(cand, it.pending, ctx.held[0..ctx.held_n], ctx.probs[0..ctx.held_n]);
                ctx.greedy = it.sampling == null;
            }
        }
    }
};

/// Persistent helper pool (up to 7 background threads + caller = 8 workers) lazily started for frames of >= 4 streams.
pub const Pool = struct {
    const max_helpers = 7;

    mutex: std.Io.Mutex = .init,
    start_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    epoch: u64 = 0,
    closing: bool = false,
    remaining: std.atomic.Value(u32) = .init(0),
    active_helpers: usize = 0,
    threads: [max_helpers]?std.Thread = @splat(null),
    n_threads: usize = 0,
    started: bool = false,
    io: std.Io = undefined,
    job: Job = undefined,
    errs: [max_helpers + 1]?anyerror = @splat(null),

    pub fn deinit(p: *Pool, io: std.Io) void {
        if (p.n_threads == 0) return;
        p.mutex.lockUncancelable(io);
        p.closing = true;
        p.epoch += 1;
        p.start_cond.broadcast(io);
        p.mutex.unlock(io);
        for (p.threads[0..p.n_threads]) |*slot| {
            if (slot.*) |th| {
                th.join();
                slot.* = null;
            }
        }
        p.n_threads = 0;
    }

    pub fn run(p: *Pool, io: std.Io, job: Job) !void {
        if (job.items.len < 4) return job.runRange(0, job.items.len);
        p.ensureStarted(io);
        if (p.n_threads == 0) return job.runRange(0, job.items.len);

        const helpers = @min(p.n_threads, job.items.len - 1);
        const total = helpers + 1;
        p.job = job;
        @memset(p.errs[0..total], null);
        p.mutex.lockUncancelable(io);
        p.active_helpers = helpers;
        p.remaining.store(@intCast(helpers), .release);
        p.epoch += 1;
        p.start_cond.broadcast(io);
        p.mutex.unlock(io);

        const n = job.items.len;
        p.errs[0] = if (job.runRange(0, n / total)) null else |err| err;

        if (p.remaining.load(.acquire) != 0) {
            p.mutex.lockUncancelable(io);
            while (p.remaining.load(.acquire) != 0) p.done_cond.waitUncancelable(io, &p.mutex);
            p.mutex.unlock(io);
        }
        for (p.errs[0..total]) |e| if (e) |err| return err;
    }

    fn ensureStarted(p: *Pool, io: std.Io) void {
        if (p.started) return;
        p.started = true;
        p.io = io;
        const cpus = std.Thread.getCpuCount() catch 1;
        if (cpus <= 1) return;
        const want = @min(max_helpers, cpus - 1);
        var n: usize = 0;
        for (0..want) |idx| {
            p.threads[idx] = std.Thread.spawn(.{}, workerMain, .{ p, idx }) catch break;
            n += 1;
        }
        p.n_threads = n;
    }

    fn workerMain(p: *Pool, idx: usize) void {
        const io = p.io;
        var seen: u64 = 0;
        while (true) {
            p.mutex.lockUncancelable(io);
            while (p.epoch == seen and !p.closing) p.start_cond.waitUncancelable(io, &p.mutex);
            if (p.closing) {
                p.mutex.unlock(io);
                return;
            }
            seen = p.epoch;
            const helpers = p.active_helpers;
            p.mutex.unlock(io);
            if (idx >= helpers) continue;

            const total = helpers + 1;
            const w = idx + 1;
            const n = p.job.items.len;
            const lo = (w * n) / total;
            const hi = ((w + 1) * n) / total;
            p.errs[w] = if (p.job.runRange(lo, hi)) null else |err| err;
            if (p.remaining.fetchSub(1, .acq_rel) == 1) {
                p.mutex.lockUncancelable(io);
                p.done_cond.signal(io);
                p.mutex.unlock(io);
            }
        }
    }
};
