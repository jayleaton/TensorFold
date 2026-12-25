//! Host tests proving draft_tree refuses non-finite rows and out-of-bounds token indices cleanly.
const std = @import("std");
const dt = @import("draft_tree.zig");
const shape = @import("shape.zig");
const Sampling = @import("sampling.zig").Sampling;

const lp_words = 3 + 2 * dt.lp_top;

fn expectNonfiniteAllPaths(c: dt.Candidates, pending: u32, rows: usize) !void {
    const t = std.testing;
    var chain_out: [2]u32 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.chain(c, pending, chain_out[0..rows]));
    const lane_shape: shape.Shape = .{
        .parents = @constCast(&[_]i32{-1}),
        .depths = @constCast(&[_]u8{0}),
        .ranks = @constCast(&[_]u8{0}),
        .expected = 0,
    };
    var lane_out: [1]u32 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.lanesOf(c, pending, rows, &lane_shape, &lane_out));
    var tokens: [4]u32 = undefined;
    var parents: [4]i32 = undefined;
    var own: [4]f64 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.grow(64, c, pending, rows, 4, &tokens, &parents, &own));
    var captured: [dt.branch * 65]dt.GrowNode = undefined;
    var capture: dt.GrowTrace = .{ .nodes = &captured };
    try t.expectError(error.ProposalNonfinite, dt.growTraced(64, c, pending, rows, 4, &tokens, &parents, &own, &capture));
}

test "draft_tree: topk_merge all-NaN sentinel (0xFFFFFFFF, -inf) refuses without codebook OOB" {
    const t = std.testing;
    const rank = 2;
    const vocab = 8;
    const zeros: [vocab * rank]u16 = @splat(0);
    const hp_words: [rank]u16 = @splat(0);
    const hp_apart = [_]f32{ 0, 0 };
    var words: [lp_words]u32 = @splat(0);
    for (0..4) |j| {
        words[2 + j] = 0xFFFF_FFFF;
        words[2 + dt.lp_top + j] = @bitCast(-std.math.inf(f32));
    }
    const apart_ids = [_]u32{ 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF };
    const neg_inf = -std.math.inf(f32);
    const apart_logits = [_]f32{ neg_inf, neg_inf, neg_inf, neg_inf };
    for ([_]?Sampling{ null, .{ .seed = 7, .temperature = 0.7 } }) |sampling| {
        const c_words: dt.Candidates = .{
            .words = std.mem.sliceAsBytes(&words),
            .projected = std.mem.sliceAsBytes(&hp_words),
            .topk = 4,
            .rank = rank,
            .predecessor = &zeros,
            .successor = &zeros,
            .sampling = sampling,
            .position = 12,
        };
        try expectNonfiniteAllPaths(c_words, 0, 1);
        var c_apart = c_words;
        c_apart.words = &.{};
        c_apart.projected = &.{};
        c_apart.apart = .{ .ids = &apart_ids, .logits = &apart_logits, .projected = &hp_apart };
        try expectNonfiniteAllPaths(c_apart, 0, 1);
        var c_no_rank = c_words;
        c_no_rank.rank = 0;
        try expectNonfiniteAllPaths(c_no_rank, 0, 1);
    }
    // Positive control: bringing ids inside vocab and setting finite logits restores selection.
    for (0..4) |j| {
        words[2 + j] = @intCast(j + 1);
        words[2 + dt.lp_top + j] = @bitCast(@as(f32, @floatFromInt(4 - j)));
    }
    const ok: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp_words),
        .topk = 4,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    var out: [1]u32 = undefined;
    try dt.chain(ok, 0, &out);
    try t.expectEqual(@as(u32, 1), out[0]);
}

test "draft_tree: out-of-vocab pending or candidate id is refused at exact vocab boundary and u32 max" {
    const rank = 2;
    const vocab = 4;
    const zeros: [vocab * rank]u16 = @splat(0);
    const hp: [rank]u16 = @splat(0);
    var words: [lp_words]u32 = @splat(0);
    for (0..2) |j| {
        words[2 + j] = @intCast(j);
        words[2 + dt.lp_top + j] = @bitCast(@as(f32, 2 - @as(f32, @floatFromInt(j))));
    }
    const base: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp),
        .topk = 2,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    // Exact boundary on pending (pred == vocab).
    try expectNonfiniteAllPaths(base, vocab, 1);
    // Out-of-vocab candidate id (id == vocab and id == u32 max) even on non-winning slot.
    words[2 + 1] = vocab;
    try expectNonfiniteAllPaths(base, 0, 1);
    words[2 + 1] = 0xFFFF_FFFF;
    try expectNonfiniteAllPaths(base, 0, 1);
}

test "draft_tree: NaN and +inf logits or non-finite selector projections are refused" {
    const t = std.testing;
    const rank = 1;
    const vocab = 4;
    const zeros: [vocab * rank]u16 = @splat(0);
    var hp: [rank]u16 = .{0x3c00};
    var words: [lp_words]u32 = @splat(0);
    words[2 + 0] = 0;
    words[2 + 1] = 1;
    words[2 + dt.lp_top + 0] = @bitCast(std.math.nan(f32));
    words[2 + dt.lp_top + 1] = @bitCast(@as(f32, 1.0));
    const c: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp),
        .topk = 2,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    try expectNonfiniteAllPaths(c, 0, 1);

    // +inf unary logit is also refused.
    words[2 + dt.lp_top + 0] = @bitCast(std.math.inf(f32));
    try expectNonfiniteAllPaths(c, 0, 1);

    // Non-finite bf16 selector projection with finite unary logits is refused.
    words[2 + dt.lp_top + 0] = @bitCast(@as(f32, 2.0));
    hp[0] = 0x7fc0;
    try expectNonfiniteAllPaths(c, 0, 1);

    // Non-finite DSpine table logit is refused.
    hp[0] = 0;
    const table = [2][2]f32{ .{ 1.0, std.math.nan(f32) }, .{ 0.0, 0.0 } };
    const table_c: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.asBytes(&table),
        .topk = 2,
        .rank = 0,
        .predecessor = &.{},
        .successor = &.{},
        .table = true,
    };
    try expectNonfiniteAllPaths(table_c, 0, 1);

    // Partially masked row (valid -inf mixed with finite in-bounds id) stays valid.
    words[2 + dt.lp_top + 1] = @bitCast(-std.math.inf(f32));
    var out: [1]u32 = undefined;
    try dt.chain(c, 0, &out);
    try t.expectEqual(@as(u32, 0), out[0]);
}

/// The bin the pre-fix formula picks for log-chances it could cast: the reference the guarded bin must keep.
fn referenceBin(own: f64) usize {
    return @min(15, @as(usize, @intFromFloat(@max(0, @floor(-own / 0.5)))));
}

fn binOf(sampled: bool, own: f64) !usize {
    var l: dt.Landing = .{};
    l.observe(sampled, own, true);
    var found: ?usize = null;
    for (l.counts[@intFromBool(sampled)], 0..) |x, i| if (x[0] != 0) {
        try std.testing.expect(found == null);
        try std.testing.expectEqual(@as(f64, 1), x[1]);
        found = i;
    };
    return found orelse error.TestUnexpectedResult;
}

test "draft_tree: landing bins keep every castable log-chance's bin and send huge or non-finite ones to the last" {
    const t = std.testing;
    // every half-nat edge from 0 to -8, the values either side of it, and castable values far past the last bin
    var own: f64 = 0.25;
    while (own >= -9) : (own -= 0.125) {
        for ([_]f64{ own, std.math.nextAfter(f64, own, 1), std.math.nextAfter(f64, own, -1) }) |v| {
            try t.expectEqual(referenceBin(v), try binOf(false, v));
            try t.expectEqual(referenceBin(v), try binOf(true, v));
        }
    }
    for ([_]f64{ -1e3, -1e18, std.math.inf(f64), 1e300 }) |v| try t.expectEqual(referenceBin(v), try binOf(false, v));
    // past usize's range the old cast was illegal: a release build read counts[garbage] and crashed the engine
    const huge = [_]f64{ -1e20, -0x1p64, -3.0e38, -std.math.floatMax(f64), -std.math.inf(f64), std.math.nan(f64) };
    for (huge) |v| {
        try t.expectEqual(@as(usize, 15), try binOf(false, v));
        try t.expectEqual(@as(usize, 15), try binOf(true, v));
        var l: dt.Landing = .{};
        l.observe(true, v, false);
        const c = l.chance(false, v);
        try t.expectEqual(@as(f64, 0), c);
    }
    // a finite own chance keeps its exact prior: (landed + 2 e^own) / (offered + 2) bit for bit
    var l: dt.Landing = .{};
    l.observe(false, -0.3, true);
    l.observe(false, -0.3, false);
    const want: f64 = (1 + 2 * @exp(@as(f64, -0.3))) / (2 + 2);
    try t.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(l.chance(false, -0.3))));
}

test "draft_tree: a grown node with a finite log-chance below -2^64 is priced and landed without a crash" {
    const t = std.testing;
    // one row, two candidates: a sane logit and a finite garbage one (an overflowed cache row's huge negative score)
    var words: [lp_words]u32 = @splat(0);
    words[2 + 0] = 3;
    words[2 + 1] = 5;
    words[2 + dt.lp_top + 0] = @bitCast(@as(f32, 10));
    words[2 + dt.lp_top + 1] = @bitCast(@as(f32, -3.0e38));
    const zeros: [8]u16 = @splat(0);
    for ([_]?Sampling{ null, .{ .seed = 7, .temperature = 0.7 } }) |sampling| {
        const c: dt.Candidates = .{ .words = std.mem.sliceAsBytes(&words), .topk = 2, .rank = 0, .predecessor = &zeros, .successor = &zeros, .sampling = sampling, .position = 40 };
        var tokens: [4]u32 = undefined;
        var parents: [4]i32 = undefined;
        var own: [4]f64 = undefined;
        const n = try dt.grow(64, c, 1, 1, 4, &tokens, &parents, &own);
        try t.expectEqual(@as(usize, 2), n);
        try t.expectEqualSlices(u32, &.{ 3, 5 }, tokens[0..n]);
        try t.expect(std.math.isFinite(own[1]) and own[1] < -0x1p64);
        var landing: dt.Landing = .{};
        var chance: [2]f64 = undefined;
        for (&chance, parents[0..n], own[0..n]) |*o, p, x| o.* = landing.chance(sampling != null, x) * (if (p >= 0) chance[@intCast(p)] else 1);
        for (chance) |x| try t.expect(std.math.isFinite(x) and x >= 0 and x <= 1);
        landing.observeTree(sampling != null, parents[0..n], own[0..n], n, &.{ 0, 1 });
        try t.expectEqual(@as(f64, 1), landing.counts[@intFromBool(sampling != null)][15][0]);
    }
}

test "draft_tree: short output buffers bound grow and lanesOf instead of writing past them" {
    const t = std.testing;
    var words: [lp_words]u32 = @splat(0);
    for (0..4) |j| {
        words[2 + j] = @intCast(j);
        words[2 + dt.lp_top + j] = @bitCast(@as(f32, @floatFromInt(4 - j)));
    }
    const zeros: [8]u16 = @splat(0);
    const c: dt.Candidates = .{ .words = std.mem.sliceAsBytes(&words), .topk = 4, .rank = 0, .predecessor = &zeros, .successor = &zeros };
    var tokens: [4]u32 = undefined;
    var parents: [4]i32 = undefined;
    var own: [4]f64 = undefined;
    try t.expectEqual(@as(usize, 4), try dt.grow(64, c, 0, 1, 4, &tokens, &parents, &own));
    try t.expectEqual(@as(usize, 2), try dt.grow(64, c, 0, 1, 4, &tokens, parents[0..2], &own));
    try t.expectEqual(@as(usize, 3), try dt.grow(64, c, 0, 1, 4, &tokens, &parents, own[0..3]));
    const two: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, -1 }), .depths = @constCast(&[_]u8{ 0, 0 }), .ranks = @constCast(&[_]u8{ 0, 1 }), .expected = 0 };
    var out: [2]u32 = undefined;
    try dt.lanesOf(c, 0, 1, &two, &out);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, &out);
    try t.expectError(error.BadLanes, dt.lanesOf(c, 0, 1, &two, out[0..1]));
    const ragged: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, -1 }), .depths = @constCast(&[_]u8{0}), .ranks = @constCast(&[_]u8{ 0, 1 }), .expected = 0 };
    try t.expectError(error.BadLanes, dt.lanesOf(c, 0, 1, &ragged, &out));
}

test "draft_tree: precomputed selector edges match codebook walks and refuse nonfinite edges" {
    const t = std.testing;
    const rank = 2;
    var ids_apart: [8]u32 = undefined;
    var logits_apart: [8]f32 = undefined;
    const unary = [2][4]f32{ .{ 3, 2.5, 0, -1 }, .{ 2, 1.5, -5, 1 } };
    for (0..2) |r| for (0..4) |j| {
        ids_apart[r * 4 + j] = @intCast(4 * r + j);
        logits_apart[r * 4 + j] = unary[r][j];
    };
    const hp_apart = [_]f32{ 1.0, -1.5, 2.0, 0.5 };
    var books: [8 * rank]u16 = undefined;
    for (&books, 0..) |*b, i| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 5)) * 0.5 - 1)) >> 16);
    var edges_buf: [2 * 4 * 4]f32 = @splat(0);
    for (0..2) |r| for (0..4) |s_idx| {
        const pred_tok: u32 = if (r == 0) 6 else ids_apart[(r - 1) * 4 + s_idx];
        for (0..4) |c_idx| {
            const cand_tok = ids_apart[r * 4 + c_idx];
            var e: f32 = 0;
            for (0..rank) |k| {
                const p_v: f32 = @bitCast(@as(u32, books[pred_tok * rank + k]) << 16);
                const c_v: f32 = @bitCast(@as(u32, books[cand_tok * rank + k]) << 16);
                e += p_v * hp_apart[r * rank + k] * c_v;
            }
            edges_buf[(r * 4 + s_idx) * 4 + c_idx] = e;
        }
    };
    const ls: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, -1, 0 }), .depths = @constCast(&[_]u8{ 0, 0, 1 }), .ranks = @constCast(&[_]u8{ 0, 1, 0 }), .expected = 0 };
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.8 } }) |sampling| {
        const ref_c: dt.Candidates = .{
            .topk = 4,
            .rank = rank,
            .predecessor = &books,
            .successor = &books,
            .sampling = sampling,
            .position = 9,
            .apart = .{ .ids = &ids_apart, .logits = &logits_apart, .projected = &hp_apart },
        };
        const edge_c: dt.Candidates = .{
            .topk = 4,
            .rank = rank,
            .predecessor = &.{},
            .successor = &.{},
            .sampling = sampling,
            .position = 9,
            .apart = .{ .ids = &ids_apart, .logits = &logits_apart, .projected = &.{} },
            .edges = &edges_buf,
        };
        var x: [3]u32 = undefined;
        var y: [3]u32 = undefined;
        try dt.chain(ref_c, 6, x[0..2]);
        try dt.chain(edge_c, 6, y[0..2]);
        try t.expectEqualSlices(u32, x[0..2], y[0..2]);
        try dt.lanesOf(ref_c, 6, 2, &ls, &x);
        try dt.lanesOf(edge_c, 6, 2, &ls, &y);
        try t.expectEqualSlices(u32, &x, &y);
        var tok0: [6]u32 = undefined;
        var tok1: [6]u32 = undefined;
        var par0: [6]i32 = undefined;
        var par1: [6]i32 = undefined;
        var own0: [6]f64 = undefined;
        var own1: [6]f64 = undefined;
        const n0 = try dt.grow(64, ref_c, 6, 2, 6, &tok0, &par0, &own0);
        const n1 = try dt.grow(64, edge_c, 6, 2, 6, &tok1, &par1, &own1);
        try t.expectEqual(n0, n1);
        try t.expectEqualSlices(u32, tok0[0..n0], tok1[0..n1]);
        try t.expectEqualSlices(i32, par0[0..n0], par1[0..n1]);
        for (own0[0..n0], own1[0..n1]) |o0, o1| try t.expectApproxEqAbs(o0, o1, 1e-6);
    }
    edges_buf[0] = std.math.nan(f32);
    try expectNonfiniteAllPaths(.{
        .topk = 4,
        .rank = rank,
        .predecessor = &.{},
        .successor = &.{},
        .apart = .{ .ids = &ids_apart, .logits = &logits_apart, .projected = &.{} },
        .edges = &edges_buf,
    }, 6, 2);
}

test "DSpine table: each row's pick follows its sender's row; unary logits alone (no second pass) pick otherwise" {
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    for (0..2) |r| for (0..2) |j| {
        w[r * lp_words + 2 + j] = @intCast(10 * (r + 1) + j);
        w[r * lp_words + 2 + dt.lp_top + j] = @bitCast(@as(f32, if (j == 0) 1 else 0));
    };
    const table = [2][2][2]f32{ .{ .{ 1, 0 }, .{ 1, 0 } }, .{ .{ 0, 2 }, .{ 3, 0 } } };
    const none: [1]u16 = .{0};
    var c: dt.Candidates = .{ .words = &words, .projected = std.mem.asBytes(&table), .topk = 2, .rank = 1, .predecessor = &none, .successor = &none, .table = true };
    var out: [2]u32 = undefined;
    try dt.chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 21 }, &out);
    const lanes_shape: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, 0 }), .depths = @constCast(&[_]u8{ 0, 1 }), .ranks = @constCast(&[_]u8{ 1, 0 }), .expected = 0 };
    try dt.lanesOf(c, 7, 2, &lanes_shape, &out);
    try std.testing.expectEqualSlices(u32, &.{ 11, 20 }, &out);
    c.table = false;
    c.projected = std.mem.sliceAsBytes(none[0..1]);
    c.rank = 0;
    try dt.chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, &out);
}
