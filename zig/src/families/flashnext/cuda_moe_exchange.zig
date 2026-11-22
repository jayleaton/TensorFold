//! A prompt pass's routed-expert exchange at --tp 2: each rank sums its share of rows' slots, then gathers the sums.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const moe = @import("cuda_batch_moe.zig");
const owner = @import("cuda_owner_slots.zig");
pub const Owner = owner.Owner;

const dims = wt.dims;
const share = cuda.rank_scatter.share;

/// Rows past any decode round or verify window: `world` and `n` are what both ranks' passes agree on.
pub fn rowSplit(world: usize, n: usize) bool {
    return world == 2 and n > mtp.round_rows;
}

/// Rows of each rank's reduce-scatter block: rank 0's share, which rank 1's pads to (row n when n is odd).
pub fn block(n: usize) usize {
    return share(n, 2, 0)[1];
}

/// Rows of y the clear spans: a split pass's two blocks, else the pass's own.
pub fn clearedRows(world: usize, n: usize) usize {
    return if (rowSplit(world, n)) 2 * block(n) else n;
}

/// Before the experts: the owner-slot exchange's sums started, or null where the reduce-scatter stays (a capture).
pub fn plan(pass: anytype, o: Owner, n: usize) !?Owner {
    const b = pass.s.owner orelse return error.TensorParallelUnavailable;
    if (try cuda.graph.captureStatus(pass.stream) != .none) return null;
    try owner.plan(pass, b, o, n, block(n));
    return o;
}

/// y's slots, a rank's values and the other's +0, to their fp32 sum in moe_f32 on both ranks: the pending_f32 form.
pub fn run(pass: anytype, c: anytype, planned: ?Owner, n: usize) !void {
    const s = pass.s;
    const h = block(n);
    const own = share(n, 2, c.rank);
    if (planned) |o| try owner.exchange(pass, c, s.owner.?, o, n, h) else {
        try c.sumBlock(pass.stream, s.y, h * s.slots * dims);
        try moe.sumSlots(pass, own[0], own[1] - own[0]);
    }
    try c.gatherF32(pass.stream, s.moe_f32 + own[0] * dims * 4, s.moe_f32, h * dims);
    pass.pending_f32 = true;
}

test {
    if (@import("builtin").os.tag != .windows) _ = @import("cuda_moe_exchange_test.zig"); // over a Unix socket pair
}
