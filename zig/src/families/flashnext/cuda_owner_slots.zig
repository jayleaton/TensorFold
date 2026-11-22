//! A --tp 2 prompt pass's expert exchange by owner slots: each rank sends only the half rows of y the peer needs.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

const dims = wt.dims;
const share = cuda.rank_scatter.share;
/// Floats a half row of y: the unit a rank owns, two a routed pair's owner, one each of the split shared slot.
pub const unit = dims / 2;

/// The rank's experts and shared split: what decides which half rows of each pair it owns.
pub const Owner = struct { first: usize, count: usize, split: bool, rank: usize };

/// Each block's half-row prefix sums on the device, their pinned host copy, and the event after the copy.
pub const Bufs = struct {
    dev: cuda.DeviceBuffer,
    host: cuda.HostBuffer,
    ready: cuda.Event,

    /// Ints of the two blocks' prefix sums for passes of up to `cap` rows.
    pub fn ints(cap: usize) usize {
        return 2 * ((cap + 1) / 2 + 1);
    }

    pub fn alloc(d: *const cuda.Driver, cap: usize) !Bufs {
        var dev = try cuda.DeviceBuffer.alloc(d, ints(cap) * 4);
        errdefer dev.free();
        var host = try cuda.HostBuffer.alloc(d, ints(cap) * 4);
        errdefer host.free();
        return .{ .dev = dev, .host = host, .ready = try cuda.Event.init(d, false) };
    }

    pub fn free(b: *Bufs) void {
        b.ready.deinit();
        b.host.free();
        b.dev.free();
    }
};

/// Rows [k0, k1) of both blocks and the half rows each way: what one send and receive move.
pub const Round = struct { k0: usize, k1: usize, send: usize, recv: usize };

/// From row k0, the most rows whose half rows each way fit `cap`: both ranks see the same two sums, so the same rounds.
pub fn nextRound(send: []const i32, recv: []const i32, k0: usize, cap: usize) Round {
    var k1 = k0 + 1;
    std.debug.assert(fits(send, recv, k0, k1, cap)); // a row: 2 x slots half rows; the pack space: slots / 4 a cap row
    while (k1 + 1 < send.len and fits(send, recv, k0, k1 + 1, cap)) k1 += 1;
    return .{ .k0 = k0, .k1 = k1, .send = span(send, k0, k1), .recv = span(recv, k0, k1) };
}

fn span(pre: []const i32, k0: usize, k1: usize) usize {
    return @intCast(pre[k1] - pre[k0]);
}

fn fits(send: []const i32, recv: []const i32, k0: usize, k1: usize, cap: usize) bool {
    return span(send, k0, k1) <= cap and span(recv, k0, k1) <= cap;
}

fn ownerArgs(a: *cuda.Args, o: Owner, slots: usize) void {
    for ([_]usize{ slots, o.first, o.count, @intFromBool(o.split), o.rank }) |v| a.add(@as(i32, @intCast(v)));
}

/// Before the experts: each block's half-row sums, copied to the host while the experts run.
pub fn plan(pass: anytype, b: Bufs, o: Owner, n: usize, h: usize) !void {
    const peer = share(n, 2, 1 - o.rank);
    const own = share(n, 2, o.rank);
    var a: cuda.Args = .{};
    a.add(pass.s.picks);
    a.add(b.dev.ptr);
    for ([_]usize{ peer[0], peer[1] - peer[0], own[0], own[1] - own[0], h }) |v| a.add(@as(i32, @intCast(v)));
    ownerArgs(&a, o, pass.s.slots);
    try cuda.launch.launch(pass.k.owner_rows, .{ .grid = .{ .x = 2 }, .block = .{ .x = 1024 } }, pass.stream, &a);
    const d = pass.stream.d;
    try d.check(d.api.cuMemcpyDtoHAsync_v2(b.host.bytes.ptr, b.dev.ptr, 2 * (h + 1) * 4, pass.stream.handle), "cuMemcpyDtoHAsync");
    try b.ready.record(pass.stream);
}

/// After the experts: rounds of packed half rows each way, each round's own rows summed as fn_moe_sum would.
pub fn exchange(pass: anytype, c: anytype, b: Bufs, o: Owner, n: usize, h: usize) !void {
    const s = pass.s;
    try c.reached(b.ready);
    const pre = b.host.slice(i32);
    const send = pre[0 .. h + 1];
    const recv = pre[h + 1 ..][0 .. h + 1];
    const peer = share(n, 2, 1 - o.rank);
    const own = share(n, 2, o.rank);
    // the experts' activations are spent by now: the packed half rows go there
    const cap = s.cap * s.slots * wt.moe_w * 2 / (unit * 4);
    var k0: usize = 0;
    while (k0 < h) {
        const r = nextRound(send, recv, k0, cap);
        try pack(pass, b.dev.ptr, o, peer, r);
        // the peer's rows in y are packed already: what arrives goes there
        const region = s.y + (peer[0] + r.k0) * s.slots * dims * 4;
        try c.swap(pass.stream, s.moe_act, r.send * unit, region, r.recv * unit);
        try sum(pass, b.dev.ptr + (h + 1) * 4, o, region, own, r);
        k0 = r.k1;
    }
}

fn pack(pass: anytype, pre: u64, o: Owner, peer: [2]usize, r: Round) !void {
    var a: cuda.Args = .{};
    a.add(pass.s.y);
    a.add(pass.s.picks);
    a.add(pre);
    a.add(pass.s.moe_act);
    for ([_]usize{ peer[0], peer[1] - peer[0], r.k0, unit / 4 }) |v| a.add(@as(i32, @intCast(v)));
    ownerArgs(&a, o, pass.s.slots);
    try cuda.launch.launch(pass.k.owner_pack, .{ .grid = .{ .x = @intCast(r.k1 - r.k0) }, .block = .{ .x = 256 } }, pass.stream, &a);
}

fn sum(pass: anytype, pre: u64, o: Owner, recv: u64, own: [2]usize, r: Round) !void {
    const s = pass.s;
    var a: cuda.Args = .{};
    a.add(s.y);
    a.add(recv);
    a.add(s.wts);
    a.add(s.picks);
    a.add(pre);
    a.add(s.moe_f32);
    for ([_]usize{ own[0], own[1] - own[0], r.k0, dims }) |v| a.add(@as(i32, @intCast(v)));
    ownerArgs(&a, o, pass.s.slots);
    try cuda.launch.launch(pass.k.owner_sum, .{ .grid = .{ .x = @intCast(r.k1 - r.k0), .y = dims / 256 }, .block = .{ .x = 256 } }, pass.stream, &a);
}

test {
    _ = @import("cuda_owner_slots_test.zig");
}
