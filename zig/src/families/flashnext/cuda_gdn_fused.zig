//! The prompt GDN block's launches: fn_gdn_fused (front, chain, gated norm in one kernel a value head), its split form.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const Heads = @import("cuda_heads.zig").Heads;
const parts = @import("cuda_batch_state.zig");
const eps = @import("cuda_prompt_wt.zig").eps;
const Gdn = @import("cuda_batch_kernels.zig").Gdn;

/// One kernel a value head for a lone stream's pass, unless TF_FLASHNEXT_GDN_FUSED=0 (three launches, the same bits).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_FUSED", true) catch true;
}

/// fn_gdn_fused's inputs: projection rows, conv window and taps, gate parameters, the state and where it goes.
pub const In = struct { proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, state: u64, state_out: u64, norm: u64, heads: Heads, cuts: [2]Cut = .{ .{}, .{} } };

/// A prompt cache mark inside the pass: the state after `row` rows (1 .. rows) also into `state`; row 0: none.
pub const Cut = struct { row: u32 = 0, state: u64 = 0 };

/// fn_gdn_front, fn_gdn_chain_tpr and fn_gdn_norm over `rows` rows in one launch (their bits): out and xs.
pub fn launch(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, out: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(in.norm);
    a.add(eps);
    for ([_]u64{ out, xs, 0 }) |v| a.add(v); // no fp32 readouts kept
    // the marks run with whole heads only: a rank's half set (fn_gdn_fused_h8) takes none
    std.debug.assert(in.heads.nv == gdn.nv or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
    if (in.heads.nv == gdn.nv) for (in.cuts) |c| {
        a.add(@as(c_int, @intCast(c.row)));
        a.add(c.state);
    };
    try cuda.launch.launch(f, .{ .grid = .{ .x = in.heads.nv }, .block = .{ .x = parts.gdn_fused_threads }, .shared = parts.gdn_fused_smem }, stream, &a);
}

/// fn_gdn_norm over `rows` readouts ys: the gated norm into out, its sums into xs.
pub fn norm(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, heads: Heads) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv } }, stream, &b);
}

/// fn_gdn_chain_split's state rows a block (gdn_split::ROWS) and threads a row (gdn_split::TPR).
pub const split_rows: u32 = 64;
pub const split_tpr: u32 = 8;
pub const split_threads: u32 = split_rows * split_tpr;
/// fn_gdn_chain_split's staged rows: 2 x 16 steps of q, k (128 fp32 each), its v rows, g and beta.
pub const split_smem: u32 = 2 * 16 * ((2 * 128 + split_rows) * 4 + 16);

/// Whether a pass on heads h splits each head's state rows over blocks: when every block has an SM of its own.
pub fn splitOn(sms: u32, h: Heads) bool {
    return sms >= h.nv * (gdn.dv / split_rows);
}

/// The unfused rows the split form passes through memory: fn_gdn_front's outputs and the chain's readouts.
pub const Rows = struct { q: u64, k: u64, v: u64, gb: u64, ys: u64 };

/// A prompt pass's GDN block: the split form where splitOn allows, else fn_gdn_fused; the same bits either way.
pub fn run(g: *const Gdn, stream: cuda.Stream, in: In, rows: usize, r: Rows, out: u64, xs: u64, sms: u32) !void {
    if (splitOn(sms, in.heads)) return split(g, stream, in, rows, r, out, xs);
    try launch(g.fused, stream, in, rows, out, xs);
}

/// The split form of `launch`: fn_gdn_front, fn_gdn_chain_split (marks included) and fn_gdn_norm, launch's bits.
pub fn split(g: *const Gdn, stream: cuda.Stream, in: In, rows: usize, r: Rows, out: u64, xs: u64) !void {
    const h = in.heads;
    var f: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, r.q, r.k, r.v, r.gb }) |v| f.add(v);
    try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(rows), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, stream, &f);
    var a: cuda.Args = .{};
    for ([_]u64{ r.q, r.k, r.v, r.gb, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(r.ys);
    // the marks run with whole heads only: a rank's half set (fn_gdn_chain_split_h8) takes none
    std.debug.assert(h.nv == gdn.nv or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
    if (h.nv == gdn.nv) for (in.cuts) |c| {
        a.add(@as(c_int, @intCast(c.row)));
        a.add(c.state);
    };
    const grid: cuda.launch.Dim3 = .{ .x = h.nv, .y = @as(u32, @intCast(gdn.dv)) / split_rows };
    try cuda.launch.launch(g.split, .{ .grid = grid, .block = .{ .x = split_threads }, .shared = split_smem }, stream, &a);
    try norm(g.norm, stream, r.ys, in.proj, in.norm, out, xs, rows, h);
}

test "the split chain runs where each of its blocks has an SM: a GB10's rank halves, every head set on 188 SMs" {
    try std.testing.expect(!splitOn(48, .full));
    try std.testing.expect(splitOn(48, .half));
    try std.testing.expect(splitOn(96, .full));
    try std.testing.expect(splitOn(188, .full) and splitOn(188, .half));
    try std.testing.expect(!splitOn(40, .half));
}
