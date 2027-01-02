//! GPU parity and cancellation-boundary tests for K-sharded EXL3 mixer projections (`exl3.projectTp`).
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const base = @import("exl3.zig");
const abi = @import("../abi.zig");
const collective = @import("../collective.zig");
const launches = @import("../launches/exl3.zig");
const ops = @import("../ops/ops.zig");
const exl3_ops = @import("../ops/exl3.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const runtime = @import("../runtime.zig");

const fmt = core.exl3_format;
const quant = core.quant;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn readU16(r: *Rig, ptr: u64, count: usize) ![]u16 {
    const out = try gpa.alloc(u16, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 2));
    return out;
}

fn readU32(r: *Rig, ptr: u64, count: usize) ![]u32 {
    const out = try gpa.alloc(u32, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 4));
    return out;
}

fn readF32(r: *Rig, ptr: u64, count: usize) ![]f32 {
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 4));
    return out;
}

fn poisonArena(t: *Rig) !void {
    try t.arena.buf.?.fill8(0xff);
    t.arena.reset();
}

const GatherRankComm = struct {
    r: *const runtime.Runtime,
    rank: usize,
    world: usize,
    peers: [4]u64 = .{ 0, 0, 0, 0 },

    fn unusedReduce(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn allGather(ptr: *anyopaque, send: u64, recv: u64, n: usize, dtype: collective.Dtype, stream: abi.Stream) collective.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        if (dtype != .f32) return error.CollectiveFailed;
        const bytes = n * 4;
        for (0..self.world) |rk| {
            const src = if (rk == self.rank) send else self.peers[rk];
            runtime.check(self.r.api.hipMemcpyDtoDAsync(@ptrFromInt(recv + rk * bytes), @ptrFromInt(src), bytes, stream)) catch return error.CollectiveFailed;
        }
    }
    fn unusedBcast(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: usize, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn close(_: *anyopaque) void {}
    fn comm(self: *@This()) collective.Comm {
        return .{
            .ptr = self,
            .vtable = &.{ .all_reduce = unusedReduce, .all_gather = allGather, .broadcast = unusedBcast, .close = close },
            .rank = self.rank,
            .world = self.world,
        };
    }
};

fn verifyShardedCase(t: *Rig, rng: *rig.Rng, halves: u8, rows: usize, k_full: usize, n: usize, world: usize, f32_out: bool) !void {
    const w = fmt.Width{ .halves = halves };
    const trellis = try base.randomTrellis(rng, w, k_full, n);
    defer gpa.free(trellis);
    const suh = try base.randomHalves(rng, k_full);
    defer gpa.free(suh);
    const svh = try base.randomHalves(rng, n);
    defer gpa.free(svh);
    const x_bf = try gpa.alloc(u16, rows * k_full);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);

    var dt = try t.upload(trellis);
    defer dt.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dx = try t.upload(x_bf);
    defer dx.free();

    const full_proj: quant.Projection = .{ .n = @intCast(n), .k = @intCast(k_full), .exl3 = .{
        .trellis = at(dt),
        .suh = at(dsuh),
        .svh = at(dsvh),
        .halves = halves,
    } };

    const o = t.ops(&t.on);
    try poisonArena(t);
    const single = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, full_proj, rows, f32_out);
    try t.stream.synchronize();
    const want16 = if (!f32_out) try readU16(t, single.ptr, rows * n) else &[_]u16{};
    defer if (!f32_out) gpa.free(want16);
    const want32 = if (f32_out) try readU32(t, single.ptr, rows * n) else &[_]u32{};
    defer if (f32_out) gpa.free(want32);

    // Slice input, trellis k-tiles, and suh identically to exl3_load.sliceStoredCols.
    const part_k = k_full / world;
    const wk = launches.waves(k_full, n);
    const lw = wk / @as(u32, @intCast(world));
    const t_row_bytes: u64 = (n / 16) * w.tileWords() * 2;
    const shard_t_bytes: u64 = (part_k / 16) * t_row_bytes;

    var x_bufs: [4]DeviceBuffer = undefined;
    var p_bufs: [4]DeviceBuffer = undefined;
    var built: usize = 0;
    defer for (0..built) |i| {
        p_bufs[i].free();
        x_bufs[i].free();
    };
    const x_shard = try gpa.alloc(u16, rows * part_k);
    defer gpa.free(x_shard);

    for (0..world) |rk| {
        for (0..rows) |r| {
            @memcpy(x_shard[r * part_k ..][0..part_k], x_bf[r * k_full + rk * part_k ..][0..part_k]);
        }
        x_bufs[rk] = try t.upload(x_shard);
        errdefer x_bufs[rk].free();
        p_bufs[rk] = try t.alloc(@as(usize, lw) * rows * n * 4);
        built += 1;

        try poisonArena(t);
        const xh = try o.arena.take(rows * part_k * 2);
        const rk_suh = at(dsuh) + rk * part_k * 2;
        const rk_t = launches.stored(at(dt) + rk * shard_t_bytes, halves, n);
        try launches.rotIn(o.l, at(x_bufs[rk]), 2, rk_suh, xh, rows, part_k, o.stream);
        try launches.partial.linearPartial(o.l, xh, rk_t, at(p_bufs[rk]), rows, part_k, n, lw, o.stream);
        try t.stream.synchronize();
    }

    // Verify exl3.project refuses partial=true, and exl3.projectTp matches single-rank bit-for-bit on rank 0 and last.
    const test_ranks = [_]usize{ 0, world - 1 };
    for (test_ranks) |rk| {
        const rk_proj: quant.Projection = .{ .n = @intCast(n), .k = @intCast(part_k), .partial = true, .exl3 = .{
            .trellis = at(dt) + rk * shard_t_bytes,
            .suh = at(dsuh) + rk * part_k * 2,
            .svh = at(dsvh),
            .halves = halves,
        } };
        try std.testing.expectError(error.BadShape, o.project(.{ .ptr = at(x_bufs[rk]), .kind = .bf16 }, rk_proj, rows, f32_out));

        var gc: GatherRankComm = .{ .r = &t.r, .rank = rk, .world = world };
        for (0..world) |peer| gc.peers[peer] = at(p_bufs[peer]);
        try poisonArena(t);
        const tp_out = try exl3_ops.projectTp(o, gc.comm(), .{ .ptr = at(x_bufs[rk]), .kind = .bf16 }, rk_proj, rk_proj.exl3.?, rows, f32_out);
        try t.stream.synchronize();
        if (f32_out) {
            try std.testing.expectEqual(ops.Kind.f32, tp_out.kind);
            const got32 = try readU32(t, tp_out.ptr, rows * n);
            defer gpa.free(got32);
            try std.testing.expectEqualSlices(u32, want32, got32);
        } else {
            try std.testing.expectEqual(ops.Kind.bf16, tp_out.kind);
            const got16 = try readU16(t, tp_out.ptr, rows * n);
            defer gpa.free(got16);
            try std.testing.expectEqualSlices(u16, want16, got16);
        }
    }
}

test "exl3 mixer TP cancellation boundary: whole-projection finish gives 0x3288 vs per-rank 0x3280" {
    const t = try Rig.open(8 << 20);
    defer t.close();
    const n = 128;
    const wk: u32 = 4;
    // Column 0 holds the cancellation pair, columns 1..127 are 0 -> fwht128 replicates column 0 across all 128 cols.
    const one_plus_ulp: f32 = @bitCast(@as(u32, 0x3f800001)); // 1 + 2^-23
    const neg_one: f32 = -1.0;
    const svh_1p5: u16 = @bitCast(@as(f16, 1.5));

    var parts_all: [wk * n]f32 = @splat(0.0);
    parts_all[0 * n + 0] = one_plus_ulp; // rank 0, wave 0
    parts_all[2 * n + 0] = neg_one; // rank 1, wave 2
    var svh_h: [n]u16 = @splat(svh_1p5);

    var dparts = try t.upload(&parts_all);
    defer dparts.free();
    var dsvh = try t.upload(&svh_h);
    defer dsvh.free();

    const o = t.ops(&t.on);
    // Whole-projection order: sum waves 0..3 -> fwht128 -> * kHadScale * svh -> bf16 0x3288.
    const whole_bf = try o.arena.take(n * 2);
    try launches.partial.finishWaves(o.l, at(dparts), at(dsvh), whole_bf, 2, 1, n, wk, o.stream);

    // Negative control: finish each rank independently to fp32 before cross-rank sum -> bf16 0x3280 != 0x3288.
    const rank0_f32 = try o.arena.of(f32, n);
    const rank1_f32 = try o.arena.of(f32, n);
    try launches.partial.finishWaves(o.l, at(dparts), at(dsvh), rank0_f32, 0, 1, n, 2, o.stream);
    try launches.partial.finishWaves(o.l, at(dparts) + 2 * n * 4, at(dsvh), rank1_f32, 0, 1, n, 2, o.stream);
    try t.stream.synchronize();

    const got_whole = try readU16(t, whole_bf, n);
    defer gpa.free(got_whole);
    const got_r0 = try readF32(t, rank0_f32, n);
    defer gpa.free(got_r0);
    const got_r1 = try readF32(t, rank1_f32, n);
    defer gpa.free(got_r1);

    for (got_whole, got_r0, got_r1) |wb, r0, r1| {
        try std.testing.expectEqual(@as(u16, 0x3288), wb);
        try std.testing.expectEqual(@as(u16, 0x3280), rig.bf16Bits(r0 + r1));
    }

    // Non-associative wave sum order: (((1 + 2^-25) + (-1)) + 0) = 0 -> bf16 0x0000, whereas (w0+w2)+(w1+w3) != 0.
    const eps: f32 = @bitCast(@as(u32, 0x33000000)); // 2^-25
    var assoc_parts: [wk * n]f32 = @splat(0.0);
    assoc_parts[0 * n + 0] = 1.0;
    assoc_parts[1 * n + 0] = eps;
    assoc_parts[2 * n + 0] = -1.0;
    var svh_1: [n]u16 = @splat(@bitCast(@as(f16, 1.0)));
    var dassoc = try t.upload(&assoc_parts);
    defer dassoc.free();
    var dsvh1 = try t.upload(&svh_1);
    defer dsvh1.free();
    t.arena.reset();
    const assoc_out = try o.arena.take(n * 2);
    try launches.partial.finishWaves(o.l, at(dassoc), at(dsvh1), assoc_out, 2, 1, n, wk, o.stream);
    try t.stream.synchronize();
    const got_assoc = try readU16(t, assoc_out, n);
    defer gpa.free(got_assoc);
    for (got_assoc) |b| try std.testing.expectEqual(@as(u16, 0x0000), b);
    try std.testing.expect(rig.bf16Bits(((1.0 + (-1.0)) + (eps + 0.0)) * 0.08838834764831845) != 0x0000);
}

test "exl3.projectTp matches single-rank exl3.project bit-for-bit across world=2/4, WK=4/8, M<=16 and M>16" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE37B51 };
    // Flash Next mixer output width N=2560 (WK=4, world=2 -> LW=2), both decode M=1 and prefill M=19 (linearGrid).
    try verifyShardedCase(t, &rng, 8, 1, 512, 2560, 2, false);
    try verifyShardedCase(t, &rng, 8, 7, 512, 2560, 2, false);
    try verifyShardedCase(t, &rng, 8, 19, 512, 2560, 2, false);
    try verifyShardedCase(t, &rng, 16, 1, 512, 2560, 2, true);
    // world=4 with WK=4 -> LW=1.
    try verifyShardedCase(t, &rng, 8, 5, 512, 256, 4, false);
    // Wide N=8192 with WK=8, world=2 -> LW=4, both M=1 and M=19.
    try verifyShardedCase(t, &rng, 8, 1, 1024, 8192, 2, false);
    try verifyShardedCase(t, &rng, 8, 19, 1024, 8192, 2, true);
}

test "row-sharded EXL3 projection preserves unsharded WK=8 wave plan across N=8192 -> N_part=4096" {
    const t = try Rig.open(64 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x5EED8192 };
    const k: usize = 2048;
    const n_full: usize = 8192;
    const n_part: usize = n_full / 2;
    const halves: u8 = 8;
    const w = fmt.Width{ .halves = halves };
    const full_t = try base.randomTrellis(&rng, w, k, n_full);
    defer gpa.free(full_t);
    const suh = try base.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try base.randomHalves(&rng, n_full);
    defer gpa.free(svh);
    const tw = w.tileWords();
    const kt = k / 16;
    const nt_full = n_full / 16;
    const nt_part = n_part / 16;
    const shard_t = try gpa.alloc(i16, kt * nt_part * tw);
    defer gpa.free(shard_t);
    for (0..kt) |ki| {
        const src = full_t[(ki * nt_full + nt_part) * tw ..][0 .. nt_part * tw];
        @memcpy(shard_t[ki * nt_part * tw ..][0 .. nt_part * tw], src);
    }

    var dft = try t.upload(full_t);
    defer dft.free();
    var dst = try t.upload(shard_t);
    defer dst.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();

    const full_proj: quant.Projection = .{ .n = n_full, .k = k, .exl3 = .{
        .trellis = at(dft),
        .suh = at(dsuh),
        .svh = at(dsvh),
        .halves = halves,
    } };
    const shard_proj: quant.Projection = .{ .n = n_part, .k = k, .exl3 = .{
        .trellis = at(dst),
        .suh = at(dsuh),
        .svh = at(dsvh) + n_part * 2,
        .halves = halves,
        .waves = @intCast(launches.waves(k, n_full)),
    } };

    for ([_]usize{ 1, 19 }) |rows| {
        const x_bf = try gpa.alloc(u16, rows * k);
        defer gpa.free(x_bf);
        for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
        var dx = try t.upload(x_bf);
        defer dx.free();
        const o = t.ops(&t.on);
        try poisonArena(t);
        const full_y = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, full_proj, rows, false);
        try t.stream.synchronize();
        const full_bits = try readU16(t, full_y.ptr, rows * n_full);
        defer gpa.free(full_bits);
        try poisonArena(t);
        const shard_y = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, shard_proj, rows, false);
        try t.stream.synchronize();
        const shard_bits = try readU16(t, shard_y.ptr, rows * n_part);
        defer gpa.free(shard_bits);
        for (0..rows) |r| {
            try std.testing.expectEqualSlices(u16, full_bits[r * n_full + n_part ..][0..n_part], shard_bits[r * n_part ..][0..n_part]);
        }
    }
}
