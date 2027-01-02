//! HIP EXL3 serving ops on the GPU: ops.project (trellis and fp16 plain) and moe.run through moe_exl3.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const base = @import("exl3.zig");
const abi = @import("../abi.zig");
const collective = @import("../collective.zig");
const launches = @import("../launches/exl3.zig");
const ops = @import("../ops/ops.zig");
const moe = @import("../moe.zig");
const moe_exl3 = @import("../moe_exl3.zig");
const reduce = @import("../reduce.zig");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const runtime = @import("../runtime.zig");

const fmt = core.exl3_format;
const quant = core.quant;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

pub const TrellisBuf = struct {
    t: DeviceBuffer,
    suh: DeviceBuffer,
    svh: DeviceBuffer,
    proj: quant.Projection,

    pub fn upload(r: *Rig, rng: *rig.Rng, halves: u8, experts: u32, k: usize, n: usize) !TrellisBuf {
        const w = fmt.Width{ .halves = halves };
        const stack = try base.randomTrellis(rng, w, k * experts, n);
        defer gpa.free(stack);
        const suh = try base.randomHalves(rng, experts * k);
        defer gpa.free(suh);
        const svh = try base.randomHalves(rng, experts * n);
        defer gpa.free(svh);
        var dt = try r.upload(stack);
        errdefer dt.free();
        var dsuh = try r.upload(suh);
        errdefer dsuh.free();
        var dsvh = try r.upload(svh);
        errdefer dsvh.free();
        return .{
            .t = dt,
            .suh = dsuh,
            .svh = dsvh,
            .proj = .{ .n = @intCast(n), .k = @intCast(k), .exl3 = .{
                .trellis = at(dt),
                .suh = at(dsuh),
                .svh = at(dsvh),
                .halves = halves,
                .experts = experts,
            } },
        };
    }

    pub fn free(b: *TrellisBuf) void {
        b.svh.free();
        b.suh.free();
        b.t.free();
    }
};

fn readF32(r: *Rig, ptr: u64, count: usize) ![]f32 {
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 4));
    return out;
}

fn readU16(r: *Rig, ptr: u64, count: usize) ![]u16 {
    const out = try gpa.alloc(u16, count);
    errdefer gpa.free(out);
    try runtime.check(r.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * 2));
    return out;
}

const PairComm = struct {
    o: ops.Ops,
    peer: u64,
    fn allReduce(ptr: *anyopaque, send: u64, recv: u64, n: usize, dtype: collective.Dtype, _: abi.Stream) collective.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        if (dtype != .f32) return error.CollectiveFailed;
        self.o.add(.{ .ptr = self.peer, .kind = .f32 }, .{ .ptr = send, .kind = .f32 }, .{ .ptr = recv, .kind = .f32 }, n) catch return error.CollectiveFailed;
    }
    fn unusedGather(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn unusedBcast(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: usize, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn close(_: *anyopaque) void {}
    fn comm(self: *@This()) collective.Comm {
        return .{ .ptr = self, .vtable = &.{ .all_reduce = allReduce, .all_gather = unusedGather, .broadcast = unusedBcast, .close = close }, .rank = 1, .world = 2 };
    }
};

const GatherComm = struct {
    r: *const runtime.Runtime,
    peers: [2]u64,
    fn unusedReduce(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn allGather(ptr: *anyopaque, send: u64, recv: u64, n: usize, dtype: collective.Dtype, stream: abi.Stream) collective.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        if (dtype != .f32) return error.CollectiveFailed;
        const bytes = n * 4;
        const srcs = [_]u64{ self.peers[0], self.peers[1], send };
        for (srcs, 0..) |src, idx| {
            runtime.check(self.r.api.hipMemcpyDtoDAsync(@ptrFromInt(recv + idx * bytes), @ptrFromInt(src), bytes, stream)) catch return error.CollectiveFailed;
        }
    }
    fn unusedBcast(_: *anyopaque, _: u64, _: u64, _: usize, _: collective.Dtype, _: usize, _: abi.Stream) collective.Error!void {
        return error.CollectiveFailed;
    }
    fn close(_: *anyopaque) void {}
    fn comm(self: *@This()) collective.Comm {
        return .{ .ptr = self, .vtable = &.{ .all_reduce = unusedReduce, .all_gather = allGather, .broadcast = unusedBcast, .close = close }, .rank = 2, .world = 3 };
    }
};

fn sliceRank(proj: quant.Projection, off: usize, cnt: u32) quant.Projection {
    const ex = proj.exl3.?;
    const step = launches.expertWords(ex.halves, proj.k, proj.n) * 4;
    return .{ .n = proj.n, .k = proj.k, .exl3 = .{
        .trellis = ex.trellis + off * step,
        .suh = ex.suh + off * proj.k * 2,
        .svh = ex.svh + off * proj.n * 2,
        .halves = ex.halves,
        .experts = cnt,
    } };
}

fn poisonArena(t: *Rig) !void {
    try t.stream.synchronize();
    try t.arena.buf.?.fill8(0xff);
    t.arena.reset();
}

const MoeFixture = struct {
    rg: TrellisBuf,
    ru: TrellisBuf,
    rd: TrellisBuf,
    sg: TrellisBuf,
    su: TrellisBuf,
    sd: TrellisBuf,
    router: DeviceBuffer,
    remap0: DeviceBuffer,
    remap1: DeviceBuffer,
    rcfg: moe.Routed,
    r0: moe.Routed,
    r1: moe.Routed,

    fn init(t: *Rig, rng: *rig.Rng, experts: u32, top_k: usize, d: usize, w: usize) !MoeFixture {
        var rg = try TrellisBuf.upload(t, rng, 8, experts, d, w);
        errdefer rg.free();
        var ru = try TrellisBuf.upload(t, rng, 8, experts, d, w);
        errdefer ru.free();
        var rd = try TrellisBuf.upload(t, rng, 8, experts, w, d);
        errdefer rd.free();
        var sg = try TrellisBuf.upload(t, rng, 8, 1, d, w);
        errdefer sg.free();
        var su = try TrellisBuf.upload(t, rng, 8, 1, d, w);
        errdefer su.free();
        var sd = try TrellisBuf.upload(t, rng, 8, 1, w, d);
        errdefer sd.free();
        const r_host = try gpa.alloc(f32, (experts + 1) * d);
        defer gpa.free(r_host);
        for (r_host) |*v| v.* = rng.unit() * 0.25;
        var router = try t.upload(r_host);
        errdefer router.free();
        const rm0 = [_]i32{ 0, 1, -1, -1, -1 };
        const rm1 = [_]i32{ -1, -1, 0, 1, -1 };
        var remap0 = try t.upload(&rm0);
        errdefer remap0.free();
        var remap1 = try t.upload(&rm1);
        errdefer remap1.free();
        const stacks: moe_exl3.Stacks = .{
            .routed = .{ .gate = rg.proj, .up = ru.proj, .down = rd.proj },
            .shared = .{ .gate = sg.proj, .up = su.proj, .down = sd.proj },
        };
        const half: u32 = experts / 2;
        const rcfg: moe.Routed = .{
            .rows32 = at(router),
            .top_k = top_k,
            .rows = experts + 1,
            .exact = true,
            .experts = .{ .fused = rg.proj, .down = rd.proj, .count = experts, .width = w, .dims = d, .exl3 = stacks },
        };
        var r0 = rcfg;
        r0.remap = at(remap0);
        r0.experts.count = half;
        r0.experts.exl3 = .{
            .routed = .{ .gate = sliceRank(rg.proj, 0, half), .up = sliceRank(ru.proj, 0, half), .down = sliceRank(rd.proj, 0, half) },
            .shared = stacks.shared,
        };
        var r1 = rcfg;
        r1.remap = at(remap1);
        r1.experts.count = half;
        r1.experts.exl3 = .{
            .routed = .{ .gate = sliceRank(rg.proj, half, half), .up = sliceRank(ru.proj, half, half), .down = sliceRank(rd.proj, half, half) },
            .shared = null,
        };
        return .{ .rg = rg, .ru = ru, .rd = rd, .sg = sg, .su = su, .sd = sd, .router = router, .remap0 = remap0, .remap1 = remap1, .rcfg = rcfg, .r0 = r0, .r1 = r1 };
    }

    fn free(f: *MoeFixture) void {
        f.remap1.free();
        f.remap0.free();
        f.router.free();
        f.sd.free();
        f.su.free();
        f.sg.free();
        f.rd.free();
        f.ru.free();
        f.rg.free();
    }
};

test "ops.project dispatches EXL3 trellis and fp16 plain linears identically to their launches" {
    const t = try Rig.open(8 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A401 };
    const rows = 4;
    const k = 256;
    const n = 256;
    var mat = try TrellisBuf.upload(t, &rng, 8, 1, k, n);
    defer mat.free();
    const x_bf = try gpa.alloc(u16, rows * k);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 1.5);
    var dx = try t.upload(x_bf);
    defer dx.free();

    const o = t.ops(&t.on);
    const y_bf = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, mat.proj, rows, false);
    const y_f32 = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, mat.proj, rows, true);
    try t.stream.synchronize();
    const got_bf = try readU16(t, y_bf.ptr, rows * n);
    defer gpa.free(got_bf);
    const got_f32 = try readF32(t, y_f32.ptr, rows * n);
    defer gpa.free(got_f32);

    var dxh = try t.alloc(rows * k * 2);
    defer dxh.free();
    var ref_bf = try t.alloc(rows * n * 2);
    defer ref_bf.free();
    var ref_f32 = try t.alloc(rows * n * 4);
    defer ref_f32.free();
    const h = mat.proj.exl3.?;
    try launches.rotIn(&t.on, at(dx), 2, h.suh, at(dxh), rows, k, t.stream.handle);
    try launches.linear(&t.on, at(dxh), launches.stored(h.trellis, h.halves, n), h.svh, at(ref_bf), 2, rows, k, n, t.stream.handle);
    try launches.linear(&t.on, at(dxh), launches.stored(h.trellis, h.halves, n), h.svh, at(ref_f32), 0, rows, k, n, t.stream.handle);
    try t.stream.synchronize();
    const want_bf = try rig.download(u16, ref_bf);
    defer gpa.free(want_bf);
    const want_f32 = try rig.download(f32, ref_f32);
    defer gpa.free(want_f32);
    try std.testing.expectEqualSlices(u16, want_bf, got_bf);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_f32), std.mem.sliceAsBytes(got_f32));

    // EXL3 plain fp16 linear via ops.project
    const w_f16 = try base.randomHalves(&rng, 64 * k);
    defer gpa.free(w_f16);
    var dw = try t.upload(w_f16);
    defer dw.free();
    const plain_proj: quant.Projection = .{ .n = 64, .k = k, .handle = .{ .dense = .{ .weight = at(dw), .dtype = .f16 } } };
    const yp = try o.project(.{ .ptr = at(dx), .kind = .bf16 }, plain_proj, rows, true);
    var ref_p = try t.alloc(rows * 64 * 4);
    defer ref_p.free();
    try launches.plain(&t.on, at(dx), 2, at(dw), at(ref_p), 0, rows, 64, k, t.stream.handle);
    try t.stream.synchronize();
    const got_p = try readF32(t, yp.ptr, rows * 64);
    defer gpa.free(got_p);
    const want_p = try rig.download(f32, ref_p);
    defer gpa.free(want_p);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_p), std.mem.sliceAsBytes(got_p));
}

test "moe.run EXL3 independent formula accuracy and TP remap parity" {
    const t = try Rig.open(16 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A402 };
    const rows = 3;
    const d = 256;
    const w = 128;
    const experts: u32 = 4;
    const top_k = 2;

    var fx = try MoeFixture.init(t, &rng, experts, top_k, d, w);
    defer fx.free();
    const x_bf = try gpa.alloc(u16, rows * d);
    defer gpa.free(x_bf);
    for (x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dx = try t.upload(x_bf);
    defer dx.free();

    const o = t.ops(&t.on);
    try std.testing.expectError(error.BadShape, moe.run(o, .bf16, fx.rcfg, .{ .ptr = at(dx), .kind = .bf16 }, 0, false));
    try std.testing.expectError(error.BadShape, moe.parts(o, .bf16, fx.rcfg, .{ .ptr = at(dx), .kind = .bf16 }, rows));

    const out = try moe.run(o, .bf16, fx.rcfg, .{ .ptr = at(dx), .kind = .bf16 }, rows, false);
    try t.stream.synchronize();
    const got = try readU16(t, out.ptr, rows * d);
    defer gpa.free(got);

    // Reference: route via moeRouterRows + moeSelect, run each picked expert and shared expert through ops.project
    t.arena.reset();
    const slots = top_k + 1;
    const logits_ptr = try o.arena.of(f32, rows * (experts + 1));
    const pick_ptr = try o.arena.of(i32, rows * slots);
    const wts_ptr = try o.arena.of(f32, rows * slots);
    try o.moeRouterRows(.{ .ptr = at(dx), .kind = .bf16 }, fx.rcfg.rows32, 0, logits_ptr, rows, d, experts + 1);
    try o.moeSelect(logits_ptr, pick_ptr, wts_ptr, null, 0, rows, experts, top_k);
    try t.stream.synchronize();
    const picks = try gpa.alloc(i32, rows * slots);
    defer gpa.free(picks);
    try runtime.check(t.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(picks).ptr, @ptrFromInt(pick_ptr), picks.len * 4));
    const wts = try readF32(t, wts_ptr, rows * slots);
    defer gpa.free(wts);

    const runOne = struct {
        fn expert(r_rig: *Rig, x_ptr: u64, gp: quant.Projection, up: quant.Projection, dp: quant.Projection, e: usize) ![]f32 {
            r_rig.arena.reset();
            const op = r_rig.ops(&r_rig.on);
            const g_ex = gp.exl3.?;
            const u_ex = up.exl3.?;
            const d_ex = dp.exl3.?;
            const g_step = launches.expertWords(g_ex.halves, gp.k, gp.n) * 4;
            const d_step = launches.expertWords(d_ex.halves, dp.k, dp.n) * 4;
            const g1: quant.Projection = .{ .n = gp.n, .k = gp.k, .exl3 = .{
                .trellis = g_ex.trellis + e * g_step,
                .suh = g_ex.suh + e * gp.k * 2,
                .svh = g_ex.svh + e * gp.n * 2,
                .halves = g_ex.halves,
            } };
            const up1: quant.Projection = .{ .n = up.n, .k = up.k, .exl3 = .{
                .trellis = u_ex.trellis + e * g_step,
                .suh = u_ex.suh + e * up.k * 2,
                .svh = u_ex.svh + e * up.n * 2,
                .halves = u_ex.halves,
            } };
            const d1: quant.Projection = .{ .n = dp.n, .k = dp.k, .exl3 = .{
                .trellis = d_ex.trellis + e * d_step,
                .suh = d_ex.suh + e * dp.k * 2,
                .svh = d_ex.svh + e * dp.n * 2,
                .halves = d_ex.halves,
            } };
            const g_out = try op.project(.{ .ptr = x_ptr, .kind = .bf16 }, g1, 1, true);
            const u_out = try op.project(.{ .ptr = x_ptr, .kind = .bf16 }, up1, 1, true);
            try r_rig.stream.synchronize();
            const gv = try readF32(r_rig, g_out.ptr, gp.n);
            defer gpa.free(gv);
            const uv = try readF32(r_rig, u_out.ptr, up.n);
            defer gpa.free(uv);
            const act = try gpa.alloc(u16, gp.n);
            defer gpa.free(act);
            for (act, gv, uv) |*a, g_val, u_val| {
                const silu: f32 = g_val / (1.0 + @exp(-g_val));
                a.* = @bitCast(@as(f16, @floatCast(silu * u_val)));
            }
            var dact = try r_rig.upload(act);
            defer dact.free();
            const y_out = try op.project(.{ .ptr = at(dact), .kind = .f16 }, d1, 1, true);
            try r_rig.stream.synchronize();
            return readF32(r_rig, y_out.ptr, dp.n);
        }
    }.expert;

    var max_rel: f64 = 0;
    var max_abs: f64 = 0;
    var peak: f64 = 0;
    var bad_ulps: usize = 0;
    for (0..rows) |r_idx| {
        const x_row = at(dx) + r_idx * d * 2;
        const sh = try runOne(t, x_row, fx.sg.proj, fx.su.proj, fx.sd.proj, 0);
        defer gpa.free(sh);
        var acc: [d]f32 = @splat(0);
        for (0..top_k) |s_idx| {
            const p = r_idx * slots + s_idx;
            const e: usize = @intCast(picks[p]);
            const ev = try runOne(t, x_row, fx.rg.proj, fx.ru.proj, fx.rd.proj, e);
            defer gpa.free(ev);
            for (&acc, ev) |*a, v| a.* += wts[p] * v;
        }
        const sg = wts[r_idx * slots + top_k];
        for (&acc, sh, 0..) |a, sv, c| {
            const want_f32: f32 = a + sg * sv;
            const want_bf = rig.bf16Bits(want_f32);
            const have_bf = got[r_idx * d + c];
            const diff_u: i32 = @as(i32, have_bf) - @as(i32, want_bf);
            if (@abs(diff_u) > 1) bad_ulps += 1;
            const want: f64 = @floatCast(want_f32);
            const have = rig.bf16Value(have_bf);
            const err = @abs(have - want);
            max_abs = @max(max_abs, err);
            peak = @max(peak, @abs(want));
            max_rel = @max(max_rel, err / @max(@abs(want), 1.0));
        }
    }
    if (bad_ulps > 0 or max_rel > 1e-2) {
        std.debug.print("moe_exl3: bad_ulps={d} max_abs={e:.3} max_rel={e:.3} peak={e:.3}\n", .{ bad_ulps, max_abs, max_rel, peak });
        return error.TestUnexpectedResult;
    }

    // Two-rank TP remap: route-slot exchange via moe_exl3.runTp must match single-rank moe.run bit-for-bit (0 ULP).
    try std.testing.expectError(error.BadShape, moe.run(o, .bf16, fx.r0, .{ .ptr = at(dx), .kind = .bf16 }, rows, false));
    t.arena.reset();
    const share0 = try moe_exl3.slotShare(o, fx.r0, fx.r0.experts.exl3.?, .{ .ptr = at(dx), .kind = .bf16 }, rows);
    var y0 = try t.alloc(rows * slots * d * 4);
    defer y0.free();
    try y0.copyFromAsync(0, share0.y, y0.len, t.stream);
    try t.stream.synchronize();
    t.arena.reset();
    var pair: PairComm = .{ .o = o, .peer = at(y0) };
    const tp_out = try moe_exl3.runTp(o, pair.comm(), .bf16, fx.r1, fx.r1.experts.exl3.?, .{ .ptr = at(dx), .kind = .bf16 }, rows);
    try std.testing.expectEqual(ops.Kind.bf16, tp_out.kind);
    try t.stream.synchronize();
    const tp_got = try readU16(t, tp_out.ptr, rows * d);
    defer gpa.free(tp_got);
    try std.testing.expectEqualSlices(u16, got, tp_got);
}

test "moe_exl3 TP route-slot combine matches serial non-associative [1, 2^-25, -1] cancellation" {
    const t = try Rig.open(4 << 20);
    defer t.close();
    const d = 128;
    const slots = 3;
    const eps: f32 = @bitCast(@as(u32, 0x33000000)); // 2^-25, exact in both fp32 and bf16
    var y_full: [slots * d]f32 = undefined;
    var sh_full: [d]f32 = undefined;
    var y_r0: [slots * d]f32 = @splat(0.0);
    var y_r1: [slots * d]f32 = @splat(0.0);
    var y_w0: [slots * d]f32 = @splat(0.0);
    var y_w1: [slots * d]f32 = @splat(0.0);
    var y_w2: [slots * d]f32 = @splat(0.0);
    for (0..d) |c| {
        y_full[c] = 1.0;
        y_full[d + c] = eps;
        y_full[2 * d + c] = 0.0;
        sh_full[c] = -1.0;
        y_r0[c] = 1.0;
        y_r0[2 * d + c] = -1.0;
        y_r1[d + c] = eps;
        y_w0[c] = 1.0;
        y_w1[d + c] = eps;
        y_w2[2 * d + c] = -1.0;
    }
    const wts_h = [_]f32{ 1.0, 1.0, 1.0 };
    const picks_r0 = [_]i32{ 0, 1, 1 };
    const picks_r1 = [_]i32{ 1, 0, 1 };
    var dy_full = try t.upload(&y_full);
    defer dy_full.free();
    var dsh_full = try t.upload(&sh_full);
    defer dsh_full.free();
    var dwts = try t.upload(&wts_h);
    defer dwts.free();
    var dpicks0 = try t.upload(&picks_r0);
    defer dpicks0.free();
    var dpicks1 = try t.upload(&picks_r1);
    defer dpicks1.free();
    var dr0 = try t.upload(&y_r0);
    defer dr0.free();
    var dr1 = try t.upload(&y_r1);
    defer dr1.free();
    var dw0 = try t.upload(&y_w0);
    defer dw0.free();
    var dw1 = try t.upload(&y_w1);
    defer dw1.free();
    var dw2 = try t.upload(&y_w2);
    defer dw2.free();

    const o = t.ops(&t.on);
    // Serial route-slot order: ((0 + 1) + 2^-25) + (-1) = 0 -> bf16 0x0000.
    const serial_out = try o.arena.take(d * 2);
    try o.moeCombineGate(at(dy_full), at(dwts), at(dsh_full), .{ .ptr = serial_out, .kind = .bf16 }, 1, slots, d, 0, 0);
    // Negative control: rank-local combine sums rank 0 (1 + -1 = 0) and rank 1 (2^-25) -> bf16 0x3300 != 0x0000.
    const loc0 = try o.arena.of(f32, d);
    const loc1 = try o.arena.of(f32, d);
    try o.moeCombineGate(at(dy_full), at(dwts), at(dsh_full), .{ .ptr = loc0, .kind = .f32 }, 1, slots, d, at(dpicks0), 1);
    try o.moeCombineGate(at(dy_full), at(dwts), 0, .{ .ptr = loc1, .kind = .f32 }, 1, slots, d, at(dpicks1), 1);
    try t.stream.synchronize();
    const serial_bf = try readU16(t, serial_out, d);
    defer gpa.free(serial_bf);
    const loc0_f = try readF32(t, loc0, d);
    defer gpa.free(loc0_f);
    const loc1_f = try readF32(t, loc1, d);
    defer gpa.free(loc1_f);
    for (serial_bf, loc0_f, loc1_f) |sb, a0, a1| {
        try std.testing.expectEqual(@as(u16, 0x0000), sb);
        try std.testing.expectEqual(@as(u16, 0x3300), rig.bf16Bits(a0 + a1));
    }

    // World=2 (both rank orientations) and world=3 (allGather path): reduce.sum + moeCombine gives exact 0x0000.
    for ([_][2]u64{ .{ at(dr0), at(dr1) }, .{ at(dr1), at(dr0) } }) |pair_ptrs| {
        t.arena.reset();
        var pc: PairComm = .{ .o = o, .peer = pair_ptrs[0] };
        const tot = try reduce.sum(o, pc.comm(), pair_ptrs[1], slots * d);
        const out = try o.arena.take(d * 2);
        try o.moeCombine(tot, at(dwts), .{ .ptr = out, .kind = .bf16 }, 1, slots, d);
        try t.stream.synchronize();
        const got_bf = try readU16(t, out, d);
        defer gpa.free(got_bf);
        try std.testing.expectEqualSlices(u16, serial_bf, got_bf);
    }
    t.arena.reset();
    var gc: GatherComm = .{ .r = &t.r, .peers = .{ at(dw0), at(dw1) } };
    const tot3 = try reduce.sum(o, gc.comm(), at(dw2), slots * d);
    const out3 = try o.arena.take(d * 2);
    try o.moeCombine(tot3, at(dwts), .{ .ptr = out3, .kind = .bf16 }, 1, slots, d);
    try t.stream.synchronize();
    const got3 = try readU16(t, out3, d);
    defer gpa.free(got3);
    try std.testing.expectEqualSlices(u16, serial_bf, got3);
}

test "moe_exl3 grouped TP zeroes foreign pairs under NaN-poisoned arena scratch" {
    const t = try Rig.open(32 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A409 };
    const rows = 8;
    const d = 256;
    const w = 128;
    const experts: u32 = 4;
    const top_k = 2;
    const slots = top_k + 1;
    const pairs = rows * slots;
    const half: u32 = experts / 2;
    try std.testing.expect(moe_exl3.useGrouped(rows, top_k, experts));

    var fx = try MoeFixture.init(t, &rng, experts, top_k, d, w);
    defer fx.free();
    var x_bf: [rows * d]u16 = undefined;
    for (&x_bf) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dx = try t.upload(&x_bf);
    defer dx.free();

    const o = t.ops(&t.on);
    const x: ops.Tensor = .{ .ptr = at(dx), .kind = .bf16 };
    try poisonArena(t);
    const single = try moe.run(o, .bf16, fx.rcfg, x, rows, false);
    try t.stream.synchronize();
    const want = try readU16(t, single.ptr, rows * d);
    defer gpa.free(want);
    for (want) |b| try std.testing.expect((b & 0x7fff) <= 0x7f80);

    // Inspect groupedStages directly under NaN-poisoned arena scratch: every skipped/foreign pair must be exact +0.0.
    try poisonArena(t);
    const logits = try o.arena.of(f32, rows * fx.r0.rows);
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    const local = try o.arena.of(i32, pairs);
    const cap = moe_exl3.groupedCapacity(rows, top_k, half);
    const items = try o.arena.of(i32, cap * 3);
    const members = try o.arena.of(i32, pairs);
    try o.moeRouterRows(x, fx.r0.rows32, 0, logits, rows, d, fx.r0.rows);
    try o.moeSelect(logits, pick, wts, null, 0, rows, experts, top_k);
    try o.moeLocalize(pick, fx.r0.remap, local, pairs, half);
    try o.moeRoute(local, pairs, half + 1, 16, half, pairs, members, items, cap);
    const st = try moe_exl3.groupedStages(o, fx.r0.experts.exl3.?.routed, x, items, members, cap, pairs, slots, @min(rows, 16), local, half);
    try t.stream.synchronize();
    const local_ids = try gpa.alloc(i32, pairs);
    defer gpa.free(local_ids);
    try runtime.check(t.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(local_ids).ptr, @ptrFromInt(local), local_ids.len * 4));
    const both_h = try readF32(t, st.gate_up, pairs * 2 * w);
    defer gpa.free(both_h);
    const act_h = try readU16(t, st.activation.ptr, pairs * w);
    defer gpa.free(act_h);
    const down_h = try readF32(t, st.down, pairs * d);
    defer gpa.free(down_h);
    var foreign_seen: usize = 0;
    var owned_seen: usize = 0;
    for (local_ids, 0..) |id, p| {
        if (id == half) {
            foreign_seen += 1;
            for (both_h[p * 2 * w ..][0 .. 2 * w]) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
            for (act_h[p * w ..][0..w]) |v| try std.testing.expectEqual(@as(u16, 0), v);
            for (down_h[p * d ..][0..d]) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
        } else owned_seen += 1;
    }
    try std.testing.expect(foreign_seen > 0 and owned_seen > 0);

    // End-to-end 2-rank grouped TP under NaN-poisoned arena scratch must match single-rank bit-for-bit.
    try poisonArena(t);
    const share0 = try moe_exl3.slotShare(o, fx.r0, fx.r0.experts.exl3.?, x, rows);
    var y0 = try t.alloc(rows * slots * d * 4);
    defer y0.free();
    try y0.copyFromAsync(0, share0.y, y0.len, t.stream);
    try poisonArena(t);
    var pair: PairComm = .{ .o = o, .peer = at(y0) };
    const tp_out = try moe_exl3.runTp(o, pair.comm(), .bf16, fx.r1, fx.r1.experts.exl3.?, x, rows);
    try t.stream.synchronize();
    const tp_got = try readU16(t, tp_out.ptr, rows * d);
    defer gpa.free(tp_got);
    try std.testing.expectEqualSlices(u16, want, tp_got);
}

test {
    _ = @import("exl3_serial.zig");
    _ = @import("exl3_tp_test.zig");
}
