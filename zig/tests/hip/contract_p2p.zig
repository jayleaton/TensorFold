//! Numerical and exact-bit contracts for lossless 2-rank HIP P2P IPC collective kernels (p2p_comm.hip).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;

const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum {
    allgather_small_f32,
    allreduce_small_f32,
    allreduce_small_bf16,
    broadcast_small_f32,
    large_allgather_f32,
    large_allreduce_f32,
};

const Reg = struct { kind: Kind, control: bool = false };

const registrations = [_]Reg{
    .{ .kind = .allgather_small_f32 },
    .{ .kind = .allgather_small_f32, .control = true },
    .{ .kind = .allreduce_small_f32 },
    .{ .kind = .allreduce_small_f32, .control = true },
    .{ .kind = .allreduce_small_bf16 },
    .{ .kind = .broadcast_small_f32 },
    .{ .kind = .large_allgather_f32 },
    .{ .kind = .large_allreduce_f32 },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const small_shapes = [_]c.Shape{ sh(1, 512, 1), sh(4, 257, 1) };
const large_shapes = [_]c.Shape{ sh(4, 1024, 1), sh(8, 512, 1) };
const chunk_i32_shapes = [_]c.Shape{ sh(4, 600, 1), sh(3, 701, 1) };
const chunk_i64_shapes = [_]c.Shape{ sh(4, 300, 1), sh(3, 353, 1) };

const IntKind = enum {
    allreduce_small_i32,
    allreduce_small_i64,
    large_allreduce_i32,
    large_allreduce_i64,
};

const int_kinds = [_]IntKind{
    .allreduce_small_i32,
    .allreduce_small_i64,
    .large_allreduce_i32,
    .large_allreduce_i64,
};

fn depth(_: c.Shape) usize {
    return 2;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .allgather_small_f32 => "control: tf_p2p_allgather_small reads send shifted by 1 element",
        .allreduce_small_f32 => "control: tf_p2p_allreduce_small reads send shifted by 1 element",
        else => "control: p2p_comm",
    };
    return switch (r.kind) {
        .allgather_small_f32 => "hip p2p_comm tf_p2p_allgather_small (f32 loopback)",
        .allreduce_small_f32 => "hip p2p_comm tf_p2p_allreduce_small (f32 loopback)",
        .allreduce_small_bf16 => "hip p2p_comm tf_p2p_allreduce_small (bf16 loopback)",
        .broadcast_small_f32 => "hip p2p_comm tf_p2p_broadcast_small (f32 loopback)",
        .large_allgather_f32 => "hip p2p_comm push/sync/pull large allgather (f32 loopback)",
        .large_allreduce_f32 => "hip p2p_comm push/sync/reduce large allreduce (f32 loopback)",
    };
}

fn specOf(r: Reg) c.Spec {
    const tiles: [3]c.Tile = .{ .{ .size = 1 }, .{ .size = 256, .step = 1, .min = 1 }, .{ .size = 1 } };
    return switch (r.kind) {
        .allgather_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .allreduce_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .allreduce_small_bf16 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .bf16, .tiles = tiles, .served = &small_shapes },
        .broadcast_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .large_allgather_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &large_shapes },
        .large_allreduce_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &large_shapes },
    };
}

const Fns = struct {
    allgather_small: hip.Function,
    allreduce_small: hip.Function,
    broadcast_small: hip.Function,
    push_bytes: hip.Function,
    sync_epoch: hip.Function,
    pull_bytes: hip.Function,
    reduce_large: hip.Function,

    fn push(self: Fns, s: hip.Stream, src: u64, dst: u64, local_dst: u64, epoch: u64, slot: usize, bytes: usize) !void {
        const blocks: u32 = @intCast(@max(@as(usize, 1), @min((bytes + 4095) / 4096, 64)));
        var a: hip.launch.Args = .{};
        try a.add(src);
        try a.add(dst);
        try a.add(local_dst);
        try a.add(epoch);
        try a.add(slot);
        try a.add(bytes);
        try hip.launch.launch(self.push_bytes, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
    }

    fn sync(self: Fns, s: hip.Stream, flag: u64, epoch: u64) !void {
        var a: hip.launch.Args = .{};
        try a.add(flag);
        try a.add(flag);
        try a.add(epoch);
        try hip.launch.launch(self.sync_epoch, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, s, &a);
    }

    fn reduceLarge(self: Fns, s: hip.Stream, local: u64, recv: u64, out: u64, epoch: u64, rank: u32, dtype: c_int, slot: usize, n: usize, bytes: usize) !void {
        const blocks: u32 = @intCast(@max(@as(usize, 1), @min((bytes + 4095) / 4096, 64)));
        var a: hip.launch.Args = .{};
        try a.add(local);
        try a.add(recv);
        try a.add(out);
        try a.add(epoch);
        try a.add(rank);
        try a.add(dtype);
        try a.add(slot);
        try a.add(n);
        try hip.launch.launch(self.reduce_large, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
    }

    fn allReduceSmall(self: Fns, s: hip.Stream, send: u64, out: u64, peer_recv: u64, local_recv: u64, flag: u64, epoch: u64, rank: u32, dtype: c_int, slot: usize, n: usize, bytes: usize) !void {
        var a: hip.launch.Args = .{};
        try a.add(send);
        try a.add(out);
        try a.add(peer_recv);
        try a.add(local_recv);
        try a.add(flag);
        try a.add(flag);
        try a.add(epoch);
        try a.add(rank);
        try a.add(dtype);
        try a.add(slot);
        try a.add(n);
        try a.add(bytes);
        try hip.launch.launch(self.allreduce_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }
};

const Case = struct {
    rig: rig_.Rig,
    fns: Fns,
    reg: Reg,
    shape: c.Shape = undefined,
    in_f32: []f32 = &.{},
    in_u16: []u16 = &.{},
    d_send: u64 = 0,
    d_recv_slot: u64 = 0,
    d_flag: u64 = 0,
    out: u64 = 0,
    slot_bytes: usize = 0,

    fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, fns: Fns, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .fns = fns, .reg = reg };
    }

    fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        self.rig.a.free(self.in_f32);
        self.rig.a.free(self.in_u16);
        self.in_f32 = &.{};
        self.in_u16 = &.{};
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = specOf(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn nElems(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn count(self: *Case) usize {
        return switch (self.reg.kind) {
            .allgather_small_f32, .large_allgather_f32 => 2 * self.nElems(),
            else => self.nElems(),
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const n = self.nElems();
        const extra: usize = @intFromBool(self.reg.control);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const eb: usize = if (self.reg.kind == .allreduce_small_bf16) 2 else 4;
        if (eb == 2) {
            self.in_u16 = try self.rig.a.alloc(u16, n + extra);
            for (self.in_u16) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 4.0);
            if (fill == .nonfinite and n > 2) {
                self.in_u16[0] = 0x7fc0;
                self.in_u16[1] = 0x7f80;
                self.in_u16[2] = 0xff80;
            }
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.in_u16));
        } else {
            self.in_f32 = try self.rig.a.alloc(f32, n + extra);
            for (self.in_f32) |*v| v.* = (rng.float(f32) * 2 - 1) * 4.0;
            if (fill == .nonfinite and n > 2) {
                self.in_f32[0] = std.math.nan(f32);
                self.in_f32[1] = std.math.inf(f32);
                self.in_f32[2] = -std.math.inf(f32);
            }
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.in_f32));
        }
        const bytes = n * eb;
        self.slot_bytes = std.mem.alignForward(usize, @max(bytes, 4096), 4096);
        self.d_recv_slot = try self.rig.scratch(2 * self.slot_bytes);
        self.d_flag = try self.rig.scratch(128);
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        self.out = try self.rig.output(self.count() * eb);
        return true;
    }

    pub fn run(self: *Case) !void {
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        const n = self.nElems();
        const eb: usize = if (self.reg.kind == .allreduce_small_bf16) 2 else 4;
        const bytes = n * eb;
        const send = self.d_send + @as(u64, @intFromBool(self.reg.control)) * eb;
        const epoch = self.d_flag + 64;
        const rank: u32 = 0;
        switch (self.reg.kind) {
            .allgather_small_f32 => {
                var a: hip.launch.Args = .{};
                try a.add(send);
                try a.add(self.out);
                try a.add(self.d_recv_slot);
                try a.add(self.d_recv_slot);
                try a.add(self.d_flag);
                try a.add(self.d_flag);
                try a.add(epoch);
                try a.add(rank);
                try a.add(self.slot_bytes);
                try a.add(bytes);
                try hip.launch.launch(self.fns.allgather_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .allreduce_small_f32, .allreduce_small_bf16 => {
                const dtype: c_int = if (self.reg.kind == .allreduce_small_bf16) 9 else 7;
                try self.fns.allReduceSmall(self.rig.s, send, self.out, self.d_recv_slot, self.d_recv_slot, self.d_flag, epoch, rank, dtype, self.slot_bytes, n, bytes);
            },
            .broadcast_small_f32 => {
                var a: hip.launch.Args = .{};
                try a.add(send);
                try a.add(self.out);
                try a.add(self.d_recv_slot);
                try a.add(self.d_recv_slot);
                try a.add(self.d_flag);
                try a.add(self.d_flag);
                try a.add(epoch);
                try a.add(rank);
                try a.add(@as(u32, 0));
                try a.add(self.slot_bytes);
                try a.add(bytes);
                try hip.launch.launch(self.fns.broadcast_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .large_allgather_f32 => {
                const blocks: u32 = @intCast(@max(@as(usize, 1), @min((bytes + 4095) / 4096, 64)));
                try self.fns.push(self.rig.s, send, self.d_recv_slot, self.out, epoch, self.slot_bytes, bytes);
                try self.fns.sync(self.rig.s, self.d_flag, epoch);
                var a3: hip.launch.Args = .{};
                try a3.add(self.d_recv_slot);
                try a3.add(self.out + bytes);
                try a3.add(epoch);
                try a3.add(self.slot_bytes);
                try a3.add(bytes);
                try hip.launch.launch(self.fns.pull_bytes, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, self.rig.s, &a3);
            },
            .large_allreduce_f32 => {
                try self.fns.push(self.rig.s, send, self.d_recv_slot, 0, epoch, self.slot_bytes, bytes);
                try self.fns.sync(self.rig.s, self.d_flag, epoch);
                try self.fns.reduceLarge(self.rig.s, send, self.d_recv_slot, self.out, epoch, rank, 7, self.slot_bytes, n, bytes);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const n = self.nElems();
        switch (self.reg.kind) {
            .allgather_small_f32, .large_allgather_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v;
                    want[n + i] = v;
                    mag[i] = @abs(v);
                    mag[n + i] = @abs(v);
                }
            },
            .broadcast_small_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v;
                    mag[i] = @abs(v);
                }
            },
            .allreduce_small_f32, .large_allreduce_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v + v;
                    mag[i] = 2.0 * @abs(v);
                }
            },
            .allreduce_small_bf16 => {
                for (0..n) |i| {
                    const v = c.fromBf16(self.in_u16[i]);
                    want[i] = v + v;
                    mag[i] = 2.0 * @abs(v);
                }
            },
        }
    }
};

const IntCase = struct {
    rig: rig_.Rig,
    fns: Fns,
    kind: IntKind,
    shape: c.Shape = undefined,
    send_i32: []i32 = &.{},
    peer_i32: []i32 = &.{},
    send_i64: []i64 = &.{},
    peer_i64: []i64 = &.{},
    d_send: u64 = 0,
    d_peer: u64 = 0,
    d_peer_sink: u64 = 0,
    d_local_recv: u64 = 0,
    d_flag: u64 = 0,
    out: u64 = 0,
    slot_bytes: usize = 0,

    fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, fns: Fns, kind: IntKind) IntCase {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .fns = fns, .kind = kind };
    }

    fn deinit(self: *IntCase) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *IntCase) void {
        self.rig.a.free(self.send_i32);
        self.rig.a.free(self.peer_i32);
        self.rig.a.free(self.send_i64);
        self.rig.a.free(self.peer_i64);
        self.send_i32 = &.{};
        self.peer_i32 = &.{};
        self.send_i64 = &.{};
        self.peer_i64 = &.{};
    }

    fn isI64(self: *const IntCase) bool {
        return self.kind == .allreduce_small_i64 or self.kind == .large_allreduce_i64;
    }

    fn isLarge(self: *const IntCase) bool {
        return self.kind == .large_allreduce_i32 or self.kind == .large_allreduce_i64;
    }

    fn kernel(self: *IntCase) g.Kernel {
        const tiles: [3]c.Tile = .{ .{ .size = 1 }, .{ .size = 256, .step = 1, .min = 1 }, .{ .size = 1 } };
        const label = switch (self.kind) {
            .allreduce_small_i32 => "hip p2p_comm tf_p2p_allreduce_small (i32 wrapping)",
            .allreduce_small_i64 => "hip p2p_comm tf_p2p_allreduce_small (i64 wrapping)",
            .large_allreduce_i32 => "hip p2p_comm chunked reduce_large (i32 wrapping)",
            .large_allreduce_i64 => "hip p2p_comm chunked reduce_large (i64 wrapping)",
        };
        const served: []const c.Shape = switch (self.kind) {
            .allreduce_small_i32, .allreduce_small_i64 => &small_shapes,
            .large_allreduce_i32 => &chunk_i32_shapes,
            .large_allreduce_i64 => &chunk_i64_shapes,
        };
        return .{
            .spec = .{
                .name = label,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .tiles = tiles,
                .served = served,
                .nan = .{ .stated = "two's-complement wrapping addition across signed integer boundaries" },
            },
            .ctx = self,
            .vt = &vt,
        };
    }

    const vt = g.hooks(IntCase);

    fn nElems(self: *const IntCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn count(self: *IntCase) usize {
        return self.nElems() * @as(usize, if (self.isI64()) 8 else 4);
    }

    fn seedBoundaries(comptime T: type, send: []T, peer: []T, chunk_elems: usize) void {
        const max_v = std.math.maxInt(T);
        const min_v = std.math.minInt(T);
        const pairs = [_][2]T{
            .{ max_v, 1 },
            .{ max_v, max_v },
            .{ min_v, -1 },
            .{ min_v, min_v },
            .{ max_v, min_v },
            .{ -1, 1 },
            .{ 0, 0 },
            .{ max_v - 5, 10 },
            .{ min_v + 5, -10 },
        };
        for (pairs, 0..) |p, i| {
            if (i < send.len) {
                send[i] = p[0];
                peer[i] = p[1];
            }
        }
        if (chunk_elems > 0 and send.len > chunk_elems) {
            var base = chunk_elems -| 2;
            while (base < send.len) : (base += chunk_elems) {
                for (pairs, 0..) |p, i| {
                    if (base + i < send.len) {
                        send[base + i] = p[0];
                        peer[base + i] = p[1];
                    }
                }
            }
        }
    }

    pub fn prepare(self: *IntCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const n = self.nElems();
        const eb: usize = if (self.isI64()) 8 else 4;
        const bytes = n * eb;
        self.slot_bytes = if (self.isLarge()) 4096 else std.mem.alignForward(usize, @max(bytes, 4096), 4096);
        const chunk_elems = if (self.isLarge()) self.slot_bytes / eb else 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (self.isI64()) {
            self.send_i64 = try self.rig.a.alloc(i64, n);
            self.peer_i64 = try self.rig.a.alloc(i64, n);
            for (self.send_i64, self.peer_i64) |*s, *p| {
                s.* = rng.int(i64);
                p.* = rng.int(i64);
            }
            seedBoundaries(i64, self.send_i64, self.peer_i64, chunk_elems);
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.send_i64));
            self.d_peer = try self.rig.input(std.mem.sliceAsBytes(self.peer_i64));
        } else {
            self.send_i32 = try self.rig.a.alloc(i32, n);
            self.peer_i32 = try self.rig.a.alloc(i32, n);
            for (self.send_i32, self.peer_i32) |*s, *p| {
                s.* = rng.int(i32);
                p.* = rng.int(i32);
            }
            seedBoundaries(i32, self.send_i32, self.peer_i32, chunk_elems);
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.send_i32));
            self.d_peer = try self.rig.input(std.mem.sliceAsBytes(self.peer_i32));
        }
        self.d_peer_sink = try self.rig.scratch(2 * self.slot_bytes);
        self.d_local_recv = try self.rig.scratch(2 * self.slot_bytes);
        self.d_flag = try self.rig.scratch(128);
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        self.out = try self.rig.output(bytes);
        return true;
    }

    pub fn run(self: *IntCase) !void {
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        const n = self.nElems();
        const eb: usize = if (self.isI64()) 8 else 4;
        const dtype: c_int = if (self.isI64()) 4 else 2;
        const epoch = self.d_flag + 64;
        const rank: u32 = 0;
        if (!self.isLarge()) {
            const bytes = n * eb;
            try self.fns.push(self.rig.s, self.d_peer, self.d_local_recv, 0, epoch, self.slot_bytes, bytes);
            try self.fns.allReduceSmall(self.rig.s, self.d_send, self.out, self.d_peer_sink, self.d_local_recv, self.d_flag, epoch, rank, dtype, self.slot_bytes, n, bytes);
        } else {
            const chunk_elems = self.slot_bytes / eb;
            var off: usize = 0;
            while (off < n) {
                const cnt = @min(n - off, chunk_elems);
                const bytes = cnt * eb;
                const boff: u64 = @intCast(off * eb);
                try self.fns.push(self.rig.s, self.d_send + boff, self.d_peer_sink, 0, epoch, self.slot_bytes, bytes);
                try self.fns.push(self.rig.s, self.d_peer + boff, self.d_local_recv, 0, epoch, self.slot_bytes, bytes);
                try self.fns.sync(self.rig.s, self.d_flag, epoch);
                try self.fns.reduceLarge(self.rig.s, self.d_send + boff, self.d_local_recv, self.out + boff, epoch, rank, dtype, self.slot_bytes, cnt, bytes);
                off += cnt;
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn check(self: *IntCase, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        if (self.isI64()) {
            for (self.send_i64, self.peer_i64, 0..) |s, p, i| {
                const want: u64 = @as(u64, @bitCast(s)) +% @as(u64, @bitCast(p));
                const got = std.mem.readInt(u64, out[8 * i ..][0..8], .little);
                if (got != want) return "i64 wrapping reduction mismatch";
            }
        } else {
            for (self.send_i32, self.peer_i32, 0..) |s, p, i| {
                const want: u32 = @as(u32, @bitCast(s)) +% @as(u32, @bitCast(p));
                const got = std.mem.readInt(u32, out[4 * i ..][0..4], .little);
                if (got != want) return "i32 wrapping reduction mismatch";
            }
        }
        return null;
    }

    pub fn reference(_: *IntCase, _: []f64, _: []f64) !void {
        return error.RawDecisionHasOwnCheck;
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.p2p_comm)]);
    defer mod.unload();
    const fns: Fns = .{
        .allgather_small = try mod.function("tf_p2p_allgather_small"),
        .allreduce_small = try mod.function("tf_p2p_allreduce_small"),
        .broadcast_small = try mod.function("tf_p2p_broadcast_small"),
        .push_bytes = try mod.function("tf_p2p_push_bytes"),
        .sync_epoch = try mod.function("tf_p2p_sync_epoch"),
        .pull_bytes = try mod.function("tf_p2p_pull_bytes"),
        .reduce_large = try mod.function("tf_p2p_reduce_large"),
    };
    var cases: [registrations.len]Case = undefined;
    for (&cases, registrations) |*m, reg| m.* = .init(a, &r, s, fns, reg);
    defer for (&cases) |*m| m.deinit();
    var int_cases: [int_kinds.len]IntCase = undefined;
    for (&int_cases, int_kinds) |*m, kind| m.* = .init(a, &r, s, fns, kind);
    defer for (&int_cases) |*m| m.deinit();
    var kernels: [registrations.len + int_kinds.len]g.Kernel = undefined;
    for (&cases, kernels[0..registrations.len]) |*m, *k| k.* = m.kernel();
    for (&int_cases, kernels[registrations.len..]) |*m, *k| k.* = m.kernel();
    var tally: g.Tally = .{};
    try g.runAll(a, &kernels, 0x7032, &tally);
    return tally;
}
