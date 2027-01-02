//! Host loopback tests for P2P IPC export lifetime across asymmetric attach failures and both shutdown orders.

const std = @import("std");
const abi = @import("../abi.zig");
const link = @import("link.zig");
const loopback = @import("loopback.zig");
const p2p = @import("p2p.zig");
const agree = @import("../agree.zig");
const rccl = @import("rccl.zig");
const Policy = @import("../policy.zig").Policy;
const auth = @import("sys").rank_auth;

const Shared = struct {
    seq: std.atomic.Value(usize) = .init(0),
    exports_live: [2]std.atomic.Value(bool) = .{ .init(false), .init(false) },
    import_closed_at: [2]std.atomic.Value(usize) = .{ .init(0), .init(0) },
    export_freed_at: [2]std.atomic.Value(usize) = .{ .init(0), .init(0) },
    peer_dead_during_attach: std.atomic.Value(bool) = .init(false),
    peer_dead_during_close: std.atomic.Value(bool) = .init(false),

    fn tick(s: *Shared) usize {
        return s.seq.fetchAdd(1, .acq_rel) + 1;
    }
};

const MockHandle = struct {
    rank: usize,
    shared: *Shared,
    close_delay_ms: u64,
};

const MockOps = struct {
    rank: usize,
    shared: *Shared,
    attach_ok: bool,
    attach_delay_ms: u64 = 0,
    close_delay_ms: u64 = 0,
    pub const Handle = MockHandle;

    pub fn prepareLocal(self: @This(), offer: *p2p.Offer) ?usize {
        offer.ok = 1;
        offer.device = @intCast(self.rank);
        offer.boot_id = @splat('b');
        offer.pci_bus_id = @splat(if (self.rank == 0) '0' else '1');
        self.shared.exports_live[self.rank].store(true, .release);
        return self.rank;
    }

    pub fn attachPeer(self: @This(), _: *usize, _: i32, _: p2p.Offer) ?MockHandle {
        if (self.attach_delay_ms > 0) std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(self.attach_delay_ms)), .awake) catch {};
        if (!self.shared.exports_live[1 - self.rank].load(.acquire)) {
            self.shared.peer_dead_during_attach.store(true, .release);
        }
        if (!self.attach_ok) return null;
        return .{ .rank = self.rank, .shared = self.shared, .close_delay_ms = self.close_delay_ms };
    }

    pub fn freeExport(self: @This(), _: *usize) void {
        self.shared.exports_live[self.rank].store(false, .release);
        self.shared.export_freed_at[self.rank].store(self.shared.tick(), .release);
    }

    pub fn closeHandle(_: @This(), l: ?*const link.Link, h: *MockHandle) void {
        closeMock(l, h.*);
    }
};

fn closeMock(l: ?*const link.Link, h: MockHandle) void {
    const CloseOps = struct {
        handle: MockHandle,
        pub fn closeImports(self: @This()) void {
            if (self.handle.close_delay_ms > 0) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(self.handle.close_delay_ms)), .awake) catch {};
            }
            if (!self.handle.shared.exports_live[1 - self.handle.rank].load(.acquire)) {
                self.handle.shared.peer_dead_during_close.store(true, .release);
            }
            self.handle.shared.import_closed_at[self.handle.rank].store(self.handle.shared.tick(), .release);
        }
        pub fn freeLocal(self: @This()) void {
            self.handle.shared.exports_live[self.handle.rank].store(false, .release);
            self.handle.shared.export_freed_at[self.handle.rank].store(self.handle.shared.tick(), .release);
        }
    };
    p2p.closeWith(l, CloseOps{ .handle = h });
}

const Worker = struct {
    port: u16,
    rank: u32,
    shared: *Shared,
    attach_ok: bool,
    attach_delay_ms: u64 = 0,
    close_delay_ms: u64 = 0,
    shutdown_delay_ms: u64 = 0,
    opened: bool = false,
    err: ?link.Error = null,

    fn run(w: *Worker) void {
        var fault: agree.Fault = .{};
        var secret: auth.Secret = .none;
        const out = link.Link.open(
            std.testing.io,
            "127.0.0.1",
            w.port,
            .{ .internal = @splat(5) },
            loopback.hello(w.rank, 2),
            @splat(100),
            &fault,
            &secret,
        ) catch |err| {
            w.err = err;
            return;
        };
        var l = out[0];
        defer l.close();
        const maybe = p2p.openWith(&l, MockOps{
            .rank = w.rank,
            .shared = w.shared,
            .attach_ok = w.attach_ok,
            .attach_delay_ms = w.attach_delay_ms,
            .close_delay_ms = w.close_delay_ms,
        });
        if (maybe) |h| {
            w.opened = true;
            if (w.shutdown_delay_ms > 0) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(w.shutdown_delay_ms)), .awake) catch {};
            }
            closeMock(&l, h);
        }
    }
};

fn runPair(w0: *Worker, w1: *Worker) !void {
    loopback.ignorePipe();
    const port = try loopback.freePort();
    w0.port = port;
    w1.port = port;
    const t0 = try std.Thread.spawn(.{}, Worker.run, .{w0});
    w1.run();
    t0.join();
    try std.testing.expectEqual(@as(?link.Error, null), w0.err);
    try std.testing.expectEqual(@as(?link.Error, null), w1.err);
}

test "p2p asymmetric attach failure keeps failing rank export alive until peer closes import" {
    for ([_]usize{ 0, 1 }) |failing_rank| {
        var shared: Shared = .{};
        var w0: Worker = .{
            .port = 0,
            .rank = 0,
            .shared = &shared,
            .attach_ok = failing_rank != 0,
            .attach_delay_ms = if (failing_rank != 0) 15 else 0,
            .close_delay_ms = if (failing_rank != 0) 15 else 0,
        };
        var w1: Worker = .{
            .port = 0,
            .rank = 1,
            .shared = &shared,
            .attach_ok = failing_rank != 1,
            .attach_delay_ms = if (failing_rank != 1) 15 else 0,
            .close_delay_ms = if (failing_rank != 1) 15 else 0,
        };
        try runPair(&w0, &w1);
        try std.testing.expect(!w0.opened and !w1.opened);
        try std.testing.expect(!shared.peer_dead_during_attach.load(.acquire));
        try std.testing.expect(!shared.peer_dead_during_close.load(.acquire));
        const ok_rank = 1 - failing_rank;
        const closed = shared.import_closed_at[ok_rank].load(.acquire);
        const freed = shared.export_freed_at[failing_rank].load(.acquire);
        try std.testing.expect(closed > 0 and freed > closed);
        try std.testing.expect(!shared.exports_live[0].load(.acquire) and !shared.exports_live[1].load(.acquire));
    }
}

test "p2p teardown synchronizes import close before export free in both shutdown orders" {
    for ([_]usize{ 0, 1 }) |delayed_rank| {
        var shared: Shared = .{};
        var w0: Worker = .{
            .port = 0,
            .rank = 0,
            .shared = &shared,
            .attach_ok = true,
            .shutdown_delay_ms = if (delayed_rank == 0) 20 else 0,
        };
        var w1: Worker = .{
            .port = 0,
            .rank = 1,
            .shared = &shared,
            .attach_ok = true,
            .shutdown_delay_ms = if (delayed_rank == 1) 20 else 0,
        };
        try runPair(&w0, &w1);
        try std.testing.expect(w0.opened and w1.opened);
        try std.testing.expect(!shared.peer_dead_during_attach.load(.acquire));
        try std.testing.expect(!shared.peer_dead_during_close.load(.acquire));
        const c0 = shared.import_closed_at[0].load(.acquire);
        const c1 = shared.import_closed_at[1].load(.acquire);
        const f0 = shared.export_freed_at[0].load(.acquire);
        const f1 = shared.export_freed_at[1].load(.acquire);
        try std.testing.expect(c0 > 0 and c1 > 0);
        try std.testing.expect(f0 > c1 and f1 > c0);
        try std.testing.expect(!shared.exports_live[0].load(.acquire) and !shared.exports_live[1].load(.acquire));
    }
}

test "p2p ipc handle layout and dtype sizes match HIP ABI" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(p2p.IpcMemHandle));
    try std.testing.expectEqual(@as(usize, 1), p2p.elemBytes(.u8));
    try std.testing.expectEqual(@as(usize, 2), p2p.elemBytes(.bf16));
    try std.testing.expectEqual(@as(usize, 2), p2p.elemBytes(.f16));
    try std.testing.expectEqual(@as(usize, 4), p2p.elemBytes(.i32));
    try std.testing.expectEqual(@as(usize, 4), p2p.elemBytes(.f32));
    try std.testing.expectEqual(@as(usize, 8), p2p.elemBytes(.i64));
    try std.testing.expectEqual(@as(u32, 1), p2p.Comm.largeBlocks(1));
    try std.testing.expectEqual(@as(u32, 64), p2p.Comm.largeBlocks(p2p.slot_bytes));
}

test "p2p prepareLocal syncs after memset before IPC export and deinit drains before freeing" {
    const Mock = struct {
        var events: [16]u8 = @splat(0);
        var count: usize = 0;
        var sync_rc: abi.Result = 0;
        fn push(tag: u8) void {
            if (count < events.len) {
                events[count] = tag;
                count += 1;
            }
        }
        fn memset(_: abi.DevicePtr, _: c_int, _: usize) callconv(.c) abi.Result {
            push('m');
            return 0;
        }
        fn sync() callconv(.c) abi.Result {
            push('s');
            return sync_rc;
        }
        fn getHandle(_: *p2p.IpcMemHandle, _: abi.DevicePtr) callconv(.c) abi.Result {
            push('h');
            return 0;
        }
        fn closeHandle(_: abi.DevicePtr) callconv(.c) abi.Result {
            push('c');
            return 0;
        }
        fn unload(_: abi.Module) callconv(.c) abi.Result {
            push('u');
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            push('f');
            return 0;
        }
    };
    var api: p2p.Api = undefined;
    api.hipMemset = Mock.memset;
    api.hipDeviceSynchronize = Mock.sync;
    api.hipIpcGetMemHandle = Mock.getHandle;
    api.hipIpcCloseMemHandle = Mock.closeHandle;
    api.hipModuleUnload = Mock.unload;
    api.hipFree = Mock.free;

    Mock.count = 0;
    Mock.sync_rc = 0;
    var offer: p2p.Offer = .{};
    try std.testing.expect(p2p.zeroAndExport(api, @ptrFromInt(0x1000), @ptrFromInt(0x2000), &offer));
    try std.testing.expectEqualStrings("mmshh", Mock.events[0..Mock.count]);

    Mock.count = 0;
    Mock.sync_rc = 1;
    try std.testing.expect(!p2p.zeroAndExport(api, @ptrFromInt(0x1000), @ptrFromInt(0x2000), &offer));
    try std.testing.expectEqualStrings("mms", Mock.events[0..Mock.count]);

    Mock.count = 0;
    Mock.sync_rc = 0;
    var comm: p2p.Comm = .{
        .lib = undefined,
        .api = api,
        .mod = @ptrFromInt(0x3000),
        .fns = undefined,
        .local_recv = @ptrFromInt(0x1000),
        .peer_recv = @ptrFromInt(0x4000),
        .local_flag = @ptrFromInt(0x2000),
        .peer_flag = @ptrFromInt(0x5000),
        .rank = 0,
        .world = 2,
    };
    comm.releaseDevice(null);
    try std.testing.expectEqualStrings("sccuff", Mock.events[0..Mock.count]);
}
