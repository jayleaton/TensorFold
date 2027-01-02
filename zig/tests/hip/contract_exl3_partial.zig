//! Contract gates 1-4 for K-sharded EXL3 wave-partial linear and cross-rank wave finishing on HIP.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const dense = @import("contract_exl3.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;

/// What a registration launches; a control plants one fault and must go red at gate 3.
pub const Reg = struct {
    halves: u32 = 8,
    world: u32 = 2,
    bf16_out: bool = false,
    control: bool = false,
};

/// All 6 widths across world=2 (w2/w4) and world=4 (w1/w2), plus bf16 output and a planted control.
pub const registrations = blk: {
    var list: [exl3.widths.len * 2 + 2]Reg = undefined;
    var n: usize = 0;
    for (exl3.widths) |h| {
        list[n] = .{ .halves = h, .world = 2 };
        n += 1;
        list[n] = .{ .halves = h, .world = 4 };
        n += 1;
    }
    list[n] = .{ .halves = 8, .world = 2, .bf16_out = true };
    n += 1;
    list[n] = .{ .halves = 8, .world = 2, .control = true };
    n += 1;
    std.debug.assert(n == list.len);
    break :blk list;
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// Covers M=1, 16, 19 (gridDim.y > 1), N=2560 (Flash Next), WK=4 (LW=2/1) and WK=8 (LW=4/2).
const partial_shapes = [_]c.Shape{
    sh(1, 512, 512), sh(16, 512, 512), sh(19, 512, 512), sh(1, 2560, 1024), sh(4, 8192, 1024), sh(19, 8192, 1024),
};

fn replaces(r: Reg) []const u8 {
    inline for (exl3.widths) |h| {
        if (h == r.halves) return std.fmt.comptimePrint("tf_exl3_linear_k{d}_w4/_w8", .{h});
    }
    unreachable;
}

fn name(r: Reg) []const u8 {
    if (r.control) return "control: tf_exl3_linear_partial reads its input rows one row late";
    inline for (exl3.widths) |h| if (h == r.halves) {
        inline for ([_]usize{ 2, 4 }) |w| if (w == r.world) {
            if (r.bf16_out) return std.fmt.comptimePrint("hip exl3 partial+finish k{d} world={d} ({d}-bit, bf16 out)", .{ h, w, h / 2 });
            return std.fmt.comptimePrint("hip exl3 partial+finish k{d} world={d} ({d}-bit, fp32 out)", .{ h, w, h / 2 });
        };
    };
    unreachable;
}

pub fn spec(r: Reg) c.Spec {
    var s = dense.spec(.{ .rot = false, .halves = r.halves, .bf16_out = r.bf16_out });
    s.name = name(r);
    s.replaces = replaces(r);
    s.served = &partial_shapes;
    return s;
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    x_shards: []u16 = &.{},
    scale: []u16 = &.{},
    trellis: []i16 = &.{},
    dx: u64 = 0,
    dx_shards: u64 = 0,
    dscale: u64 = 0,
    dt: u64 = 0,
    dparts: u64 = 0,
    baseline: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        const a = self.rig.a;
        a.free(self.x);
        a.free(self.x_shards);
        a.free(self.scale);
        a.free(self.trellis);
        self.x = &.{};
        self.x_shards = &.{};
        self.scale = &.{};
        self.trellis = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn random16(rng: std.Random, out: []u16) void {
        for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    }

    fn elemBytes(self: *const Case) usize {
        return if (self.reg.bf16_out) 2 else 4;
    }

    fn outBytes(self: *const Case) usize {
        return self.shape.rows * self.shape.n * self.elemBytes();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const world: usize = self.reg.world;
        if (!exl3.fits(shape.rows, shape.k, shape.n)) return false;
        if (shape.k % world != 0 or (shape.k / world) % 128 != 0) return false;
        const wk = exl3.waves(shape.k, shape.n);
        if (wk % self.reg.world != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const k = shape.k;
        const part_k = k / world;
        const extra: usize = @intFromBool(self.reg.control);
        const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
        self.x = try a.alloc(u16, rows * k);
        self.trellis = try a.alloc(i16, (k / 16) * (shape.n / 16) * w.tileWords());
        self.scale = try a.alloc(u16, shape.n);
        random16(rng, self.x);
        random16(rng, self.scale);
        rng.bytes(std.mem.sliceAsBytes(self.trellis));
        if (fill == .stress) {
            @memset(self.trellis, @bitCast(@as(u16, 0xffff)));
            @memset(self.scale, 0x3c00);
            @memset(self.x, @bitCast(@as(f16, 4096)));
        }
        if (fill == .nonfinite and rows > 2) {
            self.x[1 * k + 3] = 0x7e00;
            self.x[2 * k + 5] = 0x7c00;
            self.x[2 * k + 9] = 0xfc00;
        }
        self.x_shards = try a.alloc(u16, world * (rows + extra) * part_k);
        @memset(self.x_shards, 0);
        for (0..world) |rk| {
            for (0..rows) |r| {
                const src = self.x[r * k + rk * part_k ..][0..part_k];
                const dst = self.x_shards[(rk * (rows + extra) + r) * part_k ..][0..part_k];
                @memcpy(dst, src);
            }
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dx_shards = try self.rig.input(std.mem.sliceAsBytes(self.x_shards));
        self.dscale = try self.rig.input(std.mem.sliceAsBytes(self.scale));
        self.dt = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
        self.dparts = try self.rig.scratch(wk * rows * shape.n * 4);
        self.out = try self.rig.output(self.outBytes());
        self.baseline = try self.rig.scratch(self.outBytes());
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const rows = self.shape.rows;
        const k = self.shape.k;
        const n = self.shape.n;
        const world: usize = self.reg.world;
        const part_k = k / world;
        const wk = exl3.waves(k, n);
        const lw: u32 = wk / self.reg.world;
        const t = exl3.stored(self.dt, self.reg.halves, n);
        const shard_t_bytes: u64 = (part_k / 16) * t.stride_k * 4;
        const shard_x_stride: u64 = (rows + @intFromBool(self.reg.control)) * part_k * 2;
        const fault: u64 = @intFromBool(self.reg.control) * part_k * 2;
        const rank_parts_bytes: u64 = @as(u64, lw) * rows * n * 4;
        for (0..world) |rk| {
            var rt = t;
            rt.words = self.dt + rk * shard_t_bytes;
            const x_ptr = self.dx_shards + rk * shard_x_stride + fault;
            const p_ptr = self.dparts + rk * rank_parts_bytes;
            try exl3.partial.linearPartial(self.l, x_ptr, rt, p_ptr, rows, part_k, n, lw, s);
        }
        const kind: c_int = if (self.reg.bf16_out) 2 else 0;
        try exl3.partial.finishWaves(self.l, self.dparts, self.dscale, self.out, kind, rows, n, wk, s);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.rig.s.handle;
        const kind: c_int = if (self.reg.bf16_out) 2 else 0;
        const t = exl3.stored(self.dt, self.reg.halves, self.shape.n);
        try exl3.linear(self.l, self.dx, t, self.dscale, self.baseline, kind, self.shape.rows, self.shape.k, self.shape.n, s);
        return self.rig.bytes(self.baseline, self.outBytes());
    }

    fn outputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        var d = dense.Case.init(self.rig.a, self.rig.r, self.rig.s, self.l, .{ .halves = self.reg.halves, .bf16_out = self.reg.bf16_out });
        d.shape = self.shape;
        d.x = self.x;
        d.scale = self.scale;
        d.trellis = self.trellis;
        return d.outputs(want, mag, acc, order);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

comptime {
    var w1 = false;
    var w2 = false;
    var w4 = false;
    var multi_y = false;
    var most: usize = 0;
    for (registrations) |r| {
        if (spec(r).replaces == null) @compileError("every replacement registration must declare replaces");
        for (partial_shapes) |s| {
            const wk = exl3.waves(s.k, s.n);
            if (wk % r.world == 0) {
                const lw = wk / r.world;
                if (lw == 1) w1 = true;
                if (lw == 2) w2 = true;
                if (lw == 4) w4 = true;
            }
            if (exl3.gridRowsY(s.rows, s.n) > 1) multi_y = true;
            most = @max(most, s.k);
        }
    }
    if (!w1 or !w2 or !w4 or !multi_y) @compileError("partial shapes must cover lw=1, 2, 4 and gridDim.y > 1");
    if (most * 2668 >= 1 << 24) @compileError("stress sums are not exact in fp32");
}
