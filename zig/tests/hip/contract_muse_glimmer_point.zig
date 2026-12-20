//! Muse Glimmer's HIP pointwise kernels under the gates: SwiGLU and the head's 20 tanh(x / 20) softcap in place.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

pub const Which = enum { swiglu, softcap };

fn depth(_: c.Shape) usize {
    return 0;
}

const swiglu_smoke = [_]c.Shape{ .{ .rows = 1, .n = m.ffn, .k = 1 }, .{ .rows = 7, .n = m.ffn, .k = 1 } };
const swiglu_full = swiglu_smoke ++ [_]c.Shape{ .{ .rows = 32, .n = m.ffn, .k = 1 }, .{ .rows = 300, .n = m.ffn, .k = 1 } };
const softcap_smoke = [_]c.Shape{ .{ .rows = 1, .n = m.vocab, .k = 1 }, .{ .rows = 3, .n = m.vocab, .k = 1 } };
const softcap_full = softcap_smoke ++ [_]c.Shape{.{ .rows = 32, .n = m.vocab, .k = 1 }};

pub const Point = struct {
    const vt = g.hooks(Point);
    rig: Rig,
    ops: *const mg.Ops,
    which: Which,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    x: []f64 = &.{},
    y: []f64 = &.{},
    dev: struct { x: u64 = 0, y: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, which: Which, profile: Profile) Point {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .which = which, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Point) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Point) g.Kernel {
        const s: c.Spec = .{
            .name = if (p.which == .swiglu) "hip Muse Glimmer swiglu" else "hip Muse Glimmer softcap",
            .accum = .none,
            .depth = depth,
            // silu: exp, add, divide, product; softcap: divide, tanh (two ulp), product
            .ops = if (p.which == .swiglu) 8 else 6,
            .out = .bf16,
            .in_place = p.which == .softcap,
            .served = if (p.which == .swiglu) m.pick(p.profile, &swiglu_smoke, &swiglu_full) else m.pick(p.profile, &softcap_smoke, &softcap_full),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt };
    }

    pub fn count(p: *Point) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *Point, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.rows * shape.n > 64 << 20) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = p.count();
        const xb = try a.alloc(u16, n);
        const yb = try a.alloc(u16, n);
        // gates up to +-12 cover silu's saturation; logits up to +-80 reach the cap's flat ends
        m.randomBf16(rng, xb, if (p.which == .swiglu) 12 else 80);
        m.randomBf16(rng, yb, 3);
        if (fill == .nonfinite) {
            m.plant(xb, shape.n);
            if (shape.rows > 4) yb[4 * shape.n + 1] = m.bits(std.math.inf(f64));
        }
        p.x = try a.alloc(f64, n);
        p.y = try a.alloc(f64, n);
        for (p.x, xb) |*v, b| v.* = m.val(b);
        for (p.y, yb) |*v, b| v.* = m.val(b);
        p.dev.x = try p.rig.input(std.mem.sliceAsBytes(xb));
        if (p.which == .swiglu) p.dev.y = try p.rig.input(std.mem.sliceAsBytes(yb));
        p.dev.out = try p.rig.output(n * 2);
        return true;
    }

    pub fn run(p: *Point) !void {
        const s = p.rig.s;
        const n = p.count();
        switch (p.which) {
            .swiglu => try p.ops.swiglu(s, p.dev.x, p.dev.y, p.dev.out, n),
            .softcap => {
                const dst: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(p.dev.out), .len = n * 2 };
                try dst.copyFromAsync(0, p.dev.x, n * 2, s);
                try p.ops.softcap(s, p.dev.out, n, m.softcap);
            },
        }
        try s.synchronize();
    }

    pub fn reference(p: *Point, want: []f64, mag: []f64) !void {
        const cap: f64 = m.softcap;
        for (want, mag, p.x, p.y) |*w, *a, x, y| {
            w.* = switch (p.which) {
                .swiglu => x / (1 + @exp(-x)) * y,
                .softcap => cap * std.math.tanh(x / cap),
            };
            a.* = @abs(w.*);
        }
    }
};
