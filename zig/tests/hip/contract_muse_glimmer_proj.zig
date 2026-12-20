//! Muse Glimmer's HIP NVFP4 kernels under the gates: the W4A16 row products (1 to 8 rows a launch) and the dequant.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;

/// A lane's 16-code fmaf chain, its chain over k / 512 groups, five shuffles and the global's product.
fn depth(s: c.Shape) usize {
    return 16 + (s.k / 16 + 31) / 32 + 5 + 1;
}

fn depthNone(_: c.Shape) usize {
    return 0;
}

const tiles: [3]c.Tile = .{ .{}, .{ .size = 8 }, .{ .size = 512, .step = 16, .min = 16 } };

/// The served shapes of a product launched `per` rows at a time; the engine's 8 also takes every projection.
fn served(comptime per: usize, profile: Profile) []const c.Shape {
    const base = [_]c.Shape{ .{ .rows = per, .n = 512, .k = m.hidden }, .{ .rows = 3 * per + 1, .n = 256, .k = m.hidden } };
    const engine = [_]c.Shape{
        .{ .rows = 8, .n = 4096, .k = m.hidden },
        .{ .rows = 32, .n = 256, .k = m.hidden },
        .{ .rows = 11, .n = m.hidden, .k = 4096 },
        .{ .rows = 2, .n = m.ffn, .k = m.hidden },
        .{ .rows = 1, .n = m.hidden, .k = m.ffn },
    };
    const head = [_]c.Shape{.{ .rows = 1, .n = m.vocab, .k = m.hidden }};
    if (per != 8) return &base;
    return m.pick(profile, &(base ++ engine), &(base ++ engine ++ head));
}

pub const Product = struct {
    const vt = g.hooks(Product);
    rig: Rig,
    ops: *const mg.Ops,
    /// Rows a launch takes (rows{per}); the last launch takes what is left.
    per: usize,
    profile: Profile,
    /// A planted control: each column's scales read one group late.
    late: bool = false,
    arena: std.heap.ArenaAllocator,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    x: []f64 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    global: f32 = 1,
    dev: struct { x: u64 = 0, codes: u64 = 0, scales: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, per: usize, profile: Profile) Product {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .per = per, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Product) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Product) g.Kernel {
        const list = switch (p.per) {
            inline 1...8 => |per| served(per, p.profile),
            else => unreachable,
        };
        p.name = if (p.late) "hip Muse Glimmer control: NVFP4 scales a group late" else switch (p.per) {
            inline 1...8 => |per| std.fmt.comptimePrint("hip Muse Glimmer NVFP4 rows{d}", .{per}),
            else => unreachable,
        };
        const s: c.Spec = .{ .name = p.name, .accum = .f32, .depth = depth, .ops = 1, .out = .bf16, .served = list, .tiles = tiles };
        return .{ .spec = s, .ctx = p, .vt = &vt, .control = if (p.late) .shapes else null };
    }

    pub fn count(p: *Product) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *Product, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const k = shape.k;
        if (shape.rows == 0 or shape.n == 0 or shape.n > m.vocab or k == 0 or k % 16 != 0 or k > m.ffn) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const xb = try a.alloc(u16, shape.rows * k);
        if (fill == .stress) {
            // integers x 6 x 2: halves that cancel, so even 32 strided lanes pass fp16's 65504 and fp32 stays exact
            const h = k / 2;
            for (0..shape.rows) |r| for (0..h) |j| {
                const v: f64 = @floatFromInt(64 + rng.uintLessThan(u32, 64));
                xb[r * k + j] = m.bits(v);
                xb[r * k + h + j] = m.bits(-v + @as(f64, if (j < 8) 1 else 0));
            };
        } else m.randomBf16(rng, xb, 1);
        if (fill == .nonfinite) m.plant(xb, k);
        p.x = try a.alloc(f64, xb.len);
        for (p.x, xb) |*v, b| v.* = m.val(b);
        p.codes = try a.alloc(u8, shape.n * k / 2);
        p.scales = try a.alloc(u8, shape.n * (k / 16));
        if (fill == .stress) @memset(p.codes, 0x77) else rng.bytes(p.codes);
        for (p.scales) |*s| s.* = if (fill == .stress) 0x40 else rng.uintLessThan(u8, 0x7f);
        if (fill == .nonfinite and shape.n > 1) p.scales[k / 16] = 0x7f;
        p.global = if (fill == .stress) 1 else 0.0123;
        p.dev.x = try p.rig.input(std.mem.sliceAsBytes(xb));
        p.dev.codes = try p.rig.input(p.codes);
        p.dev.scales = try p.rig.input(p.scales);
        p.dev.out = try p.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(p: *Product) !void {
        const s = p.shape;
        const w: mg.Proj = .{ .codes = p.dev.codes, .scales = p.dev.scales + @intFromBool(p.late), .global = p.global, .n = s.n, .k = s.k };
        var at: usize = 0;
        while (at < s.rows) {
            const n = @min(p.per, s.rows - at);
            try p.ops.product(p.rig.s, p.dev.x + at * s.k * 2, w, p.dev.out + at * s.n * 2, n, s.n);
            at += n;
        }
        try p.rig.s.synchronize();
    }

    /// Column `col`'s weights in float64, global folded in.
    fn column(p: *Product, col: usize, out: []f64) void {
        const k = p.shape.k;
        const row = p.codes[col * k / 2 ..][0 .. k / 2];
        for (out, 0..) |*v, j| v.* = m.e2m1(m.nibble(row, j)) * m.e4m3(p.scales[col * (k / 16) + j / 16]) * p.global;
    }

    pub fn reference(p: *Product, want: []f64, mag: []f64) !void {
        const s = p.shape;
        const w = try p.rig.a.alloc(f64, s.k);
        defer p.rig.a.free(w);
        for (0..s.n) |col| {
            p.column(col, w);
            for (0..s.rows) |r| {
                var acc: f64 = 0;
                var abs: f64 = 0;
                for (p.x[r * s.k ..][0..s.k], w) |x, v| {
                    acc += x * v;
                    abs += @abs(x * v);
                }
                want[r * s.n + col] = acc;
                mag[r * s.n + col] = abs;
            }
        }
    }

    pub fn simulate(p: *Product, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = p.shape;
        const w = try p.rig.a.alloc(f64, s.k);
        defer p.rig.a.free(w);
        const terms = try p.rig.a.alloc(f64, s.k);
        defer p.rig.a.free(terms);
        for (0..s.n) |col| {
            p.column(col, w);
            for (0..s.rows) |r| {
                for (terms, p.x[r * s.k ..][0..s.k], w) |*t, x, v| t.* = x * v;
                out[r * s.n + col] = rows.sumIn(acc, order, terms);
            }
        }
    }
};

const dequant_smoke = [_]c.Shape{ .{ .rows = 1, .n = 256, .k = m.hidden }, .{ .rows = 1, .n = 512, .k = m.ffn } };
const dequant_full = dequant_smoke ++ [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = m.hidden }, .{ .rows = 1, .n = 1024, .k = 4096 } };

/// Each 16-code group as level x E4M3 scale in bf16, exact; the global stays for the product's alpha.
pub const Dequant = struct {
    const vt = g.hooks(Dequant);
    rig: Rig,
    ops: *const mg.Ops,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    dev: struct { codes: u64 = 0, scales: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, profile: Profile) Dequant {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Dequant) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Dequant) g.Kernel {
        const s: c.Spec = .{
            .name = "hip Muse Glimmer NVFP4 dequant",
            .accum = .none,
            .depth = depthNone,
            .out = .bf16,
            .served = m.pick(p.profile, &dequant_smoke, &dequant_full),
            .tiles = .{ .{}, .{ .size = 8 }, .{ .size = 512, .step = 16, .min = 16 } },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt };
    }

    pub fn count(p: *Dequant) usize {
        return p.shape.n * p.shape.k;
    }

    pub fn prepare(p: *Dequant, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n == 0 or shape.k == 0 or shape.k % 16 != 0) return false; // rows: one weight whatever the gate asks
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        p.codes = try a.alloc(u8, shape.n * shape.k / 2);
        p.scales = try a.alloc(u8, shape.n * shape.k / 16);
        rng.bytes(p.codes);
        for (p.scales) |*s| s.* = rng.uintLessThan(u8, 0x7f);
        if (fill == .nonfinite) {
            p.scales[0] = 0x7f;
            p.scales[p.scales.len - 1] = 0xff;
        }
        p.dev.codes = try p.rig.input(p.codes);
        p.dev.scales = try p.rig.input(p.scales);
        p.dev.out = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Dequant) !void {
        const w: mg.Proj = .{ .codes = p.dev.codes, .scales = p.dev.scales, .global = 1, .n = p.shape.n, .k = p.shape.k };
        try p.ops.dequant(p.rig.s, w, p.dev.out);
        try p.rig.s.synchronize();
    }

    pub fn reference(p: *Dequant, want: []f64, mag: []f64) !void {
        const k = p.shape.k;
        for (want, mag, 0..) |*v, *a, i| {
            const col = i / k;
            v.* = m.e2m1(m.nibble(p.codes[col * k / 2 ..][0 .. k / 2], i % k)) * m.e4m3(p.scales[i / 16]);
            a.* = @abs(v.*);
        }
    }
};
