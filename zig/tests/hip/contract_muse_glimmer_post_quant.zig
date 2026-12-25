//! tf_mg_post_add_rms_quant_{i8_128,fp8} under the gates: bit-equal to tf_mg_post_add_rms then quantizer.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const pre = hip.mg_prefill;

fn depth(s: c.Shape) usize {
    return s.n / 256 + 16;
}

const smoke = [_]c.Shape{
    .{ .rows = 1, .n = m.hidden, .k = m.hidden },
    .{ .rows = 7, .n = m.hidden, .k = m.hidden },
};
const full = smoke ++ [_]c.Shape{
    .{ .rows = 32, .n = m.hidden, .k = m.hidden },
    .{ .rows = 2048, .n = m.hidden, .k = m.hidden },
};

fn spec(profile: Profile, write_x: bool, fp8: bool, control: bool) c.Spec {
    return .{
        .name = if (fp8) (if (control)
            "control: tf_mg_post_add_rms_quant_fp8 with the next norm's eps 1.0"
        else if (write_x)
            "hip Muse Glimmer post-add rms + bf16 x + quant_fp8"
        else
            "hip Muse Glimmer post-add rms + quant_fp8") else (if (control)
            "control: tf_mg_post_add_rms_quant_i8_128 with the next norm's eps 1.0"
        else if (write_x)
            "hip Muse Glimmer post-add rms + bf16 x + quant_i8_128"
        else
            "hip Muse Glimmer post-add rms + quant_i8_128"),
        .replaces = if (fp8) "tf_mg_post_add_rms then tf_mg_pre_quant_rows" else "tf_mg_post_add_rms then tf_mg_pre_quant_i8_128",
        .nan = .{ .stated = "byte-identical to the two launches it merges, a NaN row beside finite rows" },
        // Replacement contract: post-add norm and quantizers carry their own gates.
        .accum = .none,
        .depth = depth,
        .out = .bf16,
        .in_place = true,
        .served = m.pick(profile, &smoke, &full),
    };
}

pub const PostAddQuant = struct {
    const vt = g.hooks(PostAddQuant);
    rig: Rig,
    ops: *const mg.Ops,
    pre_k: *const pre.Kernels,
    profile: Profile,
    write_x: bool = false,
    fp8: bool = false,
    control: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    want: []const u8 = &.{},
    dev: struct { o: u64 = 0, h0: u64 = 0, pw: u64 = 0, nw: u64 = 0, h: u64 = 0, x: u64 = 0, xq: u64 = 0, xsc: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, pre_k: *const pre.Kernels, profile: Profile) PostAddQuant {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .pre_k = pre_k, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *PostAddQuant) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *PostAddQuant) g.Kernel {
        return .{ .spec = spec(p.profile, p.write_x, p.fp8, p.control), .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null };
    }

    pub fn count(p: *PostAddQuant) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *PostAddQuant, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const s = shape;
        if (s.rows == 0 or s.rows > 2048 or s.n != mg.tail_width or !p.ops.gfx12 or !p.pre_k.gfx12) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = s;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const ob = try a.alloc(u16, s.rows * s.n);
        const hb = try a.alloc(u16, s.rows * s.n);
        m.randomBf16(rng, ob, 1);
        m.randomBf16(rng, hb, 4);
        if (fill == .nonfinite) m.plant(ob, s.n);
        const pw = try a.alloc(f32, s.n);
        const nw = try a.alloc(f32, s.n);
        m.randomF32(rng, pw, 0.5, 1.5);
        m.randomF32(rng, nw, 0.5, 1.5);

        p.dev.o = try p.rig.input(std.mem.sliceAsBytes(ob));
        p.dev.h0 = try p.rig.input(std.mem.sliceAsBytes(hb));
        p.dev.pw = try p.rig.input(std.mem.sliceAsBytes(pw));
        p.dev.nw = try p.rig.input(std.mem.sliceAsBytes(nw));
        const h_bytes = s.rows * s.n * 2;
        const q_bytes = s.rows * s.n;
        const sc_bytes = if (p.fp8) s.rows * 4 else (s.n / @as(usize, @intCast(pre.k_i8_group))) * s.rows * 4;
        p.dev.h = try p.rig.output(h_bytes);
        p.dev.x = if (p.write_x) try p.rig.output(h_bytes) else 0;
        p.dev.xq = try p.rig.output(q_bytes);
        p.dev.xsc = try p.rig.output(sc_bytes);
        p.want = try p.merged(a, h_bytes, q_bytes, sc_bytes);
        return true;
    }

    fn merged(p: *PostAddQuant, a: std.mem.Allocator, h_bytes: usize, q_bytes: usize, sc_bytes: usize) ![]const u8 {
        const s = p.shape;
        const st = p.rig.s;
        const h = try p.rig.scratch(h_bytes);
        const x = try p.rig.scratch(h_bytes);
        const xq = try p.rig.scratch(q_bytes);
        const xsc = try p.rig.scratch(sc_bytes);
        const hb: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(h), .len = h_bytes };
        try hb.copyFromAsync(0, p.dev.h0, h_bytes, st);
        try p.ops.postAddRms(st, p.dev.o, h, p.dev.pw, m.post_eps, p.dev.nw, m.rms_eps, x, s.rows, s.n);
        if (p.fp8) {
            try p.pre_k.quantRows(p.rig.r, x, @intCast(s.n), @intCast(s.rows), @intCast(s.n), xq, xsc, st.handle);
        } else {
            try p.pre_k.quantI8_128(p.rig.r, x, @intCast(s.n), @intCast(s.rows), @intCast(s.n), xq, xsc, st.handle);
        }
        var all: std.ArrayList(u8) = .empty;
        try all.appendSlice(a, try p.rig.bytes(h, h_bytes));
        if (p.write_x) try all.appendSlice(a, try p.rig.bytes(x, h_bytes));
        try all.appendSlice(a, try p.rig.bytes(xq, q_bytes));
        try all.appendSlice(a, try p.rig.bytes(xsc, sc_bytes));
        return all.items;
    }

    pub fn run(p: *PostAddQuant) !void {
        const s = p.shape;
        const h_bytes = s.rows * s.n * 2;
        const st = p.rig.s;
        const hb: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(p.dev.h), .len = h_bytes };
        try hb.copyFromAsync(0, p.dev.h0, h_bytes, st);
        const neps: f32 = if (p.control) 1.0 else m.rms_eps;
        if (p.fp8) {
            try p.ops.postAddRmsQuantFp8(st, p.dev.o, p.dev.h, p.dev.pw, m.post_eps, p.dev.nw, neps, p.dev.x, p.dev.xq, p.dev.xsc, s.rows);
        } else {
            try p.ops.postAddRmsQuantI8(st, p.dev.o, p.dev.h, p.dev.pw, m.post_eps, p.dev.nw, neps, p.dev.x, p.dev.xq, p.dev.xsc, s.rows);
        }
        try st.synchronize();
    }

    pub fn replaced(p: *PostAddQuant) ![]const u8 {
        return p.want;
    }

    pub fn check(p: *PostAddQuant, at: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        if (!std.mem.eql(u8, got, p.want)) return if (p.fp8)
            "fused post_add_rms_quant_fp8 bytes differ from post_add_rms then quant_rows"
        else
            "fused post_add_rms_quant_i8_128 bytes differ from post_add_rms then quant_i8_128";
        if (at != .nonfinite) return null;
        const h_bytes = p.shape.rows * p.shape.n * 2;
        if (p.fp8) {
            const h_count = h_bytes / 2;
            var bad: usize = 0;
            for (0..h_count) |i| {
                const bits = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
                if ((bits & 0x7f80) == 0x7f80) bad += 1;
            }
            if (bad == 0 or bad == h_count) return "expected a mix of finite and non-finite h values";
            return null;
        }
        const x_bytes = if (p.write_x) h_bytes else 0;
        const q_bytes = p.shape.rows * p.shape.n;
        const sc_off = h_bytes + x_bytes + q_bytes;
        const sc_bytes = got.len - sc_off;
        const sc_count = sc_bytes / 4;
        var bad: usize = 0;
        for (0..sc_count) |i| {
            const bits = std.mem.readInt(u32, got[sc_off + 4 * i ..][0..4], .little);
            if ((bits & 0x7f800000) == 0x7f800000) bad += 1;
        }
        if (bad == 0 or bad == sc_count) return "expected a mix of finite and non-finite scales";
        return null;
    }

    pub fn reference(_: *PostAddQuant, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};
