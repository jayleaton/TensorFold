//! Muse Glimmer 1.5 sliding-window fp8_wht CUDA attention kernels (Gates 1-4 + red controls, sm_89+).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");
const fp8_ref = @import("contract_muse_glimmer_kv8_fp8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;
const fp8 = core.quant.fp8;

const head_dim = fp8_ref.head_dim;
const q_heads = fp8_ref.q_heads;
const kv_heads = fp8_ref.kv_heads;
const q_width = fp8_ref.q_width;
const kv_width = fp8_ref.kv_width;
const gate_ld = fp8_ref.gate_ld;
const attn_scale = fp8_ref.attn_scale;
const wattn_bk: usize = 64;
const wattn_smem: u32 = 4 * 512 * 16 + 32;
const test_win: usize = 512;
const test_ring: usize = 768;
const wht_scale_f64: f64 = 1.0 / @sqrt(@as(f64, head_dim));

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn wattnDepth(shape: c.Shape) usize {
    return @min(shape.k + shape.rows, test_win) + head_dim;
}

fn whtE4m3Vec(src: []const u16, out: *[head_dim]f64) bool {
    var bad = false;
    for (0..head_dim) |d| {
        const x = c.fromBf16(src[d]);
        if (!std.math.isFinite(x)) bad = true;
        out[d] = x;
    }
    if (bad) {
        for (out) |*v| v.* = std.math.nan(f64);
        return true;
    }
    ref.wht128(out);
    for (out) |*v| v.* = if (std.math.isFinite(v.*)) fp8.toE4m3(v.*) else std.math.nan(f64);
    return false;
}

fn refAttnRowWattnFp8(
    q_row: []const u16,
    kr: []const u16,
    vr: []const u16,
    gate_row: ?[]const u16,
    pos: usize,
    want: []f64,
    mag: []f64,
) void {
    const group = q_heads / kv_heads;
    const sc64: f64 = attn_scale;
    const lo: usize = if (pos + 1 > test_win) pos + 1 - test_win else 0;
    const n_vis = pos + 1 - lo;
    for (0..q_heads) |h| {
        const hk = h / group;
        var qv: [head_dim]f64 = undefined;
        _ = whtE4m3Vec(q_row[h * head_dim ..][0..head_dim], &qv);
        var max_s: f64 = -std.math.inf(f64);
        var scores_buf: [test_win]f64 = undefined;
        const scores = scores_buf[0..n_vis];
        for (0..n_vis) |i| {
            const r = (lo + i) % test_ring;
            const kbase = (r * kv_heads + hk) * head_dim;
            var kv: [head_dim]f64 = undefined;
            _ = whtE4m3Vec(kr[kbase..][0..head_dim], &kv);
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += qv[d] * kv[d];
            const s = dot * sc64;
            scores[i] = s;
            if (std.math.isNan(s) or std.math.isNan(max_s)) {
                max_s = std.math.nan(f64);
            } else if (s > max_s) {
                max_s = s;
            }
        }
        var den: f64 = 0.0;
        var out: [head_dim]f64 = @splat(0.0);
        var amag: [head_dim]f64 = @splat(0.0);
        for (scores, 0..) |s, i| {
            const p = @exp(s - max_s);
            den += p;
            const pw = if (std.math.isFinite(p)) fp8.toE4m3(p * 256.0) / 256.0 else p;
            const r = (lo + i) % test_ring;
            const vbase = (r * kv_heads + hk) * head_dim;
            var vv: [head_dim]f64 = undefined;
            _ = whtE4m3Vec(vr[vbase..][0..head_dim], &vv);
            for (0..head_dim) |d| {
                const term = pw * vv[d];
                out[d] += term;
                amag[d] += @abs(term);
            }
        }
        var wht_l1: f64 = 0.0;
        var amag_sum: f64 = 0.0;
        for (0..head_dim) |d| {
            out[d] /= den;
            wht_l1 += @abs(out[d]);
            amag_sum += amag[d] / @abs(den);
        }
        ref.wht128(&out);
        const m_val = @max(wht_l1, amag_sum) * wht_scale_f64;
        for (0..head_dim) |d| {
            var y = out[d];
            var ym = m_val;
            if (gate_row) |gr| {
                const sg = sigmoidF64(c.fromBf16(gr[h * head_dim + d]));
                y *= sg;
                ym *= @abs(sg);
            }
            want[h * head_dim + d] = y;
            mag[h * head_dim + d] = ym;
        }
    }
}

fn simAttnRowWattnFp8(vr: []const u16, gate_row: ?[]const u16, pos: usize, acc: c.Accum, order: g.Order, out_row: []f64) void {
    const group = q_heads / kv_heads;
    const lo: usize = if (pos + 1 > test_win) pos + 1 - test_win else 0;
    const n_vis = pos + 1 - lo;
    var ones_buf: [test_win]f64 = undefined;
    var terms_buf: [test_win]f64 = undefined;
    const ones = ones_buf[0..n_vis];
    const terms = terms_buf[0..n_vis];
    @memset(ones, 1.0);
    const den = rows_.sumIn(acc, order, ones);
    for (0..kv_heads) |kh| {
        var vec: [head_dim]f64 = undefined;
        var wht_v: [test_win][head_dim]f64 = undefined;
        for (0..n_vis) |i| {
            const r = (lo + i) % test_ring;
            _ = whtE4m3Vec(vr[(r * kv_heads + kh) * head_dim ..][0..head_dim], &wht_v[i]);
        }
        for (0..head_dim) |d| {
            for (0..n_vis) |i| terms[i] = wht_v[i][d];
            vec[d] = rows_.sumIn(acc, order, terms) / den;
        }
        ref.wht128(&vec);
        for (0..group) |gh| {
            const h = kh * group + gh;
            for (0..head_dim) |d| {
                const y = vec[d];
                out_row[h * head_dim + d] = if (gate_row) |gr| y * sigmoidF64(c.fromBf16(gr[h * head_dim + d])) else y;
            }
        }
    }
}

/// Contract case for `tf_mg_wattn_prep_kv_fp8` + `tf_mg_wattn_gqa_128_fp8_wht{,_gate}` vs FP64 reference.
pub const WattnFp8Wht = struct {
    rig: rig_.Rig,
    prep_fn: cuda.Function,
    fn_k: cuda.Function,
    gated: bool,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    gate: []u16 = &.{},
    kr: []u16 = &.{},
    vr: []u16 = &.{},
    dev: [6]u64 = @splat(0),
    k0: usize = 0,
    k_min: usize = 0,
    n_tiles: usize = 0,

    const vt = g.hooks(WattnFp8Wht);
    const served = [_]c.Shape{
        .{ .rows = 16, .n = q_heads, .k = 0 },
        .{ .rows = 65, .n = q_heads, .k = 720 },
    };

    pub fn kernel(self: *WattnFp8Wht) g.Kernel {
        const nm = if (self.gated)
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht_gate wrong scale" else "cuda muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht_gate")
        else
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht wrong scale" else "cuda muse_glimmer_kv8 tf_mg_wattn_gqa_128_fp8_wht");
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = wattnDepth,
                .ops = 16,
                .out = .bf16,
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *WattnFp8Wht) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const WattnFp8Wht) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *WattnFp8Wht, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 129 or shape.n != q_heads or shape.k + shape.rows > 1536) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        self.q = try a.alloc(u16, rows * q_width);
        self.gate = try a.alloc(u16, rows * gate_ld);
        self.kr = try a.alloc(u16, test_ring * kv_width);
        self.vr = try a.alloc(u16, test_ring * kv_width);
        self.k_min = if (shape.k + 1 > test_win) shape.k + 1 - test_win else 0;
        self.k0 = (self.k_min / wattn_bk) * wattn_bk;
        self.n_tiles = ((shape.k + rows) - self.k0 + wattn_bk - 1) / wattn_bk;
        if (fill == .stress) {
            @memset(self.q, 0);
            @memset(self.gate, 0);
            @memset(self.kr, 0);
            @memset(self.vr, 0);
            const n_vis = shape.k + 1 - self.k_min;
            const half = n_vis / 2;
            const pos_small = c.toBf16(1.0);
            const neg_small = c.toBf16(-0.75);
            const pos_big = c.toBf16(32.0);
            const neg_big = c.toBf16(-32.0);
            for (0..half) |i| {
                const r0 = (self.k_min + i) % test_ring;
                const r1 = (self.k_min + half + i) % test_ring;
                const v0 = if (i < 32) pos_small else pos_big;
                const v1 = if (i < 32) neg_small else neg_big;
                @memset(self.vr[r0 * kv_width ..][0..kv_width], v0);
                @memset(self.vr[r1 * kv_width ..][0..kv_width], v1);
            }
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
            for (self.gate) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1.2);
            for (self.kr) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
            for (self.vr) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        }
        if (fill == .nonfinite) {
            self.q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) {
                const r1 = (shape.k + 1) % test_ring;
                self.kr[(r1 * kv_heads + 1) * head_dim] = c.toBf16(std.math.nan(f32));
                self.vr[(r1 * kv_heads + 0) * head_dim] = c.toBf16(std.math.inf(f32));
            }
            if (shape.k >= test_win) {
                const r_left = self.k_min % test_ring;
                self.vr[(r_left * kv_heads + 1) * head_dim] = c.toBf16(std.math.nan(f32));
            }
        }
        const scratch_bytes = self.n_tiles * kv_heads * (2 * wattn_bk * head_dim + 8);
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.kr));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.vr));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(self.gate));
        self.dev[4] = try self.rig.scratch(scratch_bytes);
        self.dev[5] = try self.rig.output(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *WattnFp8Wht) !void {
        var pa: cuda.Args = .{};
        for ([_]u64{ self.dev[1], self.dev[2], self.dev[4] }) |v| pa.add(v);
        for ([_]usize{ self.k0, self.k_min, self.shape.k + self.shape.rows, self.n_tiles, kv_heads, test_ring }) |v| pa.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.prep_fn, .{ .grid = .{ .x = @intCast(self.n_tiles), .y = kv_heads, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &pa);
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        a.add(self.dev[0]);
        a.add(self.dev[4]);
        if (self.gated) {
            a.add(self.dev[3]);
            a.add(@as(c_int, @intCast(gate_ld)));
        }
        a.add(self.dev[5]);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        for ([_]usize{ test_win, self.k0, self.n_tiles }) |v| a.add(@as(c_int, @intCast(v)));
        const cfg: cuda.launch.Config = .{
            .grid = .{ .x = @intCast((self.shape.rows + 15) / 16), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 128 },
            .shared = wattn_smem,
        };
        try cuda.launch.launch(self.fn_k, cfg, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *WattnFp8Wht, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            refAttnRowWattnFp8(self.q[r * q_width ..][0..q_width], self.kr, self.vr, gr, self.shape.k + r, want[r * q_width ..][0..q_width], mag[r * q_width ..][0..q_width]);
        }
    }

    pub fn bounds(self: *WattnFp8Wht, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        for (want, mag, allow) |w, m, *l| l.* = @max(l.*, m * 0x1p-6 + @abs(w) * 0x1p-7 + 1e-5);
    }

    pub fn simulate(self: *WattnFp8Wht, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| {
            const gr: ?[]const u16 = if (self.gated) self.gate[r * gate_ld ..][0..q_width] else null;
            simAttnRowWattnFp8(self.vr, gr, self.shape.k + r, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};
