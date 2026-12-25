//! Muse Glimmer 1.5 DFlash-2 BF16 MMA Split-K GEMM (sel_proj) under the CUDA kernel contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Iv = ref.Iv;
const Sums = ref.Sums;
const unit = ref.unit;

pub const bf16_mm_shared: u32 = 3 * (64 * 64 + 64 * 64) * 2;
const bf16_mm_served = [_]c.Shape{
    .{ .rows = 240, .n = 256, .k = 384 },
    .{ .rows = 16, .n = 64, .k = 6656 },
    .{ .rows = 73, .n = 128, .k = 192 },
};

fn int(x: usize) c_int {
    return @intCast(x);
}

fn bf16MmDepth(s: c.Shape) usize {
    return s.k;
}

pub const Bf16MmSk = struct {
    control_: bool,
    mm: cuda.Function,
    fix: cuda.Function,
    rows: usize = 0,
    n: usize = 0,
    k: usize = 0,
    splits: usize = 3,
    x: []u16 = &.{},
    w: []u16 = &.{},
    dev: [4]u64 = undefined, // x, w, partials, out

    pub const sums = {};

    pub fn spec(self: *const Bf16MmSk) c.Spec {
        return .{
            .name = if (self.control_) "control: muse_glimmer tf_mg_draft_bf16_mm_sk drops last split" else "cuda muse_glimmer tf_mg_draft_bf16_mm_sk + tf_mg_draft_bf16_sk_fixup (BF16 MMA Split-K)",
            .accum = .f32,
            .depth = bf16MmDepth,
            .out = .bf16,
            .served = &bf16_mm_served,
            .sums = .{},
        };
    }

    pub fn control(self: *const Bf16MmSk) ?g.Gate {
        return if (self.control_) .shapes else null;
    }

    pub fn free(self: *Bf16MmSk, a: std.mem.Allocator) void {
        a.free(self.x);
        self.x = &.{};
        a.free(self.w);
        self.w = &.{};
    }

    pub fn prepare(self: *Bf16MmSk, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0 or shape.k < 192 or shape.k % 64 != 0) return false;
        self.free(a);
        self.rows = shape.rows;
        self.n = shape.n;
        self.k = shape.k;
        self.splits = 3;
        self.x = try a.alloc(u16, self.rows * self.k);
        self.w = try a.alloc(u16, self.n * self.k);
        if (fill == .stress) {
            for (0..self.rows) |r| {
                const row = self.x[r * self.k ..][0..self.k];
                for (0..self.k / 2) |j| {
                    const v = c.toBf16(@floatFromInt(2 * rng.uintLessThan(u32, 32) + 1));
                    row[j] = v;
                    row[self.k / 2 + j] = c.toBf16((if (j < 4) @as(f32, 1) else 0) - c.fromBf16(v));
                }
            }
            for (self.w) |*v| v.* = c.toBf16(8.0);
        } else {
            for (self.x) |*v| v.* = c.toBf16(0.5 * rng.floatNorm(f32));
            for (self.w) |*v| v.* = c.toBf16(0.5 * rng.floatNorm(f32));
        }
        if (fill == .nonfinite and self.rows >= 3) {
            self.x[0 * self.k + 5] = c.toBf16(ref.nan);
            self.x[1 * self.k + 7] = c.toBf16(std.math.inf(f32));
            self.x[2 * self.k + 9] = c.toBf16(-std.math.inf(f32));
            self.w[(self.n - 1) * self.k + 13] = c.toBf16(ref.nan);
        }
        self.dev = .{
            try ref.input(rig, self.x),
            try ref.input(rig, self.w),
            try rig.scratch(self.splits * self.rows * self.n * 4),
            try rig.output(self.rows * self.n * 2),
        };
        return true;
    }

    pub fn run(self: *Bf16MmSk, rig: *rig_.Rig) !void {
        var sa: cuda.Args = .{};
        for (self.dev) |v| sa.add(v);
        for ([_]usize{ self.rows, self.n, self.k, self.splits }) |v| sa.add(int(v));
        try cuda.launch.launch(self.mm, .{
            .grid = .{ .x = @intCast((self.rows + 63) / 64), .y = @intCast((self.n + 63) / 64), .z = @intCast(self.splits) },
            .block = .{ .x = 128 },
            .shared = bf16_mm_shared,
        }, rig.s, &sa);
        const fix_splits = if (self.control_) self.splits - 1 else self.splits;
        var fa: cuda.Args = .{};
        fa.add(self.dev[2]);
        fa.add(self.dev[3]);
        for ([_]usize{ self.rows, self.n, fix_splits }) |v| fa.add(int(v));
        try cuda.launch.launch(self.fix, .{
            .grid = .{ .x = @intCast(((self.rows * self.n) / 2 + 255) / 256) },
            .block = .{ .x = 256 },
        }, rig.s, &fa);
    }

    pub fn count(self: *Bf16MmSk) usize {
        return self.rows * self.n;
    }

    pub fn solve(self: *Bf16MmSk, a: std.mem.Allocator, how: Sums, out: []Iv) !void {
        const terms = try a.alloc(f64, if (how.sim != null) self.k else 0);
        defer a.free(terms);
        const xf = try a.alloc(f32, self.rows * self.k);
        defer a.free(xf);
        const wf = try a.alloc(f32, self.n * self.k);
        defer a.free(wf);
        for (self.x, xf) |h, *d| d.* = c.fromBf16(h);
        for (self.w, wf) |h, *d| d.* = c.fromBf16(h);
        const V = @Vector(8, f64);
        for (0..self.rows) |r| {
            const xr = xf[r * self.k ..][0..self.k];
            for (0..self.n) |j| {
                const wr = wf[j * self.k ..][0..self.k];
                const out_i = r * self.n + j;
                if (how.sim) |sim| {
                    for (0..self.k) |kk| terms[kk] = @as(f64, xr[kk]) * @as(f64, wr[kk]);
                    out[out_i] = Iv.of(core.contract.rows.sumIn(sim.acc, sim.order, terms)).bf();
                    continue;
                }
                var sv: V = @splat(0);
                var mv: V = @splat(0);
                var kk: usize = 0;
                while (kk < self.k) : (kk += 8) {
                    const av: @Vector(8, f32) = xr[kk..][0..8].*;
                    const bv: @Vector(8, f32) = wr[kk..][0..8].*;
                    const pv = @as(V, @floatCast(av)) * @as(V, @floatCast(bv));
                    sv += pv;
                    mv += @abs(pv);
                }
                const dot = @reduce(.Add, sv);
                const abs_sum = @reduce(.Add, mv);
                if (!std.math.isFinite(dot)) {
                    out[out_i] = Iv.of(dot);
                    continue;
                }
                const B = if (how.exact) 0 else c.gamma(@floatFromInt(self.k), unit) * abs_sum + unit * @abs(dot);
                out[out_i] = (Iv{ .m = dot, .lo = dot - B, .hi = dot + B }).bf();
            }
        }
    }
};
