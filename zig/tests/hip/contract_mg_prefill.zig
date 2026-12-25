//! Muse Glimmer's NVFP4 prompt GEMMs under the contract: exact arm vs float64, SwiGLU, opt-in FP8 and controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_mg_prefill_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_prefill;

pub const Layout = enum { native, records };
/// The byte checks: the exact bytes again after an opt-in FP8 run, from the records layout, or from 256-row blocks.
pub const Check = enum { untouched, layouts, short };

/// A registration: arm, epilogue, layout, output, a byte baseline, and a control's symbol and gate.
pub const Reg = struct {
    name: []const u8,
    arm: ref.Arm = .exact,
    pair: bool = false,
    /// The 512-row block, which `gemm` and `swiglu` launch from 4096 rows; here at every shape.
    tall: bool = false,
    layout: Layout = .native,
    f32_out: bool = false,
    bytes: bool = false,
    check: ?Check = null,
    control: ?struct { symbol: [:0]const u8, gate: g.Gate } = null,
};

const base = "hip mg_prefill ";
pub const registrations = [_]Reg{
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (checkpoint layout, fp32 out)", .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (checkpoint layout, bf16 out)" },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (records, fp32 out)", .layout = .records, .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (records, bf16 out)", .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 (checkpoint layout)", .pair = true },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 (records)", .pair = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16 == gemm_bf16 then tf_silu_mul", .pair = true, .bytes = true },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_quant_rows + tf_mg_pre_gemm_fp8 (checkpoint layout, fp32 out)", .arm = .fp8, .f32_out = true },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_quant_rows + tf_mg_pre_gemm_fp8 (records, bf16 out)", .arm = .fp8, .layout = .records },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_quant_rows + tf_mg_pre_swiglu_fp8", .arm = .fp8, .pair = true },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_quant_rows + tf_mg_pre_swiglu_fp8_tall (checkpoint layout)", .arm = .fp8, .pair = true, .tall = true },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_quant_rows + tf_mg_pre_swiglu_fp8_tall (records)", .arm = .fp8, .pair = true, .tall = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_fp8_tall == swiglu_fp8 bytes (records)", .arm = .fp8, .pair = true, .tall = true, .layout = .records, .check = .short },
    .{ .name = base ++ "default-off FP8: tf_mg_pre_gemm_bf16 (fp32 out) bytes untouched by an FP8 run", .f32_out = true, .check = .untouched },
    .{ .name = base ++ "default-off FP8: tf_mg_pre_gemm_bf16 (bf16 out) bytes untouched by an FP8 run", .check = .untouched },
    .{ .name = base ++ "default-off FP8: tf_mg_pre_swiglu_bf16 bytes untouched by an FP8 run", .pair = true, .check = .untouched },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (fp32 out): checkpoint layout == records bytes", .f32_out = true, .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16 (bf16 out): checkpoint layout == records bytes", .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16: checkpoint layout == records bytes", .pair = true, .check = .layouts },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall (checkpoint layout, fp32 out)", .tall = true, .f32_out = true },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall (records, bf16 out)", .tall = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16_tall (records)", .tall = true, .pair = true, .layout = .records },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall == gemm_bf16 bytes (records, fp32 out)", .tall = true, .layout = .records, .f32_out = true, .check = .short },
    .{ .name = base ++ "tf_mg_pre_gemm_bf16_tall == gemm_bf16 bytes (checkpoint layout, bf16 out)", .tall = true, .check = .short },
    .{ .name = base ++ "tf_mg_pre_swiglu_bf16_tall == swiglu_bf16 bytes (records)", .tall = true, .pair = true, .layout = .records, .check = .short },
    .{ .name = "control: mg_prefill gemm without its LDS barriers", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_unordered", .gate = .shapes } },
    .{ .name = "control: mg_prefill gemm without its last K step", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill gemm summed in bf16", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_bf16_sums", .gate = .sums } },
    .{ .name = "control: mg_prefill gemm storing NaN as 0", .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_drop_nan", .gate = .nonfinite } },
    .{ .name = "control: mg_prefill swiglu without its last K step", .pair = true, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill swiglu on the unrounded gate product", .pair = true, .bytes = true, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_unrounded", .gate = .shapes } },
    .{ .name = "control: mg_prefill FP8 gemm without its last K step", .arm = .fp8, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_fp8_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill exact gemm summing in bf16 after an FP8 run", .f32_out = true, .check = .untouched, .control = .{ .symbol = "tf_ctl_mg_pre_bf16_sums", .gate = .shapes } },
    .{ .name = "control: mg_prefill records gemm without its last K step", .check = .layouts, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill tall gemm without its last K step", .tall = true, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_tall_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill tall swiglu without its last K step", .tall = true, .pair = true, .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_tall_swiglu_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill tall FP8 swiglu without its last K step", .arm = .fp8, .tall = true, .pair = true, .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_tall_swiglu_fp8_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill 256-row baseline without its last K step", .tall = true, .layout = .records, .check = .short, .control = .{ .symbol = "tf_ctl_mg_pre_short_tail", .gate = .shapes } },
    .{ .name = base ++ "W4A8 INT8 tf_mg_pre_quant_i8_128 + tf_mg_pre_gemm_i8 (checkpoint layout, fp32 out)", .arm = .i8, .f32_out = true },
    .{ .name = base ++ "W4A8 INT8 tf_mg_pre_quant_i8_128 + tf_mg_pre_gemm_i8 (records, bf16 out)", .arm = .i8, .layout = .records },
    .{ .name = base ++ "W4A8 INT8 tf_mg_pre_quant_i8_128 + tf_mg_pre_swiglu_i8 (records)", .arm = .i8, .pair = true, .layout = .records },
    .{ .name = "control: mg_prefill I8 gemm without its last 128-K group", .arm = .i8, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill I8 swiglu without its last 128-K group", .arm = .i8, .pair = true, .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_i8_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill I8 gemm summed in bf16", .arm = .i8, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_bf16_sums", .gate = .sums } },
    .{ .name = "control: mg_prefill I8 gemm storing NaN as 0", .arm = .i8, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_drop_nan", .gate = .nonfinite } },
    .{ .name = base ++ "W4A8 INT8 w128 tf_mg_pre_quant_i8_128 + tf_mg_pre_gemm_i8_w128 (checkpoint layout, fp32 out)", .arm = .i8_w128, .f32_out = true },
    .{ .name = base ++ "W4A8 INT8 w128 tf_mg_pre_quant_i8_128 + tf_mg_pre_gemm_i8_w128 (records, bf16 out)", .arm = .i8_w128, .layout = .records },
    .{ .name = base ++ "W4A8 INT8 w128 tf_mg_pre_quant_i8_128 + tf_mg_pre_swiglu_i8_w128 (records)", .arm = .i8_w128, .pair = true, .layout = .records },
    .{ .name = "control: mg_prefill I8 w128 gemm without its last 128-K group", .arm = .i8_w128, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_w128_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill I8 w128 swiglu without its last 128-K group", .arm = .i8_w128, .pair = true, .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_i8_w128_short_tail", .gate = .shapes } },
    .{ .name = "control: mg_prefill I8 w128 gemm summed in bf16", .arm = .i8_w128, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_w128_bf16_sums", .gate = .sums } },
    .{ .name = "control: mg_prefill I8 w128 gemm storing NaN as 0", .arm = .i8_w128, .f32_out = true, .control = .{ .symbol = "tf_ctl_mg_pre_i8_w128_drop_nan", .gate = .nonfinite } },
};

const Q128Reg = struct {
    name: []const u8,
    layout: Layout = .native,
    control: ?struct { symbol: [:0]const u8, gate: g.Gate } = null,
};

const q128_regs = [_]Q128Reg{
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_swiglu_fp8_q128 (checkpoint layout) == swiglu_fp8_tall then quant_i8_128" },
    .{ .name = base ++ "opt-in FP8 tf_mg_pre_swiglu_fp8_q128 (records) == swiglu_fp8_tall then quant_i8_128", .layout = .records },
    .{ .name = "control: mg_prefill FP8 swiglu_q128 without its last K step", .layout = .records, .control = .{ .symbol = "tf_ctl_mg_pre_swiglu_fp8_q128_short_tail", .gate = .shapes } },
};

/// The `mg_prefill` contract entry (contract_families.zig): every registration, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.mg_prefill)]);
    defer mod.unload();
    const fns = try mg.Kernels.load(mod, hip.kernels.arch);
    if (!fns.gfx12) {
        std.debug.print("N/A  hip mg_prefill: not served off gfx12\n", .{});
        return .{};
    }
    var ops = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.ops)]);
    defer ops.unload();
    var ctl = try hip.Module.load(&r, &controls.bytes);
    defer ctl.unload();
    var cases: [registrations.len]Case = undefined;
    for (&cases, registrations) |*x, reg| x.* = .{ .rig = .{ .a = a, .r = &r, .s = s }, .fns = &fns, .reg = reg, .profile = profile, .arena = .init(a), .silu_mul = try ops.function("tf_silu_mul") };
    defer for (&cases) |*x| x.deinit();
    var q128_cases: [q128_regs.len]Q128Case = undefined;
    for (&q128_cases, q128_regs) |*x, reg| x.* = .{ .rig = .{ .a = a, .r = &r, .s = s }, .fns = &fns, .reg = reg, .profile = profile, .arena = .init(a) };
    defer for (&q128_cases) |*x| x.deinit();
    var list: [registrations.len + q128_regs.len]g.Kernel = undefined;
    for (&cases, list[0..registrations.len]) |*x, *k| {
        if (x.reg.control) |ct| x.planted = try ctl.function(ct.symbol);
        k.* = x.kernel();
    }
    for (&q128_cases, list[registrations.len..]) |*x, *k| {
        if (x.reg.control) |ct| x.planted = try ctl.function(ct.symbol);
        k.* = x.kernel();
    }
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x6d67, &t);
    return t;
}

fn depth(s: c.Shape) usize {
    return s.k;
}

// Served shapes cut for the float64 reference: q|k|v|gate as 512/128/128/512, o/down K, 1-row to 256-row tails.
const plain_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },   .{ .rows = 300, .n = 1280, .k = 256 }, .{ .rows = 1300, .n = 512, .k = 256 },
    .{ .rows = 77, .n = 384, .k = 512 },   .{ .rows = 64, .n = 256, .k = 6656 },  .{ .rows = 33, .n = 128, .k = 19968 },
    .{ .rows = 8192, .n = 128, .k = 256 }, .{ .rows = 1, .n = 256, .k = 6656 },   .{ .rows = 7, .n = 128, .k = 19968 },
};
const pair_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },  .{ .rows = 300, .n = 512, .k = 256 },  .{ .rows = 1300, .n = 256, .k = 256 },
    .{ .rows = 64, .n = 256, .k = 6656 }, .{ .rows = 33, .n = 128, .k = 19968 }, .{ .rows = 8192, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 6656 },
};
const bytes_served = [_]c.Shape{
    .{ .rows = 40, .n = 256, .k = 256 },  .{ .rows = 300, .n = 512, .k = 256 },  .{ .rows = 1300, .n = 256, .k = 256 },
    .{ .rows = 64, .n = 256, .k = 6656 }, .{ .rows = 33, .n = 256, .k = 19968 }, .{ .rows = 8192, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 6656 },
};

fn served(reg: Reg, profile: Profile) []const c.Shape {
    const all: []const c.Shape = if (reg.bytes) &bytes_served else if (reg.pair) &pair_served else &plain_served;
    return if (profile == .smoke or reg.control != null) all[0..2] else all;
}

fn spec(reg: Reg, profile: Profile) c.Spec {
    const is_i8 = reg.arm == .i8 or reg.arm == .i8_w128;
    const k_tile: c.Tile = if (reg.check != null) .{ .size = 512, .step = 256, .min = 256 } else switch (reg.layout) {
        .records => .{ .size = 512, .step = 256, .min = 256 },
        .native => if (is_i8) .{ .size = 256, .step = 128, .min = 128 } else .{ .size = 128, .step = 64, .min = 64 },
    };
    const n_unit: usize = if (reg.bytes) 256 else 128;
    return .{
        .name = reg.name,
        .accum = .f32,
        .depth = depth,
        // the global scale, and on FP8/I8 the activation and column scales
        .ops = if (reg.arm != .exact) 2 else 1,
        .out = if (reg.f32_out) .f32 else .bf16,
        .replaces = if (reg.check) |ch| switch (ch) {
            .untouched => "its re-run (after tf_mg_pre_quant_rows and the FP8 kernel on the same inputs)",
            .layouts => "its run (records layout)",
            .short => "tf_mg_pre_gemm_bf16 or tf_mg_pre_swiglu_bf16 (256-row blocks)",
        } else if (reg.bytes) "tf_mg_pre_gemm_bf16 (gate, up) then tf_silu_mul (bf16)" else null,
        .served = served(reg, profile),
        .tiles = .{ .{ .size = 256 }, .{ .size = n_unit, .step = n_unit, .min = n_unit }, k_tile },
    };
}

/// One registration's buffers and host side on one stream.
pub const Case = struct {
    rig: Rig,
    fns: *const mg.Kernels,
    reg: Reg,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    silu_mul: hip.Function,
    planted: ?hip.Function = null,
    host: ?ref.Host = null,
    args: mg.Args = undefined,
    x: u64 = 0,
    q: u64 = 0,
    sc: u64 = 0,
    rec_w: [4]u64 = @splat(0),

    pub fn deinit(t: *Case) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(t: *Case) g.Kernel {
        return .{ .spec = spec(t.reg, t.profile), .ctx = t, .vt = &vt, .control = if (t.reg.control) |ct| ct.gate else null };
    }

    fn mode(t: *const Case) mg.Mode {
        return .{ .pair = t.reg.pair, .fp8 = t.reg.arm == .fp8, .i8 = t.reg.arm == .i8 or t.reg.arm == .i8_w128, .w128 = t.reg.arm == .i8_w128, .tall = t.reg.tall };
    }

    pub fn prepare(t: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const is_i8 = t.reg.arm == .i8 or t.reg.arm == .i8_w128;
        const step: usize = if (t.reg.layout == .records or t.reg.check != null) 256 else if (is_i8) 128 else if (t.reg.arm == .fp8) 64 else 32;
        const unit: usize = if (t.reg.bytes) 256 else 128;
        if (shape.rows == 0 or shape.n == 0 or shape.n % unit != 0 or shape.k == 0 or shape.k % step != 0) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.host = try ref.build(a, shape, t.reg.arm, t.reg.pair, fill, seed);
        const h = &t.host.?;
        const rows, const k = .{ shape.rows, shape.k };
        t.x = try t.rig.input(std.mem.sliceAsBytes(h.x));
        var args: mg.Args = .{ .x = t.x, .seg = undefined, .ldx = @intCast(k), .m = @intCast(rows), .n = @intCast(shape.n), .k = @intCast(k), .nseg = @intCast(h.w.len), .y_f32 = @intFromBool(t.reg.f32_out), .rec = @intFromBool(t.reg.layout == .records) };
        @memset(&args.seg, .{ .w = 0, .y = 0, .s2 = 0, .ldy = 0, .n0 = 0, .n = 0 });
        var n0: usize = 0;
        for (h.w, args.seg[0..h.w.len]) |w, *sg| {
            const codes = if (t.reg.layout == .records) try ref.records(a, w, k) else w.codes;
            sg.* = .{ .w = try t.rig.input(codes), .s2 = w.s2, .y = 0, .ldy = @intCast(w.n), .n0 = if (t.reg.pair) 0 else @intCast(n0), .n = @intCast(w.n) };
            if (t.reg.layout == .native) sg.s = try t.rig.input(w.scales);
            if (t.reg.arm != .exact) sg.c = try t.rig.input(std.mem.sliceAsBytes(w.fold));
            if (t.reg.check == .untouched) sg.c = try t.rig.input(std.mem.sliceAsBytes(try ref.folds(a, w, k)));
            n0 += w.n;
        }
        if (t.reg.check == .layouts) for (h.w, t.rec_w[0..h.w.len]) |w, *rw| {
            rw.* = try t.rig.input(try ref.records(a, w, k));
        };
        const elem: usize = if (t.reg.f32_out) 4 else 2;
        if (t.reg.pair) {
            args.seg[0].y = try t.rig.output(rows * h.w[0].n * 2);
        } else for (h.w, args.seg[0..h.w.len]) |w, *sg| {
            sg.y = try t.rig.output(rows * w.n * elem);
        }
        if (t.reg.arm != .exact or t.reg.check == .untouched) {
            t.q = try t.rig.scratch(rows * k);
            const sc_bytes = if (is_i8) (k / 128) * rows * 4 else rows * 4;
            t.sc = try t.rig.scratch(sc_bytes);
        }
        if (t.reg.arm != .exact) {
            args.x = t.q;
            args.xsc = t.sc;
        }
        t.args = args;
        return true;
    }

    pub fn run(t: *Case) !void {
        const h = t.rig.s.handle;
        const fns = t.fns;
        const a = t.args;
        if (t.reg.arm == .fp8) try fns.quantRows(t.rig.r, t.x, a.ldx, a.m, a.k, t.q, t.sc, h);
        if (t.reg.arm == .i8 or t.reg.arm == .i8_w128) try fns.quantI8_128(t.rig.r, t.x, a.ldx, a.m, a.k, t.q, t.sc, h);
        const served_f = fns.function(t.mode());
        // a byte check's control is planted in its baseline run (again)
        const f = if (t.reg.check != null) served_f else t.planted orelse served_f;
        try fns.with(t.rig.r, f, a, t.mode(), h);
        try t.rig.s.synchronize();
    }

    pub fn count(t: *Case) usize {
        return t.host.?.count();
    }

    pub fn reference(t: *Case, want: []f64, mag: []f64) !void {
        try ref.outputs(&t.host.?, t.arena.allocator(), want, mag, null);
    }

    pub fn simulate(t: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        _ = order; // each output sums one chain in k order
        try ref.outputs(&t.host.?, t.arena.allocator(), out, null, acc);
    }

    /// SwiGLU's allowance from its rounding points (contract_mg_prefill_ref.pairAllow); the plain products' the spec's.
    pub fn bounds(t: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const h = &t.host.?;
        const sp = spec(t.reg, t.profile);
        for (allow, want, mag, 0..) |*l, w, m, o| l.* = if (h.pair) ref.pairAllow(h, o, w) else if (h.fill == .stress) c.boundExact(sp, w) else c.bound(sp, h.shape, w, m);
    }

    /// gemm_bf16 on gate and up, then tf_silu_mul; a control's once the served kernel gives those bytes too.
    pub fn replaced(t: *Case) ![]const u8 {
        if (t.reg.check) |ch| return t.again(ch);
        const h = t.rig.s.handle;
        const f = t.host.?.w[0].n;
        const rows: usize = @intCast(t.args.m);
        var a = t.args;
        a.seg[1].n0 = @intCast(f);
        a.seg[0].y = try t.rig.scratch(rows * f * 2);
        a.seg[1].y = try t.rig.scratch(rows * f * 2);
        try t.fns.gemm(t.rig.r, a, h);
        const out = try t.rig.scratch(rows * f * 2);
        var args: hip.launch.Args = .{};
        try args.add(a.seg[0].y);
        try args.add(a.seg[1].y);
        try args.add(out);
        try args.add(@as(c_int, 2));
        try args.add(@as(c_longlong, @intCast(rows * f)));
        const blocks: u32 = @intCast((rows * f + 255) / 256);
        try hip.launch.launch(t.silu_mul, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, t.rig.s, &args);
        const want = try t.arena.allocator().dupe(u8, try t.rig.bytes(out, rows * f * 2));
        if (t.planted == null) return want;
        var plain = t.args;
        plain.seg[0].y = try t.rig.scratch(want.len);
        try t.fns.swiglu(t.rig.r, plain, h);
        if (!std.mem.eql(u8, want, try t.rig.bytes(plain.seg[0].y, want.len))) return error.ServedDiffersFromBaseline;
        return want;
    }

    /// The exact kernel's bytes again: after the opt-in FP8 path on the same inputs, or on the records layout.
    fn again(t: *Case, check: Check) ![]const u8 {
        const h = t.rig.s.handle;
        const fns = t.fns;
        var a = t.args;
        const nseg: usize = @intCast(a.nseg);
        switch (check) {
            .untouched => {
                try fns.quantRows(t.rig.r, t.x, a.ldx, a.m, a.k, t.q, t.sc, h);
                var a8 = a;
                a8.x = t.q;
                a8.xsc = t.sc;
                try t.scratchOutputs(&a8);
                const m8: mg.Mode = .{ .pair = t.reg.pair, .fp8 = true };
                try fns.with(t.rig.r, fns.function(m8), a8, m8, h);
            },
            .layouts => {
                a.rec = 1;
                for (a.seg[0..nseg], t.rec_w[0..nseg]) |*sg, w| sg.* = .{ .w = w, .s2 = sg.s2, .y = 0, .ldy = sg.ldy, .n0 = sg.n0, .n = sg.n };
            },
            .short => {
                if (t.reg.arm == .fp8) try fns.quantRows(t.rig.r, t.x, a.ldx, a.m, a.k, t.q, t.sc, h);
            },
        }
        var base_mode = t.mode();
        if (check == .short) base_mode.tall = false;
        try t.scratchOutputs(&a);
        try fns.with(t.rig.r, t.planted orelse fns.function(base_mode), a, base_mode, h);
        var out: std.ArrayList(u8) = .empty;
        for (a.seg[0..if (t.reg.pair) 1 else nseg]) |sg| try out.appendSlice(t.arena.allocator(), try t.rig.bytes(sg.y, t.outLen(sg)));
        return out.items;
    }

    fn outLen(t: *const Case, sg: mg.Seg) usize {
        const elem: usize = if (t.reg.f32_out) 4 else 2;
        return @as(usize, @intCast(t.args.m)) * @as(usize, @intCast(sg.n)) * elem;
    }

    fn scratchOutputs(t: *Case, a: *mg.Args) !void {
        for (a.seg[0..if (t.reg.pair) 1 else @as(usize, @intCast(a.nseg))]) |*sg| sg.y = try t.rig.scratch(t.outLen(sg.*));
    }
};

/// Fused FP8 SwiGLU + G=128 INT8 quantizer under the replacement contract: bit-equal to swiglu_fp8_tall then quant_i8_128.
const Q128Case = struct {
    const vt = g.hooks(Q128Case);
    rig: Rig,
    fns: *const mg.Kernels,
    reg: Q128Reg,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    planted: ?hip.Function = null,
    host: ?ref.Host = null,
    args: mg.Args = undefined,
    x: u64 = 0,
    q: u64 = 0,
    sc: u64 = 0,
    want: []const u8 = &.{},

    pub fn deinit(t: *Q128Case) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    fn q128Spec(reg: Q128Reg, profile: Profile) c.Spec {
        const k_tile: c.Tile = switch (reg.layout) {
            .records => .{ .size = 512, .step = 256, .min = 256 },
            .native => .{ .size = 128, .step = 64, .min = 64 },
        };
        return .{
            .name = reg.name,
            .replaces = "tf_mg_pre_swiglu_fp8_tall then tf_mg_pre_quant_i8_128",
            .nan = .{ .stated = "byte-identical to tf_mg_pre_swiglu_fp8_tall then tf_mg_pre_quant_i8_128" },
            .accum = .none,
            .depth = depth,
            .out = .bf16,
            .served = if (profile == .smoke or reg.control != null) bytes_served[0..2] else &bytes_served,
            .tiles = .{ .{ .size = 512 }, .{ .size = 256, .step = 256, .min = 256 }, k_tile },
        };
    }

    pub fn kernel(t: *Q128Case) g.Kernel {
        return .{ .spec = q128Spec(t.reg, t.profile), .ctx = t, .vt = &vt, .control = if (t.reg.control) |ct| ct.gate else null };
    }

    pub fn count(t: *Q128Case) usize {
        return t.host.?.count();
    }

    pub fn prepare(t: *Q128Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const step: usize = if (t.reg.layout == .records) 256 else 64;
        if (shape.rows == 0 or shape.n < 256 or shape.n % 256 != 0 or shape.k == 0 or shape.k % step != 0) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.host = try ref.build(a, shape, .fp8, true, fill, seed);
        const h = &t.host.?;
        const rows, const k, const half = .{ shape.rows, shape.k, h.w[0].n };
        t.x = try t.rig.input(std.mem.sliceAsBytes(h.x));
        var args: mg.Args = .{ .x = 0, .seg = undefined, .ldx = @intCast(k), .m = @intCast(rows), .n = @intCast(shape.n), .k = @intCast(k), .nseg = 2, .y_f32 = 0, .rec = @intFromBool(t.reg.layout == .records) };
        @memset(&args.seg, .{ .w = 0, .y = 0, .s2 = 0, .ldy = 0, .n0 = 0, .n = 0 });
        for (h.w, args.seg[0..2]) |w, *sg| {
            const codes = if (t.reg.layout == .records) try ref.records(a, w, k) else w.codes;
            sg.* = .{ .w = try t.rig.input(codes), .s2 = w.s2, .y = 0, .ldy = @intCast(half), .n0 = 0, .n = @intCast(half) };
            if (t.reg.layout == .native) sg.s = try t.rig.input(w.scales);
            sg.c = try t.rig.input(std.mem.sliceAsBytes(w.fold));
        }
        const q_out_bytes = rows * half;
        const xsc_out_bytes = (half / 128) * rows * 4;
        args.seg[0].y = try t.rig.output(q_out_bytes);
        args.seg[1].y = try t.rig.output(xsc_out_bytes);
        t.q = try t.rig.scratch(rows * k);
        t.sc = try t.rig.scratch(rows * 4);
        args.x = t.q;
        args.xsc = t.sc;
        t.args = args;

        // Baseline: quantRows -> swigluFp8Tall -> quantI8_128
        const st = t.rig.s.handle;
        const act_bf16 = try t.rig.scratch(rows * half * 2);
        const ref_q = try t.rig.scratch(q_out_bytes);
        const ref_xsc = try t.rig.scratch(xsc_out_bytes);
        try t.fns.quantRows(t.rig.r, t.x, args.ldx, args.m, args.k, t.q, t.sc, st);
        var tall_args = args;
        tall_args.seg[0].y = act_bf16;
        tall_args.seg[1].y = 0;
        try t.fns.swigluFp8Tall(t.rig.r, tall_args, st);
        try t.fns.quantI8_128(t.rig.r, act_bf16, @intCast(half), args.m, @intCast(half), ref_q, ref_xsc, st);
        var all: std.ArrayList(u8) = .empty;
        try all.appendSlice(a, try t.rig.bytes(ref_q, q_out_bytes));
        try all.appendSlice(a, try t.rig.bytes(ref_xsc, xsc_out_bytes));
        t.want = all.items;
        return true;
    }

    pub fn run(t: *Q128Case) !void {
        const st = t.rig.s.handle;
        try t.fns.quantRows(t.rig.r, t.x, t.args.ldx, t.args.m, t.args.k, t.q, t.sc, st);
        const f = t.planted orelse t.fns.swiglu_fp8_q128;
        try t.fns.with(t.rig.r, f, t.args, .{ .pair = true, .fp8 = true, .q128 = true }, st);
        try t.rig.s.synchronize();
    }

    pub fn replaced(t: *Q128Case) ![]const u8 {
        return t.want;
    }

    pub fn check(t: *Q128Case, _: g.Gate) !?[]const u8 {
        const got = try t.rig.outputBytes();
        if (!std.mem.eql(u8, got, t.want)) return "fused swiglu_fp8_q128 bytes differ from swiglu_fp8_tall then quant_i8_128";
        return null;
    }

    pub fn reference(_: *Q128Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};
