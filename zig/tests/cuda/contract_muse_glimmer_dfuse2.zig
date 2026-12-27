//! Kernel contracts for M8d drafter fused quant2 kernels (conv_quant2, conv_add_norm_quant2, tail_dual_norm_quant2).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn noSums(_: c.Shape) usize {
    return 0;
}
fn int(v: usize) c_int {
    return @intCast(v);
}
fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

fn fillBf16(rng: std.Random, buf: []u16, scale: f32) void {
    for (buf) |*x| x.* = c.toBf16(rng.floatNorm(f32) * scale);
}

pub const Fuse2Kind = enum { conv, conv_an, tail };
const f2_served = [_]c.Shape{ .{ .rows = 16, .n = 6656, .k = 1 }, .{ .rows = 24, .n = 6656, .k = 1 } };
const tail2_served = [_]c.Shape{ .{ .rows = 1, .n = 6656, .k = 1 }, .{ .rows = 2, .n = 6656, .k = 1 } };
const f2_rule = "bit-equal outputs, codes, sf, inv to unfused conv/add_norm/rms + tf_mg4_quant_row2; NaN propagates";

fn checkQuant2(rig: *rig_.Rig, rows: usize, width: usize, got_c: []const u8, got_s: []const u8, got_i: []const u8, rc_d: u64, rs_d: u64, ri_d: u64, nans: *usize, msg: []u8) !?[]const u8 {
    const gpa = rig.gpu.gpa;
    const pk = 2 * width;
    const ref_c = try gpa.dupe(u8, try rig.bytes(rc_d, got_c.len));
    defer gpa.free(ref_c);
    const ref_s = try gpa.dupe(u8, try rig.bytes(rs_d, got_s.len));
    defer gpa.free(ref_s);
    const ref_i = try gpa.dupe(u8, try rig.bytes(ri_d, got_i.len));
    defer gpa.free(ref_i);
    for (0..rows) |r| {
        const gi = std.mem.bytesToValue(f32, got_i[r * 4 ..][0..4]);
        const ri = std.mem.bytesToValue(f32, ref_i[r * 4 ..][0..4]);
        if (std.math.isNan(gi)) nans.* += 1;
        if (!((std.math.isNan(gi) and std.math.isNan(ri)) or @as(u32, @bitCast(gi)) == @as(u32, @bitCast(ri)))) {
            return try std.fmt.bufPrint(msg, "row {d} inv 0x{x:0>8} vs 0x{x:0>8}", .{ r, @as(u32, @bitCast(gi)), @as(u32, @bitCast(ri)) });
        }
        for (0..pk / 16) |blk| {
            const co = quant.codeAt(r, blk, pk);
            const so = quant.scaleAt(r, blk, pk);
            if (got_s[so] == 0x7f) nans.* += 1;
            if (got_s[so] != ref_s[so] or !std.mem.eql(u8, got_c[co..][0..8], ref_c[co..][0..8])) {
                return try std.fmt.bufPrint(msg, "row {d} blk {d}: sf {x:0>2} vs {x:0>2}", .{ r, blk, got_s[so], ref_s[so] });
            }
        }
    }
    return null;
}

pub const DraftFuse2Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    ref_conv_f: cuda.Function,
    ref_an_f: cuda.Function,
    ref_rms_f: cuda.Function,
    ref_q2_f: cuda.Function,
    kind: Fuse2Kind,
    control: bool = false,
    shape: c.Shape = undefined,
    eps: f32 = 1e-5,
    r_init: []u16 = &.{},
    dev_r: u64 = 0,
    dev_y: u64 = 0,
    dev_d: u64 = 0,
    dev_base: u64 = 0,
    dev_ws: u64 = 0,
    dev_wh: u64 = 0,
    dev_extra: u64 = 0,
    dev_codes: u64 = 0,
    dev_sf: u64 = 0,
    dev_inv: u64 = 0,
    dev_ref_r: u64 = 0,
    dev_ref_yc: u64 = 0,
    dev_ref_x: u64 = 0,
    dev_ref_yh: u64 = 0,
    dev_ref_extra: u64 = 0,
    dev_ref_head: u64 = 0,
    dev_ref_c: u64 = 0,
    dev_ref_s: u64 = 0,
    dev_ref_i: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(DraftFuse2Case);

    pub fn kernel(self: *DraftFuse2Case) g.Kernel {
        const names = [3][2][]const u8{
            .{ "cuda muse_glimmer tf_mg4_draft_conv_quant2 (fused conv + quant_row2)", "control: muse_glimmer tf_mg4_draft_conv_quant2 wrong side" },
            .{ "cuda muse_glimmer tf_mg4_draft_conv_add_norm_quant2 (fused conv + add_norm + quant_row2)", "control: muse_glimmer tf_mg4_draft_conv_add_norm_quant2 wrong eps" },
            .{ "cuda muse_glimmer tf_mg4_draft_tail_dual_norm_quant2 (fused tail dual norm + pack + quant_row2)", "control: muse_glimmer tf_mg4_draft_tail_dual_norm_quant2 wrong eps" },
        };
        return .{
            .spec = .{
                .name = names[@backingInt(self.kind)][@intFromBool(self.control)],
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = f2_rule },
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 2048, .step = 64, .min = 64 }, .{} },
                .served = if (self.kind == .tail) &tail2_served else &f2_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *DraftFuse2Case) void {
        if (self.r_init.len > 0) self.rig.gpu.gpa.free(self.r_init);
        self.rig.deinit();
    }

    fn inRows(self: *const DraftFuse2Case) usize {
        return if (self.kind == .tail) self.shape.rows * 16 else self.shape.rows;
    }
    fn qRows(self: *const DraftFuse2Case) usize {
        return if (self.kind == .tail) self.shape.rows * 15 else self.shape.rows;
    }
    fn rOutBytes(self: *const DraftFuse2Case) usize {
        return if (self.kind == .conv_an) self.inRows() * self.shape.n * 2 else 0;
    }
    fn extraBytes(self: *const DraftFuse2Case) usize {
        return if (self.kind == .conv) 0 else self.qRows() * self.shape.n * 2;
    }
    fn outSizes(self: *const DraftFuse2Case) [5]usize {
        const m = self.qRows();
        const p = quant.padRows(m);
        return .{ self.rOutBytes(), self.extraBytes(), p * self.shape.n, p * self.shape.n / 8, m * 4 };
    }
    pub fn count(self: *const DraftFuse2Case) usize {
        const sz = self.outSizes();
        return sz[0] + sz[1] + sz[2] + sz[3] + sz[4];
    }
    pub fn reference(_: *DraftFuse2Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *DraftFuse2Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or (self.kind == .tail and shape.rows > 8) or shape.n < 64 or shape.n % 64 != 0 or shape.n > 8192) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        if (self.r_init.len > 0) {
            a.free(self.r_init);
            self.r_init = &.{};
        }
        self.shape = shape;
        const rows = self.inRows();
        const groups = shape.n / 16;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.r_init = try a.alloc(u16, rows * shape.n);
        const y = try a.alloc(u16, rows * shape.n);
        defer a.free(y);
        const d = try a.alloc(u16, rows * 2 * 2 * groups);
        defer a.free(d);
        const base = try a.alloc(u16, 2 * 2 * shape.n);
        defer a.free(base);
        const ws = try a.alloc(u16, shape.n);
        defer a.free(ws);
        const wh = try a.alloc(f32, shape.n);
        defer a.free(wh);
        const sc: f32 = if (fill == .stress) 64.0 else 1.0;
        fillBf16(rng, self.r_init, sc);
        fillBf16(rng, y, sc);
        fillBf16(rng, d, 0.5);
        fillBf16(rng, base, 0.5);
        for (ws, wh) |*v, *f| {
            const wv = 0.5 + rng.float(f32);
            v.* = c.toBf16(wv);
            f.* = c.fromBf16(v.*) * 0.75;
        }
        if (fill == .nonfinite) {
            if (rows > 1) self.r_init[shape.n] = c.toBf16(std.math.nan(f32)) else self.r_init[0] = c.toBf16(std.math.nan(f32));
            y[0] = c.toBf16(std.math.nan(f32));
        }
        if (self.kind != .conv_an) self.dev_r = try self.rig.input(std.mem.sliceAsBytes(self.r_init));
        self.dev_y = try self.rig.input(std.mem.sliceAsBytes(y));
        self.dev_d = try self.rig.input(std.mem.sliceAsBytes(d));
        self.dev_base = try self.rig.input(std.mem.sliceAsBytes(base));
        self.dev_ws = try self.rig.input(std.mem.sliceAsBytes(ws));
        self.dev_wh = try self.rig.input(std.mem.sliceAsBytes(wh));
        const sz = self.outSizes();
        const full_rb = rows * shape.n * 2;
        if (sz[0] > 0) self.dev_r = try self.rig.output(sz[0]);
        if (sz[1] > 0) self.dev_extra = try self.rig.output(sz[1]);
        self.dev_codes = try self.rig.output(sz[2]);
        self.dev_sf = try self.rig.output(sz[3]);
        self.dev_inv = try self.rig.output(sz[4]);
        self.dev_ref_r = try self.rig.scratch(full_rb);
        self.dev_ref_yc = try self.rig.scratch(full_rb);
        self.dev_ref_x = try self.rig.scratch(full_rb);
        self.dev_ref_yh = try self.rig.scratch(full_rb);
        if (sz[1] > 0) self.dev_ref_extra = try self.rig.scratch(sz[1]);
        self.dev_ref_head = try self.rig.scratch(self.qRows() * shape.n * 2);
        self.dev_ref_c = try self.rig.scratch(sz[2]);
        self.dev_ref_s = try self.rig.scratch(sz[3]);
        self.dev_ref_i = try self.rig.scratch(sz[4]);
        return true;
    }

    pub fn run(self: *DraftFuse2Case) !void {
        if (self.kind == .conv_an) {
            const rb = std.mem.sliceAsBytes(self.r_init);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev_r, .len = rb.len }).upload(0, rb);
        }
        const x = self.shape;
        var a: cuda.Args = .{};
        switch (self.kind) {
            .conv => {
                for ([_]u64{ self.dev_y, self.dev_d, self.dev_base }) |p| a.add(p);
                const side: usize = if (self.control) 1 else 0;
                for ([_]usize{ x.rows, x.n, 16, x.n / 16, side, 2 }) |v| a.add(int(v));
                for ([_]u64{ self.dev_codes, self.dev_sf, self.dev_inv }) |p| a.add(p);
            },
            .conv_an => {
                for ([_]u64{ self.dev_r, self.dev_y, self.dev_d, self.dev_base, self.dev_ws, self.dev_extra }) |p| a.add(p);
                for ([_]usize{ x.rows, x.n, 16, x.n / 16, 0, 2 }) |v| a.add(int(v));
                a.add(if (self.control) @as(f32, 0.25) else self.eps);
                for ([_]u64{ self.dev_codes, self.dev_sf, self.dev_inv }) |p| a.add(p);
            },
            .tail => {
                for ([_]u64{ self.dev_r, self.dev_y, self.dev_d, self.dev_base, self.dev_ws, self.dev_wh, self.dev_extra }) |p| a.add(p);
                for ([_]usize{ x.rows, x.n, 16, x.n / 16, 1, 2 }) |v| a.add(int(v));
                a.add(if (self.control) @as(f32, 0.25) else self.eps);
                for ([_]u64{ self.dev_codes, self.dev_sf, self.dev_inv }) |p| a.add(p);
            },
        }
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.qRows()) }, .block = .{ .x = 256 }, .shared = @intCast(x.n * 2) }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *DraftFuse2Case, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const rows = self.inRows();
        const side: usize = if (self.kind == .tail) 1 else 0;
        var ca: cuda.Args = .{};
        for ([_]u64{ self.dev_y, self.dev_d, self.dev_base, self.dev_ref_yc }) |p| ca.add(p);
        for ([_]usize{ rows, x.n, 16, x.n / 16, side, 2 }) |v| ca.add(int(v));
        try cuda.launch.launch(self.ref_conv_f, .{ .grid = .{ .x = ceil(x.n / 8, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &ca);
        var q_in = self.dev_ref_yc;
        if (self.kind != .conv) {
            const rb = std.mem.sliceAsBytes(self.r_init);
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev_ref_r, .len = rb.len }).upload(0, rb);
            const an_out = if (self.kind == .conv_an) self.dev_ref_extra else self.dev_ref_x;
            var na: cuda.Args = .{};
            for ([_]u64{ self.dev_ref_r, self.dev_ref_yc, self.dev_ws, an_out }) |p| na.add(p);
            for ([_]usize{ rows, x.n }) |v| na.add(int(v));
            na.add(self.eps);
            try cuda.launch.launch(self.ref_an_f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &na);
            q_in = an_out;
        }
        if (self.kind == .tail) {
            var ra: cuda.Args = .{};
            for ([_]u64{ self.dev_ref_r, self.dev_wh, self.dev_ref_yh }) |p| ra.add(p);
            ra.add(int(x.n));
            ra.add(self.eps);
            try cuda.launch.launch(self.ref_rms_f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.rig.s, &ra);
            const hb = x.n * 2;
            const cp_s: cuda.abi.Memcpy2D = .{ .src = self.dev_ref_x + hb, .src_pitch = 16 * hb, .dst = self.dev_ref_extra, .dst_pitch = 15 * hb, .width = 15 * hb, .height = x.rows };
            const cp_h: cuda.abi.Memcpy2D = .{ .src = self.dev_ref_yh + hb, .src_pitch = 16 * hb, .dst = self.dev_ref_head, .dst_pitch = 15 * hb, .width = 15 * hb, .height = x.rows };
            try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpy2DAsync_v2(&cp_s, self.rig.s.handle), "cuMemcpy2DAsync");
            try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpy2DAsync_v2(&cp_h, self.rig.s.handle), "cuMemcpy2DAsync");
            q_in = self.dev_ref_head;
        }
        var qa: cuda.Args = .{};
        qa.add(q_in);
        qa.add(int(x.n));
        qa.add(int(x.n));
        for ([_]u64{ self.dev_ref_c, self.dev_ref_s, self.dev_ref_i }) |p| qa.add(p);
        try cuda.launch.launch(self.ref_q2_f, .{ .grid = .{ .x = @intCast(self.qRows()) }, .block = .{ .x = 256 } }, self.rig.s, &qa);
        try self.rig.s.synchronize();
        const sz = self.outSizes();
        const gpa = self.rig.gpu.gpa;
        const got = try gpa.dupe(u8, try self.rig.outputBytes());
        defer gpa.free(got);
        var nans: usize = 0;
        var off: usize = 0;
        if (sz[0] > 0) {
            const ref_r = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_r, sz[0]));
            defer gpa.free(ref_r);
            if (std.mem.indexOfDiff(u8, got[0..sz[0]], ref_r)) |pos| return try std.fmt.bufPrint(&self.msg, "r byte {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ pos, got[pos], ref_r[pos] });
            for (std.mem.bytesAsSlice(u16, got[0..sz[0]])) |h| if (std.math.isNan(c.fromBf16(h))) {
                nans += 1;
            };
            off += sz[0];
        }
        if (sz[1] > 0) {
            const ref_e = try gpa.dupe(u8, try self.rig.bytes(self.dev_ref_extra, sz[1]));
            defer gpa.free(ref_e);
            if (std.mem.indexOfDiff(u8, got[off..][0..sz[1]], ref_e)) |pos| return try std.fmt.bufPrint(&self.msg, "extra byte {d}: 0x{x:0>2} vs 0x{x:0>2}", .{ pos, got[off + pos], ref_e[pos] });
            for (std.mem.bytesAsSlice(u16, got[off..][0..sz[1]])) |h| if (std.math.isNan(c.fromBf16(h))) {
                nans += 1;
            };
            off += sz[1];
        }
        if (try checkQuant2(&self.rig, self.qRows(), x.n, got[off..][0..sz[2]], got[off + sz[2] ..][0..sz[3]], got[off + sz[2] + sz[3] ..][0..sz[4]], self.dev_ref_c, self.dev_ref_s, self.dev_ref_i, &nans, &self.msg)) |e| return e;
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no NaN propagated", .{});
        return null;
    }
};

pub const Set = struct {
    mod_w4: ?cuda.Module = null,
    mod_dr: ?cuda.Module = null,
    mod_rcd: ?cuda.Module = null,
    mod_nrm: ?cuda.Module = null,
    f2: [6]DraftFuse2Case = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: tc.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_w4 = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_w4a4);
        self.mod_dr = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_draft);
        self.mod_rcd = try cuda.Module.load(gpu.d, cuda.kernels.ricursive_dflash2);
        self.mod_nrm = try cuda.Module.load(gpu.d, cuda.kernels.norms);
        const m = &self.mod_w4.?;
        const f_q2 = try m.function("tf_mg4_quant_row2");
        const f_conv = try self.mod_dr.?.function("tf_mg_draft_conv_vec8");
        const f_an = try self.mod_rcd.?.function("tf_rcd_add_norm");
        const f_rms = try self.mod_nrm.?.function("tf_rms_rows_bf16");
        const f2_fns = [3]cuda.Function{
            try m.function("tf_mg4_draft_conv_quant2"),
            try m.function("tf_mg4_draft_conv_add_norm_quant2"),
            try m.function("tf_mg4_draft_tail_dual_norm_quant2"),
        };
        for (0..6) |i| {
            const k: Fuse2Kind = @fromBackingInt(@intCast(i / 2));
            self.f2[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f2_fns[i / 2], .ref_conv_f = f_conv, .ref_an_f = f_an, .ref_rms_f = f_rms, .ref_q2_f = f_q2, .kind = k, .control = i % 2 == 1 };
            try kernels.append(gpu.gpa, self.f2[i].kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.f2) |*x| x.deinit();
        }
        if (self.mod_nrm) |*m| m.unload();
        if (self.mod_rcd) |*m| m.unload();
        if (self.mod_dr) |*m| m.unload();
        if (self.mod_w4) |*m| m.unload();
    }
};
