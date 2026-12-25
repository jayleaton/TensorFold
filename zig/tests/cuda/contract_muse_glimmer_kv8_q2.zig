//! Bit-exact contracts for fused FP8 WHT prefill attention with direct two-term NVFP4 epilogue (sm_12xa) + controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const fp8_ref = @import("contract_muse_glimmer_kv8_fp8_ref.zig");
const quant = @import("contract_muse_glimmer_quant.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const head_dim = fp8_ref.head_dim;
const q_heads = fp8_ref.q_heads;
const kv_heads = fp8_ref.kv_heads;
const q_width = fp8_ref.q_width;
const kv_width = fp8_ref.kv_width;
const page_tokens = fp8_ref.page_tokens;
const gate_ld = fp8_ref.gate_ld;
const attn_scale = fp8_ref.attn_scale;
const pattn_fp8_smem = fp8_ref.pattn_fp8_smem;
const fp8_layer_page_bytes = fp8_ref.fp8_layer_page_bytes;
const wattn_bk: usize = 64;
const wattn_smem: u32 = 4 * 512 * 16 + 32;
const test_win: usize = 512;
const test_ring: usize = 768;

fn packE4m3NanSafe(x: f32) u8 {
    return if (std.math.isFinite(x)) fp8_ref.packE4m3(x) else 0x7f;
}

fn wht128F32(v: *[head_dim]f32) void {
    var s: usize = 1;
    while (s < head_dim) : (s <<= 1) {
        var i: usize = 0;
        while (i < head_dim) : (i += 2 * s) {
            for (0..s) |j| {
                const a = v[i + j];
                const b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
    const sc: f32 = @floatCast(1.0 / @sqrt(@as(f64, head_dim)));
    for (v) |*x| x.* *= sc;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

fn checkQ2Rows(
    y_raw: []const u16,
    got: []const u8,
    rows: usize,
    g_out: f32,
    at: g.Gate,
    msg: []u8,
) !?[]const u8 {
    const p = quant.padRows(rows);
    const code_bytes = p * q_width;
    const codes = got[0..code_bytes];
    const scales = got[code_bytes..];
    var nans: usize = 0;
    const nb = q_width / 16;
    for (0..rows) |r| {
        for (0..nb) |blk| {
            var f: [16]f32 = undefined;
            for (0..16) |j| f[j] = @floatCast(c.fromBf16(y_raw[r * q_width + blk * 16 + j]));
            const blks = [2]usize{ (blk >> 2) * 8 + (blk & 3), (blk >> 2) * 8 + (blk & 3) + 4 };
            for (blks, 0..) |b_idx, term| {
                var w: [8]u8 = undefined;
                const sf = quant.block4f(&f, g_out, term == 0, &w);
                nans += @intFromBool(sf == 0x7f);
                const c_got = codes[quant.codeAt(r, b_idx, 2 * q_width)..][0..8];
                const s_got = scales[quant.scaleAt(r, b_idx, 2 * q_width)];
                if (s_got != sf or !std.mem.eql(u8, c_got, &w)) {
                    return try std.fmt.bufPrint(msg, "row {d} block {d} term {d}: scale {x}/{x} codes mismatch", .{ r, blk, term, s_got, sf });
                }
            }
        }
    }
    if (at == .nonfinite and nans == 0) {
        return try std.fmt.bufPrint(msg, "no scale byte is 0x7f: gate-4 NaN plant did not reach output", .{});
    }
    return null;
}

/// Bit-exact contract: `tf_mg_pattn_gqa_128_fp8_wht_gate_q2` vs unfused `_gate` + host two-term static quant.
pub const PattnFp8Q2 = struct {
    rig: rig_.Rig,
    fn_q2: cuda.Function,
    fn_base: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    g_out: f32 = 64.0,
    dev: [5]u64 = @splat(0),
    out_dev: [2]u64 = @splat(0),
    base_y: u64 = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(PattnFp8Q2);
    const served = [_]c.Shape{
        .{ .rows = 32, .n = q_heads, .k = 0 },
        .{ .rows = 65, .n = q_heads, .k = 513 },
    };

    pub fn kernel(self: *PattnFp8Q2) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8_q2 tf_mg_pattn_gqa_128_fp8_wht_gate_q2 wrong scale" else "cuda muse_glimmer_kv8_q2 tf_mg_pattn_gqa_128_fp8_wht_gate_q2",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "NaN Q/K/V yields scale 0x7f matching unfused pattn_gate + block4f bytes" },
                .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 128 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *PattnFp8Q2) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    fn sizes(self: *const PattnFp8Q2) [2]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ p * q_width, p * q_width / 8 };
    }

    pub fn count(self: *const PattnFp8Q2) usize {
        const sz = self.sizes();
        return sz[0] + sz[1];
    }

    pub fn reference(_: *PattnFp8Q2, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *PattnFp8Q2, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 129 or shape.n != q_heads or shape.k + shape.rows > 1536) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const total = shape.k + rows;
        const q = try a.alloc(u16, rows * q_width);
        const gate = try a.alloc(u16, rows * gate_ld);
        const kc = try a.alloc(u8, total * kv_width);
        const vc = try a.alloc(u8, total * kv_width);
        for (q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (gate) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1.2);
        for (kc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
        for (vc) |*x| x.* = fp8_ref.packE4m3(rng.floatNorm(f32) * 0.7);
        if (fill == .nonfinite) {
            q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) {
                kc[((shape.k + 1) * kv_heads + 1) * head_dim] = 0x7f;
                vc[((shape.k + 1) * kv_heads + 0) * head_dim] = 0x7f;
            }
        }
        const np = (total + page_tokens - 1) / page_tokens;
        const pt = try a.alloc(i32, np);
        for (pt, 0..) |*v, i| v.* = @intCast(np - 1 - i);
        const arena_bytes = try a.alloc(u8, np * fp8_layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        for (0..total) |pos| {
            const pg: usize = @intCast(pt[pos / page_tokens]);
            const into = pos % page_tokens;
            const pbase = pg * fp8_layer_page_bytes;
            @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], kc[pos * kv_width ..][0..kv_width]);
            @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], vc[pos * kv_width ..][0..kv_width]);
        }
        const q8 = try a.alloc(u8, rows * q_width);
        for (q, q8) |x, *d| d.* = packE4m3NanSafe(@floatCast(c.fromBf16(x)));
        self.g_out = 32.0 + rng.float(f32) * 64.0;
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(q));
        self.dev[1] = try self.rig.input(arena_bytes);
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(gate));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(pt));
        self.dev[4] = try self.rig.input(q8);
        const sz = self.sizes();
        self.out_dev[0] = try self.rig.output(sz[0]);
        self.out_dev[1] = try self.rig.output(sz[1]);
        self.base_y = try self.rig.scratch(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *PattnFp8Q2) !void {
        const cb = page_tokens * kv_width;
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[4], self.dev[1], self.dev[1] + cb, self.dev[2] }) |v| a.add(v);
        a.add(@as(c_int, @intCast(gate_ld)));
        a.add(self.out_dev[0]);
        a.add(self.out_dev[1]);
        a.add(self.g_out);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        a.add(self.dev[3]);
        a.add(@as(i64, @intCast(fp8_layer_page_bytes)));
        a.add(@as(c_int, 0));
        try cuda.launch.launch(self.fn_q2, .{
            .grid = .{ .x = @intCast((self.shape.rows + 31) / 32), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 256 },
            .shared = pattn_fp8_smem,
        }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *PattnFp8Q2, at: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const cb = page_tokens * kv_width;
        var ba: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[1] + cb, self.dev[2] }) |v| ba.add(v);
        ba.add(@as(c_int, @intCast(gate_ld)));
        ba.add(self.base_y);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| ba.add(@as(c_int, @intCast(v)));
        ba.add(attn_scale);
        ba.add(self.dev[3]);
        ba.add(@as(i64, @intCast(fp8_layer_page_bytes)));
        try cuda.launch.launch(self.fn_base, .{
            .grid = .{ .x = @intCast((self.shape.rows + 31) / 32), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 256 },
            .shared = pattn_fp8_smem,
        }, self.rig.s, &ba);
        try self.rig.s.synchronize();
        const y_raw = try a.alloc(u16, self.shape.rows * q_width);
        defer a.free(y_raw);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_y, .len = y_raw.len * 2 }).download(0, std.mem.sliceAsBytes(y_raw));
        return checkQ2Rows(y_raw, got, self.shape.rows, self.g_out, at, &self.msg);
    }
};

/// Bit-exact contract: `tf_mg_wattn_gqa_128_fp8_wht_gate_q2` vs unfused `_gate` + host two-term static quant.
pub const WattnFp8Q2 = struct {
    rig: rig_.Rig,
    prep_fn: cuda.Function,
    fn_q2: cuda.Function,
    fn_base: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    g_out: f32 = 64.0,
    dev: [6]u64 = @splat(0),
    out_dev: [2]u64 = @splat(0),
    base_y: u64 = 0,
    k0: usize = 0,
    k_min: usize = 0,
    n_tiles: usize = 0,
    msg: [240]u8 = undefined,

    const vt = g.hooks(WattnFp8Q2);
    const served = [_]c.Shape{
        .{ .rows = 16, .n = q_heads, .k = 0 },
        .{ .rows = 65, .n = q_heads, .k = 720 },
    };

    pub fn kernel(self: *WattnFp8Q2) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer_kv8_q2 tf_mg_wattn_gqa_128_fp8_wht_gate_q2 wrong scale" else "cuda muse_glimmer_kv8_q2 tf_mg_wattn_gqa_128_fp8_wht_gate_q2",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "NaN Q/K/V yields scale 0x7f matching unfused wattn_gate + block4f bytes" },
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *WattnFp8Q2) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    fn sizes(self: *const WattnFp8Q2) [2]usize {
        const p = quant.padRows(self.shape.rows);
        return .{ p * q_width, p * q_width / 8 };
    }

    pub fn count(self: *const WattnFp8Q2) usize {
        const sz = self.sizes();
        return sz[0] + sz[1];
    }

    pub fn reference(_: *WattnFp8Q2, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *WattnFp8Q2, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 129 or shape.n != q_heads or shape.k + shape.rows > 1536) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const q = try a.alloc(u16, rows * q_width);
        const gate = try a.alloc(u16, rows * gate_ld);
        const kr = try a.alloc(u16, test_ring * kv_width);
        const vr = try a.alloc(u16, test_ring * kv_width);
        self.k_min = if (shape.k + 1 > test_win) shape.k + 1 - test_win else 0;
        self.k0 = (self.k_min / wattn_bk) * wattn_bk;
        self.n_tiles = ((shape.k + rows) - self.k0 + wattn_bk - 1) / wattn_bk;
        for (q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (gate) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 1.2);
        for (kr) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        for (vr) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.7);
        if (fill == .nonfinite) {
            q[0] = c.toBf16(std.math.nan(f32));
            if (rows >= 2) {
                const r1 = (shape.k + 1) % test_ring;
                kr[(r1 * kv_heads + 1) * head_dim] = c.toBf16(std.math.nan(f32));
                vr[(r1 * kv_heads + 0) * head_dim] = c.toBf16(std.math.inf(f32));
            }
        }
        const q8 = try a.alloc(u8, rows * q_width);
        for (0..rows * q_heads) |hi| {
            var v: [head_dim]f32 = undefined;
            for (0..head_dim) |d| v[d] = @floatCast(c.fromBf16(q[hi * head_dim + d]));
            wht128F32(&v);
            for (0..head_dim) |d| q8[hi * head_dim + d] = packE4m3NanSafe(v[d]);
        }
        self.g_out = 32.0 + rng.float(f32) * 64.0;
        const scratch_bytes = self.n_tiles * kv_heads * (2 * wattn_bk * head_dim + 8);
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(q));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(kr));
        self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(vr));
        self.dev[3] = try self.rig.input(std.mem.sliceAsBytes(gate));
        self.dev[4] = try self.rig.scratch(scratch_bytes);
        self.dev[5] = try self.rig.input(q8);
        const sz = self.sizes();
        self.out_dev[0] = try self.rig.output(sz[0]);
        self.out_dev[1] = try self.rig.output(sz[1]);
        self.base_y = try self.rig.scratch(rows * q_width * 2);
        return true;
    }

    pub fn run(self: *WattnFp8Q2) !void {
        var pa: cuda.Args = .{};
        for ([_]u64{ self.dev[1], self.dev[2], self.dev[4] }) |v| pa.add(v);
        for ([_]usize{ self.k0, self.k_min, self.shape.k + self.shape.rows, self.n_tiles, kv_heads, test_ring }) |v| pa.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.prep_fn, .{ .grid = .{ .x = @intCast(self.n_tiles), .y = kv_heads, .z = 1 }, .block = .{ .x = 128 } }, self.rig.s, &pa);
        const sc: f32 = if (self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[5], self.dev[4], self.dev[3] }) |v| a.add(v);
        a.add(@as(c_int, @intCast(gate_ld)));
        a.add(self.out_dev[0]);
        a.add(self.out_dev[1]);
        a.add(self.g_out);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        for ([_]usize{ test_win, self.k0, self.n_tiles }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(c_int, 0));
        try cuda.launch.launch(self.fn_q2, .{
            .grid = .{ .x = @intCast((self.shape.rows + 15) / 16), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 128 },
            .shared = wattn_smem,
        }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *WattnFp8Q2, at: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        var ba: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[4], self.dev[3] }) |v| ba.add(v);
        ba.add(@as(c_int, @intCast(gate_ld)));
        ba.add(self.base_y);
        for ([_]usize{ self.shape.k, self.shape.rows, q_heads, kv_heads, q_heads / kv_heads }) |v| ba.add(@as(c_int, @intCast(v)));
        ba.add(attn_scale);
        for ([_]usize{ test_win, self.k0, self.n_tiles }) |v| ba.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fn_base, .{
            .grid = .{ .x = @intCast((self.shape.rows + 15) / 16), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 128 },
            .shared = wattn_smem,
        }, self.rig.s, &ba);
        try self.rig.s.synchronize();
        const y_raw = try a.alloc(u16, self.shape.rows * q_width);
        defer a.free(y_raw);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_y, .len = y_raw.len * 2 }).download(0, std.mem.sliceAsBytes(y_raw));
        return checkQ2Rows(y_raw, got, self.shape.rows, self.g_out, at, &self.msg);
    }
};

pub const Set = struct {
    mod_q2: ?cuda.Module = null,
    pattn: [2]PattnFp8Q2 = undefined,
    wattn: [2]WattnFp8Q2 = undefined,
    used: bool = false,

    pub fn add(
        self: *Set,
        gpu: check.Gpu,
        s: cuda.Stream,
        pattn_base: cuda.Function,
        wprep_fn: cuda.Function,
        wattn_base: cuda.Function,
        kernels: *std.ArrayList(g.Kernel),
    ) !void {
        if ((try gpu.ctx.capability()) / 10 != 12) return;
        self.mod_q2 = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_kv8_q2);
        const pq2 = try self.mod_q2.?.function("tf_mg_pattn_gqa_128_fp8_wht_gate_q2");
        try pq2.allowDynamicShared(pattn_fp8_smem);
        const wq2 = try self.mod_q2.?.function("tf_mg_wattn_gqa_128_fp8_wht_gate_q2");
        for (&self.pattn, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_q2 = pq2, .fn_base = pattn_base, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.wattn, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .prep_fn = wprep_fn, .fn_q2 = wq2, .fn_base = wattn_base, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.pattn) |*x| x.deinit();
            for (&self.wattn) |*x| x.deinit();
        }
        if (self.mod_q2) |*m| m.unload();
    }
};
