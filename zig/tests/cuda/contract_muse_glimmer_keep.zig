//! Tree QK-norm/RoPE (`tf_qk_rows_w_tree`) and KV compaction (`tf_mg_keep_swa`, `tf_mg_keep_i8`) contracts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const qk = cuda.qk_rows;

const head_dim = ref.head_dim;
const q_heads = ref.q_heads;
const kv_heads = ref.kv_heads;
const q_width = ref.q_width;
const kv_width = ref.kv_width;
const page_tokens = ref.page_tokens;
const layer_page_bytes = ref.layer_page_bytes;

const KeepPath = extern struct { r: [16]u32 = @splat(0) };

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Contract for `tf_qk_rows_w_tree`: separate `rope_pos` and `kv_pos`, verifying Q + ring K/V vs FP64.
pub const QkTreeCase = struct {
    rig: rig_.Rig,
    qk_mod: *const qk.QkRows,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    q_in: []u16 = &.{},
    k_in: []u16 = &.{},
    v_in: []u16 = &.{},
    nw: []f32 = &.{},
    inv: []f32 = &.{},
    rope_pos: []i32 = &.{},
    kv_pos: []i32 = &.{},
    slot: []i32 = &.{},
    dev_q: u64 = 0,
    dev_k: u64 = 0,
    dev_v: u64 = 0,
    dev_nw: u64 = 0,
    dev_inv: u64 = 0,
    dev_rp: u64 = 0,
    dev_kp: u64 = 0,
    dev_sl: u64 = 0,
    out_q: u64 = 0,
    out_kc: u64 = 0,
    out_vc: u64 = 0,
    msg: [240]u8 = undefined,

    const ring_len: usize = 64;
    const slots: usize = 2;
    const vt = g.hooks(QkTreeCase);
    const served = [_]c.Shape{
        .{ .rows = 1, .n = q_heads, .k = head_dim },
        .{ .rows = 16, .n = q_heads, .k = head_dim },
    };

    pub fn kernel(self: *QkTreeCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: qk_rows tf_qk_rows_w_tree swapped rope_pos/kv_pos" else "cuda qk_rows tf_qk_rows_w_tree",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "NaN/+Inf/-Inf Q/K/V propagate into non-finite Q and ring K/V" },
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *QkTreeCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const QkTreeCase) usize {
        return self.shape.rows * q_width * 2 + 2 * slots * ring_len * kv_width * 2;
    }

    pub fn reference(_: *QkTreeCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *QkTreeCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.n != q_heads or shape.k != head_dim) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        self.q_in = try a.alloc(u16, rows * q_width);
        self.k_in = try a.alloc(u16, rows * kv_width);
        self.v_in = try a.alloc(u16, rows * kv_width);
        self.nw = try a.alloc(f32, 2 * head_dim);
        self.inv = try a.alloc(f32, head_dim / 2);
        self.rope_pos = try a.alloc(i32, rows);
        self.kv_pos = try a.alloc(i32, rows);
        self.slot = try a.alloc(i32, rows);
        for (self.q_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.8);
        for (self.k_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.8);
        for (self.v_in) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.8);
        for (self.nw[0..head_dim]) |*x| x.* = 3.87;
        for (self.nw[head_dim..]) |*x| x.* = 1.0;
        for (self.inv, 0..) |*v, j| v.* = @floatCast(1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * j)) / @as(f64, head_dim)));
        for (0..rows) |r| {
            self.slot[r] = @intCast(r % slots);
            self.kv_pos[r] = @intCast(58 + r); // crosses ring_len=64
            self.rope_pos[r] = @intCast(58 + (r / 2)); // distinct from kv_pos for r >= 1
        }
        if (fill == .nonfinite) {
            self.q_in[0] = c.toBf16(std.math.nan(f32));
            self.k_in[0] = c.toBf16(std.math.inf(f32));
            self.v_in[head_dim] = c.toBf16(-std.math.inf(f32));
        }
        self.dev_q = try self.rig.input(std.mem.sliceAsBytes(self.q_in));
        self.dev_k = try self.rig.input(std.mem.sliceAsBytes(self.k_in));
        self.dev_v = try self.rig.input(std.mem.sliceAsBytes(self.v_in));
        self.dev_nw = try self.rig.input(std.mem.sliceAsBytes(self.nw));
        self.dev_inv = try self.rig.input(std.mem.sliceAsBytes(self.inv));
        self.dev_rp = try self.rig.input(std.mem.sliceAsBytes(self.rope_pos));
        self.dev_kp = try self.rig.input(std.mem.sliceAsBytes(self.kv_pos));
        self.dev_sl = try self.rig.input(std.mem.sliceAsBytes(self.slot));
        self.out_q = try self.rig.output(rows * q_width * 2);
        self.out_kc = try self.rig.output(slots * ring_len * kv_width * 2);
        self.out_vc = try self.rig.output(slots * ring_len * kv_width * 2);
        return true;
    }

    pub fn run(self: *QkTreeCase) !void {
        const src: qk.Src = .{
            .q = self.dev_q,
            .q_ld = @intCast(q_width),
            .q_hs = head_dim,
            .k = self.dev_k,
            .k_ld = @intCast(kv_width),
            .k_hs = head_dim,
            .v = self.dev_v,
            .v_ld = @intCast(kv_width),
            .v_hs = head_dim,
        };
        const rp = if (self.control) self.dev_kp else self.dev_rp;
        const kp = if (self.control) self.dev_rp else self.dev_kp;
        try self.qk_mod.rowsTree(self.rig.s, src, self.dev_nw, self.dev_inv, rp, kp, self.dev_sl, self.out_q, self.out_kc, self.out_vc, ring_len, q_heads, kv_heads, 1e-6, self.shape.rows);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *QkTreeCase, _: g.Gate) !?[]const u8 {
        const raw = try self.rig.outputBytes();
        const qb = self.shape.rows * q_width * 2;
        const rb = slots * ring_len * kv_width * 2;
        const got_q = raw[0..qb];
        const got_kc = raw[qb..][0..rb];
        const got_vc = raw[qb + rb ..][0..rb];
        for (0..self.shape.rows) |r| {
            const rp: usize = @intCast(self.rope_pos[r]);
            const kp: usize = @intCast(self.kv_pos[r]);
            const sl: usize = @intCast(self.slot[r]);
            var cv: [head_dim]f64 = undefined;
            var sv: [head_dim]f64 = undefined;
            for (0..head_dim) |d| {
                const ang: f64 = @as(f32, @floatFromInt(rp)) * self.inv[d % (head_dim / 2)];
                cv[d] = @cos(ang);
                sv[d] = @sin(ang);
            }
            for (0..q_heads) |h| {
                var x: [head_dim]f64 = undefined;
                var w: [head_dim]f64 = undefined;
                var want: [head_dim]f64 = undefined;
                for (0..head_dim) |d| {
                    x[d] = c.fromBf16(self.q_in[(r * q_heads + h) * head_dim + d]);
                    w[d] = self.nw[d];
                }
                core.qk_ref.head(&x, &w, 1e-6, &cv, &sv, head_dim, &want);
                for (0..head_dim) |d| {
                    const got = c.read(.bf16, got_q, (r * q_heads + h) * head_dim + d);
                    if (c.classOf(want[d]) != .finite) {
                        if (c.classOf(got) == .finite) return try std.fmt.bufPrint(&self.msg, "q nonfinite missed ({d},{d},{d})", .{ r, h, d });
                    } else if (@abs(got - want[d]) > 0.03 * @max(1.0, @abs(want[d]))) {
                        return try std.fmt.bufPrint(&self.msg, "q mismatch ({d},{d},{d}): got {d} want {d}", .{ r, h, d, got, want[d] });
                    }
                }
            }
            const at = sl * ring_len + (kp % ring_len);
            for (0..kv_heads) |kh| {
                var x: [head_dim]f64 = undefined;
                var w: [head_dim]f64 = undefined;
                var want: [head_dim]f64 = undefined;
                for (0..head_dim) |d| {
                    x[d] = c.fromBf16(self.k_in[(r * kv_heads + kh) * head_dim + d]);
                    w[d] = self.nw[head_dim + d];
                }
                core.qk_ref.head(&x, &w, 1e-6, &cv, &sv, head_dim, &want);
                for (0..head_dim) |d| {
                    const idx = (at * kv_heads + kh) * head_dim + d;
                    const got = c.read(.bf16, got_kc, idx);
                    if (c.classOf(want[d]) != .finite) {
                        if (c.classOf(got) == .finite) return try std.fmt.bufPrint(&self.msg, "kc nonfinite missed ({d},{d},{d})", .{ r, kh, d });
                    } else if (@abs(got - want[d]) > 0.03 * @max(1.0, @abs(want[d]))) {
                        return try std.fmt.bufPrint(&self.msg, "kc mismatch ({d},{d},{d}): got {d} want {d}", .{ r, kh, d, got, want[d] });
                    }
                    const gv = std.mem.bytesToValue(u16, got_vc[idx * 2 ..][0..2]);
                    const wv = self.v_in[(r * kv_heads + kh) * head_dim + d];
                    if (gv != wv) return try std.fmt.bufPrint(&self.msg, "vc bit mismatch ({d},{d},{d})", .{ r, kh, d });
                }
            }
        }
        return null;
    }
};

/// Contract for `tf_mg_keep_swa`: in-place sliding-window ring compaction with wrap-around.
pub const KeepSwaCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    init_rings: []u16 = &.{},
    out_rings: u64 = 0,
    path: KeepPath = .{},
    keep_len: usize = 0,
    msg: [200]u8 = undefined,

    const sliding_layers: usize = 3;
    const slots: usize = 2;
    const ring_len: usize = 32;
    const vt = g.hooks(KeepSwaCase);
    const served = [_]c.Shape{
        .{ .rows = 5, .n = kv_width, .k = 28 },
        .{ .rows = 8, .n = kv_width, .k = 30 },
    };

    pub fn kernel(self: *KeepSwaCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_keep_swa identity path" else "cuda muse_glimmer tf_mg_keep_swa",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "bit-exact copy preserves NaN/Inf bit patterns unchanged" },
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *KeepSwaCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(_: *const KeepSwaCase) usize {
        return 2 * sliding_layers * slots * ring_len * kv_width * 2;
    }

    pub fn reference(_: *KeepSwaCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *KeepSwaCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 8 or shape.n != kv_width) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.init_rings = try a.alloc(u16, 2 * sliding_layers * slots * ring_len * kv_width);
        rng.bytes(std.mem.sliceAsBytes(self.init_rings));
        self.keep_len = shape.rows;
        self.path = .{};
        for (0..self.keep_len) |i| self.path.r[i] = @intCast(if (i == 0) 0 else i * 2);
        self.out_rings = try self.rig.output(self.init_rings.len * 2);
        return true;
    }

    pub fn run(self: *KeepSwaCase) !void {
        const bytes = std.mem.sliceAsBytes(self.init_rings);
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyHtoD_v2(self.out_rings, bytes.ptr, bytes.len), "cuMemcpyHtoD");
        var kp = self.path;
        if (self.control) for (0..self.keep_len) |i| {
            kp.r[i] = @intCast(i);
        };
        var a: cuda.Args = .{};
        a.add(self.out_rings);
        for ([_]usize{ slots, ring_len, kv_width, 1, self.shape.k }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(kp);
        a.add(@as(c_int, @intCast(self.keep_len)));
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = 2 * sliding_layers, .y = 1, .z = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *KeepSwaCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const want = try a.dupe(u16, self.init_rings);
        for (0..2 * sliding_layers) |plane| {
            const pbase = (plane * slots + 1) * ring_len * kv_width;
            for (0..self.keep_len) |i| {
                const sr: usize = self.path.r[i];
                if (sr == i) continue;
                const dp = (self.shape.k + i) % ring_len;
                const sp = (self.shape.k + sr) % ring_len;
                @memcpy(want[pbase + dp * kv_width ..][0..kv_width], want[pbase + sp * kv_width ..][0..kv_width]);
            }
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(want))) {
            return try std.fmt.bufPrint(&self.msg, "keep_swa mismatch (keep_len={d}, base={d})", .{ self.keep_len, self.shape.k });
        }
        return null;
    }
};

/// Contract for `tf_mg_keep_i8`: in-place paged i8_wht KV compaction crossing page boundaries.
pub const KeepI8Case = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    init_arena: []u8 = &.{},
    pt: [2]i32 = .{ 1, 0 },
    dev_pt: u64 = 0,
    out_arena: u64 = 0,
    path: KeepPath = .{},
    keep_len: usize = 0,
    msg: [200]u8 = undefined,

    const full_layers: usize = 2;
    const page_bytes: usize = full_layers * layer_page_bytes;
    const vt = g.hooks(KeepI8Case);
    const served = [_]c.Shape{
        .{ .rows = 5, .n = kv_width, .k = 508 },
        .{ .rows = 8, .n = kv_width, .k = 506 },
    };

    pub fn kernel(self: *KeepI8Case) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_keep_i8 identity path" else "cuda muse_glimmer tf_mg_keep_i8",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "bit-exact copy preserves NaN/Inf bit patterns unchanged" },
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *KeepI8Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(_: *const KeepI8Case) usize {
        return 2 * page_bytes;
    }

    pub fn reference(_: *KeepI8Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *KeepI8Case, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 8 or shape.n != kv_width or shape.k + 16 > 2 * page_tokens) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.init_arena = try a.alloc(u8, 2 * page_bytes);
        rng.bytes(self.init_arena);
        self.keep_len = shape.rows;
        self.path = .{};
        for (0..self.keep_len) |i| self.path.r[i] = @intCast(if (i == 0) 0 else i * 2);
        self.dev_pt = try self.rig.input(std.mem.sliceAsBytes(&self.pt));
        self.out_arena = try self.rig.output(self.init_arena.len);
        return true;
    }

    pub fn run(self: *KeepI8Case) !void {
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyHtoD_v2(self.out_arena, self.init_arena.ptr, self.init_arena.len), "cuMemcpyHtoD");
        var kp = self.path;
        if (self.control) for (0..self.keep_len) |i| {
            kp.r[i] = @intCast(i);
        };
        var a: cuda.Args = .{};
        a.add(self.out_arena);
        a.add(self.dev_pt);
        a.add(@as(i64, @intCast(page_bytes)));
        a.add(@as(i64, @intCast(layer_page_bytes)));
        for ([_]usize{ page_tokens, kv_width, kv_heads, self.shape.k }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(kp);
        a.add(@as(c_int, @intCast(self.keep_len)));
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = full_layers, .y = 1, .z = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *KeepI8Case, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const want = try a.dupe(u8, self.init_arena);
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        for (0..full_layers) |layer| {
            for (0..self.keep_len) |i| {
                const sr: usize = self.path.r[i];
                if (sr == i) continue;
                const dp = self.shape.k + i;
                const sp = self.shape.k + sr;
                const db = @as(usize, @intCast(self.pt[dp / page_tokens])) * page_bytes + layer * layer_page_bytes;
                const sbp = @as(usize, @intCast(self.pt[sp / page_tokens])) * page_bytes + layer * layer_page_bytes;
                const din = dp % page_tokens;
                const sin = sp % page_tokens;
                @memcpy(want[db + din * kv_width ..][0..kv_width], want[sbp + sin * kv_width ..][0..kv_width]);
                @memcpy(want[db + cb + din * kv_width ..][0..kv_width], want[sbp + cb + sin * kv_width ..][0..kv_width]);
                @memcpy(want[db + 2 * cb + din * kv_heads * 4 ..][0 .. kv_heads * 4], want[sbp + 2 * cb + sin * kv_heads * 4 ..][0 .. kv_heads * 4]);
                @memcpy(want[db + 2 * cb + sb + din * kv_heads * 4 ..][0 .. kv_heads * 4], want[sbp + 2 * cb + sb + sin * kv_heads * 4 ..][0 .. kv_heads * 4]);
            }
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, want)) {
            return try std.fmt.bufPrint(&self.msg, "keep_i8 mismatch (keep_len={d}, base={d})", .{ self.keep_len, self.shape.k });
        }
        return null;
    }
};

pub const Set = struct {
    qk_mod: ?qk.QkRows = null,
    qk_cases: [2]QkTreeCase = undefined,
    swa_cases: [2]KeepSwaCase = undefined,
    i8_cases: [2]KeepI8Case = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, mg_mod: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        self.qk_mod = try qk.QkRows.load(gpu.d);
        const keep_swa = try mg_mod.function("tf_mg_keep_swa");
        const keep_i8 = try mg_mod.function("tf_mg_keep_i8");
        for (&self.qk_cases, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .qk_mod = &self.qk_mod.?, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.swa_cases, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = keep_swa, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.i8_cases, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = keep_i8, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.qk_cases) |*x| x.deinit();
            for (&self.swa_cases) |*x| x.deinit();
            for (&self.i8_cases) |*x| x.deinit();
        }
        if (self.qk_mod) |*q| q.unload();
    }
};
