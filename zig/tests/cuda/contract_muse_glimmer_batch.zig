//! Batched KV compaction (`tf_mg_keep_swa_batch`, `tf_mg_keep_i8_batch`) and tap scatter/gather contracts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const kv_heads = ref.kv_heads;
const kv_width = ref.kv_width;
const page_tokens = ref.page_tokens;
const layer_page_bytes = ref.layer_page_bytes;

const KeepSwaBatch = extern struct {
    slot: [16]c_int = @splat(0),
    base: [16]c_int = @splat(0),
    keep_len: [16]c_int = @splat(0),
    r: [16][16]u8 = @splat(@splat(0)),
};

const KeepI8Batch = extern struct {
    pt: [16]u64 = @splat(0),
    base: [16]c_int = @splat(0),
    keep_len: [16]c_int = @splat(0),
    r: [16][16]u8 = @splat(@splat(0)),
};

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Contract for `tf_mg_keep_swa_batch`: batched multi-stream SWA ring compaction with wrap-around.
pub const KeepSwaBatchCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    init_rings: []u16 = &.{},
    out_rings: u64 = 0,
    batch: KeepSwaBatch = .{},
    n_items: usize = 3,
    msg: [200]u8 = undefined,

    const sliding_layers: usize = 3;
    const slots: usize = 4;
    const ring_len: usize = 32;
    const vt = g.hooks(KeepSwaBatchCase);
    const served = [_]c.Shape{
        .{ .rows = 5, .n = kv_width, .k = 28 },
        .{ .rows = 8, .n = kv_width, .k = 30 },
    };

    pub fn kernel(self: *KeepSwaBatchCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_keep_swa_batch identity item" else "cuda muse_glimmer tf_mg_keep_swa_batch",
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

    pub fn deinit(self: *KeepSwaBatchCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(_: *const KeepSwaBatchCase) usize {
        return 2 * sliding_layers * slots * ring_len * kv_width * 2;
    }

    pub fn reference(_: *KeepSwaBatchCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *KeepSwaBatchCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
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
        self.batch = .{};
        self.n_items = 3;
        const item_slots = [3]usize{ 3, 1, 0 };
        for (0..self.n_items) |it| {
            const kl = @max(@as(usize, 2), shape.rows -| it);
            self.batch.slot[it] = @intCast(item_slots[it]);
            self.batch.base[it] = @intCast((shape.k + it * 5) % ring_len);
            self.batch.keep_len[it] = @intCast(kl);
            for (0..kl) |i| self.batch.r[it][i] = @intCast(if (i == 0) 0 else i * 2);
        }
        self.out_rings = try self.rig.output(self.init_rings.len * 2);
        return true;
    }

    pub fn run(self: *KeepSwaBatchCase) !void {
        const bytes = std.mem.sliceAsBytes(self.init_rings);
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyHtoD_v2(self.out_rings, bytes.ptr, bytes.len), "cuMemcpyHtoD");
        var b = self.batch;
        if (self.control) {
            const kl: usize = @intCast(b.keep_len[1]);
            for (0..kl) |i| b.r[1][i] = @intCast(i);
        }
        var a: cuda.Args = .{};
        a.add(self.out_rings);
        for ([_]usize{ slots, ring_len, kv_width }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(b);
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = 2 * sliding_layers, .y = @intCast(self.n_items), .z = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *KeepSwaBatchCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const want = try a.dupe(u16, self.init_rings);
        for (0..self.n_items) |it| {
            const sl: usize = @intCast(self.batch.slot[it]);
            const base: usize = @intCast(self.batch.base[it]);
            const kl: usize = @intCast(self.batch.keep_len[it]);
            for (0..2 * sliding_layers) |plane| {
                const pbase = (plane * slots + sl) * ring_len * kv_width;
                for (0..kl) |i| {
                    const sr: usize = self.batch.r[it][i];
                    if (sr == i) continue;
                    const dp = (base + i) % ring_len;
                    const sp = (base + sr) % ring_len;
                    @memcpy(want[pbase + dp * kv_width ..][0..kv_width], want[pbase + sp * kv_width ..][0..kv_width]);
                }
            }
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(want))) {
            return try std.fmt.bufPrint(&self.msg, "keep_swa_batch mismatch (rows={d}, base={d})", .{ self.shape.rows, self.shape.k });
        }
        return null;
    }
};

/// Contract for `tf_mg_keep_i8_batch`: batched multi-stream paged i8_wht compaction crossing page boundaries.
pub const KeepI8BatchCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    init_arena: []u8 = &.{},
    pts: [3][2]i32 = .{ .{ 1, 0 }, .{ 3, 2 }, .{ 5, 4 } },
    out_arena: u64 = 0,
    batch: KeepI8Batch = .{},
    n_items: usize = 3,
    msg: [200]u8 = undefined,

    const full_layers: usize = 2;
    const total_pages: usize = 6;
    const page_bytes: usize = full_layers * layer_page_bytes;
    const vt = g.hooks(KeepI8BatchCase);
    const served = [_]c.Shape{
        .{ .rows = 5, .n = kv_width, .k = 508 },
        .{ .rows = 8, .n = kv_width, .k = 506 },
    };

    pub fn kernel(self: *KeepI8BatchCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_keep_i8_batch identity item" else "cuda muse_glimmer tf_mg_keep_i8_batch",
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

    pub fn deinit(self: *KeepI8BatchCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(_: *const KeepI8BatchCase) usize {
        return total_pages * page_bytes;
    }

    pub fn reference(_: *KeepI8BatchCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *KeepI8BatchCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 8 or shape.n != kv_width or shape.k + 20 > 2 * page_tokens) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.init_arena = try a.alloc(u8, total_pages * page_bytes);
        rng.bytes(self.init_arena);
        self.batch = .{};
        self.n_items = 3;
        for (0..self.n_items) |it| {
            const kl = @max(@as(usize, 2), shape.rows -| it);
            self.batch.pt[it] = try self.rig.input(std.mem.sliceAsBytes(&self.pts[it]));
            self.batch.base[it] = @intCast(shape.k + it * 2);
            self.batch.keep_len[it] = @intCast(kl);
            for (0..kl) |i| self.batch.r[it][i] = @intCast(if (i == 0) 0 else i * 2);
        }
        self.out_arena = try self.rig.output(self.init_arena.len);
        return true;
    }

    pub fn run(self: *KeepI8BatchCase) !void {
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyHtoD_v2(self.out_arena, self.init_arena.ptr, self.init_arena.len), "cuMemcpyHtoD");
        var b = self.batch;
        if (self.control) {
            const kl: usize = @intCast(b.keep_len[1]);
            for (0..kl) |i| b.r[1][i] = @intCast(i);
        }
        var a: cuda.Args = .{};
        a.add(self.out_arena);
        a.add(@as(i64, @intCast(page_bytes)));
        a.add(@as(i64, @intCast(layer_page_bytes)));
        for ([_]usize{ page_tokens, kv_width, kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(b);
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = full_layers, .y = @intCast(self.n_items), .z = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *KeepI8BatchCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const want = try a.dupe(u8, self.init_arena);
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        for (0..self.n_items) |it| {
            const base: usize = @intCast(self.batch.base[it]);
            const kl: usize = @intCast(self.batch.keep_len[it]);
            for (0..full_layers) |layer| {
                for (0..kl) |i| {
                    const sr: usize = self.batch.r[it][i];
                    if (sr == i) continue;
                    const dp = base + i;
                    const sp = base + sr;
                    const db = @as(usize, @intCast(self.pts[it][dp / page_tokens])) * page_bytes + layer * layer_page_bytes;
                    const sbp = @as(usize, @intCast(self.pts[it][sp / page_tokens])) * page_bytes + layer * layer_page_bytes;
                    const din = dp % page_tokens;
                    const sin = sp % page_tokens;
                    @memcpy(want[db + din * kv_width ..][0..kv_width], want[sbp + sin * kv_width ..][0..kv_width]);
                    @memcpy(want[db + cb + din * kv_width ..][0..kv_width], want[sbp + cb + sin * kv_width ..][0..kv_width]);
                    @memcpy(want[db + 2 * cb + din * kv_heads * 4 ..][0 .. kv_heads * 4], want[sbp + 2 * cb + sin * kv_heads * 4 ..][0 .. kv_heads * 4]);
                    @memcpy(want[db + 2 * cb + sb + din * kv_heads * 4 ..][0 .. kv_heads * 4], want[sbp + 2 * cb + sb + sin * kv_heads * 4 ..][0 .. kv_heads * 4]);
                }
            }
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, want)) {
            return try std.fmt.bufPrint(&self.msg, "keep_i8_batch mismatch (rows={d}, base={d})", .{ self.shape.rows, self.shape.k });
        }
        return null;
    }
};

/// Contract for `tf_mg_tap_scatter`: scatters h[rows, hidden] into tap_buf[slot, pos % tap_rows, ti, :].
pub const TapScatterCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    h_in: []u16 = &.{},
    init_tap: []u16 = &.{},
    slots_in: []i32 = &.{},
    pos_in: []i32 = &.{},
    dev_h: u64 = 0,
    dev_sl: u64 = 0,
    dev_pos: u64 = 0,
    out_tap: u64 = 0,
    msg: [200]u8 = undefined,

    const slots: usize = 4;
    const tap_rows: usize = 32;
    const n_taps: usize = 5;
    const ti: usize = 2;
    const vt = g.hooks(TapScatterCase);
    const served = [_]c.Shape{
        .{ .rows = 16, .n = 6656, .k = 1 },
        .{ .rows = 64, .n = 6656, .k = 1 },
    };

    pub fn kernel(self: *TapScatterCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_tap_scatter wrong tap index" else "cuda muse_glimmer tf_mg_tap_scatter",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "bit-exact copy preserves NaN/Inf bit patterns unchanged" },
                .tiles = .{ .{ .size = 1 }, .{ .size = 2048, .step = 8, .min = 8 }, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *TapScatterCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const TapScatterCase) usize {
        return slots * tap_rows * n_taps * self.shape.n * 2;
    }

    pub fn reference(_: *TapScatterCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *TapScatterCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > slots * tap_rows or shape.n == 0 or shape.n % 8 != 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.h_in = try a.alloc(u16, shape.rows * shape.n);
        self.init_tap = try a.alloc(u16, slots * tap_rows * n_taps * shape.n);
        rng.bytes(std.mem.sliceAsBytes(self.h_in));
        rng.bytes(std.mem.sliceAsBytes(self.init_tap));
        self.slots_in = try a.alloc(i32, shape.rows);
        self.pos_in = try a.alloc(i32, shape.rows);
        for (0..shape.rows) |r| {
            self.slots_in[r] = @intCast(r % slots);
            self.pos_in[r] = @intCast(25 + r / slots); // crosses tap_rows=32
        }
        self.dev_h = try self.rig.input(std.mem.sliceAsBytes(self.h_in));
        self.dev_sl = try self.rig.input(std.mem.sliceAsBytes(self.slots_in));
        self.dev_pos = try self.rig.input(std.mem.sliceAsBytes(self.pos_in));
        self.out_tap = try self.rig.output(self.init_tap.len * 2);
        return true;
    }

    pub fn run(self: *TapScatterCase) !void {
        const bytes = std.mem.sliceAsBytes(self.init_tap);
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyHtoD_v2(self.out_tap, bytes.ptr, bytes.len), "cuMemcpyHtoD");
        const vecs = self.shape.n / 8;
        const gy: usize = if (self.shape.rows >= 48) 1 else @min((vecs + 255) / 256, 4);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_h, self.dev_sl, self.dev_pos, self.out_tap }) |v| a.add(v);
        for ([_]usize{ self.shape.n, tap_rows, n_taps, if (self.control) 0 else ti }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(gy), .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *TapScatterCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const want = try a.dupe(u16, self.init_tap);
        const h = self.shape.n;
        for (0..self.shape.rows) |r| {
            const sl: usize = @intCast(self.slots_in[r]);
            const at: usize = @as(usize, @intCast(self.pos_in[r])) % tap_rows;
            const dst = ((sl * tap_rows + at) * n_taps + ti) * h;
            @memcpy(want[dst..][0..h], self.h_in[r * h ..][0..h]);
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(want))) {
            return try std.fmt.bufPrint(&self.msg, "tap_scatter mismatch (rows={d}, h={d})", .{ self.shape.rows, h });
        }
        return null;
    }
};

/// Contract for `tf_mg_tap_gather`: gathers tap_buf[src_rows[r], :] into out[r, :].
pub const TapGatherCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    tap_buf: []u16 = &.{},
    src_rows: []u32 = &.{},
    dev_tap: u64 = 0,
    dev_idx: u64 = 0,
    out_buf: u64 = 0,
    msg: [200]u8 = undefined,

    const total_rows: usize = 64;
    const vt = g.hooks(TapGatherCase);
    const served = [_]c.Shape{
        .{ .rows = 16, .n = 5 * 6656, .k = 1 },
        .{ .rows = 64, .n = 5 * 6656, .k = 1 },
    };

    pub fn kernel(self: *TapGatherCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: muse_glimmer tf_mg_tap_gather shifted index" else "cuda muse_glimmer tf_mg_tap_gather",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "bit-exact copy preserves NaN/Inf bit patterns unchanged" },
                .tiles = .{ .{ .size = 1 }, .{ .size = 2048, .step = 8, .min = 8 }, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *TapGatherCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const TapGatherCase) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn reference(_: *TapGatherCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn prepare(self: *TapGatherCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or shape.n % 8 != 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.tap_buf = try a.alloc(u16, total_rows * shape.n);
        rng.bytes(std.mem.sliceAsBytes(self.tap_buf));
        self.src_rows = try a.alloc(u32, shape.rows);
        const ctl_rows = try a.alloc(u32, shape.rows);
        for (0..shape.rows) |r| {
            const sr: u32 = @intCast((r * 17 + 5) % total_rows);
            self.src_rows[r] = sr;
            ctl_rows[r] = @intCast((@as(usize, sr) + 1) % total_rows);
        }
        self.dev_tap = try self.rig.input(std.mem.sliceAsBytes(self.tap_buf));
        self.dev_idx = try self.rig.input(std.mem.sliceAsBytes(if (self.control) ctl_rows else self.src_rows));
        self.out_buf = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *TapGatherCase) !void {
        const vecs = self.shape.n / 8;
        const gy: usize = @min((vecs + 255) / 256, 4);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev_tap, self.dev_idx, self.out_buf }) |v| a.add(v);
        a.add(@as(c_int, @intCast(self.shape.n)));
        try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(gy), .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *TapGatherCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.?.allocator();
        const w = self.shape.n;
        const want = try a.alloc(u16, self.shape.rows * w);
        for (0..self.shape.rows) |r| {
            const sr: usize = self.src_rows[r];
            @memcpy(want[r * w ..][0..w], self.tap_buf[sr * w ..][0..w]);
        }
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(want))) {
            return try std.fmt.bufPrint(&self.msg, "tap_gather mismatch (rows={d}, w={d})", .{ self.shape.rows, w });
        }
        return null;
    }
};

pub const Set = struct {
    swa_b: [2]KeepSwaBatchCase = undefined,
    i8_b: [2]KeepI8BatchCase = undefined,
    scatter: [2]TapScatterCase = undefined,
    gather: [2]TapGatherCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, mg_mod: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        const k_swa = try mg_mod.function("tf_mg_keep_swa_batch");
        const k_i8 = try mg_mod.function("tf_mg_keep_i8_batch");
        const k_sc = try mg_mod.function("tf_mg_tap_scatter");
        const k_ga = try mg_mod.function("tf_mg_tap_gather");
        for (&self.swa_b, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = k_swa, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.i8_b, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = k_i8, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.scatter, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = k_sc, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.gather, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = k_ga, .control = i == 1 };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (!self.used) return;
        for (&self.swa_b) |*x| x.deinit();
        for (&self.i8_b) |*x| x.deinit();
        for (&self.scatter) |*x| x.deinit();
        for (&self.gather) |*x| x.deinit();
    }
};
