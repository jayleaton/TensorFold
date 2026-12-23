//! Muse Glimmer 1.5 batched GQA segs/tree attention kernels under the contract (Gates 1-4 + red controls).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_kv8_ref.zig");
const attn = @import("contract_attn.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const wa = cuda.window_attention;

const head_dim = ref.head_dim;
const q_heads = ref.q_heads;
const kv_heads = ref.kv_heads;
const q_width = ref.q_width;
const kv_width = ref.kv_width;
const page_tokens = ref.page_tokens;
const attn_scale = ref.attn_scale;
const pattn_smem = ref.pattn_smem;
const layer_page_bytes = ref.layer_page_bytes;

const GqaSegsI8 = extern struct {
    meta: [16]u64,
    pt: [16]u64,
    row0: [16]c_int,
    rows: [16]c_int,
};

/// Build a non-trivial branching tree of `nr` rows (1..16): returns ancestor bitmasks and depths.
fn makeTree(nr: usize, masks: *[16]u16, depths: *[16]i32) void {
    var parents: [16]i32 = @splat(-1);
    for (1..nr) |r| {
        // Branching pattern: 0 -> {1, 2}, 1 -> {3, 5}, 2 -> {4, 6}, etc.
        parents[r] = @intCast((r - 1) / 2);
    }
    for (0..nr) |r| {
        var m: u16 = @as(u16, 1) << @intCast(r);
        var d: i32 = 0;
        var cur = parents[r];
        while (cur >= 0) {
            m |= @as(u16, 1) << @intCast(cur);
            d += 1;
            cur = parents[@intCast(cur)];
        }
        masks[r] = m;
        depths[r] = d;
    }
}

/// Multi-stream sliding-window GQA segs / tree_segs contract (`tf_wattn_gqa_128_segs`, `tf_wattn_gqa_128_tree_segs`).
pub const WattnSegsCase = struct {
    rig: rig_.Rig,
    win_mod: *const wa.WindowAttention,
    tree: bool,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    kc: []u16 = &.{},
    vc: []u16 = &.{},
    n_segs: usize = 0,
    p0s: [2]usize = .{ 0, 0 },
    row0s: [2]usize = .{ 0, 0 },
    nrs: [2]usize = .{ 0, 0 },
    anc: [32]u16 = @splat(0),
    depths: [32]u8 = @splat(0),
    dev_q: u64 = 0,
    dev_kc: u64 = 0,
    dev_vc: u64 = 0,
    dev_slot: u64 = 0,
    dev_meta: u64 = 0,
    dev_anc: u64 = 0,
    dev_depth: u64 = 0,
    out: u64 = 0,
    r: ?attn.Ref = null,

    const win_len: usize = 512;
    const ring_len: usize = 640;
    const vt = g.hooks(WattnSegsCase);
    const served = [_]c.Shape{
        .{ .rows = 8, .n = q_heads, .k = 12 },
        .{ .rows = 16, .n = q_heads, .k = 576 },
    };

    pub fn kernel(self: *WattnSegsCase) g.Kernel {
        const nm = if (self.tree)
            (if (self.control) "control: window_attention tf_wattn_gqa_128_tree_segs causal mask" else "cuda window_attention tf_wattn_gqa_128_tree_segs")
        else
            (if (self.control) "control: window_attention tf_wattn_gqa_128_segs wrong scale" else "cuda window_attention tf_wattn_gqa_128_segs");
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = struct {
                    fn d(s: c.Shape) usize {
                        return @min(s.k + s.rows, win_len) + 128;
                    }
                }.d,
                .ops = 1,
                .out = .bf16,
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64, .min = 0 } },
                .served = &served,
                .sums = .{ .why = attn.why },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *WattnSegsCase) void {
        if (self.r) |*rr| rr.deinit();
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const WattnSegsCase) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *WattnSegsCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != q_heads or shape.k > 700) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // Split into 2 streams when rows >= 6 (exercising multi-seg batching) and 1 stream otherwise.
        if (shape.rows >= 6 and fill != .stress) {
            self.n_segs = 2;
            self.nrs = .{ shape.rows / 2, shape.rows - shape.rows / 2 };
            self.row0s = .{ 0, self.nrs[0] };
            self.p0s = .{ shape.k, shape.k / 2 + 5 };
        } else {
            self.n_segs = 1;
            self.nrs = .{ shape.rows, 0 };
            self.row0s = .{ 0, 0 };
            self.p0s = .{ shape.k, 0 };
        }
        const total_rows = shape.rows;
        self.q = try a.alloc(u16, total_rows * q_width);
        self.kc = try a.alloc(u16, self.n_segs * ring_len * kv_width);
        self.vc = try a.alloc(u16, self.n_segs * ring_len * kv_width);
        for ([_][]u16{ self.q, self.kc, self.vc }) |buf| for (buf) |*x| {
            x.* = attn.normal(rng);
        };
        var slots: [32]i32 = @splat(0);
        var metas: [2]i32 = .{ 0, 0 };
        var anc_dev: [32]u16 = @splat(0);
        for (0..self.n_segs) |sg| {
            metas[sg] = @intCast(self.p0s[sg]);
            var tm: [16]u16 = @splat(0);
            var td: [16]i32 = @splat(0);
            makeTree(self.nrs[sg], &tm, &td);
            for (0..self.nrs[sg]) |r| {
                const rr = self.row0s[sg] + r;
                slots[rr] = @intCast(sg);
                self.anc[rr] = if (self.tree) tm[r] else (@as(u16, 1) << @intCast(r + 1)) - 1;
                self.depths[rr] = @intCast(if (self.tree) td[r] else @as(i32, @intCast(r)));
                // Planted tree control passes causal mask instead of tree ancestor mask.
                anc_dev[rr] = if (self.tree and self.control) (@as(u16, 1) << @intCast(r + 1)) - 1 else self.anc[rr];
            }
        }
        if (fill == .stress) {
            const key = try a.alloc(u16, kv_width);
            for (key) |*e| e.* = attn.normal(rng);
            for (0..self.kc.len / kv_width) |i| @memcpy(self.kc[i * kv_width ..][0..kv_width], key);
            @memset(self.vc, 0);
            const p0 = self.p0s[0];
            const lo = if (p0 + 1 > win_len) p0 + 1 - win_len else 0;
            const col = try a.alloc(f32, p0 + 1 - lo);
            for (0..kv_heads) |kh| for (0..head_dim) |e| {
                attn.mirrored(rng, col);
                for (col, lo..) |y, k| self.vc[((k % ring_len) * kv_heads + kh) * head_dim + e] = c.toBf16(y);
            };
        } else if (fill == .nonfinite) {
            self.q[3] = c.toBf16(std.math.nan(f32));
            const p0 = self.p0s[0];
            self.vc[((p0 % ring_len) * kv_heads) * head_dim + 7] = c.toBf16(std.math.inf(f32));
        }
        if (self.r) |*rr| rr.deinit();
        self.r = null;
        self.r = try attn.Ref.init(a, head_dim, win_len + 16);
        self.dev_q = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev_kc = try self.rig.input(std.mem.sliceAsBytes(self.kc));
        self.dev_vc = try self.rig.input(std.mem.sliceAsBytes(self.vc));
        self.dev_slot = try self.rig.input(std.mem.sliceAsBytes(slots[0..total_rows]));
        self.dev_meta = try self.rig.input(std.mem.sliceAsBytes(metas[0..self.n_segs]));
        self.dev_anc = try self.rig.input(std.mem.sliceAsBytes(anc_dev[0..total_rows]));
        self.dev_depth = try self.rig.input(std.mem.sliceAsBytes(self.depths[0..total_rows]));
        self.out = try self.rig.output(total_rows * q_width * 2);
        return true;
    }

    pub fn run(self: *WattnSegsCase) !void {
        var sg = std.mem.zeroes(wa.WgqaSegs);
        for (0..self.n_segs) |i| {
            sg.meta[i] = self.dev_meta + i * 4;
            sg.row0[i] = @intCast(self.row0s[i]);
            sg.rows[i] = @intCast(self.nrs[i]);
        }
        const sc: f32 = if (!self.tree and self.control) -attn_scale else attn_scale;
        const w: wa.Window = .{ .h = q_heads, .hk = kv_heads, .d = head_dim, .win = win_len, .ring = ring_len, .scale = sc, .gqa = true };
        try self.win_mod.decodeGqaSegs(self.rig.s, sg, self.n_segs, self.dev_q, self.dev_kc, self.dev_vc, self.dev_slot, if (self.tree) self.dev_anc else 0, if (self.tree) self.dev_depth else 0, self.out, w);
        try self.rig.s.synchronize();
    }

    pub fn load(self: *WattnSegsCase, i: usize, hd: *attn.Head) !void {
        const r = i / q_heads;
        const head = i % q_heads;
        const kh = head / (q_heads / kv_heads);
        const sg: usize = if (self.n_segs == 2 and r >= self.row0s[1]) 1 else 0;
        const lr = r - self.row0s[sg];
        const p0 = self.p0s[sg];
        const base = sg * ring_len;
        const dep: usize = @intCast(self.depths[r]);
        const lo = if (p0 + dep + 1 > win_len) p0 + dep + 1 - win_len else 0;
        for (hd.q, 0..) |*x, e| x.* = c.fromBf16(self.q[(r * q_heads + head) * head_dim + e]);
        var j: usize = 0;
        for (lo..p0) |key| {
            const cr = ((base + key % ring_len) * kv_heads + kh) * head_dim;
            for (0..head_dim) |e| {
                hd.k[j * head_dim + e] = c.fromBf16(self.kc[cr + e]);
                hd.v[j * head_dim + e] = c.fromBf16(self.vc[cr + e]);
            }
            j += 1;
        }
        const mask = self.anc[r];
        for (0..self.nrs[sg]) |k| {
            if (((mask >> @intCast(k)) & 1) == 0) continue;
            if (!self.tree and k > lr) continue;
            const key = p0 + k;
            const cr = ((base + key % ring_len) * kv_heads + kh) * head_dim;
            for (0..head_dim) |e| {
                hd.k[j * head_dim + e] = c.fromBf16(self.kc[cr + e]);
                hd.v[j * head_dim + e] = c.fromBf16(self.vc[cr + e]);
            }
            j += 1;
        }
        hd.n = j;
    }

    pub fn check(self: *WattnSegsCase, gate: g.Gate) !?[]const u8 {
        return self.r.?.check(self, self.shape.rows * q_heads, attn_scale, try self.rig.outputBytes(), gate);
    }

    pub fn reference(self: *WattnSegsCase, want: []f64, mag: []f64) !void {
        return self.r.?.reference(self, self.shape.rows * q_heads, attn_scale, want, mag);
    }

    pub fn simulate(self: *WattnSegsCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(self, self.shape.rows * q_heads, attn_scale, acc, order, out);
    }
};

/// Multi-stream paged i8_wht GQA segs / tree_segs contract (`tf_mg_attn_gqa_128_i8_wht_segs`, `_tree_segs`).
pub const I8SegsCase = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    tree: bool,
    control: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    kc: [2][]i8 = .{ &.{}, &.{} },
    vc: [2][]i8 = .{ &.{}, &.{} },
    ks: [2][]f32 = .{ &.{}, &.{} },
    vs: [2][]f32 = .{ &.{}, &.{} },
    n_segs: usize = 0,
    p0s: [2]usize = .{ 0, 0 },
    row0s: [2]usize = .{ 0, 0 },
    nrs: [2]usize = .{ 0, 0 },
    anc: [32]u16 = @splat(0),
    dev_q: u64 = 0,
    dev_arena: u64 = 0,
    dev_pt: [2]u64 = .{ 0, 0 },
    dev_meta: u64 = 0,
    dev_anc: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(I8SegsCase);
    const served = [_]c.Shape{
        .{ .rows = 8, .n = q_heads, .k = 505 },
        .{ .rows = 16, .n = q_heads, .k = 515 },
    };

    pub fn kernel(self: *I8SegsCase) g.Kernel {
        const nm = if (self.tree)
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_attn_gqa_128_i8_wht_tree_segs causal mask" else "cuda muse_glimmer_kv8 tf_mg_attn_gqa_128_i8_wht_tree_segs")
        else
            (if (self.control) "control: muse_glimmer_kv8 tf_mg_attn_gqa_128_i8_wht_segs wrong scale" else "cuda muse_glimmer_kv8 tf_mg_attn_gqa_128_i8_wht_segs");
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = ref.attnDepth,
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

    pub fn deinit(self: *I8SegsCase) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const I8SegsCase) usize {
        return self.shape.rows * q_width;
    }

    pub fn prepare(self: *I8SegsCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != q_heads or shape.k + shape.rows > 1024) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (shape.rows >= 6 and fill != .stress) {
            self.n_segs = 2;
            self.nrs = .{ shape.rows / 2, shape.rows - shape.rows / 2 };
            self.row0s = .{ 0, self.nrs[0] };
            self.p0s = .{ shape.k, if (shape.k > 32) shape.k - 29 else shape.k + 13 };
        } else {
            self.n_segs = 1;
            self.nrs = .{ shape.rows, 0 };
            self.row0s = .{ 0, 0 };
            self.p0s = .{ shape.k, 0 };
        }
        self.q = try a.alloc(u16, shape.rows * q_width);
        if (fill == .stress) {
            @memset(self.q, 0);
        } else {
            for (self.q) |*x| x.* = c.toBf16(rng.floatNorm(f32) * 0.5);
        }
        var total_pages: usize = 0;
        var nps: [2]usize = .{ 0, 0 };
        for (0..self.n_segs) |sg| {
            const tot = self.p0s[sg] + self.nrs[sg];
            nps[sg] = (tot + page_tokens - 1) / page_tokens;
            total_pages += nps[sg];
        }
        const arena_bytes = try a.alloc(u8, total_pages * layer_page_bytes);
        @memset(arena_bytes, 0);
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        var page_cursor: usize = 0;
        var metas: [2]i32 = .{ 0, 0 };
        var anc_dev: [32]u16 = @splat(0);
        for (0..self.n_segs) |sg| {
            metas[sg] = @intCast(self.p0s[sg]);
            const tot = self.p0s[sg] + self.nrs[sg];
            self.kc[sg] = try a.alloc(i8, tot * kv_width);
            self.vc[sg] = try a.alloc(i8, tot * kv_width);
            self.ks[sg] = try a.alloc(f32, tot * kv_heads);
            self.vs[sg] = try a.alloc(f32, tot * kv_heads);
            if (fill == .stress) {
                ref.fillStressKv(.int8, self.p0s[sg] + 1, self.kc[sg], self.vc[sg], self.ks[sg], self.vs[sg]);
            } else {
                for (self.kc[sg]) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
                for (self.vc[sg]) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
                for (self.ks[sg]) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
                for (self.vs[sg]) |*x| x.* = 0.005 + rng.float(f32) * 0.02;
            }
            if (fill == .nonfinite and sg == 0) {
                self.q[0] = c.toBf16(std.math.nan(f32));
                if (self.nrs[0] >= 2) {
                    self.ks[0][(self.p0s[0] + 1) * kv_heads + 1] = std.math.nan(f32);
                    self.vs[0][(self.p0s[0] + 1) * kv_heads + 0] = std.math.inf(f32);
                }
            }
            const pt = try a.alloc(i32, nps[sg]);
            for (pt, 0..) |*v, i| v.* = @intCast(page_cursor + nps[sg] - 1 - i);
            page_cursor += nps[sg];
            for (0..tot) |pos| {
                const pg: usize = @intCast(pt[pos / page_tokens]);
                const into = pos % page_tokens;
                const pbase = pg * layer_page_bytes;
                @memcpy(arena_bytes[pbase + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.kc[sg][pos * kv_width ..][0..kv_width]));
                @memcpy(arena_bytes[pbase + cb + into * kv_width ..][0..kv_width], std.mem.sliceAsBytes(self.vc[sg][pos * kv_width ..][0..kv_width]));
                @memcpy(arena_bytes[pbase + 2 * cb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.ks[sg][pos * kv_heads ..][0..kv_heads]));
                @memcpy(arena_bytes[pbase + 2 * cb + sb + into * kv_heads * 4 ..][0 .. kv_heads * 4], std.mem.sliceAsBytes(self.vs[sg][pos * kv_heads ..][0..kv_heads]));
            }
            self.dev_pt[sg] = try self.rig.input(std.mem.sliceAsBytes(pt));
            var tm: [16]u16 = @splat(0);
            var td: [16]i32 = @splat(0);
            makeTree(self.nrs[sg], &tm, &td);
            for (0..self.nrs[sg]) |r| {
                const rr = self.row0s[sg] + r;
                self.anc[rr] = if (self.tree) tm[r] else (@as(u16, 1) << @intCast(r + 1)) - 1;
                anc_dev[rr] = if (self.tree and self.control) (@as(u16, 1) << @intCast(r + 1)) - 1 else self.anc[rr];
            }
        }
        self.dev_q = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev_arena = try self.rig.input(arena_bytes);
        self.dev_meta = try self.rig.input(std.mem.sliceAsBytes(metas[0..self.n_segs]));
        self.dev_anc = try self.rig.input(std.mem.sliceAsBytes(anc_dev[0..shape.rows]));
        self.out = try self.rig.output(shape.rows * q_width * 2);
        return true;
    }

    pub fn run(self: *I8SegsCase) !void {
        const cb = page_tokens * kv_width;
        const sb = page_tokens * kv_heads * 4;
        var sg = std.mem.zeroes(GqaSegsI8);
        for (0..self.n_segs) |i| {
            sg.meta[i] = self.dev_meta + i * 4;
            sg.pt[i] = self.dev_pt[i];
            sg.row0[i] = @intCast(self.row0s[i]);
            sg.rows[i] = @intCast(self.nrs[i]);
        }
        const sc: f32 = if (!self.tree and self.control) -attn_scale else attn_scale;
        var a: cuda.Args = .{};
        a.add(sg);
        for ([_]u64{ self.dev_q, self.dev_arena, self.dev_arena + cb, self.dev_arena + 2 * cb, self.dev_arena + 2 * cb + sb }) |v| a.add(v);
        if (self.tree) a.add(self.dev_anc);
        a.add(self.out);
        for ([_]usize{ q_heads, kv_heads, q_heads / kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(sc);
        a.add(@as(i64, @intCast(layer_page_bytes)));
        try cuda.launch.launch(self.fn_k, .{
            .grid = .{ .x = @intCast(self.n_segs), .y = kv_heads * (q_heads / kv_heads / 4), .z = 1 },
            .block = .{ .x = 128 },
            .shared = pattn_smem,
        }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *I8SegsCase, want: []f64, mag: []f64) !void {
        const a = self.arena.?.allocator();
        for (0..self.n_segs) |sg| {
            const p0 = self.p0s[sg];
            const max_n = p0 + self.nrs[sg];
            const ckc = try a.alloc(i8, max_n * kv_width);
            const cvc = try a.alloc(i8, max_n * kv_width);
            const cks = try a.alloc(f32, max_n * kv_heads);
            const cvs = try a.alloc(f32, max_n * kv_heads);
            @memcpy(ckc[0 .. p0 * kv_width], self.kc[sg][0 .. p0 * kv_width]);
            @memcpy(cvc[0 .. p0 * kv_width], self.vc[sg][0 .. p0 * kv_width]);
            @memcpy(cks[0 .. p0 * kv_heads], self.ks[sg][0 .. p0 * kv_heads]);
            @memcpy(cvs[0 .. p0 * kv_heads], self.vs[sg][0 .. p0 * kv_heads]);
            for (0..self.nrs[sg]) |r| {
                const rr = self.row0s[sg] + r;
                var n_vis = p0;
                const mask = self.anc[rr];
                for (0..self.nrs[sg]) |k| {
                    if (((mask >> @intCast(k)) & 1) == 0) continue;
                    const src = p0 + k;
                    @memcpy(ckc[n_vis * kv_width ..][0..kv_width], self.kc[sg][src * kv_width ..][0..kv_width]);
                    @memcpy(cvc[n_vis * kv_width ..][0..kv_width], self.vc[sg][src * kv_width ..][0..kv_width]);
                    @memcpy(cks[n_vis * kv_heads ..][0..kv_heads], self.ks[sg][src * kv_heads ..][0..kv_heads]);
                    @memcpy(cvs[n_vis * kv_heads ..][0..kv_heads], self.vs[sg][src * kv_heads ..][0..kv_heads]);
                    n_vis += 1;
                }
                ref.refAttnRow(.int8, self.q[rr * q_width ..][0..q_width], ckc, cvc, cks, cvs, null, n_vis, want[rr * q_width ..][0..q_width], mag[rr * q_width ..][0..q_width]);
            }
        }
    }

    pub fn bounds(self: *I8SegsCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        for (want, mag, allow) |w, m, *l| l.* = @max(l.*, m * 0x1p-7 + @abs(w) * 0x1p-8 + 1e-6);
    }

    pub fn simulate(self: *I8SegsCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.nrs[0]) |r| {
            const n_vis = self.p0s[0] + @popCount(self.anc[r]);
            ref.simAttnRow(.int8, self.vc[0], self.vs[0], null, n_vis, acc, order, out[r * q_width ..][0..q_width]);
        }
    }
};

pub const Set = struct {
    win: ?wa.WindowAttention = null,
    kv8_mod: ?cuda.Module = null,
    wattn: [4]WattnSegsCase = undefined,
    i8: [4]I8SegsCase = undefined,
    used: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.win = try wa.WindowAttention.load(gpu.d);
        self.kv8_mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_kv8);
        const s_fn = try self.kv8_mod.?.function("tf_mg_attn_gqa_128_i8_wht_segs");
        try s_fn.allowDynamicShared(pattn_smem);
        const t_fn = try self.kv8_mod.?.function("tf_mg_attn_gqa_128_i8_wht_tree_segs");
        try t_fn.allowDynamicShared(pattn_smem);
        const cfgs = [4]struct { bool, bool }{ .{ false, false }, .{ false, true }, .{ true, false }, .{ true, true } };
        for (&self.wattn, cfgs) |*x, cfg| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .win_mod = &self.win.?, .tree = cfg[0], .control = cfg[1] };
            try kernels.append(gpu.gpa, x.kernel());
        }
        for (&self.i8, cfgs) |*x, cfg| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_k = if (cfg[0]) t_fn else s_fn, .tree = cfg[0], .control = cfg[1] };
            try kernels.append(gpu.gpa, x.kernel());
        }
        self.used = true;
    }

    pub fn deinit(self: *Set) void {
        if (self.used) {
            for (&self.wattn) |*x| x.deinit();
            for (&self.i8) |*x| x.deinit();
        }
        if (self.kv8_mod) |*m| m.unload();
        if (self.win) |*w| w.unload();
    }
};
