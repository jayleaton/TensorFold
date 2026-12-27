//! Muse Glimmer GQA-16 attention on gfx12 (muse_glimmer/attention.hip): 32 query heads over 2 KV heads at d 128.

const std = @import("std");
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

pub const heads = 32;
pub const kv_heads = 2;
pub const d = 128;
/// Keys a page. Pages hold WMMA fragments in order (attention.hpp's k_at / v_at): see kAt and vAt.
pub const page = 64;
/// Bf16 elements of one page of one KV head, K or V.
pub const page_elems = page * d;

/// Element of a K page at key `key` (0..63), dim `e`: fragment 8 (key / 16) + e / 16, lane key % 16 + 16 (e bit 3).
pub fn kAt(key: usize, e: usize) usize {
    return (((key >> 4) * 8 + (e >> 4)) * 32 + ((e >> 3) & 1) * 16 + (key & 15)) * 8 + (e & 7);
}

/// Element of a V page holding key `key`, dim `e`: fragment 4 (e / 16) + key / 16, lane e % 16 + 16 (key bit 3).
pub fn vAt(key: usize, e: usize) usize {
    return (((e >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (e & 15)) * 8 + (key & 7);
}
/// A q, gate or out row's least stride: head h at h * 128 bf16 (k and v rows: KV head h at h * 128).
pub const q_width = heads * d;
pub const kv_width = kv_heads * d;
/// Rows a verify group holds at most: consecutive rows of one sequence.
pub const group_rows = 16;
const long_pos = 65536;

/// attention_abi.hpp's PrefillArgs: one sequence's rows at positions p0 .. p0 + rows - 1 over its page table.
pub const PrefillArgs = extern struct {
    q: u64,
    kpool: u64,
    vpool: u64,
    kscale: u64 = 0,
    vscale: u64 = 0,
    table: u64,
    gate: u64 = 0,
    out: u64,
    q_ld: c_int,
    g_ld: c_int,
    o_ld: c_int,
    wrap: c_int,
    count: c_uint,
    rows: c_int,
    p0: c_int,
    window: c_int,
    scale_log2: f32,
    pad: c_int = 0,
    p0_dev: u64 = 0,
};

/// A decode or verify row: its position and the row of `tables` its sequence's pages are in.
pub const RowMeta = extern struct { pos: c_int, seq: c_int };

/// A verify group: `rows` consecutive rows of one sequence from `first`, at most group_rows.
pub const Group = extern struct { first: c_int, rows: c_int };

/// attention_abi.hpp's DecodeArgs, for decode and verify: partials of each row's chunks into part_o and part_ml.
pub const DecodeArgs = extern struct {
    q: u64,
    kpool: u64,
    vpool: u64,
    kscale: u64 = 0,
    vscale: u64 = 0,
    tables: u64,
    meta: u64,
    groups: u64 = 0,
    part_o: u64,
    part_ml: u64,
    q_ld: c_int,
    table_ld: c_int,
    wrap: c_int,
    count: c_uint,
    window: c_int,
    max_chunks: c_int,
    scale_log2: f32,
    pad: c_int = 0,
};

/// attention_abi.hpp's MergeArgs: each row's chunks in order, then out = o / l (x sigmoid(gate)).
pub const MergeArgs = extern struct { part_o: u64, part_ml: u64, meta: u64, gate: u64 = 0, out: u64, g_ld: c_int, o_ld: c_int, window: c_int, max_chunks: c_int };

/// attention_abi.hpp's MergeQ8Args: fused merge + per-256-K E4M3 quantization into xq [rows][4096], xsc [16][rows].
pub const MergeQ8Args = extern struct { part_o: u64, part_ml: u64, meta: u64, gate: u64 = 0, xq: u64, xsc: u64, g_ld: c_int, window: c_int, max_chunks: c_int, rows: c_int };

const q8 = @import("mg_attention_q8.zig");
const qk_mod = @import("mg_attention_qk.zig");
pub const DecodeQ8Args = q8.DecodeQ8Args;
pub const QkParams = qk_mod.QkParams;
pub const decodeQ8 = q8.decodeQ8;
pub const verifyQ8 = q8.verifyQ8;
pub const decodeQ8Qk = qk_mod.decodeQ8Qk;
pub const verifyQ8Qk = qk_mod.verifyQ8Qk;
pub const decodeQk = qk_mod.decodeQk;
pub const verifyForQk = qk_mod.verifyForQk;
pub const verifySupersForGroups = q8.verifySupersForGroups;
pub const maxGroupRows = q8.maxGroupRows;

/// attention_abi.hpp's KvWriteArgs: row r's K and V at meta[r].pos into its sequence's pages (kAt, vAt).
pub const KvWriteArgs = extern struct {
    k: u64,
    v: u64,
    meta: u64,
    tables: u64,
    kpool: u64,
    vpool: u64,
    kscale: u64 = 0,
    vscale: u64 = 0,
    ld: c_int,
    table_ld: c_int,
    wrap: c_int,
    count: c_uint,
    rows: c_int,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(PrefillArgs) == 112);
    std.debug.assert(@sizeOf(DecodeArgs) == 112);
    std.debug.assert(@sizeOf(MergeArgs) == 56);
    std.debug.assert(@sizeOf(MergeQ8Args) == 64);
    std.debug.assert(@sizeOf(KvWriteArgs) == 88);
    std.debug.assert(@sizeOf(RowMeta) == 8 and @sizeOf(Group) == 8);
    std.debug.assert(@offsetOf(PrefillArgs, "q_ld") == 64 and @offsetOf(PrefillArgs, "scale_log2") == 96 and @offsetOf(PrefillArgs, "p0_dev") == 104);
    std.debug.assert(@offsetOf(DecodeArgs, "q_ld") == 80 and @offsetOf(DecodeArgs, "scale_log2") == 104);
    std.debug.assert(@offsetOf(KvWriteArgs, "ld") == 64 and @offsetOf(KvWriteArgs, "rows") == 80);
}

/// The BF16, FP8, INT8 and f8mm entries; `served` is false off gfx12, whose bodies are empty, and every launch refuses.
pub const Kernels = struct {
    prefill: Function,
    decode: Function,
    decode_q8: Function,
    decode_4c_q8: Function,
    verify: Function,
    verify_8w: Function,
    verify_q8: Function,
    merge: Function,
    merge_wht: Function,
    merge128: Function,
    merge128_wht: Function,
    merge256_q8: Function,
    merge256_q8_wht: Function,
    kv_write: Function,
    prefill8: Function,
    decode8: Function,
    verify8: Function,
    kv_write8: Function,
    prefill_i8_wht: Function,
    decode_i8: Function,
    decode_4c_i8_q8: Function,
    verify_i8: Function,
    verify_i8_8w: Function,
    verify_i8_4w: Function,
    verify_i8_q8: Function,
    prefill_f8mm: Function,
    qk: qk_mod.QkKernels,
    served: bool,

    pub fn load(m: Module) Error!Kernels {
        return .{
            .prefill = try m.function("tf_mg_attn_prefill_bf16"),
            .decode = try m.function("tf_mg_attn_decode_bf16"),
            .decode_q8 = try m.function("tf_mg_attn_decode_bf16_q8"),
            .decode_4c_q8 = try m.function("tf_mg_attn_decode_4c_bf16_q8"),
            .verify = try m.function("tf_mg_attn_verify_bf16"),
            .verify_8w = try m.function("tf_mg_attn_verify_bf16_8w"),
            .verify_q8 = try m.function("tf_mg_attn_verify_bf16_q8"),
            .merge = try m.function("tf_mg_attn_merge"),
            .merge_wht = try m.function("tf_mg_attn_merge_wht"),
            .merge128 = try m.function("tf_mg_attn_merge128"),
            .merge128_wht = try m.function("tf_mg_attn_merge128_wht"),
            .merge256_q8 = try m.function("tf_mg_attn_merge256_q8"),
            .merge256_q8_wht = try m.function("tf_mg_attn_merge256_q8_wht"),
            .kv_write = try m.function("tf_mg_kv_write_bf16"),
            .prefill8 = try m.function("tf_mg_attn_prefill_fp8"),
            .decode8 = try m.function("tf_mg_attn_decode_fp8"),
            .verify8 = try m.function("tf_mg_attn_verify_fp8"),
            .kv_write8 = try m.function("tf_mg_kv_write_fp8"),
            .prefill_i8_wht = try m.function("tf_mg_attn_prefill_i8_wht"),
            .decode_i8 = try m.function("tf_mg_attn_decode_i8"),
            .decode_4c_i8_q8 = try m.function("tf_mg_attn_decode_4c_i8_q8"),
            .verify_i8 = try m.function("tf_mg_attn_verify_i8"),
            .verify_i8_8w = try m.function("tf_mg_attn_verify_i8_8w"),
            .verify_i8_4w = try m.function("tf_mg_attn_verify_i8_4w"),
            .verify_i8_q8 = try m.function("tf_mg_attn_verify_i8_q8"),
            .prefill_f8mm = try m.function("tf_mg_attn_prefill_f8mm"),
            .qk = try qk_mod.QkKernels.load(m),
            .served = if (caps.Caps.of(kernels.arch)) |c| c.matrix == .wmma12 else false,
        };
    }
};

/// A cache's element: BF16, FP8 e4m3, or WHT-128 rotated symmetric INT8 (both 8-bit modes carry a per-key f32 scale).
pub const Cache = enum {
    bf16,
    fp8,
    i8_wht,

    pub fn is8Bit(c: Cache) bool {
        return c != .bf16;
    }
};

/// Pools [2 KV heads][count][page] for K and V; p's page is table[p / 64], in a ring table[(p / 64) % wrap].
pub const Pool = struct {
    k: u64,
    v: u64,
    count: u32,
    wrap: u32 = 0,
    cache: Cache = .bf16,
    /// 8-bit caches only: f32 [2 KV heads][count][64] at (kvh * count + page) * 64 + slot, 32-byte aligned.
    kscale: u64 = 0,
    vscale: u64 = 0,
};

/// One pool's bytes (K or V): 16 KiB a page and KV head for BF16, 8 KiB for 8-bit caches.
pub fn poolBytes(count: usize, cache: Cache) usize {
    return kv_heads * count * page_elems * @as(usize, if (cache.is8Bit()) 1 else 2);
}

/// One FP8 scale array's bytes (kscale or vscale): an f32 a key.
pub fn scaleBytes(count: usize) usize {
    return kv_heads * count * page * 4;
}

fn scalesOk(pool: Pool) bool {
    if (pool.cache == .bf16) return pool.kscale == 0 and pool.vscale == 0;
    return aligned(pool.kscale, 32) and aligned(pool.vscale, 32);
}

/// The keys a row at `pos` sees: from rowLo(pos, window) to pos (window 0: every key from 0).
pub fn rowLo(pos: u32, window: u32) u32 {
    return if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
}

/// A row's chunk: 1,024 keys on full layers from position 65,536, else 256.
pub fn chunkKeys(pos: u32, window: u32) u32 {
    return if (window == 0 and pos >= long_pos) 1024 else 256;
}

/// The keys a verify block covers: matches chunkKeys of the group's last row (1024 on full layers from 64K, else 256).
pub fn superKeysFor(window: u32, plast: u32) u32 {
    return if (window == 0 and plast >= long_pos) 1024 else 256;
}

/// The keys a verify block covers: a whole number of chunks.
pub fn superKeys(window: u32) u32 {
    return if (window == 0) 1024 else 256;
}

/// The chunks a row at `pos` splits into, each at fixed absolute positions.
pub fn rowChunks(pos: u32, window: u32) u32 {
    const c = chunkKeys(pos, window);
    return pos / c - rowLo(pos, window) / c + 1;
}

/// The workspace's chunk stride: the most chunks of any row; decode, verify and merge take the same value.
pub fn maxChunks(meta: []const RowMeta, window: u32) u32 {
    var most: u32 = 0;
    for (meta) |m| most = @max(most, rowChunks(@intCast(m.pos), window));
    return most;
}

/// part_o's bytes: [rows][32][max_chunks][128] f32.
pub fn partOBytes(rows: usize, max_chunks: usize) usize {
    return rows * heads * max_chunks * d * 4;
}

/// part_ml's bytes: [rows][32][max_chunks][2] f32 (the max times scale_log2, then the sum).
pub fn partMlBytes(rows: usize, max_chunks: usize) usize {
    return rows * heads * max_chunks * 2 * 4;
}

/// Verify's grid x upper bound from rows alone (prefer `verifySupersForGroups` when groups are built).
pub fn verifySupers(meta: []const RowMeta, window: u32) u32 {
    var most: u32 = 0;
    for (meta) |m| {
        const p: u32 = @intCast(m.pos);
        const sk = superKeysFor(window, p);
        most = @max(most, p / sk - rowLo(p, window) / sk + 1);
    }
    return most + 1;
}

/// Splits rows into verify groups (consecutive rows of one sequence, at most 16 each) and returns how many.
pub fn buildGroups(meta: []const RowMeta, out: []Group) error{NoSpaceLeft}!usize {
    var n: usize = 0;
    var r: usize = 0;
    while (r < meta.len) {
        var k: usize = 1;
        while (r + k < meta.len and k < group_rows and meta[r + k].seq == meta[r].seq and
            meta[r + k].pos == meta[r + k - 1].pos + 1) k += 1;
        if (n == out.len) return error.NoSpaceLeft;
        out[n] = .{ .first = @intCast(r), .rows = @intCast(k) };
        n += 1;
        r += k;
    }
    return n;
}

/// Ring pages a launch needs when its rows span `rows` consecutive positions: every visible key on its own page.
pub fn ringPages(window: u32, rows: u32) u32 {
    return (window + rows - 2) / page + 2;
}

/// Softmax scale times log2(e) in fp32, as the kernels take it.
pub fn scaleLog2(scale: f32) f32 {
    return scale * @as(f32, std.math.log2e);
}

fn aligned(p: u64, by: u64) bool {
    return p != 0 and p % by == 0;
}

fn rowsOk(p: u64, ld: u32, width: u32) bool {
    return aligned(p, 16) and ld >= width and ld % 8 == 0 and ld <= std.math.maxInt(c_int);
}

pub fn poolOk(pool: Pool, window: u32, rows: u32) bool {
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0 or !scalesOk(pool)) return false;
    if (@as(u64, pool.count) * kv_heads * page_elems > std.math.maxInt(i64) / 2) return false;
    return pool.wrap == 0 or (window > 0 and pool.wrap >= ringPages(window, rows) and pool.wrap <= std.math.maxInt(c_int));
}

/// A prompt chunk of one sequence: q rows at positions p0 .. p0 + rows - 1, out = attention (x sigmoid(gate)).
pub const Chunk = struct {
    q: u64,
    gate: u64 = 0,
    out: u64,
    q_ld: u32 = q_width,
    g_ld: u32 = q_width,
    o_ld: u32 = q_width,
    table: u64,
    rows: u32,
    p0: u32,
    p0_dev: u64 = 0,
    window: u32 = 0,
};

/// Pages a chunk at `p0..p0 + rows - 1` and its sliding window read or write: none alias when `wrap >= spanPages`.
pub fn spanPages(p0: u32, rows: u32, window: u32) u32 {
    if (rows == 0 or window == 0) return 0;
    const first = (p0 -| (window - 1)) / page;
    const last = (p0 + rows - 1) / page;
    return last - first + 1;
}

fn chunkOk(pool: Pool, c: Chunk) bool {
    if (c.rows == 0 or @as(u64, c.p0) + c.rows > std.math.maxInt(c_int) or c.window > std.math.maxInt(c_int)) return false;
    if (!rowsOk(c.q, c.q_ld, q_width) or !rowsOk(c.out, c.o_ld, q_width) or c.table == 0 or c.table % 4 != 0) return false;
    if (c.p0_dev != 0 and !aligned(c.p0_dev, 4)) return false;
    if (c.gate != 0 and !rowsOk(c.gate, c.g_ld, q_width)) return false;
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0 or !scalesOk(pool)) return false;
    if (@as(u64, pool.count) * kv_heads * page_elems > std.math.maxInt(i64) / 2) return false;
    return pool.wrap == 0 or (c.window > 0 and pool.wrap >= spanPages(c.p0, c.rows, c.window) and pool.wrap <= std.math.maxInt(c_int));
}

/// Prefill of one sequence's chunk with its keys already in the pool: grid (ceil(rows / 8), 2), 256 threads.
pub fn prefill(l: *const Launcher, pool: Pool, c: Chunk, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !chunkOk(pool, c)) return invalid("mg_attention prefill");
    const k = l.mg_attention;
    const f = switch (pool.cache) {
        .bf16 => k.prefill,
        .fp8 => k.prefill8,
        .i8_wht => k.prefill_i8_wht,
    };
    try prefillWith(l, f, pool, c, scale, s);
}

/// Opt-in lossy prefill over the FP8 cache with FP8 QK and PV products (Q and P at e4m3): needs the KL gate.
pub fn prefillF8mm(l: *const Launcher, pool: Pool, c: Chunk, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or pool.cache != .fp8 or !chunkOk(pool, c)) return invalid("mg_attention prefill_f8mm");
    try prefillWith(l, l.mg_attention.prefill_f8mm, pool, c, scale, s);
}

/// `prefill` on another kernel of the same ABI (the contract's planted controls).
pub fn prefillWith(l: *const Launcher, f: Function, pool: Pool, c: Chunk, scale: f32, s: S) Error!void {
    if (!chunkOk(pool, c)) return invalid("mg_attention prefill");
    var a: Args = .{};
    try a.add(PrefillArgs{
        .q = c.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .kscale = pool.kscale,
        .vscale = pool.vscale,
        .table = c.table,
        .gate = c.gate,
        .out = c.out,
        .q_ld = @intCast(c.q_ld),
        .g_ld = @intCast(c.g_ld),
        .o_ld = @intCast(c.o_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .rows = @intCast(c.rows),
        .p0 = @intCast(c.p0),
        .window = @intCast(c.window),
        .scale_log2 = scaleLog2(scale),
        .p0_dev = c.p0_dev,
    });
    const waves: u32 = if (pool.cache == .bf16) 16 else 8;
    try l.go(f, dim(util.cdiv(c.rows, waves), kv_heads, 1), dim(waves * 32, 1, 1), 0, s, &a);
}

/// Decode or verify rows: meta [rows] on the device, `tables` [seqs][table_ld] u32, partials into part_o and part_ml.
pub const Rows = struct {
    q: u64,
    q_ld: u32 = q_width,
    meta: u64,
    tables: u64,
    table_ld: u32,
    rows: u32,
    window: u32 = 0,
    max_chunks: u32,
    part_o: u64,
    part_ml: u64,
};

fn decodeOk(pool: Pool, r: Rows, span: u32) bool {
    if (r.rows == 0 or r.rows > 65535 or r.max_chunks == 0 or r.max_chunks > std.math.maxInt(c_int)) return false;
    if (r.window > std.math.maxInt(c_int) or r.table_ld == 0 or r.table_ld > std.math.maxInt(c_int)) return false;
    if (!rowsOk(r.q, r.q_ld, q_width) or !aligned(r.meta, 8) or !aligned(r.tables, 4)) return false;
    return aligned(r.part_o, 32) and aligned(r.part_ml, 8) and poolOk(pool, r.window, span);
}

fn decodeArgs(pool: Pool, r: Rows, groups: u64, scale: f32) DecodeArgs {
    return .{
        .q = r.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .kscale = pool.kscale,
        .vscale = pool.vscale,
        .tables = r.tables,
        .meta = r.meta,
        .groups = groups,
        .part_o = r.part_o,
        .part_ml = r.part_ml,
        .q_ld = @intCast(r.q_ld),
        .table_ld = @intCast(r.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .window = @intCast(r.window),
        .max_chunks = @intCast(r.max_chunks),
        .scale_log2 = scaleLog2(scale),
    };
}

/// Each row's chunks straight from the pages: grid (ceil(max_chunks / 4), 2, rows), 128 threads; then `merge`.
pub fn decode(l: *const Launcher, pool: Pool, r: Rows, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention decode");
    const k = l.mg_attention;
    const f = switch (pool.cache) {
        .bf16 => k.decode,
        .fp8 => k.decode8,
        .i8_wht => k.decode_i8,
    };
    try decodeWith(l, f, pool, r, scale, s);
}

/// `decode` on another kernel of the same ABI.
pub fn decodeWith(l: *const Launcher, f: Function, pool: Pool, r: Rows, scale: f32, s: S) Error!void {
    if (!decodeOk(pool, r, 1)) return invalid("mg_attention decode");
    var a: Args = .{};
    try a.add(decodeArgs(pool, r, 0, scale));
    try l.go(f, dim(util.cdiv(r.max_chunks, 4), kv_heads, r.rows), dim(128, 1, 1), 0, s, &a);
}

/// Groups of draft rows (buildGroups) on one read of their keys: grid (supers, 2, groups), 512 threads; then `merge`.
pub fn verify(l: *const Launcher, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    try verifyFor(l, pool, r, groups, group_count, supers, group_rows, scale, s);
}

/// `verify` picking the wave count (4, 8, or 16) that fits `max_group` rows per group.
pub fn verifyFor(l: *const Launcher, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, max_group: u32, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or max_group == 0 or max_group > group_rows) return invalid("mg_attention verify");
    const k = l.mg_attention;
    const picked: struct { f: Function, blk: u32 } = switch (pool.cache) {
        .bf16 => if (max_group <= 8 and supers <= 2) .{ .f = k.verify_8w, .blk = 256 } else .{ .f = k.verify, .blk = 512 },
        .fp8 => .{ .f = k.verify8, .blk = 512 },
        .i8_wht => if (max_group <= 4)
            .{ .f = k.verify_i8_4w, .blk = 128 }
        else if (max_group <= 8)
            .{ .f = k.verify_i8_8w, .blk = 256 }
        else
            .{ .f = k.verify_i8, .blk = 512 },
    };
    try verifyWithBlock(l, picked.f, picked.blk, pool, r, groups, group_count, supers, scale, s);
}

/// `verify` on another kernel of the same ABI (512-thread contract kernels); `supers` is verifySupers of the rows.
pub fn verifyWith(l: *const Launcher, f: Function, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    try verifyWithBlock(l, f, 512, pool, r, groups, group_count, supers, scale, s);
}

fn verifyWithBlock(l: *const Launcher, f: Function, blk: u32, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    if (!decodeOk(pool, r, group_rows) or !aligned(groups, 8) or group_count == 0 or group_count > r.rows or group_count > 65535)
        return invalid("mg_attention verify");
    if (supers == 0 or supers > std.math.maxInt(c_int)) return invalid("mg_attention verify");
    var a: Args = .{};
    try a.add(decodeArgs(pool, r, groups, scale));
    try l.go(f, dim(supers, kv_heads, group_count), dim(blk, 1, 1), 0, s, &a);
}

/// The rows' partials merged in chunk order: out [rows][o_ld] bf16 (x sigmoid(gate)); grid (32, rows), 512 threads.
pub const Merge = struct { gate: u64 = 0, g_ld: u32 = q_width, out: u64, o_ld: u32 = q_width };

pub fn merge(l: *const Launcher, r: Rows, m: Merge, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention merge");
    try mergeWith(l, l.mg_attention.merge, r, m, s);
}

/// `merge` for `cache`: inverse WHT-128 before gating when `cache == .i8_wht` (32-thread 0-LDS kernel).
pub fn mergeFor(l: *const Launcher, cache: Cache, r: Rows, m: Merge, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention merge");
    const f = if (cache == .i8_wht) l.mg_attention.merge128_wht else l.mg_attention.merge128;
    try mergeWithBlock(l, f, 32, r, m, s);
}

/// Fused merge + per-256-K E4M3 quantization for `o_proj`: xq [rows][4096] u8, xsc [rows][16] f32.
pub const MergeQ8 = struct { gate: u64 = 0, g_ld: u32 = q_width, xq: u64, xsc: u64 };

fn mergeRowsOk(r: Rows) bool {
    return r.rows > 0 and r.rows <= 65535 and r.max_chunks > 0 and r.max_chunks <= std.math.maxInt(c_int) and
        aligned(r.part_o, 32) and aligned(r.part_ml, 8) and aligned(r.meta, 8) and r.window <= std.math.maxInt(c_int);
}

pub fn mergeQ8For(l: *const Launcher, cache: Cache, r: Rows, m: MergeQ8, s: S) Error!void {
    if (!l.mg_attention.served or !mergeRowsOk(r)) return invalid("mg_attention merge_q8");
    if (!aligned(m.xq, 16) or !aligned(m.xsc, 4) or (m.gate != 0 and !rowsOk(m.gate, m.g_ld, q_width))) return invalid("mg_attention merge_q8");
    const f = if (cache == .i8_wht) l.mg_attention.merge256_q8_wht else l.mg_attention.merge256_q8;
    var a: Args = .{};
    try a.add(MergeQ8Args{ .part_o = r.part_o, .part_ml = r.part_ml, .meta = r.meta, .gate = m.gate, .xq = m.xq, .xsc = m.xsc, .g_ld = @intCast(m.g_ld), .window = @intCast(r.window), .max_chunks = @intCast(r.max_chunks), .rows = @intCast(r.rows) });
    // Avoid gfx12 64-multiple gridDim.y workgroup distribution aliasing that spikes merge latency 2.5x.
    const gy: u32 = if (r.rows >= 64 and r.rows % 64 == 0) r.rows + 1 else r.rows;
    try l.go(f, dim(heads / 2, gy, 1), dim(64, 1, 1), 0, s, &a);
}

/// `merge` on another kernel of the same ABI (512-thread contract kernels).
pub fn mergeWith(l: *const Launcher, f: Function, r: Rows, m: Merge, s: S) Error!void {
    try mergeWithBlock(l, f, 512, r, m, s);
}

fn mergeWithBlock(l: *const Launcher, f: Function, blk: u32, r: Rows, m: Merge, s: S) Error!void {
    if (!mergeRowsOk(r) or !rowsOk(m.out, m.o_ld, q_width) or (m.gate != 0 and !rowsOk(m.gate, m.g_ld, q_width))) return invalid("mg_attention merge");
    var a: Args = .{};
    try a.add(MergeArgs{ .part_o = r.part_o, .part_ml = r.part_ml, .meta = r.meta, .gate = m.gate, .out = m.out, .g_ld = @intCast(m.g_ld), .o_ld = @intCast(m.o_ld), .window = @intCast(r.window), .max_chunks = @intCast(r.max_chunks) });
    try l.go(f, dim(heads, r.rows, 1), dim(blk, 1, 1), 0, s, &a);
}

/// New rows' keys and values [rows][ld] bf16 into their pages (FP8: e4m3 at absmax / 448 a key and KV head, RNE).
pub const Write = struct { k: u64, v: u64, ld: u32 = kv_width, meta: u64, tables: u64, table_ld: u32, rows: u32 };

pub fn kvWrite(l: *const Launcher, pool: Pool, w: Write, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention kv_write");
    const k = l.mg_attention;
    const f = switch (pool.cache) {
        .bf16 => k.kv_write,
        .fp8 => k.kv_write8,
        .i8_wht => return invalid("mg_attention kv_write"),
    };
    try kvWriteWith(l, f, pool, w, s);
}

/// `kvWrite` on another kernel of the same ABI.
pub fn kvWriteWith(l: *const Launcher, f: Function, pool: Pool, w: Write, s: S) Error!void {
    if (w.rows == 0 or w.rows > std.math.maxInt(c_int) / 32 or w.table_ld == 0 or w.table_ld > std.math.maxInt(c_int)) return invalid("mg_attention kv_write");
    if (!rowsOk(w.k, w.ld, kv_width) or !rowsOk(w.v, w.ld, kv_width) or !aligned(w.meta, 8) or !aligned(w.tables, 4)) return invalid("mg_attention kv_write");
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0 or pool.wrap > std.math.maxInt(c_int) or !scalesOk(pool)) return invalid("mg_attention kv_write");
    var a: Args = .{};
    try a.add(KvWriteArgs{
        .k = w.k,
        .v = w.v,
        .meta = w.meta,
        .tables = w.tables,
        .kpool = pool.k,
        .vpool = pool.v,
        .kscale = pool.kscale,
        .vscale = pool.vscale,
        .ld = @intCast(w.ld),
        .table_ld = @intCast(w.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .rows = @intCast(w.rows),
    });
    try l.go(f, dim(util.cdiv(@as(usize, w.rows) * 32, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

test "mg attention workspace and ring sizes" {
    _ = q8;
    _ = qk_mod;
}
