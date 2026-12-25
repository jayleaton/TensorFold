//! SIMD bf16/f32 helpers for the draft-tree selector edge products.
const V = 16;
const VecU16 = @Vector(V, u16);
const VecU32 = @Vector(V, u32);
const VecF32 = @Vector(V, f32);

inline fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

inline fn bf32Vec(src: []align(1) const u16) VecF32 {
    return @bitCast(@as(VecU32, @as(VecU16, src[0..V].*)) << @splat(16));
}

/// Elementwise `out[k] = bf32(pred[k]) * wide(hp[k])` for `hp` of `[]const f32` or `[]align(1) const u16`.
pub fn mulPredHp(pred: []const u16, hp: anytype, out: []f32) void {
    const is_u16 = @typeInfo(@TypeOf(hp)).pointer.child == u16;
    var k: usize = 0;
    while (k + V <= out.len) : (k += V) {
        const hv: VecF32 = if (is_u16) bf32Vec(hp[k..]) else hp[k..][0..V].*;
        out[k..][0..V].* = bf32Vec(pred[k..]) * hv;
    }
    while (k < out.len) : (k += 1) out[k] = bf32(pred[k]) * (if (is_u16) bf32(hp[k]) else hp[k]);
}

/// Inner product `sum_k ph[k] * bf32(succ[k])` in f32 via 16-wide SIMD lanes plus scalar tail.
pub fn dotF32Bf16(ph: []const f32, succ: []const u16) f32 {
    var acc: VecF32 = @splat(0);
    var k: usize = 0;
    while (k + V <= ph.len) : (k += V) acc += @as(VecF32, ph[k..][0..V].*) * bf32Vec(succ[k..]);
    var edge: f32 = @reduce(.Add, acc);
    while (k < ph.len) : (k += 1) edge += ph[k] * bf32(succ[k]);
    return edge;
}
