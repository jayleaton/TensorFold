//! K-sharded EXL3 wave-partial and cross-rank finishing launches (exl3/exl3_partial.hpp).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const most_yz = @import("../launch.zig").most_yz;

fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}

/// Local wave counts per rank when splitting single-rank `waves(K_full, N)` (4 or 8) across TP world 2, 4, or 8.
pub const local_wave_counts = [_]u32{ 1, 2, 4 };

pub const Fns = struct {
    linear_partial: [exl3.widths.len][local_wave_counts.len]Function,
    finish_waves: Function,

    pub fn load(m: Module) Error!Fns {
        var f: Fns = .{
            .linear_partial = undefined,
            .finish_waves = try m.function("tf_exl3_finish_waves"),
        };
        inline for (exl3.widths, 0..) |k2, i| {
            inline for (local_wave_counts, 0..) |lw, j| {
                f.linear_partial[i][j] = try m.function(
                    std.fmt.comptimePrint("tf_exl3_linear_partial_k{d}_w{d}", .{ k2, lw }),
                );
            }
        }
        return f;
    }
};

/// Index of `lw` in `local_wave_counts`, null for unsupported local wave counts.
pub fn localWaveIndex(lw: u32) ?usize {
    return std.mem.indexOfScalar(u32, &local_wave_counts, lw);
}

/// Whether `[waves, rows, n]` fp32 wave partials fit in the kernels' signed 64-bit byte offsets.
pub fn partialSpans(waves: usize, rows: usize, n: usize) bool {
    const most: u64 = std.math.maxInt(c_longlong);
    const mn = std.math.mul(u64, rows, n) catch return false;
    const elems = std.math.mul(u64, waves, mn) catch return false;
    const bytes = std.math.mul(u64, elems, 4) catch return false;
    return bytes <= most;
}

/// Unrotated wave partial sums `parts [lw, rows, n]` (fp32) of a K-sharded trellis block, bit-exact with `linear`.
pub fn linearPartial(
    l: *const Launcher,
    xh: u64,
    t: exl3.Trellis,
    parts: u64,
    rows: usize,
    k: usize,
    n: usize,
    lw: u32,
    s: S,
) Error!void {
    const wi = exl3.widthIndex(t.halves) orelse return invalid("exl3 linear partial width");
    const li = localWaveIndex(lw) orelse return invalid("exl3 linear partial waves");
    if (!exl3.fits(rows, k, n) or !partialSpans(lw, rows, n)) return invalid("exl3 linear partial");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 linear partial strides");
    const my = exl3.gridRowsY(rows, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(parts);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.partial.linear_partial[wi][li], dim(n / 128, my, 1), dim(lw * 32, 1, 1), 0, s, &a);
}

/// Sums gathered wave partials `[wk, rows, n]` in exact wave order `0..wk-1`, applies fwht128 + `kHadScale * svh`.
pub fn finishWaves(
    l: *const Launcher,
    parts: u64,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    n: usize,
    wk: u32,
    s: S,
) Error!void {
    if (wk == 0 or wk > std.math.maxInt(c_int)) return invalid("exl3 finish waves count");
    if (!exl3.fits(rows, 128, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 finish waves");
    if (!partialSpans(wk, rows, n)) return invalid("exl3 finish waves spans");
    const gy = @min(rows, most_yz);
    var a: Args = .{};
    try a.add(parts);
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(wk)));
    try l.go(l.exl3.partial.finish_waves, dim(cdiv(n / 128, 4), gy, 1), dim(128, 1, 1), 0, s, &a);
}

test "exl3 partial launches: local wave indices, spans, and shape refusals" {
    try std.testing.expectEqual(@as(?usize, 0), localWaveIndex(1));
    try std.testing.expectEqual(@as(?usize, 1), localWaveIndex(2));
    try std.testing.expectEqual(@as(?usize, 2), localWaveIndex(4));
    try std.testing.expectEqual(@as(?usize, null), localWaveIndex(0));
    try std.testing.expectEqual(@as(?usize, null), localWaveIndex(3));
    try std.testing.expectEqual(@as(?usize, null), localWaveIndex(8));
    try std.testing.expect(partialSpans(8, 512, 2560));
    try std.testing.expect(!partialSpans(std.math.maxInt(usize), 2, 128));
    const l: Launcher = undefined;
    const t = exl3.stored(0, 8, 256);
    try std.testing.expectError(error.Invalid, linearPartial(&l, 0, exl3.stored(0, 14, 256), 0, 4, 256, 256, 2, null));
    try std.testing.expectError(error.Invalid, linearPartial(&l, 0, t, 0, 4, 256, 256, 3, null));
    try std.testing.expectError(error.Invalid, linearPartial(&l, 0, t, 0, 0, 256, 256, 2, null));
    try std.testing.expectError(error.Invalid, linearPartial(&l, 0, t, 0, 4, 192, 256, 2, null));
    try std.testing.expectError(error.Invalid, finishWaves(&l, 0, 0, 0, 2, 4, 256, 0, null));
    try std.testing.expectError(error.Invalid, finishWaves(&l, 0, 0, 0, 1, 4, 256, 4, null));
    try std.testing.expectError(error.Invalid, finishWaves(&l, 0, 0, 0, 2, 4, 192, 4, null));
}
