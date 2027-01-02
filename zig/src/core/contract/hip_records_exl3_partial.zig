//! Gate 5 records for K-sharded EXL3 wave-partial linear and cross-rank wave finishing kernels.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn launch(comptime symbol: []const u8, threads: u32, dynamic: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{
        .launch = .{ .name = "exl3 " ++ symbol, .symbol = symbol, .image = "exl3", .threads = threads, .dynamic = dynamic },
        .usage = usage,
    };
}

fn partial(comptime k2: u32, comptime lw: u32, u: [limits.rdna.len][2]u32) Record {
    var with: [limits.rdna.len][3]u32 = undefined;
    const lds = lw * (k2 * 128 + 512);
    for (&with, u) |*x, v| x.* = .{ v[0], v[1], lds };
    return launch(std.fmt.comptimePrint("tf_exl3_linear_partial_k{d}_w{d}", .{ k2, lw }), lw * 32, 0, with);
}

pub const records = [_]Record{
    partial(4, 1, .{ .{ 192, 30 }, .{ 192, 30 }, .{ 192, 30 }, .{ 192, 34 } }),
    partial(4, 2, .{ .{ 203, 30 }, .{ 203, 30 }, .{ 203, 30 }, .{ 203, 32 } }),
    partial(4, 4, .{ .{ 203, 30 }, .{ 203, 30 }, .{ 203, 30 }, .{ 203, 32 } }),
    partial(6, 1, .{ .{ 195, 30 }, .{ 195, 30 }, .{ 195, 30 }, .{ 195, 34 } }),
    partial(6, 2, .{ .{ 206, 30 }, .{ 206, 30 }, .{ 206, 30 }, .{ 206, 32 } }),
    partial(6, 4, .{ .{ 206, 30 }, .{ 206, 30 }, .{ 206, 30 }, .{ 206, 32 } }),
    partial(8, 1, .{ .{ 195, 30 }, .{ 195, 30 }, .{ 195, 30 }, .{ 195, 34 } }),
    partial(8, 2, .{ .{ 206, 30 }, .{ 206, 30 }, .{ 206, 30 }, .{ 206, 32 } }),
    partial(8, 4, .{ .{ 206, 30 }, .{ 206, 30 }, .{ 206, 30 }, .{ 206, 32 } }),
    partial(10, 1, .{ .{ 199, 30 }, .{ 199, 30 }, .{ 199, 30 }, .{ 199, 34 } }),
    partial(10, 2, .{ .{ 210, 30 }, .{ 210, 30 }, .{ 210, 30 }, .{ 210, 32 } }),
    partial(10, 4, .{ .{ 210, 30 }, .{ 210, 30 }, .{ 210, 30 }, .{ 210, 32 } }),
    partial(12, 1, .{ .{ 200, 30 }, .{ 200, 30 }, .{ 200, 30 }, .{ 200, 34 } }),
    partial(12, 2, .{ .{ 211, 30 }, .{ 211, 30 }, .{ 211, 30 }, .{ 211, 32 } }),
    partial(12, 4, .{ .{ 211, 30 }, .{ 211, 30 }, .{ 211, 30 }, .{ 211, 32 } }),
    partial(16, 1, .{ .{ 203, 30 }, .{ 203, 30 }, .{ 203, 30 }, .{ 203, 34 } }),
    partial(16, 2, .{ .{ 214, 30 }, .{ 214, 30 }, .{ 214, 30 }, .{ 214, 32 } }),
    partial(16, 4, .{ .{ 214, 30 }, .{ 214, 30 }, .{ 214, 30 }, .{ 214, 32 } }),
    launch("tf_exl3_finish_waves", 128, 0, .{ .{ 26, 25, 0 }, .{ 26, 25, 0 }, .{ 26, 25, 0 }, .{ 26, 25, 0 } }),
};
