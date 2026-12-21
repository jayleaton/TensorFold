//! Gate 5's records of elementwise.hpp's embedding gathers: tf_embed_dense (fp32/bf16 tables) and tf_embed_nvfp4.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{.{
    .launch = .{ .name = "embedding gather tf_embed_dense", .symbol = "tf_embed_dense", .image = "ops", .threads = 256 },
    .usage = .{
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 23, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
    },
}};

/// tf_embed_nvfp4 follows the frozen base, after the gfx12 WMMA records (hip_records.zig).
pub const nvfp4_records = [_]Record{.{
    .launch = .{ .name = "embedding gather tf_embed_nvfp4", .symbol = "tf_embed_nvfp4", .image = "ops", .threads = 256 },
    .usage = .{
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
        .{ .vgprs = 13, .sgprs = 24, .lds = 0, .private = 0, .bound = 1024, .wave = 32 },
    },
}};
