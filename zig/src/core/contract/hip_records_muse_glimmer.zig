//! Compiler-derived Muse Glimmer text launch usage on gfx1030, gfx1100, gfx1151 and gfx1201.
const Record = @import("hip_records.zig").Record;
pub const records = [_]Record{
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_embed_norm", .symbol = "tf_mg_embed_norm", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 21, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 21, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_rms", .symbol = "tf_mg_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 16, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 16, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_post_add_rms", .symbol = "tf_mg_post_add_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 21, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 21, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 19, .sgprs = 20, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows1", .symbol = "tf_mg_nvfp4_rows1", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 63, .sgprs = 15, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 92, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 92, .sgprs = 13, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 92, .sgprs = 13, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows2", .symbol = "tf_mg_nvfp4_rows2", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 63, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows3", .symbol = "tf_mg_nvfp4_rows3", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 63, .sgprs = 27, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows4", .symbol = "tf_mg_nvfp4_rows4", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 46, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 46, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 46, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 46, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows5", .symbol = "tf_mg_nvfp4_rows5", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 49, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 49, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 49, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 49, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows6", .symbol = "tf_mg_nvfp4_rows6", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 52, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 52, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 52, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 52, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows7", .symbol = "tf_mg_nvfp4_rows7", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 55, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_rows8", .symbol = "tf_mg_nvfp4_rows8", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 58, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 58, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 58, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 58, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nvfp4_dequant", .symbol = "tf_mg_nvfp4_dequant", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 22, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk", .symbol = "tf_mg_qk", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 19, .sgprs = 26, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 27, .sgprs = 28, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 19, .sgprs = 26, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 19, .sgprs = 27, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_attend", .symbol = "tf_mg_attend", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 53, .sgprs = 24, .lds = 45056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 53, .sgprs = 26, .lds = 45056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 52, .sgprs = 26, .lds = 45056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 52, .sgprs = 20, .lds = 45056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_combine_gate", .symbol = "tf_mg_combine_gate", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 11, .sgprs = 18, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 11, .sgprs = 18, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 19, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 16, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_swiglu", .symbol = "tf_mg_swiglu", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 10, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 10, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 10, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 10, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_softcap", .symbol = "tf_mg_softcap", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
};
