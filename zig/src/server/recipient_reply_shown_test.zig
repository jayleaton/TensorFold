//! What a recipient reply showed its client, whole or streamed, captured for server host tests.
const std = @import("std");
const json = @import("json");
const openai = @import("openai.zig");

/// What a reply showed its client, whole or streamed: reasoning, content, the calls begun and their arguments.
pub const Shown = struct {
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    arguments: std.ArrayList(u8) = .empty,
    calls: usize = 0,
    last_at: usize = 0, // where the last call's arguments start in ``arguments``
    status: u16 = 0,
    length: bool = false, // finish_reason "length"
    effort: [8]u8 = undefined,
    effort_len: usize = 0,
    reasoning_tokens: ?i64 = null, // usage.completion_tokens_details, from the reply or the stream's last chunk
    completion_tokens: ?i64 = null,

    pub fn out(s: *Shown) openai.Out {
        return .{ .ctx = s, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    pub fn deinit(s: *Shown) void {
        for ([_]*std.ArrayList(u8){ &s.reasoning, &s.content, &s.arguments }) |l| l.deinit(std.testing.allocator);
    }

    fn usage(s: *Shown, payload: json.Value) void {
        const u = payload.get("usage") orelse return;
        if (u != .object) return;
        if (u.get("completion_tokens")) |v| s.completion_tokens = v.int64();
        if (u.get("completion_tokens_details")) |d| {
            if (d.get("reasoning_tokens")) |v| s.reasoning_tokens = v.int64();
        }
    }

    /// One message or delta object: its text fields appended, each call with an id counted, arguments appended.
    fn take(s: *Shown, choice: json.Value, key: []const u8) !void {
        if (choice.strField("finish_reason")) |f| s.length = s.length or std.mem.eql(u8, f, "length");
        const m = choice.get(key) orelse return;
        const g = std.testing.allocator;
        if (m.get("reasoning_content")) |v| if (v == .string) try s.reasoning.appendSlice(g, v.string);
        if (m.get("content")) |v| if (v == .string) try s.content.appendSlice(g, v.string);
        const list = m.get("tool_calls") orelse return;
        if (list != .array) return;
        for (list.array) |call| {
            if (call.get("id") != null) {
                s.calls += 1;
                s.last_at = s.arguments.items.len;
            }
            const f = call.get("function") orelse continue;
            if (f.strField("arguments")) |args| try s.arguments.appendSlice(g, args);
        }
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn event(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const s: *Shown = @ptrCast(@alignCast(ctx));
        const p = payload orelse return;
        s.usage(p);
        const choices = p.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        s.take(choices.array[0], "delta") catch return error.Closed;
    }

    fn reply(ctx: *anyopaque, status: u16, payload: json.Value) void {
        const s: *Shown = @ptrCast(@alignCast(ctx));
        s.status = status;
        s.usage(payload);
        const choices = payload.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        s.take(choices.array[0], "message") catch return;
    }
};
