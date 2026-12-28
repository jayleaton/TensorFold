//! Recipient reply fixes: self-message reasoning tokens in usage and the template's functions namespace.
const std = @import("std");
const harness = @import("recipient_reply_test.zig");

test "recipient replies: usage counts the self messages' tokens as reasoning, shown or hidden, whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var settings: harness.Text = .{};
    const self_tokens: i64 = @intCast((try settings.tokens(a, " to=self<|message|>The sky question is simple.<|eom|>")).len);
    const all: i64 = @intCast((try settings.tokens(a, harness.chat_reply)).len);
    const call_self: i64 = @intCast((try settings.tokens(a, " to=self<|message|>Two forecasts are needed.<|eom|>")).len);
    const cases = [_]struct { reply: []const u8, extra: []const u8, want: i64 }{
        .{ .reply = harness.chat_reply, .extra = "", .want = self_tokens },
        .{ .reply = harness.chat_reply, .extra = harness.no_thinking, .want = self_tokens },
        .{ .reply = harness.call_reply, .extra = harness.weather, .want = call_self },
        .{ .reply = " to=user<|message|>Blue sky.<|eot|>", .extra = "", .want = 0 },
        // cut inside the reasoning: every token is reasoning
        .{ .reply = " to=self<|message|>The sky question", .extra = "", .want = @intCast((try settings.tokens(a, " to=self<|message|>The sky question")).len) },
    };
    for (cases) |c| {
        for ([_][]const u8{ "}", ",\"stream\":true,\"stream_options\":{\"include_usage\":true}}" }) |tail| {
            for ([_]usize{ 1, 7, 4096 }) |stride| {
                const body = try std.mem.concat(a, u8, &.{ harness.ask, c.extra, tail });
                var s = try harness.send(.{}, c.reply, stride, body);
                defer s.deinit();
                try std.testing.expectEqual(@as(?i64, c.want), s.reasoning_tokens);
                try std.testing.expect(s.completion_tokens.? >= c.want);
            }
        }
    }
    try std.testing.expect(self_tokens > 0 and self_tokens < all);
}

test "recipient replies: a call named in the template's tool.function form reaches its offered function" {
    const invoke = "<atem:function_calls>\n<atem:invoke name=\"{s}\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n" ++
        "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const cases = [_]struct { header: []const u8, name: []const u8, calls: usize }{
        .{ .header = "get_weather", .name = "get_weather.get_weather", .calls = 1 },
        .{ .header = "get_weather.get_weather", .name = "get_weather.get_weather", .calls = 1 },
        .{ .header = "functions.get_weather", .name = "functions.get_weather", .calls = 1 },
        .{ .header = "get_weather", .name = "get_weather", .calls = 1 },
        .{ .header = "weather.lookup", .name = "weather.lookup", .calls = 0 }, // no offered function: the model's text
    };
    for (cases) |c| {
        const call = try std.fmt.allocPrint(std.testing.allocator, invoke, .{c.name});
        defer std.testing.allocator.free(call);
        const reply = try std.mem.concat(std.testing.allocator, u8, &.{ " to=self<|message|>Need the forecast.<|eom|><|start|>assistant to=", c.header, "<|message|>", call, "<|eot|>" });
        defer std.testing.allocator.free(reply);
        for ([_][]const u8{ "}", ",\"stream\":true}" }) |tail| {
            for ([_]usize{ 1, 7, 4096 }) |stride| {
                const body = try std.mem.concat(std.testing.allocator, u8, &.{ harness.ask, harness.weather, tail });
                defer std.testing.allocator.free(body);
                var s = try harness.send(.{}, reply, stride, body);
                defer s.deinit();
                try std.testing.expectEqual(c.calls, s.calls);
                if (c.calls == 1) {
                    try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"days\":3}", s.arguments.items);
                    try std.testing.expect(std.mem.indexOf(u8, s.content.items, "atem") == null);
                } else try std.testing.expect(std.mem.indexOf(u8, s.content.items, "weather.lookup") != null);
            }
        }
    }
}
