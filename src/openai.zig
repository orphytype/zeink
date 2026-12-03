const std = @import("std");
const Value = std.json.Value;
const Writer = std.Io.Writer;

pub const model_id = "inkling-2-mini";

pub const ChatOptions = struct {
    max_tokens: usize = 131072,
    temperature: f32 = 1.0,
    top_p: f32 = 0.95,
    top_k: u32 = 64,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    stream: bool = false,
    include_usage: bool = false,
    parallel_tools: bool = true,
    /// Hard cap on <|content_thinking|> tokens (OpenAI-style `thinking.budget_tokens`).
    thinking_budget: ?usize = null,
    seed: ?u64 = null,
    /// Emit `reasoning` instead of the default `reasoning_content` field.
    reasoning_alias: bool = false,
    stops: std.ArrayList([]const u8) = .empty,

    pub fn parse(root: Value, stop_buffer: *[4][]const u8) !ChatOptions {
        if (root != .object) return error.ExpectedObject;
        const obj = root.object;
        const messages = obj.get("messages") orelse return error.MissingMessages;
        if (messages != .array or messages.array.items.len == 0) return error.InvalidMessages;
        if (obj.contains("prompt")) return error.InvalidMessages;
        for (messages.array.items) |message| {
            if (message != .object) return error.InvalidMessages;
            const role = message.object.get("role") orelse return error.InvalidMessages;
            if (role != .string) return error.InvalidMessages;
            if (std.meta.stringToEnum(Role, role.string) == null) return error.InvalidMessages;
        }

        var options: ChatOptions = .{ .stops = .initBuffer(stop_buffer) };
        if (obj.get("max_completion_tokens") orelse obj.get("max_tokens")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer <= 0) return error.InvalidTokenLimit;
                options.max_tokens = @intCast(v.integer);
            }
        }
        if (obj.get("thinking")) |v| {
            if (v != .null) {
                if (v != .object) return error.InvalidThinking;
                if (v.object.get("budget_tokens")) |b| {
                    if (b != .null) {
                        if (b != .integer or b.integer < 0) return error.InvalidThinkingBudget;
                        options.thinking_budget = @intCast(b.integer);
                    }
                }
            }
        }
        options.stream = try boolean(obj.get("stream"), false);
        options.parallel_tools = try boolean(obj.get("parallel_tool_calls"), true);
        options.reasoning_alias = try boolean(obj.get("reasoning_alias"), false) or
            try boolean(obj.get("include_reasoning"), false);
        if (obj.get("stream_options")) |v| {
            if (v != .null) {
                if (v != .object) return error.InvalidStreamOptions;
                options.include_usage = try boolean(v.object.get("include_usage"), false);
            }
        }
        options.temperature = try number(obj.get("temperature"), options.temperature, 0, 2);
        options.top_p = try number(obj.get("top_p"), 0.95, 0, 1);
        if (obj.get("top_k")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer < 0) return error.InvalidNumber;
                options.top_k = if (v.integer == 0) 0 else @intCast(@min(v.integer, 128));
            }
        }
        if (obj.get("seed")) |v| {
            if (v != .null) {
                if (v != .integer) return error.InvalidSeed;
                options.seed = @bitCast(v.integer);
            }
        }
        if (obj.get("stop")) |v| switch (v) {
            .null => {},
            .string => try options.addStop(v),
            .array => |values| for (values.items) |s| try options.addStop(s),
            else => return error.InvalidStop,
        };
        if (obj.get("n")) |v| {
            if (v != .null and (v != .integer or v.integer != 1)) return error.UnsupportedChoiceCount;
        }
        if (try boolean(obj.get("logprobs"), false)) return error.UnsupportedLogprobs;
        // Validate client penalties when supplied, but ignore them during sampling
        // so default OpenAI client penalties never corrupt code/JSON syntax.
        options.presence_penalty = try number(obj.get("presence_penalty"), 0, -2, 2);
        options.frequency_penalty = try number(obj.get("frequency_penalty"), 0, -2, 2);
        if (obj.get("tool_choice")) |v| switch (v) {
            .null => {},
            .string => |s| {
                if (std.meta.stringToEnum(enum { auto, none, required }, s) == null) return error.InvalidToolChoice;
            },
            .object => |choice| {
                const f = choice.get("function") orelse return error.InvalidToolChoice;
                if (f != .object) return error.InvalidToolChoice;
                const name = f.object.get("name") orelse return error.InvalidToolChoice;
                if (name != .string or name.string.len == 0) return error.InvalidToolChoice;
            },
            else => return error.InvalidToolChoice,
        };
        if (obj.get("response_format")) |v| {
            if (v != .null) {
                if (v != .object) return error.InvalidResponseFormat;
                const kind = v.object.get("type") orelse return error.InvalidResponseFormat;
                if (kind != .string or !std.mem.eql(u8, kind.string, "text")) return error.UnsupportedResponseFormat;
            }
        }
        return options;
    }

    const Role = enum { system, developer, user, assistant, tool };

    fn boolean(value: ?Value, default: bool) !bool {
        const v = value orelse return default;
        return switch (v) {
            .null => default,
            .bool => v.bool,
            else => error.InvalidBoolean,
        };
    }

    fn number(value: ?Value, default: f32, min: f64, max: f64) !f32 {
        const v = value orelse return default;
        const result: f64 = switch (v) {
            .null => return default,
            .integer => @floatFromInt(v.integer),
            .float => v.float,
            else => return error.InvalidNumber,
        };
        if (!(result >= min and result <= max)) return error.InvalidNumber;
        return @floatCast(result);
    }

    fn addStop(self: *ChatOptions, value: Value) !void {
        if (value != .string or value.string.len == 0 or self.stops.items.len == self.stops.capacity) return error.InvalidStop;
        self.stops.appendAssumeCapacity(value.string);
    }
};

pub const Usage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: struct { cached_tokens: usize },

    pub fn init(prompt: usize, completion: usize, cached: usize) Usage {
        return .{
            .prompt_tokens = prompt,
            .completion_tokens = completion,
            .total_tokens = prompt + completion,
            .prompt_tokens_details = .{ .cached_tokens = cached },
        };
    }
};

pub const ToolCall = struct {
    id: []const u8,
    type: []const u8 = "function",
    function: struct { name: []const u8, arguments: []const u8 },
};

pub const AssistantMessage = struct {
    content: ?[]const u8,
    reasoning_content: ?[]const u8,
    reasoning_field: []const u8 = "reasoning_content",
    tool_calls: []const ToolCall,

    pub fn jsonStringify(self: AssistantMessage, json: anytype) !void {
        try json.beginObject();
        try json.objectField("role");
        try json.write("assistant");
        try json.objectField("content");
        try json.write(self.content);
        if (self.reasoning_content) |reasoning| {
            try json.objectField(self.reasoning_field);
            try json.write(reasoning);
        }
        if (self.tool_calls.len > 0) {
            try json.objectField("tool_calls");
            try json.write(self.tool_calls);
        }
        try json.endObject();
    }
};

pub const Completion = struct {
    id: []const u8,
    created: i64,

    pub fn write(self: Completion, w: *Writer, choices: anytype, usage: ?Usage) !void {
        try std.json.Stringify.value(.{
            .id = self.id,
            .object = "chat.completion",
            .created = self.created,
            .model = model_id,
            .choices = choices,
            .usage = usage,
        }, .{}, w);
    }

    pub fn event(self: Completion, w: *Writer, choices: anytype, usage: ?Usage, include_usage: bool) !void {
        try w.writeAll("data: ");
        if (include_usage) {
            try std.json.Stringify.value(.{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = model_id,
                .choices = choices,
                .usage = usage,
            }, .{}, w);
        } else {
            try std.json.Stringify.value(.{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = model_id,
                .choices = choices,
            }, .{}, w);
        }
        try w.writeAll("\n\n");
    }
};

/// Return the complete stop match and the text safe to expose while waiting
/// for another token. Scan only the region a new token can affect.
pub fn scanStops(text: []const u8, previous_len: usize, stops: []const []const u8) struct { end: usize, stopped: bool } {
    var match: ?usize = null;
    var safe = text.len;
    for (stops) |stop| {
        if (std.mem.indexOfPos(u8, text, previous_len -| (stop.len - 1), stop)) |at| {
            match = @min(match orelse at, at);
        }
        var overlap = @min(text.len, stop.len - 1);
        while (overlap > 0) : (overlap -= 1) {
            if (std.mem.endsWith(u8, text, stop[0..overlap])) {
                safe = @min(safe, text.len - overlap);
                break;
            }
        }
    }
    if (match) |at| return .{ .end = at, .stopped = true };
    return .{ .end = safe, .stopped = false };
}

test "stop strings are withheld until a split match is resolved" {
    const stops = &.{ "</stop>", "END" };
    const partial = scanStops("abc</st", 3, stops);
    try std.testing.expectEqual(@as(usize, 3), partial.end);
    try std.testing.expect(!partial.stopped);
    const complete = scanStops("abc</stop>ignored", 7, stops);
    try std.testing.expectEqual(@as(usize, 3), complete.end);
    try std.testing.expect(complete.stopped);
    const mismatch = scanStops("abc</step>", 7, stops);
    try std.testing.expectEqual(@as(usize, 10), mismatch.end);
    try std.testing.expect(!mismatch.stopped);
}

test "ChatOptions parses thinking.budget_tokens (and rejects invalid budgets)" {
    const alloc = std.testing.allocator;
    var stops: [4][]const u8 = undefined;
    {
        const raw =
            \\{"messages":[{"role":"user","content":"hi"}],"thinking":{"budget_tokens":256}}
        ;
        var parsed = try std.json.parseFromSlice(Value, alloc, raw, .{});
        defer parsed.deinit();
        const opts = try ChatOptions.parse(parsed.value, &stops);
        try std.testing.expectEqual(@as(?usize, 256), opts.thinking_budget);
    }
    {
        const raw =
            \\{"messages":[{"role":"user","content":"hi"}],"thinking":{"budget_tokens":-1}}
        ;
        var parsed = try std.json.parseFromSlice(Value, alloc, raw, .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidThinkingBudget, ChatOptions.parse(parsed.value, &stops));
    }
}

test "ChatOptions preserves native sampling defaults and accepts sanitized penalties" {
    const alloc = std.testing.allocator;
    const raw =
        \\{"messages":[{"role":"user","content":"hi"}],"frequency_penalty":0.3,"presence_penalty":0.2}
    ;
    var parsed = try std.json.parseFromSlice(Value, alloc, raw, .{});
    defer parsed.deinit();
    var stops: [4][]const u8 = undefined;
    const opts = try ChatOptions.parse(parsed.value, &stops);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), opts.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), opts.top_p, 1e-6);
    try std.testing.expectEqual(@as(u32, 64), opts.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), opts.frequency_penalty, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), opts.presence_penalty, 1e-6);
}
