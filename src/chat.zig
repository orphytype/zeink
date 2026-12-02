const std = @import("std");
const tok = @import("tokenizer.zig");

const OpaqueTmpl = opaque {};
const OpaqueRender = opaque {};
const OpaqueStream = opaque {};

const CDiffView = extern struct {
    reasoning_delta: ?[*]const u8,
    reasoning_delta_len: usize,
    content_delta: ?[*]const u8,
    content_delta_len: usize,
    tool_call_index: i32,
    tool_call_id: ?[*]const u8,
    tool_call_id_len: usize,
    tool_call_name: ?[*]const u8,
    tool_call_name_len: usize,
    tool_call_args: ?[*]const u8,
    tool_call_args_len: usize,
};

const CToolView = extern struct {
    id: ?[*]const u8,
    id_len: usize,
    name: ?[*]const u8,
    name_len: usize,
    arguments: ?[*]const u8,
    arguments_len: usize,
};

extern "c" fn llama_chat_tmpl_create(src: [*]const u8, src_len: usize, err_buf: [*]u8, err_cap: usize) ?*OpaqueTmpl;
extern "c" fn llama_chat_tmpl_add_special(tmpl: *OpaqueTmpl, token_id: i32, text: [*]const u8, text_len: usize) void;
extern "c" fn llama_chat_tmpl_destroy(tmpl: *OpaqueTmpl) void;

extern "c" fn llama_chat_render(
    tmpl: *const OpaqueTmpl,
    req_json: [*]const u8,
    req_len: usize,
    allow_raw_prompt: c_int,
    err_buf: [*]u8,
    err_cap: usize,
) ?*OpaqueRender;
extern "c" fn llama_chat_render_prompt(res: *const OpaqueRender, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_render_gen_prefix(res: *const OpaqueRender, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_render_is_raw(res: *const OpaqueRender) c_int;
extern "c" fn llama_chat_render_tools_declared(res: *const OpaqueRender) c_int;
extern "c" fn llama_chat_render_thinking_enabled(res: *const OpaqueRender) c_int;
extern "c" fn llama_chat_render_reasoning_effort(res: *const OpaqueRender, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_render_forced_tool(res: *const OpaqueRender, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_render_image_count(res: *const OpaqueRender) usize;
extern "c" fn llama_chat_render_image_url(res: *const OpaqueRender, idx: usize, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_render_destroy(res: *OpaqueRender) void;

extern "c" fn llama_chat_stream_create(
    tmpl: *const OpaqueTmpl,
    req_json: [*]const u8,
    req_len: usize,
    completion_id: [*]const u8,
    completion_id_len: usize,
    initial_prefix: [*]const u8,
    initial_prefix_len: usize,
    err_buf: [*]u8,
    err_cap: usize,
) ?*OpaqueStream;
extern "c" fn llama_chat_stream_feed(
    st: *OpaqueStream,
    token_id: i32,
    is_special: c_int,
    piece: [*]const u8,
    piece_len: usize,
    is_final: c_int,
    err_buf: [*]u8,
    err_cap: usize,
) c_int;
extern "c" fn llama_chat_stream_diff_count(st: *const OpaqueStream) usize;
extern "c" fn llama_chat_stream_diff_get(st: *const OpaqueStream, idx: usize, out: *CDiffView) void;
extern "c" fn llama_chat_stream_final_content(st: *const OpaqueStream, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_stream_final_reasoning(st: *const OpaqueStream, out_len: *usize) [*]const u8;
extern "c" fn llama_chat_stream_final_tool_count(st: *const OpaqueStream) usize;
extern "c" fn llama_chat_stream_final_tool_get(st: *const OpaqueStream, idx: usize, out: *CToolView) void;
extern "c" fn llama_chat_stream_destroy(st: *OpaqueStream) void;

fn sliceFromC(ptr: ?[*]const u8, len: usize) []const u8 {
    if (len == 0) return "";
    return (ptr orelse return "")[0..len];
}

pub const DiffView = struct {
    reasoning_delta: []const u8,
    content_delta: []const u8,
    tool_call_index: ?usize,
    tool_call_id: []const u8,
    tool_call_name: []const u8,
    tool_call_args: []const u8,
};

pub const ToolView = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

pub const RenderResult = struct {
    ptr: *OpaqueRender,

    pub fn deinit(self: *RenderResult) void {
        llama_chat_render_destroy(self.ptr);
    }

    pub fn prompt(self: *const RenderResult) []const u8 {
        var len: usize = 0;
        const p = llama_chat_render_prompt(self.ptr, &len);
        return p[0..len];
    }

    pub fn genPrefix(self: *const RenderResult) []const u8 {
        var len: usize = 0;
        const p = llama_chat_render_gen_prefix(self.ptr, &len);
        return p[0..len];
    }

    pub fn isRaw(self: *const RenderResult) bool {
        return llama_chat_render_is_raw(self.ptr) != 0;
    }

    pub fn toolsDeclared(self: *const RenderResult) bool {
        return llama_chat_render_tools_declared(self.ptr) != 0;
    }

    pub fn thinkingEnabled(self: *const RenderResult) bool {
        return llama_chat_render_thinking_enabled(self.ptr) != 0;
    }

    pub fn reasoningEffort(self: *const RenderResult) []const u8 {
        var len: usize = 0;
        const p = llama_chat_render_reasoning_effort(self.ptr, &len);
        return if (len > 0) p[0..len] else "high(default)";
    }

    pub fn forcedTool(self: *const RenderResult) ?[]const u8 {
        var len: usize = 0;
        const p = llama_chat_render_forced_tool(self.ptr, &len);
        return if (len > 0) p[0..len] else null;
    }

    pub fn imageCount(self: *const RenderResult) usize {
        return llama_chat_render_image_count(self.ptr);
    }

    pub fn imageUrl(self: *const RenderResult, idx: usize) []const u8 {
        var len: usize = 0;
        const p = llama_chat_render_image_url(self.ptr, idx, &len);
        return p[0..len];
    }
};

pub const ChatStream = struct {
    ptr: *OpaqueStream,

    pub fn deinit(self: *ChatStream) void {
        llama_chat_stream_destroy(self.ptr);
    }

    pub fn feed(self: *ChatStream, token_id: i32, is_special: bool, piece: []const u8, is_final: bool) !void {
        var err_buf: [512]u8 = @splat(0);
        const rc = llama_chat_stream_feed(
            self.ptr,
            token_id,
            @intFromBool(is_special),
            piece.ptr,
            piece.len,
            @intFromBool(is_final),
            &err_buf,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            if (msg.len > 0) std.debug.print("[zeink] chat parser error: {s}\n", .{msg});
            return error.ChatParseFailed;
        }
    }

    pub fn diffCount(self: *const ChatStream) usize {
        return llama_chat_stream_diff_count(self.ptr);
    }

    pub fn diffGet(self: *const ChatStream, idx: usize) DiffView {
        var raw: CDiffView = undefined;
        llama_chat_stream_diff_get(self.ptr, idx, &raw);
        return .{
            .reasoning_delta = sliceFromC(raw.reasoning_delta, raw.reasoning_delta_len),
            .content_delta = sliceFromC(raw.content_delta, raw.content_delta_len),
            .tool_call_index = if (raw.tool_call_index >= 0) @intCast(raw.tool_call_index) else null,
            .tool_call_id = sliceFromC(raw.tool_call_id, raw.tool_call_id_len),
            .tool_call_name = sliceFromC(raw.tool_call_name, raw.tool_call_name_len),
            .tool_call_args = sliceFromC(raw.tool_call_args, raw.tool_call_args_len),
        };
    }

    pub fn finalContent(self: *const ChatStream) []const u8 {
        var len: usize = 0;
        const p = llama_chat_stream_final_content(self.ptr, &len);
        return p[0..len];
    }

    pub fn finalReasoning(self: *const ChatStream) []const u8 {
        var len: usize = 0;
        const p = llama_chat_stream_final_reasoning(self.ptr, &len);
        return p[0..len];
    }

    pub fn finalToolCount(self: *const ChatStream) usize {
        return llama_chat_stream_final_tool_count(self.ptr);
    }

    pub fn finalToolGet(self: *const ChatStream, idx: usize) ToolView {
        var raw: CToolView = undefined;
        llama_chat_stream_final_tool_get(self.ptr, idx, &raw);
        return .{
            .id = sliceFromC(raw.id, raw.id_len),
            .name = sliceFromC(raw.name, raw.name_len),
            .arguments = sliceFromC(raw.arguments, raw.arguments_len),
        };
    }
};

/// Official llama.cpp (b12855) Jinja chat template + Inkling PEG parser engine.
pub const ChatTemplate = struct {
    ptr: *OpaqueTmpl,

    pub fn init(src: []const u8, tokenizer: ?*const tok.Tokenizer) !ChatTemplate {
        if (src.len == 0) return error.MissingChatTemplate;
        var err_buf: [512]u8 = @splat(0);
        const ptr = llama_chat_tmpl_create(src.ptr, src.len, &err_buf, err_buf.len) orelse {
            const msg = std.mem.sliceTo(&err_buf, 0);
            if (msg.len > 0) std.debug.print("[zeink] chat template compile error: {s}\n", .{msg});
            return error.InvalidChatTemplate;
        };
        var self = ChatTemplate{ .ptr = ptr };
        if (tokenizer) |t| {
            for (t.special_ids.items) |sid| {
                const tag = t.tokens[@intCast(sid)];
                self.addSpecial(sid, tag);
            }
        }
        return self;
    }

    pub fn addSpecial(self: *ChatTemplate, token_id: i32, text: []const u8) void {
        llama_chat_tmpl_add_special(self.ptr, token_id, text.ptr, text.len);
    }

    pub fn deinit(self: *ChatTemplate) void {
        llama_chat_tmpl_destroy(self.ptr);
    }

    pub fn render(self: *const ChatTemplate, req_json: []const u8, allow_raw_prompt: bool) !RenderResult {
        var err_buf: [512]u8 = @splat(0);
        const ptr = llama_chat_render(
            self.ptr,
            req_json.ptr,
            req_json.len,
            @intFromBool(allow_raw_prompt),
            &err_buf,
            err_buf.len,
        ) orelse {
            const msg = std.mem.sliceTo(&err_buf, 0);
            if (msg.len > 0) std.debug.print("[zeink] chat template render error: {s}\n", .{msg});
            return error.InvalidChatPrompt;
        };
        return .{ .ptr = ptr };
    }

    pub fn createStream(
        self: *const ChatTemplate,
        req_json: []const u8,
        completion_id: []const u8,
        initial_prefix: []const u8,
    ) !ChatStream {
        var err_buf: [512]u8 = @splat(0);
        const ptr = llama_chat_stream_create(
            self.ptr,
            req_json.ptr,
            req_json.len,
            completion_id.ptr,
            completion_id.len,
            initial_prefix.ptr,
            initial_prefix.len,
            &err_buf,
            err_buf.len,
        ) orelse {
            const msg = std.mem.sliceTo(&err_buf, 0);
            if (msg.len > 0) std.debug.print("[zeink] chat stream create error: {s}\n", .{msg});
            return error.InvalidChatStream;
        };
        return .{ .ptr = ptr };
    }
};

const TEST_INKLING_TEMPLATE =
    \\{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
    \\{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
    \\{%- macro emit_thinking_effort() -%}
    \\    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    \\    {%- if eff is string -%}
    \\        {%- set key = eff | trim -%}
    \\        {%- if key not in effort_map -%}{{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}{%- endif -%}
    \\        {%- set num = effort_map[key] -%}
    \\    {%- else -%}{%- set num = eff | float -%}{%- endif -%}
    \\    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}
    \\    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    \\    {{- "<|end_message|>" -}}
    \\{%- endmacro -%}
    \\{%- if tools -%}
    \\    {%- set tool_state = namespace(specs=[]) -%}
    \\    {%- for tool in tools -%}
    \\        {%- set fn = tool.function if tool.function is defined else tool -%}
    \\        {%- set spec = {"description": (fn.description if fn.description is defined and fn.description else ""), "name": fn.name, "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}), "type": (tool.type if tool.type is defined and tool.type else "function")} -%}
    \\        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    \\    {%- endfor -%}
    \\    {{- "<|message_system|>tool_declare<|content_xml|>" ~ (tool_state.specs | tojson(sort_keys=true, separators=(",", ":"))) ~ "<|end_message|>" -}}
    \\{%- endif -%}
    \\{%- set state = namespace(effort_emitted=false) -%}
    \\{%- for message in messages -%}
    \\    {%- if not state.effort_emitted and message.role != "system" -%}{{- emit_thinking_effort() -}}{%- set state.effort_emitted = true -%}{%- endif -%}
    \\    {%- set header = namespace(text=role_token[message.role]) -%}
    \\    {%- if message.role == "tool" -%}
    \\        {%- if message.name is defined and message.name -%}{%- set header.text = header.text ~ message.name -%}
    \\        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
    \\            {%- for prev in messages -%}{%- if prev.role == "assistant" and prev.tool_calls -%}{%- for tc in prev.tool_calls -%}{%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}{%- set header.text = header.text ~ tc.function.name -%}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}
    \\        {%- endif -%}
    \\    {%- endif -%}
    \\    {%- set rtok = header.text -%}
    \\    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}{{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}{%- endif -%}
    \\    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}{{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    \\    {%- elif message.content -%}
    \\        {%- for part in message.content -%}
    \\            {%- if part is string -%}{{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
    \\            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}{{- rtok ~ "<|content_text|>" ~ (part.text if part.text is defined and part.text is string else "") ~ "<|end_message|>" -}}
    \\            {%- elif part.type in ("image", "input_image", "image_url") -%}{{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}{%- endif -%}
    \\        {%- endfor -%}
    \\    {%- endif -%}
    \\    {%- if message.role == "assistant" and message.tool_calls -%}
    \\        {%- for tc in message.tool_calls -%}
    \\            {%- set fn = tc.function -%}
    \\            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
    \\            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" ~ '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":{' -}}
    \\            {%- for key, value in args | dictsort(case_sensitive=true) -%}{{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}{%- if not loop.last -%},{%- endif -%}{%- endfor -%}
    \\            {{- "}}<|end_message|>" -}}
    \\        {%- endfor -%}
    \\    {%- endif -%}
    \\    {%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
    \\{%- endfor -%}
    \\{%- if not state.effort_emitted -%}{{- emit_thinking_effort() -}}{%- endif -%}
;

fn initTestTemplate() !ChatTemplate {
    var tmpl = try ChatTemplate.init(TEST_INKLING_TEMPLATE, null);
    tmpl.addSpecial(200001, "<|message_model|>");
    tmpl.addSpecial(200008, "<|content_thinking|>");
    tmpl.addSpecial(200004, "<|content_text|>");
    tmpl.addSpecial(200049, "<|content_invoke_tool_json|>");
    tmpl.addSpecial(200010, "<|end_message|>");
    return tmpl;
}

test "official llama.cpp b12855 Jinja renders Inkling prompt with developer/tool_calls/tool name lookup" {
    var tmpl = try initTestTemplate();
    defer tmpl.deinit();
    const req =
        \\{"model":"inkling-2-mini","reasoning_effort":"high","messages":[{"role":"system","content":"You are zeink."},{"role":"developer","content":[{"type":"text","text":"Be exact."}]},{"role":"user","content":[{"type":"text","text":"Run ls."}]},{"role":"assistant","content":null,"reasoning_content":"Check files.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls -la\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"index.html"},{"role":"user","content":"Done?"}],"tools":[{"type":"function","function":{"name":"bash","description":"Run shell command.","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string"}}}}}]}
    ;
    var res = try tmpl.render(req, false);
    defer res.deinit();
    try std.testing.expect(!res.isRaw());
    try std.testing.expect(res.toolsDeclared());
    try std.testing.expect(res.thinkingEnabled());
    try std.testing.expectEqualStrings("", res.genPrefix());
    const p = res.prompt();
    try std.testing.expect(std.mem.indexOf(u8, p, "<|message_system|>tool_declare<|content_xml|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, p, "<|message_system|><|content_text|>Be exact.<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, p, "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, p, "<|message_model|><|content_thinking|>Check files.<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}<|end_message|><|content_model_end_sampling|><|message_tool|>bash<|content_text|>index.html<|end_message|>") != null);
}

test "official llama.cpp b12855 Inkling PEG parser streams reasoning, content, and tool_calls diffs" {
    const alloc = std.testing.allocator;
    var tmpl = try initTestTemplate();
    defer tmpl.deinit();
    const req =
        \\{"messages":[{"role":"user","content":"Write hi"}],"tools":[{"type":"function","function":{"name":"write_file","description":"Write file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]}
    ;
    var st = try tmpl.createStream(req, "chatcmpl-test1", "");
    defer st.deinit();

    const Step = struct { tid: i32, sp: bool, text: []const u8 };
    const steps = [_]Step{
        .{ .tid = 200001, .sp = true, .text = "<|message_model|>" },
        .{ .tid = 200008, .sp = true, .text = "<|content_thinking|>" },
        .{ .tid = 10, .sp = false, .text = "Let's " },
        .{ .tid = 11, .sp = false, .text = "write." },
        .{ .tid = 200010, .sp = true, .text = "<|end_message|>" },
        .{ .tid = 200001, .sp = true, .text = "<|message_model|>" },
        .{ .tid = 200004, .sp = true, .text = "<|content_text|>" },
        .{ .tid = 12, .sp = false, .text = "Sure!" },
        .{ .tid = 200010, .sp = true, .text = "<|end_message|>" },
        .{ .tid = 200001, .sp = true, .text = "<|message_model|>" },
        .{ .tid = 13, .sp = false, .text = "write_file" },
        .{ .tid = 200049, .sp = true, .text = "<|content_invoke_tool_json|>" },
        .{ .tid = 14, .sp = false, .text = "{\"name\":\"write_file\",\"args\":" },
        .{ .tid = 15, .sp = false, .text = "{\"path\":\"a.txt\"," },
        .{ .tid = 16, .sp = false, .text = "\"content\":\"hi\"}}" },
        .{ .tid = 200010, .sp = true, .text = "<|end_message|>" },
    };

    var got_reasoning: std.ArrayList(u8) = .empty;
    defer got_reasoning.deinit(alloc);
    var got_content: std.ArrayList(u8) = .empty;
    defer got_content.deinit(alloc);
    var got_tool_name: std.ArrayList(u8) = .empty;
    defer got_tool_name.deinit(alloc);
    var got_tool_args: std.ArrayList(u8) = .empty;
    defer got_tool_args.deinit(alloc);

    for (steps) |s| {
        try st.feed(s.tid, s.sp, s.text, false);
        for (0..st.diffCount()) |i| {
            const d = st.diffGet(i);
            try got_reasoning.appendSlice(alloc, d.reasoning_delta);
            try got_content.appendSlice(alloc, d.content_delta);
            if (d.tool_call_index != null) {
                if (d.tool_call_name.len > 0) {
                    got_tool_name.clearRetainingCapacity();
                    try got_tool_name.appendSlice(alloc, d.tool_call_name);
                }
                try got_tool_args.appendSlice(alloc, d.tool_call_args);
            }
        }
    }
    try st.feed(-1, false, "", true);

    try std.testing.expectEqualStrings("Let's write.", got_reasoning.items);
    try std.testing.expectEqualStrings("Sure!", got_content.items);
    try std.testing.expectEqualStrings("write_file", got_tool_name.items);
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\",\"content\":\"hi\"}", got_tool_args.items);
    try std.testing.expectEqual(@as(usize, 1), st.finalToolCount());
    const tc = st.finalToolGet(0);
    try std.testing.expectEqualStrings("call_test1_0", tc.id);
    try std.testing.expectEqualStrings("write_file", tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\",\"content\":\"hi\"}", tc.arguments);
}

test "reasoning_effort forwards top-level, nested reasoning.effort, chat_template_kwargs, numeric, and default high" {
    var tmpl = try initTestTemplate();
    defer tmpl.deinit();

    const cases = [_]struct { req: []const u8, expected: []const u8, label: []const u8 }{
        .{ .req = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.9", .label = "high(default)" },
        .{ .req = "{\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.2", .label = "low" },
        .{ .req = "{\"reasoning_effort\":\"MEDIUM\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.7", .label = "medium" },
        .{ .req = "{\"reasoning\":{\"effort\":\"high\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.9", .label = "high" },
        .{ .req = "{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.2", .label = "low" },
        .{ .req = "{\"reasoning_effort\":0.5,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0.5", .label = "0.5" },
        .{ .req = "{\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .expected = "Thinking effort level: 0<", .label = "none(enable_thinking)" },
    };
    for (cases) |c| {
        var res = try tmpl.render(c.req, false);
        defer res.deinit();
        try std.testing.expect(std.mem.indexOf(u8, res.prompt(), c.expected) != null);
        try std.testing.expectEqualStrings(c.label, res.reasoningEffort());
    }
}
