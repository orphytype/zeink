const std = @import("std");

/// Native `o200k` Byte-Level BPE Tokenizer loaded directly from GGUF metadata (zero Python / external files!).
pub const Tokenizer = struct {
    alloc: std.mem.Allocator,
    tokens: [][]u8,
    token_types: []i32,
    vocab: std.StringHashMapUnmanaged(i32) = .empty,
    merges: std.StringHashMapUnmanaged(u32) = .empty,
    special_ids: std.ArrayList(i32) = .empty,
    /// O(1) "never split / never leak as text" flag per token. Covers CONTROL,
    /// USER_DEFINED, and every literal `<|...|>` token in the vocab.
    special_flags: []bool = &.{},
    byte_to_uni: [256][]const u8 = undefined,
    uni_to_byte: std.AutoHashMapUnmanaged(u21, u8) = .empty,
    /// Verbatim `tokenizer.chat_template` loaded directly from GGUF / .zeink metadata.
    chat_template: []u8 = &.{},

    // Common Inkling-2-Mini special token IDs (auto-resolved from GGUF vocab)
    eos_id: i32 = 199999,
    im_start_id: i32 = -1,
    im_end_id: i32 = -1,
    think_start_id: i32 = -1,
    think_end_id: i32 = -1,
    sampling_end_id: i32 = -1,
    message_model_id: i32 = -1,
    message_user_id: i32 = -1,
    message_system_id: i32 = -1,
    message_tool_id: i32 = -1,
    end_message_id: i32 = -1,
    content_text_id: i32 = -1,
    content_thinking_id: i32 = -1,
    content_image_id: i32 = -1,
    image_placeholder_id: i32 = -1,
    tool_json_id: i32 = -1,
    tool_text_id: i32 = -1,
    tool_error_id: i32 = -1,
    begin_of_text_id: i32 = -1,

    pub fn loadFromGguf(alloc: std.mem.Allocator, raw_gguf: []const u8) !Tokenizer {
        var self = Tokenizer{
            .alloc = alloc,
            .tokens = &.{},
            .token_types = &.{},
        };
        errdefer self.deinit();

        try self.initByteMaps();
        try self.parseGgufKv(raw_gguf);
        try self.resolveSpecials();
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        for (self.tokens) |t| self.alloc.free(t);
        if (self.tokens.len > 0) self.alloc.free(self.tokens);
        if (self.token_types.len > 0) self.alloc.free(self.token_types);
        var mit = self.merges.keyIterator();
        while (mit.next()) |k| self.alloc.free(k.*);
        self.merges.deinit(self.alloc);
        self.vocab.deinit(self.alloc);
        self.special_ids.deinit(self.alloc);
        if (self.special_flags.len > 0) self.alloc.free(self.special_flags);
        if (self.chat_template.len > 0) self.alloc.free(self.chat_template);
        self.uni_to_byte.deinit(self.alloc);
    }

    fn initByteMaps(self: *Tokenizer) !void {
        // GPT-2 / o200k exact byte <-> UTF-8 printable unicode table
        const S = struct {
            var utf8_buf: [256][4]u8 = undefined;
            var utf8_len: [256]u8 = undefined;
            var inited: bool = false;
        };
        var n: u21 = 0;
        for (0..256) |b| {
            const printable = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
            const cp: u21 = if (printable) @intCast(b) else blk: {
                const c = 256 + n;
                n += 1;
                break :blk c;
            };
            if (!S.inited) {
                const l = std.unicode.utf8Encode(cp, &S.utf8_buf[b]) catch 1;
                S.utf8_len[b] = @intCast(l);
            }
            self.byte_to_uni[b] = S.utf8_buf[b][0..S.utf8_len[b]];
            try self.uni_to_byte.put(self.alloc, cp, @intCast(b));
        }
        S.inited = true;
    }

    fn parseGgufKv(self: *Tokenizer, data: []const u8) !void {
        var pos: usize = 0;
        const magic = std.mem.readInt(u32, data[0..4], .little);
        if (magic != 0x46554747) return error.InvalidGgufMagic;
        pos = 8; // skip magic + version
        _ = std.mem.readInt(u64, data[pos..][0..8], .little); // n_tensors
        pos += 8;
        const n_kv = std.mem.readInt(u64, data[pos..][0..8], .little);
        pos += 8;

        for (0..@as(usize, @intCast(n_kv))) |_| {
            const klen: usize = @intCast(std.mem.readInt(u64, data[pos..][0..8], .little));
            pos += 8;
            const key = data[pos .. pos + klen];
            pos += klen;
            const vt: u32 = std.mem.readInt(u32, data[pos..][0..4], .little);
            pos += 4;

            if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vt == 9) {
                const et = std.mem.readInt(u32, data[pos..][0..4], .little);
                const cnt: usize = @intCast(std.mem.readInt(u64, data[pos + 4 ..][0..8], .little));
                pos += 12;
                if (et != 8) return error.InvalidTokenizerArray;
                self.tokens = try self.alloc.alloc([]u8, cnt);
                @memset(self.tokens, &.{});
                try self.vocab.ensureTotalCapacity(self.alloc, @intCast(cnt));
                for (0..cnt) |i| {
                    const slen: usize = @intCast(std.mem.readInt(u64, data[pos..][0..8], .little));
                    pos += 8;
                    const dup = try self.alloc.dupe(u8, data[pos .. pos + slen]);
                    self.tokens[i] = dup;
                    pos += slen;
                    self.vocab.putAssumeCapacity(dup, @intCast(i));
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges") and vt == 9) {
                const et = std.mem.readInt(u32, data[pos..][0..4], .little);
                const cnt: usize = @intCast(std.mem.readInt(u64, data[pos + 4 ..][0..8], .little));
                pos += 12;
                if (et != 8) return error.InvalidTokenizerArray;
                try self.merges.ensureTotalCapacity(self.alloc, @intCast(cnt));
                for (0..cnt) |rank| {
                    const slen: usize = @intCast(std.mem.readInt(u64, data[pos..][0..8], .little));
                    pos += 8;
                    const dup = try self.alloc.dupe(u8, data[pos .. pos + slen]);
                    pos += slen;
                    if (!self.merges.contains(dup)) {
                        self.merges.putAssumeCapacity(dup, @intCast(rank));
                    } else {
                        self.alloc.free(dup);
                    }
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type") and vt == 9) {
                const et = std.mem.readInt(u32, data[pos..][0..4], .little);
                const cnt: usize = @intCast(std.mem.readInt(u64, data[pos + 4 ..][0..8], .little));
                pos += 12;
                self.token_types = try self.alloc.alloc(i32, cnt);
                for (0..cnt) |i| {
                    if (et == 4 or et == 5) {
                        self.token_types[i] = std.mem.readInt(i32, data[pos..][0..4], .little);
                        pos += 4;
                    } else {
                        self.token_types[i] = 1;
                        pos = skipVal(data, pos, et);
                    }
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id") and (vt == 4 or vt == 5)) {
                self.eos_id = std.mem.readInt(i32, data[pos..][0..4], .little);
                pos += 4;
            } else if (std.mem.eql(u8, key, "tokenizer.chat_template") and vt == 8) {
                const slen: usize = @intCast(std.mem.readInt(u64, data[pos..][0..8], .little));
                pos += 8;
                if (self.chat_template.len > 0) self.alloc.free(self.chat_template);
                self.chat_template = try self.alloc.dupe(u8, data[pos .. pos + slen]);
                pos += slen;
            } else {
                pos = skipVal(data, pos, vt);
            }
        }
    }

    fn skipVal(data: []const u8, start: usize, vt: u32) usize {
        var pos = start;
        switch (vt) {
            0, 1, 7 => pos += 1,
            2, 3 => pos += 2,
            4, 5, 6 => pos += 4,
            10, 11, 12 => pos += 8,
            8 => {
                const slen: usize = @intCast(std.mem.readInt(u64, data[pos..][0..8], .little));
                pos += 8 + slen;
            },
            9 => {
                const et = std.mem.readInt(u32, data[pos..][0..4], .little);
                const cnt: usize = @intCast(std.mem.readInt(u64, data[pos + 4 ..][0..8], .little));
                pos += 12;
                for (0..cnt) |_| pos = skipVal(data, pos, et);
            },
            else => {},
        }
        return pos;
    }

    fn resolveSpecials(self: *Tokenizer) !void {
        self.special_flags = try self.alloc.alloc(bool, self.tokens.len);
        @memset(self.special_flags, false);
        for (self.tokens, 0..) |text, idx| {
            const tt: i32 = if (idx < self.token_types.len) self.token_types[idx] else 1;
            // Register every CONTROL/USER_DEFINED id and every literal
            // `<|...|>` tag in the vocab, even if a repacker marked it NORMAL.
            // Missing one silently splits a role/channel boundary into BPE text
            // (e.g. `<|content_xml|>` -> "<", "|", "content", "_", "xml", ...).
            const is_tag = text.len >= 4 and std.mem.startsWith(u8, text, "<|") and std.mem.endsWith(u8, text, "|>");
            if (tt == 3 or tt == 4 or is_tag) {
                self.special_flags[idx] = true;
                try self.special_ids.append(self.alloc, @intCast(idx));
            }
        }
        // Longest match first: `<|content_invoke_tool_json|>` must beat any
        // shorter tag that happens to be its prefix.
        const Ctx = struct {
            tokens: [][]u8,
            fn lessThan(ctx: @This(), a: i32, b: i32) bool {
                return ctx.tokens[@intCast(a)].len > ctx.tokens[@intCast(b)].len;
            }
        };
        std.mem.sort(i32, self.special_ids.items, Ctx{ .tokens = self.tokens }, Ctx.lessThan);
        if (self.vocab.get("<|message_model|>")) |id| {
            self.im_start_id = id;
            self.message_model_id = id;
        }
        if (self.vocab.get("<|content_model_end_sampling|>")) |id| {
            self.im_end_id = id;
            self.sampling_end_id = id;
        }
        if (self.vocab.get("<|end_message|>")) |id| {
            if (self.eos_id < 0) self.eos_id = id;
            self.end_message_id = id;
        }
        if (self.vocab.get("<|content_thinking|>")) |id| {
            self.think_start_id = id;
            self.content_thinking_id = id;
        }
        if (self.vocab.get("<|content_text|>")) |id| {
            self.think_end_id = id;
            self.content_text_id = id;
        }
        if (self.vocab.get("<|message_user|>")) |id| self.message_user_id = id;
        if (self.vocab.get("<|message_system|>")) |id| self.message_system_id = id;
        if (self.vocab.get("<|message_tool|>")) |id| self.message_tool_id = id;
        if (self.vocab.get("<|content_image|>")) |id| self.content_image_id = id;
        if (self.vocab.get("<|unused_200054|>")) |id| self.image_placeholder_id = id;
        if (self.vocab.get("<|content_invoke_tool_json|>")) |id| self.tool_json_id = id;
        if (self.vocab.get("<|content_invoke_tool_text|>")) |id| self.tool_text_id = id;
        if (self.vocab.get("<|content_tool_error|>")) |id| self.tool_error_id = id;
        if (self.vocab.get("<|begin_of_text|>")) |id| self.begin_of_text_id = id;
    }

    pub fn isSpecialToken(self: *const Tokenizer, tok_id: i32) bool {
        if (tok_id < 0) return false;
        const uid: usize = @intCast(tok_id);
        if (uid >= self.special_flags.len) return false;
        return self.special_flags[uid];
    }

    /// Encode UTF-8 text into `o200k` token IDs (special token splitting + byte-level BPE).
    pub fn encode(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8) ![]i32 {
        var out: std.ArrayList(i32) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        while (pos < text.len) {
            // 1. Check longest matching special token at `pos`
            var matched_id: ?i32 = null;
            var matched_len: usize = 0;
            if (text[pos] == '<') {
                for (self.special_ids.items) |sid| {
                    const st = self.tokens[@intCast(sid)];
                    if (st.len > matched_len and pos + st.len <= text.len and std.mem.eql(u8, text[pos .. pos + st.len], st)) {
                        matched_id = sid;
                        matched_len = st.len;
                    }
                }
            }
            if (matched_id) |sid| {
                try out.append(alloc, sid);
                pos += matched_len;
                continue;
            }

            // 2. Scan a word/punctuation/whitespace pre-token chunk up to next special or boundary
            const chunk_end = self.nextPreTokenEnd(text, pos);
            try self.encodeChunkBpe(alloc, text[pos..chunk_end], &out);
            pos = chunk_end;
        }
        return out.toOwnedSlice(alloc);
    }

    fn nextPreTokenEnd(self: *const Tokenizer, text: []const u8, start: usize) usize {
        _ = self;
        const n = text.len;
        if (start >= n) return n;
        var i = start;
        const c0 = text[i];
        if (c0 == '\r' or c0 == '\n') {
            while (i < n and (text[i] == '\r' or text[i] == '\n')) : (i += 1) {}
            return i;
        }
        if (c0 == ' ' or c0 == '\t') {
            // Optional single leading space attached to word (o200k style)
            if (i + 1 < n and isAlpha(text[i + 1])) {
                i += 1;
                while (i < n and isAlpha(text[i])) : (i += 1) {}
                return i;
            }
            while (i < n and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
            return i;
        }
        if (isDigit(c0)) {
            var d: usize = 0;
            while (i < n and isDigit(text[i]) and d < 3) : ({ i += 1; d += 1; }) {}
            return i;
        }
        if (isAlpha(c0)) {
            while (i < n and isAlpha(text[i])) : (i += 1) {}
            return i;
        }
        // Punctuation / UTF-8 multibyte sequence (break before '<|' special tags)
        i += 1;
        while (i < n and !isAlpha(text[i]) and !isDigit(text[i]) and text[i] != ' ' and text[i] != '\n' and text[i] != '\r' and text[i] != '<') : (i += 1) {}
        return i;
    }

    inline fn isAlpha(c: u8) bool {
        return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c >= 0x80;
    }
    inline fn isDigit(c: u8) bool {
        return c >= '0' and c <= '9';
    }

    fn encodeChunkBpe(self: *const Tokenizer, alloc: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(i32)) !void {
        if (chunk.len == 0) return;

        // Map raw bytes to byte-level UTF-8 symbols
        var syms: std.ArrayList([]u8) = .empty;
        defer {
            for (syms.items) |s| alloc.free(s);
            syms.deinit(alloc);
        }
        // Fast path: check whole chunk directly in vocab (ignore_merges=true for o200k!)
        var inline_bytes: [256]u8 = undefined;
        var inline_len: usize = 0;
        if (chunk.len <= inline_bytes.len / 2) {
            for (chunk) |b| {
                const symbol = self.byte_to_uni[b];
                @memcpy(inline_bytes[inline_len..][0..symbol.len], symbol);
                inline_len += symbol.len;
            }
            if (self.vocab.get(inline_bytes[0..inline_len])) |id| {
                try out.append(alloc, id);
                return;
            }
        }
        var full_enc: std.ArrayList(u8) = .empty;
        defer full_enc.deinit(alloc);
        if (inline_len == 0) {
            for (chunk) |b| try full_enc.appendSlice(alloc, self.byte_to_uni[b]);
            if (self.vocab.get(full_enc.items)) |id| {
                try out.append(alloc, id);
                return;
            }
        }

        for (chunk) |b| {
            try syms.append(alloc, try alloc.dupe(u8, self.byte_to_uni[b]));
        }

        var pair_buf: [256]u8 = undefined;
        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;
            for (0..syms.items.len - 1) |i| {
                const a = syms.items[i];
                const b = syms.items[i + 1];
                if (a.len + 1 + b.len > pair_buf.len) continue;
                @memcpy(pair_buf[0..a.len], a);
                pair_buf[a.len] = ' ';
                @memcpy(pair_buf[a.len + 1 .. a.len + 1 + b.len], b);
                if (self.merges.get(pair_buf[0 .. a.len + 1 + b.len])) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            const bi = best_idx orelse break;
            const merged = try std.mem.concat(alloc, u8, &.{ syms.items[bi], syms.items[bi + 1] });
            alloc.free(syms.items[bi]);
            alloc.free(syms.items[bi + 1]);
            syms.items[bi] = merged;
            _ = syms.orderedRemove(bi + 1);
        }

        for (syms.items) |s| {
            if (self.vocab.get(s)) |id| {
                try out.append(alloc, id);
            }
        }
    }

    /// Decode a single token ID into UTF-8 bytes appended to `out`.
    pub fn decodeToken(self: *const Tokenizer, alloc: std.mem.Allocator, tok_id: i32, out: *std.ArrayList(u8)) !void {
        if (tok_id < 0 or @as(usize, @intCast(tok_id)) >= self.tokens.len) return;
        const uid: usize = @intCast(tok_id);
        const raw = self.tokens[uid];
        if (uid < self.special_flags.len and self.special_flags[uid]) {
            try out.appendSlice(alloc, raw);
            return;
        }
        var view = std.unicode.Utf8View.initUnchecked(raw);
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            if (self.uni_to_byte.get(cp)) |b| {
                try out.append(alloc, b);
            } else {
                var enc: [4]u8 = undefined;
                const l = std.unicode.utf8Encode(cp, &enc) catch 0;
                try out.appendSlice(alloc, enc[0..l]);
            }
        }
    }

    pub fn decode(self: *const Tokenizer, alloc: std.mem.Allocator, ids: []const i32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        for (ids) |id| try self.decodeToken(alloc, id, &out);
        return out.toOwnedSlice(alloc);
    }

    pub fn isStopToken(self: *const Tokenizer, tok_id: i32) bool {
        return tok_id == self.eos_id or (self.im_end_id >= 0 and tok_id == self.im_end_id);
    }
};
