const std = @import("std");
const Io = std.Io;
const Blake3 = std.crypto.hash.Blake3;
const mdl = @import("model.zig");
const eng = @import("engine.zig");
const spec = @import("spec.zig");
const tok = @import("tokenizer.zig");
const vis = @import("vision.zig");
const mp = @import("mem_pool.zig");
const chat = @import("chat.zig");
const img = @import("image.zig");
const api = @import("openai.zig");

pub const SLOT_TOKENS: usize = 256;
pub const ANCHOR_MAX_TOKENS: usize = 24576; // 0..24K pinned system/tools anchor
pub const DEFAULT_CONTEXT: usize = 190_000;
pub const MAX_CONTEXT: usize = eng.KV_TOKENS_PER_PAGE * eng.MAX_KV_PAGES_PER_LAYER;

pub fn defaultContext(mode: eng.KvMode) usize {
    return if (mode == .kvq) eng.MAX_KVQ_CONTEXT else DEFAULT_CONTEXT;
}
pub const MAX_PROMPT_SNAPSHOTS: usize = 6;

/// Exact in-memory PromptState snapshot captured at the end of a clean prefill
/// (`pos == tokens.items.len`, before decode overwrites SWA rings and ShortConv4).
pub const PromptSnapshot = struct {
    valid: bool = false,
    tokens: std.ArrayList(i32) = .empty,
    top: eng.Top128Result = .{},
    loopcd: bool = false,
    state: eng.Engine.PromptStateSnapshot = .{},

    pub fn deinit(self: *PromptSnapshot, alloc: std.mem.Allocator) void {
        self.tokens.deinit(alloc);
        self.state.deinit(alloc);
        self.valid = false;
    }

    pub fn invalidate(self: *PromptSnapshot) void {
        self.valid = false;
        self.tokens.clearRetainingCapacity();
    }
};

/// 4-slot ring of exact in-memory PromptState snapshots.
/// Enforces the strict invariant that a snapshot can only be restored at its
/// exact captured `seq_len` (never a longer prefix beyond `seq_len`), and any
/// snapshot deeper than a newly written position is invalidated before writing.
pub const PromptSnapshotRing = struct {
    slots: [MAX_PROMPT_SNAPSHOTS]PromptSnapshot = @splat(.{}),
    next_slot: usize = 0,

    pub fn deinit(self: *PromptSnapshotRing, alloc: std.mem.Allocator) void {
        for (&self.slots) |*s| s.deinit(alloc);
    }

    pub fn invalidateAll(self: *PromptSnapshotRing) void {
        for (&self.slots) |*s| s.invalidate();
    }

    /// Global KV is append-only; writing new tokens at positions `>= pos`
    /// overwrites Global KV tail `[pos..]` so any snapshot with `seq_len > pos`
    /// is invalidated, while snapshots at `<= pos` remain exact and reusable.
    pub fn invalidateAfter(self: *PromptSnapshotRing, pos: usize) void {
        for (&self.slots) |*s| {
            if (s.valid and s.tokens.items.len > pos) s.invalidate();
        }
    }

    /// Find the valid snapshot with the largest `seq_len <= tokens.len` whose
    /// exact token sequence matches `tokens[0..seq_len]` and `loopcd == want_loopcd`.
    pub fn findBestMatch(self: *const PromptSnapshotRing, tokens: []const i32, want_loopcd: bool) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.slots, 0..) |s, i| {
            if (!s.valid or s.loopcd != want_loopcd) continue;
            const n = s.tokens.items.len;
            if (n == 0 or n > tokens.len or n <= best_len) continue;
            if (std.mem.startsWith(i32, tokens, s.tokens.items)) {
                best_len = n;
                best_idx = i;
            }
        }
        return best_idx;
    }

    /// Pick a slot index for saving a snapshot of length `seq_len`:
    /// reuse a matching-length slot, else fill an empty slot, else advance ring.
    pub fn pickSaveSlot(self: *PromptSnapshotRing, seq_len: usize) usize {
        for (self.slots, 0..) |s, i| {
            if (s.valid and s.tokens.items.len == seq_len) return i;
        }
        for (self.slots, 0..) |s, i| {
            if (!s.valid) return i;
        }
        const idx = self.next_slot;
        self.next_slot = (self.next_slot + 1) % MAX_PROMPT_SNAPSHOTS;
        return idx;
    }

    pub fn maxSnapshotTokens(self: *const PromptSnapshotRing) usize {
        var m: usize = 0;
        for (self.slots) |s| {
            if (s.valid and s.tokens.items.len > m) m = s.tokens.items.len;
        }
        return m;
    }
};

/// Tracks the token sequence represented by the engine's live state.
/// The optional anchor manifest stores token IDs and hashes on disk.
pub const WarmStartCache = struct {
    alloc: std.mem.Allocator,
    io: Io,
    cached_tokens: std.ArrayList(i32) = .empty,
    last_top: ?eng.Top128Result = null,
    hits: u64 = 0,
    misses: u64 = 0,
    tokens_saved: u64 = 0,
    nvme_dir: []const u8 = "zeink_kv_cache",

    pub fn init(alloc: std.mem.Allocator, io: Io) WarmStartCache {
        return .{ .alloc = alloc, .io = io };
    }

    pub fn deinit(self: *WarmStartCache) void {
        self.cached_tokens.deinit(self.alloc);
    }

    pub fn hashSlot(prev_hash: [32]u8, tokens: []const i32) [32]u8 {
        var h = Blake3.init(.{});
        h.update(&prev_hash);
        h.update(std.mem.sliceAsBytes(tokens));
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// The live ShortConv history and sliding-window KV correspond to one position.
    /// Reuse that state only when the new prompt contains the entire cached sequence.
    pub fn matchPrefix(self: *WarmStartCache, tokens: []const i32) usize {
        const cached = self.cached_tokens.items;
        const can_use = cached.len > 0 and std.mem.startsWith(i32, tokens, cached) and
            (tokens.len > cached.len or self.last_top != null);
        if (can_use) {
            self.hits += 1;
            self.tokens_saved += cached.len;
            return cached.len;
        }
        self.misses += 1;
        return 0;
    }

    fn invalidate(self: *WarmStartCache) void {
        self.cached_tokens.clearRetainingCapacity();
        self.last_top = null;
    }

    pub fn recordTokens(self: *WarmStartCache, tokens: []const i32, last_top: ?eng.Top128Result) !void {
        self.invalidate();
        errdefer self.invalidate();
        try self.cached_tokens.appendSlice(self.alloc, tokens);
        self.last_top = last_top;
    }

    /// Write the system/tools anchor token manifest under its first slot hash.
    pub fn spillAnchorMetadata(self: *WarmStartCache) void {
        const tokens = self.cached_tokens.items;
        if (tokens.len < SLOT_TOKENS) return;
        const cwd = Io.Dir.cwd();
        cwd.createDirPath(self.io, self.nvme_dir) catch return;
        var name_buf: [128]u8 = undefined;
        const h0 = hashSlot(@splat(0), tokens[0..SLOT_TOKENS]);
        const path = std.fmt.bufPrint(&name_buf, "{s}/slot_{x:0>2}{x:0>2}{x:0>2}{x:0>2}.zckv", .{
            self.nvme_dir, h0[0], h0[1], h0[2], h0[3],
        }) catch return;
        const f = cwd.createFile(self.io, path, .{ .truncate = true }) catch return;
        defer f.close(self.io);
        var wbuf: [4096]u8 = undefined;
        var fw = f.writer(self.io, &wbuf);
        fw.interface.writeAll(std.mem.sliceAsBytes(tokens[0..@min(tokens.len, ANCHOR_MAX_TOKENS)])) catch return;
        fw.interface.flush() catch {};
    }
};

/// Remembers reasoning_content generated by this server so an OpenAI client that
/// strips it from replayed tool-loop messages cannot erase the model's own plan.
/// Entries are matched by tool_call id first, then by a fingerprint of the tool
/// names/arguments.
pub const ReasoningCache = struct {
    const Entry = struct {
        reasoning: []u8,
        tool_ids: [][]u8,
        fingerprint: u64,
        /// Exact generated assistant segment (thinking + tool call + sampling end).
        /// Re-encoding the reasoning text is not token-identical (BPE merges are
        /// context dependent), so the KV prefix is restored with these IDs.
        tokens: []i32,
    };

    alloc: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,
    max_entries: usize = 8,

    pub fn init(alloc: std.mem.Allocator) ReasoningCache {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *ReasoningCache) void {
        for (self.entries.items) |e| self.freeEntry(e);
        self.entries.deinit(self.alloc);
    }

    fn freeEntry(self: *ReasoningCache, e: Entry) void {
        self.alloc.free(e.reasoning);
        for (e.tool_ids) |id| self.alloc.free(id);
        self.alloc.free(e.tool_ids);
        self.alloc.free(e.tokens);
    }

    pub fn put(self: *ReasoningCache, reasoning: []const u8, tool_ids: []const []const u8, fingerprint: u64, tokens: []const i32) !void {
        if (reasoning.len == 0) return;
        if (self.entries.items.len >= self.max_entries) {
            const old = self.entries.orderedRemove(0);
            self.freeEntry(old);
        }
        const owned_reasoning = try self.alloc.dupe(u8, reasoning);
        errdefer self.alloc.free(owned_reasoning);
        const owned_ids = try self.alloc.alloc([]u8, tool_ids.len);
        var n: usize = 0;
        errdefer {
            for (owned_ids[0..n]) |id| self.alloc.free(id);
            self.alloc.free(owned_ids);
        }
        for (tool_ids, 0..) |id, i| {
            owned_ids[i] = try self.alloc.dupe(u8, id);
            n += 1;
        }
        const owned_tokens = try self.alloc.dupe(i32, tokens);
        errdefer self.alloc.free(owned_tokens);
        try self.entries.append(self.alloc, .{
            .reasoning = owned_reasoning,
            .tool_ids = owned_ids,
            .fingerprint = fingerprint,
            .tokens = owned_tokens,
        });
    }

    pub fn find(self: *const ReasoningCache, tool_ids: []const []const u8, fingerprint: u64) ?*const Entry {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            // A rewritten branch may reuse a tool ID with a different call.
            if (fingerprint != 0 and e.fingerprint != fingerprint) continue;
            for (tool_ids) |want| {
                for (e.tool_ids) |have| {
                    if (std.mem.eql(u8, want, have)) return e;
                }
            }
        }
        i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].fingerprint == fingerprint) return &self.entries.items[i];
        }
        return null;
    }
};

/// High/low-watermark eviction of superseded screenshots in a vision tool loop.
///
/// Sliding-window eviction ("always keep the last 2 images") rewrites earlier
/// messages on every new screenshot, so the KV prefix diverges on every visual
/// turn. Watermark eviction only touches history when the active image count
/// exceeds `high`, dropping back to `low` in one batch: turns 1..high stay
/// byte-identical prefixes, and the next `high - low` screenshots are again
/// pure appends. Images in the latest user/tool turn are never evicted.
pub const ScreenshotCompaction = struct {
    pub const placeholder = "[earlier screenshot omitted; see subsequent assistant analysis]";

    pub const Result = struct {
        /// Images still in the request after compaction.
        active: usize = 0,
        /// Image parts replaced with the placeholder text.
        evicted: usize = 0,
        /// Images left alone because they belong to the latest user/tool turn.
        protected: usize = 0,
    };

    pub fn isImagePart(part: std.json.Value) bool {
        if (part != .object) return false;
        const ty = part.object.get("type") orelse return false;
        if (ty != .string) return false;
        return std.mem.eql(u8, ty.string, "image") or
            std.mem.eql(u8, ty.string, "input_image") or
            std.mem.eql(u8, ty.string, "image_url");
    }

    /// Compact `messages` in place. `high == 0` disables eviction.
    pub fn apply(alloc: std.mem.Allocator, messages: []std.json.Value, high: usize, low: usize) !Result {
        var res = Result{};
        if (high == 0) return res;
        // Never evict the latest user/tool turn: its screenshot is the one the
        // model is being asked about right now.
        var last_turn: usize = 0;
        for (messages, 0..) |m, i| {
            if (m != .object) continue;
            const role = m.object.get("role") orelse continue;
            if (role != .string) continue;
            if (std.mem.eql(u8, role.string, "user") or std.mem.eql(u8, role.string, "tool")) last_turn = i;
        }
        const Slot = struct { msg: usize, part: usize };
        var slots: std.ArrayList(Slot) = .empty;
        defer slots.deinit(alloc);
        for (messages, 0..) |m, i| {
            if (m != .object) continue;
            const content = m.object.getPtr("content") orelse continue;
            if (content.* != .array) continue;
            for (content.array.items, 0..) |part, j| {
                if (!isImagePart(part)) continue;
                res.active += 1;
                if (i >= last_turn) {
                    res.protected += 1;
                    continue;
                }
                try slots.append(alloc, .{ .msg = i, .part = j });
            }
        }
        if (res.active <= high) return res;
        const target = @min(low, high);
        const evict = @min(res.active - target, slots.items.len);
        for (slots.items[0..evict]) |s| {
            const content = messages[s.msg].object.getPtr("content").?;
            const obj = &content.array.items[s.part].object;
            _ = obj.orderedRemove("image_url");
            _ = obj.orderedRemove("image");
            _ = obj.orderedRemove("input_image");
            try obj.put(alloc, "type", .{ .string = "text" });
            try obj.put(alloc, "text", .{ .string = placeholder });
            res.evicted += 1;
        }
        res.active -= res.evicted;
        return res;
    }
};

/// Host-RAM cache of encoded ViT embeddings, keyed by BLAKE3(image bytes).
/// A hit avoids re-uploading the mmproj weights, re-running 23 ViT blocks and
/// borrowing 40 Elastic pages (~640 MiB) for a bitmap that has already been
/// encoded in this conversation. ~2.7 MB per 800x600 image (300 x 2304 f32).
pub const ImageEmbeddingCache = struct {
    const Entry = struct { embeds: []f32, n_tokens: usize };

    alloc: std.mem.Allocator,
    entries: std.AutoHashMapUnmanaged([32]u8, Entry) = .empty,
    lru: std.ArrayListUnmanaged([32]u8) = .empty,
    max_entries: usize = 64,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(alloc: std.mem.Allocator) ImageEmbeddingCache {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *ImageEmbeddingCache) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| self.alloc.free(e.embeds);
        self.entries.deinit(self.alloc);
        self.lru.deinit(self.alloc);
    }

    pub fn hashBytes(bytes: []const u8) [32]u8 {
        var h = Blake3.init(.{});
        h.update(bytes);
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// Deterministic, collision-resistant pseudo token ID for an image span.
    /// Negative IDs can never collide with a real vocabulary ID; image rows
    /// bypass the embedding table (`is_img` mask) so they are never indexed.
    pub fn pseudoTokenId(hash: [32]u8) i32 {
        const u = std.mem.readInt(u32, hash[0..4], .little);
        return @bitCast(0xC000_0000 | (u & 0x0FFF_FFFF));
    }

    pub fn get(self: *ImageEmbeddingCache, hash: [32]u8) ?Entry {
        const e = self.entries.get(hash) orelse {
            self.misses += 1;
            return null;
        };
        self.hits += 1;
        // Move the hit to the tail of the LRU list.
        for (self.lru.items, 0..) |k, i| {
            if (std.mem.eql(u8, &k, &hash)) {
                _ = self.lru.orderedRemove(i);
                self.lru.append(self.alloc, k) catch {};
                break;
            }
        }
        return e;
    }

    pub fn put(self: *ImageEmbeddingCache, hash: [32]u8, embeds: []const f32, n_tokens: usize) !void {
        if (self.entries.contains(hash)) return;
        const owned = try self.alloc.dupe(f32, embeds);
        errdefer self.alloc.free(owned);
        if (self.lru.items.len >= self.max_entries) {
            const oldest = self.lru.orderedRemove(0);
            if (self.entries.fetchRemove(oldest)) |old| self.alloc.free(old.value.embeds);
        }
        try self.entries.put(self.alloc, hash, .{ .embeds = owned, .n_tokens = n_tokens });
        try self.lru.append(self.alloc, hash);
    }
};

pub const HttpServer = struct {
    alloc: std.mem.Allocator,
    io: Io,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    chat_tmpl: *const chat.ChatTemplate,
    vision: ?*vis.VisionEncoder,
    pool: *mp.MemPool,
    cache: WarmStartCache,
    reasoning_cache: ReasoningCache,
    image_cache: ImageEmbeddingCache,
    snapshots: PromptSnapshotRing = .{},
    live_valid: bool = false,
    cache_loopcd: bool = false,
    use_loopcd: bool,
    context_length: usize = DEFAULT_CONTEXT,
    debug_trace: bool = false,
    /// High/low-watermark screenshot eviction for vision tool loops
    /// (`--max-images` / `--keep-images`; 0 disables).
    max_images: usize = 6,
    keep_images: usize = 2,
    dump_requests_dir: ?[]const u8 = null,
    dump_request_seq: u64 = 0,
    rng: std.Random.DefaultPrng,
    completion_count: u64 = 0,

    pub fn init(
        alloc: std.mem.Allocator,
        io: Io,
        engine: *eng.Engine,
        spec_eng: *spec.SpecEngine,
        tokenizer: *const tok.Tokenizer,
        chat_tmpl: *const chat.ChatTemplate,
        vision: ?*vis.VisionEncoder,
        pool: *mp.MemPool,
        use_loopcd: bool,
    ) HttpServer {
        return .{
            .alloc = alloc,
            .io = io,
            .engine = engine,
            .spec_eng = spec_eng,
            .tokenizer = tokenizer,
            .chat_tmpl = chat_tmpl,
            .vision = vision,
            .pool = pool,
            .cache = WarmStartCache.init(alloc, io),
            .reasoning_cache = ReasoningCache.init(alloc),
            .image_cache = ImageEmbeddingCache.init(alloc),
            .use_loopcd = use_loopcd,
            .rng = std.Random.DefaultPrng.init(0x5A30_C0DE_1234_5678),
        };
    }

    pub fn deinit(self: *HttpServer) void {
        self.cache.deinit();
        self.reasoning_cache.deinit();
        self.image_cache.deinit();
        self.snapshots.deinit(self.alloc);
    }

    pub fn setContextLength(self: *HttpServer, tokens: usize) !void {
        if (tokens < 1024 or tokens > self.engine.maxContextTokens()) return error.InvalidContextLength;
        self.context_length = tokens;
    }

    pub fn serve(self: *HttpServer, host: []const u8, port: u16) !void {
        const addr = try Io.net.IpAddress.parse(host, port);
        var tcp = try addr.listen(self.io, .{ .reuse_address = true });
        defer tcp.deinit(self.io);

        std.debug.print(
            "[zeink] HTTP server listening on http://{s}:{d}\n" ++
                "  Endpoints: GET /health, GET /v1/models, POST /v1/prefill, POST /v1/chat/completions\n" ++
                "  Context: {d} tokens | Tools: true | Images: {} | VRAM: {d:.1} / {d:.0} MiB | Elastic pages: {d} | Draft: {s} | LoopCD: {}\n",
            .{
                host,
                port,
                self.context_length,
                self.vision != null,
                self.pool.vramAllocatedMiB(),
                @as(f64, @floatFromInt(self.pool.vram_cap_bytes)) / (1024.0 * 1024.0),
                self.engine.model.elastic_pages_total,
                self.engine.model.draftName(),
                self.use_loopcd,
            },
        );

        while (true) {
            const stream = tcp.accept(self.io) catch |err| {
                std.debug.print("[zeink] accept error: {any}\n", .{err});
                continue;
            };
            self.handleConnection(stream) catch |err| switch (err) {
                error.WriteFailed, error.ClientDisconnected => {},
                else => std.debug.print("[zeink] conn error: {any}\n", .{err}),
            };
        }
    }

    fn setTcpNoDelay(stream: Io.net.Stream) void {
        const one: i32 = 1;
        if (@import("builtin").os.tag == .windows) {
            const ws2 = std.os.windows.ws2_32;
            const winSockOpt = struct {
                extern "ws2_32" fn setsockopt(
                    s: Io.net.Socket.Handle,
                    level: i32,
                    optname: i32,
                    optval: [*]const u8,
                    optlen: i32,
                ) callconv(.winapi) i32;
            };
            _ = winSockOpt.setsockopt(
                stream.socket.handle,
                ws2.IPPROTO.TCP,
                ws2.TCP.NODELAY,
                @ptrCast(&one),
                @sizeOf(i32),
            );
        } else {
            std.posix.setsockopt(stream.socket.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&one)) catch {};
        }
    }

    fn handleConnection(self: *HttpServer, stream: Io.net.Stream) !void {
        defer stream.close(self.io);
        // Disable Nagle's algorithm so small SSE token/tool-call chunks never stall 15-40 ms on Windows 11.
        setTcpNoDelay(stream);
        var rbuf: [65536]u8 = undefined;
        var wbuf: [65536]u8 = undefined;
        var sr = stream.reader(self.io, &rbuf);
        var sw = stream.writer(self.io, &wbuf);
        var hsrv = std.http.Server.init(&sr.interface, &sw.interface);

        {
            var req = hsrv.receiveHead() catch return;
            const target = std.mem.sliceTo(req.head.target, '?');
            const method = req.head.method;

            if (method == .OPTIONS) {
                var headers = req.iterateHeaders();
                var allowed_headers: []const u8 = "content-type, authorization";
                while (headers.next()) |header| {
                    if (std.ascii.eqlIgnoreCase(header.name, "access-control-request-headers")) {
                        allowed_headers = header.value;
                        break;
                    }
                }
                try req.respond("", .{
                    .status = .no_content,
                    .keep_alive = false,
                    .extra_headers = &.{
                        .{ .name = "access-control-allow-origin", .value = "*" },
                        .{ .name = "access-control-allow-headers", .value = allowed_headers },
                        .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
                    },
                });
                return;
            }

            if (method == .GET and std.mem.eql(u8, target, "/health")) {
                var jbuf: [640]u8 = undefined;
                const body = try std.fmt.bufPrint(
                    &jbuf,
                    "{{\"status\":\"ok\",\"engine\":\"zeink-zig-0.17.1\",\"vram_mib\":{d:.1},\"vram_cap_mib\":{d},\"context_length\":{d},\"tools\":true,\"images\":{},\"cold_once_layers\":{d},\"cache_hits\":{d},\"cache_tokens_saved\":{d},\"host_kv_pages\":{d},\"checkpoint_tokens\":{d}}}",
                    .{ self.pool.vramAllocatedMiB(), self.pool.vramCapMiB(), self.context_length, self.vision != null, self.engine.model.countColdOnceLayers(), self.cache.hits, self.cache.tokens_saved, self.engine.kv_tail_pages_used, self.snapshots.maxSnapshotTokens() },
                );
                try self.respondJson(&req, body);
                return;
            }

            const model_list = std.mem.eql(u8, target, "/v1/models");
            const model_detail = std.mem.eql(u8, target, "/v1/models/" ++ api.model_id);
            if (method == .GET and (model_list or model_detail)) {
                var jbuf: [1024]u8 = undefined;
                const body = try std.fmt.bufPrint(
                    &jbuf,
                    "{s}{{\"id\":\"" ++ api.model_id ++ "\",\"object\":\"model\",\"owned_by\":\"zeink\",\"created\":0," ++
                        "\"context_length\":{d},\"max_tokens\":{d},\"supports_tools\":true,\"supports_images\":{},\"supports_thinking\":true," ++
                        "\"capabilities\":{{\"tools\":true,\"images\":{},\"reasoning\":true,\"context_length\":{d}}}," ++
                        "\"input_modalities\":[\"text\"{s}],\"output_modalities\":[\"text\"]}}{s}",
                    .{
                        if (model_list) "{\"object\":\"list\",\"data\":[" else "",
                        self.context_length,
                        self.context_length,
                        self.vision != null,
                        self.vision != null,
                        self.context_length,
                        if (self.vision != null) ",\"image\"" else "",
                        if (model_list) "]}" else "",
                    },
                );
                try self.respondJson(&req, body);
                return;
            }

            if (method == .POST and (std.mem.eql(u8, target, "/v1/prefill") or std.mem.eql(u8, target, "/v1/chat/completions"))) {
                const is_prefill = std.mem.eql(u8, target, "/v1/prefill");
                var btmp: [8192]u8 = undefined;
                const br = try req.readerExpectContinue(&btmp);
                const body = br.allocRemaining(self.alloc, .limited(16 * 1024 * 1024)) catch |err| {
                    if (err == error.StreamTooLong)
                        return self.respondError(&req, .payload_too_large, "request_too_large", "The request body exceeds 16 MiB.");
                    return err;
                };
                defer self.alloc.free(body);

                try self.handleInferenceRequest(&req, body, stream, is_prefill);
                return;
            }

            return self.respondError(&req, .not_found, "not_found", "Unknown endpoint.");
        }
    }

    fn respondJson(self: *HttpServer, req: *std.http.Server.Request, body: []const u8) !void {
        _ = self;
        try req.respond(body, .{
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "content-type", .value = "application/json" },
                .{ .name = "access-control-allow-origin", .value = "*" },
            },
        });
    }

    fn respondError(self: *HttpServer, req: *std.http.Server.Request, status: std.http.Status, code: []const u8, message: []const u8) !void {
        const body = try std.json.Stringify.valueAlloc(self.alloc, apiError(status, code, message), .{});
        defer self.alloc.free(body);
        try req.respond(body, .{
            .status = status,
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "content-type", .value = "application/json" },
                .{ .name = "access-control-allow-origin", .value = "*" },
            },
        });
    }

    fn inferenceError(self: *HttpServer, req: *std.http.Server.Request, writer: ?*std.http.BodyWriter, err: anyerror) !void {
        return self.requestError(req, writer, .internal_server_error, "inference_error", @errorName(err));
    }

    fn requestError(self: *HttpServer, req: *std.http.Server.Request, writer: ?*std.http.BodyWriter, status: std.http.Status, code: []const u8, message: []const u8) !void {
        if (writer) |w| {
            try w.writer.writeAll("data: ");
            try std.json.Stringify.value(apiError(status, code, message), .{}, &w.writer);
            try w.writer.writeAll("\n\n");
            try flushEventStream(w);
            return endEventStream(w);
        }
        return self.respondError(req, status, code, message);
    }

    /// A rendered prompt plus the expanded token stream needed by the engine.
    /// Image embedding rows replace token embeddings from `span.pos` onward, so
    /// placeholder IDs are inserted to keep token positions and text aligned.
    const Prepared = struct {
        tokens: []i32,
        spans: []eng.ImageSpan,
        embeds: [][]f32,
        /// `embeds[i]` is freed by the request only when `embed_owned[i]` is true;
        /// cache hits borrow the host-RAM copy owned by `image_cache`.
        embed_owned: []bool,
        forced_tool: ?[]const u8,
        tools_declared: bool = false,
        /// Per-request LoopCD override (`"loopcd": true|false`); null = server default.
        loopcd: ?bool = null,

        fn deinit(self: *Prepared, alloc: std.mem.Allocator) void {
            alloc.free(self.tokens);
            alloc.free(self.spans);
            for (self.embeds, self.embed_owned) |e, owned| {
                if (owned) alloc.free(e);
            }
            alloc.free(self.embeds);
            alloc.free(self.embed_owned);
        }
    };

    /// Re-attach reasoning_content that this server generated on an earlier
    /// tool-loop step but the client stripped when replaying history.  Only
    /// assistant tool-call messages after the latest user message are touched;
    /// older turns keep the official template behavior.  Returns a re-serialized
    /// request body when anything changed.
    const ReasoningSplice = struct { tokens: []const i32 };
    const ReattachResult = struct {
        changed: bool = false,
        splices: []const ReasoningSplice = &.{},
    };

    fn reattachReasoning(self: *HttpServer, alloc: std.mem.Allocator, root: *std.json.Value) !ReattachResult {
        if (root.* != .object) return .{};
        const messages_ptr = root.object.getPtr("messages") orelse return .{};
        if (messages_ptr.* != .array) return .{};
        const messages = &messages_ptr.array;
        var last_user: ?usize = null;
        for (messages.items, 0..) |m, i| {
            if (m != .object) continue;
            const role = m.object.get("role") orelse continue;
            if (role == .string and std.mem.eql(u8, role.string, "user")) last_user = i;
        }
        const start = if (last_user) |u| u + 1 else 0;
        var changed = false;
        var splices: std.ArrayList(ReasoningSplice) = .empty;
        for (messages.items[start..], start..) |*m, idx| {
            if (m.* != .object) continue;
            const obj = &m.object;
            const role = obj.get("role") orelse continue;
            if (role != .string or !std.mem.eql(u8, role.string, "assistant")) continue;
            const tcs = obj.get("tool_calls") orelse continue;
            if (tcs != .array or tcs.array.items.len == 0) continue;
            if (obj.get("reasoning_content")) |r| {
                if (r == .string and r.string.len > 0) continue;
            }
            if (obj.get("reasoning")) |r| {
                if (r == .string and r.string.len > 0) continue;
            }
            var ids_buf: [8][]const u8 = undefined;
            var n_ids: usize = 0;
            var fp = std.hash.Wyhash.init(0);
            for (tcs.array.items) |tc| {
                if (tc != .object) continue;
                if (tc.object.get("id")) |id| {
                    if (id == .string) {
                        if (n_ids < ids_buf.len) {
                            ids_buf[n_ids] = id.string;
                            n_ids += 1;
                        }
                        fp.update(id.string);
                    }
                }
                if (tc.object.get("function")) |f| {
                    if (f == .object) {
                        if (f.object.get("name")) |nm| {
                            if (nm == .string) fp.update(nm.string);
                        }
                        if (f.object.get("arguments")) |a| {
                            if (a == .string) fp.update(a.string);
                        }
                    }
                }
            }
            const entry = self.reasoning_cache.find(ids_buf[0..n_ids], fp.final()) orelse continue;
            obj.put(alloc, "reasoning_content", .{ .string = entry.reasoning }) catch continue;
            changed = true;
            if (entry.tokens.len > 0) {
                try splices.append(alloc, .{ .tokens = try alloc.dupe(i32, entry.tokens) });
            }
            if (self.debug_trace) std.debug.print(
                "[trace] reattached reasoning_content ({d} chars, {d} exact tokens) to assistant tool-call step {d} (client stripped it)\n",
                .{ entry.reasoning.len, entry.tokens.len, idx },
            );
        }
        if (!changed) return .{};
        return .{ .changed = true, .splices = splices.items };
    }

    /// Replace each re-rendered assistant tool-call segment with the exact token
    /// IDs the model generated, restoring a 100% KV prefix match.  Segments are
    /// anchored by `<|message_model|><|content_thinking|>` and end at
    /// `<|content_model_end_sampling|>`.
    fn applyReasoningSplices(self: *HttpServer, alloc: std.mem.Allocator, tokens: *std.ArrayList(i32), splices: []const ReasoningSplice) !void {
        var limit = tokens.items.len;
        var si = splices.len;
        while (si > 0) {
            si -= 1;
            const splice = splices[si];
            if (splice.tokens.len == 0 or limit < 2) continue;
            var found: ?usize = null;
            var i: usize = limit;
            while (i >= 2) : (i -= 1) {
                if (tokens.items[i - 2] == self.tokenizer.message_model_id and
                    tokens.items[i - 1] == self.tokenizer.content_thinking_id)
                {
                    found = i - 2;
                    break;
                }
            }
            const s = found orelse continue;
            var e = s;
            while (e < tokens.items.len and tokens.items[e] != self.tokenizer.sampling_end_id) : (e += 1) {}
            if (e >= tokens.items.len) continue;
            try tokens.replaceRange(alloc, s, e + 1 - s, splice.tokens);
            limit = s;
        }
    }

    fn prepare(self: *HttpServer, root: std.json.Value, built: *const chat.RenderResult, progress: *InferenceProgress, splices: []const ReasoningSplice) !Prepared {
        try progress.poll();
        const prompt_txt = built.prompt();
        const gen_prefix = built.genPrefix();
        const full = if (gen_prefix.len > 0)
            try std.mem.concat(self.alloc, u8, &.{ prompt_txt, gen_prefix })
        else
            prompt_txt;
        defer if (gen_prefix.len > 0) self.alloc.free(full);

        const raw = try self.tokenizer.encode(self.alloc, full);
        var tokens: std.ArrayList(i32) = .fromOwnedSlice(raw);
        errdefer tokens.deinit(self.alloc);
        try self.applyReasoningSplices(self.alloc, &tokens, splices);

        var spans: std.ArrayList(eng.ImageSpan) = .empty;
        errdefer spans.deinit(self.alloc);
        var embeds: std.ArrayList([]f32) = .empty;
        var embed_owned: std.ArrayList(bool) = .empty;
        errdefer {
            for (embeds.items, embed_owned.items) |e, owned| {
                if (owned) self.alloc.free(e);
            }
            embeds.deinit(self.alloc);
            embed_owned.deinit(self.alloc);
        }

        const marker = self.tokenizer.content_image_id;
        var search_from: usize = 0;

        for (0..built.imageCount()) |img_i| {
            const url = built.imageUrl(img_i);
            try progress.poll();
            var found: ?usize = null;
            var i = search_from;
            while (i < tokens.items.len) : (i += 1) {
                if (marker >= 0 and tokens.items[i] == marker) {
                    found = i;
                    break;
                }
            }
            const m = found orelse return error.MissingImageMarker;
            search_from = m + 1;

            const vision = self.vision orelse return error.VisionUnavailable;
            const bytes = try img.loadBytes(self.alloc, self.io, url);
            defer self.alloc.free(bytes);
            const hash = ImageEmbeddingCache.hashBytes(bytes);
            const pseudo: i32 = ImageEmbeddingCache.pseudoTokenId(hash);

            var encoded: ImageEmbeddingCache.Entry = undefined;
            var owned: bool = false;
            if (self.image_cache.get(hash)) |cached| {
                encoded = .{ .embeds = cached.embeds, .n_tokens = cached.n_tokens };
                std.debug.print(
                    "[zeink] image cache hit: {d} tokens | ViT skipped (0 elastic pages) | hash={x:0>2}{x:0>2}{x:0>2}{x:0>2}\n",
                    .{ encoded.n_tokens, hash[0], hash[1], hash[2], hash[3] },
                );
            } else {
                const fresh = try img.encode(self.alloc, vision, bytes);
                encoded = .{ .embeds = fresh.embeds, .n_tokens = fresh.n_tokens };
                owned = true;
                std.debug.print(
                    "[zeink] image encoded: {d} tokens | hash={x:0>2}{x:0>2}{x:0>2}{x:0>2}\n",
                    .{ encoded.n_tokens, hash[0], hash[1], hash[2], hash[3] },
                );
                self.image_cache.put(hash, encoded.embeds, encoded.n_tokens) catch {};
            }
            embeds.append(self.alloc, encoded.embeds) catch |err| {
                if (owned) self.alloc.free(encoded.embeds);
                return err;
            };
            embed_owned.append(self.alloc, owned) catch |err| {
                _ = embeds.pop();
                if (owned) self.alloc.free(encoded.embeds);
                return err;
            };

            const pos = m + 1;
            const ph = try self.alloc.alloc(i32, encoded.n_tokens);
            defer self.alloc.free(ph);
            @memset(ph, pseudo);
            try tokens.insertSlice(self.alloc, pos, ph);
            try spans.append(self.alloc, .{
                .pos = pos,
                .n_tokens = encoded.n_tokens,
                .embeds = encoded.embeds,
            });
            search_from = pos + encoded.n_tokens;
            try progress.poll();
        }

        const token_slice = try tokens.toOwnedSlice(self.alloc);
        errdefer self.alloc.free(token_slice);
        const span_slice = try spans.toOwnedSlice(self.alloc);
        errdefer self.alloc.free(span_slice);
        var loopcd: ?bool = null;
        if (root == .object) {
            if (root.object.get("loopcd")) |v| {
                if (v == .bool) loopcd = v.bool;
            }
        }
        return .{
            .tokens = token_slice,
            .spans = span_slice,
            .embeds = try embeds.toOwnedSlice(self.alloc),
            .embed_owned = try embed_owned.toOwnedSlice(self.alloc),
            .forced_tool = built.forcedTool(),
            .tools_declared = built.toolsDeclared(),
            .loopcd = loopcd,
        };
    }

    fn forwardOpts(self: *HttpServer, prep: *const Prepared) eng.ForwardOpts {
        return .{
            .record_draft = true,
            .loopcd = prep.loopcd orelse self.use_loopcd,
            .img_spans = if (prep.spans.len > 0) prep.spans else null,
        };
    }

    fn savePromptSnapshotSlot(self: *HttpServer, tokens: []const i32, top: eng.Top128Result, loopcd: bool) void {
        const slot_idx = self.snapshots.pickSaveSlot(tokens.len);
        const snap = &self.snapshots.slots[slot_idx];
        snap.invalidate();
        snap.tokens.ensureTotalCapacity(self.alloc, tokens.len) catch |err| {
            std.debug.print("[zeink] prompt snapshot OOM: {s}\n", .{@errorName(err)});
            return;
        };
        if (self.engine.savePromptSnapshot(self.alloc, &snap.state)) {
            snap.tokens.appendSliceAssumeCapacity(tokens);
            snap.top = top;
            snap.loopcd = loopcd;
            snap.valid = true;
        } else |err| {
            std.debug.print("[zeink] prompt snapshot unavailable: {s}\n", .{@errorName(err)});
        }
    }

    fn prefillPrompt(self: *HttpServer, prep: *const Prepared, save_snapshot: bool, top: *eng.Top128Result, progress: ?eng.PrefillProgress) !usize {
        const tokens = prep.tokens;
        const loopcd = prep.loopcd orelse self.use_loopcd;
        if (self.debug_trace) self.tracePrefixMismatch(tokens);

        // Check for an already-disconnected client BEFORE touching live GPU state
        // or snapshots so 0-tok probe disconnects leave the prefix cache intact.
        if (progress) |p| try p.notify(p.context);

        // STRICT EXACT-SNAPSHOT INVARIANT:
        // Never prefill from `matched > 0` unless:
        //   (A) live GPU state is completely valid AND `matched == engine.cur_seq_len` (pure append, zero rewind!), OR
        //   (B) we explicitly restore a saved in-memory PromptState snapshot whose `snap.seq_len == matched`.
        // Otherwise call `engine.resetState()` and start from `matched = 0`.
        var matched: usize = 0;

        // Case A: Exact Live Append (zero rewind).
        const cached = self.cache.cached_tokens.items;
        const live_can_append = self.live_valid and
            self.cache_loopcd == loopcd and
            cached.len > 0 and
            cached.len == self.engine.cur_seq_len and
            tokens.len >= cached.len and
            std.mem.startsWith(i32, tokens, cached) and
            (tokens.len > cached.len or self.cache.last_top != null);

        if (live_can_append) {
            matched = cached.len;
            self.cache.hits += 1;
            self.cache.tokens_saved += matched;
            if (matched == tokens.len) {
                top.* = self.cache.last_top.?;
            }
            self.snapshots.invalidateAfter(matched);
            if (self.debug_trace) std.debug.print("[trace] cache=live-append matched={d}/{d} delta={d}\n", .{ matched, tokens.len, tokens.len - matched });
        } else if (self.snapshots.findBestMatch(tokens, loopcd)) |slot_idx| {
            // Case B: Exact Snapshot Restore (e.g. harness stripped <think> or client aborted).
            const snap = &self.snapshots.slots[slot_idx];
            const snap_len = snap.tokens.items.len;
            self.live_valid = false;
            self.cache.invalidate();
            self.engine.restorePromptSnapshot(&snap.state) catch |err| {
                snap.invalidate();
                return err;
            };
            std.debug.assert(self.engine.cur_seq_len == snap_len);
            matched = snap_len;
            self.cache.hits += 1;
            self.cache.tokens_saved += matched;
            if (matched == tokens.len) {
                top.* = snap.top;
            }
            // Any subsequent prefill or decode writes Global KV at positions >= matched,
            // invalidating snapshots deeper than `matched` while keeping snapshots <= matched clean.
            self.snapshots.invalidateAfter(matched);
            if (self.debug_trace) std.debug.print("[trace] cache=snapshot-restore slot={d} matched={d}/{d} delta={d}\n", .{ slot_idx, matched, tokens.len, tokens.len - matched });
        } else {
            // Case C: Cold Reset.
            self.live_valid = false;
            self.cache.invalidate();
            self.cache.misses += 1;
            self.snapshots.invalidateAll();
            try self.engine.resetState();
            matched = 0;
            if (self.debug_trace) std.debug.print("[trace] cache=cold-reset prompt={d} tok\n", .{tokens.len});
        }

        self.cache_loopcd = loopcd;

        if (matched < tokens.len) {
            // Mark live state invalid while prefill mutates GPU KV/SWA/ShortConv4.
            // On client abort/error, `live_valid` remains false and snapshots <= matched stay intact.
            self.live_valid = false;
            self.cache.invalidate();
            var opts = self.forwardOpts(prep);
            opts.prefill_progress = progress;
            try self.engine.prefill(tokens[matched..], matched, opts, top);
        }

        std.debug.assert(self.engine.cur_seq_len == tokens.len);
        try self.cache.recordTokens(tokens, top.*);
        self.live_valid = true;

        // Save an exact snapshot immediately at `pos == tokens.len` (BEFORE decode
        // overwrites SWA rings and 192 ShortConv4 states with <think> tokens).
        if (save_snapshot and tokens.len > 0) {
            self.savePromptSnapshotSlot(tokens, top.*, loopcd);
        }
        return matched;
    }

    /// With --debug, show exactly where a new prompt stops matching the live
    /// prefix or any saved snapshot, so a cache break is never a mystery.
    fn tracePrefixMismatch(self: *HttpServer, tokens: []const i32) void {
        const Best = struct {
            len: usize = 0,
            old: i32 = -1,
            new: i32 = -1,
            total: usize = 0,
            label: [32]u8 = undefined,
            label_len: usize = 0,

            fn consider(b: *@This(), old: []const i32, new_tokens: []const i32, label: []const u8) void {
                if (old.len == 0) return;
                const n = @min(old.len, new_tokens.len);
                var i: usize = 0;
                while (i < n and old[i] == new_tokens[i]) : (i += 1) {}
                if (i <= b.len) return;
                b.len = i;
                b.total = old.len;
                b.old = if (i < n) old[i] else -1;
                b.new = if (i < n) new_tokens[i] else -1;
                b.label_len = @min(label.len, b.label.len);
                @memcpy(b.label[0..b.label_len], label[0..b.label_len]);
            }
        };
        var best: Best = .{};
        best.consider(self.cache.cached_tokens.items, tokens, "live");
        var name_buf: [32]u8 = undefined;
        for (self.snapshots.slots, 0..) |s, si| {
            if (!s.valid) continue;
            const label = std.fmt.bufPrint(&name_buf, "snap[{d}]", .{si}) catch "snap";
            best.consider(s.tokens.items, tokens, label);
        }
        if (best.total > best.len) {
            std.debug.print("[trace] mismatch_at={d}: old_tok={d} vs new_tok={d} (candidate={s} len={d} prompt={d})\n", .{
                best.len, best.old, best.new, best.label[0..best.label_len], best.total, tokens.len,
            });
        }
    }

    fn shouldIsolateSideRequest(self: *const HttpServer, prep: *const Prepared, max_tokens: usize) bool {
        if (!self.live_valid or prep.tools_declared or prep.forced_tool != null or prep.spans.len != 0)
            return false;
        if (max_tokens > 128 or prep.tokens.len > 2048) return false;
        const cached = self.cache.cached_tokens.items;
        if (cached.len != self.engine.cur_seq_len) return false;
        const rows = prep.tokens.len + max_tokens + eng.MAX_DECODE_M;
        if (rows > cached.len / 2) return false;
        if (std.mem.startsWith(i32, prep.tokens, cached)) return false;
        return self.snapshots.findBestMatch(prep.tokens, prep.loopcd orelse self.use_loopcd) == null;
    }

    fn prefillSideRequest(self: *HttpServer, prep: *const Prepared, top: *eng.Top128Result, progress: ?eng.PrefillProgress) !usize {
        if (progress) |p| try p.notify(p.context);
        try self.engine.resetSideRequest();
        var opts = self.forwardOpts(prep);
        opts.prefill_progress = progress;
        if (self.debug_trace) std.debug.print("[trace] cache=isolated-side-request prompt={d} tok\n", .{prep.tokens.len});
        try self.engine.prefill(prep.tokens, 0, opts, top);
        return 0;
    }

    fn handlePrefill(self: *HttpServer, req: *std.http.Server.Request, body: []const u8, disconnected: *const std.atomic.Value(bool)) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.alloc, body, .{}) catch
            return self.respondError(req, .bad_request, "invalid_json", "The request body is not valid JSON.");
        defer parsed.deinit();

        var built = self.chat_tmpl.render(body, true) catch |err|
            return self.respondError(req, .bad_request, "invalid_prompt", @errorName(err));
        defer built.deinit();
        const t0 = Io.Clock.awake.now(self.io);
        var progress: InferenceProgress = .{ .engine = self.engine, .io = self.io, .last = t0, .disconnected = disconnected };
        try progress.startConsole();
        defer progress.stopConsole();
        var prep = self.prepare(parsed.value, &built, &progress, &.{}) catch |err| switch (err) {
            error.ClientDisconnected => return err,
            else => return self.respondError(req, .bad_request, "invalid_prompt", @errorName(err)),
        };
        defer prep.deinit(self.alloc);
        const tokens = prep.tokens;

        if (tokens.len == 0) return self.respondError(req, .bad_request, "invalid_prompt", "The prompt is empty.");
        if (tokens.len > self.context_length)
            return self.respondError(req, .bad_request, "context_length_exceeded", "The prompt exceeds the context window.");

        var last_top: eng.Top128Result = .{};
        const matched = self.prefillPrompt(&prep, true, &last_top, progress.callback()) catch |err| switch (err) {
            error.ClientDisconnected => {
                self.live_valid = false;
                self.cache.invalidate();
                return err;
            },
            else => {
                self.live_valid = false;
                self.cache.invalidate();
                return self.respondError(req, .internal_server_error, "inference_error", @errorName(err));
            },
        };
        if (matched < tokens.len) self.cache.spillAnchorMetadata();

        const dt_ns = t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds;
        const dt_s = @max(@as(f64, @floatFromInt(dt_ns)) / 1e9, 1e-6);
        const computed = tokens.len - matched;
        var jbuf: [512]u8 = undefined;
        const resp = try std.fmt.bufPrint(
            &jbuf,
            "{{\"status\":\"prefilled\",\"total_tokens\":{d},\"cached_tokens\":{d},\"computed_tokens\":{d},\"prefill_tps\":{d:.1},\"images\":{d}}}",
            .{ tokens.len, matched, computed, @as(f64, @floatFromInt(computed)) / dt_s, prep.spans.len },
        );
        try self.respondJson(req, resp);
    }

    fn dumpRequestBody(self: *HttpServer, body: []const u8, prefill_only: bool) void {
        const dir = self.dump_requests_dir orelse return;
        self.dump_request_seq += 1;
        const cwd = Io.Dir.cwd();
        cwd.createDirPath(self.io, dir) catch return;
        var path_buf: [512]u8 = undefined;
        const kind: []const u8 = if (prefill_only) "prefill" else "chat";
        const path = std.fmt.bufPrint(&path_buf, "{s}/req_{d:0>4}_{s}.json", .{ dir, self.dump_request_seq, kind }) catch return;
        const f = cwd.createFile(self.io, path, .{ .truncate = true }) catch return;
        defer f.close(self.io);
        var wbuf: [4096]u8 = undefined;
        var fw = f.writer(self.io, &wbuf);
        fw.interface.writeAll(body) catch return;
        fw.interface.flush() catch {};
    }

    fn handleInferenceRequest(self: *HttpServer, req: *std.http.Server.Request, body: []const u8, stream: Io.net.Stream, prefill_only: bool) !void {
        self.dumpRequestBody(body, prefill_only);
        var disconnected = std.atomic.Value(bool).init(false);
        var watcher = try self.io.concurrent(watchDisconnect, .{ self.io, stream, &disconnected });
        defer watcher.cancel(self.io);
        var generated: usize = 0;
        const result = if (prefill_only) self.handlePrefill(req, body, &disconnected) else self.runChat(req, body, &disconnected, &generated);
        result catch |err| switch (err) {
            error.ClientDisconnected, error.WriteFailed => std.debug.print("[zeink] client disconnected (aborted at tok {d})\n", .{generated}),
            else => return err,
        };
    }

    fn runChat(self: *HttpServer, req: *std.http.Server.Request, body: []const u8, disconnected: *std.atomic.Value(bool), gen_count: *usize) !void {
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const alloc = arena.allocator();
        var root = std.json.parseFromSliceLeaky(std.json.Value, alloc, body, .{}) catch
            return self.respondError(req, .bad_request, "invalid_json", "The request body is not valid JSON.");
        var stops: [4][]const u8 = undefined;
        const options = api.ChatOptions.parse(root, &stops) catch |err|
            return self.respondError(req, .bad_request, "invalid_request", @errorName(err));
        const reasoning_field: []const u8 = if (options.reasoning_alias) "reasoning" else "reasoning_content";
        // Backstop for clients that drop reasoning_content from replayed tool-loop steps.
        const reattach = try self.reattachReasoning(alloc, &root);
        var compacted: ScreenshotCompaction.Result = .{};
        if (self.max_images > 0 and root == .object) {
            if (root.object.getPtr("messages")) |msgs_ptr| {
                if (msgs_ptr.* == .array) compacted = try ScreenshotCompaction.apply(alloc, msgs_ptr.array.items, self.max_images, self.keep_images);
            }
        }
        if (self.debug_trace and compacted.evicted > 0) std.debug.print(
            "[vision] compacted {d} old screenshots (active: {d}/{d})\n",
            .{ compacted.evicted, compacted.active, self.max_images },
        );
        const effective_body = if (reattach.changed or compacted.evicted > 0)
            try std.json.Stringify.valueAlloc(alloc, root, .{})
        else
            body;
        var built = self.chat_tmpl.render(effective_body, false) catch |err|
            return self.respondError(req, .bad_request, "invalid_prompt", @errorName(err));
        defer built.deinit();

        self.completion_count += 1;
        const now = Io.Clock.real.now(self.io);
        var id_buf: [96]u8 = undefined;
        const reply: api.Completion = .{
            .id = try std.fmt.bufPrint(&id_buf, "chatcmpl-{x}-{x}", .{ @as(u96, @bitCast(now.nanoseconds)), self.completion_count }),
            .created = now.toSeconds(),
        };

        var chat_stream = self.chat_tmpl.createStream(effective_body, reply.id, built.genPrefix()) catch |err|
            return self.respondError(req, .bad_request, "invalid_prompt", @errorName(err));
        defer chat_stream.deinit();

        var sbuf: [8192]u8 = undefined;
        var bw: ?std.http.BodyWriter = null;
        if (options.stream) {
            bw = try req.respondStreaming(&sbuf, .{
                .respond_options = .{
                    .keep_alive = false,
                    .extra_headers = &.{
                        .{ .name = "content-type", .value = "text/event-stream" },
                        .{ .name = "cache-control", .value = "no-cache" },
                        .{ .name = "x-accel-buffering", .value = "no" },
                        .{ .name = "access-control-allow-origin", .value = "*" },
                    },
                },
            });
            const w = &bw.?;
            try completionEvent(w, reply, .{.{ .index = 0, .delta = .{ .role = "assistant" }, .finish_reason = null }}, null, options.include_usage);
        }

        const event_writer = if (bw) |*w| w else null;
        var heartbeat: PrefillHeartbeat = .{ .io = self.io, .disconnected = disconnected };
        if (event_writer) |w| try heartbeat.start(w);
        defer heartbeat.stop();
        var progress: InferenceProgress = .{ .engine = self.engine, .io = self.io, .last = Io.Clock.awake.now(self.io), .disconnected = disconnected };
        try progress.startConsole();
        defer progress.stopConsole();
        var prep = self.prepare(root, &built, &progress, reattach.splices) catch |err| {
            heartbeat.stop();
            if (err == error.ClientDisconnected) return err;
            return self.requestError(req, event_writer, .bad_request, "invalid_prompt", @errorName(err));
        };
        defer prep.deinit(self.alloc);
        const prompt_toks = prep.tokens;
        if (prompt_toks.len >= self.context_length) {
            heartbeat.stop();
            return self.requestError(req, event_writer, .bad_request, "context_length_exceeded", "The prompt leaves no room for completion tokens.");
        }
        const hard_ctx_rem = self.context_length - prompt_toks.len;
        const max_tokens = @min(options.max_tokens, hard_ctx_rem);

        var side_state: eng.Engine.SideRequestState = .{};
        defer side_state.deinit(self.engine);
        const isolated = self.shouldIsolateSideRequest(&prep, max_tokens);
        if (isolated) {
            const rows = prompt_toks.len + max_tokens + eng.MAX_DECODE_M;
            self.engine.saveSideRequestState(rows, &side_state) catch |err| {
                heartbeat.stop();
                return self.inferenceError(req, event_writer, err);
            };
        }
        defer if (isolated) {
            self.engine.restoreSideRequestState(&side_state) catch |err| {
                self.live_valid = false;
                self.cache.invalidate();
                self.snapshots.invalidateAll();
                std.debug.print("[zeink] side request state restore failed: {s}\n", .{@errorName(err)});
            };
        };

        const t_prefill0 = Io.Clock.awake.now(self.io);
        var first_top: eng.Top128Result = .{};
        const prefilled = if (isolated)
            self.prefillSideRequest(&prep, &first_top, progress.callback())
        else
            self.prefillPrompt(&prep, true, &first_top, progress.callback());
        heartbeat.stop();
        progress.writer = event_writer;
        progress.last = Io.Clock.awake.now(self.io);
        const matched = prefilled catch |err| {
            // `prefillPrompt` already invalidated `live_valid` / `cache` if it mutated GPU state.
            // If it aborted before touching GPU state (0-tok probe disconnect), preserve live cache!
            switch (err) {
                error.ClientDisconnected, error.WriteFailed => return err,
                else => {
                    if (!isolated) {
                        self.live_valid = false;
                        self.cache.invalidate();
                    }
                    return self.inferenceError(req, progress.writer, err);
                },
            }
        };
        const prefill_s = secondsSince(self.io, t_prefill0);
        var history = try std.ArrayList(i32).initCapacity(alloc, prompt_toks.len + @min(hard_ctx_rem, max_tokens + 16384));
        history.appendSliceAssumeCapacity(prompt_toks);
        var decode_opts = self.forwardOpts(&prep);
        decode_opts.img_spans = null;
        var seeded = std.Random.DefaultPrng.init(options.seed orelse 0);
        const rng = if (options.seed != null) &seeded else &self.rng;
        var first_sample = true;
        var valid_prefix = true;
        var decode_mutated = false;
        var decode_completed = false;
        var verify_pos: ?usize = null;
        defer if (!isolated and decode_completed and valid_prefix) {
            self.retainPrefix(history.items, verify_pos, if (self.engine.cur_seq_len == prompt_toks.len) first_top else null, prompt_toks.len) catch |err| {
                self.live_valid = false;
                self.cache.invalidate();
                std.debug.print("[zeink] prefix cache unavailable: {s}\n", .{@errorName(err)});
            };
        } else if (!isolated and decode_mutated) {
            // Aborted or errored mid-decode: never leave a half-rewound live state marked valid.
            // Clean pre-decode snapshots remain intact for exact restore on the next turn.
            self.live_valid = false;
            self.cache.invalidate();
        };

        var content_buf = try std.ArrayList(u8).initCapacity(alloc, 4096);
        var content_sent: usize = 0;
        var utf8_pending = try std.ArrayList(u8).initCapacity(alloc, 64);
        var piece = try std.ArrayList(u8).initCapacity(alloc, 64);
        var hit_stop = false;
        if (self.debug_trace) {
            std.debug.print(
                "[trace] req#{d} bytes={d} stream={} tools={} prompt={d} matched={d} max_tok={d} | sampling: T={d:.2} top_p={d:.2} top_k={d} effort={s} penalties(ignored)=freq:{d:.2},pres:{d:.2}\n",
                .{
                    self.completion_count,
                    body.len,
                    options.stream,
                    prep.tools_declared,
                    prompt_toks.len,
                    matched,
                    max_tokens,
                    options.temperature,
                    options.top_p,
                    options.top_k,
                    built.reasoningEffort(),
                    options.frequency_penalty,
                    options.presence_penalty,
                },
            );
        }

        // If a forced tool prefix was prefilled, prime the streaming parser so the
        // initial tool_call header delta is emitted immediately.
        if (built.genPrefix().len > 0) {
            try chat_stream.feed(-1, false, "", false);
            try emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop);
        }

        const Phase = enum { idle, thinking, text, tool };
        var phase: Phase = if (prep.forced_tool != null) .tool else .idle;
        const enter_thinking = [_]i32{self.tokenizer.think_start_id};
        const leave_thinking = [_]i32{
            self.tokenizer.end_message_id,
            self.tokenizer.message_model_id,
            self.tokenizer.content_text_id,
            self.tokenizer.tool_json_id,
            self.tokenizer.tool_text_id,
        };
        var next_tok = spec.SpecEngine.sampleTop128(&first_top, options.temperature, options.top_p, options.top_k, rng);

        var thinking_tokens: usize = 0;
        var text_block_tokens: usize = 0;
        var tool_block_tokens: usize = 0;
        var aborted_tool_loop = false;
        var aborted_text_loop = false;
        var thinking_drafted: u64 = 0;
        var thinking_accepted: u64 = 0;
        self.spec_eng.resetStats();
        const hot_hits_start = self.engine.hot_expert_hits;
        const hot_misses_start = self.engine.hot_expert_misses;
        const t_decode0 = Io.Clock.awake.now(self.io);
        generation: while (gen_count.* < max_tokens) {
            progress.report(gen_count.*, switch (phase) {
                .thinking => .thinking,
                .text, .idle => .answer,
                .tool => .tool,
            });
            try progress.poll();
            var emitted: [eng.MAX_DECODE_M]i32 = undefined;
            const limit = max_tokens - gen_count.*;
            const force_leave_thinking = phase == .thinking and options.thinking_budget != null and
                thinking_tokens >= options.thinking_budget.?;
            const n = if (first_sample) first: {
                first_sample = false;
                emitted[0] = next_tok;
                break :first 1;
            } else if (force_leave_thinking) leave: {
                // The client asked for a hard thinking budget and it is exhausted.  Advance the
                // KV cache by the pending token (limit=1 takes the plain M=1 path), throw the
                // model's sample away, and emit the canonical end-of-thinking tag instead, so
                // thinking can never eat the tokens reserved for the tool call / answer.
                decode_mutated = true;
                valid_prefix = false;
                const pos = history.items.len - 1;
                var step_opts = decode_opts;
                step_opts.in_thinking = true;
                const constraints: spec.SpecEngine.SamplingConstraints = .{ .boundaries = &leave_thinking };
                _ = self.spec_eng.stepSpeculative(next_tok, pos, step_opts, options.temperature, options.top_p, options.top_k, rng, 1, constraints, &emitted) catch |err|
                    return self.inferenceError(req, progress.writer, err);
                emitted[0] = self.tokenizer.end_message_id;
                valid_prefix = true;
                verify_pos = pos;
                break :leave 1;
            } else step: {
                decode_mutated = true;
                valid_prefix = false;
                if (!isolated) {
                    self.live_valid = false;
                    self.cache.invalidate();
                }
                const pos = history.items.len - 1;
                const in_thinking = phase == .thinking;
                var step_opts = decode_opts;
                step_opts.in_thinking = in_thinking;
                const constraints: spec.SpecEngine.SamplingConstraints = .{
                    .boundaries = if (in_thinking) &leave_thinking else &enter_thinking,
                };
                const drafted_before = self.spec_eng.total_drafted;
                const accepted_before = self.spec_eng.total_accepted;
                const count = self.spec_eng.stepSpeculative(next_tok, pos, step_opts, options.temperature, options.top_p, options.top_k, rng, limit, constraints, &emitted) catch |err|
                    return self.inferenceError(req, progress.writer, err);
                if (in_thinking) {
                    thinking_drafted += self.spec_eng.total_drafted - drafted_before;
                    thinking_accepted += self.spec_eng.total_accepted - accepted_before;
                }
                valid_prefix = true;
                verify_pos = pos;
                break :step count;
            };

            for (emitted[0..n]) |tid| {
                gen_count.* += 1;
                if (self.tokenizer.isStopToken(tid) and tid != self.tokenizer.end_message_id) {
                    hit_stop = true;
                    break :generation;
                }
                history.appendAssumeCapacity(tid);
                next_tok = tid;

                const is_special = self.tokenizer.isSpecialToken(tid);
                if (is_special) {
                    if (utf8_pending.items.len > 0) {
                        const flushed = try validUtf8(alloc, utf8_pending.items);
                        utf8_pending.clearRetainingCapacity();
                        try chat_stream.feed(-1, false, flushed, false);
                        try emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop);
                        if (hit_stop) break :generation;
                    }
                    const tag = self.tokenizer.tokens[@intCast(tid)];
                    try chat_stream.feed(tid, true, tag, false);
                    try emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop);
                    if (hit_stop) break :generation;

                    if (tid == self.tokenizer.think_start_id) {
                        phase = .thinking;
                    } else if (tid == self.tokenizer.content_text_id) {
                        phase = .text;
                        text_block_tokens = 0;
                    } else if (tid == self.tokenizer.tool_json_id or tid == self.tokenizer.tool_text_id) {
                        phase = .tool;
                        tool_block_tokens = 0;
                    } else if (tid == self.tokenizer.end_message_id) {
                        if (chat_stream.finalToolCount() > 0 and (!options.parallel_tools or prep.forced_tool != null)) {
                            break :generation;
                        }
                        phase = .idle;
                    }
                    continue;
                }

                piece.clearRetainingCapacity();
                try self.tokenizer.decodeToken(alloc, tid, &piece);
                try utf8_pending.appendSlice(alloc, piece.items);
                const valid_end = completeUtf8Prefix(utf8_pending.items);
                if (valid_end > 0) {
                    try chat_stream.feed(tid, false, utf8_pending.items[0..valid_end], false);
                    const rem = utf8_pending.items.len - valid_end;
                    if (rem > 0) {
                        std.mem.copyForwards(u8, utf8_pending.items[0..rem], utf8_pending.items[valid_end..]);
                    }
                    utf8_pending.shrinkRetainingCapacity(rem);
                    try emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop);
                    if (hit_stop) break :generation;
                }

                switch (phase) {
                    .thinking => thinking_tokens += 1,
                    .text, .idle => {
                        text_block_tokens += 1;
                        if (hasRepetitionLoop(history.items, text_block_tokens, false)) {
                            aborted_text_loop = true;
                            std.debug.print("\n[zeink] caught repetitive text loop at {d} tok — stopping cleanly!\n", .{gen_count.*});
                            break :generation;
                        }
                    },
                    .tool => {
                        tool_block_tokens += 1;
                        if (hasRepetitionLoop(history.items, tool_block_tokens, true)) {
                            aborted_tool_loop = true;
                            std.debug.print("\n[zeink] caught repetitive tool-JSON loop at {d} tok — stopping cleanly!\n", .{gen_count.*});
                            break :generation;
                        }
                    },
                }
            }
        }
        decode_completed = true;

        if (utf8_pending.items.len > 0 and !hit_stop and !aborted_tool_loop) {
            const flushed = try validUtf8(alloc, utf8_pending.items);
            utf8_pending.clearRetainingCapacity();
            chat_stream.feed(-1, false, flushed, false) catch {};
            emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop) catch {};
        }
        chat_stream.feed(-1, false, "", true) catch {};
        if (!hit_stop and !aborted_tool_loop) {
            emitStreamDiffs(alloc, &chat_stream, event_writer, reply, options, reasoning_field, &content_buf, &content_sent, &hit_stop) catch {};
        }

        const n_tools = chat_stream.finalToolCount();
        var valid_tool_count: usize = 0;
        var invalid_tool_call = false;
        for (0..n_tools) |ti| {
            const tv = chat_stream.finalToolGet(ti);
            const args_ok = isValidJsonObject(alloc, tv.arguments);
            if (args_ok) {
                valid_tool_count += 1;
                std.debug.print("[zeink] tool_call[{d}]: {s}({s})\n", .{ ti, tv.name, tv.arguments });
            } else {
                invalid_tool_call = true;
                std.debug.print("[zeink] dropped incomplete/invalid tool_call[{d}]: {s} ({d} B truncated JSON)\n", .{ ti, tv.name, tv.arguments.len });
            }
        }
        // A loop-guard stop only means "truncated" if it actually cut a tool call: a repeated
        // but complete JSON tool call must still be returned as tool_calls, not as length.
        const has_incomplete_tool = invalid_tool_call or (aborted_tool_loop and n_tools == 0);

        // Remember this step's reasoning so the next request can restore it even if
        // the client strips reasoning_content from the replayed assistant message.
        // Isolated requests restore the main sequence on return. Their assistant
        // segments are independent of the main prompt's reusable token prefix.
        if (n_tools > 0 and !isolated) {
            const step_reasoning = chat_stream.finalReasoning();
            if (step_reasoning.len > 0) {
                var ids_buf: [8][]const u8 = undefined;
                var n_ids: usize = 0;
                var fp = std.hash.Wyhash.init(0);
                for (0..n_tools) |ti| {
                    const tv = chat_stream.finalToolGet(ti);
                    if (n_ids < ids_buf.len) {
                        ids_buf[n_ids] = tv.id;
                        n_ids += 1;
                    }
                    fp.update(tv.id);
                    fp.update(tv.name);
                    fp.update(tv.arguments);
                }
                // The whole generated assistant segment: the template may append a
                // sampling-end tag the model did not emit, and exact KV continuity
                // matters more than canonical re-rendering here.
                const seg_tokens: []const i32 = history.items[prompt_toks.len..];
                if (self.debug_trace) std.debug.print("[trace] reasoning segment: prompt={d} history={d} tokens={d}\n", .{ prompt_toks.len, history.items.len, seg_tokens.len });
                self.reasoning_cache.put(step_reasoning, ids_buf[0..n_ids], fp.final(), seg_tokens) catch {};
            }
        }

        progress.stopConsole();
        {
            const dt = secondsSince(self.io, t_decode0);
            const drafted = self.spec_eng.total_drafted;
            const accepted = self.spec_eng.total_accepted;
            const acc_pct = if (drafted > 0) 100.0 * @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted)) else 0.0;
            const delta_toks = prompt_toks.len - matched;
            const delta_tps = if (delta_toks > 0) @as(f64, @floatFromInt(delta_toks)) / prefill_s else 0.0;
            const vc = self.spec_eng.verify_width_counts;
            std.debug.print("[zeink] prompt={d} delta={d} cached={d} in {d:.2}s ({d:.1} tok/s) | decode={d} tok in {d:.2}s ({d:.1} tok/s) | spec={d}/{d} ({d:.1}%) M1/4/6/8={d}/{d}/{d}/{d} | thinking={d} ({d}/{d}) | ONCE={d}/12\n", .{
                prompt_toks.len, delta_toks,        matched,                                   prefill_s,                             delta_tps,
                gen_count.*,     dt,                @as(f64, @floatFromInt(gen_count.*)) / dt, accepted,                              drafted,
                acc_pct,         vc[1],             vc[4],                                     vc[6],                                 vc[8],
                thinking_tokens, thinking_accepted, thinking_drafted,                          self.engine.model.once_resident_count,
            });
            if (self.debug_trace) {
                std.debug.print("[trace] req#{d} DFlash2={d} ema_acc={d:.2} hot={d}/{d} host_kv_pages={d} snap_max={d} vram={d:.1} MiB\n", .{
                    self.completion_count,                        self.spec_eng.dflash_calls,                       self.spec_eng.ema_accepted,
                    self.engine.hot_expert_hits - hot_hits_start, self.engine.hot_expert_misses - hot_misses_start, self.engine.kv_tail_pages_used,
                    self.snapshots.maxSnapshotTokens(),           self.pool.vramAllocatedMiB(),
                });
            }
        }

        // Exact stop reason (also logged): eos | tool_calls | max_tokens(req=X) | ctx_limit | loop_guard.
        const truncated_by_limit = !hit_stop and !aborted_tool_loop and !aborted_text_loop and gen_count.* >= max_tokens;
        const ctx_capped = options.max_tokens > hard_ctx_rem;
        const stop_kind: []const u8 = if (valid_tool_count > 0 and !has_incomplete_tool)
            "tool_calls"
        else if (aborted_tool_loop or aborted_text_loop)
            "loop_guard"
        else if (truncated_by_limit)
            (if (ctx_capped) "ctx_limit" else "max_tokens")
        else if (hit_stop)
            "eos"
        else
            "stop";
        var stop_buf: [64]u8 = undefined;
        const stop_desc = if (std.mem.eql(u8, stop_kind, "max_tokens"))
            try std.fmt.bufPrint(&stop_buf, "max_tokens(req={d})", .{options.max_tokens})
        else
            stop_kind;
        std.debug.print("[zeink] stop={s} gen={d}/{d} ctx_rem={d} text_loop={} tool_loop={}\n", .{
            stop_desc, gen_count.*, max_tokens, hard_ctx_rem, aborted_text_loop, aborted_tool_loop,
        });
        const finish: []const u8 = if (std.mem.eql(u8, stop_kind, "tool_calls"))
            "tool_calls"
        else if (has_incomplete_tool or std.mem.eql(u8, stop_kind, "max_tokens") or std.mem.eql(u8, stop_kind, "ctx_limit"))
            "length"
        else
            "stop";
        const usage = api.Usage.init(prompt_toks.len, gen_count.*, matched);
        if (bw) |*w| {
            try streamText(w, reply, content_buf.items, &content_sent, false, true, reasoning_field, options.include_usage);
            try completionEvent(w, reply, .{.{ .index = 0, .delta = std.json.Value{ .object = .empty }, .finish_reason = finish }}, null, options.include_usage);
            if (options.include_usage) try completionEvent(w, reply, [0]std.json.Value{}, usage, true);
            try endEventStream(w);
        } else {
            var tool_calls_list = try std.ArrayList(api.ToolCall).initCapacity(alloc, valid_tool_count);
            for (0..n_tools) |ti| {
                const tv = chat_stream.finalToolGet(ti);
                if (!isValidJsonObject(alloc, tv.arguments)) continue;
                tool_calls_list.appendAssumeCapacity(.{
                    .id = tv.id,
                    .function = .{
                        .name = tv.name,
                        .arguments = tv.arguments,
                    },
                });
            }
            const tool_calls = tool_calls_list.items;
            const final_content = if (options.stops.items.len > 0) content_buf.items else chat_stream.finalContent();
            const final_reasoning = chat_stream.finalReasoning();
            var out: Io.Writer.Allocating = .init(alloc);
            try reply.write(&out.writer, .{.{ .index = 0, .message = api.AssistantMessage{
                .content = if (final_content.len == 0 and tool_calls.len > 0) null else try validUtf8(alloc, final_content),
                .reasoning_content = if (final_reasoning.len == 0) null else try validUtf8(alloc, final_reasoning),
                .reasoning_field = reasoning_field,
                .tool_calls = tool_calls,
            }, .finish_reason = finish }}, usage);
            try self.respondJson(req, out.written());
        }
    }

    pub fn prefillTokensForTest(self: *HttpServer, tokens: []const i32, save_snapshot: bool, loopcd: bool, top: *eng.Top128Result) !usize {
        const prep: Prepared = .{
            .tokens = @constCast(tokens),
            .spans = &.{},
            .embeds = &.{},
            .embed_owned = &.{},
            .forced_tool = null,
            .tools_declared = false,
            .loopcd = loopcd,
        };
        return self.prefillPrompt(&prep, save_snapshot, top, null);
    }

    pub fn prefillAbortedProbeForTest(self: *HttpServer, tokens: []const i32, loopcd: bool) !void {
        const AbortCtx = struct {
            fn notify(_: *anyopaque) anyerror!void {
                return error.ClientDisconnected;
            }
        };
        var dummy: u8 = 0;
        var top: eng.Top128Result = .{};
        const prep: Prepared = .{
            .tokens = @constCast(tokens),
            .spans = &.{},
            .embeds = &.{},
            .embed_owned = &.{},
            .forced_tool = null,
            .tools_declared = false,
            .loopcd = loopcd,
        };
        const res = self.prefillPrompt(&prep, true, &top, .{ .context = &dummy, .notify = AbortCtx.notify });
        if (res) |_| return error.ExpectedClientDisconnected else |err| {
            if (err != error.ClientDisconnected) return err;
        }
    }

    pub fn retainPrefixForTest(self: *HttpServer, history: []const i32, prompt_len: usize) !void {
        try self.retainPrefix(history, null, null, prompt_len);
    }

    pub fn runSideRequestForTest(self: *HttpServer, tokens: []const i32) !void {
        const prep: Prepared = .{
            .tokens = @constCast(tokens),
            .spans = &.{},
            .embeds = &.{},
            .embed_owned = &.{},
            .forced_tool = null,
        };
        const budget = 1;
        if (!self.shouldIsolateSideRequest(&prep, budget)) return error.SideRequestNotIsolated;
        var state: eng.Engine.SideRequestState = .{};
        defer state.deinit(self.engine);
        try self.engine.saveSideRequestState(tokens.len + budget + eng.MAX_DECODE_M, &state);
        errdefer self.engine.restoreSideRequestState(&state) catch {};
        var top: eng.Top128Result = .{};
        _ = try self.prefillSideRequest(&prep, &top, null);
        const opts = self.forwardOpts(&prep);
        try self.engine.forward(&.{top.idx[0]}, &.{@intCast(tokens.len)}, opts, null);
        try self.engine.restoreSideRequestState(&state);
    }

    pub fn invalidateLiveForTest(self: *HttpServer) void {
        self.live_valid = false;
        self.cache.invalidate();
    }

    fn retainPrefix(self: *HttpServer, history: []const i32, verify_pos: ?usize, top: ?eng.Top128Result, prompt_len: usize) !void {
        try self.trimVerifiedPrefix(history.len, verify_pos);
        if (self.engine.cur_seq_len > history.len) return error.InvalidPrefixState;
        const committed = history[0..self.engine.cur_seq_len];
        try self.cache.recordTokens(committed, top);
        self.live_valid = true;
        // Also snapshot the post-decode boundary when we generated tokens so a
        // subsequent 0-tok probe disconnect never forces Turn 2 to rewind all
        // the way back to the pre-decode snapshot and re-prefill the assistant turn!
        if (committed.len > prompt_len) {
            self.savePromptSnapshotSlot(committed, top orelse .{}, self.cache_loopcd);
        }
    }

    fn trimVerifiedPrefix(self: *HttpServer, len: usize, verify_pos: ?usize) !void {
        if (len < self.engine.cur_seq_len) {
            const pos = verify_pos orelse return error.InvalidPrefixState;
            if (len <= pos) return error.InvalidPrefixState;
            try self.engine.rollbackShortConv(len - pos - 1);
            try self.engine.rewind(len);
            self.snapshots.invalidateAfter(len);
        }
    }
};

const ApiError = struct { @"error": struct { message: []const u8, type: []const u8, param: ?[]const u8 = null, code: []const u8 } };

fn apiError(status: std.http.Status, code: []const u8, message: []const u8) ApiError {
    return .{ .@"error" = .{
        .message = message,
        .type = if (status == .internal_server_error) "server_error" else "invalid_request_error",
        .code = code,
    } };
}

fn isValidJsonObject(alloc: std.mem.Allocator, raw: []const u8) bool {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '{' or trimmed[trimmed.len - 1] != '}') return false;
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, trimmed, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

// Strict verbatim periodic repetition breaker for text and tool JSON.
// Structured code / HTML / CSS / JS lookup tables naturally share long boilerplates
// with varying indices/colors/seeds (e.g. `makeTexture(1..11, ...)`). Therefore we
// NEVER fire on near-similar patterns or 2x repeats — ONLY on exact verbatim
// consecutive periodic cycles covering a large minimum token span:
//   - Short periods (P = 2..63):  >= 4x exact verbatim repeats AND P * K >= min_span (256 text, 320 tool)
//   - Long periods  (P = 64..384): >= 3x exact verbatim repeats AND P * K >= min_span (256 text, 320 tool)
pub fn hasRepetitionLoop(hist: []const i32, block_toks: usize, is_tool: bool) bool {
    const min_span: usize = if (is_tool) 320 else 256;
    const n = @min(hist.len, block_toks);
    if (n < min_span) return false;
    const tail = hist[hist.len - n ..];
    const max_p = @min(@as(usize, 384), n / 3);
    const last0 = tail[n - 1];
    const last1 = tail[n - 2];

    var p: usize = 2;
    while (p <= max_p) : (p += 1) {
        // Fast O(1) rejection before touching slices.
        if (tail[n - 1 - p] != last0 or tail[n - 2 - p] != last1) continue;
        const min_k: usize = if (p < 64) 4 else 3;
        const k: usize = @max(min_k, (min_span + p - 1) / p);
        if (p * k > n) continue;
        const base = tail[n - p .. n];
        var matched = true;
        var rep: usize = 1;
        while (rep < k) : (rep += 1) {
            const start = n - (rep + 1) * p;
            if (!std.mem.eql(i32, tail[start .. start + p], base)) {
                matched = false;
                break;
            }
        }
        if (matched) return true;
    }
    return false;
}

test "repetition breaker: zero false positives on JS makeTexture(1..11) table; catches strict verbatim loops" {
    const alloc = std.testing.allocator;
    // 1. Realistic Three.js texture lookup table (1..11) encoded byte-by-byte as token IDs.
    //    Shares long `makeTexture(..., 'top', '#...')` boilerplates with varying block IDs & hex colors.
    const js_table =
        \\const BLOCK_TEXTURES = {
        \\  1: { top: makeTexture(1, 'top', '#5ba33b'), side: makeTexture(1, 'side', '#7c5c3b'), bottom: makeTexture(1, 'bottom', '#6b4c2b') },
        \\  2: { top: makeTexture(2, 'top', '#8a8a8a'), side: makeTexture(2, 'side', '#7a7a7a'), bottom: makeTexture(2, 'bottom', '#6a6a6a') },
        \\  3: { top: makeTexture(3, 'top', '#7c5c3b'), side: makeTexture(3, 'side', '#6b4c2b'), bottom: makeTexture(3, 'bottom', '#5a3d1f') },
        \\  4: { top: makeTexture(4, 'top', '#d9c68a'), side: makeTexture(4, 'side', '#cfc080'), bottom: makeTexture(4, 'bottom', '#c4b472') },
        \\  5: { top: makeTexture(5, 'top', '#6e4f2e'), side: makeTexture(5, 'side', '#5f4225'), bottom: makeTexture(5, 'bottom', '#50361d') },
        \\  6: { top: makeTexture(6, 'top', '#2f7a2c'), side: makeTexture(6, 'side', '#286c25'), bottom: makeTexture(6, 'bottom', '#215c1f') },
        \\  7: { top: makeTexture(7, 'top', '#3876c4'), side: makeTexture(7, 'side', '#326bb4'), bottom: makeTexture(7, 'bottom', '#2b5ea0') },
        \\  8: { top: makeTexture(8, 'top', '#b59461'), side: makeTexture(8, 'side', '#a68553'), bottom: makeTexture(8, 'bottom', '#967647') },
        \\  9: { top: makeTexture(9, 'top', '#bfe3f2'), side: makeTexture(9, 'side', '#b0d8ea'), bottom: makeTexture(9, 'bottom', '#a1cde0') },
        \\  10: { top: makeTexture(10, 'top', '#8c3b2b'), side: makeTexture(10, 'side', '#7d3224'), bottom: makeTexture(10, 'bottom', '#6e2a1e') },
        \\  11: { top: makeTexture(11, 'top', '#f2f5f7'), side: makeTexture(11, 'side', '#e3e8ec'), bottom: makeTexture(11, 'bottom', '#d5dce2') },
        \\};
    ;
    var table_toks = try alloc.alloc(i32, js_table.len);
    defer alloc.free(table_toks);
    for (js_table, 0..) |ch, i| {
        table_toks[i] = ch;
        try std.testing.expect(!hasRepetitionLoop(table_toks[0 .. i + 1], i + 1, true));
        try std.testing.expect(!hasRepetitionLoop(table_toks[0 .. i + 1], i + 1, false));
    }

    // 2. Two verbatim copies of a 40-token helper MUST NOT trigger (previously killed at 2x 28!).
    var two_x: [80]i32 = undefined;
    for (0..80) |i| two_x[i] = @intCast(100 + (i % 40));
    try std.testing.expect(!hasRepetitionLoop(&two_x, two_x.len, true));
    try std.testing.expect(!hasRepetitionLoop(&two_x, two_x.len, false));

    // 3. Genuine short-period JSON spam `"a":1,` repeated until >= 320 tokens MUST trigger.
    const json_spam = "\"a\":1,";
    var spam_toks = try alloc.alloc(i32, 360);
    defer alloc.free(spam_toks);
    for (0..360) |i| spam_toks[i] = json_spam[i % json_spam.len];
    try std.testing.expect(hasRepetitionLoop(spam_toks, 360, true));

    // 4. Genuine `working_directory({})` tool-call spam repeated until >= 320 tokens MUST trigger.
    const wd_spam = "working_directory({})\n";
    var wd_toks = try alloc.alloc(i32, 360);
    defer alloc.free(wd_toks);
    for (0..360) |i| wd_toks[i] = wd_spam[i % wd_spam.len];
    try std.testing.expect(hasRepetitionLoop(wd_toks, 360, true));

    // 5. Long period P=120 repeated 3x verbatim (360 tokens) MUST trigger.
    var long_3x: [360]i32 = undefined;
    for (0..360) |i| long_3x[i] = @intCast(500 + (i % 120));
    try std.testing.expect(hasRepetitionLoop(&long_3x, 360, true));
    try std.testing.expect(hasRepetitionLoop(&long_3x, 360, false));

    // 6. Truncated tool JSON validator rejects incomplete JSON and accepts complete JSON.
    try std.testing.expect(isValidJsonObject(alloc, "{\"path\":\"index.html\",\"content\":\"ok\"}"));
    try std.testing.expect(!isValidJsonObject(alloc, "{\"path\":\"index.html\",\"content\":\"9: { top: makeTexture(9, 'top', '#bfe3f2"));
    try std.testing.expect(!isValidJsonObject(alloc, ""));
}

fn secondsSince(io: Io, start: Io.Timestamp) f64 {
    return @max(@as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9, 1e-6);
}

fn watchDisconnect(io: Io, stream: Io.net.Stream, disconnected: *std.atomic.Value(bool)) void {
    var buf: [1024]u8 = undefined;
    while (true) {
        var slices = [_][]u8{&buf};
        const n = stream.read(io, &slices) catch |err| switch (err) {
            error.Canceled => return,
            else => 0,
        };
        if (n == 0) break;
    }
    disconnected.store(true, .release);
}

const InferenceProgress = struct {
    const Phase = enum(u16) { prefill, thinking, answer, tool };
    const console_padding: [128]u8 = @splat(' ');
    const Snapshot = packed struct(u64) {
        pos: u24 = 0,
        decoded: u24 = 0,
        phase: Phase = .prefill,
    };

    engine: *const eng.Engine,
    writer: ?*std.http.BodyWriter = null,
    io: Io,
    last: Io.Timestamp,
    disconnected: *const std.atomic.Value(bool),
    snapshot: std.atomic.Value(u64) = .init(@bitCast(Snapshot{})),
    console_task: ?Io.Future(void) = null,
    console_width: usize = 0,

    fn callback(self: *InferenceProgress) eng.PrefillProgress {
        return .{ .context = self, .notify = notify };
    }

    fn notify(context: *anyopaque) !void {
        const self: *InferenceProgress = @ptrCast(@alignCast(context));
        self.report(0, .prefill);
        try self.poll();
    }

    fn poll(self: *InferenceProgress) !void {
        if (self.disconnected.load(.acquire)) return error.ClientDisconnected;
        const w = self.writer orelse return;
        const now = Io.Clock.awake.now(self.io);
        if (self.last.durationTo(now).nanoseconds < 2 * std.time.ns_per_s) return;
        self.last = now;
        try pingEventStream(w);
    }

    fn report(self: *InferenceProgress, decoded: usize, phase: Phase) void {
        self.snapshot.store(@bitCast(Snapshot{
            .pos = @intCast(self.engine.cur_seq_len),
            .decoded = @intCast(decoded),
            .phase = phase,
        }), .monotonic);
    }

    fn startConsole(self: *InferenceProgress) !void {
        self.console_task = try self.io.concurrent(runConsole, .{self});
    }

    fn runConsole(self: *InferenceProgress) void {
        var previous: Snapshot = .{};
        var last = Io.Clock.awake.now(self.io);
        while (true) {
            self.io.sleep(.fromSeconds(5), .awake) catch return;
            if (self.disconnected.load(.acquire)) return;
            const current: Snapshot = @bitCast(self.snapshot.load(.monotonic));
            const tokens = if (current.phase == .prefill) current.pos -| previous.pos else current.decoded -| previous.decoded;
            const rate = @as(f64, @floatFromInt(tokens)) / secondsSince(self.io, last);
            var buf: [128]u8 = undefined;
            const line = std.fmt.bufPrint(&buf, "[zeink] active: pos={d} decoded={d} tok ({d:.1} tok/s) phase={s}", .{
                current.pos, current.decoded, rate, @tagName(current.phase),
            }) catch return;
            std.debug.print("\r{s}{s}", .{ line, console_padding[0..self.console_width -| line.len] });
            self.console_width = line.len;
            previous = current;
            last = Io.Clock.awake.now(self.io);
        }
    }

    fn stopConsole(self: *InferenceProgress) void {
        if (self.console_task) |*task| {
            task.cancel(self.io);
            self.console_task = null;
            if (self.console_width > 0) std.debug.print("\r{s}\r", .{console_padding[0..self.console_width]});
        }
    }
};

const PrefillHeartbeat = struct {
    io: Io,
    disconnected: *std.atomic.Value(bool),
    mutex: Io.Mutex = .init,
    stopped: bool = false,
    task: ?Io.Future(void) = null,

    fn start(self: *PrefillHeartbeat, writer: *std.http.BodyWriter) !void {
        self.task = try self.io.concurrent(run, .{ self, writer });
    }

    fn run(self: *PrefillHeartbeat, writer: *std.http.BodyWriter) void {
        while (true) {
            self.io.sleep(.fromSeconds(2), .awake) catch return;
            self.mutex.lock(self.io) catch return;
            defer self.mutex.unlock(self.io);
            if (self.stopped or self.disconnected.load(.acquire)) return;
            pingEventStream(writer) catch {
                self.disconnected.store(true, .release);
                return;
            };
        }
    }

    fn stop(self: *PrefillHeartbeat) void {
        if (self.task) |*task| {
            // Join between writes so cancellation cannot leave a half-written
            // HTTP chunk in the stream that decode is about to take over.
            self.mutex.lockUncancelable(self.io);
            self.stopped = true;
            self.mutex.unlock(self.io);
            task.cancel(self.io);
            self.task = null;
        }
    }
};

fn pingEventStream(w: *std.http.BodyWriter) !void {
    try w.writer.writeAll(": ping\n\n");
    try flushEventStream(w);
}

fn emitStreamDiffs(
    alloc: std.mem.Allocator,
    chat_stream: *const chat.ChatStream,
    event_writer: ?*std.http.BodyWriter,
    reply: api.Completion,
    options: api.ChatOptions,
    reasoning_field: []const u8,
    content_buf: *std.ArrayList(u8),
    content_sent: *usize,
    hit_stop: *bool,
) !void {
    for (0..chat_stream.diffCount()) |i| {
        const d = chat_stream.diffGet(i);
        if (d.reasoning_delta.len > 0) {
            if (event_writer) |w| {
                try textEvent(w, reply, try validUtf8(alloc, d.reasoning_delta), true, reasoning_field, options.include_usage);
            }
        }
        if (d.content_delta.len > 0) {
            const previous = content_buf.items.len;
            try content_buf.appendSlice(alloc, d.content_delta);
            const stop = api.scanStops(content_buf.items, previous, options.stops.items);
            if (stop.stopped) {
                content_buf.shrinkRetainingCapacity(stop.end);
                hit_stop.* = true;
            }
            if (event_writer) |w| {
                try streamText(w, reply, content_buf.items[0..stop.end], content_sent, false, stop.stopped, reasoning_field, options.include_usage);
            }
            if (hit_stop.*) return;
        }
        if (d.tool_call_index) |idx| {
            if (event_writer) |w| {
                const args = try validUtf8(alloc, d.tool_call_args);
                if (d.tool_call_id.len > 0 or d.tool_call_name.len > 0) {
                    try toolEvent(w, reply, idx, d.tool_call_id, d.tool_call_name, args, options.include_usage);
                } else if (args.len > 0) {
                    try toolEvent(w, reply, idx, null, null, args, options.include_usage);
                }
            }
        }
    }
}

/// Return the longest prefix of `bytes` consisting of complete UTF-8 codepoints.
/// Invalid bytes are included (so `validUtf8` can replace them), while a valid
/// truncated multi-byte lead sequence at the tail is held back for the next token.
fn completeUtf8Prefix(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const width = std.unicode.utf8ByteSequenceLength(bytes[i]) catch {
            i += 1;
            continue;
        };
        if (width > bytes.len - i) break;
        i += width;
    }
    return i;
}

fn toolEvent(w: *std.http.BodyWriter, reply: api.Completion, index: usize, id: ?[]const u8, name: ?[]const u8, arguments: []const u8, usage: bool) !void {
    if (id) |call_id| {
        try completionEvent(w, reply, .{.{
            .index = 0,
            .delta = .{ .tool_calls = .{.{ .index = index, .id = call_id, .type = "function", .function = .{ .name = name.?, .arguments = arguments } }} },
            .finish_reason = null,
        }}, null, usage);
    } else {
        try completionEvent(w, reply, .{.{
            .index = 0,
            .delta = .{ .tool_calls = .{.{ .index = index, .function = .{ .arguments = arguments } }} },
            .finish_reason = null,
        }}, null, usage);
    }
}

fn validUtf8(alloc: std.mem.Allocator, text: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(text)) return text;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const width = std.unicode.utf8ByteSequenceLength(text[i]) catch 0;
        if (width == 0 or width > text.len - i or !std.unicode.utf8ValidateSlice(text[i..][0..width])) {
            try out.appendSlice(alloc, "\u{FFFD}");
            i += 1;
        } else {
            try out.appendSlice(alloc, text[i..][0..width]);
            i += width;
        }
    }
    return out.items;
}

fn streamText(w: *std.http.BodyWriter, reply: api.Completion, text: []const u8, sent: *usize, reasoning: bool, finished: bool, reasoning_field: []const u8, include_usage: bool) !void {
    var end = sent.*;
    while (end < text.len) {
        const width = std.unicode.utf8ByteSequenceLength(text[end]) catch 0;
        if (width != 0 and width > text.len - end and !finished) break;
        if (width == 0 or width > text.len - end or !std.unicode.utf8ValidateSlice(text[end..][0..width])) {
            if (end > sent.*) try textEvent(w, reply, text[sent.*..end], reasoning, reasoning_field, include_usage);
            try textEvent(w, reply, "\u{FFFD}", reasoning, reasoning_field, include_usage);
            end += 1;
            sent.* = end;
        } else {
            end += width;
        }
    }
    if (end > sent.*) {
        try textEvent(w, reply, text[sent.*..end], reasoning, reasoning_field, include_usage);
        sent.* = end;
    }
}

fn flushEventStream(w: *std.http.BodyWriter) !void {
    try w.writer.flush();
    try w.flush();
}

fn endEventStream(w: *std.http.BodyWriter) !void {
    try w.writer.writeAll("data: [DONE]\n\n");
    try flushEventStream(w);
    try w.end();
}

fn completionEvent(w: *std.http.BodyWriter, reply: api.Completion, choices: anytype, usage: ?api.Usage, include_usage: bool) !void {
    try reply.event(&w.writer, choices, usage, include_usage);
    try flushEventStream(w);
}

fn textEvent(w: *std.http.BodyWriter, reply: api.Completion, text: []const u8, reasoning: bool, reasoning_field: []const u8, include_usage: bool) !void {
    if (reasoning) {
        if (std.mem.eql(u8, reasoning_field, "reasoning")) {
            try completionEvent(w, reply, .{.{ .index = 0, .delta = .{ .reasoning = text }, .finish_reason = null }}, null, include_usage);
        } else {
            try completionEvent(w, reply, .{.{ .index = 0, .delta = .{ .reasoning_content = text }, .finish_reason = null }}, null, include_usage);
        }
    } else {
        try completionEvent(w, reply, .{.{ .index = 0, .delta = .{ .content = text }, .finish_reason = null }}, null, include_usage);
    }
}

test "image embeddings are cached by BLAKE3 and produce stable prefix IDs" {
    const alloc = std.testing.allocator;
    var cache = ImageEmbeddingCache.init(alloc);
    defer cache.deinit();

    const image = "fake encoded image bytes";
    const hash = ImageEmbeddingCache.hashBytes(image);
    const other = ImageEmbeddingCache.hashBytes("a different image");
    try std.testing.expect(!std.mem.eql(u8, &hash, &other));

    // Different bitmaps -> different, collision-resistant prefix token IDs.
    const id = ImageEmbeddingCache.pseudoTokenId(hash);
    try std.testing.expect(id < 0);
    try std.testing.expectEqual(id, ImageEmbeddingCache.pseudoTokenId(hash));
    try std.testing.expect(id != ImageEmbeddingCache.pseudoTokenId(other));

    const embeds = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try std.testing.expect(cache.get(hash) == null);
    try cache.put(hash, &embeds, 2);

    const got = cache.get(hash).?;
    try std.testing.expectEqual(@as(usize, 2), got.n_tokens);
    try std.testing.expectEqualSlices(f32, &embeds, got.embeds);
    try std.testing.expectEqual(@as(u64, 1), cache.hits);
    try std.testing.expectEqual(@as(u64, 1), cache.misses);

    // Prefix cache now matches image-bearing turns because the token key
    // contains those stable pseudo IDs.
    var warm = WarmStartCache.init(alloc, std.testing.io);
    defer warm.deinit();
    const turn1 = [_]i32{ 10, 20, id, id, 30 };
    var turn2 = [_]i32{ 10, 20, id, id, 30, 40, 50 };
    try warm.recordTokens(&turn1, .{});
    try std.testing.expectEqual(@as(usize, 5), warm.matchPrefix(&turn2));
    turn2[2] = ImageEmbeddingCache.pseudoTokenId(other);
    try std.testing.expectEqual(@as(usize, 0), warm.matchPrefix(&turn2));
}

test "4-slot prompt snapshot ring enforces exact match, invalidation, and ring eviction" {
    const alloc = std.testing.allocator;
    var ring: PromptSnapshotRing = .{};
    defer ring.deinit(alloc);

    // Populate 4 turns with strictly increasing exact prompt prefixes.
    const t1 = [_]i32{ 1, 2, 3, 4 };
    const t2 = [_]i32{ 1, 2, 3, 4, 10, 11 };
    const t3 = [_]i32{ 1, 2, 3, 4, 10, 11, 20, 21 };
    const t4 = [_]i32{ 1, 2, 3, 4, 10, 11, 20, 21, 30, 31 };

    const turns = [_][]const i32{ &t1, &t2, &t3, &t4 };
    for (turns) |toks| {
        const idx = ring.pickSaveSlot(toks.len);
        ring.slots[idx].invalidate();
        try ring.slots[idx].tokens.appendSlice(alloc, toks);
        ring.slots[idx].loopcd = true;
        ring.slots[idx].valid = true;
    }

    // Stripped <think> after Turn 4: matches t4 prefix + new tool result, picks largest exact snapshot (t4, len 10).
    const t5 = [_]i32{ 1, 2, 3, 4, 10, 11, 20, 21, 30, 31, 40, 41 };
    const m5 = ring.findBestMatch(&t5, true).?;
    try std.testing.expectEqual(@as(usize, 10), ring.slots[m5].tokens.items.len);

    // LoopCD mismatch never restores a snapshot captured with different loopcd mode.
    try std.testing.expect(ring.findBestMatch(&t5, false) == null);

    // Rewind to t2 prefix + diverged continuation: MUST pick exact t2 (len 6), NEVER t3/t4!
    const rewound = [_]i32{ 1, 2, 3, 4, 10, 11, 99, 98, 97 };
    const mr = ring.findBestMatch(&rewound, true).?;
    try std.testing.expectEqual(@as(usize, 6), ring.slots[mr].tokens.items.len);

    // Before writing new tokens at pos >= 6, invalidateAfter(6) invalidates t3 (len 8) & t4 (len 10)
    // while keeping t1 (len 4) and t2 (len 6) intact!
    ring.invalidateAfter(6);
    try std.testing.expectEqual(@as(usize, 6), ring.maxSnapshotTokens());
    try std.testing.expect(ring.findBestMatch(&t4, true) != null);
    try std.testing.expectEqual(@as(usize, 6), ring.slots[ring.findBestMatch(&t4, true).?].tokens.items.len);

    // Saving a 5th turn reuses an invalidated slot cleanly; saving a 6th/7th wraps the 4-slot ring.
    const s_reuse = ring.pickSaveSlot(rewound.len);
    try std.testing.expect(!ring.slots[s_reuse].valid);
    try ring.slots[s_reuse].tokens.appendSlice(alloc, &rewound);
    ring.slots[s_reuse].loopcd = true;
    ring.slots[s_reuse].valid = true;

    const t6 = [_]i32{ 1, 2, 3, 4, 10, 11, 99, 98, 97, 100 };
    const s_fill = ring.pickSaveSlot(t6.len);
    try std.testing.expect(!ring.slots[s_fill].valid);
    try ring.slots[s_fill].tokens.appendSlice(alloc, &t6);
    ring.slots[s_fill].loopcd = true;
    ring.slots[s_fill].valid = true;

    // All remaining slots fill cleanly before wrapping the 6-slot ring back to slot 0.
    const t7 = [_]i32{ 1, 2, 3, 4, 10, 11, 99, 98, 97, 100, 101 };
    const s_fill2 = ring.pickSaveSlot(t7.len);
    try std.testing.expect(!ring.slots[s_fill2].valid);
    try ring.slots[s_fill2].tokens.appendSlice(alloc, &t7);
    ring.slots[s_fill2].loopcd = true;
    ring.slots[s_fill2].valid = true;

    const t8 = [_]i32{ 1, 2, 3, 4, 10, 11, 99, 98, 97, 100, 101, 102 };
    const s_fill3 = ring.pickSaveSlot(t8.len);
    try std.testing.expect(!ring.slots[s_fill3].valid);
    try ring.slots[s_fill3].tokens.appendSlice(alloc, &t8);
    ring.slots[s_fill3].loopcd = true;
    ring.slots[s_fill3].valid = true;

    // All 6 slots are now valid -> next pickSaveSlot evicts ring slot 0 (oldest).
    const s_wrap = ring.pickSaveSlot(14);
    try std.testing.expectEqual(@as(usize, 0), s_wrap);
}

test "reasoning cache restores by tool id, then fingerprint" {
    var cache = ReasoningCache.init(std.testing.allocator);
    defer cache.deinit();
    const ids = [_][]const u8{"call_a"};
    try cache.put("plan A", &ids, 0x1234, &.{ 1, 2, 3 });
    const other = [_][]const u8{"call_b"};
    try std.testing.expect(cache.find(&other, 0x1234) != null);
    try std.testing.expect(cache.find(&other, 0x9999) == null);
    try std.testing.expect(cache.find(&ids, 0x9999) == null);
    try std.testing.expectEqualStrings("plan A", cache.find(&ids, 0).?.reasoning);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3 }, cache.find(&ids, 0).?.tokens);
}

fn screenshotMessages(alloc: std.mem.Allocator, n_images: usize) !std.json.Value {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    try buf.appendSlice(alloc, "[");
    for (0..n_images) |i| {
        if (i != 0) try buf.appendSlice(alloc, ",");
        const msg = try std.fmt.allocPrint(
            alloc,
            "{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"step {d}\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,AAAA\"}}}}]}}",
            .{i},
        );
        defer alloc.free(msg);
        try buf.appendSlice(alloc, msg);
    }
    try buf.appendSlice(alloc, "]");
    return std.json.parseFromSliceLeaky(std.json.Value, alloc, buf.items, .{});
}

fn countScreenshotParts(messages: []std.json.Value, images: *usize, placeholders: *usize) void {
    for (messages) |m| {
        if (m != .object) continue;
        const content = m.object.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array.items) |part| {
            if (ScreenshotCompaction.isImagePart(part)) images.* += 1;
            if (part == .object) {
                if (part.object.get("text")) |t| {
                    if (t == .string and std.mem.eql(u8, t.string, ScreenshotCompaction.placeholder)) placeholders.* += 1;
                }
            }
        }
    }
}

test "screenshot watermark compaction only mutates at the high watermark" {
    const alloc = std.testing.allocator;
    for (1..7) |n| {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        const msgs = try screenshotMessages(a, n);
        const before = try std.json.Stringify.valueAlloc(a, msgs, .{});
        const res = try ScreenshotCompaction.apply(a, msgs.array.items, 6, 2);
        const after = try std.json.Stringify.valueAlloc(a, msgs, .{});
        try std.testing.expectEqual(@as(usize, 0), res.evicted);
        try std.testing.expectEqual(n, res.active);
        try std.testing.expectEqualStrings(before, after);
    }
}

test "7th screenshot compacts 5 oldest to 2 and the next 4 are prefix-stable" {
    const alloc = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var msgs = try screenshotMessages(a, 7);
    const res = try ScreenshotCompaction.apply(a, msgs.array.items, 6, 2);
    try std.testing.expectEqual(@as(usize, 5), res.evicted);
    try std.testing.expectEqual(@as(usize, 2), res.active);
    var images: usize = 0;
    var placeholders: usize = 0;
    countScreenshotParts(msgs.array.items, &images, &placeholders);
    // The two newest screenshots survive; the five oldest became placeholders.
    try std.testing.expectEqual(@as(usize, 2), images);
    try std.testing.expectEqual(@as(usize, 5), placeholders);

    // Active count 2 -> 3 -> 4 -> 5 -> 6: every next screenshot is a pure append.
    for (3..7) |want| {
        const extra = try screenshotMessages(a, 1);
        try msgs.array.append(extra.array.items[0]);
        const before = try std.json.Stringify.valueAlloc(a, msgs, .{});
        const r = try ScreenshotCompaction.apply(a, msgs.array.items, 6, 2);
        const after = try std.json.Stringify.valueAlloc(a, msgs, .{});
        try std.testing.expectEqual(@as(usize, 0), r.evicted);
        try std.testing.expectEqual(want, r.active);
        try std.testing.expectEqualStrings(before, after);
    }
}

test "screenshot compaction never evicts the latest user or tool turn and 0 disables it" {
    const alloc = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var msgs = try screenshotMessages(a, 7);
    // The 7th message is the current tool result carrying the newest screenshot.
    msgs.array.items[6].object.getPtr("role").?.* = .{ .string = "tool" };
    const res = try ScreenshotCompaction.apply(a, msgs.array.items, 6, 2);
    try std.testing.expectEqual(@as(usize, 5), res.evicted);
    try std.testing.expectEqual(@as(usize, 1), res.protected);
    try std.testing.expectEqual(@as(usize, 2), res.active);
    try std.testing.expect(ScreenshotCompaction.isImagePart(msgs.array.items[6].object.get("content").?.array.items[1]));

    const off = try screenshotMessages(a, 9);
    const before = try std.json.Stringify.valueAlloc(a, off, .{});
    const r0 = try ScreenshotCompaction.apply(a, off.array.items, 0, 2);
    const after = try std.json.Stringify.valueAlloc(a, off, .{});
    try std.testing.expectEqual(@as(usize, 0), r0.evicted);
    try std.testing.expectEqualStrings(before, after);
}
