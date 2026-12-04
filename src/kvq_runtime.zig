const std = @import("std");
const kvq = @import("kvq.zig");
const mp = @import("mem_pool.zig");
const mdl = @import("model.zig");
const qc = @import("quant_cpu.zig");
const ze = @import("ze_driver.zig");

const visits = mdl.GLOBAL_KV_LAYERS;
const heads = mdl.NKV;
const dims = mdl.HD;
const query_heads = mdl.NH;
const chunk_rows = kvq.chunk_rows;
const row_bytes = 2 * @sizeOf(kvq.Q8Row);
const tail_pitch = chunk_rows + mdl.REL_EXTENT + 16;
const tail_visit_bytes = heads * tail_pitch * row_bytes;
const table_bytes = 2 * heads * kvq.packet_slot_bytes;
const k_bytes = heads * chunk_rows * kvq.k_packet_capacity;
const v_bytes = heads * chunk_rows * kvq.v_packet_capacity;
const packet_bytes = table_bytes + k_bytes + v_bytes;
const visits_per_page = mp.ELASTIC_PAGE_BYTES / packet_bytes;
const pages_per_chunk = std.math.divCeil(usize, visits, visits_per_page) catch unreachable;
const parts_per_chunk = chunk_rows / kvq.part_rows;
const sample_stride = 64;
const sample_width = query_heads * 2 * dims;
const samples_per_chunk = chunk_rows / sample_stride;
const sink_count = 4;
const resident_cap = 4096;
const ranked_residents = 3072;
const lexical_rows = 768;
const lexical_query_tokens = 128;
const probe_count = 3;
const probe_stride = 12;
const resident_pitch = sink_count + resident_cap + 1;
const resident_visit_bytes = heads * resident_pitch * row_bytes;
const exact_part_rows = 128;
const resident_parts = std.math.divCeil(usize, resident_pitch, exact_part_rows) catch unreachable;
const scale: f32 = 0.08838834764831845;

const WoGram = [heads][kvq.n_rep][dims * dims]f32;
const ChunkPages = [pages_per_chunk]?usize;
const Candidate = extern struct {
    score: f32,
    pos: u32,

    fn higher(_: void, a: Candidate, b: Candidate) bool {
        return if (a.score == b.score) a.pos < b.pos else a.score > b.score;
    }
};
const Anchor = struct { len: usize, rows: []i32 };

fn ceil(n: usize, d: usize) usize {
    return std.math.divCeil(usize, n, d) catch unreachable;
}

pub const Sequence = struct {
    cache: kvq.KvqCache,
    samples: []?[]f16,
    device_pages: []ChunkPages,
    tokens: []i32,
    len: usize = 0,
    sealed: usize = 0,
    anchor: ?Anchor = null,

    fn init(alloc: std.mem.Allocator, chunks: usize) !Sequence {
        var cache = try kvq.KvqCache.init(alloc, .{ .lazy_packets = true }, chunks);
        errdefer cache.deinit();
        const samples = try alloc.alloc(?[]f16, chunks);
        errdefer alloc.free(samples);
        @memset(samples, null);
        const device_pages = try alloc.alloc(ChunkPages, chunks);
        errdefer alloc.free(device_pages);
        @memset(device_pages, @splat(null));
        const tokens = try alloc.alloc(i32, chunks * chunk_rows);
        return .{ .cache = cache, .samples = samples, .device_pages = device_pages, .tokens = tokens };
    }

    pub fn deinit(self: *Sequence, pool: *mp.MemPool) void {
        self.releaseAfter(pool, 0, 0);
        self.discardAnchorAfter(0);
        const alloc = self.cache.allocator;
        self.cache.deinit();
        alloc.free(self.samples);
        alloc.free(self.device_pages);
        alloc.free(self.tokens);
    }

    fn discardAnchorAfter(self: *Sequence, pos: usize) void {
        if (self.anchor) |anchor| {
            if (anchor.len > pos) self.setAnchor(null);
        }
    }

    fn setAnchor(self: *Sequence, anchor: ?Anchor) void {
        if (self.anchor) |old| self.cache.allocator.free(old.rows);
        self.anchor = anchor;
    }

    fn releaseAfter(self: *Sequence, pool: *mp.MemPool, sealed: usize, retained: usize) void {
        for (self.device_pages[sealed..]) |*pages| {
            for (pages) |page| if (page) |id| pool.releaseElasticPage(id);
            pages.* = @splat(null);
        }
        for (retained..self.samples.len) |chunk| {
            self.cache.release(chunk);
            if (self.samples[chunk]) |samples| self.cache.allocator.free(samples);
            self.samples[chunk] = null;
        }
        _ = self.cache.trim();
        self.sealed = @min(self.sealed, sealed);
    }

    fn reserve(self: *Sequence, chunk: usize) !void {
        _ = try self.cache.reserve(chunk);
        if (self.samples[chunk] == null) {
            self.samples[chunk] = try self.cache.allocator.alloc(f16, visits * samples_per_chunk * sample_width);
        }
    }
};

const Buffer = enum { tail, resident, prefill, projected, part_m, part_l, part_y, final_m, final_l, final_o, online, pages, resident_pos, resident_mask };
const HostBuffer = enum { pages, q8_mail, metric_mail, resident_pos, resident_mask, probe };
const Kernel = enum { store, sample, query, part, verify_part, chunk, exact, merge, prefill };

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    driver: *ze.ZeDriver,
    pool: *mp.MemPool,
    context: usize,
    batch: usize,
    chunks: usize,
    words: usize,
    sequence: Sequence,
    wo: *[visits]WoGram,
    planner: kvq.ResidentPlanner,
    resident_for: ?struct { sealed: usize, anchor_len: usize } = null,
    tail_parts: usize = 0,
    sample_count: usize = 0,
    n_probes: usize = 0,
    capture_prompt: bool = false,
    dev: [@typeInfo(Buffer).@"enum".field_names.len][]u8 = @splat(&.{}),
    host: [@typeInfo(HostBuffer).@"enum".field_names.len][]u8 = @splat(&.{}),
    kernels: [@typeInfo(Kernel).@"enum".field_names.len]?ze.ZeKernelHandle = @splat(null),

    pub fn init(alloc: std.mem.Allocator, pool: *mp.MemPool, model: *const mdl.Model, context: usize, batch: usize) !Runtime {
        if (context == 0 or context > std.math.maxInt(i32) - batch) return error.InvalidContextLength;
        const chunks = ceil(context, chunk_rows);
        const words = ceil(chunks * chunk_rows, 32);
        var seq = try Sequence.init(alloc, chunks);
        errdefer seq.deinit(pool);
        const wo = try alloc.create([visits]WoGram);
        errdefer alloc.destroy(wo);
        var planner = try kvq.ResidentPlanner.init(alloc, heads, resident_cap, sink_count, chunks * chunk_rows);
        errdefer planner.deinit();
        var self = Runtime{
            .allocator = alloc,
            .driver = pool.driver,
            .pool = pool,
            .context = context,
            .batch = batch,
            .chunks = chunks,
            .words = words,
            .sequence = seq,
            .wo = wo,
            .planner = planner,
        };
        errdefer self.freeBuffers();
        try self.loadWo(model);
        const ph = mdl.VERIFY_MAX_ROWS * query_heads;
        const packet_parts = ph * chunks * parts_per_chunk;
        const final_parts = ph * (chunks + ceil(tail_pitch, exact_part_rows) + resident_parts);
        const sizes = [_]usize{
            visits * tail_visit_bytes,                         visits * resident_visit_bytes, heads * chunk_rows * row_bytes,
            ph * chunks * (kvq.k_packet_capacity * 8 + 1) * 4, packet_parts * 4,              packet_parts * 4,
            packet_parts * dims * 4,                           final_parts * 4,               final_parts * 4,
            final_parts * dims * 4,                            batch * query_heads * 8,       visits * chunks * 8,
            visits * heads * resident_pitch * 4,               visits * heads * words * 4,
        };
        for (&self.dev, sizes) |*buf, bytes| buf.* = (try pool.allocDevice(bytes, 64))[0..bytes];
        const host_sizes = [_]usize{
            visits * chunks * 8,
            visits * heads * batch * row_bytes,
            visits * self.metricPitch() * sample_width * @sizeOf(f16),
            visits * heads * resident_pitch * 4,
            visits * heads * words * 4,
            visits * query_heads * probe_count * ceil(context, kvq.tile_rows) * @sizeOf(Candidate),
        };
        for (&self.host, host_sizes) |*buf, bytes| buf.* = (try pool.allocHostPinned(bytes, 64))[0..bytes];
        @memset(self.hostBuffer(.pages), 0);
        const names = [_][*:0]const u8{
            "kvq_store_q8_sg16",     "kvq_sample_metric_sg16", "kvq_packet_query_sg16", "kvq_fast_part_sg16",             "kvq_verify_part_pair_sg16",
            "kvq_packet_chunk_sg16", "kvq_exact_part_sg16",    "kvq_lse_merge_sg16",    "xmx_kvq_flash_attn_relpos_sg16",
        };
        for (&self.kernels, names, 0..) |*kernel, name, i| {
            const module = if (i == @backingInt(Kernel.prefill)) self.driver.mod_xmx else self.driver.mod_light;
            kernel.* = try self.driver.createKernel(module.?, name);
        }
        return self;
    }

    fn freeBuffers(self: *Runtime) void {
        for (self.kernels) |maybe| if (maybe) |kernel| self.driver.destroyKernel(kernel);
        for (self.host) |buf| if (buf.len != 0) self.pool.freeHostPinned(buf.ptr, buf.len);
        for (self.dev) |buf| if (buf.len != 0) self.pool.freeDevice(buf.ptr, buf.len);
    }

    pub fn deinit(self: *Runtime) void {
        self.freeBuffers();
        self.sequence.deinit(self.pool);
        self.planner.deinit();
        self.allocator.destroy(self.wo);
    }

    fn loadWo(self: *Runtime, model: *const mdl.Model) !void {
        const file = &model.main_file;
        const width = query_heads * dims;
        const row = try self.allocator.alloc(f32, width);
        defer self.allocator.free(row);
        var prior: [mdl.N_PHYS]?usize = @splat(null);
        for (0..mdl.N_VISITS) |visit| {
            const global = mdl.globalIndexForVisit(visit);
            if (global < 0) continue;
            const g: usize = @intCast(global);
            const phys = mdl.physForVisit(visit);
            if (prior[phys]) |old| {
                self.wo[g] = self.wo[old];
                continue;
            }
            var name: [64]u8 = undefined;
            const info = file.getTensor(try std.fmt.bufPrint(&name, "blk.{d}.attn_output.weight", .{phys})) orelse return error.MissingTensor;
            if (info.cols() != width) return error.InvalidKvqModel;
            const raw = file.tensorSlice(info);
            @memset(std.mem.asBytes(&self.wo[g]), 0);
            for (0..info.rows()) |r| {
                qc.dequantMatrixRow(info, raw, r, row);
                for (0..query_heads) |qhead| outerAdd(f32, &self.wo[g][qhead / 3][qhead % 3], row[qhead * dims ..][0..dims]);
            }
            for (&self.wo[g]) |*group| for (group) |*gram| symmetrize(f32, gram);
            prior[phys] = g;
        }
    }

    fn outerAdd(comptime T: type, dst: *[dims * dims]T, x: *const [dims]T) void {
        const Vec = @Vector(8, T);
        for (0..dims) |i| {
            const xi: Vec = @splat(x[i]);
            var j = i / 8 * 8;
            while (j < dims) : (j += 8) {
                const y: Vec = x[j..][0..8].*;
                const v: Vec = dst[i * dims + j ..][0..8].*;
                dst[i * dims + j ..][0..8].* = v + xi * y;
            }
        }
    }

    fn symmetrize(comptime T: type, gram: *[dims * dims]T) void {
        for (0..dims) |i| for (0..i) |j| {
            gram[i * dims + j] = gram[j * dims + i];
        };
    }

    fn metricPitch(self: *const Runtime) usize {
        return @max(mdl.VERIFY_MAX_ROWS, ceil(self.batch, sample_stride));
    }

    fn buffer(self: *const Runtime, name: Buffer) [*]u8 {
        return self.dev[@backingInt(name)].ptr;
    }

    fn hostBuffer(self: *const Runtime, name: HostBuffer) []u8 {
        return self.host[@backingInt(name)];
    }

    fn pages(self: *const Runtime, g: usize) []u64 {
        const ptr: [*]u64 = @ptrCast(@alignCast(self.hostBuffer(.pages).ptr));
        return (ptr + g * self.chunks)[0..self.chunks];
    }

    fn tail(self: *const Runtime, g: usize) [*]u8 {
        return self.buffer(.tail) + g * tail_visit_bytes;
    }

    fn mail(self: *const Runtime, g: usize, h: usize, row: usize) [*]u8 {
        return self.hostBuffer(.q8_mail).ptr + ((g * heads + h) * self.batch + row) * row_bytes;
    }

    fn metric(self: *const Runtime, g: usize) [*]f16 {
        return @ptrCast(@alignCast(self.hostBuffer(.metric_mail).ptr + g * self.metricPitch() * sample_width * @sizeOf(f16)));
    }

    pub fn reservedPages(self: *const Runtime) usize {
        return (self.context / chunk_rows) * pages_per_chunk;
    }

    fn copy(self: *Runtime, dst: [*]u8, src: [*]const u8, size: usize) !void {
        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(self.driver.imm_compute, dst, src, size, null, 0, null));
    }

    pub fn validate(self: *const Runtime, pos: usize, end: usize) !void {
        if (end > self.context or pos > self.sequence.len) return error.InvalidKvqPosition;
    }

    pub fn rewind(self: *Runtime, len: usize) !void {
        if (len > self.sequence.len) return error.InvalidKvqPosition;
        if (len == self.sequence.len) return;
        const active = len / chunk_rows;
        const reload = active != self.sequence.len / chunk_rows;
        if (active < self.sequence.sealed) self.resident_for = null;
        self.sequence.releaseAfter(self.pool, active, ceil(len, chunk_rows));
        self.sequence.discardAnchorAfter(len);
        if (len % chunk_rows != 0) self.sequence.cache.fitted[active] = false;
        self.sequence.len = len;
        if (reload) try self.reloadTail();
    }

    pub fn suspendSequence(self: *Runtime) !Sequence {
        const shadow = try Sequence.init(self.allocator, self.chunks);
        const main = self.sequence;
        self.sequence = shadow;
        self.resident_for = null;
        return main;
    }

    pub fn resumeSequence(self: *Runtime, main: Sequence) !void {
        self.sequence.deinit(self.pool);
        self.sequence = main;
        self.resident_for = null;
        for (0..self.sequence.sealed) |chunk| self.setPagePointers(chunk);
        try self.uploadPages();
        try self.reloadTail();
    }

    pub fn snapshotSelection(self: *const Runtime) struct { pos: usize, rows: []const i32 } {
        return if (self.sequence.anchor) |anchor| .{ .pos = anchor.len, .rows = anchor.rows } else .{ .pos = 0, .rows = &.{} };
    }

    pub fn restoreSelection(self: *Runtime, pos: usize, rows: []const i32) !void {
        if (pos > self.sequence.len or (pos != 0 and rows.len != visits * heads * ranked_residents)) return error.InvalidPromptSnapshot;
        self.sequence.setAnchor(if (pos != 0) .{ .len = pos, .rows = try self.allocator.dupe(i32, rows) } else null);
        self.resident_for = null;
    }

    fn reloadTail(self: *Runtime) !void {
        const len = self.sequence.len;
        const first = (len / chunk_rows * chunk_rows) -| mdl.REL_EXTENT;
        var pos = first;
        while (pos < len) {
            const count = @min(len - pos, @min(chunk_rows - pos % chunk_rows, tail_pitch - pos % tail_pitch));
            for (0..visits) |g| for (0..heads) |h| {
                const src = self.sequence.cache.q8(pos / chunk_rows, g, h, pos % chunk_rows).ptr;
                try self.copy(self.tail(g) + (h * tail_pitch + pos % tail_pitch) * row_bytes, src, count * row_bytes);
            };
            pos += count;
        }
        try self.driver.syncImm();
    }

    fn packetPtr(self: *const Runtime, chunk: usize, g: usize) [*]u8 {
        const page = self.sequence.device_pages[chunk][g / visits_per_page].?;
        return self.pool.pages[page].ptr.? + (g % visits_per_page) * packet_bytes;
    }

    fn setPagePointers(self: *Runtime, chunk: usize) void {
        for (0..visits) |g| self.pages(g)[chunk] = @intFromPtr(self.packetPtr(chunk, g));
    }

    fn uploadPages(self: *Runtime) !void {
        const src = self.hostBuffer(.pages);
        try self.copy(self.buffer(.pages), src.ptr, src.len);
    }

    const FitTask = struct {
        runtime: *Runtime,
        result: ?anyerror = null,
        chunk: usize,
        g: usize,

        fn run(self: *FitTask) void {
            self.runtime.fitVisit(self.chunk, self.g) catch |err| {
                self.result = err;
            };
        }
    };

    fn fitVisit(self: *Runtime, chunk: usize, g: usize) !void {
        const scratch = try std.heap.page_allocator.alloc(f32, chunk_rows * dims);
        defer std.heap.page_allocator.free(scratch);
        const samples = self.sequence.samples[chunk].?;
        for (0..heads) |h| {
            var k_metric: [dims * dims]f64 = @splat(0);
            var gate: [kvq.n_rep * dims]f32 = @splat(0);
            var v_metric: [dims * dims]f64 = undefined;
            for (0..samples_per_chunk) |r| for (0..kvq.n_rep) |rep| {
                const off = (g * samples_per_chunk + r) * sample_width + (h * kvq.n_rep + rep) * (2 * dims);
                var q: [dims]f64 = undefined;
                for (&q, samples[off..][0..dims]) |*dst, src| dst.* = src;
                outerAdd(f64, &k_metric, &q);
                for (gate[rep * dims ..][0..dims], samples[off + dims ..][0..dims]) |*dst, src| dst.* += src;
            };
            symmetrize(f64, &k_metric);
            for (&gate) |*v| v.* /= @floatFromInt(samples_per_chunk);
            kvq.vMetric(&self.wo[g][h], &gate, &v_metric);
            try self.sequence.cache.fitStoredHead(chunk, g, h, false, &k_metric, scratch);
            try self.sequence.cache.fitStoredHead(chunk, g, h, true, &v_metric, scratch);
        }
    }

    pub fn seal(self: *Runtime, chunk: usize, claimed: ChunkPages) !void {
        std.debug.assert(chunk == self.sequence.sealed);
        self.sequence.device_pages[chunk] = claimed;
        errdefer {
            for (claimed) |page| if (page) |id| self.pool.releaseElasticPage(id);
            self.sequence.device_pages[chunk] = @splat(null);
        }
        try self.sequence.cache.pool.takePackets(chunk);
        defer self.sequence.cache.pool.dropPackets(chunk);
        errdefer self.driver.syncImm() catch {};
        var jobs: [visits]FitTask = undefined;
        {
            var threads: [visits]std.Thread = undefined;
            var count: usize = 0;
            defer for (threads[0..count]) |thread| thread.join();
            for (&jobs, &threads, 0..) |*job, *thread, g| {
                job.* = .{ .runtime = self, .chunk = chunk, .g = g };
                thread.* = try std.Thread.spawn(.{ .stack_size = 4 * 1024 * 1024 }, FitTask.run, .{job});
                count += 1;
            }
        }
        for (jobs) |job| if (job.result) |err| return err;
        for (0..visits) |g| {
            const target = self.packetPtr(chunk, g);
            try self.copy(target, self.sequence.cache.tab(chunk, g, 0, false).ptr, table_bytes);
            try self.copy(target + table_bytes, self.sequence.cache.kc(chunk, g, 0).ptr, k_bytes);
            try self.copy(target + table_bytes + k_bytes, self.sequence.cache.vc(chunk, g, 0).ptr, v_bytes);
        }
        self.setPagePointers(chunk);
        try self.uploadPages();
        try self.driver.syncImm();
        self.sequence.sealed += 1;
        self.sequence.cache.fitted[chunk] = true;
    }

    pub fn claimCount() usize {
        return pages_per_chunk;
    }

    pub const Claims = ChunkPages;

    pub fn prepare(self: *Runtime, pos0: usize, m: usize, tree: bool, is_decode: bool, capture: bool) !void {
        self.sample_count = if (tree) m else ceil(pos0 + m, sample_stride) - ceil(pos0, sample_stride);
        self.capture_prompt = capture and pos0 + m >= chunk_rows;
        self.n_probes = if (self.capture_prompt and !is_decode) @min(probe_count, ceil(m, probe_stride)) else 0;
        if (!tree) {
            for (pos0 / chunk_rows..ceil(pos0 + m, chunk_rows)) |chunk| try self.sequence.reserve(chunk);
        }
        if (is_decode) {
            const coarse = self.sequence.sealed * chunk_rows;
            const needed = pos0 + m - @min(coarse, (pos0 + 1) -| mdl.REL_EXTENT);
            const cover = std.math.ceilPowerOfTwo(usize, needed) catch tail_pitch;
            self.tail_parts = ceil(@min(tail_pitch, cover), exact_part_rows);
            if (coarse > 0) try self.updateResident();
        }
    }

    fn probePitch(self: *const Runtime) usize {
        return ceil(self.context, kvq.tile_rows);
    }

    fn probe(self: *const Runtime, global: usize) [*]Candidate {
        const base: [*]Candidate = @ptrCast(@alignCast(self.hostBuffer(.probe).ptr));
        return base + global * query_heads * probe_count * self.probePitch();
    }

    fn appendUniqueRow(out: []i32, filled: *usize, seen: []u8, row: usize) void {
        if (seen[row] != 0 or filled.* == out.len) return;
        seen[row] = 1;
        out[filled.*] = @intCast(row);
        filled.* += 1;
    }

    fn tokenIndex(token: i32) ?usize {
        return if (token >= 0 and token < mdl.VOCAB_UNPAD) @intCast(token) else null;
    }

    // Give repeated names and identifiers in the prompt suffix a route into the
    // exact tier even if none of the sampled query heads ranks them highly.
    fn lexicalRows(self: *Runtime, end: usize, seen: []u8, out: []i32) !usize {
        const alloc = self.allocator;
        const len = self.sequence.len;
        const query_start = len -| lexical_query_tokens;
        const freq = try alloc.alloc(u32, mdl.VOCAB_UNPAD);
        defer alloc.free(freq);
        @memset(freq, 0);
        const prefix_end = @min(end, query_start);
        for (self.sequence.tokens[0..prefix_end]) |tok| {
            if (tokenIndex(tok)) |id| freq[id] += 1;
        }
        const weights = try alloc.alloc(f32, mdl.VOCAB_UNPAD);
        defer alloc.free(weights);
        @memset(weights, 0);
        for (self.sequence.tokens[query_start..len]) |tok| {
            if (tokenIndex(tok)) |id| {
                if (freq[id] != 0) weights[id] = 1.0 / @sqrt(@as(f32, @floatFromInt(freq[id])));
            }
        }
        const tiles = try alloc.alloc(Candidate, ceil(prefix_end, kvq.tile_rows));
        defer alloc.free(tiles);
        for (tiles, 0..) |*tile, i| {
            const start = i * kvq.tile_rows;
            var score: f32 = 0;
            for (self.sequence.tokens[start..@min(start + kvq.tile_rows, prefix_end)]) |tok| {
                if (tokenIndex(tok)) |id| score += weights[id];
            }
            tile.* = .{ .pos = @intCast(start), .score = score };
        }
        std.mem.sortUnstable(Candidate, tiles, {}, Candidate.higher);
        var filled: usize = 0;
        for (tiles) |tile| {
            if (tile.score == 0 or filled == out.len) break;
            const pos: usize = tile.pos;
            for (@max(sink_count, pos -| 4)..@min(prefix_end, pos + kvq.tile_rows + 8)) |row| {
                appendUniqueRow(out, &filled, seen, row);
            }
        }
        return filled;
    }

    fn saveAnchor(self: *Runtime) !void {
        const len = self.sequence.len;
        const end = len / chunk_rows * chunk_rows;
        const tiles = end / kvq.tile_rows;
        const alloc = self.allocator;
        const rows = try alloc.alloc(i32, visits * heads * ranked_residents);
        errdefer alloc.free(rows);
        @memset(rows, -1);
        const seen = try alloc.alloc(u8, end);
        defer alloc.free(seen);
        @memset(seen, 0);
        var lexical: [lexical_rows]i32 = undefined;
        const n_lexical = try self.lexicalRows(end, seen, &lexical);
        const offsets = [_]i32{ 0, 1, -1, 2, -2, 3, -3, 4, 5, 6 };
        for (0..visits) |g| for (0..heads) |h| {
            @memset(seen, 0);
            const out = rows[(g * heads + h) * ranked_residents ..][0..ranked_residents];
            var filled: usize = 0;
            for (lexical[0..n_lexical]) |p| appendUniqueRow(out, &filled, seen, @intCast(p));
            if (self.n_probes == 0) {
                if (self.sequence.anchor) |old| {
                    for (old.rows[(g * heads + h) * ranked_residents ..][0..ranked_residents]) |p| {
                        if (p >= sink_count and p < end) appendUniqueRow(out, &filled, seen, @intCast(p));
                    }
                }
                continue;
            }
            var candidates: [probe_count][kvq.n_rep][]Candidate = undefined;
            for (candidates[0..self.n_probes], 0..) |*by_head, probe_index| {
                for (by_head, 0..) |*list, r| {
                    const qhead = h * kvq.n_rep + r;
                    const ptr = self.probe(g) + (qhead * probe_count + probe_index) * self.probePitch();
                    list.* = ptr[0..tiles];
                    std.mem.sortUnstable(Candidate, list.*, {}, Candidate.higher);
                }
            }
            for (0..tiles) |rank| {
                for (candidates[0..self.n_probes]) |by_head| {
                    for (by_head) |list| {
                        const pos: i32 = @intCast(list[rank].pos);
                        for (offsets) |off| {
                            const p = pos + off;
                            if (p >= sink_count and p < end) appendUniqueRow(out, &filled, seen, @intCast(p));
                        }
                    }
                }
                if (filled == out.len) break;
            }
        };
        self.sequence.setAnchor(.{ .len = len, .rows = rows });
        self.resident_for = null;
    }

    fn updateResident(self: *Runtime) !void {
        const sealed = self.sequence.sealed;
        const anchor = self.sequence.anchor;
        const anchor_len = if (anchor) |a| a.len else 0;
        if (self.resident_for) |current| {
            if (current.sealed == sealed and current.anchor_len == anchor_len) return;
        }
        const end = sealed * chunk_rows;
        const alloc = self.allocator;
        const selected = try alloc.alloc(i32, heads * resident_cap);
        defer alloc.free(selected);
        const assigned = try alloc.alloc(kvq.Assignment, selected.len);
        defer alloc.free(assigned);
        const seen = try alloc.alloc(u8, end);
        defer alloc.free(seen);
        const positions: []i32 = @alignCast(std.mem.bytesAsSlice(i32, self.hostBuffer(.resident_pos)));
        const mask: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.hostBuffer(.resident_mask)));
        const upload = try alloc.alloc(u8, resident_visit_bytes);
        defer alloc.free(upload);
        for (0..visits) |g| {
            for (0..heads) |h| {
                @memset(seen, 0);
                const out = selected[h * resident_cap ..][0..resident_cap];
                var filled: usize = 0;
                if (anchor) |a| {
                    for (a.rows[(g * heads + h) * ranked_residents ..][0..ranked_residents]) |p| {
                        if (p >= sink_count and p < end) appendUniqueRow(out, &filled, seen, @intCast(p));
                    }
                }
                for (0..resident_cap) |i| appendUniqueRow(out, &filled, seen, sink_count + i * (end - sink_count) / resident_cap);
            }
            self.planner.reset();
            const count = self.planner.plan(selected, resident_cap, 1, null, assigned);
            if (count != selected.len) return error.ResidentPlanIncomplete;
            const visit_pos = positions[g * heads * resident_pitch ..][0 .. heads * resident_pitch];
            const visit_mask = mask[g * heads * self.words ..][0 .. heads * self.words];
            @memcpy(visit_pos, self.planner.ridx);
            @memset(visit_mask, 0);
            for (visit_pos, 0..) |pos, slot| {
                if (pos < 0) continue;
                const p: usize = @intCast(pos);
                visit_mask[(slot / resident_pitch) * self.words + p / 32] |= @as(u32, 1) << @as(u5, @truncate(p));
                @memcpy(upload[slot * row_bytes ..][0..row_bytes], self.sequence.cache.q8(p / chunk_rows, g, slot / resident_pitch, p % chunk_rows));
            }
            try self.driver.copySync(self.buffer(.resident) + g * resident_visit_bytes, upload.ptr, upload.len);
        }
        try self.copy(self.buffer(.resident_pos), self.hostBuffer(.resident_pos).ptr, self.hostBuffer(.resident_pos).len);
        try self.copy(self.buffer(.resident_mask), self.hostBuffer(.resident_mask).ptr, self.hostBuffer(.resident_mask).len);
        try self.driver.syncImm();
        self.resident_for = .{ .sealed = sealed, .anchor_len = anchor_len };
    }

    pub fn commit(self: *Runtime, start: usize, tokens: []const i32, path: ?[]const u8) !void {
        const count = if (path) |rows| rows.len else tokens.len;
        for (start / chunk_rows..ceil(start + count, chunk_rows)) |chunk| try self.sequence.reserve(chunk);
        if (path) |rows| {
            for (0..visits) |g| for (0..heads) |h| for (rows, 0..) |r, i| {
                if (r == i) continue;
                const base = self.tail(g) + h * tail_pitch * row_bytes;
                try self.copy(base + ((start + i) % tail_pitch) * row_bytes, base + ((start + r) % tail_pitch) * row_bytes, row_bytes);
            };
            try self.driver.syncImm();
        }
        if (path) |rows| {
            for (rows, 0..) |r, i| self.sequence.tokens[start + i] = tokens[r];
        } else {
            @memcpy(self.sequence.tokens[start..][0..count], tokens);
        }
        for (0..visits) |g| {
            for (0..heads) |h| {
                var i: usize = 0;
                while (i < count) {
                    const pos = start + i;
                    const run = if (path == null) @min(count - i, chunk_rows - pos % chunk_rows) else 1;
                    const src = if (path) |rows| rows[i] else i;
                    const dst = self.sequence.cache.q8(pos / chunk_rows, g, h, pos % chunk_rows).ptr;
                    @memcpy(dst[0 .. run * row_bytes], self.mail(g, h, src)[0 .. run * row_bytes]);
                    i += run;
                }
            }
            var batch_sample: usize = 0;
            var pos = ceil(start, sample_stride) * sample_stride;
            while (pos < start + count) : (pos += sample_stride) {
                const src = if (path) |rows| rows[pos - start] else batch_sample;
                const dst = g * samples_per_chunk + (pos % chunk_rows) / sample_stride;
                @memcpy(self.sequence.samples[pos / chunk_rows].?[dst * sample_width ..][0..sample_width], self.metric(g)[src * sample_width ..][0..sample_width]);
                batch_sample += 1;
            }
        }
        self.sequence.len = start + count;
        if (self.capture_prompt) try self.saveAnchor();
    }

    fn launch(self: *Runtime, cl: ze.ZeCommandListHandle, id: Kernel, x: usize, y: usize, threads: u32, args: anytype) !void {
        const k = self.kernels[@backingInt(id)].?;
        inline for (args, 0..) |arg, i| try self.driver.setArg(k, i, arg);
        try self.driver.launch(cl, k, @intCast(x), @intCast(y), 1, threads, 1, 1);
        try self.driver.appendBarrier(cl);
    }

    pub fn store(self: *Runtime, cl: ze.ZeCommandListHandle, g: usize, m: usize, k: [*]u8, v: [*]u8, q: [*]u8, gate: [*]u8, st: *const anyopaque) !void {
        try self.launch(cl, .store, m, heads, 128, .{ k, v, self.tail(g), self.mail(g, 0, 0), st, @as(u32, tail_pitch), @as(u32, @intCast(self.batch)) });
        if (self.sample_count > 0) try self.launch(cl, .sample, self.sample_count, query_heads, 128, .{ q, gate, self.metric(g), st, @as(u32, sample_stride) });
    }

    pub const Attention = struct { q: [*]u8, r: [*]u8, rel: [*]u8, gate: [*]u8, sink: [*]u8, out: [*]u8 };

    pub fn decode(self: *Runtime, cl: ze.ZeCommandListHandle, g: usize, m: usize, a: Attention, st: *const anyopaque) !void {
        const chunks: u32 = @intCast(self.sequence.sealed);
        const parts = chunks * parts_per_chunk;
        const exact: u32 = @intCast(self.tail_parts + if (chunks > 0) resident_parts else 0);
        const final = chunks + exact;
        const ph = m * query_heads;
        const pt = self.buffer(.pages) + g * self.chunks * @sizeOf(u64);
        const pm = self.buffer(.part_m);
        const pl = self.buffer(.part_l);
        const py = self.buffer(.part_y);
        const fm = self.buffer(.final_m);
        const fl = self.buffer(.final_l);
        const fo = self.buffer(.final_o);
        const projection = self.buffer(.projected);
        const nil: usize = 0;
        const nh: u32 = query_heads;
        const nkv: u32 = heads;
        const reps: u32 = kvq.n_rep;
        if (chunks > 0) {
            try self.launch(cl, .query, ph, chunks, 128, .{ a.q, nil, projection, nkv, nh, reps, scale, pt });
            const args = .{
                nil, nil,                                                      nil,                            projection, pm,                       pl, py, chunks * @as(u32, chunk_rows), @as(u32, chunk_rows), nh, nkv, reps, @as(u32, 0),
                pt,  self.buffer(.resident_mask) + g * heads * self.words * 4, @as(u32, @intCast(self.words)), st,         @as(u32, mdl.REL_EXTENT),
            };
            if (m == 1) {
                try self.launch(cl, .part, heads, parts, 256, args);
            } else {
                try self.launch(cl, .verify_part, ceil(m, 2) * heads, parts, 256, args ++ .{@as(u32, @intCast(m))});
            }
            try self.launch(cl, .chunk, ph, chunks, 128, .{ pm, pl, py, nil, fm, fl, fo, parts, @as(u32, parts_per_chunk), nh, nkv, reps, pt, final });
        }
        try self.launch(cl, .exact, ph, exact, 128, .{
            a.q,                      a.r,                                 a.rel,  self.tail(g), @as(u32, tail_pitch), self.buffer(.resident) + g * resident_visit_bytes, self.buffer(.resident_pos) + g * heads * resident_pitch * 4,
            @as(u32, resident_pitch), @as(u32, @intCast(self.tail_parts)), chunks, st,           fm,                   fl,                                                fo,
        });
        try self.launch(cl, .merge, ph, 1, 128, .{ fm, fl, fo, a.q, nil, a.sink, a.out, final, nh, reps, nkv, @as(u32, 0), scale, a.gate });
    }

    pub fn prefill(self: *Runtime, g: usize, pos0: usize, m: usize, a: Attention) !void {
        const end = pos0 + m;
        const n_pages = ceil(end, chunk_rows);
        const current = pos0 / chunk_rows;
        const cl = self.driver.imm_compute;
        for (0..n_pages) |p| {
            const ring = p >= current;
            const stage = if (ring) self.tail(g) else self.buffer(.prefill);
            if (!ring) {
                const src = self.sequence.cache.q8(p, g, 0, 0).ptr;
                try self.copy(stage, src, heads * chunk_rows * row_bytes);
            }
            try self.launch(cl, .prefill, ceil(m, 32), query_heads, 64, .{
                a.q,                                                 a.r,                      a.rel,                              a.sink,                                         a.gate,                       stage,                                    a.out,                                                                 self.buffer(.online),                  @as(u32, @intCast(m)),
                @as(u32, @intCast(@min(end, (p + 1) * chunk_rows))), @as(u32, @intCast(pos0)), @as(u32, @intCast(p * chunk_rows)), @as(u32, if (ring) tail_pitch else chunk_rows), @as(u32, @intFromBool(ring)), @as(u32, @intFromBool(p + 1 == n_pages)), if (self.n_probes != 0) @intFromPtr(self.probe(g)) else @as(usize, 0), @as(u32, @intCast(self.probePitch())),
            });
        }
    }

    pub fn graphKey(self: *const Runtime) u32 {
        return @as(u32, @intCast(self.sequence.sealed)) | (@as(u32, @intCast(self.tail_parts)) << 20) | (@as(u32, @intCast(self.sample_count)) << 27);
    }

    pub fn printUsage(self: *const Runtime) void {
        var dev_bytes: usize = 0;
        for (self.dev) |buf| dev_bytes += buf.len;
        var exact_bytes: usize = 0;
        for (self.sequence.cache.pool.pages) |page| if (page) |p| {
            exact_bytes += p.q8.len;
        };
        var sample_bytes: usize = 0;
        for (self.sequence.samples) |sample| if (sample) |rows| {
            sample_bytes += rows.len * @sizeOf(f16);
        };
        const mib = 1024.0 * 1024.0;
        std.debug.print("[kvq] tokens={d} sealed={d} exact_host={d:.1} MiB sampled_host={d:.1} MiB packets={d:.1} MiB elastic={d:.1} MiB device_fixed={d:.1} MiB vram={d:.1} MiB\n", .{
            self.sequence.len,                                                           self.sequence.sealed,                                                                          @as(f64, @floatFromInt(exact_bytes)) / mib, @as(f64, @floatFromInt(sample_bytes)) / mib,
            @as(f64, @floatFromInt(self.sequence.sealed * visits * packet_bytes)) / mib, @as(f64, @floatFromInt(self.sequence.sealed * pages_per_chunk * mp.ELASTIC_PAGE_BYTES)) / mib, @as(f64, @floatFromInt(dev_bytes)) / mib,   self.pool.vramAllocatedMiB(),
        });
    }
};
