const std = @import("std");
const gguf = @import("gguf.zig");
const ze = @import("ze_driver.zig");
const mp = @import("mem_pool.zig");
const iq = @import("iq_grids.zig");
const qc = @import("quant_cpu.zig");

pub const H: usize = 2304;
pub const I: usize = 1152;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const DREL: usize = 16;
pub const REL_EXTENT: usize = 1024;
pub const SWA_WIN: usize = 1024;
pub const N_PHYS: usize = 24;
pub const N_VISITS: usize = 48;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const LOOP_COUNT: usize = 3;
pub const GATE_RANK: usize = 64;
pub const BLOCK_SIZE: usize = 6;
pub const N_EXP: usize = 128;
pub const TOPK: usize = 8;
pub const VOCAB_PAD: usize = 201024;
pub const VOCAB_UNPAD: usize = 200058;
pub const SOFTCAP: f32 = 30.0;
pub const ROUTE_SCALE: f32 = 8.0;
pub const DRAFT_TAPS = [4]usize{ 5, 23, 41, 48 };
pub const DFLASH_WINDOW = 2048;
pub const DFLASH_BLOCK = 8;
pub const VERIFY_MAX_ROWS = 12;
// Keep room for all provisional verify rows so rollback cannot evict committed context.
pub const DFLASH_KV_SLOTS = DFLASH_WINDOW + VERIFY_MAX_ROWS;
pub const DFLASH_LAYERS = 5;
pub const DFLASH_HEADS = 32;
pub const DFLASH_FFN = 6912;
pub const DFLASH_RANK = 256;
pub const DFLASH_TOPK = 16;
pub const DFLASH_MASK = 200056;

pub const GLOBAL_KV_LAYERS: usize = 8;
pub const GLOBAL_KV_DEVICE_PAGES: usize = 2;
pub const GLOBAL_KV_VRAM_PAGES: usize = GLOBAL_KV_LAYERS * GLOBAL_KV_DEVICE_PAGES;

pub inline fn isSwaPhys(ip: usize) bool {
    return (ip % 6) != 5;
}

pub fn physForVisit(visit: usize) usize {
    if (visit < CORE_START) return visit;
    if (visit < CORE_START + LOOP_COUNT * (CORE_END - CORE_START)) {
        return CORE_START + ((visit - CORE_START) % (CORE_END - CORE_START));
    }
    return CORE_END + (visit - (CORE_START + LOOP_COUNT * (CORE_END - CORE_START)));
}

pub fn globalIndexForVisit(visit: usize) i32 {
    const ip = physForVisit(visit);
    if (isSwaPhys(ip)) return -1;
    var idx: i32 = 0;
    for (0..visit) |v| {
        if (!isSwaPhys(physForVisit(v))) idx += 1;
    }
    return idx;
}

pub const DevMat = struct {
    ptr: [*]u8 = undefined,
    ggml_type: gguf.GgmlType = .f32,
    rows: u32 = 0,
    cols: u32 = 0,
    row_bytes: u64 = 0,
    bytes: usize = 0,
    draft_packed_q8: bool = false,
    q8p_prefill: bool = false,
};

pub const LayerWeights = struct {
    is_swa: bool = true,
    is_core: bool = false,

    // Dense matrices (Tier 1 VRAM)
    wq: DevMat = .{},
    wk: DevMat = .{},
    wv: DevMat = .{},
    wr: DevMat = .{},
    wgate: DevMat = .{},
    wo: DevMat = .{},
    wsink: DevMat = .{},
    wk_dyn: ?DevMat = null,
    wv_dyn: ?DevMat = null,
    router_w: DevMat = .{},

    // F32 norms / clips / biases / convs (Tier 1 VRAM)
    attn_norm: ?[*]u8 = null,
    q_in_norm: ?[*]u8 = null,
    k_in_norm: ?[*]u8 = null,
    v_in_norm: ?[*]u8 = null,
    ffn_norm: [*]u8 = undefined,
    q_clip: [*]u8 = undefined, // [24 * 128] f32
    r_clip: [*]u8 = undefined, // [24 * 16] f32
    rel_pad: [*]u8 = undefined, // [16 * 1025] f32
    sc_k: [*]u8 = undefined, // [1024 * 4] f32
    sc_v: [*]u8 = undefined, // [1024 * 4] f32
    sc_attn: [*]u8 = undefined, // [2304 * 4] f32
    sc_mlp: [*]u8 = undefined, // [2304 * 4] f32
    attn_res_q: ?[*]u8 = null, // [1 or 3, 2304] f32 (ip > 0)
    ffn_res_q: [*]u8 = undefined, // [2304] f32
    router_b: [*]u8 = undefined, // [128] f32

    // Core loop tensors (ip in 6..17, Tier 1 VRAM)
    loop_msg_q: ?[*]u8 = null, // [4, 2304] f32
    ctrl_down: [4]?DevMat = @splat(null), // [64, 4608] f32
    ctrl_gain: [4]?[*]u8 = @splat(null), // [2304, 64] f32
    ctrl_forget: [4]?[*]u8 = @splat(null), // [2304, 64] f32

    // Routed MoE Experts (128 experts)
    gu_type: gguf.GgmlType = .iq3_s,
    dn_type: gguf.GgmlType = .iq4_nl,
    dn_scale: ?[*]u8 = null, // optional [128] f32 per-expert tensor scale for NVFP4 down-projections
    dn_scale_host: ?[]const f32 = null,
    gu_row_bytes: u64 = 0,
    dn_row_bytes: u64 = 0,
    gu_exp_bytes: u64 = 0,
    dn_exp_bytes: u64 = 0,
    gu_total_bytes: usize = 0,
    dn_total_bytes: usize = 0,

    // Canonical host pointers (pinned Host-USM for cold ONCE layers -> 20 GB/s hardware PCIe Gen4 DMA; mmap for VRAM-resident!)
    gu_host: [*]const u8 = undefined,
    dn_host: [*]const u8 = undefined,
    cold_pinned_buf: ?[*]u8 = null,
    cold_pinned_bytes: usize = 0,

    // Device residency: Tier 1 Pinned Core (L6..17) OR Tier 2 Elastic Pages (ONCE L0..5, L18..23)
    resident_vram: bool = false,
    gu_vram: ?[*]u8 = null,
    dn_vram: ?[*]u8 = null,
    // Saved device addresses when a transient arena evicts this ONCE layer.
    // If repack restores the exact same addresses, the closed Torque graphs
    // remain valid and must not be rebuilt.
    prev_gu_vram: ?[*]u8 = null,
    prev_dn_vram: ?[*]u8 = null,
    elastic_start_page: u16 = 0,
    elastic_page_count: u16 = 0,
    elastic_byte_offset: usize = 0,
};

pub const DflashLayer = struct {
    attn_norm: [*]u8,
    ffn_norm: [*]u8,
    q_norm: [*]u8,
    k_norm: [*]u8,
    attn_conv_base: [*]u8,
    ffn_conv_base: [*]u8,
    attn_conv_proj: DevMat,
    ffn_conv_proj: DevMat,
    wq: DevMat,
    wk: DevMat,
    wv: DevMat,
    wo: DevMat,
    gate: DevMat,
    up: DevMat,
    down: DevMat,
};

pub const DflashWeights = struct {
    layers: [DFLASH_LAYERS]DflashLayer,
    fc: DevMat,
    ctx_norm: [*]u8,
    embed_norm: [*]u8,
    output_norm: [*]u8,
    selector: DevMat,
    predecessor: []const u8,
    successor: []const u8,
    predecessor_type: gguf.GgmlType = .q8_0,
    successor_type: gguf.GgmlType = .q8_0,
    predecessor_row_bytes: usize = DFLASH_RANK / 32 * 34,
    successor_row_bytes: usize = DFLASH_RANK / 32 * 34,
};

const DevAllocRec = struct { ptr: [*]u8, bytes: usize };

pub const Model = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    driver: *ze.ZeDriver,
    pool: *mp.MemPool,

    main_file: gguf.GgufFile,
    draft_file: ?gguf.GgufFile = null,

    // Tracked Tier 1 device allocations for zero-leak teardown
    tier1_allocs: std.ArrayList(DevAllocRec) = .empty,

    // Shared IQ lookup tables on GPU (33,936 B)
    iq_grids_dev: [*]u8 = undefined,

    // Host-USM token embeddings (BF16 or IQ4_XS, 0 MiB VRAM!)
    embed_host: [*]u8 = undefined,
    embed_bytes: usize = 0,
    embed_type: gguf.GgmlType = .bf16,

    // Trunk norms & unembed (Tier 1 VRAM)
    embed_norm: [*]u8 = undefined,
    output_norm: [*]u8 = undefined,
    output_res_q: [*]u8 = undefined,
    unembed: DevMat = .{},

    layers: [N_PHYS]LayerWeights = @splat(.{}),
    dflash: ?DflashWeights = null,

    elastic_pages_total: usize = 0,
    tier1_vram_mib: f64 = 0.0,
    once_resident_count: usize = 0,
    /// Lowest Elastic page index a ONCE layer may occupy. 0 lets ONCE use the
    /// KV reserve too; KV demotes ONCE layers on demand instead of reserving.
    once_pack_floor: usize = 0,
    kv_reserved_pages: usize = 0,
    once_vram_gen: u64 = 1,
    once_page_end: [mp.ELASTIC_PAGE_COUNT]usize = @splat(0),

    pub fn hasDraft(self: *const Model) bool {
        return self.dflash != null;
    }

    pub fn draftName(self: *const Model) []const u8 {
        return if (self.dflash != null) "DFlash 2" else "none";
    }

    pub fn load(
        alloc: std.mem.Allocator,
        io: std.Io,
        driver: *ze.ZeDriver,
        pool: *mp.MemPool,
        main_path: []const u8,
        draft_path: ?[]const u8,
    ) !Model {
        var self = Model{
            .alloc = alloc,
            .io = io,
            .driver = driver,
            .pool = pool,
            .main_file = try gguf.GgufFile.open(io, alloc, main_path),
        };
        errdefer self.deinit();

        try self.main_file.validateTypes();
        if (self.draft_file) |*df| try df.validateTypes();
        try self.uploadCore(&self.main_file);

        if (draft_path) |dp| {
            if (gguf.GgufFile.open(io, alloc, dp)) |df| {
                try df.validateTypes();
                self.draft_file = df;
                const draft_start = self.tier1_allocs.items.len;
                self.dflash = try self.uploadDflash(&self.draft_file.?);
                for (self.tier1_allocs.items[draft_start..]) |weight| {
                    try self.driver.makeMemoryResident(weight.ptr, weight.bytes);
                }
            } else |err| switch (err) {
                error.FileNotFound => std.debug.print("[zeink] Draft model missing at {s}\n", .{dp}),
                else => return err,
            }
        }

        self.tier1_vram_mib = pool.vramAllocatedMiB();
        return self;
    }

    /// Claim the remaining budget after the selected drafter and engine have
    /// allocated their permanent buffers.
    pub fn initElastic(self: *Model, kv_pages: usize) !void {
        self.elastic_pages_total = try self.pool.initElasticPool(mp.ELASTIC_PAGE_COUNT);
        self.kv_reserved_pages = @min(kv_pages, self.elastic_pages_total);
        try self.packOnceLayersElastic();
    }

    pub fn deinit(self: *Model) void {
        // Evict any elastic ONCE pages & free pinned cold ONCE Host-USM buffers cleanly
        for (0..N_PHYS) |il| {
            if (!self.layers[il].is_core and self.layers[il].resident_vram) {
                self.evictOnceLayer(il);
            }
            if (self.layers[il].cold_pinned_buf) |p| {
                self.pool.freeHostPinned(p, self.layers[il].cold_pinned_bytes);
                self.layers[il].cold_pinned_buf = null;
            }
        }
        if (self.embed_bytes > 0) {
            self.pool.freeHostPinned(self.embed_host, self.embed_bytes);
            self.embed_bytes = 0;
        }
        for (self.tier1_allocs.items) |rec| {
            self.pool.freeDevice(rec.ptr, rec.bytes);
        }
        self.tier1_allocs.deinit(self.alloc);
        if (self.draft_file) |*df| df.close();
        self.main_file.close();
    }

    fn allocTier1(self: *Model, bytes: usize) ![*]u8 {
        const p = try self.pool.allocDevice(bytes, 64);
        errdefer self.pool.freeDevice(p, bytes);
        try self.tier1_allocs.append(self.alloc, .{ .ptr = p, .bytes = bytes });
        return p;
    }

    fn uploadRaw(self: *Model, src: []const u8) ![*]u8 {
        const p = try self.allocTier1(src.len);
        try self.driver.copySync(p, src.ptr, src.len);
        return p;
    }

    fn uploadTensorF32(self: *Model, gf: *const gguf.GgufFile, name: []const u8) ![*]u8 {
        const ti = gf.getTensor(name) orelse {
            std.debug.print("[zeink] missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = gf.tensorSlice(ti);
        if (ti.ggml_type == .f32) {
            return self.uploadRaw(raw);
        }
        const cols: usize = @intCast(ti.cols());
        const rows: usize = @intCast(ti.rows());
        const n_elem: usize = cols * rows;
        const tmp = try self.alloc.alloc(f32, n_elem);
        defer self.alloc.free(tmp);
        const rb: usize = @intCast(ti.ggml_type.rowBytes(cols));
        for (0..rows) |r| {
            qc.dequantRowScalar(ti.ggml_type, raw[r * rb ..][0..rb], tmp[r * cols ..][0..cols]);
        }
        return self.uploadRaw(std.mem.sliceAsBytes(tmp));
    }

    fn uploadMat(self: *Model, gf: *const gguf.GgufFile, name: []const u8) !DevMat {
        const ti = gf.getTensor(name) orelse {
            std.debug.print("[zeink] missing matrix: {s}\n", .{name});
            return error.MissingTensor;
        };
        const raw = gf.tensorSlice(ti);
        const cols: usize = @intCast(ti.cols());
        const rows: usize = @intCast(ti.rows());
        const rb = ti.ggml_type.rowBytes(cols);
        if (ti.ggml_type == .q8p) {
            if (ti.n_dims != 2 or rows % 32 != 0 or cols % 32 != 0 or rb == 0)
                return error.InvalidPackedMatrixShape;
            return .{
                .ptr = try self.uploadRaw(raw),
                .ggml_type = .q8_0,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .row_bytes = rb,
                .bytes = raw.len,
                .draft_packed_q8 = true,
                .q8p_prefill = true,
            };
        }
        // Pack dense Q8_0 matrices (rows%32==0, cols%256==0) into 32-row-tiled 1088B blocks
        // (64B scales + 1024B int8 weights) for 100%-coalesced zero-unpack Xe2 XMX INT8 DPAS!
        if (ti.ggml_type == .q8_0 and rows >= 64 and (rows % 32) == 0 and (cols % 256) == 0) {
            const nb: usize = cols / 32;
            const rb_u: usize = @intCast(rb);
            const tiles = try self.alloc.alloc(u8, raw.len);
            defer self.alloc.free(tiles);
            for (0..rows / 32) |tile| {
                const base = tile * 32 * rb_u;
                for (0..nb) |block| {
                    const dst = tiles[base + block * 1088 ..][0..1088];
                    for (0..32) |row| {
                        const src = raw[base + row * rb_u + block * 34 ..][0..34];
                        @memcpy(dst[row * 2 ..][0..2], src[0..2]);
                        @memcpy(dst[64 + row * 32 ..][0..32], src[2..34]);
                    }
                }
            }
            const p = try self.uploadRaw(tiles);
            return .{
                .ptr = p,
                .ggml_type = ti.ggml_type,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .row_bytes = rb,
                .bytes = raw.len,
                .draft_packed_q8 = true,
            };
        }
        const p = try self.uploadRaw(raw);
        return .{
            .ptr = p,
            .ggml_type = ti.ggml_type,
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .row_bytes = rb,
            .bytes = raw.len,
        };
    }

    fn dflashTensorAny(gf: *const gguf.GgufFile, name: []const u8, dims: []const u64) !gguf.TensorInfo {
        const info = gf.getTensor(name) orelse return error.MissingDflashTensor;
        if (info.n_dims != dims.len or !std.mem.eql(u64, info.dims[0..dims.len], dims)) return error.InvalidDflashTensor;
        return info;
    }

    fn dflashTensor(gf: *const gguf.GgufFile, name: []const u8, dtype: gguf.GgmlType, dims: []const u64) !gguf.TensorInfo {
        const info = gf.getTensor(name) orelse return error.MissingDflashTensor;
        if (info.ggml_type != dtype or info.n_dims != dims.len or
            !std.mem.eql(u64, info.dims[0..dims.len], dims)) return error.InvalidDflashTensor;
        return info;
    }

    fn dflashMat(self: *Model, gf: *const gguf.GgufFile, name: []const u8, cols: u64, rows: u64, pack_q8: bool) !DevMat {
        // Standard GGUF Q6_K drafter tensor (type 14, 210 B / 256 weights).
        // Upload raw and dispatch through the proven Q6_K DP4A / XMX kernels.
        if (gf.getTensor(name)) |probe| {
            if (probe.ggml_type == .q6_k and probe.n_dims == 2 and probe.dims[0] == cols and probe.dims[1] == rows) {
                const raw = gf.tensorSlice(probe);
                const ptr = try self.allocTier1(raw.len);
                try self.driver.copySync(ptr, raw.ptr, raw.len);
                return .{ .ptr = ptr, .ggml_type = .q6_k, .rows = @intCast(rows), .cols = @intCast(cols), .row_bytes = probe.ggml_type.rowBytes(cols), .bytes = raw.len };
            }
        }
        const info = try dflashTensor(gf, name, .q8_0, &.{ cols, rows });
        if (!pack_q8 or rows % 32 != 0) return self.uploadMat(gf, name);
        const raw = gf.tensorSlice(info);
        const nb: usize = @intCast(cols / 32);
        const rb = nb * 34;
        const tiles = try self.alloc.alloc(u8, raw.len);
        defer self.alloc.free(tiles);
        const ptr = try self.allocTier1(raw.len);
        for (0..@as(usize, @intCast(rows / 32))) |tile| {
            const base = tile * 32 * rb;
            for (0..nb) |block| {
                const dst = tiles[base + block * 1088 ..][0..1088];
                for (0..32) |row| {
                    const src = raw[base + row * rb + block * 34 ..][0..34];
                    @memcpy(dst[row * 2 ..][0..2], src[0..2]);
                    @memcpy(dst[64 + row * 32 ..][0..32], src[2..34]);
                }
            }
        }
        try self.driver.copySync(ptr, tiles.ptr, tiles.len);
        return .{ .ptr = ptr, .ggml_type = .q8_0, .rows = @intCast(rows), .cols = @intCast(cols), .row_bytes = rb, .bytes = raw.len, .draft_packed_q8 = true };
    }

    fn dflashF32(self: *Model, gf: *const gguf.GgufFile, name: []const u8, dims: []const u64) ![*]u8 {
        return self.uploadRaw(gf.tensorSlice(try dflashTensor(gf, name, .f32, dims)));
    }

    fn uploadDflash(self: *Model, gf: *const gguf.GgufFile) !DflashWeights {
        if (!std.mem.eql(u8, gf.getStr("general.architecture") orelse "", "dflash") or
            gf.getF32("dflash.rope.freq_base") != 10000 or
            gf.getF32("dflash.attention.layer_norm_rms_epsilon") != 1e-6 or
            gf.getF32("dflash.final_logit_softcapping") != SOFTCAP or
            gf.getBool("dflash.attention.causal") != false or
            gf.getBool("dflash.selector_softcap_after_correction") != true or
            self.unembed.rows < VOCAB_UNPAD or
            (self.unembed.ggml_type != .q5_k and self.unembed.ggml_type != .iq4_xs))
            return error.UnsupportedDflashModel;
        const settings = .{
            .{ "block_count", DFLASH_LAYERS },      .{ "embedding_length", H },
            .{ "feed_forward_length", DFLASH_FFN }, .{ "attention.head_count", DFLASH_HEADS },
            .{ "attention.head_count_kv", NKV },    .{ "attention.key_length", HD },
            .{ "attention.value_length", HD },      .{ "attention.sliding_window", DFLASH_WINDOW },
            .{ "block_size", DFLASH_BLOCK },        .{ "conv_kernel_size", 2 },
            .{ "conv_group_size", 16 },             .{ "selector_rank", DFLASH_RANK },
            .{ "selector_top_k", DFLASH_TOPK },
        };
        inline for (settings) |setting| {
            if (gf.getU32("dflash." ++ setting[0]) != @as(u32, setting[1])) return error.UnsupportedDflashModel;
        }
        if (gf.getU32("tokenizer.ggml.mask_token_id") != DFLASH_MASK) return error.UnsupportedDflashModel;
        var sliding: [DFLASH_LAYERS]bool = undefined;
        if (try gf.readBoolArray("dflash.attention.sliding_window_pattern", &sliding) != sliding.len or
            std.mem.indexOfScalar(bool, &sliding, false) != null) return error.UnsupportedDflashModel;
        var taps: [DRAFT_TAPS.len]i32 = undefined;
        try gf.readI32Array("dflash.target_layers", &taps);
        for (taps, DRAFT_TAPS) |tap, expected| {
            if (tap != expected) return error.UnsupportedDflashModel;
        }
        const projection = 2 * 2 * (H / 16);
        var weights = DflashWeights{
            .layers = undefined,
            .fc = try self.dflashMat(gf, "fc.weight", 4 * H, H, false), // generic XMX path: keep Q8_0
            .ctx_norm = try self.dflashF32(gf, "enc.output_norm.weight", &.{H}),
            .embed_norm = try self.dflashF32(gf, "token_embd_norm.weight", &.{H}),
            .output_norm = try self.dflashF32(gf, "output_norm.weight", &.{H}),
            .selector = try self.dflashMat(gf, "selector_hidden.weight", H, DFLASH_RANK, true),
            .predecessor = "",
            .successor = "",
        };
        {
            const pre = try dflashTensorAny(gf, "selector_predecessor.weight", &.{ DFLASH_RANK, VOCAB_UNPAD });
            weights.predecessor = gf.tensorSlice(pre);
            weights.predecessor_type = pre.ggml_type;
            weights.predecessor_row_bytes = @intCast(pre.ggml_type.rowBytes(DFLASH_RANK));
            const suc = try dflashTensorAny(gf, "selector_successor.weight", &.{ DFLASH_RANK, VOCAB_UNPAD });
            weights.successor = gf.tensorSlice(suc);
            weights.successor_type = suc.ggml_type;
            weights.successor_row_bytes = @intCast(suc.ggml_type.rowBytes(DFLASH_RANK));
        }
        for (&weights.layers, 0..) |*layer, i| {
            var buf: [96]u8 = undefined;
            layer.* = .{
                .attn_norm = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{i}), &.{H}),
                .ffn_norm = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{i}), &.{H}),
                .q_norm = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{i}), &.{HD}),
                .k_norm = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{i}), &.{HD}),
                .attn_conv_base = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_conv_base", .{i}), &.{ H, 2, 2 }),
                .ffn_conv_base = try self.dflashF32(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_conv_base", .{i}), &.{ H, 2, 2 }),
                .attn_conv_proj = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_conv_proj.weight", .{i}), H, projection, true),
                .ffn_conv_proj = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_conv_proj.weight", .{i}), H, projection, true),
                .wq = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{i}), H, DFLASH_HEADS * HD, true),
                .wk = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{i}), H, NKV * HD, false), // generic tap projection: Q8_0
                .wv = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{i}), H, NKV * HD, false), // generic tap projection: Q8_0
                .wo = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{i}), DFLASH_HEADS * HD, H, true),
                .gate = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{i}), H, DFLASH_FFN, true),
                .up = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{i}), H, DFLASH_FFN, true),
                .down = try self.dflashMat(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{i}), DFLASH_FFN, H, true),
            };
        }
        return weights;
    }

    fn uploadCore(self: *Model, gf: *const gguf.GgufFile) !void {
        // 1. IQ codebook tables
        self.iq_grids_dev = try self.uploadRaw(iq.raw_blob[0..iq.TOTAL_BYTES]);

        // 2. Host-USM token embeddings (BF16 or IQ4_XS, 0 MiB VRAM!)
        const te_ti = gf.getTensor("token_embd.weight") orelse return error.MissingTensor;
        if (te_ti.ggml_type != .bf16 and te_ti.ggml_type != .iq4_xs) return error.UnsupportedEmbeddingType;
        const te_raw = gf.tensorSlice(te_ti);
        self.embed_type = te_ti.ggml_type;
        self.embed_bytes = te_raw.len;
        self.embed_host = try self.pool.allocHostPinned(te_raw.len, 4096);
        @memcpy(self.embed_host[0..te_raw.len], te_raw);

        // 3. Trunk norms & Q5_K unembed
        self.embed_norm = try self.uploadTensorF32(gf, "token_embd_norm.weight");
        self.output_norm = try self.uploadTensorF32(gf, "output_norm.weight");
        self.output_res_q = try self.uploadTensorF32(gf, "output_res_query.weight");
        self.unembed = try self.uploadMat(gf, "output.weight");
        try self.driver.makeMemoryResident(self.unembed.ptr, self.unembed.bytes);

        // 4. All 24 physical layers
        var name_buf: [128]u8 = undefined;
        const ctrl_names = [4][]const u8{ "q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl" };
        const rel_tmp = try self.alloc.alloc(f32, DREL * (REL_EXTENT + 1));
        defer self.alloc.free(rel_tmp);

        for (0..N_PHYS) |il| {
            var lw = &self.layers[il];
            lw.is_swa = isSwaPhys(il);
            lw.is_core = (il >= CORE_START and il < CORE_END);

            lw.wq = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{il}));
            lw.wk = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{il}));
            lw.wv = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{il}));
            lw.wr = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_rel.weight", .{il}));
            lw.wgate = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_gate.weight", .{il}));
            lw.wo = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{il}));
            lw.wsink = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_sink_proj.weight", .{il}));
            lw.router_w = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_inp.weight", .{il}));
            lw.router_b = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.exp_probs_b.bias", .{il}));
            lw.ffn_norm = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_norm.weight", .{il}));
            lw.ffn_res_q = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_res_query.weight", .{il}));

            if (il > 0) {
                lw.attn_res_q = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_res_query.weight", .{il}));
            }

            if (lw.is_swa) {
                lw.attn_norm = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{il}));
            } else {
                lw.q_in_norm = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_inp_norm.weight", .{il}));
                lw.k_in_norm = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_inp_norm.weight", .{il}));
                lw.v_in_norm = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v_inp_norm.weight", .{il}));
                lw.wk_dyn = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_conv_proj.weight", .{il}));
                lw.wv_dyn = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v_conv_proj.weight", .{il}));
            }

            lw.q_clip = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_clip.weight", .{il}));
            lw.r_clip = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_rel_clip.weight", .{il}));

            // Store attn_rel_bias.weight in contiguous [1025, d_rel=16] layout (64 B / dist = 1 cache line; row 1024 = 0).
            const rb_ti = gf.getTensor(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_rel_bias.weight", .{il})) orelse return error.MissingTensor;
            const rb_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, gf.tensorSlice(rb_ti)));
            @memset(rel_tmp, 0.0);
            @memcpy(rel_tmp[0 .. REL_EXTENT * DREL], rb_f32[0 .. REL_EXTENT * DREL]);
            lw.rel_pad = try self.uploadRaw(std.mem.sliceAsBytes(rel_tmp));

            // ShortConv4 weights ([C, 4] lag 3..0 in rewrite GGUF layout)
            lw.sc_k = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_conv.weight", .{il}));
            lw.sc_v = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v_conv.weight", .{il}));
            lw.sc_attn = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_post_conv.weight", .{il}));
            lw.sc_mlp = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_post_conv.weight", .{il}));

            // Core cross-pass loop queries & controllers (L6..17)
            if (lw.is_core) {
                lw.loop_msg_q = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.loop_msg_query.weight", .{il}));
                for (0..4) |ci| {
                    lw.ctrl_down[ci] = try self.uploadMat(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.loop_{s}_down.weight", .{ il, ctrl_names[ci] }));
                    lw.ctrl_gain[ci] = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.loop_{s}_gain.weight", .{ il, ctrl_names[ci] }));
                    lw.ctrl_forget[ci] = try self.uploadTensorF32(gf, try std.fmt.bufPrint(&name_buf, "blk.{d}.loop_{s}_forget.weight", .{ il, ctrl_names[ci] }));
                }
            }

            // Routed Experts (128 experts): Core L6..17 pinned 100% in Tier 1 VRAM; ONCE mapped zero-copy from mmap
            const gu_ti = gf.getTensor(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_up_exps.weight", .{il})) orelse return error.MissingTensor;
            const dn_ti = gf.getTensor(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{il})) orelse return error.MissingTensor;
            const gu_raw = gf.tensorSlice(gu_ti);
            const dn_raw = gf.tensorSlice(dn_ti);
            if (gu_ti.ggml_type.packedExpert() and
                (!gu_ti.ggml_type.packedGateUp() or gu_ti.cols() != H or gu_ti.rows() != 2 * I or gu_ti.experts() != N_EXP))
                return error.InvalidPackedExpertShape;
            if (dn_ti.ggml_type.packedExpert() and
                (dn_ti.ggml_type.packedGateUp() or dn_ti.cols() != I or dn_ti.rows() != H or dn_ti.experts() != N_EXP))
                return error.InvalidPackedExpertShape;
            lw.gu_type = gu_ti.ggml_type;
            lw.dn_type = dn_ti.ggml_type;
            if (gf.getTensor(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.scale", .{il}))) |sc_ti| {
                const sc_raw = gf.tensorSlice(sc_ti);
                lw.dn_scale = try self.uploadRaw(sc_raw);
                lw.dn_scale_host = @alignCast(std.mem.bytesAsSlice(f32, sc_raw));
            }
            lw.gu_row_bytes = lw.gu_type.rowBytes(H);
            lw.dn_row_bytes = lw.dn_type.rowBytes(I);
            lw.gu_exp_bytes = gu_raw.len / N_EXP;
            lw.dn_exp_bytes = dn_raw.len / N_EXP;
            lw.gu_total_bytes = gu_raw.len;
            lw.dn_total_bytes = dn_raw.len;
            lw.gu_host = gu_raw.ptr;
            lw.dn_host = dn_raw.ptr;

            if (lw.is_core) {
                lw.gu_vram = try self.uploadRaw(gu_raw);
                lw.dn_vram = try self.uploadRaw(dn_raw);
                lw.resident_vram = true;
            }
        }
    }

    // Keep the compact Prelude layers first, then fit the smaller Coda
    // layers before the large expert banks at 5, 18 and 19.
    const once_order = [_]usize{ 0, 1, 3, 2, 4, 23, 20, 22, 5, 18, 19, 21 };

    fn packOnceLayersElastic(self: *Model) !void {
        for (once_order) |il| {
            const resident = try self.packOnceLayer(il);
            const lw = &self.layers[il];
            // Prelude layers stay mmap-backed until evicted. Coda weights may
            // stream on every request, so keep their canonical copy pinned.
            if (resident and il < CORE_END) continue;
            const gu_aligned = std.mem.alignForward(usize, lw.gu_total_bytes, 64);
            const bytes = gu_aligned + lw.dn_total_bytes;
            const pinned = self.pool.allocHostPinned(bytes, 4096) catch continue;
            @memcpy(pinned[0..lw.gu_total_bytes], lw.gu_host[0..lw.gu_total_bytes]);
            @memcpy(pinned[gu_aligned..][0..lw.dn_total_bytes], lw.dn_host[0..lw.dn_total_bytes]);
            lw.cold_pinned_buf = pinned;
            lw.cold_pinned_bytes = bytes;
            lw.gu_host = pinned;
            lw.dn_host = pinned + gu_aligned;
        }
    }

    pub fn repackOnceLayers(self: *Model) !void {
        for (once_order) |il| {
            if (!self.layers[il].resident_vram) _ = try self.packOnceLayer(il);
        }
    }

    fn packOnceLayer(self: *Model, il: usize) !bool {
        const lw = &self.layers[il];
        const gu_aligned = std.mem.alignForward(usize, lw.gu_total_bytes, 64);
        const bytes = gu_aligned + lw.dn_total_bytes;
        const page_bytes = mp.ELASTIC_PAGE_BYTES;
        for (self.once_pack_floor..self.elastic_pages_total) |start| {
            const page = &self.pool.pages[start];
            const offset = switch (page.owner) {
                .free => 0,
                .once_expert => std.mem.alignForward(usize, self.once_page_end[start], 64),
                else => continue,
            };
            if (offset >= page_bytes) continue;
            const count = (offset + bytes + page_bytes - 1) / page_bytes;
            if (start + count > self.elastic_pages_total) break;
            const base = page.ptr.?;
            for (1..count) |i| {
                const next = &self.pool.pages[start + i];
                if (next.owner != .free or next.ptr != base + i * page_bytes) break;
            } else {
                const ptr = base + offset;
                try self.driver.copySync(ptr, lw.gu_host, lw.gu_total_bytes);
                try self.driver.copySync(ptr + gu_aligned, lw.dn_host, lw.dn_total_bytes);
                self.pool.tick += 1;
                for (0..count) |i| {
                    const allocated = &self.pool.pages[start + i];
                    allocated.owner = .once_expert;
                    allocated.tag = @intCast(il);
                    allocated.lru_tick = self.pool.tick;
                    self.once_page_end[start + i] = @min(page_bytes, offset + bytes - i * page_bytes);
                }
                // A transient prefill arena may have borrowed precisely these
                // pages. Repacking to the same device addresses means every
                // captured Torque kernel argument is still valid, so undo the
                // generation bump from evictOnceLayer and keep the graphs live.
                const same_addr = lw.prev_gu_vram != null and lw.prev_gu_vram.? == ptr;
                if (same_addr and self.once_vram_gen > 0) self.once_vram_gen -= 1;
                lw.prev_gu_vram = null;
                lw.prev_dn_vram = null;
                lw.gu_vram = ptr;
                lw.dn_vram = ptr + gu_aligned;
                lw.elastic_start_page = @intCast(start);
                lw.elastic_page_count = @intCast(count);
                lw.elastic_byte_offset = offset;
                lw.resident_vram = true;
                self.once_resident_count += 1;
                if (!same_addr) self.once_vram_gen += 1;
                return true;
            }
        }
        return false;
    }

    fn findContiguousFreePages(self: *const Model, from_idx: usize, need: usize, prefer_high_pages: bool) ?usize {
        if (need == 0 or from_idx + need > self.elastic_pages_total) return null;
        var run_start: usize = from_idx;
        var run_len: usize = 0;
        var highest: ?usize = null;
        for (from_idx..self.elastic_pages_total) |i| {
            const p_opt = self.pool.pages[i].ptr;
            if (p_opt != null and self.pool.pages[i].owner == .free) {
                if (run_len > 0) {
                    const prev_ptr = @intFromPtr(self.pool.pages[i - 1].ptr.?);
                    if (@intFromPtr(p_opt.?) != prev_ptr + mp.ELASTIC_PAGE_BYTES) {
                        run_start = i;
                        run_len = 0;
                    }
                } else {
                    run_start = i;
                }
                run_len += 1;
                if (run_len >= need) {
                    if (!prefer_high_pages) return run_start;
                    highest = i + 1 - need;
                }
            } else {
                run_start = i + 1;
                run_len = 0;
            }
        }
        return highest;
    }

    pub const ContigElasticRun = struct {
        start: usize,
        count: usize,
        ptr: [*]u8,
        bytes: usize,
    };

    /// Borrow `need` physically contiguous 16-MiB Elastic Pages for ephemeral Prefill or Vision arenas.
    /// Automatically evicts lowest-priority Coda ONCE layers in O(1) (0 ms copy!) until a contiguous run fits.
    pub fn borrowContiguousElasticPages(self: *Model, need: usize, owner: mp.PageOwner, tag: u32) ?ContigElasticRun {
        while (true) {
            if (self.borrowFreeContiguousPages(need, owner, tag)) |run| return run;
            if (!self.evictOneOnceLayerForElastic()) return null;
        }
    }

    pub fn borrowFreeContiguousPages(self: *Model, need: usize, owner: mp.PageOwner, tag: u32) ?ContigElasticRun {
        const start = self.findContiguousFreePages(0, need, owner == .prefill_ephemeral) orelse return null;
        self.pool.tick += 1;
        for (self.pool.pages[start..][0..need]) |*page| {
            page.owner = owner;
            page.tag = tag;
            page.lru_tick = self.pool.tick;
        }
        return .{
            .start = start,
            .count = need,
            .ptr = self.pool.pages[start].ptr.?,
            .bytes = need * mp.ELASTIC_PAGE_BYTES,
        };
    }

    pub fn releaseContiguousElasticPages(self: *Model, start: usize, count: usize) void {
        for (0..count) |k| {
            self.pool.releaseElasticPage(start + k);
        }
    }

    /// O(1) 0-ms copy eviction of an ONCE layer back to canonical mmap/CPU so Global KV or Vision can claim its pages!
    pub fn evictOnceLayer(self: *Model, il: usize) void {
        var lw = &self.layers[il];
        if (lw.is_core or !lw.resident_vram) return;
        lw.prev_gu_vram = lw.gu_vram;
        lw.prev_dn_vram = lw.dn_vram;
        lw.resident_vram = false;
        const page_bytes = mp.ELASTIC_PAGE_BYTES;
        for (0..lw.elastic_page_count) |k| {
            const page: usize = @as(usize, lw.elastic_start_page) + k;
            var end_in_page: usize = 0;
            for (&self.layers) |other| {
                if (other.is_core or !other.resident_vram or page < other.elastic_start_page) continue;
                const i = page - other.elastic_start_page;
                if (i >= other.elastic_page_count) continue;
                const bytes = std.mem.alignForward(usize, other.gu_total_bytes, 64) + other.dn_total_bytes;
                end_in_page = @max(end_in_page, @min(page_bytes, other.elastic_byte_offset + bytes - i * page_bytes));
            }
            self.once_page_end[page] = end_in_page;
            if (end_in_page == 0) self.pool.releaseElasticPage(page);
        }
        lw.gu_vram = null;
        lw.dn_vram = null;
        lw.elastic_start_page = 0;
        lw.elastic_page_count = 0;
        lw.elastic_byte_offset = 0;
        if (self.once_resident_count > 0) self.once_resident_count -= 1;
        self.once_vram_gen += 1;
    }

    /// Evict the lowest-priority (highest index Coda first) resident ONCE layer to free elastic pages in O(1).
    pub fn evictOneOnceLayerForElastic(self: *Model) bool {
        const evict_order = [_]usize{ 21, 22, 20, 23, 19, 18, 5, 4, 2, 3, 1, 0 };
        for (evict_order) |il| {
            if (self.layers[il].resident_vram and !self.layers[il].is_core) {
                self.evictOnceLayer(il);
                return true;
            }
        }
        return false;
    }

    pub fn acquireFreeElasticPage(self: *Model, owner: mp.PageOwner, tag: u32, start: usize, end: usize) ?usize {
        for (start..end) |i| {
            if (self.pool.pages[i].ptr != null and self.pool.pages[i].owner == .free) {
                self.pool.tick += 1;
                self.pool.pages[i].owner = owner;
                self.pool.pages[i].tag = tag;
                self.pool.pages[i].lru_tick = self.pool.tick;
                return i;
            }
        }
        return null;
    }

    pub fn countColdOnceLayers(self: *const Model) usize {
        var c: usize = 0;
        for (0..N_PHYS) |il| {
            if (!self.layers[il].is_core and !self.layers[il].resident_vram) c += 1;
        }
        return c;
    }
};
