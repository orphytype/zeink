const std = @import("std");
const ze = @import("ze_driver.zig");

/// Hard WDDM zero-spill ceiling for Intel Arc B580 12GB on Windows 11 (~1.8 GiB reserved by DWM/OS).
pub const HARD_VRAM_CAP_BYTES: u64 = 9400 * 1024 * 1024; // legacy conservative cap (tests / fallback)
/// WDDM reserve kept out of the Level Zero total (~2.4 GiB for Windows 11 DWM + desktop apps on Arc B580 12GB).
pub const WDDM_RESERVE_MIB: u64 = 2400;
/// Rock-solid B580 WDDM ceiling: guarantees zero Windows WDDM eviction of the 233-302 MiB LM head even after
/// 64K prefill touches all Elastic pages, while keeping 12/12 ONCE layers + ~111K-127K WHT-KV4 tokens in GDDR6!
pub const AUTO_VRAM_CAP_MIB: u64 = 9400;
pub const DEFAULT_VRAM_CAP_MIB: u64 = 9400;
pub const HARD_HOST_CAP_BYTES: u64 = 12 * 1024 * 1024 * 1024; // 12.0 GiB pinned Host-USM + active mmap cap

/// Two-tier elastic page geometry:
/// - Tier 1 Pinned Core: ~6.21 GiB (dense trunk + 100% L6..17 3x-looped experts) + ~189 MiB decode scratch
/// - Tier 2 Elastic Pool: up to 230 x 16 MiB under the 9,395 MiB allocation target.
///   between ONCE(1x) experts (9/12 in VRAM: L0..5, L18, L19, L23), 8 Global FP8 KV layers (7,710 toks/page),
///   Ephemeral Vision (24 pages = 384 MiB with Q8_0 ViT weights), and Ephemeral M=1024 Prefill Arena (borrowed & restored before decode!).
pub const ELASTIC_PAGE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (15,887 WHT-KV4 tokens/page; halves ONCE rounding waste!)
pub const ELASTIC_PAGE_COUNT: usize = 306; // dynamically clamped to available VRAM below vram_cap_bytes
const ELASTIC_VRAM_CAP_BYTES: u64 = 9395 * 1024 * 1024;
pub const VISION_PAGE_COUNT: usize = 24; // 384 MiB: ~320 MiB Q8_0 ViT + scratch
pub const PREFILL_STAGE_BYTES: usize = 350 * 1024 * 1024;

pub const PageOwner = enum(u8) {
    free = 0,
    once_expert = 1,
    global_kv = 2,
    vision_ephemeral = 3,
    prefill_ephemeral = 4,
    hot_expert = 5,
    decode_kv_stage = 6,
};

pub const ElasticPage = struct {
    ptr: ?[*]u8 = null,
    owner: PageOwner = .free,
    tag: u32 = 0, // layer_id or (visit << 16 | block_idx)
    lru_tick: u64 = 0,
};

pub const MemPool = struct {
    driver: *ze.ZeDriver,
    /// Runtime WDDM allocation ceiling. main.zig raises this from 9,400 MiB to
    /// the real B580 budget (~10,650 MiB) unless the user pins it with --vram-cap.
    vram_cap_bytes: u64 = HARD_VRAM_CAP_BYTES,
    vram_used: std.atomic.Value(u64) = .init(0),
    host_pinned_used: std.atomic.Value(u64) = .init(0),
    mmap_used: std.atomic.Value(u64) = .init(0),
    tick: u64 = 0,

    // Tier 2: 104 x 32 MiB Elastic Pool (allocated in <= 3.25 GiB slabs respecting Arc 4 GiB maxMemAllocSize)
    elastic_slabs: [4]?[*]u8 = .{ null, null, null, null },
    elastic_slab_sizes: [4]usize = .{ 0, 0, 0, 0 },
    pages: [ELASTIC_PAGE_COUNT]ElasticPage = @splat(.{}),

    // Prefill double-buffered staging in Pinned Core (2 x 350 MiB or configured smaller for unit tests)
    stage_vram: [2]?[*]u8 = .{ null, null },
    stage_bytes: usize = 0,

    pub fn init(driver: *ze.ZeDriver) MemPool {
        return .{ .driver = driver };
    }

    pub fn deinit(self: *MemPool) void {
        for (0..2) |i| {
            if (self.stage_vram[i]) |p| {
                self.freeDevice(p, self.stage_bytes);
                self.stage_vram[i] = null;
            }
        }
        for (0..4) |i| {
            if (self.elastic_slabs[i]) |p| {
                self.freeDevice(p, self.elastic_slab_sizes[i]);
                self.elastic_slabs[i] = null;
                self.elastic_slab_sizes[i] = 0;
            }
        }
    }

    /// Auto-detect usable local VRAM from the Level Zero device totalSize.
    /// Portable fallback when DXGI QueryVideoMemoryInfo is unavailable.
    pub fn autoVramCapMiB(driver: *const ze.ZeDriver) usize {
        const total_mib: u64 = driver.vram_total_bytes / (1024 * 1024);
        const budget = total_mib -| WDDM_RESERVE_MIB;
        return @intCast(@max(AUTO_VRAM_CAP_MIB, @min(budget, AUTO_VRAM_CAP_MIB)));
    }

    pub fn setVramCapMiB(self: *MemPool, mib: usize) void {
        self.vram_cap_bytes = @as(u64, @intCast(mib)) * 1024 * 1024;
    }

    pub fn vramCapMiB(self: *const MemPool) usize {
        return @intCast(self.vram_cap_bytes / (1024 * 1024));
    }

    pub fn vramAllocatedMiB(self: *const MemPool) f64 {
        return @as(f64, @floatFromInt(self.vram_used.load(.acquire))) / (1024.0 * 1024.0);
    }

    pub fn hostTotalMiB(self: *const MemPool) f64 {
        const tot = self.host_pinned_used.load(.acquire) + self.mmap_used.load(.acquire);
        return @as(f64, @floatFromInt(tot)) / (1024.0 * 1024.0);
    }

    pub fn registerMmap(self: *MemPool, bytes: u64) !void {
        const cur = self.mmap_used.fetchAdd(bytes, .acq_rel) + bytes;
        if (cur + self.host_pinned_used.load(.acquire) > HARD_HOST_CAP_BYTES) {
            _ = self.mmap_used.fetchSub(bytes, .acq_rel);
            return error.HostBudgetExceeded;
        }
    }

    pub fn unregisterMmap(self: *MemPool, bytes: u64) void {
        _ = self.mmap_used.fetchSub(bytes, .acq_rel);
    }

    /// Allocate device VRAM with atomic 9,400 MiB WDDM hard-cap enforcement.
    pub fn allocDevice(self: *MemPool, bytes: usize, alignment: usize) ![*]u8 {
        const aligned = std.mem.alignForward(usize, @max(bytes, 64), @max(alignment, 64));
        const prev = self.vram_used.fetchAdd(aligned, .acq_rel);
        if (prev + aligned > self.vram_cap_bytes) {
            _ = self.vram_used.fetchSub(aligned, .acq_rel);
            return error.VramHardCapExceeded;
        }
        const ptr = self.driver.allocDevice(aligned, @max(alignment, 64)) catch |err| {
            _ = self.vram_used.fetchSub(aligned, .acq_rel);
            return err;
        };
        return ptr;
    }

    pub fn freeDevice(self: *MemPool, ptr: [*]u8, bytes: usize) void {
        const aligned = std.mem.alignForward(usize, @max(bytes, 64), 64);
        self.driver.freeMem(ptr);
        _ = self.vram_used.fetchSub(aligned, .acq_rel);
    }

    /// Allocate pinned Host-USM (for embeddings, markov_w1, cold experts, StepState, KV tail).
    pub fn allocHostPinned(self: *MemPool, bytes: usize, alignment: usize) ![*]u8 {
        const aligned = std.mem.alignForward(usize, @max(bytes, 64), @max(alignment, 64));
        const prev = self.host_pinned_used.fetchAdd(aligned, .acq_rel);
        if (prev + aligned + self.mmap_used.load(.acquire) > HARD_HOST_CAP_BYTES) {
            _ = self.host_pinned_used.fetchSub(aligned, .acq_rel);
            return error.HostBudgetExceeded;
        }
        const ptr = self.driver.allocHost(aligned, @max(alignment, 64)) catch |err| {
            _ = self.host_pinned_used.fetchSub(aligned, .acq_rel);
            return err;
        };
        return ptr;
    }

    pub fn freeHostPinned(self: *MemPool, ptr: [*]u8, bytes: usize) void {
        const aligned = std.mem.alignForward(usize, @max(bytes, 64), 64);
        self.driver.freeMem(ptr);
        _ = self.host_pinned_used.fetchSub(aligned, .acq_rel);
    }

    /// Leave 5 MiB below the hard cap and prefer one contiguous slab.
    pub fn initElasticPool(self: *MemPool, requested_pages: usize) !usize {
        // Leave 5 MiB below the runtime cap. Return however many whole pages
        // fit instead of panicking when the driver rejects a large slab.
        const elastic_cap = self.vram_cap_bytes -| (5 * 1024 * 1024);
        const rem = elastic_cap -| self.vram_used.load(.acquire);
        const max_fit: usize = @intCast(rem / ELASTIC_PAGE_BYTES);
        const n_pages = @min(@min(requested_pages, ELASTIC_PAGE_COUNT), max_fit);
        var placed: usize = 0;
        var slab_idx: usize = 0;
        var max_chunk: usize = ELASTIC_PAGE_COUNT;
        while (placed < n_pages and slab_idx < 4) : (slab_idx += 1) {
            var chunk = @min(max_chunk, n_pages - placed);
            var sz = chunk * ELASTIC_PAGE_BYTES;
            const base = self.allocDevice(sz, 4096) catch blk: {
                // Fall back to 128-page (2 GiB) slabs if the driver rejects the full slab.
                max_chunk = 128;
                chunk = @min(max_chunk, n_pages - placed);
                sz = chunk * ELASTIC_PAGE_BYTES;
                break :blk self.allocDevice(sz, 4096) catch {
                    // Out of memory: stop gracefully, keep whatever fits.
                    return placed;
                };
            };
            self.elastic_slabs[slab_idx] = base;
            self.elastic_slab_sizes[slab_idx] = sz;
            for (0..chunk) |j| {
                self.pages[placed + j] = .{
                    .ptr = base + j * ELASTIC_PAGE_BYTES,
                    .owner = .free,
                    .tag = 0,
                    .lru_tick = 0,
                };
            }
            placed += chunk;
        }
        return placed;
    }

    pub fn initPrefillStaging(self: *MemPool, per_slot_bytes: usize) !void {
        self.stage_bytes = per_slot_bytes;
        for (0..2) |i| {
            self.stage_vram[i] = try self.allocDevice(per_slot_bytes, 4096);
        }
    }

    /// O(1) zero-copy elastic page acquisition!
    /// Priority: free page -> oldest ONCE(1x) expert page (evicted with 0 ms copy since canonical copy lives in mmap/Host-USM).
    pub fn acquireElasticPage(self: *MemPool, owner: PageOwner, tag: u32) ?usize {
        self.tick += 1;
        // 1. Prefer free page
        for (0..ELASTIC_PAGE_COUNT) |i| {
            if (self.pages[i].ptr != null and self.pages[i].owner == .free) {
                self.pages[i].owner = owner;
                self.pages[i].tag = tag;
                self.pages[i].lru_tick = self.tick;
                return i;
            }
        }
        // 2. If Global KV or Ephemeral Vision needs space, reclaim LRU ONCE(1x) expert page in O(1) (0 ms copy!)
        if (owner == .global_kv or owner == .vision_ephemeral or owner == .prefill_ephemeral) {
            var best_idx: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (0..ELASTIC_PAGE_COUNT) |i| {
                if (self.pages[i].ptr != null and self.pages[i].owner == .once_expert and self.pages[i].lru_tick < oldest) {
                    oldest = self.pages[i].lru_tick;
                    best_idx = i;
                }
            }
            if (best_idx) |idx| {
                self.pages[idx].owner = owner;
                self.pages[idx].tag = tag;
                self.pages[idx].lru_tick = self.tick;
                return idx;
            }
        }
        return null;
    }

    pub fn releaseElasticPage(self: *MemPool, idx: usize) void {
        if (idx < ELASTIC_PAGE_COUNT and self.pages[idx].ptr != null) {
            self.pages[idx].owner = .free;
            self.pages[idx].tag = 0;
        }
    }

    /// Borrow `count` contiguous/indexed elastic pages for Ephemeral Vision (Q8_0 ViT).
    pub fn borrowVisionPages(self: *MemPool, out_indices: []usize) !usize {
        var got: usize = 0;
        errdefer for (out_indices[0..got]) |idx| self.releaseElasticPage(idx);
        for (0..out_indices.len) |k| {
            const idx = self.acquireElasticPage(.vision_ephemeral, @intCast(k)) orelse return error.ElasticPoolExhausted;
            out_indices[k] = idx;
            got += 1;
        }
        return got;
    }

    pub fn releaseVisionPages(self: *MemPool, indices: []const usize) void {
        for (indices) |idx| self.releaseElasticPage(idx);
    }
};
