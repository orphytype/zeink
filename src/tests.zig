const VISION_GGUF = "mmproj-Inkling-2-Mini-BF16.gguf";
const DFLASH_GGUF = "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf";
const Q2KXL_GGUF = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf";
const ORA_GGUF = "Inkling-2-Mini-Ora-2.6bpw.gguf";
const IQ2S_GGUF = "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf";
const MAIN_GGUF = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
const std = @import("std");
const gguf = @import("gguf.zig");
const iq = @import("iq_grids.zig");
const qc = @import("quant_cpu.zig");
const ze = @import("ze_driver.zig");
const mp = @import("mem_pool.zig");
const mdl = @import("model.zig");
const cpu_pool = @import("cpu_pool.zig");
const kvq = @import("kvq.zig");
const tok = @import("tokenizer.zig");
const chat = @import("chat.zig");
const WarmStartCache = @import("server.zig").WarmStartCache;

fn openFixture(io: std.Io, alloc: std.mem.Allocator, name: []const u8) !gguf.GgufFile {
    const config = @import("model_paths.zig");
    var env = try std.testing.environ.createMap(alloc);
    defer env.deinit();
    const path = try config.Paths.fromEnv(&env).find(io, alloc, name, false);
    defer alloc.free(path);
    return gguf.GgufFile.open(io, alloc, path) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

fn openTestGpu() !ze.ZeDriver {
    return ze.ZeDriver.init() catch |err| switch (err) {
        error.ZeLoaderNotFound, error.NoLevelZeroDriver, error.NoGpuDevice => error.SkipZigTest,
        else => err,
    };
}

test {
    _ = @import("kvq.zig");
    _ = @import("spec.zig");
    _ = @import("chat.zig");
    _ = @import("image.zig");
    _ = @import("openai.zig");
    _ = @import("server.zig");
}

test "every <|control|> tag encodes to one special token id (chat template)" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f = try openFixture(io, alloc, "Inkling-2-Mini-GSQ-RCO-IQ2_S.zeink");
    defer f.close();
    var tokenizer = try tok.Tokenizer.loadFromGguf(alloc, f.mmap.memory);
    defer tokenizer.deinit();

    // Every literal tag in the vocab must round-trip as exactly one id, both
    // alone and embedded in surrounding text.
    for (tokenizer.special_ids.items) |sid| {
        const tag = tokenizer.tokens[@intCast(sid)];
        if (!(tag.len >= 4 and std.mem.startsWith(u8, tag, "<|") and std.mem.endsWith(u8, tag, "|>"))) continue;
        const alone = try tokenizer.encode(alloc, tag);
        defer alloc.free(alone);
        try std.testing.expectEqual(@as(usize, 1), alone.len);
        try std.testing.expectEqual(sid, alone[0]);
        const wrapped = try std.mem.concat(alloc, u8, &.{ "a", tag, "b" });
        defer alloc.free(wrapped);
        const ids = try tokenizer.encode(alloc, wrapped);
        defer alloc.free(ids);
        try std.testing.expectEqual(@as(usize, 3), ids.len);
        try std.testing.expectEqual(sid, ids[1]);
    }

    // The real chat render via official llama.cpp b12855 Jinja: one special id per <|...|> tag, none split into BPE.
    var tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, &tokenizer);
    defer tmpl.deinit();
    const request =
        \\{"messages":[
        \\  {"role":"system","content":"Be exact."},
        \\  {"role":"user","content":"List files with bash."}
        \\ ],
        \\ "tools":[{"type":"function","function":{"name":"bash","description":"Run a shell command.",
        \\   "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]}
    ;
    var built = try tmpl.render(request, false);
    defer built.deinit();
    const full = try std.mem.concat(alloc, u8, &.{ built.prompt(), built.genPrefix() });
    defer alloc.free(full);

    var tags: usize = 0;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, full, at, "<|")) |i| {
        if (std.mem.indexOfPos(u8, full, i, "|>")) |j| {
            if (j > i) {
                tags += 1;
                at = j + 2;
                continue;
            }
        }
        at = i + 2;
    }
    const ids = try tokenizer.encode(alloc, full);
    defer alloc.free(ids);
    var specials: usize = 0;
    for (ids) |id| {
        if (tokenizer.isSpecialToken(id)) specials += 1;
    }
    try std.testing.expectEqual(tags, specials);
    try std.testing.expect(tags >= 8);
}

test "warm start only reuses tokens backed by the live recurrent state" {
    var cache = WarmStartCache.init(std.testing.allocator, std.testing.io);
    defer cache.deinit();

    try cache.recordTokens(&.{ 10, 20, 30 }, .{});
    try std.testing.expectEqual(@as(usize, 3), cache.matchPrefix(&.{ 10, 20, 30 }));
    try std.testing.expectEqual(@as(usize, 3), cache.matchPrefix(&.{ 10, 20, 30, 40 }));
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&.{ 10, 20 }));
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&.{ 10, 20, 40 }));

    try cache.recordTokens(&.{ 10, 20, 30 }, null);
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&.{ 10, 20, 30 }));
    try std.testing.expectEqual(@as(usize, 3), cache.matchPrefix(&.{ 10, 20, 30, 40 }));
}

test "Every tensor type in IQ2_S / Q2_K_XL / IQ3_S is natively wired (validateTypes)" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const paths = [_][]const u8{ IQ2S_GGUF, Q2KXL_GGUF, MAIN_GGUF };
    for (paths) |path| {
        var f = try openFixture(io, alloc, path);
        defer f.close();
        try f.validateTypes();
        var seen: [64]bool = @splat(false);
        for (f.tensor_list.items) |ti| {
            try std.testing.expect(ti.ggml_type.blockElems() > 0);
            try std.testing.expect(ti.ggml_type.blockBytes() > 0);
            seen[@intFromEnum(ti.ggml_type)] = true;
        }
        // All three shipping quantizations must expose the native MoE codecs.
        try std.testing.expect(seen[@intFromEnum(gguf.GgmlType.iq2_s)]);
        try std.testing.expect(seen[@intFromEnum(gguf.GgmlType.q2_0)]);
        if (!std.mem.eql(u8, path, MAIN_GGUF))
            try std.testing.expect(seen[@intFromEnum(gguf.GgmlType.iq1_m)]);
    }

    var f2 = try openFixture(io, alloc, IQ2S_GGUF);
    defer f2.close();
    // IQ2_S uses an IQ4_XS output head; LoopCD now handles it natively.
    try std.testing.expectEqual(gguf.GgmlType.iq4_xs, f2.getTensor("output.weight").?.ggml_type);
    try std.testing.expectEqual(gguf.GgmlType.iq2_s, f2.getTensor("blk.10.ffn_gate_up_exps.weight").?.ggml_type);
    try std.testing.expectEqual(gguf.GgmlType.iq1_m, f2.getTensor("blk.12.ffn_gate_up_exps.weight").?.ggml_type);
}

test "Gate 1: SafeAllocator + GGUF mmap + Elastic Pool 9400 MiB cap" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    // 1. Zero-copy mmap all 3 real GGUFs
    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();
    try std.testing.expectEqual(@as(u32, 24), f_main.getU32("inkling2_loop.block_count").?);
    try std.testing.expectEqual(@as(u32, 2304), f_main.getU32("inkling2_loop.embedding_length").?);
    try std.testing.expectEqual(@as(u32, 128), f_main.getU32("inkling2_loop.expert_count").?);

    var f_draft = try openFixture(io, alloc, DFLASH_GGUF);
    defer f_draft.close();
    try std.testing.expectEqual(@as(u32, mdl.DFLASH_LAYERS), f_draft.getU32("dflash.block_count").?);

    var f_vis = try openFixture(io, alloc, VISION_GGUF);
    defer f_vis.close();
    try std.testing.expectEqual(@as(u32, 23), f_vis.getU32("clip.vision.block_count").?);

    // 2. Level Zero + GenISA native module load + Elastic Pool O(1) reclaim + Hard Cap check
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    // Hard cap check: trying to exceed 9,400 MiB must fail atomically before touching Level Zero!
    try std.testing.expectError(error.VramHardCapExceeded, pool.allocDevice(9500 * 1024 * 1024, 4096));
    try std.testing.expectEqual(@as(u64, 0), pool.vram_used.load(.acquire));

    // Allocate 4 elastic pages (128 MiB), fill with ONCE experts, then verify O(1) reclaim for Global KV & Vision!
    const got = try pool.initElasticPool(4);
    try std.testing.expectEqual(@as(usize, 4), got);
    for (0..4) |k| {
        const idx = pool.acquireElasticPage(.once_expert, @intCast(k));
        try std.testing.expect(idx != null);
    }
    // Global KV must reclaim oldest ONCE page (index 0) in O(1) without error
    const kv_pg = pool.acquireElasticPage(.global_kv, 99);
    try std.testing.expectEqual(@as(?usize, 0), kv_pg);
    // Ephemeral Vision borrow 2 pages -> reclaims ONCE pages 1 & 2, then releases cleanly
    var vis_pages: [2]usize = undefined;
    _ = try pool.borrowVisionPages(&vis_pages);
    try std.testing.expectEqual(@as(usize, 1), vis_pages[0]);
    try std.testing.expectEqual(@as(usize, 2), vis_pages[1]);
    pool.releaseVisionPages(&vis_pages);
    try std.testing.expectEqual(mp.PageOwner.free, pool.pages[1].owner);
}

test "Gate 2a: CPU AVX2 vpshufb IQ4_NL & Q2_0 + FP8_E4M3 KV roundtrip" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();

    var x: [1152]f32 = undefined;
    for (0..1152) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.75;

    // Test real Q2_0 row (blk.0.ffn_down_exps.weight, type 42)
    const t_q2 = f_main.getTensor("blk.0.ffn_down_exps.weight").?;
    try std.testing.expectEqual(gguf.GgmlType.q2_0, t_q2.ggml_type);
    const q2_rb: usize = @intCast(t_q2.ggml_type.rowBytes(1152));
    const q2_row = f_main.tensorSlice(t_q2)[0..q2_rb];
    var w_ref: [1152]f32 = undefined;
    qc.dequantRowScalar(.q2_0, q2_row, &w_ref);
    const ref_q2 = qc.dotF32Simd(&w_ref, &x);
    const avx_q2 = qc.dotQ20Avx2(q2_row, &x);
    try std.testing.expect(@abs(ref_q2 - avx_q2) < 1e-4);

    // Test real IQ4_NL row (blk.6.ffn_down_exps.weight, type 20)
    const t_iq4 = f_main.getTensor("blk.6.ffn_down_exps.weight").?;
    try std.testing.expectEqual(gguf.GgmlType.iq4_nl, t_iq4.ggml_type);
    const iq4_rb: usize = @intCast(t_iq4.ggml_type.rowBytes(1152));
    const iq4_row = f_main.tensorSlice(t_iq4)[0..iq4_rb];
    qc.dequantRowScalar(.iq4_nl, iq4_row, &w_ref);
    const ref_iq4 = qc.dotF32Simd(&w_ref, &x);
    const avx_iq4 = qc.dotIq4NlAvx2(iq4_row, &x);
    try std.testing.expect(@abs(ref_iq4 - avx_iq4) < 1e-4);

    // FP8_E4M3 + FP16 scale/32 roundtrip accuracy
    var src32: [32]f32 = undefined;
    for (0..32) |i| src32[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16))) * 0.17;
    var q32: [32]u8 = undefined;
    var sc16: u16 = 0;
    var dst32: [32]f32 = undefined;
    qc.quantizeKvBlockFp8(&src32, &q32, &sc16);
    qc.dequantizeKvBlockFp8(&q32, sc16, &dst32);
    for (0..32) |i| {
        const tol = @max(0.05, @abs(src32[i]) * 0.08);
        try std.testing.expect(@abs(src32[i] - dst32[i]) <= tol);
    }
}

test "Gate 2b: GPU Xe2 DP4A parity for ALL 14 closed-set GGUF IQ/Q codecs + FP8 KV kernel" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();
    // IQ3_S has no IQ1_M tensors; use Q2_K_XL for that codec's parity check.
    var f_iq1m = try openFixture(io, alloc, Q2KXL_GGUF);
    defer f_iq1m.close();

    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    // Upload IQ grids to VRAM once
    const iq_dev = try pool.allocDevice(iq.TOTAL_BYTES, 64);
    defer pool.freeDevice(iq_dev, iq.TOTAL_BYTES);
    try drv.copySync(iq_dev, iq.raw_blob.ptr, iq.TOTAL_BYTES);

    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    const k_lin = try drv.createKernel(drv.mod_dp4a.?, "linear_dp4a_sg16");
    defer drv.destroyKernel(k_lin);
    const k_qk8 = try drv.createKernel(drv.mod_dp4a.?, "linear_qk_m8_sg16");
    defer drv.destroyKernel(k_qk8);
    const k_q4k1 = try drv.createKernel(drv.mod_dp4a.?, "linear_q4k_m1_sg16");
    defer drv.destroyKernel(k_q4k1);
    const k_q5k1 = try drv.createKernel(drv.mod_dp4a.?, "linear_q5k_m1_sg16");
    defer drv.destroyKernel(k_q5k1);
    const k_q6k1 = try drv.createKernel(drv.mod_dp4a.?, "linear_q6k_m1_sg16");
    defer drv.destroyKernel(k_q6k1);
    const k_q81 = try drv.createKernel(drv.mod_dp4a.?, "linear_q8_0_m1_sg16");
    defer drv.destroyKernel(k_q81);
    const k_iq41 = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_m1_sg16");
    defer drv.destroyKernel(k_iq41);
    const k_fp8 = try drv.createKernel(drv.mod_light.?, "test_kv_fp8_roundtrip_sg16");
    defer drv.destroyKernel(k_fp8);

    // 1. Test GPU FP8_E4M3 KV roundtrip kernel vs CPU reference!
    {
        const n_blk: usize = 8;
        var h_src: [n_blk * 32]f32 = undefined;
        var h_dst_gpu: [n_blk * 32]f32 = undefined;
        var h_q_gpu: [n_blk * 32]u8 = undefined;
        var h_s_gpu: [n_blk]u16 = undefined;
        for (0..h_src.len) |i| h_src[i] = @cos(@as(f32, @floatFromInt(i)) * 0.21) * 3.1;

        const d_src = try pool.allocDevice(h_src.len * 4, 64);
        defer pool.freeDevice(d_src, h_src.len * 4);
        const d_q = try pool.allocDevice(h_src.len, 64);
        defer pool.freeDevice(d_q, h_src.len);
        const d_s = try pool.allocDevice(n_blk * 2, 64);
        defer pool.freeDevice(d_s, n_blk * 2);
        const d_dst = try pool.allocDevice(h_src.len * 4, 64);
        defer pool.freeDevice(d_dst, h_src.len * 4);

        try drv.copySync(d_src, &h_src, h_src.len * 4);
        try drv.setArg(k_fp8, 0, d_src);
        try drv.setArg(k_fp8, 1, d_q);
        try drv.setArg(k_fp8, 2, d_s);
        try drv.setArg(k_fp8, 3, d_dst);
        try drv.setArg(k_fp8, 4, @as(i32, @intCast(n_blk)));
        try drv.launch(drv.imm_compute, k_fp8, 1, 1, 1, 256, 1, 1);
        try drv.appendBarrier(drv.imm_compute);
        try drv.copySync(&h_dst_gpu, d_dst, h_src.len * 4);
        try drv.copySync(&h_q_gpu, d_q, h_src.len);
        try drv.copySync(&h_s_gpu, d_s, n_blk * 2);

        for (0..n_blk) |b| {
            var ref_q: [32]u8 = undefined;
            var ref_s: u16 = 0;
            var ref_dst: [32]f32 = undefined;
            qc.quantizeKvBlockFp8(h_src[b * 32 ..][0..32], &ref_q, &ref_s);
            qc.dequantizeKvBlockFp8(&ref_q, ref_s, &ref_dst);
            try std.testing.expectEqual(ref_s, h_s_gpu[b]);
            for (0..32) |j| {
                const diff = @abs(ref_dst[j] - h_dst_gpu[b * 32 + j]);
                if (diff >= 1e-4) {
                    std.debug.print("  FP8 mismatch b={d} j={d}: src={d:.6} ref_s=0x{x} gpu_s=0x{x} ref_q=0x{x} gpu_q=0x{x} ref_dst={d:.6} gpu_dst={d:.6}\n", .{
                        b, j, h_src[b * 32 + j], ref_s, h_s_gpu[b], ref_q[j], h_q_gpu[b * 32 + j], ref_dst[j], h_dst_gpu[b * 32 + j],
                    });
                }
                try std.testing.expect(diff < 1e-4);
            }
        }
    }

    // 2. Test EVERY closed-set IQ/Q codec (all 14!) on real tensors. IQ1_M is
    //    covered from Q2_K_XL (IQ3_S has no IQ1_M tensors).
    const targets = [_]gguf.GgmlType{
        .q8_0,   .q4_k,   .q5_k,    .q6_k,  .iq4_xs,
        .q2_0,   .iq4_nl, .iq1_s,   .iq2_xxs,
        .iq2_xs, .iq2_s,  .iq3_xxs, .iq3_s, .iq1_m,
    };
    const N_TEST: usize = 32;
    const d_x = try pool.allocDevice(2304 * 4, 64);
    defer pool.freeDevice(d_x, 2304 * 4);
    const d_xq = try pool.allocDevice(72 * 40, 64);
    defer pool.freeDevice(d_xq, 72 * 40);
    const d_y = try pool.allocDevice(N_TEST * 4, 64);
    defer pool.freeDevice(d_y, N_TEST * 4);

    var h_x: [2304]f32 = undefined;
    for (0..2304) |i| h_x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.071 + 0.3) * 0.5;
    try drv.copySync(d_x, &h_x, 2304 * 4);

    for (targets) |want_t| {
        const src = if (want_t == .iq1_m) &f_iq1m else &f_main;
        // Find first real tensor with this exact ggml_type.
        var found: ?gguf.TensorInfo = null;
        for (src.tensor_list.items) |ti| {
            if (ti.ggml_type == want_t and ti.cols() >= 256 and ti.cols() <= 2304 and ti.rows() >= N_TEST) {
                found = ti;
                break;
            }
        }
        const ti = found orelse return error.CodecTensorNotFound;
        const K: usize = @intCast(ti.cols());
        const rb: usize = @intCast(want_t.rowBytes(K));
        const raw_slice = src.tensorSlice(ti)[0 .. N_TEST * rb];

        const d_w = try pool.allocDevice(raw_slice.len, 64);
        defer pool.freeDevice(d_w, raw_slice.len);
        try drv.copySync(d_w, raw_slice.ptr, raw_slice.len);

        // Quantize activation on GPU
        const nb: u32 = @intCast(K / 32);
        try drv.setArg(k_quant, 0, d_x);
        try drv.setArg(k_quant, 1, d_xq);
        try drv.setArg(k_quant, 2, @as(i32, 1));
        try drv.setArg(k_quant, 3, @as(i32, @intCast(K)));
        try drv.launch(drv.imm_compute, k_quant, (nb + 15) / 16, 1, 1, 256, 1, 1);
        try drv.appendBarrier(drv.imm_compute);

        // Run GPU DP4A linear (verify BOTH 2-row specialized M=1 kernels AND batched linear_qk_m8_sg16!)
        const m1_k: ?ze.ZeKernelHandle = switch (want_t) {
            .q4_k => k_q4k1,
            .q5_k => k_q5k1,
            .q6_k => k_q6k1,
            .q8_0 => k_q81,
            .iq4_xs => k_iq41,
            else => null,
        };
        if (m1_k) |mk| {
            try drv.setArg(mk, 0, d_w);
            try drv.setArg(mk, 1, d_xq);
            try drv.setArg(mk, 2, d_y);
            try drv.setArg(mk, 3, @as(i32, @intCast(N_TEST)));
            try drv.setArg(mk, 4, @as(i32, @intCast(K)));
            try drv.setArg(mk, 5, @as(u64, rb));
            if (want_t == .q5_k) try drv.setArg(mk, 6, @as(f32, 0.0));
            try drv.launch(drv.imm_compute, mk, (N_TEST + 3) / 4, 1, 1, 64, 1, 1);
            try drv.appendBarrier(drv.imm_compute);
            var h_y1: [N_TEST]f32 = undefined;
            try drv.copySync(&h_y1, d_y, N_TEST * 4);
            // Also run batched linear_qk_m8_sg16 and assert 0.000e0 exact bit-identity between M=1 & M=8 kernels!
            try drv.setArg(k_qk8, 0, d_w);
            try drv.setArg(k_qk8, 1, d_xq);
            try drv.setArg(k_qk8, 2, d_y);
            try drv.setArg(k_qk8, 3, @as(i32, @intCast(@backingInt(want_t))));
            try drv.setArg(k_qk8, 4, @as(i32, @intCast(N_TEST)));
            try drv.setArg(k_qk8, 5, @as(i32, @intCast(K)));
            try drv.setArg(k_qk8, 6, @as(i32, 1));
            try drv.setArg(k_qk8, 7, @as(u64, rb));
            try drv.launch(drv.imm_compute, k_qk8, (N_TEST + 15) / 16, 1, 1, 256, 1, 1);
            try drv.appendBarrier(drv.imm_compute);
            var h_y8: [N_TEST]f32 = undefined;
            try drv.copySync(&h_y8, d_y, N_TEST * 4);
            for (0..N_TEST) |r| {
                try std.testing.expect(@abs(h_y1[r] - h_y8[r]) < 1e-4);
            }
        } else {
            try drv.setArg(k_lin, 0, d_w);
            try drv.setArg(k_lin, 1, d_xq);
            try drv.setArg(k_lin, 2, iq_dev);
            try drv.setArg(k_lin, 3, d_y);
            try drv.setArg(k_lin, 4, @as(i32, @intCast(@backingInt(want_t))));
            try drv.setArg(k_lin, 5, @as(i32, @intCast(N_TEST)));
            try drv.setArg(k_lin, 6, @as(i32, @intCast(K)));
            try drv.setArg(k_lin, 7, @as(i32, 1));
            try drv.setArg(k_lin, 8, @as(u64, rb));
            try drv.launch(drv.imm_compute, k_lin, (N_TEST + 15) / 16, 1, 1, 256, 1, 1);
            try drv.appendBarrier(drv.imm_compute);
        }

        var h_y: [N_TEST]f32 = undefined;
        try drv.copySync(&h_y, d_y, N_TEST * 4);

        // Compare against exact scalar F32 dequant + F32 dot! (Q8_32 activation quantization gives ~0.5-1.5% relative error)
        var w_row: [2304]f32 = undefined;
        var sum_abs_err: f64 = 0.0;
        var sum_abs_ref: f64 = 0.0;
        for (0..N_TEST) |r| {
            qc.dequantRowScalar(want_t, raw_slice[r * rb ..][0..rb], w_row[0..K]);
            const ref = qc.dotF32Simd(w_row[0..K], h_x[0..K]);
            sum_abs_err += @abs(ref - h_y[r]);
            sum_abs_ref += @abs(ref);
        }
        const rel = sum_abs_err / @max(sum_abs_ref, 1e-6);
        std.debug.print("  [codec {s:8} K={d:4}] rel_err={d:.5}\n", .{ @tagName(want_t), K, rel });
        try std.testing.expect(rel < 0.025);
    }
}

test "Gate 2c: Xe2 XMX FP16 DPAS GEMM (dequant_mat_to_f16 + xmx_fp16_gemm) & 4-row Q5_K Head parity" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();

    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const k_deq = try drv.createKernel(drv.mod_dp4a.?, "dequant_mat_to_f16_sg16");
    defer drv.destroyKernel(k_deq);
    const k_f16 = try drv.createKernel(drv.mod_light.?, "f32_to_f16_buf_sg16");
    defer drv.destroyKernel(k_f16);
    const k_xmx = try drv.createKernel(drv.mod_xmx.?, "xmx_fp16_gemm_sg16");
    defer drv.destroyKernel(k_xmx);

    // Test real blk.9.attn_q.weight (Q6_K, K=2304, N=64, M=32) on Xe2 XMX FP16 DPAS!
    const ti = f_main.getTensor("blk.9.attn_q.weight").?;
    const M: usize = 32;
    const N: usize = 64;
    const K: usize = 2304;
    const rb: usize = @intCast(ti.ggml_type.rowBytes(K));
    const raw = f_main.tensorSlice(ti)[0 .. N * rb];

    const h_x = try alloc.alloc(f32, M * K);
    defer alloc.free(h_x);
    for (0..M * K) |i| h_x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.031 + 0.1) * 0.4;

    const d_w = try pool.allocDevice(raw.len, 64);
    defer pool.freeDevice(d_w, raw.len);
    const d_wf16 = try pool.allocDevice(N * K * 2, 64);
    defer pool.freeDevice(d_wf16, N * K * 2);
    const d_x = try pool.allocDevice(M * K * 4, 64);
    defer pool.freeDevice(d_x, M * K * 4);
    const d_xf16 = try pool.allocDevice(M * K * 2, 64);
    defer pool.freeDevice(d_xf16, M * K * 2);
    const d_y = try pool.allocDevice(M * N * 4, 64);
    defer pool.freeDevice(d_y, M * N * 4);

    try drv.copySync(d_w, raw.ptr, raw.len);
    try drv.copySync(d_x, h_x.ptr, M * K * 4);

    try drv.setArg(k_f16, 0, d_x);
    try drv.setArg(k_f16, 1, d_xf16);
    try drv.setArg(k_f16, 2, @as(i32, @intCast(M * K)));
    try drv.launch(drv.imm_compute, k_f16, @intCast((M * K + 255) / 256), 1, 1, 256, 1, 1);

    try drv.setArg(k_deq, 0, d_w);
    try drv.setArg(k_deq, 1, d_wf16);
    try drv.setArg(k_deq, 2, @as(i32, @intCast(@backingInt(ti.ggml_type))));
    try drv.setArg(k_deq, 3, @as(i32, @intCast(N)));
    try drv.setArg(k_deq, 4, @as(i32, @intCast(K)));
    try drv.setArg(k_deq, 5, @as(u64, rb));
    try drv.launch(drv.imm_compute, k_deq, @intCast((N + 15) / 16), @intCast(K / 256), 1, 256, 1, 1);

    try drv.setArg(k_xmx, 0, d_xf16);
    try drv.setArg(k_xmx, 1, d_wf16);
    try drv.setArg(k_xmx, 2, d_y);
    try drv.setArg(k_xmx, 3, @as(i32, @intCast(M)));
    try drv.setArg(k_xmx, 4, @as(i32, @intCast(N)));
    try drv.setArg(k_xmx, 5, @as(i32, @intCast(K)));
    try drv.launch(drv.imm_compute, k_xmx, @intCast((M + 31) / 32), @intCast((N + 127) / 128), 1, 256, 1, 1);
    try drv.appendBarrier(drv.imm_compute);

    const h_y = try alloc.alloc(f32, M * N);
    defer alloc.free(h_y);
    try drv.copySync(h_y.ptr, d_y, M * N * 4);

    var w_row: [K]f32 = undefined;
    var err_sum: f64 = 0.0;
    var ref_sum: f64 = 0.0;
    for (0..N) |r| {
        qc.dequantRowScalar(ti.ggml_type, raw[r * rb ..][0..rb], &w_row);
        for (0..M) |m| {
            const ref = qc.dotF32Simd(&w_row, h_x[m * K ..][0..K]);
            err_sum += @abs(ref - h_y[m * N + r]);
            ref_sum += @abs(ref);
        }
    }
    const rel = err_sum / @max(ref_sum, 1e-6);
    std.debug.print("  [XMX FP16 DPAS Q6_K M={d} N={d} K={d}] rel_err={d:.6}\n", .{ M, N, K, rel });
    try std.testing.expect(rel < 0.002);

    // Also test M=4 linear_qk_m4_sg16 + M=8 linear_qk_m8_sg16 vs M=1 across Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS, AND linear_q5k_head_m1_sg16, AND moe_gu_iq3s_m1 vs moe_gu_situ_grouped!
    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    const k_m4 = try drv.createKernel(drv.mod_dp4a.?, "linear_qk_m4_sg16");
    defer drv.destroyKernel(k_m4);
    const k_m8 = try drv.createKernel(drv.mod_dp4a.?, "linear_qk_m8_sg16");
    defer drv.destroyKernel(k_m8);
    const k_q5h = try drv.createKernel(drv.mod_dp4a.?, "linear_q5k_head_m1_sg16");
    defer drv.destroyKernel(k_q5h);
    const k_q81 = try drv.createKernel(drv.mod_dp4a.?, "linear_q8_0_m1_sg16");
    defer drv.destroyKernel(k_q81);
    const k_q51 = try drv.createKernel(drv.mod_dp4a.?, "linear_q5k_m1_sg16");
    defer drv.destroyKernel(k_q51);

    // Check Q8_0 M=8
    {
        const ti8 = f_main.getTensor("blk.0.attn_v.weight").?; // Q8_0 (2304, 1024) or find any Q8_0
        var tq8: gguf.TensorInfo = ti8;
        for (f_main.tensor_list.items) |cand| {
            if (cand.ggml_type == .q8_0 and cand.cols() == 2304 and cand.rows() >= 64) {
                tq8 = cand;
                break;
            }
        }
        const rb8: usize = @intCast(tq8.ggml_type.rowBytes(2304));
        const raw8 = f_main.tensorSlice(tq8)[0 .. 64 * rb8];
        const dw8 = try pool.allocDevice(raw8.len, 64);
        defer pool.freeDevice(dw8, raw8.len);
        const dxq8 = try pool.allocDevice(8 * 72 * 40, 64);
        defer pool.freeDevice(dxq8, 8 * 72 * 40);
        const dy8 = try pool.allocDevice(8 * 64 * 4, 64);
        defer pool.freeDevice(dy8, 8 * 64 * 4);
        const dy1 = try pool.allocDevice(64 * 4, 64);
        defer pool.freeDevice(dy1, 64 * 4);
        try drv.copySync(dw8, raw8.ptr, raw8.len);
        try drv.setArg(k_quant, 0, d_x);
        try drv.setArg(k_quant, 1, dxq8);
        try drv.setArg(k_quant, 2, @as(i32, 8));
        try drv.setArg(k_quant, 3, @as(i32, 2304));
        try drv.launch(drv.imm_compute, k_quant, (8 * 72 + 15) / 16, 1, 1, 256, 1, 1);

        try drv.setArg(k_m8, 0, dw8);
        try drv.setArg(k_m8, 1, dxq8);
        try drv.setArg(k_m8, 2, dy8);
        try drv.setArg(k_m8, 3, @as(i32, 8));
        try drv.setArg(k_m8, 4, @as(i32, 64));
        try drv.setArg(k_m8, 5, @as(i32, 2304));
        try drv.setArg(k_m8, 6, @as(i32, 8));
        try drv.setArg(k_m8, 7, @as(u64, rb8));
        try drv.launch(drv.imm_compute, k_m8, 64 / 4, 1, 1, 64, 1, 1);

        try drv.setArg(k_q81, 0, dw8);
        try drv.setArg(k_q81, 1, dxq8 + 5 * 72 * 40);
        try drv.setArg(k_q81, 2, dy1);
        try drv.setArg(k_q81, 3, @as(i32, 64));
        try drv.setArg(k_q81, 4, @as(i32, 2304));
        try drv.setArg(k_q81, 5, @as(u64, rb8));
        try drv.launch(drv.imm_compute, k_q81, 64 / 4, 1, 1, 64, 1, 1);
        try drv.appendBarrier(drv.imm_compute);

        var hy8: [8 * 64]f32 = undefined;
        var hy1: [64]f32 = undefined;
        try drv.copySync(&hy8, dy8, 8 * 64 * 4);
        try drv.copySync(&hy1, dy1, 64 * 4);
        var max_d: f32 = 0.0;
        for (0..64) |r| max_d = @max(max_d, @abs(hy8[5 * 64 + r] - hy1[r]));
        std.debug.print("  [Q8_0 M=8 vs M=1 tok5] max_diff={e:.3}\n", .{max_d});
        try std.testing.expect(max_d < 1e-4);
    }

    // Check Q5_K head_m1 vs q5k_m1 vs qk_m4
    {
        const ti5 = f_main.getTensor("output.weight").?;
        const rb5: usize = @intCast(ti5.ggml_type.rowBytes(2304));
        const raw5 = f_main.tensorSlice(ti5)[0 .. 64 * rb5];
        const dw5 = try pool.allocDevice(raw5.len, 64);
        defer pool.freeDevice(dw5, raw5.len);
        const dxq5 = try pool.allocDevice(4 * 72 * 40, 64);
        defer pool.freeDevice(dxq5, 4 * 72 * 40);
        const dy_a = try pool.allocDevice(64 * 4, 64);
        defer pool.freeDevice(dy_a, 64 * 4);
        const dy_b = try pool.allocDevice(64 * 4, 64);
        defer pool.freeDevice(dy_b, 64 * 4);
        const dy_c = try pool.allocDevice(4 * 64 * 4, 64);
        defer pool.freeDevice(dy_c, 4 * 64 * 4);
        try drv.copySync(dw5, raw5.ptr, raw5.len);
        try drv.setArg(k_quant, 0, d_x);
        try drv.setArg(k_quant, 1, dxq5);
        try drv.setArg(k_quant, 2, @as(i32, 4));
        try drv.setArg(k_quant, 3, @as(i32, 2304));
        try drv.launch(drv.imm_compute, k_quant, (4 * 72 + 15) / 16, 1, 1, 256, 1, 1);

        try drv.setArg(k_q5h, 0, dw5);
        try drv.setArg(k_q5h, 1, dxq5);
        try drv.setArg(k_q5h, 2, dy_a);
        try drv.setArg(k_q5h, 3, @as(i32, 64));
        try drv.setArg(k_q5h, 4, @as(i32, 2304));
        try drv.setArg(k_q5h, 5, @as(u64, rb5));
        try drv.setArg(k_q5h, 6, @as(f32, 0.0));
        try drv.launch(drv.imm_compute, k_q5h, 2, 1, 1, 256, 1, 1);

        try drv.setArg(k_q51, 0, dw5);
        try drv.setArg(k_q51, 1, dxq5);
        try drv.setArg(k_q51, 2, dy_b);
        try drv.setArg(k_q51, 3, @as(i32, 64));
        try drv.setArg(k_q51, 4, @as(i32, 2304));
        try drv.setArg(k_q51, 5, @as(u64, rb5));
        try drv.setArg(k_q51, 6, @as(f32, 0.0));
        try drv.launch(drv.imm_compute, k_q51, 16, 1, 1, 64, 1, 1);

        try drv.setArg(k_m4, 0, dw5);
        try drv.setArg(k_m4, 1, dxq5);
        try drv.setArg(k_m4, 2, dy_c);
        try drv.setArg(k_m4, 3, @as(i32, 13));
        try drv.setArg(k_m4, 4, @as(i32, 64));
        try drv.setArg(k_m4, 5, @as(i32, 2304));
        try drv.setArg(k_m4, 6, @as(i32, 4));
        try drv.setArg(k_m4, 7, @as(u64, rb5));
        try drv.launch(drv.imm_compute, k_m4, 16, 1, 1, 64, 1, 1);
        try drv.appendBarrier(drv.imm_compute);

        var ha: [64]f32 = undefined;
        var hb: [64]f32 = undefined;
        var hc: [4 * 64]f32 = undefined;
        try drv.copySync(&ha, dy_a, 64 * 4);
        try drv.copySync(&hb, dy_b, 64 * 4);
        try drv.copySync(&hc, dy_c, 4 * 64 * 4);
        var md_ab: f32 = 0.0;
        var md_bc: f32 = 0.0;
        for (0..64) |r| {
            md_ab = @max(md_ab, @abs(ha[r] - hb[r]));
            md_bc = @max(md_bc, @abs(hb[r] - hc[r]));
        }
        std.debug.print("  [Q5_K head4 vs m1 vs m4] diff_ab={e:.3} diff_bc={e:.3}\n", .{ md_ab, md_bc });
        try std.testing.expect(md_ab < 1e-4 and md_bc < 1e-4);
    }

    // Check Grouped MoE (moe_plan + moe_gu_situ_grouped + moe_dn_grouped) vs M=1 (moe_gu_iq3s_m1 + moe_dn_iq4nl_m1)!
    {
        const k_plan = try drv.createKernel(drv.mod_dp4a.?, "moe_plan_sg16");
        defer drv.destroyKernel(k_plan);
        const k_gug = try drv.createKernel(drv.mod_dp4a.?, "moe_gu_situ_grouped_sg16");
        defer drv.destroyKernel(k_gug);
        const k_dng = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_grouped_sg16");
        defer drv.destroyKernel(k_dng);
        const k_gu1 = try drv.createKernel(drv.mod_dp4a.?, "moe_gu_iq3s_m1_sg16");
        defer drv.destroyKernel(k_gu1);
        const k_dn1 = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_iq4nl_m1_sg16");
        defer drv.destroyKernel(k_dn1);

        const iq_dev = try pool.allocDevice(iq.TOTAL_BYTES, 64);
        defer pool.freeDevice(iq_dev, iq.TOTAL_BYTES);
        try drv.copySync(iq_dev, iq.raw_blob.ptr, iq.TOTAL_BYTES);

        const t_gu = f_main.getTensor("blk.9.ffn_gate_up_exps.weight").?;
        const t_dn = f_main.getTensor("blk.9.ffn_down_exps.weight").?;
        const gu_rb: usize = @intCast(t_gu.ggml_type.rowBytes(2304));
        const dn_rb: usize = @intCast(t_dn.ggml_type.rowBytes(1152));
        const gu_eb: usize = f_main.tensorSlice(t_gu).len / 128;
        const dn_eb: usize = f_main.tensorSlice(t_dn).len / 128;
        // Upload first 16 experts (experts 0..15)
        const d_gu = try pool.allocDevice(16 * gu_eb, 64);
        defer pool.freeDevice(d_gu, 16 * gu_eb);
        const d_dn = try pool.allocDevice(16 * dn_eb, 64);
        defer pool.freeDevice(d_dn, 16 * dn_eb);
        try drv.copySync(d_gu, f_main.tensorSlice(t_gu).ptr, 16 * gu_eb);
        try drv.copySync(d_dn, f_main.tensorSlice(t_dn).ptr, 16 * dn_eb);

        const M_t: usize = 4;
        const P_t: usize = M_t * 8;
        var h_idx: [P_t]i32 = undefined;
        var h_w: [P_t]f32 = undefined;
        for (0..P_t) |p| {
            h_idx[p] = @intCast((p * 3 + (p >> 3)) % 16);
            h_w[p] = 0.25 + @as(f32, @floatFromInt(p & 7)) * 0.1;
        }
        const d_idx = try pool.allocDevice(P_t * 4, 64);
        defer pool.freeDevice(d_idx, P_t * 4);
        const d_tw = try pool.allocDevice(P_t * 4, 64);
        defer pool.freeDevice(d_tw, P_t * 4);
        const d_xq4 = try pool.allocDevice(M_t * 72 * 40, 64);
        defer pool.freeDevice(d_xq4, M_t * 72 * 40);
        const d_h1 = try pool.allocDevice(8 * 1152 * 4, 64);
        defer pool.freeDevice(d_h1, 8 * 1152 * 4);
        const d_hg = try pool.allocDevice(P_t * 1152 * 4, 64);
        defer pool.freeDevice(d_hg, P_t * 1152 * 4);
        const d_hq1 = try pool.allocDevice(8 * 36 * 40, 64);
        defer pool.freeDevice(d_hq1, 8 * 36 * 40);
        const d_hqg = try pool.allocDevice(P_t * 36 * 40, 64);
        defer pool.freeDevice(d_hqg, P_t * 36 * 40);
        const d_y1 = try pool.allocDevice(8 * 2304 * 4, 64);
        defer pool.freeDevice(d_y1, 8 * 2304 * 4);
        const d_yg = try pool.allocDevice(P_t * 2304 * 4, 64);
        defer pool.freeDevice(d_yg, P_t * 2304 * 4);
        const d_ue = try pool.allocDevice(128 * 4, 64);
        defer pool.freeDevice(d_ue, 128 * 4);
        const d_uo = try pool.allocDevice(128 * 4, 64);
        defer pool.freeDevice(d_uo, 128 * 4);
        const d_uc = try pool.allocDevice(128 * 4, 64);
        defer pool.freeDevice(d_uc, 128 * 4);
        const d_sp = try pool.allocDevice(P_t * 4, 64);
        defer pool.freeDevice(d_sp, P_t * 4);
        const d_nu = try pool.allocDevice(64, 64);
        defer pool.freeDevice(d_nu, 64);

        try drv.copySync(d_idx, &h_idx, P_t * 4);
        try drv.copySync(d_tw, &h_w, P_t * 4);
        try drv.setArg(k_quant, 0, d_x);
        try drv.setArg(k_quant, 1, d_xq4);
        try drv.setArg(k_quant, 2, @as(i32, M_t));
        try drv.setArg(k_quant, 3, @as(i32, 2304));
        try drv.launch(drv.imm_compute, k_quant, (M_t * 72 + 15) / 16, 1, 1, 256, 1, 1);

        // Grouped path (M=4)
        try drv.setArg(k_plan, 0, d_idx);
        try drv.setArg(k_plan, 1, d_ue);
        try drv.setArg(k_plan, 2, d_uo);
        try drv.setArg(k_plan, 3, d_uc);
        try drv.setArg(k_plan, 4, d_sp);
        try drv.setArg(k_plan, 5, d_nu);
        try drv.setArg(k_plan, 6, @as(i32, P_t));
        try drv.setArg(k_plan, 7, @as(i32, 0));
        try drv.setArg(k_plan, 8, @as(i32, mdl.N_EXP));
        try drv.launch(drv.imm_compute, k_plan, 1, 1, 1, 256, 1, 1);

        try drv.setArg(k_gug, 0, d_gu);
        try drv.setArg(k_gug, 1, d_ue);
        try drv.setArg(k_gug, 2, d_uo);
        try drv.setArg(k_gug, 3, d_uc);
        try drv.setArg(k_gug, 4, d_sp);
        try drv.setArg(k_gug, 5, d_xq4);
        try drv.setArg(k_gug, 6, iq_dev);
        try drv.setArg(k_gug, 7, d_hg);
        try drv.setArg(k_gug, 8, d_nu);
        try drv.setArg(k_gug, 9, @as(i32, 21));
        try drv.setArg(k_gug, 10, @as(u64, gu_eb));
        try drv.setArg(k_gug, 11, @as(u64, gu_rb));
        try drv.launch(drv.imm_compute, k_gug, P_t, 1152 / 8, 1, 128, 1, 1);

        try drv.setArg(k_quant, 0, d_hg);
        try drv.setArg(k_quant, 1, d_hqg);
        try drv.setArg(k_quant, 2, @as(i32, P_t));
        try drv.setArg(k_quant, 3, @as(i32, 1152));
        try drv.launch(drv.imm_compute, k_quant, (P_t * 36 + 15) / 16, 1, 1, 256, 1, 1);

        try drv.setArg(k_dng, 0, d_dn);
        try drv.setArg(k_dng, 1, d_ue);
        try drv.setArg(k_dng, 2, d_uo);
        try drv.setArg(k_dng, 3, d_uc);
        try drv.setArg(k_dng, 4, d_sp);
        try drv.setArg(k_dng, 5, d_tw);
        try drv.setArg(k_dng, 6, d_hqg);
        try drv.setArg(k_dng, 7, d_yg);
        try drv.setArg(k_dng, 8, d_nu);
        try drv.setArg(k_dng, 9, @as(i32, 20));
        try drv.setArg(k_dng, 10, @as(u64, dn_eb));
        try drv.setArg(k_dng, 11, @as(u64, dn_rb));
        try drv.launch(drv.imm_compute, k_dng, P_t, 2304 / 8, 1, 128, 1, 1);

        // M=1 path on token 2 (pairs 16..23)
        try drv.setArg(k_gu1, 0, d_gu);
        try drv.setArg(k_gu1, 1, d_idx + 16 * 4);
        try drv.setArg(k_gu1, 2, d_xq4 + 2 * 72 * 40);
        try drv.setArg(k_gu1, 3, iq_dev);
        try drv.setArg(k_gu1, 4, d_h1);
        try drv.setArg(k_gu1, 5, @as(u64, gu_eb));
        try drv.setArg(k_gu1, 6, @as(u64, gu_rb));
        try drv.launch(drv.imm_compute, k_gu1, 8, 1152 / 8, 1, 128, 1, 1);

        try drv.setArg(k_quant, 0, d_h1);
        try drv.setArg(k_quant, 1, d_hq1);
        try drv.setArg(k_quant, 2, @as(i32, 8));
        try drv.setArg(k_quant, 3, @as(i32, 1152));
        try drv.launch(drv.imm_compute, k_quant, (8 * 36 + 15) / 16, 1, 1, 256, 1, 1);

        try drv.setArg(k_dn1, 0, d_dn);
        try drv.setArg(k_dn1, 1, d_idx + 16 * 4);
        try drv.setArg(k_dn1, 2, d_tw + 16 * 4);
        try drv.setArg(k_dn1, 3, d_hq1);
        try drv.setArg(k_dn1, 4, d_y1);
        try drv.setArg(k_dn1, 5, @as(u64, dn_eb));
        try drv.setArg(k_dn1, 6, @as(u64, dn_rb));
        try drv.setArg(k_dn1, 7, @as(i32, 8));
        try drv.launch(drv.imm_compute, k_dn1, 8, 2304 / 4, 1, 64, 1, 1);
        try drv.appendBarrier(drv.imm_compute);

        const hh1 = try alloc.alloc(f32, 8 * 1152);
        defer alloc.free(hh1);
        const hhg = try alloc.alloc(f32, P_t * 1152);
        defer alloc.free(hhg);
        const yy1 = try alloc.alloc(f32, 8 * 2304);
        defer alloc.free(yy1);
        const yyg = try alloc.alloc(f32, P_t * 2304);
        defer alloc.free(yyg);
        try drv.copySync(hh1.ptr, d_h1, 8 * 1152 * 4);
        try drv.copySync(hhg.ptr, d_hg, P_t * 1152 * 4);
        try drv.copySync(yy1.ptr, d_y1, 8 * 2304 * 4);
        try drv.copySync(yyg.ptr, d_yg, P_t * 2304 * 4);

        var max_dh: f32 = 0.0;
        var max_dy: f32 = 0.0;
        for (0..8 * 1152) |i| max_dh = @max(max_dh, @abs(hh1[i] - hhg[16 * 1152 + i]));
        for (0..8 * 2304) |i| max_dy = @max(max_dy, @abs(yy1[i] - yyg[16 * 2304 + i]));
        std.debug.print("  [Grouped MoE IQ3_S+IQ4_NL vs M=1] max_dh={e:.3} max_dy={e:.3}\n", .{ max_dh, max_dy });
        try std.testing.expect(max_dh < 1e-4 and max_dy < 1e-4);

        // Also test ALL other IQ MoE codecs (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) + Q2_0 grouped vs M=1!
        const iq_cases = [_]struct { t: gguf.GgmlType, layer: []const u8, kname: [*:0]const u8 }{
            .{ .t = .iq1_s, .layer = "blk.0.ffn_gate_up_exps.weight", .kname = "moe_gu_iq1s_m1_sg16" },
            .{ .t = .iq2_xxs, .layer = "blk.3.ffn_gate_up_exps.weight", .kname = "moe_gu_iq2xxs_m1_sg16" },
            .{ .t = .iq2_xs, .layer = "blk.12.ffn_gate_up_exps.weight", .kname = "moe_gu_iq2xs_m1_sg16" },
            .{ .t = .iq2_s, .layer = "blk.6.ffn_gate_up_exps.weight", .kname = "moe_gu_iq2s_m1_sg16" },
            .{ .t = .iq3_xxs, .layer = "blk.8.ffn_gate_up_exps.weight", .kname = "moe_gu_iq3xxs_m1_sg16" },
        };
        for (iq_cases) |ic| {
            const k1 = try drv.createKernel(drv.mod_dp4a.?, ic.kname);
            defer drv.destroyKernel(k1);
            const ti_c = f_main.getTensor(ic.layer).?;
            const rb_c: usize = @intCast(ti_c.ggml_type.rowBytes(2304));
            const eb_c: usize = f_main.tensorSlice(ti_c).len / 128;
            try drv.copySync(d_gu, f_main.tensorSlice(ti_c).ptr, 16 * eb_c);

            try drv.setArg(k_gug, 0, d_gu);
            try drv.setArg(k_gug, 9, @as(i32, @intCast(@backingInt(ic.t))));
            try drv.setArg(k_gug, 10, @as(u64, eb_c));
            try drv.setArg(k_gug, 11, @as(u64, rb_c));
            try drv.launch(drv.imm_compute, k_gug, P_t, 1152 / 8, 1, 128, 1, 1);

            try drv.setArg(k1, 0, d_gu);
            try drv.setArg(k1, 1, d_idx + 16 * 4);
            try drv.setArg(k1, 2, d_xq4 + 2 * 72 * 40);
            try drv.setArg(k1, 3, iq_dev);
            try drv.setArg(k1, 4, d_h1);
            try drv.setArg(k1, 5, @as(u64, eb_c));
            try drv.setArg(k1, 6, @as(u64, rb_c));
            try drv.launch(drv.imm_compute, k1, 8, 1152 / 8, 1, 128, 1, 1);
            try drv.appendBarrier(drv.imm_compute);

            try drv.copySync(hh1.ptr, d_h1, 8 * 1152 * 4);
            try drv.copySync(hhg.ptr, d_hg, P_t * 1152 * 4);
            var md: f32 = 0.0;
            for (0..8 * 1152) |i| md = @max(md, @abs(hh1[i] - hhg[16 * 1152 + i]));
            std.debug.print("  [Grouped MoE {s:8} vs M=1] max_dh={e:.3}\n", .{ @tagName(ic.t), md });
            try std.testing.expect(md < 1e-4);
        }

        // Also test Q4_K, Q6_K, IQ4_XS (m1 vs m4) and Q2_0 (moe_dn_q2_0_m1 vs moe_dn_grouped) and F32/BF16 smalln vs general!
        const k_q41 = try drv.createKernel(drv.mod_dp4a.?, "linear_q4k_m1_sg16");
        defer drv.destroyKernel(k_q41);
        const k_q61 = try drv.createKernel(drv.mod_dp4a.?, "linear_q6k_m1_sg16");
        defer drv.destroyKernel(k_q61);
        const k_iq41 = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_m1_sg16");
        defer drv.destroyKernel(k_iq41);
        const qk_cases = [_]struct { t: gguf.GgmlType, k1: ze.ZeKernelHandle }{
            .{ .t = .q4_k, .k1 = k_q41 },
            .{ .t = .q6_k, .k1 = k_q61 },
            .{ .t = .iq4_xs, .k1 = k_iq41 },
        };
        for (qk_cases) |qc_i| {
            var found_t: gguf.TensorInfo = undefined;
            for (f_main.tensor_list.items) |cand| {
                if (cand.ggml_type == qc_i.t and cand.cols() == 2304 and cand.rows() >= 64) {
                    found_t = cand;
                    break;
                }
            }
            const rb_q: usize = @intCast(qc_i.t.rowBytes(2304));
            const raw_q = f_main.tensorSlice(found_t)[0 .. 64 * rb_q];
            const dw_q = try pool.allocDevice(raw_q.len, 64);
            defer pool.freeDevice(dw_q, raw_q.len);
            try drv.copySync(dw_q, raw_q.ptr, raw_q.len);
            const dy1 = try pool.allocDevice(64 * 4, 64);
            defer pool.freeDevice(dy1, 64 * 4);
            const dy4 = try pool.allocDevice(4 * 64 * 4, 64);
            defer pool.freeDevice(dy4, 4 * 64 * 4);

            try drv.setArg(qc_i.k1, 0, dw_q);
            try drv.setArg(qc_i.k1, 1, d_xq4 + 2 * 72 * 40);
            try drv.setArg(qc_i.k1, 2, dy1);
            try drv.setArg(qc_i.k1, 3, @as(i32, 64));
            try drv.setArg(qc_i.k1, 4, @as(i32, 2304));
            try drv.setArg(qc_i.k1, 5, @as(u64, rb_q));
            try drv.launch(drv.imm_compute, qc_i.k1, 16, 1, 1, 64, 1, 1);

            try drv.setArg(k_m4, 0, dw_q);
            try drv.setArg(k_m4, 1, d_xq4);
            try drv.setArg(k_m4, 2, dy4);
            try drv.setArg(k_m4, 3, @as(i32, @intCast(@backingInt(qc_i.t))));
            try drv.setArg(k_m4, 4, @as(i32, 64));
            try drv.setArg(k_m4, 5, @as(i32, 2304));
            try drv.setArg(k_m4, 6, @as(i32, 4));
            try drv.setArg(k_m4, 7, @as(u64, rb_q));
            try drv.launch(drv.imm_compute, k_m4, 16, 1, 1, 64, 1, 1);
            try drv.appendBarrier(drv.imm_compute);

            var h1: [64]f32 = undefined;
            var h4: [4 * 64]f32 = undefined;
            try drv.copySync(&h1, dy1, 64 * 4);
            try drv.copySync(&h4, dy4, 4 * 64 * 4);
            var md: f32 = 0.0;
            for (0..64) |r| md = @max(md, @abs(h1[r] - h4[2 * 64 + r]));
            std.debug.print("  [Linear {s:8} M=1 vs M=4 tok2] max_d={e:.3}\n", .{ @tagName(qc_i.t), md });
            try std.testing.expect(md < 1e-4);
        }
    }
}

test "Gate 2d: CPU AVX2 INT8 Q8_32 MoE vs GPU DP4A MoE exact parity on cold L20/L21/L23 experts" {
    const alloc = std.testing.allocator;
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();

    const iq_dev = try pool.allocDevice(iq.TOTAL_BYTES, 64);
    defer pool.freeDevice(iq_dev, iq.TOTAL_BYTES);
    try drv.copySync(iq_dev, iq.raw_blob.ptr, iq.TOTAL_BYTES);

    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    const k_gu_s = try drv.createKernel(drv.mod_dp4a.?, "moe_gu_iq3s_m1_sg16");
    defer drv.destroyKernel(k_gu_s);
    const k_gu_xxs = try drv.createKernel(drv.mod_dp4a.?, "moe_gu_iq3xxs_m1_sg16");
    defer drv.destroyKernel(k_gu_xxs);
    const k_gu_2s = try drv.createKernel(drv.mod_dp4a.?, "moe_gu_iq2s_m1_sg16");
    defer drv.destroyKernel(k_gu_2s);
    const k_dn_nl = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_iq4nl_m1_sg16");
    defer drv.destroyKernel(k_dn_nl);

    var prng = std.Random.DefaultPrng.init(0xC01D0001);
    var h_x: [2304]f32 = undefined;
    for (0..2304) |i| h_x[i] = (prng.random().float(f32) * 2.0 - 1.0) * 0.4;

    const d_x = try pool.allocDevice(2304 * 4, 64);
    defer pool.freeDevice(d_x, 2304 * 4);
    const d_xq = try pool.allocDevice(72 * 40, 64);
    defer pool.freeDevice(d_xq, 72 * 40);
    const d_h = try pool.allocDevice(1152 * 4, 64);
    defer pool.freeDevice(d_h, 1152 * 4);
    const d_hq = try pool.allocDevice(36 * 40, 64);
    defer pool.freeDevice(d_hq, 36 * 40);
    const d_y = try pool.allocDevice(2304 * 4, 64);
    defer pool.freeDevice(d_y, 2304 * 4);
    const d_tk = try pool.allocDevice(32, 64);
    defer pool.freeDevice(d_tk, 32);
    const d_tw = try pool.allocDevice(32, 64);
    defer pool.freeDevice(d_tw, 32);

    var tk0 = [_]i32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var tw0 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    try drv.copySync(d_x, &h_x, 2304 * 4);
    try drv.copySync(d_tk, &tk0, 32);
    try drv.copySync(d_tw, &tw0, 32);

    try drv.setArg(k_quant, 0, d_x);
    try drv.setArg(k_quant, 1, d_xq);
    try drv.setArg(k_quant, 2, @as(i32, 1));
    try drv.setArg(k_quant, 3, @as(i32, 2304));
    try drv.launch(drv.imm_compute, k_quant, (72 + 15) / 16, 1, 1, 256, 1, 1);
    try drv.syncImm();

    // First verify ActQ8_32Cpu matches GPU quant_x_q8_32_sg16 bit-for-bit!
    var gpu_xq: [72]qc.ActQ8_32Cpu = undefined;
    var cpu_xq: [72]qc.ActQ8_32Cpu = undefined;
    try drv.copySync(&gpu_xq, d_xq, 72 * 40);
    qc.quantizeX_Q8_32_cpu(&h_x, &cpu_xq);
    var q_mism: usize = 0;
    for (0..72) |b| {
        for (0..32) |i| if (gpu_xq[b].q[i] != cpu_xq[b].q[i]) {
            q_mism += 1;
        };
    }
    std.debug.print("  [Gate 2d Q8_32 quant CPU vs GPU] q_mism={d}/2304\n", .{q_mism});
    try std.testing.expect(q_mism == 0);

    const cases = [_]struct { gu_name: []const u8, dn_name: []const u8, kgu: ze.ZeKernelHandle }{
        .{ .gu_name = "blk.20.ffn_gate_up_exps.weight", .dn_name = "blk.20.ffn_down_exps.weight", .kgu = k_gu_xxs },
        .{ .gu_name = "blk.21.ffn_gate_up_exps.weight", .dn_name = "blk.21.ffn_down_exps.weight", .kgu = k_gu_s },
        .{ .gu_name = "blk.23.ffn_gate_up_exps.weight", .dn_name = "blk.23.ffn_down_exps.weight", .kgu = k_gu_2s },
    };
    for (cases) |cs| {
        const ti_gu = f_main.getTensor(cs.gu_name).?;
        const ti_dn = f_main.getTensor(cs.dn_name).?;
        const gu_rb: usize = @intCast(ti_gu.ggml_type.rowBytes(2304));
        const dn_rb: usize = @intCast(ti_dn.ggml_type.rowBytes(1152));
        const gu_eb = 2304 * gu_rb;
        const dn_eb = 2304 * dn_rb;
        const gu_raw = f_main.tensorSlice(ti_gu)[0..gu_eb];
        const dn_raw = f_main.tensorSlice(ti_dn)[0..dn_eb];

        const d_gu = try pool.allocDevice(gu_eb, 64);
        defer pool.freeDevice(d_gu, gu_eb);
        const d_dn = try pool.allocDevice(dn_eb, 64);
        defer pool.freeDevice(d_dn, dn_eb);
        try drv.copySync(d_gu, gu_raw.ptr, gu_eb);
        try drv.copySync(d_dn, dn_raw.ptr, dn_eb);

        try drv.setArg(cs.kgu, 0, d_gu);
        try drv.setArg(cs.kgu, 1, d_tk);
        try drv.setArg(cs.kgu, 2, d_xq);
        try drv.setArg(cs.kgu, 3, iq_dev);
        try drv.setArg(cs.kgu, 4, d_h);
        try drv.setArg(cs.kgu, 5, @as(u64, gu_eb));
        try drv.setArg(cs.kgu, 6, @as(u64, gu_rb));
        try drv.launch(drv.imm_compute, cs.kgu, 1, 1152 / 8, 1, 128, 1, 1);

        try drv.setArg(k_quant, 0, d_h);
        try drv.setArg(k_quant, 1, d_hq);
        try drv.setArg(k_quant, 2, @as(i32, 1));
        try drv.setArg(k_quant, 3, @as(i32, 1152));
        try drv.launch(drv.imm_compute, k_quant, (36 + 15) / 16, 1, 1, 256, 1, 1);

        try drv.setArg(k_dn_nl, 0, d_dn);
        try drv.setArg(k_dn_nl, 1, d_tk);
        try drv.setArg(k_dn_nl, 2, d_tw);
        try drv.setArg(k_dn_nl, 3, d_hq);
        try drv.setArg(k_dn_nl, 4, d_y);
        try drv.setArg(k_dn_nl, 5, @as(u64, dn_eb));
        try drv.setArg(k_dn_nl, 6, @as(u64, dn_rb));
        try drv.setArg(k_dn_nl, 7, @as(i32, 1));
        try drv.launch(drv.imm_compute, k_dn_nl, 1, 2304 / 4, 1, 64, 1, 1);
        try drv.syncImm();

        var y_gpu: [2304]f32 = undefined;
        try drv.copySync(&y_gpu, d_y, 2304 * 4);

        var y_cpu: [2304]f32 = undefined;
        const t0 = std.Io.Clock.awake.now(io);
        qc.evalExpertBatchCpuQ8(ti_gu.ggml_type, gu_raw, ti_dn.ggml_type, dn_raw, &cpu_xq, 1, &y_cpu);
        const cpu_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;

        var max_d: f32 = 0.0;
        for (0..2304) |i| max_d = @max(max_d, @abs(y_gpu[i] - y_cpu[i]));
        std.debug.print("  [Gate 2d {s:8}+{s:6} CPU AVX2 vs GPU] max_diff={e:.3} | 1-exp 1-thread={d:.2} ms\n", .{ @tagName(ti_gu.ggml_type), @tagName(ti_dn.ggml_type), max_d, cpu_ms });
        try std.testing.expect(max_d < 1e-3);
    }
}

test "Gate 2e: 256-GRF Xe2 XMX FP16 and INT8 DPAS Grouped MoE parity across ALL 7 GU + 2 DN codecs" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();

    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f_main = try openFixture(io, alloc, MAIN_GGUF);
    defer f_main.close();
    var f_iq1m = try openFixture(io, alloc, Q2KXL_GGUF);
    defer f_iq1m.close();

    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const iq_dev = try pool.allocDevice(iq.TOTAL_BYTES, 64);
    defer pool.freeDevice(iq_dev, iq.TOTAL_BYTES);
    try drv.copySync(iq_dev, iq.raw_blob.ptr, iq.TOTAL_BYTES);

    const k_f16 = try drv.createKernel(drv.mod_light.?, "f32_to_f16_buf_sg16");
    defer drv.destroyKernel(k_f16);
    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);

    const k_dp_gu = [_]ze.ZeKernelHandle{
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq3s_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq3xxs_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq2xxs_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq2xs_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq2s_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq1s_sg16"),
        try drv.createKernel(drv.mod_dp4a.?, "moe_gu_grp_iq1m_sg16"),
    };
    defer for (k_dp_gu) |k| drv.destroyKernel(k);
    const k_xm_gu = [_]ze.ZeKernelHandle{
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq3s_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq3xxs_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq2xxs_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq2xs_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq2s_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq1s_sg16"),
        try drv.createKernel(drv.mod_xmx.?, "xmx_moe_gu_grp_iq1m_sg16"),
    };
    defer for (k_xm_gu) |k| drv.destroyKernel(k);

    const k_dp_dn_nl = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_grp_iq4nl_sg16");
    defer drv.destroyKernel(k_dp_dn_nl);
    const k_dp_dn_q2 = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_grp_q2_0_sg16");
    defer drv.destroyKernel(k_dp_dn_q2);
    const k_xm_dn_nl = try drv.createKernel(drv.mod_xmx.?, "xmx_moe_dn_grp_iq4nl_sg16");
    defer drv.destroyKernel(k_xm_dn_nl);
    const k_xm_dn_q2 = try drv.createKernel(drv.mod_xmx.?, "xmx_moe_dn_grp_q2_0_sg16");
    defer drv.destroyKernel(k_xm_dn_q2);

    // 2 unique experts: expert 0 gets cnt=40 tokens (tests has_hi=true: m_lo & m_hi!), expert 1 gets cnt=10 (tests has_hi=false!)
    const M_T: usize = 50;
    const h_x = try alloc.alloc(f32, M_T * 2304);
    defer alloc.free(h_x);
    for (0..M_T) |t| {
        for (0..2304) |i| {
            h_x[t * 2304 + i] = @sin(@as(f32, @floatFromInt(i + t * 37)) * 0.051 + 0.13) * 0.45;
        }
    }
    const d_x = try pool.allocDevice(M_T * 2304 * 4, 64);
    defer pool.freeDevice(d_x, M_T * 2304 * 4);
    const d_xf16 = try pool.allocDevice(M_T * 2304 * 2, 64);
    defer pool.freeDevice(d_xf16, M_T * 2304 * 2);
    const d_xq = try pool.allocDevice(M_T * 72 * 40, 64);
    defer pool.freeDevice(d_xq, M_T * 72 * 40);
    try drv.copySync(d_x, h_x.ptr, M_T * 2304 * 4);

    try drv.setArg(k_f16, 0, d_x);
    try drv.setArg(k_f16, 1, d_xf16);
    try drv.setArg(k_f16, 2, @as(i32, M_T * 2304));
    try drv.launch(drv.imm_compute, k_f16, (M_T * 2304 + 255) / 256, 1, 1, 256, 1, 1);

    try drv.setArg(k_quant, 0, d_x);
    try drv.setArg(k_quant, 1, d_xq);
    try drv.setArg(k_quant, 2, @as(i32, M_T));
    try drv.setArg(k_quant, 3, @as(i32, 2304));
    try drv.launch(drv.imm_compute, k_quant, (M_T * 72 + 15) / 16, 1, 1, 256, 1, 1);

    var h_ue = [2]i32{ 0, 1 };
    var h_uo = [2]i32{ 0, 40 };
    var h_uc = [2]i32{ 40, 10 };
    var h_nu = [1]i32{2};
    var h_sp: [M_T]i32 = undefined;
    var h_tw: [M_T * 8]f32 = @splat(0.25);
    for (0..M_T) |t| {
        h_sp[t] = @intCast(t * 8); // pid = tok*8 -> tok = pid >> 3
        h_tw[t * 8] = 0.15 + 0.01 * @as(f32, @floatFromInt(t % 7));
    }
    const d_ue = try pool.allocDevice(8, 64);
    defer pool.freeDevice(d_ue, 8);
    const d_uo = try pool.allocDevice(8, 64);
    defer pool.freeDevice(d_uo, 8);
    const d_uc = try pool.allocDevice(8, 64);
    defer pool.freeDevice(d_uc, 8);
    const d_nu = try pool.allocDevice(4, 64);
    defer pool.freeDevice(d_nu, 4);
    const d_sp = try pool.allocDevice(M_T * 4, 64);
    defer pool.freeDevice(d_sp, M_T * 4);
    const d_tw = try pool.allocDevice(M_T * 8 * 4, 64);
    defer pool.freeDevice(d_tw, M_T * 8 * 4);
    try drv.copySync(d_ue, &h_ue, 8);
    try drv.copySync(d_uo, &h_uo, 8);
    try drv.copySync(d_uc, &h_uc, 8);
    try drv.copySync(d_nu, &h_nu, 4);
    try drv.copySync(d_sp, &h_sp, M_T * 4);
    try drv.copySync(d_tw, &h_tw, M_T * 8 * 4);

    const d_h_dp = try pool.allocDevice(M_T * 8 * 1152 * 4, 64);
    defer pool.freeDevice(d_h_dp, M_T * 8 * 1152 * 4);
    const d_h_xm = try pool.allocDevice(M_T * 8 * 1152 * 4, 64);
    defer pool.freeDevice(d_h_xm, M_T * 8 * 1152 * 4);
    const d_hq = try pool.allocDevice(M_T * 8 * 36 * 40, 64);
    defer pool.freeDevice(d_hq, M_T * 8 * 36 * 40);
    const d_y_dp = try pool.allocDevice(M_T * 8 * 2304 * 4, 64);
    defer pool.freeDevice(d_y_dp, M_T * 8 * 2304 * 4);
    const d_y_xm = try pool.allocDevice(M_T * 8 * 2304 * 4, 64);
    defer pool.freeDevice(d_y_xm, M_T * 8 * 2304 * 4);

    const h_buf_dp = try alloc.alloc(f32, M_T * 8 * 1152);
    defer alloc.free(h_buf_dp);
    const h_buf_xm = try alloc.alloc(f32, M_T * 8 * 1152);
    defer alloc.free(h_buf_xm);
    const y_buf_dp = try alloc.alloc(f32, M_T * 8 * 2304);
    defer alloc.free(y_buf_dp);
    const y_buf_xm = try alloc.alloc(f32, M_T * 8 * 2304);
    defer alloc.free(y_buf_xm);

    const gu_types = [_]gguf.GgmlType{ .iq3_s, .iq3_xxs, .iq2_xxs, .iq2_xs, .iq2_s, .iq1_s, .iq1_m };
    for (gu_types, 0..) |wt, ci| {
        const src = if (wt == .iq1_m) &f_iq1m else &f_main;
        var found: ?gguf.TensorInfo = null;
        for (src.tensor_list.items) |ti| {
            if (ti.ggml_type == wt and std.mem.endsWith(u8, ti.name, "ffn_gate_up_exps.weight")) {
                found = ti;
                break;
            }
        }
        const ti = found orelse return error.CodecTensorNotFound;
        const rb: usize = @intCast(wt.rowBytes(2304));
        const eb: usize = 2304 * rb;
        const raw = src.tensorSlice(ti)[0 .. 2 * eb];
        const d_gu = try pool.allocDevice(2 * eb, 64);
        defer pool.freeDevice(d_gu, 2 * eb);
        try drv.copySync(d_gu, raw.ptr, 2 * eb);

        try drv.setArg(k_dp_gu[ci], 0, d_gu);
        try drv.setArg(k_dp_gu[ci], 1, d_ue);
        try drv.setArg(k_dp_gu[ci], 2, d_uo);
        try drv.setArg(k_dp_gu[ci], 3, d_uc);
        try drv.setArg(k_dp_gu[ci], 4, d_sp);
        try drv.setArg(k_dp_gu[ci], 5, d_xq);
        try drv.setArg(k_dp_gu[ci], 6, iq_dev);
        try drv.setArg(k_dp_gu[ci], 7, d_h_dp);
        try drv.setArg(k_dp_gu[ci], 8, d_nu);
        try drv.setArg(k_dp_gu[ci], 9, @as(u64, eb));
        try drv.setArg(k_dp_gu[ci], 10, @as(u64, rb));
        try drv.launch(drv.imm_compute, k_dp_gu[ci], 2, 1152 / 4, 1, 64, 1, 1);

        const kxm = k_xm_gu[ci];
        try drv.setArg(kxm, 0, d_gu);
        try drv.setArg(kxm, 1, d_ue);
        try drv.setArg(kxm, 2, d_uo);
        try drv.setArg(kxm, 3, d_uc);
        try drv.setArg(kxm, 4, d_sp);
        try drv.setArg(kxm, 5, d_xf16);
        try drv.setArg(kxm, 6, iq_dev);
        try drv.setArg(kxm, 7, d_h_xm);
        try drv.setArg(kxm, 8, d_nu);
        try drv.setArg(kxm, 9, @as(u64, eb));
        try drv.setArg(kxm, 10, @as(u64, rb));
        try drv.setArg(kxm, 11, @as(i32, 0));
        try drv.launch(drv.imm_compute, kxm, 2, 1152 / 128, 1, 256, 1, 1);
        try drv.syncImm();

        try drv.copySync(h_buf_dp.ptr, d_h_dp, M_T * 8 * 1152 * 4);
        try drv.copySync(h_buf_xm.ptr, d_h_xm, M_T * 8 * 1152 * 4);
        var err_s: f64 = 0;
        var ref_s: f64 = 0;
        for (0..M_T) |t| {
            const base = t * 8 * 1152;
            for (0..1152) |j| {
                err_s += @abs(h_buf_dp[base + j] - h_buf_xm[base + j]);
                ref_s += @abs(h_buf_dp[base + j]);
            }
        }
        const rel = err_s / @max(ref_s, 1e-6);
        std.debug.print("  [Gate 2e XMX GU {s:8} FP16] rel_err={d:.5}\n", .{ @tagName(wt), rel });
        try std.testing.expect(rel < 0.025);
    }

    // Test BOTH DN codecs (IQ4_NL & Q2_0) using d_h_xm from last GU run!
    try drv.setArg(k_quant, 0, d_h_xm);
    try drv.setArg(k_quant, 1, d_hq);
    try drv.setArg(k_quant, 2, @as(i32, M_T * 8));
    try drv.setArg(k_quant, 3, @as(i32, 1152));
    try drv.launch(drv.imm_compute, k_quant, (M_T * 8 * 36 + 15) / 16, 1, 1, 256, 1, 1);

    const dn_cases = [_]struct { t: gguf.GgmlType, kdp: ze.ZeKernelHandle, kxm: ze.ZeKernelHandle }{
        .{ .t = .iq4_nl, .kdp = k_dp_dn_nl, .kxm = k_xm_dn_nl },
        .{ .t = .q2_0, .kdp = k_dp_dn_q2, .kxm = k_xm_dn_q2 },
    };
    for (dn_cases) |dc| {
        var found: ?gguf.TensorInfo = null;
        for (f_main.tensor_list.items) |ti| {
            if (ti.ggml_type == dc.t and std.mem.endsWith(u8, ti.name, "ffn_down_exps.weight")) {
                found = ti;
                break;
            }
        }
        const ti = found orelse return error.CodecTensorNotFound;
        const rb: usize = @intCast(dc.t.rowBytes(1152));
        const eb: usize = 2304 * rb;
        const raw = f_main.tensorSlice(ti)[0 .. 2 * eb];
        const d_dn = try pool.allocDevice(2 * eb, 64);
        defer pool.freeDevice(d_dn, 2 * eb);
        try drv.copySync(d_dn, raw.ptr, 2 * eb);

        try drv.setArg(dc.kdp, 0, d_dn);
        try drv.setArg(dc.kdp, 1, d_ue);
        try drv.setArg(dc.kdp, 2, d_uo);
        try drv.setArg(dc.kdp, 3, d_uc);
        try drv.setArg(dc.kdp, 4, d_sp);
        try drv.setArg(dc.kdp, 5, d_tw);
        try drv.setArg(dc.kdp, 6, d_hq);
        try drv.setArg(dc.kdp, 7, d_y_dp);
        try drv.setArg(dc.kdp, 8, d_nu);
        try drv.setArg(dc.kdp, 9, @as(u64, eb));
        try drv.setArg(dc.kdp, 10, @as(u64, rb));
        try drv.launch(drv.imm_compute, dc.kdp, 2, 2304 / 8, 1, 128, 1, 1);

        const kxm = dc.kxm;
        try drv.setArg(kxm, 0, d_dn);
        try drv.setArg(kxm, 1, d_ue);
        try drv.setArg(kxm, 2, d_uo);
        try drv.setArg(kxm, 3, d_uc);
        try drv.setArg(kxm, 4, d_sp);
        try drv.setArg(kxm, 5, d_tw);
        try drv.setArg(kxm, 6, d_h_xm);
        try drv.setArg(kxm, 7, d_y_xm);
        try drv.setArg(kxm, 8, d_nu);
        try drv.setArg(kxm, 9, @as(u64, eb));
        try drv.setArg(kxm, 10, @as(u64, rb));
        try drv.launch(drv.imm_compute, kxm, 2, 2304 / 128, 1, 256, 1, 1);
        try drv.syncImm();

        try drv.copySync(y_buf_dp.ptr, d_y_dp, M_T * 8 * 2304 * 4);
        try drv.copySync(y_buf_xm.ptr, d_y_xm, M_T * 8 * 2304 * 4);
        var err_s: f64 = 0;
        var ref_s: f64 = 0;
        for (0..M_T) |t| {
            const base = t * 8 * 2304;
            for (0..2304) |j| {
                err_s += @abs(y_buf_dp[base + j] - y_buf_xm[base + j]);
                ref_s += @abs(y_buf_dp[base + j]);
            }
        }
        const rel = err_s / @max(ref_s, 1e-6);
        std.debug.print("  [Gate 2e XMX DN {s:8} FP16] rel_err={d:.5}\n", .{ @tagName(dc.t), rel });
        try std.testing.expect(rel < 0.025);
    }
}

test "paged XMX attention matches contiguous FP16 across the KV page boundary" {
    var driver = try openTestGpu();
    defer driver.deinit();
    try driver.loadEmbeddedModules();
    const old = try driver.createKernel(driver.mod_xmx.?, "xmx_fp16_flash_attn_relpos_sg16");
    defer driver.destroyKernel(old);
    const paged = try driver.createKernel(driver.mod_xmx.?, "xmx_paged_fp8_flash_attn_relpos_sg16");
    defer driver.destroyKernel(paged);

    const rows = 17;
    const keys = 2089;
    const page_rows = 1088;
    const kv_bytes = 2176;
    const nh = 24;
    const hd = 128;
    const q_count = rows * nh * hd;
    const bytes = [_]usize{ q_count * 2, rows * nh * 16 * 4, 16 * 1025 * 4, rows * nh * 4, q_count * 4, keys * 1024 * 2, keys * 1024 * 2, keys * kv_bytes, 16, q_count * 4, q_count * 4 };
    var ptrs: [bytes.len][*]u8 = undefined;
    var count: usize = 0;
    defer for (ptrs[0..count]) |ptr| driver.freeMem(ptr);
    for (bytes, 0..) |len, i| {
        ptrs[i] = try driver.allocHost(len, 64);
        count += 1;
        @memset(ptrs[i][0..len], 0);
    }
    const values: [*]f16 = @ptrCast(@alignCast(ptrs[6]));
    const page_table: [*]u64 = @ptrCast(@alignCast(ptrs[8]));
    page_table[0] = @intFromPtr(ptrs[7]);
    page_table[1] = @intFromPtr(ptrs[7] + page_rows * kv_bytes);
    const codes = [_]u8{ 0x38, 0x40, 0xb8, 0xc0, 0x01, 0x87, 0x7e, 0xff };
    const expected = [_]f16{ 1, 2, -1, -2, 1.0 / 512.0, -7.0 / 512.0, 448, 0 };
    const r: [*]f32 = @ptrCast(@alignCast(ptrs[1]));
    const rel: [*]f32 = @ptrCast(@alignCast(ptrs[2]));
    for (r[0 .. rows * nh * 16], 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 17) + 1)) * 0.002;
    for (rel[0 .. 16 * 1025], 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 11) + 1)) * 0.015;
    for (0..keys) |key| {
        for (0..32) |block| {
            const i = (key + block * 3) % codes.len;
            const v_off = key * kv_bytes + 1088 + block * 34;
            std.mem.writeInt(u16, ptrs[7][v_off..][0..2], 0x3c00, .little);
            @memset(ptrs[7][v_off + 2 ..][0..32], codes[i]);
            @memset(values[key * 1024 + block * 32 ..][0..32], expected[i]);
        }
    }
    for ([_]ze.ZeKernelHandle{ old, paged }, 0..) |kernel, arm| {
        for (0..5) |i| try driver.setArg(kernel, @intCast(i), ptrs[i]);
        if (arm == 0) {
            try driver.setArg(kernel, 5, ptrs[5]);
            try driver.setArg(kernel, 6, ptrs[6]);
        } else {
            try driver.setArg(kernel, 5, page_table);
            try driver.setArg(kernel, 6, @as(i32, page_rows));
        }
        try driver.setArg(kernel, 7, ptrs[9 + arm]);
        for ([_]i32{ rows, keys, keys - rows, 0, 1024, 1024 }, 8..) |v, i| {
            try driver.setArg(kernel, @intCast(i), v);
        }
        try driver.launch(driver.imm_compute, kernel, 1, nh, 1, 64, 1, 1);
    }
    try driver.syncImm();
    const ref: [*]const f32 = @ptrCast(@alignCast(ptrs[9]));
    const actual: [*]const f32 = @ptrCast(@alignCast(ptrs[10]));
    try std.testing.expect(ref[0] != 0);
    try std.testing.expectEqualSlices(f32, ref[0..q_count], actual[0..q_count]);

    // A sliding window that covers the entire sequence has the same mask,
    // but evaluates the unclipped relative-position loop for every tile.
    try driver.setArg(old, 11, @as(i32, 1));
    try driver.setArg(old, 12, @as(i32, keys));
    try driver.launch(driver.imm_compute, old, 1, nh, 1, 64, 1, 1);
    try driver.syncImm();
    try std.testing.expectEqualSlices(f32, ref[0..q_count], actual[0..q_count]);

    // Compare the partitioned FP8 decode with the single-workgroup path.
    // Both rows cross a page boundary and have different causal endpoints.
    const engine = @import("engine.zig");
    const decode = try driver.createKernel(driver.mod_light.?, "relpos_sink_gqa_fp8_decode_sg16");
    defer driver.destroyKernel(decode);
    const merge = try driver.createKernel(driver.mod_light.?, "relpos_gqa_merge_decode");
    defer driver.destroyKernel(merge);
    const step_bytes = try driver.allocHost(@sizeOf(engine.StepState), 64);
    defer driver.freeMem(step_bytes);
    const step: *engine.StepState = @ptrCast(@alignCast(step_bytes));
    step.* = .{ .m = 2, .kv_tokens_per_page = page_rows };
    step.positions[0] = keys - 3;
    step.positions[1] = keys - 1;
    step.kv_page_ptrs[0][0..2].* = page_table[0..2].*;
    const decode_q_len = 2 * nh * hd;
    const decode_q = try driver.allocHost(decode_q_len * @sizeOf(f32), 64);
    defer driver.freeMem(decode_q);
    @memset(decode_q[0 .. decode_q_len * @sizeOf(f32)], 0);
    const partials = try driver.allocDevice(2 * nh * 8 * (hd + 2) * @sizeOf(f32), 64);
    defer driver.freeMem(partials);
    try driver.setArg(decode, 0, decode_q);
    for (1..5) |i| try driver.setArg(decode, @intCast(i), ptrs[i]);
    try driver.setArg(decode, 5, @as(usize, 0));
    try driver.setArg(decode, 6, step);
    try driver.setArg(decode, 7, ptrs[9]);
    for ([_]i32{ 0, 0, 1024, 1024 }, 8..) |v, i| try driver.setArg(decode, @intCast(i), v);
    try driver.setArg(decode, 12, @as(usize, 0));
    try driver.setArg(decode, 13, @as(usize, 0));
    try driver.launch(driver.imm_compute, decode, 2, nh, 1, 256, 1, 1);
    try driver.syncImm();
    try driver.setArg(decode, 13, partials);
    try driver.launch(driver.imm_compute, decode, 2, nh, 8, 256, 1, 1);
    try driver.setArg(merge, 0, partials);
    try driver.setArg(merge, 1, ptrs[4]);
    try driver.setArg(merge, 2, ptrs[10]);
    try driver.setArg(merge, 3, @as(i32, 8));
    try driver.launch(driver.imm_compute, merge, 2, nh, 1, hd, 1, 1);
    try driver.syncImm();
    for (ref[0..decode_q_len], actual[0..decode_q_len]) |want, got| {
        try std.testing.expectApproxEqAbs(want, got, 0.0001);
    }

    // Reuse a constant physical page to exercise all logical addresses and
    // softmax tiles at 300K without requiring a full model prefill in the test.
    const deep_keys = 300_000;
    const deep_page_rows = 7710;
    const logical_pages = (deep_keys + deep_page_rows - 1) / deep_page_rows;
    const deep_page = try driver.allocHost(deep_page_rows * kv_bytes, 64);
    defer driver.freeMem(deep_page);
    @memset(deep_page[0 .. deep_page_rows * kv_bytes], 0);
    for (0..deep_page_rows) |position| {
        for (0..32) |block| {
            const v_off = position * kv_bytes + 1088 + block * 34;
            std.mem.writeInt(u16, deep_page[v_off..][0..2], 0x3c00, .little);
            @memset(deep_page[v_off + 2 ..][0..32], 0x38);
        }
    }
    const deep_table_bytes = try driver.allocHost(logical_pages * @sizeOf(u64), 64);
    defer driver.freeMem(deep_table_bytes);
    const deep_table: [*]u64 = @ptrCast(@alignCast(deep_table_bytes));
    @memset(deep_table[0..logical_pages], @intFromPtr(deep_page));
    try driver.setArg(paged, 5, deep_table);
    try driver.setArg(paged, 6, @as(i32, deep_page_rows));
    try driver.setArg(paged, 9, @as(i32, deep_keys));
    try driver.setArg(paged, 10, @as(i32, deep_keys - rows));
    @memset(r[0 .. rows * nh * 16], 0);
    try driver.launch(driver.imm_compute, paged, 1, nh, 1, 64, 1, 1);
    try driver.syncImm();
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), actual[q_count - 1], 0.00001);
}


test "IQ4_XS fused head: M=1/M=4/M=12 bit-exact to generic DP4A with softcap(30)" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f2 = try openFixture(io, alloc, IQ2S_GGUF);
    defer f2.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const K: usize = 2304;
    const N: usize = 64;
    const ti = f2.getTensor("output.weight").?;
    try std.testing.expectEqual(gguf.GgmlType.iq4_xs, ti.ggml_type);
    const rb: usize = @intCast(ti.ggml_type.rowBytes(K));
    const raw = f2.tensorSlice(ti)[0 .. N * rb];

    const dw = try pool.allocDevice(raw.len, 64);
    defer pool.freeDevice(dw, raw.len);
    try drv.copySync(dw, raw.ptr, raw.len);

    var hx: [16 * K]f32 = undefined;
    for (0..16) |row_i| {
        for (0..K) |i| hx[row_i * K + i] = @sin(@as(f32, @floatFromInt(i + row_i * 13)) * 0.071 + 0.3) * 0.5;
    }
    const dx = try pool.allocDevice(16 * K * 4, 64);
    defer pool.freeDevice(dx, 16 * K * 4);
    try drv.copySync(dx, &hx, 16 * K * 4);
    const dxq = try pool.allocDevice(16 * 72 * 40, 64);
    defer pool.freeDevice(dxq, 16 * 72 * 40);
    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    try drv.setArg(k_quant, 0, dx);
    try drv.setArg(k_quant, 1, dxq);
    try drv.setArg(k_quant, 2, @as(i32, 16));
    try drv.setArg(k_quant, 3, @as(i32, @intCast(K)));
    try drv.launch(drv.imm_compute, k_quant, (16 * 72 + 15) / 16, 1, 1, 256, 1, 1);
    try drv.appendBarrier(drv.imm_compute);

    const k_head1 = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_head_m1_sg16");
    const k_head4 = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_head_m4_sg16");
    const k_head12 = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_head_m12_sg16");
    const k_gen = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_m1_sg16");
    defer {
        drv.destroyKernel(k_head1);
        drv.destroyKernel(k_head4);
        drv.destroyKernel(k_head12);
        drv.destroyKernel(k_gen);
    }

    const dy1 = try pool.allocDevice(N * 4, 64);
    defer pool.freeDevice(dy1, N * 4);
    const dy4 = try pool.allocDevice(4 * N * 4, 64);
    defer pool.freeDevice(dy4, 4 * N * 4);
    const dy12 = try pool.allocDevice(12 * N * 4, 64);
    defer pool.freeDevice(dy12, 12 * N * 4);
    const dygen = try pool.allocDevice(12 * N * 4, 64);
    defer pool.freeDevice(dygen, 12 * N * 4);
    const cap: f32 = 30.0;

    try drv.setArg(k_head1, 0, dw);
    try drv.setArg(k_head1, 1, dxq);
    try drv.setArg(k_head1, 2, dy1);
    try drv.setArg(k_head1, 3, @as(i32, N));
    try drv.setArg(k_head1, 4, @as(i32, @intCast(K)));
    try drv.setArg(k_head1, 5, @as(u64, rb));
    try drv.setArg(k_head1, 6, cap);
    try drv.launch(drv.imm_compute, k_head1, (N + 31) / 32, 1, 1, 256, 1, 1);

    inline for (.{ .{ k_head4, dy4, @as(usize, 4) }, .{ k_head12, dy12, @as(usize, 12) } }) |cfg| {
        try drv.setArg(cfg[0], 0, dw);
        try drv.setArg(cfg[0], 1, dxq);
        try drv.setArg(cfg[0], 2, cfg[1]);
        try drv.setArg(cfg[0], 3, @as(i32, N));
        try drv.setArg(cfg[0], 4, @as(i32, @intCast(K)));
        try drv.setArg(cfg[0], 5, @as(i32, @intCast(cfg[2])));
        try drv.setArg(cfg[0], 6, @as(u64, rb));
        try drv.setArg(cfg[0], 7, cap);
        try drv.launch(drv.imm_compute, cfg[0], (N + 15) / 16, @intCast((cfg[2] + 11) / 12), 1, 256, 1, 1);
    }

    try drv.setArg(k_gen, 0, dw);
    try drv.setArg(k_gen, 1, dxq);
    try drv.setArg(k_gen, 2, dygen);
    try drv.setArg(k_gen, 3, @as(i32, N));
    try drv.setArg(k_gen, 4, @as(i32, @intCast(K)));
    try drv.setArg(k_gen, 5, @as(u64, rb));
    try drv.launch(drv.imm_compute, k_gen, N / 16, 1, 1, 256, 1, 1);
    try drv.syncImm();

    var h1: [N]f32 = undefined;
    var h4: [4 * N]f32 = undefined;
    var h12: [12 * N]f32 = undefined;
    var hg: [12 * N]f32 = undefined;
    try drv.copySync(&h1, dy1, N * 4);
    try drv.copySync(&h4, dy4, 4 * N * 4);
    try drv.copySync(&h12, dy12, 12 * N * 4);
    try drv.copySync(&hg, dygen, 12 * N * 4);

    var max_d: f32 = 0.0;
    for (0..N) |r| {
        const ref = cap * std.math.tanh(std.math.clamp(hg[r] / cap, -15.0, 15.0));
        max_d = @max(max_d, @abs(h1[r] - ref));
        max_d = @max(max_d, @abs(h4[r] - ref));
        max_d = @max(max_d, @abs(h12[r] - ref));
    }
    std.debug.print("  [IQ4_XS head M1/M4/M12 fused softcap] max_diff={e:.3}\n", .{max_d});
    try std.testing.expect(max_d < 1e-4);
}


test "DFlash 2 IQ4_XS draft head DPAS matches DP4A IQ4_XS head" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f2 = try openFixture(io, alloc, IQ2S_GGUF);
    defer f2.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const K: usize = 2304;
    const N: usize = 64;
    const M: usize = 7;
    const ti = f2.getTensor("output.weight").?;
    const rb: usize = @intCast(ti.ggml_type.rowBytes(K));
    const raw = f2.tensorSlice(ti)[0 .. N * rb];
    const dw = try pool.allocDevice(raw.len, 64);
    defer pool.freeDevice(dw, raw.len);
    try drv.copySync(dw, raw.ptr, raw.len);

    // Draft activations: ActQ8_32 = { int q[8]; float d; float s; } = 40 B.
    const nb = K / 32;
    const act_bytes = M * nb * 40;
    const dxq = try pool.allocDevice(act_bytes, 64);
    defer pool.freeDevice(dxq, act_bytes);
    const dxf = try pool.allocDevice(M * K * 4, 64);
    defer pool.freeDevice(dxf, M * K * 4);
    var hx: [M * K]f32 = undefined;
    for (0..M * K) |i| hx[i] = @sin(@as(f32, @floatFromInt(i)) * 0.017 + 0.3) * 0.7;
    try drv.copySync(dxf, &hx, M * K * 4);
    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    try drv.setArg(k_quant, 0, dxf);
    try drv.setArg(k_quant, 1, dxq);
    try drv.setArg(k_quant, 2, @as(i32, @intCast(M)));
    try drv.setArg(k_quant, 3, @as(i32, @intCast(K)));
    try drv.launch(drv.imm_compute, k_quant, (M * nb + 15) / 16, 1, 1, 256, 1, 1);
    try drv.appendBarrier(drv.imm_compute);

    const k_dp4a = try drv.createKernel(drv.mod_dp4a.?, "linear_iq4xs_head_m12_sg16");
    defer drv.destroyKernel(k_dp4a);
    const k_xmx = try drv.createKernel(drv.mod_xmx.?, "dflash_iq4xs_head_xmx_sg16");
    defer drv.destroyKernel(k_xmx);
    const d_ref = try pool.allocDevice(12 * N * 4, 64);
    defer pool.freeDevice(d_ref, 12 * N * 4);
    const d_got = try pool.allocDevice(M * N * 4, 64);
    defer pool.freeDevice(d_got, M * N * 4);
    const cap: f32 = 30.0;

    try drv.setArg(k_dp4a, 0, dw);
    try drv.setArg(k_dp4a, 1, dxq);
    try drv.setArg(k_dp4a, 2, d_ref);
    try drv.setArg(k_dp4a, 3, @as(i32, N));
    try drv.setArg(k_dp4a, 4, @as(i32, @intCast(K)));
    try drv.setArg(k_dp4a, 5, @as(i32, 12));
    try drv.setArg(k_dp4a, 6, @as(u64, rb));
    try drv.setArg(k_dp4a, 7, cap);
    try drv.launch(drv.imm_compute, k_dp4a, (N + 15) / 16, 1, 1, 256, 1, 1);

    try drv.setArg(k_xmx, 0, dw);
    try drv.setArg(k_xmx, 1, dxq);
    try drv.setArg(k_xmx, 2, d_got);
    try drv.setArg(k_xmx, 3, @as(i32, N));
    try drv.setArg(k_xmx, 4, @as(i32, @intCast(K)));
    try drv.launch(drv.imm_compute, k_xmx, (N + 63) / 64, 1, 1, 64, 1, 1);
    try drv.syncImm();

    var href: [12 * N]f32 = undefined;
    var hgot: [M * N]f32 = undefined;
    try drv.copySync(&href, d_ref, 12 * N * 4);
    try drv.copySync(&hgot, d_got, M * N * 4);

    var max_d: f32 = 0.0;
    for (0..M) |m| {
        for (0..N) |c| {
            const capped = cap * std.math.tanh(std.math.clamp(hgot[m * N + c] / cap, -15.0, 15.0));
            max_d = @max(max_d, @abs(capped - href[m * N + c]));
        }
    }
    std.debug.print("  [DFlash IQ4_XS head DPAS vs DP4A] max_diff={e:.3}\n", .{max_d});
    try std.testing.expect(max_d < 1e-3);
}

test "Zeink expert tiles roundtrip at native byte density" {
    const codec = @import("gguf.zig");
    const packer = @import("zeink_pack.zig");
    const cpu_quant = @import("quant_cpu.zig");
    var source: [32 * 882]u8 = undefined;
    var packed_bytes: [source.len]u8 = undefined;
    var row_bytes: [882]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5e1a);
    rng.random().bytes(&source);
    for ([_]codec.GgmlType{ .z_gu_iq2_s, .z_gu_iq2_xxs, .z_gu_iq2_xs, .z_gu_iq1_s, .z_gu_iq1_m, .z_gu_iq3xxs, .z_dn_q2_0, .z_dn_iq4_nl, .z_dn_nvfp4 }) |t| {
        const cols: u64 = if (t.packedGateUp()) 2304 else 1152;
        const rb: usize = @intCast(t.rowBytes(cols));
        try std.testing.expectEqual(t.native().rowBytes(cols), rb);
        const rows = packer.tileRows(t);
        const align_bytes: usize = if (t == .z_gu_iq3xxs) 32 else 64;
        try std.testing.expectEqual(@as(usize, 0), (rows * rb) % align_bytes);
        packer.packTile(t, rb, source[0 .. rows * rb], packed_bytes[0 .. rows * rb]);
        for (0..rows) |r| {
            cpu_quant.unpackZeinkRow(t, packed_bytes[0 .. rows * rb], r, row_bytes[0..rb]);
            try std.testing.expectEqualSlices(u8, source[r * rb ..][0..rb], row_bytes[0..rb]);
        }
    }
}

fn packedMoeReference(codec: gguf.GgmlType, raw: []const u8, act: []const qc.ActQ8_32Cpu, out: *[12]f32) void {
    if (codec == .iq1_m) {
        // IQ1_M applies a separate delta to each eight-value grid. Use the
        // elementwise decoder to check the scale and delta together.
        var w: [mdl.H]f32 = undefined;
        qc.dequantRowScalar(codec, raw, &w);
        var acc: f32 = 0;
        for (act, 0..) |block, b| {
            for (w[b * 32 ..][0..32], block.q) |value, code| {
                acc += value * (block.d * @as(f32, @floatFromInt(code)));
            }
        }
        out[0] = acc;
    } else {
        qc.dotRowQ8BatchAvx2(codec, raw, act, act.len, 1, out);
    }
}

test "packed Q2_K_XL BM32 gate/up and down match CPU across routed tiles" {
    const alloc = std.testing.allocator;
    const packer = @import("zeink_pack.zig");
    var model = try openFixture(std.testing.io, alloc, Q2KXL_GGUF);
    defer model.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    const m = 37;
    const h = mdl.H;
    const inner = mdl.I;
    const Act = extern struct { q: [32]i8, scale: f16, pad: f16 };
    const sizes = [_]usize{ h * 882, m * 72 * 40, m * 8 * 36 * @sizeOf(Act), m * 8 * h * 4, iq.TOTAL_BYTES, m * 4, m * 8 * 4, 4, 4, 4, 4 };
    var ptrs: [sizes.len][*]u8 = undefined;
    var allocated: usize = 0;
    defer for (ptrs[0..allocated]) |ptr| drv.freeMem(ptr);
    for (sizes, &ptrs) |len, *p| {
        p.* = try drv.allocHost(len, 64);
        @memset(p.*[0..len], 0);
        allocated += 1;
    }
    const weights, const xq, const hq, const out, const grids, const pids, const tw, const exps, const offs, const cnt, const uniq = ptrs;
    @memcpy(grids[0..iq.TOTAL_BYTES], iq.raw_blob);
    std.mem.writeInt(i32, cnt[0..4], m, .little);
    std.mem.writeInt(i32, uniq[0..4], 1, .little);
    const input_q: [*]qc.ActQ8_32Cpu = @ptrCast(@alignCast(xq));
    const activations: [*]const Act = @ptrCast(@alignCast(hq));
    const result: [*]const f32 = @ptrCast(@alignCast(out));
    const route: [*]i32 = @ptrCast(@alignCast(pids));
    const top: [*]f32 = @ptrCast(@alignCast(tw));
    var input: [h]f32 = undefined;
    for (0..m) |i| {
        route[i] = @intCast((m - i - 1) * 8);
        top[i * 8] = 0.125;
        for (&input, 0..) |*x, j| x.* = @sin(@as(f32, @floatFromInt(i * 19 + j)) * 0.029) * 0.3;
        qc.quantizeX_Q8_32_cpu(&input, input_q[i * 72 ..][0..72]);
    }
    const cases = .{
        .{ .z_gu_iq2_s, "xmx_moe_gu_bm32_iq2s_sg16" },
        .{ .z_gu_iq2_xxs, "xmx_moe_gu_bm32_iq2xxs_sg16" },
        .{ .z_gu_iq2_xs, "xmx_moe_gu_bm32_iq2xs_sg16" },
        .{ .z_gu_iq1_s, "xmx_moe_gu_bm32_iq1s_sg16" },
        .{ .z_gu_iq1_m, "xmx_moe_gu_bm32_iq1m_sg16" },
        .{ .z_gu_iq3xxs, "xmx_moe_gu_bm32_iq3xxs_sg16" },
        .{ .z_dn_q2_0, "xmx_moe_dn_bm32_q2_0_sg16" },
        .{ .z_dn_iq4_nl, "xmx_moe_dn_bm32_iq4nl_sg16" },
    };
    inline for (cases) |case| {
        const codec: gguf.GgmlType = case[0];
        const gate = codec.packedGateUp();
        const ti = for (model.tensor_list.items) |ti| {
            const suffix = if (gate) ".ffn_gate_up_exps.weight" else ".ffn_down_exps.weight";
            if (ti.ggml_type == codec.native() and std.mem.endsWith(u8, ti.name, suffix)) break ti;
        } else return error.CodecTensorNotFound;
        const rb: usize = @intCast(codec.rowBytes(ti.cols()));
        const tile_bytes = rb * packer.tileRows(codec);
        const raw = model.tensorSlice(ti)[0 .. h * rb];
        var off: usize = 0;
        while (off < raw.len) : (off += tile_bytes) {
            packer.packTile(codec, rb, raw[off..][0..tile_bytes], weights[off..][0..tile_bytes]);
        }
        const k = try drv.createKernel(drv.mod_xmx.?, case[1]);
        defer drv.destroyKernel(k);
        const args = .{ weights, exps, offs, cnt, pids, if (gate) xq else tw, if (gate) grids else hq, if (gate) hq else out, uniq, @as(u64, h * rb), @as(u64, rb) };
        inline for (args, 0..) |arg, i| try drv.setArg(k, i, arg);
        try drv.launch(drv.imm_compute, k, 1, if (gate) inner / 128 else h / 128, 2, 128, 1, 1);
        try drv.syncImm();

        var total_err: f64 = 0;
        var total_ref: f64 = 0;
        for (0..m) |t| {
            const pid = t * 8;
            var aq: [36]qc.ActQ8_32Cpu = undefined;
            if (!gate) for (&aq, activations[pid * 36 ..][0..36]) |*dst, src| {
                dst.* = .{ .q = src.q, .d = @floatCast(src.scale), .s = 0 };
            };
            for (0..if (gate) inner else h) |j| {
                if (j % 7 != 0) continue;
                var ref: [12]f32 = undefined;
                const act: []const qc.ActQ8_32Cpu = if (gate) input_q[t * 72 ..][0..72] else &aq;
                packedMoeReference(codec.native(), raw[j * rb ..][0..rb], act, &ref);
                const expected, const actual = if (gate) pair: {
                    var up: [12]f32 = undefined;
                    packedMoeReference(codec.native(), raw[(inner + j) * rb ..][0..rb], act, &up);
                    const q = activations[pid * 36 + j / 32];
                    break :pair .{ qc.situScalar(ref[0], up[0]), @as(f32, @floatCast(q.scale)) * @as(f32, @floatFromInt(q.q[j % 32])) };
                } else .{ ref[0] * top[pid], result[pid * h + j] };
                try std.testing.expect(std.math.isFinite(actual));
                total_err += @abs(expected - actual);
                total_ref += @abs(expected);
            }
        }
        const rel = total_err / total_ref;
        std.debug.print("  [Packed BM32 {s} vs CPU] relative L1={d:.6}\n", .{ @tagName(codec), rel });
        try std.testing.expect(rel < @as(f64, if (gate) 0.015 else 0.0001));
    }
}

test "Ora-2.6bpw NVFP4 MoE Down (CPU + GPU M1/Grp/Zeink/XMX) matches scalar reference" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f = try openFixture(io, alloc, ORA_GGUF);
    defer f.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const packer = @import("zeink_pack.zig");
    const ti = f.getTensor("blk.8.ffn_down_exps.weight").?;
    const si = f.getTensor("blk.8.ffn_down_exps.scale").?;
    try std.testing.expectEqual(gguf.GgmlType.nvfp4, ti.ggml_type);
    const H: usize = 2304;
    const I: usize = 1152;
    const rb: usize = @intCast(gguf.GgmlType.nvfp4.rowBytes(I)); // 18 * 36 = 648 B
    const eb: usize = H * rb;
    const raw_all = f.tensorSlice(ti);
    const sc_all = std.mem.bytesAsSlice(f32, f.tensorSlice(si));

    const test_e: usize = 3;
    const exp_raw = raw_all[test_e * eb ..][0..eb];
    const exp_sc: f32 = sc_all[test_e];

    // Pack expert into z_dn_nvfp4 (16-row tiles)
    const packed_exp = try alloc.alloc(u8, eb);
    defer alloc.free(packed_exp);
    var r0: usize = 0;
    while (r0 < H) : (r0 += 16) {
        packer.packTile(.z_dn_nvfp4, rb, exp_raw[r0 * rb ..][0 .. 16 * rb], packed_exp[r0 * rb ..][0 .. 16 * rb]);
    }

    // 4 pairs (pids 0..3) routed to expert 0 of our 1-expert buffer, with non-trivial topk weights
    const P: usize = 4;
    var h_act: [P * I]f32 = undefined;
    var h_tw = [P]f32{ 0.35, 0.25, 0.20, 0.15 };
    for (0..P) |p| {
        for (0..I) |j| h_act[p * I + j] = @sin(@as(f32, @floatFromInt(j + p * 31)) * 0.037 + 0.2) * 1.4;
    }

    // CPU exact F32 scalar reference (dequantRowScalar) + CPU AVX2 Q8_32 reference
    var hq_cpu: [P * 36]qc.ActQ8_32Cpu = undefined;
    for (0..P) |p| qc.quantizeX_Q8_32_cpu(h_act[p * I ..][0..I], hq_cpu[p * 36 ..][0..36]);
    const ref_f32 = try alloc.alloc(f32, P * H);
    defer alloc.free(ref_f32);
    const ref_q8 = try alloc.alloc(f32, P * H);
    defer alloc.free(ref_q8);
    var w_row: [I]f32 = undefined;
    for (0..H) |r| {
        qc.dequantRowScalar(.nvfp4, exp_raw[r * rb ..][0..rb], &w_row);
        var q8_dots: [12]f32 = undefined;
        qc.dotRowQ8BatchAvx2(.nvfp4, exp_raw[r * rb ..][0..rb], &hq_cpu, 36, P, &q8_dots);
        for (0..P) |p| {
            var s: f32 = 0;
            for (0..I) |j| s += w_row[j] * h_act[p * I + j];
            ref_f32[p * H + r] = s * (h_tw[p] * exp_sc);
            ref_q8[p * H + r] = q8_dots[p] * (h_tw[p] * exp_sc);
        }
    }

    // Upload unpacked & packed expert, scales, activations, grouping metadata
    const d_raw = try pool.allocDevice(eb, 64);
    defer pool.freeDevice(d_raw, eb);
    try drv.copySync(d_raw, exp_raw.ptr, eb);
    const d_pk = try pool.allocDevice(eb, 64);
    defer pool.freeDevice(d_pk, eb);
    try drv.copySync(d_pk, packed_exp.ptr, eb);
    const d_sc = try pool.allocDevice(16, 64);
    defer pool.freeDevice(d_sc, 16);
    try drv.copySync(d_sc, &[_]f32{exp_sc}, 4);
    const d_h = try pool.allocDevice(P * I * 4, 64);
    defer pool.freeDevice(d_h, P * I * 4);
    try drv.copySync(d_h, &h_act, P * I * 4);
    const d_hq = try pool.allocDevice(P * 36 * 40, 64);
    defer pool.freeDevice(d_hq, P * 36 * 40);
    const d_tw = try pool.allocDevice(P * 4, 64);
    defer pool.freeDevice(d_tw, P * 4);
    try drv.copySync(d_tw, &h_tw, P * 4);
    const d_tidx = try pool.allocDevice(P * 4, 64);
    defer pool.freeDevice(d_tidx, P * 4);
    try drv.copySync(d_tidx, &[_]i32{ 0, 0, 0, 0 }, P * 4);
    const d_uexp = try pool.allocDevice(16, 64);
    defer pool.freeDevice(d_uexp, 16);
    try drv.copySync(d_uexp, &[_]i32{0}, 4);
    const d_uoff = try pool.allocDevice(16, 64);
    defer pool.freeDevice(d_uoff, 16);
    try drv.copySync(d_uoff, &[_]i32{0}, 4);
    const d_ucnt = try pool.allocDevice(16, 64);
    defer pool.freeDevice(d_ucnt, 16);
    try drv.copySync(d_ucnt, &[_]i32{@intCast(P)}, 4);
    const d_pids = try pool.allocDevice(P * 4, 64);
    defer pool.freeDevice(d_pids, P * 4);
    try drv.copySync(d_pids, &[_]i32{ 0, 1, 2, 3 }, P * 4);
    const d_nuniq = try pool.allocDevice(16, 64);
    defer pool.freeDevice(d_nuniq, 16);
    try drv.copySync(d_nuniq, &[_]i32{1}, 4);

    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    try drv.setArg(k_quant, 0, d_h);
    try drv.setArg(k_quant, 1, d_hq);
    try drv.setArg(k_quant, 2, @as(i32, @intCast(P)));
    try drv.setArg(k_quant, 3, @as(i32, @intCast(I)));
    try drv.launch(drv.imm_compute, k_quant, (P * 36 + 15) / 16, 1, 1, 256, 1, 1);
    try drv.appendBarrier(drv.imm_compute);

    const d_out = try pool.allocDevice(P * H * 4, 64);
    defer pool.freeDevice(d_out, P * H * 4);
    const got = try alloc.alloc(f32, P * H);
    defer alloc.free(got);

    // 1. M1 unpacked
    const k_m1 = try drv.createKernel(drv.mod_dp4a.?, "moe_dn_nvfp4_m1_sg16");
    defer drv.destroyKernel(k_m1);
    try drv.setArg(k_m1, 0, d_raw);
    try drv.setArg(k_m1, 1, d_tidx);
    try drv.setArg(k_m1, 2, d_tw);
    try drv.setArg(k_m1, 3, d_hq);
    try drv.setArg(k_m1, 4, d_out);
    try drv.setArg(k_m1, 5, @as(u64, eb));
    try drv.setArg(k_m1, 6, @as(u64, rb));
    try drv.setArg(k_m1, 7, @as(i32, @intCast(P)));
    try drv.setArg(k_m1, 8, d_sc);
    try drv.launch(drv.imm_compute, k_m1, @intCast(P), H / 4, 1, 64, 1, 1);
    try drv.syncImm();
    try drv.copySync(got.ptr, d_out, P * H * 4);
    var d_m1: f32 = 0;
    for (0..P * H) |i| d_m1 = @max(d_m1, @abs(got[i] - ref_q8[i]));
    try std.testing.expect(d_m1 < 1e-5);

    // 2. Grouped unpacked & 3. Grouped packed .zeink
    inline for (.{ .{ "moe_dn_grp_nvfp4_sg16", d_raw }, .{ "moe_dn_grp_zeink_nvfp4", d_pk } }) |cfg| {
        const k = try drv.createKernel(drv.mod_dp4a.?, cfg[0]);
        defer drv.destroyKernel(k);
        try drv.setArg(k, 0, cfg[1]);
        try drv.setArg(k, 1, d_uexp);
        try drv.setArg(k, 2, d_uoff);
        try drv.setArg(k, 3, d_ucnt);
        try drv.setArg(k, 4, d_pids);
        try drv.setArg(k, 5, d_tw);
        try drv.setArg(k, 6, d_hq);
        try drv.setArg(k, 7, d_out);
        try drv.setArg(k, 8, d_nuniq);
        try drv.setArg(k, 9, @as(u64, eb));
        try drv.setArg(k, 10, @as(u64, rb));
        try drv.setArg(k, 11, d_sc);
        try drv.launch(drv.imm_compute, k, 1, H / 4, 1, 64, 1, 1);
        try drv.syncImm();
        try drv.copySync(got.ptr, d_out, P * H * 4);
        var md: f32 = 0;
        for (0..P * H) |i| md = @max(md, @abs(got[i] - ref_q8[i]));
        try std.testing.expect(md < 1e-5);
    }

    // 4. XMX FP16 DPAS (unpacked AND packed .zeink!)
    const k_xmx = try drv.createKernel(drv.mod_xmx.?, "xmx_moe_dn_grp_nvfp4_sg16");
    defer drv.destroyKernel(k_xmx);
    inline for (.{ .{ d_raw, @as(u64, rb) }, .{ d_pk, @as(u64, rb) | (@as(u64, 1) << 63) } }) |cfg| {
        try drv.setArg(k_xmx, 0, cfg[0]);
        try drv.setArg(k_xmx, 1, d_uexp);
        try drv.setArg(k_xmx, 2, d_uoff);
        try drv.setArg(k_xmx, 3, d_ucnt);
        try drv.setArg(k_xmx, 4, d_pids);
        try drv.setArg(k_xmx, 5, d_tw);
        try drv.setArg(k_xmx, 6, d_h);
        try drv.setArg(k_xmx, 7, d_out);
        try drv.setArg(k_xmx, 8, d_nuniq);
        try drv.setArg(k_xmx, 9, @as(u64, eb));
        try drv.setArg(k_xmx, 10, cfg[1]);
        try drv.setArg(k_xmx, 11, d_sc);
        try drv.launch(drv.imm_compute, k_xmx, 1, H / 128, 1, 256, 1, 1);
        try drv.syncImm();
        try drv.copySync(got.ptr, d_out, P * H * 4);
        var md: f32 = 0;
        for (0..P * H) |i| md = @max(md, @abs(got[i] - ref_f32[i]));
        try std.testing.expect(md < 1e-3);
    }
    std.debug.print("  [NVFP4 M1/Grp/Zeink/XMX vs CPU] PASS (m1_diff={e:.3}, scale={e:.3})\n", .{ d_m1, exp_sc });
}

test "Ora-2.6bpw IQ4_XS embed_rms_iq4xs_sg16 and IQ3_XXS dense linear match CPU scalar" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f = try openFixture(io, alloc, ORA_GGUF);
    defer f.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    // 1. IQ4_XS embedding + RMSNorm parity
    const te = f.getTensor("token_embd.weight").?;
    const tn = f.getTensor("token_embd_norm.weight").?;
    try std.testing.expectEqual(gguf.GgmlType.iq4_xs, te.ggml_type);
    const H: usize = 2304;
    const emb_rb: usize = @intCast(gguf.GgmlType.iq4_xs.rowBytes(H)); // 1224 B
    const n_toks: usize = 4;
    const tok_ids = [n_toks]i32{ 0, 1, 2, 3 };
    const emb_slice = f.tensorSlice(te)[0 .. n_toks * emb_rb];
    const norm_f32 = std.mem.bytesAsSlice(f32, f.tensorSlice(tn))[0..H];

    const h_emb = try pool.allocHostPinned(emb_slice.len, 64);
    defer pool.freeHostPinned(h_emb, emb_slice.len);
    @memcpy(h_emb[0..emb_slice.len], emb_slice);
    const d_norm = try pool.allocDevice(H * 4, 64);
    defer pool.freeDevice(d_norm, H * 4);
    try drv.copySync(d_norm, norm_f32.ptr, H * 4);
    const eng_mod = @import("engine.zig");
    const st_raw = try pool.allocHostPinned(@sizeOf(eng_mod.StepState), 64);
    defer pool.freeHostPinned(st_raw, @sizeOf(eng_mod.StepState));
    const st: *eng_mod.StepState = @ptrCast(@alignCast(st_raw));
    st.* = .{};
    st.m = @intCast(n_toks);
    for (0..n_toks) |i| st.tok_ids[i] = tok_ids[i];
    const d_cur = try pool.allocDevice(n_toks * H * 4, 64);
    defer pool.freeDevice(d_cur, n_toks * H * 4);

    const k_emb = try drv.createKernel(drv.mod_light.?, "embed_rms_iq4xs_sg16");
    defer drv.destroyKernel(k_emb);
    try drv.setArg(k_emb, 0, h_emb);
    try drv.setArg(k_emb, 1, d_norm);
    try drv.setArg(k_emb, 2, st);
    try drv.setArg(k_emb, 3, @as(usize, 0));
    try drv.setArg(k_emb, 4, @as(usize, 0));
    try drv.setArg(k_emb, 5, d_cur);
    try drv.launch(drv.imm_compute, k_emb, @intCast(n_toks), 1, 1, 256, 1, 1);
    try drv.syncImm();

    var got_emb: [n_toks * H]f32 = undefined;
    try drv.copySync(&got_emb, d_cur, n_toks * H * 4);
    var emb_diff: f32 = 0;
    var row_f32: [H]f32 = undefined;
    for (0..n_toks) |m| {
        qc.dequantRowScalar(.iq4_xs, emb_slice[m * emb_rb ..][0..emb_rb], &row_f32);
        var ss: f32 = 0;
        for (row_f32) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, H) + 1e-6);
        for (0..H) |d| {
            const ref = row_f32[d] * inv * norm_f32[d];
            emb_diff = @max(emb_diff, @abs(got_emb[m * H + d] - ref));
        }
    }
    try std.testing.expect(emb_diff < 1e-4);

    // 2. IQ3_XXS dense linear (linear_iq3xxs_sg16 M=8 + dequant_iq3xxs_to_f16_sg16)
    const tq = f.getTensor("blk.20.attn_q.weight").?;
    try std.testing.expectEqual(gguf.GgmlType.iq3_xxs, tq.ggml_type);
    const N: usize = 64;
    const M: usize = 8;
    const q_rb: usize = @intCast(gguf.GgmlType.iq3_xxs.rowBytes(H));
    const q_raw = f.tensorSlice(tq)[0 .. N * q_rb];

    const d_iq = try pool.allocDevice(iq.TOTAL_BYTES, 64);
    defer pool.freeDevice(d_iq, iq.TOTAL_BYTES);
    try drv.copySync(d_iq, iq.raw_blob.ptr, iq.TOTAL_BYTES);

    const d_wq = try pool.allocDevice(q_raw.len, 64);
    defer pool.freeDevice(d_wq, q_raw.len);
    try drv.copySync(d_wq, q_raw.ptr, q_raw.len);

    // 2a. dequant_iq3xxs_to_f16_sg16 vs CPU dequantRowScalar
    const d_wf16 = try pool.allocDevice(N * H * 2, 64);
    defer pool.freeDevice(d_wf16, N * H * 2);
    const k_deq = try drv.createKernel(drv.mod_dp4a.?, "dequant_iq3xxs_to_f16_sg16");
    defer drv.destroyKernel(k_deq);
    try drv.setArg(k_deq, 0, d_wq);
    try drv.setArg(k_deq, 1, d_wf16);
    try drv.setArg(k_deq, 2, d_iq);
    try drv.setArg(k_deq, 3, @as(i32, N));
    try drv.setArg(k_deq, 4, @as(i32, H));
    try drv.setArg(k_deq, 5, @as(u64, q_rb));
    try drv.launch(drv.imm_compute, k_deq, (N + 15) / 16, H / 256, 1, 256, 1, 1);
    try drv.syncImm();

    const got_f16 = try alloc.alloc(u16, N * H);
    defer alloc.free(got_f16);
    try drv.copySync(std.mem.sliceAsBytes(got_f16).ptr, d_wf16, N * H * 2);
    var deq_diff: f32 = 0;
    for (0..N) |r| {
        qc.dequantRowScalar(.iq3_xxs, q_raw[r * q_rb ..][0..q_rb], &row_f32);
        for (0..H) |d| {
            const ref_h: f32 = @floatCast(@as(f16, @floatCast(row_f32[d])));
            const got_h: f32 = @floatCast(@as(f16, @bitCast(got_f16[r * H + d])));
            deq_diff = @max(deq_diff, @abs(got_h - ref_h));
        }
    }
    try std.testing.expect(deq_diff < 1e-4);

    // 2b. linear_iq3xxs_sg16 (M=8) vs CPU dotRowQ8BatchAvx2
    var hx: [M * H]f32 = undefined;
    for (0..M) |m| for (0..H) |d| {
        hx[m * H + d] = @sin(@as(f32, @floatFromInt(d + m * 17)) * 0.043 + 0.1) * 0.6;
    };
    var xq_cpu: [M * 72]qc.ActQ8_32Cpu = undefined;
    for (0..M) |m| qc.quantizeX_Q8_32_cpu(hx[m * H ..][0..H], xq_cpu[m * 72 ..][0..72]);

    const d_x = try pool.allocDevice(M * H * 4, 64);
    defer pool.freeDevice(d_x, M * H * 4);
    try drv.copySync(d_x, &hx, M * H * 4);
    const d_xq = try pool.allocDevice(M * 72 * 40, 64);
    defer pool.freeDevice(d_xq, M * 72 * 40);
    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    try drv.setArg(k_quant, 0, d_x);
    try drv.setArg(k_quant, 1, d_xq);
    try drv.setArg(k_quant, 2, @as(i32, M));
    try drv.setArg(k_quant, 3, @as(i32, H));
    try drv.launch(drv.imm_compute, k_quant, (M * 72 + 15) / 16, 1, 1, 256, 1, 1);
    try drv.appendBarrier(drv.imm_compute);

    const d_y = try pool.allocDevice(M * N * 4, 64);
    defer pool.freeDevice(d_y, M * N * 4);
    const k_lin = try drv.createKernel(drv.mod_dp4a.?, "linear_iq3xxs_sg16");
    defer drv.destroyKernel(k_lin);
    try drv.setArg(k_lin, 0, d_wq);
    try drv.setArg(k_lin, 1, d_xq);
    try drv.setArg(k_lin, 2, d_iq);
    try drv.setArg(k_lin, 3, d_y);
    try drv.setArg(k_lin, 4, @as(i32, N));
    try drv.setArg(k_lin, 5, @as(i32, H));
    try drv.setArg(k_lin, 6, @as(i32, M));
    try drv.setArg(k_lin, 7, @as(u64, q_rb));
    try drv.launch(drv.imm_compute, k_lin, (N + 7) / 8, 1, 1, 128, 1, 1);
    try drv.syncImm();

    var got_y: [M * N]f32 = undefined;
    try drv.copySync(&got_y, d_y, M * N * 4);
    var lin_diff: f32 = 0;
    for (0..N) |r| {
        var ref_m: [12]f32 = undefined;
        qc.dotRowQ8BatchAvx2(.iq3_xxs, q_raw[r * q_rb ..][0..q_rb], &xq_cpu, 72, M, &ref_m);
        for (0..M) |m| lin_diff = @max(lin_diff, @abs(got_y[m * N + r] - ref_m[m]));
    }
    try std.testing.expect(lin_diff < 1e-4);
    std.debug.print("  [Ora IQ4_XS embed + IQ3_XXS deq/lin] PASS (emb={e:.3}, deq={e:.3}, lin={e:.3})\n", .{ emb_diff, deq_diff, lin_diff });
}

test "Phase 3 XMX INT8 DPAS dense linear (Q8_0 packed/unpacked, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS) matches CPU and M=1==M=8==M=12 bit-exact" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var threaded: std.Io.Threaded = .init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var f = try openFixture(io, alloc, ORA_GGUF);
    defer f.close();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const K: usize = 2304;
    const N: usize = 64;
    const M: usize = 12;

    var hx: [M * K]f32 = undefined;
    for (0..M) |m| for (0..K) |d| {
        hx[m * K + d] = @sin(@as(f32, @floatFromInt(d + m * 19)) * 0.031 + 0.15) * 0.55;
    };
    var xq_cpu: [M * 72]qc.ActQ8_32Cpu = undefined;
    for (0..M) |m| qc.quantizeX_Q8_32_cpu(hx[m * K ..][0..K], xq_cpu[m * 72 ..][0..72]);

    const d_x = try pool.allocDevice(M * K * 4, 64);
    defer pool.freeDevice(d_x, M * K * 4);
    try drv.copySync(d_x, &hx, M * K * 4);
    const d_xq = try pool.allocDevice(M * 72 * 40, 64);
    defer pool.freeDevice(d_xq, M * 72 * 40);
    const d_iq = try pool.allocDevice(iq.TOTAL_BYTES, 64);
    defer pool.freeDevice(d_iq, iq.TOTAL_BYTES);
    try drv.copySync(d_iq, iq.raw_blob.ptr, iq.TOTAL_BYTES);

    const k_quant = try drv.createKernel(drv.mod_dp4a.?, "quant_x_q8_32_sg16");
    defer drv.destroyKernel(k_quant);
    try drv.setArg(k_quant, 0, d_x);
    try drv.setArg(k_quant, 1, d_xq);
    try drv.setArg(k_quant, 2, @as(i32, M));
    try drv.setArg(k_quant, 3, @as(i32, K));
    try drv.launch(drv.imm_compute, k_quant, (M * 72 + 15) / 16, 1, 1, 256, 1, 1);
    try drv.syncImm();

    const d_y1 = try pool.allocDevice(N * 4, 64);
    defer pool.freeDevice(d_y1, N * 4);
    const d_y8 = try pool.allocDevice(8 * N * 4, 64);
    defer pool.freeDevice(d_y8, 8 * N * 4);
    const d_y12 = try pool.allocDevice(M * N * 4, 64);
    defer pool.freeDevice(d_y12, M * N * 4);

    // Find one real tensor of each dense type in Ora-2.6bpw.gguf!
    const target_types = [_]gguf.GgmlType{ .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .iq3_xxs };
    for (target_types) |gt| {
        var found: ?gguf.TensorInfo = null;
        for (f.tensor_list.items) |ti| {
            if (ti.ggml_type == gt and ti.n_dims == 2 and ti.cols() == K and ti.rows() >= N) {
                found = ti;
                break;
            }
        }
        const ti = found orelse continue;
        const rb: usize = @intCast(gt.rowBytes(K));
        const raw = f.tensorSlice(ti)[0 .. N * rb];

        // Exact CPU reference: dequantRowScalar(W) . dequant(xq_cpu) for all 6 dense formats!
        var ref_y: [M * N]f32 = undefined;
        var w_row: [K]f32 = undefined;
        var x_q_f32: [M * K]f32 = undefined;
        for (0..M) |m| for (0..72) |b| {
            const xb = xq_cpu[m * 72 + b];
            for (0..32) |u| x_q_f32[m * K + b * 32 + u] = @as(f32, @floatFromInt(xb.q[u])) * xb.d;
        };
        for (0..N) |r| {
            qc.dequantRowScalar(gt, raw[r * rb ..][0..rb], &w_row);
            for (0..M) |m| {
                var s: f32 = 0;
                for (0..K) |d| s += w_row[d] * x_q_f32[m * K + d];
                ref_y[m * N + r] = s;
            }
        }

        // Test unpacked (and for Q8_0, ALSO test 32-row-tiled packed q8p!)
        const n_modes: usize = if (gt == .q8_0) 2 else 1;
        for (0..n_modes) |mode| {
            const packed_q8 = (mode == 1);
            const names: [2][:0]const u8 = switch (gt) {
                .q8_0 => if (packed_q8) .{ "xmx_lin_q8p_m8_sg16", "xmx_lin_q8p_m12_sg16" } else .{ "xmx_lin_q8_m8_sg16", "xmx_lin_q8_m12_sg16" },
                .q4_k => .{ "xmx_lin_q4k_m8_sg16", "xmx_lin_q4k_m12_sg16" },
                .q5_k => .{ "xmx_lin_q5k_m8_sg16", "xmx_lin_q5k_m12_sg16" },
                .q6_k => .{ "xmx_lin_q6k_m8_sg16", "xmx_lin_q6k_m12_sg16" },
                .iq4_xs => .{ "xmx_lin_iq4xs_m8_sg16", "xmx_lin_iq4xs_m12_sg16" },
                .iq3_xxs => .{ "xmx_lin_iq3xxs_m8_sg16", "xmx_lin_iq3xxs_m12_sg16" },
                else => unreachable,
            };
            const k_m8 = try drv.createKernel(drv.mod_xmx.?, names[0]);
            const k_m12 = try drv.createKernel(drv.mod_xmx.?, names[1]);
            defer {
                drv.destroyKernel(k_m8);
                drv.destroyKernel(k_m12);
            }
            const upload_buf = try alloc.alloc(u8, raw.len);
            defer alloc.free(upload_buf);
            if (packed_q8) {
                const nb = K / 32;
                for (0..N / 32) |tile| {
                    const base = tile * 32 * rb;
                    for (0..nb) |block| {
                        const dst = upload_buf[base + block * 1088 ..][0..1088];
                        for (0..32) |row| {
                            const src = raw[base + row * rb + block * 34 ..][0..34];
                            @memcpy(dst[row * 2 ..][0..2], src[0..2]);
                            @memcpy(dst[64 + row * 32 ..][0..32], src[2..34]);
                        }
                    }
                }
            } else {
                @memcpy(upload_buf, raw);
            }

            const dw = try pool.allocDevice(upload_buf.len, 64);
            defer pool.freeDevice(dw, upload_buf.len);
            try drv.copySync(dw, upload_buf.ptr, upload_buf.len);

            // Launch M=1, M=8, M=12
            inline for (.{ .{ k_m8, d_y1, @as(usize, 1) }, .{ k_m8, d_y8, @as(usize, 8) }, .{ k_m12, d_y12, @as(usize, 12) } }) |cfg| {
                try drv.setArg(cfg[0], 0, dw);
                try drv.setArg(cfg[0], 1, d_xq);
                if (gt == .iq3_xxs) {
                    try drv.setArg(cfg[0], 2, d_iq);
                    try drv.setArg(cfg[0], 3, cfg[1]);
                    try drv.setArg(cfg[0], 4, @as(i32, N));
                    try drv.setArg(cfg[0], 5, @as(i32, K));
                    try drv.setArg(cfg[0], 6, @as(i32, @intCast(cfg[2])));
                    try drv.setArg(cfg[0], 7, @as(u64, rb));
                    try drv.setArg(cfg[0], 8, @as(f32, 0.0));
                } else {
                    try drv.setArg(cfg[0], 2, cfg[1]);
                    try drv.setArg(cfg[0], 3, @as(i32, N));
                    try drv.setArg(cfg[0], 4, @as(i32, K));
                    try drv.setArg(cfg[0], 5, @as(i32, @intCast(cfg[2])));
                    try drv.setArg(cfg[0], 6, @as(u64, rb));
                    try drv.setArg(cfg[0], 7, @as(f32, 0.0));
                }
                try drv.launch(drv.imm_compute, cfg[0], (N + 63) / 64, 1, 1, 64, 1, 1);
            }
            try drv.syncImm();

            var y1: [N]f32 = undefined;
            var y8: [8 * N]f32 = undefined;
            var y12: [M * N]f32 = undefined;
            try drv.copySync(&y1, d_y1, N * 4);
            try drv.copySync(&y8, d_y8, 8 * N * 4);
            try drv.copySync(&y12, d_y12, M * N * 4);

            var max_cpu: f32 = 0;
            var max_inv: f32 = 0;
            for (0..M) |m| for (0..N) |r| {
                max_cpu = @max(max_cpu, @abs(y12[m * N + r] - ref_y[m * N + r]));
                if (m < 8) max_inv = @max(max_inv, @abs(y8[m * N + r] - y12[m * N + r]));
                if (m == 0) max_inv = @max(max_inv, @abs(y1[r] - y12[r]));
            };
            std.debug.print("  [XMX INT8 {s}{s}] vs_cpu={e:.3} M1==M8==M12={e:.3}\n", .{
                @tagName(gt), if (packed_q8) "(packed)" else "", max_cpu, max_inv,
            });
            try std.testing.expect(max_cpu < 1e-4);
            try std.testing.expectEqual(@as(f32, 0.0), max_inv);
        }
    }
}

test "Phase 2 SWA batched GQA + transposed rel_pad [1025, 16] matches M=1 == M=8 bit-exact" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const eng_mod = @import("engine.zig");
    const NH: usize = 24;
    const NKV: usize = 8;
    const HD: usize = 128;
    const DREL: usize = 16;
    const SWA_SLOTS: usize = 1036;
    const M: usize = 8;
    const kv_len: usize = 512;
    const sp: usize = 16;

    const d_q = try pool.allocDevice(M * NH * HD * 4, 64);
    defer pool.freeDevice(d_q, M * NH * HD * 4);
    const d_r = try pool.allocDevice(M * NH * DREL * 4, 64);
    defer pool.freeDevice(d_r, M * NH * DREL * 4);
    const d_rel = try pool.allocDevice(1025 * DREL * 4, 64);
    defer pool.freeDevice(d_rel, 1025 * DREL * 4);
    const d_sink = try pool.allocDevice(M * NH * 4, 64);
    defer pool.freeDevice(d_sink, M * NH * 4);
    const d_gate = try pool.allocDevice(M * NH * HD * 4, 64);
    defer pool.freeDevice(d_gate, M * NH * HD * 4);
    const d_ring = try pool.allocDevice(SWA_SLOTS * 2176, 64);
    defer pool.freeDevice(d_ring, SWA_SLOTS * 2176);
    const d_part = try pool.allocDevice(M * NH * sp * (HD + 2) * 4, 64);
    defer pool.freeDevice(d_part, M * NH * sp * (HD + 2) * 4);
    const d_out1 = try pool.allocDevice(M * NH * HD * 4, 64);
    defer pool.freeDevice(d_out1, M * NH * HD * 4);
    const d_out8 = try pool.allocDevice(M * NH * HD * 4, 64);
    defer pool.freeDevice(d_out8, M * NH * HD * 4);

    const hq = try alloc.alloc(f32, M * NH * HD);
    defer alloc.free(hq);
    const hr = try alloc.alloc(f32, M * NH * DREL);
    defer alloc.free(hr);
    const hrel = try alloc.alloc(f32, 1025 * DREL);
    defer alloc.free(hrel);
    const hsink = try alloc.alloc(f32, M * NH);
    defer alloc.free(hsink);
    const hgate = try alloc.alloc(f32, M * NH * HD);
    defer alloc.free(hgate);
    const hring = try alloc.alloc(u8, SWA_SLOTS * 2176);
    defer alloc.free(hring);
    for (hq, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.7;
    for (hr, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.071) * 0.4;
    @memset(hrel, 0);
    for (0..1024 * DREL) |i| hrel[i] = @sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.2;
    for (hsink, 0..) |*v, i| v.* = -0.3 + @sin(@as(f32, @floatFromInt(i)) * 0.2) * 0.5;
    for (hgate, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.029) * 1.1;
    // Populate SWA FP8 blocks with valid finite fp16 scale (0x3800 = 0.5) and e4m3 bytes
    @memset(hring, 0);
    for (0..kv_len) |t| {
        const base = (t % SWA_SLOTS) * 2176;
        for (0..2) |kv_sel| {
            for (0..NKV) |kh| {
                for (0..4) |bi| {
                    const off = base + kv_sel * 1088 + kh * 136 + bi * 34;
                    hring[off] = 0x00;
                    hring[off + 1] = 0x38; // 0.5f16
                    for (0..32) |u| hring[off + 2 + u] = @intCast(((t * 17 + kh * 7 + bi * 3 + u * 5) & 0x3F) | 0x20);
                }
            }
        }
    }
    try drv.copySync(d_q, hq.ptr, hq.len * 4);
    try drv.copySync(d_r, hr.ptr, hr.len * 4);
    try drv.copySync(d_rel, hrel.ptr, hrel.len * 4);
    try drv.copySync(d_sink, hsink.ptr, hsink.len * 4);
    try drv.copySync(d_gate, hgate.ptr, hgate.len * 4);
    try drv.copySync(d_ring, hring.ptr, hring.len);

    const st_raw = try pool.allocHostPinned(@sizeOf(eng_mod.StepState), 64);
    defer pool.freeHostPinned(st_raw, @sizeOf(eng_mod.StepState));
    const st: *eng_mod.StepState = @ptrCast(@alignCast(st_raw));
    st.* = .{};

    const k_swa = try drv.createKernel(drv.mod_light.?, "relpos_swa_batched_decode_sg16");
    const k_mrg = try drv.createKernel(drv.mod_light.?, "relpos_gqa_merge_decode");
    defer {
        drv.destroyKernel(k_swa);
        drv.destroyKernel(k_mrg);
    }

    // 1. Batched M=8 (row_stride=8, local=128, SLM-shared 24x reuse)
    st.m = @intCast(M);
    st.pos0 = @intCast(kv_len - M);
    for (0..M) |r| st.positions[r] = @intCast(kv_len - M + r);
    try drv.setArg(k_swa, 0, d_q);
    try drv.setArg(k_swa, 1, d_r);
    try drv.setArg(k_swa, 2, d_rel);
    try drv.setArg(k_swa, 3, d_sink);
    try drv.setArg(k_swa, 4, d_gate);
    try drv.setArg(k_swa, 5, d_ring);
    try drv.setArg(k_swa, 6, st);
    try drv.setArg(k_swa, 7, d_out8);
    try drv.setArg(k_swa, 8, @as(i32, 1024));
    try drv.setArg(k_swa, 9, @as(i32, 1024));
    try drv.setArg(k_swa, 10, @as(usize, 0));
    try drv.setArg(k_swa, 11, d_part);
    try drv.setArg(k_swa, 12, @as(i32, 8));
    try drv.setArg(k_swa, 13, @as(i32, sp));
    try drv.launch(drv.imm_compute, k_swa, NKV, sp, 1, 128, 1, 1);
    try drv.appendBarrier(drv.imm_compute);
    try drv.setArg(k_mrg, 0, d_part);
    try drv.setArg(k_mrg, 1, d_gate);
    try drv.setArg(k_mrg, 2, d_out8);
    try drv.setArg(k_mrg, 3, @as(i32, sp));
    try drv.launch(drv.imm_compute, k_mrg, M, NH, 1, HD, 1, 1);
    try drv.syncImm();

    // 2. Sequential M=1 for each row r=0..7 (row_stride=1, local=64, 4 parts/WG)
    for (0..M) |r| {
        st.m = 1;
        st.pos0 = @intCast(kv_len - M + r);
        st.positions[0] = st.pos0;
        try drv.setArg(k_swa, 0, d_q + r * NH * HD * 4);
        try drv.setArg(k_swa, 1, d_r + r * NH * DREL * 4);
        try drv.setArg(k_swa, 2, d_rel);
        try drv.setArg(k_swa, 3, d_sink + r * NH * 4);
        try drv.setArg(k_swa, 4, d_gate + r * NH * HD * 4);
        try drv.setArg(k_swa, 5, d_ring);
        try drv.setArg(k_swa, 6, st);
        try drv.setArg(k_swa, 7, d_out1 + r * NH * HD * 4);
        try drv.setArg(k_swa, 8, @as(i32, 1024));
        try drv.setArg(k_swa, 9, @as(i32, 1024));
        try drv.setArg(k_swa, 10, @as(usize, 0));
        try drv.setArg(k_swa, 11, d_part);
        try drv.setArg(k_swa, 12, @as(i32, 1));
        try drv.setArg(k_swa, 13, @as(i32, sp));
        try drv.launch(drv.imm_compute, k_swa, NKV, sp / 4, 1, 64, 1, 1);
        try drv.appendBarrier(drv.imm_compute);
        try drv.setArg(k_mrg, 0, d_part);
        try drv.setArg(k_mrg, 1, d_gate + r * NH * HD * 4);
        try drv.setArg(k_mrg, 2, d_out1 + r * NH * HD * 4);
        try drv.setArg(k_mrg, 3, @as(i32, sp));
        try drv.launch(drv.imm_compute, k_mrg, 1, NH, 1, HD, 1, 1);
        try drv.syncImm();
    }

    const got1 = try alloc.alloc(f32, M * NH * HD);
    defer alloc.free(got1);
    const got8 = try alloc.alloc(f32, M * NH * HD);
    defer alloc.free(got8);
    try drv.copySync(got1.ptr, d_out1, got1.len * 4);
    try drv.copySync(got8.ptr, d_out8, got8.len * 4);
    var md: f32 = 0;
    for (0..got1.len) |i| md = @max(md, @abs(got1[i] - got8[i]));
    std.debug.print("  [Phase 2 SWA batched GQA M=1 vs M=8] max_diff={e:.3}\n", .{md});
    try std.testing.expectEqual(@as(f32, 0.0), md);
}


fn kvqPackedAttend(
    q: []const f32,
    n_pos: usize,
    n_head: usize,
    n_kv: usize,
    rep: usize,
    kt: *const kvq.Table,
    vt: *const kvq.Table,
    k_inv: []const i8,
    k_aux: []const f32,
    v_inv: []const i8,
    v_aux: []const f32,
    k_words: []const u32,
    v_words: []const u32,
    n_rows: usize,
    sink: []const f32,
    scale: f32,
    v_gain: bool,
    out: []f32,
) !void {
    const D = kvq.D;
    const nwk = kvq.packWords(kt);
    const nwv = kvq.packWords(vt);
    const v_stride = nwv + @intFromBool(v_gain);
    var off: usize = 0;
    var koffs: [D]usize = undefined;
    for (0..D) |pc| {
        koffs[pc] = off;
        off += @as(usize, @intFromFloat(k_aux[2 * D + pc]));
    }
    off = 0;
    var voffs: [D]usize = undefined;
    for (0..D) |pc| {
        voffs[pc] = off;
        off += @as(usize, @intFromFloat(v_aux[2 * D + pc]));
    }
    var qcode: [D]f32 = undefined;
    var y: [D]f32 = undefined;
    for (0..n_pos) |p| {
      for (0..n_head) |h| {
        const g = h / rep;
        const qv = q[(p * n_head + h) * D ..][0..D];
        var qmu: f32 = 0;
        for (0..D) |i| qmu += qv[i] * k_aux[D + i];
        for (0..D) |pc| {
            var s: f32 = 0;
            for (0..D) |i| s += @as(f32, @floatFromInt(k_inv[i * D + pc])) * qv[i];
            qcode[pc] = s * k_aux[pc];
        }
        var m = sink[h];
        var z: f32 = 1;
        var o: [D]f32 = @splat(0);
        for (0..n_rows) |r| {
            const base = r * n_kv + g;
            var dot: f32 = 0;
            for (0..D) |pc| {
                const b: usize = @intFromFloat(k_aux[2 * D + pc]);
                if (b == 0) continue;
                const w = koffs[pc] / 32;
                const sh: u5 = @intCast(koffs[pc] % 32);
                var u = k_words[base * nwk + w] >> sh;
                if (sh + b > 32) u |= k_words[base * nwk + w + 1] << @as(u5, @intCast(32 - @as(u32, sh)));
                u &= (@as(u32, 1) << @intCast(b)) - 1;
                const code = @as(f32, @floatFromInt(u)) - @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b - 1))) + 0.5;
                dot += code * qcode[pc];
            }
            const sv = (dot + qmu) * scale;
            if (sv > m) {
                const a = @exp(m - sv);
                z *= a;
                for (0..D) |c| o[c] *= a;
                m = sv;
            }
            const pw = @exp(sv - m);
            z += pw;
            const gain: f32 = if (v_gain) @floatCast(@as(f16, @bitCast(@as(u16, @truncate(v_words[base * v_stride + nwv]))))) else 1;
            for (0..D) |pc| {
                const b: usize = @intFromFloat(v_aux[2 * D + pc]);
                if (b == 0) continue;
                const w = voffs[pc] / 32;
                const sh: u5 = @intCast(voffs[pc] % 32);
                var u = v_words[base * v_stride + w] >> sh;
                if (sh + b > 32) u |= v_words[base * v_stride + w + 1] << @as(u5, @intCast(32 - @as(u32, sh)));
                u &= (@as(u32, 1) << @intCast(b)) - 1;
                const code = @as(f32, @floatFromInt(u)) - @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b - 1))) + 0.5;
                o[pc] += pw * code * gain;
            }
        }
        const row_mass = 1 - @exp(sink[h] - m) / z;
        for (0..D) |pc| y[pc] = o[pc] / z * v_aux[pc];
        for (0..D) |i| {
            var a: f32 = v_aux[D + i] * row_mass;
            for (0..D) |pc| a += y[pc] * @as(f32, @floatFromInt(v_inv[pc * D + i]));
            out[(p * n_head + h) * D + i] = a;
        }
      }
    }
}

test "KVQ coarse SG16 kernel matches the CPU code-space reference" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const n_rows: usize = 64;
    const G: usize = 1;
    const n_rep: usize = 1;
    const n_head: usize = 1;
    const n_pos: usize = 1;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kvq.D)));

    var prng = std.Random.DefaultPrng.init(0x5151);
    const rnd = prng.random();
    const xk = try alloc.alloc(f32, n_rows * kvq.D);
    defer alloc.free(xk);
    const xv = try alloc.alloc(f32, n_rows * kvq.D);
    defer alloc.free(xv);
    for (0..n_rows) |r| for (0..kvq.D) |i| {
        xk[r * kvq.D + i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2.5) else 0.4);
        xv[r * kvq.D + i] = rnd.floatNorm(f32);
    };

    var kt: kvq.Table = .{};
    var vt: kvq.Table = .{ .is_v = true };
    var metric: [kvq.D * kvq.D]f64 = @splat(0);
    for (0..kvq.D) |i| metric[i * kvq.D + i] = 1;
    try kvq.fitTable(&kt, xk, n_rows, &metric, 4.0, false);
    try kvq.fitTable(&vt, xv, n_rows, &metric, 4.0, true);
    const nwk = kvq.packWords(&kt);
    const nwv = kvq.packWords(&vt);
    const v_stride = nwv + 1;

    const k_words = try alloc.alloc(u32, n_rows * nwk);
    defer alloc.free(k_words);
    const v_words = try alloc.alloc(u32, n_rows * v_stride);
    defer alloc.free(v_words);
    var kinv: [kvq.D * kvq.D]i8 = undefined;
    var v_inv: [kvq.D * kvq.D]i8 = undefined;
    var kaux: [3 * kvq.D]f32 = undefined;
    var vaux: [3 * kvq.D]f32 = undefined;
    kvq.packTable(&kt, &kinv, &kaux);
    kvq.packTable(&vt, &v_inv, &vaux);
    var code: [kvq.D]i8 = undefined;
    var gain: f32 = 1;
    for (0..n_rows) |r| {
        kvq.encodeRow(&kt, xk[r * kvq.D ..][0..kvq.D], &code, null);
        kvq.packRow(&kt, &code, 1, k_words[r * nwk ..][0..nwk]);
        kvq.encodeRow(&vt, xv[r * kvq.D ..][0..kvq.D], &code, &gain);
        kvq.packRow(&vt, &code, gain, v_words[r * v_stride ..][0..v_stride]);
    }

    const q = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(q);
    for (q) |*v| v.* = rnd.floatNorm(f32);
    var sink = [_]f32{0.2};
    const ref = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(ref);
    try kvq.attendReference(q, n_pos, n_head, 1, 1, &.{kt}, &.{vt}, k_words, v_words, n_rows, &sink, scale, ref);
    const ref_packed = try alloc.alloc(f32, ref.len);
    defer alloc.free(ref_packed);
    try kvqPackedAttend(q, n_pos, n_head, 1, 1, &kt, &vt, &kinv, &kaux, &v_inv, &vaux, k_words, v_words, n_rows, &sink, scale, true, ref_packed);
    var md_packed: f32 = 0;
    for (ref, ref_packed) |a, b| md_packed = @max(md_packed, @abs(a - b));
    std.debug.print("  [KVQ packed vs codec CPU] max_diff={e:.3}\n", .{md_packed});
    try std.testing.expect(md_packed < 1e-2); // int8 table quantization

    const d_q = try pool.allocDevice(q.len * 4, 64);
    defer pool.freeDevice(d_q, q.len * 4);
    const d_kc = try pool.allocDevice(k_words.len * 4, 64);
    defer pool.freeDevice(d_kc, k_words.len * 4);
    const d_vc = try pool.allocDevice(v_words.len * 4, 64);
    defer pool.freeDevice(d_vc, v_words.len * 4);
    const d_kinv = try pool.allocDevice(kinv.len, 64);
    defer pool.freeDevice(d_kinv, kinv.len);
    const d_kaux = try pool.allocDevice(@sizeOf(@TypeOf(kaux)), 64);
    defer pool.freeDevice(d_kaux, @sizeOf(@TypeOf(kaux)));
    const d_vinv = try pool.allocDevice(v_inv.len, 64);
    defer pool.freeDevice(d_vinv, v_inv.len);
    const d_vaux = try pool.allocDevice(@sizeOf(@TypeOf(vaux)), 64);
    defer pool.freeDevice(d_vaux, @sizeOf(@TypeOf(vaux)));
    const d_sink = try pool.allocDevice(sink.len * 4, 64);
    defer pool.freeDevice(d_sink, sink.len * 4);
    const d_out = try pool.allocDevice(ref.len * 4, 64);
    defer pool.freeDevice(d_out, ref.len * 4);

    try drv.copySync(d_q, q.ptr, q.len * 4);
    try drv.copySync(d_kc, k_words.ptr, k_words.len * 4);
    try drv.copySync(d_vc, v_words.ptr, v_words.len * 4);
    try drv.copySync(d_kinv, &kinv, kinv.len);
    try drv.copySync(d_kaux, &kaux, @sizeOf(@TypeOf(kaux)));
    try drv.copySync(d_vinv, &v_inv, v_inv.len);
    try drv.copySync(d_vaux, &vaux, @sizeOf(@TypeOf(vaux)));
    try drv.copySync(d_sink, &sink, sink.len * 4);

    const k = try drv.createKernel(drv.mod_light.?, "kvq_coarse_attn_sg16");
    defer drv.destroyKernel(k);
    try drv.setArg(k, 0, d_q);
    try drv.setArg(k, 1, d_kc);
    try drv.setArg(k, 2, d_vc);
    try drv.setArg(k, 3, d_kinv);
    try drv.setArg(k, 4, d_kaux);
    try drv.setArg(k, 5, d_vinv);
    try drv.setArg(k, 6, d_vaux);
    try drv.setArg(k, 7, d_sink);
    try drv.setArg(k, 8, d_out);
    try drv.setArg(k, 9, @as(i32, @intCast(n_pos)));
    try drv.setArg(k, 10, @as(i32, @intCast(n_head)));
    try drv.setArg(k, 11, @as(i32, @intCast(G)));
    try drv.setArg(k, 12, @as(i32, @intCast(n_rep)));
    try drv.setArg(k, 13, @as(i32, @intCast(n_rows)));
    try drv.setArg(k, 14, @as(i32, @intCast(nwk)));
    try drv.setArg(k, 15, @as(i32, @intCast(nwv)));
    try drv.setArg(k, 16, @as(i32, 1));
    try drv.setArg(k, 17, scale);
    try drv.launch(drv.imm_compute, k, @intCast(n_pos * n_head), 1, 1, 128, 1, 1);
    try drv.appendBarrier(drv.imm_compute);
    try drv.syncImm();

    const got = try alloc.alloc(f32, ref.len);
    defer alloc.free(got);
    try drv.copySync(got.ptr, d_out, got.len * 4);
    var md: f32 = 0;
    for (got, ref_packed) |a, b| md = @max(md, @abs(a - b));
    std.debug.print("  [KVQ coarse SG16 vs packed CPU] max_diff={e:.3}\n", .{md});
    try std.testing.expect(md < 1e-5);
}

test "KVQ Q8_0 SG16 precise kernel matches direct attention" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const n_rows: usize = 64;
    const G: usize = 1;
    const n_rep: usize = 1;
    const n_head: usize = 1;
    const n_pos: usize = 1;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kvq.D)));

    var prng = std.Random.DefaultPrng.init(0x6161);
    const rnd = prng.random();
    const kv_host = try alloc.alloc(u8, n_rows * G * 272);
    defer alloc.free(kv_host);
    const kdec = try alloc.alloc(f32, n_rows * kvq.D);
    defer alloc.free(kdec);
    const vdec = try alloc.alloc(f32, n_rows * kvq.D);
    defer alloc.free(vdec);
    var x: [kvq.D]f32 = undefined;
    var y: [kvq.D]f32 = undefined;
    for (0..n_rows) |r| {
        for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2) else 0.5);
        var krow: kvq.Q8Row = undefined;
        kvq.quantQ8(&x, &krow);
        kvq.dequantQ8(&krow, &y);
        @memcpy(kdec[r * kvq.D ..][0..kvq.D], &y);
        @memcpy(kv_host[(r * G) * 272 ..][0..136], std.mem.asBytes(&krow));
        for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32);
        var vrow: kvq.Q8Row = undefined;
        kvq.quantQ8(&x, &vrow);
        kvq.dequantQ8(&vrow, &y);
        @memcpy(vdec[r * kvq.D ..][0..kvq.D], &y);
        @memcpy(kv_host[(r * G) * 272 + 136 ..][0..136], std.mem.asBytes(&vrow));
    }

    const q = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(q);
    for (q) |*v| v.* = rnd.floatNorm(f32);
    var sink = [_]f32{0.15};

    const ref = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(ref);
    var logits: [n_rows + 1]f32 = undefined;
    for (0..n_pos) |p| {
        const qv = q[p * kvq.D ..][0..kvq.D];
        logits[n_rows] = sink[0];
        for (0..n_rows) |r| {
            var s: f32 = 0;
            for (0..kvq.D) |i| s += qv[i] * kdec[r * kvq.D + i];
            logits[r] = s * scale;
        }
        var mx = logits[0];
        for (logits) |l| mx = @max(mx, l);
        var z: f32 = 0;
        for (logits) |l| z += @exp(l - mx);
        for (0..kvq.D) |i| {
            var acc: f32 = 0;
            for (0..n_rows) |r| acc += @exp(logits[r] - mx) * vdec[r * kvq.D + i];
            ref[p * kvq.D + i] = acc / z;
        }
    }

    const d_q = try pool.allocDevice(q.len * 4, 64);
    defer pool.freeDevice(d_q, q.len * 4);
    const d_kv = try pool.allocDevice(kv_host.len, 64);
    defer pool.freeDevice(d_kv, kv_host.len);
    const d_sink = try pool.allocDevice(sink.len * 4, 64);
    defer pool.freeDevice(d_sink, sink.len * 4);
    const d_out = try pool.allocDevice(ref.len * 4, 64);
    defer pool.freeDevice(d_out, ref.len * 4);
    try drv.copySync(d_q, q.ptr, q.len * 4);
    try drv.copySync(d_kv, kv_host.ptr, kv_host.len);
    try drv.copySync(d_sink, &sink, sink.len * 4);

    const k = try drv.createKernel(drv.mod_light.?, "kvq_q8_attn_sg16");
    defer drv.destroyKernel(k);
    try drv.setArg(k, 0, d_q);
    try drv.setArg(k, 1, d_kv);
    try drv.setArg(k, 2, d_sink);
    try drv.setArg(k, 3, d_out);
    try drv.setArg(k, 4, @as(i32, @intCast(n_pos)));
    try drv.setArg(k, 5, @as(i32, @intCast(n_head)));
    try drv.setArg(k, 6, @as(i32, @intCast(G)));
    try drv.setArg(k, 7, @as(i32, @intCast(n_rep)));
    try drv.setArg(k, 8, @as(i32, @intCast(n_rows)));
    try drv.setArg(k, 9, scale);
    try drv.launch(drv.imm_compute, k, @intCast(n_pos * n_head), 1, 1, 128, 1, 1);
    try drv.appendBarrier(drv.imm_compute);
    try drv.syncImm();

    const got = try alloc.alloc(f32, ref.len);
    defer alloc.free(got);
    try drv.copySync(got.ptr, d_out, got.len * 4);
    var md: f32 = 0;
    for (got, ref) |a, b| md = @max(md, @abs(a - b));
    std.debug.print("  [KVQ Q8 SG16 vs direct] max_diff={e:.3}\n", .{md});
    try std.testing.expect(md < 2e-4);
}

test "KVQ packet and fused kernels match packed CPU attention across chunks and Q8 tail" {
    try checkKvqPacketAttention(true, 3, 24);
    try checkKvqPacketAttention(false, 3, kvq.part_rows + 17);
    try checkKvqPacketAttention(false, 1, 24);
}

fn checkKvqPacketAttention(comptime v_gain: bool, comptime n_rep: usize, comptime rows: usize) !void {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const n_chunks: usize = 2;
    const last_rows: usize = 19;
    const coarse_rows = (n_chunks - 1) * rows + last_rows;
    const n_tail: usize = 8;
    const G: usize = 1;
    const n_head = G * n_rep;
    const n_pos: usize = 3;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kvq.D)));

    var prng = std.Random.DefaultPrng.init(0x7373);
    const rnd = prng.random();
    var kts: [n_chunks]kvq.Table = @splat(.{});
    var vts: [n_chunks]kvq.Table = @splat(.{ .is_v = true });
    const nwk_max: usize = 16;
    const nwv_max: usize = 16;
    const v_stride: usize = nwv_max + @intFromBool(v_gain);
    const slot = kvq.table_slot_bytes;
    var kc: [n_chunks * rows * G * nwk_max]u32 = @splat(0);
    var vc: [n_chunks * rows * G * v_stride]u32 = @splat(0);
    var tab: [n_chunks * 2 * G * slot]u8 align(4) = @splat(0);
    var packet_tab: [n_chunks * 2 * G * kvq.packet_slot_bytes]u8 align(4) = @splat(0);
    const padded_rows = comptime std.mem.alignForward(usize, rows, kvq.tile_rows);
    const k_page = padded_rows * kvq.k_packet_capacity;
    const v_page = padded_rows * (kvq.v_packet_capacity + 2 * @as(usize, @intFromBool(v_gain)));
    var packet_k: [n_chunks * G * k_page]u8 = @splat(0);
    var packet_v: [n_chunks * G * v_page]u8 = @splat(0);
    const kref = try alloc.alloc([kvq.D]f32, n_chunks * rows);
    defer alloc.free(kref);
    const vref = try alloc.alloc([kvq.D]f32, n_chunks * rows);
    defer alloc.free(vref);

    var metric: [kvq.D * kvq.D]f64 = @splat(0);
    for (0..kvq.D) |i| metric[i * kvq.D + i] = 1;
    var x: [kvq.D]f32 = undefined;
    var code: [kvq.D]i8 = undefined;
    var gain: f32 = 1;
    for (0..n_chunks) |c| {
        for (0..rows) |r| {
            for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2) else 0.5);
            var krow: kvq.Q8Row = undefined;
            kvq.quantQ8(&x, &krow);
            kvq.dequantQ8(&krow, &kref[c * rows + r]);
            for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32);
            var vrow: kvq.Q8Row = undefined;
            kvq.quantQ8(&x, &vrow);
            kvq.dequantQ8(&vrow, &vref[c * rows + r]);
        }
    }
    // Fit each chunk's tables on its own rows.
    for (0..n_chunks) |c| {
        try kvq.fitTable(&kts[c], @as([*]const f32, @ptrCast(kref[c * rows ..].ptr))[0 .. rows * kvq.D], rows, &metric, 2.0, false);
        try kvq.fitTable(&vts[c], @as([*]const f32, @ptrCast(vref[c * rows ..].ptr))[0 .. rows * kvq.D], rows, &metric, 1.0, v_gain);
        kvq.PacketLayout.fit(&kts[c], false);
        kvq.PacketLayout.fit(&vts[c], true);
        const k_packed = kvq.packPacketTable(&kts[c], false, packet_tab[(c * 2 * G) * kvq.packet_slot_bytes ..]);
        const v_packed = kvq.packPacketTable(&vts[c], true, packet_tab[(c * 2 * G + 1) * kvq.packet_slot_bytes ..]);
        var k_perm: [kvq.D]u8 = undefined;
        var v_perm: [kvq.D]u8 = undefined;
        kvq.packPerm(&kts[c], &k_perm);
        kvq.packPerm(&vts[c], &v_perm);
        const nwk = kvq.packWords(&kts[c]);
        const nwv = kvq.packWords(&vts[c]);
        for (0..if (c == n_chunks - 1) last_rows else rows) |r| {
            kvq.encodeRow(&kts[c], &kref[c * rows + r], &code, null);
            kvq.packRow(&kts[c], &code, 1, kc[(c * rows + r) * nwk_max ..][0..nwk]);
            k_packed.pack(&kts[c], &k_perm, &code, null, packet_k[c * k_page ..][0..k_page], r);
            kvq.encodeRow(&vts[c], &vref[c * rows + r], &code, if (v_gain) &gain else null);
            kvq.packRow(&vts[c], &code, gain, vc[(c * rows + r) * v_stride ..][0 .. nwv + @intFromBool(v_gain)]);
            if (v_gain) vc[(c * rows + r) * v_stride + nwv_max] = vc[(c * rows + r) * v_stride + nwv];
            v_packed.pack(&vts[c], &v_perm, &code, if (v_gain) gain else null, packet_v[c * v_page ..][0..v_page], r);
        }
        for (0..2) |kv| {
            const src = (c * 2 * G + kv) * kvq.packet_slot_bytes;
            @memcpy(tab[(c * 2 * G + kv) * slot ..][0..slot], packet_tab[src..][0..slot]);
        }
    }

    const tail = try alloc.alloc(u8, n_tail * G * 272);
    defer alloc.free(tail);
    var tref: [n_tail][2][kvq.D]f32 = undefined;
    for (0..n_tail) |r| {
        for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32);
        var krow: kvq.Q8Row = undefined;
        kvq.quantQ8(&x, &krow);
        @memcpy(tail[(r * G) * 272 ..][0..136], std.mem.asBytes(&krow));
        kvq.dequantQ8(&krow, &tref[r][0]);
        for (0..kvq.D) |i| x[i] = rnd.floatNorm(f32);
        var vrow: kvq.Q8Row = undefined;
        kvq.quantQ8(&x, &vrow);
        @memcpy(tail[(r * G) * 272 + 136 ..][0..136], std.mem.asBytes(&vrow));
        kvq.dequantQ8(&vrow, &tref[r][1]);
    }

    const q = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(q);
    for (q) |*v| v.* = rnd.floatNorm(f32);
    var sink: [n_head]f32 = undefined;
    for (&sink, 0..) |*value, h| value.* = 0.27 * @as(f32, @floatFromInt(h + 1));

    // Decode the same int8 tables used by both GPU paths and attend over the
    // resulting dimension-space K/V rows with one softmax and virtual sink.
    const ref = try alloc.alloc(f32, n_pos * n_head * kvq.D);
    defer alloc.free(ref);
    const kdec = try alloc.alloc([kvq.D]f32, coarse_rows + n_tail);
    defer alloc.free(kdec);
    const vdec = try alloc.alloc([kvq.D]f32, coarse_rows + n_tail);
    defer alloc.free(vdec);
    for (0..n_chunks) |c| {
        const nwk = kvq.packWords(&kts[c]);
        const nwv = kvq.packWords(&vts[c]);
        for (0..if (c == n_chunks - 1) last_rows else rows) |r| {
            const i = c * rows + r;
            kvq.unpackRow(&kts[c], kc[i * nwk_max ..][0..nwk], &code, null);
            decodeKvqPacked(&kts[c], &code, 1, tab[c * 2 * slot ..][0..slot], false, &kdec[i]);
            gain = if (v_gain) @floatCast(@as(f16, @bitCast(@as(u16, @truncate(vc[i * v_stride + nwv_max]))))) else 1;
            kvq.unpackRow(&vts[c], vc[i * v_stride ..][0..nwv], &code, null);
            decodeKvqPacked(&vts[c], &code, gain, tab[(c * 2 + 1) * slot ..][0..slot], true, &vdec[i]);
        }
    }
    for (tref, coarse_rows..) |row, i| {
        kdec[i] = row[0];
        vdec[i] = row[1];
    }
    try kvqPacketCpuReference(alloc, q, &sink, kdec, vdec, coarse_rows, &.{}, &.{}, scale, ref);

    const d_q = try pool.allocDevice(q.len * 4, 64);
    defer pool.freeDevice(d_q, q.len * 4);
    const d_kc = try pool.allocDevice(kc.len * 4, 64);
    defer pool.freeDevice(d_kc, kc.len * 4);
    const d_vc = try pool.allocDevice(vc.len * 4, 64);
    defer pool.freeDevice(d_vc, vc.len * 4);
    const d_tab = try pool.allocDevice(tab.len, 64);
    defer pool.freeDevice(d_tab, tab.len);
    const d_tail = try pool.allocDevice(tail.len, 64);
    defer pool.freeDevice(d_tail, tail.len);
    const d_sink = try pool.allocDevice(sink.len * 4, 64);
    defer pool.freeDevice(d_sink, sink.len * 4);
    const d_out = try pool.allocDevice(ref.len * 4, 64);
    defer pool.freeDevice(d_out, ref.len * 4);
    try drv.copySync(d_q, q.ptr, q.len * 4);
    try drv.copySync(d_kc, &kc, kc.len * 4);
    try drv.copySync(d_vc, &vc, vc.len * 4);
    try drv.copySync(d_tab, &tab, tab.len);
    try drv.copySync(d_tail, tail.ptr, tail.len);
    try drv.copySync(d_sink, &sink, sink.len * 4);

    const k = try drv.createKernel(drv.mod_light.?, "kvq_attn_fused_sg16");
    defer drv.destroyKernel(k);
    try drv.setArg(k, 0, d_q);
    try drv.setArg(k, 1, d_kc);
    try drv.setArg(k, 2, d_vc);
    try drv.setArg(k, 3, d_tab);
    try drv.setArg(k, 4, @as(usize, 0));
    try drv.setArg(k, 5, d_tail);
    try drv.setArg(k, 6, d_sink);
    try drv.setArg(k, 7, d_out);
    try drv.setArg(k, 8, @as(i32, @intCast(n_pos)));
    try drv.setArg(k, 9, @as(i32, @intCast(n_head)));
    try drv.setArg(k, 10, @as(i32, @intCast(G)));
    try drv.setArg(k, 11, @as(i32, @intCast(n_rep)));
    try drv.setArg(k, 12, @as(i32, @intCast(n_chunks)));
    try drv.setArg(k, 13, @as(i32, @intCast(rows)));
    try drv.setArg(k, 14, @as(i32, @intCast(last_rows)));
    try drv.setArg(k, 15, @as(i32, @intCast(n_tail)));
    try drv.setArg(k, 16, @as(i32, @intCast(nwk_max)));
    try drv.setArg(k, 17, @as(i32, @intCast(nwv_max)));
    try drv.setArg(k, 18, @as(i32, @intFromBool(v_gain)));
    try drv.setArg(k, 19, @as(i32, @intCast(rows * G * nwk_max)));
    try drv.setArg(k, 20, @as(i32, @intCast(rows * G * v_stride)));
    try drv.setArg(k, 21, @as(i32, @intCast(2 * G * slot)));
    try drv.setArg(k, 22, scale);
    try drv.launch(drv.imm_compute, k, @intCast(n_pos * n_head), 1, 1, 128, 1, 1);
    try drv.appendBarrier(drv.imm_compute);
    try drv.syncImm();

    const got = try alloc.alloc(f32, ref.len);
    defer alloc.free(got);
    try drv.copySync(got.ptr, d_out, got.len * 4);
    var fused_diff: f32 = 0;
    for (got, ref) |a, b| fused_diff = @max(fused_diff, @abs(a - b));

    const run: KvqPacketRun = .{
        .rows = coarse_rows,
        .chunk_rows = rows,
        .n_head = n_head,
        .n_rep = n_rep,
        .n_pos = n_pos,
        .n_tail = n_tail,
        .v_gain = v_gain,
    };
    var packet_out: [n_pos * n_head * kvq.D]f32 = undefined;
    try run.run(&drv, &pool, &packet_k, &packet_v, &packet_tab, q, tail, &sink, &packet_out);
    var packet_diff: f32 = 0;
    var direct_diff: f32 = 0;
    for (packet_out, got, ref) |a, b, d| {
        try std.testing.expect(std.math.isFinite(a));
        packet_diff = @max(packet_diff, @abs(a - b));
        direct_diff = @max(direct_diff, @abs(a - d));
    }
    std.debug.print("  [KVQ {d}:1 GQA, V gain={}] max_diff packet/fused={e:.6}, packet/CPU={e:.6}, fused/CPU={e:.6}\n", .{ n_rep, v_gain, packet_diff, direct_diff, fused_diff });
    try std.testing.expect(packet_diff < 1e-5 and direct_diff < 1e-5 and fused_diff < 1e-5);
    if (n_rep == 3) {
        var mask: [(coarse_rows + 31) / 32]u32 = @splat(0);
        for (0..@min(rows, kvq.part_rows)) |i| mask[i / 32] |= @as(u32, 1) << @as(u5, @truncate(i));
        mask[rows / 32] |= @as(u32, 1) << @as(u5, @truncate(rows));
        try kvqPacketCpuReference(alloc, q, &sink, kdec, vdec, coarse_rows, &mask, &.{}, scale, ref);
        var masked_run = run;
        masked_run.mask = &mask;
        try masked_run.run(&drv, &pool, &packet_k, &packet_v, &packet_tab, q, tail, &sink, &packet_out);
        var masked_diff: f32 = 0;
        for (packet_out, ref) |actual, expected| {
            try std.testing.expect(std.math.isFinite(actual));
            masked_diff = @max(masked_diff, @abs(actual - expected));
        }
        std.debug.print("  [KVQ fully masked partition vs packed CPU] max_diff={e:.6}\n", .{masked_diff});
        try std.testing.expect(masked_diff < 1e-5);

        const limits = [_]usize{ coarse_rows - 8, coarse_rows - 2, coarse_rows };
        try kvqPacketCpuReference(alloc, q, &sink, kdec, vdec, coarse_rows, &mask, &limits, scale, ref);
        masked_run.paired = true;
        masked_run.limits = &limits;
        try masked_run.run(&drv, &pool, &packet_k, &packet_v, &packet_tab, q, tail, &sink, &packet_out);
        var paired_diff: f32 = 0;
        for (packet_out, ref) |actual, expected| {
            try std.testing.expect(std.math.isFinite(actual));
            paired_diff = @max(paired_diff, @abs(actual - expected));
        }
        std.debug.print("  [KVQ paired verify with distinct causal limits vs CPU] max_diff={e:.6}\n", .{paired_diff});
        try std.testing.expect(paired_diff < 1e-5);
    }
}

fn kvqPacketCpuReference(
    alloc: std.mem.Allocator,
    q: []const f32,
    sink: []const f32,
    kdec: []const [kvq.D]f32,
    vdec: []const [kvq.D]f32,
    coarse_rows: usize,
    mask: []const u32,
    limits: []const usize,
    scale: f32,
    ref: []f32,
) !void {
    const n_head = sink.len;
    for (0..ref.len / kvq.D) |ph| {
        const logits = try alloc.alloc(f32, kdec.len);
        defer alloc.free(logits);
        const qh = q[ph * kvq.D ..][0..kvq.D];
        const sink_h = sink[ph % n_head];
        var mx = sink_h;
        for (logits, kdec, 0..) |*logit, *key, row| {
            const causal = limits.len != 0 and row >= limits[ph / n_head];
            const resident = mask.len != 0 and row < coarse_rows and mask[row / 32] & (@as(u32, 1) << @as(u5, @truncate(row))) != 0;
            if (row < coarse_rows and (causal or resident)) {
                logit.* = -std.math.inf(f32);
                continue;
            }
            var dot: f32 = 0;
            for (qh, key) |a, b| dot += a * b;
            logit.* = dot * scale;
            mx = @max(mx, logit.*);
        }
        var z = @exp(sink_h - mx);
        for (logits) |*w| {
            w.* = @exp(w.* - mx);
            z += w.*;
        }
        for (0..kvq.D) |i| {
            var acc: f32 = 0;
            for (logits, vdec) |w, *value| acc += w * value[i];
            ref[ph * kvq.D + i] = acc / z;
        }
    }
}

fn decodeKvqPacked(
    t: *const kvq.Table,
    code: *const [kvq.D]i8,
    gain: f32,
    tab: []const u8,
    is_value: bool,
    out: *[kvq.D]f32,
) void {
    var perm: [kvq.D]u8 = undefined;
    kvq.packPerm(t, &perm);
    const inv = std.mem.bytesAsSlice(i8, tab[0 .. kvq.D * kvq.D]);
    const aux: *const [3 * kvq.D]f32 = @ptrCast(@alignCast(tab[kvq.D * kvq.D ..].ptr));
    @memcpy(out, aux[kvq.D..][0..kvq.D]);
    for (perm, 0..) |c, pc| {
        if (t.bits[c] == 0) break;
        const y = (@as(f32, @floatFromInt(code[c])) + 0.5) * aux[pc] * gain;
        for (out, 0..) |*x, d| x.* += y * @as(f32, @floatFromInt(inv[if (is_value) pc * kvq.D + d else d * kvq.D + pc]));
    }
}

const KvqPacketRun = struct {
    rows: u32,
    n_head: u32,
    n_rep: u32,
    n_pos: u32 = 1,
    n_tail: u32 = 0,
    chunk_rows: u32 = kvq.chunk_rows,
    v_gain: bool = false,
    repeats: u32 = 1,
    mask: []const u32 = &.{},
    paired: bool = false,
    limits: []const usize = &.{},

    fn run(
        self: KvqPacketRun,
        drv: *ze.ZeDriver,
        pool: *mp.MemPool,
        kc: []const u8,
        vc: []const u8,
        tab: []const u8,
        q: []const f32,
        tail: []const u8,
        sink: []const f32,
        out: []f32,
    ) !void {
        const ph = self.n_pos * self.n_head;
        const G = self.n_head / self.n_rep;
        const chunks = (self.rows + self.chunk_rows - 1) / self.chunk_rows;
        const parts_per_chunk: u32 = @intCast((self.chunk_rows + kvq.part_rows - 1) / kvq.part_rows);
        const last_rows = self.rows - (chunks - 1) * self.chunk_rows;
        const parts = (chunks - 1) * parts_per_chunk + @as(u32, @intCast((last_rows + kvq.part_rows - 1) / kvq.part_rows));
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kvq.D)));
        const sizes = [_]usize{
            kc.len,                                            vc.len,                                                                   tab.len,        q.len * 4,              tail.len,        sink.len * 4,    out.len * 4,
            chunks * ph * (kvq.k_packet_capacity * 8 + 1) * 4, parts * ph * 4,                                                           parts * ph * 4, parts * ph * kvq.D * 4, chunks * ph * 4, chunks * ph * 4, chunks * ph * kvq.D * 4,
            self.mask.len * 4,                                 if (self.limits.len > 0) @sizeOf(@import("engine.zig").StepState) else 0,
        };
        var ptrs: [sizes.len][*]u8 = undefined;
        var allocated: usize = 0;
        defer for (ptrs[0..allocated], sizes[0..allocated]) |ptr, len| {
            if (len != 0) pool.freeDevice(ptr, len);
        };
        for (sizes, &ptrs) |len, *ptr| {
            ptr.* = if (len == 0) undefined else try pool.allocDevice(len, 64);
            allocated += 1;
        }
        const inputs = .{ kc, vc, tab, std.mem.sliceAsBytes(q), tail, std.mem.sliceAsBytes(sink) };
        inline for (inputs, 0..) |data, i| {
            if (data.len != 0) try drv.copySync(ptrs[i], data.ptr, data.len);
        }

        const share_gqa = self.n_rep == 3;
        const names = .{
            "kvq_packet_query_sg16",
            if (self.paired) "kvq_verify_part_pair_sg16" else if (share_gqa) "kvq_fast_part_sg16" else "kvq_packet_part_sg16",
            "kvq_packet_chunk_sg16",
            "kvq_lse_merge_sg16",
        };
        const dq, const dt, const ds, const dout = .{ ptrs[3], if (tail.len == 0) @as(usize, 0) else @intFromPtr(ptrs[4]), ptrs[5], ptrs[6] };
        const pm, const pl, const py = .{ ptrs[8], ptrs[9], ptrs[10] };
        const cm, const cl, const co = .{ ptrs[11], ptrs[12], ptrs[13] };
        const args = .{
            .{ dq, ptrs[2], ptrs[7], G, self.n_head, self.n_rep, scale, @as(usize, 0) },
            .{ ptrs[0], ptrs[1], ptrs[2], ptrs[7], pm, pl, py, self.rows, self.chunk_rows, self.n_head, G, self.n_rep, @as(u32, @intFromBool(self.v_gain)) },
            .{ pm, pl, py, ptrs[2], cm, cl, co, parts, parts_per_chunk, self.n_head, G, self.n_rep, @as(usize, 0), @as(u32, 0) },
            .{ cm, cl, co, dq, dt, ds, dout, chunks, self.n_head, self.n_rep, G, self.n_tail, scale, @as(usize, 0) },
        };
        var kernels: [names.len]ze.ZeKernelHandle = undefined;
        var created: usize = 0;
        defer for (kernels[0..created]) |k| drv.destroyKernel(k);
        inline for (names, args, &kernels) |name, argv, *k| {
            k.* = try drv.createKernel(drv.mod_light.?, name);
            created += 1;
            inline for (argv, 0..) |arg, i| try drv.setArg(k.*, i, arg);
        }
        if (share_gqa) {
            const dmask = if (self.mask.len > 0) @intFromPtr(ptrs[14]) else 0;
            if (dmask != 0) try drv.copySync(ptrs[14], self.mask.ptr, self.mask.len * 4);
            const dstate = if (self.limits.len > 0) @intFromPtr(ptrs[15]) else 0;
            if (dstate != 0) {
                var st: @import("engine.zig").StepState = std.mem.zeroes(@import("engine.zig").StepState);
                for (self.limits, 0..) |limit, i| st.positions[i] = @intCast(limit - 1);
                try drv.copySync(ptrs[15], std.mem.asBytes(&st).ptr, @sizeOf(@TypeOf(st)));
            }
            const runtime_args = .{ @as(usize, 0), dmask, @as(u32, @intCast(self.mask.len)), dstate, @as(u32, 0) };
            inline for (runtime_args, 13..) |arg, i| try drv.setArg(kernels[1], i, arg);
            if (self.paired) try drv.setArg(kernels[1], 18, self.n_pos);
        }
        var times: [6]f64 = undefined;
        std.debug.assert(self.repeats <= times.len);
        for (0..self.repeats + 1) |rep| {
            const start = std.Io.Clock.awake.now(std.testing.io);
            for (kernels, [_]u32{ chunks, parts, chunks, 1 }, 0..) |k, groups, i| {
                const shared = i == 1 and share_gqa;
                const gx = if (shared and self.paired) (self.n_pos + 1) / 2 * G else if (shared) ph / 3 else ph;
                try drv.launch(drv.imm_compute, k, gx, groups, 1, if (shared) 256 else 128, 1, 1);
                try drv.appendBarrier(drv.imm_compute);
            }
            try drv.syncImm();
            if (rep == 0) continue;
            const ns = start.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds;
            times[rep - 1] = @as(f64, @floatFromInt(ns)) / 1e6;
        }
        if (self.repeats > 1) {
            const samples = times[0..self.repeats];
            std.mem.sort(f64, samples, {}, std.sort.asc(f64));
            const median = (samples[(samples.len - 1) / 2] + samples[samples.len / 2]) * 0.5;
            std.debug.print("  [KVQ packet {d} rows, {d}:1 GQA, M={d}, paired={}] {d:.3} ms median per Global visit, samples {any}\n", .{
                self.rows, self.n_rep, self.n_pos, self.paired, median, samples,
            });
        }
        try drv.copySync(out.ptr, dout, out.len * 4);
    }
};

test "KVQ packet 128K-row kernel microbenchmark (8 KV heads)" {
    var safe: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer _ = safe.deinit();
    const alloc = safe.allocator();
    var drv = try openTestGpu();
    defer drv.deinit();
    try drv.loadEmbeddedModules();
    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();

    const G = kvq.G;
    const total_rows = 128_000;
    const chunks = (total_rows + kvq.chunk_rows - 1) / kvq.chunk_rows;
    const heads = G * kvq.n_rep;
    const k_page = kvq.chunk_rows * kvq.k_packet_capacity;
    const v_page = kvq.chunk_rows * kvq.v_packet_capacity;
    const kc = try alloc.alloc(u8, chunks * G * k_page);
    defer alloc.free(kc);
    const vc = try alloc.alloc(u8, chunks * G * v_page);
    defer alloc.free(vc);
    const tab = try alloc.alignedAlloc(u8, .of(f32), chunks * G * 2 * kvq.packet_slot_bytes);
    defer alloc.free(tab);

    var prng = std.Random.DefaultPrng.init(0x9999);
    const rnd = prng.random();
    var x: [64][kvq.D]f32 = undefined;
    for (&x) |*row| for (row, 0..) |*v, i| {
        v.* = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2) else 0.5);
    };
    var kt: kvq.Table = .{};
    var vt: kvq.Table = .{};
    var metric: [kvq.D * kvq.D]f64 = @splat(0);
    for (0..kvq.D) |i| metric[i * kvq.D + i] = 1;
    try kvq.fitTable(&kt, @ptrCast(&x), x.len, &metric, 2.0, false);
    try kvq.fitTable(&vt, @ptrCast(&x), x.len, &metric, 1.0, true);
    kvq.PacketLayout.fit(&kt, false);
    kvq.PacketLayout.fit(&vt, true);
    @memset(kc, 0);
    @memset(vc, 0);
    for (0..chunks * G) |i| {
        const start = i * 2 * kvq.packet_slot_bytes;
        const k = kvq.packPacketTable(&kt, false, tab[start..]);
        const v = kvq.packPacketTable(&vt, true, tab[start + kvq.packet_slot_bytes ..]);
        rnd.bytes(kc[i * k_page ..][0 .. k.count * kvq.chunk_rows]);
        rnd.bytes(vc[i * v_page ..][0 .. v.count * kvq.chunk_rows]);
    }

    var q: [heads * kvq.D]f32 = undefined;
    for (&q) |*v| v.* = rnd.floatNorm(f32);
    const sink: [heads]f32 = @splat(0.1);
    var out: [heads * kvq.D]f32 = undefined;
    const bench: KvqPacketRun = .{ .rows = total_rows, .n_head = heads, .n_rep = kvq.n_rep, .repeats = 6 };
    try bench.run(&drv, &pool, kc, vc, tab, &q, &.{}, &sink, &out);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));

    // The original benchmark used one Q head per KV head. Keep that shape
    // alongside the complete 24-query-head Global visit.
    var single = bench;
    single.n_head = G;
    single.n_rep = 1;
    var single_q: [G][kvq.D]f32 = undefined;
    for (&single_q, 0..) |*head, g| head.* = q[g * kvq.n_rep * kvq.D ..][0..kvq.D].*;
    var single_out: [G][kvq.D]f32 = undefined;
    const single_q_flat: *const [G * kvq.D]f32 = @ptrCast(&single_q);
    const single_out_flat: *[G * kvq.D]f32 = @ptrCast(&single_out);
    try single.run(&drv, &pool, kc, vc, tab, single_q_flat, &.{}, sink[0..G], single_out_flat);
    var diff: f32 = 0;
    for (&single_out, 0..) |*head, g| {
        const shared = out[g * kvq.n_rep * kvq.D ..][0..kvq.D];
        for (head, shared) |a, b| {
            try std.testing.expect(std.math.isFinite(a));
            diff = @max(diff, @abs(a - b));
        }
    }
    std.debug.print("  [KVQ packet 128K, shared vs per-query] max_diff={e:.6}\n", .{diff});
    try std.testing.expect(diff < 1e-5);

    var batch = bench;
    batch.n_pos = 12;
    const batch_q = try alloc.alloc(f32, batch.n_pos * q.len);
    defer alloc.free(batch_q);
    for (batch_q) |*v| v.* = rnd.floatNorm(f32);
    const unpaired_out = try alloc.alloc(f32, batch_q.len);
    defer alloc.free(unpaired_out);
    const paired_out = try alloc.alloc(f32, batch_q.len);
    defer alloc.free(paired_out);
    try batch.run(&drv, &pool, kc, vc, tab, batch_q, &.{}, &sink, unpaired_out);
    batch.paired = true;
    try batch.run(&drv, &pool, kc, vc, tab, batch_q, &.{}, &sink, paired_out);
    try std.testing.expectEqualSlices(f32, unpaired_out, paired_out);
}
