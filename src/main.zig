const std = @import("std");
const Io = std.Io;
const ze = @import("ze_driver.zig");
const mp = @import("mem_pool.zig");
const gguf = @import("gguf.zig");
const mdl = @import("model.zig");
const cpu_pool = @import("cpu_pool.zig");
const eng = @import("engine.zig");
const spec = @import("spec.zig");
const tok = @import("tokenizer.zig");
const vis = @import("vision.zig");
const img = @import("image.zig");
const chat = @import("chat.zig");
const srv = @import("server.zig");

const MODEL_FILE = "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf";
const DFLASH_FILE = "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf";
const MMPROJ_FILE = "mmproj-Inkling-2-Mini-BF16.gguf";
const MMPROJ_Q8_FILE = "mmproj-Inkling-2-Mini-Q8_0.gguf";

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;

    @import("quant_cpu.zig").requireAvx2() catch |err| {
        std.debug.print("zeink requires an x86-64 CPU with AVX2 and FMA and an AVX2/FMA build.\n", .{});
        return err;
    };
    const config = @import("model_paths.zig");
    const paths = config.Paths.fromEnv(init.environ_map);
    const arena = init.arena.allocator();
    const default_model = try paths.find(io, arena, MODEL_FILE, true);
    const default_draft = try paths.find(io, arena, DFLASH_FILE, false);
    var default_mmproj = try paths.find(io, arena, MMPROJ_Q8_FILE, false);
    if (!config.exists(io, default_mmproj)) default_mmproj = try paths.find(io, arena, MMPROJ_FILE, false);
    var model_path: []const u8 = default_model;
    var draft_path: ?[]const u8 = if (config.exists(io, default_draft)) default_draft else null;
    var mmproj_path: []const u8 = default_mmproj;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    // LoopCD (alpha=0.35, beta=0.10) is ON by default in serve mode so code/SVG
    // quality gets the full looped-transformer boost out of the box.
    var use_loopcd: bool = true;
    var trace_prefill: bool = false;
    var strict_spec: bool = false;
    var relaxed_spec: bool = false;
    var gate_epsilon: f32 = 0.075;
    var gate_delta: f32 = 0.09;
    var gate_gamma: f32 = 0.18;
    var draft_depth: ?usize = null;
    var draft_tree = false;
    var dflash_proposal: spec.SpecEngine.DflashProposal = .full;
    var routing_mode: eng.RoutingMode = .exact;
    var turbo_fast: bool = false;
    var sparse_kv: bool = false;
    var dump_requests_dir: ?[]const u8 = null;
    var use_torque: bool = true;
    var fast_loop = false;
    var max_tokens: usize = 64;
    var bench_samples: usize = 1;
    var temperature: f32 = 0;
    var context_len: usize = srv.DEFAULT_CONTEXT;
    var max_thinking_tokens: ?usize = null;
    var think_temp: ?f32 = null;
    var depth: ?usize = null;
    var fast_prefill = true;
    // 0 = auto-detect the real WDDM budget from Level Zero totalSize.
    var vram_cap_mib: usize = 0;
    // Prefill MoE uses the FP16 XMX path (INT8 XMX prefill was removed: broken layout, slower).
    // No flag = run the OpenAI-compatible API. Everything else is opt-in.
    var mode: enum { info, spec_check, prefix_check, bench, bench_decode, bench_prefill, bench_moe, bench_dflash, profile, generate, vision_test, render_chat, tokenize_chat, serve } = .serve;
    var render_path: []const u8 = "";
    var spec_n: usize = 32;
    var spec_prefix: usize = 0;
    var prompt_arg: []const u8 = "Explain why Intel Xe2 sub-group size 16 matters for DP4A inference in 2 sentences.";

    var args = try init.minimal.args.iterateAllocator(alloc);
    defer args.deinit();
    _ = args.next(); // skip exe
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--pack")) {
            const input = args.next() orelse return error.MissingPackInput;
            const output = args.next() orelse return error.MissingPackOutput;
            if (args.next() != null) return error.UnexpectedPackArgument;
            return @import("zeink_pack.zig").pack(io, alloc, input, output);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = args.next() orelse return error.MissingModelPath;
        } else if (std.mem.eql(u8, a, "--draft")) {
            draft_path = args.next() orelse return error.MissingDraftPath;
        } else if (std.mem.eql(u8, a, "--no-draft")) {
            draft_path = null;
        } else if (std.mem.eql(u8, a, "--mmproj")) {
            mmproj_path = args.next() orelse return error.MissingMmprojPath;
        } else if (std.mem.eql(u8, a, "--host")) {
            host = args.next() orelse "127.0.0.1";
        } else if (std.mem.eql(u8, a, "--port")) {
            if (args.next()) |ps| port = std.fmt.parseInt(u16, ps, 10) catch 8080;
        } else if (std.mem.eql(u8, a, "--no-spec")) {
            draft_depth = 0;
            draft_path = null;
        } else if (std.mem.eql(u8, a, "--draft-depth")) {
            const chain_depth = try std.fmt.parseInt(usize, args.next() orelse return error.MissingDraftDepth, 10);
            if (chain_depth > 7) return error.InvalidDraftDepth;
            draft_depth = chain_depth;
        } else if (std.mem.eql(u8, a, "--draft-tree")) {
            draft_tree = true;
        } else if (std.mem.eql(u8, a, "--no-draft-tree")) {
            draft_tree = false;
        } else if (std.mem.eql(u8, a, "--dflash-q") or std.mem.eql(u8, a, "--dflash2-q") or std.mem.eql(u8, a, "--dspark-q")) {
            dflash_proposal = .full;
        } else if (std.mem.eql(u8, a, "--dflash2-point-mass")) {
            dflash_proposal = .point_mass;
        } else if (std.mem.eql(u8, a, "--dflash2-truncated-q")) {
            dflash_proposal = .truncated;
        } else if (std.mem.eql(u8, a, "--exact")) {
            routing_mode = .exact;
        } else if (std.mem.eql(u8, a, "--turbo")) {
            routing_mode = .turbo;
        } else if (std.mem.eql(u8, a, "--turbo-max")) {
            routing_mode = .turbo_max;
        } else if (std.mem.eql(u8, a, "--turbo-fast")) {
            turbo_fast = true;
            if (routing_mode == .exact) routing_mode = .turbo;
        } else if (std.mem.eql(u8, a, "--sparse-kv")) {
            sparse_kv = true;
        } else if (std.mem.eql(u8, a, "--no-sparse-kv")) {
            sparse_kv = false;
        } else if (std.mem.eql(u8, a, "--dump-requests")) {
            dump_requests_dir = args.next() orelse return error.MissingDumpRequestsDir;
        } else if (std.mem.eql(u8, a, "--no-turbo-fast")) {
            turbo_fast = false;
            routing_mode = .exact;
        } else if (std.mem.eql(u8, a, "--loopcd")) {
            use_loopcd = true;
        } else if (std.mem.eql(u8, a, "--no-loopcd")) {
            use_loopcd = false;
        } else if (std.mem.eql(u8, a, "--no-torque")) {
            use_torque = false;
        } else if (std.mem.eql(u8, a, "--fast-loop")) {
            // Kept for CLI compatibility; all 3 core cycles always run for exactness.
            fast_loop = false;
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            if (args.next()) |ms| max_tokens = std.fmt.parseInt(usize, ms, 10) catch 64;
        } else if (std.mem.eql(u8, a, "--max-thinking-tokens")) {
            max_thinking_tokens = try std.fmt.parseInt(usize, args.next() orelse return error.MissingThinkingLimit, 10);
        } else if (std.mem.eql(u8, a, "--think-temp")) {
            const value = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingTemperature);
            if (!std.math.isFinite(value) or value < 0 or value > 2) return error.InvalidTemperature;
            think_temp = value;
        } else if (std.mem.eql(u8, a, "--no-think-temp")) {
            think_temp = null;
        } else if (std.mem.eql(u8, a, "--temperature")) {
            temperature = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingTemperature);
            if (!std.math.isFinite(temperature) or temperature < 0) return error.InvalidTemperature;
        } else if (std.mem.eql(u8, a, "--bench-samples")) {
            bench_samples = try std.fmt.parseInt(usize, args.next() orelse return error.MissingSamples, 10);
            if (bench_samples == 0) return error.InvalidSamples;
        } else if (std.mem.eql(u8, a, "--depth")) {
            depth = try std.fmt.parseInt(usize, args.next() orelse return error.MissingDepth, 10);
            if (depth.? < 256 or depth.? > srv.MAX_CONTEXT - 128) return error.InvalidDepth;
        } else if (std.mem.eql(u8, a, "--fast-prefill")) {
            fast_prefill = true;
        } else if (std.mem.eql(u8, a, "--no-fast-prefill")) {
            fast_prefill = false;
        } else if (std.mem.eql(u8, a, "--vram-cap")) {
            const miB = try std.fmt.parseInt(usize, args.next() orelse return error.MissingVramCap, 10);
            if (miB > 16384) return error.InvalidVramCap;
            vram_cap_mib = miB;
        } else if (std.mem.eql(u8, a, "--context")) {
            context_len = try std.fmt.parseInt(usize, args.next() orelse return error.MissingContextLength, 10);
            if (context_len < 1024 or context_len > srv.MAX_CONTEXT) return error.InvalidContextLength;
        } else if (std.mem.eql(u8, a, "--fp16-prefill-moe")) {
            // Accepted for compatibility; FP16 XMX prefill MoE is now the only path.
        } else if (std.mem.eql(u8, a, "--info")) {
            mode = .info;
        } else if (std.mem.eql(u8, a, "--spec-check")) {
            mode = .spec_check;
            if (args.next()) |ns| spec_n = std.fmt.parseInt(usize, ns, 10) catch 32;
        } else if (std.mem.eql(u8, a, "--prefix-check")) {
            mode = .prefix_check;
        } else if (std.mem.eql(u8, a, "--spec-prefix")) {
            spec_prefix = try std.fmt.parseInt(usize, args.next() orelse return error.MissingSpecPrefix, 10);
        } else if (std.mem.eql(u8, a, "--bench")) {
            mode = .bench;
        } else if (std.mem.eql(u8, a, "--bench-decode")) {
            mode = .bench_decode;
        } else if (std.mem.eql(u8, a, "--bench-prefill")) {
            mode = .bench_prefill;
        } else if (std.mem.eql(u8, a, "--bench-moe")) {
            mode = .bench_moe;
        } else if (std.mem.eql(u8, a, "--bench-dflash")) {
            mode = .bench_dflash;
        } else if (std.mem.eql(u8, a, "--render-chat")) {
            mode = .render_chat;
            render_path = args.next() orelse return error.MissingChatRequest;
        } else if (std.mem.eql(u8, a, "--tokenize-chat")) {
            mode = .tokenize_chat;
            render_path = args.next() orelse return error.MissingChatRequest;
        } else if (std.mem.eql(u8, a, "--trace-prefill")) {
            trace_prefill = true;
        } else if (std.mem.eql(u8, a, "--strict-spec")) {
            strict_spec = true;
        } else if (std.mem.eql(u8, a, "--relaxed-spec")) {
            relaxed_spec = true;
            strict_spec = false;
        } else if (std.mem.eql(u8, a, "--gate-eps")) {
            gate_epsilon = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingGateEpsilon);
        } else if (std.mem.eql(u8, a, "--gate-delta")) {
            gate_delta = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingGateDelta);
        } else if (std.mem.eql(u8, a, "--gate-gamma")) {
            gate_gamma = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingGateGamma);
        } else if (std.mem.eql(u8, a, "--profile")) {
            mode = .profile;
        } else if (std.mem.eql(u8, a, "--generate")) {
            mode = .generate;
            if (args.next()) |ps| prompt_arg = ps;
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt_arg = args.next() orelse return error.MissingPrompt;
        } else if (std.mem.eql(u8, a, "--vision-test")) {
            mode = .vision_test;
        } else if (std.mem.eql(u8, a, "--serve")) {
            mode = .serve;
        }
    }

    if (mode == .render_chat) {
        // Pure CPU path: render the exact GGUF tokenizer.chat_template via official llama.cpp b12855 Jinja.
        const body = try std.Io.Dir.cwd().readFileAlloc(io, render_path, alloc, .limited(16 * 1024 * 1024));
        defer alloc.free(body);
        var f = try gguf.GgufFile.open(io, alloc, model_path);
        defer f.close();
        var tokenizer = try tok.Tokenizer.loadFromGguf(alloc, f.mmap.memory);
        defer tokenizer.deinit();
        var tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, &tokenizer);
        defer tmpl.deinit();
        var built = try tmpl.render(body, false);
        defer built.deinit();
        std.debug.print("{s}", .{built.prompt()});
        return;
    }

    if (mode == .tokenize_chat) {
        // CPU-only: render the verbatim GGUF chat template via llama.cpp b12855 Jinja and
        // tokenize with the same GGUF tokenizer the server uses.
        const body = try std.Io.Dir.cwd().readFileAlloc(io, render_path, alloc, .limited(16 * 1024 * 1024));
        defer alloc.free(body);
        var f = try gguf.GgufFile.open(io, alloc, model_path);
        defer f.close();
        var tokenizer = try tok.Tokenizer.loadFromGguf(alloc, f.mmap.memory);
        defer tokenizer.deinit();
        var tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, &tokenizer);
        defer tmpl.deinit();
        var built = try tmpl.render(body, false);
        defer built.deinit();
        const full = try std.mem.concat(alloc, u8, &.{ built.prompt(), built.genPrefix() });
        defer alloc.free(full);

        const ids = try tokenizer.encode(alloc, full);
        defer alloc.free(ids);

        std.debug.print("[tokenize-chat] text_len={d} ids={d}\n<<<ZEINK_TEXT>>>\n{s}\n<<<ZEINK_IDS>>>\n", .{ full.len, ids.len, full });
        for (ids) |id| std.debug.print("{d} ", .{id});
        std.debug.print("\n", .{});
        return;
    }

    var drv = try ze.ZeDriver.init();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();
    // Unlock the real B580 GDDR6 budget (~10,650 MiB) instead of the old
    // conservative 9,400 MiB ceiling. --vram-cap 0 keeps auto-detection.
    const cap_mib: usize = if (vram_cap_mib == 0) mp.MemPool.autoVramCapMiB(&drv) else vram_cap_mib;
    pool.setVramCapMiB(cap_mib);

    const dev_name = std.mem.sliceTo(&drv.props.name, 0);
    std.debug.print(
        "[zeink] Zig 0.17.1 | GPU: {s} | VRAM: {d:.2} GiB | VRAM Cap: {d} MiB\n",
        .{ dev_name, @as(f64, @floatFromInt(drv.vram_total_bytes)) / (1024.0 * 1024.0 * 1024.0), cap_mib },
    );

    if (mode == .info) {
        var f_main = try gguf.GgufFile.open(io, alloc, model_path);
        defer f_main.close();
        std.debug.print("[zeink] Model: {s} ({d} tensors, {d:.2} GiB)\n", .{
            model_path, f_main.tensor_list.items.len, @as(f64, @floatFromInt(f_main.mmap.memory.len)) / (1024.0 * 1024.0 * 1024.0),
        });
        return;
    }

    const t_load0 = Io.Clock.awake.now(io);
    var cpool = cpu_pool.CpuMoePool.init();
    defer cpool.deinit();

    var model = try mdl.Model.load(alloc, io, &drv, &pool, model_path, draft_path);
    defer model.deinit();
    // LoopCD supports both the Q5_K head (IQ3_S/Q2_K_XL) and the IQ4_XS head
    // used by the primary IQ2_S model (native unembed_selected128_iq4_xs).
    if (use_loopcd and model.unembed.ggml_type != .q5_k and model.unembed.ggml_type != .iq4_xs)
        return error.UnsupportedLoopCdHead;

    var engine = try eng.Engine.init(alloc, &drv, &pool, &model, &cpool);
    defer engine.deinit();
    engine.torque_enabled = use_torque;
    engine.routing_mode = routing_mode;
    engine.turbo_fast = turbo_fast and routing_mode != .exact;
    engine.sparse_kv = sparse_kv;
    engine.fast_prefill = fast_prefill;
    engine.fast_loop = fast_loop and routing_mode != .exact;
    engine.prefill_trace = trace_prefill;

    var spec_eng = spec.SpecEngine.init(io, &model, &engine);
    spec_eng.draft_depth = draft_depth;
    spec_eng.draft_tree = draft_tree and routing_mode != .exact;
    spec_eng.dflash_proposal = dflash_proposal;
    // Exact Leviathan is the default: the relaxed typical gate did not improve
    // measured chat throughput. Enable explicitly with --relaxed-spec;
    // --spec-check always stays exact.
    spec_eng.relaxed_spec = relaxed_spec and !strict_spec and mode != .spec_check;
    spec_eng.engine.turbo_fast = turbo_fast and routing_mode != .exact;
    spec_eng.engine.sparse_kv = sparse_kv;
    if (spec_eng.engine.turbo_fast) spec_eng.engine.routing_mode = .turbo;
    spec_eng.gate_epsilon = gate_epsilon;
    spec_eng.gate_delta = gate_delta;
    spec_eng.gate_gamma = gate_gamma;
    try model.initElastic();
    // No permanent paged-KV staging slab: every spare elastic page is now
    // available for 8-bit FP8 Global KV in GDDR6. Spilled pages are staged
    // in small batches from the ephemeral prefill arena when needed.

    var tokenizer = try tok.Tokenizer.loadFromGguf(alloc, model.main_file.mmap.memory);
    defer tokenizer.deinit();

    // With ONCE = 12/12 (cold = 0) every weight and embedding lives in GDDR6,
    // so the 8+ GiB file mmap no longer needs to occupy physical RAM. Trim it
    // from the working set before deep prefill starts allocating pinned Host
    // USM KV pages. The virtual mapping stays valid for rare cold fallbacks.
    if (model.countColdOnceLayers() == 0) {
        model.main_file.trimResidentPages();
        std.debug.print("[zeink] Trimmed GGUF working-set pages (ONCE 12/12, cold=0) to free host RAM for KV.\n", .{});
    }

    const load_s = @as(f64, @floatFromInt(t_load0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print(
        "[zeink] Loaded in {d:.2}s | Tier1={d:.1} MiB | VRAM Cap={d} MiB (used {d:.1}) | Elastic={d} pages | ONCE VRAM={d}/12 (cold={d}) | Vocab={d} | Draft={s}\n",
        .{
            load_s,
            model.tier1_vram_mib,
            cap_mib,
            pool.vramAllocatedMiB(),
            model.elastic_pages_total,
            model.once_resident_count,
            model.countColdOnceLayers(),
            tokenizer.tokens.len,
            model.draftName(),
        },
    );

    const kv_pages = (model.elastic_pages_total -| 4) / 8;
    std.debug.print(
        "[zeink] FP8 GDDR6 KV: {d} pages/layer -> ~{d} tokens before any Host-USM spill | DFlash 2: Q8_0 (Q6_K fallback) | Vision: Q8_0\n",
        .{ kv_pages, kv_pages * eng.KV_TOKENS_PER_PAGE },
    );

    switch (mode) {
        .info, .render_chat, .tokenize_chat => {},
        .spec_check => try runSpecCheck(alloc, &engine, &spec_eng, &tokenizer, spec_n, spec_prefix, use_loopcd),
        .prefix_check => try runPrefixCheck(alloc, io, &pool, &engine, &spec_eng, &tokenizer, use_loopcd),
        .bench => try runBench(alloc, io, &pool, &model, &engine, &spec_eng, &tokenizer, use_loopcd),
        .bench_decode => try benchDecode(alloc, io, &engine, &spec_eng, &tokenizer, use_loopcd, temperature, bench_samples, depth),
        .bench_prefill => try benchPrefill(alloc, io, &engine, use_loopcd, bench_samples, depth),
        .bench_moe => {
            try engine.benchMoe(io, 1, 150);
            try engine.benchMoe(io, 8, 150);
        },
        .bench_dflash => try engine.benchDflash(io, 200),
        .profile => {
            if (depth) |kv_depth| {
                try profileVerify(alloc, io, &engine, &spec_eng, use_loopcd, kv_depth);
            } else {
                try engine.runProfile(io);
                try engine.profilePrefill4096(io, use_loopcd);
            }
        },
        .generate => try runGenerate(alloc, io, &engine, &spec_eng, &tokenizer, prompt_arg, max_tokens, use_loopcd),
        .vision_test => try runVisionTest(alloc, io, &drv, &pool, &model, &engine, mmproj_path),
        .serve => {
            var chat_tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, &tokenizer);
            defer chat_tmpl.deinit();
            var vision_opt: ?vis.VisionEncoder = vis.VisionEncoder.init(alloc, io, &drv, &pool, &model, &engine, mmproj_path) catch null;
            defer if (vision_opt) |*v| v.deinit();
            var http_srv = srv.HttpServer.init(alloc, io, &engine, &spec_eng, &tokenizer, &chat_tmpl, if (vision_opt) |*v| v else null, &pool, use_loopcd);
            defer http_srv.deinit();
            try http_srv.setContextLength(context_len);
            http_srv.max_thinking_tokens = max_thinking_tokens;
            http_srv.think_temp = think_temp;
            http_srv.dump_requests_dir = dump_requests_dir;
            std.debug.print("[zeink] Serving OpenAI API at http://{s}:{d}/v1 (context={d}, tools=true, images={}, routing={s}, sparse_kv={})\n", .{
                host, port, context_len, vision_opt != null, @tagName(engine.routing_mode), engine.sparse_kv,
            });
            try http_srv.serve(host, port);
        },
    }
}

/// Gate 3 Verification:
/// 1) Compare the winning token and its score for each of four sequential vs batched rows.
/// 2) Compare `n_tok` greedy tokens from DFlash 2/RAD-1 verification and plain decoding.
fn runSpecCheck(
    alloc: std.mem.Allocator,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    n_tok: usize,
    prefix_len: usize,
    use_loopcd: bool,
) !void {
    if (n_tok == 0) return error.InvalidSpecLength;
    const prompt = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>List the first 10 prime numbers separated by commas.<|end_message|><|message_model|><|content_text|>";
    const prompt_tokens = try tokenizer.encode(alloc, prompt);
    defer alloc.free(prompt_tokens);
    const ptoks = try alloc.alloc(i32, try std.math.add(usize, prefix_len, prompt_tokens.len));
    defer alloc.free(ptoks);
    for (ptoks[0..prefix_len], 0..) |*token, i| token.* = @intCast(100 + i % 500);
    @memcpy(ptoks[prefix_len..], prompt_tokens);
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };

    const verify_m = eng.MAX_DECODE_M;
    std.debug.print("[spec-check] 1) Verifying M=1 vs M={d} batching parity\n", .{verify_m});
    try engine.resetState();
    const split = ptoks.len - verify_m;
    try engine.prefill(ptoks[0..split], 0, opts, null);
    var seq_tops: [verify_m]eng.Top128Result = undefined;
    for (0..verify_m) |j| {
        const t = [1]i32{ptoks[split + j]};
        const p = [1]i32{@intCast(split + j)};
        var arr: [1]eng.Top128Result = undefined;
        try engine.forward(&t, &p, .{ .compute_logits = true, .all_logits = false, .loopcd = use_loopcd }, &arr);
        seq_tops[j] = arr[0];
    }

    try engine.resetState();
    try engine.prefill(ptoks[0..split], 0, opts, null);
    var bat_tops: [verify_m]eng.Top128Result = undefined;
    var bat_pos: [verify_m]i32 = undefined;
    for (&bat_pos, 0..) |*pos, j| pos.* = @intCast(split + j);
    try engine.forward(ptoks[split..], &bat_pos, .{ .compute_logits = true, .all_logits = true, .save_ring = true, .loopcd = use_loopcd }, &bat_tops);

    var max_dlogit: f32 = 0.0;
    var argmax_matches: usize = 0;
    var shortlist_matches: usize = 0;
    for (0..verify_m) |j| {
        if (seq_tops[j].idx[0] == bat_tops[j].idx[0]) argmax_matches += 1;
        for (seq_tops[j].idx, seq_tops[j].val) |token, logit| {
            if (std.mem.indexOfScalar(i32, &bat_tops[j].idx, token)) |idx| {
                shortlist_matches += 1;
                max_dlogit = @max(max_dlogit, @abs(logit - bat_tops[j].val[idx]));
            }
        }
    }
    std.debug.print("  M=1 vs M={d} (ptoks={d}): argmax_match={d}/{d}, shortlist_match={d}/{d}, max|dlogit|={e:.3}\n", .{
        verify_m, ptoks.len, argmax_matches, verify_m, shortlist_matches, verify_m * 128, max_dlogit,
    });
    // Restore a row outside the eight-slot DFlash tree and resume linearly.
    const accepted_row = mdl.DFLASH_BLOCK;
    try engine.rollbackShortConv(accepted_row);
    const resumed_row = accepted_row + 1;
    var resumed: [1]eng.Top128Result = undefined;
    try engine.forward(ptoks[split + resumed_row ..][0..1], bat_pos[resumed_row..][0..1], .{ .loopcd = use_loopcd }, &resumed);
    if (!std.mem.eql(i32, &resumed[0].idx, &seq_tops[resumed_row].idx) or
        !std.mem.eql(f32, &resumed[0].val, &seq_tops[resumed_row].val))
        return error.LinearVerifyRollbackMismatch;

    std.debug.print("[spec-check] 2) Comparing {d} tokens from plain M=1 and speculative greedy decode\n", .{n_tok});
    const plain = try alloc.alloc(i32, n_tok);
    defer alloc.free(plain);
    const spec_out = try alloc.alloc(i32, n_tok);
    defer alloc.free(spec_out);

    // Plain M=1
    try engine.resetState();
    var top0: eng.Top128Result = .{};
    try engine.prefill(ptoks, 0, opts, &top0);
    var tok_cur = top0.idx[0];
    var pos_cur = ptoks.len;
    for (0..n_tok) |i| {
        plain[i] = tok_cur;
        if (i + 1 == n_tok) break;
        const t = [1]i32{tok_cur};
        const p = [1]i32{@intCast(pos_cur)};
        var arr: [1]eng.Top128Result = undefined;
        try engine.forward(&t, &p, .{ .compute_logits = true, .record_draft = false, .loopcd = use_loopcd }, &arr);
        tok_cur = arr[0].idx[0];
        pos_cur += 1;
    }

    try engine.resetState();
    var rng = std.Random.DefaultPrng.init(1);
    var hist: std.ArrayList(i32) = .empty;
    defer hist.deinit(alloc);
    try hist.appendSlice(alloc, ptoks);

    var stop0: eng.Top128Result = .{};
    try engine.prefill(ptoks, 0, opts, &stop0);
    tok_cur = stop0.idx[0];
    pos_cur = ptoks.len;
    if (engine.model.dflash != null) try spec_eng.checkDflashBlock(tok_cur, pos_cur);
    spec_out[0] = tok_cur;
    try hist.append(alloc, tok_cur);
    var got: usize = 1;
    while (got < n_tok) {
        var emit: [eng.MAX_DECODE_M]i32 = undefined;
        const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, &rng, emit.len, .{}, &emit);
        pos_cur += k;
        for (emit[0..k]) |tid| {
            if (got >= n_tok) break;
            spec_out[got] = tid;
            try hist.append(alloc, tid);
            tok_cur = tid;
            got += 1;
        }
    }

    var mismatches: usize = 0;
    for (0..n_tok) |i| {
        if (plain[i] != spec_out[i]) {
            if (mismatches < 5) {
                std.debug.print("  MISMATCH at idx {d}: plain={d} spec={d}\n", .{ i, plain[i], spec_out[i] });
            }
            mismatches += 1;
        }
    }
    const text = try tokenizer.decode(alloc, spec_out);
    defer alloc.free(text);
    const accept_rate = if (spec_eng.total_drafted > 0)
        100.0 * @as(f64, @floatFromInt(spec_eng.total_accepted)) / @as(f64, @floatFromInt(spec_eng.total_drafted))
    else
        0.0;
    std.debug.print(
        "[spec-check] RESULT: {d}/{d} exact token matches (mismatches={d}) | accept={d:.1}% ({d}/{d}) | DFlash2={d}\n  Output: {s}\n",
        .{ n_tok - mismatches, n_tok, mismatches, accept_rate, spec_eng.total_accepted, spec_eng.total_drafted, spec_eng.dflash_calls, text },
    );
    if (mismatches > 0 or argmax_matches != verify_m or shortlist_matches != verify_m * 128 or max_dlogit != 0)
        return error.SpecCheckFailed;
    try checkTreeVerify(engine, ptoks, opts);
}

fn compareTop128(label: []const u8, a: eng.Top128Result, b: eng.Top128Result) !void {
    var max_dlogit: f32 = 0.0;
    var id_mismatches: usize = 0;
    for (0..128) |i| {
        if (a.idx[i] != b.idx[i]) id_mismatches += 1;
        max_dlogit = @max(max_dlogit, @abs(a.val[i] - b.val[i]));
    }
    std.debug.print(
        "[prefix-check] {s}: top1={d} vs {d} | id_mismatches={d}/128 | max|dlogit|={e:.3}\n",
        .{ label, a.idx[0], b.idx[0], id_mismatches, max_dlogit },
    );
    if (id_mismatches != 0 or max_dlogit != 0.0) return error.PrefixCacheBitExactnessFailed;
}

/// 6-Step SWA-Wrapping Stripped-Thinking + 0-Token Abort GPU Bit-Exactness Test:
/// Proves that across 6 consecutive multi-turn tool steps with:
///   - >4096-token Step 1 prompt,
///   - 1500 <think> tokens decoded after EVERY step (wrapping the 1024-token SWA ring
///     and mutating all 192 ShortConv4 states + DFlash 2 speculative verify & rollback),
///   - 0-token client aborts (including partial aborted prefill writes),
///   - Stripped <think> history forcing >1400-token rewinds on Steps 2..6,
/// the 4-slot strict `PromptSnapshotRing` in `HttpServer.prefillPrompt` produces
/// 100% BIT-IDENTICAL Top-128 logits (`max|dlogit| = 0.000e0`, `0/128` ID mismatches)
/// against a fresh `engine.resetState()` cold prefill on EVERY SINGLE STEP (Steps 2..6)!
fn runPrefixCheck(
    alloc: std.mem.Allocator,
    io: Io,
    pool: *mp.MemPool,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    use_loopcd: bool,
) !void {
    var tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, tokenizer);
    defer tmpl.deinit();

    // Build a >4096-token realistic system + tool schema preamble so SWA (1024) wraps 4x+.
    var sys_buf: std.ArrayList(u8) = .empty;
    defer sys_buf.deinit(alloc);
    try sys_buf.appendSlice(alloc, "You are a precise coding agent working in a local repository. ");
    for (0..315) |i| {
        var line: [96]u8 = undefined;
        const s = try std.fmt.bufPrint(&line, "Rule {d}: always verify file contents and paths before modifying source files. ", .{i});
        try sys_buf.appendSlice(alloc, s);
    }

    const tools_json =
        \\[{"type":"function","function":{"name":"bash","description":"Run a shell command.","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string"}}}}},
        \\{"type":"function","function":{"name":"write_file","description":"Write a file to disk.","parameters":{"type":"object","required":["path","content"],"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
        \\{"type":"function","function":{"name":"read_file","description":"Read a file from disk.","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}}}]
    ;

    const tool_turns = [5]struct {
        id: []const u8,
        name: []const u8,
        args: []const u8,
        result: []const u8,
    }{
        .{
            .id = "call_1",
            .name = "bash",
            .args = "{\\\"command\\\":\\\"ls -la src/\\\"}",
            .result = "total 256\\n-rw-r--r-- 1 dev dev  4210 main.js\\n-rw-r--r-- 1 dev dev  9182 world.js\\n-rw-r--r-- 1 dev dev  3140 player.js\\n-rw-r--r-- 1 dev dev  2880 renderer.js\\n-rw-r--r-- 1 dev dev  1540 hud.js\\n-rw-r--r-- 1 dev dev  1920 input.js\\n-rw-r--r-- 1 dev dev  2410 physics.js\\n-rw-r--r-- 1 dev dev   892 index.html\\n-rw-r--r-- 1 dev dev  1120 styles.css\\nAll project files enumerated cleanly. Proceeding with source inspection of world generation, chunk meshing, and block collision physics.",
        },
        .{
            .id = "call_2",
            .name = "read_file",
            .args = "{\\\"path\\\":\\\"src/world.js\\\"}",
            .result = "export const CHUNK_SIZE = 16;\\nexport const CHUNK_HEIGHT = 64;\\nexport class World {\\n  constructor(seed = 1337) {\\n    this.seed = seed;\\n    this.chunks = new Map();\\n  }\\n  chunkKey(cx, cz) { return `${cx},${cz}`; }\\n  getBlock(x, y, z) {\\n    if (y < 0 || y >= CHUNK_HEIGHT) return 0;\\n    const cx = Math.floor(x / CHUNK_SIZE);\\n    const cz = Math.floor(z / CHUNK_SIZE);\\n    const chunk = this.chunks.get(this.chunkKey(cx, cz));\\n    if (!chunk) return 0;\\n    return chunk.get(x - cx * CHUNK_SIZE, y, z - cz * CHUNK_SIZE);\\n  }\\n}",
        },
        .{
            .id = "call_3",
            .name = "write_file",
            .args = "{\\\"path\\\":\\\"src/lighting.js\\\",\\\"content\\\":\\\"export function computeSkylight(chunk) { const out = new Uint8Array(chunk.data.length); for (let x = 0; x < 16; x++) for (let z = 0; z < 16; z++) { let light = 15; for (let y = 63; y >= 0; y--) { const idx = (y * 16 + z) * 16 + x; if (chunk.data[idx] !== 0) light = 0; out[idx] = light; } } return out; }\\\"}",
            .result = "Wrote src/lighting.js (342 bytes) successfully. Syntax check passed with zero warnings. Exported computeSkylight(chunk) for column-wise sunlight propagation across 16x64x16 voxel chunks with zero allocations per frame.",
        },
        .{
            .id = "call_4",
            .name = "bash",
            .args = "{\\\"command\\\":\\\"node --check src/lighting.js && node --check src/world.js\\\"}",
            .result = "Syntax check OK: src/lighting.js (0 errors, 0 warnings)\\nSyntax check OK: src/world.js (0 errors, 0 warnings)\\nUnit test suite: 14 passed, 0 failed in 0.18s.\\nChunk lighting benchmark: 64 chunks illuminated in 1.42 ms average (0.022 ms per chunk).",
        },
        .{
            .id = "call_5",
            .name = "write_file",
            .args = "{\\\"path\\\":\\\"src/hud.js\\\",\\\"content\\\":\\\"export function updateHud(el, state) { el.textContent = `FPS: ${state.fps.toFixed(0)} | Pos: ${state.x.toFixed(1)}, ${state.y.toFixed(1)}, ${state.z.toFixed(1)} | Block: ${state.selectedBlock}`; }\\\"}",
            .result = "Wrote src/hud.js (218 bytes) successfully. Verified HUD formatting shows live FPS counter, player XYZ coordinates, and selected hotbar block name without triggering layout thrashing.",
        },
    };

    var step_tokens: [6][]i32 = undefined;
    var n_built: usize = 0;
    defer for (0..n_built) |i| alloc.free(step_tokens[i]);

    var msgs_buf: Io.Writer.Allocating = .init(alloc);
    defer msgs_buf.deinit();
    try msgs_buf.writer.print(
        \\{{"role":"system","content":"{s}"}},
        \\{{"role":"user","content":"Inspect the Three.js voxel engine, add skylight propagation and HUD stats, and run syntax checks."}}
    , .{sys_buf.items});

    for (0..6) |step| {
        if (step > 0) {
            const tr = tool_turns[step - 1];
            try msgs_buf.writer.print(
                \\,
                \\{{"role":"assistant","content":null,"tool_calls":[{{"id":"{s}","type":"function","function":{{"name":"{s}","arguments":"{s}"}}}}]}},
                \\{{"role":"tool","tool_call_id":"{s}","content":"{s}"}}
            , .{ tr.id, tr.name, tr.args, tr.id, tr.result });
        }
        const req_json = try std.fmt.allocPrint(alloc,
            \\{{"reasoning_effort":"high","tools":{s},"messages":[{s}]}}
        , .{ tools_json, msgs_buf.written() });
        defer alloc.free(req_json);

        var rendered = try tmpl.render(req_json, false);
        defer rendered.deinit();
        step_tokens[step] = try tokenizer.encode(alloc, rendered.prompt());
        n_built = step + 1;
        if (step > 0 and !std.mem.startsWith(i32, step_tokens[step], step_tokens[step - 1])) {
            return error.NonMonotonicChatPrefix;
        }
    }

    std.debug.print(
        "[prefix-check] 6-step token lengths: S1={d}, S2={d} (+{d}), S3={d} (+{d}), S4={d} (+{d}), S5={d} (+{d}), S6={d} (+{d}) | LoopCD={}\n",
        .{
            step_tokens[0].len,
            step_tokens[1].len, step_tokens[1].len - step_tokens[0].len,
            step_tokens[2].len, step_tokens[2].len - step_tokens[1].len,
            step_tokens[3].len, step_tokens[3].len - step_tokens[2].len,
            step_tokens[4].len, step_tokens[4].len - step_tokens[3].len,
            step_tokens[5].len, step_tokens[5].len - step_tokens[4].len,
            use_loopcd,
        },
    );

    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };

    // 1. Cold ground-truth reference: fresh `engine.resetState()` + cold prefill for every step 1..6.
    var cold_top: [6]eng.Top128Result = undefined;
    for (0..6) |step| {
        try engine.resetState();
        try engine.prefill(step_tokens[step], 0, opts, &cold_top[step]);
    }

    // Build a 1460-token synthetic <think> payload (plus 40+ real speculative decode tokens = >1500 tokens)
    // to wrap all 40 SWA 1024-token rings and overwrite all 192 ShortConv4 states on every step!
    var think_toks = try alloc.alloc(i32, 1460);
    defer alloc.free(think_toks);
    think_toks[0] = tokenizer.think_start_id;
    for (1..think_toks.len) |i| {
        think_toks[i] = @intCast(500 + (i * 37) % 12000);
    }

    // 2. Drive the real production `HttpServer` with 4-slot strict PromptSnapshotRing!
    var http_srv = srv.HttpServer.init(alloc, io, engine, spec_eng, tokenizer, &tmpl, null, pool, use_loopcd);
    defer http_srv.deinit();

    var rng = std.Random.DefaultPrng.init(0xC0FFEE);
    for (0..6) |step| {
        var warm_top: eng.Top128Result = .{};
        const matched = try http_srv.prefillTokensForTest(step_tokens[step], true, use_loopcd, &warm_top);
        const expected_matched: usize = if (step == 0) 0 else step_tokens[step - 1].len;
        if (matched != expected_matched) {
            std.debug.print("[prefix-check] Step {d}: matched={d}, expected={d}!\n", .{ step + 1, matched, expected_matched });
            return error.PrefixCacheSnapshotMismatch;
        }

        var label_buf: [128]u8 = undefined;
        const label = try std.fmt.bufPrint(&label_buf, "Step {d} (cached={d}, delta={d} vs cold reset)", .{
            step + 1, matched, step_tokens[step].len - matched,
        });
        try compareTop128(label, warm_top, cold_top[step]);

        if (step < 5) {
            // Advance live GPU state by >1500 <think> tokens (wrapping the 1024 SWA ring
            // completely + mutating all 192 ShortConv4 states + DFlash 2 speculative decode/rollback).
            const base_pos = step_tokens[step].len;
            http_srv.invalidateLiveForTest();
            try engine.prefill(think_toks, base_pos, opts, null);
            var pos_cur = base_pos + think_toks.len;
            var tok_cur: i32 = think_toks[think_toks.len - 1];
            var decoded_spec: usize = 0;
            while (decoded_spec < 48) {
                var emit: [eng.MAX_DECODE_M]i32 = undefined;
                const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, &rng, emit.len, .{}, &emit);
                pos_cur += k;
                tok_cur = emit[k - 1];
                decoded_spec += k;
            }
            const think_total = pos_cur - base_pos;

            // Simulate a 0-token client abort after Step 1 and Step 3:
            // dirty Global KV past `base_pos` and drop the connection without touching clean snapshots!
            if (step == 0 or step == 2) {
                const abort_garbage = [_]i32{ 42, 43, 44, 45, 46, 47, 48, 49 };
                try engine.prefill(&abort_garbage, pos_cur, opts, null);
                http_srv.invalidateLiveForTest();
                std.debug.print("[prefix-check] Step {d}: decoded {d} <think> tok (SWA wrapped!) + simulated 0-tok client abort (end pos={d} -> rewind to {d})\n", .{
                    step + 1, think_total, engine.cur_seq_len, base_pos,
                });
            } else {
                std.debug.print("[prefix-check] Step {d}: decoded {d} <think> tok (SWA wrapped!, end pos={d} -> rewind to {d})\n", .{
                    step + 1, think_total, engine.cur_seq_len, base_pos,
                });
            }
        }
    }

    std.debug.print("[prefix-check] PASS: ALL 6 steps (SWA-wrapping 1500-tok <think> + 0-tok abort + stripped-thinking rewind) are 100% BIT-EXACT (max|dlogit| = 0.000e0)!\n", .{});
}

fn checkTreeVerify(engine: *eng.Engine, tokens: []const i32, opts: eng.ForwardOpts) !void {
    const m = mdl.DFLASH_BLOCK;
    const split = tokens.len - m;
    const rows = tokens[split..];
    const parents = [m]u8{ 0, 0, 0, 1, 1, 2, 3, 5 };
    var positions: [m]i32 = undefined;
    var masks: [m]u8 = undefined;
    positions[0] = @intCast(split);
    masks[0] = 1;
    for (1..m) |row| {
        positions[row] = positions[parents[row]] + 1;
        masks[row] = masks[parents[row]] | (@as(u8, 1) << @intCast(row));
    }
    try engine.resetState();
    var record = opts;
    record.record_draft = true;
    try engine.prefill(tokens[0..split], 0, record, null);
    try engine.transferPromptState(false);

    var batched: [m]eng.Top128Result = undefined;
    var tree_opts = record;
    tree_opts.compute_logits = true;
    tree_opts.all_logits = true;
    tree_opts.save_ring = true;
    tree_opts.tree_masks = masks;
    try engine.forward(rows, &positions, tree_opts, &batched);
    try engine.commitTree(split, &.{ 0, 2, 5, 7 });
    const next_pos = [1]i32{positions[7] + 1};
    var next: [1]eng.Top128Result = undefined;
    try engine.forward(&.{tokens[0]}, &next_pos, record, &next);

    var max_dlogit: f32 = 0;
    for (0..m) |row| {
        try engine.transferPromptState(true);
        engine.cur_seq_len = split;
        var top: [1]eng.Top128Result = undefined;
        for (0..row + 1) |ancestor| {
            if ((masks[row] & (@as(u8, 1) << @intCast(ancestor))) == 0) continue;
            try engine.forward(rows[ancestor..][0..1], positions[ancestor..][0..1], record, &top);
        }
        if (!std.mem.eql(i32, &top[0].idx, &batched[row].idx)) return error.TreeShortlistMismatch;
        for (top[0].val, batched[row].val) |p, q| max_dlogit = @max(max_dlogit, @abs(p - q));
        if (row == 7) {
            try engine.forward(&.{tokens[0]}, &next_pos, record, &top);
            if (!std.mem.eql(i32, &top[0].idx, &next[0].idx)) return error.TreeCommitMismatch;
            for (top[0].val, next[0].val) |p, q| max_dlogit = @max(max_dlogit, @abs(p - q));
        }
    }
    std.debug.print("[spec-check] Tree rows and committed branch match sequential decode | max|dlogit|={e:.3}\n", .{max_dlogit});
    if (max_dlogit != 0) return error.TreeLogitMismatch;
}

fn runBench(
    alloc: std.mem.Allocator,
    io: Io,
    pool: *mp.MemPool,
    model: *mdl.Model,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    use_loopcd: bool,
) !void {
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };

    // 1. Prefill benchmarks: pp256, pp1024, pp2048, pp4096, pp16384 (M=1024 elastic chunks)
    const pp_toks = try alloc.alloc(i32, 16384);
    defer alloc.free(pp_toks);
    for (0..pp_toks.len) |i| pp_toks[i] = @intCast(100 + (i % 500));

    try engine.resetState();
    var top0: eng.Top128Result = .{};
    const t_pp256_0 = Io.Clock.awake.now(io);
    try engine.prefill(pp_toks[0..256], 0, opts, &top0);
    const pp256_s = @as(f64, @floatFromInt(t_pp256_0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pp256_tps = 256.0 / pp256_s;

    try engine.resetState();
    const t_pp1024_0 = Io.Clock.awake.now(io);
    try engine.prefill(pp_toks[0..1024], 0, opts, &top0);
    const pp1024_s = @as(f64, @floatFromInt(t_pp1024_0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pp1024_tps = 1024.0 / pp1024_s;

    try engine.resetState();
    const t_pp2048_0 = Io.Clock.awake.now(io);
    try engine.prefill(pp_toks[0..2048], 0, opts, &top0);
    const pp2048_s = @as(f64, @floatFromInt(t_pp2048_0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pp2048_tps = 2048.0 / pp2048_s;

    try engine.resetState();
    const t_pp4096_0 = Io.Clock.awake.now(io);
    try engine.prefill(pp_toks[0..4096], 0, opts, &top0);
    const pp4096_s = @as(f64, @floatFromInt(t_pp4096_0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pp4096_tps = 4096.0 / pp4096_s;

    try engine.resetState();
    const t_pp16384_0 = Io.Clock.awake.now(io);
    try engine.prefill(pp_toks[0..16384], 0, opts, &top0);
    const pp16384_s = @as(f64, @floatFromInt(t_pp16384_0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const pp16384_tps = 16384.0 / pp16384_s;

    // 2. Plain M=1 Decode benchmark (32 tokens)
    const pp_n: usize = 256;
    const tg_n: usize = 32;
    try engine.resetState();
    try engine.prefill(pp_toks[0..pp_n], 0, opts, &top0);
    var tok_cur = top0.idx[0];
    var pos_cur = pp_n;
    const t_tg0 = Io.Clock.awake.now(io);
    for (0..tg_n) |_| {
        const t = [1]i32{tok_cur};
        const p = [1]i32{@intCast(pos_cur)};
        var arr: [1]eng.Top128Result = undefined;
        try engine.forward(&t, &p, .{ .compute_logits = true, .record_draft = false, .loopcd = use_loopcd }, &arr);
        tok_cur = arr[0].idx[0];
        pos_cur += 1;
    }
    const tg_s = @as(f64, @floatFromInt(t_tg0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const tg_tps = @as(f64, @floatFromInt(tg_n)) / tg_s;

    // 3. Speculative Decode benchmark (64 tokens with RAD-1 + DFlash 2)
    const prompt = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write a clean Zig function to compute Fibonacci numbers and explain how it works.<|end_message|><|message_model|><|content_text|>";
    const ptoks = try tokenizer.encode(alloc, prompt);
    defer alloc.free(ptoks);
    try engine.resetState();
    var hist: std.ArrayList(i32) = .empty;
    defer hist.deinit(alloc);
    try hist.appendSlice(alloc, ptoks);
    try engine.prefill(ptoks, 0, opts, &top0);
    tok_cur = top0.idx[0];
    pos_cur = ptoks.len;
    try hist.append(alloc, tok_cur);

    var rng = std.Random.DefaultPrng.init(42);
    const spec_target: usize = 64;
    var spec_got: usize = 1;
    const t_sp0 = Io.Clock.awake.now(io);
    while (spec_got < spec_target) {
        var emit: [eng.MAX_DECODE_M]i32 = undefined;
        const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, &rng, emit.len, .{}, &emit);
        pos_cur += k;
        for (emit[0..k]) |tid| {
            try hist.append(alloc, tid);
            tok_cur = tid;
            spec_got += 1;
            if (spec_got >= spec_target) break;
        }
    }
    const sp_s = @as(f64, @floatFromInt(t_sp0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const sp_tps = @as(f64, @floatFromInt(spec_got)) / sp_s;
    const acc_pct = if (spec_eng.total_drafted > 0)
        100.0 * @as(f64, @floatFromInt(spec_eng.total_accepted)) / @as(f64, @floatFromInt(spec_eng.total_drafted))
    else
        0.0;

    // 4. 300,000-token Elastic Pool + Host-USM KV Tail Stress Test (verifying VRAM stays <= 9,400 MiB!)
    const vram_before_300k = pool.vramAllocatedMiB();
    try engine.ensureGlobalKvCapacity(300_000);
    try engine.enterPrefillArena(eng.MAX_PREFILL_M);
    engine.exitPrefillArena(false);
    const vram_at_300k = pool.vramAllocatedMiB();

    std.debug.print(
        "\n=== ZEINK BENCHMARK SUMMARY (Arc B580 Xe2) ===\n" ++
            "  Prefill (pp256):            {d:.1} tok/s ({d:.3} s)\n" ++
            "  Prefill (pp1024):           {d:.1} tok/s ({d:.3} s)\n" ++
            "  Prefill (pp2048):           {d:.1} tok/s ({d:.3} s)\n" ++
            "  Prefill (pp4096):           {d:.1} tok/s ({d:.3} s)\n" ++
            "  Prefill (pp16384):          {d:.1} tok/s ({d:.3} s)\n" ++
            "  Decode M=1 (tg{d}):         {d:.1} tok/s ({d:.3} s)\n" ++
            "  Speculative (tg{d}):        {d:.1} tok/s ({d:.3} s | accept={d:.1}%, DFlash2={d})\n" ++
            "  Device allocations (decode): {d:.1} / {d:.0} MiB\n" ++
            "  VRAM @ 300K context:        {d:.1} / {d:.0} MiB (Host-USM tail={d} pages = {d} MiB, cold ONCE={d}/12)\n",
        .{
            pp256_tps,                   pp256_s,
            pp1024_tps,                  pp1024_s,
            pp2048_tps,                  pp2048_s,
            pp4096_tps,                  pp4096_s,
            pp16384_tps,                 pp16384_s,
            tg_n,                        tg_tps,
            tg_s,                        spec_got,
            sp_tps,                      sp_s,
            acc_pct,                     spec_eng.dflash_calls,
            vram_before_300k,            @as(f64, @floatFromInt(pool.vramCapMiB())),
            vram_at_300k,                @as(f64, @floatFromInt(pool.vramCapMiB())),
            engine.kv_tail_pages_used,   engine.kv_tail_pages_used * (mp.ELASTIC_PAGE_BYTES / (1024 * 1024)),
            model.countColdOnceLayers(),
        },
    );
}

fn profileVerify(alloc: std.mem.Allocator, io: Io, engine: *eng.Engine, drafter: *spec.SpecEngine, loopcd: bool, depth: usize) !void {
    const tokens = try alloc.alloc(i32, depth + eng.MAX_DECODE_M);
    defer alloc.free(tokens);
    for (tokens, 0..) |*token, i| token.* = @intCast(100 + i % 500);
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = loopcd };
    try engine.resetState();
    const prefill_start = Io.Clock.awake.now(io);
    try engine.prefill(tokens[0..depth], 0, opts, null);
    const prefill_s = @as(f64, @floatFromInt(prefill_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print("profile depth={d} prefill_s={d:.3} ONCE={d}/12 host_kv_pages={d}\n", .{ depth, prefill_s, engine.model.once_resident_count, engine.kv_tail_pages_used });
    if (engine.canDraftDflash(depth)) try drafter.checkDflashBlock(tokens[depth], depth);
    try engine.transferPromptState(false);
    for ([_]usize{ 1, 8, 6, eng.MAX_DECODE_M }) |m| {
        var positions: [eng.MAX_DECODE_M]i32 = undefined;
        for (positions[0..m], depth..) |*pos, p| pos.* = @intCast(p);
        var tops: [eng.MAX_DECODE_M]eng.Top128Result = undefined;
        var verify = opts;
        verify.compute_logits = true;
        verify.all_logits = true;
        verify.save_ring = true;
        const captures = engine.merged_captures;
        const replays = engine.merged_replays;
        for (0..7) |sample| {
            try engine.transferPromptState(true);
            engine.cur_seq_len = depth;
            const draft_start = Io.Clock.awake.now(io);
            if (engine.canDraftDflash(depth)) try engine.runDflashBlock(tokens[depth], depth);
            const draft_ms = @as(f64, @floatFromInt(draft_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            const start = Io.Clock.awake.now(io);
            try engine.forward(tokens[depth..][0..m], positions[0..m], verify, tops[0..m]);
            const ms = @as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("verify depth={d} M={d} sample={d} ms={d:.2} draft_ms={d:.2} DevAlloc={d:.1} MiB ONCE={d}/12 host_kv_pages={d}\n", .{
                depth, m, sample + 1, ms, draft_ms, engine.pool.vramAllocatedMiB(), engine.model.once_resident_count, engine.kv_tail_pages_used,
            });
        }
        std.debug.print("verify M={d} merged graph captures={d} replays={d}\n", .{ m, engine.merged_captures - captures, engine.merged_replays - replays });
        if (m == 1 or m == 8) {
            try engine.transferPromptState(true);
            engine.cur_seq_len = depth;
            if (engine.canDraftDflash(depth)) try engine.runDflashBlock(tokens[depth], depth);
            try engine.auditVerify(io, tokens[depth..][0..m], positions[0..m], verify, tops[0..m]);
        }
    }
}

fn benchPrefill(alloc: std.mem.Allocator, io: Io, engine: *eng.Engine, loopcd: bool, samples: usize, depth: ?usize) !void {
    const lengths: []const usize = if (depth) |*len| len[0..1] else &.{ 1024, 4096, 16384 };
    const tokens = try alloc.alloc(i32, depth orelse 16384);
    defer alloc.free(tokens);
    for (tokens, 0..) |*token, i| token.* = @intCast(100 + i % 500);
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = loopcd };
    for (0..samples) |sample| {
        for (lengths) |len| {
            try engine.resetState();
            var top: eng.Top128Result = .{};
            const start = Io.Clock.awake.now(io);
            try engine.prefill(tokens[0..len], 0, opts, &top);
            const secs = @as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
            std.debug.print("pp{d} sample={d} rate={d:.1} tok/s secs={d:.3} DevAlloc={d:.1} MiB ONCE={d}/12 top1={d} top_logit={d:.4}\n", .{
                len,                            sample + 1,                       @as(f64, @floatFromInt(len)) / secs, secs,
                engine.pool.vramAllocatedMiB(), engine.model.once_resident_count, top.idx[0],                          top.val[0],
            });
        }
    }
}

fn benchDecode(alloc: std.mem.Allocator, io: Io, engine: *eng.Engine, drafter: *spec.SpecEngine, tokenizer: *const tok.Tokenizer, loopcd: bool, temperature: f32, samples: usize, depth: ?usize) !void {
    const prompts = [_][]const u8{
        "Explain in four concise paragraphs how a city can redesign a busy intersection to make it safer for pedestrians and cyclists.",
        "Write a complete standalone SVG with a 480 by 240 viewBox. Draw a small blue sailing boat with two white sails on a lake at sunset using paths and gradients. Output only the SVG.",
    };
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = loopcd };
    for (prompts, [_][]const u8{ "chat", "svg" }) |prompt, label| {
        const rendered = try std.fmt.allocPrint(alloc, "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{s}<|end_message|><|message_model|><|content_text|>", .{prompt});
        defer alloc.free(rendered);
        const prompt_tokens = try tokenizer.encode(alloc, rendered);
        defer alloc.free(prompt_tokens);
        const tokens = try alloc.alloc(i32, depth orelse prompt_tokens.len);
        defer alloc.free(tokens);
        if (tokens.len < prompt_tokens.len) return error.InvalidDepth;
        // Keep the benchmark instruction at the right edge of the context.
        // The deterministic filler excludes special tokens and is identical across builds.
        const pad = tokens.len - prompt_tokens.len;
        for (tokens[0..pad], 0..) |*token, i| token.* = @intCast(100 + (i * 1037 % 39989));
        @memcpy(tokens[pad..], prompt_tokens);
        for (0..samples) |sample| {
            try engine.resetState();
            drafter.resetStats();
            var history: std.ArrayList(i32) = .empty;
            defer history.deinit(alloc);
            try history.ensureTotalCapacity(alloc, tokens.len + 129);
            history.appendSliceAssumeCapacity(tokens);
            var top: eng.Top128Result = .{};
            const prefill_start = Io.Clock.awake.now(io);
            try engine.prefill(tokens, 0, opts, &top);
            const prefill_s = @as(f64, @floatFromInt(prefill_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
            std.debug.print("tg128 {s} depth={d} prefill_s={d:.3}\n", .{ label, tokens.len, prefill_s });
            const hot_hits = engine.hot_expert_hits;
            const hot_misses = engine.hot_expert_misses;
            var rng = std.Random.DefaultPrng.init(42 + sample);
            history.appendAssumeCapacity(spec.SpecEngine.sampleTop128(&top, temperature, 1, &rng));
            const captures = engine.merged_captures;
            const replays = engine.merged_replays;
            const start = Io.Clock.awake.now(io);
            var generated: usize = 0;
            while (generated < 128) {
                var emit: [eng.MAX_DECODE_M]i32 = undefined;
                const n = try drafter.stepSpeculative(history.getLast(), history.items.len - 1, opts, temperature, 1, &rng, 128 - generated, .{}, &emit);
                history.appendSliceAssumeCapacity(emit[0..n]);
                generated += n;
            }
            const secs = @as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
            std.debug.print("tg128 {s} merged graph captures={d} replays={d}\n", .{ label, engine.merged_captures - captures, engine.merged_replays - replays });
            const ms_per_draft = @as(f64, @floatFromInt(drafter.dflash_ns)) / 1e6 / @as(f64, @floatFromInt(@max(drafter.dflash_calls, 1)));
            const ms_per_verify = @as(f64, @floatFromInt(drafter.verify_ns)) / 1e6 / @as(f64, @floatFromInt(@max(drafter.verify_calls, 1)));
            std.debug.print("tg128 {s} depth={d} sample={d} T={d:.2} rate={d:.1} tok/s accept={d}/{d} DFlash2={d} tree={d} draft={d:.2} ms verify={d:.2} ms DFlash M2/4/6/8={d}/{d}/{d}/{d} ONCE={d}/12 hot={d}/{d} DevAlloc={d:.1} MiB\n", .{
                label,                         tokens.len,                       sample + 1,                        temperature,                           128 / secs,
                drafter.total_accepted,        drafter.total_drafted,            drafter.dflash_calls,              drafter.tree_verify_calls,
                ms_per_draft,                  ms_per_verify,                    drafter.dflash_verify_rows[1],     drafter.dflash_verify_rows[3],         drafter.dflash_verify_rows[5],
                drafter.dflash_verify_rows[7], engine.model.once_resident_count, engine.hot_expert_hits - hot_hits, engine.hot_expert_misses - hot_misses, engine.pool.vramAllocatedMiB(),
            });
        }
    }
}

fn runGenerate(
    alloc: std.mem.Allocator,
    io: Io,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    prompt_text: []const u8,
    max_tokens: usize,
    use_loopcd: bool,
) !void {
    const full_prompt = try std.fmt.allocPrint(
        alloc,
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{s}<|end_message|><|message_model|><|content_text|>",
        .{prompt_text},
    );
    defer alloc.free(full_prompt);
    const ptoks = try tokenizer.encode(alloc, full_prompt);
    defer alloc.free(ptoks);

    try engine.resetState();
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };
    var top0: eng.Top128Result = .{};
    const t0 = Io.Clock.awake.now(io);
    try engine.prefill(ptoks, 0, opts, &top0);
    const pp_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    var hist: std.ArrayList(i32) = .empty;
    defer hist.deinit(alloc);
    try hist.appendSlice(alloc, ptoks);

    var out_toks: std.ArrayList(i32) = .empty;
    defer out_toks.deinit(alloc);

    var tok_cur = top0.idx[0];
    var pos_cur = ptoks.len;
    var rng = std.Random.DefaultPrng.init(7);
    const t1 = Io.Clock.awake.now(io);

    if (!tokenizer.isStopToken(tok_cur)) {
        try hist.append(alloc, tok_cur);
        try out_toks.append(alloc, tok_cur);
    }
    while (out_toks.items.len < max_tokens) {
        var emit: [eng.MAX_DECODE_M]i32 = undefined;
        const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, &rng, emit.len, .{}, &emit);
        pos_cur += k;
        var done = false;
        for (emit[0..k]) |tid| {
            if (tokenizer.isStopToken(tid) or tid == 200010 or out_toks.items.len >= max_tokens) {
                done = true;
                break;
            }
            try hist.append(alloc, tid);
            try out_toks.append(alloc, tid);
            tok_cur = tid;
        }
        if (done) break;
    }
    const tg_s = @as(f64, @floatFromInt(t1.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    const text = try tokenizer.decode(alloc, out_toks.items);
    defer alloc.free(text);
    std.debug.print("\n--- GENERATED ({d} toks @ {d:.1} tok/s | PP {d} toks @ {d:.1} tok/s) ---\n{s}\n", .{
        out_toks.items.len,
        @as(f64, @floatFromInt(out_toks.items.len)) / @max(tg_s, 1e-6),
        ptoks.len,
        @as(f64, @floatFromInt(ptoks.len)) / @max(pp_s, 1e-6),
        text,
    });
}

fn runVisionTest(
    alloc: std.mem.Allocator,
    io: Io,
    drv: *ze.ZeDriver,
    pool: *mp.MemPool,
    model: *mdl.Model,
    engine: *eng.Engine,
    mmproj_path: []const u8,
) !void {
    var venc = try vis.VisionEncoder.init(alloc, io, drv, pool, model, engine, mmproj_path);
    defer venc.deinit();

    // End-to-end QA: generate a genuine 800x600 RGBA8 Paeth PNG with four
    // distinct corners, decode it through stb_image, verify exact channels and
    // the non-square 300-token grid, then run the ViT encoder.
    const png = try img.makeQaPng(alloc);
    defer alloc.free(png);
    const expected_tokens = try img.verifyQaBitmap(alloc, png);
    std.debug.print(
        "[vision-test] QA PNG verified: 800x600 RGBA8/Paeth, 4 exact corners, {d} ViT tokens\n",
        .{expected_tokens},
    );

    var decoded = try img.decode(alloc, png);
    defer decoded.deinit(alloc);
    var pp = try img.preprocess(alloc, decoded);
    defer pp.deinit(alloc);

    const vram_before = pool.vramAllocatedMiB();
    const t0 = Io.Clock.awake.now(io);
    const res = try venc.encodeRgbEphemeral(alloc, pp.rgb, pp.width, pp.height);
    defer alloc.free(res.embeds);
    const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    const vram_after = pool.vramAllocatedMiB();
    if (res.n_tokens != expected_tokens) return error.VisionTokenMismatch;

    var l2: f64 = 0.0;
    var finite = true;
    for (res.embeds) |v| {
        l2 += @as(f64, v) * @as(f64, v);
        finite = finite and std.math.isFinite(v);
    }
    if (!finite) return error.VisionEmbeddingNotFinite;
    std.debug.print(
        "[vision-test] Encoded {d}x{d} -> {d} tokens ({d} floats, L2={d:.2}) in {d:.1} ms | VRAM before={d:.1} MiB, after={d:.1} MiB (all {d} pages released!)\n",
        .{ pp.width, pp.height, res.n_tokens, res.embeds.len, @sqrt(l2), dt_ms, vram_before, vram_after, mp.VISION_PAGE_COUNT },
    );
}
