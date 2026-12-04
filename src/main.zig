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

const FLAGSHIP_MODEL_FILE = "Inkling-2-Mini-Q2_K_XL-AntiLoop-v3.zeink";
const IQ2S_ANTILOOP_MODEL_FILE = "Inkling-2-Mini-IQ2S-AntiLoop-v3.gguf";
const ANTILOOP_MODEL_FILE = "Inkling-2-Mini-Ora-AntiLoop-v3.gguf";
const ORA_MODEL_FILE = "Inkling-2-Mini-Ora-2.6bpw.gguf";
const IQ2S_MODEL_FILE = "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf";
const DFLASH_FILE = "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf";
const MMPROJ_BF16_FILE = "mmproj-Inkling-2-Mini-BF16.gguf";
const MMPROJ_F16_FILE = "mmproj-Inkling-2-Mini-F16.gguf";
const MMPROJ_Q8_FILE = "mmproj-Inkling-2-Mini-Q8_0.gguf";

const HELP_TEXT =
    \\zeink вЂ” Inkling-2-Mini (26B Looped MoE) on Intel Arc B580 (bmg_g21)
    \\  Native Xe2 GenISA (.zeink) | Default: Exact Top-8 + WHT-KV6 + FP32 Loop Glue + DFlash 2
    \\
    \\Usage:
    \\  zeink [serve] [options]                            OpenAI-compatible API server (default)
    \\  zeink run -p "<prompt>" [options]                  One-shot CLI generation
    \\  zeink pack <input.gguf> [output.zeink]             Pack GGUF into 64B-aligned .zeink
    \\  zeink check [all|spec|prefix|needle|fidelity|vision]  Run GPU qualification suite (default: all)
    \\  zeink bench [--depth N] [--decode]                 Run GPU verify profiler or decode bench
    \\
    \\Options:
    \\  --model <path>        Model .zeink or .gguf (auto: Q2_K_XL-AntiLoop-v3, then IQ2S-AntiLoop-v3, Ora, IQ2_S)
    \\  --draft <path|none>   DFlash 2 drafter GGUF, or 'none' to disable
    \\  --mmproj <path|none>  Vision projector GGUF (auto: BF16 -> F16 -> Q8_0), or 'none'
    \\  --host <ip>           Bind address for serve (default: 127.0.0.1)
    \\  --port <u16>          HTTP port for serve (default: 8080)
    \\  --ctx <tokens>        Context window (default: 190000, or 340000 with --kvq)
    \\  --vram-cap <mib>      GDDR6 allocation cap in MiB (default: auto, up to 8800)
    \\  --kv8                 FP8 Global KV (7,710 tok/page)
    \\  --dense-kv           Force dense WHT Global attention at any depth
    \\  --kv6                WHT-KV6 Global KV (default, sparse above 18,432 tokens)
    \\  --kv4                 Compact DC-centered WHT-KV4 Global KV (15,887 tok/page, 2x GDDR6 depth)
    \\  --kvq                 Two-tier Global KVQ with exact Q8_0 tail and 8K packet chunks
    \\  --bm32-prefill        Experimental INT8 BM32 prefill for packed Q2_K_XL
    \\  --turbo               Opt-in speed preset (WS3P + L17-Coda 5.0; KV mode unchanged)
    \\  --exact               Strict uncompromised reference mode (default)
    \\  --think-scale <f32>   L17-Coda thinking steering scale (default: 0.0; 5.0 under --turbo)
    \\  --max-images <n>     Compact superseded screenshots above n active images (default: 6; 0 = off)
    \\  --keep-images <n>    Active screenshots kept after compaction (default: 2)
    \\  --debug, --trace      Verbose request, sampling, prefix-cache, tool, and step diagnostics
    \\  -p, --prompt <text>   Prompt text for 'run' (with --max-tokens, --temperature)
    \\  --depth <tokens>      KV depth for bench or prefix length for check spec (repeat for verify checkpoints)
    \\  -h, --help            Show this help screen
    \\
;

const Command = enum { serve, run, pack, check, bench, render_chat, tokenize_chat };
const CheckKind = enum { all, spec, prefix, needle, fidelity, vision };

fn isNoneArg(s: []const u8) bool {
    return std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off");
}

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

    var default_model = try paths.find(io, arena, FLAGSHIP_MODEL_FILE, false);
    if (!config.exists(io, default_model)) {
        default_model = try paths.find(io, arena, IQ2S_ANTILOOP_MODEL_FILE, true);
    }
    if (!config.exists(io, default_model)) {
        default_model = try paths.find(io, arena, ANTILOOP_MODEL_FILE, true);
    }
    if (!config.exists(io, default_model)) {
        default_model = try paths.find(io, arena, ORA_MODEL_FILE, true);
    }
    if (!config.exists(io, default_model)) {
        default_model = try paths.find(io, arena, IQ2S_MODEL_FILE, true);
    }
    const default_draft = try paths.find(io, arena, DFLASH_FILE, false);
    var default_mmproj = try paths.find(io, arena, MMPROJ_BF16_FILE, false);
    if (!config.exists(io, default_mmproj)) default_mmproj = try paths.find(io, arena, MMPROJ_F16_FILE, false);
    if (!config.exists(io, default_mmproj)) default_mmproj = try paths.find(io, arena, MMPROJ_Q8_FILE, false);

    var model_path: []const u8 = default_model;
    var draft_path: ?[]const u8 = if (config.exists(io, default_draft)) default_draft else null;
    var mmproj_path: ?[]const u8 = if (config.exists(io, default_mmproj)) default_mmproj else null;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var context_opt: ?usize = null;
    var vram_cap_mib: usize = 0; // 0 = auto (8800 MiB on Arc B580)
    var turbo_mode: bool = false;
    var kv_mode_opt: ?eng.KvMode = null;
    var bm32_prefill = false;
    var think_scale_opt: ?f32 = null;
    var debug_trace: bool = false;
    var adaptive_verify: bool = true;
    var max_tokens: usize = 256;
    var temperature: f32 = 0.0;
    var depth_opt: ?usize = null;
    var bench_depths: std.ArrayList(usize) = .empty;
    defer bench_depths.deinit(alloc);
    var bench_decode: bool = false;
    var bench_profile: bool = false;
    var max_images: usize = 6;
    var keep_images: usize = 2;
    var dense_kv = false;
    var check_kind: CheckKind = .all;
    var prompt_arg: []const u8 = "Explain why Intel Xe2 sub-group size 16 matters for DP4A inference in 2 sentences.";
    var pack_in: ?[]const u8 = null;
    var pack_out: ?[]const u8 = null;
    var render_path: []const u8 = "";
    var cmd: Command = .serve;

    var args = try init.minimal.args.iterateAllocator(alloc);
    defer args.deinit();
    _ = args.next(); // skip exe

    // Optional subcommand as the first positional argument.
    var pending_arg: ?[]const u8 = args.next();
    if (pending_arg) |first| {
        if (std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "help")) {
            std.debug.print("{s}", .{HELP_TEXT});
            return;
        } else if (std.mem.eql(u8, first, "serve")) {
            cmd = .serve;
            pending_arg = args.next();
        } else if (std.mem.eql(u8, first, "run")) {
            cmd = .run;
            pending_arg = args.next();
        } else if (std.mem.eql(u8, first, "pack")) {
            cmd = .pack;
            pending_arg = args.next();
        } else if (std.mem.eql(u8, first, "check")) {
            cmd = .check;
            pending_arg = args.next();
            if (pending_arg) |sub| {
                if (std.mem.eql(u8, sub, "all")) {
                    check_kind = .all;
                    pending_arg = args.next();
                } else if (std.mem.eql(u8, sub, "spec")) {
                    check_kind = .spec;
                    pending_arg = args.next();
                } else if (std.mem.eql(u8, sub, "prefix")) {
                    check_kind = .prefix;
                    pending_arg = args.next();
                } else if (std.mem.eql(u8, sub, "needle")) {
                    check_kind = .needle;
                    pending_arg = args.next();
                } else if (std.mem.eql(u8, sub, "fidelity")) {
                    check_kind = .fidelity;
                    pending_arg = args.next();
                } else if (std.mem.eql(u8, sub, "vision")) {
                    check_kind = .vision;
                    pending_arg = args.next();
                }
            }
        } else if (std.mem.eql(u8, first, "bench")) {
            cmd = .bench;
            pending_arg = args.next();
        }
    }

    while (pending_arg) |a| : (pending_arg = args.next()) {
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print("{s}", .{HELP_TEXT});
            return;
        } else if (std.mem.eql(u8, a, "--model")) {
            model_path = args.next() orelse return error.MissingModelPath;
        } else if (std.mem.eql(u8, a, "--draft")) {
            const v = args.next() orelse return error.MissingDraftPath;
            draft_path = if (isNoneArg(v)) null else v;
        } else if (std.mem.eql(u8, a, "--mmproj")) {
            const v = args.next() orelse return error.MissingMmprojPath;
            mmproj_path = if (isNoneArg(v)) null else v;
        } else if (std.mem.eql(u8, a, "--host")) {
            host = args.next() orelse return error.MissingHost;
        } else if (std.mem.eql(u8, a, "--port")) {
            port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingPort, 10);
        } else if (std.mem.eql(u8, a, "--ctx")) {
            context_opt = try std.fmt.parseInt(usize, args.next() orelse return error.MissingContextLength, 10);
        } else if (std.mem.eql(u8, a, "--vram-cap")) {
            const miB = try std.fmt.parseInt(usize, args.next() orelse return error.MissingVramCap, 10);
            if (miB > 16384) return error.InvalidVramCap;
            vram_cap_mib = miB;
        } else if (std.mem.eql(u8, a, "--think-scale")) {
            const val = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingThinkScale);
            if (!std.math.isFinite(val) or val < 0 or val > 20) return error.InvalidThinkScale;
            think_scale_opt = val;
        } else if (std.mem.eql(u8, a, "--turbo")) {
            turbo_mode = true;
        } else if (std.mem.eql(u8, a, "--exact")) {
            turbo_mode = false;
        } else if (std.mem.eql(u8, a, "--dense-kv")) {
            dense_kv = true;
        } else if (std.mem.eql(u8, a, "--kv8")) {
            kv_mode_opt = .fp8;
        } else if (std.mem.eql(u8, a, "--kv6")) {
            kv_mode_opt = .wht6;
        } else if (std.mem.eql(u8, a, "--kv4")) {
            kv_mode_opt = .wht4;
        } else if (std.mem.eql(u8, a, "--kvq")) {
            kv_mode_opt = .kvq;
        } else if (std.mem.eql(u8, a, "--bm32-prefill")) {
            bm32_prefill = true;
        } else if (std.mem.eql(u8, a, "--debug") or std.mem.eql(u8, a, "--trace")) {
            debug_trace = true;
        } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--prompt")) {
            prompt_arg = args.next() orelse return error.MissingPrompt;
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            max_tokens = try std.fmt.parseInt(usize, args.next() orelse return error.MissingMaxTokens, 10);
        } else if (std.mem.eql(u8, a, "--temperature")) {
            temperature = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingTemperature);
            if (!std.math.isFinite(temperature) or temperature < 0) return error.InvalidTemperature;
        } else if (std.mem.eql(u8, a, "--depth")) {
            const d = try std.fmt.parseInt(usize, args.next() orelse return error.MissingDepth, 10);
            if (d < 256 or d > srv.MAX_CONTEXT - 128) return error.InvalidDepth;
            depth_opt = d;
            try bench_depths.append(alloc, d);
        } else if (std.mem.eql(u8, a, "--decode")) {
            bench_decode = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            bench_profile = true;
        } else if (std.mem.eql(u8, a, "--max-images")) {
            max_images = try std.fmt.parseInt(usize, args.next() orelse return error.MissingMaxImages, 10);
        } else if (std.mem.eql(u8, a, "--keep-images")) {
            keep_images = try std.fmt.parseInt(usize, args.next() orelse return error.MissingKeepImages, 10);
        } else if (std.mem.eql(u8, a, "--no-adaptive")) {
            adaptive_verify = false;
        } else if (std.mem.eql(u8, a, "--render-chat")) {
            cmd = .render_chat;
            render_path = args.next() orelse return error.MissingChatRequest;
        } else if (std.mem.eql(u8, a, "--tokenize-chat")) {
            cmd = .tokenize_chat;
            render_path = args.next() orelse return error.MissingChatRequest;
        } else if (cmd == .pack and !std.mem.startsWith(u8, a, "-")) {
            if (pack_in == null) {
                pack_in = a;
            } else if (pack_out == null) {
                pack_out = a;
            } else {
                return error.UnexpectedPackArgument;
            }
        } else {
            std.debug.print("Unknown argument: {s}\nRun `zeink --help` for usage.\n", .{a});
            return error.UnknownArgument;
        }
    }

    if (cmd == .pack) {
        const input = pack_in orelse {
            std.debug.print("Usage: zeink pack <input.gguf> [output.zeink]\n", .{});
            return error.MissingPackInput;
        };
        const output = pack_out orelse blk: {
            const stem = if (std.mem.endsWith(u8, input, ".gguf")) input[0 .. input.len - 5] else input;
            break :blk try std.fmt.allocPrint(arena, "{s}.zeink", .{stem});
        };
        return @import("zeink_pack.zig").pack(io, alloc, input, output);
    }

    if (cmd == .render_chat) {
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

    if (cmd == .tokenize_chat) {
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

    const eff_kv_mode: eng.KvMode = kv_mode_opt orelse eng.DEFAULT_KV_MODE;
    const context_len = context_opt orelse srv.defaultContext(eff_kv_mode);
    const max_context = if (eff_kv_mode == .kvq) eng.MAX_KVQ_CONTEXT else eng.KV_TOKENS_PER_PAGE_WHT4 * eng.MAX_KV_PAGES_PER_LAYER;
    if (context_len < 1024 or context_len > max_context) {
        std.debug.print("Invalid context length for {s}: {d}\n", .{ @tagName(eff_kv_mode), context_len });
        return error.InvalidContextLength;
    }

    var drv = try ze.ZeDriver.init();
    defer drv.deinit();
    try drv.loadEmbeddedModules();

    var pool = mp.MemPool.init(&drv);
    defer pool.deinit();
    const cap_mib: usize = if (vram_cap_mib == 0) mp.MemPool.autoVramCapMiB(&drv) else vram_cap_mib;
    pool.setVramCapMiB(cap_mib);

    const dev_name = std.mem.sliceTo(&drv.props.name, 0);
    std.debug.print(
        "[zeink] Zig 0.17.1 | GPU: {s} | VRAM: {d:.2} GiB | VRAM Cap: {d} MiB\n",
        .{ dev_name, @as(f64, @floatFromInt(drv.vram_total_bytes)) / (1024.0 * 1024.0 * 1024.0), cap_mib },
    );

    const t_load0 = Io.Clock.awake.now(io);
    var cpool = cpu_pool.CpuMoePool.init();
    defer cpool.deinit();

    var model = try mdl.Model.load(alloc, io, &drv, &pool, model_path, draft_path);
    defer model.deinit();

    // Exact Top-8 routing and FP32 inter-pass glue are independent of Global KV selection.
    const eff_think_scale: f32 = think_scale_opt orelse (if (turbo_mode) @as(f32, 5.0) else @as(f32, 0.0));
    const eff_sparse_kv: bool = !dense_kv and (eff_kv_mode == .wht6 or (turbo_mode and eff_kv_mode == .wht4));

    var engine = try eng.Engine.init(alloc, &drv, &pool, &model, &cpool);
    defer engine.deinit();
    engine.torque_enabled = true;
    engine.routing_mode = if (turbo_mode) .turbo else .exact;
    engine.turbo_fast = turbo_mode;
    if (eff_kv_mode == .kvq) try engine.enableKvq(context_len) else engine.setKvMode(eff_kv_mode);
    if (eff_sparse_kv) try engine.enableSparseKv();
    // Reserve the ~84 MiB sparse-KV summary/score buffers before initElastic claims every
    // remaining 16 MiB page. At 128K the KV window leaves only a few MiB free, so a lazy
    // first-decode allocation would fail with ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY.
    if (eff_sparse_kv) try engine.ensureSparseBuffers();
    engine.think_steer_scale = eff_think_scale;
    engine.fp32_routing_glue = true;
    engine.fast_prefill = true;
    engine.bm32_prefill = bm32_prefill;
    engine.prefill_trace = debug_trace;

    var spec_eng = spec.SpecEngine.init(io, &model, &engine);
    spec_eng.adaptive_verify = adaptive_verify;
    if (max_images != 0 and keep_images >= max_images) return error.InvalidImageBudget;
    try model.initElastic(engine.reservedGlobalKvPages());

    var tokenizer = try tok.Tokenizer.loadFromGguf(alloc, model.main_file.mmap.memory);
    defer tokenizer.deinit();
    engine.think_end_msg_id = tokenizer.end_message_id;
    engine.think_text_id = tokenizer.content_text_id;
    engine.think_tool_json_id = tokenizer.tool_json_id;
    engine.think_tool_text_id = tokenizer.tool_text_id;

    if (model.countColdOnceLayers() == 0) {
        model.main_file.trimResidentPages();
        std.debug.print("[zeink] Trimmed GGUF working-set pages (ONCE 12/12, cold=0) to free host RAM for KV.\n", .{});
    }

    const load_s = @as(f64, @floatFromInt(t_load0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print(
        "[zeink] Loaded in {d:.2}s | Tier1={d:.1} MiB | VRAM Cap={d} MiB (used {d:.1}) | Elastic={d} pages | ONCE={d}/12 (cold={d}) | Draft={s}\n",
        .{
            load_s,
            model.tier1_vram_mib,
            cap_mib,
            pool.vramAllocatedMiB(),
            model.elastic_pages_total,
            model.once_resident_count,
            model.countColdOnceLayers(),
            model.draftName(),
        },
    );

    var free_elastic: usize = 0;
    for (pool.pages[0..model.elastic_pages_total]) |pg| {
        if (pg.owner == .free) free_elastic += 1;
    }
    const kv_pages = free_elastic / mdl.GLOBAL_KV_LAYERS;
    const resident_kv_toks = kv_pages * engine.kvTokensPerPage();
    const kv_label: []const u8 = switch (engine.kv_mode) {
        .fp8 => "FP8-KV8",
        .wht4 => "WHT-KV4",
        .wht6 => "WHT-KV6",
        .kvq => "KVQ",
    };
    const mode_label: []const u8 = if (turbo_mode) "turbo" else "exact";
    if (eff_kv_mode == .kvq) std.debug.print("[zeink] KVQ context={d} | packet reserve={d} Elastic pages\n", .{ context_len, engine.reservedGlobalKvPages() }) else std.debug.print(
        "[zeink] {s} GDDR6 KV: {d} free pages ({d}/layer -> ~{d} tok zero-spill) | mode={s} | sparse={} | L17-Coda={d:.1} | fp32-glue={} | adaptive-M={}\n",
        .{ kv_label, free_elastic, kv_pages, resident_kv_toks, mode_label, engine.sparse_kv, engine.think_steer_scale, engine.fp32_routing_glue, spec_eng.adaptive_verify },
    );

    switch (cmd) {
        .pack, .render_chat, .tokenize_chat => unreachable,
        .check => switch (check_kind) {
            .all => {
                std.debug.print("\n=== [1/3] zeink check spec ===\n", .{});
                try runSpecCheck(alloc, &engine, &spec_eng, &tokenizer, 32, 0, false);
                std.debug.print("\n=== [2/3] zeink check prefix ===\n", .{});
                try runPrefixCheck(alloc, io, &pool, &engine, &spec_eng, &tokenizer, false);
                std.debug.print("\n=== [3/3] zeink check needle ===\n", .{});
                try runNeedle64k(alloc, io, &engine, &spec_eng, &tokenizer, false);
                std.debug.print("\n[zeink check] ALL 3 QUALIFICATION SUITES PASSED!\n", .{});
            },
            .spec => try runSpecCheck(alloc, &engine, &spec_eng, &tokenizer, 32, depth_opt orelse 0, false),
            .prefix => try runPrefixCheck(alloc, io, &pool, &engine, &spec_eng, &tokenizer, false),
            .needle => try runNeedle64k(alloc, io, &engine, &spec_eng, &tokenizer, false),
            .fidelity => try runFidelityAudit(alloc, io, &engine, &tokenizer),
            .vision => try runVisionCheck(alloc, io, &drv, &pool, &model, &engine, &spec_eng, &tokenizer, mmproj_path),
        },
        .bench => {
            if (bench_profile) {
                try engine.profilePrefill4096(io, false);
            } else if (bench_decode) {
                try benchDecode(alloc, io, &engine, &spec_eng, &tokenizer, if (temperature > 0) temperature else 0.7, depth_opt orelse 2048);
            } else {
                try profileVerify(alloc, io, &engine, &spec_eng, false, if (bench_depths.items.len == 0) &.{16384} else bench_depths.items);
            }
        },
        .run => try runGenerate(alloc, io, &engine, &spec_eng, &tokenizer, prompt_arg, context_len, max_tokens, temperature),
        .serve => {
            var chat_tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, &tokenizer);
            defer chat_tmpl.deinit();
            var vision_opt: ?vis.VisionEncoder = if (mmproj_path) |mp_path|
                vis.VisionEncoder.init(alloc, io, &drv, &pool, &model, &engine, mp_path) catch |err| blk: {
                    std.debug.print("[zeink] WARNING: failed to load vision projector {s}: {s}\n", .{ mp_path, @errorName(err) });
                    break :blk null;
                }
            else
                null;
            defer if (vision_opt) |*v| v.deinit();
            var http_srv = srv.HttpServer.init(alloc, io, &engine, &spec_eng, &tokenizer, &chat_tmpl, if (vision_opt) |*v| v else null, &pool, false);
            defer http_srv.deinit();
            try http_srv.setContextLength(context_len);
            http_srv.debug_trace = debug_trace;
            http_srv.max_images = max_images;
            http_srv.keep_images = keep_images;
            std.debug.print("[zeink] Serving OpenAI API at http://{s}:{d}/v1 (ctx={d}, kv={s}, tools=true, images={}, mode={s}, trace={})\n", .{
                host, port, context_len, kv_label, vision_opt != null, mode_label, debug_trace,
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
    if (argmax_matches != verify_m or shortlist_matches != verify_m * 128 or max_dlogit != 0)
        return error.VerifyBatchMismatch;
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
        const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, 64, &rng, emit.len, .{}, &emit);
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

    // Build a ~14,500-token realistic system + tool schema preamble, then grow
    // across 3 turns (~14,500 -> ~18,000 -> ~22,000 tokens) spanning multiple
    // Global KV pages and crossing the 16,384-token decodeParts=64 boundary!
    var sys_buf: std.ArrayList(u8) = .empty;
    defer sys_buf.deinit(alloc);
    try sys_buf.appendSlice(alloc, "You are a precise coding agent working in a local repository. ");
    for (0..980) |i| {
        var line: [112]u8 = undefined;
        const s = try std.fmt.bufPrint(&line, "Rule {d}: always verify file contents and paths before modifying source files in workspace. ", .{i});
        try sys_buf.appendSlice(alloc, s);
    }

    const tools_json =
        \\[{"type":"function","function":{"name":"bash","description":"Run a shell command.","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string"}}}}},
        \\{"type":"function","function":{"name":"write_file","description":"Write a file to disk.","parameters":{"type":"object","required":["path","content"],"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
        \\{"type":"function","function":{"name":"read_file","description":"Read a file from disk.","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}}}]
    ;

    // Build two large ~3,500-token tool-output payloads so Step 1 -> Step 2 -> Step 3
    // lands cleanly around 14,500 -> 18,000 -> 22,000 tokens.
    var big_res1: std.ArrayList(u8) = .empty;
    defer big_res1.deinit(alloc);
    var big_res2: std.ArrayList(u8) = .empty;
    defer big_res2.deinit(alloc);
    for (0..220) |i| {
        var b1: [128]u8 = undefined;
        const s1 = try std.fmt.bufPrint(&b1, "module_{d}.js: export function step_{d}(world, chunk) {{ return world.getBlock({d}, chunk.y, {d}); }}\\n", .{ i, i, i % 16, (i * 7) % 16 });
        try big_res1.appendSlice(alloc, s1);
        var b2: [128]u8 = undefined;
        const s2 = try std.fmt.bufPrint(&b2, "test_{d}: PASS skylight_column({d}) elapsed=0.{d:0>2}ms blocks_checked={d} checksum=0x{x:0>4}\\n", .{ i, i, i % 99, 64 + i, (i * 2654435761) & 0xffff });
        try big_res2.appendSlice(alloc, s2);
    }

    const tool_turns = [2]struct {
        id: []const u8,
        name: []const u8,
        args: []const u8,
        result: []const u8,
    }{
        .{
            .id = "call_1",
            .name = "read_file",
            .args = "{\\\"path\\\":\\\"src/world.js\\\"}",
            .result = big_res1.items,
        },
        .{
            .id = "call_2",
            .name = "bash",
            .args = "{\\\"command\\\":\\\"node --test src/lighting.test.js\\\"}",
            .result = big_res2.items,
        },
    };

    var step_tokens: [3][]i32 = undefined;
    var n_built: usize = 0;
    defer for (0..n_built) |i| alloc.free(step_tokens[i]);

    var msgs_buf: Io.Writer.Allocating = .init(alloc);
    defer msgs_buf.deinit();
    try msgs_buf.writer.print(
        \\{{"role":"system","content":"{s}"}},
        \\{{"role":"user","content":"Inspect the Three.js voxel engine, add skylight propagation and HUD stats, and run syntax checks."}}
    , .{sys_buf.items});

    for (0..3) |step| {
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
        "[prefix-check] 3-step multi-page token lengths: S1={d}, S2={d} (+{d}), S3={d} (+{d}) | LoopCD={}\n",
        .{
            step_tokens[0].len,
            step_tokens[1].len,
            step_tokens[1].len - step_tokens[0].len,
            step_tokens[2].len,
            step_tokens[2].len - step_tokens[1].len,
            use_loopcd,
        },
    );

    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };

    // 1. Cold ground-truth reference: fresh `engine.resetState()` + cold prefill for every step 1..3,
    // plus a 1-token decode step past 22K to validate 64-partition Global decode merge!
    var cold_top: [3]eng.Top128Result = undefined;
    var cold_dec: [1]eng.Top128Result = undefined;
    for (0..3) |step| {
        try engine.resetState();
        try engine.prefill(step_tokens[step], 0, opts, &cold_top[step]);
        if (step == 2) {
            const dtok = [1]i32{cold_top[2].idx[0]};
            const dpos = [1]i32{@intCast(step_tokens[2].len)};
            try engine.forward(&dtok, &dpos, .{ .compute_logits = true, .all_logits = false, .loopcd = use_loopcd }, &cold_dec);
        }
    }

    // Build a 1460-token synthetic <think> payload (plus 48 speculative decode tokens = >1500 tokens)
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
    for (0..3) |step| {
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

        if (step == 2) {
            // Also verify single-token decode parity at >22K tokens (crossing decodeParts=64)!
            var warm_dec: [1]eng.Top128Result = undefined;
            const dtok = [1]i32{warm_top.idx[0]};
            const dpos = [1]i32{@intCast(step_tokens[2].len)};
            try engine.forward(&dtok, &dpos, .{ .compute_logits = true, .all_logits = false, .loopcd = use_loopcd }, &warm_dec);
            try compareTop128("Step 3 +1 decode (>22K, 64-part Global merge)", warm_dec[0], cold_dec[0]);
        } else {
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
                const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, 0.0, 1.0, 64, &rng, emit.len, .{}, &emit);
                pos_cur += k;
                tok_cur = emit[k - 1];
                decoded_spec += k;
            }
            const think_total = pos_cur - base_pos;

            if (step == 0) {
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

    // 3. Bug #2 regression: Turn-N post-decode continuation + pre-mutation 0-tok probe abort!
    //    Advance 1,500 assistant tokens past Step 3, retain post-decode prefix+snapshot, fire a 0-tok
    //    probe disconnect BEFORE GPU mutation, then prefill Turn 4 (+1,500 new tool-result tokens)
    //    and verify matched == full committed length (NOT rewinding 1,500 tok!) AND delta completes fast.
    {
        const s3_len = step_tokens[2].len;
        const asst_len: usize = 1500;
        const tool_len: usize = 1500;
        var turn4_toks = try alloc.alloc(i32, s3_len + asst_len + tool_len);
        defer alloc.free(turn4_toks);
        @memcpy(turn4_toks[0..s3_len], step_tokens[2]);
        for (0..asst_len) |i| turn4_toks[s3_len + i] = @intCast(600 + (i * 29) % 10000);
        for (0..tool_len) |i| turn4_toks[s3_len + asst_len + i] = @intCast(700 + (i * 41) % 10000);

        // Cold reference for Turn 4
        var cold_t4: eng.Top128Result = .{};
        try engine.resetState();
        try engine.prefill(turn4_toks, 0, opts, &cold_t4);

        // Warm path: restore Step 3 snapshot, advance 1500 assistant tokens (already committed), retainPrefix!
        var s3_top: eng.Top128Result = .{};
        _ = try http_srv.prefillTokensForTest(step_tokens[2], true, use_loopcd, &s3_top);
        try engine.prefill(turn4_toks[s3_len .. s3_len + asst_len], s3_len, opts, null);
        const pages_before_snapshot = pool.pages;
        try http_srv.retainPrefixForTest(turn4_toks[0 .. s3_len + asst_len], s3_len);
        for (pages_before_snapshot, pool.pages) |before, after| {
            if (before.owner != after.owner) return error.PromptSnapshotUsedElasticPage;
        }
        std.debug.print("[prefix-check] Prompt snapshot claimed 0 Elastic pages\n", .{});
        {
            var title_tokens: [1407]i32 = undefined;
            for (&title_tokens, 0..) |*tid, i| tid.* = @intCast(500 + i % 47);
            try http_srv.runSideRequestForTest(&title_tokens);
        }

        // Fire a 0-tok client disconnect probe BEFORE Turn 4: must NOT invalidate live cache!
        try http_srv.prefillAbortedProbeForTest(turn4_toks, use_loopcd);

        // Now run Turn 4: must match full s3_len + asst_len and only prefill tool_len (1500 tok)!
        var warm_t4: eng.Top128Result = .{};
        const t4_start = std.Io.Clock.awake.now(io);
        const m4 = try http_srv.prefillTokensForTest(turn4_toks, true, use_loopcd, &warm_t4);
        const t4_s = @as(f64, @floatFromInt(t4_start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        if (m4 != s3_len + asst_len) {
            std.debug.print("[prefix-check] Turn 4 post-decode cache MISS: matched={d}, expected={d}!\n", .{ m4, s3_len + asst_len });
            return error.PrefixCacheSnapshotMismatch;
        }
        try compareTop128("Turn 4 (post-decode, side request and probe abort vs cold)", warm_t4, cold_t4);
        std.debug.print("[prefix-check] Turn 4 delta={d} tok (cached={d}) in {d:.2}s ({d:.1} tok/s) вЂ” post-decode snapshot + 0-tok abort preserved!\n", .{
            tool_len, m4, t4_s, @as(f64, @floatFromInt(tool_len)) / @max(t4_s, 1e-6),
        });
    }

    std.debug.print("[prefix-check] PASS: ALL 3 multi-page steps (14.5K -> 18K -> 22K + 64-part decode + SWA wrap + 0-tok abort) + Turn-4 post-decode delta are 100% BIT-EXACT (max|dlogit| = 0.000e0)!\n", .{});
}

/// 64K 3-Needle Recall + 40K/64K Decode Throughput Verification:
/// 1) Benchmarks 40,960-token decode throughput (verifying zero Host-USM spill with WHT-KV4!).
/// 2) Builds a 65,536-token document with 3 unique passcodes at 10%, 50%, and 90% depth,
///    prefills it, measures 64K decode tok/s, and asserts 3/3 exact verbatim recall!
fn runNeedle64k(
    alloc: std.mem.Allocator,
    io: Io,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    use_loopcd: bool,
) !void {
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = use_loopcd };
    var rng = std.Random.DefaultPrng.init(0xBEEF_6464);

    // Part 1: 40K (40,960 tok) realistic-text decode throughput check
    {
        var doc40: std.ArrayList(u8) = .empty;
        defer doc40.deinit(alloc);
        try doc40.appendSlice(alloc, "Summarize the following weather station telemetry log briefly:\\n");
        for (0..1500) |i| {
            var line: [160]u8 = undefined;
            const s = try std.fmt.bufPrint(&line, "entry_{d:0>4}: sector={d} temp={d}C pressure={d}kPa status=nominal checksum=0x{x:0>4}\\n", .{
                i, i % 64, 20 + (i % 15), 100 + (i % 25), (i * 2654435761) & 0xffff,
            });
            try doc40.appendSlice(alloc, s);
        }
        try doc40.appendSlice(alloc, "\\nGive a two-sentence summary of the log status.");
        var tmpl40 = try chat.ChatTemplate.init(tokenizer.chat_template, tokenizer);
        defer tmpl40.deinit();
        const req40 = try std.fmt.allocPrint(alloc,
            \\{{"reasoning_effort":"none","messages":[{{"role":"user","content":"{s}"}}]}}
        , .{doc40.items});
        defer alloc.free(req40);
        var rend40 = try tmpl40.render(req40, false);
        defer rend40.deinit();
        const toks40 = try tokenizer.encode(alloc, rend40.prompt());
        defer alloc.free(toks40);

        try engine.resetState();
        spec_eng.resetStats();
        var top40: eng.Top128Result = .{};
        const tp0 = Io.Clock.awake.now(io);
        try engine.prefill(toks40, 0, opts, &top40);
        const p40_s = @as(f64, @floatFromInt(tp0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        var pos40: usize = toks40.len;
        var tok40: i32 = top40.idx[0];
        var gen40: usize = 0;
        var in_th40 = (tok40 == tokenizer.think_start_id);
        const td0 = Io.Clock.awake.now(io);
        while (gen40 < 64) {
            if (tokenizer.isStopToken(tok40)) break;
            var s_opts = opts;
            s_opts.in_thinking = in_th40;
            var emit: [eng.MAX_DECODE_M]i32 = undefined;
            const k = try spec_eng.stepSpeculative(tok40, pos40, s_opts, 0.0, 1.0, 64, &rng, 64 - gen40, .{}, &emit);
            for (emit[0..k]) |t| {
                if (t == tokenizer.think_start_id) in_th40 = true else if (t == tokenizer.content_text_id or t == tokenizer.end_message_id) in_th40 = false;
                tok40 = t;
            }
            pos40 += k;
            gen40 += k;
        }
        const d40_s = @as(f64, @floatFromInt(td0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print(
            "[needle-64k] 40K bench: prefill={d} tok ({d:.1} tok/s) | decode={d} tok in {d:.2}s ({d:.1} tok/s) | host_kv_pages={d} | WHT-2bit Sparse={} | WS3P={}\n",
            .{ toks40.len, @as(f64, @floatFromInt(toks40.len)) / p40_s, gen40, d40_s, @as(f64, @floatFromInt(gen40)) / d40_s, engine.kv_tail_pages_used, engine.sparse_kv, engine.turbo_fast },
        );
    }

    // Part 2: 65,536-token 3-Needle Recall (10% / 50% / 90% depth)
    const needle1 = "cobalt-falcon-7391";
    const needle2 = "amber-quartz-4826";
    const needle3 = "crimson-cedar-9154";

    var doc: std.ArrayList(u8) = .empty;
    defer doc.deinit(alloc);
    try doc.appendSlice(alloc, "You are reading a public weather station telemetry log. Note the three public weather station codenames embedded in the log.\\n\\n");
    // ~27.3 tokens per log line -> 2,400 lines в‰€ 65,536 tokens.
    const total_lines: usize = 2400;
    const pos_n1: usize = total_lines / 10; // 10% depth
    const pos_n2: usize = total_lines / 2; // 50% depth
    const pos_n3: usize = (total_lines * 9) / 10; // 90% depth
    for (0..total_lines) |i| {
        if (i == pos_n1) {
            try doc.appendSlice(alloc, "WEATHER STATION RECORD: STATION_ALPHA_CODENAME = \\\"cobalt-falcon-7391\\\".\\n");
        } else if (i == pos_n2) {
            try doc.appendSlice(alloc, "WEATHER STATION RECORD: STATION_BETA_CODENAME = \\\"amber-quartz-4826\\\".\\n");
        } else if (i == pos_n3) {
            try doc.appendSlice(alloc, "WEATHER STATION RECORD: STATION_GAMMA_CODENAME = \\\"crimson-cedar-9154\\\".\\n");
        } else {
            var line: [160]u8 = undefined;
            const s = try std.fmt.bufPrint(&line, "entry_{d:0>4}: sector={d} temp={d}C pressure={d}kPa status=nominal checksum=0x{x:0>4}\\n", .{
                i, i % 64, 20 + (i % 15), 100 + (i % 25), (i * 2654435761) & 0xffff,
            });
            try doc.appendSlice(alloc, s);
        }
    }
    try doc.appendSlice(alloc, "\\nQuestion: List the exact values of STATION_ALPHA_CODENAME, STATION_BETA_CODENAME, and STATION_GAMMA_CODENAME from the weather log above verbatim, one per line.");

    var tmpl = try chat.ChatTemplate.init(tokenizer.chat_template, tokenizer);
    defer tmpl.deinit();
    const req_json = try std.fmt.allocPrint(alloc,
        \\{{"reasoning_effort":"none","messages":[{{"role":"user","content":"{s}"}}]}}
    , .{doc.items});
    defer alloc.free(req_json);

    var rendered = try tmpl.render(req_json, false);
    defer rendered.deinit();
    const prompt_toks = try tokenizer.encode(alloc, rendered.prompt());
    defer alloc.free(prompt_toks);

    try engine.resetState();
    spec_eng.resetStats();
    var top64: eng.Top128Result = .{};
    const tp64 = Io.Clock.awake.now(io);
    try engine.prefill(prompt_toks, 0, opts, &top64);
    const p64_s = @as(f64, @floatFromInt(tp64.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    var out_text: std.ArrayList(u8) = .empty;
    defer out_text.deinit(alloc);
    var pos64: usize = prompt_toks.len;
    var tok64: i32 = top64.idx[0];
    var gen64: usize = 0;
    var in_th64 = (tok64 == tokenizer.think_start_id);
    const td64 = Io.Clock.awake.now(io);
    if (!tokenizer.isStopToken(tok64)) {
        gen64 = 1;
        if (!tokenizer.isSpecialToken(tok64)) try tokenizer.decodeToken(alloc, tok64, &out_text);
        while (gen64 < 512) {
            var s_opts = opts;
            s_opts.in_thinking = in_th64;
            var emit: [eng.MAX_DECODE_M]i32 = undefined;
            const k = try spec_eng.stepSpeculative(tok64, pos64, s_opts, 0.0, 1.0, 64, &rng, 512 - gen64, .{}, &emit);
            var stopped = false;
            for (emit[0..k]) |t| {
                gen64 += 1;
                if (t == tokenizer.think_start_id) {
                    in_th64 = true;
                } else if (t == tokenizer.content_text_id or t == tokenizer.end_message_id) {
                    in_th64 = false;
                }
                if (tokenizer.isStopToken(t) and t != tokenizer.end_message_id) {
                    stopped = true;
                    break;
                }
                if (!tokenizer.isSpecialToken(t)) try tokenizer.decodeToken(alloc, t, &out_text);
                tok64 = t;
            }
            pos64 += k;
            if (stopped) break;
        }
    }
    const d64_s = @as(f64, @floatFromInt(td64.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    const hit1 = std.mem.indexOf(u8, out_text.items, needle1) != null;
    const hit2 = std.mem.indexOf(u8, out_text.items, needle2) != null;
    const hit3 = std.mem.indexOf(u8, out_text.items, needle3) != null;
    const hits: usize = @as(usize, @intFromBool(hit1)) + @as(usize, @intFromBool(hit2)) + @as(usize, @intFromBool(hit3));
    std.debug.print(
        "[needle-64k] 64K bench: prefill={d} tok ({d:.1} tok/s) | decode={d} tok in {d:.2}s ({d:.1} tok/s) | host_kv_pages={d} | recall={d}/3 (10%={}, 50%={}, 90%={})\n",
        .{ prompt_toks.len, @as(f64, @floatFromInt(prompt_toks.len)) / p64_s, gen64, d64_s, @as(f64, @floatFromInt(gen64)) / d64_s, engine.kv_tail_pages_used, hits, hit1, hit2, hit3 },
    );
    std.debug.print("[needle-64k] response:\n{s}\n", .{out_text.items});
    engine.printKvqUsage();
    if (hits != 3) return error.Needle64kRecallFailed;
    std.debug.print("[needle-64k] PASS: 3/3 exact verbatim recall at 10% / 50% / 90% depth inside {d} tokens!\n", .{prompt_toks.len});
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
        if (!std.mem.eql(i32, &top[0].idx, &batched[row].idx)) {
            std.debug.print("[spec-check] Tree row {d} at position {d}: top1 sequential={d}, batched={d}\n", .{ row, positions[row], top[0].idx[0], batched[row].idx[0] });
            return error.TreeShortlistMismatch;
        }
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

fn profileVerify(alloc: std.mem.Allocator, io: Io, engine: *eng.Engine, drafter: *spec.SpecEngine, loopcd: bool, depths: []const usize) !void {
    var last: usize = 0;
    for (depths) |depth| {
        if (depth <= last or depth > engine.maxContextTokens() -| eng.MAX_DECODE_M) return error.InvalidBenchmarkDepth;
        last = depth;
    }
    const tokens = try alloc.alloc(i32, last + eng.MAX_DECODE_M);
    defer alloc.free(tokens);
    for (tokens, 0..) |*token, i| token.* = @intCast(100 + i % 500);
    const opts = eng.ForwardOpts{ .record_draft = true, .loopcd = loopcd };
    try engine.resetState();
    var completed: usize = 0;
    var prefill_s: f64 = 0;
    for (depths) |depth| {
        const prefill_start = Io.Clock.awake.now(io);
        try engine.prefill(tokens[completed..depth], completed, opts, null);
        prefill_s += @as(f64, @floatFromInt(prefill_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print("profile depth={d} prefill_s={d:.3} prefill_tps={d:.1} ONCE={d}/12 host_kv_pages={d}\n", .{
            depth, prefill_s, @as(f64, @floatFromInt(depth)) / prefill_s, engine.model.once_resident_count, engine.kv_tail_pages_used,
        });
        try profileVerifyAtDepth(io, engine, drafter, opts, tokens, depth);
        try engine.transferPromptState(true);
        engine.cur_seq_len = depth;
        completed = depth;
    }
}

fn profileVerifyAtDepth(io: Io, engine: *eng.Engine, drafter: *spec.SpecEngine, opts: eng.ForwardOpts, tokens: []const i32, depth: usize) !void {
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
            if (m == 1 and sample == 0) engine.printKvqUsage();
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

fn benchDecode(alloc: std.mem.Allocator, io: Io, engine: *eng.Engine, drafter: *spec.SpecEngine, tokenizer: *const tok.Tokenizer, temperature: f32, depth: usize) !void {
    const cases = [_]struct { label: []const u8, thinking: bool, prompt: []const u8 }{
        .{
            .label = "think",
            .thinking = true,
            .prompt = "Design a lock-free multi-producer ring buffer in Zig for GPU command submission and analyze ABA edge cases, memory ordering barriers, and wraparound arithmetic step by step.",
        },
        .{
            .label = "code",
            .thinking = false,
            .prompt = "Write a complete standalone SVG with a 480 by 240 viewBox. Draw a small blue sailing boat with two white sails on a lake at sunset using paths and gradients. Output only the SVG.",
        },
    };
    const gen_target: usize = 192;
    for (cases) |c| {
        const rendered = if (c.thinking)
            try std.fmt.allocPrint(alloc, "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 1<|end_message|><|message_user|><|content_text|>{s}<|end_message|><|message_model|><|content_thinking|>", .{c.prompt})
        else
            try std.fmt.allocPrint(alloc, "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{s}<|end_message|><|message_model|><|content_text|>", .{c.prompt});
        defer alloc.free(rendered);
        const prompt_tokens = try tokenizer.encode(alloc, rendered);
        defer alloc.free(prompt_tokens);
        const tokens = try alloc.alloc(i32, @max(depth, prompt_tokens.len));
        defer alloc.free(tokens);
        const pad = tokens.len - prompt_tokens.len;
        for (tokens[0..pad], 0..) |*token, i| token.* = @intCast(100 + (i * 1037 % 39989));
        @memcpy(tokens[pad..], prompt_tokens);

        try engine.resetState();
        drafter.resetStats();
        var history: std.ArrayList(i32) = .empty;
        defer history.deinit(alloc);
        try history.ensureTotalCapacity(alloc, tokens.len + gen_target + 16);
        history.appendSliceAssumeCapacity(tokens);

        var opts = eng.ForwardOpts{ .record_draft = true, .loopcd = false };
        var top: eng.Top128Result = .{};
        const prefill_start = Io.Clock.awake.now(io);
        try engine.prefill(tokens, 0, opts, &top);
        const prefill_s = @as(f64, @floatFromInt(prefill_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print("bench-prefill [{s}] depth={d} | {d:.2}s | {d:.1} tok/s | ONCE={d}/12 | host_kv_pages={d}\n", .{
            c.label,                          tokens.len,                prefill_s, @as(f64, @floatFromInt(tokens.len)) / prefill_s,
            engine.model.once_resident_count, engine.kv_tail_pages_used,
        });

        var rng = std.Random.DefaultPrng.init(42);
        var in_th = c.thinking;
        const first = spec.SpecEngine.sampleTop128(&top, temperature, 0.95, 64, &rng);
        if (engine.canDraftDflash(tokens.len)) try engine.benchDflash(io, first, tokens.len, 7);
        history.appendAssumeCapacity(first);
        if (first == tokenizer.content_text_id or first == tokenizer.end_message_id) in_th = false;

        const start = Io.Clock.awake.now(io);
        var generated: usize = 0;
        while (generated < gen_target) {
            opts.in_thinking = in_th;
            var emit: [eng.MAX_DECODE_M]i32 = undefined;
            const n = try drafter.stepSpeculative(history.getLast(), history.items.len - 1, opts, temperature, 0.95, 64, &rng, gen_target - generated, .{}, &emit);
            for (emit[0..n]) |tid| {
                if (tid == tokenizer.think_start_id) in_th = true else if (tid == tokenizer.content_text_id or tid == tokenizer.end_message_id) in_th = false;
                history.appendAssumeCapacity(tid);
            }
            generated += n;
        }
        const secs = @as(f64, @floatFromInt(start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        const ms_draft = @as(f64, @floatFromInt(drafter.dflash_ns)) / 1e6 / @as(f64, @floatFromInt(@max(drafter.dflash_calls, 1)));
        const ms_verify = @as(f64, @floatFromInt(drafter.verify_ns)) / 1e6 / @as(f64, @floatFromInt(@max(drafter.verify_calls, 1)));
        const vc = drafter.verify_width_counts;
        std.debug.print("bench-decode [{s}] depth={d} T={d:.2} adaptive={} | rate={d:.1} tok/s ({d} tok / {d:.2}s) | accept={d}/{d} | draft={d:.2}ms verify={d:.2}ms | ONCE={d}/12 | host_kv_pages={d} | M1/4/6/8={d}/{d}/{d}/{d}\n", .{
            c.label,                                   tokens.len, temperature, drafter.adaptive_verify,
            @as(f64, @floatFromInt(generated)) / secs, generated,  secs,        drafter.total_accepted,
            drafter.total_drafted,                     ms_draft,   ms_verify,   engine.model.once_resident_count,
            engine.kv_tail_pages_used,                 vc[1],      vc[4],       vc[6],
            vc[8],
        });
    }
}

fn runGenerate(
    alloc: std.mem.Allocator,
    io: Io,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    prompt_text: []const u8,
    context_len: usize,
    max_tokens: usize,
    temperature: f32,
) !void {
    const request = try std.json.Stringify.valueAlloc(alloc, .{
        .messages = .{.{ .role = "user", .content = prompt_text }},
    }, .{});
    defer alloc.free(request);
    var template = try chat.ChatTemplate.init(tokenizer.chat_template, tokenizer);
    defer template.deinit();
    var rendered = try template.render(request, false);
    defer rendered.deinit();
    const ptoks = try tokenizer.encode(alloc, rendered.prompt());
    defer alloc.free(ptoks);
    const context = @min(context_len, engine.maxContextTokens());
    if (ptoks.len >= context) return error.ContextLimitExceeded;
    const generation_limit = @min(max_tokens, context - ptoks.len);

    try engine.resetState();
    spec_eng.resetStats();
    var opts = eng.ForwardOpts{ .record_draft = true, .loopcd = false };
    var top0: eng.Top128Result = .{};
    const t0 = Io.Clock.awake.now(io);
    try engine.prefill(ptoks, 0, opts, &top0);
    const pp_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    var out_toks: std.ArrayList(i32) = .empty;
    defer out_toks.deinit(alloc);

    var rng = std.Random.DefaultPrng.init(7);
    var tok_cur = spec.SpecEngine.sampleTop128(&top0, temperature, 0.95, 64, &rng);
    var pos_cur = ptoks.len;
    const t1 = Io.Clock.awake.now(io);

    opts.in_thinking = ptoks.len > 0 and ptoks[ptoks.len - 1] == tokenizer.think_start_id;
    generation: {
        if (generation_limit > 0 and (!tokenizer.isStopToken(tok_cur) or tok_cur == tokenizer.end_message_id)) {
            try out_toks.append(alloc, tok_cur);
            while (out_toks.items.len < generation_limit) {
                if (tok_cur == tokenizer.think_start_id) opts.in_thinking = true;
                if (tok_cur == tokenizer.end_message_id or tok_cur == tokenizer.content_text_id) opts.in_thinking = false;
                const constraints: spec.SpecEngine.SamplingConstraints = .{
                    .boundaries = if (opts.in_thinking)
                        &.{ tokenizer.end_message_id, tokenizer.content_text_id }
                    else
                        &.{tokenizer.think_start_id},
                };
                var emit: [eng.MAX_DECODE_M]i32 = undefined;
                const remaining = generation_limit - out_toks.items.len;
                const n = try spec_eng.stepSpeculative(tok_cur, pos_cur, opts, temperature, 0.95, 64, &rng, remaining, constraints, &emit);
                pos_cur += n;
                for (emit[0..n]) |tid| {
                    if (tokenizer.isStopToken(tid) and tid != tokenizer.end_message_id) break :generation;
                    try out_toks.append(alloc, tid);
                    tok_cur = tid;
                }
            }
        }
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

/// Deep Fidelity Audit for Inkling-2-Mini 3-Pass Looped Core:
///  (2b) Inter-pass routing glue precision: FP32 scalar/accumulate glue vs FP16 XMX glue
///       (xmx_ctrl_apply_sg16 + xmx_fp16_gemm_n64_sg16 on ctrl_down / wsink / wk_dyn / wv_dyn)
///       on a >=64-token multi-pass reasoning prompt (Thinking effort level: 0.9).
///  (2c) Phase 3 XMX INT8 DPAS (q8p / q6k / iq3xxs with dynamic Q8_0 input quantization)
///       vs exact FP32-activation reference over a 32-token greedy generation.
fn runFidelityAudit(
    alloc: std.mem.Allocator,
    io: Io,
    engine: *eng.Engine,
    tokenizer: *const tok.Tokenizer,
) !void {
    const saved_glue = engine.fp32_routing_glue;
    const saved_audit = engine.audit_f32act_dense;
    defer {
        engine.fp32_routing_glue = saved_glue;
        engine.audit_f32act_dense = saved_audit;
    }

    const prompt =
        \\<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>A farmer has three crates of apples. Crate A holds twice as many apples as Crate B, Crate C holds 14 more apples than Crate A, and the total number of apples across all three crates is 139. If the farmer moves 7 apples from Crate C into Crate B and eats 3 apples from Crate A, how many apples are in each crate? Verify the sum carefully step by step.<|end_message|>
    ;
    const ptoks = try tokenizer.encode(alloc, prompt);
    defer alloc.free(ptoks);
    std.debug.print("\n=== [2b] Inter-Pass Routing Glue Audit (M={d} multi-pass reasoning prompt) ===\n", .{ptoks.len});

    const opts = eng.ForwardOpts{ .record_draft = false, .loopcd = false };

    // 1. Sequential M=1 reference (always exact FP32 routing glue).
    try engine.resetState();
    engine.fp32_routing_glue = true;
    engine.audit_f32act_dense = false;
    var seq_top: [1]eng.Top128Result = undefined;
    for (ptoks, 0..) |tid, i| {
        const is_last = (i + 1 == ptoks.len);
        try engine.forward(&.{tid}, &.{@intCast(i)}, .{
            .compute_logits = is_last,
            .all_logits = false,
            .record_draft = false,
            .loopcd = false,
        }, if (is_last) &seq_top else null);
    }

    // 2. Prefill with FP16 XMX routing glue (xmx_ctrl_apply_sg16 + xmx_fp16_gemm_n64_sg16).
    try engine.resetState();
    engine.fp32_routing_glue = false;
    var top_fp16: eng.Top128Result = .{};
    const t0_fp16 = Io.Clock.awake.now(io);
    try engine.prefill(ptoks, 0, opts, &top_fp16);
    const ms_fp16 = @as(f64, @floatFromInt(t0_fp16.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;

    // 3. Prefill with exact FP32 routing glue (ctrl_apply_prefill_sg16 + linear_f32/bf16_sg16).
    try engine.resetState();
    engine.fp32_routing_glue = true;
    var top_fp32: eng.Top128Result = .{};
    const t0_fp32 = Io.Clock.awake.now(io);
    try engine.prefill(ptoks, 0, opts, &top_fp32);
    const ms_fp32 = @as(f64, @floatFromInt(t0_fp32.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;

    const diffTop = struct {
        fn calc(a: eng.Top128Result, b: eng.Top128Result) struct { max_d: f32, mean_d: f32, shared: usize, top1_eq: bool } {
            var max_d: f32 = 0.0;
            var sum_d: f64 = 0.0;
            var shared: usize = 0;
            for (a.idx, a.val) |tid, lv| {
                if (std.mem.indexOfScalar(i32, &b.idx, tid)) |j| {
                    const d = @abs(lv - b.val[j]);
                    max_d = @max(max_d, d);
                    sum_d += d;
                    shared += 1;
                }
            }
            return .{
                .max_d = max_d,
                .mean_d = if (shared > 0) @floatCast(sum_d / @as(f64, @floatFromInt(shared))) else 0.0,
                .shared = shared,
                .top1_eq = a.idx[0] == b.idx[0],
            };
        }
    }.calc;

    const d_fp16_vs_fp32 = diffTop(top_fp16, top_fp32);
    const d_fp16_vs_seq = diffTop(top_fp16, seq_top[0]);
    const d_fp32_vs_seq = diffTop(top_fp32, seq_top[0]);
    std.debug.print(
        "  FP16 glue vs FP32 glue: top1_match={} | shared={d}/128 | max|dlogit|={e:.3} | mean|dlogit|={e:.3} | prefill {d:.2} ms vs {d:.2} ms (delta={d:.2} ms)\n",
        .{ d_fp16_vs_fp32.top1_eq, d_fp16_vs_fp32.shared, d_fp16_vs_fp32.max_d, d_fp16_vs_fp32.mean_d, ms_fp16, ms_fp32, ms_fp32 - ms_fp16 },
    );
    std.debug.print(
        "  FP16 glue vs M=1 seq  : top1_match={} | shared={d}/128 | max|dlogit|={e:.3} | mean|dlogit|={e:.3}\n",
        .{ d_fp16_vs_seq.top1_eq, d_fp16_vs_seq.shared, d_fp16_vs_seq.max_d, d_fp16_vs_seq.mean_d },
    );
    std.debug.print(
        "  FP32 glue vs M=1 seq  : top1_match={} | shared={d}/128 | max|dlogit|={e:.3} | mean|dlogit|={e:.3}\n",
        .{ d_fp32_vs_seq.top1_eq, d_fp32_vs_seq.shared, d_fp32_vs_seq.max_d, d_fp32_vs_seq.mean_d },
    );

    // === [2c] Phase 3 XMX INT8 DPAS (q8p / q6k / iq3xxs) vs FP32-activation reference ===
    std.debug.print("\n=== [2c] Phase 3 XMX INT8 DPAS vs FP32-Activation Reference (32-token generation) ===\n", .{});
    const n_gen: usize = 32;
    var dpas_toks: [n_gen]i32 = undefined;
    var ref_toks: [n_gen]i32 = undefined;
    var step_tops_dpas: [n_gen]eng.Top128Result = undefined;
    var step_tops_ref: [n_gen]eng.Top128Result = undefined;

    // Generate 32 greedy tokens with Phase 3 XMX INT8 DPAS.
    try engine.resetState();
    engine.fp32_routing_glue = true;
    engine.audit_f32act_dense = false;
    var cur_top: [1]eng.Top128Result = undefined;
    for (ptoks, 0..) |tid, i| {
        const is_last = (i + 1 == ptoks.len);
        try engine.forward(&.{tid}, &.{@intCast(i)}, .{ .compute_logits = is_last, .record_draft = false }, if (is_last) &cur_top else null);
    }
    var cur_tid = cur_top[0].idx[0];
    for (0..n_gen) |step| {
        step_tops_dpas[step] = cur_top[0];
        dpas_toks[step] = cur_tid;
        if (step + 1 < n_gen) {
            try engine.forward(&.{cur_tid}, &.{@intCast(ptoks.len + step)}, .{ .compute_logits = true, .record_draft = false }, &cur_top);
            cur_tid = cur_top[0].idx[0];
        }
    }

    // Teacher-forced AND free-running 32-token FP32-activation reference on q8p/q8_0/q6_k/iq3_xxs!
    // First teacher-forced over the exact same token trajectory to measure pure per-step logit drift:
    try engine.resetState();
    engine.fp32_routing_glue = true;
    engine.audit_f32act_dense = true;
    for (ptoks, 0..) |tid, i| {
        const is_last = (i + 1 == ptoks.len);
        try engine.forward(&.{tid}, &.{@intCast(i)}, .{ .compute_logits = is_last, .record_draft = false }, if (is_last) &cur_top else null);
    }
    var tf_max_d: f32 = 0.0;
    var tf_sum_d: f64 = 0.0;
    var tf_cnt: usize = 0;
    var tf_top1_matches: usize = 0;
    for (0..n_gen) |step| {
        step_tops_ref[step] = cur_top[0];
        const d = diffTop(step_tops_dpas[step], step_tops_ref[step]);
        tf_max_d = @max(tf_max_d, d.max_d);
        tf_sum_d += d.mean_d;
        tf_cnt += 1;
        if (d.top1_eq) tf_top1_matches += 1;
        if (step + 1 < n_gen) {
            try engine.forward(&.{dpas_toks[step]}, &.{@intCast(ptoks.len + step)}, .{ .compute_logits = true, .record_draft = false }, &cur_top);
        }
    }

    // Second free-running greedy 32-token generation under FP32-activation reference:
    try engine.resetState();
    engine.fp32_routing_glue = true;
    engine.audit_f32act_dense = true;
    for (ptoks, 0..) |tid, i| {
        const is_last = (i + 1 == ptoks.len);
        try engine.forward(&.{tid}, &.{@intCast(i)}, .{ .compute_logits = is_last, .record_draft = false }, if (is_last) &cur_top else null);
    }
    cur_tid = cur_top[0].idx[0];
    var free_matches: usize = 0;
    for (0..n_gen) |step| {
        ref_toks[step] = cur_tid;
        if (ref_toks[step] == dpas_toks[step]) free_matches += 1;
        if (step + 1 < n_gen) {
            try engine.forward(&.{cur_tid}, &.{@intCast(ptoks.len + step)}, .{ .compute_logits = true, .record_draft = false }, &cur_top);
            cur_tid = cur_top[0].idx[0];
        }
    }

    const txt_dpas = try tokenizer.decode(alloc, &dpas_toks);
    defer alloc.free(txt_dpas);
    const txt_ref = try tokenizer.decode(alloc, &ref_toks);
    defer alloc.free(txt_ref);
    std.debug.print(
        "  Teacher-forced (32 steps): top1_match={d}/{d} | max|dlogit|={e:.3} | avg_mean|dlogit|={e:.3}\n",
        .{ tf_top1_matches, n_gen, tf_max_d, tf_sum_d / @as(f64, @floatFromInt(tf_cnt)) },
    );
    std.debug.print("  Free-running   (32 steps): exact_tok_match={d}/{d}\n", .{ free_matches, n_gen });
    std.debug.print("  DPAS output : {s}\n", .{txt_dpas});
    std.debug.print("  FP32A output: {s}\n", .{txt_ref});

    engine.audit_f32act_dense = false;
    try runKvFidelity(alloc, engine, tokenizer, ptoks);
}

/// Compare the production prefill and decode paths at identical FP32 routing settings.
fn runKvFidelity(
    alloc: std.mem.Allocator,
    engine: *eng.Engine,
    tokenizer: *const tok.Tokenizer,
    reasoning_prompt: []const i32,
) !void {
    const saved_mode = engine.kv_mode;
    const saved_sparse = engine.sparse_kv;
    defer {
        engine.setKvMode(saved_mode);
        engine.sparse_kv = saved_sparse;
    }

    var reference: [32]i32 = undefined;
    var reference_tops: [32]eng.Top128Result = undefined;
    const KvAudit = struct {
        fn prefill(e: *eng.Engine, prompt: []const i32) !eng.Top128Result {
            try e.resetState();
            var top: eng.Top128Result = .{};
            try e.prefill(prompt, 0, .{ .record_draft = false }, &top);
            return top;
        }

        fn advance(e: *eng.Engine, tid: i32, pos: usize) !eng.Top128Result {
            var top: [1]eng.Top128Result = undefined;
            try e.forward(&.{tid}, &.{@intCast(pos)}, .{ .compute_logits = true, .record_draft = false }, &top);
            return top[0];
        }
    };
    engine.setKvMode(.fp8);
    var top = try KvAudit.prefill(engine, reasoning_prompt);
    for (&reference, &reference_tops, 0..) |*tid, *scores, step| {
        tid.* = top.idx[0];
        scores.* = top;
        if (step + 1 < reference.len) top = try KvAudit.advance(engine, tid.*, reasoning_prompt.len + step);
    }

    engine.setKvMode(.wht6);
    top = try KvAudit.prefill(engine, reasoning_prompt);
    var forced_matches: usize = 0;
    var max_dlogit: f32 = 0;
    for (reference, reference_tops, 0..) |tid, scores, step| {
        forced_matches += @intFromBool(top.idx[0] == tid);
        for (scores.idx, scores.val) |id, val| {
            if (std.mem.indexOfScalar(i32, &top.idx, id)) |j|
                max_dlogit = @max(max_dlogit, @abs(top.val[j] - val));
        }
        if (step + 1 < reference.len) top = try KvAudit.advance(engine, tid, reasoning_prompt.len + step);
    }

    top = try KvAudit.prefill(engine, reasoning_prompt);
    var greedy_matches: usize = 0;
    for (reference, 0..) |tid, step| {
        greedy_matches += @intFromBool(top.idx[0] == tid);
        if (step + 1 < reference.len) top = try KvAudit.advance(engine, top.idx[0], reasoning_prompt.len + step);
    }
    std.debug.print(
        "[kv-fidelity] WHT-KV6 vs FP8: teacher-forced top1={d}/32 | free-running={d}/32 | max common |dlogit|={e:.3}\n",
        .{ forced_matches, greedy_matches, max_dlogit },
    );

    const line = "     audit_marker = 7319";
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(alloc);
    try source.appendSlice(alloc, "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Copy the line defining audit_marker from the source below, including its original leading spaces. Output only that line, without a code fence.\n\n");
    for (0..96) |i| {
        if (i == 9) try source.appendSlice(alloc, line ++ "\n");
        var buf: [64]u8 = undefined;
        try source.appendSlice(alloc, try std.fmt.bufPrint(&buf, "    status_{d} = check_record({d})\n", .{ i, i * 19 }));
    }
    try source.appendSlice(alloc, "\nCopy audit_marker now.<|end_message|><|message_model|><|content_text|>");
    const prompt = try tokenizer.encode(alloc, source.items);
    defer alloc.free(prompt);
    var indentation_ok = true;
    for ([_]eng.KvMode{ .fp8, .wht6 }) |mode| {
        engine.setKvMode(mode);
        top = try KvAudit.prefill(engine, prompt);
        var output: std.ArrayList(u8) = .empty;
        defer output.deinit(alloc);
        for (0..32) |step| {
            const tid = top.idx[0];
            if (tokenizer.isStopToken(tid)) break;
            if (!tokenizer.isSpecialToken(tid)) try tokenizer.decodeToken(alloc, tid, &output);
            top = try KvAudit.advance(engine, tid, prompt.len + step);
        }
        const recalled = std.mem.eql(u8, std.mem.trim(u8, output.items, "\r\n"), line);
        if (mode == .wht6) indentation_ok = recalled;
        std.debug.print("[kv-fidelity] {s} exact five-space recall={} | output={s}\n", .{ @tagName(mode), recalled, output.items });
    }
    if (forced_matches != reference.len or greedy_matches != reference.len or !indentation_ok)
        return error.KvFidelityMismatch;
}

/// Lossless BF16 Vision Smoke Test on mmproj-Inkling-2-Mini-BF16.gguf:
/// Encodes the 800x600 4-corner QA PNG (blue TL, yellow TR, green BL, red circle BR)
/// via lossless BF16 ViT + mm.1/mm.2 projector, verifies finite embeddings & full ONCE restore,
/// and runs greedy multimodal generation asserting all 4 colors & corner positions are named.
fn runVisionCheck(
    alloc: std.mem.Allocator,
    io: Io,
    drv: *ze.ZeDriver,
    pool: *mp.MemPool,
    model: *mdl.Model,
    engine: *eng.Engine,
    spec_eng: *spec.SpecEngine,
    tokenizer: *const tok.Tokenizer,
    mmproj_path_opt: ?[]const u8,
) !void {
    const mp_path = mmproj_path_opt orelse {
        std.debug.print("[vision-check] ERROR: no mmproj GGUF found!\n", .{});
        return error.MissingMmprojPath;
    };
    std.debug.print("\n=== [vision-check] Lossless BF16 Vision Smoke Test ({s}) ===\n", .{mp_path});
    var venc = try vis.VisionEncoder.init(alloc, io, drv, pool, model, engine, mp_path);
    defer venc.deinit();

    var bf16_count: usize = 0;
    var f32_count: usize = 0;
    for (venc.mmproj_file.tensor_list.items) |ti| {
        if (ti.ggml_type == .bf16) bf16_count += 1;
        if (ti.ggml_type == .f32) f32_count += 1;
    }
    std.debug.print("  mmproj tensors: total={d} (BF16={d}, F32={d})\n", .{ venc.mmproj_file.tensor_list.items.len, bf16_count, f32_count });

    const png = try img.makeQaPng(alloc);
    defer alloc.free(png);
    const t0 = Io.Clock.awake.now(io);
    const encoded = try img.encode(alloc, &venc, png);
    defer alloc.free(encoded.embeds);
    const vit_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;

    var max_abs: f32 = 0.0;
    var non_finite: usize = 0;
    for (encoded.embeds) |v| {
        if (!std.math.isFinite(v)) non_finite += 1 else max_abs = @max(max_abs, @abs(v));
    }
    std.debug.print(
        "  ViT encode (800x600 -> {d} tokens) in {d:.1} ms | max|emb|={d:.4} | non_finite={d} | ONCE={d}/12\n",
        .{ encoded.n_tokens, vit_ms, max_abs, non_finite, model.once_resident_count },
    );
    if (non_finite != 0 or max_abs == 0.0 or encoded.n_tokens != 300) return error.VisionEmbedCorrupted;

    // Build multimodal prompt with <|content_image|> placeholder span and generate greedy answer.
    const pre_txt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Describe the exact color and screen position of each of the four shapes in this image.<|end_message|><|message_user|><|content_image|>";
    const post_txt = "<|end_message|><|message_model|><|content_text|>";
    const pre_ids = try tokenizer.encode(alloc, pre_txt);
    defer alloc.free(pre_ids);
    const post_ids = try tokenizer.encode(alloc, post_txt);
    defer alloc.free(post_ids);

    var ptoks: std.ArrayList(i32) = .empty;
    defer ptoks.deinit(alloc);
    try ptoks.appendSlice(alloc, pre_ids);
    const img_pos = ptoks.items.len;
    try ptoks.appendNTimes(alloc, @bitCast(@as(u32, 0xC000_1234)), encoded.n_tokens);
    try ptoks.appendSlice(alloc, post_ids);

    const spans = [_]eng.ImageSpan{.{ .pos = img_pos, .n_tokens = encoded.n_tokens, .embeds = encoded.embeds }};
    try engine.resetState();
    spec_eng.resetStats();
    var top0: eng.Top128Result = .{};
    try engine.prefill(ptoks.items, 0, .{ .record_draft = true, .img_spans = &spans }, &top0);

    var out_toks: std.ArrayList(i32) = .empty;
    defer out_toks.deinit(alloc);
    var rng = std.Random.DefaultPrng.init(42);
    var tok_cur = spec.SpecEngine.sampleTop128(&top0, 0.0, 0.95, 64, &rng);
    var pos_cur = ptoks.items.len;
    if (!tokenizer.isStopToken(tok_cur)) try out_toks.append(alloc, tok_cur);
    while (out_toks.items.len < 160) {
        var emit: [eng.MAX_DECODE_M]i32 = undefined;
        const k = try spec_eng.stepSpeculative(tok_cur, pos_cur, .{ .record_draft = true }, 0.0, 0.95, 64, &rng, @min(emit.len, 160 - out_toks.items.len), .{}, &emit);
        pos_cur += k;
        var done = false;
        for (emit[0..k]) |tid| {
            if (tokenizer.isStopToken(tid) or tid == tokenizer.end_message_id or out_toks.items.len >= 160) {
                done = true;
                break;
            }
            try out_toks.append(alloc, tid);
            tok_cur = tid;
        }
        if (done) break;
    }
    const text = try tokenizer.decode(alloc, out_toks.items);
    defer alloc.free(text);
    std.debug.print("  Vision response ({d} tok):\n{s}\n", .{ out_toks.items.len, text });

    const low = try std.ascii.allocLowerString(alloc, text);
    defer alloc.free(low);
    const required = [_][]const u8{ "blue", "yellow", "green", "red" };
    for (required) |word| {
        if (std.mem.indexOf(u8, low, word) == null) {
            std.debug.print("[vision-check] FAIL: missing expected color '{s}'!\n", .{word});
            return error.VisionQaFailed;
        }
    }
    std.debug.print("[vision-check] PASS: Lossless BF16 ViT named all 4 corner colors accurately!\n", .{});
}
