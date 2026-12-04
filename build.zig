const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{ .default_target = .{
        .cpu_arch = .x86_64,
        .cpu_model = .baseline,
        .cpu_features_add = std.Target.x86.featureSet(&.{ .avx2, .fma }),
    } });
    const optimize = b.standardOptimizeOption(.{});

    const ocloc_path = b.option(
        []const u8,
        "ocloc",
        "Path to Intel ocloc offline compiler",
    ) orelse b.graph.environ_map.get("OCLOC") orelse "ocloc";

    const device = b.option(
        []const u8,
        "device",
        "Intel GPU target for ocloc (default: bmg_g21)",
    ) orelse "bmg_g21";

    // Compile lightweight kernels (norms, ShortConv4, RelPos, router, FP8 KV, Top-128, LoopCD, DFlash 2, ViT)
    // with default 128-GRF mode for maximum thread occupancy on Xe2.
    const light_cmd = b.addSystemCommand(&.{ ocloc_path, "compile", "-file" });
    light_cmd.addFileInput(b.path("kernels/wht6.cl"));
    light_cmd.addFileInput(b.path("kernels/kvq.cl"));
    light_cmd.addFileArg(b.path("kernels/kernels_light.cl"));
    light_cmd.addArgs(&.{ "-device", device, "-out_dir" });
    const light_dir = light_cmd.addOutputDirectoryArg("genisa_light");
    light_cmd.addArgs(&.{
        "-output",
        "kernels_light",
        "-output_no_suffix",
        "-options",
    });
    light_cmd.addDirectoryArg2(b.path("kernels"), .{
        .prefix = "-cl-std=CL3.0 -cl-mad-enable -I \"",
        .suffix = "\"",
        .make_absolute = true,
    });

    // Compile DP4A linear & grouped MoE kernels in 128-GRF mode -> 2x Xe2 hardware threads/EU!
    const dp4a_cmd = b.addSystemCommand(&.{ ocloc_path, "compile", "-file" });
    dp4a_cmd.addFileArg(b.path("kernels/kernels_dp4a.cl"));
    dp4a_cmd.addArgs(&.{ "-device", device, "-out_dir" });
    const dp4a_dir = dp4a_cmd.addOutputDirectoryArg("genisa_dp4a");
    dp4a_cmd.addArgs(&.{
        "-output",
        "kernels_dp4a",
        "-output_no_suffix",
        "-options",
        "-cl-std=CL3.0 -cl-mad-enable",
    });

    // Compile register-rich Xe2 XMX DPAS GEMM & FlashAttention kernels ONLY with 256-GRF mode.
    const xmx_cmd = b.addSystemCommand(&.{ ocloc_path, "compile", "-file" });
    xmx_cmd.addFileInput(b.path("kernels/wht6.cl"));
    xmx_cmd.addFileArg(b.path("kernels/kernels_xmx.cl"));
    xmx_cmd.addArgs(&.{ "-device", device, "-out_dir" });
    const xmx_dir = xmx_cmd.addOutputDirectoryArg("genisa_xmx");
    xmx_cmd.addArgs(&.{
        "-output",
        "kernels_xmx",
        "-output_no_suffix",
        "-options",
    });
    xmx_cmd.addDirectoryArg2(b.path("kernels"), .{
        .prefix = "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -I \"",
        .suffix = "\"",
        .make_absolute = true,
    });

    const root_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    root_mod.addAnonymousImport("iq_grids_hex", .{ .root_source_file = b.path("assets/iq_grids.hex") });
    root_mod.addAnonymousImport("think_effort_l17", .{ .root_source_file = b.path("assets/think_effort_l17.f32") });
    root_mod.addAnonymousImport("kernels_light_bin", .{
        .root_source_file = light_dir.path(b, "kernels_light.bin"),
    });
    root_mod.addAnonymousImport("kernels_dp4a_bin", .{
        .root_source_file = dp4a_dir.path(b, "kernels_dp4a.bin"),
    });
    root_mod.addAnonymousImport("kernels_xmx_bin", .{
        .root_source_file = xmx_dir.path(b, "kernels_xmx.bin"),
    });
    addThirdPartySources(b, root_mod);

    const exe = b.addExecutable(.{
        .name = "zeink",
        .root_module = root_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run zeink");
    run_step.dependOn(&run_cmd.step);

    // Unit & GPU parity test suite (`zig build test`)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    test_mod.addAnonymousImport("iq_grids_hex", .{ .root_source_file = b.path("assets/iq_grids.hex") });
    test_mod.addAnonymousImport("think_effort_l17", .{ .root_source_file = b.path("assets/think_effort_l17.f32") });
    test_mod.addAnonymousImport("kernels_light_bin", .{
        .root_source_file = light_dir.path(b, "kernels_light.bin"),
    });
    test_mod.addAnonymousImport("kernels_dp4a_bin", .{
        .root_source_file = dp4a_dir.path(b, "kernels_dp4a.bin"),
    });
    test_mod.addAnonymousImport("kernels_xmx_bin", .{
        .root_source_file = xmx_dir.path(b, "kernels_xmx.bin"),
    });
    addThirdPartySources(b, test_mod);

    const test_filters = b.option([]const []const u8, "test-filter", "Only run tests whose name contains this string") orelse &.{};
    const unit_tests = b.addTest(.{
        .filters = test_filters,
        .root_module = test_mod,
    });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run IQ/Q/FP8/LevelZero parity tests");
    test_step.dependOn(&run_tests.step);
}

fn addThirdPartySources(b: *std.Build, mod: *std.Build.Module) void {
    // stb_image decodes user-supplied PNG/JPEG/BMP images before the Xe2 vision encoder.
    mod.addCSourceFile(.{ .file = b.path("src/third_party/stb_image.c") });

    // Official llama.cpp (b12855) Jinja template engine + Inkling PEG parser + streaming diff engine.
    mod.addIncludePath(b.path("src/third_party"));
    mod.addIncludePath(b.path("src/third_party/llama_chat/common"));
    mod.addIncludePath(b.path("src/third_party/llama_chat/shims"));
    mod.addIncludePath(b.path("src/third_party/llama_chat/vendor"));
    mod.addCSourceFiles(.{
        .files = &.{
            "src/third_party/llama_chat/common/jinja/caps.cpp",
            "src/third_party/llama_chat/common/jinja/lexer.cpp",
            "src/third_party/llama_chat/common/jinja/parser.cpp",
            "src/third_party/llama_chat/common/jinja/runtime.cpp",
            "src/third_party/llama_chat/common/jinja/string.cpp",
            "src/third_party/llama_chat/common/jinja/value.cpp",
            "src/third_party/llama_chat/common/json.cpp",
            "src/third_party/llama_chat/common/unicode.cpp",
            "src/third_party/llama_chat/common/trie.cpp",
            "src/third_party/llama_chat/common/json-schema.cpp",
            "src/third_party/llama_chat/common/json-schema-to-grammar.cpp",
            "src/third_party/llama_chat/common/peg-parser.cpp",
            "src/third_party/llama_chat/common/chat-peg-parser.cpp",
            "src/third_party/llama_chat_bridge.cpp",
        },
        .flags = &.{
            "-std=c++17",
            "-fexceptions",
            "-Wno-unused-parameter",
            "-Wno-sign-compare",
            "-Wno-missing-field-initializers",
        },
    });
}
