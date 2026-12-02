const std = @import("std");
const ze = @import("ze_driver.zig");
const mp = @import("mem_pool.zig");
const gguf = @import("gguf.zig");
const mdl = @import("model.zig");
const eng = @import("engine.zig");
const qc = @import("quant_cpu.zig");

/// Ephemeral Vision ViT encoder (23L ViT + 2x2 merge -> 2304).
/// Streams lossless BF16 (ggml_type = 30), F16, F32, or Q8_0 projections one
/// block at a time inside the borrowed 24-page (384 MiB) Elastic Arena with
/// zero lossy re-quantization and zero permanent VRAM overhead.
pub const VisionEncoder = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    driver: *ze.ZeDriver,
    pool: *mp.MemPool,
    model: *mdl.Model,
    engine: *eng.Engine,

    mmproj_file: gguf.GgufFile,
    k_patchify: ze.ZeKernelHandle = undefined,
    k_cls_pos: ze.ZeKernelHandle = undefined,
    k_ln: ze.ZeKernelHandle = undefined,
    k_bias_gelu: ze.ZeKernelHandle = undefined,
    k_ls_add: ze.ZeKernelHandle = undefined,
    k_rope2d: ze.ZeKernelHandle = undefined,
    k_attn: ze.ZeKernelHandle = undefined,
    k_merge: ze.ZeKernelHandle = undefined,

    pub fn init(
        alloc: std.mem.Allocator,
        io: std.Io,
        driver: *ze.ZeDriver,
        pool: *mp.MemPool,
        model: *mdl.Model,
        engine: *eng.Engine,
        mmproj_path: []const u8,
    ) !VisionEncoder {
        var self = VisionEncoder{
            .alloc = alloc,
            .io = io,
            .driver = driver,
            .pool = pool,
            .model = model,
            .engine = engine,
            .mmproj_file = try gguf.GgufFile.open(io, alloc, mmproj_path),
        };
        errdefer self.deinit();
        try self.mmproj_file.validateTypes();

        const ml = driver.mod_light.?;
        self.k_patchify = try driver.createKernel(ml, "vit_patchify_sg16");
        self.k_cls_pos = try driver.createKernel(ml, "vit_add_cls_pos_sg16");
        self.k_ln = try driver.createKernel(ml, "vit_ln_sg16");
        self.k_bias_gelu = try driver.createKernel(ml, "vit_bias_gelu_sg16");
        self.k_ls_add = try driver.createKernel(ml, "vit_ls_add_sg16");
        self.k_rope2d = try driver.createKernel(ml, "vit_rope2d_sg16");
        self.k_attn = try driver.createKernel(ml, "vit_attn_sg16");
        self.k_merge = try driver.createKernel(ml, "vit_merge2x2_sg16");
        return self;
    }

    pub fn deinit(self: *VisionEncoder) void {
        const ks = [_]ze.ZeKernelHandle{
            self.k_patchify, self.k_cls_pos, self.k_ln,    self.k_bias_gelu,
            self.k_ls_add,   self.k_rope2d,  self.k_attn,  self.k_merge,
        };
        for (ks) |k| self.driver.destroyKernel(k);
        self.mmproj_file.close();
    }

    /// Linear bump allocator inside a single contiguous borrowed Elastic Arena (384 MiB).
    const LinearArena = struct {
        base: [*]u8,
        cap: usize,
        off: usize = 0,

        fn alloc(self: *LinearArena, bytes: usize) ![*]u8 {
            const aligned = std.mem.alignForward(usize, @max(bytes, 64), 64);
            if (self.off + aligned > self.cap) return error.VisionArenaExhausted;
            const ptr = self.base + self.off;
            self.off += aligned;
            return ptr;
        }
    };

    /// Ephemerally encode a normalized RGB image `[pad_h, pad_w, 3]` (values in `[-1, 1]`, dims multiple of 40)
    /// into `[n_tokens * 2304]` f32 embeddings using Xe2 XMX FP16 DPAS!
    /// Guarantees ALL 24 borrowed 16-MiB pages (384 MiB) are released and ONCE=12/12 restored on return!
    pub fn encodeRgbEphemeral(
        self: *VisionEncoder,
        alloc: std.mem.Allocator,
        h_rgb: []const f32,
        pad_w: usize,
        pad_h: usize,
    ) !struct { embeds: []f32, n_tokens: usize } {
        const gw = pad_w / 20;
        const gh = pad_h / 20;
        const Np = gw * gh;
        const S = 1 + Np;
        const n_tokens = (gh / 2) * (gw / 2);

        // 1. Borrow 24 contiguous 16-MiB Elastic Pages (384 MiB) — Q8_0 ViT weights!
        self.engine.clearDecodeElastic();
        const run = self.model.borrowContiguousElasticPages(mp.VISION_PAGE_COUNT, .vision_ephemeral, 0) orelse return error.ElasticPoolExhausted;
        defer {
            self.model.releaseContiguousElasticPages(run.start, run.count);
            self.model.repackOnceLayers() catch {};
        }

        var arena = LinearArena{ .base = run.ptr, .cap = run.bytes };
        const d = self.driver;
        const cl = d.imm_compute;
        const gf = &self.mmproj_file;

        // Bind Xe2 XMX FP16 DPAS scratch inside Vision's borrowed Elastic Arena (0 permanent VRAM!)
        const saved_w = self.engine.d_w_f16;
        const saved_a = self.engine.d_a_f16;
        const saved_xmx_m = self.engine.xmx_max_m;
        const saved_xmx_wk = self.engine.xmx_max_wk;
        self.engine.d_w_f16 = try arena.alloc(4096 * 4096 * 2); // 32 MiB -> covers all ViT & mmproj BF16 mats!
        self.engine.d_a_f16 = try arena.alloc(@max(S, 1024) * 4096 * 2); // 8 MiB -> covers S up to 1024!
        self.engine.xmx_max_m = @max(S, 1024);
        self.engine.xmx_max_wk = 4096 * 4096;
        defer {
            self.engine.d_w_f16 = saved_w;
            self.engine.d_a_f16 = saved_a;
            self.engine.xmx_max_m = saved_xmx_m;
            self.engine.xmx_max_wk = saved_xmx_wk;
        }

        // Helper: DMA upload a tensor via CopyQueue into the borrowed 384 MiB arena.
        // Preserves lossless BF16 (ggml_type = 30), F16, F32, and Q8_0 verbatim for
        // 2D projections; upcasts BF16/F16 to F32 for 1D norms, biases, and pos embeds.
        const Uploader = struct {
            a: *LinearArena,
            drv: *ze.ZeDriver,
            f: *const gguf.GgufFile,
            alloc: std.mem.Allocator,

            fn upload(u: *@This(), name: []const u8) !mdl.DevMat {
                const ti = u.f.getTensor(name) orelse return error.MissingTensor;
                const raw = u.f.tensorSlice(ti);
                const cols: usize = @intCast(ti.cols());
                const rows: usize = @intCast(ti.rows());
                const gt = ti.ggml_type;
                const ptr = try u.a.alloc(raw.len);
                try u.drv.copyAsync(ptr, raw.ptr, raw.len, 0);
                try u.drv.waitCopy(0);
                return .{
                    .ptr = ptr,
                    .ggml_type = gt,
                    .rows = @intCast(rows),
                    .cols = @intCast(cols),
                    .row_bytes = gt.rowBytes(cols),
                    .bytes = raw.len,
                };
            }

            fn uploadF32(u: *@This(), name: []const u8) !mdl.DevMat {
                const ti = u.f.getTensor(name) orelse return error.MissingTensor;
                const raw = u.f.tensorSlice(ti);
                const cols: usize = @intCast(ti.cols());
                const rows: usize = @intCast(ti.rows());
                if (ti.ggml_type == .f32) {
                    const ptr = try u.a.alloc(raw.len);
                    try u.drv.copyAsync(ptr, raw.ptr, raw.len, 0);
                    try u.drv.waitCopy(0);
                    return .{
                        .ptr = ptr,
                        .ggml_type = .f32,
                        .rows = @intCast(rows),
                        .cols = @intCast(cols),
                        .row_bytes = gguf.GgmlType.f32.rowBytes(cols),
                        .bytes = raw.len,
                    };
                }
                if (ti.ggml_type != .bf16 and ti.ggml_type != .f16) return error.UnsupportedQuantType;
                const n_elem = raw.len / 2;
                const tmp = try u.alloc.alloc(f32, n_elem);
                defer u.alloc.free(tmp);
                for (0..n_elem) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    tmp[i] = if (ti.ggml_type == .bf16) qc.bf16ToF32(bits) else qc.fp16ToF32(bits);
                }
                const bytes = std.mem.sliceAsBytes(tmp);
                const ptr = try u.a.alloc(bytes.len);
                try u.drv.copyAsync(ptr, bytes.ptr, bytes.len, 0);
                try u.drv.waitCopy(0);
                return .{
                    .ptr = ptr,
                    .ggml_type = .f32,
                    .rows = @intCast(rows),
                    .cols = @intCast(cols),
                    .row_bytes = gguf.GgmlType.f32.rowBytes(cols),
                    .bytes = bytes.len,
                };
            }
        };
        var up = Uploader{ .a = &arena, .drv = d, .f = gf, .alloc = self.alloc };

        // 2. Allocate ephemeral activations inside the borrowed pages (~18 MiB for 640x640!)
        const rgb_dev = try arena.alloc(pad_h * pad_w * 3 * 4);
        const pix_dev = try arena.alloc(Np * 1200 * 4);
        const pemb_dev = try arena.alloc(Np * 1024 * 4);
        const x_dev = try arena.alloc(S * 1024 * 4);
        const xn_dev = try arena.alloc(S * 1024 * 4);
        const q_dev = try arena.alloc(S * 1024 * 4);
        const k_dev = try arena.alloc(S * 1024 * 4);
        const v_dev = try arena.alloc(S * 1024 * 4);
        const ao_dev = try arena.alloc(S * 1024 * 4);
        const proj_dev = try arena.alloc(S * 1024 * 4);
        const mlp_h = try arena.alloc(S * 4096 * 4);
        const mrg_dev = try arena.alloc(n_tokens * 4096 * 4);
        const pin_dev = try arena.alloc(n_tokens * 4096 * 4);
        const out_dev = try arena.alloc(n_tokens * mdl.H * 4);

        try d.copySync(rgb_dev, h_rgb.ptr, h_rgb.len * 4);

        // 3. Patchify + patch_embd [1024, 1200] + CLS + bilinear 32x32 pos_emb + pre_ln
        try d.setArg(self.k_patchify, 0, rgb_dev);
        try d.setArg(self.k_patchify, 1, pix_dev);
        try d.setArg(self.k_patchify, 2, @as(i32, @intCast(pad_w)));
        try d.setArg(self.k_patchify, 3, @as(i32, @intCast(gw)));
        try d.setArg(self.k_patchify, 4, @as(i32, @intCast(Np)));
        try d.launch(cl, self.k_patchify, @intCast(Np), 1, 1, 256, 1, 1);

        var w_patch = try up.upload("v.patch_embd.weight");
        w_patch.rows = 1024;
        w_patch.cols = 1200;
        // The GGUF tensor has 4 dims (20,20,3,1024); Uploader computed
        // row_bytes from dims[0]=20 (40 B), but the GEMM treats the flattened
        // [1200,1024] patch kernel as its weight matrix. Without this fix the
        // linear reads only the first 40 KB and produces RGB noise instead of
        // patch embeddings.
        w_patch.row_bytes = w_patch.ggml_type.rowBytes(1200);
        try self.engine.dispatchLinear(cl, w_patch, pix_dev, pemb_dev, Np, null, false);

        const cls_w = try up.uploadF32("v.class_embd");
        const cpos_w = try up.uploadF32("v.class_position_embd.weight");
        const pos_w = try up.uploadF32("v.position_embd.weight");
        try d.setArg(self.k_cls_pos, 0, pemb_dev);
        try d.setArg(self.k_cls_pos, 1, cls_w.ptr);
        try d.setArg(self.k_cls_pos, 2, cpos_w.ptr);
        try d.setArg(self.k_cls_pos, 3, pos_w.ptr);
        try d.setArg(self.k_cls_pos, 4, x_dev);
        try d.setArg(self.k_cls_pos, 5, @as(i32, @intCast(S)));
        try d.setArg(self.k_cls_pos, 6, @as(i32, @intCast(gw)));
        try d.setArg(self.k_cls_pos, 7, @as(i32, @intCast(gh)));
        try d.launch(cl, self.k_cls_pos, @intCast(S), 1, 1, 256, 1, 1);

        const pre_w = try up.uploadF32("v.pre_ln.weight");
        const pre_b = try up.uploadF32("v.pre_ln.bias");
        try self.launchLn(cl, x_dev, pre_w.ptr, pre_b.ptr, x_dev, S);

        // 4. 23 Pre-LN Transformer blocks (stream each block cleanly inside the 384 MiB arena!)
        var nb: [96]u8 = undefined;
        const reset_off = arena.off;
        for (0..23) |il| {
            // Reuse layer weight space across the 23 blocks (peak arena usage < 90 MiB!)
            try d.syncImm();
            arena.off = reset_off;

            const ln1_w = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ln1.weight", .{il}));
            const ln1_b = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ln1.bias", .{il}));
            const wq = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_q.weight", .{il}));
            const bq = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_q.bias", .{il}));
            const wk = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_k.weight", .{il}));
            const bk = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_k.bias", .{il}));
            const wv = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_v.weight", .{il}));
            const bv = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_v.bias", .{il}));
            const wo = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_out.weight", .{il}));
            const bo = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.attn_out.bias", .{il}));
            const ls1 = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ls1.weight", .{il}));
            const ln2_w = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ln2.weight", .{il}));
            const ln2_b = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ln2.bias", .{il}));
            const wup = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_up.weight", .{il}));
            const bup = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_up.bias", .{il}));
            const wdn = try up.upload(try std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_down.weight", .{il}));
            const bdn = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_down.bias", .{il}));
            const ls2 = try up.uploadF32(try std.fmt.bufPrint(&nb, "v.blk.{d}.ls2.weight", .{il}));

            try self.launchLn(cl, x_dev, ln1_w.ptr, ln1_b.ptr, xn_dev, S);
            try self.engine.dispatchLinear(cl, wq, xn_dev, q_dev, S, null, false);
            try self.engine.dispatchLinear(cl, wk, xn_dev, k_dev, S, null, false);
            try self.engine.dispatchLinear(cl, wv, xn_dev, v_dev, S, null, false);
            try self.launchBiasGelu(cl, q_dev, bq.ptr, S, 1024, false);
            try self.launchBiasGelu(cl, k_dev, bk.ptr, S, 1024, false);
            try self.launchBiasGelu(cl, v_dev, bv.ptr, S, 1024, false);
            try self.launchRope2d(cl, q_dev, S, gw);
            try self.launchRope2d(cl, k_dev, S, gw);

            try d.setArg(self.k_attn, 0, q_dev);
            try d.setArg(self.k_attn, 1, k_dev);
            try d.setArg(self.k_attn, 2, v_dev);
            try d.setArg(self.k_attn, 3, ao_dev);
            try d.setArg(self.k_attn, 4, @as(i32, @intCast(S)));
            try d.launch(cl, self.k_attn, @intCast(S), 16, 1, 128, 1, 1);

            try self.engine.dispatchLinear(cl, wo, ao_dev, proj_dev, S, null, false);
            try self.launchLsAdd(cl, x_dev, proj_dev, bo.ptr, ls1.ptr, S * 1024);

            try self.launchLn(cl, x_dev, ln2_w.ptr, ln2_b.ptr, xn_dev, S);
            try self.engine.dispatchLinear(cl, wup, xn_dev, mlp_h, S, null, false);
            try self.launchBiasGelu(cl, mlp_h, bup.ptr, S, 4096, true);
            try self.engine.dispatchLinear(cl, wdn, mlp_h, proj_dev, S, null, false);
            try self.launchLsAdd(cl, x_dev, proj_dev, bdn.ptr, ls2.ptr, S * 1024);
        }

        // 5. 2x2 Spatial Merge -> mm.1 (proj_in) -> GELU -> mm.2 (proj_out) -> [n_tokens, 2304]
        try d.syncImm();
        arena.off = reset_off;

        try d.setArg(self.k_merge, 0, x_dev);
        try d.setArg(self.k_merge, 1, mrg_dev);
        try d.setArg(self.k_merge, 2, @as(i32, @intCast(n_tokens)));
        try d.setArg(self.k_merge, 3, @as(i32, @intCast(gw)));
        try d.launch(cl, self.k_merge, @intCast(n_tokens), 1, 1, 256, 1, 1);

        const mm1 = try up.upload("mm.1.weight");
        const mm2 = try up.upload("mm.2.weight");
        try self.engine.dispatchLinear(cl, mm1, mrg_dev, pin_dev, n_tokens, null, false);
        try self.launchBiasGelu(cl, pin_dev, null, n_tokens, 4096, true);
        try self.engine.dispatchLinear(cl, mm2, pin_dev, out_dev, n_tokens, null, false);

        const out_embeds = try alloc.alloc(f32, n_tokens * mdl.H);
        errdefer alloc.free(out_embeds);
        try d.copySync(out_embeds.ptr, out_dev, out_embeds.len * 4);
        return .{ .embeds = out_embeds, .n_tokens = n_tokens };
    }

    fn launchLn(self: *VisionEncoder, cl: ze.ZeCommandListHandle, x: [*]u8, w: [*]u8, b: [*]u8, y: [*]u8, s: usize) !void {
        try self.driver.setArg(self.k_ln, 0, x);
        try self.driver.setArg(self.k_ln, 1, w);
        try self.driver.setArg(self.k_ln, 2, b);
        try self.driver.setArg(self.k_ln, 3, y);
        try self.driver.setArg(self.k_ln, 4, @as(i32, @intCast(s)));
        try self.driver.setArg(self.k_ln, 5, @as(i32, 1024));
        try self.driver.setArg(self.k_ln, 6, @as(f32, 1e-5));
        try self.driver.launch(cl, self.k_ln, @intCast(s), 1, 1, 256, 1, 1);
    }

    fn launchBiasGelu(self: *VisionEncoder, cl: ze.ZeCommandListHandle, x: [*]u8, bias: ?[*]u8, m: usize, n: usize, gelu: bool) !void {
        const tot: u32 = @intCast(m * n);
        try self.driver.setArg(self.k_bias_gelu, 0, x);
        const bp: usize = if (bias) |p| @intFromPtr(p) else 0;
        try self.driver.setArg(self.k_bias_gelu, 1, bp);
        try self.driver.setArg(self.k_bias_gelu, 2, @as(i32, @intCast(tot)));
        try self.driver.setArg(self.k_bias_gelu, 3, @as(i32, @intCast(n)));
        try self.driver.setArg(self.k_bias_gelu, 4, @as(i32, if (gelu) 1 else 0));
        try self.driver.launch(cl, self.k_bias_gelu, (tot + 255) / 256, 1, 1, 256, 1, 1);
    }

    fn launchLsAdd(self: *VisionEncoder, cl: ze.ZeCommandListHandle, x: [*]u8, y: [*]u8, b: [*]u8, g: [*]u8, tot: usize) !void {
        const t32: u32 = @intCast(tot);
        try self.driver.setArg(self.k_ls_add, 0, x);
        try self.driver.setArg(self.k_ls_add, 1, y);
        try self.driver.setArg(self.k_ls_add, 2, b);
        try self.driver.setArg(self.k_ls_add, 3, g);
        try self.driver.setArg(self.k_ls_add, 4, @as(i32, @intCast(t32)));
        try self.driver.setArg(self.k_ls_add, 5, @as(i32, 1024));
        try self.driver.launch(cl, self.k_ls_add, (t32 + 255) / 256, 1, 1, 256, 1, 1);
    }

    fn launchRope2d(self: *VisionEncoder, cl: ze.ZeCommandListHandle, x: [*]u8, s: usize, gw: usize) !void {
        try self.driver.setArg(self.k_rope2d, 0, x);
        try self.driver.setArg(self.k_rope2d, 1, @as(i32, @intCast(s)));
        try self.driver.setArg(self.k_rope2d, 2, @as(i32, @intCast(gw)));
        try self.driver.launch(cl, self.k_rope2d, @intCast(s), 16, 1, 32, 1, 1);
    }
};
