const std = @import("std");
const ze = @import("ze_driver.zig");
const mp = @import("mem_pool.zig");
const gguf = @import("gguf.zig");
const mdl = @import("model.zig");
const cpu_pool = @import("cpu_pool.zig");
const qc = @import("quant_cpu.zig");
const kvq = @import("kvq.zig");
const kvq_runtime = @import("kvq_runtime.zig");

pub const MAX_DECODE_M: usize = mdl.VERIFY_MAX_ROWS;
const MAX_TREE_M: usize = mdl.DFLASH_BLOCK;
pub const MAX_PREFILL_M: usize = 2048;
const decode_attention_parts: u32 = 64; // 64 splits keep all 20 Xe-cores fed at 32K/64K
const decode_partials_bytes = MAX_DECODE_M * mdl.NH * decode_attention_parts * (mdl.HD + 2) * @sizeOf(f32);
const SWA_SLOTS: usize = mdl.SWA_WIN + MAX_DECODE_M; // INK_SWA_SLOTS in kernels_light.cl
pub const SWA_KV_TOK_BYTES: usize = 2176; // SWA 1024-tok FP8 ring (8 K * 136B + 8 V * 136B)
pub const KV_TOK_BYTES_FP8: usize = 2176; // Global FP8 (--kv8): 8 K * 136B + 8 V * 136B (near-FP16 exact indentation!)
pub const KV_TOK_BYTES_WHT4: usize = 1056; // Global WHT-KV4 (--kv4): 8 K * 64B + 8 V * 64B + 16B K scales + 16B V scales
pub const KV_TOK_BYTES_WHT6: usize = 2 * mdl.NKV * (96 + @sizeOf(f16));
pub const KV_TOKENS_PER_PAGE_WHT6: usize = mp.ELASTIC_PAGE_BYTES / KV_TOK_BYTES_WHT6;
pub const KV_TOKENS_PER_PAGE_FP8: usize = mp.ELASTIC_PAGE_BYTES / KV_TOK_BYTES_FP8; // 7,710 tokens / 16 MiB page
pub const KV_TOKENS_PER_PAGE_WHT4: usize = mp.ELASTIC_PAGE_BYTES / KV_TOK_BYTES_WHT4; // 15,887 tokens / 16 MiB page
pub const KV_TOK_BYTES: usize = KV_TOK_BYTES_WHT6;
pub const KV_TOKENS_PER_PAGE: usize = KV_TOKENS_PER_PAGE_WHT6;
pub const MAX_KV_PAGES_PER_LAYER: usize = 64; // 493,440 tok (FP8) / 1,016,768 tok (WHT-KV4)
pub const MAX_KVQ_CONTEXT: usize = 340_000;
pub const WHT_PAGE_TOKS: usize = 64;
pub const WHT_MAX_PAGES: usize = 3125; // 200K sparse summary capacity
pub const WHT_MASK_WORDS: usize = 100;
const wht6_sparse_threshold = 18_432;
const wht6_top_pages: i32 = 256;
pub const WHT_PAGE_SUM_BYTES: usize = 416; // sizeof(KvPageWht2)
// With DC-centered WHT-KV4 (1,056 B/tok -> 15,887 tok/page), ~40 free GDDR6
// Elastic pages (5 pages/layer) hold ~79,435 tokens 100% resident in GDDR6
// with zero PCIe spill at 40K-79K! Older pages spill to pinned host USM only
// past that window, and ONCE layers are never evicted for KV.
pub const KV_VRAM_TARGET_TOKENS: usize = 240_000;
const reserved_hot_expert_pages = 4;
const kv_vram_reserve_pages = 4;

/// Split count for Global decode attention: saturate all 20 Xe2 cores at >=4K.
fn decodeParts(kv_len: usize) u32 {
    if (kv_len <= 128) return 1;
    if (kv_len <= 512) return 4;
    if (kv_len <= 1024) return 8;
    if (kv_len <= 4096) return 32;
    return 64;
}

/// Split count for SWA decode/verify attention (window <= 1024).
fn swaParts(kv_len: usize) u32 {
    if (kv_len <= 64) return 1;
    if (kv_len <= 256) return 4;
    return 16;
}

fn xmxKvCapacity(batch_capacity: usize) usize {
    // The attention and MoE scratch lifetimes do not overlap. On full-size
    // chunks, the extra KV rows fit inside the existing MoE scratch footprint.
    if (batch_capacity >= 1024) return 16384;
    return if (batch_capacity >= 512) 8192 else 2048;
}

pub const StepState = extern struct {
    m: i32 = 1,
    pos0: i32 = 0,
    slot_id: i32 = 0,
    save_ring: i32 = 0,
    record_draft: i32 = 0,
    loopcd_active: i32 = 0,
    positions: [MAX_PREFILL_M]i32 = @splat(0),
    tok_ids: [MAX_PREFILL_M]i32 = @splat(0),
    kv_page_ptrs: [8][64]u64 = @splat(@splat(0)),
    kv_tokens_per_page: i32 = @intCast(KV_TOKENS_PER_PAGE),
    tree_active: i32 = 0,
    tree_masks: [MAX_TREE_M]u8 = @splat(0),
    use_dc_mean: i32 = 0,
    think_steer_scale: f32 = 0.0,
    think_end_msg_id: i32 = 0,
    think_text_id: i32 = 0,
    think_tool_json_id: i32 = 0,
    think_tool_text_id: i32 = 0,
};

pub const Top128Result = struct {
    val: [128]f32 = @splat(-1e30),
    idx: [128]i32 = @splat(0),
    finite: u8 = 1,
};

pub const RoutingMode = enum { exact, turbo };
pub const KvMode = enum(u8) { fp8 = 0, wht4 = 1, wht6 = 2, kvq = 3 };
pub const DEFAULT_KV_MODE: KvMode = .wht6;

/// A contiguous run of image embedding rows starting at absolute token position
/// `pos`. `embeds` holds `n_tokens * mdl.H` f32 values.
pub const ImageSpan = struct {
    pos: usize,
    n_tokens: usize,
    embeds: []const f32,
};

pub const ForwardOpts = struct {
    kvq_capture_prompt: bool = false,
    save_ring: bool = false,
    record_draft: bool = false,
    loopcd: bool = false,
    loopcd_alpha: f32 = 0.35,
    loopcd_beta: f32 = 0.10,
    compute_logits: bool = true,
    all_logits: bool = false, // true for verify M<=12; false = last token only
    img_mask: ?[]const u8 = null,
    img_embeds: ?[]const f32 = null,
    /// Sparse image rows, used by the HTTP server so a 300K-token prompt does
    /// not need a 2.7 GiB dense embedding buffer.
    img_spans: ?[]const ImageSpan = null,
    prefill_progress: ?PrefillProgress = null,
    /// For each verify row, the bits of the row itself and its ancestors.
    tree_masks: ?[MAX_TREE_M]u8 = null,
    /// True ONLY when decoding inside `<|content_thinking|>` so L17-Coda steering
    /// has 0.000% effect on text, code, and tool calls.
    in_thinking: bool = false,
};

pub const PrefillProgress = struct {
    context: *anyopaque,
    notify: *const fn (*anyopaque) anyerror!void,
};

const DevAlloc = struct { ptr: [*]u8, bytes: usize };
const hot_expert_limit = 48;
const HotExpert = struct {
    ptr: [*]u8,
    layer: usize = mdl.N_PHYS,
    expert: u16 = 0,
    last_used: u64 = 0,
};
const ExpertSource = struct { gu: [*]const u8, dn: [*]const u8 };

const ActBufs = struct {
    b_taps4: [*]u8 = undefined,
    b_is_img: [*]u8 = undefined,
    b_img_emb: [*]u8 = undefined,
    b_cur: [*]u8 = undefined,
    b_res: [*]u8 = undefined,
    b_blocks: [*]u8 = undefined,
    b_prelude: [*]u8 = undefined,
    b_bank_blk: [*]u8 = undefined,
    b_bank_out: [*]u8 = undefined,
    b_msgs: [*]u8 = undefined,
    b_in3: [*]u8 = undefined,
    b_cat: [*]u8 = undefined,
    b_ctrl_gate: [*]u8 = undefined,
    b_q: [*]u8 = undefined,
    b_k_raw: [*]u8 = undefined,
    b_v_raw: [*]u8 = undefined,
    b_k: [*]u8 = undefined,
    b_v: [*]u8 = undefined,
    b_r: [*]u8 = undefined,
    b_kd_taps: [*]u8 = undefined,
    b_vd_taps: [*]u8 = undefined,
    b_sinks: [*]u8 = undefined,
    b_gate_attn: [*]u8 = undefined,
    b_attn_out: [*]u8 = undefined,
    b_wo_raw: [*]u8 = undefined,
    b_wo: [*]u8 = undefined,
    b_mlp_in: [*]u8 = undefined,
    b_r_logits: [*]u8 = undefined,
    b_topk_idx: [*]u8 = undefined,
    b_topk_w: [*]u8 = undefined,
    b_xq: [*]u8 = undefined,
    b_hq: [*]u8 = undefined,
    b_moe_h: [*]u8 = undefined,
    b_moe_yp: [*]u8 = undefined,
    b_moe_raw: [*]u8 = undefined,
    b_moe_out: [*]u8 = undefined,
    b_h_out: [*]u8 = undefined,
    b_h_norm: [*]u8 = undefined,
    b_sorted_pids: [*]u8 = undefined,
    d_stage_gu: [*]u8 = undefined,
    d_stage_dn: [*]u8 = undefined,
    stage_max_exps: usize = 8,
    cur_block_stride: usize = MAX_DECODE_M * mdl.H,
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    driver: *ze.ZeDriver,
    pool: *mp.MemPool,
    model: *mdl.Model,
    cpu: *cpu_pool.CpuMoePool,

    dev_allocs: std.ArrayList(DevAlloc) = .empty,

    // Coherent Host-USM StepState (Torque USM-indirect parameter block!)
    step_state: *StepState = undefined,

    // Kernels (light 128-GRF + heavy 256-GRF)
    k_embed: ze.ZeKernelHandle = undefined,
    k_armix: ze.ZeKernelHandle = undefined,
    k_armix_multi: ze.ZeKernelHandle = undefined,
    k_ctrl_cat: ze.ZeKernelHandle = undefined,
    k_ctrl_app: ze.ZeKernelHandle = undefined,
    k_ctrl_app_pre: ze.ZeKernelHandle = undefined,
    k_rms: ze.ZeKernelHandle = undefined,
    k_add: ze.ZeKernelHandle = undefined,
    k_sc_dec: ze.ZeKernelHandle = undefined,
    k_sc_pre: ze.ZeKernelHandle = undefined,
    k_sc_res: ze.ZeKernelHandle = undefined,
    k_qr: ze.ZeKernelHandle = undefined,
    k_qr_wht: ze.ZeKernelHandle = undefined,
    k_compute_dc_mean: ze.ZeKernelHandle = undefined,
    k_kv_store: ze.ZeKernelHandle = undefined,
    k_kv_store_wht4: ze.ZeKernelHandle = undefined,
    k_kv_store_wht6: ze.ZeKernelHandle = undefined,
    k_kv_store_summarize_wht6: ze.ZeKernelHandle = undefined,
    k_attn_dec: ze.ZeKernelHandle = undefined,
    k_attn_gqa: ze.ZeKernelHandle = undefined,
    k_attn_gqa_wht4: ze.ZeKernelHandle = undefined,
    k_attn_gqa_wht6: ze.ZeKernelHandle = undefined,
    k_attn_gqa_wht6_sparse: ze.ZeKernelHandle = undefined,
    k_quest_select_wht6: ze.ZeKernelHandle = undefined,
    k_attn_swa: ze.ZeKernelHandle = undefined,
    k_attn_gqa_sparse: ze.ZeKernelHandle = undefined,
    k_quest_map: ze.ZeKernelHandle = undefined,
    k_quest_select: ze.ZeKernelHandle = undefined,
    k_kv_bounds_update: ze.ZeKernelHandle = undefined,
    k_steer_l17: ze.ZeKernelHandle = undefined,
    d_k_dc_mean: [*]u8 = undefined,
    dc_mean_calibrated: bool = false,
    calibrating_dc_mean: bool = false,
    d_think_steer_l17: [*]u8 = undefined,
    think_steer_scale: f32 = 0.0,
    think_end_msg_id: i32 = 0,
    think_text_id: i32 = 0,
    think_tool_json_id: i32 = 0,
    think_tool_text_id: i32 = 0,
    kv_bounds: ?[*]u8 = null,
    kv_bounds_verified_blk: [mdl.GLOBAL_KV_LAYERS]usize = @splat(0),
    b_page_scores: ?[*]u8 = null,
    b_selected_blocks: ?[*]u8 = null,
    b_ret_mask: ?[*]u8 = null,
    /// Global KV precision mode. SWA always uses FP8.
    kv_mode: KvMode = DEFAULT_KV_MODE,
    kvq_cache: ?kvq_runtime.Runtime = null,
    kvq_graph_key: u32 = 0,
    /// Sparse WHT-2bit-sketch + background centroid Global attention (kv_mode == .wht4, kv_len > 9216).
    sparse_kv: bool = false,
    /// Keep inter-pass loop routing glue (ctrl_down, ctrl_apply, wsink, wk_dyn, wv_dyn) in exact FP32
    /// during prefill so end-of-Pass-0/1 activation spikes are never clipped by FP16 XMX casting.
    fp32_routing_glue: bool = true,
    /// Diagnostic-only: run exact FP32-activation reference for q8p/q8_0/q6_k/iq3_xxs (Phase 3 audit).
    audit_f32act_dense: bool = false,
    k_attn_merge: ze.ZeKernelHandle = undefined,
    k_attn_merge_wht: ze.ZeKernelHandle = undefined,
    k_attn_merge_wht6: ze.ZeKernelHandle = undefined,
    decode_partials: [*]u8 = undefined,
    split_decode: bool = false,
    graph_parts: u32 = 0,
    graphs_legacy_full44: bool = false,
    active_parts: u32 = 0,
    graphs_split_decode: bool = false,
    k_router: ze.ZeKernelHandle = undefined,
    k_moe_red: ze.ZeKernelHandle = undefined,
    k_moe_scat: ze.ZeKernelHandle = undefined,
    k_softcap: ze.ZeKernelHandle = undefined,
    k_topk128: ze.ZeKernelHandle = undefined,
    k_loopcd: ze.ZeKernelHandle = undefined,
    k_loopcd_snap: ze.ZeKernelHandle = undefined,
    k_f32_f16: ze.ZeKernelHandle = undefined,
    k_unpack_kv: ze.ZeKernelHandle = undefined,

    k_quant: ze.ZeKernelHandle = undefined,
    k_rms_quant: ze.ZeKernelHandle = undefined,
    k_lin_f32: ze.ZeKernelHandle = undefined,
    k_lin_bf16: ze.ZeKernelHandle = undefined,
    k_lin_f16: ze.ZeKernelHandle = undefined,
    k_lin_f32_sn: ze.ZeKernelHandle = undefined,
    k_lin_bf16_sn: ze.ZeKernelHandle = undefined,
    k_ref_f32act: ze.ZeKernelHandle = undefined,
    k_lin_q4k_m1: ze.ZeKernelHandle = undefined,
    k_lin_q5k_m1: ze.ZeKernelHandle = undefined,
    k_lin_q5k_head: ze.ZeKernelHandle = undefined,
    k_lin_q5k_head_m4: ze.ZeKernelHandle = undefined,
    k_lin_q6k_m1: ze.ZeKernelHandle = undefined,
    k_lin_q8_0_m1: ze.ZeKernelHandle = undefined,
    k_lin_q8_0_m8: ze.ZeKernelHandle = undefined,
    k_lin_iq4xs_m1: ze.ZeKernelHandle = undefined,
    k_lin_iq3xxs: ze.ZeKernelHandle = undefined,
    k_deq_f16: ze.ZeKernelHandle = undefined,
    k_deq_iq3xxs_f16: ze.ZeKernelHandle = undefined,
    k_lin_qk_m2: ze.ZeKernelHandle = undefined,
    k_lin_qk_m4: ze.ZeKernelHandle = undefined,
    k_lin_qk_m8: ze.ZeKernelHandle = undefined,
    k_lin_qk_m12: ze.ZeKernelHandle = undefined,
    k_lin_attn: [4]ze.ZeKernelHandle = undefined,
    k_lin_dp4a: ze.ZeKernelHandle = undefined,
    k_unemb128: ze.ZeKernelHandle = undefined,
    k_unemb128_iq4xs: ze.ZeKernelHandle = undefined,
    k_lin_iq4xs_head: ze.ZeKernelHandle = undefined,
    k_lin_iq4xs_head_m4: ze.ZeKernelHandle = undefined,
    k_lin_iq4xs_head_m12: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq3s: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq3xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq2xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq2xs: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq2s: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq1s: ze.ZeKernelHandle = undefined,
    k_moe_gu_iq1m: ze.ZeKernelHandle = undefined,
    k_moe_dn_iq4nl: ze.ZeKernelHandle = undefined,
    k_moe_dn_q2_0: ze.ZeKernelHandle = undefined,
    k_moe_dn_nvfp4: ze.ZeKernelHandle = undefined,
    k_moe_plan: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq3s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq3xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq2xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq2xs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq3xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq2xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq2xs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq1s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq1m: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_zeink_iq2s: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_zeink_q2: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_zeink_iq4: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_zeink_nvfp4: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq2s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq1s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp_iq1m: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_iq4nl: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_q2_0: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp_nvfp4: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq3s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq3xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq2xxs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq2xs: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq2s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq1s: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp2_iq1m: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp2_iq4nl: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp2_q2_0: ze.ZeKernelHandle = undefined,
    k_moe_gu_grp: ze.ZeKernelHandle = undefined,
    k_moe_dn_grp: ze.ZeKernelHandle = undefined,
    k_moe_gu_sub: ze.ZeKernelHandle = undefined,
    k_moe_dn_sub: ze.ZeKernelHandle = undefined,
    k_xmx_f16: ze.ZeKernelHandle = undefined,
    k_xmx_f16_n64: ze.ZeKernelHandle = undefined,
    k_xmx_ctrl_app: ze.ZeKernelHandle = undefined,
    k_xmx_gemm: ze.ZeKernelHandle = undefined,
    k_xmx_fa: ze.ZeKernelHandle = undefined,
    k_xmx_paged_fa: ze.ZeKernelHandle = undefined,
    k_xmx_paged_wht4_fa: ze.ZeKernelHandle = undefined,
    k_xmx_paged_wht6_fa: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq3s: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq3xxs: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq2xxs: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq2xs: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq2s: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq1s: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_iq1m: ze.ZeKernelHandle = undefined,
    k_xmx_moe_dn_iq4nl: ze.ZeKernelHandle = undefined,
    k_xmx_moe_dn_q2_0: ze.ZeKernelHandle = undefined,
    k_xmx_moe_dn_nvfp4: ze.ZeKernelHandle = undefined,
    k_xmx_moe_gu_bm32: [6]ze.ZeKernelHandle = undefined,
    k_xmx_moe_dn_bm32: [2]ze.ZeKernelHandle = undefined,
    k_xmx_q8p_m8: ze.ZeKernelHandle = undefined,
    k_xmx_q8p_m12: ze.ZeKernelHandle = undefined,
    k_xmx_q8p_bm32: ze.ZeKernelHandle = undefined,
    k_xmx_q8_m8: ze.ZeKernelHandle = undefined,
    k_xmx_q8_m12: ze.ZeKernelHandle = undefined,
    k_xmx_q4k_m8: ze.ZeKernelHandle = undefined,
    k_xmx_q4k_m12: ze.ZeKernelHandle = undefined,
    k_xmx_q5k_m8: ze.ZeKernelHandle = undefined,
    k_xmx_q5k_m12: ze.ZeKernelHandle = undefined,
    k_xmx_q6k_m8: ze.ZeKernelHandle = undefined,
    k_xmx_q6k_m12: ze.ZeKernelHandle = undefined,
    k_xmx_iq4xs_m8: ze.ZeKernelHandle = undefined,
    k_xmx_iq4xs_m12: ze.ZeKernelHandle = undefined,
    k_xmx_iq3xxs_m8: ze.ZeKernelHandle = undefined,
    k_xmx_iq3xxs_m12: ze.ZeKernelHandle = undefined,
    k_xmx_attn_qkvg_q8p_m8: ze.ZeKernelHandle = undefined,
    k_xmx_attn_qkvg_q8p_m12: ze.ZeKernelHandle = undefined,

    // 40 SWA 1024-token FP8 KV rings (85.0 MiB pinned Tier 1)
    swa_kv: [mdl.N_VISITS]?[*]u8 = @splat(null),
    staged_swa_kv: [*]u8 = undefined,

    // Global FP8 KV uses available elastic VRAM below 32K and pinned host pages for spill.
    kv_pages_allocated: [8]usize = @splat(0),
    kv_page_is_vram: [8][MAX_KV_PAGES_PER_LAYER]bool = @splat(@splat(false)),
    kv_page_elastic_idx: [8][MAX_KV_PAGES_PER_LAYER]u16 = @splat(@splat(0)),
    kv_tail_pages_used: usize = 0,
    prefill_kv_pages: *[8][MAX_KV_PAGES_PER_LAYER]u64 = undefined,
    decode_kv_pages: *[8][MAX_KV_PAGES_PER_LAYER]u64 = undefined,
    decode_kv_stage: ?mdl.Model.ContigElasticRun = null,
    decode_kv_active_pages: usize = 0,
    hot_experts: std.ArrayList(HotExpert) = .empty,
    hot_expert_pages: std.ArrayList(usize) = .empty,
    hot_expert_uses: [mdl.N_PHYS][mdl.N_EXP]u16 = @splat(@splat(0)),
    hot_expert_tick: u64 = 0,
    hot_expert_hits: u64 = 0,
    hot_expert_misses: u64 = 0,
    committed_tree_rows: [MAX_DECODE_M]u8 = undefined,
    committed_tree_len: usize = 0,

    // ShortConv4 histories [48] + verify rings [48] (O(1) rollback!)
    sc_hist_k: [mdl.N_VISITS][*]u8 = undefined,
    sc_hist_v: [mdl.N_VISITS][*]u8 = undefined,
    sc_hist_attn: [mdl.N_VISITS][*]u8 = undefined,
    sc_hist_mlp: [mdl.N_VISITS][*]u8 = undefined,
    sc_ring_k: [mdl.N_VISITS][*]u8 = undefined,
    sc_ring_v: [mdl.N_VISITS][*]u8 = undefined,
    sc_ring_attn: [mdl.N_VISITS][*]u8 = undefined,
    sc_ring_mlp: [mdl.N_VISITS][*]u8 = undefined,

    b_taps4: [*]u8 = undefined, // [4 * MAX_PREFILL_M * H]

    // Activation scratch buffers (MAX_PREFILL_M = 1024, borrowed from the Elastic Pool during prefill)
    b_is_img: [*]u8 = undefined,
    b_img_emb: [*]u8 = undefined,
    b_cur: [*]u8 = undefined,
    b_res: [*]u8 = undefined,
    b_blocks: [*]u8 = undefined, // [6 * MAX_PREFILL_M * H]
    b_prelude: [*]u8 = undefined,
    b_bank_blk: [*]u8 = undefined, // [2 * MAX_PREFILL_M * H]
    b_bank_out: [*]u8 = undefined,
    b_msgs: [*]u8 = undefined, // [4 * MAX_PREFILL_M * H]
    b_in3: [*]u8 = undefined, // [3 * MAX_PREFILL_M * H]
    b_cat: [*]u8 = undefined, // [MAX_PREFILL_M * 2 * H]
    b_ctrl_gate: [*]u8 = undefined, // [MAX_PREFILL_M * 64]
    b_q: [*]u8 = undefined,
    b_k_raw: [*]u8 = undefined,
    b_v_raw: [*]u8 = undefined,
    b_k: [*]u8 = undefined,
    b_v: [*]u8 = undefined,
    b_r: [*]u8 = undefined,
    b_kd_taps: [*]u8 = undefined,
    b_vd_taps: [*]u8 = undefined,
    b_sinks: [*]u8 = undefined,
    b_gate_attn: [*]u8 = undefined,
    b_attn_out: [*]u8 = undefined,
    b_wo_raw: [*]u8 = undefined,
    b_wo: [*]u8 = undefined,
    b_mlp_in: [*]u8 = undefined,
    b_r_logits: [*]u8 = undefined,
    b_topk_idx: [*]u8 = undefined,
    b_topk_w: [*]u8 = undefined,
    b_k_topk: [*]u8 = undefined,
    b_xq: [*]u8 = undefined, // [MAX_PREFILL_M * 72 * 40]
    b_hq: [*]u8 = undefined, // [MAX_PREFILL_M * 8 * 36 * 40]
    b_moe_h: [*]u8 = undefined,
    b_moe_yp: [*]u8 = undefined,
    b_moe_raw: [*]u8 = undefined,
    b_moe_out: [*]u8 = undefined,
    b_h_out: [*]u8 = undefined,
    b_h_norm: [*]u8 = undefined,
    b_h1_snap: [*]u8 = undefined, // LoopCD pass-1 snapshot [MAX_DECODE_M * H]
    b_h1_blocks: [*]u8 = undefined, // LoopCD pass-1 blocks [4 * MAX_DECODE_M * H]
    b_h1_norm: [*]u8 = undefined, // LoopCD pass-1 normed [MAX_DECODE_M * H]
    b_logits: [*]u8 = undefined, // [MAX_DECODE_M * VOCAB_UNPAD]
    b_cand_val: [*]u8 = undefined, // [MAX_DECODE_M * 128]
    b_cand_idx: [*]u8 = undefined, // [MAX_DECODE_M * 128]
    b_cand_fin: [*]u8 = undefined, // [MAX_DECODE_M]
    b_z1_val: [*]u8 = undefined, // [MAX_DECODE_M * 128]

    // Hybrid CPU+GPU ONCE staging buffers (in Tier 1 VRAM & pinned Host-USM)
    h_mlp_in: [*]f32 = undefined,
    h_topk_idx: [*]i32 = undefined,
    h_topk_w: [*]f32 = undefined,
    h_y_cpu: [*]f32 = undefined,
    h_cpu_pids: [*]i32 = undefined,
    h_gpu_pids: [*]i32 = undefined,
    h_gpu_slots: [*]i32 = undefined,
    h_u_exp: [*]i32 = undefined,
    h_stage_dn_scale: [*]f32 = undefined,
    h_u_off: [*]i32 = undefined,
    h_u_cnt: [*]i32 = undefined,
    h_sorted_pids: [*]i32 = undefined,
    h_n_uniq: [*]i32 = undefined,
    h_top_val: [*]f32 = undefined,
    h_top_idx: [*]i32 = undefined,
    h_top_fin: [*]u8 = undefined,
    d_y_cpu: [*]u8 = undefined,
    d_cpu_pids: [*]u8 = undefined,
    d_gpu_pids: [*]u8 = undefined,
    d_gpu_slots: [*]u8 = undefined,
    d_stage_gu: [*]u8 = undefined, // holds up to 24 staged GPU experts for hybrid ONCE (~60 MiB)
    d_stage_dn: [*]u8 = undefined, // holds up to 24 staged GPU experts (~45 MiB)
    stage_max_exps: usize = 24,

    // On-GPU MoE expert grouping buffers (zero host sync, Torque-graph safe!)
    b_u_exp: [*]u8 = undefined,
    b_u_off: [*]u8 = undefined,
    b_u_cnt: [*]u8 = undefined,
    b_sorted_pids: [*]u8 = undefined,
    b_n_uniq: [*]u8 = undefined,
    b_stage_dn_scale: [*]u8 = undefined,

    // Extra OOO parallel scratch slots for concurrent Q/K/V controllers & quant_x (< 0.6 MiB total!)
    b_cat_k: [*]u8 = undefined,
    b_cat_v: [*]u8 = undefined,
    b_cg_k: [*]u8 = undefined,
    b_cg_v: [*]u8 = undefined,
    b_xq_k: [*]u8 = undefined,
    b_xq_v: [*]u8 = undefined,

    // Ephemeral Prefill / Vision XMX FP16 scratch (0 MiB permanent Tier 1! Bound dynamically from Elastic Arena!)
    d_q_f16: [*]u8 = undefined,
    d_k_f16: [*]u8 = undefined,
    d_v_f16: [*]u8 = undefined,
    d_w_f16: [*]u8 = undefined,
    d_a_f16: [*]u8 = undefined,
    xmx_max_m: usize = 0,
    xmx_max_wk: usize = 4096 * 4096,

    // Permanent decode activation snapshot vs Ephemeral M=1024 Prefill Elastic Arena
    dec_bufs: ActBufs = .{},
    cur_block_stride: usize = MAX_DECODE_M * mdl.H,
    max_gu_eb: usize = 0,
    max_dn_eb: usize = 0,
    prefill_arena_run: ?mdl.Model.ContigElasticRun = null,
    prefill_kv_capacity: usize = 0,
    prefill_arena_m: usize = 0,
    prestaged_cold_ip: ?usize = null,
    prestage_list: ?ze.ZeCommandListHandle = null,
    prestage_gpu_wait: bool = false,
    coda_pipeline_enabled: bool = false,
    coda_copy_lists: [mdl.N_PHYS - mdl.CORE_END][2]?ze.ZeCommandListHandle = @splat(@splat(null)),
    retired_coda_copies: std.ArrayList(ze.ZeCommandListHandle) = .empty,
    coda_staged_layers: [2]?usize = @splat(null),
    coda_prediction: ?struct { layer: usize, experts: [4]u16 } = null,
    prestaged_decode_experts: ?[4]u16 = null,
    graphs_once_gen: u64 = 0,

    // Out-of-Order Torque closed command lists:
    // - merged_graphs[m]: 48 visits when fully resident, otherwise 44.
    // - prelude_graphs[m] + core_graphs[m]: OOO fallback when L18..19 get evicted at >60K context!
    merged_graphs: [MAX_DECODE_M + 1]?ze.ZeCommandListHandle = @splat(null),
    prelude_graphs: [MAX_DECODE_M + 1]?ze.ZeCommandListHandle = @splat(null),
    core_graphs: [MAX_DECODE_M + 1]?ze.ZeCommandListHandle = @splat(null),
    rollback_graphs: [MAX_DECODE_M]?ze.ZeCommandListHandle = @splat(null),
    torque_enabled: bool = true,
    routing_mode: RoutingMode = .exact,
    /// Turbo Fast: per-token cumulative-mass (tau) MoE pruning across all 48
    /// visits; renormalized, M=1==M=8 deterministic. Forced off in exact mode.
    turbo_fast: bool = true,
    cur_seq_len: usize = 0,
    fast_prefill: bool = true,
    bm32_prefill: bool = false,
    prompt_state: ?[]u8 = null,
    prompt_state_seq_len: usize = 0,
    cold_split_mode: u8 = 3, // 0=100%CPU, 1=75%CPU/25%GPU, 2=50%CPU/50%GPU, 3=100%GPU Ping-Pong DMA!
    /// Spilled Host-USM KV pages are staged in small batches borrowed from
    /// spare Elastic pages for the lifetime of a prefill arena, then returned.
    /// No permanent 435 MiB staging slab: that VRAM now holds FP8 Global KV.
    prefill_kv_stage_run: ?mdl.Model.ContigElasticRun = null,
    prefill_trace: bool = false,
    prof_io: ?std.Io = null,
    prof_cold_pre_ns: i96 = 0,
    prof_cold_dma_ns: i96 = 0,
    prof_dma_wait_ns: i96 = 0,
    prof_full44: ?*Full44Timestamps = null,
    prof_cold_cpu_ns: i96 = 0,
    prof_cold_gpu_ns: i96 = 0,
    prof_cold_calls: usize = 0,
    prof_cold_cpu_exps: usize = 0,
    prof_cold_gpu_exps: usize = 0,
    prof_prefill: ?*PrefillTimestamps = null,
    verify_audit: ?*VerifyAudit = null,
    merged_captures: usize = 0,
    merged_replays: usize = 0,
    legacy_full44_profile: bool = false,
    prof_prefill_ticks: [3]u64 = @splat(0),
    prof_prestage_ticks: u64 = 0,
    prof_prestage_visits: [2]u64 = @splat(0),
    prof_prestage_wait_ns: i96 = 0,
    prof_prestage_hits: usize = 0,
    dflash_kernels: [7]?ze.ZeKernelHandle = @splat(null),
    k_dflash_xmx: ?ze.ZeKernelHandle = null,
    k_dflash_head: ?ze.ZeKernelHandle = null,
    k_dflash_head_iq4xs: ?ze.ZeKernelHandle = null,
    k_dflash_add_rms: ?ze.ZeKernelHandle = null,
    dflash_graph: ?ze.ZeCommandListHandle = null,
    dflash_kv: ?[*]u8 = null,
    dflash_context_start: usize = 0,
    dflash_context_end: usize = 0,
    dflash_checkpoint: [2]usize = .{ 0, 0 },

    const dflash_kv_plane_bytes = mdl.DFLASH_KV_SLOTS * mdl.NKV * mdl.HD;
    const dflash_kv_bytes = 2 * mdl.DFLASH_LAYERS * dflash_kv_plane_bytes;
    const DflashKernel = enum { pack, store, rope, attention, conv, swiglu, top16 };

    pub fn init(
        alloc: std.mem.Allocator,
        driver: *ze.ZeDriver,
        pool: *mp.MemPool,
        model: *mdl.Model,
        cpu: *cpu_pool.CpuMoePool,
    ) !Engine {
        var self = Engine{
            .alloc = alloc,
            .driver = driver,
            .pool = pool,
            .model = model,
            .cpu = cpu,
        };
        errdefer self.deinit();

        try self.loadKernels();
        self.decode_partials = try self.allocDev(decode_partials_bytes);

        const st_raw = try pool.allocHostPinned(@sizeOf(StepState), 64);
        self.step_state = @ptrCast(@alignCast(st_raw));
        self.step_state.* = .{};

        try self.allocBuffers();
        if (model.dflash != null) {
            self.dflash_kv = try self.allocDev(dflash_kv_bytes);
            const names = [_][*:0]const u8{
                "dflash_pack_taps_sg16",      "dflash_ctx_kv_store_fp8_sg16", "dflash_qk_rope_sg16",
                "dflash_block_attn_fp8_sg16", "dflash_conv_sg16",             "dflash_swiglu_sg16",
                "dflash_top16_sg16",
            };
            for (&self.dflash_kernels, names) |*kernel, name| {
                kernel.* = try driver.createKernel(driver.mod_light.?, name);
            }
            self.k_dflash_xmx = try driver.createKernel(driver.mod_xmx.?, "dflash_q8_m8_xmx_sg16");
            self.k_dflash_head = try driver.createKernel(driver.mod_xmx.?, "dflash_q5_head_xmx_sg16");
            self.k_dflash_head_iq4xs = try driver.createKernel(driver.mod_xmx.?, "dflash_iq4xs_head_xmx_sg16");
            self.k_dflash_add_rms = try driver.createKernel(driver.mod_dp4a.?, "dflash_add_rms_quant_sg16");
        }
        try self.resetState();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.clearDecodeElastic();
        self.hot_experts.deinit(self.alloc);
        self.hot_expert_pages.deinit(self.alloc);
        if (self.prefill_kv_stage_run) |run| {
            self.model.releaseContiguousElasticPages(run.start, run.count);
            self.prefill_kv_stage_run = null;
        }
        if (self.dflash_graph) |cl| _ = self.driver.f.zeCommandListDestroy(cl);
        for (self.dflash_kernels) |kernel| {
            if (kernel) |k| self.driver.destroyKernel(k);
        }
        if (self.k_dflash_xmx) |k| self.driver.destroyKernel(k);
        if (self.k_dflash_head) |k| self.driver.destroyKernel(k);
        if (self.k_dflash_head_iq4xs) |k| self.driver.destroyKernel(k);
        if (self.k_dflash_add_rms) |k| self.driver.destroyKernel(k);
        if (self.prompt_state) |snapshot| self.pool.freeHostPinned(snapshot.ptr, snapshot.len);
        self.exitPrefillArena(false);
        self.retired_coda_copies.deinit(self.alloc);
        for (0..MAX_DECODE_M + 1) |m| {
            if (self.merged_graphs[m]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.merged_graphs[m] = null;
            }
            if (self.prelude_graphs[m]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.prelude_graphs[m] = null;
            }
            if (self.core_graphs[m]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.core_graphs[m] = null;
            }
        }
        for (0..MAX_DECODE_M) |r| {
            if (self.rollback_graphs[r]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.rollback_graphs[r] = null;
            }
        }
        // Release any Global KV elastic pages
        if (self.kvq_cache) |*cache| cache.deinit();
        for (0..8) |g| {
            for (0..self.kv_pages_allocated[g]) |p| {
                if (self.kv_page_is_vram[g][p]) {
                    self.pool.releaseElasticPage(self.kv_page_elastic_idx[g][p]);
                } else {
                    const host_page: [*]u8 = @ptrFromInt(self.step_state.kv_page_ptrs[g][p]);
                    self.pool.freeHostPinned(host_page, mp.ELASTIC_PAGE_BYTES);
                }
            }
        }
        self.pool.freeHostPinned(@ptrCast(self.step_state), @sizeOf(StepState));
        self.pool.freeHostPinned(@ptrCast(self.h_mlp_in), MAX_DECODE_M * mdl.H * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_topk_idx), MAX_PREFILL_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_topk_w), MAX_DECODE_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_y_cpu), MAX_DECODE_M * 8 * mdl.H * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_cpu_pids), MAX_DECODE_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_gpu_pids), MAX_DECODE_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_gpu_slots), MAX_DECODE_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_u_exp), 2 * mdl.N_EXP * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_stage_dn_scale), 2 * mdl.N_EXP * 4);
        self.pool.freeHostPinned(@ptrCast(self.prefill_kv_pages), @sizeOf(@TypeOf(self.prefill_kv_pages.*)));
        self.pool.freeHostPinned(@ptrCast(self.decode_kv_pages), @sizeOf(@TypeOf(self.decode_kv_pages.*)));
        self.pool.freeHostPinned(@ptrCast(self.h_u_off), 2 * mdl.N_EXP * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_u_cnt), 2 * mdl.N_EXP * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_sorted_pids), 2 * MAX_PREFILL_M * 8 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_n_uniq), 64);
        self.pool.freeHostPinned(@ptrCast(self.h_top_val), MAX_DECODE_M * 128 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_top_idx), MAX_DECODE_M * 128 * 4);
        self.pool.freeHostPinned(@ptrCast(self.h_top_fin), 64);

        for (self.dev_allocs.items) |rec| self.pool.freeDevice(rec.ptr, rec.bytes);
        self.dev_allocs.deinit(self.alloc);

        const ks = [_]ze.ZeKernelHandle{
            self.k_embed,             self.k_armix,              self.k_armix_multi,        self.k_ctrl_cat,           self.k_ctrl_app,
            self.k_ctrl_app_pre,      self.k_rms,                self.k_add,                self.k_sc_dec,             self.k_sc_pre,
            self.k_sc_res,            self.k_qr,                 self.k_qr_wht,             self.k_compute_dc_mean,    self.k_kv_store,
            self.k_kv_store_wht4,     self.k_attn_dec,           self.k_attn_gqa,           self.k_attn_gqa_wht4,      self.k_attn_swa,
            self.k_attn_gqa_sparse,   self.k_quest_select,       self.k_kv_bounds_update,   self.k_steer_l17,          self.k_attn_merge,
            self.k_attn_merge_wht,    self.k_router,             self.k_moe_red,            self.k_moe_scat,           self.k_softcap,
            self.k_topk128,           self.k_loopcd,             self.k_loopcd_snap,        self.k_f32_f16,            self.k_unpack_kv,
            self.k_quant,             self.k_rms_quant,          self.k_lin_f32,            self.k_lin_bf16,           self.k_lin_f16,
            self.k_lin_f32_sn,        self.k_lin_bf16_sn,        self.k_ref_f32act,         self.k_lin_q4k_m1,         self.k_lin_q5k_m1,
            self.k_lin_q5k_head,      self.k_lin_q5k_head_m4,    self.k_lin_q6k_m1,         self.k_lin_q8_0_m1,        self.k_lin_q8_0_m8,
            self.k_lin_iq4xs_m1,      self.k_deq_f16,            self.k_lin_qk_m2,          self.k_lin_qk_m4,          self.k_lin_qk_m8,
            self.k_lin_qk_m12,        self.k_lin_dp4a,           self.k_unemb128,           self.k_unemb128_iq4xs,     self.k_lin_iq4xs_head,
            self.k_lin_iq4xs_head_m4, self.k_lin_iq4xs_head_m12, self.k_moe_gu_iq3s,        self.k_moe_gu_iq3xxs,      self.k_moe_gu_iq2xxs,
            self.k_moe_gu_iq2xs,      self.k_moe_gu_iq2s,        self.k_moe_gu_iq1s,        self.k_moe_gu_iq1m,        self.k_moe_dn_iq4nl,
            self.k_moe_dn_q2_0,       self.k_moe_plan,           self.k_moe_gu_grp_iq3s,    self.k_moe_gu_grp_iq3xxs,  self.k_moe_gu_grp_iq2xxs,
            self.k_moe_gu_grp_iq2xs,  self.k_moe_gu_grp_iq2s,    self.k_moe_gu_grp_iq1s,    self.k_moe_gu_grp_iq1m,    self.k_moe_dn_grp_iq4nl,
            self.k_moe_dn_grp_q2_0,   self.k_moe_gu_grp2_iq3s,   self.k_moe_gu_grp2_iq3xxs, self.k_moe_gu_grp2_iq2xxs, self.k_moe_gu_grp2_iq2xs,
            self.k_moe_gu_grp2_iq2s,  self.k_moe_gu_grp2_iq1s,   self.k_moe_gu_grp2_iq1m,   self.k_moe_dn_grp2_iq4nl,  self.k_moe_dn_grp2_q2_0,
            self.k_moe_gu_grp,        self.k_moe_dn_grp,         self.k_moe_gu_sub,         self.k_moe_dn_sub,         self.k_xmx_f16,
            self.k_xmx_f16_n64,       self.k_xmx_ctrl_app,       self.k_xmx_gemm,           self.k_xmx_fa,             self.k_xmx_paged_fa,
            self.k_xmx_paged_wht4_fa, self.k_xmx_moe_gu_iq3s,    self.k_xmx_moe_gu_iq3xxs,  self.k_xmx_moe_gu_iq2xxs,  self.k_xmx_moe_gu_iq2xs,
            self.k_xmx_moe_gu_iq2s,   self.k_xmx_moe_gu_iq1s,    self.k_xmx_moe_gu_iq1m,    self.k_xmx_moe_dn_iq4nl,   self.k_xmx_moe_dn_q2_0,

            self.k_kv_store_wht6,     self.k_attn_gqa_wht6,      self.k_xmx_paged_wht6_fa,  self.k_attn_merge_wht6,
        };
        for (ks) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq3xxs);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq2xxs);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq2xs);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq1s);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq1m);
        self.driver.destroyKernel(self.k_moe_gu_grp_zeink_iq2s);
        self.driver.destroyKernel(self.k_moe_dn_grp_zeink_q2);
        self.driver.destroyKernel(self.k_moe_dn_grp_zeink_iq4);
        self.driver.destroyKernel(self.k_moe_dn_grp_zeink_nvfp4);
        self.driver.destroyKernel(self.k_quest_map);
        self.driver.destroyKernel(self.k_kv_store_summarize_wht6);
        self.driver.destroyKernel(self.k_quest_select_wht6);
        self.driver.destroyKernel(self.k_attn_gqa_wht6_sparse);
        self.driver.destroyKernel(self.k_lin_iq3xxs);
        self.driver.destroyKernel(self.k_deq_iq3xxs_f16);
        self.driver.destroyKernel(self.k_moe_dn_nvfp4);
        self.driver.destroyKernel(self.k_moe_dn_grp_nvfp4);
        self.driver.destroyKernel(self.k_xmx_moe_dn_nvfp4);
        self.driver.destroyKernel(self.k_xmx_q8p_m8);
        self.driver.destroyKernel(self.k_xmx_q8p_m12);
        self.driver.destroyKernel(self.k_xmx_q8p_bm32);
        for (self.k_xmx_moe_gu_bm32) |k| self.driver.destroyKernel(k);
        for (self.k_xmx_moe_dn_bm32) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.k_xmx_q8_m8);
        self.driver.destroyKernel(self.k_xmx_q8_m12);
        self.driver.destroyKernel(self.k_xmx_q4k_m8);
        self.driver.destroyKernel(self.k_xmx_q4k_m12);
        self.driver.destroyKernel(self.k_xmx_q5k_m8);
        self.driver.destroyKernel(self.k_xmx_q5k_m12);
        self.driver.destroyKernel(self.k_xmx_q6k_m8);
        self.driver.destroyKernel(self.k_xmx_q6k_m12);
        self.driver.destroyKernel(self.k_xmx_iq4xs_m8);
        self.driver.destroyKernel(self.k_xmx_iq4xs_m12);
        self.driver.destroyKernel(self.k_xmx_iq3xxs_m8);
        self.driver.destroyKernel(self.k_xmx_iq3xxs_m12);
        self.driver.destroyKernel(self.k_xmx_attn_qkvg_q8p_m8);
        self.driver.destroyKernel(self.k_xmx_attn_qkvg_q8p_m12);
        for (self.k_lin_attn) |k| self.driver.destroyKernel(k);
    }

    fn allocDev(self: *Engine, bytes: usize) ![*]u8 {
        const p = try self.pool.allocDevice(bytes, 64);
        errdefer self.pool.freeDevice(p, bytes);
        try self.dev_allocs.append(self.alloc, .{ .ptr = p, .bytes = bytes });
        return p;
    }

    fn loadKernels(self: *Engine) !void {
        const ml = self.driver.mod_light.?;
        const md = self.driver.mod_dp4a.?;
        const mx = self.driver.mod_xmx.?;
        self.k_embed = try self.driver.createKernel(ml, if (self.model.embed_type == .iq4_xs) "embed_rms_iq4xs_sg16" else "embed_rms_sg16");
        self.k_armix = try self.driver.createKernel(ml, "attn_res_mix_sg16");
        self.k_armix_multi = try self.driver.createKernel(ml, "attn_res_mix_multi_sg16");
        self.k_ctrl_cat = try self.driver.createKernel(ml, "ctrl_cat_rms_sg16");
        self.k_ctrl_app = try self.driver.createKernel(ml, "ctrl_apply_sg16");
        self.k_ctrl_app_pre = try self.driver.createKernel(ml, "ctrl_apply_prefill_sg16");
        self.k_rms = try self.driver.createKernel(ml, "rms_norm_sg16");
        self.k_add = try self.driver.createKernel(ml, "add_f32_sg16");
        self.k_sc_dec = try self.driver.createKernel(ml, "sconv4_decode_sg16");
        self.k_sc_pre = try self.driver.createKernel(ml, "sconv4_contig_prefill_sg16");
        self.k_sc_res = try self.driver.createKernel(ml, "sconv4_restore_ring_sg16");
        self.k_qr = try self.driver.createKernel(ml, "qr_clip_tau_sg16");
        self.k_qr_wht = try self.driver.createKernel(ml, "qr_clip_tau_wht_sg16");
        self.k_compute_dc_mean = try self.driver.createKernel(ml, "compute_k_dc_mean_sg16");
        self.k_kv_store = try self.driver.createKernel(ml, "kv_store_fp8_paged_sg16");
        self.k_kv_store_wht4 = try self.driver.createKernel(ml, "kv_store_wht4_paged_sg16");
        self.k_kv_store_wht6 = try self.driver.createKernel(ml, "kv_store_wht6_paged_sg16");
        self.k_kv_store_summarize_wht6 = try self.driver.createKernel(ml, "kv_store_summarize_wht6_prefill_sg16");
        self.k_attn_dec = try self.driver.createKernel(ml, "relpos_sink_gqa_fp8_decode_sg16");
        self.k_attn_gqa = try self.driver.createKernel(ml, "relpos_gqa_batched_decode_sg16");
        self.k_attn_gqa_wht4 = try self.driver.createKernel(ml, "relpos_gqa_wht4_decode_sg16");
        self.k_attn_gqa_wht6 = try self.driver.createKernel(ml, "relpos_gqa_wht6_decode_sg16");
        self.k_attn_swa = try self.driver.createKernel(ml, "relpos_swa_batched_decode_sg16");
        self.k_attn_gqa_sparse = try self.driver.createKernel(ml, "relpos_gqa_wht4_sparse_decode_sg16");
        self.k_quest_map = try self.driver.createKernel(ml, "wht2_score_pages_map_sg16");
        self.k_quest_select = try self.driver.createKernel(ml, "wht2_select_top128_sg16");
        self.k_quest_select_wht6 = try self.driver.createKernel(ml, "wht2_select_top256_sg16");
        self.k_attn_gqa_wht6_sparse = try self.driver.createKernel(ml, "relpos_gqa_wht6_sparse_decode_sg16");
        self.k_kv_bounds_update = try self.driver.createKernel(ml, "wht2_summarize_pages_sg16");
        self.k_steer_l17 = try self.driver.createKernel(ml, "steer_l17_coda_sg16");
        self.k_attn_merge = try self.driver.createKernel(ml, "relpos_gqa_merge_decode");
        self.k_attn_merge_wht = try self.driver.createKernel(ml, "relpos_gqa_merge_decode_wht");
        self.k_attn_merge_wht6 = try self.driver.createKernel(ml, "relpos_gqa_merge_decode_wht6");
        self.k_router = try self.driver.createKernel(ml, "router_topk8_sg16");
        self.k_moe_red = try self.driver.createKernel(ml, "moe_reduce8_sg16");
        self.k_moe_scat = try self.driver.createKernel(ml, "moe_scatter_cpu_sg16");
        self.k_softcap = try self.driver.createKernel(ml, "softcap_sg16");
        self.k_topk128 = try self.driver.createKernel(ml, "topk128_rows_sg16");
        self.k_loopcd = try self.driver.createKernel(ml, "loopcd_rescore_sg16");
        self.k_loopcd_snap = try self.driver.createKernel(ml, "loopcd_snap_sg16");
        self.k_f32_f16 = try self.driver.createKernel(ml, "f32_to_f16_buf_sg16");
        self.k_unpack_kv = try self.driver.createKernel(ml, "unpack_fp8_kv_to_f16_sg16");

        self.k_quant = try self.driver.createKernel(md, "quant_x_q8_32_sg16");
        self.k_rms_quant = try self.driver.createKernel(md, "rms_quant_q8_32_sg16");
        self.k_lin_f32 = try self.driver.createKernel(md, "linear_f32_sg16");
        self.k_lin_bf16 = try self.driver.createKernel(md, "linear_bf16_sg16");
        self.k_lin_f16 = try self.driver.createKernel(md, "linear_f16_sg16");
        self.k_lin_f32_sn = try self.driver.createKernel(md, "linear_f32_smalln_sg16");
        self.k_lin_bf16_sn = try self.driver.createKernel(md, "linear_bf16_smalln_sg16");
        self.k_ref_f32act = try self.driver.createKernel(md, "ref_f32act_dense_sg16");
        self.k_lin_q4k_m1 = try self.driver.createKernel(md, "linear_q4k_m1_sg16");
        self.k_lin_q5k_m1 = try self.driver.createKernel(md, "linear_q5k_m1_sg16");
        self.k_lin_q5k_head = try self.driver.createKernel(md, "linear_q5k_head_m1_sg16");
        self.k_lin_q5k_head_m4 = try self.driver.createKernel(md, "linear_q5k_head_m4_sg16");
        self.k_lin_q6k_m1 = try self.driver.createKernel(md, "linear_q6k_m1_sg16");
        self.k_lin_q8_0_m1 = try self.driver.createKernel(md, "linear_q8_0_m1_sg16");
        self.k_lin_q8_0_m8 = try self.driver.createKernel(md, "linear_q8_0_m8_sg16");
        self.k_lin_iq4xs_m1 = try self.driver.createKernel(md, "linear_iq4xs_m1_sg16");
        self.k_lin_iq3xxs = try self.driver.createKernel(md, "linear_iq3xxs_sg16");
        self.k_deq_f16 = try self.driver.createKernel(md, "dequant_mat_to_f16_sg16");
        self.k_deq_iq3xxs_f16 = try self.driver.createKernel(md, "dequant_iq3xxs_to_f16_sg16");
        self.k_lin_qk_m2 = try self.driver.createKernel(md, "linear_qk_m2_sg16");
        self.k_lin_qk_m4 = try self.driver.createKernel(md, "linear_qk_m4_sg16");
        self.k_lin_qk_m8 = try self.driver.createKernel(md, "linear_qk_m8_sg16");
        self.k_lin_qk_m12 = try self.driver.createKernel(md, "linear_qk_m12_sg16");
        for (&self.k_lin_attn, [_][:0]const u8{ "linear_attn_m2_sg16", "linear_attn_m4_sg16", "linear_attn_m8_sg16", "linear_attn_m12_sg16" }) |*kernel, name|
            kernel.* = try self.driver.createKernel(md, name);
        self.k_lin_dp4a = try self.driver.createKernel(md, "linear_dp4a_sg16");
        self.k_unemb128 = try self.driver.createKernel(md, "unembed_selected128_q5_k_sg16");
        self.k_unemb128_iq4xs = try self.driver.createKernel(md, "unembed_selected128_iq4_xs_sg16");
        // IQ2_S output head: 2-row/SG16 (M=1) and TM-batched (verify) unembed
        // with fused softcap(30), matching the Q5_K head kernels.
        self.k_lin_iq4xs_head = try self.driver.createKernel(md, "linear_iq4xs_head_m1_sg16");
        self.k_lin_iq4xs_head_m4 = try self.driver.createKernel(md, "linear_iq4xs_head_m4_sg16");
        self.k_lin_iq4xs_head_m12 = try self.driver.createKernel(md, "linear_iq4xs_head_m12_sg16");
        self.k_moe_gu_iq3s = try self.driver.createKernel(md, "moe_gu_iq3s_m1_sg16");
        self.k_moe_gu_iq3xxs = try self.driver.createKernel(md, "moe_gu_iq3xxs_m1_sg16");
        self.k_moe_gu_iq2xxs = try self.driver.createKernel(md, "moe_gu_iq2xxs_m1_sg16");
        self.k_moe_gu_iq2xs = try self.driver.createKernel(md, "moe_gu_iq2xs_m1_sg16");
        self.k_moe_gu_iq2s = try self.driver.createKernel(md, "moe_gu_iq2s_m1_sg16");
        self.k_moe_gu_iq1s = try self.driver.createKernel(md, "moe_gu_iq1s_m1_sg16");
        self.k_moe_gu_iq1m = try self.driver.createKernel(md, "moe_gu_iq1m_m1_sg16");
        self.k_moe_dn_iq4nl = try self.driver.createKernel(md, "moe_dn_iq4nl_m1_sg16");
        self.k_moe_dn_q2_0 = try self.driver.createKernel(md, "moe_dn_q2_0_m1_sg16");
        self.k_moe_dn_nvfp4 = try self.driver.createKernel(md, "moe_dn_nvfp4_m1_sg16");
        self.k_moe_plan = try self.driver.createKernel(md, "moe_plan_sg16");
        self.k_moe_gu_grp_iq3s = try self.driver.createKernel(md, "moe_gu_grp_iq3s_sg16");
        self.k_moe_gu_grp_iq3xxs = try self.driver.createKernel(md, "moe_gu_grp_iq3xxs_sg16");
        self.k_moe_gu_grp_iq2xxs = try self.driver.createKernel(md, "moe_gu_grp_iq2xxs_sg16");
        self.k_moe_gu_grp_iq2xs = try self.driver.createKernel(md, "moe_gu_grp_iq2xs_sg16");
        self.k_moe_gu_grp_zeink_iq3xxs = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq3xxs");
        self.k_moe_gu_grp_zeink_iq2xxs = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq2xxs");
        self.k_moe_gu_grp_zeink_iq2xs = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq2xs");
        self.k_moe_gu_grp_zeink_iq1s = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq1s");
        self.k_moe_gu_grp_zeink_iq1m = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq1m");
        self.k_moe_gu_grp_zeink_iq2s = try self.driver.createKernel(md, "moe_gu_grp_zeink_iq2s");
        self.k_moe_dn_grp_zeink_q2 = try self.driver.createKernel(md, "moe_dn_grp_zeink_q2");
        self.k_moe_dn_grp_zeink_iq4 = try self.driver.createKernel(md, "moe_dn_grp_zeink_iq4");
        self.k_moe_dn_grp_zeink_nvfp4 = try self.driver.createKernel(md, "moe_dn_grp_zeink_nvfp4");
        self.k_moe_gu_grp_iq2s = try self.driver.createKernel(md, "moe_gu_grp_iq2s_sg16");
        self.k_moe_gu_grp_iq1s = try self.driver.createKernel(md, "moe_gu_grp_iq1s_sg16");
        self.k_moe_gu_grp_iq1m = try self.driver.createKernel(md, "moe_gu_grp_iq1m_sg16");
        self.k_moe_dn_grp_iq4nl = try self.driver.createKernel(md, "moe_dn_grp_iq4nl_sg16");
        self.k_moe_dn_grp_q2_0 = try self.driver.createKernel(md, "moe_dn_grp_q2_0_sg16");
        self.k_moe_dn_grp_nvfp4 = try self.driver.createKernel(md, "moe_dn_grp_nvfp4_sg16");
        self.k_moe_gu_grp2_iq3s = try self.driver.createKernel(md, "moe_gu_grp2_iq3s_sg16");
        self.k_moe_gu_grp2_iq3xxs = try self.driver.createKernel(md, "moe_gu_grp2_iq3xxs_sg16");
        self.k_moe_gu_grp2_iq2xxs = try self.driver.createKernel(md, "moe_gu_grp2_iq2xxs_sg16");
        self.k_moe_gu_grp2_iq2xs = try self.driver.createKernel(md, "moe_gu_grp2_iq2xs_sg16");
        self.k_moe_gu_grp2_iq2s = try self.driver.createKernel(md, "moe_gu_grp2_iq2s_sg16");
        self.k_moe_gu_grp2_iq1s = try self.driver.createKernel(md, "moe_gu_grp2_iq1s_sg16");
        self.k_moe_gu_grp2_iq1m = try self.driver.createKernel(md, "moe_gu_grp2_iq1m_sg16");
        self.k_moe_dn_grp2_iq4nl = try self.driver.createKernel(md, "moe_dn_grp2_iq4nl_sg16");
        self.k_moe_dn_grp2_q2_0 = try self.driver.createKernel(md, "moe_dn_grp2_q2_0_sg16");
        self.k_moe_gu_grp = try self.driver.createKernel(md, "moe_gu_situ_grouped_sg16");
        self.k_moe_dn_grp = try self.driver.createKernel(md, "moe_dn_grouped_sg16");
        self.k_moe_gu_sub = try self.driver.createKernel(md, "moe_gu_situ_dp4a_subset_sg16");
        self.k_moe_dn_sub = try self.driver.createKernel(md, "moe_dn_dp4a_subset_sg16");

        self.k_xmx_f16 = try self.driver.createKernel(mx, "xmx_fp16_gemm_sg16");
        self.k_xmx_f16_n64 = try self.driver.createKernel(mx, "xmx_fp16_gemm_n64_sg16");
        self.k_xmx_ctrl_app = try self.driver.createKernel(mx, "xmx_ctrl_apply_sg16");
        self.k_xmx_gemm = try self.driver.createKernel(mx, "xmx_int8_gemm_sg16");
        self.k_xmx_fa = try self.driver.createKernel(mx, "xmx_fp16_flash_attn_relpos_sg16");
        self.k_xmx_paged_fa = try self.driver.createKernel(mx, "xmx_paged_fp8_flash_attn_relpos_sg16");
        self.k_xmx_paged_wht4_fa = try self.driver.createKernel(mx, "xmx_paged_wht4_flash_attn_relpos_sg16");
        self.k_xmx_paged_wht6_fa = try self.driver.createKernel(mx, "xmx_paged_wht6_flash_attn_relpos_sg16");
        // Native GGUF and v1-only layouts keep the FP16 grouped path.
        self.k_xmx_moe_gu_iq3s = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq3s_sg16");
        self.k_xmx_moe_gu_iq3xxs = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq3xxs_sg16");
        self.k_xmx_moe_gu_iq2xxs = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq2xxs_sg16");
        self.k_xmx_moe_gu_iq2xs = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq2xs_sg16");
        self.k_xmx_moe_gu_iq2s = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq2s_sg16");
        self.k_xmx_moe_gu_iq1s = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq1s_sg16");
        self.k_xmx_moe_gu_iq1m = try self.driver.createKernel(mx, "xmx_moe_gu_grp_iq1m_sg16");
        self.k_xmx_moe_dn_iq4nl = try self.driver.createKernel(mx, "xmx_moe_dn_grp_iq4nl_sg16");
        self.k_xmx_moe_dn_q2_0 = try self.driver.createKernel(mx, "xmx_moe_dn_grp_q2_0_sg16");
        self.k_xmx_moe_dn_nvfp4 = try self.driver.createKernel(mx, "xmx_moe_dn_grp_nvfp4_sg16");
        inline for (.{ "iq2s", "iq2xxs", "iq2xs", "iq1s", "iq1m", "iq3xxs" }, 0..) |codec, i| {
            self.k_xmx_moe_gu_bm32[i] = try self.driver.createKernel(mx, "xmx_moe_gu_bm32_" ++ codec ++ "_sg16");
        }
        inline for (.{ "q2_0", "iq4nl" }, 0..) |codec, i| {
            self.k_xmx_moe_dn_bm32[i] = try self.driver.createKernel(mx, "xmx_moe_dn_bm32_" ++ codec ++ "_sg16");
        }
        self.k_xmx_q8p_m8 = try self.driver.createKernel(mx, "xmx_lin_q8p_m8_sg16");
        self.k_xmx_q8p_m12 = try self.driver.createKernel(mx, "xmx_lin_q8p_m12_sg16");
        self.k_xmx_q8p_bm32 = try self.driver.createKernel(mx, "xmx_lin_q8p_bm32_sg16");
        self.k_xmx_q8_m8 = try self.driver.createKernel(mx, "xmx_lin_q8_m8_sg16");
        self.k_xmx_q8_m12 = try self.driver.createKernel(mx, "xmx_lin_q8_m12_sg16");
        self.k_xmx_q4k_m8 = try self.driver.createKernel(mx, "xmx_lin_q4k_m8_sg16");
        self.k_xmx_q4k_m12 = try self.driver.createKernel(mx, "xmx_lin_q4k_m12_sg16");
        self.k_xmx_q5k_m8 = try self.driver.createKernel(mx, "xmx_lin_q5k_m8_sg16");
        self.k_xmx_q5k_m12 = try self.driver.createKernel(mx, "xmx_lin_q5k_m12_sg16");
        self.k_xmx_q6k_m8 = try self.driver.createKernel(mx, "xmx_lin_q6k_m8_sg16");
        self.k_xmx_q6k_m12 = try self.driver.createKernel(mx, "xmx_lin_q6k_m12_sg16");
        self.k_xmx_iq4xs_m8 = try self.driver.createKernel(mx, "xmx_lin_iq4xs_m8_sg16");
        self.k_xmx_iq4xs_m12 = try self.driver.createKernel(mx, "xmx_lin_iq4xs_m12_sg16");
        self.k_xmx_iq3xxs_m8 = try self.driver.createKernel(mx, "xmx_lin_iq3xxs_m8_sg16");
        self.k_xmx_iq3xxs_m12 = try self.driver.createKernel(mx, "xmx_lin_iq3xxs_m12_sg16");
        self.k_xmx_attn_qkvg_q8p_m8 = try self.driver.createKernel(mx, "xmx_attn_qkvg_q8p_m8_sg16");
        self.k_xmx_attn_qkvg_q8p_m12 = try self.driver.createKernel(mx, "xmx_attn_qkvg_q8p_m12_sg16");
    }

    fn allocBuffers(self: *Engine) !void {
        // 1. 40 SWA KV rings + 48 ShortConv4 histories & 12-deep verify rings
        for (0..mdl.N_VISITS) |v| {
            const ip = mdl.physForVisit(v);
            if (mdl.isSwaPhys(ip)) {
                self.swa_kv[v] = try self.allocDev(SWA_SLOTS * SWA_KV_TOK_BYTES);
            }
            self.sc_hist_k[v] = try self.allocDev(3 * 1024 * 4);
            self.sc_hist_v[v] = try self.allocDev(3 * 1024 * 4);
            self.sc_hist_attn[v] = try self.allocDev(3 * mdl.H * 4);
            self.sc_hist_mlp[v] = try self.allocDev(3 * mdl.H * 4);
            self.sc_ring_k[v] = try self.allocDev(MAX_DECODE_M * 3 * 1024 * 4);
            self.sc_ring_v[v] = try self.allocDev(MAX_DECODE_M * 3 * 1024 * 4);
            self.sc_ring_attn[v] = try self.allocDev(MAX_DECODE_M * 3 * mdl.H * 4);
            self.sc_ring_mlp[v] = try self.allocDev(MAX_DECODE_M * 3 * mdl.H * 4);
        }

        const MD = MAX_DECODE_M;
        self.b_taps4 = try self.allocDev(4 * MD * mdl.H * 4);

        // Decode and linear verification activation scratch.
        // Prefill (M=9..1024) & XMX FP16 scratch borrow an Ephemeral Elastic Arena (0 MiB permanent VRAM!).
        self.b_is_img = try self.allocDev(MD);
        self.b_img_emb = try self.allocDev(MD * mdl.H * 4);
        self.b_cur = try self.allocDev(MD * mdl.H * 4);
        self.b_res = try self.allocDev(MD * mdl.H * 4);
        self.b_blocks = try self.allocDev(6 * MD * mdl.H * 4);
        self.b_prelude = try self.allocDev(MD * mdl.H * 4);
        self.b_bank_blk = try self.allocDev(2 * MD * mdl.H * 4);
        self.b_bank_out = try self.allocDev(MD * mdl.H * 4);
        self.b_msgs = try self.allocDev(4 * MD * mdl.H * 4);
        self.b_in3 = try self.allocDev(3 * MD * mdl.H * 4);
        self.b_cat = try self.allocDev(MD * 2 * mdl.H * 4);
        self.b_ctrl_gate = try self.allocDev(MD * mdl.GATE_RANK * 4);
        self.b_q = try self.allocDev(MD * 3072 * 4);
        self.b_k_raw = try self.allocDev(MD * 1024 * 4);
        self.b_v_raw = try self.allocDev(MD * 1024 * 4);
        self.b_k = try self.allocDev(MD * 1024 * 4);
        self.b_v = try self.allocDev(MD * 1024 * 4);
        self.b_r = try self.allocDev(MD * 384 * 4);
        self.b_kd_taps = try self.allocDev(MD * 32 * 4);
        self.b_vd_taps = try self.allocDev(MD * 32 * 4);
        self.b_sinks = try self.allocDev(MD * 24 * 4);
        self.b_gate_attn = try self.allocDev(MD * 3072 * 4);
        self.b_attn_out = try self.allocDev(MD * 3072 * 4);
        // WHT-KV4 per-head DC mean (16 KiB), WHT-2bit-sketch + WHT-4bit centroid page index (83.2 MiB),
        // Top-128 selected page list, retrieval bitmask, and embedded L17-Coda thinking steering vector (9 KiB).
        self.d_k_dc_mean = try self.allocDev(mdl.GLOBAL_KV_LAYERS * mdl.NKV * mdl.HD * 2);
        try self.driver.fillZero(self.driver.imm_compute, self.d_k_dc_mean, mdl.GLOBAL_KV_LAYERS * mdl.NKV * mdl.HD * 2);
        self.d_think_steer_l17 = try self.allocDev(mdl.H * 4);
        const l17_bytes = @embedFile("think_effort_l17");
        comptime std.debug.assert(l17_bytes.len == mdl.H * 4);
        try self.driver.copySync(self.d_think_steer_l17, l17_bytes.ptr, l17_bytes.len);
        // WHT-2bit-sketch summary buffers (~81.3 MiB) are allocated lazily via
        // Allocate these buffers only when sparse KV is enabled.
        self.b_wo_raw = try self.allocDev(MD * mdl.H * 4);
        self.b_wo = try self.allocDev(MD * mdl.H * 4);
        self.b_mlp_in = try self.allocDev(MD * mdl.H * 4);
        self.b_r_logits = try self.allocDev(MD * 128 * 4);
        self.b_topk_idx = try self.allocDev(MD * 8 * 4);
        self.b_topk_w = try self.allocDev(MD * 8 * 4);
        self.b_k_topk = try self.allocDev((MAX_PREFILL_M + MD) * 4);
        self.b_xq = try self.allocDev(@as(usize, @max(MD * 96, 8 * 288)) * 40);
        self.b_hq = try self.allocDev(MD * 8 * 36 * 40);
        self.b_moe_h = try self.allocDev(MD * 8 * mdl.I * 4);
        self.b_moe_yp = try self.allocDev(MD * 8 * mdl.H * 4);
        self.b_moe_raw = try self.allocDev(MD * mdl.H * 4);
        self.b_moe_out = try self.allocDev(MD * mdl.H * 4);
        self.b_h_out = try self.allocDev(MD * mdl.H * 4);
        self.b_h_norm = try self.allocDev(MD * mdl.H * 4);
        self.b_h1_snap = try self.allocDev(MD * mdl.H * 4);
        self.b_h1_blocks = try self.allocDev(4 * MD * mdl.H * 4);
        self.b_h1_norm = try self.allocDev(MD * mdl.H * 4);
        self.b_logits = try self.allocDev(MD * mdl.VOCAB_UNPAD * 4);
        self.b_cand_val = try self.allocDev(MD * 128 * 4);
        self.b_cand_idx = try self.allocDev(MD * 128 * 4);
        self.b_cand_fin = try self.allocDev(MD);
        self.b_z1_val = try self.allocDev(MD * 128 * 4);

        // 4. Pinned Host-USM staging buffers (0 MiB VRAM!)
        self.h_mlp_in = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * mdl.H * 4, 64)));
        self.h_topk_idx = @ptrCast(@alignCast(try self.pool.allocHostPinned(MAX_PREFILL_M * 8 * 4, 64)));
        self.h_topk_w = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 8 * 4, 64)));
        self.h_y_cpu = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 8 * mdl.H * 4, 64)));
        self.h_cpu_pids = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 8 * 4, 64)));
        self.h_gpu_pids = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 8 * 4, 64)));
        self.h_gpu_slots = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 8 * 4, 64)));
        self.h_u_exp = @ptrCast(@alignCast(try self.pool.allocHostPinned(2 * mdl.N_EXP * 4, 64)));
        self.h_stage_dn_scale = @ptrCast(@alignCast(try self.pool.allocHostPinned(2 * mdl.N_EXP * 4, 64)));
        self.prefill_kv_pages = @ptrCast(@alignCast(try self.pool.allocHostPinned(@sizeOf(@TypeOf(self.prefill_kv_pages.*)), 64)));
        self.decode_kv_pages = @ptrCast(@alignCast(try self.pool.allocHostPinned(@sizeOf(@TypeOf(self.decode_kv_pages.*)), 64)));
        self.h_u_off = @ptrCast(@alignCast(try self.pool.allocHostPinned(2 * mdl.N_EXP * 4, 64)));
        self.h_u_cnt = @ptrCast(@alignCast(try self.pool.allocHostPinned(2 * mdl.N_EXP * 4, 64)));
        self.h_sorted_pids = @ptrCast(@alignCast(try self.pool.allocHostPinned(2 * MAX_PREFILL_M * 8 * 4, 64)));
        self.h_n_uniq = @ptrCast(@alignCast(try self.pool.allocHostPinned(64, 64)));
        self.h_top_val = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 128 * 4, 64)));
        self.h_top_idx = @ptrCast(@alignCast(try self.pool.allocHostPinned(MD * 128 * 4, 64)));
        self.h_top_fin = @ptrCast(@alignCast(try self.pool.allocHostPinned(64, 64)));

        // Minimal 8-expert (2x4 ping-pong) cold staging in Tier 1 (~28.8 MiB); prefill uses 64-exp/full-layer in Elastic Arena!
        var max_gu_eb: usize = 0;
        var max_dn_eb: usize = 0;
        for (self.model.layers) |lw| {
            max_gu_eb = @max(max_gu_eb, @as(usize, @intCast(lw.gu_exp_bytes)));
            max_dn_eb = @max(max_dn_eb, @as(usize, @intCast(lw.dn_exp_bytes)));
        }
        self.max_gu_eb = max_gu_eb;
        self.max_dn_eb = max_dn_eb;
        self.stage_max_exps = 8;
        self.d_stage_gu = try self.allocDev(self.stage_max_exps * max_gu_eb);
        self.d_stage_dn = try self.allocDev(self.stage_max_exps * max_dn_eb);

        // 5. On-GPU MoE grouping buffers + OOO parallel scratch (< 0.6 MiB total!)
        self.b_u_exp = try self.allocDev(mdl.N_EXP * 4);
        self.b_u_off = try self.allocDev(mdl.N_EXP * 4);
        self.b_u_cnt = try self.allocDev(mdl.N_EXP * 4);
        self.b_sorted_pids = try self.allocDev(MD * 8 * 4);
        self.b_n_uniq = try self.allocDev(64);
        self.b_stage_dn_scale = try self.allocDev(mdl.N_EXP * 4);
        self.b_cat_k = try self.allocDev(MD * 2 * mdl.H * 4);
        self.b_cat_v = try self.allocDev(MD * 2 * mdl.H * 4);
        self.b_cg_k = try self.allocDev(MD * mdl.GATE_RANK * 4);
        self.b_cg_v = try self.allocDev(MD * mdl.GATE_RANK * 4);
        self.b_xq_k = try self.allocDev(MD * 72 * 40);
        self.b_xq_v = try self.allocDev(MD * 72 * 40);
        self.cur_block_stride = MD * mdl.H;
        self.xmx_max_m = 0;
        self.dec_bufs = self.captureBufs();
    }

    fn captureBufs(self: *const Engine) ActBufs {
        return .{
            .b_taps4 = self.b_taps4,
            .b_is_img = self.b_is_img,
            .b_img_emb = self.b_img_emb,
            .b_cur = self.b_cur,
            .b_res = self.b_res,
            .b_blocks = self.b_blocks,
            .b_prelude = self.b_prelude,
            .b_bank_blk = self.b_bank_blk,
            .b_bank_out = self.b_bank_out,
            .b_msgs = self.b_msgs,
            .b_in3 = self.b_in3,
            .b_cat = self.b_cat,
            .b_ctrl_gate = self.b_ctrl_gate,
            .b_q = self.b_q,
            .b_k_raw = self.b_k_raw,
            .b_v_raw = self.b_v_raw,
            .b_k = self.b_k,
            .b_v = self.b_v,
            .b_r = self.b_r,
            .b_kd_taps = self.b_kd_taps,
            .b_vd_taps = self.b_vd_taps,
            .b_sinks = self.b_sinks,
            .b_gate_attn = self.b_gate_attn,
            .b_attn_out = self.b_attn_out,
            .b_wo_raw = self.b_wo_raw,
            .b_wo = self.b_wo,
            .b_mlp_in = self.b_mlp_in,
            .b_r_logits = self.b_r_logits,
            .b_topk_idx = self.b_topk_idx,
            .b_topk_w = self.b_topk_w,
            .b_xq = self.b_xq,
            .b_hq = self.b_hq,
            .b_moe_h = self.b_moe_h,
            .b_moe_yp = self.b_moe_yp,
            .b_moe_raw = self.b_moe_raw,
            .b_moe_out = self.b_moe_out,
            .b_h_out = self.b_h_out,
            .b_h_norm = self.b_h_norm,
            .b_sorted_pids = self.b_sorted_pids,
            .d_stage_gu = self.d_stage_gu,
            .d_stage_dn = self.d_stage_dn,
            .stage_max_exps = self.stage_max_exps,
            .cur_block_stride = self.cur_block_stride,
        };
    }

    fn applyBufs(self: *Engine, b: ActBufs) void {
        self.b_taps4 = b.b_taps4;
        self.b_is_img = b.b_is_img;
        self.b_img_emb = b.b_img_emb;
        self.b_cur = b.b_cur;
        self.b_res = b.b_res;
        self.b_blocks = b.b_blocks;
        self.b_prelude = b.b_prelude;
        self.b_bank_blk = b.b_bank_blk;
        self.b_bank_out = b.b_bank_out;
        self.b_msgs = b.b_msgs;
        self.b_in3 = b.b_in3;
        self.b_cat = b.b_cat;
        self.b_ctrl_gate = b.b_ctrl_gate;
        self.b_q = b.b_q;
        self.b_k_raw = b.b_k_raw;
        self.b_v_raw = b.b_v_raw;
        self.b_k = b.b_k;
        self.b_v = b.b_v;
        self.b_r = b.b_r;
        self.b_kd_taps = b.b_kd_taps;
        self.b_vd_taps = b.b_vd_taps;
        self.b_sinks = b.b_sinks;
        self.b_gate_attn = b.b_gate_attn;
        self.b_attn_out = b.b_attn_out;
        self.b_wo_raw = b.b_wo_raw;
        self.b_wo = b.b_wo;
        self.b_mlp_in = b.b_mlp_in;
        self.b_r_logits = b.b_r_logits;
        self.b_topk_idx = b.b_topk_idx;
        self.b_topk_w = b.b_topk_w;
        self.b_xq = b.b_xq;
        self.b_hq = b.b_hq;
        self.b_moe_h = b.b_moe_h;
        self.b_moe_yp = b.b_moe_yp;
        self.b_moe_raw = b.b_moe_raw;
        self.b_moe_out = b.b_moe_out;
        self.b_h_out = b.b_h_out;
        self.b_h_norm = b.b_h_norm;
        self.b_sorted_pids = b.b_sorted_pids;
        self.d_stage_gu = b.d_stage_gu;
        self.d_stage_dn = b.d_stage_dn;
        self.stage_max_exps = b.stage_max_exps;
        self.cur_block_stride = b.cur_block_stride;
    }

    /// Borrow a single contiguous Ephemeral Elastic Arena sized for prefill batch `M` (up to `MAX_PREFILL_M = 1024`).
    /// Zero permanent Tier 1 VRAM cost; aliases non-overlapping Attention & MoE buffers to keep borrow <= ~688 MiB at M=1024!
    /// Under memory pressure the bound batch can be smaller: callers must check `prefill_arena_m`.
    pub fn enterPrefillArena(self: *Engine, max_m: usize) !void {
        _ = try self.enterArenaImpl(max_m);
    }

    fn alignArena(v: usize) usize {
        return std.mem.alignForward(usize, @max(v, 64), 64);
    }

    /// Exact byte footprint of an `M`-row prefill arena with `stg_exps` staging slots.
    fn arenaBytes(self: *Engine, M: usize, stg_exps: usize, kv_capacity: usize) usize {
        const al = alignArena;

        // Calculate exact size: persistent-across-visit buffers + max(Attention scratch, MoE scratch) + XMX FP16 + Cold Staging!
        const persist_sz =
            al(4 * M * mdl.H * 4) + // b_taps4
            al(M) + // b_is_img
            al(M * mdl.H * 4) + // b_img_emb
            al(M * mdl.H * 4) + // b_cur
            al(M * mdl.H * 4) + // b_res
            al(6 * M * mdl.H * 4) + // b_blocks
            al(M * mdl.H * 4) + // b_prelude
            al(2 * M * mdl.H * 4) + // b_bank_blk
            al(M * mdl.H * 4) + // b_bank_out
            al(4 * M * mdl.H * 4); // b_msgs

        const attn_sz =
            al(3 * M * mdl.H * 4) + // b_in3
            al(M * 2 * mdl.H * 4) + // b_cat
            al(M * mdl.GATE_RANK * 4) + // b_ctrl_gate
            al(M * 3072 * 4) + // b_q
            al(M * 1024 * 4) * 4 + // b_k_raw, b_v_raw, b_k, b_v
            al(M * 384 * 4) + // b_r
            al(M * 32 * 4) * 2 + // b_kd_taps, b_vd_taps
            al(M * 24 * 4) + // b_sinks
            al(M * 3072 * 4) * 2 + // b_gate_attn, b_attn_out
            al(M * mdl.H * 4) * 2 + // b_wo_raw, b_wo
            al(M * 24 * 128 * 2) + // d_q_f16
            al(M * SWA_KV_TOK_BYTES) + // staged_swa_kv
            al(kv_capacity * mdl.NKV * mdl.HD * @sizeOf(f16)) * 2; // d_k_f16, d_v_f16

        const moe_sz =
            al(M * mdl.H * 4) + // b_mlp_in
            al(M * 2 * mdl.H * 4) + // b_cat (used by ffn_ctrl)
            al(M * mdl.GATE_RANK * 4) + // b_ctrl_gate
            al(M * 128 * 4) + // b_r_logits
            al(M * 8 * 4) * 3 + // b_topk_idx, b_topk_w, b_sorted_pids
            al(@max(M * 96, 8 * 288) * 40) + // b_xq
            al(M * 8 * 36 * 40) + // b_hq
            al(M * 8 * mdl.I * 4) + // b_moe_h
            al(M * 8 * mdl.H * 4) + // b_moe_yp
            al(M * mdl.H * 4) * 4; // b_moe_raw, b_moe_out, b_h_out, b_h_norm

        const xmx_sz =
            al(3072 * 3072 * 2) + // d_w_f16 (18 MiB)
            al(M * 4608 * 2); // d_a_f16 (covers K=4608 ctrl_down at M=1024 -> 9 MiB!)

        const post_sz = al(M * 2 * mdl.H * 4) + al(M * mdl.GATE_RANK * 4) + al(@max(M * 96, 8 * 288) * 40);
        const base_bytes = persist_sz + @max(attn_sz, moe_sz) + post_sz + xmx_sz + 65536;
        const stage_bytes = al(stg_exps * self.max_gu_eb) + al(stg_exps * self.max_dn_eb);
        return base_bytes + stage_bytes;
    }

    fn enterArenaImpl(self: *Engine, max_m: usize) !void {
        if (self.prefill_arena_run != null and self.prefill_arena_m >= max_m) return;
        if (self.prefill_arena_run != null) self.exitPrefillArena(false);
        self.clearDecodeElastic();

        const requested_m = @max(max_m, 16);
        // Keep the KV staging capacity of the requested batch: callers rely on
        // it even when the activation scratch is reduced.
        const kv_capacity = xmxKvCapacity(requested_m);
        var M = requested_m;
        while (true) {
            var stg_exps: usize = if (M < 256) 32 else if (self.fast_prefill) mdl.N_EXP else 64;
            while (true) {
                const pages = std.math.divCeil(usize, self.arenaBytes(M, stg_exps, kv_capacity), mp.ELASTIC_PAGE_BYTES) catch unreachable;
                if (self.model.borrowContiguousElasticPages(pages, .prefill_ephemeral, 0)) |available| {
                    self.bindArena(available, M, stg_exps, kv_capacity);
                    return;
                }
                if (stg_exps != mdl.N_EXP) break;
                stg_exps = 64;
            }
            // Don't fail the request: halve the prefill batch and retry. It is
            // slower, but it fits. 16 rows is the same floor as before.
            if (M <= 16) return error.ElasticPoolExhausted;
            M = @max(M / 2, 16);
            if (self.prefill_trace) std.debug.print("[prefill] arena borrow failed; retrying with M={d}\n", .{M});
        }
    }

    fn bindArena(self: *Engine, run: mdl.Model.ContigElasticRun, M: usize, stg_exps: usize, kv_capacity: usize) void {
        const Bump = struct {
            base: [*]u8,
            off: usize = 0,
            fn take(b: *@This(), sz: usize) [*]u8 {
                const p = b.base + b.off;
                b.off += std.mem.alignForward(usize, @max(sz, 64), 64);
                return p;
            }
        };
        var bump = Bump{ .base = run.ptr };

        // 1. Persistent across visit
        self.b_taps4 = bump.take(4 * M * mdl.H * 4);
        self.b_is_img = bump.take(M);
        self.b_img_emb = bump.take(M * mdl.H * 4);
        self.b_cur = bump.take(M * mdl.H * 4);
        self.b_res = bump.take(M * mdl.H * 4);
        self.b_blocks = bump.take(6 * M * mdl.H * 4);
        self.b_prelude = bump.take(M * mdl.H * 4);
        self.b_bank_blk = bump.take(2 * M * mdl.H * 4);
        self.b_bank_out = bump.take(M * mdl.H * 4);
        self.b_msgs = bump.take(4 * M * mdl.H * 4);

        // 2. XMX GEMM scratch & Cold Staging
        self.d_w_f16 = bump.take(3072 * 3072 * 2);
        self.d_a_f16 = bump.take(M * 4608 * 2);
        self.d_stage_gu = bump.take(stg_exps * self.max_gu_eb);
        self.d_stage_dn = bump.take(stg_exps * self.max_dn_eb);
        self.coda_pipeline_enabled = stg_exps == mdl.N_EXP and self.driver.copy_ordinal != self.driver.compute_ordinal;
        self.stage_max_exps = stg_exps;

        // 3. Aliased union: Attention sublayer vs MoE sublayer (strictly disjoint lifetimes!)
        const union_start = bump.off;
        // 3a. Attention view
        var b_attn = Bump{ .base = run.ptr, .off = union_start };
        self.b_in3 = b_attn.take(3 * M * mdl.H * 4);
        self.b_q = b_attn.take(M * 3072 * 4);
        self.b_k_raw = b_attn.take(M * 1024 * 4);
        self.b_v_raw = b_attn.take(M * 1024 * 4);
        self.b_k = b_attn.take(M * 1024 * 4);
        self.b_v = b_attn.take(M * 1024 * 4);
        self.b_r = b_attn.take(M * 384 * 4);
        self.b_kd_taps = b_attn.take(M * 32 * 4);
        self.b_vd_taps = b_attn.take(M * 32 * 4);
        self.b_sinks = b_attn.take(M * 24 * 4);
        self.b_gate_attn = b_attn.take(M * 3072 * 4);
        self.b_attn_out = b_attn.take(M * 3072 * 4);
        self.b_wo_raw = b_attn.take(M * mdl.H * 4);
        self.b_wo = b_attn.take(M * mdl.H * 4);
        self.d_q_f16 = b_attn.take(M * 24 * 128 * 2);
        self.staged_swa_kv = b_attn.take(M * SWA_KV_TOK_BYTES);
        self.d_k_f16 = b_attn.take(kv_capacity * mdl.NKV * mdl.HD * @sizeOf(f16));
        self.d_v_f16 = b_attn.take(kv_capacity * mdl.NKV * mdl.HD * @sizeOf(f16));

        // 3b. MoE + Final Output view (shares union_start; b_cat/b_ctrl_gate/b_xq placed safely at end!)
        var b_moe = Bump{ .base = run.ptr, .off = union_start };
        self.b_mlp_in = b_moe.take(M * mdl.H * 4);
        self.b_r_logits = b_moe.take(M * 128 * 4);
        self.b_topk_idx = b_moe.take(M * 8 * 4);
        self.b_topk_w = b_moe.take(M * 8 * 4);
        self.b_sorted_pids = b_moe.take(M * 8 * 4);
        self.b_hq = b_moe.take(M * 8 * 36 * 40);
        self.b_moe_h = b_moe.take(M * 8 * mdl.I * 4);
        self.b_moe_yp = b_moe.take(M * 8 * mdl.H * 4);
        self.b_moe_raw = b_moe.take(M * mdl.H * 4);
        self.b_moe_out = b_moe.take(M * mdl.H * 4);
        self.b_h_out = b_moe.take(M * mdl.H * 4);
        self.b_h_norm = b_moe.take(M * mdl.H * 4);

        // Non-aliased shared scratch used in both Attention & MoE (placed after max of both views)
        var b_post = Bump{ .base = run.ptr, .off = @max(b_attn.off, b_moe.off) };
        self.b_cat = b_post.take(M * 2 * mdl.H * 4);
        self.b_ctrl_gate = b_post.take(M * mdl.GATE_RANK * 4);
        self.b_xq = b_post.take(@max(M * 96, 8 * 288) * 40);

        self.cur_block_stride = M * mdl.H;
        self.xmx_max_m = M;
        self.xmx_max_wk = 3072 * 3072;
        self.prefill_arena_run = run;
        self.prefill_arena_m = M;
        self.prefill_kv_capacity = kv_capacity;
    }

    pub fn exitPrefillArena(self: *Engine, repack_once: bool) void {
        if (self.prefill_arena_run) |run| {
            self.driver.syncImm() catch {};
            self.drainCodaCopies() catch {};
            self.applyBufs(self.dec_bufs);
            self.xmx_max_m = 0;
            self.coda_pipeline_enabled = false;
            self.prefill_arena_run = null;
            self.prefill_arena_m = 0;
            self.prefill_kv_capacity = 0;
            self.model.releaseContiguousElasticPages(run.start, run.count);
            if (self.prefill_kv_stage_run) |stage_run| {
                self.model.releaseContiguousElasticPages(stage_run.start, stage_run.count);
                self.prefill_kv_stage_run = null;
            }
            if (repack_once) {
                self.model.repackOnceLayers() catch {};
            }
        }
    }

    fn invalidateOnceGraphsIfNeeded(self: *Engine) void {
        const kvq_key = if (self.kvq_cache) |*cache| cache.graphKey() else 0;
        if (self.graphs_once_gen == self.model.once_vram_gen and self.graphs_split_decode == self.split_decode and self.graph_parts == self.active_parts and self.graphs_legacy_full44 == self.legacy_full44_profile and self.kvq_graph_key == kvq_key) return;
        for (0..MAX_DECODE_M + 1) |mi| {
            if (self.merged_graphs[mi]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.merged_graphs[mi] = null;
            }
            if (self.core_graphs[mi]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.core_graphs[mi] = null;
            }
            if (self.prelude_graphs[mi]) |cl| {
                _ = self.driver.f.zeCommandListDestroy(cl);
                self.prelude_graphs[mi] = null;
            }
        }
        self.graphs_once_gen = self.model.once_vram_gen;
        self.graphs_split_decode = self.split_decode;
        self.graph_parts = self.active_parts;
        self.graphs_legacy_full44 = self.legacy_full44_profile;
        self.kvq_graph_key = kvq_key;
    }

    pub fn resetState(self: *Engine) !void {
        try self.resetSequence();
        self.resetGlobalKvPlacement();
    }

    fn resetSequence(self: *Engine) !void {
        if (self.kvq_cache) |*cache| try cache.rewind(0);
        self.kv_bounds_verified_blk = @splat(0);
        self.cur_seq_len = 0;
        self.dflash_context_start = 0;
        self.dflash_context_end = 0;
        self.coda_prediction = null;
        self.dc_mean_calibrated = false;
        self.calibrating_dc_mean = false;
        self.step_state.use_dc_mean = 0;
        try self.driver.fillZero(self.driver.imm_compute, self.d_k_dc_mean, mdl.GLOBAL_KV_LAYERS * mdl.NKV * mdl.HD * 2);
        for (0..mdl.N_VISITS) |v| {
            try self.driver.fillZero(self.driver.imm_compute, self.sc_hist_k[v], 3 * 1024 * 4);
            try self.driver.fillZero(self.driver.imm_compute, self.sc_hist_v[v], 3 * 1024 * 4);
            try self.driver.fillZero(self.driver.imm_compute, self.sc_hist_attn[v], 3 * mdl.H * 4);
            try self.driver.fillZero(self.driver.imm_compute, self.sc_hist_mlp[v], 3 * mdl.H * 4);
        }
        try self.driver.syncImm();
    }

    fn resetGlobalKvPlacement(self: *Engine) void {
        var changed = false;
        for (0..mdl.GLOBAL_KV_LAYERS) |g| {
            // A discarded sequence's KV contents are dead. Put its existing
            // device pages back at the start without copying any KV data.
            var target: usize = 0;
            for (0..self.kv_pages_allocated[g]) |source| {
                if (!self.kv_page_is_vram[g][source]) continue;
                defer target += 1;
                if (source == target) continue;
                std.mem.swap(u64, &self.step_state.kv_page_ptrs[g][source], &self.step_state.kv_page_ptrs[g][target]);
                self.kv_page_is_vram[g][source] = false;
                self.kv_page_is_vram[g][target] = true;
                const elastic = self.kv_page_elastic_idx[g][source];
                self.kv_page_elastic_idx[g][target] = elastic;
                self.pool.pages[elastic].tag = @intCast((g << 16) | target);
                changed = true;
            }
        }
        if (changed) self.clearDecodeElastic();
    }

    fn collectPromptStateBuffers(self: *const Engine, storage: *[mdl.N_VISITS * 5 + 8][]u8) std.ArrayList([]u8) {
        var buffers: std.ArrayList([]u8) = .initBuffer(storage);
        for (0..mdl.N_VISITS) |v| {
            buffers.appendAssumeCapacity(self.sc_hist_k[v][0 .. 3 * 1024 * 4]);
            buffers.appendAssumeCapacity(self.sc_hist_v[v][0 .. 3 * 1024 * 4]);
            buffers.appendAssumeCapacity(self.sc_hist_attn[v][0 .. 3 * mdl.H * 4]);
            buffers.appendAssumeCapacity(self.sc_hist_mlp[v][0 .. 3 * mdl.H * 4]);
            if (self.swa_kv[v]) |ring| buffers.appendAssumeCapacity(ring[0 .. SWA_SLOTS * SWA_KV_TOK_BYTES]);
        }
        buffers.appendAssumeCapacity(self.d_k_dc_mean[0 .. mdl.GLOBAL_KV_LAYERS * mdl.NKV * mdl.HD * 2]);
        if (self.dflash_kv) |ring| buffers.appendAssumeCapacity(ring[0..dflash_kv_bytes]);
        return buffers;
    }

    fn promptStateBytes(self: *const Engine) usize {
        var buf_storage: [mdl.N_VISITS * 5 + 8][]u8 = undefined;
        const buffers = self.collectPromptStateBuffers(&buf_storage);
        var bytes: usize = 0;
        for (buffers.items) |buf| bytes += buf.len;
        return std.mem.alignForward(usize, bytes, 4096);
    }

    fn transferPromptStateBuffer(self: *Engine, snapshot: []u8, restore: bool) !void {
        const cl = self.driver.imm_compute;
        var buf_storage: [mdl.N_VISITS * 5 + 8][]u8 = undefined;
        const buffers = self.collectPromptStateBuffers(&buf_storage);
        var offset: usize = 0;
        errdefer self.driver.syncImm() catch {};
        for (buffers.items) |buf| {
            const host = snapshot[offset..][0..buf.len];
            if (restore) {
                try self.d2d(cl, buf.ptr, host.ptr, buf.len);
            } else {
                try self.d2d(cl, host.ptr, buf.ptr, buf.len);
            }
            offset += buf.len;
        }
        try self.driver.syncImm();
    }

    pub fn clampKvBounds(self: *Engine, seq_len: usize) void {
        const blk = if (seq_len == 0) 0 else (seq_len - 1) / WHT_PAGE_TOKS;
        for (&self.kv_bounds_verified_blk) |*v| {
            if (v.* > blk) v.* = blk;
        }
    }

    pub fn rewind(self: *Engine, new_len: usize) !void {
        if (self.kv_mode == .kvq) try self.kvq_cache.?.rewind(new_len);
        self.clampKvBounds(new_len);
        self.truncateDflashContext(new_len);
        self.cur_seq_len = new_len;
    }

    pub const PromptStateSnapshot = struct {
        data: []u8 = &.{},
        kvq_rows: []i32 = &.{},
        kvq_anchor: usize = 0,
        seq_len: usize = 0,
        dflash_context_start: usize = 0,
        dflash_context_end: usize = 0,
        dc_mean_calibrated: bool = false,

        pub fn deinit(self: *PromptStateSnapshot, alloc: std.mem.Allocator) void {
            if (self.data.len > 0) alloc.free(self.data);
            if (self.kvq_rows.len > 0) alloc.free(self.kvq_rows);
            self.data = &.{};
            self.kvq_rows = &.{};
            self.kvq_anchor = 0;
            self.seq_len = 0;
            self.dflash_context_start = 0;
            self.dflash_context_end = 0;
            self.dc_mean_calibrated = false;
        }
    };

    /// Capture an exact in-memory PromptState snapshot (192 ShortConv4 histories,
    /// 40 SWA 1024-token rings, WHT-KV4 DC mean, DFlash 2 KV ring + context bounds)
    /// at the engine's current `cur_seq_len`.
    pub fn savePromptSnapshot(self: *Engine, alloc: std.mem.Allocator, dst: *PromptStateSnapshot) !void {
        const bytes = self.promptStateBytes();
        if (self.prompt_state == null) {
            self.prompt_state = (try self.pool.allocHostPinned(bytes, 4096))[0..bytes];
        }
        if (dst.data.len != bytes) {
            const data = try alloc.alloc(u8, bytes);
            if (dst.data.len > 0) alloc.free(dst.data);
            dst.data = data;
        }
        try self.transferPromptStateBuffer(self.prompt_state.?, false);
        @memcpy(dst.data, self.prompt_state.?[0..bytes]);
        dst.seq_len = self.cur_seq_len;
        dst.dflash_context_start = self.dflash_context_start;
        dst.dflash_context_end = self.dflash_context_end;
        dst.dc_mean_calibrated = self.dc_mean_calibrated;
        if (self.kvq_cache) |*cache| {
            const selection = cache.snapshotSelection();
            if (dst.kvq_rows.len != selection.rows.len) {
                const rows = try alloc.alloc(i32, selection.rows.len);
                alloc.free(dst.kvq_rows);
                dst.kvq_rows = rows;
            }
            @memcpy(dst.kvq_rows, selection.rows);
            dst.kvq_anchor = selection.pos;
        }
    }

    /// Restore an exact in-memory PromptState snapshot captured by `savePromptSnapshot`.
    pub fn restorePromptSnapshot(self: *Engine, src: *const PromptStateSnapshot) !void {
        const bytes = self.promptStateBytes();
        if (src.data.len != bytes) return error.InvalidPromptSnapshot;
        if (self.prompt_state == null) {
            self.prompt_state = (try self.pool.allocHostPinned(bytes, 4096))[0..bytes];
        }
        @memcpy(self.prompt_state.?[0..bytes], src.data);
        try self.transferPromptStateBuffer(self.prompt_state.?, true);
        try self.rewind(src.seq_len);
        if (self.kvq_cache) |*cache| try cache.restoreSelection(src.kvq_anchor, src.kvq_rows);
        self.dflash_context_start = src.dflash_context_start;
        self.dflash_context_end = src.dflash_context_end;
        self.dc_mean_calibrated = src.dc_mean_calibrated;
        self.step_state.use_dc_mean = @intFromBool(src.dc_mean_calibrated);
        self.coda_prediction = null;
        // Prefix Global WHT-KV4 pages [0 .. (seq_len-1)/64) are immutable and
        // already summarized; only clamp the verified frontier to the tail block!
        self.clampKvBounds(src.seq_len);
    }

    pub const SideRequestState = struct {
        prompt: PromptStateSnapshot = .{},
        kv: []u8 = &.{},
        kvq_sequence: ?kvq_runtime.Sequence = null,

        pub fn deinit(self: *SideRequestState, engine: *Engine) void {
            self.prompt.deinit(engine.alloc);
            if (self.kv.len != 0) engine.pool.freeHostPinned(self.kv.ptr, self.kv.len);
            if (self.kvq_sequence) |*seq| seq.deinit(engine.pool);
            self.kv = &.{};
            self.kvq_sequence = null;
        }
    };

    // The side request writes within page zero in each Global layer. Keep the
    // main sequence's page placement and back up only the rows it can overwrite.
    pub fn saveSideRequestState(self: *Engine, max_rows: usize, state: *SideRequestState) !void {
        std.debug.assert(max_rows <= self.kvTokensPerPage() and max_rows <= self.cur_seq_len);
        try self.savePromptSnapshot(self.alloc, &state.prompt);
        if (self.kvq_cache) |*cache| {
            state.kvq_sequence = try cache.suspendSequence();
            return;
        }
        const row_bytes = max_rows * self.kvTokBytes();
        const bytes = row_bytes * mdl.GLOBAL_KV_LAYERS;
        state.kv = (try self.pool.allocHostPinned(bytes, 4096))[0..bytes];
        try self.transferSideRequestKv(state.kv, false);
    }

    pub fn resetSideRequest(self: *Engine) !void {
        try self.resetSequence();
    }

    pub fn restoreSideRequestState(self: *Engine, state: *SideRequestState) !void {
        if (self.kvq_cache) |*cache| {
            if (state.kvq_sequence) |seq| {
                state.kvq_sequence = null;
                try cache.resumeSequence(seq);
            }
        } else {
            try self.transferSideRequestKv(state.kv, true);
        }
        try self.restorePromptSnapshot(&state.prompt);
        // The side sequence can replace summaries even though its KV rows are restored.
        self.kv_bounds_verified_blk = @splat(0);
    }

    fn transferSideRequestKv(self: *Engine, kv: []u8, restore: bool) !void {
        const cl = self.driver.imm_compute;
        const bytes = kv.len / mdl.GLOBAL_KV_LAYERS;
        errdefer self.driver.syncImm() catch {};
        for (0..mdl.GLOBAL_KV_LAYERS) |g| {
            const row0 = self.globalKvRow(g, 0);
            const host = kv.ptr + g * bytes;
            if (restore) {
                try self.d2d(cl, row0, host, bytes);
            } else {
                try self.d2d(cl, host, row0, bytes);
            }
        }
        try self.driver.syncImm();
    }

    /// Copy the mutable state needed to resume a prompt. Global KV is append-only
    /// and its prefix remains in place until a different prompt overwrites it.
    pub fn transferPromptState(self: *Engine, restore: bool) !void {
        const bytes = self.promptStateBytes();
        if (self.prompt_state == null) {
            if (restore) return error.MissingPromptState;
            self.prompt_state = (try self.pool.allocHostPinned(bytes, 4096))[0..bytes];
        }
        try self.transferPromptStateBuffer(self.prompt_state.?, restore);
        if (restore) {
            self.dflash_context_start, self.dflash_context_end = self.dflash_checkpoint;
            self.coda_prediction = null;
            if (self.kv_mode == .kvq) try self.rewind(self.prompt_state_seq_len) else self.clampKvBounds(self.prompt_state_seq_len);
        } else {
            self.dflash_checkpoint = .{ self.dflash_context_start, self.dflash_context_end };
            self.prompt_state_seq_len = self.cur_seq_len;
        }
    }

    /// Every free Elastic page may hold 8-bit FP8 Global KV while ONCE = 12/12
    /// stays resident. Only a four-page reserve remains for hot experts and
    /// decode staging. This is the window that removes the 30K PCIe cliff.
    pub fn kvTokBytes(self: *const Engine) usize {
        return switch (self.kv_mode) {
            .fp8 => KV_TOK_BYTES_FP8,
            .wht4 => KV_TOK_BYTES_WHT4,
            .wht6 => KV_TOK_BYTES_WHT6,
            // KVQ's host tier is exact Q8_0: 8 K + 8 V rows of 136 B = 2,176 B/token.
            .kvq => KV_TOK_BYTES_FP8,
        };
    }

    pub fn kvTokensPerPage(self: *const Engine) usize {
        return switch (self.kv_mode) {
            .fp8 => KV_TOKENS_PER_PAGE_FP8,
            .wht4 => KV_TOKENS_PER_PAGE_WHT4,
            .wht6 => KV_TOKENS_PER_PAGE_WHT6,
            .kvq => kvq.chunk_rows,
        };
    }

    pub fn maxContextTokens(self: *const Engine) usize {
        if (self.kv_mode == .kvq) return self.kvq_cache.?.context;
        const capacity = self.kvTokensPerPage() * MAX_KV_PAGES_PER_LAYER;
        return if (self.sparse_kv) @min(capacity, WHT_PAGE_TOKS * WHT_MAX_PAGES) else capacity;
    }

    pub fn setKvMode(self: *Engine, mode: KvMode) void {
        std.debug.assert(mode != .kvq or self.kvq_cache != null);
        self.kv_mode = mode;
        self.step_state.kv_tokens_per_page = @intCast(self.kvTokensPerPage());
        self.sparse_kv = false;
    }

    pub fn enableKvq(self: *Engine, context: usize) !void {
        if (context > MAX_KVQ_CONTEXT) return error.InvalidContextLength;
        if (self.kvq_cache != null) return error.KvqAlreadyEnabled;
        self.kvq_cache = try kvq_runtime.Runtime.init(self.alloc, self.pool, self.model, context, MAX_PREFILL_M);
        self.setKvMode(.kvq);
    }

    pub fn kvqBatchLimit(self: *const Engine, pos: usize) usize {
        return if (self.kv_mode == .kvq) kvq.chunk_rows - pos % kvq.chunk_rows else std.math.maxInt(usize);
    }

    pub fn printKvqUsage(self: *const Engine) void {
        if (self.kvq_cache) |*cache| cache.printUsage();
    }

    pub fn enableSparseKv(self: *Engine) !void {
        if (self.kv_mode == .fp8 or self.kv_mode == .kvq) return;
        try self.ensureSparseBuffers();
        self.sparse_kv = true;
    }

    /// Reserve the sparse-KV summary/score buffers up front so first decode never
    /// allocates under an already full VRAM cap (128K leaves only a few MiB).
    pub fn ensureSparseBuffers(self: *Engine) !void {
        if (self.kv_bounds != null) return;
        self.kv_bounds = try self.allocDev(mdl.GLOBAL_KV_LAYERS * WHT_MAX_PAGES * mdl.NKV * WHT_PAGE_SUM_BYTES);
        self.b_page_scores = try self.allocDev(MAX_DECODE_M * mdl.NKV * WHT_MAX_PAGES * @sizeOf(f32));
        self.b_selected_blocks = try self.allocDev(mdl.NKV * 128 * @sizeOf(i32));
        self.b_ret_mask = try self.allocDev(MAX_DECODE_M * mdl.NKV * WHT_MASK_WORDS * @sizeOf(u32));
    }

    pub fn reservedGlobalKvPages(self: *const Engine) usize {
        if (self.kv_mode == .kvq) return self.kvq_cache.?.reservedPages();
        const resident_tokens = 128_000 + 192 + MAX_DECODE_M;
        return mdl.GLOBAL_KV_LAYERS * (std.math.divCeil(usize, resident_tokens, self.kvTokensPerPage()) catch unreachable);
    }

    fn kvDevicePageLimit(self: *const Engine) usize {
        return self.model.elastic_pages_total -| kv_vram_reserve_pages;
    }

    fn claimGlobalKvPage(self: *Engine, tag: u32) ?usize {
        // Take any genuinely free page first. When ONCE experts were placed
        // eagerly into the KV reserve (ONCE 11/12 or 12/12 at low context),
        // demote one ONCE layer at a time as KV actually grows. The 8,800 MiB
        // cap is untouched: demotion only moves pages between owners.
        const limit = @max(self.model.kv_reserved_pages, self.kvDevicePageLimit());
        if (self.model.acquireFreeElasticPage(.global_kv, tag, 0, limit)) |p| return p;
        while (self.model.evictOneOnceLayerForElastic()) {
            if (self.model.acquireFreeElasticPage(.global_kv, tag, 0, limit)) |p| return p;
        }
        return null;
    }

    fn prepareKvq(self: *Engine, pos0: usize, end: usize, m: usize, tree: bool, capture: bool) !void {
        if (self.kv_mode != .kvq) return;
        const cache = &self.kvq_cache.?;
        try cache.validate(pos0, end);
        if (pos0 < cache.sequence.len) try cache.rewind(pos0);
        try self.sealKvqPrefix(pos0);
        try cache.prepare(pos0, m, tree, m <= MAX_DECODE_M, capture);
    }

    fn sealKvqPrefix(self: *Engine, pos0: usize) !void {
        if (self.kv_mode != .kvq) return;
        const cache = &self.kvq_cache.?;
        while (cache.sequence.sealed < pos0 / kvq.chunk_rows) {
            const chunk = cache.sequence.sealed;
            var pages: kvq_runtime.Runtime.Claims = @splat(null);
            {
                errdefer for (pages) |page| if (page) |p| self.pool.releaseElasticPage(p);
                for (&pages, 0..) |*page, i| {
                    const tag: u32 = @intCast(0x80000000 | (chunk * pages.len + i));
                    page.* = self.claimGlobalKvPage(tag) orelse attempt: {
                        self.clearHotExperts();
                        break :attempt self.claimGlobalKvPage(tag) orelse return error.ElasticPoolExhausted;
                    };
                }
            }
            try cache.seal(chunk, pages);
        }
    }

    fn storeKvq(self: *Engine, cl: ze.ZeCommandListHandle, global: i32, m: usize) !void {
        try self.kvq_cache.?.store(cl, @intCast(global), m, self.b_k, self.b_v, self.b_q, self.b_gate_attn, self.step_state);
    }

    fn attendKvq(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, global: i32, m: usize) !void {
        var attention = kvq_runtime.Runtime.Attention{
            .q = self.b_q,
            .r = self.b_r,
            .rel = lw.rel_pad,
            .gate = self.b_gate_attn,
            .sink = self.b_sinks,
            .out = self.b_attn_out,
        };
        if (m <= MAX_DECODE_M) return self.kvq_cache.?.decode(cl, @intCast(global), m, attention, self.step_state);
        const n: u32 = @intCast(m * mdl.NH * mdl.HD);
        try self.driver.setArg(self.k_f32_f16, 0, self.b_q);
        try self.driver.setArg(self.k_f32_f16, 1, self.d_q_f16);
        try self.driver.setArg(self.k_f32_f16, 2, n);
        try self.driver.launch(cl, self.k_f32_f16, (n + 255) / 256, 1, 1, 256, 1, 1);
        attention.q = self.d_q_f16;
        try self.kvq_cache.?.prefill(@intCast(global), @intCast(self.step_state.pos0), m, attention);
    }

    fn recycleGlobalKvPage(self: *Engine, g: usize, new_page: usize, tag: u32) !?usize {
        for (0..new_page) |old_page| {
            if (!self.kv_page_is_vram[g][old_page]) continue;
            const elastic_idx = self.kv_page_elastic_idx[g][old_page];
            const old = self.pool.pages[elastic_idx].ptr.?;
            const host = try self.pool.allocHostPinned(mp.ELASTIC_PAGE_BYTES, 4096);
            errdefer self.pool.freeHostPinned(host, mp.ELASTIC_PAGE_BYTES);
            try self.driver.copySync(host, old, self.kvTokensPerPage() * self.kvTokBytes());
            self.step_state.kv_page_ptrs[g][old_page] = @intFromPtr(host);
            self.kv_page_is_vram[g][old_page] = false;
            self.pool.pages[elastic_idx].tag = tag;
            self.kv_tail_pages_used += 1;
            return elastic_idx;
        }
        return null;
    }

    /// Ensure Global KV page tables cover `max_pos` across all 8 Global layers.
    /// Tier 2 leaves a contiguous region available for prefill and uses pinned host memory for the tail.
    pub fn ensureGlobalKvCapacity(self: *Engine, max_pos: usize) !void {
        if (max_pos >= self.maxContextTokens()) return error.ContextLimitExceeded;
        if (self.kv_mode == .kvq) return;
        const tpp = self.kvTokensPerPage();
        self.step_state.kv_tokens_per_page = @intCast(tpp);
        const need_pages = (max_pos / tpp) + 1;
        if (need_pages > MAX_KV_PAGES_PER_LAYER) return error.ContextLimitExceeded;
        if (self.kv_pages_allocated[7] >= need_pages) return;
        self.clearDecodeElastic();
        // Grow the GDDR6 window up to ~180K tokens, then spill the oldest KV
        // pages to pinned host USM. ONCE layers are never evicted for KV.
        for (self.kv_pages_allocated[7]..need_pages) |p_idx| {
            for (0..8) |g| {
                if (self.kv_pages_allocated[g] > p_idx) continue;
                const tag: u32 = (@as(u32, @intCast(g)) << 16) | @as(u32, @intCast(p_idx));
                const device_page = self.claimGlobalKvPage(tag) orelse try self.recycleGlobalKvPage(g, p_idx, tag);
                if (device_page) |ep_idx| {
                    const ptr = self.pool.pages[ep_idx].ptr.?;
                    self.step_state.kv_page_ptrs[g][p_idx] = @intFromPtr(ptr);
                    self.kv_page_is_vram[g][p_idx] = true;
                    self.kv_page_elastic_idx[g][p_idx] = @intCast(ep_idx);
                } else {
                    const ptr = try self.pool.allocHostPinned(mp.ELASTIC_PAGE_BYTES, 4096);
                    self.kv_tail_pages_used += 1;
                    self.step_state.kv_page_ptrs[g][p_idx] = @intFromPtr(ptr);
                    self.kv_page_is_vram[g][p_idx] = false;
                }
                self.kv_pages_allocated[g] += 1;
            }
        }
    }

    pub fn clearHotExperts(self: *Engine) void {
        for (self.hot_expert_pages.items) |page| self.pool.releaseElasticPage(page);
        self.hot_expert_pages.clearRetainingCapacity();
        self.hot_experts.clearRetainingCapacity();
    }

    pub fn clearDecodeElastic(self: *Engine) void {
        self.clearHotExperts();
        if (self.prefill_kv_stage_run) |stage_run| {
            self.model.releaseContiguousElasticPages(stage_run.start, stage_run.count);
            self.prefill_kv_stage_run = null;
        }
        if (self.decode_kv_stage) |run| {
            self.model.releaseContiguousElasticPages(run.start, run.count);
            self.decode_kv_stage = null;
            self.decode_kv_active_pages = 0;
            self.graphs_once_gen = ~self.model.once_vram_gen;
        }
    }

    fn prepareDecodeKvStage(self: *Engine, tokens: usize) void {
        const active_pages = (tokens - 1) / self.kvTokensPerPage() + 1;
        if (self.kv_tail_pages_used == 0 or self.decode_kv_active_pages == active_pages) return;
        self.clearDecodeElastic();
        var max_host_pages: usize = 0;
        for (self.kv_page_is_vram) |device_pages| {
            var host_pages: usize = 0;
            for (device_pages[0..active_pages]) |on_device| {
                if (!on_device) host_pages += 1;
            }
            max_host_pages = @max(max_host_pages, host_pages);
        }
        var pages = @min(max_host_pages, reserved_hot_expert_pages);
        while (pages != 0) : (pages -= 1) {
            self.decode_kv_stage = self.model.borrowFreeContiguousPages(pages, .decode_kv_stage, 0);
            if (self.decode_kv_stage != null) {
                self.graphs_once_gen = ~self.model.once_vram_gen;
                break;
            }
        }
        self.decode_kv_active_pages = active_pages;
    }

    fn stageDecodeKv(self: *Engine, cl: ze.ZeCommandListHandle, global_idx: i32) !usize {
        const run = self.decode_kv_stage orelse return 0;
        if (global_idx < 0) return 0;
        const global: usize = @intCast(global_idx);
        // Torque owns these pointers across prefills. The XMX path writes its
        // own table with addresses that expire when the prefill arena exits.
        const table = &self.decode_kv_pages[global];
        table.* = self.step_state.kv_page_ptrs[global];
        var staged: usize = 0;
        for (0..self.decode_kv_active_pages) |page| {
            if (staged == run.count) break;
            if (self.kv_page_is_vram[global][page]) continue;
            const dst = run.ptr + staged * mp.ELASTIC_PAGE_BYTES;
            const src: [*]const u8 = @ptrFromInt(table[page]);
            try self.d2d(cl, dst, src, self.kvTokensPerPage() * self.kvTokBytes());
            table[page] = @intFromPtr(dst);
            staged += 1;
        }
        return if (staged == 0) 0 else @intFromPtr(table);
    }

    fn prepareHotExperts(self: *Engine) !void {
        if (self.hot_experts.items.len != 0) return;
        const gu_stride = std.mem.alignForward(usize, self.max_gu_eb, 64);
        const stride = gu_stride + std.mem.alignForward(usize, self.max_dn_eb, 64);
        if (stride == 0 or stride > mp.ELASTIC_PAGE_BYTES) return;
        const per_page = mp.ELASTIC_PAGE_BYTES / stride;
        try self.hot_experts.ensureTotalCapacity(self.alloc, hot_expert_limit);
        try self.hot_expert_pages.ensureTotalCapacity(self.alloc, hot_expert_limit);
        for (self.pool.pages[0..self.model.elastic_pages_total], 0..) |page, i| {
            if (page.owner != .once_expert) continue;
            const start = std.mem.alignForward(usize, self.model.once_page_end[i], 64);
            const count = @min((mp.ELASTIC_PAGE_BYTES - start) / stride, hot_expert_limit - self.hot_experts.items.len);
            const base = page.ptr.? + start;
            for (0..count) |slot| self.hot_experts.appendAssumeCapacity(.{ .ptr = base + slot * stride });
        }
        while (self.hot_experts.items.len < hot_expert_limit) {
            const page = self.model.acquireFreeElasticPage(.hot_expert, 0, self.kvDevicePageLimit(), self.model.elastic_pages_total) orelse break;
            self.hot_expert_pages.appendAssumeCapacity(page);
            const base = self.pool.pages[page].ptr.?;
            const count = @min(per_page, hot_expert_limit - self.hot_experts.items.len);
            for (0..count) |slot| self.hot_experts.appendAssumeCapacity(.{ .ptr = base + slot * stride });
        }
    }

    /// Resolve the DMA source for a cold Coda expert. A miss is admitted on
    /// its second use if it beats the least-used resident. Equal-frequency
    /// candidates are ordered by recency.
    fn hotExpertSource(self: *Engine, ip: usize, expert: u16, lw: *const mdl.LayerWeights) !ExpertSource {
        const gu = lw.gu_host + @as(usize, expert) * lw.gu_exp_bytes;
        const dn = lw.dn_host + @as(usize, expert) * lw.dn_exp_bytes;
        if (self.hot_experts.items.len == 0) return .{ .gu = gu, .dn = dn };
        self.hot_expert_tick += 1;
        if (self.hot_expert_tick % 4096 == 0) {
            for (&self.hot_expert_uses) |*layer| for (layer) |*uses| {
                uses.* /= 2;
            };
        }
        const uses = &self.hot_expert_uses[ip][expert];
        uses.* +|= 1;
        const gu_stride = std.mem.alignForward(usize, self.max_gu_eb, 64);
        var victim: ?*HotExpert = null;
        var low_uses: u16 = 0;
        for (self.hot_experts.items) |*slot| {
            if (slot.layer == ip and slot.expert == expert) {
                slot.last_used = self.hot_expert_tick;
                self.hot_expert_hits += 1;
                return .{ .gu = slot.ptr, .dn = slot.ptr + gu_stride };
            }
            const score = if (slot.layer == mdl.N_PHYS) 0 else self.hot_expert_uses[slot.layer][slot.expert];
            if (victim == null or score < low_uses or (score == low_uses and slot.last_used < victim.?.last_used)) {
                victim = slot;
                low_uses = score;
            }
        }
        self.hot_expert_misses += 1;
        if (uses.* >= @max(low_uses, 2)) {
            const slot = victim.?;
            const d = self.driver;
            slot.layer = mdl.N_PHYS;
            try ze.checkZe(d.f.zeCommandListAppendMemoryCopy(d.imm_copy, slot.ptr, gu, lw.gu_exp_bytes, null, 0, null));
            try ze.checkZe(d.f.zeCommandListAppendMemoryCopy(d.imm_copy, slot.ptr + gu_stride, dn, lw.dn_exp_bytes, null, 0, null));
            slot.layer = ip;
            slot.expert = expert;
            slot.last_used = self.hot_expert_tick;
            return .{ .gu = slot.ptr, .dn = slot.ptr + gu_stride };
        }
        return .{ .gu = gu, .dn = dn };
    }

    /// O(1) zero-replay ShortConv4 rollback after speculative verification accepts `accepted` tokens (`0 <= accepted < M`).
    /// Uses Out-of-Order Torque closed command list to restore all 192 independent ShortConv4 states CONCURRENTLY in 1 submission!
    pub fn rollbackShortConv(self: *Engine, accepted: usize) !void {
        const row = if (self.committed_tree_len == 0) accepted else self.committed_tree_rows[accepted];
        try self.restoreShortConvRow(row);
    }

    fn restoreShortConvRow(self: *Engine, accepted: usize) !void {
        if (self.torque_enabled and accepted < MAX_DECODE_M) {
            if (self.rollback_graphs[accepted] == null) {
                const cl = try self.driver.createClosedOooCommandList();
                errdefer _ = self.driver.f.zeCommandListDestroy(cl);
                const r_idx: i32 = @intCast(accepted);
                for (0..mdl.N_VISITS) |v| {
                    try self.launchScRestore(cl, self.sc_ring_k[v], self.sc_hist_k[v], r_idx, 1024);
                    try self.launchScRestore(cl, self.sc_ring_v[v], self.sc_hist_v[v], r_idx, 1024);
                    try self.launchScRestore(cl, self.sc_ring_attn[v], self.sc_hist_attn[v], r_idx, mdl.H);
                    try self.launchScRestore(cl, self.sc_ring_mlp[v], self.sc_hist_mlp[v], r_idx, mdl.H);
                }
                try self.driver.closeCommandList(cl);
                self.rollback_graphs[accepted] = cl;
            }
            try self.driver.executeCommandList(self.rollback_graphs[accepted].?);
            try self.driver.syncCompute();
            return;
        }
        const cl = self.driver.imm_compute;
        const r_idx: i32 = @intCast(accepted);
        for (0..mdl.N_VISITS) |v| {
            try self.launchScRestore(cl, self.sc_ring_k[v], self.sc_hist_k[v], r_idx, 1024);
            try self.launchScRestore(cl, self.sc_ring_v[v], self.sc_hist_v[v], r_idx, 1024);
            try self.launchScRestore(cl, self.sc_ring_attn[v], self.sc_hist_attn[v], r_idx, mdl.H);
            try self.launchScRestore(cl, self.sc_ring_mlp[v], self.sc_hist_mlp[v], r_idx, mdl.H);
        }
        try self.driver.syncImm();
    }

    fn globalKvRow(self: *const Engine, g: usize, pos: usize) [*]u8 {
        const tpp = self.kvTokensPerPage();
        const page: [*]u8 = @ptrFromInt(self.step_state.kv_page_ptrs[g][pos / tpp]);
        return page + (pos % tpp) * self.kvTokBytes();
    }

    /// A host KV page would otherwise cross PCIe again for every query tile.
    /// Paged XMX attention can use the unused FP16 unpack arena as an FP8
    /// staging buffer. Each global visit has its own immutable pointer table.
    /// Stage spilled Host-USM KV pages into a small contiguous batch of spare
    /// Elastic pages (reusing the K/V unpack arena first). Every XMX query tile
    /// then reads GDDR6 instead of hammering raw Host-USM over PCIe 4.0 x8.
    /// The batch is borrowed only for the life of the prefill arena and never
    /// evicts ONCE layers.
    fn stagePagedPrefillKv(self: *Engine, cl: ze.ZeCommandListHandle, global: usize, tokens: usize) !*[MAX_KV_PAGES_PER_LAYER]u64 {
        const pages = self.step_state.kv_page_ptrs[global];
        const table = &self.prefill_kv_pages[global];
        table.* = pages;
        const tpp = self.kvTokensPerPage();
        const tok_b = self.kvTokBytes();
        const count = (tokens - 1) / tpp + 1;
        var host_pages: usize = 0;
        var first_host: usize = count;
        for (0..count) |page| {
            if (!self.kv_page_is_vram[global][page]) {
                if (first_host == count) first_host = page;
                host_pages += 1;
            }
        }
        // Lazily borrow a batch large enough for this chunk's host pages.
        if (host_pages > 0 and self.prefill_kv_stage_run == null) {
            var want = @min(host_pages, 30);
            while (want != 0) : (want -= 1) {
                if (self.model.borrowFreeContiguousPages(want, .decode_kv_stage, 0)) |run| {
                    self.prefill_kv_stage_run = run;
                    break;
                }
            }
        }
        const extra = self.prefill_kv_stage_run;
        const extra_pages: usize = if (extra != null) extra.?.count else 0;
        const arena_pages: usize = 4; // d_k_f16 + d_v_f16, contiguous in the arena
        const total_pages = extra_pages + arena_pages;
        var staged_count: usize = 0;
        for (0..count) |page| {
            if (self.kv_page_is_vram[global][page]) continue;
            const page_tokens = @min(tpp, tokens - page * tpp);
            const bytes = page_tokens * tok_b;
            var dst: ?[*]u8 = null;
            // staged_count is the staging SLOT index, not the absolute KV page index.
            // Using `page` here left host pages (page>=4) unstaged -> PCIe stall at 43K.
            if (staged_count < extra_pages) {
                dst = extra.?.ptr + staged_count * mp.ELASTIC_PAGE_BYTES;
            } else if (staged_count < total_pages) {
                dst = self.d_k_f16 + (staged_count - extra_pages) * mp.ELASTIC_PAGE_BYTES;
            }
            if (dst == null) continue;
            const src: [*]const u8 = @ptrFromInt(pages[page]);
            try self.d2d(cl, dst.?, src, bytes);
            table[page] = @intFromPtr(dst.?);
            staged_count += 1;
        }
        if (self.prefill_trace and host_count_note(host_pages, staged_count)) {
            std.debug.print("[prefill] g={d} k_len={d} host={d} staged={d} UNSTAGED={d}\n", .{ global, tokens, host_pages, staged_count, host_pages - staged_count });
        }
        return table;
    }

    fn host_count_note(host: usize, staged: usize) bool {
        return host != staged;
    }

    /// Commit only the selected root-to-leaf path. Tree rows were staged in
    /// topological order, so compaction in increasing depth cannot overwrite
    /// any later source row, even when a sliding ring wraps.
    pub fn commitTree(self: *Engine, pos0: usize, rows: []const u8) !void {
        const cl = self.driver.imm_compute;
        for (rows, 0..) |row, depth| {
            if (row == depth) continue;
            const src = pos0 + row;
            const dst = pos0 + depth;
            if (self.kv_mode != .kvq) for (0..8) |g| {
                try self.d2d(cl, self.globalKvRow(g, dst), self.globalKvRow(g, src), self.kvTokBytes());
            };
            for (self.swa_kv) |maybe_ring| {
                const ring = maybe_ring orelse continue;
                try self.d2d(cl, ring + (dst % SWA_SLOTS) * SWA_KV_TOK_BYTES, ring + (src % SWA_SLOTS) * SWA_KV_TOK_BYTES, SWA_KV_TOK_BYTES);
            }
            if (self.step_state.record_draft != 0) {
                const row_bytes = mdl.NKV * mdl.HD;
                for (0..2 * mdl.DFLASH_LAYERS) |plane| {
                    const ring = self.dflash_kv.? + plane * dflash_kv_plane_bytes;
                    try self.d2d(cl, ring + (dst % mdl.DFLASH_KV_SLOTS) * row_bytes, ring + (src % mdl.DFLASH_KV_SLOTS) * row_bytes, row_bytes);
                }
            }
        }
        try self.driver.syncImm();
        if (self.kv_mode == .kvq) try self.kvq_cache.?.commit(pos0, self.step_state.tok_ids[0..@intCast(self.step_state.m)], rows);
        try self.restoreShortConvRow(rows[rows.len - 1]);
        @memcpy(self.committed_tree_rows[0..rows.len], rows);
        self.committed_tree_len = rows.len;
        self.cur_seq_len = pos0 + rows.len;
        self.truncateDflashContext(self.cur_seq_len);
        self.step_state.tree_active = 0;
    }

    fn launchScRestore(self: *Engine, cl: ze.ZeCommandListHandle, ring: [*]u8, hist: [*]u8, r_idx: i32, c: usize) !void {
        try self.driver.setArg(self.k_sc_res, 0, ring);
        try self.driver.setArg(self.k_sc_res, 1, hist);
        try self.driver.setArg(self.k_sc_res, 2, r_idx);
        try self.driver.setArg(self.k_sc_res, 3, @as(i32, @intCast(c)));
        const tot: u32 = @intCast(3 * c);
        try self.driver.launch(cl, self.k_sc_res, (tot + 255) / 256, 1, 1, 256, 1, 1);
    }

    /// Universal linear dispatch supporting Xe2 XMX FP16 DPAS Prefill (M>=32), Small-N F32/BF16, specialized M=1, and M=2/4/8/12 DP4A!
    pub fn dispatchLinear(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        mat: mdl.DevMat,
        x_f32: [*]u8,
        y_f32: [*]u8,
        m: usize,
        n_override: ?usize,
        reuse_xq: bool,
    ) !void {
        return self.dispatchLinearWithXq(cl, mat, x_f32, self.b_xq, y_f32, m, n_override, reuse_xq);
    }

    pub fn dispatchLinearWithXq(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        mat: mdl.DevMat,
        x_f32: [*]u8,
        xq_buf: [*]u8,
        y_f32: [*]u8,
        m: usize,
        n_override: ?usize,
        reuse_xq: bool,
    ) !void {
        const n: u32 = @intCast(n_override orelse mat.rows);
        const k: u32 = mat.cols;
        const m_i32: i32 = @intCast(m);

        // Xe2 XMX FP16 DPAS fast path (116 TFLOPS) whenever Ephemeral Prefill/Vision Arena is bound (32 <= M <= xmx_max_m)!
        // When `fp32_routing_glue` is ON (default), keep tiny N<=64 inter-pass routing glue
        // (ctrl_down, wsink, wk_dyn, wv_dyn) in exact FP32 so end-of-Pass-0/1 spikes never clip!
        const min_xmx_n: u32 = if (self.fp32_routing_glue) 65 else 16;
        const xmx_ok = !(mat.q8p_prefill and self.bm32_prefill) and (self.xmx_max_m > 0) and (m >= 32) and (m <= self.xmx_max_m) and (n >= min_xmx_n) and (k % 256 == 0) and (@as(usize, n) * @as(usize, k) <= self.xmx_max_wk) and (k <= 4608) and switch (mat.ggml_type) {
            .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .iq3_xxs, .bf16, .f16, .f32 => true,
            else => false,
        };
        if (xmx_ok)
            return self.launchXmxLinear(cl, mat, x_f32, y_f32, m, n, self.d_a_f16, self.d_w_f16, reuse_xq);

        // Diagnostic FP32-activation reference for Phase 3 audit (q8p / q8_0 / q6_k / iq3_xxs).
        if (self.audit_f32act_dense and m <= MAX_DECODE_M) {
            const ref_mode: ?i32 = switch (mat.ggml_type) {
                .q8_0 => if (mat.draft_packed_q8) @as(i32, 0) else @as(i32, 1),
                .q6_k => if (k % 256 == 0) @as(i32, 2) else null,
                .iq3_xxs => if (k % 256 == 0) @as(i32, 3) else null,
                else => null,
            };
            if (ref_mode) |rm| {
                try self.driver.setArg(self.k_ref_f32act, 0, mat.ptr);
                try self.driver.setArg(self.k_ref_f32act, 1, x_f32);
                try self.driver.setArg(self.k_ref_f32act, 2, self.model.iq_grids_dev);
                try self.driver.setArg(self.k_ref_f32act, 3, y_f32);
                try self.driver.setArg(self.k_ref_f32act, 4, rm);
                try self.driver.setArg(self.k_ref_f32act, 5, @as(i32, @intCast(n)));
                try self.driver.setArg(self.k_ref_f32act, 6, @as(i32, @intCast(k)));
                try self.driver.setArg(self.k_ref_f32act, 7, m_i32);
                try self.driver.setArg(self.k_ref_f32act, 8, mat.row_bytes);
                try self.driver.launch(cl, self.k_ref_f32act, (n + 15) / 16, @intCast(m), 1, 256, 1, 1);
                return;
            }
        }

        if (mat.ggml_type == .f32) {
            if (n <= 512 and m <= MAX_DECODE_M) {
                try self.driver.setArg(self.k_lin_f32_sn, 0, mat.ptr);
                try self.driver.setArg(self.k_lin_f32_sn, 1, x_f32);
                try self.driver.setArg(self.k_lin_f32_sn, 2, y_f32);
                try self.driver.setArg(self.k_lin_f32_sn, 3, @as(i32, @intCast(n)));
                try self.driver.setArg(self.k_lin_f32_sn, 4, @as(i32, @intCast(k)));
                try self.driver.setArg(self.k_lin_f32_sn, 5, m_i32);
                try self.driver.launch(cl, self.k_lin_f32_sn, n, @intCast(m), 1, 256, 1, 1);
            } else {
                try self.driver.setArg(self.k_lin_f32, 0, mat.ptr);
                try self.driver.setArg(self.k_lin_f32, 1, x_f32);
                try self.driver.setArg(self.k_lin_f32, 2, y_f32);
                try self.driver.setArg(self.k_lin_f32, 3, @as(i32, @intCast(n)));
                try self.driver.setArg(self.k_lin_f32, 4, @as(i32, @intCast(k)));
                try self.driver.setArg(self.k_lin_f32, 5, m_i32);
                try self.driver.launch(cl, self.k_lin_f32, (n + 15) / 16, @intCast((m + 7) / 8), 1, 256, 1, 1);
            }
            return;
        }
        if (mat.ggml_type == .bf16) {
            if (n <= 512 and m <= MAX_DECODE_M) {
                try self.driver.setArg(self.k_lin_bf16_sn, 0, mat.ptr);
                try self.driver.setArg(self.k_lin_bf16_sn, 1, x_f32);
                try self.driver.setArg(self.k_lin_bf16_sn, 2, y_f32);
                try self.driver.setArg(self.k_lin_bf16_sn, 3, @as(i32, @intCast(n)));
                try self.driver.setArg(self.k_lin_bf16_sn, 4, @as(i32, @intCast(k)));
                try self.driver.setArg(self.k_lin_bf16_sn, 5, m_i32);
                try self.driver.launch(cl, self.k_lin_bf16_sn, n, @intCast(m), 1, 256, 1, 1);
            } else {
                try self.driver.setArg(self.k_lin_bf16, 0, mat.ptr);
                try self.driver.setArg(self.k_lin_bf16, 1, x_f32);
                try self.driver.setArg(self.k_lin_bf16, 2, y_f32);
                try self.driver.setArg(self.k_lin_bf16, 3, @as(i32, @intCast(n)));
                try self.driver.setArg(self.k_lin_bf16, 4, @as(i32, @intCast(k)));
                try self.driver.setArg(self.k_lin_bf16, 5, m_i32);
                try self.driver.launch(cl, self.k_lin_bf16, (n + 15) / 16, @intCast((m + 7) / 8), 1, 256, 1, 1);
            }
            return;
        }
        if (mat.ggml_type == .f16) {
            try self.driver.setArg(self.k_lin_f16, 0, mat.ptr);
            try self.driver.setArg(self.k_lin_f16, 1, x_f32);
            try self.driver.setArg(self.k_lin_f16, 2, y_f32);
            try self.driver.setArg(self.k_lin_f16, 3, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_lin_f16, 4, @as(i32, @intCast(k)));
            try self.driver.setArg(self.k_lin_f16, 5, m_i32);
            try self.driver.launch(cl, self.k_lin_f16, (n + 15) / 16, @intCast((m + 7) / 8), 1, 256, 1, 1);
            return;
        }
        if (!reuse_xq) {
            try self.quantizeX(cl, x_f32, xq_buf, m, k);
        }

        // Phase 3: Specialized zero-SLM Xe2 XMX INT8 DPAS path for ALL 6 dense formats (M=1..12 + packed Q8_0 tails)!
        // Uses identical ActQ8_32 blocks & identical block-order accumulation across M=1 and M=2..12 -> 0.000e0!
        if (m <= MAX_DECODE_M or mat.draft_packed_q8) {
            if (try self.launchXmxDense(cl, mat, xq_buf, y_f32, n, k, m, 0.0)) return;
        }

        // 100%-Coalesced M=1 DP4A kernels (128-GRF! local=64 -> 4 SG16/WG for N<=4096!)
        if (m == 1) {
            const m1_kern: ?ze.ZeKernelHandle = switch (mat.ggml_type) {
                .q4_k => self.k_lin_q4k_m1,
                .q5_k => self.k_lin_q5k_m1,
                .q6_k => self.k_lin_q6k_m1,
                .q8_0 => self.k_lin_q8_0_m1,
                .iq4_xs => self.k_lin_iq4xs_m1,
                else => null,
            };
            if (m1_kern) |mk| {
                const lx: u32 = if (n <= 4096) 64 else 256;
                const rows_wg: u32 = lx / 16;
                try self.driver.setArg(mk, 0, mat.ptr);
                try self.driver.setArg(mk, 1, xq_buf);
                try self.driver.setArg(mk, 2, y_f32);
                try self.driver.setArg(mk, 3, @as(i32, @intCast(n)));
                try self.driver.setArg(mk, 4, @as(i32, @intCast(k)));
                try self.driver.setArg(mk, 5, mat.row_bytes);
                if (mat.ggml_type == .q5_k) {
                    try self.driver.setArg(mk, 6, @as(f32, 0.0));
                }
                try self.driver.launch(cl, mk, (n + rows_wg - 1) / rows_wg, 1, 1, lx, 1, 1);
                return;
            }
        }

        // Dedicated zero-switch Q8_0 M=8 fast path (local=64)
        if (m == 8 and mat.ggml_type == .q8_0) {
            const lx: u32 = 64;
            const rows_wg: u32 = lx / 16;
            try self.driver.setArg(self.k_lin_q8_0_m8, 0, mat.ptr);
            try self.driver.setArg(self.k_lin_q8_0_m8, 1, xq_buf);
            try self.driver.setArg(self.k_lin_q8_0_m8, 2, y_f32);
            try self.driver.setArg(self.k_lin_q8_0_m8, 3, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_lin_q8_0_m8, 4, @as(i32, @intCast(k)));
            try self.driver.setArg(self.k_lin_q8_0_m8, 5, mat.row_bytes);
            try self.driver.launch(cl, self.k_lin_q8_0_m8, (n + rows_wg - 1) / rows_wg, 1, 1, lx, 1, 1);
            return;
        }

        const is_qk = switch (mat.ggml_type) {
            .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs => true,
            else => false,
        };
        if (is_qk) {
            const kern = if (m <= 2) self.k_lin_qk_m2 else if (m <= 4) self.k_lin_qk_m4 else if (m <= 8) self.k_lin_qk_m8 else if (m <= 12) self.k_lin_qk_m12 else self.k_lin_qk_m8;
            const tile_m: usize = if (m <= 2) 2 else if (m <= 4) 4 else if (m <= 8) 8 else if (m <= 12) 12 else 8;
            const gy: u32 = @intCast((m + tile_m - 1) / tile_m);
            const lx: u32 = if (n <= 4096 and gy == 1) 64 else 256;
            const rows_wg: u32 = lx / 16;
            try self.driver.setArg(kern, 0, mat.ptr);
            try self.driver.setArg(kern, 1, xq_buf);
            try self.driver.setArg(kern, 2, y_f32);
            try self.driver.setArg(kern, 3, @as(i32, @intCast(@backingInt(mat.ggml_type))));
            try self.driver.setArg(kern, 4, @as(i32, @intCast(n)));
            try self.driver.setArg(kern, 5, @as(i32, @intCast(k)));
            try self.driver.setArg(kern, 6, m_i32);
            try self.driver.setArg(kern, 7, mat.row_bytes);
            try self.driver.launch(cl, kern, (n + rows_wg - 1) / rows_wg, gy, 1, lx, 1, 1);
            return;
        }

        if (mat.ggml_type == .iq3_xxs and m <= MAX_DECODE_M) {
            try self.driver.setArg(self.k_lin_iq3xxs, 0, mat.ptr);
            try self.driver.setArg(self.k_lin_iq3xxs, 1, xq_buf);
            try self.driver.setArg(self.k_lin_iq3xxs, 2, self.model.iq_grids_dev);
            try self.driver.setArg(self.k_lin_iq3xxs, 3, y_f32);
            try self.driver.setArg(self.k_lin_iq3xxs, 4, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_lin_iq3xxs, 5, @as(i32, @intCast(k)));
            try self.driver.setArg(self.k_lin_iq3xxs, 6, m_i32);
            try self.driver.setArg(self.k_lin_iq3xxs, 7, mat.row_bytes);
            try self.driver.launch(cl, self.k_lin_iq3xxs, (n + 7) / 8, 1, 1, 128, 1, 1);
            return;
        }

        try self.driver.setArg(self.k_lin_dp4a, 0, mat.ptr);
        try self.driver.setArg(self.k_lin_dp4a, 1, xq_buf);
        try self.driver.setArg(self.k_lin_dp4a, 2, self.model.iq_grids_dev);
        try self.driver.setArg(self.k_lin_dp4a, 3, y_f32);
        try self.driver.setArg(self.k_lin_dp4a, 4, @as(i32, @intCast(@backingInt(mat.ggml_type))));
        try self.driver.setArg(self.k_lin_dp4a, 5, @as(i32, @intCast(n)));
        try self.driver.setArg(self.k_lin_dp4a, 6, @as(i32, @intCast(k)));
        try self.driver.setArg(self.k_lin_dp4a, 7, m_i32);
        try self.driver.setArg(self.k_lin_dp4a, 8, mat.row_bytes);
        try self.driver.launch(cl, self.k_lin_dp4a, (n + 15) / 16, 1, 1, 256, 1, 1);
    }

    fn launchXmxLinear(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        mat: mdl.DevMat,
        x_f32: [*]u8,
        y_f32: [*]u8,
        m: usize,
        n: u32,
        a_f16: [*]u8,
        w_f16: [*]u8,
        reuse_a: bool,
    ) !void {
        const k = mat.cols;
        if (!reuse_a) {
            const a_elems: u32 = @intCast(m * k);
            try self.driver.setArg(self.k_f32_f16, 0, x_f32);
            try self.driver.setArg(self.k_f32_f16, 1, a_f16);
            try self.driver.setArg(self.k_f32_f16, 2, @as(i32, @intCast(a_elems)));
            try self.driver.launch(cl, self.k_f32_f16, (a_elems + 255) / 256, 1, 1, 256, 1, 1);
        }
        if (mat.ggml_type == .iq3_xxs) {
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 0, mat.ptr);
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 1, w_f16);
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 2, self.model.iq_grids_dev);
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 3, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 4, @as(i32, @intCast(k)));
            try self.driver.setArg(self.k_deq_iq3xxs_f16, 5, mat.row_bytes);
            try self.driver.launch(cl, self.k_deq_iq3xxs_f16, (n + 15) / 16, k / 256, 1, 256, 1, 1);
        } else {
            const tcode: i32 = if (mat.ggml_type == .q8_0 and mat.draft_packed_q8) 108 else @intCast(@backingInt(mat.ggml_type));
            try self.driver.setArg(self.k_deq_f16, 0, mat.ptr);
            try self.driver.setArg(self.k_deq_f16, 1, w_f16);
            try self.driver.setArg(self.k_deq_f16, 2, tcode);
            try self.driver.setArg(self.k_deq_f16, 3, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_deq_f16, 4, @as(i32, @intCast(k)));
            try self.driver.setArg(self.k_deq_f16, 5, mat.row_bytes);
            try self.driver.launch(cl, self.k_deq_f16, (n + 15) / 16, k / 256, 1, 256, 1, 1);
        }

        if (n <= 64) {
            try self.driver.setArg(self.k_xmx_f16_n64, 0, a_f16);
            try self.driver.setArg(self.k_xmx_f16_n64, 1, w_f16);
            try self.driver.setArg(self.k_xmx_f16_n64, 2, y_f32);
            try self.driver.setArg(self.k_xmx_f16_n64, 3, @as(i32, @intCast(m)));
            try self.driver.setArg(self.k_xmx_f16_n64, 4, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_xmx_f16_n64, 5, @as(i32, @intCast(k)));
            try self.driver.launch(cl, self.k_xmx_f16_n64, @intCast((m + 31) / 32), (n + 63) / 64, 1, 128, 1, 1);
        } else {
            try self.driver.setArg(self.k_xmx_f16, 0, a_f16);
            try self.driver.setArg(self.k_xmx_f16, 1, w_f16);
            try self.driver.setArg(self.k_xmx_f16, 2, y_f32);
            try self.driver.setArg(self.k_xmx_f16, 3, @as(i32, @intCast(m)));
            try self.driver.setArg(self.k_xmx_f16, 4, @as(i32, @intCast(n)));
            try self.driver.setArg(self.k_xmx_f16, 5, @as(i32, @intCast(k)));
            try self.driver.launch(cl, self.k_xmx_f16, @intCast((m + 63) / 64), (n + 127) / 128, 1, 256, 1, 1);
        }
    }

    pub fn quantizeX(self: *Engine, cl: ze.ZeCommandListHandle, x_f32: [*]u8, xq_out: [*]u8, m: usize, k: usize) !void {
        const total_blk: u32 = @intCast(m * (k / 32));
        try self.driver.setArg(self.k_quant, 0, x_f32);
        try self.driver.setArg(self.k_quant, 1, xq_out);
        try self.driver.setArg(self.k_quant, 2, @as(i32, @intCast(m)));
        try self.driver.setArg(self.k_quant, 3, @as(i32, @intCast(k)));
        try self.driver.launch(cl, self.k_quant, (total_blk + 15) / 16, 1, 1, 256, 1, 1);
    }

    /// Fused bit-exact RMSNorm + ActQ8_32 quantization (eliminates 1 kernel + barrier + VRAM roundtrip!).
    pub fn launchRmsQuant(self: *Engine, cl: ze.ZeCommandListHandle, x_in: [*]u8, w: [*]u8, y_out: [*]u8, xq_out: [*]u8, d: usize, m: usize) !void {
        try self.driver.setArg(self.k_rms_quant, 0, x_in);
        try self.driver.setArg(self.k_rms_quant, 1, w);
        try self.driver.setArg(self.k_rms_quant, 2, y_out);
        try self.driver.setArg(self.k_rms_quant, 3, xq_out);
        try self.driver.setArg(self.k_rms_quant, 4, @as(i32, @intCast(d)));
        try self.driver.setArg(self.k_rms_quant, 5, @as(i32, @intCast(m)));
        try self.driver.launch(cl, self.k_rms_quant, @intCast(m), 1, 1, 256, 1, 1);
    }

    fn launchKvBoundsUpdate(self: *Engine, cl: ze.ZeCommandListHandle, global_idx: i32, kv_len: usize, in_graph: bool) !void {
        if (!self.sparse_kv or global_idx < 0) return;
        try self.ensureSparseBuffers();
        const bounds = self.kv_bounds.?;
        const g: usize = @intCast(global_idx);
        const tpp: i32 = @intCast(self.kvTokensPerPage());
        const k = self.k_kv_bounds_update;
        try self.driver.setArg(k, 6, @as(i32, @intFromBool(self.kv_mode == .wht6)));
        if (in_graph) {
            // Inside static Torque OOO graphs: always update the last 2 pages dynamically from st->pos0 + st->m.
            try self.driver.setArg(k, 0, self.step_state);
            try self.driver.setArg(k, 1, bounds);
            try self.driver.setArg(k, 2, global_idx);
            try self.driver.setArg(k, 3, @as(i32, 0));
            try self.driver.setArg(k, 4, tpp);
            try self.driver.setArg(k, 5, @as(i32, -1));
            try self.driver.launch(cl, k, mdl.NKV, 2, 1, mdl.HD, 1, 1);
            try self.driver.appendBarrier(cl);
            return;
        }
        const total: i32 = @intCast(kv_len);
        const num_blocks: usize = @min((kv_len + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS, WHT_MAX_PAGES);
        if (num_blocks == 0) return;
        var verified = self.kv_bounds_verified_blk[g];
        if (verified >= num_blocks) verified = num_blocks - 1;
        const dirty_start_arg: i32 = @intCast(verified);
        const count: u32 = @intCast(num_blocks - verified);
        try self.driver.setArg(k, 0, self.step_state);
        try self.driver.setArg(k, 1, bounds);
        try self.driver.setArg(k, 2, global_idx);
        try self.driver.setArg(k, 3, total);
        try self.driver.setArg(k, 4, tpp);
        try self.driver.setArg(k, 5, dirty_start_arg);
        try self.driver.launch(cl, k, mdl.NKV, count, 1, mdl.HD, 1, 1);
        self.kv_bounds_verified_blk[g] = num_blocks - 1;
    }

    fn ensureWhtSummariesFresh(self: *Engine, cl: ze.ZeCommandListHandle, kv_len: usize) !void {
        if (!self.sparse_kv or kv_len == 0) return;
        const num_blocks: usize = @min((kv_len + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS, WHT_MAX_PAGES);
        if (num_blocks == 0) return;
        for (0..mdl.GLOBAL_KV_LAYERS) |g| {
            if (self.kv_bounds_verified_blk[g] + 1 < num_blocks) {
                try self.launchKvBoundsUpdate(cl, @intCast(g), kv_len, false);
            }
        }
    }

    fn sparseAt(self: *const Engine, kv_len: usize) bool {
        return self.sparse_kv and kv_len > (if (self.kv_mode == .wht6) @as(usize, wht6_sparse_threshold) else 9216);
    }

    fn launchDenseWhtPartials(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, m: usize, layer: i32, staged: usize, parts: u32) !void {
        const kw = if (self.kv_mode == .wht6) self.k_attn_gqa_wht6 else self.k_attn_gqa_wht4;
        const row_stride: usize = if (m == 1) 1 else 8;
        const lx: u32 = if (m == 1) 64 else 128;
        const slices: usize = (lx / 16) / row_stride;
        const wg_parts: u32 = @intCast((parts + slices - 1) / slices);
        try self.driver.setArg(kw, 0, self.b_q);
        try self.driver.setArg(kw, 1, self.b_r);
        try self.driver.setArg(kw, 2, lw.rel_pad);
        try self.driver.setArg(kw, 3, self.b_sinks);
        try self.driver.setArg(kw, 4, self.step_state);
        try self.driver.setArg(kw, 5, layer);
        try self.driver.setArg(kw, 6, @as(i32, mdl.REL_EXTENT));
        try self.driver.setArg(kw, 7, staged);
        try self.driver.setArg(kw, 8, self.decode_partials);
        try self.driver.setArg(kw, 9, @as(i32, @intCast(row_stride)));
        try self.driver.setArg(kw, 10, @as(i32, @intCast(parts)));
        try self.driver.launch(cl, kw, mdl.NKV, wg_parts, if (m > 8) 2 else 1, lx, 1, 1);
        try self.driver.appendBarrier(cl);
    }

    fn launchDecodeAttention(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, m: usize, ring: usize, layer: i32, staged: usize) !void {
        // Scale split count with visible KV length on both Global and SWA
        // visits so all Xe-cores stay fed even at 1K local attention.
        const qpos: usize = @intCast(@max(0, self.step_state.pos0));
        const kv_len = if (lw.is_swa) @min(qpos + 1, mdl.SWA_WIN) else qpos + 1;
        if (lw.is_swa and m <= MAX_DECODE_M) {
            const sp = swaParts(kv_len);
            const use_partials = sp > 1;
            const row_stride: usize = if (m == 1) 1 else 8;
            const lx: u32 = if (m == 1) 64 else 128;
            const slices: usize = (lx / 16) / row_stride;
            const wg_parts: u32 = @intCast((sp + slices - 1) / slices);
            const k = self.k_attn_swa;
            try self.driver.setArg(k, 0, self.b_q);
            try self.driver.setArg(k, 1, self.b_r);
            try self.driver.setArg(k, 2, lw.rel_pad);
            try self.driver.setArg(k, 3, self.b_sinks);
            try self.driver.setArg(k, 4, self.b_gate_attn);
            try self.driver.setArg(k, 5, ring);
            try self.driver.setArg(k, 6, self.step_state);
            try self.driver.setArg(k, 7, self.b_attn_out);
            try self.driver.setArg(k, 8, @as(i32, mdl.SWA_WIN));
            try self.driver.setArg(k, 9, @as(i32, mdl.REL_EXTENT));
            try self.driver.setArg(k, 10, staged);
            try self.driver.setArg(k, 11, if (use_partials) @intFromPtr(self.decode_partials) else @as(usize, 0));
            try self.driver.setArg(k, 12, @as(i32, @intCast(row_stride)));
            try self.driver.setArg(k, 13, @as(i32, @intCast(sp)));
            try self.driver.launch(cl, k, mdl.NKV, wg_parts, if (m > 8) 2 else 1, lx, 1, 1);
            if (use_partials) {
                try self.driver.appendBarrier(cl);
                const merge = self.k_attn_merge;
                try self.driver.setArg(merge, 0, self.decode_partials);
                try self.driver.setArg(merge, 1, self.b_gate_attn);
                try self.driver.setArg(merge, 2, self.b_attn_out);
                try self.driver.setArg(merge, 3, @as(i32, @intCast(sp)));
                try self.driver.launch(cl, merge, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
            }
            return;
        }
        const parts = decodeParts(kv_len);
        const use_batched = m <= MAX_DECODE_M;
        if (!lw.is_swa and use_batched and self.kv_mode != .fp8) {
            const wht6 = self.kv_mode == .wht6;
            var last_len = kv_len;
            if (wht6) {
                for (self.step_state.positions[0..m]) |pos| last_len = @max(last_len, @as(usize, @intCast(pos + 1)));
            }
            const use_sparse = self.sparseAt(last_len) and (wht6 or self.step_state.tree_active == 0);
            if (use_sparse) {
                const sparse_parts: u32 = 64;
                if (!self.sparseAt(kv_len)) {
                    // Low rows keep the dense partials, high rows replace theirs below.
                    try self.launchDenseWhtPartials(cl, lw, m, layer, staged, sparse_parts);
                }
                try self.ensureSparseBuffers();
                const bounds = self.kv_bounds.?;
                const page_scores = self.b_page_scores.?;
                const selected_blocks = self.b_selected_blocks.?;
                const ret_mask = self.b_ret_mask.?;
                const qm = self.k_quest_map;
                try self.driver.setArg(qm, 0, self.b_q);
                try self.driver.setArg(qm, 1, self.b_sinks);
                try self.driver.setArg(qm, 2, bounds);
                try self.driver.setArg(qm, 3, page_scores);
                try self.driver.setArg(qm, 4, self.step_state);
                try self.driver.setArg(qm, 5, layer);
                try self.driver.setArg(qm, 6, if (wht6) wht6_top_pages else @as(i32, 128));
                try self.driver.setArg(qm, 7, @as(i32, @intFromBool(wht6)));
                const selection_rows: u32 = if (wht6) @intCast(m) else 1;
                try self.driver.launch(cl, qm, mdl.NKV, 32, selection_rows, 128, 1, 1);
                try self.driver.appendBarrier(cl);

                const qs = if (wht6) self.k_quest_select_wht6 else self.k_quest_select;
                try self.driver.setArg(qs, 0, page_scores);
                if (wht6) {
                    try self.driver.setArg(qs, 1, ret_mask);
                    try self.driver.setArg(qs, 2, self.step_state);
                } else {
                    try self.driver.setArg(qs, 1, selected_blocks);
                    try self.driver.setArg(qs, 2, ret_mask);
                    try self.driver.setArg(qs, 3, self.step_state);
                    try self.driver.setArg(qs, 4, @as(i32, 128));
                }
                try self.driver.launch(cl, qs, mdl.NKV, 1, selection_rows, if (wht6) 256 else 128, 1, 1);
                try self.driver.appendBarrier(cl);

                const ks = if (wht6) self.k_attn_gqa_wht6_sparse else self.k_attn_gqa_sparse;
                const row_stride: usize = if (m == 1) 1 else 8;
                const lx: u32 = if (m == 1) 64 else 128;
                const slices: usize = (lx / 16) / row_stride;
                const wg_parts: u32 = @intCast((sparse_parts + slices - 1) / slices);
                try self.driver.setArg(ks, 0, self.b_q);
                try self.driver.setArg(ks, 1, self.b_r);
                try self.driver.setArg(ks, 2, lw.rel_pad);
                try self.driver.setArg(ks, 3, self.b_sinks);
                try self.driver.setArg(ks, 4, self.step_state);
                try self.driver.setArg(ks, 5, layer);
                try self.driver.setArg(ks, 6, @as(i32, mdl.REL_EXTENT));
                try self.driver.setArg(ks, 7, staged);
                try self.driver.setArg(ks, 8, bounds);
                if (wht6) {
                    try self.driver.setArg(ks, 9, ret_mask);
                    try self.driver.setArg(ks, 10, self.decode_partials);
                    try self.driver.setArg(ks, 11, @as(i32, @intCast(row_stride)));
                    try self.driver.setArg(ks, 12, @as(i32, @intCast(sparse_parts)));
                } else {
                    try self.driver.setArg(ks, 9, selected_blocks);
                    try self.driver.setArg(ks, 10, ret_mask);
                    try self.driver.setArg(ks, 11, @as(i32, 128));
                    try self.driver.setArg(ks, 12, self.decode_partials);
                    try self.driver.setArg(ks, 13, @as(i32, @intCast(row_stride)));
                    try self.driver.setArg(ks, 14, @as(i32, @intCast(sparse_parts)));
                }
                try self.driver.launch(cl, ks, mdl.NKV, wg_parts, @intCast((m + 7) / 8), lx, 1, 1);
                try self.driver.appendBarrier(cl);

                const merge = if (wht6) self.k_attn_merge_wht6 else self.k_attn_merge_wht;
                try self.driver.setArg(merge, 0, self.decode_partials);
                try self.driver.setArg(merge, 1, self.b_gate_attn);
                try self.driver.setArg(merge, 2, self.b_attn_out);
                try self.driver.setArg(merge, 3, @as(i32, @intCast(sparse_parts)));
                try self.driver.setArg(merge, 4, layer);
                try self.driver.launch(cl, merge, @intCast(m), mdl.NH, 1, if (wht6) 16 else mdl.HD, 1, 1);
                return;
            }
            try self.launchDenseWhtPartials(cl, lw, m, layer, staged, parts);
            const merge = if (self.kv_mode == .wht6) self.k_attn_merge_wht6 else self.k_attn_merge_wht;
            try self.driver.setArg(merge, 0, self.decode_partials);
            try self.driver.setArg(merge, 1, self.b_gate_attn);
            try self.driver.setArg(merge, 2, self.b_attn_out);
            try self.driver.setArg(merge, 3, @as(i32, @intCast(parts)));
            try self.driver.setArg(merge, 4, layer);
            try self.driver.launch(cl, merge, @intCast(m), mdl.NH, 1, if (self.kv_mode == .wht6) 16 else mdl.HD, 1, 1);
            return;
        }
        const use_partials = parts > 1 and m <= MAX_DECODE_M;
        const k = if (use_batched) self.k_attn_gqa else self.k_attn_dec;
        try self.driver.setArg(k, 0, self.b_q);
        try self.driver.setArg(k, 1, self.b_r);
        try self.driver.setArg(k, 2, lw.rel_pad);
        try self.driver.setArg(k, 3, self.b_sinks);
        try self.driver.setArg(k, 4, self.b_gate_attn);
        try self.driver.setArg(k, 5, ring);
        try self.driver.setArg(k, 6, self.step_state);
        try self.driver.setArg(k, 7, self.b_attn_out);
        try self.driver.setArg(k, 8, @as(i32, if (lw.is_swa) 1 else 0));
        try self.driver.setArg(k, 9, layer);
        try self.driver.setArg(k, 10, @as(i32, mdl.SWA_WIN));
        try self.driver.setArg(k, 11, @as(i32, mdl.REL_EXTENT));
        try self.driver.setArg(k, 12, staged);
        try self.driver.setArg(k, 13, if (use_partials) @intFromPtr(self.decode_partials) else @as(usize, 0));
        if (use_batched) {
            const row_stride: usize = if (m == 1) 1 else 8;
            const lx: u32 = if (m == 1) 64 else 128;
            const slices: usize = (lx / 16) / row_stride;
            const wg_parts: u32 = @intCast((parts + slices - 1) / slices);
            try self.driver.setArg(k, 14, @as(i32, @intCast(row_stride)));
            try self.driver.setArg(k, 15, @as(i32, @intCast(parts)));
            try self.driver.launch(cl, k, mdl.NKV, wg_parts, if (m > 8) 2 else 1, lx, 1, 1);
        } else {
            try self.driver.launch(cl, k, @intCast(m), mdl.NH, if (use_partials) parts else 1, 256, 1, 1);
        }
        if (use_partials) {
            try self.driver.appendBarrier(cl);
            const merge = self.k_attn_merge;
            try self.driver.setArg(merge, 0, self.decode_partials);
            try self.driver.setArg(merge, 1, self.b_gate_attn);
            try self.driver.setArg(merge, 2, self.b_attn_out);
            try self.driver.setArg(merge, 3, @as(i32, @intCast(parts)));
            try self.driver.launch(cl, merge, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
        }
    }

    fn d2d(self: *Engine, cl: ze.ZeCommandListHandle, dst: [*]u8, src: [*]const u8, bytes: usize) !void {
        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, dst, src, bytes, null, 0, null));
    }

    fn launchArmix(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        blocks: [*]u8,
        cur: [*]u8,
        queries: [*]u8,
        out: [*]u8,
        copy_cur: ?[*]u8,
        n_blocks: usize,
        block_stride: usize,
        n_queries: usize,
        m: usize,
    ) !void {
        const k = if (n_queries > 1) self.k_armix_multi else self.k_armix;
        try self.driver.setArg(k, 0, blocks);
        try self.driver.setArg(k, 1, cur);
        try self.driver.setArg(k, 2, queries);
        try self.driver.setArg(k, 3, out);
        const cc_ptr: usize = if (copy_cur) |p| @intFromPtr(p) else 0;
        try self.driver.setArg(k, 4, cc_ptr);
        try self.driver.setArg(k, 5, self.step_state);
        try self.driver.setArg(k, 6, @as(i32, @intCast(n_blocks)));
        try self.driver.setArg(k, 7, @as(i32, @intCast(block_stride)));
        try self.driver.setArg(k, 8, @as(i32, @intCast(n_queries)));
        try self.driver.launch(cl, k, @intCast(m), if (n_queries > 1) @as(u32, 1) else @as(u32, @intCast(n_queries)), 1, 256, 1, 1);
    }

    fn launchRms(self: *Engine, cl: ze.ZeCommandListHandle, x: [*]u8, w: [*]u8, y: [*]u8, d: usize, m: usize, m_ovr: i32) !void {
        try self.driver.setArg(self.k_rms, 0, x);
        try self.driver.setArg(self.k_rms, 1, w);
        try self.driver.setArg(self.k_rms, 2, y);
        try self.driver.setArg(self.k_rms, 3, self.step_state);
        try self.driver.setArg(self.k_rms, 4, @as(i32, @intCast(d)));
        try self.driver.setArg(self.k_rms, 5, m_ovr);
        try self.driver.launch(cl, self.k_rms, @intCast(m), 1, 1, 256, 1, 1);
    }

    fn launchAdd(self: *Engine, cl: ze.ZeCommandListHandle, a: [*]u8, b: [*]u8, out: [*]u8, n: usize) !void {
        try self.driver.setArg(self.k_add, 0, a);
        try self.driver.setArg(self.k_add, 1, b);
        try self.driver.setArg(self.k_add, 2, out);
        try self.driver.setArg(self.k_add, 3, @as(i32, @intCast(n)));
        const n32: u32 = @intCast(n);
        try self.driver.launch(cl, self.k_add, (n32 + 255) / 256, 1, 1, 256, 1, 1);
    }

    fn launchSconv(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        x_in: [*]u8,
        sw: [*]u8,
        dyn: ?[*]u8,
        hist: [*]u8,
        ring: [*]u8,
        y_out: [*]u8,
        c: usize,
        has_dyn: bool,
        m: usize,
        is_prefill: bool,
    ) !void {
        const dyn_ptr: usize = if (dyn) |p| @intFromPtr(p) else 0;
        if (is_prefill and m >= 16) {
            try self.driver.setArg(self.k_sc_pre, 0, x_in);
            try self.driver.setArg(self.k_sc_pre, 1, sw);
            try self.driver.setArg(self.k_sc_pre, 2, dyn_ptr);
            try self.driver.setArg(self.k_sc_pre, 3, hist);
            try self.driver.setArg(self.k_sc_pre, 4, y_out);
            try self.driver.setArg(self.k_sc_pre, 5, @as(i32, @intCast(m)));
            try self.driver.setArg(self.k_sc_pre, 6, @as(i32, @intCast(c)));
            try self.driver.setArg(self.k_sc_pre, 7, @as(i32, if (has_dyn) 1 else 0));
            const c32: u32 = @intCast(c);
            try self.driver.launch(cl, self.k_sc_pre, @intCast(m), (c32 + 255) / 256, 1, 256, 1, 1);
            // Update 3-tap history from tail of x_in [m-3..m-1]
            const c_bytes = c * 4;
            try self.d2d(cl, hist + 0 * c_bytes, x_in + (m - 3) * c_bytes, c_bytes);
            try self.d2d(cl, hist + 1 * c_bytes, x_in + (m - 2) * c_bytes, c_bytes);
            try self.d2d(cl, hist + 2 * c_bytes, x_in + (m - 1) * c_bytes, c_bytes);
        } else {
            try self.driver.setArg(self.k_sc_dec, 0, x_in);
            try self.driver.setArg(self.k_sc_dec, 1, sw);
            try self.driver.setArg(self.k_sc_dec, 2, dyn_ptr);
            try self.driver.setArg(self.k_sc_dec, 3, hist);
            try self.driver.setArg(self.k_sc_dec, 4, ring);
            try self.driver.setArg(self.k_sc_dec, 5, y_out);
            try self.driver.setArg(self.k_sc_dec, 6, self.step_state);
            try self.driver.setArg(self.k_sc_dec, 7, @as(i32, @intCast(c)));
            try self.driver.setArg(self.k_sc_dec, 8, @as(i32, if (has_dyn) 1 else 0));
            const c32: u32 = @intCast(c);
            try self.driver.launch(cl, self.k_sc_dec, (c32 + 255) / 256, 1, 1, 256, 1, 1);
        }
    }

    fn turboActive(self: *const Engine, visit: usize, m: usize) bool {
        _ = visit;
        return self.turbo_fast and self.routing_mode != .exact and m >= 1 and m <= MAX_DECODE_M;
    }

    fn routeKeep(self: *const Engine, visit: usize, m: usize) i32 {
        // Never prune before visit 42 (second-loop Coda L18..23). DFlash 2 taps at
        // visits 5, 23 and 41 must see the full TOPK=8 routing to stay bit-exact.
        if (m > MAX_DECODE_M or visit < 42) return mdl.TOPK;
        return switch (self.routing_mode) {
            .exact => mdl.TOPK,
            .turbo => 6,
        };
    }

    /// Enumerate every distinct packed MoE codec (L0 and the looped core
    /// L6..17) and probe each with a real plan + GU + quantize + DN + reduce.
    pub fn benchMoe(self: *Engine, io: std.Io, m: usize, reps: usize) !void {
        var seen: [16]struct { gu: gguf.GgmlType, dn: gguf.GgmlType } = undefined;
        var n: usize = 0;
        for (self.model.layers, 0..) |lw, li| {
            if (!lw.gu_type.packedExpert() or lw.gu_vram == null or lw.dn_vram == null) continue;
            var dup = false;
            for (seen[0..n]) |s| if (s.gu == lw.gu_type and s.dn == lw.dn_type) {
                dup = true;
                break;
            };
            if (dup) continue;
            seen[n] = .{ .gu = lw.gu_type, .dn = lw.dn_type };
            n += 1;
            try self.benchMoeLayer(io, li, m, reps);
        }
    }

    /// Standalone MoE bandwidth probe for a real packed .zeink layer.
    pub fn benchMoeLayer(self: *Engine, io: std.Io, li: usize, m: usize, reps: usize) !void {
        if (m < 1 or m > MAX_DECODE_M) return error.InvalidBatchSize;
        const lw = &self.model.layers[li];
        const P = m * mdl.TOPK;
        const max_ug: u32 = @intCast(@min(mdl.N_EXP, P));
        var idx: [MAX_DECODE_M * mdl.TOPK]i32 = undefined;
        var wts: [MAX_DECODE_M * mdl.TOPK]f32 = undefined;
        var act: [MAX_DECODE_M * mdl.H]f32 = undefined;
        for (0..P) |p| {
            idx[p] = @intCast((p * 17 + (p * p) % 47) % mdl.N_EXP);
            wts[p] = 0.05 + 0.02 * @as(f32, @floatFromInt(p % 5));
        }
        for (0..m * mdl.H) |i| act[i] = @sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.2;
        try self.driver.copySync(self.b_topk_idx, &idx, P * 4);
        try self.driver.copySync(self.b_topk_w, &wts, P * 4);
        try self.driver.copySync(self.b_mlp_in, &act, m * mdl.H * 4);
        try self.quantizeX(self.driver.imm_compute, self.b_mlp_in, self.b_xq, m, mdl.H);
        const cl = self.driver.imm_compute;
        for (0..4) |_| {
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);
            try self.launchGroupedMoe(cl, lw.gu_vram.?, lw.dn_vram.?, lw, lw.dn_scale, max_ug, P, false, m < 6);
            try self.reduceMoe(cl, m, mdl.TOPK);
        }
        try self.driver.syncImm();
        try self.driver.copySync(self.h_n_uniq, self.b_n_uniq, 4);
        const nu: usize = @intCast(@max(1, self.h_n_uniq[0]));
        const bytes = nu * (@as(usize, lw.gu_exp_bytes) + @as(usize, lw.dn_exp_bytes));
        const t0 = std.Io.Clock.awake.now(io);
        for (0..reps) |_| {
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);
            try self.launchGroupedMoe(cl, lw.gu_vram.?, lw.dn_vram.?, lw, lw.dn_scale, max_ug, P, false, m < 6);
            try self.reduceMoe(cl, m, mdl.TOPK);
        }
        try self.driver.syncImm();
        const t1 = std.Io.Clock.awake.now(io);
        const per_us = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / @as(f64, @floatFromInt(reps)) / 1000.0;
        const gb_s = @as(f64, @floatFromInt(bytes)) / (per_us * 1e-6) / 1e9;
        std.debug.print("[bench-moe] M={d} layer={d} codecs={s}/{s} nu={d} max_ug={d} bytes/visit={d:.2} MB | {d:.3} ms/visit = {d:.1} GB/s\n", .{
            m,                                          li,              @tagName(lw.gu_type), @tagName(lw.dn_type), nu, max_ug,
            @as(f64, @floatFromInt(bytes)) / 1048576.0, per_us / 1000.0, gb_s,
        });
        const g0 = std.Io.Clock.awake.now(io);
        for (0..reps) |_| {
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);
            try self.launchMoeGu(cl, lw.gu_vram.?, lw, max_ug, m < 6);
        }
        try self.driver.syncImm();
        const g1 = std.Io.Clock.awake.now(io);
        for (0..reps) |_| {
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);
            try self.launchMoeDn(cl, lw.dn_vram.?, lw, lw.dn_scale, max_ug, m < 6);
        }
        try self.driver.syncImm();
        const g2 = std.Io.Clock.awake.now(io);
        const gu_ms = @as(f64, @floatFromInt(g0.durationTo(g1).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(reps));
        const dn_ms = @as(f64, @floatFromInt(g1.durationTo(g2).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(reps));
        std.debug.print("[bench-moe]   split: GU {d:.3} ms ({d:.1} GB/s) | DN {d:.3} ms ({d:.1} GB/s)\n", .{
            gu_ms, @as(f64, @floatFromInt(nu * @as(usize, lw.gu_exp_bytes))) / (gu_ms * 1e-3) / 1e9,
            dn_ms, @as(f64, @floatFromInt(nu * @as(usize, lw.dn_exp_bytes))) / (dn_ms * 1e-3) / 1e9,
        });
    }

    /// Execute one visit (`ip` in `0..23`, `visit` in `0..47`) on command list `cl`.
    /// When `in_graph == true`, layer MUST be 100% resident in VRAM (all Core L6..17 are!).
    fn enqueueVisit(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        ip: usize,
        visit: usize,
        has_msgs: bool,
        m: usize,
        n_blocks: *usize,
        in_graph: bool,
        record_draft: bool,
        use_xmx_fa: bool,
    ) !void {
        const lw = &self.model.layers[ip];
        const m_stride = m * mdl.H;
        const m_bytes = m_stride * 4;
        const block_stride = self.cur_block_stride;
        const block_stride_b = block_stride * 4;

        try self.verifyVisitStart(cl, visit);
        // DFlash 2 taps [5, 23, 41] before visit
        if (record_draft and self.model.hasDraft()) {
            inline for (0..3) |ti| {
                if (visit == mdl.DRAFT_TAPS[ti]) {
                    try self.d2d(cl, self.b_taps4 + ti * m_bytes, self.b_cur, m_bytes);
                }
            }
        }

        if (ip == 0) {
            try self.d2d(cl, self.b_res, self.b_cur, m_bytes);
            try self.d2d(cl, self.b_in3, self.b_cur, m_bytes);
        } else {
            const nq: usize = if (lw.is_swa) 1 else 3;
            try self.launchArmix(cl, self.b_blocks, self.b_cur, lw.attn_res_q.?, self.b_in3, self.b_res, n_blocks.*, block_stride, nq, m);
            if (lw.is_swa and has_msgs) {
                try self.d2d(cl, self.b_in3 + m_bytes, self.b_in3, m_bytes);
                try self.d2d(cl, self.b_in3 + 2 * m_bytes, self.b_in3, m_bytes);
            }
        }

        const fuse_qkv = m <= MAX_DECODE_M;
        const xqs = [_][*]u8{ self.b_xq, self.b_xq_k, self.b_xq_v };
        // Cross-pass loop controllers (attn, k, v) + input RMSNorm
        if (has_msgs) {
            const norm_ptrs = [3][*]u8{
                if (lw.is_swa) lw.attn_norm.? else lw.q_in_norm.?,
                if (lw.is_swa) lw.attn_norm.? else lw.k_in_norm.?,
                if (lw.is_swa) lw.attn_norm.? else lw.v_in_norm.?,
            };
            for (0..3) |j| {
                const inp = self.b_in3 + j * m_bytes;
                const msg = self.b_msgs + j * m_bytes;
                try self.driver.setArg(self.k_ctrl_cat, 0, inp);
                try self.driver.setArg(self.k_ctrl_cat, 1, msg);
                try self.driver.setArg(self.k_ctrl_cat, 2, self.b_cat);
                try self.driver.setArg(self.k_ctrl_cat, 3, self.step_state);
                try self.driver.launch(cl, self.k_ctrl_cat, @intCast(m), 1, 1, 256, 1, 1);

                try self.dispatchLinear(cl, lw.ctrl_down[j].?, self.b_cat, self.b_ctrl_gate, m, null, false);

                if (!self.fp32_routing_glue and self.xmx_max_m > 0 and m >= 32) {
                    try self.driver.setArg(self.k_xmx_ctrl_app, 0, inp);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 1, msg);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 2, self.b_ctrl_gate);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 3, lw.ctrl_gain[j].?);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 4, lw.ctrl_forget[j].?);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 5, inp);
                    try self.driver.setArg(self.k_xmx_ctrl_app, 6, @as(i32, @intCast(m)));
                    try self.driver.launch(cl, self.k_xmx_ctrl_app, @intCast((m + 63) / 64), mdl.H / 128, 1, 256, 1, 1);
                } else {
                    const k_ca = if (m >= 16) self.k_ctrl_app_pre else self.k_ctrl_app;
                    try self.driver.setArg(k_ca, 0, inp);
                    try self.driver.setArg(k_ca, 1, msg);
                    try self.driver.setArg(k_ca, 2, self.b_ctrl_gate);
                    try self.driver.setArg(k_ca, 3, lw.ctrl_gain[j].?);
                    try self.driver.setArg(k_ca, 4, lw.ctrl_forget[j].?);
                    try self.driver.setArg(k_ca, 5, inp);
                    try self.driver.setArg(k_ca, 6, self.step_state);
                    try self.driver.launch(cl, k_ca, @intCast(if (m >= 16) (m + 15) / 16 else m), mdl.H / 16, 1, 256, 1, 1);
                }

                if (fuse_qkv) {
                    try self.launchRmsQuant(cl, inp, norm_ptrs[j], inp, xqs[j], mdl.H, m);
                } else {
                    try self.launchRms(cl, inp, norm_ptrs[j], inp, mdl.H, m, 0);
                }
            }
        } else if (fuse_qkv) {
            if (lw.is_swa) {
                try self.launchRmsQuant(cl, self.b_in3, lw.attn_norm.?, self.b_in3, self.b_xq, mdl.H, m);
            } else {
                const norms = [_][*]u8{ lw.q_in_norm.?, lw.k_in_norm.?, lw.v_in_norm.? };
                for (norms, xqs, 0..) |norm, quant, row| {
                    const input = self.b_in3 + row * m_bytes;
                    try self.launchRmsQuant(cl, input, norm, input, quant, mdl.H, m);
                }
            }
        } else if (lw.is_swa) {
            try self.launchRms(cl, self.b_in3, lw.attn_norm.?, self.b_in3, mdl.H, m, 0);
        } else {
            try self.launchRms(cl, self.b_in3 + 0 * m_bytes, lw.q_in_norm.?, self.b_in3 + 0 * m_bytes, mdl.H, m, 0);
            try self.launchRms(cl, self.b_in3 + 1 * m_bytes, lw.k_in_norm.?, self.b_in3 + 1 * m_bytes, mdl.H, m, 0);
            try self.launchRms(cl, self.b_in3 + 2 * m_bytes, lw.v_in_norm.?, self.b_in3 + 2 * m_bytes, mdl.H, m, 0);
        }

        const in_q = self.b_in3;
        const in_k = if (lw.is_swa and !has_msgs) self.b_in3 else self.b_in3 + m_bytes;
        const in_v = if (lw.is_swa and !has_msgs) self.b_in3 else self.b_in3 + 2 * m_bytes;

        const xq_k = if (fuse_qkv and in_k != in_q) self.b_xq_k else self.b_xq;
        const xq_v = if (fuse_qkv and in_v != in_q) self.b_xq_v else self.b_xq;

        try self.verifyMark(cl, .setup);
        try self.profilePrefillMark(cl, visit, 0);
        const projected = fuse_qkv and try self.launchVerifyAttentionProjections(cl, lw, xq_k, xq_v, m);
        if (!projected) try self.dispatchLinear(cl, lw.wq, in_q, self.b_q, m, null, fuse_qkv);
        try self.dispatchLinear(cl, lw.wr, in_q, self.b_r, m, null, true);
        if (!projected) try self.dispatchLinear(cl, lw.wgate, in_q, self.b_gate_attn, m, null, true);
        try self.dispatchLinear(cl, lw.wsink, in_q, self.b_sinks, m, null, true);
        if (!projected) try self.dispatchLinearWithXq(cl, lw.wk, in_k, xq_k, self.b_k_raw, m, null, fuse_qkv or in_k == in_q);
        if (!lw.is_swa) {
            try self.dispatchLinearWithXq(cl, lw.wk_dyn.?, in_k, xq_k, self.b_kd_taps, m, null, true);
        }
        if (!projected) try self.dispatchLinearWithXq(cl, lw.wv, in_v, xq_v, self.b_v_raw, m, null, fuse_qkv or in_v == in_k);
        if (!lw.is_swa) {
            try self.dispatchLinearWithXq(cl, lw.wv_dyn.?, in_v, xq_v, self.b_vd_taps, m, null, true);
        }

        try self.verifyMark(cl, .qkv_gate);
        try self.profilePrefillMark(cl, visit, 1);
        // ShortConv4 on K & V
        const is_prefill = !in_graph and (m > MAX_DECODE_M);
        try self.launchSconv(cl, self.b_k_raw, lw.sc_k, if (lw.is_swa) null else self.b_kd_taps, self.sc_hist_k[visit], self.sc_ring_k[visit], self.b_k, 1024, !lw.is_swa, m, is_prefill);
        try self.launchSconv(cl, self.b_v_raw, lw.sc_v, if (lw.is_swa) null else self.b_vd_taps, self.sc_hist_v[visit], self.sc_ring_v[visit], self.b_v, 1024, !lw.is_swa, m, is_prefill);

        try self.verifyMark(cl, .shortconv);
        const g_idx = mdl.globalIndexForVisit(visit);
        const swa_ring = self.swa_kv[visit];
        const swa_ptr: usize = if (swa_ring) |p| @intFromPtr(p) else 0;
        const pos0: usize = @intCast(self.step_state.pos0);
        const end_pos = pos0 + m;

        if (!lw.is_swa) {
            if (self.kv_mode == .kvq) {
                try self.driver.setArg(self.k_qr, 0, self.b_q);
                try self.driver.setArg(self.k_qr, 1, lw.q_clip);
                try self.driver.setArg(self.k_qr, 2, self.b_r);
                try self.driver.setArg(self.k_qr, 3, lw.r_clip);
                try self.driver.setArg(self.k_qr, 4, self.step_state);
                try self.driver.setArg(self.k_qr, 5, @as(i32, 0));
                try self.driver.launch(cl, self.k_qr, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
                try self.storeKvq(cl, g_idx, m);
            } else if (self.kv_mode != .fp8) {
                // One-shot per-head clipped key DC mean calibration over first 256 tokens at pos0 == 0.
                if (self.calibrating_dc_mean) {
                    try self.driver.setArg(self.k_compute_dc_mean, 0, self.b_k);
                    try self.driver.setArg(self.k_compute_dc_mean, 1, self.d_k_dc_mean);
                    try self.driver.setArg(self.k_compute_dc_mean, 2, g_idx);
                    try self.driver.setArg(self.k_compute_dc_mean, 3, @as(i32, 256));
                    try self.driver.launch(cl, self.k_compute_dc_mean, mdl.NKV, 1, 1, mdl.HD, 1, 1);
                }
                // Global Q/R clip + tau + sink-exact DC bias + orthogonal WHT-128(D * q)
                try self.driver.setArg(self.k_qr_wht, 0, self.b_q);
                try self.driver.setArg(self.k_qr_wht, 1, lw.q_clip);
                try self.driver.setArg(self.k_qr_wht, 2, self.b_r);
                try self.driver.setArg(self.k_qr_wht, 3, lw.r_clip);
                try self.driver.setArg(self.k_qr_wht, 4, self.b_sinks);
                try self.driver.setArg(self.k_qr_wht, 5, self.d_k_dc_mean);
                try self.driver.setArg(self.k_qr_wht, 6, self.step_state);
                try self.driver.setArg(self.k_qr_wht, 7, g_idx);
                try self.driver.launch(cl, self.k_qr_wht, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);

                // Store WHT6 rows, then rebuild every dirty 64-token page summary from the
                // stored KV. A cached-prefix delta can start mid-page (e.g. 26129), so page
                // summaries must never be derived from in-chunk registers only: warm and cold
                // prefill must produce bit-identical page scores (chunk-invariant).
                const store_wht = if (self.kv_mode == .wht6) self.k_kv_store_wht6 else self.k_kv_store_wht4;
                try self.driver.setArg(store_wht, 0, self.b_k);
                try self.driver.setArg(store_wht, 1, self.b_v);
                try self.driver.setArg(store_wht, 2, self.d_k_dc_mean);
                try self.driver.setArg(store_wht, 3, self.step_state);
                try self.driver.setArg(store_wht, 4, g_idx);
                try self.driver.launch(cl, store_wht, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
                if (self.sparse_kv) {
                    try self.driver.appendBarrier(cl);
                    try self.launchKvBoundsUpdate(cl, g_idx, end_pos, false);
                }
            } else {
                // Global FP8 (--kv8): exact Q/R clip + paged FP8_E4M3 store (2,176 B/tok -> 7,710 tok/page).
                try self.driver.setArg(self.k_qr, 0, self.b_q);
                try self.driver.setArg(self.k_qr, 1, lw.q_clip);
                try self.driver.setArg(self.k_qr, 2, self.b_r);
                try self.driver.setArg(self.k_qr, 3, lw.r_clip);
                try self.driver.setArg(self.k_qr, 4, self.step_state);
                try self.driver.setArg(self.k_qr, 5, @as(i32, 0));
                try self.driver.launch(cl, self.k_qr, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);

                try self.driver.setArg(self.k_kv_store, 0, self.b_k);
                try self.driver.setArg(self.k_kv_store, 1, self.b_v);
                try self.driver.setArg(self.k_kv_store, 2, @as(usize, 0));
                try self.driver.setArg(self.k_kv_store, 3, self.step_state);
                try self.driver.setArg(self.k_kv_store, 4, @as(i32, 0));
                try self.driver.setArg(self.k_kv_store, 5, g_idx);
                try self.driver.launch(cl, self.k_kv_store, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
            }
        } else {
            // SWA Q/R L2 Clip + FP8_E4M3 1024-token ring store
            try self.driver.setArg(self.k_qr, 0, self.b_q);
            try self.driver.setArg(self.k_qr, 1, lw.q_clip);
            try self.driver.setArg(self.k_qr, 2, self.b_r);
            try self.driver.setArg(self.k_qr, 3, lw.r_clip);
            try self.driver.setArg(self.k_qr, 4, self.step_state);
            try self.driver.setArg(self.k_qr, 5, @as(i32, 1));
            try self.driver.launch(cl, self.k_qr, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
        }

        const stage_swa = lw.is_swa and m > MAX_DECODE_M and end_pos > SWA_SLOTS;
        const staged_ptr: usize = if (stage_swa) @intFromPtr(self.staged_swa_kv) else 0;
        if (lw.is_swa) {
            const kv_mode: i32 = if (stage_swa) 2 else 1;
            try self.driver.setArg(self.k_kv_store, 0, self.b_k);
            try self.driver.setArg(self.k_kv_store, 1, self.b_v);
            try self.driver.setArg(self.k_kv_store, 2, if (stage_swa) staged_ptr else swa_ptr);
            try self.driver.setArg(self.k_kv_store, 3, self.step_state);
            try self.driver.setArg(self.k_kv_store, 4, kv_mode);
            try self.driver.setArg(self.k_kv_store, 5, g_idx);
            try self.driver.launch(cl, self.k_kv_store, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
        }

        try self.verifyMark(cl, .kv_write);
        try self.profilePrefillMark(cl, visit, 2);
        if (!lw.is_swa and self.kv_mode == .kvq) {
            try self.attendKvq(cl, lw, g_idx, m);
        } else if (use_xmx_fa and is_prefill and self.xmx_max_m > 0) {
            const q_elems: u32 = @intCast(m * 24 * 128);
            try self.driver.setArg(self.k_f32_f16, 0, self.b_q);
            try self.driver.setArg(self.k_f32_f16, 1, self.d_q_f16);
            try self.driver.setArg(self.k_f32_f16, 2, @as(i32, @intCast(q_elems)));
            try self.driver.launch(cl, self.k_f32_f16, (q_elems + 255) / 256, 1, 1, 256, 1, 1);

            if (!lw.is_swa) {
                const pages = try self.stagePagedPrefillKv(cl, @intCast(g_idx), end_pos);
                const tpp: i32 = @intCast(self.kvTokensPerPage());
                if (self.kv_mode != .fp8) {
                    const wht6 = self.kv_mode == .wht6;
                    const kw = if (wht6) self.k_xmx_paged_wht6_fa else self.k_xmx_paged_wht4_fa;
                    try self.driver.setArg(kw, 0, self.d_q_f16);
                    try self.driver.setArg(kw, 1, self.b_r);
                    try self.driver.setArg(kw, 2, lw.rel_pad);
                    try self.driver.setArg(kw, 3, self.b_sinks);
                    try self.driver.setArg(kw, 4, self.b_gate_attn);
                    try self.driver.setArg(kw, 5, pages);
                    try self.driver.setArg(kw, 6, tpp);
                    try self.driver.setArg(kw, 7, self.b_attn_out);
                    try self.driver.setArg(kw, 8, @as(i32, @intCast(m)));
                    try self.driver.setArg(kw, 9, @as(i32, @intCast(end_pos)));
                    try self.driver.setArg(kw, 10, @as(i32, @intCast(pos0)));
                    try self.driver.setArg(kw, 11, g_idx);
                    try self.driver.setArg(kw, 12, @as(i32, mdl.REL_EXTENT));
                    try self.driver.launch(cl, kw, @intCast((m + 31) / 32), if (wht6) mdl.NKV else mdl.NH, 1, if (wht6) 192 else 64, 1, 1);
                } else {
                    const kp = self.k_xmx_paged_fa;
                    try self.driver.setArg(kp, 0, self.d_q_f16);
                    try self.driver.setArg(kp, 1, self.b_r);
                    try self.driver.setArg(kp, 2, lw.rel_pad);
                    try self.driver.setArg(kp, 3, self.b_sinks);
                    try self.driver.setArg(kp, 4, self.b_gate_attn);
                    try self.driver.setArg(kp, 5, pages);
                    try self.driver.setArg(kp, 6, tpp);
                    try self.driver.setArg(kp, 7, self.b_attn_out);
                    try self.driver.setArg(kp, 8, @as(i32, @intCast(m)));
                    try self.driver.setArg(kp, 9, @as(i32, @intCast(end_pos)));
                    try self.driver.setArg(kp, 10, @as(i32, @intCast(pos0)));
                    try self.driver.setArg(kp, 11, @as(i32, 0));
                    try self.driver.setArg(kp, 12, @as(i32, mdl.SWA_WIN));
                    try self.driver.setArg(kp, 13, @as(i32, mdl.REL_EXTENT));
                    try self.driver.launch(cl, kp, @intCast((m + 31) / 32), mdl.NH, 1, 64, 1, 1);
                }
            } else {
                // Align SWA unpack origin down to a global multiple of 16 so every
                // 16-key FlashAttention tile stays invariant across chunk boundaries.
                const k_begin = (pos0 -| (mdl.SWA_WIN - 1)) & ~@as(usize, 15);
                const k_len = end_pos - k_begin;
                try self.driver.setArg(self.k_unpack_kv, 0, swa_ptr);
                try self.driver.setArg(self.k_unpack_kv, 1, self.step_state);
                try self.driver.setArg(self.k_unpack_kv, 2, self.d_k_f16);
                try self.driver.setArg(self.k_unpack_kv, 3, self.d_v_f16);
                try self.driver.setArg(self.k_unpack_kv, 4, @as(i32, 1));
                try self.driver.setArg(self.k_unpack_kv, 5, g_idx);
                try self.driver.setArg(self.k_unpack_kv, 6, @as(i32, @intCast(k_begin)));
                try self.driver.setArg(self.k_unpack_kv, 7, @as(i32, @intCast(k_len)));
                try self.driver.setArg(self.k_unpack_kv, 8, staged_ptr);
                try self.driver.launch(cl, self.k_unpack_kv, @intCast(k_len), 1, 1, 256, 1, 1);

                const kernel = self.k_xmx_fa;
                try self.driver.setArg(kernel, 0, self.d_q_f16);
                try self.driver.setArg(kernel, 1, self.b_r);
                try self.driver.setArg(kernel, 2, lw.rel_pad);
                try self.driver.setArg(kernel, 3, self.b_sinks);
                try self.driver.setArg(kernel, 4, self.b_gate_attn);
                try self.driver.setArg(kernel, 5, self.d_k_f16);
                try self.driver.setArg(kernel, 6, self.d_v_f16);
                try self.driver.setArg(kernel, 7, self.b_attn_out);
                try self.driver.setArg(kernel, 8, @as(i32, @intCast(m)));
                try self.driver.setArg(kernel, 9, @as(i32, @intCast(k_len)));
                try self.driver.setArg(kernel, 10, @as(i32, @intCast(pos0 - k_begin)));
                try self.driver.setArg(kernel, 11, @as(i32, 1));
                try self.driver.setArg(kernel, 12, @as(i32, mdl.SWA_WIN));
                try self.driver.setArg(kernel, 13, @as(i32, mdl.REL_EXTENT));
                try self.driver.launch(cl, kernel, @intCast((m + 31) / 32), mdl.NH, 1, 64, 1, 1);
            }
        } else {
            const staged_decode = if (m <= MAX_DECODE_M and !lw.is_swa) try self.stageDecodeKv(cl, g_idx) else staged_ptr;
            try self.launchDecodeAttention(cl, lw, m, swa_ptr, g_idx, staged_decode);
        }

        if (stage_swa) {
            // The ring keeps only the newest SWA_SLOTS tokens: for chunks wider
            // than the ring (M > 1036) copy just the tail, never wrap twice.
            const ring = swa_ring.?;
            const n = @min(m, SWA_SLOTS);
            const src = m - n;
            const start = (pos0 + src) % SWA_SLOTS;
            const first = @min(n, SWA_SLOTS - start);
            try self.d2d(cl, ring + start * SWA_KV_TOK_BYTES, self.staged_swa_kv + src * SWA_KV_TOK_BYTES, first * SWA_KV_TOK_BYTES);
            if (first < n) try self.d2d(cl, ring, self.staged_swa_kv + (src + first) * SWA_KV_TOK_BYTES, (n - first) * SWA_KV_TOK_BYTES);
        }

        try self.verifyMark(cl, if (lw.is_swa) .swa_attention else .global_attention);
        try self.profilePrefillMark(cl, visit, 3);
        // Output projection + attn_post_conv
        try self.dispatchLinear(cl, lw.wo, self.b_attn_out, self.b_wo_raw, m, null, false);
        try self.verifyMark(cl, .wo);
        try self.profilePrefillMark(cl, visit, 4);
        try self.launchSconv(cl, self.b_wo_raw, lw.sc_attn, null, self.sc_hist_attn[visit], self.sc_ring_attn[visit], self.b_wo, mdl.H, false, m, is_prefill);

        // Attention-Residual block boundary rule
        if (ip % mdl.BLOCK_SIZE == 0) {
            try self.d2d(cl, self.b_blocks + n_blocks.* * block_stride_b, self.b_res, m_bytes);
            n_blocks.* += 1;
            try self.d2d(cl, self.b_cur, self.b_wo, m_bytes);
        } else {
            try self.launchAdd(cl, self.b_res, self.b_wo, self.b_cur, m_stride);
        }

        try self.verifyMark(cl, .shortconv);
        // ---- MoE Sublayer ----
        try self.launchArmix(cl, self.b_blocks, self.b_cur, lw.ffn_res_q, self.b_mlp_in, self.b_res, n_blocks.*, block_stride, 1, m);
        if (has_msgs) {
            const msg = self.b_msgs + 3 * m_bytes;
            try self.driver.setArg(self.k_ctrl_cat, 0, self.b_mlp_in);
            try self.driver.setArg(self.k_ctrl_cat, 1, msg);
            try self.driver.setArg(self.k_ctrl_cat, 2, self.b_cat);
            try self.driver.setArg(self.k_ctrl_cat, 3, self.step_state);
            try self.driver.launch(cl, self.k_ctrl_cat, @intCast(m), 1, 1, 256, 1, 1);

            try self.dispatchLinear(cl, lw.ctrl_down[3].?, self.b_cat, self.b_ctrl_gate, m, null, false);

            if (!self.fp32_routing_glue and self.xmx_max_m > 0 and m >= 32) {
                try self.driver.setArg(self.k_xmx_ctrl_app, 0, self.b_mlp_in);
                try self.driver.setArg(self.k_xmx_ctrl_app, 1, msg);
                try self.driver.setArg(self.k_xmx_ctrl_app, 2, self.b_ctrl_gate);
                try self.driver.setArg(self.k_xmx_ctrl_app, 3, lw.ctrl_gain[3].?);
                try self.driver.setArg(self.k_xmx_ctrl_app, 4, lw.ctrl_forget[3].?);
                try self.driver.setArg(self.k_xmx_ctrl_app, 5, self.b_mlp_in);
                try self.driver.setArg(self.k_xmx_ctrl_app, 6, @as(i32, @intCast(m)));
                try self.driver.launch(cl, self.k_xmx_ctrl_app, @intCast((m + 63) / 64), mdl.H / 128, 1, 256, 1, 1);
            } else {
                const k_ca = if (m >= 16) self.k_ctrl_app_pre else self.k_ctrl_app;
                try self.driver.setArg(k_ca, 0, self.b_mlp_in);
                try self.driver.setArg(k_ca, 1, msg);
                try self.driver.setArg(k_ca, 2, self.b_ctrl_gate);
                try self.driver.setArg(k_ca, 3, lw.ctrl_gain[3].?);
                try self.driver.setArg(k_ca, 4, lw.ctrl_forget[3].?);
                try self.driver.setArg(k_ca, 5, self.b_mlp_in);
                try self.driver.setArg(k_ca, 6, self.step_state);
                try self.driver.launch(cl, k_ca, @intCast(if (m >= 16) (m + 15) / 16 else m), mdl.H / 16, 1, 256, 1, 1);
            }
        }
        const ffn_quantized = m <= MAX_DECODE_M;
        if (ffn_quantized) {
            try self.launchRmsQuant(cl, self.b_mlp_in, lw.ffn_norm, self.b_mlp_in, self.b_xq, mdl.H, m);
        } else {
            try self.launchRms(cl, self.b_mlp_in, lw.ffn_norm, self.b_mlp_in, mdl.H, m, 0);
        }

        try self.verifyMark(cl, .setup);
        // Router Top-8
        try self.dispatchLinear(cl, lw.router_w, self.b_mlp_in, self.b_r_logits, m, null, ffn_quantized);
        try self.driver.setArg(self.k_router, 0, self.b_r_logits);
        try self.driver.setArg(self.k_router, 1, lw.router_b);
        try self.driver.setArg(self.k_router, 2, self.b_topk_idx);
        try self.driver.setArg(self.k_router, 3, self.b_topk_w);
        try self.driver.setArg(self.k_router, 4, self.step_state);
        try self.driver.setArg(self.k_router, 5, mdl.ROUTE_SCALE);
        const turbo = self.turboActive(visit, m);
        const keep: i32 = if (turbo) @intCast(mdl.TOPK) else self.routeKeep(visit, m);
        try self.driver.setArg(self.k_router, 6, @as(i32, @intCast(keep)));
        try self.driver.setArg(self.k_router, 7, @as(i32, @intFromBool(turbo)));
        try self.driver.setArg(self.k_router, 8, @as(i32, @intCast(visit)));
        try self.driver.setArg(self.k_router, 9, self.b_k_topk);
        try self.driver.launch(cl, self.k_router, @intCast(m), 1, 1, 128, 1, 1);

        try self.profilePrefillMark(cl, visit, 5);
        // MoE Expert Execution: 100% GPU resident vs Hybrid CPU+GPU (evicted ONCE layer)
        if (lw.resident_vram) {
            try self.enqueueResidentMoe(cl, lw, m, keep, ffn_quantized, turbo);
        } else {
            try self.verifyMark(cl, .router_plan);
            if (self.verify_audit) |audit| audit.inside_cold_hybrid = true;
            try self.runHybridColdMoe(lw, ip, visit, m, keep, ffn_quantized);
            if (self.verify_audit) |audit| audit.inside_cold_hybrid = false;
            try self.verifyMark(cl, .cold_hybrid);
        }

        try self.verifyMark(cl, .setup);
        try self.profilePrefillMark(cl, visit, 6);
        try self.launchSconv(cl, self.b_moe_raw, lw.sc_mlp, null, self.sc_hist_mlp[visit], self.sc_ring_mlp[visit], self.b_moe_out, mdl.H, false, m, is_prefill);
        try self.verifyMark(cl, .shortconv);
        try self.launchAdd(cl, self.b_res, self.b_moe_out, self.b_cur, m_stride);
        try self.verifyVisitEnd(cl);
    }

    /// High-throughput Out-of-Order (OOO) Torque visit recorder:
    /// Launches all independent projections (Q/K/V/Gate/R/Sink/KDyn/VDyn), 3x loop controllers,
    /// SConv(K/V)+QRClip, and Router+QuantX CONCURRENTLY on all 20 Xe-cores, inserting explicit
    /// `appendBarrier(cl)` ONLY on true data dependencies!
    const Full44Timestamps = [44][3]u64;
    const PrefillTimestamps = [mdl.N_VISITS][11]u64;
    const coda_stage_exps = mdl.N_EXP / 2;
    const prestage_event_slot = 2;

    fn timestampDelta(self: *const Engine, from: u64, to: u64) u64 {
        const bits = @min(self.driver.props.timestamp_valid_bits, 64);
        const mask = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
        return (to -% from) & mask;
    }

    fn profilePrefillMark(self: *Engine, cl: ze.ZeCommandListHandle, visit: usize, mark: usize) !void {
        if (self.prof_prefill) |times| {
            try ze.checkZe(self.driver.f.zeCommandListAppendWriteGlobalTimestamp(cl, &times[visit][mark], null, 0, null));
        }
    }

    const VerifyBucket = enum {
        boundary,
        setup,
        qkv_gate,
        shortconv,
        kv_write,
        swa_attention,
        global_attention,
        wo,
        router_plan,
        moe_gu,
        moe_dn,
        head,
        top128_loopcd,
        readback,
        cold_hybrid,
    };

    const VerifyAudit = struct {
        const capacity = mdl.N_VISITS * 16 + 16;
        times: *[capacity]u64,
        buckets: [capacity]VerifyBucket = undefined,
        coda: [capacity]bool = undefined,
        count: usize = 0,
        in_coda: bool = false,
        inside_cold_hybrid: bool = false,
        visits: usize = 0,
        captured_visits: usize = 0,
    };

    fn verifyMark(self: *Engine, cl: ze.ZeCommandListHandle, bucket: VerifyBucket) !void {
        const audit = self.verify_audit orelse return;
        if (audit.inside_cold_hybrid) return;
        if (audit.count == VerifyAudit.capacity) return error.VerifyAuditOverflow;
        // Order the markers against all preceding and following OOO work.
        if (cl != self.driver.imm_compute) try self.driver.appendBarrier(cl);
        try ze.checkZe(self.driver.f.zeCommandListAppendWriteGlobalTimestamp(cl, &audit.times[audit.count], null, 0, null));
        if (cl != self.driver.imm_compute) try self.driver.appendBarrier(cl);
        audit.buckets[audit.count] = bucket;
        audit.coda[audit.count] = audit.in_coda;
        audit.count += 1;
    }

    fn verifyVisitStart(self: *Engine, cl: ze.ZeCommandListHandle, visit: usize) !void {
        if (self.verify_audit) |audit| {
            audit.in_coda = false;
            try self.verifyMark(cl, .setup);
            audit.in_coda = visit >= 44;
            audit.visits += 1;
        }
    }

    fn verifyVisitEnd(self: *Engine, cl: ze.ZeCommandListHandle) !void {
        try self.verifyMark(cl, .setup);
        if (self.verify_audit) |audit| audit.in_coda = false;
    }

    pub fn auditVerify(self: *Engine, io: std.Io, tokens: []const i32, positions: []const i32, opts: ForwardOpts, tops: []Top128Result) !void {
        // A diagnostic command list owns the marker addresses until syncCompute.
        // The immediate tail drains via syncImm before forward returns.
        const bytes = @sizeOf([VerifyAudit.capacity]u64);
        const mem = try self.pool.allocHostPinned(bytes, 64);
        defer self.pool.freeHostPinned(mem, bytes);
        var audit = VerifyAudit{ .times = @ptrCast(@alignCast(mem)) };
        self.verify_audit = &audit;
        defer self.verify_audit = null;
        try self.driver.syncImm();
        const start = std.Io.Clock.awake.now(io);
        try self.forward(tokens, positions, opts, tops);
        const wall_ms = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        const expected_visits = mdl.N_VISITS;
        if (audit.visits != expected_visits) return error.IncompleteVerifyAudit;
        const tick_ms = @as(f64, @floatFromInt(self.driver.props.timer_resolution)) / 1e6;
        var buckets: [@typeInfo(VerifyBucket).@"enum".field_names.len]f64 = @splat(0);
        var coda_ms: f64 = 0;
        for (1..audit.count) |i| {
            const ms = @as(f64, @floatFromInt(self.timestampDelta(audit.times[i - 1], audit.times[i]))) * tick_ms;
            buckets[@backingInt(audit.buckets[i])] += ms;
            if (audit.coda[i]) coda_ms += ms;
        }
        var attributed: f64 = 0;
        std.debug.print("verify audit M={d} visits={d} captured_visits={d} markers={d}\n", .{ tokens.len, audit.visits, audit.captured_visits, audit.count });
        for (@typeInfo(VerifyBucket).@"enum".field_names[1..], 1..) |name, index| {
            const ms = buckets[index];
            attributed += ms;
            std.debug.print("  {s}: {d:.3} ms\n", .{ name, ms });
        }
        std.debug.print("  Coda visits 44..47 subtotal (included above): {d:.3} ms\n", .{coda_ms});
        std.debug.print("  Graph submit / host sync / capture / other host: {d:.3} ms\n  Total synchronized wall: {d:.3} ms\n", .{ wall_ms - attributed, wall_ms });
        if (self.torque_enabled and audit.captured_visits == 0)
            std.debug.print("  Merged graph unavailable; fallback visits audited on the immediate queue.\n", .{});
    }

    pub fn profilePrefill4096(self: *Engine, io: std.Io, loopcd: bool) !void {
        const bytes = @sizeOf(PrefillTimestamps);
        const mem = try self.pool.allocHostPinned(bytes, 64);
        defer self.pool.freeHostPinned(mem, bytes);
        self.prof_prefill = @ptrCast(@alignCast(mem));
        defer self.prof_prefill = null;
        self.prof_prefill_ticks = @splat(0);
        self.prof_prestage_ticks = 0;
        self.prof_dma_wait_ns = 0;
        self.prof_prestage_wait_ns = 0;
        self.prof_prestage_hits = 0;
        self.prof_io = io;
        defer self.prof_io = null;
        var tokens: [4096]i32 = undefined;
        for (&tokens, 0..) |*token, i| token.* = @intCast(100 + i % 500);
        try self.resetState();
        var top: Top128Result = .{};
        const start = std.Io.Clock.awake.now(io);
        try self.prefill(&tokens, 0, .{ .record_draft = true, .loopcd = loopcd }, &top);
        const wall = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        const ms_per_tick = @as(f64, @floatFromInt(self.driver.props.timer_resolution)) / 1e6;
        std.debug.print("  pp4096 measured stages: QKV+Wo={d:.1} ms, Attention={d:.1} ms, MoE={d:.1} ms (incl. cold waits), other cold DMA host wait={d:.2} ms, pre-stage hits={d}, pre-stage GPU fence={d:.3} ms, pre-stage host wait={d:.3} ms, wall={d:.1} ms\n", .{
            @as(f64, @floatFromInt(self.prof_prefill_ticks[0])) * ms_per_tick,
            @as(f64, @floatFromInt(self.prof_prefill_ticks[1])) * ms_per_tick,
            @as(f64, @floatFromInt(self.prof_prefill_ticks[2])) * ms_per_tick,
            @as(f64, @floatFromInt(self.prof_dma_wait_ns)) / 1e6,
            self.prof_prestage_hits,
            @as(f64, @floatFromInt(self.prof_prestage_ticks)) * ms_per_tick,
            @as(f64, @floatFromInt(self.prof_prestage_wait_ns)) / 1e6,
            wall,
        });
    }

    fn profileVisitMark(self: *Engine, cl: ze.ZeCommandListHandle, visit: usize, mark: usize) !void {
        if (self.prof_full44) |times| {
            try ze.checkZe(self.driver.f.zeCommandListAppendWriteGlobalTimestamp(cl, &times[visit][mark], null, 0, null));
            try self.driver.appendBarrier(cl);
        }
    }

    fn profileGraphPhases(self: *Engine, m: usize) !void {
        if (self.merged_graphs[m] == null) return;
        const mem = try self.pool.allocHostPinned(@sizeOf(Full44Timestamps), 64);
        defer self.pool.freeHostPinned(mem, @sizeOf(Full44Timestamps));
        const times: *Full44Timestamps = @ptrCast(@alignCast(mem));
        _ = self.driver.f.zeCommandListDestroy(self.merged_graphs[m].?);
        self.merged_graphs[m] = null;
        self.prof_full44 = times;
        defer {
            self.prof_full44 = null;
            if (self.merged_graphs[m]) |graph| _ = self.driver.f.zeCommandListDestroy(graph);
            self.merged_graphs[m] = null;
        }
        try self.resetState();
        const toks = [_]i32{ 100, 500, 1200, 3400, 3800, 5000, 8000, 10000 };
        const positions = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        try self.forward(toks[0..m], positions[0..m], .{ .compute_logits = false }, null);
        const mask: u64 = @as(u64, std.math.maxInt(u64)) >> @as(u6, @intCast(64 - self.driver.props.timestamp_valid_bits));
        var attn: u64 = 0;
        var moe: u64 = 0;
        for (times) |t| {
            attn += (t[1] -% t[0]) & mask;
            moe += (t[2] -% t[1]) & mask;
        }
        const tick_ms = @as(f64, @floatFromInt(self.driver.props.timer_resolution)) / 1e6;
        std.debug.print("  M={d} Full44 stage timestamps: Attention/setup={d:.2} ms, MoE/residual={d:.2} ms\n", .{
            m, @as(f64, @floatFromInt(attn)) * tick_ms, @as(f64, @floatFromInt(moe)) * tick_ms,
        });
    }

    fn enqueueVisitOoo(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        ip: usize,
        visit: usize,
        has_msgs: bool,
        m: usize,
        n_blocks: *usize,
        record_draft: bool,
    ) !void {
        const lw = &self.model.layers[ip];
        const m_stride = m * mdl.H;
        const m_bytes = m_stride * 4;
        const block_stride = self.cur_block_stride;
        const block_stride_b = block_stride * 4;

        try self.verifyVisitStart(cl, visit);
        try self.profileVisitMark(cl, visit, 0);
        // Group A: DFlash 2 tap + Armix (or ip==0 copy) concurrently
        if (record_draft and self.model.hasDraft()) {
            inline for (0..3) |ti| {
                if (visit == mdl.DRAFT_TAPS[ti]) {
                    try self.d2d(cl, self.b_taps4 + ti * m_bytes, self.b_cur, m_bytes);
                }
            }
        }
        if (ip == 0) {
            try self.d2d(cl, self.b_res, self.b_cur, m_bytes);
            try self.d2d(cl, self.b_in3, self.b_cur, m_bytes);
        } else {
            const nq: usize = if (lw.is_swa) 1 else 3;
            try self.launchArmix(cl, self.b_blocks, self.b_cur, lw.attn_res_q.?, self.b_in3, self.b_res, n_blocks.*, block_stride, nq, m);
        }
        try self.driver.appendBarrier(cl);

        if (ip > 0 and lw.is_swa and has_msgs) {
            try self.d2d(cl, self.b_in3 + m_bytes, self.b_in3, m_bytes);
            try self.d2d(cl, self.b_in3 + 2 * m_bytes, self.b_in3, m_bytes);
            try self.driver.appendBarrier(cl);
        }

        // Group B: 3x Cross-Pass Loop Controllers (ALL 3 Q/K/V CONCURRENTLY!)
        if (has_msgs) {
            const cats = [3][*]u8{ self.b_cat, self.b_cat_k, self.b_cat_v };
            const cgs = [3][*]u8{ self.b_ctrl_gate, self.b_cg_k, self.b_cg_v };
            for (0..3) |j| {
                try self.driver.setArg(self.k_ctrl_cat, 0, self.b_in3 + j * m_bytes);
                try self.driver.setArg(self.k_ctrl_cat, 1, self.b_msgs + j * m_bytes);
                try self.driver.setArg(self.k_ctrl_cat, 2, cats[j]);
                try self.driver.setArg(self.k_ctrl_cat, 3, self.step_state);
                try self.driver.launch(cl, self.k_ctrl_cat, @intCast(m), 1, 1, 256, 1, 1);
            }
            try self.driver.appendBarrier(cl);

            for (0..3) |j| {
                try self.dispatchLinear(cl, lw.ctrl_down[j].?, cats[j], cgs[j], m, null, false);
            }
            try self.driver.appendBarrier(cl);

            for (0..3) |j| {
                const inp = self.b_in3 + j * m_bytes;
                try self.driver.setArg(self.k_ctrl_app, 0, inp);
                try self.driver.setArg(self.k_ctrl_app, 1, self.b_msgs + j * m_bytes);
                try self.driver.setArg(self.k_ctrl_app, 2, cgs[j]);
                try self.driver.setArg(self.k_ctrl_app, 3, lw.ctrl_gain[j].?);
                try self.driver.setArg(self.k_ctrl_app, 4, lw.ctrl_forget[j].?);
                try self.driver.setArg(self.k_ctrl_app, 5, inp);
                try self.driver.setArg(self.k_ctrl_app, 6, self.step_state);
                try self.driver.launch(cl, self.k_ctrl_app, @intCast(m), mdl.H / 16, 1, 256, 1, 1);
            }
            try self.driver.appendBarrier(cl);
        }

        const in_q = self.b_in3;
        const in_k = if (lw.is_swa and !has_msgs) self.b_in3 else self.b_in3 + m_bytes;
        const in_v = if (lw.is_swa and !has_msgs) self.b_in3 else self.b_in3 + 2 * m_bytes;
        const xq_k = if (in_k == in_q) self.b_xq else self.b_xq_k;
        const xq_v = if (in_v == in_q) self.b_xq else self.b_xq_v;

        // Group B+C FUSED: Input RMSNorm + ActQuant_Q8_32 in ONE kernel (eliminates 44+ barriers & VRAM roundtrips!)
        if (has_msgs) {
            const norm_ptrs = [3][*]u8{
                if (lw.is_swa) lw.attn_norm.? else lw.q_in_norm.?,
                if (lw.is_swa) lw.attn_norm.? else lw.k_in_norm.?,
                if (lw.is_swa) lw.attn_norm.? else lw.v_in_norm.?,
            };
            const xqs = [3][*]u8{ self.b_xq, self.b_xq_k, self.b_xq_v };
            for (0..3) |j| {
                const inp = self.b_in3 + j * m_bytes;
                try self.launchRmsQuant(cl, inp, norm_ptrs[j], inp, xqs[j], mdl.H, m);
            }
            try self.driver.appendBarrier(cl);
        } else if (lw.is_swa) {
            try self.launchRmsQuant(cl, self.b_in3, lw.attn_norm.?, self.b_in3, self.b_xq, mdl.H, m);
            try self.driver.appendBarrier(cl);
        } else {
            try self.launchRmsQuant(cl, self.b_in3 + 0 * m_bytes, lw.q_in_norm.?, self.b_in3 + 0 * m_bytes, self.b_xq, mdl.H, m);
            try self.launchRmsQuant(cl, self.b_in3 + 1 * m_bytes, lw.k_in_norm.?, self.b_in3 + 1 * m_bytes, self.b_xq_k, mdl.H, m);
            try self.launchRmsQuant(cl, self.b_in3 + 2 * m_bytes, lw.v_in_norm.?, self.b_in3 + 2 * m_bytes, self.b_xq_v, mdl.H, m);
            try self.driver.appendBarrier(cl);
        }

        try self.verifyMark(cl, .setup);
        // The four projections retain independent inputs and quantization.
        if (!try self.launchVerifyAttentionProjections(cl, lw, xq_k, xq_v, m)) {
            try self.dispatchLinearWithXq(cl, lw.wq, in_q, self.b_xq, self.b_q, m, null, true);
            try self.dispatchLinearWithXq(cl, lw.wk, in_k, xq_k, self.b_k_raw, m, null, true);
            try self.dispatchLinearWithXq(cl, lw.wv, in_v, xq_v, self.b_v_raw, m, null, true);
            try self.dispatchLinearWithXq(cl, lw.wgate, in_q, self.b_xq, self.b_gate_attn, m, null, true);
        }
        try self.dispatchLinearWithXq(cl, lw.wr, in_q, self.b_xq, self.b_r, m, null, true);
        try self.dispatchLinearWithXq(cl, lw.wsink, in_q, self.b_xq, self.b_sinks, m, null, true);
        if (!lw.is_swa) {
            try self.dispatchLinearWithXq(cl, lw.wk_dyn.?, in_k, xq_k, self.b_kd_taps, m, null, true);
            try self.dispatchLinearWithXq(cl, lw.wv_dyn.?, in_v, xq_v, self.b_vd_taps, m, null, true);
        }
        try self.driver.appendBarrier(cl);

        try self.verifyMark(cl, .qkv_gate);
        // Group E: ShortConv4(K) + ShortConv4(V) + QRClip ALL 3 CONCURRENTLY!
        const g_idx = mdl.globalIndexForVisit(visit);
        try self.launchSconv(cl, self.b_k_raw, lw.sc_k, if (lw.is_swa) null else self.b_kd_taps, self.sc_hist_k[visit], self.sc_ring_k[visit], self.b_k, 1024, !lw.is_swa, m, false);
        try self.launchSconv(cl, self.b_v_raw, lw.sc_v, if (lw.is_swa) null else self.b_vd_taps, self.sc_hist_v[visit], self.sc_ring_v[visit], self.b_v, 1024, !lw.is_swa, m, false);
        if (!lw.is_swa and self.kv_mode != .fp8 and self.kv_mode != .kvq) {
            try self.driver.setArg(self.k_qr_wht, 0, self.b_q);
            try self.driver.setArg(self.k_qr_wht, 1, lw.q_clip);
            try self.driver.setArg(self.k_qr_wht, 2, self.b_r);
            try self.driver.setArg(self.k_qr_wht, 3, lw.r_clip);
            try self.driver.setArg(self.k_qr_wht, 4, self.b_sinks);
            try self.driver.setArg(self.k_qr_wht, 5, self.d_k_dc_mean);
            try self.driver.setArg(self.k_qr_wht, 6, self.step_state);
            try self.driver.setArg(self.k_qr_wht, 7, g_idx);
            try self.driver.launch(cl, self.k_qr_wht, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
        } else {
            try self.driver.setArg(self.k_qr, 0, self.b_q);
            try self.driver.setArg(self.k_qr, 1, lw.q_clip);
            try self.driver.setArg(self.k_qr, 2, self.b_r);
            try self.driver.setArg(self.k_qr, 3, lw.r_clip);
            try self.driver.setArg(self.k_qr, 4, self.step_state);
            try self.driver.setArg(self.k_qr, 5, @as(i32, if (lw.is_swa) 1 else 0));
            try self.driver.launch(cl, self.k_qr, @intCast(m), mdl.NH, 1, mdl.HD, 1, 1);
        }
        try self.driver.appendBarrier(cl);

        try self.verifyMark(cl, .shortconv);
        // KV Store -> WHT-2bit page summary tail update -> Attention -> QuantX -> Wo -> SConv(Wo)
        const swa_ptr: usize = if (self.swa_kv[visit]) |p| @intFromPtr(p) else 0;
        if (!lw.is_swa and self.kv_mode == .kvq) {
            try self.storeKvq(cl, g_idx, m);
        } else if (!lw.is_swa and self.kv_mode != .fp8) {
            const store_wht = if (self.kv_mode == .wht6) self.k_kv_store_wht6 else self.k_kv_store_wht4;
            try self.driver.setArg(store_wht, 0, self.b_k);
            try self.driver.setArg(store_wht, 1, self.b_v);
            try self.driver.setArg(store_wht, 2, self.d_k_dc_mean);
            try self.driver.setArg(store_wht, 3, self.step_state);
            try self.driver.setArg(store_wht, 4, g_idx);
            try self.driver.launch(cl, store_wht, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
            try self.driver.appendBarrier(cl);
            if (self.sparse_kv and self.kv_mode == .wht4) try self.launchKvBoundsUpdate(cl, g_idx, 0, true);
        } else {
            try self.driver.setArg(self.k_kv_store, 0, self.b_k);
            try self.driver.setArg(self.k_kv_store, 1, self.b_v);
            try self.driver.setArg(self.k_kv_store, 2, if (lw.is_swa) swa_ptr else @as(usize, 0));
            try self.driver.setArg(self.k_kv_store, 3, self.step_state);
            try self.driver.setArg(self.k_kv_store, 4, @as(i32, if (lw.is_swa) 1 else 0));
            try self.driver.setArg(self.k_kv_store, 5, g_idx);
            try self.driver.launch(cl, self.k_kv_store, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
            try self.driver.appendBarrier(cl);
        }

        try self.verifyMark(cl, .kv_write);
        if (!lw.is_swa and self.kv_mode == .kvq) {
            try self.attendKvq(cl, lw, g_idx, m);
        } else {
            const staged_decode = try self.stageDecodeKv(cl, g_idx);
            if (staged_decode != 0) try self.driver.appendBarrier(cl);
            try self.launchDecodeAttention(cl, lw, m, swa_ptr, g_idx, staged_decode);
        }
        try self.driver.appendBarrier(cl);

        try self.verifyMark(cl, if (lw.is_swa) .swa_attention else .global_attention);
        try self.quantizeX(cl, self.b_attn_out, self.b_xq, m, lw.wo.cols);
        try self.driver.appendBarrier(cl);
        try self.dispatchLinearWithXq(cl, lw.wo, self.b_attn_out, self.b_xq, self.b_wo_raw, m, null, true);
        try self.driver.appendBarrier(cl);
        try self.verifyMark(cl, .wo);
        try self.launchSconv(cl, self.b_wo_raw, lw.sc_attn, null, self.sc_hist_attn[visit], self.sc_ring_attn[visit], self.b_wo, mdl.H, false, m, false);
        try self.driver.appendBarrier(cl);

        if (ip % mdl.BLOCK_SIZE == 0) {
            try self.d2d(cl, self.b_blocks + n_blocks.* * block_stride_b, self.b_res, m_bytes);
            n_blocks.* += 1;
            try self.d2d(cl, self.b_cur, self.b_wo, m_bytes);
        } else {
            try self.launchAdd(cl, self.b_res, self.b_wo, self.b_cur, m_stride);
        }
        try self.driver.appendBarrier(cl);
        try self.verifyMark(cl, .shortconv);
        try self.profileVisitMark(cl, visit, 1);

        // ---- MoE Sublayer ----
        try self.launchArmix(cl, self.b_blocks, self.b_cur, lw.ffn_res_q, self.b_mlp_in, self.b_res, n_blocks.*, block_stride, 1, m);
        try self.driver.appendBarrier(cl);
        if (has_msgs) {
            const msg = self.b_msgs + 3 * m_bytes;
            try self.driver.setArg(self.k_ctrl_cat, 0, self.b_mlp_in);
            try self.driver.setArg(self.k_ctrl_cat, 1, msg);
            try self.driver.setArg(self.k_ctrl_cat, 2, self.b_cat);
            try self.driver.setArg(self.k_ctrl_cat, 3, self.step_state);
            try self.driver.launch(cl, self.k_ctrl_cat, @intCast(m), 1, 1, 256, 1, 1);
            try self.driver.appendBarrier(cl);

            try self.dispatchLinear(cl, lw.ctrl_down[3].?, self.b_cat, self.b_ctrl_gate, m, null, false);
            try self.driver.appendBarrier(cl);

            try self.driver.setArg(self.k_ctrl_app, 0, self.b_mlp_in);
            try self.driver.setArg(self.k_ctrl_app, 1, msg);
            try self.driver.setArg(self.k_ctrl_app, 2, self.b_ctrl_gate);
            try self.driver.setArg(self.k_ctrl_app, 3, lw.ctrl_gain[3].?);
            try self.driver.setArg(self.k_ctrl_app, 4, lw.ctrl_forget[3].?);
            try self.driver.setArg(self.k_ctrl_app, 5, self.b_mlp_in);
            try self.driver.setArg(self.k_ctrl_app, 6, self.step_state);
            try self.driver.launch(cl, self.k_ctrl_app, @intCast(m), mdl.H / 16, 1, 256, 1, 1);
            try self.driver.appendBarrier(cl);
        }
        // Fused FFN RMSNorm + ActQuant_Q8_32 (writes BOTH b_mlp_in for Router AND b_xq for MoE in 1 kernel!)
        try self.launchRmsQuant(cl, self.b_mlp_in, lw.ffn_norm, self.b_mlp_in, self.b_xq, mdl.H, m);
        try self.driver.appendBarrier(cl);

        try self.verifyMark(cl, .setup);
        try self.dispatchLinear(cl, lw.router_w, self.b_mlp_in, self.b_r_logits, m, null, false);
        try self.driver.appendBarrier(cl);

        try self.driver.setArg(self.k_router, 0, self.b_r_logits);
        try self.driver.setArg(self.k_router, 1, lw.router_b);
        try self.driver.setArg(self.k_router, 2, self.b_topk_idx);
        try self.driver.setArg(self.k_router, 3, self.b_topk_w);
        try self.driver.setArg(self.k_router, 4, self.step_state);
        try self.driver.setArg(self.k_router, 5, mdl.ROUTE_SCALE);
        const turbo = self.turboActive(visit, m);
        const keep: i32 = if (turbo) @intCast(mdl.TOPK) else self.routeKeep(visit, m);
        try self.driver.setArg(self.k_router, 6, @as(i32, @intCast(keep)));
        try self.driver.setArg(self.k_router, 7, @as(i32, @intFromBool(turbo)));
        try self.driver.setArg(self.k_router, 8, @as(i32, @intCast(visit)));
        try self.driver.setArg(self.k_router, 9, self.b_k_topk);
        try self.driver.launch(cl, self.k_router, @intCast(m), 1, 1, 128, 1, 1);
        try self.driver.appendBarrier(cl);

        // Resident MoE (already quantized b_xq!)
        const P = m * mdl.TOPK;
        if (m == 1 and !turbo and !lw.dn_type.packedExpert() and !lw.gu_type.packedExpert()) {
            try self.verifyMark(cl, .router_plan);
            const kgu = self.moeGuKernelFor(lw.gu_type);
            const lx = moeGuLxFor(lw.gu_type);
            try self.driver.setArg(kgu, 0, lw.gu_vram.?);
            try self.driver.setArg(kgu, 1, self.b_topk_idx);
            try self.driver.setArg(kgu, 2, self.b_xq);
            try self.driver.setArg(kgu, 3, self.model.iq_grids_dev);
            try self.driver.setArg(kgu, 4, self.b_moe_h);
            try self.driver.setArg(kgu, 5, lw.gu_exp_bytes);
            try self.driver.setArg(kgu, 6, lw.gu_row_bytes);
            try self.driver.launch(cl, kgu, @intCast(keep), @as(u32, @intCast(mdl.I)) / (lx / 16), 1, lx, 1, 1);
            try self.driver.appendBarrier(cl);

            try self.verifyMark(cl, .moe_gu);
            try self.quantizeX(cl, self.b_moe_h, self.b_hq, 8, mdl.I);
            try self.driver.appendBarrier(cl);

            const kdn = switch (lw.dn_type) {
                .q2_0 => self.k_moe_dn_q2_0,
                .nvfp4 => self.k_moe_dn_nvfp4,
                else => self.k_moe_dn_iq4nl,
            };
            try self.driver.setArg(kdn, 0, lw.dn_vram.?);
            try self.driver.setArg(kdn, 1, self.b_topk_idx);
            try self.driver.setArg(kdn, 2, self.b_topk_w);
            try self.driver.setArg(kdn, 3, self.b_hq);
            try self.driver.setArg(kdn, 4, self.b_moe_yp);
            try self.driver.setArg(kdn, 5, lw.dn_exp_bytes);
            try self.driver.setArg(kdn, 6, lw.dn_row_bytes);
            try self.driver.setArg(kdn, 7, @as(i32, 8));
            if (lw.dn_type == .nvfp4) {
                const sc_ptr: usize = if (lw.dn_scale) |p| @intFromPtr(p) else 0;
                try self.driver.setArg(kdn, 8, sc_ptr);
            }
            try self.driver.launch(cl, kdn, @intCast(keep), mdl.H / 4, 1, 64, 1, 1);
            try self.driver.appendBarrier(cl);
        } else {
            const max_ug: u32 = @intCast(@min(mdl.N_EXP, P));
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);
            try self.driver.appendBarrier(cl);

            try self.verifyMark(cl, .router_plan);
            try self.launchGroupedMoe(cl, lw.gu_vram.?, lw.dn_vram.?, lw, lw.dn_scale, max_ug, P, true, m < 6);
        }

        try self.verifyMark(cl, .moe_dn);
        try self.driver.setArg(self.k_moe_red, 0, self.b_moe_yp);
        try self.driver.setArg(self.k_moe_red, 1, self.b_moe_raw);
        try self.driver.setArg(self.k_moe_red, 2, self.step_state);
        try self.driver.setArg(self.k_moe_red, 3, self.b_k_topk);
        try self.driver.launch(cl, self.k_moe_red, @intCast(m), (mdl.H + 255) / 256, 1, 256, 1, 1);
        try self.driver.appendBarrier(cl);

        try self.verifyMark(cl, .setup);
        try self.launchSconv(cl, self.b_moe_raw, lw.sc_mlp, null, self.sc_hist_mlp[visit], self.sc_ring_mlp[visit], self.b_moe_out, mdl.H, false, m, false);
        try self.driver.appendBarrier(cl);
        try self.verifyMark(cl, .shortconv);
        try self.launchAdd(cl, self.b_res, self.b_moe_out, self.b_cur, m_stride);
        try self.driver.appendBarrier(cl);
        try self.verifyVisitEnd(cl);
        try self.profileVisitMark(cl, visit, 2);
    }

    fn moeGuKernelFor(self: *const Engine, t: gguf.GgmlType) ze.ZeKernelHandle {
        return switch (t) {
            .iq3_s => self.k_moe_gu_iq3s,
            .iq3_xxs => self.k_moe_gu_iq3xxs,
            .iq2_xxs => self.k_moe_gu_iq2xxs,
            .iq2_xs => self.k_moe_gu_iq2xs,
            .iq2_s => self.k_moe_gu_iq2s,
            .iq1_s => self.k_moe_gu_iq1s,
            .iq1_m => self.k_moe_gu_iq1m,
            else => self.k_moe_gu_iq3s,
        };
    }

    fn moeGuGrpKernelFor(self: *const Engine, t: gguf.GgmlType, micro: bool) ze.ZeKernelHandle {
        if (micro) {
            return switch (t) {
                .iq3_s => self.k_moe_gu_grp2_iq3s,
                .iq3_xxs => self.k_moe_gu_grp2_iq3xxs,
                .iq2_xxs => self.k_moe_gu_grp2_iq2xxs,
                .iq2_xs => self.k_moe_gu_grp2_iq2xs,
                .iq2_s => self.k_moe_gu_grp2_iq2s,
                .iq1_s => self.k_moe_gu_grp2_iq1s,
                .iq1_m => self.k_moe_gu_grp2_iq1m,
                else => self.k_moe_gu_grp2_iq3s,
            };
        }
        return switch (t) {
            .iq3_s => self.k_moe_gu_grp_iq3s,
            .iq3_xxs => self.k_moe_gu_grp_iq3xxs,
            .iq2_xxs => self.k_moe_gu_grp_iq2xxs,
            .iq2_xs => self.k_moe_gu_grp_iq2xs,
            .iq2_s => self.k_moe_gu_grp_iq2s,
            .iq1_s => self.k_moe_gu_grp_iq1s,
            .iq1_m => self.k_moe_gu_grp_iq1m,
            else => self.k_moe_gu_grp_iq3s,
        };
    }

    fn xmxMoeGuKernelFor(self: *const Engine, t: gguf.GgmlType) ze.ZeKernelHandle {
        return switch (t) {
            .iq3_s => self.k_xmx_moe_gu_iq3s,
            .iq3_xxs => self.k_xmx_moe_gu_iq3xxs,
            .iq2_xxs => self.k_xmx_moe_gu_iq2xxs,
            .iq2_xs => self.k_xmx_moe_gu_iq2xs,
            .iq2_s => self.k_xmx_moe_gu_iq2s,
            .iq1_s => self.k_xmx_moe_gu_iq1s,
            .iq1_m => self.k_xmx_moe_gu_iq1m,
            else => self.k_xmx_moe_gu_iq3s,
        };
    }

    fn xmxMoeDnKernelFor(self: *const Engine, t: gguf.GgmlType) ze.ZeKernelHandle {
        return switch (t) {
            .q2_0 => self.k_xmx_moe_dn_q2_0,
            .nvfp4 => self.k_xmx_moe_dn_nvfp4,
            else => self.k_xmx_moe_dn_iq4nl,
        };
    }

    fn prepareXmxMoeInput(self: *Engine, cl: ze.ZeCommandListHandle, m: usize) !void {
        const n_elem: u32 = @intCast(m * mdl.H);
        try self.driver.setArg(self.k_f32_f16, 0, self.b_mlp_in);
        try self.driver.setArg(self.k_f32_f16, 1, self.d_a_f16);
        try self.driver.setArg(self.k_f32_f16, 2, n_elem);
        try self.driver.launch(cl, self.k_f32_f16, (n_elem + 255) / 256, 1, 1, 256, 1, 1);
    }

    fn moeBm32Kernels(self: *Engine, lw: *const mdl.LayerWeights, m: usize) ?struct { gu: ze.ZeKernelHandle, dn: ze.ZeKernelHandle } {
        if (!self.bm32_prefill or m < 64) return null;
        const gu: usize = switch (lw.gu_type) {
            .z_gu_iq2_s => 0,
            .z_gu_iq2_xxs => 1,
            .z_gu_iq2_xs => 2,
            .z_gu_iq1_s => 3,
            .z_gu_iq1_m => 4,
            .z_gu_iq3xxs => 5,
            else => return null,
        };
        const dn: usize = switch (lw.dn_type) {
            .z_dn_q2_0 => 0,
            .z_dn_iq4_nl => 1,
            else => return null,
        };
        return .{ .gu = self.k_xmx_moe_gu_bm32[gu], .dn = self.k_xmx_moe_dn_bm32[dn] };
    }

    fn prepareGroupedMoeInput(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, m: usize) !void {
        if (self.moeBm32Kernels(lw, m) != null) {
            try self.quantizeX(cl, self.b_mlp_in, self.b_xq, m, mdl.H);
        } else {
            try self.prepareXmxMoeInput(cl, m);
        }
    }

    /// Grouped prefill uses the same expert plan for both projections.
    fn launchGroupedMoeXmx(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        gu_ptr: [*]u8,
        dn_ptr: [*]u8,
        lw: *const mdl.LayerWeights,
        dn_scale_ptr: ?[*]u8,
        max_ug: u32,
        m: usize,
    ) !void {
        const bm32 = self.moeBm32Kernels(lw, m);
        const gz: u32 = @min(4, @as(u32, @intCast((m + 63) / 64)));
        const n_tile: u32 = 128;
        const threads: u32 = if (bm32 != null) 128 else 256;
        const kgu = if (bm32) |k| k.gu else self.xmxMoeGuKernelFor(lw.gu_type.native());
        try self.driver.setArg(kgu, 0, gu_ptr);
        try self.driver.setArg(kgu, 1, self.b_u_exp);
        try self.driver.setArg(kgu, 2, self.b_u_off);
        try self.driver.setArg(kgu, 3, self.b_u_cnt);
        try self.driver.setArg(kgu, 4, self.b_sorted_pids);
        try self.driver.setArg(kgu, 5, if (bm32 != null) self.b_xq else self.d_a_f16);
        try self.driver.setArg(kgu, 6, self.model.iq_grids_dev);
        try self.driver.setArg(kgu, 7, if (bm32 != null) self.b_hq else self.b_moe_h);
        try self.driver.setArg(kgu, 8, self.b_n_uniq);
        try self.driver.setArg(kgu, 9, lw.gu_exp_bytes);
        try self.driver.setArg(kgu, 10, lw.gu_row_bytes | (@as(u64, @intFromBool(bm32 == null and lw.gu_type.packedExpert())) << 63));
        if (bm32 == null) try self.driver.setArg(kgu, 11, @as(i32, 0));
        try self.driver.launch(cl, kgu, max_ug, @as(u32, @intCast(mdl.I)) / n_tile, gz, threads, 1, 1);

        const kdn = if (bm32) |k| k.dn else self.xmxMoeDnKernelFor(lw.dn_type.native());
        try self.driver.setArg(kdn, 0, dn_ptr);
        try self.driver.setArg(kdn, 1, self.b_u_exp);
        try self.driver.setArg(kdn, 2, self.b_u_off);
        try self.driver.setArg(kdn, 3, self.b_u_cnt);
        try self.driver.setArg(kdn, 4, self.b_sorted_pids);
        try self.driver.setArg(kdn, 5, self.b_topk_w);
        try self.driver.setArg(kdn, 6, if (bm32 != null) self.b_hq else self.b_moe_h);
        try self.driver.setArg(kdn, 7, self.b_moe_yp);
        try self.driver.setArg(kdn, 8, self.b_n_uniq);
        try self.driver.setArg(kdn, 9, lw.dn_exp_bytes);
        try self.driver.setArg(kdn, 10, lw.dn_row_bytes | (@as(u64, @intFromBool(bm32 == null and lw.dn_type.packedExpert())) << 63));
        if (lw.dn_type.native() == .nvfp4) {
            const sc_ptr: usize = if (dn_scale_ptr) |p| @intFromPtr(p) else 0;
            try self.driver.setArg(kdn, 11, sc_ptr);
        }
        try self.driver.launch(cl, kdn, max_ug, @as(u32, @intCast(mdl.H)) / n_tile, gz, threads, 1, 1);
    }

    fn launchMoeGu(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        gu_ptr: [*]u8,
        lw: *const mdl.LayerWeights,
        max_ug: u32,
        micro: bool,
    ) !void {
        const kgu = switch (lw.gu_type) {
            .z_gu_iq3xxs => self.k_moe_gu_grp_zeink_iq3xxs,
            .z_gu_iq2_s => self.k_moe_gu_grp_zeink_iq2s,
            .z_gu_iq2_xxs => self.k_moe_gu_grp_zeink_iq2xxs,
            .z_gu_iq2_xs => self.k_moe_gu_grp_zeink_iq2xs,
            .z_gu_iq1_s => self.k_moe_gu_grp_zeink_iq1s,
            .z_gu_iq1_m => self.k_moe_gu_grp_zeink_iq1m,
            else => self.moeGuGrpKernelFor(lw.gu_type, micro),
        };
        const lx_gu: u32 = moeGuLxFor(lw.gu_type.native());
        try self.driver.setArg(kgu, 0, gu_ptr);
        try self.driver.setArg(kgu, 1, self.b_u_exp);
        try self.driver.setArg(kgu, 2, self.b_u_off);
        try self.driver.setArg(kgu, 3, self.b_u_cnt);
        try self.driver.setArg(kgu, 4, self.b_sorted_pids);
        try self.driver.setArg(kgu, 5, self.b_xq);
        try self.driver.setArg(kgu, 6, self.model.iq_grids_dev);
        try self.driver.setArg(kgu, 7, self.b_moe_h);
        try self.driver.setArg(kgu, 8, self.b_n_uniq);
        try self.driver.setArg(kgu, 9, lw.gu_exp_bytes);
        try self.driver.setArg(kgu, 10, lw.gu_row_bytes);
        try self.driver.launch(cl, kgu, max_ug, @as(u32, @intCast(mdl.I)) / (lx_gu / 16), 1, lx_gu, 1, 1);
    }

    fn launchMoeDn(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        dn_ptr: [*]u8,
        lw: *const mdl.LayerWeights,
        dn_scale_ptr: ?[*]u8,
        max_ug: u32,
        micro: bool,
    ) !void {
        const kdn = switch (lw.dn_type) {
            .z_dn_q2_0 => self.k_moe_dn_grp_zeink_q2,
            .z_dn_iq4_nl => self.k_moe_dn_grp_zeink_iq4,
            .z_dn_nvfp4 => self.k_moe_dn_grp_zeink_nvfp4,
            .nvfp4 => self.k_moe_dn_grp_nvfp4,
            .q2_0 => if (micro) self.k_moe_dn_grp2_q2_0 else self.k_moe_dn_grp_q2_0,
            else => if (micro) self.k_moe_dn_grp2_iq4nl else self.k_moe_dn_grp_iq4nl,
        };
        const lx_dn: u32 = 64;
        try self.driver.setArg(kdn, 0, dn_ptr);
        try self.driver.setArg(kdn, 1, self.b_u_exp);
        try self.driver.setArg(kdn, 2, self.b_u_off);
        try self.driver.setArg(kdn, 3, self.b_u_cnt);
        try self.driver.setArg(kdn, 4, self.b_sorted_pids);
        try self.driver.setArg(kdn, 5, self.b_topk_w);
        try self.driver.setArg(kdn, 6, self.b_hq);
        try self.driver.setArg(kdn, 7, self.b_moe_yp);
        try self.driver.setArg(kdn, 8, self.b_n_uniq);
        try self.driver.setArg(kdn, 9, lw.dn_exp_bytes);
        try self.driver.setArg(kdn, 10, lw.dn_row_bytes);
        if (lw.dn_type.native() == .nvfp4) {
            const sc_ptr: usize = if (dn_scale_ptr) |p| @intFromPtr(p) else 0;
            try self.driver.setArg(kdn, 11, sc_ptr);
        }
        try self.driver.launch(cl, kdn, max_ug, @as(u32, @intCast(mdl.H)) / (lx_dn / 16), 1, lx_dn, 1, 1);
    }

    fn launchGroupedMoe(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        gu_ptr: [*]u8,
        dn_ptr: [*]u8,
        lw: *const mdl.LayerWeights,
        dn_scale_ptr: ?[*]u8,
        max_ug: u32,
        P: usize,
        ooo: bool,
        micro: bool,
    ) !void {
        try self.launchMoeGu(cl, gu_ptr, lw, max_ug, micro);
        if (ooo) try self.driver.appendBarrier(cl);
        try self.verifyMark(cl, .moe_gu);
        try self.quantizeX(cl, self.b_moe_h, self.b_hq, P, mdl.I);
        if (ooo) try self.driver.appendBarrier(cl);
        try self.launchMoeDn(cl, dn_ptr, lw, dn_scale_ptr, max_ug, micro);
        if (ooo) try self.driver.appendBarrier(cl);
    }

    fn moeGuLxFor(t: gguf.GgmlType) u32 {
        // SLM-cached codecs (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S) amortize 1-8 KB SLM load over 8 SG16s/WG (local=128)
        return switch (t) {
            .iq3_s, .iq3_xxs, .iq2_xxs, .iq2_xs, .iq2_s => 128,
            else => 64,
        };
    }

    fn enqueueMoePlan(self: *Engine, cl: ze.ZeCommandListHandle, pairs: usize, first_exp: usize, exp_count: usize) !void {
        const k = self.k_moe_plan;
        try self.driver.setArg(k, 0, self.b_topk_idx);
        try self.driver.setArg(k, 1, self.b_u_exp);
        try self.driver.setArg(k, 2, self.b_u_off);
        try self.driver.setArg(k, 3, self.b_u_cnt);
        try self.driver.setArg(k, 4, self.b_sorted_pids);
        try self.driver.setArg(k, 5, self.b_n_uniq);
        try self.driver.setArg(k, 6, @as(i32, @intCast(pairs)));
        try self.driver.setArg(k, 7, @as(i32, @intCast(first_exp)));
        try self.driver.setArg(k, 8, @as(i32, @intCast(exp_count)));
        try self.driver.launch(cl, k, 1, 1, 1, 256, 1, 1);
    }

    fn reduceMoe(self: *Engine, cl: ze.ZeCommandListHandle, m: usize, keep: i32) !void {
        _ = keep;
        try self.driver.setArg(self.k_moe_red, 0, self.b_moe_yp);
        try self.driver.setArg(self.k_moe_red, 1, self.b_moe_raw);
        try self.driver.setArg(self.k_moe_red, 2, self.step_state);
        try self.driver.setArg(self.k_moe_red, 3, self.b_k_topk);
        try self.driver.launch(cl, self.k_moe_red, @intCast(m), (mdl.H + 255) / 256, 1, 256, 1, 1);
    }

    fn enqueueResidentMoe(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, m: usize, keep: i32, ffn_quantized: bool, turbo: bool) !void {
        const P = m * mdl.TOPK;
        const use_xmx_moe = (self.xmx_max_m >= m and m >= 64);
        if (use_xmx_moe) {
            try self.prepareGroupedMoeInput(cl, lw, m);

            const max_ug: u32 = @intCast(@min(mdl.N_EXP, P));
            try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);

            try self.launchGroupedMoeXmx(cl, lw.gu_vram.?, lw.dn_vram.?, lw, lw.dn_scale, max_ug, m);
        } else {
            if (!ffn_quantized) try self.quantizeX(cl, self.b_mlp_in, self.b_xq, m, mdl.H);
            if (m == 1 and !turbo and !lw.dn_type.packedExpert() and !lw.gu_type.packedExpert()) {
                try self.verifyMark(cl, .router_plan);
                const kgu = self.moeGuKernelFor(lw.gu_type);
                const lx = moeGuLxFor(lw.gu_type);
                try self.driver.setArg(kgu, 0, lw.gu_vram.?);
                try self.driver.setArg(kgu, 1, self.b_topk_idx);
                try self.driver.setArg(kgu, 2, self.b_xq);
                try self.driver.setArg(kgu, 3, self.model.iq_grids_dev);
                try self.driver.setArg(kgu, 4, self.b_moe_h);
                try self.driver.setArg(kgu, 5, lw.gu_exp_bytes);
                try self.driver.setArg(kgu, 6, lw.gu_row_bytes);
                try self.driver.launch(cl, kgu, @intCast(keep), @as(u32, @intCast(mdl.I)) / (lx / 16), 1, lx, 1, 1);

                try self.verifyMark(cl, .moe_gu);
                try self.quantizeX(cl, self.b_moe_h, self.b_hq, 8, mdl.I);
                const kdn = switch (lw.dn_type) {
                    .q2_0 => self.k_moe_dn_q2_0,
                    .nvfp4 => self.k_moe_dn_nvfp4,
                    else => self.k_moe_dn_iq4nl,
                };
                try self.driver.setArg(kdn, 0, lw.dn_vram.?);
                try self.driver.setArg(kdn, 1, self.b_topk_idx);
                try self.driver.setArg(kdn, 2, self.b_topk_w);
                try self.driver.setArg(kdn, 3, self.b_hq);
                try self.driver.setArg(kdn, 4, self.b_moe_yp);
                try self.driver.setArg(kdn, 5, lw.dn_exp_bytes);
                try self.driver.setArg(kdn, 6, lw.dn_row_bytes);
                try self.driver.setArg(kdn, 7, @as(i32, 8));
                if (lw.dn_type == .nvfp4) {
                    const sc_ptr: usize = if (lw.dn_scale) |p| @intFromPtr(p) else 0;
                    try self.driver.setArg(kdn, 8, sc_ptr);
                }
                try self.driver.launch(cl, kdn, @intCast(keep), mdl.H / 4, 1, 64, 1, 1);
            } else {
                const max_ug: u32 = @intCast(@min(mdl.N_EXP, P));
                try self.enqueueMoePlan(cl, P, 0, mdl.N_EXP);

                try self.verifyMark(cl, .router_plan);
                try self.launchGroupedMoe(cl, lw.gu_vram.?, lw.dn_vram.?, lw, lw.dn_scale, max_ug, P, false, m < 6);
            }
        }

        try self.verifyMark(cl, .moe_dn);
        try self.reduceMoe(cl, m, keep);
    }

    /// Execute cold experts through the CPU pool, staged GPU transfers, or both.
    fn runHybridColdMoe(self: *Engine, lw: *const mdl.LayerWeights, ip: usize, visit: usize, m: usize, keep: i32, ffn_quantized: bool) !void {
        const cl = self.driver.imm_compute;
        const P = m * mdl.TOPK;
        const coda_slot = ip -| mdl.CORE_END;
        if (ip >= mdl.CORE_END and self.coda_copy_lists[coda_slot][0] != null) {
            try self.prepareGroupedMoeInput(cl, lw, m);
            const next_cold = self.firstColdCoda(ip + 1);
            for (0..2) |half| {
                const first_exp = half * coda_stage_exps;
                try self.enqueueMoePlan(cl, P, first_exp, coda_stage_exps);
                const event_slot = coda_slot * 2 + half;
                try self.waitCodaCopy(cl, visit, half, self.driver.coda_copy_done[event_slot]);
                try self.launchGroupedMoeXmx(
                    cl,
                    self.d_stage_gu + first_exp * self.max_gu_eb,
                    self.d_stage_dn + first_exp * self.max_dn_eb,
                    lw,
                    if (lw.dn_scale) |p| p + first_exp * 4 else null,
                    coda_stage_exps,
                    m,
                );
                try ze.checkZe(self.driver.f.zeCommandListAppendBarrier(cl, self.driver.coda_compute_done[event_slot], 0, null));
                if (next_cold) |next| try self.queueCodaHalf(next, half);
            }
            try self.reduceMoe(cl, m, keep);
            return;
        }
        if (self.prestaged_cold_ip == ip and self.stage_max_exps == mdl.N_EXP) {
            // The complete expert table allows device-side routing to proceed
            // as soon as the copy queue signals, without involving the CPU.
            try self.waitCodaCopy(cl, visit, 0, self.driver.copy_events[prestage_event_slot]);
            self.prestaged_cold_ip = null;
            self.prestage_gpu_wait = true;
            var staged = lw.*;
            staged.gu_vram = self.d_stage_gu;
            staged.dn_vram = self.d_stage_dn;
            try self.enqueueResidentMoe(cl, &staged, m, keep, ffn_quantized, false);
            return;
        }

        // Overlap activation preparation with the cold routing readback.
        const use_cpu = (m <= MAX_DECODE_M and self.cold_split_mode != 3);
        if (use_cpu and (lw.gu_type.packedExpert() or lw.dn_type.packedExpert())) return error.UnsupportedColdZeink;
        const use_xmx_moe = (!use_cpu and self.xmx_max_m >= m and m >= 64);
        const tp0 = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
        if (use_xmx_moe) {
            try self.prepareGroupedMoeInput(cl, lw, m);
        } else {
            if (!ffn_quantized) try self.quantizeX(cl, self.b_mlp_in, self.b_xq, m, mdl.H);
        }
        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_topk_idx, self.b_topk_idx, P * 4, null, 0, null));
        if (use_cpu) {
            try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_topk_w, self.b_topk_w, P * 4, null, 0, null));
            try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_mlp_in, self.b_mlp_in, m * mdl.H * 4, null, 0, null));
        }
        try self.driver.syncImm();
        if (self.prof_io) |pio| self.prof_cold_pre_ns += tp0.durationTo(std.Io.Clock.awake.now(pio)).nanoseconds;

        // Count pairs per expert
        var exp_cnt: [mdl.N_EXP]u16 = @splat(0);
        for (0..P) |pid| {
            const expert = self.h_topk_idx[pid];
            if (expert < 0) continue;
            const e: usize = @intCast(expert);
            if (e < mdl.N_EXP) exp_cnt[e] += 1;
        }
        var uniq_exps: [mdl.N_EXP]u16 = undefined;
        var n_uniq: usize = 0;
        for (0..mdl.N_EXP) |e| {
            if (exp_cnt[e] > 0) {
                uniq_exps[n_uniq] = @intCast(e);
                n_uniq += 1;
            }
        }

        // ---- PATH A: Decode & Verify (M <= 12) -> DETERMINISTIC 75% CPU AVX2 + 25% GPU ASYNC DMA OVERLAP! ----
        // Rule `on_cpu = ((e & 3) != 0)` depends ONLY on expert ID `e`:
        //   - Runs ~6/8 experts on the AVX2 worker pool
        //     with ~2/8 experts streamed via Arc B580 async CopyQueue DMA (~0.65 ms)!
        //   - Guarantees EVERY expert `e` executes on the EXACT SAME processor at M=1 and M=2..12 -> 0.000e0 exact parity!
        if (use_cpu) {
            var xq_cpu: [MAX_DECODE_M * 72]qc.ActQ8_32Cpu = undefined;
            for (0..m) |t| {
                qc.quantizeX_Q8_32_cpu(self.h_mlp_in[t * mdl.H ..][0..mdl.H], xq_cpu[t * 72 ..][0..72]);
            }

            var cpu_jobs: [cpu_pool.MAX_CPU_GROUPS]cpu_pool.ExpertJob = undefined;
            var n_cpu_jobs: usize = 0;
            var n_cpu_pairs: usize = 0;
            var gpu_exps: [mdl.N_EXP]u16 = undefined;
            var n_gpu_exps: usize = 0;

            for (uniq_exps[0..n_uniq]) |e| {
                const on_cpu = switch (self.cold_split_mode) {
                    0 => true,
                    1 => (e & 3) != 0,
                    2 => (e & 1) != 0,
                    else => false,
                };
                if (on_cpu) {
                    var job = cpu_pool.ExpertJob{
                        .gu_type = lw.gu_type,
                        .dn_type = lw.dn_type,
                        .gu_raw = (lw.gu_host + @as(usize, e) * lw.gu_exp_bytes)[0..@intCast(lw.gu_exp_bytes)],
                        .dn_raw = (lw.dn_host + @as(usize, e) * lw.dn_exp_bytes)[0..@intCast(lw.dn_exp_bytes)],
                        .xq_base = &xq_cpu,
                        .y_cpu_out = self.h_y_cpu,
                        .out_base = n_cpu_pairs,
                        .count = 0,
                    };
                    const exp_sc: f32 = if (lw.dn_scale_host) |sc| sc[e] else 1.0;
                    for (0..P) |pid| {
                        if (self.h_topk_idx[pid] == @as(i32, @intCast(e)) and job.count < cpu_pool.MAX_PAIRS_PER_GROUP) {
                            job.tok_ids[job.count] = @intCast(pid >> 3);
                            job.pair_ids[job.count] = @intCast(pid);
                            job.weights[job.count] = self.h_topk_w[pid] * exp_sc;
                            job.count += 1;
                        }
                    }
                    if (job.count > 0) {
                        n_cpu_pairs += job.count;
                        cpu_jobs[n_cpu_jobs] = job;
                        n_cpu_jobs += 1;
                    }
                } else {
                    gpu_exps[n_gpu_exps] = e;
                    n_gpu_exps += 1;
                }
            }

            // 1) IMMEDIATELY kick off non-blocking async CopyQueue DMA for GPU experts (25% -> ~2 experts at M=1!)
            const tp1 = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
            const first_gpu = @min(self.stage_max_exps, n_gpu_exps);
            if (first_gpu > 0) {
                for (0..first_gpu) |s| {
                    const e = gpu_exps[s];
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(self.driver.imm_copy, self.d_stage_gu + s * lw.gu_exp_bytes, lw.gu_host + @as(usize, e) * lw.gu_exp_bytes, @intCast(lw.gu_exp_bytes), null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(self.driver.imm_copy, self.d_stage_dn + s * lw.dn_exp_bytes, lw.dn_host + @as(usize, e) * lw.dn_exp_bytes, @intCast(lw.dn_exp_bytes), if (s + 1 == first_gpu) self.driver.copy_events[0] else null, 0, null));
                }
            }
            const tp2 = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
            if (self.prof_io != null) {
                self.prof_cold_dma_ns += tp1.durationTo(tp2).nanoseconds;
                self.prof_cold_calls += 1;
                self.prof_cold_cpu_exps += n_cpu_jobs;
                self.prof_cold_gpu_exps += n_gpu_exps;
            }

            // 2) IN 100% HARDWARE PARALLEL WITH PCIe DMA: run 75% (~6 experts) on the AVX2 pool!
            if (n_cpu_jobs > 0) {
                self.cpu.runBatch(cpu_jobs[0..n_cpu_jobs], self.h_cpu_pids[0..n_cpu_pairs]);
            }
            const tp3 = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
            if (self.prof_io != null) self.prof_cold_cpu_ns += tp2.durationTo(tp3).nanoseconds;

            // 3) Upload & scatter CPU results into b_moe_yp
            if (n_cpu_pairs > 0) {
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_y_cpu, self.h_y_cpu, n_cpu_pairs * mdl.H * 4, null, 0, null));
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_cpu_pids, self.h_cpu_pids, n_cpu_pairs * 4, null, 0, null));
                try self.driver.setArg(self.k_moe_scat, 0, self.d_y_cpu);
                try self.driver.setArg(self.k_moe_scat, 1, self.d_cpu_pids);
                try self.driver.setArg(self.k_moe_scat, 2, self.b_moe_yp);
                try self.driver.setArg(self.k_moe_scat, 3, @as(i32, @intCast(n_cpu_pairs)));
                try self.driver.launch(cl, self.k_moe_scat, @intCast(n_cpu_pairs), (mdl.H + 255) / 256, 1, 256, 1, 1);
            }

            // 4) Execute GPU staged experts via the EXACT SAME grouped MoE kernels across M=1..12!
            var goff: usize = 0;
            while (goff < n_gpu_exps) {
                const batch_exps = @min(self.stage_max_exps, n_gpu_exps - goff);
                if (goff > 0) {
                    for (0..batch_exps) |s| {
                        const e = gpu_exps[goff + s];
                        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(self.driver.imm_copy, self.d_stage_gu + s * lw.gu_exp_bytes, lw.gu_host + @as(usize, e) * lw.gu_exp_bytes, @intCast(lw.gu_exp_bytes), null, 0, null));
                        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(self.driver.imm_copy, self.d_stage_dn + s * lw.dn_exp_bytes, lw.dn_host + @as(usize, e) * lw.dn_exp_bytes, @intCast(lw.dn_exp_bytes), if (s + 1 == batch_exps) self.driver.copy_events[0] else null, 0, null));
                    }
                }
                try self.driver.waitCopy(0);
                try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.copy_events[0]));

                var sp_cnt: usize = 0;
                for (0..batch_exps) |s| {
                    const e: i32 = @intCast(gpu_exps[goff + s]);
                    self.h_u_exp[s] = @intCast(s);
                    self.h_u_off[s] = @intCast(sp_cnt);
                    if (lw.dn_scale_host) |sc| self.h_stage_dn_scale[s] = sc[@intCast(e)];
                    var c: usize = 0;
                    for (0..P) |pid| {
                        if (self.h_topk_idx[pid] == e) {
                            self.h_sorted_pids[sp_cnt] = @intCast(pid);
                            sp_cnt += 1;
                            c += 1;
                        }
                    }
                    self.h_u_cnt[s] = @intCast(c);
                }
                self.h_n_uniq[0] = @intCast(batch_exps);
                if (sp_cnt > 0) {
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_exp, self.h_u_exp, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_off, self.h_u_off, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_cnt, self.h_u_cnt, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_sorted_pids, self.h_sorted_pids, sp_cnt * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_n_uniq, self.h_n_uniq, 4, null, 0, null));
                    const staged_sc: ?[*]u8 = if (lw.dn_scale_host != null) blk: {
                        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_stage_dn_scale, self.h_stage_dn_scale, batch_exps * 4, null, 0, null));
                        break :blk self.b_stage_dn_scale;
                    } else null;
                    try self.launchGroupedMoe(cl, self.d_stage_gu, self.d_stage_dn, lw, staged_sc, @intCast(batch_exps), P, false, m < 6);
                    if (goff + batch_exps < n_gpu_exps) try self.driver.syncImm();
                }
                goff += batch_exps;
            }
            if (self.prof_io) |pio| self.prof_cold_gpu_ns += tp3.durationTo(std.Io.Clock.awake.now(pio)).nanoseconds;
        } else {
            // ---- PATH B: 100% GPU PING-PONG DOUBLE-BUFFERED ASYNC COPYQUEUE DMA + 128-GRF GROUPED DP4A! ----
            // Overlaps chunk `k+1` PCIe Gen4 DMA on `imm_copy` with chunk `k` GPU compute on `imm_compute`!
            // Adaptive chunk size: 4+4 at M=1 (zero mid-layer sync!), 8+8 at M=2..4, 12+12 at M>=5!
            const half_cap: usize = @min(self.stage_max_exps / 2, if (m == 1) @as(usize, 4) else if (m <= 4) @as(usize, 8) else self.stage_max_exps / 2);
            const cacheable = m <= MAX_DECODE_M and ip >= mdl.CORE_END and self.prefill_arena_run == null;
            if (cacheable) try self.prepareHotExperts();
            const use_hot = cacheable and self.hot_experts.items.len != 0;
            const queueDmaChunk = struct {
                fn f(eng: *Engine, layer: *const mdl.LayerWeights, exps: []const u16, slot_base: usize, ev_idx: usize, hot_layer: ?usize) !void {
                    if (exps.len == 0) return;
                    // Fast contiguous 2-copy bulk DMA when all experts in chunk are contiguous (100% of M>=256 prefill!)
                    if (hot_layer == null and exps.len > 1 and exps[exps.len - 1] == exps[0] + @as(u16, @intCast(exps.len - 1))) {
                        const e0: usize = exps[0];
                        try ze.checkZe(eng.driver.f.zeCommandListAppendMemoryCopy(
                            eng.driver.imm_copy,
                            eng.d_stage_gu + slot_base * layer.gu_exp_bytes,
                            layer.gu_host + e0 * layer.gu_exp_bytes,
                            @intCast(exps.len * layer.gu_exp_bytes),
                            null,
                            0,
                            null,
                        ));
                        try ze.checkZe(eng.driver.f.zeCommandListAppendMemoryCopy(
                            eng.driver.imm_copy,
                            eng.d_stage_dn + slot_base * layer.dn_exp_bytes,
                            layer.dn_host + e0 * layer.dn_exp_bytes,
                            @intCast(exps.len * layer.dn_exp_bytes),
                            eng.driver.copy_events[ev_idx],
                            0,
                            null,
                        ));
                        return;
                    }
                    for (exps, 0..) |e, s| {
                        const dst_s = slot_base + s;
                        const source: ExpertSource = if (hot_layer) |ip_hot| try eng.hotExpertSource(ip_hot, e, layer) else .{
                            .gu = layer.gu_host + @as(usize, e) * layer.gu_exp_bytes,
                            .dn = layer.dn_host + @as(usize, e) * layer.dn_exp_bytes,
                        };
                        try ze.checkZe(eng.driver.f.zeCommandListAppendMemoryCopy(eng.driver.imm_copy, eng.d_stage_gu + dst_s * layer.gu_exp_bytes, source.gu, @intCast(layer.gu_exp_bytes), null, 0, null));
                        try ze.checkZe(eng.driver.f.zeCommandListAppendMemoryCopy(eng.driver.imm_copy, eng.d_stage_dn + dst_s * layer.dn_exp_bytes, source.dn, @intCast(layer.dn_exp_bytes), if (s + 1 == exps.len) eng.driver.copy_events[ev_idx] else null, 0, null));
                    }
                }
            }.f;

            // O(P) single-pass bucket scatter (replaces O(128 * P) = 1M loop per cold layer at M=1024!)
            var exp_off: [mdl.N_EXP]u16 = @splat(0);
            var run_off: u16 = 0;
            for (0..mdl.N_EXP) |e| {
                exp_off[e] = run_off;
                run_off += exp_cnt[e];
            }
            var exp_cur = exp_off;
            var all_sorted: [MAX_PREFILL_M * 8]i32 = undefined;
            for (0..P) |pid| {
                const expert = self.h_topk_idx[pid];
                if (expert < 0) continue;
                const e: usize = @intCast(expert);
                if (e < mdl.N_EXP) {
                    all_sorted[exp_cur[e]] = @intCast(pid);
                    exp_cur[e] += 1;
                }
            }

            const tp1 = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
            if (self.prof_io != null) {
                self.prof_cold_calls += 1;
                self.prof_cold_gpu_exps += n_uniq;
            }

            var off: usize = 0;
            var cur_buf: usize = 0;
            var buf_busy = [2]bool{ false, false };
            var first_ready = false;
            if (n_uniq > 0) {
                const c0 = @min(half_cap, n_uniq);
                const prestaged_hit = self.prestaged_cold_ip == ip and c0 == half_cap and
                    if (self.prestaged_decode_experts) |experts|
                        std.mem.eql(u16, &experts, uniq_exps[0..c0])
                    else
                        uniq_exps[c0 - 1] == c0 - 1;
                if (prestaged_hit) {
                    const started = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
                    try self.finishCodaPrestage();
                    if (self.prof_io) |pio| {
                        self.prof_prestage_wait_ns += started.durationTo(std.Io.Clock.awake.now(pio)).nanoseconds;
                        self.prof_prestage_hits += 1;
                    }
                    first_ready = true;
                } else {
                    try self.finishCodaPrestage();
                    try queueDmaChunk(self, lw, uniq_exps[0..c0], 0, 0, if (use_hot) ip else null);
                }
                if (!use_hot and m >= 6 and m <= MAX_DECODE_M and n_uniq >= 4 and self.firstColdCoda(mdl.CORE_END) == ip)
                    self.coda_prediction = .{ .layer = ip, .experts = uniq_exps[0..4].* };
            }
            while (off < n_uniq) {
                const batch_exps = @min(half_cap, n_uniq - off);
                const next_off = off + batch_exps;
                const next_buf = 1 - cur_buf;

                // Wait for current buffer DMA, then IMMEDIATELY start next buffer DMA in parallel with GPU compute!
                if (off != 0 or !first_ready) {
                    const wait_start = if (self.prof_io) |pio| std.Io.Clock.awake.now(pio) else undefined;
                    try self.driver.waitCopy(cur_buf);
                    if (self.prof_io) |pio| self.prof_dma_wait_ns += wait_start.durationTo(std.Io.Clock.awake.now(pio)).nanoseconds;
                    try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.copy_events[cur_buf]));
                }
                if (next_off < n_uniq) {
                    if (buf_busy[next_buf]) {
                        // Ensure prior GPU compute using `next_buf` finished before DMA overwrites it!
                        try self.driver.syncImm();
                        buf_busy[0] = false;
                        buf_busy[1] = false;
                    }
                    const next_exps = @min(half_cap, n_uniq - next_off);
                    try queueDmaChunk(self, lw, uniq_exps[next_off .. next_off + next_exps], next_buf * half_cap, next_buf, if (use_hot) ip else null);
                }

                // Double-buffered pinned host metadata works for ALL M up to 1024 (zero needless mid-layer syncs!)
                const hu_off: usize = cur_buf * mdl.N_EXP;
                const sp_off: usize = cur_buf * MAX_PREFILL_M * 8;
                const nu_off: usize = cur_buf * 4;

                var sp_cnt: usize = 0;
                for (0..batch_exps) |s| {
                    const e: usize = uniq_exps[off + s];
                    const c: usize = exp_cnt[e];
                    const eo: usize = exp_off[e];
                    self.h_u_exp[hu_off + s] = @intCast(cur_buf * half_cap + s);
                    self.h_u_off[hu_off + s] = @intCast(sp_cnt);
                    self.h_u_cnt[hu_off + s] = @intCast(c);
                    if (lw.dn_scale_host) |sc| self.h_stage_dn_scale[hu_off + s] = sc[e];
                    if (c > 0) {
                        @memcpy(self.h_sorted_pids[sp_off + sp_cnt .. sp_off + sp_cnt + c], all_sorted[eo .. eo + c]);
                        sp_cnt += c;
                    }
                }
                self.h_n_uniq[nu_off] = @intCast(batch_exps);

                if (sp_cnt > 0) {
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_exp, self.h_u_exp + hu_off, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_off, self.h_u_off + hu_off, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_u_cnt, self.h_u_cnt + hu_off, batch_exps * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_sorted_pids, self.h_sorted_pids + sp_off, sp_cnt * 4, null, 0, null));
                    try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_n_uniq, self.h_n_uniq + nu_off, 4, null, 0, null));
                    const staged_sc: ?[*]u8 = if (lw.dn_scale_host != null) blk: {
                        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.b_stage_dn_scale + cur_buf * half_cap * 4, self.h_stage_dn_scale + hu_off, batch_exps * 4, null, 0, null));
                        break :blk self.b_stage_dn_scale;
                    } else null;

                    if (use_xmx_moe) {
                        try self.launchGroupedMoeXmx(cl, self.d_stage_gu, self.d_stage_dn, lw, staged_sc, @intCast(batch_exps), m);
                    } else {
                        try self.launchGroupedMoe(cl, self.d_stage_gu, self.d_stage_dn, lw, staged_sc, @intCast(batch_exps), P, false, false);
                    }
                    buf_busy[cur_buf] = true;
                }
                off = next_off;
                cur_buf = next_buf;
            }
            if (self.prof_io) |pio| self.prof_cold_gpu_ns += tp1.durationTo(std.Io.Clock.awake.now(pio)).nanoseconds;
        }

        try self.reduceMoe(cl, m, keep);
    }

    /// Record or replay the resident core with the engine's configured loop count.
    fn runCore(self: *Engine, m: usize, prelude_nb: usize, record_draft: bool, loopcd: bool, use_xmx_fa: bool) !usize {
        const can_graph = self.torque_enabled and self.verify_audit == null and self.prefill_arena_run == null and m <= MAX_DECODE_M;

        if (can_graph) {
            try self.driver.syncImm();
            if (self.core_graphs[m] == null) {
                const cl = try self.driver.createClosedOooCommandList();
                errdefer _ = self.driver.f.zeCommandListDestroy(cl);
                _ = try self.recordCoreVisits(cl, m, prelude_nb, true, self.model.hasDraft(), true, false);
                try self.driver.closeCommandList(cl);
                self.core_graphs[m] = cl;
            }
            try self.driver.executeCommandList(self.core_graphs[m].?);
            try self.driver.syncCompute();
            return prelude_nb + 2; // ip=6 and ip=12 trigger block boundaries in final pass
        }

        const cl = self.driver.imm_compute;
        return try self.recordCoreVisits(cl, m, prelude_nb, false, record_draft, loopcd, use_xmx_fa);
    }

    fn firstColdCoda(self: *const Engine, from: usize) ?usize {
        for (from..mdl.N_PHYS) |ip| {
            if (!self.model.layers[ip].resident_vram) return ip;
        }
        return null;
    }

    fn waitCodaCopy(self: *Engine, cl: ze.ZeCommandListHandle, visit: usize, half: usize, copy_done: ze.ZeEventHandle) !void {
        const mark = 7 + half * 2;
        try self.profilePrefillMark(cl, visit, mark);
        try ze.checkZe(self.driver.f.zeCommandListAppendBarrier(cl, null, 1, (&copy_done)[0..1]));
        try self.profilePrefillMark(cl, visit, mark + 1);
        if (self.prof_prefill != null) {
            self.prof_prestage_visits[half] |= @as(u64, 1) << @intCast(visit);
            if (half == 0) self.prof_prestage_hits += 1;
        }
    }

    /// Refill each half-bank as soon as its previous MoE projection is queued.
    fn queueCodaHalf(self: *Engine, ip: usize, half: usize) !void {
        const slot = ip - mdl.CORE_END;
        const lw = &self.model.layers[ip];
        const cl = try self.driver.createCopyCommandList();
        errdefer _ = self.driver.f.zeCommandListDestroy(cl);
        const wait = if (self.coda_staged_layers[half]) |old|
            &self.driver.coda_compute_done[old * 2 + half]
        else
            null;
        const src_expert = half * coda_stage_exps;
        const gu = self.d_stage_gu + src_expert * self.max_gu_eb;
        const dn = self.d_stage_dn + src_expert * self.max_dn_eb;
        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, gu, lw.gu_host + src_expert * lw.gu_exp_bytes, coda_stage_exps * lw.gu_exp_bytes, null, if (wait == null) 0 else 1, if (wait) |event| event[0..1] else null));
        try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, dn, lw.dn_host + src_expert * lw.dn_exp_bytes, coda_stage_exps * lw.dn_exp_bytes, self.driver.coda_copy_done[slot * 2 + half], 0, null));
        try self.driver.closeCommandList(cl);
        try self.driver.executeCopyCommandList(cl);
        self.coda_copy_lists[slot][half] = cl;
        self.coda_staged_layers[half] = slot;
    }

    fn releaseCodaPipeline(self: *Engine, completed: bool) !void {
        if (self.coda_staged_layers[0] == null and self.coda_staged_layers[1] == null) return;
        // Successful compute has already waited for each copy-done event.
        // Keep command lists alive until the end of prefill, when the copy
        // queue is drained once before returning the arena to the pool.
        if (!completed) {
            try ze.checkZe(self.driver.f.zeCommandQueueSynchronize(self.driver.copy_queue, std.math.maxInt(u64)));
        }
        for (&self.coda_copy_lists, 0..) |*layer, slot| {
            for (layer, 0..) |*item, half| {
                const cl = item.* orelse continue;
                if (completed) {
                    self.retired_coda_copies.appendAssumeCapacity(cl);
                } else {
                    try ze.checkZe(self.driver.f.zeCommandListDestroy(cl));
                }
                item.* = null;
                try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.coda_copy_done[slot * 2 + half]));
                try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.coda_compute_done[slot * 2 + half]));
            }
        }
        self.coda_staged_layers = @splat(null);
    }

    fn drainCodaCopies(self: *Engine) !void {
        if (self.retired_coda_copies.items.len == 0) return;
        try ze.checkZe(self.driver.f.zeCommandQueueSynchronize(self.driver.copy_queue, std.math.maxInt(u64)));
        while (self.retired_coda_copies.pop()) |cl| {
            try ze.checkZe(self.driver.f.zeCommandListDestroy(cl));
        }
    }

    fn preStageCoda(self: *Engine, ip: usize, m: usize) !void {
        const lw = &self.model.layers[ip];
        const predicted = if (m >= 256) null else self.coda_prediction;
        if (m < 256 and (m < 6 or self.cold_split_mode != 3 or predicted == null or predicted.?.layer != ip)) return;
        const cl = try self.driver.createCopyCommandList();
        errdefer _ = self.driver.f.zeCommandListDestroy(cl);
        const event = self.driver.copy_events[prestage_event_slot];
        if (m >= 256) {
            const count = if (self.stage_max_exps == mdl.N_EXP) mdl.N_EXP else self.stage_max_exps / 2;
            try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_stage_gu, lw.gu_host, count * lw.gu_exp_bytes, null, 0, null));
            try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_stage_dn, lw.dn_host, count * lw.dn_exp_bytes, event, 0, null));
        } else {
            const prediction = predicted.?;
            for (prediction.experts, 0..) |expert, slot| {
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_stage_gu + slot * lw.gu_exp_bytes, lw.gu_host + expert * lw.gu_exp_bytes, lw.gu_exp_bytes, null, 0, null));
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.d_stage_dn + slot * lw.dn_exp_bytes, lw.dn_host + expert * lw.dn_exp_bytes, lw.dn_exp_bytes, if (slot == 3) event else null, 0, null));
            }
        }
        try self.driver.closeCommandList(cl);
        try self.driver.executeCopyCommandList(cl);
        self.prestage_list = cl;
        self.prestaged_decode_experts = if (predicted) |prediction| prediction.experts else null;
        self.prestaged_cold_ip = ip;
    }

    fn finishCodaPrestage(self: *Engine) !void {
        if (self.prestaged_cold_ip == null) return;
        try self.driver.waitCopy(prestage_event_slot);
        try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.copy_events[prestage_event_slot]));
        self.prestaged_cold_ip = null;
        self.prestaged_decode_experts = null;
    }

    fn releaseCodaPrestage(self: *Engine) !void {
        const list = self.prestage_list orelse return;
        try self.finishCodaPrestage();
        try ze.checkZe(self.driver.f.zeCommandQueueSynchronize(self.driver.copy_queue, std.math.maxInt(u64)));
        if (self.prestage_gpu_wait) {
            try self.driver.syncImm();
            try ze.checkZe(self.driver.f.zeEventHostReset(self.driver.copy_events[prestage_event_slot]));
            self.prestage_gpu_wait = false;
        }
        try ze.checkZe(self.driver.f.zeCommandListDestroy(list));
        self.prestage_list = null;
    }

    fn recordCoreVisits(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        m: usize,
        prelude_nb: usize,
        in_graph: bool,
        record_draft: bool,
        loopcd: bool,
        use_xmx_fa: bool,
    ) !usize {
        const m_bytes = m * mdl.H * 4;
        const block_stride = self.cur_block_stride;
        const block_stride_b = block_stride * 4;
        try self.d2d(cl, self.b_prelude, self.b_cur, m_bytes);
        if (in_graph) try self.driver.appendBarrier(cl);

        var n_blocks = prelude_nb;
        var visit: usize = mdl.CORE_START;
        for (0..mdl.LOOP_COUNT) |p_idx| {
            var bank_n: usize = 0;
            if (p_idx > 0) {
                bank_n = n_blocks - (prelude_nb + 1);
                for (0..bank_n) |bi| {
                    try self.d2d(cl, self.b_bank_blk + bi * block_stride_b, self.b_blocks + (prelude_nb + 1 + bi) * block_stride_b, m_bytes);
                }
                try self.d2d(cl, self.b_bank_out, self.b_cur, m_bytes);
                if (in_graph) try self.driver.appendBarrier(cl);
                try self.d2d(cl, self.b_cur, self.b_prelude, m_bytes);
                if (in_graph) try self.driver.appendBarrier(cl);
                n_blocks = prelude_nb;
            }
            for (mdl.CORE_START..mdl.CORE_END) |ip| {
                if (p_idx > 0) {
                    try self.launchArmix(cl, self.b_bank_blk, self.b_bank_out, self.model.layers[ip].loop_msg_q.?, self.b_msgs, null, bank_n, block_stride, 4, m);
                    if (in_graph) try self.driver.appendBarrier(cl);
                }
                if (in_graph) {
                    try self.enqueueVisitOoo(cl, ip, visit, p_idx > 0, m, &n_blocks, record_draft);
                } else {
                    try self.enqueueVisit(cl, ip, visit, p_idx > 0, m, &n_blocks, false, record_draft, use_xmx_fa);
                }
                visit += 1;
            }
            // Scale-Exact LoopCD: skip useless snapshot + barrier when LoopCD is disabled!
            if (p_idx == 0 and loopcd) {
                if (m <= MAX_DECODE_M) {
                    const n_elem: u32 = @intCast(m * mdl.H);
                    try self.driver.setArg(self.k_loopcd_snap, 0, self.b_cur);
                    try self.driver.setArg(self.k_loopcd_snap, 1, self.b_h1_snap);
                    try self.driver.setArg(self.k_loopcd_snap, 2, self.step_state);
                    try self.driver.setArg(self.k_loopcd_snap, 3, @as(i32, @intCast(n_elem)));
                    try self.driver.launch(cl, self.k_loopcd_snap, (n_elem + 255) / 256, 1, 1, 256, 1, 1);
                    if (in_graph) try self.driver.appendBarrier(cl);
                } else {
                    try self.d2d(cl, self.b_h1_snap, self.b_cur + (m - 1) * mdl.H * 4, mdl.H * 4);
                }
            }
            // Mechanistic Thinking-Only L17-Coda Steering: strictly at Pass-2 L17 exit -> Coda!
            // Skip launch + barrier completely when think_steer_scale == 0.0 (--exact / --think-scale 0).
            if (p_idx + 1 == mdl.LOOP_COUNT and m <= MAX_DECODE_M and self.think_steer_scale != 0.0) {
                const n_elem: u32 = @intCast(m * mdl.H);
                try self.driver.setArg(self.k_steer_l17, 0, self.b_cur);
                try self.driver.setArg(self.k_steer_l17, 1, self.d_think_steer_l17);
                try self.driver.setArg(self.k_steer_l17, 2, self.step_state);
                try self.driver.launch(cl, self.k_steer_l17, (n_elem + 255) / 256, 1, 1, 256, 1, 1);
                if (in_graph) try self.driver.appendBarrier(cl);
            }
        }
        return n_blocks;
    }

    /// Full 48-visit Inkling-2-Mini forward pass for `tok_ids[0..m]` at `positions[0..m]`.
    /// Returns Top-128 candidate logits/IDs in `out_top128[0..n_out]`.
    pub fn forward(
        self: *Engine,
        tok_ids: []const i32,
        positions: []const i32,
        opts: ForwardOpts,
        out_top128: ?[]Top128Result,
    ) !void {
        const m = tok_ids.len;
        if (m == 0 or m > MAX_PREFILL_M) return error.InvalidBatchSize;
        self.prof_prestage_visits = @splat(0);

        var max_pos: usize = 0;
        for (positions) |p| max_pos = @max(max_pos, @as(usize, @intCast(p)));
        const max_logical_pos = max_pos;
        if (opts.tree_masks != null) {
            if (m > MAX_TREE_M or !opts.save_ring) return error.InvalidTreeBatch;
            max_pos = @as(usize, @intCast(positions[0])) + m - 1;
        }
        self.committed_tree_len = 0;
        const uses_kvq = self.kv_mode == .kvq;
        try self.ensureGlobalKvCapacity(if (uses_kvq) max_logical_pos else max_pos);
        const pos0: usize = @intCast(positions[0]);
        try self.prepareKvq(pos0, max_logical_pos + 1, m, opts.tree_masks != null, opts.kvq_capture_prompt);

        const local_arena = m > MAX_DECODE_M and self.prefill_arena_run == null;
        if (local_arena) try self.enterPrefillArena(m);
        defer if (local_arena) self.exitPrefillArena(true);
        // The arena can shrink under memory pressure; never run more rows than
        // the scratch it actually bound.
        if (local_arena and self.prefill_arena_m < m) return error.ElasticPoolExhausted;
        defer self.releaseCodaPrestage() catch {};
        errdefer {
            self.driver.syncImm() catch {};
            self.releaseCodaPipeline(false) catch {};
        }
        const is_prefill = m > MAX_DECODE_M;
        const use_wht = self.kv_mode == .wht4 or self.kv_mode == .wht6;
        const calibrate_dc = use_wht and is_prefill and positions[0] == 0 and m >= 256 and !self.dc_mean_calibrated;
        self.calibrating_dc_mean = calibrate_dc;
        if (calibrate_dc) {
            self.dc_mean_calibrated = true;
            self.step_state.use_dc_mean = 1;
        } else {
            self.step_state.use_dc_mean = @intFromBool(use_wht and self.dc_mean_calibrated);
        }
        defer self.calibrating_dc_mean = false;

        if (m <= MAX_DECODE_M and self.prefill_arena_run == null) {
            const qpos: usize = @intCast(@max(0, positions[0]));
            const swa_parts = swaParts(@min(qpos + 1, mdl.SWA_WIN));
            const global_parts = decodeParts(qpos + 1);
            const sparse_active: u32 = if (opts.tree_masks != null and self.kv_mode != .wht6)
                0
            else if (self.sparseAt(qpos + 1))
                1
            else if (self.kv_mode == .wht6 and self.sparseAt(max_logical_pos + 1))
                2
            else
                0;
            const kv_bit: u32 = @as(u32, @backingInt(self.kv_mode)) << 20;
            const audit_bit: u32 = @as(u32, @intFromBool(self.audit_f32act_dense)) << 22;
            // Encode kv_mode + audit + sparse + both layer kinds so graph capture sees any grid/kernel change.
            self.active_parts = audit_bit | kv_bit | (sparse_active << 16) | (swa_parts << 8) | global_parts;
            self.split_decode = global_parts > 1;
            if (!uses_kvq) self.prepareDecodeKvStage(max_pos + 1);
        }
        self.invalidateOnceGraphsIfNeeded();

        // Update coherent Host-USM StepState (Torque indirect descriptor!)
        self.step_state.m = @intCast(m);
        self.step_state.pos0 = positions[0];
        self.step_state.save_ring = if (opts.save_ring and m <= MAX_DECODE_M) 1 else 0;
        self.step_state.record_draft = if (opts.record_draft and self.model.hasDraft()) 1 else 0;
        self.step_state.loopcd_active = if (opts.loopcd) 1 else 0;
        self.step_state.tree_active = @intFromBool(opts.tree_masks != null);
        self.step_state.think_steer_scale = if (opts.in_thinking and m <= MAX_DECODE_M) self.think_steer_scale else 0.0;
        self.step_state.think_end_msg_id = self.think_end_msg_id;
        self.step_state.think_text_id = self.think_text_id;
        self.step_state.think_tool_json_id = self.think_tool_json_id;
        self.step_state.think_tool_text_id = self.think_tool_text_id;
        if (opts.tree_masks) |masks| self.step_state.tree_masks = masks;
        for (0..m) |i| {
            self.step_state.positions[i] = positions[i];
            self.step_state.tok_ids[i] = tok_ids[i];
        }

        const cl = self.driver.imm_compute;
        const m_bytes = m * mdl.H * 4;
        const block_stride = self.cur_block_stride;
        const use_xmx_fa = (m > MAX_DECODE_M);
        if (m <= MAX_DECODE_M and self.sparse_kv and positions[0] > 0) {
            try self.ensureWhtSummariesFresh(cl, @as(usize, @intCast(positions[0])));
        }

        try self.verifyMark(cl, .boundary);
        // Upload optional Vision image embeddings
        if (opts.img_mask) |mask| {
            try self.driver.copySync(self.b_is_img, mask.ptr, m);
            if (opts.img_embeds) |emb| {
                try self.driver.copySync(self.b_img_emb, emb.ptr, m * mdl.H * 4);
            }
        } else {
            try self.driver.fillZero(cl, self.b_is_img, m);
        }

        // Merge all resident visits when possible; retain the 44-visit path for cold Coda.
        var pre_all_vram = true;
        for (0..mdl.CORE_START) |ip| if (!self.model.layers[ip].resident_vram) {
            pre_all_vram = false;
            break;
        };
        const coda18_19_vram = self.model.layers[18].resident_vram and self.model.layers[19].resident_vram;
        const cold_coda = self.firstColdCoda(20);
        const graph_coda_end: usize = if (cold_coda == null and !self.legacy_full44_profile) mdl.N_PHYS else 20;
        var n_blocks: usize = 0;
        var visit: usize = 0;
        var coda_start: usize = mdl.CORE_END;
        const pipeline_coda = m >= 256 and self.coda_pipeline_enabled;
        if (pipeline_coda) try self.retired_coda_copies.ensureUnusedCapacity(self.alloc, 2 * (mdl.N_PHYS - mdl.CORE_END));

        if (self.torque_enabled and self.prefill_arena_run == null and pre_all_vram and coda18_19_vram and m <= MAX_DECODE_M and opts.img_mask == null) {
            try self.verifyMark(cl, .setup);
            try self.driver.syncImm();
            var audit_graph: ?ze.ZeCommandListHandle = null;
            defer if (audit_graph) |graph| {
                _ = self.driver.f.zeCommandListDestroy(graph);
            };
            errdefer if (audit_graph != null) self.driver.syncCompute() catch {};
            if (self.merged_graphs[m] == null or self.verify_audit != null) {
                const fcl = try self.driver.createClosedOooCommandList();
                errdefer _ = self.driver.f.zeCommandListDestroy(fcl);
                try self.verifyMark(fcl, .boundary);
                try self.driver.setArg(self.k_embed, 0, self.model.embed_host);
                try self.driver.setArg(self.k_embed, 1, self.model.embed_norm);
                try self.driver.setArg(self.k_embed, 2, self.step_state);
                try self.driver.setArg(self.k_embed, 3, self.b_is_img);
                try self.driver.setArg(self.k_embed, 4, self.b_img_emb);
                try self.driver.setArg(self.k_embed, 5, self.b_cur);
                try self.driver.launch(fcl, self.k_embed, @intCast(m), 1, 1, 256, 1, 1);
                try self.driver.appendBarrier(fcl);
                var fnb: usize = 0;
                for (0..mdl.CORE_START) |ip| {
                    try self.enqueueVisitOoo(fcl, ip, ip, false, m, &fnb, self.model.hasDraft());
                }
                fnb = try self.recordCoreVisits(fcl, m, fnb, true, self.model.hasDraft(), true, false);
                for (mdl.CORE_END..graph_coda_end, 42..) |ip, coda_visit| {
                    try self.enqueueVisitOoo(fcl, ip, coda_visit, false, m, &fnb, self.model.hasDraft());
                }
                try self.driver.closeCommandList(fcl);
                if (self.verify_audit) |audit| {
                    audit_graph = fcl;
                    audit.captured_visits = audit.visits;
                } else {
                    self.merged_graphs[m] = fcl;
                    self.merged_captures += 1;
                }
            } else {
                self.merged_replays += 1;
            }
            try self.driver.executeCommandList(audit_graph orelse self.merged_graphs[m].?);
            if (cold_coda) |ip| try self.preStageCoda(ip, m);
            try self.driver.syncCompute();
            try self.verifyMark(cl, .boundary);
            n_blocks = 4; // ip=0, 6, 12, 18 triggered block boundaries
            visit = 42 + graph_coda_end - mdl.CORE_END;
            coda_start = graph_coda_end;
        } else {
            if (self.torque_enabled and self.verify_audit == null and self.prefill_arena_run == null and pre_all_vram and m <= MAX_DECODE_M and opts.img_mask == null) {
                try self.driver.syncImm();
                if (self.prelude_graphs[m] == null) {
                    const pcl = try self.driver.createClosedOooCommandList();
                    errdefer _ = self.driver.f.zeCommandListDestroy(pcl);
                    try self.driver.setArg(self.k_embed, 0, self.model.embed_host);
                    try self.driver.setArg(self.k_embed, 1, self.model.embed_norm);
                    try self.driver.setArg(self.k_embed, 2, self.step_state);
                    try self.driver.setArg(self.k_embed, 3, self.b_is_img);
                    try self.driver.setArg(self.k_embed, 4, self.b_img_emb);
                    try self.driver.setArg(self.k_embed, 5, self.b_cur);
                    try self.driver.launch(pcl, self.k_embed, @intCast(m), 1, 1, 256, 1, 1);
                    try self.driver.appendBarrier(pcl);
                    var pnb: usize = 0;
                    for (0..mdl.CORE_START) |ip| {
                        try self.enqueueVisitOoo(pcl, ip, ip, false, m, &pnb, self.model.hasDraft());
                    }
                    try self.driver.closeCommandList(pcl);
                    self.prelude_graphs[m] = pcl;
                }
                try self.driver.executeCommandList(self.prelude_graphs[m].?);
                try self.driver.syncCompute();
                n_blocks = 1;
                visit = mdl.CORE_START;
            } else {
                try self.driver.setArg(self.k_embed, 0, self.model.embed_host);
                try self.driver.setArg(self.k_embed, 1, self.model.embed_norm);
                try self.driver.setArg(self.k_embed, 2, self.step_state);
                try self.driver.setArg(self.k_embed, 3, self.b_is_img);
                try self.driver.setArg(self.k_embed, 4, self.b_img_emb);
                try self.driver.setArg(self.k_embed, 5, self.b_cur);
                try self.driver.launch(cl, self.k_embed, @intCast(m), 1, 1, 256, 1, 1);
                for (0..mdl.CORE_START) |ip| {
                    try self.enqueueVisit(cl, ip, visit, false, m, &n_blocks, false, opts.record_draft, use_xmx_fa);
                    visit += 1;
                }
            }

            // Send the weights on the copy queue while the independent core visits run.
            if (self.firstColdCoda(mdl.CORE_END)) |ip| {
                if (m >= 256 or m <= MAX_DECODE_M) {
                    // A streamed Prelude can still be reading the staging slots.
                    if (!pre_all_vram) try self.driver.syncImm();
                    if (pipeline_coda) {
                        for (0..2) |half| try self.queueCodaHalf(ip, half);
                    } else {
                        try self.preStageCoda(ip, m);
                    }
                }
            }

            n_blocks = try self.runCore(m, n_blocks, opts.record_draft, opts.loopcd, use_xmx_fa);
            visit = mdl.CORE_START + mdl.LOOP_COUNT * (mdl.CORE_END - mdl.CORE_START);
        }

        // Wake the CPU workers only if the remaining visits include cold experts.
        const wake_cpu = m <= MAX_DECODE_M and self.cold_split_mode != 3 and self.firstColdCoda(coda_start) != null;
        if (wake_cpu) self.cpu.prewarm();
        defer if (wake_cpu) self.cpu.park();
        for (coda_start..mdl.N_PHYS) |ip| {
            try self.enqueueVisit(cl, ip, visit, false, m, &n_blocks, false, opts.record_draft, use_xmx_fa);
            visit += 1;
        }
        if (wake_cpu) self.cpu.park();

        // 5. Final Output Attention-Residual + output_norm
        try self.launchArmix(cl, self.b_blocks, self.b_cur, self.model.output_res_q, self.b_h_out, null, n_blocks, block_stride, 1, m);
        try self.launchRms(cl, self.b_h_out, self.model.output_norm, self.b_h_norm, mdl.H, m, 0);

        if (opts.record_draft and self.model.dflash != null) {
            try self.d2d(cl, self.b_taps4 + 3 * m_bytes, self.b_h_norm, m_bytes);
            try self.enqueueDflashContext(cl, m);
        }

        try self.verifyMark(cl, .setup);
        // 7. Unembed + softcap(30) + GPU Top-128 + optional Scale-Exact LoopCD rescoring!
        if (opts.compute_logits) {
            const n_rows: usize = if (opts.all_logits and m <= MAX_DECODE_M) m else 1;
            const x_un = if (n_rows == 1) self.b_h_norm + (m - 1) * mdl.H * 4 else self.b_h_norm;
            if (n_rows == 1 and self.model.unembed.ggml_type == .iq4_xs) {
                // 2-row/SG16 100%-coalesced IQ4_XS head with fused softcap(30) (~1.00 ms at M=1!).
                try self.quantizeX(cl, x_un, self.b_xq, 1, mdl.H);
                try self.driver.setArg(self.k_lin_iq4xs_head, 0, self.model.unembed.ptr);
                try self.driver.setArg(self.k_lin_iq4xs_head, 1, self.b_xq);
                try self.driver.setArg(self.k_lin_iq4xs_head, 2, self.b_logits);
                try self.driver.setArg(self.k_lin_iq4xs_head, 3, @as(i32, mdl.VOCAB_UNPAD));
                try self.driver.setArg(self.k_lin_iq4xs_head, 4, @as(i32, mdl.H));
                try self.driver.setArg(self.k_lin_iq4xs_head, 5, self.model.unembed.row_bytes);
                try self.driver.setArg(self.k_lin_iq4xs_head, 6, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_lin_iq4xs_head, (mdl.VOCAB_UNPAD + 31) / 32, 1, 1, 256, 1, 1);
            } else if (n_rows >= 2 and n_rows <= 4 and self.model.unembed.ggml_type == .iq4_xs) {
                try self.quantizeX(cl, x_un, self.b_xq, n_rows, mdl.H);
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 0, self.model.unembed.ptr);
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 1, self.b_xq);
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 2, self.b_logits);
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 3, @as(i32, mdl.VOCAB_UNPAD));
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 4, @as(i32, mdl.H));
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 5, @as(i32, @intCast(n_rows)));
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 6, self.model.unembed.row_bytes);
                try self.driver.setArg(self.k_lin_iq4xs_head_m4, 7, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_lin_iq4xs_head_m4, (mdl.VOCAB_UNPAD + 3) / 4, @intCast(n_rows), 1, 256, 1, 1);
            } else if (n_rows >= 5 and self.model.unembed.ggml_type == .iq4_xs) {
                try self.quantizeX(cl, x_un, self.b_xq, n_rows, mdl.H);
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 0, self.model.unembed.ptr);
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 1, self.b_xq);
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 2, self.b_logits);
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 3, @as(i32, mdl.VOCAB_UNPAD));
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 4, @as(i32, mdl.H));
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 5, @as(i32, @intCast(n_rows)));
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 6, self.model.unembed.row_bytes);
                try self.driver.setArg(self.k_lin_iq4xs_head_m12, 7, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_lin_iq4xs_head_m12, (mdl.VOCAB_UNPAD + 15) / 16, @intCast((n_rows + 11) / 12), 1, 256, 1, 1);
            } else if (n_rows == 1 and self.model.unembed.ggml_type == .q5_k) {
                try self.quantizeX(cl, x_un, self.b_xq, 1, mdl.H);
                try self.driver.setArg(self.k_lin_q5k_head, 0, self.model.unembed.ptr);
                try self.driver.setArg(self.k_lin_q5k_head, 1, self.b_xq);
                try self.driver.setArg(self.k_lin_q5k_head, 2, self.b_logits);
                try self.driver.setArg(self.k_lin_q5k_head, 3, @as(i32, mdl.VOCAB_UNPAD));
                try self.driver.setArg(self.k_lin_q5k_head, 4, @as(i32, mdl.H));
                try self.driver.setArg(self.k_lin_q5k_head, 5, self.model.unembed.row_bytes);
                try self.driver.setArg(self.k_lin_q5k_head, 6, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_lin_q5k_head, (mdl.VOCAB_UNPAD + 31) / 32, 1, 1, 256, 1, 1);
            } else if (n_rows >= 2 and n_rows <= 4 and self.model.unembed.ggml_type == .q5_k) {
                try self.quantizeX(cl, x_un, self.b_xq, n_rows, mdl.H);
                try self.driver.setArg(self.k_lin_q5k_head_m4, 0, self.model.unembed.ptr);
                try self.driver.setArg(self.k_lin_q5k_head_m4, 1, self.b_xq);
                try self.driver.setArg(self.k_lin_q5k_head_m4, 2, self.b_logits);
                try self.driver.setArg(self.k_lin_q5k_head_m4, 3, @as(i32, mdl.VOCAB_UNPAD));
                try self.driver.setArg(self.k_lin_q5k_head_m4, 4, @as(i32, mdl.H));
                try self.driver.setArg(self.k_lin_q5k_head_m4, 5, @as(i32, @intCast(n_rows)));
                try self.driver.setArg(self.k_lin_q5k_head_m4, 6, self.model.unembed.row_bytes);
                try self.driver.setArg(self.k_lin_q5k_head_m4, 7, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_lin_q5k_head_m4, (mdl.VOCAB_UNPAD + 3) / 4, 1, 1, 64, 1, 1);
            } else {
                try self.dispatchLinear(cl, self.model.unembed, x_un, self.b_logits, n_rows, mdl.VOCAB_UNPAD, false);
                const tot_l: u32 = @intCast(n_rows * mdl.VOCAB_UNPAD);
                try self.driver.setArg(self.k_softcap, 0, self.b_logits);
                try self.driver.setArg(self.k_softcap, 1, @as(i32, @intCast(tot_l)));
                try self.driver.setArg(self.k_softcap, 2, mdl.SOFTCAP);
                try self.driver.launch(cl, self.k_softcap, (tot_l + 255) / 256, 1, 1, 256, 1, 1);
            }

            try self.verifyMark(cl, .head);
            try self.driver.setArg(self.k_topk128, 0, self.b_logits);
            try self.driver.setArg(self.k_topk128, 1, self.b_cand_val);
            try self.driver.setArg(self.k_topk128, 2, self.b_cand_idx);
            try self.driver.setArg(self.k_topk128, 3, self.b_cand_fin);
            try self.driver.setArg(self.k_topk128, 4, @as(i32, mdl.VOCAB_UNPAD));
            try self.driver.setArg(self.k_topk128, 5, @as(i32, @intCast(n_rows)));
            try self.driver.launch(cl, self.k_topk128, @intCast(n_rows), 1, 1, 256, 1, 1);

            // Score the shortlist from the first loop's hidden state.
            if (opts.loopcd) {
                const h1_src = if (n_rows == 1 and m <= MAX_DECODE_M)
                    self.b_h1_snap + (m - 1) * mdl.H * 4
                else
                    self.b_h1_snap;
                try self.launchRmsQuant(cl, h1_src, self.model.output_norm, self.b_h1_norm, self.b_xq, mdl.H, n_rows);

                // LoopCD shortlist rescoring is head-agnostic: IQ2_S ships an
                // IQ4_XS output head while IQ3_S/Q2_K_XL use Q5_K.
                const ku = if (self.model.unembed.ggml_type == .iq4_xs)
                    self.k_unemb128_iq4xs
                else
                    self.k_unemb128;
                try self.driver.setArg(ku, 0, self.model.unembed.ptr);
                try self.driver.setArg(ku, 1, self.b_xq);
                try self.driver.setArg(ku, 2, self.b_cand_idx);
                try self.driver.setArg(ku, 3, self.b_z1_val);
                try self.driver.setArg(ku, 4, @as(i32, mdl.H));
                try self.driver.setArg(ku, 5, @as(i32, @intCast(n_rows)));
                try self.driver.setArg(ku, 6, self.model.unembed.row_bytes);
                try self.driver.setArg(ku, 7, mdl.SOFTCAP);
                try self.driver.launch(cl, ku, @intCast(n_rows), 128 / 16, 1, 256, 1, 1);

                try self.driver.setArg(self.k_loopcd, 0, self.b_cand_val);
                try self.driver.setArg(self.k_loopcd, 1, self.b_z1_val);
                try self.driver.setArg(self.k_loopcd, 2, self.b_cand_idx);
                try self.driver.setArg(self.k_loopcd, 3, opts.loopcd_alpha);
                try self.driver.setArg(self.k_loopcd, 4, opts.loopcd_beta);
                try self.driver.setArg(self.k_loopcd, 5, @as(i32, @intCast(n_rows)));
                try self.driver.launch(cl, self.k_loopcd, @intCast(n_rows), 1, 1, 128, 1, 1);
            }

            try self.verifyMark(cl, .top128_loopcd);
            if (out_top128) |dst| {
                const nr = @min(n_rows, dst.len);
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_top_val, self.b_cand_val, nr * 128 * 4, null, 0, null));
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_top_idx, self.b_cand_idx, nr * 128 * 4, null, 0, null));
                try ze.checkZe(self.driver.f.zeCommandListAppendMemoryCopy(cl, self.h_top_fin, self.b_cand_fin, nr, null, 0, null));
                try self.verifyMark(cl, .readback);
                try self.driver.syncImm();
                for (0..nr) |r| {
                    @memcpy(&dst[r].val, self.h_top_val[r * 128 .. (r + 1) * 128]);
                    @memcpy(&dst[r].idx, self.h_top_idx[r * 128 .. (r + 1) * 128]);
                    dst[r].finite = self.h_top_fin[r];
                }
            } else {
                try self.driver.syncImm();
            }
        } else {
            try self.driver.syncImm();
        }
        if (opts.record_draft and self.model.dflash != null) {
            const start: usize = @intCast(positions[0]);
            if (start != self.dflash_context_end) self.dflash_context_start = start;
            self.dflash_context_end = max_pos + 1;
            self.dflash_context_start = @max(self.dflash_context_start, self.dflash_context_end -| mdl.DFLASH_KV_SLOTS);
        }
        if (self.prof_prefill) |times| {
            for (times) |mark| {
                self.prof_prefill_ticks[0] += self.timestampDelta(mark[0], mark[1]) + self.timestampDelta(mark[3], mark[4]);
                self.prof_prefill_ticks[1] += self.timestampDelta(mark[2], mark[3]);
                self.prof_prefill_ticks[2] += self.timestampDelta(mark[5], mark[6]);
            }
            for (self.prof_prestage_visits, 0..) |mask, half| {
                var staged = mask;
                while (staged != 0) {
                    const visit_idx = @ctz(staged);
                    const mark = 7 + half * 2;
                    self.prof_prestage_ticks += self.timestampDelta(times[visit_idx][mark], times[visit_idx][mark + 1]);
                    staged &= staged - 1;
                }
            }
        }
        try self.releaseCodaPipeline(true);
        if (uses_kvq and opts.tree_masks == null) try self.kvq_cache.?.commit(pos0, tok_ids, null);
        if (self.sparse_kv and self.kv_mode == .wht4 and opts.tree_masks == null) {
            const num_blocks = @min((max_pos + 1 + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS, WHT_MAX_PAGES);
            if (num_blocks > 0) {
                for (&self.kv_bounds_verified_blk) |*v| v.* = num_blocks - 1;
            }
        }
        self.cur_seq_len = max_pos + 1;
    }

    fn dflashKernel(self: *Engine, kernel: DflashKernel) ze.ZeKernelHandle {
        return self.dflash_kernels[@backingInt(kernel)].?;
    }

    fn dflashKvPlane(self: *const Engine, layer: usize, value: bool) [*]u8 {
        return self.dflash_kv.? + (2 * layer + @intFromBool(value)) * dflash_kv_plane_bytes;
    }

    fn enqueueDflashContext(self: *Engine, cl: ze.ZeCommandListHandle, m: usize) !void {
        const d = self.driver;
        const model = &self.model.dflash.?;
        const pack = self.dflashKernel(.pack);
        // The target residual blocks are dead after the final RMSNorm.
        try d.setArg(pack, 0, self.b_taps4);
        try d.setArg(pack, 1, self.b_blocks);
        try d.setArg(pack, 2, @as(i32, @intCast(m)));
        try d.launch(cl, pack, 4 * mdl.H / 256, @intCast(m), 1, 256, 1, 1);
        const fc = model.fc;
        const weight_bytes = @as(usize, fc.rows) * fc.cols * @sizeOf(f16);
        const activation_bytes = m * fc.cols * @sizeOf(f16);
        const moe_pairs = self.prefill_arena_m * mdl.TOPK;
        if (m >= 32 and weight_bytes <= moe_pairs * mdl.H * @sizeOf(f32) and
            activation_bytes <= moe_pairs * mdl.I * @sizeOf(f32))
        {
            // The prefill MoE buffers are available after the target output norm.
            try self.launchXmxLinear(cl, fc, self.b_blocks, self.b_mlp_in, m, fc.rows, self.b_moe_h, self.b_moe_yp, false);
        } else {
            // The attention input and encoder output can alias in the prefill arena.
            const encoder_xq = self.b_blocks + 4 * m * mdl.H * @sizeOf(f32);
            try self.dispatchLinearWithXq(cl, fc, self.b_blocks, encoder_xq, self.b_mlp_in, m, null, false);
        }
        try self.launchRmsQuant(cl, self.b_mlp_in, model.ctx_norm, self.b_mlp_in, self.b_xq, mdl.H, m);
        const xmx = self.xmx_max_m >= m and m >= 32;
        const store = self.dflashKernel(.store);
        for (model.layers, 0..) |layer, i| {
            try self.dispatchLinear(cl, layer.wk, self.b_mlp_in, self.b_k_raw, m, null, !xmx);
            try self.dispatchLinear(cl, layer.wv, self.b_mlp_in, self.b_v_raw, m, null, true);
            try d.setArg(store, 0, self.b_k_raw);
            try d.setArg(store, 1, self.b_v_raw);
            try d.setArg(store, 2, layer.k_norm);
            try d.setArg(store, 3, self.dflashKvPlane(i, false));
            try d.setArg(store, 4, self.dflashKvPlane(i, true));
            try d.setArg(store, 5, self.step_state);
            try d.setArg(store, 6, @as(f32, 10000));
            try d.launch(cl, store, @intCast(m), mdl.NKV, 1, mdl.HD, 1, 1);
        }
    }

    pub fn canDraftDflash(self: *const Engine, pos: usize) bool {
        return self.dflash_kv != null and self.dflash_context_end == pos and
            self.dflash_context_start <= pos -| (mdl.DFLASH_WINDOW - 1);
    }

    pub fn truncateDflashContext(self: *Engine, pos: usize) void {
        self.dflash_context_end = @min(self.dflash_context_end, pos);
    }

    fn launchDflashConv(self: *Engine, cl: ze.ZeCommandListHandle, x: [*]u8, coefficients: [*]u8, base: [*]u8, out: [*]u8, side: i32) !void {
        const k = self.dflashKernel(.conv);
        try self.driver.setArg(k, 0, x);
        try self.driver.setArg(k, 1, coefficients);
        try self.driver.setArg(k, 2, base);
        try self.driver.setArg(k, 3, out);
        try self.driver.setArg(k, 4, side);
        try self.driver.launch(cl, k, mdl.H / 256, mdl.DFLASH_BLOCK, 1, 256, 1, 1);
    }

    fn launchXmxDense(
        self: *Engine,
        cl: ze.ZeCommandListHandle,
        mat: mdl.DevMat,
        xq_buf: [*]u8,
        y_f32: [*]u8,
        n: u32,
        k: u32,
        m: usize,
        softcap: f32,
    ) !bool {
        const use_m8 = m <= 8;
        const use_bm32 = mat.q8p_prefill and self.bm32_prefill and m >= 32;
        const tile_m: usize = if (use_bm32) 32 else if (use_m8) 8 else 12;
        const gy: u32 = @intCast((m + tile_m - 1) / tile_m);
        const m_i32: i32 = @intCast(m);
        // Use Xe2 XMX INT8 DPAS for Q8_0 (32-row packed & unpacked), Q6_K, and IQ3_XXS where DPAS
        // cuts Ora-2.6bpw dense latency by 2.0-2.3x. Keep unpacked Q4_K/Q5_K/IQ4_XS on 100%-coalesced
        // 128-GRF DP4A kernels where contiguous per-row bursts beat strided unpacked loads.
        const kern: ze.ZeKernelHandle = switch (mat.ggml_type) {
            .q8_0 => blk: {
                if (k % 32 != 0) return false;
                break :blk if (mat.draft_packed_q8)
                    (if (use_bm32) self.k_xmx_q8p_bm32 else if (use_m8) self.k_xmx_q8p_m8 else self.k_xmx_q8p_m12)
                else
                    (if (use_m8) self.k_xmx_q8_m8 else self.k_xmx_q8_m12);
            },
            .q6_k => if (k % 256 == 0) (if (use_m8) self.k_xmx_q6k_m8 else self.k_xmx_q6k_m12) else return false,
            .iq3_xxs => if (k % 256 == 0) (if (use_m8) self.k_xmx_iq3xxs_m8 else self.k_xmx_iq3xxs_m12) else return false,
            else => return false,
        };
        try self.driver.setArg(kern, 0, mat.ptr);
        try self.driver.setArg(kern, 1, xq_buf);
        if (mat.ggml_type == .iq3_xxs) {
            try self.driver.setArg(kern, 2, self.model.iq_grids_dev);
            try self.driver.setArg(kern, 3, y_f32);
            try self.driver.setArg(kern, 4, @as(i32, @intCast(n)));
            try self.driver.setArg(kern, 5, @as(i32, @intCast(k)));
            try self.driver.setArg(kern, 6, m_i32);
            try self.driver.setArg(kern, 7, mat.row_bytes);
            try self.driver.setArg(kern, 8, softcap);
        } else {
            try self.driver.setArg(kern, 2, y_f32);
            try self.driver.setArg(kern, 3, @as(i32, @intCast(n)));
            try self.driver.setArg(kern, 4, @as(i32, @intCast(k)));
            try self.driver.setArg(kern, 5, m_i32);
            try self.driver.setArg(kern, 6, mat.row_bytes);
            try self.driver.setArg(kern, 7, softcap);
        }
        try self.driver.launch(cl, kern, (n + 63) / 64, gy, 1, 64, 1, 1);
        return true;
    }

    fn launchVerifyAttentionProjections(self: *Engine, cl: ze.ZeCommandListHandle, lw: *const mdl.LayerWeights, xq_k: [*]u8, xq_v: [*]u8, m: usize) !bool {
        if (self.audit_f32act_dense) return false;
        if (m == 0 or m > MAX_DECODE_M) return false;
        const mats = [_]mdl.DevMat{ lw.wq, lw.wk, lw.wv, lw.wgate };
        var all_q8p = true;
        var all_dp4a_fused = (m > 1);
        for (mats, [_]u32{ 3072, 1024, 1024, 3072 }) |mat, rows| {
            if (mat.cols != mdl.H or mat.rows != rows) return false;
            if (mat.ggml_type != .q8_0 or !mat.draft_packed_q8) all_q8p = false;
            switch (mat.ggml_type) {
                .q4_k, .q5_k, .iq4_xs => {},
                else => all_dp4a_fused = false,
            }
        }
        if (all_q8p) {
            // Zero-SLM 25 KB dedicated fused packed-Q8_0 Q+K+V+Gate (covers all 36 Looped Core visits on Ora-2.6bpw!).
            const kernel = if (m <= 8) self.k_xmx_attn_qkvg_q8p_m8 else self.k_xmx_attn_qkvg_q8p_m12;
            try self.driver.setArg(kernel, 0, @as(i32, @intCast(m)));
            try self.driver.setArg(kernel, 1, lw.wq.ptr);
            try self.driver.setArg(kernel, 2, self.b_xq);
            try self.driver.setArg(kernel, 3, self.b_q);
            try self.driver.setArg(kernel, 4, lw.wq.row_bytes);
            try self.driver.setArg(kernel, 5, lw.wk.ptr);
            try self.driver.setArg(kernel, 6, xq_k);
            try self.driver.setArg(kernel, 7, self.b_k_raw);
            try self.driver.setArg(kernel, 8, lw.wk.row_bytes);
            try self.driver.setArg(kernel, 9, lw.wv.ptr);
            try self.driver.setArg(kernel, 10, xq_v);
            try self.driver.setArg(kernel, 11, self.b_v_raw);
            try self.driver.setArg(kernel, 12, lw.wv.row_bytes);
            try self.driver.setArg(kernel, 13, lw.wgate.ptr);
            try self.driver.setArg(kernel, 14, self.b_gate_attn);
            try self.driver.setArg(kernel, 15, lw.wgate.row_bytes);
            try self.driver.launch(cl, kernel, (3072 + 1024 + 1024 + 3072) / 64, 1, 1, 64, 1, 1);
            return true;
        }
        if (all_dp4a_fused) {
            // 100%-coalesced 128-GRF fused DP4A Q+K+V+Gate for unpacked Q4_K/Q5_K/IQ4_XS (IQ2_S M=2..12!).
            const kernel = self.k_lin_attn[if (m <= 2) 0 else if (m <= 4) 1 else if (m <= 8) 2 else 3];
            try self.driver.setArg(kernel, 0, @as(i32, @intCast(m)));
            const outputs = [_][*]u8{ self.b_q, self.b_k_raw, self.b_v_raw, self.b_gate_attn };
            const inputs = [_][*]u8{ self.b_xq, xq_k, xq_v };
            var arg: u32 = 1;
            for (mats, outputs, 0..) |mat, out, i| {
                try self.driver.setArg(kernel, arg, mat.ptr);
                arg += 1;
                if (i < inputs.len) {
                    try self.driver.setArg(kernel, arg, inputs[i]);
                    arg += 1;
                }
                try self.driver.setArg(kernel, arg, out);
                try self.driver.setArg(kernel, arg + 1, @as(i32, @intCast(@backingInt(mat.ggml_type))));
                try self.driver.setArg(kernel, arg + 2, mat.row_bytes);
                arg += 3;
            }
            try self.driver.launch(cl, kernel, (3072 + 1024 + 1024 + 3072) / 4, 1, 1, 64, 1, 1);
            return true;
        }
        return false;
    }

    fn launchDflashProjection(self: *Engine, cl: ze.ZeCommandListHandle, mats: []const mdl.DevMat, outputs: []const [*]u8, x: [*]u8, reuse_xq: bool) !void {
        const mat = mats[0];
        // Standard GGUF Q6_K drafter (or any non-Q8_0 tensor) uses the proven
        // per-matrix DP4A dispatch instead of the fused Q8_0 XMX kernel.
        var fused_q8 = true;
        for (mats) |mm| if (mm.ggml_type != .q8_0) {
            fused_q8 = false;
            break;
        };
        if (!fused_q8) {
            if (!reuse_xq) try self.quantizeX(cl, x, self.b_xq, mdl.DFLASH_BLOCK, mat.cols);
            for (mats, outputs) |mm, out| try self.dispatchLinearWithXq(cl, mm, x, self.b_xq, out, mdl.DFLASH_BLOCK, null, true);
            return;
        }
        if (!reuse_xq) try self.quantizeX(cl, x, self.b_xq, mdl.DFLASH_BLOCK, mat.cols);
        const k = self.k_dflash_xmx.?;
        try self.driver.setArg(k, 0, mat.ptr);
        try self.driver.setArg(k, 1, self.b_xq);
        try self.driver.setArg(k, 2, outputs[0]);
        try self.driver.setArg(k, 3, @as(i32, @intCast(mat.rows)));
        try self.driver.setArg(k, 4, @as(i32, @intCast(mat.cols)));
        var rows = mat.rows;
        for (1..3) |i| {
            const arg: u32 = @intCast(5 + 3 * (i - 1));
            if (i < mats.len) {
                std.debug.assert(rows % 64 == 0 and mats[i].cols == mat.cols);
                try self.driver.setArg(k, arg, mats[i].ptr);
                try self.driver.setArg(k, arg + 1, outputs[i]);
                try self.driver.setArg(k, arg + 2, @as(i32, @intCast(mats[i].rows)));
                rows += mats[i].rows;
            } else {
                try self.driver.setArg(k, arg, @as(usize, 0));
                try self.driver.setArg(k, arg + 1, @as(usize, 0));
                try self.driver.setArg(k, arg + 2, @as(i32, 0));
            }
        }
        var packed_mask: u32 = 0;
        for (mats, 0..) |projection, i| {
            if (projection.draft_packed_q8) packed_mask |= @as(u32, 1) << @intCast(i);
        }
        try self.driver.setArg(k, 11, packed_mask);
        try self.driver.launch(cl, k, (rows + 63) / 64, 1, 1, 64, 1, 1);
    }

    fn launchDflashLinear(self: *Engine, cl: ze.ZeCommandListHandle, mat: mdl.DevMat, x: [*]u8, out: [*]u8, reuse_xq: bool) !void {
        try self.launchDflashProjection(cl, &.{mat}, &.{out}, x, reuse_xq);
    }

    fn launchDflashAddRms(self: *Engine, cl: ze.ZeCommandListHandle, norm: [*]u8, out: [*]u8) !void {
        const kernel = self.k_dflash_add_rms.?;
        try self.driver.setArg(kernel, 0, self.b_h_out);
        try self.driver.setArg(kernel, 1, self.b_cur);
        try self.driver.setArg(kernel, 2, norm);
        try self.driver.setArg(kernel, 3, out);
        try self.driver.setArg(kernel, 4, self.b_xq);
        try self.driver.launch(cl, kernel, mdl.DFLASH_BLOCK, 1, 1, 256, 1, 1);
    }

    fn recordDflash(self: *Engine, cl: ze.ZeCommandListHandle) !void {
        const d = self.driver;
        const model = &self.model.dflash.?;
        const m = mdl.DFLASH_BLOCK;
        const q = self.b_moe_h;
        const attended = q + m * mdl.DFLASH_HEADS * mdl.HD * 4;
        const gate = self.b_moe_yp;
        const up = gate + m * mdl.DFLASH_FFN * 4;
        const swiglu = self.dflashKernel(.swiglu);
        const rope = self.dflashKernel(.rope);
        const attention = self.dflashKernel(.attention);

        try d.setArg(self.k_embed, 0, self.model.embed_host);
        try d.setArg(self.k_embed, 1, model.embed_norm);
        try d.setArg(self.k_embed, 2, self.step_state);
        try d.setArg(self.k_embed, 3, @as(usize, 0));
        try d.setArg(self.k_embed, 4, @as(usize, 0));
        try d.setArg(self.k_embed, 5, self.b_cur);
        try d.launch(cl, self.k_embed, m, 1, 1, 256, 1, 1);
        try self.launchRmsQuant(cl, self.b_cur, model.layers[0].attn_norm, self.b_res, self.b_xq, mdl.H, m);
        for (model.layers, 0..) |layer, i| {
            try self.launchDflashLinear(cl, layer.attn_conv_proj, self.b_res, self.b_cat, true);
            try self.launchDflashConv(cl, self.b_res, self.b_cat, layer.attn_conv_base, self.b_h_out, 0);
            try self.launchDflashProjection(cl, &.{ layer.wq, layer.wk, layer.wv }, &.{ q, self.b_k_raw, self.b_v_raw }, self.b_h_out, false);
            for ([_][*]u8{ q, self.b_k_raw }, [_][*]u8{ layer.q_norm, layer.k_norm }, [_]u32{ mdl.DFLASH_HEADS, mdl.NKV }) |heads, norm, nh| {
                try d.setArg(rope, 0, heads);
                try d.setArg(rope, 1, norm);
                try d.setArg(rope, 2, @as(i32, @intCast(nh)));
                try d.setArg(rope, 3, self.step_state);
                try d.setArg(rope, 4, @as(f32, 10000));
                try d.launch(cl, rope, m, nh, 1, mdl.HD, 1, 1);
            }
            try d.setArg(attention, 0, q);
            try d.setArg(attention, 1, self.b_k_raw);
            try d.setArg(attention, 2, self.b_v_raw);
            try d.setArg(attention, 3, self.dflashKvPlane(i, false));
            try d.setArg(attention, 4, self.dflashKvPlane(i, true));
            try d.setArg(attention, 5, attended);
            try d.setArg(attention, 6, self.step_state);
            try d.launch(cl, attention, m, mdl.DFLASH_HEADS / 2, 1, 128, 1, 1);
            try self.launchDflashLinear(cl, layer.wo, attended, self.b_mlp_in, false);
            try self.launchDflashConv(cl, self.b_mlp_in, self.b_cat, layer.attn_conv_base, self.b_h_out, 1);
            try self.launchDflashAddRms(cl, layer.ffn_norm, self.b_res);
            try self.launchDflashLinear(cl, layer.ffn_conv_proj, self.b_res, self.b_cat, true);
            try self.launchDflashConv(cl, self.b_res, self.b_cat, layer.ffn_conv_base, self.b_h_out, 0);
            try self.launchDflashProjection(cl, &.{ layer.gate, layer.up }, &.{ gate, up }, self.b_h_out, false);
            try d.setArg(swiglu, 0, gate);
            try d.setArg(swiglu, 1, up);
            try d.setArg(swiglu, 2, gate);
            try d.setArg(swiglu, 3, @as(i32, m * mdl.DFLASH_FFN));
            try d.launch(cl, swiglu, (m * mdl.DFLASH_FFN + 255) / 256, 1, 1, 256, 1, 1);
            try self.launchDflashLinear(cl, layer.down, gate, self.b_mlp_in, false);
            try self.launchDflashConv(cl, self.b_mlp_in, self.b_cat, layer.ffn_conv_base, self.b_h_out, 1);
            if (i + 1 < model.layers.len) {
                try self.launchDflashAddRms(cl, model.layers[i + 1].attn_norm, self.b_res);
            } else {
                try self.launchDflashAddRms(cl, model.output_norm, self.b_h_norm);
            }
        }
        try self.launchDflashLinear(cl, model.selector, self.b_h_norm, self.b_mlp_in, true);
        const xq_stride = mdl.H / 32 * 40;
        // DFlash 2 scores its shortlist with the target's own output head. The
        // IQ2_S head is IQ4_XS (136 B/superblock), so it needs its own DPAS
        // kernel; the Q5_K one (176 B) would read out of bounds.
        const head = if (self.model.unembed.ggml_type == .iq4_xs)
            self.k_dflash_head_iq4xs.?
        else
            self.k_dflash_head.?;
        try d.setArg(head, 0, self.model.unembed.ptr);
        try d.setArg(head, 1, self.b_xq + xq_stride);
        try d.setArg(head, 2, self.b_logits);
        try d.setArg(head, 3, @as(i32, mdl.VOCAB_UNPAD));
        try d.setArg(head, 4, @as(i32, mdl.H));
        try d.launch(cl, head, (mdl.VOCAB_UNPAD + 63) / 64, 1, 1, 64, 1, 1);
        const top16 = self.dflashKernel(.top16);
        try d.setArg(top16, 0, self.b_logits);
        try d.setArg(top16, 1, self.b_moe_h);
        try d.setArg(top16, 2, self.b_cand_val);
        try d.setArg(top16, 3, self.b_cand_idx);
        try d.setArg(top16, 4, @as(i32, mdl.VOCAB_UNPAD));
        try d.setArg(top16, 5, @as(i32, 0));
        try d.launch(cl, top16, m - 1, (mdl.VOCAB_UNPAD + 4095) / 4096, 1, 256, 1, 1);
        try d.setArg(top16, 5, @as(i32, 1));
        try d.launch(cl, top16, m - 1, 1, 1, 256, 1, 1);
        try self.d2d(cl, @ptrCast(self.h_top_val), self.b_cand_val, (m - 1) * 128 * 4);
        try self.d2d(cl, @ptrCast(self.h_top_idx), self.b_cand_idx, (m - 1) * 128 * 4);
        try self.d2d(cl, @ptrCast(self.h_mlp_in), self.b_mlp_in + mdl.DFLASH_RANK * 4, (m - 1) * mdl.DFLASH_RANK * 4);
    }

    pub fn runDflashBlock(self: *Engine, anchor: i32, pos: usize) !void {
        if (!self.canDraftDflash(pos) or self.prefill_arena_run != null) return error.InvalidDflashContext;
        self.step_state.m = mdl.DFLASH_BLOCK;
        self.step_state.pos0 = @intCast(pos);
        self.step_state.tok_ids[0] = anchor;
        @memset(self.step_state.tok_ids[1..mdl.DFLASH_BLOCK], mdl.DFLASH_MASK);
        if (self.torque_enabled) {
            if (self.dflash_graph == null) {
                const cl = try self.driver.createClosedCommandList();
                errdefer _ = self.driver.f.zeCommandListDestroy(cl);
                try self.recordDflash(cl);
                try self.driver.closeCommandList(cl);
                self.dflash_graph = cl;
            }
            try self.driver.executeCommandList(self.dflash_graph.?);
            try self.driver.syncCompute();
        } else {
            try self.recordDflash(self.driver.imm_compute);
            try self.driver.syncImm();
        }
    }
    /// DFlash 2 draft breakdown: total, the 200K head, and the raw weight bytes
    /// the five dense layers must stream, so the arithmetic ceiling is visible.
    pub fn benchDflash(self: *Engine, io: std.Io, anchor: i32, pos: usize, reps: usize) !void {
        if (!self.canDraftDflash(pos)) return error.InvalidDflashContext;
        var wbytes: u64 = 0;
        const d = &self.model.dflash.?;
        for (d.layers) |layer| {
            const ms = [_]mdl.DevMat{ layer.attn_conv_proj, layer.wq, layer.wk, layer.wv, layer.wo, layer.ffn_conv_proj, layer.gate, layer.up, layer.down };
            for (ms) |mm| wbytes += @as(u64, mm.rows) * mm.cols * 34 / 32;
        }
        for ([_]mdl.DevMat{ d.fc, d.selector }) |mm| wbytes += @as(u64, mm.rows) * mm.cols * 34 / 32;
        wbytes += @as(u64, mdl.VOCAB_UNPAD) * self.model.unembed.row_bytes;

        const cl = self.driver.imm_compute;
        const head = if (self.model.unembed.ggml_type == .iq4_xs) self.k_dflash_head_iq4xs.? else self.k_dflash_head.?;
        const xq_stride = mdl.H / 32 * 40;
        const reps_u: u32 = @intCast(reps);
        for (0..4) |_| {
            try self.runDflashBlock(anchor, pos);
        }
        const t0 = std.Io.Clock.awake.now(io);
        for (0..reps) |_| {
            try self.runDflashBlock(anchor, pos);
        }
        try self.driver.syncImm();
        const t1 = std.Io.Clock.awake.now(io);
        for (0..reps) |_| {
            try self.driver.setArg(head, 0, self.model.unembed.ptr);
            try self.driver.setArg(head, 1, self.b_xq + xq_stride);
            try self.driver.setArg(head, 2, self.b_logits);
            try self.driver.setArg(head, 3, @as(i32, mdl.VOCAB_UNPAD));
            try self.driver.setArg(head, 4, @as(i32, mdl.H));
            try self.driver.launch(cl, head, (mdl.VOCAB_UNPAD + 63) / 64, 1, 1, 64, 1, 1);
        }
        try self.driver.syncImm();
        const t2 = std.Io.Clock.awake.now(io);
        const per = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(reps_u));
        const head_ms = @as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(reps_u));
        const head_bytes = @as(f64, @floatFromInt(mdl.VOCAB_UNPAD)) * @as(f64, @floatFromInt(self.model.unembed.row_bytes));
        const layers_bytes = @as(f64, @floatFromInt(wbytes)) - head_bytes;
        std.debug.print("[bench-dflash] depth={d} standalone {d:.3} ms | isolated 200K head {d:.3} ms ({d:.1} GB/s) | dense weights {d:.0} MiB\n", .{
            pos, per, head_ms, head_bytes / (head_ms * 1e-3) / 1e9, layers_bytes / 1048576.0,
        });
    }

    /// DFlash 2 draft breakdown: total, the 200K head, and the raw weight bytes
    /// Detailed per-phase & per-op GPU latency profiler for M=1 decode, M=6 verify, and M=64 prefill.
    pub fn runProfile(self: *Engine, io: std.Io) !void {
        for (self.model.layers) |lw| {
            if (lw.gu_type.packedExpert() or lw.dn_type.packedExpert()) return error.PackedModelRequiresProfileDepth;
        }
        // The legacy microbenchmarks time the final four visits independently.
        self.legacy_full44_profile = true;
        defer self.legacy_full44_profile = false;
        const cl = self.driver.imm_compute;
        const d = self.driver;
        const msOf = struct {
            fn f(t0: std.Io.Timestamp, i_o: std.Io) f64 {
                return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(i_o)).nanoseconds)) / 1e6;
            }
        }.f;

        // Warmup 2 M=1 steps so Torque graphs & GPU clocks are at steady-state boost (2850 MHz)
        try self.resetState();
        var top: [1]Top128Result = undefined;
        const t1 = [1]i32{100};
        var p1 = [1]i32{0};
        try self.forward(&t1, &p1, .{ .compute_logits = true, .record_draft = true }, &top);
        p1[0] = 1;
        try self.forward(&t1, &p1, .{ .compute_logits = true, .record_draft = true }, &top);

        // 1. Measure M=1 macro phases (averaged over 8 steps using merged 44-visit OOO Torque graph!)
        self.prof_io = io;
        self.prof_cold_pre_ns = 0;
        self.prof_cold_dma_ns = 0;
        self.prof_cold_cpu_ns = 0;
        self.prof_cold_gpu_ns = 0;
        self.prof_cold_calls = 0;
        self.prof_cold_cpu_exps = 0;
        self.prof_cold_gpu_exps = 0;
        defer self.prof_io = null;

        var t_full44: f64 = 0;
        var t_coda_cold: f64 = 0;
        var t_head: f64 = 0;
        const N_IT: usize = 8;
        for (0..N_IT) |it| {
            const pos: i32 = @intCast(2 + it);
            self.step_state.m = 1;
            self.step_state.pos0 = pos;
            self.step_state.positions[0] = pos;
            self.step_state.tok_ids[0] = 200;
            self.step_state.save_ring = 0;
            self.step_state.record_draft = 1;
            try d.syncImm();

            var t0 = std.Io.Clock.awake.now(io);
            try d.executeCommandList(self.merged_graphs[1].?);
            try d.syncCompute();
            t_full44 += msOf(t0, io);

            var nb: usize = 4;
            t0 = std.Io.Clock.awake.now(io);
            if (self.cold_split_mode != 3) self.cpu.prewarm();
            for (20..24) |ip| {
                try self.enqueueVisit(cl, ip, 42 + (ip - 18), false, 1, &nb, false, false, false);
            }
            if (self.cold_split_mode != 3) self.cpu.park();
            try d.syncImm();
            t_coda_cold += msOf(t0, io);

            t0 = std.Io.Clock.awake.now(io);
            try self.launchArmix(cl, self.b_blocks, self.b_cur, self.model.output_res_q, self.b_h_out, null, nb, self.cur_block_stride, 1, 1);
            try self.launchRms(cl, self.b_h_out, self.model.output_norm, self.b_h_norm, mdl.H, 1, 0);
            try self.quantizeX(cl, self.b_h_norm, self.b_xq, 1, mdl.H);
            const prof_head = if (self.model.unembed.ggml_type == .iq4_xs)
                self.k_lin_iq4xs_head
            else
                self.k_lin_q5k_head;
            try d.setArg(prof_head, 0, self.model.unembed.ptr);
            try d.setArg(prof_head, 1, self.b_xq);
            try d.setArg(prof_head, 2, self.b_logits);
            try d.setArg(prof_head, 3, @as(i32, mdl.VOCAB_UNPAD));
            try d.setArg(prof_head, 4, @as(i32, mdl.H));
            try d.setArg(prof_head, 5, self.model.unembed.row_bytes);
            try d.setArg(prof_head, 6, mdl.SOFTCAP);
            try d.launch(cl, prof_head, (mdl.VOCAB_UNPAD + 31) / 32, 1, 1, 256, 1, 1);
            try d.setArg(self.k_topk128, 0, self.b_logits);
            try d.setArg(self.k_topk128, 1, self.b_cand_val);
            try d.setArg(self.k_topk128, 2, self.b_cand_idx);
            try d.setArg(self.k_topk128, 3, self.b_cand_fin);
            try d.setArg(self.k_topk128, 4, @as(i32, mdl.VOCAB_UNPAD));
            try d.setArg(self.k_topk128, 5, @as(i32, 1));
            try d.launch(cl, self.k_topk128, 1, 1, 1, 256, 1, 1);
            try d.syncImm();
            t_head += msOf(t0, io);
        }
        const nf: f64 = @floatFromInt(N_IT);
        const dma_wait_m1 = self.prof_dma_wait_ns;
        self.prof_io = null;

        // 2. Micro-profile ONE Core layer (L9: IQ3_S gu + IQ4_NL dn, pass 1 with controllers) at M=1 & M=64!
        const lw9 = &self.model.layers[9];
        const lw21 = &self.model.layers[21]; // cold IQ3_S + IQ4_NL
        try d.syncImm();

        // Time QKV+Gate+Wo (M=1), MoE GU (M=1), MoE DN (M=1), Unembed (M=1), Cold PCIe DMA (8 exps)
        var t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            try self.dispatchLinear(cl, lw9.wq, self.b_in3, self.b_q, 1, null, false);
            try self.dispatchLinear(cl, lw9.wk, self.b_in3, self.b_k_raw, 1, null, true);
            try self.dispatchLinear(cl, lw9.wv, self.b_in3, self.b_v_raw, 1, null, true);
            try self.dispatchLinear(cl, lw9.wgate, self.b_in3, self.b_gate_attn, 1, null, true);
            try self.dispatchLinear(cl, lw9.wo, self.b_attn_out, self.b_wo_raw, 1, null, false);
        }
        try d.syncImm();
        const t_qkv_wo_m1 = msOf(t0, io) / 10.0;

        t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            try self.quantizeX(cl, self.b_mlp_in, self.b_xq, 1, mdl.H);
            const kgu = self.moeGuKernelFor(lw9.gu_type);
            const lx = moeGuLxFor(lw9.gu_type);
            try d.setArg(kgu, 0, lw9.gu_vram.?);
            try d.setArg(kgu, 1, self.b_topk_idx);
            try d.setArg(kgu, 2, self.b_xq);
            try d.setArg(kgu, 3, self.model.iq_grids_dev);
            try d.setArg(kgu, 4, self.b_moe_h);
            try d.setArg(kgu, 5, lw9.gu_exp_bytes);
            try d.setArg(kgu, 6, lw9.gu_row_bytes);
            try d.launch(cl, kgu, 8, @as(u32, @intCast(mdl.I)) / (lx / 16), 1, lx, 1, 1);
        }
        try d.syncImm();
        const t_moe_gu_m1 = msOf(t0, io) / 10.0;

        t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            try self.quantizeX(cl, self.b_moe_h, self.b_hq, 8, mdl.I);
            const kdn = switch (lw9.dn_type) {
                .q2_0 => self.k_moe_dn_q2_0,
                .nvfp4 => self.k_moe_dn_nvfp4,
                else => self.k_moe_dn_iq4nl,
            };
            try d.setArg(kdn, 0, lw9.dn_vram.?);
            try d.setArg(kdn, 1, self.b_topk_idx);
            try d.setArg(kdn, 2, self.b_topk_w);
            try d.setArg(kdn, 3, self.b_hq);
            try d.setArg(kdn, 4, self.b_moe_yp);
            try d.setArg(kdn, 5, lw9.dn_exp_bytes);
            try d.setArg(kdn, 6, lw9.dn_row_bytes);
            try d.setArg(kdn, 7, @as(i32, 8));
            if (lw9.dn_type == .nvfp4) {
                const sc_ptr: usize = if (lw9.dn_scale) |p| @intFromPtr(p) else 0;
                try d.setArg(kdn, 8, sc_ptr);
            }
            try d.launch(cl, kdn, 8, mdl.H / 4, 1, 64, 1, 1);
        }
        try d.syncImm();
        const t_moe_dn_m1 = msOf(t0, io) / 10.0;

        // Cold DMA 8 experts (L21 pinned Host-USM -> VRAM)
        t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            for (0..8) |s| {
                try ze.checkZe(d.f.zeCommandListAppendMemoryCopy(d.imm_copy, self.d_stage_gu + s * lw21.gu_exp_bytes, lw21.gu_host + s * lw21.gu_exp_bytes, @intCast(lw21.gu_exp_bytes), null, 0, null));
                try ze.checkZe(d.f.zeCommandListAppendMemoryCopy(d.imm_copy, self.d_stage_dn + s * lw21.dn_exp_bytes, lw21.dn_host + s * lw21.dn_exp_bytes, @intCast(lw21.dn_exp_bytes), if (s == 7) d.copy_events[0] else null, 0, null));
            }
            try d.waitCopy(0);
            try ze.checkZe(d.f.zeEventHostReset(d.copy_events[0]));
        }
        const t_dma8 = msOf(t0, io) / 10.0;
        const dma8_mb = @as(f64, @floatFromInt(8 * (lw21.gu_exp_bytes + lw21.dn_exp_bytes))) / (1024.0 * 1024.0);

        // Prefill M=1024 micro-profile on L9 inside Ephemeral Elastic Arena (256-GRF Xe2 XMX FP16 DPAS!)
        try self.enterPrefillArena(1024);
        if (self.prefill_arena_m < 1024) {
            self.exitPrefillArena(false);
            return error.ElasticPoolExhausted;
        }
        self.step_state.m = 1024;
        self.step_state.pos0 = 0;
        // Uniform synthetic routing across all 128 experts (64 tokens/expert -> realistic pp1024 load!)
        for (0..1024) |ti| {
            for (0..8) |slot| {
                self.h_topk_idx[ti * 8 + slot] = @intCast((ti + slot * 16) % 128);
            }
        }
        try d.copySync(self.b_topk_idx, self.h_topk_idx, 1024 * 8 * 4);
        try d.syncImm();

        t0 = std.Io.Clock.awake.now(io);
        try self.dispatchLinear(cl, lw9.wq, self.b_in3, self.b_q, 1024, null, false);
        try self.dispatchLinear(cl, lw9.wk, self.b_in3, self.b_k_raw, 1024, null, true);
        try self.dispatchLinear(cl, lw9.wv, self.b_in3, self.b_v_raw, 1024, null, true);
        try self.dispatchLinear(cl, lw9.wgate, self.b_in3, self.b_gate_attn, 1024, null, true);
        try self.dispatchLinear(cl, lw9.wo, self.b_attn_out, self.b_wo_raw, 1024, null, false);
        try d.syncImm();
        const t_qkv_wo_m1024 = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        try d.setArg(self.k_xmx_fa, 0, self.d_q_f16);
        try d.setArg(self.k_xmx_fa, 1, self.b_r);
        try d.setArg(self.k_xmx_fa, 2, lw9.rel_pad);
        try d.setArg(self.k_xmx_fa, 3, self.b_sinks);
        try d.setArg(self.k_xmx_fa, 4, self.b_gate_attn);
        try d.setArg(self.k_xmx_fa, 5, self.d_k_f16);
        try d.setArg(self.k_xmx_fa, 6, self.d_v_f16);
        try d.setArg(self.k_xmx_fa, 7, self.b_attn_out);
        try d.setArg(self.k_xmx_fa, 8, @as(i32, 1024));
        try d.setArg(self.k_xmx_fa, 9, @as(i32, 1024));
        try d.setArg(self.k_xmx_fa, 10, @as(i32, 0));
        try d.setArg(self.k_xmx_fa, 11, @as(i32, 1));
        try d.setArg(self.k_xmx_fa, 12, @as(i32, mdl.SWA_WIN));
        try d.setArg(self.k_xmx_fa, 13, @as(i32, mdl.REL_EXTENT));
        try d.launch(cl, self.k_xmx_fa, 1024 / 32, mdl.NH, 1, 64, 1, 1);
        try d.syncImm();
        const t_fa_m1024 = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        try self.enqueueResidentMoe(cl, lw9, 1024, mdl.TOPK, false, false);
        try d.syncImm();
        const t_moe_m1024 = msOf(t0, io);

        // Full pp1024 macro-phase breakdown (Prelude 6v vs Core36 36v vs Coda 6v vs Repack!)
        try self.resetState();
        self.step_state.m = 1024;
        self.step_state.pos0 = 0;
        self.step_state.save_ring = 0;
        self.step_state.record_draft = 0;
        for (0..1024) |ti| {
            self.step_state.positions[ti] = @intCast(ti);
            self.step_state.tok_ids[ti] = @intCast(100 + (ti * 73) % 50000);
        }
        try d.fillZero(cl, self.b_is_img, 1024);
        try d.setArg(self.k_embed, 0, self.model.embed_host);
        try d.setArg(self.k_embed, 1, self.model.embed_norm);
        try d.setArg(self.k_embed, 2, self.step_state);
        try d.setArg(self.k_embed, 3, self.b_is_img);
        try d.setArg(self.k_embed, 4, self.b_img_emb);
        try d.setArg(self.k_embed, 5, self.b_cur);
        try d.launch(cl, self.k_embed, 1024, 1, 1, 256, 1, 1);
        try d.syncImm();

        var p_nb: usize = 0;
        t0 = std.Io.Clock.awake.now(io);
        for (0..mdl.CORE_START) |ip| try self.enqueueVisit(cl, ip, ip, false, 1024, &p_nb, false, false, true);
        try d.syncImm();
        const t_pp_pre = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        p_nb = try self.runCore(1024, p_nb, false, false, true);
        try d.syncImm();
        const t_pp_core = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        for (mdl.CORE_END..mdl.N_PHYS) |ip| try self.enqueueVisit(cl, ip, 42 + (ip - 18), false, 1024, &p_nb, false, false, true);
        try d.syncImm();
        const t_pp_coda = msOf(t0, io);

        // Sublayer X-ray of ONE real Core pass-2 visit (L9, has_msgs=true, M=1024) right after Core36!
        const lw9p = &self.model.layers[9];
        const m_b1024: usize = 1024 * mdl.H * 4;
        t0 = std.Io.Clock.awake.now(io);
        try self.launchArmix(cl, self.b_bank_blk, self.b_bank_out, lw9p.loop_msg_q.?, self.b_msgs, null, 2, self.cur_block_stride, 4, 1024);
        try self.launchArmix(cl, self.b_blocks, self.b_cur, lw9p.attn_res_q.?, self.b_in3, self.b_res, 3, self.cur_block_stride, 1, 1024);
        for (0..3) |j| {
            const inp = self.b_in3 + j * m_b1024;
            const msg = self.b_msgs + j * m_b1024;
            try d.setArg(self.k_ctrl_cat, 0, inp);
            try d.setArg(self.k_ctrl_cat, 1, msg);
            try d.setArg(self.k_ctrl_cat, 2, self.b_cat);
            try d.setArg(self.k_ctrl_cat, 3, self.step_state);
            try d.launch(cl, self.k_ctrl_cat, 1024, 1, 1, 256, 1, 1);
            try self.dispatchLinear(cl, lw9p.ctrl_down[j].?, self.b_cat, self.b_ctrl_gate, 1024, null, false);
            try d.setArg(self.k_ctrl_app_pre, 0, inp);
            try d.setArg(self.k_ctrl_app_pre, 1, msg);
            try d.setArg(self.k_ctrl_app_pre, 2, self.b_ctrl_gate);
            try d.setArg(self.k_ctrl_app_pre, 3, lw9p.ctrl_gain[j].?);
            try d.setArg(self.k_ctrl_app_pre, 4, lw9p.ctrl_forget[j].?);
            try d.setArg(self.k_ctrl_app_pre, 5, inp);
            try d.setArg(self.k_ctrl_app_pre, 6, self.step_state);
            try d.launch(cl, self.k_ctrl_app_pre, 1024 / 16, mdl.H / 16, 1, 256, 1, 1);
            try self.launchRms(cl, inp, lw9p.attn_norm.?, inp, mdl.H, 1024, 0);
        }
        try d.syncImm();
        const t_xray_ctrl = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        try self.dispatchLinear(cl, lw9p.wq, self.b_in3, self.b_q, 1024, null, false);
        try self.dispatchLinear(cl, lw9p.wr, self.b_in3, self.b_r, 1024, null, true);
        try self.dispatchLinear(cl, lw9p.wgate, self.b_in3, self.b_gate_attn, 1024, null, true);
        try self.dispatchLinear(cl, lw9p.wsink, self.b_in3, self.b_sinks, 1024, null, true);
        try self.dispatchLinear(cl, lw9p.wk, self.b_in3 + m_b1024, self.b_k_raw, 1024, null, false);
        try self.dispatchLinear(cl, lw9p.wv, self.b_in3 + 2 * m_b1024, self.b_v_raw, 1024, null, false);
        try self.dispatchLinear(cl, lw9p.wo, self.b_attn_out, self.b_wo_raw, 1024, null, false);
        try d.syncImm();
        const t_xray_attn_lin = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        try self.launchSconv(cl, self.b_k_raw, lw9p.sc_k, null, self.sc_hist_k[9], self.sc_ring_k[9], self.b_k, 1024, false, 1024, true);
        try self.launchSconv(cl, self.b_v_raw, lw9p.sc_v, null, self.sc_hist_v[9], self.sc_ring_v[9], self.b_v, 1024, false, 1024, true);
        try self.launchSconv(cl, self.b_wo_raw, lw9p.sc_attn, null, self.sc_hist_attn[9], self.sc_ring_attn[9], self.b_wo, mdl.H, false, 1024, true);
        try self.launchSconv(cl, self.b_moe_raw, lw9p.sc_mlp, null, self.sc_hist_mlp[9], self.sc_ring_mlp[9], self.b_moe_out, mdl.H, false, 1024, true);
        const swa9: usize = @intFromPtr(self.swa_kv[9].?);
        try d.setArg(self.k_kv_store, 0, self.b_k);
        try d.setArg(self.k_kv_store, 1, self.b_v);
        try d.setArg(self.k_kv_store, 2, swa9);
        try d.setArg(self.k_kv_store, 3, self.step_state);
        try d.setArg(self.k_kv_store, 4, @as(i32, 1));
        try d.setArg(self.k_kv_store, 5, @as(i32, -1));
        try d.launch(cl, self.k_kv_store, 1024, mdl.NKV, 1, mdl.HD, 1, 1);
        try d.setArg(self.k_unpack_kv, 0, swa9);
        try d.setArg(self.k_unpack_kv, 1, self.step_state);
        try d.setArg(self.k_unpack_kv, 2, self.d_k_f16);
        try d.setArg(self.k_unpack_kv, 3, self.d_v_f16);
        try d.setArg(self.k_unpack_kv, 4, @as(i32, 1));
        try d.setArg(self.k_unpack_kv, 5, @as(i32, -1));
        try d.setArg(self.k_unpack_kv, 6, @as(i32, 0));
        try d.setArg(self.k_unpack_kv, 7, @as(i32, 1024));
        try d.setArg(self.k_unpack_kv, 8, @as(usize, 0));
        try d.launch(cl, self.k_unpack_kv, 1024, 1, 1, 256, 1, 1);
        try d.syncImm();
        const t_xray_sconv_kv = msOf(t0, io);

        // Real-routed MoE XMX GU vs DN split (using actual router outputs from Core36!)
        try self.dispatchLinear(cl, lw9p.router_w, self.b_mlp_in, self.b_r_logits, 1024, null, false);
        try d.setArg(self.k_router, 0, self.b_r_logits);
        try d.setArg(self.k_router, 1, lw9p.router_b);
        try d.setArg(self.k_router, 2, self.b_topk_idx);
        try d.setArg(self.k_router, 3, self.b_topk_w);
        try d.setArg(self.k_router, 4, self.step_state);
        try d.setArg(self.k_router, 5, mdl.ROUTE_SCALE);
        try d.setArg(self.k_router, 6, @as(i32, mdl.TOPK));
        try d.setArg(self.k_router, 7, @as(i32, 0));
        try d.setArg(self.k_router, 8, @as(i32, 0));
        try d.setArg(self.k_router, 9, self.b_k_topk);
        try d.launch(cl, self.k_router, 1024, 1, 1, 128, 1, 1);
        try self.prepareXmxMoeInput(cl, 1024);
        try self.enqueueMoePlan(cl, 8192, 0, mdl.N_EXP);
        try d.syncImm();

        t0 = std.Io.Clock.awake.now(io);
        const kgu9 = self.xmxMoeGuKernelFor(lw9p.gu_type);
        try d.setArg(kgu9, 0, lw9p.gu_vram.?);
        try d.setArg(kgu9, 1, self.b_u_exp);
        try d.setArg(kgu9, 2, self.b_u_off);
        try d.setArg(kgu9, 3, self.b_u_cnt);
        try d.setArg(kgu9, 4, self.b_sorted_pids);
        try d.setArg(kgu9, 5, self.d_a_f16);
        try d.setArg(kgu9, 6, self.model.iq_grids_dev);
        try d.setArg(kgu9, 7, self.b_moe_h);
        try d.setArg(kgu9, 8, self.b_n_uniq);
        try d.setArg(kgu9, 9, lw9p.gu_exp_bytes);
        try d.setArg(kgu9, 10, lw9p.gu_row_bytes);
        try d.setArg(kgu9, 11, @as(i32, 0));
        try d.launch(cl, kgu9, 128, mdl.I / 128, 4, 256, 1, 1);
        try d.syncImm();
        const t_xray_moe_gu = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        const kdn9 = self.xmxMoeDnKernelFor(lw9p.dn_type);
        try d.setArg(kdn9, 0, lw9p.dn_vram.?);
        try d.setArg(kdn9, 1, self.b_u_exp);
        try d.setArg(kdn9, 2, self.b_u_off);
        try d.setArg(kdn9, 3, self.b_u_cnt);
        try d.setArg(kdn9, 4, self.b_sorted_pids);
        try d.setArg(kdn9, 5, self.b_topk_w);
        try d.setArg(kdn9, 6, self.b_moe_h);
        try d.setArg(kdn9, 7, self.b_moe_yp);
        try d.setArg(kdn9, 8, self.b_n_uniq);
        try d.setArg(kdn9, 9, lw9p.dn_exp_bytes);
        try d.setArg(kdn9, 10, lw9p.dn_row_bytes);
        try d.launch(cl, kdn9, 128, mdl.H / 128, 4, 256, 1, 1);
        try d.syncImm();
        const t_xray_moe_dn = msOf(t0, io);

        t0 = std.Io.Clock.awake.now(io);
        self.exitPrefillArena(true);
        const t_repack_ms = msOf(t0, io);

        // Per-Op M=8 breakdown on L9 (QKV+Gate+Wo vs MoE Grouped)
        t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            try self.dispatchLinear(cl, lw9.wq, self.b_in3, self.b_q, 8, null, false);
            try self.dispatchLinear(cl, lw9.wk, self.b_in3, self.b_k_raw, 8, null, true);
            try self.dispatchLinear(cl, lw9.wv, self.b_in3, self.b_v_raw, 8, null, true);
            try self.dispatchLinear(cl, lw9.wgate, self.b_in3, self.b_gate_attn, 8, null, true);
            try self.dispatchLinear(cl, lw9.wo, self.b_attn_out, self.b_wo_raw, 8, null, false);
        }
        try d.syncImm();
        const t_qkv_wo_m8 = msOf(t0, io) / 10.0;

        for (0..64) |pid| self.h_topk_idx[pid] = @intCast((pid * 5) % 41);
        try d.copySync(self.b_topk_idx, self.h_topk_idx, 64 * 4);
        self.step_state.m = 8;
        t0 = std.Io.Clock.awake.now(io);
        for (0..10) |_| {
            try self.enqueueResidentMoe(cl, lw9, 8, mdl.TOPK, false, false);
        }
        try d.syncImm();
        const t_moe_m8 = msOf(t0, io) / 10.0;

        // 3. Exact M=8 sub-breakdown (Full44 OOO vs Coda Cold vs Head, 100% GPU Ping-Pong!)
        self.cold_split_mode = 3;
        self.prof_io = null;
        var top8: [8]Top128Result = undefined;
        const toks8 = [8]i32{ 100, 500, 1200, 3400, 3800, 5000, 8000, 10000 };
        const pos8 = [8]i32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        try self.forward(&toks8, &pos8, .{ .compute_logits = true, .all_logits = true, .record_draft = false }, &top8);

        var t8_full44: f64 = 0;
        var t8_coda_cold: f64 = 0;
        var t8_head: f64 = 0;
        const N8_IT: usize = 6;
        self.prof_dma_wait_ns = 0;
        const old_cold_gpu_ns = self.prof_cold_gpu_ns;
        const old_cold_pre_ns = self.prof_cold_pre_ns;
        const old_cold_calls = self.prof_cold_calls;
        const old_cold_gpu_exps = self.prof_cold_gpu_exps;
        self.prof_io = io;
        for (0..N8_IT) |it| {
            const base_p: i32 = @intCast(18 + it * 8);
            self.step_state.m = 8;
            self.step_state.pos0 = base_p;
            for (0..8) |j| {
                self.step_state.positions[j] = base_p + @as(i32, @intCast(j));
                self.step_state.tok_ids[j] = toks8[j];
            }
            self.step_state.save_ring = 1;
            self.step_state.record_draft = 0;
            try d.syncImm();

            t0 = std.Io.Clock.awake.now(io);
            try d.executeCommandList(self.merged_graphs[8].?);
            try d.syncCompute();
            t8_full44 += msOf(t0, io);

            var nb8: usize = 4;
            t0 = std.Io.Clock.awake.now(io);
            for (20..24) |ip| {
                try self.enqueueVisit(cl, ip, 42 + (ip - 18), false, 4, &nb8, false, false, false);
            }
            try d.syncImm();
            t8_coda_cold += msOf(t0, io);

            t0 = std.Io.Clock.awake.now(io);
            try self.launchArmix(cl, self.b_blocks, self.b_cur, self.model.output_res_q, self.b_h_out, null, nb8, self.cur_block_stride, 1, 8);
            try self.launchRmsQuant(cl, self.b_h_out, self.model.output_norm, self.b_h_norm, self.b_xq, mdl.H, 8);
            try self.dispatchLinear(cl, self.model.unembed, self.b_h_norm, self.b_logits, 8, mdl.VOCAB_UNPAD, true);
            const logits: u32 = 8 * mdl.VOCAB_UNPAD;
            try d.setArg(self.k_softcap, 0, self.b_logits);
            try d.setArg(self.k_softcap, 1, @as(i32, logits));
            try d.setArg(self.k_softcap, 2, mdl.SOFTCAP);
            try d.launch(cl, self.k_softcap, (logits + 255) / 256, 1, 1, 256, 1, 1);
            try d.setArg(self.k_topk128, 0, self.b_logits);
            try d.setArg(self.k_topk128, 1, self.b_cand_val);
            try d.setArg(self.k_topk128, 2, self.b_cand_idx);
            try d.setArg(self.k_topk128, 3, self.b_cand_fin);
            try d.setArg(self.k_topk128, 4, @as(i32, mdl.VOCAB_UNPAD));
            try d.setArg(self.k_topk128, 5, @as(i32, 8));
            try d.launch(cl, self.k_topk128, 8, 1, 1, 256, 1, 1);
            try d.syncImm();
            t8_head += msOf(t0, io);
        }
        const n8f: f64 = @floatFromInt(N8_IT);
        self.prof_io = null;
        const dma_wait_m8 = self.prof_dma_wait_ns;
        self.prof_cold_gpu_ns = old_cold_gpu_ns;
        self.prof_cold_pre_ns = old_cold_pre_ns;
        self.prof_cold_calls = old_cold_calls;
        self.prof_cold_gpu_exps = old_cold_gpu_exps;

        // 4. LoopCD overhead check (M=1 loopcd=false vs loopcd=true)
        var t_plain1: f64 = 0;
        var t_lcd1: f64 = 0;
        for (0..4) |k| {
            const pk = [1]i32{@intCast(40 + k)};
            t0 = std.Io.Clock.awake.now(io);
            try self.forward(&t1, &pk, .{ .compute_logits = true, .record_draft = false, .loopcd = false }, &top);
            t_plain1 += msOf(t0, io);
        }
        for (0..4) |k| {
            const pk = [1]i32{@intCast(44 + k)};
            t0 = std.Io.Clock.awake.now(io);
            try self.forward(&t1, &pk, .{ .compute_logits = true, .record_draft = false, .loopcd = true }, &top);
            t_lcd1 += msOf(t0, io);
        }

        // 5. Exact VRAM & 12-ONCE-layer page audit
        var eng_dev_bytes: usize = 0;
        for (self.dev_allocs.items) |rec| eng_dev_bytes += rec.bytes;
        var free_ep: usize = 0;
        for (0..self.model.elastic_pages_total) |pi| {
            if (self.pool.pages[pi].owner == .free) free_ep += 1;
        }

        const tot = (t_full44 + t_coda_cold + t_head) / nf;
        const tot8 = (t8_full44 + t8_coda_cold + t8_head) / n8f;
        const cc_f: f64 = @floatFromInt(@max(1, self.prof_cold_calls));
        std.debug.print("  Cold DMA exposed host wait per step M=1/M=8: {d:.2}/{d:.2} ms\n", .{
            @as(f64, @floatFromInt(dma_wait_m1)) / 1e6 / nf,
            @as(f64, @floatFromInt(dma_wait_m8)) / 1e6 / n8f,
        });
        try self.profileGraphPhases(1);
        try self.profileGraphPhases(8);
        std.debug.print(
            "\n=== ZEINK MICRO-PROFILE (Arc B580 Xe2) ===\n" ++
                "  M=1 Total:     {d:.2} ms ({d:.1} tok/s)\n" ++
                "    Full44 OOO (44v):  {d:.2} ms ({d:.2} ms/v)\n" ++
                "    Coda Cold (4v):    {d:.2} ms ({d:.2} ms/v) [pre={d:.2} gpu={d:.2} ms/v | exps={d:.1}g]\n" ++
                "    Head (200K Q5_K):  {d:.2} ms\n" ++
                "  M=8 Verify Total: {d:.2} ms\n" ++
                "    Full44 OOO (M=8):  {d:.2} ms ({d:.2} ms/v)\n" ++
                "    Coda Cold  (M=8):  {d:.2} ms ({d:.2} ms/v)\n" ++
                "    Head       (M=8):  {d:.2} ms\n" ++
                "  LoopCD M=1: plain={d:.2} ms | loopcd={d:.2} ms (delta={d:.2} ms)\n",
            .{
                tot,                                                         1000.0 / tot,
                t_full44 / nf,                                               t_full44 / nf / 44.0,
                t_coda_cold / nf,                                            t_coda_cold / nf / 4.0,
                @as(f64, @floatFromInt(self.prof_cold_pre_ns)) / 1e6 / cc_f, @as(f64, @floatFromInt(self.prof_cold_gpu_ns)) / 1e6 / cc_f,
                @as(f64, @floatFromInt(self.prof_cold_gpu_exps)) / cc_f,     t_head / nf,
                tot8,                                                        t8_full44 / n8f,
                t8_full44 / n8f / 44.0,                                      t8_coda_cold / n8f,
                t8_coda_cold / n8f / 4.0,                                    t8_head / n8f,
                t_plain1 / 4.0,                                              t_lcd1 / 4.0,
                (t_lcd1 - t_plain1) / 4.0,
            },
        );
        std.debug.print(
            "  VRAM Audit: Total={d:.1}/{d} MiB | Tier1={d:.1} MiB | Elastic={d}x16={d:.1} MiB (free={d} pages={d:.0} MiB) | EngineScratch={d:.1} MiB\n",
            .{
                self.pool.vramAllocatedMiB(),
                self.pool.vramCapMiB(),
                self.model.tier1_vram_mib,
                self.model.elastic_pages_total,
                @as(f64, @floatFromInt(self.model.elastic_pages_total * mp.ELASTIC_PAGE_BYTES)) / (1024.0 * 1024.0),
                free_ep,
                @as(f64, @floatFromInt(free_ep * mp.ELASTIC_PAGE_BYTES)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(eng_dev_bytes)) / (1024.0 * 1024.0),
            },
        );
        std.debug.print("  ONCE(1x) Layer Sizes (order: 0,1,3,2,4,5,18,19,23,20,22,21):\n", .{});
        const once_ord = [_]usize{ 0, 1, 3, 2, 4, 5, 18, 19, 23, 20, 22, 21 };
        for (once_ord) |il| {
            const lw = &self.model.layers[il];
            const tot_b = std.mem.alignForward(usize, lw.gu_total_bytes, 64) + lw.dn_total_bytes;
            const npg = (tot_b + mp.ELASTIC_PAGE_BYTES - 1) / mp.ELASTIC_PAGE_BYTES;
            std.debug.print("    L{d:0>2}: {d:5.1} MiB ({d:2} pages) | {s}/{s} | {s}\n", .{
                il,
                @as(f64, @floatFromInt(tot_b)) / (1024.0 * 1024.0),
                npg,
                @tagName(lw.gu_type),
                @tagName(lw.dn_type),
                if (lw.resident_vram) "VRAM" else "COLD",
            });
        }
        std.debug.print(
            "  Per-Op M=1 (L9 IQ3_S+IQ4_NL):\n" ++
                "    QKV+Gate+Wo:       {d:.3} ms (x48 = {d:.1} ms)\n" ++
                "    MoE GU+SITU (8e):  {d:.3} ms (x48 = {d:.1} ms)\n" ++
                "    MoE DN (8e):       {d:.3} ms (x48 = {d:.1} ms)\n" ++
                "    Cold DMA 8 exps:   {d:.3} ms ({d:.1} MiB -> {d:.1} GB/s)\n" ++
                "  Per-Op M=8 (L9 IQ3_S+IQ4_NL, 41 unique experts):\n" ++
                "    QKV+Gate+Wo:       {d:.3} ms (x48 = {d:.1} ms)\n" ++
                "    MoE Grouped:      {d:.3} ms (x48 = {d:.1} ms)\n" ++
                "  Per-Op M=1024 Prefill (L9 256-GRF Xe2 XMX {s} MoE):\n" ++
                "    QKV+Gate+Wo (M1024):{d:.2} ms (x48 = {d:.0} ms -> {d:.0} tok/s)\n" ++
                "    FlashAttn2  (M1024):{d:.2} ms (x48 = {d:.0} ms -> {d:.0} tok/s)\n" ++
                "    MoE XMX     (M1024):{d:.2} ms (x48 = {d:.0} ms -> {d:.0} tok/s)\n" ++
                "    pp1024 Phases:      Prelude={d:.0} ms ({d:.1} ms/v) | Core36={d:.0} ms ({d:.1} ms/v) | Coda={d:.0} ms ({d:.1} ms/v) | Repack={d:.1} ms\n",
            .{
                t_qkv_wo_m1,
                t_qkv_wo_m1 * 48.0,
                t_moe_gu_m1,
                t_moe_gu_m1 * 48.0,
                t_moe_dn_m1,
                t_moe_dn_m1 * 48.0,
                t_dma8,
                dma8_mb,
                (dma8_mb / 1024.0) / (t_dma8 / 1000.0),
                t_qkv_wo_m8,
                t_qkv_wo_m8 * 48.0,
                t_moe_m8,
                t_moe_m8 * 48.0,
                "FP16",
                t_qkv_wo_m1024,
                t_qkv_wo_m1024 * 48.0,
                1024000.0 / (t_qkv_wo_m1024 * 48.0),
                t_fa_m1024,
                t_fa_m1024 * 48.0,
                1024000.0 / (t_fa_m1024 * 48.0),
                t_moe_m1024,
                t_moe_m1024 * 48.0,
                1024000.0 / (t_moe_m1024 * 48.0),
                t_pp_pre,
                t_pp_pre / 6.0,
                t_pp_core,
                t_pp_core / 36.0,
                t_pp_coda,
                t_pp_coda / 6.0,
                t_repack_ms,
            },
        );
        std.debug.print(
            "    L9-p2 X-Ray (M1024):Ctrl+Armix={d:.2} ms | AttnLin={d:.2} ms | SConv+KV={d:.2} ms | MoE_GU={d:.2} ms | MoE_DN={d:.2} ms\n",
            .{ t_xray_ctrl, t_xray_attn_lin, t_xray_sconv_kv, t_xray_moe_gu, t_xray_moe_dn },
        );
    }

    /// Prefill new tokens at `start_pos` in chunks of at most `MAX_PREFILL_M`.
    pub fn prefill(
        self: *Engine,
        tokens: []const i32,
        start_pos: usize,
        opts: ForwardOpts,
        last_top128: ?*Top128Result,
    ) !void {
        if (tokens.len == 0) return;
        if (tokens.len > self.maxContextTokens() -| start_pos)
            return error.ContextLimitExceeded;
        // Short text prefills use free pages for XMX when possible and fall
        // back to decode-sized batches when the arena would displace weights.
        // Both paths encode DFlash context for every row and score the last row.
        const incremental = self.prefill_arena_run == null and
            opts.img_spans == null and opts.img_mask == null and
            tokens.len <= 512;
        if (incremental and self.kv_mode != .kvq and self.fast_prefill and tokens.len >= 64 and
            self.model.once_resident_count == mdl.N_PHYS - (mdl.CORE_END - mdl.CORE_START))
        {
            try self.ensureGlobalKvCapacity(start_pos + tokens.len - 1);
            var capacity = tokens.len;
            while (capacity >= 64) : (capacity /= 2) {
                const default_kv = xmxKvCapacity(capacity);
                const end = start_pos + tokens.len;
                var kv_capacity = if (end <= xmxKvCapacity(MAX_PREFILL_M)) @max(default_kv, end) else default_kv;
                // Zero-ONCE-eviction: drop the optional hot-expert cache (not
                // model weights) before falling back to the 60 tok/s Torque
                // path for a 128..512-token tool result / code edit delta.
                var released_hot = false;
                const available: ?mdl.Model.ContigElasticRun = while (true) {
                    const bytes = self.arenaBytes(capacity, 0, kv_capacity);
                    const pages = std.math.divCeil(usize, bytes, mp.ELASTIC_PAGE_BYTES) catch unreachable;
                    if (self.model.borrowFreeContiguousPages(pages, .prefill_ephemeral, 0)) |run| break run;
                    if (!released_hot) {
                        released_hot = true;
                        self.clearHotExperts();
                        continue;
                    }
                    if (kv_capacity == default_kv) break null;
                    kv_capacity = default_kv;
                };
                const run = available orelse continue;
                if (self.prefill_trace) std.debug.print("[prefill] incremental XMX: start={d} len={d} cap={d} kv_cap={d} pages={d}\n", .{ start_pos, tokens.len, capacity, kv_capacity, run.count });
                self.bindArena(run, capacity, 0, kv_capacity);
                defer self.exitPrefillArena(false);

                var positions: [512]i32 = undefined;
                const chunks = std.math.divCeil(usize, tokens.len, capacity) catch unreachable;
                var offset: usize = 0;
                for (0..chunks) |chunk| {
                    const m = (tokens.len - offset) / (chunks - chunk);
                    for (positions[0..m], 0..) |*pos, j| pos.* = @intCast(start_pos + offset + j);
                    var sub_opts = opts;
                    const output = if (chunk + 1 == chunks) last_top128 else null;
                    sub_opts.compute_logits = output != null;
                    sub_opts.all_logits = false;
                    sub_opts.save_ring = false;
                    try self.forward(tokens[offset..][0..m], positions[0..m], sub_opts, if (output) |out| @as(*[1]Top128Result, @ptrCast(out)) else null);
                    offset += m;
                    if (opts.prefill_progress) |progress| try progress.notify(progress.context);
                }
                return;
            }
        }
        if (incremental) {
            if (self.prefill_trace) std.debug.print("[prefill] incremental DP4A fallback: start={d} len={d}\n", .{ start_pos, tokens.len });
            var pos: [mdl.DFLASH_BLOCK]i32 = undefined;
            var off: usize = 0;
            while (off < tokens.len) {
                const step = @min(tokens.len - off, pos.len, self.kvqBatchLimit(start_pos + off));
                const is_last = off + step == tokens.len;
                for (0..step) |j| pos[j] = @intCast(start_pos + off + j);
                var sub_opts = opts;
                sub_opts.compute_logits = is_last and last_top128 != null;
                sub_opts.kvq_capture_prompt = is_last;
                sub_opts.all_logits = false;
                sub_opts.save_ring = false;
                const slice = tokens[off .. off + step];
                if (last_top128) |out| {
                    var arr: [1]Top128Result = undefined;
                    try self.forward(slice, pos[0..step], sub_opts, &arr);
                    if (is_last) out.* = arr[0];
                } else {
                    try self.forward(slice, pos[0..step], sub_opts, null);
                }
                off += step;
                if (opts.prefill_progress) |progress| try progress.notify(progress.context);
            }
            return;
        }
        // Large / image prefill: right-size the arena instead of rounding up to
        // the full 1024-row scratch.
        const chunk_cap: usize = if (tokens.len <= 384)
            (std.math.ceilPowerOfTwo(usize, tokens.len) catch MAX_PREFILL_M)
        else
            MAX_PREFILL_M;
        const max_chunk = @min(tokens.len, chunk_cap);
        const hold_arena = max_chunk > MAX_DECODE_M and self.prefill_arena_run == null;
        defer if (hold_arena) self.exitPrefillArena(true);
        if (hold_arena) {
            const early_end = @min(start_pos + tokens.len, self.kvDevicePageLimit() * self.kvTokensPerPage());
            if (self.prefill_trace) std.debug.print("[prefill] arena: tokens={d} early_end={d} limit_pages={d}\n", .{ tokens.len, early_end, self.kvDevicePageLimit() });
            if (start_pos < early_end) try self.ensureGlobalKvCapacity(early_end - 1);
            if (self.prefill_trace) std.debug.print("[prefill] kv capacity ready, entering arena m={d}\n", .{max_chunk});
            try self.enterPrefillArena(max_chunk);
            if (self.prefill_trace) std.debug.print("[prefill] arena entered\n", .{});
        }

        var chunk_mask: [MAX_PREFILL_M]u8 = undefined;
        var chunk_embeds: []f32 = &.{};
        defer if (chunk_embeds.len > 0) self.alloc.free(chunk_embeds);
        if (opts.img_spans) |spans| {
            if (spans.len > 0) chunk_embeds = try self.alloc.alloc(f32, MAX_PREFILL_M * mdl.H);
        }

        var pos_buf: [MAX_PREFILL_M]i32 = undefined;
        var off: usize = 0;
        while (off < tokens.len) {
            if (hold_arena and self.kv_mode == .kvq and self.kvq_cache.?.sequence.len == start_pos + off) {
                self.sealKvqPrefix(start_pos + off) catch |err| {
                    if (err != error.ElasticPoolExhausted) return err;
                    // Convert prefill scratch to permanent packet pages, then
                    // rebind the largest prefill batch that still fits.
                    self.exitPrefillArena(false);
                    try self.sealKvqPrefix(start_pos + off);
                    try self.enterPrefillArena(max_chunk);
                };
            }
            const rem = tokens.len - off;
            // Elastic Pool pages are borrowed by enterPrefillArena() for the whole
            // prefill session, so wide batches no longer need to be throttled by a
            // tiny dense query budget at high context depth. The old 8/32 MiB cap
            // shrank chunks to M=32..128 past 128K tokens (~200 tok/s); with the
            // arena in place we run the full M=1024 chunk (~1,200+ tok/s).
            const step_cap = if (self.prefill_arena_run != null) @min(MAX_PREFILL_M, self.prefill_arena_m) else MAX_PREFILL_M;
            const step = @min(rem, step_cap, self.kvqBatchLimit(start_pos + off));
            const is_last = (off + step == tokens.len);
            if (self.prefill_trace) std.debug.print("[prefill] chunk start pos={d} m={d}\n", .{ start_pos + off, step });
            for (0..step) |j| pos_buf[j] = @intCast(start_pos + off + j);

            var sub_opts = opts;
            sub_opts.compute_logits = is_last and (last_top128 != null);
            sub_opts.kvq_capture_prompt = is_last;
            sub_opts.all_logits = false;
            sub_opts.save_ring = false;
            // For cancellable requests every completed chunk can become the
            // reusable prefix. Offline prefill only needs the final window.
            if (opts.prefill_progress == null and rem - step >= mdl.DFLASH_WINDOW)
                sub_opts.record_draft = false;
            sub_opts.img_mask = null;
            sub_opts.img_embeds = null;

            if (opts.img_spans) |spans| {
                if (spans.len > 0) {
                    const abs_start = start_pos + off;
                    const abs_end = abs_start + step;
                    @memset(chunk_mask[0..step], 0);
                    var any = false;
                    for (spans) |sp| {
                        const sp_end = sp.pos + sp.n_tokens;
                        const s = @max(sp.pos, abs_start);
                        const e = @min(sp_end, abs_end);
                        if (s >= e) continue;
                        any = true;
                        for (s..e) |p| {
                            chunk_mask[p - abs_start] = 1;
                            @memcpy(
                                chunk_embeds[(p - abs_start) * mdl.H ..][0..mdl.H],
                                sp.embeds[(p - sp.pos) * mdl.H ..][0..mdl.H],
                            );
                        }
                    }
                    if (any) {
                        sub_opts.img_mask = chunk_mask[0..step];
                        sub_opts.img_embeds = chunk_embeds[0 .. step * mdl.H];
                    }
                }
            } else {
                sub_opts.img_mask = if (opts.img_mask) |im| im[off .. off + step] else null;
                sub_opts.img_embeds = if (opts.img_embeds) |ie| ie[off * mdl.H .. (off + step) * mdl.H] else null;
            }

            if (is_last) {
                if (last_top128) |out| {
                    var arr: [1]Top128Result = undefined;
                    try self.forward(tokens[off .. off + step], pos_buf[0..step], sub_opts, &arr);
                    out.* = arr[0];
                } else {
                    try self.forward(tokens[off .. off + step], pos_buf[0..step], sub_opts, null);
                }
            } else {
                try self.forward(tokens[off .. off + step], pos_buf[0..step], sub_opts, null);
            }
            off += step;
            if (self.prefill_trace) {
                std.debug.print("[prefill] pos={d}..{d} m={d} vram={d:.1}MiB kv_limit_pages={d} elastic_total={d}\n", .{
                    start_pos + off - step,       start_pos + off - 1,      step,
                    self.pool.vramAllocatedMiB(), self.kvDevicePageLimit(), self.model.elastic_pages_total,
                });
            }
            if (opts.prefill_progress) |progress| try progress.notify(progress.context);
        }
    }
};
