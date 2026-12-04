// kernels_light.cl - Intel Arc B580 (Xe2 bmg_g21) 128-GRF SG16 kernels for zeink
// Strictly intel_reqd_sub_group_size(16); zero divergent subgroup collectives.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define INK_D 2304
#define INK_NH 24
#define INK_NKV 8
#define INK_HD 128
#define INK_DREL 16
#define INK_RMS_EPS 1e-6f
#define INK_VERIFY_MAX_ROWS 12
#define INK_ST_MAX 2048 // must equal engine.MAX_PREFILL_M (StepState.positions/tok_ids)
#define INK_SWA_SLOTS (1024 + INK_VERIFY_MAX_ROWS)
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

typedef struct {
    int m;
    int pos0;
    int slot_id;
    int save_ring;
    int record_draft;
    int loopcd_active;
    int positions[INK_ST_MAX];
    int tok_ids[INK_ST_MAX];
    ulong kv_page_ptrs[8][64];
    int kv_tokens_per_page;
    int tree_active;
    uchar tree_masks[8];
    int use_dc_mean;
    float think_steer_scale;
    int think_end_msg_id;
    int think_text_id;
    int think_tool_json_id;
    int think_tool_text_id;
} StepState;

inline float wg_max16(float v, local float* sh) {
    int sg = (int)get_local_id(0) >> 4;
    int lane = (int)get_local_id(0) & 15;
    int nsg = (int)get_local_size(0) >> 4;
    float s = sub_group_reduce_max(v);
    if (lane == 0) sh[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float r = (lane < nsg) ? sh[lane] : -1e30f;
    float tot = sub_group_reduce_max(r);
    barrier(CLK_LOCAL_MEM_FENCE);
    return tot;
}

// Deterministic per-(global_layer, kv_head, dim) Rademacher sign in {-1.0f, +1.0f}
// so Q_orth = H_128 * D is strictly orthogonal (from Eriskii/erisinky).
inline float rademacher_sign(uint slot, uint g, uint d) {
    uint h = (slot * 2654435761u) ^ (g * 2246822519u) ^ (d * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Exact normalized 128-point Walsh-Hadamard transform over 128 threads (8 SG16s).
// Symmetric & self-inverse: H_128^T = H_128, H_128 * H_128 = I.
inline float wht128_wg128(float x, int tid, local float* sh) {
    int sg = tid >> 4;
    int lane = tid & 15;
    float o;
    o = intel_sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = intel_sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = intel_sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = intel_sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    sh[tid] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
    float v0 = sh[0 * 16 + lane], v1 = sh[1 * 16 + lane];
    float v2 = sh[2 * 16 + lane], v3 = sh[3 * 16 + lane];
    float v4 = sh[4 * 16 + lane], v5 = sh[5 * 16 + lane];
    float v6 = sh[6 * 16 + lane], v7 = sh[7 * 16 + lane];
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    float r;
    switch (sg) {
        case 0: r = b0 + b4; break;
        case 1: r = b1 + b5; break;
        case 2: r = b2 + b6; break;
        case 3: r = b3 + b7; break;
        case 4: r = b0 - b4; break;
        case 5: r = b1 - b5; break;
        case 6: r = b2 - b6; break;
        default: r = b3 - b7; break;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return r * 0.08838834764831845f;
}

inline int first_tree_row(uint mask) {
    return 31 - clz(mask & (0u - mask));
}

inline float bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }

inline float e4m3_to_f32(uint c) {
    uint s = (c & 0x80u) << 24;
    uint e = (c >> 3) & 0x0Fu;
    uint m = c & 0x07u;
    if ((c & 0x7Fu) == 0x7Fu) return 0.0f;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    return as_float(s | ((e + 120u) << 23) | (m << 20));
}

inline uchar f32_to_e4m3(float v) {
    if (!isfinite(v)) return (uchar)0;
    uint u = as_uint(v);
    uchar sign = (uchar)((u >> 24) & 0x80u);
    float a = fabs(v);
    if (a == 0.0f) return sign;
    if (a >= 448.0f) return (uchar)(sign | 0x7Eu);
    if (a < (1.0f / 1024.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        int m = (int)rint(a * 512.0f);
        if (m >= 8) return (uchar)(sign | 0x08u);
        return (uchar)(sign | (uchar)m);
    }
    uint bits = as_uint(a);
    int e_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint m_f32 = bits & 0x7FFFFFu;
    uint m_rnd = m_f32 + 0x7FFFFu + ((m_f32 >> 20) & 1u);
    int e8 = e_f32 + 7;
    uint m8 = m_rnd >> 20;
    if (m8 >= 8u) { m8 = 0u; e8 += 1; }
    if (e8 >= 15 && m8 >= 7u) return (uchar)(sign | 0x7Eu);
    if (e8 <= 0) return sign;
    return (uchar)(sign | (uchar)(((uint)e8 << 3) | (m8 & 7u)));
}

inline float wg_sum16(float v, local float* sh) {
    int sg = (int)get_local_id(0) >> 4;
    int lane = (int)get_local_id(0) & 15;
    int nsg = (int)get_local_size(0) >> 4;
    float s = sub_group_reduce_add(v);
    if (lane == 0) sh[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float r = (lane < nsg) ? sh[lane] : 0.0f;
    float tot = sub_group_reduce_add(r);
    barrier(CLK_LOCAL_MEM_FENCE);
    return tot;
}

// 1. Token Embedding (Host-USM BF16 lookup + RMSNorm + optional Vision bypass)
SG16 kernel void embed_rms_sg16(
    global const ushort* emb_bf16,
    global const float* norm_w,
    global const StepState* st,
    global const uchar* is_img,
    global const float* img_emb,
    global float* cur_out)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    global float* dst = cur_out + (ulong)m * INK_D;
    if (is_img != 0 && is_img[m] != 0) {
        global const float* src = img_emb + (ulong)m * INK_D;
        for (int d = tid; d < INK_D; d += 256) dst[d] = src[d];
        return;
    }
    int id = st->tok_ids[m];
    global const ushort* row = emb_bf16 + (ulong)id * INK_D;
    float ss = 0.0f;
    for (int d = tid; d < INK_D; d += 256) {
        float v = bf16_to_f32(row[d]);
        ss += v * v;
    }
    float inv = rsqrt(wg_sum16(ss, sh) / (float)INK_D + INK_RMS_EPS);
    for (int d = tid; d < INK_D; d += 256) {
        dst[d] = bf16_to_f32(row[d]) * inv * norm_w[d];
    }
}

// 1b. Token Embedding for IQ4_XS (Host-USM IQ4_XS lookup + RMSNorm + optional Vision bypass)
// Single-pass Host-USM read: 256 threads decode all 9 superblocks (2304 elems) into registers once!
constant char LIGHT_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

SG16 kernel void embed_rms_iq4xs_sg16(
    global const uchar* emb_iq4xs,
    global const float* norm_w,
    global const StepState* st,
    global const uchar* is_img,
    global const float* img_emb,
    global float* cur_out)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    global float* dst = cur_out + (ulong)m * INK_D;
    if (is_img != 0 && is_img[m] != 0) {
        global const float* src = img_emb + (ulong)m * INK_D;
        for (int d = tid; d < INK_D; d += 256) dst[d] = src[d];
        return;
    }
    int id = st->tok_ids[m];
    // 2304 = 9 superblocks * 136 bytes = 1224 bytes/row
    global const uchar* row = emb_iq4xs + (ulong)id * 1224ul;
    int ib = tid >> 5;           // 0..7 sub-block (32 elems each)
    int hi = (tid >> 4) & 1;     // 0: elems 0..15 (low nibble), 1: elems 16..31 (high nibble)
    int j = tid & 15;            // 0..15 byte index inside sub-block
    float vals[9];
    float ss = 0.0f;
    #pragma unroll
    for (int sb = 0; sb < 9; ++sb) {
        global const uchar* blk = row + (ulong)sb * 136ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        ushort sh_bits = (ushort)blk[2] | ((ushort)blk[3] << 8);
        float d = (float)as_half(d_bits);
        int lo = (blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        int hib = (int)(((sh_bits >> (2 * ib)) & 3u) << 4);
        float dl = d * (float)((lo | hib) - 32);
        uchar qb = blk[8 + ib * 16 + j];
        uint q = hi ? (uint)(qb >> 4) : (uint)(qb & 15u);
        float v = dl * (float)LIGHT_IQ4NL_LUT[q];
        vals[sb] = v;
        ss += v * v;
    }
    float inv = rsqrt(wg_sum16(ss, sh) / (float)INK_D + INK_RMS_EPS);
    #pragma unroll
    for (int sb = 0; sb < 9; ++sb) {
        int d = sb * 256 + tid;
        dst[d] = vals[sb] * inv * norm_w[d];
    }
}

// 2. Attention-Residual Mix (1..4 queries, exact block norm + softmax + optional copy_cur)
SG16 kernel void attn_res_mix_sg16(
    global const float* blocks_buf,
    global const float* cur_buf,
    global const float* queries,
    global float* out_buf,
    global float* copy_cur,
    global const StepState* st,
    int n_blocks,
    int block_stride,
    int n_queries)
{
    local float sh[16];
    local float probs[8];
    int m = (int)get_group_id(0);
    int q = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int M = st->m;
    if (m >= M || q >= n_queries) return;
    int S = n_blocks + 1;
    global const float* sp[8];
    for (int s = 0; s < 8; ++s) {
        sp[s] = (s < n_blocks)
            ? (blocks_buf + (ulong)s * (ulong)block_stride + (ulong)m * INK_D)
            : (cur_buf + (ulong)m * INK_D);
    }
    global const float* qv = queries + (ulong)q * INK_D;
    float inv_s[8];
    float sc[8];
    for (int s = 0; s < S; ++s) {
        float a_ss = 0.0f, a_dt = 0.0f;
        for (int d = tid; d < INK_D; d += 256) {
            float x = sp[s][d];
            a_ss += x * x;
            a_dt += x * qv[d];
        }
        float tot_ss = wg_sum16(a_ss, sh);
        float tot_dt = wg_sum16(a_dt, sh);
        inv_s[s] = rsqrt(tot_ss / (float)INK_D + INK_RMS_EPS);
        sc[s] = tot_dt * inv_s[s] * (1.0f / 48.0f);
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < S; ++s) mx = fmax(mx, sc[s]);
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
        float isum = 1.0f / sum;
        for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    global float* dst = out_buf + (ulong)q * (ulong)(M * INK_D) + (ulong)m * INK_D;
    for (int d = tid; d < INK_D; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) acc += probs[s] * sp[s][d];
        dst[d] = acc;
    }
    if (copy_cur != 0 && q == 0) {
        global float* cd = copy_cur + (ulong)m * INK_D;
        global const float* cs = cur_buf + (ulong)m * INK_D;
        for (int d = tid; d < INK_D; d += 256) cd[d] = cs[d];
    }
}

// 2b. Single-Pass Multi-Query Attention-Residual Mix (nq=3 or 4): reads each block ONCE instead of 3-4x!
// Grid: (M, 1, 1), Local: (256, 1, 1) -> cuts loop_msg_q (nq=4) DRAM traffic by 4x (226 MB -> 56 MB)!
SG16 kernel void attn_res_mix_multi_sg16(
    global const float* blocks_buf,
    global const float* cur_buf,
    global const float* queries,
    global float* out_buf,
    global float* copy_cur,
    global const StepState* st,
    int n_blocks,
    int block_stride,
    int n_queries)
{
    local float sh[16];
    local float probs[4][8];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    int M = st->m;
    if (m >= M) return;
    int S = n_blocks + 1;
    global const float* sp[8];
    for (int s = 0; s < 8; ++s) {
        sp[s] = (s < n_blocks)
            ? (blocks_buf + (ulong)s * (ulong)block_stride + (ulong)m * INK_D)
            : (cur_buf + (ulong)m * INK_D);
    }
    global const float* q0 = queries + 0ul * INK_D;
    global const float* q1 = (n_queries > 1) ? (queries + 1ul * INK_D) : q0;
    global const float* q2 = (n_queries > 2) ? (queries + 2ul * INK_D) : q0;
    global const float* q3 = (n_queries > 3) ? (queries + 3ul * INK_D) : q0;

    float inv_s[8];
    float sc0[8], sc1[8], sc2[8], sc3[8];
    for (int s = 0; s < S; ++s) {
        float a_ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int d = tid; d < INK_D; d += 256) {
            float x = sp[s][d];
            a_ss += x * x;
            d0 += x * q0[d];
            if (n_queries > 1) d1 += x * q1[d];
            if (n_queries > 2) d2 += x * q2[d];
            if (n_queries > 3) d3 += x * q3[d];
        }
        float inv = rsqrt(wg_sum16(a_ss, sh) / (float)INK_D + INK_RMS_EPS);
        float c = inv * (1.0f / 48.0f);
        inv_s[s] = inv;
        sc0[s] = wg_sum16(d0, sh) * c;
        if (n_queries > 1) sc1[s] = wg_sum16(d1, sh) * c;
        if (n_queries > 2) sc2[s] = wg_sum16(d2, sh) * c;
        if (n_queries > 3) sc3[s] = wg_sum16(d3, sh) * c;
    }
    if (tid == 0) {
        for (int q = 0; q < n_queries; ++q) {
            float mx = -1e30f;
            float tmp[8];
            for (int s = 0; s < S; ++s) {
                float v = (q == 0) ? sc0[s] : (q == 1) ? sc1[s] : (q == 2) ? sc2[s] : sc3[s];
                tmp[s] = v;
                mx = fmax(mx, v);
            }
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { tmp[s] = exp(tmp[s] - mx); sum += tmp[s]; }
            float isum = 1.0f / sum;
            for (int s = 0; s < S; ++s) probs[q][s] = tmp[s] * (isum * inv_s[s]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ulong m_stride = (ulong)M * INK_D;
    global float* o0 = out_buf + 0ul * m_stride + (ulong)m * INK_D;
    global float* o1 = out_buf + 1ul * m_stride + (ulong)m * INK_D;
    global float* o2 = out_buf + 2ul * m_stride + (ulong)m * INK_D;
    global float* o3 = out_buf + 3ul * m_stride + (ulong)m * INK_D;
    for (int d = tid; d < INK_D; d += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < S; ++s) {
            float x = sp[s][d];
            a0 += probs[0][s] * x;
            if (n_queries > 1) a1 += probs[1][s] * x;
            if (n_queries > 2) a2 += probs[2][s] * x;
            if (n_queries > 3) a3 += probs[3][s] * x;
        }
        o0[d] = a0;
        if (n_queries > 1) o1[d] = a1;
        if (n_queries > 2) o2[d] = a2;
        if (n_queries > 3) o3[d] = a3;
    }
    if (copy_cur != 0) {
        global float* cd = copy_cur + (ulong)m * INK_D;
        global const float* cs = cur_buf + (ulong)m * INK_D;
        for (int d = tid; d < INK_D; d += 256) cd[d] = cs[d];
    }
}

// 3. Loop Controller concat+RMSNorm & gated apply+RMSNorm
SG16 kernel void ctrl_cat_rms_sg16(
    global const float* cur_buf,
    global const float* msg_buf,
    global float* cat_out,
    global const StepState* st)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    global const float* cp = cur_buf + (ulong)m * INK_D;
    global const float* mp = msg_buf + (ulong)m * INK_D;
    float ssc = 0.0f, ssm = 0.0f;
    for (int d = tid; d < INK_D; d += 256) { ssc += cp[d] * cp[d]; ssm += mp[d] * mp[d]; }
    float invc = rsqrt(wg_sum16(ssc, sh) / (float)INK_D + INK_RMS_EPS);
    float invm = rsqrt(wg_sum16(ssm, sh) / (float)INK_D + INK_RMS_EPS);
    global float* dst = cat_out + (ulong)m * (2 * INK_D);
    for (int d = tid; d < INK_D; d += 256) { dst[d] = cp[d] * invc; dst[INK_D + d] = mp[d] * invm; }
}

// Fused Loop Controller concat+RMSNorm directly to FP16 (eliminates b_cat F32 roundtrip + k_f32_f16!)
SG16 kernel void ctrl_cat_rms_f16_sg16(
    global const float* cur_buf,
    global const float* msg_buf,
    global half* cat_f16_out,
    global const StepState* st)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    global const float* cp = cur_buf + (ulong)m * INK_D;
    global const float* mp = msg_buf + (ulong)m * INK_D;
    float ssc = 0.0f, ssm = 0.0f;
    for (int d = tid; d < INK_D; d += 256) { ssc += cp[d] * cp[d]; ssm += mp[d] * mp[d]; }
    float invc = rsqrt(wg_sum16(ssc, sh) / (float)INK_D + INK_RMS_EPS);
    float invm = rsqrt(wg_sum16(ssm, sh) / (float)INK_D + INK_RMS_EPS);
    global half* dst = cat_f16_out + (ulong)m * (2 * INK_D);
    for (int d = tid; d < INK_D; d += 256) { dst[d] = (half)(cp[d] * invc); dst[INK_D + d] = (half)(mp[d] * invm); }
}

SG16 kernel void ctrl_apply_sg16(
    global const float* cur_buf,
    global const float* msg_buf,
    global const float* gate_buf,
    global const float* w_gain,
    global const float* w_forget,
    global float* out_buf,
    global const StepState* st)
{
    // 100% coalesced 1-SG16-per-row: 16 lanes read 16 contiguous float4s (256B = 4 cache lines) per row d!
    // Grid: (M, 2304/16 = 144, 1), Local: (256, 1, 1) -> 16 rows/WG, saturates all 20 Xe-cores!
    local float4 g_sh4[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    if (tid < 16) g_sh4[tid] = ((global const float4*)(gate_buf + (ulong)m * 64))[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    int sg = tid >> 4;
    int lane = tid & 15;
    int d = (int)get_group_id(1) * 16 + sg;
    float4 vg = ((global const float4*)(w_gain + (ulong)d * 64))[lane];
    float4 vf = ((global const float4*)(w_forget + (ulong)d * 64))[lane];
    float4 gv = g_sh4[lane];
    float sg_v = sub_group_reduce_add(vg.x * gv.x + vg.y * gv.y + vg.z * gv.z + vg.w * gv.w);
    float sf_v = sub_group_reduce_add(vf.x * gv.x + vf.y * gv.y + vf.z * gv.z + vf.w * gv.w);
    if (lane == 0) {
        ulong off = (ulong)m * INK_D + (ulong)d;
        out_buf[off] = (1.0f - tanh(clamp(sf_v, -15.0f, 15.0f))) * cur_buf[off]
                     + tanh(clamp(sg_v, -15.0f, 15.0f)) * msg_buf[off];
    }
}

// Batched 16-token Loop Controller apply for Prefill (16x less w_gain/w_forget VRAM traffic: 116 GB -> 7.2 GB!)
// Grid: ((M + 15) / 16, 2304 / 16 = 144, 1), Local: (256, 1, 1) -> 16 output channels x 16 tokens per WG!
SG16 kernel void ctrl_apply_prefill_sg16(
    global const float* cur_buf,
    global const float* msg_buf,
    global const float* gate_buf,
    global const float* w_gain,
    global const float* w_forget,
    global float* out_buf,
    global const StepState* st)
{
    local float4 g_sh4[16][16]; // 4 KB SLM: 16 tokens x 16 float4s (64 floats)
    int M = st->m;
    int m0 = (int)get_group_id(0) * 16;
    int tid = (int)get_local_id(0);
    int tm = tid >> 4;   // 0..15 token inside tile
    int lane = tid & 15; // 0..15 float4 lane
    if (m0 + tm < M) {
        g_sh4[tm][lane] = ((global const float4*)(gate_buf + (ulong)(m0 + tm) * 64))[lane];
    } else {
        g_sh4[tm][lane] = (float4)(0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int d = (int)get_group_id(1) * 16 + tm;
    float4 vg = ((global const float4*)(w_gain + (ulong)d * 64))[lane];
    float4 vf = ((global const float4*)(w_forget + (ulong)d * 64))[lane];
    int mt = min(16, M - m0);
    for (int t = 0; t < mt; ++t) {
        float4 gv = g_sh4[t][lane];
        float sg_v = sub_group_reduce_add(vg.x * gv.x + vg.y * gv.y + vg.z * gv.z + vg.w * gv.w);
        float sf_v = sub_group_reduce_add(vf.x * gv.x + vf.y * gv.y + vf.z * gv.z + vf.w * gv.w);
        if (lane == 0) {
            ulong off = (ulong)(m0 + t) * INK_D + (ulong)d;
            out_buf[off] = (1.0f - tanh(clamp(sf_v, -15.0f, 15.0f))) * cur_buf[off]
                         + tanh(clamp(sg_v, -15.0f, 15.0f)) * msg_buf[off];
        }
    }
}

SG16 kernel void rms_norm_sg16(
    global const float* x_in,
    global const float* w,
    global float* y_out,
    global const StepState* st,
    int D,
    int m_override)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    int M = (m_override > 0) ? m_override : st->m;
    if (m >= M) return;
    global const float* xp = x_in + (ulong)m * (ulong)D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) ss += xp[d] * xp[d];
    float inv = rsqrt(wg_sum16(ss, sh) / (float)D + INK_RMS_EPS);
    global float* yp = y_out + (ulong)m * (ulong)D;
    for (int d = tid; d < D; d += 256) yp[d] = xp[d] * inv * w[d];
}

SG16 kernel void add_f32_sg16(
    global const float* a,
    global const float* b,
    global float* out,
    int N)
{
    int i = (int)get_global_id(0);
    if (i < N) out[i] = a[i] + b[i];
}

// 4. ShortConv4 (pointer-indirect decode/verify with verify ring snapshot, and parallel prefill)
SG16 kernel void sconv4_decode_sg16(
    global const float* x_in,
    global const float* static_w,
    global const float* dyn_taps,
    global float* hist,
    global float* ring_out,
    global float* y_out,
    global const StepState* st,
    int C,
    int has_dyn)
{
    int c = (int)get_global_id(0);
    if (c >= C) return;
    int M = st->m;
    int save_ring = st->save_ring;
    float h0 = hist[0 * C + c], h1 = hist[1 * C + c], h2 = hist[2 * C + c];
    global const float* sw = static_w + (ulong)c * 4;
    float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
    float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    int hd_idx = c >> 7;
    const bool tree = st->tree_active != 0;
    const float old0 = h0, old1 = h1, old2 = h2;
    for (int m = 0; m < M; ++m) {
        if (tree) {
            h0 = old0; h1 = old1; h2 = old2;
            uint ancestors = st->tree_masks[m] & ~(1u << m);
            while (ancestors != 0) {
                h0 = h1; h1 = h2;
                h2 = x_in[(ulong)first_tree_row(ancestors) * C + c];
                ancestors &= ancestors - 1u;
            }
        }
        float cur = x_in[(ulong)m * C + c];
        float acc = h0 * sw0 + h1 * sw1 + h2 * sw2 + cur * sw3;
        if (has_dyn) {
            global const float* dt = dyn_taps + ((ulong)m * 8 + hd_idx) * 4;
            acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
        }
        y_out[(ulong)m * C + c] = (cur + acc) * scale;
        h0 = h1; h1 = h2; h2 = cur;
        if (save_ring && ring_out != 0 && m < 12) {
            global float* rd = ring_out + (ulong)m * 3 * C;
            rd[0 * C + c] = h0; rd[1 * C + c] = h1; rd[2 * C + c] = h2;
        }
    }
    hist[0 * C + c] = h0; hist[1 * C + c] = h1; hist[2 * C + c] = h2;
}

SG16 kernel void sconv4_contig_prefill_sg16(
    global const float* x_in,
    global const float* static_w,
    global const float* dyn_taps,
    global float* hist,
    global float* y_out,
    int M,
    int C,
    int has_dyn)
{
    int m = (int)get_group_id(0);
    int c = (int)get_group_id(1) * 256 + (int)get_local_id(0);
    if (m >= M || c >= C) return;
    float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    float cur = x_in[(ulong)m * C + c];
    float h2 = (m >= 1) ? x_in[(ulong)(m - 1) * C + c] : hist[2 * C + c];
    float h1 = (m >= 2) ? x_in[(ulong)(m - 2) * C + c] : hist[(m + 1) * C + c];
    float h0 = (m >= 3) ? x_in[(ulong)(m - 3) * C + c] : hist[m * C + c];
    global const float* sw = static_w + (ulong)c * 4;
    float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + cur * sw[3];
    if (has_dyn) {
        global const float* dt = dyn_taps + ((ulong)m * 8 + (c >> 7)) * 4;
        acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
    }
    y_out[(ulong)m * C + c] = (cur + acc) * scale;
}

// 5. Q/R L2 Clip + Log-Position Tau
SG16 kernel void qr_clip_tau_sg16(
    global float* q_buf,
    global const float* q_scale,
    global float* r_buf,
    global const float* r_scale,
    global const StepState* st,
    int is_swa)
{
    local float sh[8];
    int m = (int)get_group_id(0);
    int h = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    int pos = st->positions[m];
    float r_pos = (float)(pos + 1) * (1.0f / 8192.0f);
    float tau = is_swa ? 1.0f : (1.0f + 0.1f * log(fmax(1.0f, r_pos)));

    global float* qp = q_buf + ((ulong)m * INK_NH + h) * INK_HD;
    float qv = qp[tid] * q_scale[h * INK_HD + tid];
    float qss = wg_sum16(qv * qv, sh);
    float qfac = fmin(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    qp[tid] = qv * qfac;

    // Unconditional subgroup reduce on SG0 (tid < 16) — zero divergent collective!
    float rv = 0.0f;
    if (tid < 16) rv = r_buf[((ulong)m * INK_NH + h) * INK_DREL + tid] * r_scale[h * INK_DREL + tid];
    float rss = sub_group_reduce_add(rv * rv);
    if (tid < 16) {
        float rfac = fmin(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        r_buf[((ulong)m * INK_NH + h) * INK_DREL + tid] = rv * rfac;
    }
}

// 6. Exact FP8_E4M3 + FP16 scale/32 KV Store (34 bytes per 32 elems -> 136 bytes per head_dim=128)
// SWA writes to the ring (1) or to a linear staging buffer (2). Global KV uses paged storage (0).
SG16 kernel void kv_store_fp8_paged_sg16(
    global const float* k_in,
    global const float* v_in,
    global uchar* swa_kv_ring, // non-null for SWA visits
    global const StepState* st,
    int is_swa,
    int global_idx)
{
    local float sh[8];
    local float k_norm[128];
    local float v_norm[128];
    int m = (int)get_group_id(0);
    int kh = (int)get_group_id(1);
    int tid = (int)get_local_id(0); // 128 threads = 8 SG16 subgroups
    if (m >= st->m) return;

    float kv = k_in[((ulong)m * INK_NKV + kh) * INK_HD + tid];
    float kss = wg_sum16(kv * kv, sh);
    float kfac = fmin(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));
    k_norm[tid] = kv * kfac;

    float vv = v_in[((ulong)m * INK_NKV + kh) * INK_HD + tid];
    float vss = wg_sum16(vv * vv, sh);
    float vfac = rsqrt(vss / (float)INK_HD + INK_RMS_EPS);
    v_norm[tid] = vv * vfac;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4 blocks of 32 elements per head_dim=128: each block = 2 SG16 subgroups (or compute amax per 32 in local)
    int pos = st->tree_active ? st->pos0 + m : st->positions[m];
    global uchar* tok_base;
    if (is_swa) {
        int kpos = is_swa == 2 ? m : pos % INK_SWA_SLOTS;
        // Layout per token: 8 K heads (8*136 B) + 8 V heads (8*136 B) = 2176 B/token
        tok_base = swa_kv_ring + (ulong)kpos * 2176ul;
    } else {
        int tpp = st->kv_tokens_per_page;
        int pg = pos / tpp;
        int off = pos - pg * tpp;
        tok_base = (global uchar*)(st->kv_page_ptrs[global_idx][pg]) + (ulong)off * 2176ul;
    }
    global uchar* k_dst = tok_base + (ulong)kh * 136ul;
    global uchar* v_dst = tok_base + 1088ul + (ulong)kh * 136ul;

    // Quantize 32-elem sub-group block (blk = tid >> 5 in 0..3, sub = tid & 31)
    int blk = tid >> 5;
    int sub = tid & 31;
    // Compute amax over 32 elements via 2 SG16 reductions in sh[0..7]
    int sg = tid >> 4;
    int lane = tid & 15;
    float ka16 = sub_group_reduce_max(fabs(k_norm[tid]));
    float va16 = sub_group_reduce_max(fabs(v_norm[tid]));
    if (lane == 0) { sh[sg] = ka16; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float kamax = fmax(sh[blk * 2], sh[blk * 2 + 1]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) { sh[sg] = va16; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float vamax = fmax(sh[blk * 2], sh[blk * 2 + 1]);

    ushort ks_u = as_ushort((half)(kamax > 0.0f ? (kamax / 448.0f) : 0.0f));
    ushort vs_u = as_ushort((half)(vamax > 0.0f ? (vamax / 448.0f) : 0.0f));
    float ks = (float)as_half(ks_u);
    float vs = (float)as_half(vs_u);
    float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    float vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

    global uchar* kb = k_dst + blk * 34;
    global uchar* vb = v_dst + blk * 34;
    if (sub == 0) {
        *((global ushort*)kb) = ks_u;
        *((global ushort*)vb) = vs_u;
    }
    kb[2 + sub] = f32_to_e4m3(k_norm[tid] * kinv);
    vb[2 + sub] = f32_to_e4m3(v_norm[tid] * vinv);
}

inline global const uchar* swa_token(global const uchar* ring,
    global const uchar* staged, int batch_pos, int pos)
{
    if (staged != 0 && pos >= batch_pos) return staged + (ulong)(pos - batch_pos) * 2176ul;
    return ring + (ulong)(pos % INK_SWA_SLOTS) * 2176ul;
}

// Standalone FP8 KV block roundtrip kernel for Gate 2 `zig test` verification
SG16 kernel void test_kv_fp8_roundtrip_sg16(
    global const float* src,
    global uchar* q_out,
    global ushort* s_out,
    global float* dst_out,
    int n_blocks)
{
    local float sh_lut[256];
    local float sh_max[16];
    int tid = (int)get_local_id(0);
    sh_lut[tid] = e4m3_to_f32((uint)tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    int b = (int)get_group_id(0) * 8 + (tid >> 5);
    int sub = tid & 31;
    int sg = tid >> 4;
    int lane = tid & 15;
    float v = (b < n_blocks) ? src[(ulong)b * 32 + sub] : 0.0f;
    float a16 = sub_group_reduce_max(fabs(v));
    if (lane == 0) sh_max[sg] = a16;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b >= n_blocks) return;
    int pair = (tid >> 5) * 2;
    float amax = fmax(sh_max[pair], sh_max[pair + 1]);
    ushort sc_u = as_ushort((half)(amax > 0.0f ? (amax / 448.0f) : 0.0f));
    if (sub == 0) s_out[b] = sc_u;
    barrier(CLK_GLOBAL_MEM_FENCE);
    float sc = (float)as_half(s_out[b]);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uchar code = f32_to_e4m3(v * inv);
    q_out[(ulong)b * 32 + sub] = code;
    dst_out[(ulong)b * 32 + sub] = sh_lut[code] * sc;
}

// 7. Bit-Exact RelPos + Sink GQA FP8 Attention (M==1 and M<=12 identical reduction order: k -> sg = k & 15!)
SG16 kernel void relpos_sink_gqa_fp8_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const float* gate_buf,
    global const uchar* swa_kv_ring,
    global const StepState* st,
    global float* attn_out,
    int is_swa,
    int global_idx,
    int swa_win,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials)
{
    local float sh_m[16];
    local float sh_l[16];
    local float sh_o[16 * INK_HD];
    local float sh_lut[256];
    int m = (int)get_group_id(0);
    int head = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    sh_lut[tid] = e4m3_to_f32((uint)tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (m >= st->m) return;

    int sg = tid >> 4;
    int lane = tid & 15;
    int kh = head / 3;
    int qpos = st->positions[m];
    float scale = 0.08838834764831845f; // 1/sqrt(128)

    global const float* qp = q_buf + ((ulong)m * INK_NH + head) * INK_HD + lane * 8;
    float qv[8], o_acc[8];
    for (int u = 0; u < 8; ++u) { qv[u] = qp[u] * scale; o_acc[u] = 0.0f; }
    float r_lane = r_buf[((ulong)m * INK_NH + head) * INK_DREL + lane];
    global const ulong* global_pages = is_swa ? 0
        : (staged_kv != 0 ? (global const ulong*)staged_kv : st->kv_page_ptrs[global_idx]);

    int k_start = is_swa ? max(0, qpos - swa_win + 1) : 0;
    int k_end = qpos + 1;
    const int part = (int)get_group_id(2);
    const int parts = (int)get_num_groups(2);
    // SWA visits see at most 1024 keys: cap active splits to 4 so the 40 local
    // visits never pay the 32-way partial-reduction overhead.
    const int eff_parts = (is_swa != 0) ? min(parts, 4) : parts;
    if (partials != 0) {
        const int part_len = ((k_end + eff_parts * 16 - 1) / (eff_parts * 16)) * 16;
        k_start = part * part_len;
        k_end = min(k_end, k_start + part_len);
        if (part >= eff_parts || k_start >= k_end) {
            // Neutral partial: merge sees exp(-1e30 - hi) == 0.
            ulong part_idx = (((ulong)m * INK_NH + (ulong)head) * (ulong)parts + (ulong)part) * (INK_HD + 2);
            if (lane == 0) { partials[part_idx + INK_HD] = -1e30f; partials[part_idx + INK_HD + 1] = 0.0f; }
            for (int u = 0; u < 8; ++u) partials[part_idx + (ulong)lane * 8 + u] = 0.0f;
            return;
        }
    }
    int k_base = k_start & ~15;
    const bool has_sink = sg == 0 && part == 0;
    float m_max = has_sink ? sinks_buf[(ulong)m * INK_NH + head] : -1e30f;
    float l_sum = has_sink ? 1.0f : 0.0f;
    int blk_idx = lane >> 2; // 0..3 (each block is 32 elems = 4 lanes x 8 elems)
    int blk_off = (lane & 3) * 8;
    int tpp = st->kv_tokens_per_page;
    const bool has_far_keys = !is_swa && qpos >= rel_extent;
    const float far_bias = has_far_keys ? sub_group_reduce_add(r_lane * rel_proj_pad[(ulong)rel_extent * 16 + lane]) : 0.0f;
    const uint tree_mask = st->tree_active ? st->tree_masks[m] : 0;

    for (int k = k_base + sg; k < k_end; k += 16) {
        if (k < k_start) continue;
        int storage_pos = k;
        if (tree_mask != 0 && k >= st->pos0) {
            uint ancestors = tree_mask;
            for (int depth = 0; depth < k - st->pos0; ++depth) ancestors &= ancestors - 1u;
            storage_pos = st->pos0 + first_tree_row(ancestors);
        }
        global const uchar* tok_base;
        if (is_swa) {
            tok_base = swa_token(swa_kv_ring, staged_kv, st->pos0, storage_pos);
        } else {
            int pg = storage_pos / tpp;
            int off = storage_pos - pg * tpp;
            tok_base = (global const uchar*)global_pages[pg] + (ulong)off * 2176ul;
        }
        global const uchar* kb = tok_base + (ulong)kh * 136ul + (ulong)blk_idx * 34ul;
        global const uchar* vb = tok_base + 1088ul + (ulong)kh * 136ul + (ulong)blk_idx * 34ul;
        float ks = (float)as_half(*((global const ushort*)kb));
        float vs = (float)as_half(*((global const ushort*)vb));
        uchar8 kq = vload8(0, kb + 2 + blk_off);
        uchar8 vq = vload8(0, vb + 2 + blk_off);
        float dt = 0.0f;
        for (int u = 0; u < 8; ++u) dt += qv[u] * (sh_lut[kq[u]] * ks);
        float sc = sub_group_reduce_add(dt);
        int dist = min(qpos - k, rel_extent);
        sc += (has_far_keys && dist == rel_extent)
            ? far_bias : sub_group_reduce_add(r_lane * rel_proj_pad[(ulong)dist * 16 + lane]);

        float mn = fmax(m_max, sc);
        float corr = exp(m_max - mn);
        float p = exp(sc - mn);
        l_sum = l_sum * corr + p;
        m_max = mn;
        float pvs = p * vs;
        for (int u = 0; u < 8; ++u) o_acc[u] = o_acc[u] * corr + pvs * sh_lut[vq[u]];
    }

    if (lane == 0) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
    for (int u = 0; u < 8; ++u) sh_o[sg * INK_HD + lane * 8 + u] = o_acc[u];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float gm = -1e30f;
        for (int s = 0; s < 16; ++s) gm = fmax(gm, sh_m[s]);
        float gl = 0.0f, go[8] = {0,0,0,0,0,0,0,0};
        for (int s = 0; s < 16; ++s) {
            float w = exp(sh_m[s] - gm);
            gl += sh_l[s] * w;
            for (int u = 0; u < 8; ++u) go[u] += sh_o[s * INK_HD + lane * 8 + u] * w;
        }
        if (partials != 0) {
            global float* dst = partials + (((ulong)m * INK_NH + head) * parts + part) * (INK_HD + 2);
            if (lane == 0) { dst[INK_HD] = gm; dst[INK_HD + 1] = gl; }
            for (int u = 0; u < 8; ++u) dst[lane * 8 + u] = go[u];
            return;
        }
        float il = 1.0f / gl;
        global const float* gp = gate_buf + ((ulong)m * INK_NH + head) * INK_HD + lane * 8;
        global float* op = attn_out + ((ulong)m * INK_NH + head) * INK_HD + lane * 8;
        for (int u = 0; u < 8; ++u) op[u] = (go[u] * il) / (1.0f + exp(-gp[u]));
    }
}

// Zero-idle-SG packed dispatch. row_stride = 1/2/4/8 for M = 1/2/3-4/5-8.
// slices_per_wg = 8/row_stride KV partitions share the 8 subgroups: SG sg
// owns local_slice = sg/row_stride, row = sg%row_stride. Every part_id is
// still scanned with sequential t++ order, so M=1, M=8 and tree checks stay
// bit-exact. When slices_per_wg == 1 the 8 SGs reuse one 8-key SLM tile (24x
// KV sharing); otherwise each SG streams its own slice from L1/L2.
SG16 kernel void relpos_gqa_batched_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const float* gate_buf,
    global const uchar* swa_kv_ring,
    global const StepState* st,
    global float* attn_out,
    int is_swa,
    int global_idx,
    int swa_win,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials,
    int row_stride,
    int n_parts)
{
    local uchar k_slm[8][136];
    local uchar v_slm[8][136];
    local float sh_lut[256];
    local int lo_slm[8], hi_slm[8];

    int kv_head = (int)get_group_id(0);
    int wg_part = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int sg = tid >> 4;
    int lane = tid & 15;
    int b_idx = lane * 8;
    int blk_idx = lane >> 2;
    int blk_off = (lane & 3) * 8;
    int slices = ((int)get_local_size(0) >> 4) / row_stride;
    int local_slice = sg / row_stride;
    int row = sg % row_stride + (int)get_group_id(2) * 8;
    int part = wg_part * slices + local_slice;
    int parts = n_parts;
    int m_rows = st->m;
    bool packed = slices > 1;
    bool active = (row < m_rows) && (part < parts);
    bool tree_mode = st->tree_active != 0;
    const float scale = 0.08838834764831845f;

    for (int i = tid; i < 256; i += (int)get_local_size(0))
        sh_lut[i] = e4m3_to_f32((uint)i);
    barrier(CLK_LOCAL_MEM_FENCE);

    float q[3][8], o[3][8], mi[3], li[3], rl[3], fb[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        for (int u = 0; u < 8; ++u) { q[h][u] = 0.0f; o[h][u] = 0.0f; }
        mi[h] = -1e30f; li[h] = 0.0f; fb[h] = 0.0f; rl[h] = 0.0f;
        if (active) {
            int head = kv_head * 3 + h;
            global const float* qp = q_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
            for (int u = 0; u < 8; ++u) q[h][u] = qp[u] * scale;
            if (part == 0) { mi[h] = sinks_buf[row * INK_NH + head]; li[h] = 1.0f; }
            rl[h] = r_buf[((ulong)row * INK_NH + (ulong)head) * INK_DREL + lane];
            int qpos = st->positions[row];
            if (!is_swa && qpos >= rel_extent) {
                fb[h] = sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)rel_extent * 16 + lane]);
            }
        }
    }

    int qpos_s = active ? st->positions[row] : 0;
    int ks = is_swa ? max(0, qpos_s - swa_win + 1) : 0;
    int ke = qpos_s + 1;
    // Split the visible KV range (SWA window for local visits), not [0, qpos).
    int plen = ((ke - ks + parts * 16 - 1) / (parts * 16)) * 16;
    int a = ks + part * plen;
    int b = min(ke, a + plen);
    int tpp = st->kv_tokens_per_page;
    global const ulong* global_pages = is_swa ? 0
        : (staged_kv != 0 ? (global const ulong*)staged_kv : st->kv_page_ptrs[global_idx]);

    if (packed) {
        // Each SG streams its own partition; rows sharing a slice hit the same
        // L1/L2 cachelines. No SLM tile and no cross-SG barriers.
        for (int tt = a; tt < b; ++tt) {
            if (!active) continue;
            int storage_pos = tt;
            if (tree_mode) {
                uint ancestors = st->tree_masks[row];
                if (ancestors != 0 && tt >= st->pos0) {
                    for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                    storage_pos = st->pos0 + first_tree_row(ancestors);
                }
            }
            global const uchar* tok;
            if (is_swa) {
                tok = swa_token(swa_kv_ring, staged_kv, st->pos0, storage_pos);
            } else {
                int pg = storage_pos / tpp;
                int off = storage_pos - pg * tpp;
                tok = (global const uchar*)global_pages[pg] + (ulong)off * 2176ul;
            }
            int kb = blk_idx * 34;
            global const uchar* kt = tok + (ulong)kv_head * 136ul + kb;
            global const uchar* vt = tok + 1088ul + (ulong)kv_head * 136ul + kb;
            ushort kbits = (ushort)kt[0] | ((ushort)kt[1] << 8);
            ushort vbits = (ushort)vt[0] | ((ushort)vt[1] << 8);
            uchar kq[8], vq[8];
            for (int u = 0; u < 8; ++u) { kq[u] = kt[2 + blk_off + u]; vq[u] = vt[2 + blk_off + u]; }
            float ksc = (float)as_half(kbits);
            float vsc = (float)as_half(vbits);
            int dist = min(qpos_s - tt, rel_extent);
            bool use_far = (!is_swa && qpos_s >= rel_extent && dist == rel_extent);
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float dot = 0.0f;
                for (int u = 0; u < 8; ++u) dot += q[h][u] * (sh_lut[kq[u]] * ksc);
                float sc = sub_group_reduce_add(dot);
                sc += use_far ? fb[h]
                    : sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)dist * 16 + lane]);
                float mn = fmax(mi[h], sc);
                float corr = exp(mi[h] - mn);
                float p = exp(sc - mn);
                li[h] = li[h] * corr + p;
                mi[h] = mn;
                float pvs = p * vsc;
                for (int u = 0; u < 8; ++u) o[h][u] = o[h][u] * corr + pvs * sh_lut[vq[u]];
            }
        }
    } else {
        // slices_per_wg == 1: 8 SGs cooperate on one 8-key tile (24x reuse).
        if (tid < 8) { lo_slm[tid] = 0x3fffffff; hi_slm[tid] = 0; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && a < b) {
            lo_slm[sg] = a & ~7;
            hi_slm[sg] = b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int k_lo = lo_slm[0], k_hi = hi_slm[0];
        for (int j = 1; j < 8; ++j) { k_lo = min(k_lo, lo_slm[j]); k_hi = max(k_hi, hi_slm[j]); }
        if (k_lo >= k_hi) k_lo = k_hi;

        for (int t_base = k_lo; t_base < k_hi; t_base += 8) {
            bool tile_shared = !tree_mode || t_base + 7 < st->pos0;
            if (tile_shared) {
                int t = t_base + sg;
                global const uchar* tok;
                if (is_swa) {
                    tok = swa_token(swa_kv_ring, staged_kv, st->pos0, t);
                } else if (t < k_hi) {
                    int pg = t / tpp;
                    int off = t - pg * tpp;
                    tok = (global const uchar*)global_pages[pg] + (ulong)off * 2176ul;
                } else {
                    tok = (global const uchar*)global_pages[0];
                }
                global const uchar* k_tok = tok + (ulong)kv_head * 136ul;
                global const uchar* v_tok = tok + 1088ul + (ulong)kv_head * 136ul;
                for (int i = lane; i < 136; i += 16) {
                    k_slm[sg][i] = k_tok[i];
                    v_slm[sg][i] = v_tok[i];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (active) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tt = t_base + j;
                    if (tt < a || tt >= b) continue;
                    int kb = blk_idx * 34;
                    ushort kbits, vbits;
                    uchar kq[8], vq[8];
                    if (!tile_shared) {
                        int storage_pos = tt;
                        uint ancestors = st->tree_masks[row];
                        if (ancestors != 0 && tt >= st->pos0) {
                            for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                            storage_pos = st->pos0 + first_tree_row(ancestors);
                        }
                        global const uchar* tok;
                        if (is_swa) {
                            tok = swa_token(swa_kv_ring, staged_kv, st->pos0, storage_pos);
                        } else {
                            int pg = storage_pos / tpp;
                            int off = storage_pos - pg * tpp;
                            tok = (global const uchar*)global_pages[pg] + (ulong)off * 2176ul;
                        }
                        global const uchar* kt = tok + (ulong)kv_head * 136ul + kb;
                        global const uchar* vt = tok + 1088ul + (ulong)kv_head * 136ul + kb;
                        kbits = (ushort)kt[0] | ((ushort)kt[1] << 8);
                        vbits = (ushort)vt[0] | ((ushort)vt[1] << 8);
                        for (int u = 0; u < 8; ++u) { kq[u] = kt[2 + blk_off + u]; vq[u] = vt[2 + blk_off + u]; }
                    } else {
                        kbits = (ushort)k_slm[j][kb] | ((ushort)k_slm[j][kb + 1] << 8);
                        vbits = (ushort)v_slm[j][kb] | ((ushort)v_slm[j][kb + 1] << 8);
                        for (int u = 0; u < 8; ++u) {
                            kq[u] = k_slm[j][kb + 2 + blk_off + u];
                            vq[u] = v_slm[j][kb + 2 + blk_off + u];
                        }
                    }
                    float ksc = (float)as_half(kbits);
                    float vsc = (float)as_half(vbits);
                    int dist = min(qpos_s - tt, rel_extent);
                    bool use_far = (!is_swa && qpos_s >= rel_extent && dist == rel_extent);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        for (int u = 0; u < 8; ++u) dot += q[h][u] * (sh_lut[kq[u]] * ksc);
                        float sc = sub_group_reduce_add(dot);
                        sc += use_far ? fb[h]
                            : sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)dist * 16 + lane]);
                        float mn = fmax(mi[h], sc);
                        float corr = exp(mi[h] - mn);
                        float p = exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * vsc;
                        for (int u = 0; u < 8; ++u) o[h][u] = o[h][u] * corr + pvs * sh_lut[vq[u]];
                    }
                }
            }
            if (tile_shared) barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv_head * 3 + h;
            ulong idx = (((ulong)row * INK_NH + (ulong)head) * (ulong)parts + (ulong)part) * (INK_HD + 2);
            if (partials != 0) {
                if (lane == 0) { partials[idx + INK_HD] = mi[h]; partials[idx + INK_HD + 1] = li[h]; }
                for (int u = 0; u < 8; ++u) partials[idx + b_idx + u] = o[h][u];
            } else {
                float il = 1.0f / li[h];
                global const float* gp = gate_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
                global float* op = attn_out + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
                for (int u = 0; u < 8; ++u) op[u] = (o[h][u] * il) / (1.0f + exp(-gp[u]));
            }
        }
    }
}

// Unified high-occupancy SLM-shared SWA GQA decode/verify kernel.
// - M=1 (row_stride=1, local=64 -> 4 parts/WG, 32 WGs across 20 Xe2 cores): streams directly with zero barriers.
// - M=2..12 (row_stride=8, local=128 -> 8 rows/WG, 128 WGs): cooperatively loads 8 SWA tokens ONCE into SLM
//   across all active rows x 3 GQA heads (24x KV reuse!), including 99.2% of tokens in DFlash 2 Tree Verify!
// Both M=1 and M=2..12 scan identical partitions and merge via relpos_gqa_merge_decode -> 0.000e0 bit-exact!
SG16 kernel void relpos_swa_batched_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const float* gate_buf,
    global const uchar* swa_kv_ring,
    global const StepState* st,
    global float* attn_out,
    int swa_win,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials,
    int row_stride,
    int n_parts)
{
    local uint k_slm[8][34];
    local uint v_slm[8][34];
    local float sh_lut[256];
    local int lo_slm[8], hi_slm[8];

    int kv_head = (int)get_group_id(0);
    int wg_part = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    int nsg = lsz >> 4;
    int sg = tid >> 4;
    int lane = tid & 15;
    int b_idx = lane * 8;
    int blk_idx = lane >> 2;
    int blk_off = (lane & 3) * 8;
    int slices = nsg / row_stride;
    int local_slice = sg / row_stride;
    int row = sg % row_stride + (int)get_group_id(2) * 8;
    int part = wg_part * slices + local_slice;
    int parts = n_parts;
    int m_rows = st->m;
    bool packed = slices > 1;
    bool active = (row < m_rows) && (part < parts);
    bool tree_mode = st->tree_active != 0;
    const float scale = 0.08838834764831845f;

    for (int i = tid; i < 256; i += lsz) sh_lut[i] = e4m3_to_f32((uint)i);
    barrier(CLK_LOCAL_MEM_FENCE);

    float q[3][8], o[3][8], mi[3], li[3], rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        for (int u = 0; u < 8; ++u) { q[h][u] = 0.0f; o[h][u] = 0.0f; }
        mi[h] = -1e30f; li[h] = 0.0f; rl[h] = 0.0f;
        if (active) {
            int head = kv_head * 3 + h;
            global const float* qp = q_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
            for (int u = 0; u < 8; ++u) q[h][u] = qp[u] * scale;
            if (part == 0) { mi[h] = sinks_buf[row * INK_NH + head]; li[h] = 1.0f; }
            rl[h] = r_buf[((ulong)row * INK_NH + (ulong)head) * INK_DREL + lane];
        }
    }

    int qpos = active ? st->positions[row] : 0;
    int ks = max(0, qpos - swa_win + 1);
    int ke = qpos + 1;
    int plen = ((ke - ks + parts * 16 - 1) / (parts * 16)) * 16;
    int a = ks + part * plen;
    int b = min(ke, a + plen);

    if (packed) {
        if (active) {
            int kb = blk_idx * 34;
            for (int tt = a; tt < b; ++tt) {
                int storage_pos = tt;
                if (tree_mode) {
                    uint ancestors = st->tree_masks[row];
                    if (ancestors != 0 && tt >= st->pos0) {
                        for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                        storage_pos = st->pos0 + first_tree_row(ancestors);
                    }
                }
                global const uchar* tok = swa_token(swa_kv_ring, staged_kv, st->pos0, storage_pos);
                global const uchar* kt = tok + (ulong)kv_head * 136ul + kb;
                global const uchar* vt = tok + 1088ul + (ulong)kv_head * 136ul + kb;
                float ksc = (float)as_half(*((global const ushort*)kt));
                float vsc = (float)as_half(*((global const ushort*)vt));
                uchar8 kq = vload8(0, kt + 2 + blk_off);
                uchar8 vq = vload8(0, vt + 2 + blk_off);
                int dist = min(qpos - tt, rel_extent);
                float rel_v = rel_proj_pad[(ulong)dist * 16 + lane];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) dot = fma(q[h][u], sh_lut[kq[u]] * ksc, dot);
                    float sc = sub_group_reduce_add(dot) + sub_group_reduce_add(rl[h] * rel_v);
                    float mn = fmax(mi[h], sc);
                    float corr = native_exp(mi[h] - mn);
                    float p = native_exp(sc - mn);
                    li[h] = li[h] * corr + p;
                    mi[h] = mn;
                    float pvs = p * vsc;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, sh_lut[vq[u]], o[h][u] * corr);
                }
            }
        }
    } else {
        if (tid < 8) { lo_slm[tid] = 0x3fffffff; hi_slm[tid] = 0; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && a < b) {
            lo_slm[sg] = a & ~7;
            hi_slm[sg] = b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int k_lo = lo_slm[0], k_hi = hi_slm[0];
        for (int j = 1; j < 8; ++j) { k_lo = min(k_lo, lo_slm[j]); k_hi = max(k_hi, hi_slm[j]); }
        if (k_lo >= k_hi) k_lo = k_hi;

        int kb = blk_idx * 34;
        for (int t_base = k_lo; t_base < k_hi; t_base += 8) {
            bool tile_shared = !tree_mode || (t_base + 7 < st->pos0);
            if (tile_shared) {
                int t = t_base + sg;
                global const uchar* tok = swa_token(swa_kv_ring, staged_kv, st->pos0, t);
                global const uint* k_tok = (global const uint*)(tok + (ulong)kv_head * 136ul);
                global const uint* v_tok = (global const uint*)(tok + 1088ul + (ulong)kv_head * 136ul);
                for (int i = lane; i < 34; i += 16) {
                    k_slm[sg][i] = k_tok[i];
                    v_slm[sg][i] = v_tok[i];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (active) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tt = t_base + j;
                    if (tt < a || tt >= b) continue;
                    float ksc, vsc;
                    uchar8 kq, vq;
                    if (tile_shared) {
                        local const ushort* kt16 = (local const ushort*)(((local const uchar*)k_slm[j]) + kb);
                        local const ushort* vt16 = (local const ushort*)(((local const uchar*)v_slm[j]) + kb);
                        ksc = (float)as_half(kt16[0]);
                        vsc = (float)as_half(vt16[0]);
                        kq = as_uchar8(vload4(0, kt16 + 1 + (blk_off >> 1)));
                        vq = as_uchar8(vload4(0, vt16 + 1 + (blk_off >> 1)));
                    } else {
                        int storage_pos = tt;
                        uint ancestors = st->tree_masks[row];
                        if (ancestors != 0 && tt >= st->pos0) {
                            for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                            storage_pos = st->pos0 + first_tree_row(ancestors);
                        }
                        global const uchar* tok = swa_token(swa_kv_ring, staged_kv, st->pos0, storage_pos);
                        global const uchar* kt = tok + (ulong)kv_head * 136ul + kb;
                        global const uchar* vt = tok + 1088ul + (ulong)kv_head * 136ul + kb;
                        ksc = (float)as_half(*((global const ushort*)kt));
                        vsc = (float)as_half(*((global const ushort*)vt));
                        kq = vload8(0, kt + 2 + blk_off);
                        vq = vload8(0, vt + 2 + blk_off);
                    }
                    int dist = min(qpos - tt, rel_extent);
                    float rel_v = rel_proj_pad[(ulong)dist * 16 + lane];
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], sh_lut[kq[u]] * ksc, dot);
                        float sc = sub_group_reduce_add(dot) + sub_group_reduce_add(rl[h] * rel_v);
                        float mn = fmax(mi[h], sc);
                        float corr = native_exp(mi[h] - mn);
                        float p = native_exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * vsc;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, sh_lut[vq[u]], o[h][u] * corr);
                    }
                }
            }
            if (tile_shared) barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv_head * 3 + h;
            if (partials != 0) {
                ulong idx = (((ulong)row * INK_NH + (ulong)head) * (ulong)parts + (ulong)part) * (INK_HD + 2);
                if (lane == 0) { partials[idx + INK_HD] = mi[h]; partials[idx + INK_HD + 1] = li[h]; }
                for (int u = 0; u < 8; ++u) partials[idx + b_idx + u] = o[h][u];
            } else {
                float il = 1.0f / li[h];
                global const float* gp = gate_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
                global float* op = attn_out + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
                for (int u = 0; u < 8; ++u) op[u] = (o[h][u] * il) / (1.0f + exp(-gp[u]));
            }
        }
    }
}

// Merge independently scanned global-attention partitions before applying the
// gate. Keeping each partition in max/denominator form avoids overflow.
kernel void relpos_gqa_merge_decode(
    global const float* partials,
    global const float* gate_buf,
    global float* out,
    int parts)
{
    size_t query = get_group_id(0) * INK_NH + get_group_id(1);
    int d = (int)get_local_id(0);
    global const float* src = partials + query * parts * (INK_HD + 2);
    local float scale[64];
    const int n_parts = min(parts, 64);

    if (d == 0) {
        float hi = -1e30f;
        for (int part = 0; part < n_parts; ++part)
            hi = fmax(hi, src[part * (INK_HD + 2) + INK_HD]);
        float denom = 0.0f;
        for (int part = 0; part < n_parts; ++part) {
            int off = part * (INK_HD + 2) + INK_HD;
            scale[part] = exp(src[off] - hi);
            denom += scale[part] * src[off + 1];
        }
        if (denom > 0.0f) for (int part = 0; part < n_parts; ++part) scale[part] /= denom;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float sum = 0.0f;
    for (int part = 0; part < n_parts; ++part)
        sum += scale[part] * src[part * (INK_HD + 2) + d];
    size_t i = query * INK_HD + d;
    out[i] = sum / (1.0f + exp(-gate_buf[i]));
}


// 8. Router Top-8 (exact sigmoid + bias + lowest-index tie-break, route_scale = 8.0)
SG16 kernel void router_topk8_sg16(
    global const float* r_logits,
    global const float* r_bias,
    global int* topk_idx,
    global float* topk_w,
    global const StepState* st,
    float route_scale, int keep, int turbo, int visit, global int* k_out)
{
    local float sh_p[128];
    local float sh_s[128];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    float raw_l = r_logits[(ulong)m * 128 + tid];
    float p_raw = 1.0f / (1.0f + exp(-raw_l));
    float p = isfinite(p_raw) ? p_raw : 0.0f;
    float sc = p + r_bias[tid];
    sh_p[tid] = p;
    sh_s[tid] = isfinite(sc) ? sc : -1e29f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        int sel[8];
        float pw[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float mx = -1e30f;
            int bi = k;
            for (int e = 0; e < 128; ++e) {
                float v = sh_s[e];
                if (v > mx) { mx = v; bi = e; }
            }
            sel[k] = bi;
            pw[k] = sh_p[bi];
            sum += pw[k];
            sh_s[bi] = -1e30f;
        }
        // ---- WS3P: Stage-Differential Batch-Invariant Routing [m85, tk2, m70, m75, m85] ----
        // Matches erisinky's flagship WS3P with decoupled geometric renorm (damp=50%).
        // 100% per-token batch-invariant (M=1 == M=8 bit-exact).
        int kk = keep;
        float denom = sum;
        if (turbo != 0) {
            float S8 = sum;
            int k_cap = 8;
            int min_k = 3;
            float mass_frac = 0.85f;
            if (visit < 6) { k_cap = 8; min_k = 3; mass_frac = 0.85f; }       // Stage 0: Prelude 0..5
            else if (visit < 18) { k_cap = 2; min_k = 2; mass_frac = 0.0f; }  // Stage 1: Core Pass-0 6..17 (tk2)
            else if (visit < 30) { k_cap = 8; min_k = 2; mass_frac = 0.70f; } // Stage 2: Core Pass-1 18..29
            else if (visit < 42) { k_cap = 8; min_k = 2; mass_frac = 0.75f; } // Stage 3: Core Pass-2 30..41
            else { k_cap = 8; min_k = 3; mass_frac = 0.85f; }                 // Stage 4: Coda 42..47
            int k = 0;
            if (mass_frac > 0.0f) {
                float acc = 0.0f;
                float thr = mass_frac * S8;
                for (; k < k_cap; ++k) {
                    if (k >= min_k && acc >= thr) break;
                    acc += pw[k];
                }
                kk = k < min_k ? min_k : k;
            } else {
                kk = k_cap;
            }
            float wsum_eff = 0.0f;
            for (int i = 0; i < kk; ++i) wsum_eff += pw[i];
            denom = (wsum_eff > 1e-20f) ? sqrt(wsum_eff * fmax(S8, wsum_eff)) : wsum_eff;
        } else if (kk < 8) {
            bool dropped[8] = { false, false, false, false, false, false, false, false };
            for (int drop = kk; drop < 8; ++drop) {
                int weakest = -1;
                for (int k = 7; k >= 0; --k) {
                    if (!dropped[k] && (weakest < 0 || pw[k] < pw[weakest])) weakest = k;
                }
                dropped[weakest] = true;
            }
            int dst = 0;
            sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                if (dropped[k]) continue;
                sum += pw[k];
                sel[dst] = sel[k];
                pw[dst++] = pw[k];
            }
            kk = dst;
            denom = sum;
        }
        int nk = turbo != 0 ? kk : (kk < keep ? kk : keep);
        float inv = route_scale / (denom + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            topk_idx[(ulong)m * 8 + k] = k < nk ? sel[k] : -1;
            topk_w[(ulong)m * 8 + k] = k < nk ? pw[k] * inv : 0.0f;
        }
        k_out[m] = nk;
    }
}

// 9. MoE Reduce-8 & CPU Scatter
SG16 kernel void moe_reduce8_sg16(
    global const float* y_pairs,
    global float* y_out,
    global const StepState* st, global const int* k_out)
{
    int m = (int)get_group_id(0);
    int d = (int)get_group_id(1) * 256 + (int)get_local_id(0);
    if (m >= st->m || d >= INK_D) return;
    float s = 0.0f;
    ulong base = (ulong)(m * 8) * INK_D + (ulong)d;
    int kk = k_out[m];
    if (kk < 0) kk = 0; if (kk > 8) kk = 8;
    for (int k = 0; k < kk; ++k) s += y_pairs[base + (ulong)k * INK_D];
    y_out[(ulong)m * INK_D + (ulong)d] = s;
}

SG16 kernel void moe_scatter_cpu_sg16(
    global const float* y_cpu,
    global const int* cpu_pair_ids,
    global float* y_pairs,
    int n_cpu_pairs)
{
    int j = (int)get_group_id(0);
    int d = (int)get_group_id(1) * 256 + (int)get_local_id(0);
    if (j >= n_cpu_pairs || d >= INK_D) return;
    int pid = cpu_pair_ids[j];
    y_pairs[(ulong)pid * INK_D + (ulong)d] = y_cpu[(ulong)j * INK_D + (ulong)d];
}

// 10. Softcap(30.0), Exact Zero-Atomic Top-128 Candidate Extractor, & Scale-Exact LoopCD Rescore
SG16 kernel void softcap_sg16(global float* logits, int total, float cap) {
    int i = (int)get_global_id(0);
    if (i < total) logits[i] = cap * tanh(clamp(logits[i] / cap, -15.0f, 15.0f));
}

inline uint f32_to_ord_safe(float v) {
    if (!isfinite(v)) return 0u;
    uint u = as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

SG16 kernel void topk128_rows_sg16(
    global const float* logits,
    global float* out_val,
    global int* out_idx,
    global uchar* out_fin,
    int V,
    int M)
{
    local uint sh_ord[256];
    local uint sh_cnt;
    local float sh_val[512];
    local int sh_idx[512];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= M) return;
    global const float* row = logits + (ulong)m * (ulong)V;
    int K = min(128, V);

    int fin = 1;
    for (int i = tid * 67; i < V; i += 256 * 67) if (!isfinite(row[i])) { fin = 0; break; }
    fin = work_group_reduce_min(fin);
    if (tid == 0) out_fin[m] = (uchar)fin;

    uint tmax = 0u;
    for (int i = tid; i < V; i += 256) {
        uint o = f32_to_ord_safe(row[i]);
        if (o > tmax) tmax = o;
    }
    sh_ord[tid] = tmax;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = tid ^ stride;
            if (partner > tid) {
                bool asc = ((tid & size) == 0);
                uint va = sh_ord[tid], vb = sh_ord[partner];
                if (asc ? (va < vb) : (va > vb)) { sh_ord[tid] = vb; sh_ord[partner] = va; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    uint lb_ord = sh_ord[K - 1];
    if (tid == 0) sh_cnt = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (f32_to_ord_safe(v) >= lb_ord) {
            uint p = atomic_inc(&sh_cnt);
            if (p < 512u) { sh_val[p] = v; sh_idx[p] = i; }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint n_ge = min(sh_cnt, 512u);
    for (int p = tid; p < 512; p += 256) {
        if ((uint)p >= n_ge) { sh_val[p] = -1e38f; sh_idx[p] = V; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < 512; idx += 256) {
                int partner = idx ^ stride;
                if (partner > idx) {
                    bool asc = ((idx & size) == 0);
                    float va = sh_val[idx], vb = sh_val[partner];
                    int ia = sh_idx[idx], ib = sh_idx[partner];
                    bool ab = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !ab : ab) {
                        sh_val[idx] = vb; sh_idx[idx] = ib;
                        sh_val[partner] = va; sh_idx[partner] = ia;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (tid < 128) {
        out_val[(ulong)m * 128 + tid] = sh_val[tid];
        out_idx[(ulong)m * 128 + tid] = sh_idx[tid];
    }
}

// Scale-Exact LoopCD rescoring over Top-128 candidates: z_tilde = (1+alpha)*z3 - alpha*z1 under p3 >= beta*max(p3)
// Bypass completely whenever any special control token (>= 200000) is plausible so structural
// chat/tool markers (<|message_model|>, <|content_text|>, <|content_invoke_tool_json|>, <|end_message|>)
// are never distorted or overridden by non-control tokens.
SG16 kernel void loopcd_rescore_sg16(
    global float* z3_val,
    global const float* z1_val,
    global int* cand_idx,
    float alpha,
    float beta,
    int M)
{
    local float sh_v[128];
    local int sh_i[128];
    local int has_ctrl;
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= M) return;
    if (tid == 0) has_ctrl = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int cid = cand_idx[(ulong)m * 128 + tid];
    float z3 = z3_val[(ulong)m * 128 + tid];
    float z1 = z1_val[(ulong)m * 128 + tid];
    float zmax = z3_val[(ulong)m * 128 + 0];
    float p_rel = exp(z3 - zmax); // p3_i / max(p3)
    if (cid >= 200000 && p_rel >= beta) atomic_or(&has_ctrl, 1);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (has_ctrl) return;
    sh_v[tid] = (p_rel >= beta) ? ((1.0f + alpha) * z3 - alpha * z1) : -1e30f;
    sh_i[tid] = cid;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = tid ^ stride;
            if (partner > tid) {
                bool asc = ((tid & size) == 0);
                float va = sh_v[tid], vb = sh_v[partner];
                int ia = sh_i[tid], ib = sh_i[partner];
                bool ab = (va > vb) || (va == vb && ia < ib);
                if (asc ? !ab : ab) {
                    sh_v[tid] = vb; sh_i[tid] = ib;
                    sh_v[partner] = va; sh_i[partner] = ia;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    z3_val[(ulong)m * 128 + tid] = sh_v[tid];
    cand_idx[(ulong)m * 128 + tid] = sh_i[tid];
}

#define DFLASH_NH 32
#define DFLASH_WINDOW 2048
#define DFLASH_BLOCK 8
#define DFLASH_KV_SLOTS (DFLASH_WINDOW + INK_VERIFY_MAX_ROWS)
#define DFLASH_CONV_GROUPS (INK_D / 16)
#define DFLASH_TOPK 16
#define DFLASH_LOGIT_CHUNK 4096

// Each work-item owns at most 16 input keys. Only the 16 lanes with
// the largest maxima can contribute to the final set of 256 candidates.
SG16 kernel void dflash_top16_sg16(
    global const float* logits,
    global ulong* partial,
    global float* out_val,
    global int* out_idx,
    int vocab,
    int merge)
{
    local ulong order[256];
    local ulong candidates[256];
    local uint count;
    int tid = (int)get_local_id(0);
    int row = (int)get_group_id(0);
    int part = (int)get_group_id(1);
    int parts = (vocab + DFLASH_LOGIT_CHUNK - 1) / DFLASH_LOGIT_CHUNK;
    int start = part * DFLASH_LOGIT_CHUNK;
    int limit = merge ? parts * DFLASH_TOPK : min(DFLASH_LOGIT_CHUNK, vocab - start);
    ulong keys[16];
    ulong hi = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int j = tid + 256 * i;
        ulong key = 0;
        if (j < limit) {
            if (merge) {
                key = partial[(ulong)row * parts * DFLASH_TOPK + j];
            } else {
                int token = start + j;
                uint ord = f32_to_ord_safe(logits[(ulong)row * vocab + token]);
                key = ((ulong)ord << 32) | (ulong)(0xffffffffu - (uint)token);
            }
        }
        keys[i] = key;
        hi = max(hi, key);
    }
    order[tid] = hi;
    if (tid == 0) count = 0;
    candidates[tid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = tid ^ stride;
            if (partner > tid) {
                ulong a = order[tid], b = order[partner];
                bool descending = (tid & size) == 0;
                order[tid] = descending ? max(a, b) : min(a, b);
                order[partner] = descending ? min(a, b) : max(a, b);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    ulong bound = order[DFLASH_TOPK - 1];
    if (hi >= bound) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ulong key = keys[i];
            if (key && key >= bound) candidates[atomic_inc(&count)] = key;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = tid ^ stride;
            if (partner > tid) {
                ulong a = candidates[tid], b = candidates[partner];
                bool descending = (tid & size) == 0;
                candidates[tid] = descending ? max(a, b) : min(a, b);
                candidates[partner] = descending ? min(a, b) : max(a, b);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (tid < DFLASH_TOPK) {
        ulong key = candidates[tid];
        if (merge) {
            uint token = 0xffffffffu - (uint)key;
            out_val[row * 128 + tid] = logits[(ulong)row * vocab + token];
            out_idx[row * 128 + tid] = token;
        } else {
            partial[((ulong)row * parts + part) * DFLASH_TOPK + tid] = key;
        }
    }
}

SG16 kernel void dflash_pack_taps_sg16(global const float* taps, global float* packed, int rows) {
    int j = (int)get_global_id(0);
    int row = (int)get_group_id(1);
    if (j >= 4 * INK_D) return;
    packed[(ulong)row * 4 * INK_D + j] = taps[((ulong)(j / INK_D) * rows + row) * INK_D + j % INK_D];
}

SG16 kernel void dflash_conv_sg16(
    global const float* x,
    global const float* coefficients,
    global const float* base,
    global float* out,
    int side)
{
    int col = (int)get_global_id(0);
    int row = (int)get_group_id(1);
    if (col >= INK_D) return;
    global const float* dyn = coefficients + (row * 4 + 2 * side) * DFLASH_CONV_GROUPS;
    global const float* weight = base + 2 * side * INK_D;
    int i = row * INK_D + col;
    int group = col / 16;
    float y = x[i] * (weight[col] + dyn[group]);
    if (row != 0) y += x[i - INK_D] * (weight[INK_D + col] + dyn[DFLASH_CONV_GROUPS + group]);
    out[i] = y;
}

SG16 kernel void dflash_ctx_kv_store_fp8_sg16(
    global const float* k_in,
    global const float* v_in,
    global const float* k_nw,
    global uchar* k_cache,
    global uchar* v_cache,
    global const StepState* st,
    float theta)
{
    local float sh[8];
    local float kn[128];
    int m = (int)get_group_id(0);
    int kh = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;
    int pos = st->positions[m];
    int kslot = (st->tree_active ? st->pos0 + m : pos) % DFLASH_KV_SLOTS;
    global const float* kp = k_in + ((ulong)m * INK_NKV + kh) * INK_HD;
    float kv = kp[tid];
    float inv = rsqrt(wg_sum16(kv * kv, sh) / (float)INK_HD + INK_RMS_EPS);
    kn[tid] = kv * inv * k_nw[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    ulong dst = ((ulong)kslot * INK_NKV + kh) * INK_HD;
    if (tid < 64) {
        float freq = 1.0f / pow(theta, (float)(2 * tid) / (float)INK_HD);
        float ang = (float)pos * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = kn[tid], x1 = kn[tid + 64];
        k_cache[dst + tid] = f32_to_e4m3(x0 * cs - x1 * sn);
        k_cache[dst + tid + 64] = f32_to_e4m3(x0 * sn + x1 * cs);
    }
    v_cache[dst + tid] = f32_to_e4m3(v_in[((ulong)m * INK_NKV + kh) * INK_HD + tid]);
}

SG16 kernel void dflash_qk_rope_sg16(
    global float* x_buf,
    global const float* nw,
    int NH,
    global const StepState* st,
    float theta)
{
    local float sh[8];
    local float xn[128];
    int b = (int)get_group_id(0);
    int hh = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int apos = st->pos0;
    global float* xp = x_buf + ((ulong)b * NH + hh) * INK_HD;
    float v = xp[tid];
    float inv = rsqrt(wg_sum16(v * v, sh) / (float)INK_HD + INK_RMS_EPS);
    xn[tid] = v * inv * nw[tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64) {
        float freq = 1.0f / pow(theta, (float)(2 * tid) / (float)INK_HD);
        float ang = (float)(apos + b) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = xn[tid], x1 = xn[tid + 64];
        xp[tid] = x0 * cs - x1 * sn;
        xp[tid + 64] = x0 * sn + x1 * cs;
    }
}

SG16 kernel void dflash_block_attn_fp8_sg16(
    global const float* q_buf,
    global const float* kd_buf,
    global const float* vd_buf,
    global const uchar* ctx_k_fp8,
    global const uchar* ctx_v_fp8,
    global float* out_buf,
    global const StepState* st)
{
    // One workgroup handles two query heads for the same KV head. Both
    // retain the original eight partitions and reduce them in the same order.
    local float sh_m[2][8], sh_l[2][8];
    local float sh_o[2][8][INK_HD];
    local float sh_lut[256];
    int row = (int)get_group_id(0);
    int h0 = (int)get_group_id(1) * 2;
    int kh = h0 / (DFLASH_NH / INK_NKV);
    int tid = (int)get_local_id(0);
    int apos = st->pos0;
    sh_lut[tid] = e4m3_to_f32((uint)tid);
    sh_lut[tid + 128] = e4m3_to_f32((uint)(tid + 128));
    barrier(CLK_LOCAL_MEM_FENCE);

    int sg = tid >> 4, lane = tid & 15;
    float qv[2][8], o_acc[2][8];
    float m_max[2] = {-1e30f, -1e30f}, l_sum[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        global const float* qp = q_buf + ((ulong)row * DFLASH_NH + h0 + h) * INK_HD + lane * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            qv[h][u] = qp[u] * 0.08838834764831845f;
            o_acc[h][u] = 0.0f;
        }
    }

    int c0 = min(apos, max(0, apos + row - DFLASH_WINDOW + 1));
    int n_ctx = apos - c0;
    int first_slot = c0 % DFLASH_KV_SLOTS;
    int total_k = n_ctx + DFLASH_BLOCK;
    for (int idx = sg; idx < total_k; idx += 8) {
        float kv[8], vv[8];
        if (idx < n_ctx) {
            int ks = first_slot + idx;
            if (ks >= DFLASH_KV_SLOTS) ks -= DFLASH_KV_SLOTS;
            ulong off = ((ulong)ks * INK_NKV + kh) * INK_HD + lane * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                kv[u] = sh_lut[ctx_k_fp8[off + u]];
                vv[u] = sh_lut[ctx_v_fp8[off + u]];
            }
        } else {
            int db = idx - n_ctx;
            ulong off = ((ulong)db * INK_NKV + kh) * INK_HD + lane * 8;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                kv[u] = kd_buf[off + u];
                vv[u] = vd_buf[off + u];
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) dot += qv[h][u] * kv[u];
            float sc = sub_group_reduce_add(dot);
            float mn = fmax(m_max[h], sc);
            float corr = exp(m_max[h] - mn);
            float p = exp(sc - mn);
            l_sum[h] = l_sum[h] * corr + p;
            m_max[h] = mn;
            #pragma unroll
            for (int u = 0; u < 8; ++u) o_acc[h][u] = o_acc[h][u] * corr + p * vv[u];
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (lane == 0) { sh_m[h][sg] = m_max[h]; sh_l[h][sg] = l_sum[h]; }
        #pragma unroll
        for (int u = 0; u < 8; ++u) sh_o[h][sg][lane * 8 + u] = o_acc[h][u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 2) {
        float gm = -1e30f;
        for (int part = 0; part < 8; ++part) gm = fmax(gm, sh_m[sg][part]);
        float gl = 0.0f, go[8] = {0,0,0,0,0,0,0,0};
        for (int part = 0; part < 8; ++part) {
            float w = exp(sh_m[sg][part] - gm);
            gl += sh_l[sg][part] * w;
            #pragma unroll
            for (int u = 0; u < 8; ++u) go[u] += sh_o[sg][part][lane * 8 + u] * w;
        }
        float il = 1.0f / gl;
        global float* op = out_buf + ((ulong)row * DFLASH_NH + h0 + sg) * INK_HD + lane * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) op[u] = go[u] * il;
    }
}

SG16 kernel void dflash_swiglu_sg16(global const float* gate, global const float* up, global float* out, int N) {
    int i = (int)get_global_id(0);
    if (i < N) { float g = gate[i]; out[i] = (g / (1.0f + exp(-g))) * up[i]; }
}

SG16 kernel void vit_ln_sg16(
    global const float* x_in,
    global const float* w,
    global const float* b,
    global float* y_out,
    int S,
    int H,
    float eps)
{
    local float sh[16];
    int s = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (s >= S) return;
    global const float* xp = x_in + (ulong)s * H;
    float sum = 0.0f;
    for (int d = tid; d < H; d += 256) sum += xp[d];
    float mu = wg_sum16(sum, sh) / (float)H;
    float vs = 0.0f;
    for (int d = tid; d < H; d += 256) { float t = xp[d] - mu; vs += t * t; }
    float inv = rsqrt(wg_sum16(vs, sh) / (float)H + eps);
    global float* yp = y_out + (ulong)s * H;
    for (int d = tid; d < H; d += 256) yp[d] = (xp[d] - mu) * inv * w[d] + b[d];
}

SG16 kernel void vit_bias_gelu_sg16(global float* x, global const float* bias, int total, int N, int do_gelu) {
    int i = (int)get_global_id(0);
    if (i >= total) return;
    float v = x[i] + ((bias != 0) ? bias[i % N] : 0.0f);
    if (do_gelu) v = 0.5f * v * (1.0f + erf(v * 0.7071067811865475f));
    x[i] = v;
}

SG16 kernel void vit_ls_add_sg16(global float* x, global const float* y, global const float* bias, global const float* gamma, int total, int H) {
    int i = (int)get_global_id(0);
    if (i >= total) return;
    int c = i % H;
    x[i] += (y[i] + bias[c]) * gamma[c];
}

SG16 kernel void vit_rope2d_sg16(global float* x, int S, int gw) {
    int s = (int)get_group_id(0);
    int hh = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (s <= 0 || s >= S || tid >= 32) return;
    int p = s - 1;
    float pos_h = (float)((p / gw) + 1);
    float pos_w = (float)((p % gw) + 1);
    global float* xp = x + ((ulong)s * 16 + hh) * 64;
    int half_ax = (tid < 16) ? 0 : 1;
    int i = tid & 15;
    float ang = (half_ax == 0 ? pos_w : pos_h) / pow(10000.0f, (float)(2 * i) / 32.0f);
    float cs = cos(ang), sn = sin(ang);
    int j = half_ax * 32 + 2 * i;
    float a = xp[j], b = xp[j + 1];
    xp[j] = a * cs - b * sn;
    xp[j + 1] = b * cs + a * sn;
}

SG16 kernel void vit_attn_sg16(
    global const float* q_dev,
    global const float* k_dev,
    global const float* v_dev,
    global float* ao_dev,
    int S)
{
    local float sh_m[8];
    local float sh_l[8];
    local float sh_o[8 * 64];
    int s = (int)get_group_id(0);
    int hh = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (s >= S) return;
    int sg = tid >> 4, lane = tid & 15;
    float qv[4], oa[4] = {0,0,0,0};
    global const float* qp = q_dev + ((ulong)s * 16 + hh) * 64 + lane * 4;
    for (int u = 0; u < 4; ++u) qv[u] = qp[u] * 0.125f;
    float mmx = -1e30f, ls = 0.0f;
    for (int k = sg; k < S; k += 8) {
        global const float* kp = k_dev + ((ulong)k * 16 + hh) * 64 + lane * 4;
        global const float* vp = v_dev + ((ulong)k * 16 + hh) * 64 + lane * 4;
        float dt = qv[0]*kp[0] + qv[1]*kp[1] + qv[2]*kp[2] + qv[3]*kp[3];
        float sc = sub_group_reduce_add(dt);
        float mn = fmax(mmx, sc);
        float c = exp(mmx - mn), p = exp(sc - mn);
        ls = ls * c + p; mmx = mn;
        for (int u = 0; u < 4; ++u) oa[u] = oa[u] * c + p * vp[u];
    }
    if (lane == 0) { sh_m[sg] = mmx; sh_l[sg] = ls; }
    for (int u = 0; u < 4; ++u) sh_o[sg * 64 + lane * 4 + u] = oa[u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float gm = -1e30f;
        for (int i = 0; i < 8; ++i) gm = fmax(gm, sh_m[i]);
        float gl = 0.0f, go[4] = {0,0,0,0};
        for (int i = 0; i < 8; ++i) {
            float w = exp(sh_m[i] - gm);
            gl += sh_l[i] * w;
            for (int u = 0; u < 4; ++u) go[u] += sh_o[i * 64 + lane * 4 + u] * w;
        }
        float il = 1.0f / gl;
        global float* op = ao_dev + ((ulong)s * 16 + hh) * 64 + lane * 4;
        for (int u = 0; u < 4; ++u) op[u] = go[u] * il;
    }
}

// 13. O(1) ShortConv4 Rollback + Vision Patchify/Merge + Prefill Converters
SG16 kernel void sconv4_restore_ring_sg16(
    global const float* ring_in,
    global float* hist_out,
    int ring_idx,
    int C)
{
    int i = (int)get_global_id(0);
    int total = 3 * C;
    if (i < total) hist_out[i] = ring_in[(ulong)ring_idx * (ulong)total + (ulong)i];
}

SG16 kernel void vit_patchify_sg16(
    global const float* rgb,
    global float* pix_out,
    int pad_w, int gw, int Np)
{
    int p = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (p >= Np) return;
    int py = p / gw, px = p % gw;
    global float* dst = pix_out + (ulong)p * 1200ul;
    for (int idx = tid; idx < 1200; idx += 256) {
        // GGUF v.patch_embd.weight dims are (20,20,3,1024) with dims[0] fastest:
        // flattened kernel index = c*400 + dy*20 + dx (channel-major, row-major
        // within each channel). A 3-byte-fastest HWC order mixes colours across
        // pixels and produces the "heavy RGB noise" failure on real screenshots.
        int c = idx / 400;
        int rem = idx - c * 400;
        int dy = rem / 20, dx = rem - dy * 20;
        dst[idx] = rgb[((ulong)(py * 20 + dy) * (ulong)pad_w + (ulong)(px * 20 + dx)) * 3ul + (ulong)c];
    }
}

SG16 kernel void vit_add_cls_pos_sg16(
    global const float* pemb,
    global const float* cls_w,
    global const float* cpos_w,
    global const float* pos_w,
    global float* x_out,
    int S, int gw, int gh)
{
    int s = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (s >= S) return;
    global float* dst = x_out + (ulong)s * 1024ul;
    if (s == 0) {
        for (int d = tid; d < 1024; d += 256) dst[d] = cls_w[d] + cpos_w[d];
        return;
    }
    int p = s - 1, py = p / gw, px = p % gw;
    float fy = ((float)py + 0.5f) * (32.0f / (float)gh) - 0.5f;
    float fx = ((float)px + 0.5f) * (32.0f / (float)gw) - 0.5f;
    int y0 = clamp((int)floor(fy), 0, 31), y1 = min(y0 + 1, 31);
    int x0 = clamp((int)floor(fx), 0, 31), x1 = min(x0 + 1, 31);
    float wy = clamp(fy - (float)y0, 0.0f, 1.0f), wx = clamp(fx - (float)x0, 0.0f, 1.0f);
    float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx), w11 = wy * wx;
    global const float* src = pemb + (ulong)p * 1024ul;
    for (int d = tid; d < 1024; d += 256) {
        float pe = w00 * pos_w[(y0 * 32 + x0) * 1024 + d] + w01 * pos_w[(y0 * 32 + x1) * 1024 + d]
                 + w10 * pos_w[(y1 * 32 + x0) * 1024 + d] + w11 * pos_w[(y1 * 32 + x1) * 1024 + d];
        dst[d] = src[d] + pe;
    }
}

SG16 kernel void vit_merge2x2_sg16(
    global const float* x_in,
    global float* mrg_out,
    int n_tokens, int gw)
{
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= n_tokens) return;
    int mw = gw / 2, my = m / mw, mx = m % mw;
    int s00 = 1 + (2 * my + 0) * gw + (2 * mx + 0);
    int s01 = 1 + (2 * my + 0) * gw + (2 * mx + 1);
    int s10 = 1 + (2 * my + 1) * gw + (2 * mx + 0);
    int s11 = 1 + (2 * my + 1) * gw + (2 * mx + 1);
    global float* dst = mrg_out + (ulong)m * 4096ul;
    for (int d = tid; d < 1024; d += 256) {
        dst[0 * 1024 + d] = x_in[(ulong)s00 * 1024ul + d];
        dst[1 * 1024 + d] = x_in[(ulong)s01 * 1024ul + d];
        dst[2 * 1024 + d] = x_in[(ulong)s10 * 1024ul + d];
        dst[3 * 1024 + d] = x_in[(ulong)s11 * 1024ul + d];
    }
}

SG16 kernel void f32_to_i8_row_sg16(
    global const float* src,
    global int* dst_i8,
    global float* scale_out,
    int M, int K)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= M) return;
    global const float* row = src + (ulong)m * (ulong)K;
    float am = 0.0f;
    for (int c = tid; c < K; c += 256) am = fmax(am, fabs(row[c]));
    int sg = tid >> 4, lane = tid & 15;
    float s16 = sub_group_reduce_max(am);
    if (lane == 0) sh[sg] = s16;
    barrier(CLK_LOCAL_MEM_FENCE);
    float gmax = (lane < 16) ? sh[lane] : 0.0f;
    gmax = sub_group_reduce_max(gmax);
    if (lane == 0) sh[0] = gmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = sh[0];
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) scale_out[m] = sc;
    int K4 = K >> 2;
    global int* out_r = dst_i8 + (ulong)m * (ulong)K4;
    for (int c4 = tid; c4 < K4; c4 += 256) {
        int c = c4 << 2;
        uchar b0 = (uchar)(char)clamp((int)rint(row[c + 0] * inv), -127, 127);
        uchar b1 = (uchar)(char)clamp((int)rint(row[c + 1] * inv), -127, 127);
        uchar b2 = (uchar)(char)clamp((int)rint(row[c + 2] * inv), -127, 127);
        uchar b3 = (uchar)(char)clamp((int)rint(row[c + 3] * inv), -127, 127);
        out_r[c4] = (int)((uint)b0 | ((uint)b1 << 8) | ((uint)b2 << 16) | ((uint)b3 << 24));
    }
}

SG16 kernel void f32_to_f16_buf_sg16(global const float* src, global half* dst, int N) {
    int i = (int)get_global_id(0);
    if (i < N) dst[i] = (half)src[i];
}

SG16 kernel void unpack_fp8_kv_to_f16_sg16(
    global const uchar* swa_kv_ring,
    global const StepState* st,
    global half* k_f16_out,
    global half* v_f16_out,
    int is_swa, int global_idx, int k_start, int k_len,
    global const uchar* staged_kv)
{
    local float sh_lut[256];
    int tid = (int)get_local_id(0);
    sh_lut[tid] = e4m3_to_f32((uint)tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    int ki = (int)get_group_id(0);
    if (ki >= k_len) return;
    int pos = k_start + ki;
    if (is_swa && pos < st->pos0 - 1023) {
        for (int idx = tid; idx < 1024; idx += 256) {
            k_f16_out[(ulong)ki * 1024ul + (ulong)idx] = (half)0.0f;
            v_f16_out[(ulong)ki * 1024ul + (ulong)idx] = (half)0.0f;
        }
        return;
    }
    int tpp = st->kv_tokens_per_page;
    global const uchar* tok_base = is_swa
        ? swa_token(swa_kv_ring, staged_kv, st->pos0, pos)
        : ((global const uchar*)(st->kv_page_ptrs[global_idx][pos / tpp]) + (ulong)(pos % tpp) * 2176ul);
    for (int idx = tid; idx < 1024; idx += 256) {
        int kh = idx >> 7;
        int d = idx & 127;
        int blk = d >> 5;
        int sub = d & 31;
        global const uchar* kb = tok_base + (ulong)kh * 136ul + (ulong)blk * 34ul;
        global const uchar* vb = tok_base + 1088ul + (ulong)kh * 136ul + (ulong)blk * 34ul;
        float ks = (float)as_half(*((global const ushort*)kb));
        float vs = (float)as_half(*((global const ushort*)vb));
        k_f16_out[(ulong)ki * 1024ul + (ulong)idx] = (half)(sh_lut[kb[2 + sub]] * ks);
        v_f16_out[(ulong)ki * 1024ul + (ulong)idx] = (half)(sh_lut[vb[2 + sub]] * vs);
    }
}

/// Conditional pass-1 snapshot inside OOO Torque graphs (`if (st->loopcd_active)` copy `src -> dst`).
SG16 kernel void loopcd_snap_sg16(
    global const float* src, global float* dst, global const StepState* st, int N)
{
    if (!st->loopcd_active) return;
    int i = (int)get_global_id(0);
    if (i < N) dst[i] = src[i];
}

// ===================== WHT-KV4 + WHT-2bit-Sketch + Centroids + L17-Coda =====================
// Ported from Eriskii/erisinky (GPL-3.0-or-later) and adapted for Intel Xe2 SG16.
// Global KV per-token layout (GLOBAL_KV_TOK_BYTES = 1056 B, 16-byte aligned!):
//   [   0 ..  511]: K_nibbles[8][16 uint32]  (512 B: 8 KV heads x 128 4-bit symmetric [-7..+7]+8)
//   [ 512 .. 1023]: V_nibbles[8][16 uint32]  (512 B: 8 KV heads x 128 4-bit symmetric [-7..+7]+8)
//   [1024 .. 1039]: K_scales[8] (ushort fp16, 16 B)
//   [1040 .. 1055]: V_scales[8] (ushort fp16, 16 B)
#define GLOBAL_KV_TOK_BYTES 1056ul
#include "wht6.cl"
#define WHT_PAGE_TOKS 64
#define WHT_MAX_PAGES 3125
#define WHT_MASK_WORDS 100
#define WHT_NKV 8
#define WHT_HD 128
#define WHT_NSUB 8
#define WHT6_SPARSE_THRESHOLD 18432

constant float LM2_VAL[4] = {
    -1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f
};

typedef struct __attribute__((aligned(16))) {
    uint k_sk[8][8];   // 256 B: 8 sub-blocks (8 tok each) x 32 B WHT-2bit Lloyd-Max sketches
    uint k_mean4[16];  //  64 B: page K mean centroid (WHT-4bit symmetric, 8 nibbles/uint32)
    uint v_mean4[16];  //  64 B: page V mean centroid (WHT-4bit symmetric, 8 nibbles/uint32)
    ushort sc_sk[8];   //  16 B: FP16 RMS scales for the 8 sub-block sketches
    ushort sc_kmean;   //   2 B: FP16 max/7 scale for k_mean4
    ushort sc_vmean;   //   2 B: FP16 max/7 scale for v_mean4
    uint count;        //   4 B: active token count in page (<= 64)
    uint pad0;         //   4 B
    uint pad1;         //   4 B
} KvPageWht2;          // 416 bytes exact!

// A. Compute per-head clipped key DC mean [8][8][128] FP16 from first n_cal tokens at pos0 == 0.
// Grid: (INK_NKV, 1, 1), Local: 128 (1 dim per thread).
SG16 kernel void compute_k_dc_mean_sg16(
    global const float* k_in,
    global ushort* k_dc_mean,
    int global_idx,
    int n_cal)
{
    local float sh[8];
    int kh = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    float acc = 0.0f;
    for (int t = 0; t < n_cal; ++t) {
        float kv = k_in[((ulong)t * INK_NKV + kh) * INK_HD + tid];
        float kss = wg_sum16(kv * kv, sh);
        float kfac = fmin(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));
        acc += kv * kfac;
    }
    float mu = acc / (float)(n_cal > 0 ? n_cal : 1);
    k_dc_mean[((ulong)global_idx * INK_NKV + kh) * INK_HD + tid] = as_ushort((half)mu);
}

// B. Global-layer Q/R L2 Clip + Log-Position Tau + Sink-Exact DC Bias + Orthogonal WHT-128(D * q).
// Grid: (m, INK_NH, 1), Local: 128.
SG16 kernel void qr_clip_tau_wht_sg16(
    global float* q_buf,
    global const float* q_scale,
    global float* r_buf,
    global const float* r_scale,
    global float* sinks_buf,
    global const ushort* k_dc_mean,
    global const StepState* st,
    int global_idx)
{
    local float sh[8];
    local float wht_sh[128];
    int m = (int)get_group_id(0);
    int h = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (m >= st->m) return;

    int pos = st->positions[m];
    float r_pos = (float)(pos + 1) * (1.0f / 8192.0f);
    float tau = 1.0f + 0.1f * log(fmax(1.0f, r_pos));

    global float* qp = q_buf + ((ulong)m * INK_NH + h) * INK_HD;
    float qv = qp[tid] * q_scale[h * INK_HD + tid];
    float qss = wg_sum16(qv * qv, sh);
    float qfac = fmin(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau;
    float qf = qv * qfac;

    int kh = h / 3;
    if (st->use_dc_mean != 0) {
        float mu = (float)as_half(k_dc_mean[((ulong)global_idx * INK_NKV + kh) * INK_HD + tid]);
        float dc_dot = wg_sum16(qf * mu, sh) * 0.08838834764831845f;
        if (tid == 0) sinks_buf[(ulong)m * INK_NH + h] -= dc_dot;
    }

    float sign = rademacher_sign((uint)global_idx, (uint)kh, (uint)tid);
    qp[tid] = wht128_wg128(sign * qf, tid, wht_sh);

    float rv = 0.0f;
    if (tid < 16) rv = r_buf[((ulong)m * INK_NH + h) * INK_DREL + tid] * r_scale[h * INK_DREL + tid];
    float rss = sub_group_reduce_add(rv * rv);
    if (tid < 16) {
        float rfac = fmin(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau;
        r_buf[((ulong)m * INK_NH + h) * INK_DREL + tid] = rv * rfac;
    }
}

// C. Global-layer DC-Centered Orthogonal WHT-KV4 Paged Store (1056 B/tok -> 15,887 tok/page!).
// Grid: (m, INK_NKV, 1), Local: 128.
inline __attribute__((always_inline)) float2 kv_store_wht_paged(
    global const float* k_in,
    global const float* v_in,
    global const ushort* k_dc_mean,
    global const StepState* st,
    int global_idx, int m, int kh,
    bool wht6,
    local float* sh, local float* wht_sh)
{
    int tid = (int)get_local_id(0);

    float kv = k_in[((ulong)m * INK_NKV + kh) * INK_HD + tid];
    float kss = wg_sum16(kv * kv, sh);
    float kfac = fmin(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f));
    float kn = kv * kfac;
    if (st->use_dc_mean != 0) {
        kn -= (float)as_half(k_dc_mean[((ulong)global_idx * INK_NKV + kh) * INK_HD + tid]);
    }

    float vv = v_in[((ulong)m * INK_NKV + kh) * INK_HD + tid];
    float vss = wg_sum16(vv * vv, sh);
    float vfac = rsqrt(vss / (float)INK_HD + INK_RMS_EPS);
    float vn = vv * vfac;

    float sign = rademacher_sign((uint)global_idx, (uint)kh, (uint)tid);
    float kr = wht128_wg128(sign * kn, tid, wht_sh);
    float vr = wht128_wg128(sign * vn, tid, wht_sh);

    float kamax = wg_max16(fabs(kr), sh);
    float vamax = wg_max16(fabs(vr), sh);
    ushort ksc_u = as_ushort((half)fmax(kamax / (wht6 ? 1.0f : 7.0f), 1e-7f));
    ushort vsc_u = as_ushort((half)fmax(vamax / (wht6 ? 1.0f : 7.0f), 1e-7f));
    float ksc = (float)as_half(ksc_u);
    float vsc = (float)as_half(vsc_u);

    uint qk = wht6 ? wht6_code(kr, ksc) : (uint)(clamp((int)rint(kr / ksc), -7, 7) + 8);
    uint qv = wht6 ? wht6_code(vr, vsc) : (uint)(clamp((int)rint(vr / vsc), -7, 7) + 8);
    uint wk = (qk & 15u) << ((tid & 7) * 4);
    uint wv = (qv & 15u) << ((tid & 7) * 4);
    wk |= intel_sub_group_shuffle_xor(wk, 1);
    wk |= intel_sub_group_shuffle_xor(wk, 2);
    wk |= intel_sub_group_shuffle_xor(wk, 4);
    wv |= intel_sub_group_shuffle_xor(wv, 1);
    wv |= intel_sub_group_shuffle_xor(wv, 2);
    wv |= intel_sub_group_shuffle_xor(wv, 4);

    uint hk = (qk >> 4) << ((tid & 7) * 2);
    uint hv = (qv >> 4) << ((tid & 7) * 2);
    if (wht6) {
        hk |= intel_sub_group_shuffle_xor(hk, 1);
        hk |= intel_sub_group_shuffle_xor(hk, 2);
        hk |= intel_sub_group_shuffle_xor(hk, 4);
        hv |= intel_sub_group_shuffle_xor(hv, 1);
        hv |= intel_sub_group_shuffle_xor(hv, 2);
        hv |= intel_sub_group_shuffle_xor(hv, 4);
    }

    int pos = st->tree_active ? st->pos0 + m : st->positions[m];
    int tpp = st->kv_tokens_per_page;
    int pg = pos / tpp;
    int off = pos - pg * tpp;
    global uchar* tok_base = (global uchar*)(st->kv_page_ptrs[global_idx][pg]) + (ulong)off * (wht6 ? WHT6_TOKEN_BYTES : GLOBAL_KV_TOK_BYTES);
    global uint* k_dst = (global uint*)(tok_base + (ulong)kh * (wht6 ? WHT6_ROW_BYTES : 64ul));
    global uint* v_dst = (global uint*)(tok_base + (wht6 ? WHT6_V_OFFSET : 512ul) + (ulong)kh * (wht6 ? WHT6_ROW_BYTES : 64ul));
    if ((tid & 7) == 0) {
        k_dst[tid >> 3] = wk;
        v_dst[tid >> 3] = wv;
        if (wht6) {
            ((global ushort*)(k_dst + 16))[tid >> 3] = (ushort)hk;
            ((global ushort*)(v_dst + 16))[tid >> 3] = (ushort)hv;
        }
    }
    if (tid == 0) {
        ((global ushort*)(tok_base + (wht6 ? WHT6_K_SCALE_OFFSET : 1024ul)))[kh] = ksc_u;
        ((global ushort*)(tok_base + (wht6 ? WHT6_V_SCALE_OFFSET : 1040ul)))[kh] = vsc_u;
    }
    return wht6 ? (float2)(wht6_level(qk) * ksc, wht6_level(qv) * vsc) : (float2)(0.0f);
}

SG16 kernel void kv_store_wht4_paged_sg16(
    global const float* k_in,
    global const float* v_in,
    global const ushort* k_dc_mean,
    global const StepState* st,
    int global_idx)
{
    local float sh[8];
    local float wht_sh[128];
    int row = (int)get_group_id(0);
    if (row < st->m) kv_store_wht_paged(k_in, v_in, k_dc_mean, st, global_idx, row, (int)get_group_id(1), false, sh, wht_sh);
}

SG16 kernel void kv_store_wht6_paged_sg16(
    global const float* k_in,
    global const float* v_in,
    global const ushort* k_dc_mean,
    global const StepState* st,
    int global_idx)
{
    local float sh[8];
    local float wht_sh[128];
    int row = (int)get_group_id(0);
    if (row < st->m) kv_store_wht_paged(k_in, v_in, k_dc_mean, st, global_idx, row, (int)get_group_id(1), true, sh, wht_sh);
}

// D. Dense WHT-KV4 Batched Decode Attention (M=1..12 + tree verify; 2x less VRAM bandwidth than FP8!).
// Always writes WHT-domain partials [m, NH, n_parts, HD+2]; merged + inverse-WHT'd by relpos_gqa_merge_decode_wht.
inline __attribute__((always_inline)) void relpos_gqa_wht_decode(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const StepState* st,
    int global_idx,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials,
    int row_stride,
    int n_parts,
    bool wht6,
    local uint (*k_slm)[16], local uint (*v_slm)[16],
    local ushort (*kh_slm)[16], local ushort (*vh_slm)[16],
    local float* ksc_slm, local float* vsc_slm, local int* lo_slm, local int* hi_slm)
{

    int kv_head = (int)get_group_id(0);
    ulong head_offset = (ulong)kv_head * (wht6 ? WHT6_ROW_BYTES : 64ul);
    ulong value_offset = wht6 ? WHT6_V_OFFSET : 512ul;
    ulong k_scale_offset = wht6 ? WHT6_K_SCALE_OFFSET : 1024ul;
    ulong v_scale_offset = wht6 ? WHT6_V_SCALE_OFFSET : 1040ul;
    int wg_part = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int sg = tid >> 4;
    int lane = tid & 15;
    int b_idx = lane * 8;
    int slices = nsg / row_stride;
    int local_slice = sg / row_stride;
    int row = sg % row_stride + (int)get_group_id(2) * 8;
    int part = wg_part * slices + local_slice;
    int parts = n_parts;
    int m_rows = st->m;
    bool packed = slices > 1;
    bool active = (row < m_rows) && (part < parts);
    bool tree_mode = st->tree_active != 0;
    const float scale = 0.08838834764831845f;

    float q[3][8], o[3][8], mi[3], li[3], rl[3], fb[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        for (int u = 0; u < 8; ++u) { q[h][u] = 0.0f; o[h][u] = 0.0f; }
        mi[h] = -1e30f; li[h] = 0.0f; fb[h] = 0.0f; rl[h] = 0.0f;
        if (active) {
            int head = kv_head * 3 + h;
            global const float* qp = q_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
            for (int u = 0; u < 8; ++u) q[h][u] = qp[u] * scale;
            if (part == 0) { mi[h] = sinks_buf[row * INK_NH + head]; li[h] = 1.0f; }
            rl[h] = r_buf[((ulong)row * INK_NH + (ulong)head) * INK_DREL + lane];
            int qpos = st->positions[row];
            if (qpos >= rel_extent) {
                fb[h] = sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)rel_extent * 16 + lane]);
            }
        }
    }

    int qpos_s = active ? st->positions[row] : 0;
    int ke = qpos_s + 1;
    int plen = ((ke + parts * 16 - 1) / (parts * 16)) * 16;
    int a = part * plen;
    int b = min(ke, a + plen);
    int tpp = st->kv_tokens_per_page;
    global const ulong* global_pages = staged_kv != 0 ? (global const ulong*)staged_kv : st->kv_page_ptrs[global_idx];

    if (packed) {
        if (active) {
            for (int tt = a; tt < b; ++tt) {
                int storage_pos = tt;
                if (tree_mode) {
                    uint ancestors = st->tree_masks[row];
                    if (ancestors != 0 && tt >= st->pos0) {
                        for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                        storage_pos = st->pos0 + first_tree_row(ancestors);
                    }
                }
                int pg = storage_pos / tpp;
                int off = storage_pos - pg * tpp;
                global const uchar* tok = (global const uchar*)global_pages[pg] + (ulong)off * (wht6 ? WHT6_TOKEN_BYTES : GLOBAL_KV_TOK_BYTES);
                uint kw = ((global const uint*)(tok + head_offset))[lane];
                uint vw = ((global const uint*)(tok + value_offset + head_offset))[lane];
                float ksc = (float)as_half(((global const ushort*)(tok + k_scale_offset))[kv_head]);
                float vsc = (float)as_half(((global const ushort*)(tok + v_scale_offset))[kv_head]);
                uint khi = wht6 ? wht6_high(tok + head_offset, lane) : 0;
                uint vhi = wht6 ? wht6_high(tok + value_offset + head_offset, lane) : 0;
                float kf[8], vf[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    kf[u] = (wht6 ? wht6_unpack(kw, khi, u) : (float)((int)((kw >> (u * 4)) & 0xFu) - 8)) * ksc;
                    vf[u] = wht6 ? wht6_unpack(vw, vhi, u) : (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                }
                int dist = min(qpos_s - tt, rel_extent);
                bool use_far = (qpos_s >= rel_extent && dist == rel_extent);
                float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                    float sc = sub_group_reduce_add(dot);
                    sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                    float mn = fmax(mi[h], sc);
                    float corr = native_exp(mi[h] - mn);
                    float p = native_exp(sc - mn);
                    li[h] = li[h] * corr + p;
                    mi[h] = mn;
                    float pvs = p * vsc;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                }
            }
        }
    } else {
        if (tid < 8) { lo_slm[tid] = 0x3fffffff; hi_slm[tid] = 0; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && a < b) {
            lo_slm[sg] = a & ~7;
            hi_slm[sg] = b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int k_lo = lo_slm[0], k_hi = hi_slm[0];
        for (int j = 1; j < 8; ++j) { k_lo = min(k_lo, lo_slm[j]); k_hi = max(k_hi, hi_slm[j]); }
        if (k_lo >= k_hi) k_lo = k_hi;

        for (int t_base = k_lo; t_base < k_hi; t_base += 8) {
            bool tile_shared = !tree_mode || (t_base + 7 < st->pos0);
            if (tile_shared) {
                int t = t_base + sg;
                global const uchar* tok = (t < k_hi)
                    ? ((global const uchar*)global_pages[t / tpp] + (ulong)(t % tpp) * (wht6 ? WHT6_TOKEN_BYTES : GLOBAL_KV_TOK_BYTES))
                    : (global const uchar*)global_pages[0];
                k_slm[sg][lane] = ((global const uint*)(tok + head_offset))[lane];
                v_slm[sg][lane] = ((global const uint*)(tok + value_offset + head_offset))[lane];
                if (wht6) {
                    kh_slm[sg][lane] = wht6_high(tok + head_offset, lane);
                    vh_slm[sg][lane] = wht6_high(tok + value_offset + head_offset, lane);
                }
                if (lane == 0) {
                    ksc_slm[sg] = (float)as_half(((global const ushort*)(tok + k_scale_offset))[kv_head]);
                    vsc_slm[sg] = (float)as_half(((global const ushort*)(tok + v_scale_offset))[kv_head]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (active) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tt = t_base + j;
                    if (tt < a || tt >= b) continue;
                    uint kw, vw, khi = 0, vhi = 0;
                    float ksc, vsc;
                    if (tile_shared) {
                        kw = k_slm[j][lane];
                        vw = v_slm[j][lane];
                        if (wht6) {
                            khi = kh_slm[j][lane];
                            vhi = vh_slm[j][lane];
                        }
                        ksc = ksc_slm[j];
                        vsc = vsc_slm[j];
                    } else {
                        int storage_pos = tt;
                        uint ancestors = st->tree_masks[row];
                        if (ancestors != 0 && tt >= st->pos0) {
                            for (int depth = 0; depth < tt - st->pos0; ++depth) ancestors &= ancestors - 1u;
                            storage_pos = st->pos0 + first_tree_row(ancestors);
                        }
                        global const uchar* tok = (global const uchar*)global_pages[storage_pos / tpp] + (ulong)(storage_pos % tpp) * (wht6 ? WHT6_TOKEN_BYTES : GLOBAL_KV_TOK_BYTES);
                        kw = ((global const uint*)(tok + head_offset))[lane];
                        vw = ((global const uint*)(tok + value_offset + head_offset))[lane];
                        ksc = (float)as_half(((global const ushort*)(tok + k_scale_offset))[kv_head]);
                        vsc = (float)as_half(((global const ushort*)(tok + v_scale_offset))[kv_head]);
                        if (wht6) {
                            khi = wht6_high(tok + head_offset, lane);
                            vhi = wht6_high(tok + value_offset + head_offset, lane);
                        }
                    }
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kf[u] = (wht6 ? wht6_unpack(kw, khi, u) : (float)((int)((kw >> (u * 4)) & 0xFu) - 8)) * ksc;
                        vf[u] = wht6 ? wht6_unpack(vw, vhi, u) : (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                    }
                    int dist = min(qpos_s - tt, rel_extent);
                    bool use_far = (qpos_s >= rel_extent && dist == rel_extent);
                    float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                        float sc = sub_group_reduce_add(dot);
                        sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                        float mn = fmax(mi[h], sc);
                        float corr = native_exp(mi[h] - mn);
                        float p = native_exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * vsc;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                    }
                }
            }
            if (tile_shared) barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv_head * 3 + h;
            ulong idx = (((ulong)row * INK_NH + (ulong)head) * (ulong)parts + (ulong)part) * (INK_HD + 2);
            if (lane == 0) { partials[idx + INK_HD] = mi[h]; partials[idx + INK_HD + 1] = li[h]; }
            for (int u = 0; u < 8; ++u) partials[idx + b_idx + u] = o[h][u];
        }
    }
}

SG16 kernel void relpos_gqa_wht4_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const StepState* st,
    int global_idx,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials,
    int row_stride,
    int n_parts)
{
    local uint k_slm[8][16];
    local uint v_slm[8][16];
    local ushort kh_slm[8][16], vh_slm[8][16];
    local float ksc_slm[8];
    local float vsc_slm[8];
    local int lo_slm[8], hi_slm[8];
    relpos_gqa_wht_decode(q_buf, r_buf, rel_proj_pad, sinks_buf, st, global_idx,
        rel_extent, staged_kv, partials, row_stride, n_parts, false, k_slm, v_slm, kh_slm, vh_slm, ksc_slm, vsc_slm, lo_slm, hi_slm);
}

SG16 kernel void relpos_gqa_wht6_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const StepState* st,
    int global_idx,
    int rel_extent,
    global const uchar* staged_kv,
    global float* partials,
    int row_stride,
    int n_parts)
{
    local uint k_slm[8][16];
    local uint v_slm[8][16];
    local ushort kh_slm[8][16], vh_slm[8][16];
    local float ksc_slm[8];
    local float vsc_slm[8];
    local int lo_slm[8], hi_slm[8];
    relpos_gqa_wht_decode(q_buf, r_buf, rel_proj_pad, sinks_buf, st, global_idx,
        rel_extent, staged_kv, partials, row_stride, n_parts, true, k_slm, v_slm, kh_slm, vh_slm, ksc_slm, vsc_slm, lo_slm, hi_slm);
}

// E. Merge Global WHT-domain partitions (1..64) + SINGLE Exact Inverse WHT-128 + Rademacher D + Sigmoid Gate!
// Grid: (m, INK_NH, 1), Local: 128.
SG16 kernel void relpos_gqa_merge_decode_wht(
    global const float* partials,
    global const float* gate_buf,
    global float* out,
    int parts,
    int global_idx)
{
    int m = (int)get_group_id(0);
    int head = (int)get_group_id(1);
    int d = (int)get_local_id(0);
    size_t query = (size_t)m * INK_NH + (size_t)head;
    global const float* src = partials + query * parts * (INK_HD + 2);
    local float scale[64];
    local float wht_sh[128];
    const int n_parts = min(parts, 64);

    if (d == 0) {
        float hi = -1e30f;
        for (int part = 0; part < n_parts; ++part)
            hi = fmax(hi, src[part * (INK_HD + 2) + INK_HD]);
        float denom = 0.0f;
        for (int part = 0; part < n_parts; ++part) {
            int off = part * (INK_HD + 2) + INK_HD;
            scale[part] = exp(src[off] - hi);
            denom += scale[part] * src[off + 1];
        }
        if (denom > 0.0f) for (int part = 0; part < n_parts; ++part) scale[part] /= denom;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float sum = 0.0f;
    for (int part = 0; part < n_parts; ++part)
        sum += scale[part] * src[part * (INK_HD + 2) + d];

    int kh = head / 3;
    float o_unrot = rademacher_sign((uint)global_idx, (uint)kh, (uint)d) * wht128_wg128(sum, d, wht_sh);
    size_t i = query * INK_HD + (size_t)d;
    out[i] = o_unrot / (1.0f + exp(-gate_buf[i]));
}

// Dense KV6 split-K merge. Weights are shared by subgroup shuffle, and the
// inverse transform stays in registers using the same butterflies as prefill.
SG16 kernel void relpos_gqa_merge_decode_wht6(
    global const float* partials,
    global const float* gate_buf,
    global float* out,
    int parts,
    int global_idx)
{
    int row = (int)get_group_id(0);
    int head = (int)get_group_id(1);
    int lane = (int)get_local_id(0);
    ulong query = (ulong)row * INK_NH + head;
    global const float* src = partials + query * parts * (INK_HD + 2);

    float hi = -1e30f;
    for (int p = lane; p < parts; p += 16) hi = fmax(hi, src[p * (INK_HD + 2) + INK_HD]);
    hi = sub_group_reduce_max(hi);
    float denom = 0.0f;
    for (int p = 0; p < parts; ++p) {
        int base = p * (INK_HD + 2) + INK_HD;
        denom += exp(src[base] - hi) * src[base + 1];
    }

    float sum[8] = {0,0,0,0,0,0,0,0};
    for (int block = 0; block < parts; block += 16) {
        int p = block + lane;
        float weight = 0.0f;
        if (p < parts && denom > 0.0f)
            weight = exp(src[p * (INK_HD + 2) + INK_HD] - hi) / denom;
        for (int j = 0; j < min(16, parts - block); ++j) {
            float w = intel_sub_group_shuffle(weight, j);
            global const float* row_src = src + (block + j) * (INK_HD + 2) + lane;
            #pragma unroll
            for (int d = 0; d < 8; ++d) sum[d] += w * row_src[d * 16];
        }
    }
    wht128_sg16_reg8(sum, lane);
    int kh = head / 3;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        int dim = d * 16 + lane;
        ulong idx = query * INK_HD + dim;
        float value = sum[d] * rademacher_sign((uint)global_idx, (uint)kh, (uint)dim);
        out[idx] = value / (1.0f + exp(-gate_buf[idx]));
    }
}

inline void write_wht2_sketch(global KvPageWht2* dst, int sb, int tid, float sb_mean, local float* sh)
{
    float tot_ss = wg_sum16(sb_mean * sb_mean, sh);
    float rms = fmax(sqrt(tot_ss * (1.0f / 128.0f)), 1e-7f);
    float u = sb_mean / rms;
    uint q = (u >= -0.9815988f ? 1u : 0u) + (u >= 0.0f ? 1u : 0u) + (u >= 0.9815988f ? 1u : 0u);
    uint w = q << ((tid & 15) * 2);
    w |= intel_sub_group_shuffle_xor(w, 1);
    w |= intel_sub_group_shuffle_xor(w, 2);
    w |= intel_sub_group_shuffle_xor(w, 4);
    w |= intel_sub_group_shuffle_xor(w, 8);
    if ((tid & 15) == 0) dst->k_sk[sb][tid >> 4] = w;
    if (tid == 0) dst->sc_sk[sb] = as_ushort((half)rms);
}

inline void clear_wht2_sketch(global KvPageWht2* dst, int sb, int tid)
{
    if ((tid & 15) == 0) dst->k_sk[sb][tid >> 4] = 0u;
    if (tid == 0) dst->sc_sk[sb] = 0;
}

inline void write_wht2_centroids(global KvPageWht2* dst, int tid, float ksum, float vsum, int eff_cnt, local float* sh)
{
    float inv_c = 1.0f / (float)eff_cnt;
    float kmean = ksum * inv_c;
    float vmean = vsum * inv_c;

    float sc_km = fmax(wg_max16(fabs(kmean), sh) / 7.0f, 1e-7f);
    float sc_vm = fmax(wg_max16(fabs(vmean), sh) / 7.0f, 1e-7f);
    ushort sc_km_u = as_ushort((half)sc_km);
    ushort sc_vm_u = as_ushort((half)sc_vm);
    float skf = (float)as_half(sc_km_u);
    float svf = (float)as_half(sc_vm_u);

    uint qkm = (uint)(clamp((int)rint(kmean / skf), -7, 7) + 8);
    uint qvm = (uint)(clamp((int)rint(vmean / svf), -7, 7) + 8);
    uint wkm = qkm << ((tid & 7) * 4);
    uint wvm = qvm << ((tid & 7) * 4);
    wkm |= intel_sub_group_shuffle_xor(wkm, 1);
    wkm |= intel_sub_group_shuffle_xor(wkm, 2);
    wkm |= intel_sub_group_shuffle_xor(wkm, 4);
    wvm |= intel_sub_group_shuffle_xor(wvm, 1);
    wvm |= intel_sub_group_shuffle_xor(wvm, 2);
    wvm |= intel_sub_group_shuffle_xor(wvm, 4);
    if ((tid & 7) == 0) {
        dst->k_mean4[tid >> 3] = wkm;
        dst->v_mean4[tid >> 3] = wvm;
    }
    if (tid == 0) {
        dst->sc_kmean = sc_km_u;
        dst->sc_vmean = sc_vm_u;
        dst->count = (uint)eff_cnt;
        dst->pad0 = 0u;
        dst->pad1 = 0u;
    }
}

// Fused producer for XMX prefill. The consumer must launch after the producer:
// any attention workgroup can read the newly written KV rows. Only an unaligned
// leading page reads earlier KV. New rows contribute from their quantized codes.
SG16 kernel void kv_store_summarize_wht6_prefill_sg16(
    global const float* k_in,
    global const float* v_in,
    global const ushort* k_dc_mean,
    global const StepState* st,
    int global_idx,
    global KvPageWht2* sums)
{
    local float sh[8];
    local float wht_sh[128];
    int tid = (int)get_local_id(0);
    int kv = (int)get_group_id(1);
    int page = st->pos0 / WHT_PAGE_TOKS + (int)get_group_id(0);
    int lo = page * WHT_PAGE_TOKS;
    int hi = min(lo + WHT_PAGE_TOKS, st->pos0 + st->m);
    int tpp = st->kv_tokens_per_page;
    global KvPageWht2* dst = sums + ((ulong)global_idx * WHT_MAX_PAGES + page) * WHT_NKV + kv;

    float ks = 0.0f, vs = 0.0f;
    for (int sb = 0; sb < WHT_NSUB; ++sb) {
        int begin = lo + sb * (WHT_PAGE_TOKS / WHT_NSUB);
        int end = min(begin + WHT_PAGE_TOKS / WHT_NSUB, hi);
        float sub_k = 0.0f;
        #pragma unroll 1
        for (int t = begin; t < end; ++t) {
            float2 value;
            if (t >= st->pos0) {
                value = kv_store_wht_paged(k_in, v_in, k_dc_mean, st, global_idx, t - st->pos0, kv, true, sh, wht_sh);
            } else {
                global const uchar* token = (global const uchar*)st->kv_page_ptrs[global_idx][t / tpp] + (ulong)(t % tpp) * WHT6_TOKEN_BYTES;
                global const uchar* k = token + (ulong)kv * WHT6_ROW_BYTES;
                global const uchar* v = k + WHT6_V_OFFSET;
                float ksc = (float)as_half(((global const ushort*)(token + WHT6_K_SCALE_OFFSET))[kv]);
                float vsc = (float)as_half(((global const ushort*)(token + WHT6_V_SCALE_OFFSET))[kv]);
                value = (float2)(
                    wht6_unpack(((global const uint*)k)[tid >> 3], wht6_high(k, tid >> 3), tid & 7) * ksc,
                    wht6_unpack(((global const uint*)v)[tid >> 3], wht6_high(v, tid >> 3), tid & 7) * vsc);
            }
            sub_k += value.x;
            vs += value.y;
        }
        if (end > begin) {
            ks += sub_k;
            write_wht2_sketch(dst, sb, tid, sub_k / (float)(end - begin), sh);
        } else {
            clear_wht2_sketch(dst, sb, tid);
        }
    }
    write_wht2_centroids(dst, tid, ks, vs, hi - lo, sh);
}

// F. Build compact KvPageWht2 (416 B) summaries for dirty 64-token pages from WHT-KV4 storage.
// Grid: (INK_NKV, count, 1), Local: 128 (1 dim per thread).
SG16 kernel void wht2_summarize_pages_sg16(
    global const StepState* st,
    global KvPageWht2* sum_buf,
    int global_idx,
    int static_total,
    int tpp,
    int dirty_start,
    int wht6)
{
    local float sh[8];
    const ulong token_bytes = wht6 ? WHT6_TOKEN_BYTES : GLOBAL_KV_TOK_BYTES;
    const ulong head = (ulong)get_group_id(0) * (wht6 ? WHT6_ROW_BYTES : 64ul);
    int kv = (int)get_group_id(0);
    int dyn_total = st->pos0 + st->m;
    int total_tokens = dirty_start < 0 ? dyn_total : static_total;
    int num_pages = (total_tokens + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS;
    if (num_pages > WHT_MAX_PAGES) num_pages = WHT_MAX_PAGES;
    int page_idx = (dirty_start < 0)
        ? (num_pages - 2 + (int)get_group_id(1))
        : (dirty_start + (int)get_group_id(1));
    if (page_idx < 0 || page_idx >= num_pages) return;

    int tid = (int)get_local_id(0); // dim 0..127
    int lo = page_idx * WHT_PAGE_TOKS;
    int hi = min(lo + WHT_PAGE_TOKS, total_tokens);
    int eff_cnt = max(hi - lo, 1);

    global KvPageWht2* dst = sum_buf + ((ulong)global_idx * WHT_MAX_PAGES + (ulong)page_idx) * WHT_NKV + (ulong)kv;
    const int sb_len = WHT_PAGE_TOKS / WHT_NSUB; // 8 tokens per sub-block
    const uint w_idx = (uint)(tid >> 3);
    const uint nib_sh = (uint)((tid & 7) * 4);

    float ksum = 0.0f;
    for (int sb = 0; sb < WHT_NSUB; ++sb) {
        int t0 = lo + sb * sb_len;
        int t1 = min(t0 + sb_len, hi);
        if (t1 > t0) {
            float sbs = 0.0f;
            for (int t = t0; t < t1; ++t) {
                int pg = t / tpp;
                int off = t - pg * tpp;
                global const uchar* tok = (global const uchar*)st->kv_page_ptrs[global_idx][pg] + (ulong)off * token_bytes;
                uint kw = ((global const uint*)(tok + head))[w_idx];
                float ksc = (float)as_half(((global const ushort*)(tok + (wht6 ? WHT6_K_SCALE_OFFSET : 1024ul)))[kv]);
                float k = wht6 ? wht6_unpack(kw, wht6_high(tok + head, w_idx), tid & 7)
                               : (float)((int)((kw >> nib_sh) & 0xFu) - 8);
                sbs += k * ksc;
            }
            ksum += sbs;
            float sb_mean = sbs / (float)(t1 - t0);
            write_wht2_sketch(dst, sb, tid, sb_mean, sh);
        } else {
            clear_wht2_sketch(dst, sb, tid);
        }
    }

    float vsum = 0.0f;
    for (int t = lo; t < hi; ++t) {
        int pg = t / tpp;
        int off = t - pg * tpp;
        global const uchar* tok = (global const uchar*)st->kv_page_ptrs[global_idx][pg] + (ulong)off * token_bytes;
        global const uchar* value = tok + (wht6 ? WHT6_V_OFFSET : 512ul) + head;
        uint vw = ((global const uint*)value)[w_idx];
        float vsc = (float)as_half(((global const ushort*)(tok + (wht6 ? WHT6_V_SCALE_OFFSET : 1040ul)))[kv]);
        float v = wht6 ? wht6_unpack(vw, wht6_high(value, w_idx), tid & 7)
                       : (float)((int)((vw >> nib_sh) & 0xFu) - 8);
        vsum += v * vsc;
    }

    write_wht2_centroids(dst, tid, ksum, vsum, eff_cnt, sh);
}

// G1. Parallel WHT-2bit-sketch Far-Page Scorer across 128 WGs (8 KV heads x 16 chunks) with hoisted 4-row qh tiling!
// Grid: (INK_NKV=8, 16, 1), Local: 128 (8 SG16s).
SG16 kernel void wht2_score_pages_map_sg16(
    global const float* q_buf,
    global const float* sinks_buf,
    global const KvPageWht2* sum_buf,
    global float* page_scores,
    global const StepState* st,
    int global_idx,
    int n_sel,
    int per_row)
{
    local float q_slm[12 * 3][128];
    local float sink_slm[12 * 3];

    int kv = (int)get_group_id(0);
    int chunk = (int)get_group_id(1);
    int n_chunks = (int)get_num_groups(1);
    int tid = (int)get_local_id(0);
    int sg = tid >> 4;
    int lane = tid & 15;

    int row = (int)get_group_id(2);
    int total_tokens = per_row ? st->positions[row] + 1 : st->pos0 + st->m;
    if (per_row && total_tokens <= WHT6_SPARSE_THRESHOLD) return;
    global float* scores = page_scores + ((ulong)row * WHT_NKV + kv) * WHT_MAX_PAGES;
    int total_pages = (total_tokens + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS;
    if (total_pages > WHT_MAX_PAGES) total_pages = WHT_MAX_PAGES;
    int n_far = per_row ? max(0, total_tokens - 1024) / WHT_PAGE_TOKS : max(0, total_pages - 16);
    if (n_far <= n_sel + (per_row ? 4 : 0)) return;

    int m_rows = per_row ? 1 : st->m;
    int n_qh = m_rows * 3;
    for (int idx = tid; idx < n_qh * 128; idx += 128) {
        int qh = idx >> 7;
        int d = idx & 127;
        int r = qh / 3;
        int h = qh - r * 3;
        r += row;
        int head = kv * 3 + h;
        q_slm[qh][d] = q_buf[((ulong)r * INK_NH + (ulong)head) * INK_HD + (ulong)d] * 0.08838834764831845f;
    }
    if (tid < n_qh) {
        int r = tid / 3;
        int h = tid - r * 3;
        r += row;
        sink_slm[tid] = sinks_buf[(ulong)r * INK_NH + (ulong)(kv * 3 + h)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sb = lane >> 1;
    int half_i = lane & 1;
    int d0 = half_i * 64;
    int stride = n_chunks * 8;
    for (int p = chunk * 8 + sg; p < n_far; p += stride) {
        if (p < 4) {
            if (lane == 0) scores[p] = 1e20f;
            continue;
        }
        global const KvPageWht2* sm = sum_buf + ((ulong)global_idx * WHT_MAX_PAGES + (ulong)p) * WHT_NKV + (ulong)kv;
        float sc = (float)as_half(sm->sc_sk[sb]);
        uint4 w4 = ((global const uint4*)(sm->k_sk[sb]))[half_i];
        float best_s = -1e30f;
        if (sc > 0.0f) {
            uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            // Process 4 query heads per pass: unpack each 2-bit weight ONCE across 4 heads!
            for (int qh0 = 0; qh0 < n_qh; qh0 += 4) {
                int qrem = min(4, n_qh - qh0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint u = words[wi];
                    int db = d0 + wi * 16;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        uint q2 = (u >> (c * 2)) & 3u;
                        float kv_v = (q2 & 2u) ? ((q2 & 1u) ? 1.5104176f : 0.45278004f)
                                               : ((q2 & 1u) ? -0.45278004f : -1.5104176f);
                        a0 = fma(q_slm[qh0 + 0][db + c], kv_v, a0);
                        if (qrem > 1) a1 = fma(q_slm[qh0 + 1][db + c], kv_v, a1);
                        if (qrem > 2) a2 = fma(q_slm[qh0 + 2][db + c], kv_v, a2);
                        if (qrem > 3) a3 = fma(q_slm[qh0 + 3][db + c], kv_v, a3);
                    }
                }
                float s0 = a0 + intel_sub_group_shuffle_xor(a0, 1);
                best_s = fmax(best_s, s0 * sc - sink_slm[qh0 + 0]);
                if (qrem > 1) {
                    float s1 = a1 + intel_sub_group_shuffle_xor(a1, 1);
                    best_s = fmax(best_s, s1 * sc - sink_slm[qh0 + 1]);
                }
                if (qrem > 2) {
                    float s2 = a2 + intel_sub_group_shuffle_xor(a2, 1);
                    best_s = fmax(best_s, s2 * sc - sink_slm[qh0 + 2]);
                }
                if (qrem > 3) {
                    float s3 = a3 + intel_sub_group_shuffle_xor(a3, 1);
                    best_s = fmax(best_s, s3 * sc - sink_slm[qh0 + 3]);
                }
            }
        }
        float page_s = sub_group_reduce_max(best_s);
        if (lane == 0) scores[p] = page_s;
    }
}

// G2. Parallel Bitonic Top-K=128 Selection + RetMask from precomputed page_scores.
// Replaces 128x serial reductions + single-thread insertion sort with O(log^2 N) SLM bitonic sort!
// Grid: (INK_NKV=8, 1, 1), Local: 128 (8 SG16s).
SG16 kernel void wht2_select_top128_sg16(
    global const float* page_scores,
    global int* selected,
    global uint* ret_mask,
    global const StepState* st,
    int n_sel)
{
    local ulong sh_keys[4096];
    local int sh_idx[128];

    int kv = (int)get_group_id(0);
    int tid = (int)get_local_id(0);

    global uint* rmask = ret_mask + (ulong)kv * WHT_MASK_WORDS;
    for (int i = tid; i < WHT_MASK_WORDS; i += 128) rmask[i] = 0u;
    barrier(CLK_GLOBAL_MEM_FENCE);

    int total_tokens = st->pos0 + st->m;
    int total_pages = (total_tokens + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS;
    if (total_pages > WHT_MAX_PAGES) total_pages = WHT_MAX_PAGES;
    int n_far = max(0, total_pages - 16);

    if (n_far <= n_sel) {
        if (tid < n_sel) {
            if (tid < n_far) {
                selected[(ulong)kv * n_sel + tid] = tid;
                atomic_or(&rmask[tid >> 5], 1u << (tid & 31));
            } else {
                selected[(ulong)kv * n_sel + tid] = -1;
            }
        }
        return;
    }

    int np2 = 256;
    while (np2 < n_far) np2 <<= 1;
    if (np2 > 4096) np2 = 4096;

    global const float* src = page_scores + (ulong)kv * WHT_MAX_PAGES;
    for (int p = tid; p < np2; p += 128) {
        if (p < n_far) {
            uint ord = f32_to_ord_safe(src[p]);
            sh_keys[p] = ((ulong)ord << 32) | (ulong)(0xffffffffu - (uint)p);
        } else {
            sh_keys[p] = 0ul;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel bitonic sort descending by (score, -page_idx) -> exact Top-128 in sh_keys[0..127]!
    for (int size = 2; size <= np2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < np2; idx += 128) {
                int partner = idx ^ stride;
                if (partner > idx) {
                    ulong a = sh_keys[idx], b = sh_keys[partner];
                    bool desc = ((idx & size) == 0);
                    sh_keys[idx] = desc ? max(a, b) : min(a, b);
                    sh_keys[partner] = desc ? min(a, b) : max(a, b);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    int chosen = (tid < n_sel) ? (int)(0xffffffffu - (uint)sh_keys[tid]) : 0x3fffffff;
    if (tid < n_sel && chosen >= 0 && chosen < n_far) {
        atomic_or(&rmask[chosen >> 5], 1u << (chosen & 31));
        sh_idx[tid] = chosen;
    } else if (tid < 128) {
        sh_idx[tid] = 0x3fffffff;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel bitonic sort ascending on the 128 selected page IDs!
    for (int size = 2; size <= 128; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int partner = tid ^ stride;
            if (partner > tid) {
                int a = sh_idx[tid], b = sh_idx[partner];
                bool asc = ((tid & size) == 0);
                sh_idx[tid] = asc ? min(a, b) : max(a, b);
                sh_idx[partner] = asc ? max(a, b) : min(a, b);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (tid < n_sel) {
        int id = sh_idx[tid];
        selected[(ulong)kv * n_sel + tid] = (id < n_far) ? id : -1;
    }
}

// KV6 scores and masks are private to each row. Four anchor pages
// never consume a scored slot.
#define WHT6_TOP_PAGES 256
#define WHT6_ANCHOR_PAGES 4

SG16 kernel void wht2_select_top256_sg16(
    global const float* page_scores,
    global uint* ret_mask,
    global const StepState* st)
{
    local ulong keys[4096];
    local uint mask[WHT_MASK_WORDS];
    int row = (int)get_group_id(2);
    int kh = (int)get_group_id(0);
    int t = (int)get_local_id(0);
    int total = st->positions[row] + 1;
    if (total <= WHT6_SPARSE_THRESHOLD) return;
    int n_far = max(0, total - 1024) / WHT_PAGE_TOKS;
    int n_scores = n_far - WHT6_ANCHOR_PAGES;
    ulong query = (ulong)row * WHT_NKV + kh;
    global const float* scores = page_scores + query * WHT_MAX_PAGES;
    if (t < WHT_MASK_WORDS) mask[t] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    int id = t + WHT6_ANCHOR_PAGES;
    if (n_scores > WHT6_TOP_PAGES) {
        int n = WHT6_TOP_PAGES;
        while (n < n_scores) n <<= 1;
        for (int i = t; i < n; i += WHT6_TOP_PAGES) {
            uint page = i + WHT6_ANCHOR_PAGES;
            keys[i] = i < n_scores
                ? ((ulong)f32_to_ord_safe(scores[page]) << 32) | (ulong)(0xffffffffu - page)
                : 0ul;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int size = 2; size <= n; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int pair = t; pair < n / 2; pair += WHT6_TOP_PAGES) {
                    int i = (pair / stride) * (stride * 2) + pair % stride;
                    int j = i + stride;
                    ulong a = keys[i], b = keys[j];
                    bool desc = (i & size) == 0;
                    keys[i] = desc ? max(a, b) : min(a, b);
                    keys[j] = desc ? min(a, b) : max(a, b);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        id = (int)(0xffffffffu - (uint)keys[t]);
    }
    if (id < n_far) atomic_or(&mask[id >> 5], 1u << (id & 31));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < WHT_MASK_WORDS) ret_mask[query * WHT_MASK_WORDS + t] = mask[t] | (t == 0 ? 15u : 0u);
}

inline __attribute__((always_inline)) void wht6_sparse_accumulate(
    const float q[3][8], float o[3][8], float mi[3], float li[3],
    const float rl[3], const float fb[3], uint kw, uint vw, ushort kh, ushort vh,
    float ksc, float vsc, float rel_v, bool far, bool centroid, float log_count,
    local const float* levels)
{
    float kf[8], vf[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        kf[u] = (centroid ? (float)((int)((kw >> (u * 4)) & 15u) - 8)
                         : wht6_unpack_local(kw, kh, u, levels)) * ksc;
        vf[u] = centroid ? (float)((int)((vw >> (u * 4)) & 15u) - 8)
                         : wht6_unpack_local(vw, vh, u, levels);
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
        float sc = sub_group_reduce_add(dot);
        sc += far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
        if (centroid) sc += log_count;
        float mn = fmax(mi[h], sc);
        float corr = native_exp(mi[h] - mn);
        float p = native_exp(sc - mn);
        li[h] = li[h] * corr + p;
        mi[h] = mn;
        float pvs = p * vsc;
        #pragma unroll
        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
    }
}

typedef struct {
    uint k, v;
    ushort kh, vh, ks, vs;
} Wht6Lane;

inline Wht6Lane wht6_sparse_load(global const ulong* pages, int tpp, int pos, int kv, int lane)
{
    global const uchar* token = (global const uchar*)pages[pos / tpp] + (ulong)(pos % tpp) * WHT6_TOKEN_BYTES;
    global const uchar* k = token + (ulong)kv * WHT6_ROW_BYTES;
    global const uchar* v = k + WHT6_V_OFFSET;
    return (Wht6Lane){
        ((global const uint*)k)[lane], ((global const uint*)v)[lane],
        wht6_high(k, lane), wht6_high(v, lane),
        ((global const ushort*)(token + WHT6_K_SCALE_OFFSET))[kv],
        ((global const ushort*)(token + WHT6_V_SCALE_OFFSET))[kv]
    };
}

SG16 kernel void relpos_gqa_wht6_sparse_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const StepState* st,
    int global_idx,
    int rel_extent,
    global const uchar* staged_kv,
    global const KvPageWht2* sum_buf,
    global const uint* ret_mask,
    global float* partials,
    int row_stride,
    int parts)
{
    local Wht6Lane kv_slm[8][16];
    local ulong selected_slm[8];
    local int tile_slm[8];
    local float levels[32];
    local float count_slm[8];
    int kv = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    int sg = tid >> 4;
    int lane = tid & 15;
    int slices = ((int)get_local_size(0) >> 4) / row_stride;
    int row0 = (int)get_group_id(2) * 8;
    int row = row0 + sg % row_stride;
    int part = (int)get_group_id(1) * slices + sg / row_stride;
    bool shared = row_stride > 1;
    bool tree = st->tree_active != 0;
    const int wg_rows = shared ? min(8, st->m - row0) : 1;
    int pos = st->positions[row < st->m ? row : row0];
    bool active = row < st->m && pos + 1 > WHT6_SPARSE_THRESHOLD;
    int max_pos = st->positions[row0 + wg_rows - 1];
    if (tree && shared) {
        for (int r = 0; r < wg_rows - 1; ++r) max_pos = max(max_pos, st->positions[row0 + r]);
    }
    // A workgroup covering only short rows already has dense partials.
    if (max_pos + 1 <= WHT6_SPARSE_THRESHOLD) return;
    int n_far = max(0, pos + 1 - 1024) / WHT_PAGE_TOKS;
    int tpp = st->kv_tokens_per_page;
    global const ulong* pages = staged_kv ? (global const ulong*)staged_kv : st->kv_page_ptrs[global_idx];
    ulong query = (ulong)row * WHT_NKV + kv;

    if (tid < 32) levels[tid] = wht6_levels[tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float q[3][8], o[3][8], mi[3], li[3], rl[3], fb[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        ulong qi = (ulong)(active ? row : row0) * INK_NH + kv * 3 + h;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            q[h][u] = q_buf[qi * INK_HD + lane * 8 + u] * 0.08838834764831845f;
            o[h][u] = 0.0f;
        }
        mi[h] = part == 0 ? sinks_buf[qi] : -1e30f;
        li[h] = part == 0 ? 1.0f : 0.0f;
        rl[h] = r_buf[qi * INK_DREL + lane];
        fb[h] = sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)rel_extent * 16 + lane]);
    }

    global const KvPageWht2* summary = sum_buf + (ulong)global_idx * WHT_MAX_PAGES * WHT_NKV + kv;
    global const uint* mask = ret_mask + query * WHT_MASK_WORDS;
    // Partition both exact pages and centroids by page ID. This is invariant
    // across batch widths and lets rows reuse a page even at different ranks.
    ulong selected = 0ul;
    if (active && lane == 0) {
        for (int p = part, bit = 0; p < n_far; p += parts, ++bit) {
            selected |= (ulong)((mask[p >> 5] >> (p & 31)) & 1u) << bit;
        }
    }
    selected = intel_sub_group_shuffle(selected, 0);
    ulong pending = selected;
    ulong repeated = 0ul;
    if (shared) {
        if (lane == 0) selected_slm[sg] = selected;
        barrier(CLK_LOCAL_MEM_FENCE);
        pending = 0ul;
        for (int r = 0; r < wg_rows; ++r) {
            ulong bits = selected_slm[r];
            repeated |= pending & bits;
            pending |= bits;
        }
    }
    #pragma unroll 1
    while (pending != 0ul) {
        ulong bit = pending & (0ul - pending);
        pending ^= bit;
        int page = part + (63 - (int)clz(bit)) * parts;
        int begin = page * WHT_PAGE_TOKS;
        bool share_tile = (repeated & bit) != 0ul;
        #pragma unroll 1
        for (int base = begin; base < begin + WHT_PAGE_TOKS; base += 8) {
            if (share_tile) {
                kv_slm[sg][lane] = wht6_sparse_load(pages, tpp, base + sg, kv, lane);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if ((selected & bit) != 0ul) {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    Wht6Lane x = share_tile ? kv_slm[j][lane] : wht6_sparse_load(pages, tpp, base + j, kv, lane);
                    wht6_sparse_accumulate(q, o, mi, li, rl, fb, x.k, x.v, x.kh, x.vh,
                        (float)as_half(x.ks), (float)as_half(x.vs), 0.0f, true, false, 0.0f, levels);
                }
            }
            if (share_tile) barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // Whole far pages end at or before the local window. Keep the boundary
    // fragment exact along with the full 1024-token local window.
    const int local_per_part = 24;
    int begin = n_far * WHT_PAGE_TOKS + part * local_per_part;
    if (shared) {
        if (lane == 0) tile_slm[sg] = active ? begin : -1;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    bool common = shared;
    if (shared) {
        for (int r = 1; r < wg_rows; ++r) common &= tile_slm[r] == tile_slm[0];
    }
    #pragma unroll 1
    for (int offset = 0; offset < local_per_part; offset += 8) {
        int base = begin + offset;
        bool share_tile = common && tile_slm[0] >= 0 && (!tree || tile_slm[0] + offset + 7 < st->pos0);
        if (share_tile) {
            int t = tile_slm[0] + offset + sg;
            if (t <= max_pos) kv_slm[sg][lane] = wht6_sparse_load(pages, tpp, t, kv, lane);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (active) {
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                int t = base + j;
                if (t > pos) break;
                int stored = t;
                if (tree && t >= st->pos0) {
                    uint ancestors = st->tree_masks[row];
                    if (ancestors != 0) {
                        for (int depth = 0; depth < t - st->pos0; ++depth) ancestors &= ancestors - 1u;
                        stored = st->pos0 + first_tree_row(ancestors);
                    }
                }
                Wht6Lane x = share_tile ? kv_slm[j][lane] : wht6_sparse_load(pages, tpp, stored, kv, lane);
                int dist = min(pos - t, rel_extent);
                bool far = dist == rel_extent;
                float bias = far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                wht6_sparse_accumulate(q, o, mi, li, rl, fb, x.k, x.v, x.kh, x.vh,
                    (float)as_half(x.ks), (float)as_half(x.vs), bias, far, false, 0.0f, levels);
            }
        }
        if (share_tile) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (shared) barrier(CLK_LOCAL_MEM_FENCE);
    int far_max = max(0, max_pos + 1 - 1024) / WHT_PAGE_TOKS;
    #pragma unroll 1
    for (int base = part; base < far_max; base += shared ? parts * 8 : parts) {
        int page = base + (shared ? sg * parts : 0);
        if (page < far_max) {
            global const KvPageWht2* sm = summary + (ulong)page * WHT_NKV;
            Wht6Lane x = {sm->k_mean4[lane], sm->v_mean4[lane], 0, 0, sm->sc_kmean, sm->sc_vmean};
            if (shared) {
                kv_slm[sg][lane] = x;
                if (lane == 0) count_slm[sg] = log((float)sm->count);
            } else if (((mask[page >> 5] >> (page & 31)) & 1u) == 0u) {
                wht6_sparse_accumulate(q, o, mi, li, rl, fb, x.k, x.v, 0, 0,
                    (float)as_half(x.ks), (float)as_half(x.vs), 0.0f, true, true, log((float)sm->count), levels);
            }
        }
        if (shared) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (active) {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    int p = base + j * parts;
                    if (p >= n_far) break;
                    if (((mask[p >> 5] >> (p & 31)) & 1u) != 0u) continue;
                    Wht6Lane x = kv_slm[j][lane];
                    wht6_sparse_accumulate(q, o, mi, li, rl, fb, x.k, x.v, 0, 0,
                        (float)as_half(x.ks), (float)as_half(x.vs), 0.0f, true, true, count_slm[j], levels);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv * 3 + h;
            ulong idx = (((ulong)row * INK_NH + head) * parts + part) * (INK_HD + 2);
            if (lane == 0) { partials[idx + INK_HD] = mi[h]; partials[idx + INK_HD + 1] = li[h]; }
            #pragma unroll
            for (int u = 0; u < 8; ++u) partials[idx + lane * 8 + u] = o[h][u];
        }
    }
}


// H. 64-Way Split-K WHT-KV4 Sparse Global Decode Attention (zero idle SGs at M=1, 24x SLM reuse at M=2..12!):
//   Pass 1: Top-K=128 retrieved far pages (8,192 sharp WHT-KV4 tokens!)
//   Pass 2: Local 1,024-token window with coalesced rel_proj_pad [1025, 16] relative bias
//   Pass 3: Unselected far-page (k_mean4, v_mean4, ln(count)) background centroids (SLM-shared at M=2..12!)
// Outputs WHT-domain partials merged + inverse-WHT'd by relpos_gqa_merge_decode_wht.
SG16 kernel void relpos_gqa_wht4_sparse_decode_sg16(
    global const float* q_buf,
    global const float* r_buf,
    global const float* rel_proj_pad,
    global const float* sinks_buf,
    global const StepState* st,
    int global_idx,
    int rel_extent,
    global const uchar* staged_kv,
    global const KvPageWht2* sum_buf,
    global const int* selected,
    global const uint* ret_mask,
    int n_sel,
    global float* partials,
    int row_stride,
    int parts)
{
    local uint k_slm[8][16];
    local uint v_slm[8][16];
    local float ksc_slm[8];
    local float vsc_slm[8];
    local float lcnt_slm[8];

    int kv_head = (int)get_group_id(0);
    int wg_part = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int sg = tid >> 4;
    int lane = tid & 15;
    int b_idx = lane * 8;
    int slices = nsg / row_stride;
    int local_slice = sg / row_stride;
    int row = sg % row_stride + (int)get_group_id(2) * 8;
    int part_id = wg_part * slices + local_slice;
    bool packed = slices > 1;
    bool active = (row < st->m) && (part_id < parts);
    int kv_len = st->pos0 + st->m;
    int total_pages = (kv_len + WHT_PAGE_TOKS - 1) / WHT_PAGE_TOKS;
    if (total_pages > WHT_MAX_PAGES) total_pages = WHT_MAX_PAGES;
    int n_far = max(0, total_pages - 16);
    int local_start = n_far * WHT_PAGE_TOKS;
    const float scale = 0.08838834764831845f;

    float q[3][8], o[3][8], mi[3], li[3], rl[3], fb[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        for (int u = 0; u < 8; ++u) { q[h][u] = 0.0f; o[h][u] = 0.0f; }
        mi[h] = -1e30f; li[h] = 0.0f; fb[h] = 0.0f; rl[h] = 0.0f;
    }
    int qpos_s = 0;
    if (active) {
        qpos_s = st->positions[row];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv_head * 3 + h;
            global const float* qp = q_buf + ((ulong)row * INK_NH + (ulong)head) * INK_HD + b_idx;
            for (int u = 0; u < 8; ++u) q[h][u] = qp[u] * scale;
            if (part_id == 0) { mi[h] = sinks_buf[row * INK_NH + head]; li[h] = 1.0f; }
            rl[h] = r_buf[((ulong)row * INK_NH + (ulong)head) * INK_DREL + lane];
            if (qpos_s >= rel_extent) {
                fb[h] = sub_group_reduce_add(rl[h] * rel_proj_pad[(ulong)rel_extent * 16 + lane]);
            }
        }
    }

    int tpp = st->kv_tokens_per_page;
    global const ulong* global_pages = staged_kv != 0 ? (global const ulong*)staged_kv : st->kv_page_ptrs[global_idx];

    int blk_per = (n_sel + parts - 1) / parts;
    int s_begin = part_id * blk_per;
    int s_end = min(s_begin + blk_per, n_sel);
    int local_len = max(0, kv_len - local_start);
    int loc_per = ((local_len + parts * 8 - 1) / (parts * 8)) * 8;
    int la = local_start + part_id * loc_per;
    int lb = min(kv_len, la + loc_per);

    if (packed) {
        if (active) {
            // Pass 1 (M=1 streaming, zero barriers!)
            for (int s = s_begin; s < s_end; ++s) {
                int blk = selected[(ulong)kv_head * n_sel + s];
                if (blk < 0 || blk >= n_far) continue;
                int blo = blk * WHT_PAGE_TOKS;
                int bhi = min(blo + WHT_PAGE_TOKS, min(kv_len, qpos_s + 1));
                for (int tt = blo; tt < bhi; ++tt) {
                    global const uchar* tok = (global const uchar*)global_pages[tt / tpp] + (ulong)(tt % tpp) * GLOBAL_KV_TOK_BYTES;
                    uint kw = ((global const uint*)(tok + (ulong)kv_head * 64ul))[lane];
                    uint vw = ((global const uint*)(tok + 512ul + (ulong)kv_head * 64ul))[lane];
                    float ksc = (float)as_half(((global const ushort*)(tok + 1024ul))[kv_head]);
                    float vsc = (float)as_half(((global const ushort*)(tok + 1040ul))[kv_head]);
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * ksc;
                        vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                    }
                    int dist = min(qpos_s - tt, rel_extent);
                    bool use_far = (dist == rel_extent);
                    float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                        float sc = sub_group_reduce_add(dot);
                        sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                        float mn = fmax(mi[h], sc);
                        float corr = native_exp(mi[h] - mn);
                        float p = native_exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * vsc;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                    }
                }
            }
            // Pass 2 (Local 1,024-token window, coalesced rel_proj_pad!)
            int lb_c = min(lb, qpos_s + 1);
            for (int tt = la; tt < lb_c; ++tt) {
                global const uchar* tok = (global const uchar*)global_pages[tt / tpp] + (ulong)(tt % tpp) * GLOBAL_KV_TOK_BYTES;
                uint kw = ((global const uint*)(tok + (ulong)kv_head * 64ul))[lane];
                uint vw = ((global const uint*)(tok + 512ul + (ulong)kv_head * 64ul))[lane];
                float ksc = (float)as_half(((global const ushort*)(tok + 1024ul))[kv_head]);
                float vsc = (float)as_half(((global const ushort*)(tok + 1040ul))[kv_head]);
                float kf[8], vf[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * ksc;
                    vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                }
                int dist = min(qpos_s - tt, rel_extent);
                bool use_far = (dist == rel_extent);
                float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                    float sc = sub_group_reduce_add(dot);
                    sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                    float mn = fmax(mi[h], sc);
                    float corr = native_exp(mi[h] - mn);
                    float p = native_exp(sc - mn);
                    li[h] = li[h] * corr + p;
                    mi[h] = mn;
                    float pvs = p * vsc;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                }
            }
            // Pass 3 (M=1 streaming centroids)
            if (n_far > 0) {
                global const uint* rmask = ret_mask + (ulong)kv_head * WHT_MASK_WORDS;
                for (int lp = part_id; lp < n_far; lp += parts) {
                    if (((rmask[lp >> 5] >> (lp & 31)) & 1u) != 0u) continue;
                    global const KvPageWht2* sm = sum_buf + ((ulong)global_idx * WHT_MAX_PAGES + (ulong)lp) * WHT_NKV + (ulong)kv_head;
                    float sc_km = (float)as_half(sm->sc_kmean);
                    float sc_vm = (float)as_half(sm->sc_vmean);
                    float log_cnt = log((float)max(sm->count, 1u));
                    uint kw = sm->k_mean4[lane];
                    uint vw = sm->v_mean4[lane];
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * sc_km;
                        vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                    }
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                        float sc = sub_group_reduce_add(dot) + fb[h] + log_cnt;
                        float mn = fmax(mi[h], sc);
                        float corr = native_exp(mi[h] - mn);
                        float p = native_exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * sc_vm;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                    }
                }
            }
        }
    } else {
        // SLM-shared M=2..12 path (8 rows x 3 GQA heads = 24x KV reuse!)
        // ---- Pass 1: Top-K Retrieved Far Pages ----
        for (int s = s_begin; s < s_end; ++s) {
            int blk = selected[(ulong)kv_head * n_sel + s];
            if (blk < 0 || blk >= n_far) continue;
            int blo = blk * WHT_PAGE_TOKS;
            int bhi = min(blo + WHT_PAGE_TOKS, kv_len);
            for (int t_base = blo; t_base < bhi; t_base += 8) {
                int t = t_base + sg;
                bool have = t < bhi;
                global const uchar* tok = have
                    ? ((global const uchar*)global_pages[t / tpp] + (ulong)(t % tpp) * GLOBAL_KV_TOK_BYTES)
                    : (global const uchar*)global_pages[0];
                k_slm[sg][lane] = have ? ((global const uint*)(tok + (ulong)kv_head * 64ul))[lane] : 0u;
                v_slm[sg][lane] = have ? ((global const uint*)(tok + 512ul + (ulong)kv_head * 64ul))[lane] : 0u;
                if (lane == 0) {
                    ksc_slm[sg] = have ? (float)as_half(((global const ushort*)(tok + 1024ul))[kv_head]) : 0.0f;
                    vsc_slm[sg] = have ? (float)as_half(((global const ushort*)(tok + 1040ul))[kv_head]) : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int tt = t_base + j;
                        if (tt >= bhi || tt > qpos_s) continue;
                        uint kw = k_slm[j][lane];
                        uint vw = v_slm[j][lane];
                        float ksc = ksc_slm[j];
                        float vsc = vsc_slm[j];
                        float kf[8], vf[8];
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * ksc;
                            vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                        }
                        int dist = min(qpos_s - tt, rel_extent);
                        bool use_far = (dist == rel_extent);
                        float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                            float sc = sub_group_reduce_add(dot);
                            sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                            float mn = fmax(mi[h], sc);
                            float corr = native_exp(mi[h] - mn);
                            float p = native_exp(sc - mn);
                            li[h] = li[h] * corr + p;
                            mi[h] = mn;
                            float pvs = p * vsc;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        // ---- Pass 2: Local 1,024-token Window [local_start .. kv_len) ----
        for (int t_base = la; t_base < lb; t_base += 8) {
            int t = t_base + sg;
            bool have = t < lb;
            global const uchar* tok = have
                ? ((global const uchar*)global_pages[t / tpp] + (ulong)(t % tpp) * GLOBAL_KV_TOK_BYTES)
                : (global const uchar*)global_pages[0];
            k_slm[sg][lane] = have ? ((global const uint*)(tok + (ulong)kv_head * 64ul))[lane] : 0u;
            v_slm[sg][lane] = have ? ((global const uint*)(tok + 512ul + (ulong)kv_head * 64ul))[lane] : 0u;
            if (lane == 0) {
                ksc_slm[sg] = have ? (float)as_half(((global const ushort*)(tok + 1024ul))[kv_head]) : 0.0f;
                vsc_slm[sg] = have ? (float)as_half(((global const ushort*)(tok + 1040ul))[kv_head]) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (active) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int tt = t_base + j;
                    if (tt >= lb || tt > qpos_s) continue;
                    uint kw = k_slm[j][lane];
                    uint vw = v_slm[j][lane];
                    float ksc = ksc_slm[j];
                    float vsc = vsc_slm[j];
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * ksc;
                        vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                    }
                    int dist = min(qpos_s - tt, rel_extent);
                    bool use_far = (dist == rel_extent);
                    float rel_v = use_far ? 0.0f : rel_proj_pad[(ulong)dist * 16 + lane];
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                        float sc = sub_group_reduce_add(dot);
                        sc += use_far ? fb[h] : sub_group_reduce_add(rl[h] * rel_v);
                        float mn = fmax(mi[h], sc);
                        float corr = native_exp(mi[h] - mn);
                        float p = native_exp(sc - mn);
                        li[h] = li[h] * corr + p;
                        mi[h] = mn;
                        float pvs = p * vsc;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // ---- Pass 3: Cooperative SLM-Shared Unselected Centroids (8x fewer global reads, exact order == M=1!) ----
        if (n_far > 0) {
            global const uint* rmask = ret_mask + (ulong)kv_head * WHT_MASK_WORDS;
            for (int lp_base = part_id; lp_base < n_far; lp_base += parts * 8) {
                int lp = lp_base + sg * parts;
                bool ok = (lp < n_far) && (((rmask[lp >> 5] >> (lp & 31)) & 1u) == 0u);
                if (ok) {
                    global const KvPageWht2* sm = sum_buf + ((ulong)global_idx * WHT_MAX_PAGES + (ulong)lp) * WHT_NKV + (ulong)kv_head;
                    k_slm[sg][lane] = sm->k_mean4[lane];
                    v_slm[sg][lane] = sm->v_mean4[lane];
                    if (lane == 0) {
                        ksc_slm[sg] = (float)as_half(sm->sc_kmean);
                        vsc_slm[sg] = (float)as_half(sm->sc_vmean);
                        lcnt_slm[sg] = log((float)max(sm->count, 1u));
                    }
                } else if (lane == 0) {
                    ksc_slm[sg] = -1.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float sc_km = ksc_slm[j];
                        if (sc_km < 0.0f) continue;
                        float sc_vm = vsc_slm[j];
                        float log_cnt = lcnt_slm[j];
                        uint kw = k_slm[j][lane];
                        uint vw = v_slm[j][lane];
                        float kf[8], vf[8];
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            kf[u] = (float)((int)((kw >> (u * 4)) & 0xFu) - 8) * sc_km;
                            vf[u] = (float)((int)((vw >> (u * 4)) & 0xFu) - 8);
                        }
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) dot = fma(q[h][u], kf[u], dot);
                            float sc = sub_group_reduce_add(dot) + fb[h] + log_cnt;
                            float mn = fmax(mi[h], sc);
                            float corr = native_exp(mi[h] - mn);
                            float p = native_exp(sc - mn);
                            li[h] = li[h] * corr + p;
                            mi[h] = mn;
                            float pvs = p * sc_vm;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) o[h][u] = fma(pvs, vf[u], o[h][u] * corr);
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int head = kv_head * 3 + h;
            ulong idx = (((ulong)row * INK_NH + (ulong)head) * (ulong)parts + (ulong)part_id) * (INK_HD + 2);
            if (lane == 0) { partials[idx + INK_HD] = mi[h]; partials[idx + INK_HD + 1] = li[h]; }
            for (int u = 0; u < 8; ++u) partials[idx + b_idx + u] = o[h][u];
        }
    }
}

// I. Mechanistic Thinking-Only L17-Coda Steering (injected strictly at Pass-2 L17 exit -> Coda).
// Zero perturbation (0.000000) when st->think_steer_scale == 0 or once any token <= row exits thinking.
SG16 kernel void steer_l17_coda_sg16(
    global float* cur,
    global const float* dir,
    global const StepState* st)
{
    float sc = st->think_steer_scale;
    if (sc == 0.0f) return;
    int gid = (int)get_global_id(0);
    int total = st->m * INK_D;
    if (gid >= total) return;
    int ti = gid / INK_D;
    // Guard speculative verify batches: if any token in [0..ti] leaves thinking, zero perturbation!
    int em = st->think_end_msg_id;
    int tx = st->think_text_id;
    int tj = st->think_tool_json_id;
    int tt = st->think_tool_text_id;
    for (int j = 0; j <= ti; ++j) {
        int tk = st->tok_ids[j];
        if ((em > 0 && tk == em) || (tx > 0 && tk == tx) || (tj > 0 && tk == tj) || (tt > 0 && tk == tt)) {
            return;
        }
    }
    int c = gid - ti * INK_D;
    cur[gid] += sc * dir[c];
}

#include "kvq.cl"
