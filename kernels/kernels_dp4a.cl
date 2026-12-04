// kernels_dp4a.cl - Intel Arc B580 (Xe2 bmg_g21) 128-GRF High-Occupancy, 100% Coalesced SG16 DP4A & Grouped MoE Kernels
// Key Xe2 optimizations:
//   - 128-GRF mode -> 2x hardware threads/EU (1,280 concurrent SG16 threads on 20 Xe-cores)
//   - 100% coalesced 64B cache-line loads across all 16 lanes for Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ4_NL, Q2_0, IQ1-3
//   - Zero-redundancy weight reads (each byte read ONCE per superblock)
//   - Dedicated spill-free per-codec M=1 kernels (local=64 = 4 SG16/WG for balanced Xe-core saturation)
//   - Compile-time unrolled M=2, 4, 8, 12 dense kernels + zero-sync on-GPU grouped MoE
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

int __builtin_IB_dp4a_ss(int acc, int a, int b);

#define OFF_IQ2XXS 0
#define OFF_IQ2XS  2048
#define OFF_IQ2S   6144
#define OFF_IQ3XXS 14336
#define OFF_IQ3S   15360
#define OFF_IQ1S   17408
#define OFF_KSIGNS 33792
#define OFF_IQ4NL  33920

constant char IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

constant uint SIGN4_XOR[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu
};
constant uint SIGN4_ADD[16] = {
    0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
    0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
    0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
    0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u
};

typedef struct {
    int q[8];
    float d;
    float s;
} ActQ8_32;

inline float ld_f16_al(global const uchar* p) {
    return (float)as_half(*((global const ushort*)p));
}
inline uint ld_u16_al(global const uchar* p) {
    return (uint)(*((global const ushort*)p));
}
inline uint ld_u32_u16(global const uchar* p) {
    global const ushort* s = (global const ushort*)p;
    return (uint)s[0] | ((uint)s[1] << 16);
}
inline int pack4_s8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}
// Tableless register-only UE4M3 * 0.5 micro-scale and 2x-scaled FP4 E2M1 decode for NVFP4 (type 40).
inline float ue4m3_half_to_f32(uchar x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    uint e = ((uint)x >> 3) & 0xFu;
    uint m = (uint)x & 0x7u;
    if (e == 0u) return (float)m * (1.0f / 1024.0f);
    return as_float(((e + 119u) << 23) | (m << 20));
}
inline int nvfp4_val(uint q) {
    uint m = q & 7u;
    int mag = (m < 2u) ? (int)m : (int)((2u + (m & 1u)) << ((m >> 1) - 1u));
    return (q & 8u) ? -mag : mag;
}
inline int pack4_nvfp4(uint q4) {
    return pack4_s8(nvfp4_val(q4 & 15u), nvfp4_val((q4 >> 8) & 15u),
                    nvfp4_val((q4 >> 16) & 15u), nvfp4_val((q4 >> 24) & 15u));
}
inline int apply_sign4_swar(uint g32, uchar signs, int sb) {
    uint idx = ((uint)signs >> sb) & 15u;
    uint nz = (g32 + 0x7F7F7F7Fu) & 0x80808080u;
    uint nz1 = nz >> 7;
    uint nz_ff = (nz - nz1) | nz;
    uint sbm = (idx * 0x00204081u) & 0x01010101u;  // table-free: bit i -> byte i
    return (int)((g32 ^ ((sbm * 0xFFu) & nz_ff)) + (sbm & nz1));
}
inline float situ_act(float g, float u) {
    float sig = 1.0f / (1.0f + exp(-g));
    return (4.0f * tanh(clamp(g * 0.25f, -15.0f, 15.0f)) * sig) * (25.0f * tanh(clamp(u * 0.04f, -15.0f, 15.0f)));
}
inline void get_scale_min_k4_dev(int j, global const uchar* sc, uchar* d, uchar* m) {
    if (j < 4) { *d = sc[j] & 63; *m = sc[j + 4] & 63; }
    else { *d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4); *m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}
inline float wg_sum16_dp(float v, local float* sh) {
    int sg = (int)get_local_id(0) >> 4;
    int lane = (int)get_local_id(0) & 15;
    float s = sub_group_reduce_add(v);
    if (lane == 0) sh[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = sub_group_reduce_add(sh[lane]);
    barrier(CLK_LOCAL_MEM_FENCE);
    return tot;
}

// ---- Activation Quantizer: F32 [M, K] -> ActQ8_32 [M, K/32] (128-GRF!) ----
SG16 kernel void quant_x_q8_32_sg16(
    global const float* x_in,
    global ActQ8_32* x_out,
    int M, int K)
{
    int nb = K >> 5;
    int total = M * nb;
    int nsg = (int)get_local_size(0) >> 4;
    int sg_id = (int)get_group_id(0) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (sg_id >= total) return;
    global const float* xp = x_in + (ulong)sg_id * 32;
    float v0 = xp[lane];
    float v1 = xp[lane + 16];
    float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp((int)rint(v0 * inv), -127, 127);
    int q1 = clamp((int)rint(v1 * inv), -127, 127);
    int qsum = sub_group_reduce_add(q0 + q1);

    int base = (lane & 3) * 4;
    int a0 = intel_sub_group_shuffle(q0, base + 0);
    int a1 = intel_sub_group_shuffle(q0, base + 1);
    int a2 = intel_sub_group_shuffle(q0, base + 2);
    int a3 = intel_sub_group_shuffle(q0, base + 3);
    int b0 = intel_sub_group_shuffle(q1, base + 0);
    int b1 = intel_sub_group_shuffle(q1, base + 1);
    int b2 = intel_sub_group_shuffle(q1, base + 2);
    int b3 = intel_sub_group_shuffle(q1, base + 3);
    if (lane < 4) {
        x_out[sg_id].q[lane] = pack4_s8(a0, a1, a2, a3);
        x_out[sg_id].q[lane + 4] = pack4_s8(b0, b1, b2, b3);
    }
    if (lane == 0) {
        x_out[sg_id].d = d;
        x_out[sg_id].s = d * (float)qsum;
    }
}

// ============================================================================
// 1. HIGH-PARALLELISM F32 & BF16 LINEAR KERNELS
// ============================================================================

SG16 kernel void linear_f32_smalln_sg16(
    global const float* W, global const float* X, global float* Y,
    int N, int K, int M)
{
    local float sh[16];
    int r = (int)get_group_id(0);
    int m = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (r >= N || m >= M) return;
    int K4 = K >> 2;
    global const float4* w4 = (global const float4*)(W + (ulong)r * (ulong)K);
    global const float4* x4 = (global const float4*)(X + (ulong)m * (ulong)K);
    float acc = 0.0f;
    for (int c = tid; c < K4; c += 256) {
        float4 wv = w4[c], xv = x4[c];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    float s = wg_sum16_dp(acc, sh);
    if (tid == 0) Y[(ulong)m * (ulong)N + r] = s;
}

SG16 kernel void linear_bf16_smalln_sg16(
    global const ushort* W, global const float* X, global float* Y,
    int N, int K, int M)
{
    local float sh[16];
    int r = (int)get_group_id(0);
    int m = (int)get_group_id(1);
    int tid = (int)get_local_id(0);
    if (r >= N || m >= M) return;
    int K4 = K >> 2;
    global const ushort4* w4 = (global const ushort4*)(W + (ulong)r * (ulong)K);
    global const float4* x4 = (global const float4*)(X + (ulong)m * (ulong)K);
    float acc = 0.0f;
    for (int c = tid; c < K4; c += 256) {
        ushort4 wb = w4[c];
        float4 xv = x4[c];
        acc += as_float(((uint)wb.x) << 16) * xv.x
             + as_float(((uint)wb.y) << 16) * xv.y
             + as_float(((uint)wb.z) << 16) * xv.z
             + as_float(((uint)wb.w) << 16) * xv.w;
    }
    float s = wg_sum16_dp(acc, sh);
    if (tid == 0) Y[(ulong)m * (ulong)N + r] = s;
}

SG16 kernel void linear_f32_sg16(
    global const float* W, global const float* X, global float* Y,
    int N, int K, int M)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    int mt = min(8, M - m0);
    int K4 = K >> 2;
    global const float4* w4 = (global const float4*)(W + (ulong)r * (ulong)K);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int c = lane; c < K4; c += 16) {
        float4 wv = w4[c];
        for (int t = 0; t < mt; ++t) {
            float4 xv = ((global const float4*)(X + (ulong)(m0 + t) * (ulong)K))[c];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int t = 0; t < mt; ++t) {
        float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * (ulong)N + r] = s;
    }
}

SG16 kernel void linear_bf16_sg16(
    global const ushort* W, global const float* X, global float* Y,
    int N, int K, int M)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    int mt = min(8, M - m0);
    int K4 = K >> 2;
    global const ushort4* w4 = (global const ushort4*)(W + (ulong)r * (ulong)K);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int c = lane; c < K4; c += 16) {
        ushort4 wb = w4[c];
        float w0 = as_float(((uint)wb.x) << 16);
        float w1 = as_float(((uint)wb.y) << 16);
        float w2 = as_float(((uint)wb.z) << 16);
        float w3 = as_float(((uint)wb.w) << 16);
        for (int t = 0; t < mt; ++t) {
            float4 xv = ((global const float4*)(X + (ulong)(m0 + t) * (ulong)K))[c];
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    for (int t = 0; t < mt; ++t) {
        float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * (ulong)N + r] = s;
    }
}

SG16 kernel void linear_f16_sg16(
    global const half* W, global const float* X, global float* Y,
    int N, int K, int M)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int m0 = (int)get_group_id(1) * 8;
    if (r >= N || m0 >= M) return;
    int mt = min(8, M - m0);
    int K4 = K >> 2;
    global const half4* w4 = (global const half4*)(W + (ulong)r * (ulong)K);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int c = lane; c < K4; c += 16) {
        float4 wv = convert_float4(w4[c]);
        for (int t = 0; t < mt; ++t) {
            float4 xv = ((global const float4*)(X + (ulong)(m0 + t) * (ulong)K))[c];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int t = 0; t < mt; ++t) {
        float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * (ulong)N + r] = s;
    }
}

// ============================================================================
// 2. 100%-COALESCED, ZERO-REDUNDANCY M=1 DP4A LINEAR KERNELS (128-GRF!)
//    Supports dynamic WG size (local=64 -> 4 rows/WG for N<=4096; local=256 for N=200K!)
//    Every single weight byte is loaded ONCE in contiguous 32B/64B cache-line bursts!
// ============================================================================

SG16 kernel void linear_q4k_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 144;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        global const uint* qs = (global const uint*)(blk + 16);
        uint qa = qs[lane];      // 100% coalesced 64B burst!
        uint qb = qs[lane + 16]; // 100% coalesced 64B burst!
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        int d0 = __builtin_IB_dp4a_ss(0, (int)(qa & 0x0F0F0F0Fu), x0->q[k]);
        int d1 = __builtin_IB_dp4a_ss(0, (int)((qa >> 4) & 0x0F0F0F0Fu), x1->q[k]);
        int d2 = __builtin_IB_dp4a_ss(0, (int)(qb & 0x0F0F0F0Fu), x2->q[k]);
        int d3 = __builtin_IB_dp4a_ss(0, (int)((qb >> 4) & 0x0F0F0F0Fu), x3->q[k]);
        float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
        float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
        acc += (float)d0 * (fs0 * x0->d) + (float)d1 * (fs1 * x1->d)
             + (float)d2 * (fs2 * x2->d) + (float)d3 * (fs3 * x3->d);
        if (k == 0) {
            acc -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
        }
    }
    float s = sub_group_reduce_add(acc);
    if (lane == 0) Y[r] = s;
}

SG16 kernel void linear_q5k_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes, float softcap)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        uint qhv = ((global const uint*)(blk + 16))[k]; // 32B coalesced!
        global const uint* ql = (global const uint*)(blk + 48);
        uint qa = ql[lane];      // 64B coalesced!
        uint qb = ql[lane + 16]; // 64B coalesced!
        int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        int d0 = __builtin_IB_dp4a_ss(0, w0, x0->q[k]);
        int d1 = __builtin_IB_dp4a_ss(0, w1, x1->q[k]);
        int d2 = __builtin_IB_dp4a_ss(0, w2, x2->q[k]);
        int d3 = __builtin_IB_dp4a_ss(0, w3, x3->q[k]);
        float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
        float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
        acc += (float)d0 * (fs0 * x0->d) + (float)d1 * (fs1 * x1->d)
             + (float)d2 * (fs2 * x2->d) + (float)d3 * (fs3 * x3->d);
        if (k == 0) {
            acc -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s;
        }
    }
    float s = sub_group_reduce_add(acc);
    if (lane == 0) {
        if (softcap > 0.0f) s = softcap * tanh(clamp(s / softcap, -15.0f, 15.0f));
        Y[r] = s;
    }
}

// 2-Row/SG16 100%-Coalesced Q5_K Head Kernel (zero register spill in 128-GRF, 2x hardware threads/EU -> ~1.35 ms for 200K vocab!)
// Grid: gx = (N + 31) / 32, local = 256 (16 SG16 x 2 rows = 32 rows/WG!)
SG16 kernel void linear_q5k_head_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes, float softcap)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r0 = (int)get_group_id(0) * 32 + sg * 2;
    if (r0 >= N) return;
    int nb = K >> 8;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    global const uchar* row0 = W + (ulong)r0 * row_bytes;
    global const uchar* row1 = W + (ulong)min(r0 + 1, N - 1) * row_bytes;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const ActQ8_32* x0 = Xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = Xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        int xq0 = x0->q[k], xq1 = x1->q[k], xq2 = x2->q[k], xq3 = x3->q[k];
        float xd0 = x0->d, xd1 = x1->d, xd2 = x2->d, xd3 = x3->d;
        float xs0 = x0->s, xs1 = x1->s, xs2 = x2->s, xs3 = x3->s;
        {
            global const uchar* blk = row0 + (ulong)sb * 176;
            float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
            uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
            get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
            get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
            get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
            get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
            uint qhv = ((global const uint*)(blk + 16))[k];
            global const uint* ql = (global const uint*)(blk + 48);
            uint qa = ql[lane], qb = ql[lane + 16];
            int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
            int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
            int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
            int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
            float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
            float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
            acc0 += (float)__builtin_IB_dp4a_ss(0, w0, xq0) * (fs0 * xd0)
                  + (float)__builtin_IB_dp4a_ss(0, w1, xq1) * (fs1 * xd1)
                  + (float)__builtin_IB_dp4a_ss(0, w2, xq2) * (fs2 * xd2)
                  + (float)__builtin_IB_dp4a_ss(0, w3, xq3) * (fs3 * xd3);
            if (k == 0) acc0 -= fm0 * xs0 + fm1 * xs1 + fm2 * xs2 + fm3 * xs3;
        }
        {
            global const uchar* blk = row1 + (ulong)sb * 176;
            float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
            uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
            get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
            get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
            get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
            get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
            uint qhv = ((global const uint*)(blk + 16))[k];
            global const uint* ql = (global const uint*)(blk + 48);
            uint qa = ql[lane], qb = ql[lane + 16];
            int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
            int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
            int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
            int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
            float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
            float fm0 = dm * (float)m0, fm1 = dm * (float)m1, fm2 = dm * (float)m2, fm3 = dm * (float)m3;
            acc1 += (float)__builtin_IB_dp4a_ss(0, w0, xq0) * (fs0 * xd0)
                  + (float)__builtin_IB_dp4a_ss(0, w1, xq1) * (fs1 * xd1)
                  + (float)__builtin_IB_dp4a_ss(0, w2, xq2) * (fs2 * xd2)
                  + (float)__builtin_IB_dp4a_ss(0, w3, xq3) * (fs3 * xd3);
            if (k == 0) acc1 -= fm0 * xs0 + fm1 * xs1 + fm2 * xs2 + fm3 * xs3;
        }
    }
    float s0 = sub_group_reduce_add(acc0);
    float s1 = sub_group_reduce_add(acc1);
    if (lane == 0) {
        if (softcap > 0.0f) {
            s0 = softcap * tanh(clamp(s0 / softcap, -15.0f, 15.0f));
            s1 = softcap * tanh(clamp(s1 / softcap, -15.0f, 15.0f));
        }
        Y[r0] = s0;
        if (r0 + 1 < N) Y[r0 + 1] = s1;
    }
}

// Coalesced QK Weight -> FP16 Dequantizer for Xe2 XMX FP16 DPAS Prefill GEMM!
// Converts W[N, K] (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F32) -> W_f16[N, K] at full VRAM bandwidth (~300+ GB/s!).
// Grid: gx = (N + 15) / 16, gy = K / 256, local = 256 (16 SG16s -> 1 SG16 per (row, 256-elem superblock)!)
SG16 kernel void dequant_mat_to_f16_sg16(
    global const uchar* W,
    global half* W_f16,
    int ggml_type, int N, int K, ulong row_bytes)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int sb = (int)get_group_id(1);
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    global half* dst = W_f16 + (ulong)r * (ulong)K + (ulong)sb * 256ul;

    if (ggml_type == 108) { // Packed 32-row-tiled Q8_0 (1088 B/tile-block: 64B scales + 1024B qs)
        int sub = lane >> 3, k = lane & 7;
        int tile_r = r & ~31;
        int slot = r & 31;
        global const uchar* tbase = W + (ulong)tile_r * row_bytes;
        for (int b0 = 0; b0 < 8; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = tbase + (ulong)(sb * 8 + b) * 1088ul;
            float d = ld_f16_al(blk + slot * 2);
            uint q4 = ((global const uint*)(blk + 64 + slot * 32))[k];
            global half* out = dst + b * 32 + k * 4;
            out[0] = (half)((float)(char)(q4 & 0xFFu) * d);
            out[1] = (half)((float)(char)((q4 >> 8) & 0xFFu) * d);
            out[2] = (half)((float)(char)((q4 >> 16) & 0xFFu) * d);
            out[3] = (half)((float)(char)(q4 >> 24) * d);
        }
    } else if (ggml_type == 8) { // Q8_0 (8 blocks of 32 = 256)
        int sub = lane >> 3, k = lane & 7;
        for (int b0 = 0; b0 < 8; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)(sb * 8 + b) * 34;
            float d = ld_f16_al(blk);
            uint q4 = ld_u32_u16(blk + 2 + k * 4);
            global half* out = dst + b * 32 + k * 4;
            out[0] = (half)((float)(char)(q4 & 0xFFu) * d);
            out[1] = (half)((float)(char)((q4 >> 8) & 0xFFu) * d);
            out[2] = (half)((float)(char)((q4 >> 16) & 0xFFu) * d);
            out[3] = (half)((float)(char)(q4 >> 24) * d);
        }
    } else if (ggml_type == 12) { // Q4_K
        int g = lane >> 3, k = lane & 7;
        int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
        global const uchar* blk = row + (ulong)sb * 144;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        global const uint* qs = (global const uint*)(blk + 16);
        uint qa = qs[lane], qb = qs[lane + 16];
        float d0 = d * (float)sc0, mm0 = dm * (float)m0;
        float d1 = d * (float)sc1, mm1 = dm * (float)m1;
        float d2 = d * (float)sc2, mm2 = dm * (float)m2;
        float d3 = d * (float)sc3, mm3 = dm * (float)m3;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint ba = (qa >> (u * 8)) & 0xFFu, bb = (qb >> (u * 8)) & 0xFFu;
            dst[is0 * 32 + k * 4 + u] = (half)(d0 * (float)(ba & 15u) - mm0);
            dst[is1 * 32 + k * 4 + u] = (half)(d1 * (float)(ba >> 4) - mm1);
            dst[is2 * 32 + k * 4 + u] = (half)(d2 * (float)(bb & 15u) - mm2);
            dst[is3 * 32 + k * 4 + u] = (half)(d3 * (float)(bb >> 4) - mm3);
        }
    } else if (ggml_type == 13) { // Q5_K
        int g = lane >> 3, k = lane & 7;
        int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
        global const uchar* blk = row + (ulong)sb * 176;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        uint qa = ql[lane], qb = ql[lane + 16];
        float d0 = d * (float)sc0, mm0 = dm * (float)m0;
        float d1 = d * (float)sc1, mm1 = dm * (float)m1;
        float d2 = d * (float)sc2, mm2 = dm * (float)m2;
        float d3 = d * (float)sc3, mm3 = dm * (float)m3;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint ba = (qa >> (u * 8)) & 0xFFu, bb = (qb >> (u * 8)) & 0xFFu, bh = (qhv >> (u * 8)) & 0xFFu;
            dst[is0 * 32 + k * 4 + u] = (half)(d0 * (float)((ba & 15u) | (((bh >> is0) & 1u) << 4)) - mm0);
            dst[is1 * 32 + k * 4 + u] = (half)(d1 * (float)((ba >> 4)  | (((bh >> is1) & 1u) << 4)) - mm1);
            dst[is2 * 32 + k * 4 + u] = (half)(d2 * (float)((bb & 15u) | (((bh >> is2) & 1u) << 4)) - mm2);
            dst[is3 * 32 + k * 4 + u] = (half)(d3 * (float)((bb >> 4)  | (((bh >> is3) & 1u) << 4)) - mm3);
        }
    } else if (ggml_type == 14) { // Q6_K
        int hi = lane >> 3, l4 = lane & 7, is = l4 >> 2;
        int sc_base = hi * 8 + is;
        global const uchar* blk = row + (ulong)sb * 210;
        float d = ld_f16_al(blk + 208);
        global const char* sc = (global const char*)(blk + 192);
        float ds0 = d * (float)sc[sc_base + 0], ds1 = d * (float)sc[sc_base + 2];
        float ds2 = d * (float)sc[sc_base + 4], ds3 = d * (float)sc[sc_base + 6];
        uint ql_a = ld_u32_u16(blk + hi * 64 + l4 * 4);
        uint ql_b = ld_u32_u16(blk + hi * 64 + 32 + l4 * 4);
        uint qh_v = ld_u32_u16(blk + 128 + lane * 4);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint la = (ql_a >> (u * 8)) & 0xFFu, lb = (ql_b >> (u * 8)) & 0xFFu, hv = (qh_v >> (u * 8)) & 0xFFu;
            int q0 = (int)((la & 15u) | ((hv & 3u) << 4)) - 32;
            int q1 = (int)((lb & 15u) | (((hv >> 2) & 3u) << 4)) - 32;
            int q2 = (int)((la >> 4)  | (((hv >> 4) & 3u) << 4)) - 32;
            int q3 = (int)((lb >> 4)  | (((hv >> 6) & 3u) << 4)) - 32;
            dst[hi * 128 + 0  + l4 * 4 + u] = (half)((float)q0 * ds0);
            dst[hi * 128 + 32 + l4 * 4 + u] = (half)((float)q1 * ds1);
            dst[hi * 128 + 64 + l4 * 4 + u] = (half)((float)q2 * ds2);
            dst[hi * 128 + 96 + l4 * 4 + u] = (half)((float)q3 * ds3);
        }
    } else if (ggml_type == 23) { // IQ4_XS
        int ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4;
        global const uchar* blk = row + (ulong)sb * 136;
        float d = ld_f16_al(blk); uint sh = ld_u16_al(blk + 2);
        int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15, hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4);
        int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15, hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4);
        float dl0 = d * (float)((lo0 | hi0) - 32), dl1 = d * (float)((lo1 | hi1) - 32);
        global const uint* qs = (global const uint*)(blk + 8);
        uint qa = qs[lane], qb = qs[lane + 16];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint ba = (qa >> (u * 8)) & 0xFFu, bb = (qb >> (u * 8)) & 0xFFu;
            dst[ib0 * 32 + k * 4 + u]      = (half)(dl0 * (float)IQ4NL_LUT[ba & 15u]);
            dst[ib0 * 32 + 16 + k * 4 + u] = (half)(dl0 * (float)IQ4NL_LUT[ba >> 4]);
            dst[ib1 * 32 + k * 4 + u]      = (half)(dl1 * (float)IQ4NL_LUT[bb & 15u]);
            dst[ib1 * 32 + 16 + k * 4 + u] = (half)(dl1 * (float)IQ4NL_LUT[bb >> 4]);
        }
    } else if (ggml_type == 30) { // BF16
        global const ushort* bs = (global const ushort*)(row + (ulong)sb * 512ul);
        for (int i = lane; i < 256; i += 16) dst[i] = (half)as_float(((uint)bs[i]) << 16);
    } else if (ggml_type == 1) { // F16
        global const half* hs = (global const half*)(row + (ulong)sb * 512ul);
        for (int i = lane; i < 256; i += 16) dst[i] = hs[i];
    } else if (ggml_type == 0) { // F32
        global const float* fs = (global const float*)(row + (ulong)sb * 1024ul);
        for (int i = lane; i < 256; i += 16) dst[i] = (half)fs[i];
    }
}

// SLM-cached IQ3_XXS -> FP16 dequantizer for dense Coda attn_q.weight XMX prefill.
// Grid: gx = (N + 15) / 16, gy = K / 256, local = 256.
SG16 kernel void dequant_iq3xxs_to_f16_sg16(
    global const uchar* W,
    global half* W_f16,
    global const uchar* iq_grids,
    int N, int K, ulong row_bytes)
{
    local uint sh_gt[256];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    sh_gt[tid] = ((global const uint*)(iq_grids + OFF_IQ3XXS))[tid];
    if (tid < 128) sh_ks[tid] = iq_grids[OFF_KSIGNS + tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    int sg = tid >> 4, lane = tid & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int sb = (int)get_group_id(1);
    if (r >= N) return;

    global const uchar* blk = W + (ulong)r * row_bytes + (ulong)sb * 98ul;
    global half* dst = W_f16 + (ulong)r * (ulong)K + (ulong)sb * 256ul;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    uint aux = ld_u32_u16(blk + 66 + ib * 4);
    float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
    uint q4 = ld_u32_u16(blk + 2 + lane * 4);
    uchar s0 = sh_ks[(aux >> (7 * l0)) & 127u];
    uchar s1 = sh_ks[(aux >> (7 * (l0 + 1))) & 127u];
    char4 w0 = as_char4(apply_sign4_swar(sh_gt[q4 & 0xFFu], s0, 0));
    char4 w1 = as_char4(apply_sign4_swar(sh_gt[(q4 >> 8) & 0xFFu], s0, 4));
    char4 w2 = as_char4(apply_sign4_swar(sh_gt[(q4 >> 16) & 0xFFu], s1, 0));
    char4 w3 = as_char4(apply_sign4_swar(sh_gt[q4 >> 24], s1, 4));
    int o0 = ib * 32 + l0 * 8;
    dst[o0 + 0] = (half)((float)w0.x * db); dst[o0 + 1] = (half)((float)w0.y * db);
    dst[o0 + 2] = (half)((float)w0.z * db); dst[o0 + 3] = (half)((float)w0.w * db);
    dst[o0 + 4] = (half)((float)w1.x * db); dst[o0 + 5] = (half)((float)w1.y * db);
    dst[o0 + 6] = (half)((float)w1.z * db); dst[o0 + 7] = (half)((float)w1.w * db);
    dst[o0 + 8]  = (half)((float)w2.x * db); dst[o0 + 9]  = (half)((float)w2.y * db);
    dst[o0 + 10] = (half)((float)w2.z * db); dst[o0 + 11] = (half)((float)w2.w * db);
    dst[o0 + 12] = (half)((float)w3.x * db); dst[o0 + 13] = (half)((float)w3.y * db);
    dst[o0 + 14] = (half)((float)w3.z * db); dst[o0 + 15] = (half)((float)w3.w * db);
}

// Exact FP32-activation reference dot product (no Q8_0 input quantization!) for
// auditing Phase 3 XMX INT8 DPAS drift on q8p (mode=0), q8_0 (mode=1), q6_k (mode=2), iq3_xxs (mode=3).
// Grid: gx = (N + 15) / 16, gy = M, local = 256 (16 rows/WG).
SG16 kernel void ref_f32act_dense_sg16(
    global const uchar* W,
    global const float* X,
    global const uchar* iq_grids,
    global float* Y,
    int mode, int N, int K, int M, ulong row_bytes)
{
    local uint sh_gt[256];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    if (mode == 3) {
        sh_gt[tid] = ((global const uint*)(iq_grids + OFF_IQ3XXS))[tid];
        if (tid < 128) sh_ks[tid] = iq_grids[OFF_KSIGNS + tid];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int sg = tid >> 4, lane = tid & 15;
    int r = (int)get_group_id(0) * 16 + sg;
    int m = (int)get_group_id(1);
    if (r >= N || m >= M) return;
    global const float* xm = X + (ulong)m * (ulong)K;
    float acc = 0.0f;

    if (mode == 0) { // packed 32-row-tiled Q8_0 (q8p)
        int slot = r & 31;
        int nb = K >> 5;
        global const uchar* base = W + (ulong)(r & ~31) * row_bytes;
        for (int b = 0; b < nb; ++b) {
            global const uchar* blk = base + (ulong)b * 1088ul;
            float d = ld_f16_al(blk + slot * 2);
            global const char* qs = (global const char*)(blk + 64 + slot * 32);
            int k0 = b * 32 + lane * 2;
            acc += d * ((float)qs[lane * 2] * xm[k0] + (float)qs[lane * 2 + 1] * xm[k0 + 1]);
        }
    } else if (mode == 1) { // unpacked Q8_0
        int nb = K >> 5;
        global const uchar* row = W + (ulong)r * row_bytes;
        for (int b = 0; b < nb; ++b) {
            global const uchar* blk = row + (ulong)b * 34ul;
            float d = ld_f16_al(blk);
            global const char* qs = (global const char*)(blk + 2);
            int k0 = b * 32 + lane * 2;
            acc += d * ((float)qs[lane * 2] * xm[k0] + (float)qs[lane * 2 + 1] * xm[k0 + 1]);
        }
    } else if (mode == 2) { // Q6_K
        int nb = K >> 8;
        global const uchar* row = W + (ulong)r * row_bytes;
        int hi = lane >> 3, l8 = lane & 7, sub = l8 >> 2, l4 = l8 & 3;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = row + (ulong)sb * 210ul;
            float d = ld_f16_al(blk + 208);
            global const char* sc = (global const char*)(blk + 192);
            float ds0 = d * (float)sc[hi * 8 + sub + 0];
            float ds1 = d * (float)sc[hi * 8 + sub + 2];
            float ds2 = d * (float)sc[hi * 8 + sub + 4];
            float ds3 = d * (float)sc[hi * 8 + sub + 6];
            global const uchar* ql = blk + hi * 64 + sub * 16 + l4 * 4;
            global const uchar* qh = blk + 128 + hi * 32 + sub * 16 + l4 * 4;
            int kbase = sb * 256 + hi * 128 + sub * 16 + l4 * 4;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uchar la = ql[u], lb = ql[32 + u], hv = qh[u];
                int q0 = (int)((la & 15u) | ((hv & 3u) << 4)) - 32;
                int q1 = (int)((lb & 15u) | (((hv >> 2) & 3u) << 4)) - 32;
                int q2 = (int)((la >> 4)  | (((hv >> 4) & 3u) << 4)) - 32;
                int q3 = (int)((lb >> 4)  | (((hv >> 6) & 3u) << 4)) - 32;
                acc += ds0 * (float)q0 * xm[kbase + 0 + u]
                     + ds1 * (float)q1 * xm[kbase + 32 + u]
                     + ds2 * (float)q2 * xm[kbase + 64 + u]
                     + ds3 * (float)q3 * xm[kbase + 96 + u];
            }
        }
    } else if (mode == 3) { // IQ3_XXS
        int nb = K >> 8;
        global const uchar* row = W + (ulong)r * row_bytes;
        int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
        for (int sb = 0; sb < nb; ++sb) {
            global const uchar* blk = row + (ulong)sb * 98ul;
            uint aux = ld_u32_u16(blk + 66 + ib * 4);
            float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
            uint q4 = ld_u32_u16(blk + 2 + lane * 4);
            uchar s0 = sh_ks[(aux >> (7 * l0)) & 127u];
            uchar s1 = sh_ks[(aux >> (7 * (l0 + 1))) & 127u];
            char4 w0 = as_char4(apply_sign4_swar(sh_gt[q4 & 0xFFu], s0, 0));
            char4 w1 = as_char4(apply_sign4_swar(sh_gt[(q4 >> 8) & 0xFFu], s0, 4));
            char4 w2 = as_char4(apply_sign4_swar(sh_gt[(q4 >> 16) & 0xFFu], s1, 0));
            char4 w3 = as_char4(apply_sign4_swar(sh_gt[q4 >> 24], s1, 4));
            int o0 = sb * 256 + ib * 32 + l0 * 8;
            float s = (float)w0.x * xm[o0 + 0] + (float)w0.y * xm[o0 + 1] + (float)w0.z * xm[o0 + 2] + (float)w0.w * xm[o0 + 3]
                    + (float)w1.x * xm[o0 + 4] + (float)w1.y * xm[o0 + 5] + (float)w1.z * xm[o0 + 6] + (float)w1.w * xm[o0 + 7]
                    + (float)w2.x * xm[o0 + 8] + (float)w2.y * xm[o0 + 9] + (float)w2.z * xm[o0 + 10] + (float)w2.w * xm[o0 + 11]
                    + (float)w3.x * xm[o0 + 12] + (float)w3.y * xm[o0 + 13] + (float)w3.z * xm[o0 + 14] + (float)w3.w * xm[o0 + 15];
            acc += db * s;
        }
    }
    float total = sub_group_reduce_add(acc);
    if (lane == 0) Y[(ulong)m * (ulong)N + r] = total;
}

// SLM-cached batched IQ3_XXS dense linear (M = 1..12, single weight read per row!).
// Grid: gx = (N + 7) / 8, gy = 1, local = 128 (8 SG16s amortizing 1.1 KB SLM table).
SG16 kernel void linear_iq3xxs_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global const uchar* iq_grids, global float* Y,
    int N, int K, int M, ulong row_bytes)
{
    local uint sh_gt[256];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3XXS);
    for (int i = tid; i < 256; i += lsz) sh_gt[i] = gs[i];
    for (int i = tid; i < 128; i += lsz) sh_ks[i] = iq_grids[OFF_KSIGNS + i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int nsg = lsz >> 4;
    int r = (int)get_group_id(0) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (r >= N) return;

    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8, nb32 = K >> 5;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 98ul;
        uint aux = ld_u32_u16(blk + 66 + ib * 4);
        float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        uchar s0 = sh_ks[(aux >> (7 * l0)) & 127u];
        uchar s1 = sh_ks[(aux >> (7 * (l0 + 1))) & 127u];
        int w0 = apply_sign4_swar(sh_gt[q4 & 0xFFu], s0, 0);
        int w1 = apply_sign4_swar(sh_gt[(q4 >> 8) & 0xFFu], s0, 4);
        int w2 = apply_sign4_swar(sh_gt[(q4 >> 16) & 0xFFu], s1, 0);
        int w3 = apply_sign4_swar(sh_gt[q4 >> 24], s1, 4);
        for (int t = 0; t < M; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)t * (ulong)nb32 + sb * 8 + ib;
            int id = __builtin_IB_dp4a_ss(0, w0, xp->q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, xp->q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, xp->q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, xp->q[l0 * 2 + 3]);
            acc[t] += (float)id * (db * xp->d);
        }
    }
    for (int t = 0; t < M; ++t) {
        float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)t * (ulong)N + r] = s;
    }
}

// 100% Coalesced Q6_K: 3 contiguous bursts load ALL 192B of ql+qh ONCE! Zero redundant reads, zero scatters!
SG16 kernel void linear_q6k_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8;
    int hi = lane >> 3;     // 0 or 1 (n=0 or 128)
    int l4 = lane & 7;      // 0..7 (4 elems each)
    int is = l4 >> 2;       // 0 (l<16) or 1 (l>=16)
    int sc_base = hi * 8 + is;
    int ql_a_off = hi * 64 + l4 * 4;
    int ql_b_off = ql_a_off + 32;
    int qh_off = 128 + lane * 4; // 100% contiguous 64B across all 16 lanes!
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 210;
        float d = ld_f16_al(blk + 208);
        global const char* sc = (global const char*)(blk + 192);
        uint ql_a = ld_u32_u16(blk + ql_a_off);
        uint ql_b = ld_u32_u16(blk + ql_b_off);
        uint qh_v = ld_u32_u16(blk + qh_off);
        int w0 = (int)((((ql_a & 0x0F0F0F0Fu) | ((qh_v & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w1 = (int)((((ql_b & 0x0F0F0F0Fu) | (((qh_v >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w2 = (int)(((((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        int w3 = (int)(((((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u);
        float ds0 = d * (float)sc[sc_base + 0], ds1 = d * (float)sc[sc_base + 2];
        float ds2 = d * (float)sc[sc_base + 4], ds3 = d * (float)sc[sc_base + 6];
        global const ActQ8_32* xp = Xq + sb * 8 + hi * 4;
        acc += (float)__builtin_IB_dp4a_ss(0, w0, xp[0].q[l4]) * (ds0 * xp[0].d)
             + (float)__builtin_IB_dp4a_ss(0, w1, xp[1].q[l4]) * (ds1 * xp[1].d)
             + (float)__builtin_IB_dp4a_ss(0, w2, xp[2].q[l4]) * (ds2 * xp[2].d)
             + (float)__builtin_IB_dp4a_ss(0, w3, xp[3].q[l4]) * (ds3 * xp[3].d);
    }
    float s = sub_group_reduce_add(acc);
    if (lane == 0) Y[r] = s;
}

// 100% Coalesced Q8_0: 2 contiguous blocks per iteration (lanes 0..7 = block b0, lanes 8..15 = block b0+1)!
SG16 kernel void linear_q8_0_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 5;
    int sub = lane >> 3, k = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        global const ActQ8_32* xp = Xq + b;
        acc += (float)__builtin_IB_dp4a_ss(0, w4, xp->q[k]) * (ld_f16_al(blk) * xp->d);
    }
    float s = sub_group_reduce_add(acc);
    if (lane == 0) Y[r] = s;
}

// 100% Coalesced IQ4_XS: 2 contiguous 64B bursts load ALL 128B of qs ONCE!
SG16 kernel void linear_iq4xs_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8;
    int ib0 = lane >> 2, k = lane & 3;
    int ib1 = ib0 + 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 136;
        float d = ld_f16_al(blk);
        uint sh = ld_u16_al(blk + 2);
        int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15;
        int hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4);
        float dl0 = d * (float)((lo0 | hi0) - 32);
        int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15;
        int hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4);
        float dl1 = d * (float)((lo1 | hi1) - 32);
        global const uint* qs = (global const uint*)(blk + 8);
        uint qa = qs[lane];      // 64B coalesced!
        uint qb = qs[lane + 16]; // 64B coalesced!
        int w0l = pack4_s8(IQ4NL_LUT[qa & 15u], IQ4NL_LUT[(qa >> 8) & 15u], IQ4NL_LUT[(qa >> 16) & 15u], IQ4NL_LUT[(qa >> 24) & 15u]);
        uint qah = qa >> 4;
        int w0h = pack4_s8(IQ4NL_LUT[qah & 15u], IQ4NL_LUT[(qah >> 8) & 15u], IQ4NL_LUT[(qah >> 16) & 15u], IQ4NL_LUT[(qah >> 24) & 15u]);
        int w1l = pack4_s8(IQ4NL_LUT[qb & 15u], IQ4NL_LUT[(qb >> 8) & 15u], IQ4NL_LUT[(qb >> 16) & 15u], IQ4NL_LUT[(qb >> 24) & 15u]);
        uint qbh = qb >> 4;
        int w1h = pack4_s8(IQ4NL_LUT[qbh & 15u], IQ4NL_LUT[(qbh >> 8) & 15u], IQ4NL_LUT[(qbh >> 16) & 15u], IQ4NL_LUT[(qbh >> 24) & 15u]);
        global const ActQ8_32* x0 = Xq + sb * 8 + ib0;
        global const ActQ8_32* x1 = Xq + sb * 8 + ib1;
        int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]);
        int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]);
        acc += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d);
    }
    float s = sub_group_reduce_add(acc);
    if (lane == 0) Y[r] = s;
}

// ============================================================================
// 3. 100%-COALESCED BATCHED DP4A LINEAR KERNELS (TM = 2, 4, 8, 12)
// ============================================================================

#define DEFINE_LINEAR_QK_BATCH(TAG, TM) \
inline void linear_qk_##TAG( \
    global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
    int ggml_type, int N, int K, int M, ulong row_bytes, int r) \
{ \
    int lane = (int)get_local_id(0) & 15; \
    int m0 = (int)get_group_id(1) * (TM); \
    if (r >= N || m0 >= M) return; \
    int mt = min((TM), M - m0); \
    global const uchar* row = W + (ulong)r * row_bytes; \
    int nb32 = K >> 5; \
    float acc[TM]; \
    _Pragma("unroll") for (int t = 0; t < (TM); ++t) acc[t] = 0.0f; \
    if (ggml_type == 8) { \
        int sub = lane >> 3, k = lane & 7; \
        for (int b0 = 0; b0 < nb32; b0 += 2) { \
            int b = b0 + sub; \
            global const uchar* blk = row + (ulong)b * 34; \
            float wd = ld_f16_al(blk); \
            int w4 = (int)ld_u32_u16(blk + 2 + k * 4); \
            _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
                if (t < mt) { \
                    global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * nb32 + b; \
                    acc[t] += (float)__builtin_IB_dp4a_ss(0, w4, xp->q[k]) * (wd * xp->d); \
                } \
            } \
        } \
    } else if (ggml_type == 12) { \
        int nb = K >> 8, g = lane >> 3, k = lane & 7; \
        int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2; \
        for (int sb = 0; sb < nb; ++sb) { \
            global const uchar* blk = row + (ulong)sb * 144; \
            float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2); \
            uchar sc0, m0b, sc1, m1b, sc2, m2b, sc3, m3b; \
            get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0b); \
            get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1b); \
            get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2b); \
            get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3b); \
            global const uint* qs = (global const uint*)(blk + 16); \
            uint qa = qs[lane], qb = qs[lane + 16]; \
            int w0 = (int)(qa & 0x0F0F0F0Fu), w1 = (int)((qa >> 4) & 0x0F0F0F0Fu); \
            int w2 = (int)(qb & 0x0F0F0F0Fu), w3 = (int)((qb >> 4) & 0x0F0F0F0Fu); \
            float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3; \
            float fm0 = dm * (float)m0b, fm1 = dm * (float)m1b, fm2 = dm * (float)m2b, fm3 = dm * (float)m3b; \
            _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
                if (t < mt) { \
                    global const ActQ8_32* x0 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + is0; \
                    global const ActQ8_32* x1 = x0 + 1; \
                    global const ActQ8_32* x2 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + is2; \
                    global const ActQ8_32* x3 = x2 + 1; \
                    acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (fs0 * x0->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (fs1 * x1->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (fs2 * x2->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (fs3 * x3->d); \
                    if (k == 0) acc[t] -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s; \
                } \
            } \
        } \
    } else if (ggml_type == 13) { \
        int nb = K >> 8, g = lane >> 3, k = lane & 7; \
        int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2; \
        for (int sb = 0; sb < nb; ++sb) { \
            global const uchar* blk = row + (ulong)sb * 176; \
            float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2); \
            uchar sc0, m0b, sc1, m1b, sc2, m2b, sc3, m3b; \
            get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0b); \
            get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1b); \
            get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2b); \
            get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3b); \
            uint qhv = ((global const uint*)(blk + 16))[k]; \
            global const uint* ql = (global const uint*)(blk + 48); \
            uint qa = ql[lane], qb = ql[lane + 16]; \
            int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4)); \
            int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4)); \
            int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4)); \
            int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4)); \
            float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3; \
            float fm0 = dm * (float)m0b, fm1 = dm * (float)m1b, fm2 = dm * (float)m2b, fm3 = dm * (float)m3b; \
            _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
                if (t < mt) { \
                    global const ActQ8_32* x0 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + is0; \
                    global const ActQ8_32* x1 = x0 + 1; \
                    global const ActQ8_32* x2 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + is2; \
                    global const ActQ8_32* x3 = x2 + 1; \
                    acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * (fs0 * x0->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * (fs1 * x1->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * (fs2 * x2->d) \
                            + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * (fs3 * x3->d); \
                    if (k == 0) acc[t] -= fm0 * x0->s + fm1 * x1->s + fm2 * x2->s + fm3 * x3->s; \
                } \
            } \
        } \
    } else if (ggml_type == 14) { \
        int nb = K >> 8, hi = lane >> 3, l4 = lane & 7, is = l4 >> 2; \
        int sc_base = hi * 8 + is, ql_a_off = hi * 64 + l4 * 4, ql_b_off = ql_a_off + 32, qh_off = 128 + lane * 4; \
        for (int sb = 0; sb < nb; ++sb) { \
            global const uchar* blk = row + (ulong)sb * 210; \
            float d = ld_f16_al(blk + 208); \
            global const char* sc = (global const char*)(blk + 192); \
            float ds0 = d * (float)sc[sc_base + 0], ds1 = d * (float)sc[sc_base + 2]; \
            float ds2 = d * (float)sc[sc_base + 4], ds3 = d * (float)sc[sc_base + 6]; \
            uint ql_a = ld_u32_u16(blk + ql_a_off), ql_b = ld_u32_u16(blk + ql_b_off), qh_v = ld_u32_u16(blk + qh_off); \
            int w0 = (int)((((ql_a & 0x0F0F0F0Fu) | ((qh_v & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            int w1 = (int)((((ql_b & 0x0F0F0F0Fu) | (((qh_v >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            int w2 = (int)(((((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            int w3 = (int)(((((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_v >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
                if (t < mt) { \
                    global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + hi * 4; \
                    acc[t] += (float)__builtin_IB_dp4a_ss(0, w0, xp[0].q[l4]) * (ds0 * xp[0].d) \
                            + (float)__builtin_IB_dp4a_ss(0, w1, xp[1].q[l4]) * (ds1 * xp[1].d) \
                            + (float)__builtin_IB_dp4a_ss(0, w2, xp[2].q[l4]) * (ds2 * xp[2].d) \
                            + (float)__builtin_IB_dp4a_ss(0, w3, xp[3].q[l4]) * (ds3 * xp[3].d); \
                } \
            } \
        } \
    } else if (ggml_type == 23) { \
        int nb = K >> 8, ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4; \
        for (int sb = 0; sb < nb; ++sb) { \
            global const uchar* blk = row + (ulong)sb * 136; \
            float d = ld_f16_al(blk); uint sh = ld_u16_al(blk + 2); \
            int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15, hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4); \
            int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15, hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4); \
            float dl0 = d * (float)((lo0 | hi0) - 32), dl1 = d * (float)((lo1 | hi1) - 32); \
            global const uint* qs = (global const uint*)(blk + 8); \
            uint qa = qs[lane], qb = qs[lane + 16]; \
            int w0l = pack4_s8(IQ4NL_LUT[qa & 15u], IQ4NL_LUT[(qa >> 8) & 15u], IQ4NL_LUT[(qa >> 16) & 15u], IQ4NL_LUT[(qa >> 24) & 15u]); \
            uint qah = qa >> 4; \
            int w0h = pack4_s8(IQ4NL_LUT[qah & 15u], IQ4NL_LUT[(qah >> 8) & 15u], IQ4NL_LUT[(qah >> 16) & 15u], IQ4NL_LUT[(qah >> 24) & 15u]); \
            int w1l = pack4_s8(IQ4NL_LUT[qb & 15u], IQ4NL_LUT[(qb >> 8) & 15u], IQ4NL_LUT[(qb >> 16) & 15u], IQ4NL_LUT[(qb >> 24) & 15u]); \
            uint qbh = qb >> 4; \
            int w1h = pack4_s8(IQ4NL_LUT[qbh & 15u], IQ4NL_LUT[(qbh >> 8) & 15u], IQ4NL_LUT[(qbh >> 16) & 15u], IQ4NL_LUT[(qbh >> 24) & 15u]); \
            _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
                if (t < mt) { \
                    global const ActQ8_32* x0 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + ib0; \
                    global const ActQ8_32* x1 = Xq + (ulong)(m0 + t) * nb32 + sb * 8 + ib1; \
                    int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]); \
                    int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]); \
                    acc[t] += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
        if (t < mt) { \
            float s = sub_group_reduce_add(acc[t]); \
            if (lane == 0) Y[(ulong)(m0 + t) * (ulong)N + r] = s; \
        } \
    } \
} \
SG16 kernel void linear_qk_##TAG##_sg16( \
    global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
    int ggml_type, int N, int K, int M, ulong row_bytes) \
{ \
    int r = (int)get_global_id(0) >> 4; \
    linear_qk_##TAG(W, Xq, Y, ggml_type, N, K, M, row_bytes, r); \
} \
SG16 kernel void linear_attn_##TAG##_sg16( \
    int M, \
    global const uchar* wq, global const ActQ8_32* xq, global float* yq, int tq, ulong sq, \
    global const uchar* wk, global const ActQ8_32* xk, global float* yk, int tk, ulong sk, \
    global const uchar* wv, global const ActQ8_32* xv, global float* yv, int tv, ulong sv, \
    global const uchar* wg, global float* yg, int tg, ulong sg) \
{ \
    int r = (int)get_global_id(0) >> 4; \
    global const uchar* w; \
    global const ActQ8_32* x; \
    global float* y; \
    int type, n; \
    ulong stride; \
    if (r < 3072) { \
        w = wq; x = xq; y = yq; type = tq; n = 3072; stride = sq; \
    } else if (r < 4096) { \
        w = wk; x = xk; y = yk; type = tk; n = 1024; stride = sk; r -= 3072; \
    } else if (r < 5120) { \
        w = wv; x = xv; y = yv; type = tv; n = 1024; stride = sv; r -= 4096; \
    } else { \
        w = wg; x = xq; y = yg; type = tg; n = 3072; stride = sg; r -= 5120; \
    } \
    linear_qk_##TAG(w, x, y, type, n, 2304, M, stride, r); \
}

DEFINE_LINEAR_QK_BATCH(m2, 2)
DEFINE_LINEAR_QK_BATCH(m4, 4)
DEFINE_LINEAR_QK_BATCH(m8, 8)
DEFINE_LINEAR_QK_BATCH(m12, 12)

// Selected-128 Unembed (Q5_K 100% Coalesced) for Scale-Exact LoopCD
SG16 kernel void unembed_selected128_q5_k_sg16(
    global const uchar* W_q5k, global const ActQ8_32* Xq_h1,
    global const int* cand_idx, global float* z1_out,
    int K, int M, ulong row_bytes, float cap)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int m = (int)get_group_id(0);
    int ci = (int)get_group_id(1) * 16 + sg;
    if (m >= M || ci >= 128) return;
    int tok_id = cand_idx[(ulong)m * 128 + ci];
    global const uchar* row = W_q5k + (ulong)tok_id * row_bytes;
    global const ActQ8_32* xq = Xq_h1 + (ulong)m * (ulong)(K >> 5);
    int nb = K >> 8, g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3);
        uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        uint qa = ql[lane], qb = ql[lane + 16];
        int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        global const ActQ8_32* x0 = xq + sb * 8 + is0;
        global const ActQ8_32* x1 = x0 + 1;
        global const ActQ8_32* x2 = xq + sb * 8 + is2;
        global const ActQ8_32* x3 = x2 + 1;
        acc += d * ((float)__builtin_IB_dp4a_ss(0, w0, x0->q[k]) * ((float)sc0 * x0->d)
                  + (float)__builtin_IB_dp4a_ss(0, w1, x1->q[k]) * ((float)sc1 * x1->d)
                  + (float)__builtin_IB_dp4a_ss(0, w2, x2->q[k]) * ((float)sc2 * x2->d)
                  + (float)__builtin_IB_dp4a_ss(0, w3, x3->q[k]) * ((float)sc3 * x3->d));
        if (k == 0) acc -= dm * ((float)m0 * x0->s + (float)m1 * x1->s + (float)m2 * x2->s + (float)m3 * x3->s);
    }
    float raw = sub_group_reduce_add(acc);
    if (lane == 0) z1_out[(ulong)m * 128 + ci] = cap * tanh(clamp(raw / cap, -15.0f, 15.0f));
}

// Selected-128 Unembed for the IQ4_XS output head (IQ2_S model). Same call
// signature and softcap as the Q5_K variant so LoopCD rescore is head-agnostic.
SG16 kernel void unembed_selected128_iq4_xs_sg16(
    global const uchar* W, global const ActQ8_32* Xq_h1,
    global const int* cand_idx, global float* z1_out,
    int K, int M, ulong row_bytes, float cap)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int m = (int)get_group_id(0);
    int ci = (int)get_group_id(1) * 16 + sg;
    if (m >= M || ci >= 128) return;
    int tok_id = cand_idx[(ulong)m * 128 + ci];
    global const uchar* row = W + (ulong)tok_id * row_bytes;
    global const ActQ8_32* xq = Xq_h1 + (ulong)m * (ulong)(K >> 5);
    int nb = K >> 8, ib0 = lane >> 2, k = lane & 3, ib1 = ib0 + 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 136;
        float d = ld_f16_al(blk);
        uint sh = ld_u16_al(blk + 2);
        int lo0 = (blk[4 + (ib0 >> 1)] >> (4 * (ib0 & 1))) & 15;
        int hi0 = (int)(((sh >> (2 * ib0)) & 3u) << 4);
        int lo1 = (blk[4 + (ib1 >> 1)] >> (4 * (ib1 & 1))) & 15;
        int hi1 = (int)(((sh >> (2 * ib1)) & 3u) << 4);
        float dl0 = d * (float)((lo0 | hi0) - 32);
        float dl1 = d * (float)((lo1 | hi1) - 32);
        global const uint* qs = (global const uint*)(blk + 8);
        uint qa = qs[lane], qb = qs[lane + 16];
        int w0l = pack4_s8(IQ4NL_LUT[qa & 15u], IQ4NL_LUT[(qa >> 8) & 15u], IQ4NL_LUT[(qa >> 16) & 15u], IQ4NL_LUT[(qa >> 24) & 15u]);
        uint qah = qa >> 4;
        int w0h = pack4_s8(IQ4NL_LUT[qah & 15u], IQ4NL_LUT[(qah >> 8) & 15u], IQ4NL_LUT[(qah >> 16) & 15u], IQ4NL_LUT[(qah >> 24) & 15u]);
        int w1l = pack4_s8(IQ4NL_LUT[qb & 15u], IQ4NL_LUT[(qb >> 8) & 15u], IQ4NL_LUT[(qb >> 16) & 15u], IQ4NL_LUT[(qb >> 24) & 15u]);
        uint qbh = qb >> 4;
        int w1h = pack4_s8(IQ4NL_LUT[qbh & 15u], IQ4NL_LUT[(qbh >> 8) & 15u], IQ4NL_LUT[(qbh >> 16) & 15u], IQ4NL_LUT[(qbh >> 24) & 15u]);
        global const ActQ8_32* x0 = xq + sb * 8 + ib0;
        global const ActQ8_32* x1 = xq + sb * 8 + ib1;
        int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0l, x0->q[k]), w0h, x0->q[k + 4]);
        int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w1l, x1->q[k]), w1h, x1->q[k + 4]);
        acc += (float)id0 * (dl0 * x0->d) + (float)id1 * (dl1 * x1->d);
    }
    float raw = sub_group_reduce_add(acc);
    if (lane == 0) z1_out[(ulong)m * 128 + ci] = cap * tanh(clamp(raw / cap, -15.0f, 15.0f));
}

// ============================================================================
// Fused IQ4_XS output-head kernels (IQ2_S): Q8_32 activation, exact softcap(30)
// folded into the epilogue, exactly like the Q5_K head kernels. Two rows per
// SG16 for M=1 (32 rows/WG); TM-row batches for speculative verify (M=2..12).
// ============================================================================
// Decode each vocabulary weight block once, then reuse it across the batch.
typedef struct {
    int w0l, w0h, w1l, w1h;
    float dl0, dl1;
} Iq4xsHeadBlock;

inline Iq4xsHeadBlock iq4xs_head_weights(global const uchar* row, int sb, int ib, int k) {
    global const uchar* blk = row + (ulong)sb * 136;
    float d = ld_f16_al(blk);
    uint sh = ld_u16_al(blk + 2);
    int lo0 = (blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    int hi0 = (int)(((sh >> (2 * ib)) & 3u) << 4);
    int lo1 = (blk[4 + (((ib + 4) >> 1))] >> (4 * ((ib + 4) & 1))) & 15;
    int hi1 = (int)(((sh >> (2 * (ib + 4))) & 3u) << 4);
    float dl0 = d * (float)((lo0 | hi0) - 32);
    float dl1 = d * (float)((lo1 | hi1) - 32);
    global const uint* qs = (global const uint*)(blk + 8);
    uint qa = qs[ib * 4 + k], qb = qs[(ib + 4) * 4 + k];
    uint qah = qa >> 4, qbh = qb >> 4;
    int w0l = pack4_s8(IQ4NL_LUT[qa & 15u], IQ4NL_LUT[(qa >> 8) & 15u], IQ4NL_LUT[(qa >> 16) & 15u], IQ4NL_LUT[(qa >> 24) & 15u]);
    int w0h = pack4_s8(IQ4NL_LUT[qah & 15u], IQ4NL_LUT[(qah >> 8) & 15u], IQ4NL_LUT[(qah >> 16) & 15u], IQ4NL_LUT[(qah >> 24) & 15u]);
    int w1l = pack4_s8(IQ4NL_LUT[qb & 15u], IQ4NL_LUT[(qb >> 8) & 15u], IQ4NL_LUT[(qb >> 16) & 15u], IQ4NL_LUT[(qb >> 24) & 15u]);
    int w1h = pack4_s8(IQ4NL_LUT[qbh & 15u], IQ4NL_LUT[(qbh >> 8) & 15u], IQ4NL_LUT[(qbh >> 16) & 15u], IQ4NL_LUT[(qbh >> 24) & 15u]);
    return (Iq4xsHeadBlock){ w0l, w0h, w1l, w1h, dl0, dl1 };
}

inline void iq4xs_head_dot(Iq4xsHeadBlock w, int k,
                           global const ActQ8_32* x0, global const ActQ8_32* x1,
                           float* d0, float* d1) {
    int id0 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w.w0l, x0->q[k]), w.w0h, x0->q[k + 4]);
    int id1 = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w.w1l, x1->q[k]), w.w1h, x1->q[k + 4]);
    *d0 = (float)id0 * (w.dl0 * x0->d);
    *d1 = (float)id1 * (w.dl1 * x1->d);
}

// M=1: two vocab rows per SG16, 32 rows per workgroup, fused softcap.
SG16 kernel void linear_iq4xs_head_m1_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes, float cap)
{
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int ib = lane >> 2, k = lane & 3;
    int r0 = (int)get_group_id(0) * 32 + sg * 2;
    if (r0 >= N) return;
    global const uchar* row0 = W + (ulong)r0 * row_bytes;
    global const uchar* row1 = W + (ulong)min(r0 + 1, N - 1) * row_bytes;
    int nb = K >> 8;
    float a0 = 0.0f, a1 = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const ActQ8_32* x0 = Xq + sb * 8 + ib;
        global const ActQ8_32* x1 = Xq + sb * 8 + ib + 4;
        float p0, p1;
        iq4xs_head_dot(iq4xs_head_weights(row0, sb, ib, k), k, x0, x1, &p0, &p1);
        a0 += p0 + p1;
        float q0, q1;
        iq4xs_head_dot(iq4xs_head_weights(row1, sb, ib, k), k, x0, x1, &q0, &q1);
        a1 += q0 + q1;
    }
    float s0 = sub_group_reduce_add(a0);
    float s1 = sub_group_reduce_add(a1);
    if (lane == 0) {
        if (cap > 0.0f) {
            s0 = cap * tanh(clamp(s0 / cap, -15.0f, 15.0f));
            s1 = cap * tanh(clamp(s1 / cap, -15.0f, 15.0f));
        }
        Y[r0] = s0;
        if (r0 + 1 < N) Y[r0 + 1] = s1;
    }
}

#define DEFINE_IQ4XS_HEAD_BATCH(TAG, TM) \
SG16 kernel void linear_iq4xs_head_##TAG##_sg16( \
    global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float cap) \
{ \
    int lane = (int)get_local_id(0) & 15; \
    int ib = lane >> 2, k = lane & 3; \
    int m0 = (int)get_group_id(1) * (TM); \
    int r = (int)(get_global_id(0)) >> 4; \
    if (r >= N || m0 >= M) return; \
    int mt = min((TM), M - m0); \
    global const uchar* row = W + (ulong)r * row_bytes; \
    int nb = K >> 8; \
    float acc[TM]; \
    _Pragma("unroll") for (int t = 0; t < (TM); ++t) acc[t] = 0.0f; \
    for (int sb = 0; sb < nb; ++sb) { \
        Iq4xsHeadBlock w = iq4xs_head_weights(row, sb, ib, k); \
        _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
            if (t < mt) { \
                global const ActQ8_32* x0 = Xq + (ulong)(m0 + t) * (nb << 3) + sb * 8 + ib; \
                global const ActQ8_32* x1 = x0 + 4; \
                float p0, p1; \
                iq4xs_head_dot(w, k, x0, x1, &p0, &p1); \
                acc[t] += p0 + p1; \
            } \
        } \
    } \
    _Pragma("unroll") for (int t = 0; t < (TM); ++t) { \
        if (t < mt) { \
            float s = sub_group_reduce_add(acc[t]); \
            if (lane == 0) Y[(ulong)(m0 + t) * (ulong)N + r] = \
                (cap > 0.0f) ? cap * tanh(clamp(s / cap, -15.0f, 15.0f)) : s; \
        } \
    } \
}

DEFINE_IQ4XS_HEAD_BATCH(m4, 4)
DEFINE_IQ4XS_HEAD_BATCH(m12, 12)

// ============================================================================
// 4. 100%-COALESCED MoE DOWN (IQ4_NL & Q2_0) & PER-CODEC SPILL-FREE MoE GU!
//    Notice: ib = lane >> 1, hi_h = lane & 1 -> ALL 16 lanes read 64B CONTIGUOUSLY!
// ============================================================================

inline float dot_q2_0_coalesced(global const uchar* row, global const ActQ8_32* xq, int K, int lane) {
    // 2 contiguous blocks per iteration (18 blocks = 9 iterations for K=1152!)
    int nb = K >> 6;
    int sub = lane >> 3, k = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 18;
        float wd = ld_f16_al(blk);
        uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
        int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
        int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
        global const ActQ8_32* xv0 = xq + b * 2;
        global const ActQ8_32* xv1 = xv0 + 1;
        acc += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0->q[k]) * xv0->d
                   + (float)__builtin_IB_dp4a_ss(0, w1, xv1->q[k]) * xv1->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq4_nl_coalesced(global const uchar* row, global const ActQ8_32* xq, int K, int lane) {
    // 4 contiguous blocks per iteration (36 blocks = 9 iterations for K=1152!)
    int nb = K >> 5;
    int sub = lane >> 2, k = lane & 3;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 18;
        float wd = ld_f16_al(blk);
        uint q4 = ld_u32_u16(blk + 2 + k * 4);
        int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
        uint qh = q4 >> 4;
        int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
        global const ActQ8_32* xp = xq + b;
        int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]);
        acc += (float)id * (wd * xp->d);
    }
    return sub_group_reduce_add(acc);
}

// 100%-Coalesced Tableless NVFP4 (type 40, 36 B / 64 elems):
// 2 contiguous blocks per iteration (18 blocks = 9 iterations for K=1152!).
inline float dot_nvfp4_coalesced(global const uchar* row, global const ActQ8_32* xq, int K, int lane) {
    int nb = K >> 6;
    int sub = lane >> 3;          // 0 or 1 (which block of the pair)
    int s = (lane >> 1) & 3;      // 0..3 (16-elem sub-block)
    int h = lane & 1;             // 0..1 (4B uint within 8B sub-block qs)
    int q_lo = (s & 1) * 4 + h;
    int q_hi = q_lo + 2;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 36ul;
        float wd = ue4m3_half_to_f32(blk[s]);
        uint q4 = ld_u32_u16(blk + 4 + s * 8 + h * 4);
        int wl = pack4_nvfp4(q4);
        int wh = pack4_nvfp4(q4 >> 4);
        global const ActQ8_32* xp = xq + b * 2 + (s >> 1);
        int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]);
        acc += (float)id * (wd * xp->d);
    }
    return sub_group_reduce_add(acc);
}

// Individual 100%-coalesced (ib = lane >> 1, hi_h = lane & 1) single-row IQ dot helpers (ZERO spill in 128-GRF!)
inline float dot_iq3s_c(global const uchar* row, global const ActQ8_32* xq, global const uint* gt, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 110;
        uchar scb = blk[106 + (ib >> 1)];
        float db = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
        uchar qh = blk[66 + ib];
        uint q4 = ld_u32_u16(blk + 2 + lane * 4); // 64B COALESCED!
        uint sg2 = ld_u16_al(blk + 74 + lane * 2); // 32B COALESCED!
        uchar sg0 = (uchar)(sg2 & 0xFFu), sg1 = (uchar)(sg2 >> 8);
        uint i0 = (q4 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 256u);
        uint i1 = ((q4 >> 8) & 0xFFu) | (((uint)qh << (7 - 2 * l0)) & 256u);
        uint i2 = ((q4 >> 16) & 0xFFu) | (((uint)qh << (6 - 2 * l0)) & 256u);
        uint i3 = (q4 >> 24) | (((uint)qh << (5 - 2 * l0)) & 256u);
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar(gt[i0], sg0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i1], sg0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i2], sg1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[i3], sg1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq3xxs_c(global const uchar* row, global const ActQ8_32* xq, global const uint* gt, global const uchar* ks, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 98;
        uint aux = ld_u32_u16(blk + 66 + ib * 4);
        float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        uint q4 = ld_u32_u16(blk + 2 + lane * 4); // 64B COALESCED!
        uchar s0 = ks[(aux >> (7 * l0)) & 127u], s1 = ks[(aux >> (7 * (l0 + 1))) & 127u];
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar(gt[q4 & 0xFFu], s0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[(q4 >> 8) & 0xFFu], s0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[(q4 >> 16) & 0xFFu], s1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar(gt[q4 >> 24], s1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq2xxs_c(global const uchar* row, global const ActQ8_32* xq, global const ulong* gt, global const uchar* ks, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 66;
        uint a0 = ld_u32_u16(blk + 2 + ib * 8), a1 = ld_u32_u16(blk + 6 + ib * 8);
        float db = ld_f16_al(blk) * (0.5f + (float)(a1 >> 28)) * 0.25f;
        ulong g0 = gt[(a0 >> (l0 * 8)) & 0xFFu], g1 = gt[(a0 >> ((l0 + 1) * 8)) & 0xFFu];
        uchar s0 = ks[(a1 >> (7 * l0)) & 127u], s1 = ks[(a1 >> (7 * (l0 + 1))) & 127u];
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0, s0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g0 >> 32), s0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)g1, s1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g1 >> 32), s1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq2xs_c(global const uchar* row, global const ActQ8_32* xq, global const ulong* gt, global const uchar* ks, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 74;
        uchar sc = blk[66 + ib];
        float db = ld_f16_al(blk) * (0.5f + (float)(hi_h ? (sc >> 4) : (sc & 15u))) * 0.25f;
        uint q32 = ld_u32_u16(blk + 2 + lane * 4); // 64B COALESCED!
        uint q0 = q32 & 0xFFFFu, q1 = q32 >> 16;
        ulong g0 = gt[q0 & 511u], g1 = gt[q1 & 511u];
        uchar s0 = ks[q0 >> 9], s1 = ks[q1 >> 9];
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0, s0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g0 >> 32), s0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)g1, s1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g1 >> 32), s1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq2s_c(global const uchar* row, global const ActQ8_32* xq, global const ulong* gt, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 82;
        uchar sc = blk[74 + ib], qh = blk[66 + ib];
        float db = ld_f16_al(blk) * (0.5f + (float)(hi_h ? (sc >> 4) : (sc & 15u))) * 0.25f;
        uint q2 = ld_u16_al(blk + 2 + lane * 2);  // 32B COALESCED!
        uint s2 = ld_u16_al(blk + 34 + lane * 2); // 32B COALESCED!
        ulong g0 = gt[(q2 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 0x300u)];
        ulong g1 = gt[(q2 >> 8) | (((uint)qh << (6 - 2 * l0)) & 0x300u)];
        uchar s0 = (uchar)(s2 & 0xFFu), s1 = (uchar)(s2 >> 8);
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0, s0, 0), xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g0 >> 32), s0, 4), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)g1, s1, 0), xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, apply_sign4_swar((uint)(g1 >> 32), s1, 4), xp->q[l0 * 2 + 3]);
        acc += (float)id * (db * xp->d);
    }
    return sub_group_reduce_add(acc);
}

inline float dot_iq1s_c(global const uchar* row, global const ActQ8_32* xq, global const ulong* gt, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 50;
        uint qh = ld_u16_al(blk + 34 + ib * 2);
        float dl = ld_f16_al(blk) * (float)(2 * ((qh >> 12) & 7u) + 1);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        uint q2 = ld_u16_al(blk + 2 + lane * 2); // 32B COALESCED!
        ulong g0 = gt[(q2 & 0xFFu) | (((qh >> (3 * l0)) & 7u) << 8)];
        ulong g1 = gt[(q2 >> 8) | (((qh >> (3 * (l0 + 1))) & 7u) << 8)];
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, (int)(uint)g0, xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)(g0 >> 32), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)g1, xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)(g1 >> 32), xp->q[l0 * 2 + 3]);
        acc += dl * ((float)id * xp->d + (hi_h ? 0.0f : (delta * xp->s)));
    }
    return sub_group_reduce_add(acc);
}

// IQ1_M: 56B/block = 32B qs + 16B qh + 8B sc. Same iq1s_grid (OFF_IQ1S), same lane->ib/l0 mapping.
// Sum of the 8 int8 activations in each of the two 8-value halves owned by a lane (l0 and l0+1).
// Needed because each IQ1_M grid entry has its own +/-0.125 delta.
inline int2 iq1m_sum8(global const ActQ8_32* xp, int l0) {
    int s0 = __builtin_IB_dp4a_ss(0, 0x01010101, xp->q[l0 * 2 + 0]);
    s0 = __builtin_IB_dp4a_ss(s0, 0x01010101, xp->q[l0 * 2 + 1]);
    int s1 = __builtin_IB_dp4a_ss(0, 0x01010101, xp->q[l0 * 2 + 2]);
    s1 = __builtin_IB_dp4a_ss(s1, 0x01010101, xp->q[l0 * 2 + 3]);
    return (int2)(s0, s1);
}

// id = 4x dp4a of grid values against the 16 activations owned by this lane.
inline float iq1m_dot_term(int id, global const ActQ8_32* xp, int l0, float dl, float d0, float d1) {
    int2 sm = iq1m_sum8(xp, l0);
    return dl * ((float)id * xp->d + xp->d * (d0 * (float)sm.x + d1 * (float)sm.y));
}

inline float dot_iq1m_c(global const uchar* row, global const ActQ8_32* xq, global const ulong* gt, int nb, int lane) {
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 56;
        // sc[0..3] (little-endian u16): super-scale assembled from the 4 high nibbles.
        uint sc0 = ld_u16_al(blk + 48), sc1 = ld_u16_al(blk + 50);
        uint sc2 = ld_u16_al(blk + 52), sc3 = ld_u16_al(blk + 54);
        ushort ss = (ushort)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        float dsuper = (float)as_half(ss);
        uint sc = ld_u16_al(blk + 48 + (ib >> 1) * 2);
        float dl = dsuper * (float)(2 * ((sc >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
        uchar qh = blk[32 + lane]; // qh[ib*2 + hi_h] -> l=0,1 or l=2,3
        float delta0 = (qh & 0x08u) ? -0.125f : 0.125f; // l=l0 (even)
        float delta1 = (qh & 0x80u) ? -0.125f : 0.125f; // l=l0+1 (odd)
        uint q2 = ld_u16_al(blk + lane * 2); // 32B COALESCED! qs[ib*4+l0], qs[ib*4+l0+1]
        ulong g0 = gt[(q2 & 0xFFu) | (((uint)qh << 8) & 0x700u)];
        ulong g1 = gt[(q2 >> 8) | (((uint)qh << 4) & 0x700u)];
        global const ActQ8_32* xp = xq + sb * 8 + ib;
        int id = __builtin_IB_dp4a_ss(0, (int)(uint)g0, xp->q[l0 * 2 + 0]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)(g0 >> 32), xp->q[l0 * 2 + 1]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)g1, xp->q[l0 * 2 + 2]);
        id = __builtin_IB_dp4a_ss(id, (int)(uint)(g1 >> 32), xp->q[l0 * 2 + 3]);
        // Each 8-value grid entry carries its own delta: scale its own activation sum.
        int2 sm = iq1m_sum8(xp, l0);
        acc += dl * ((float)id * xp->d + xp->d * (delta0 * (float)sm.x + delta1 * (float)sm.y));
    }
    return sub_group_reduce_add(acc);
}

// General linear_dp4a_sg16 (for Gate 2b tests on all IQ/Q2_0/IQ4_NL codecs!)
SG16 kernel void linear_dp4a_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global const uchar* iq_grids, global float* Y,
    int ggml_type, int N, int K, int M, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb32 = K >> 5, nb = K >> 8;
    global const uchar* ks = iq_grids + OFF_KSIGNS;
    for (int m = 0; m < M; ++m) {
        global const ActQ8_32* xm = Xq + (ulong)m * (ulong)nb32;
        float val = 0.0f;
        switch (ggml_type) {
            case 42: val = dot_q2_0_coalesced(row, xm, K, lane); break;
            case 40: val = dot_nvfp4_coalesced(row, xm, K, lane); break;
            case 20: val = dot_iq4_nl_coalesced(row, xm, K, lane); break;
            case 19: val = dot_iq1s_c(row, xm, (global const ulong*)(iq_grids + OFF_IQ1S), nb, lane); break;
            case 29: val = dot_iq1m_c(row, xm, (global const ulong*)(iq_grids + OFF_IQ1S), nb, lane); break;
            case 16: val = dot_iq2xxs_c(row, xm, (global const ulong*)(iq_grids + OFF_IQ2XXS), ks, nb, lane); break;
            case 17: val = dot_iq2xs_c(row, xm, (global const ulong*)(iq_grids + OFF_IQ2XS), ks, nb, lane); break;
            case 22: val = dot_iq2s_c(row, xm, (global const ulong*)(iq_grids + OFF_IQ2S), nb, lane); break;
            case 18: val = dot_iq3xxs_c(row, xm, (global const uint*)(iq_grids + OFF_IQ3XXS), ks, nb, lane); break;
            case 21: val = dot_iq3s_c(row, xm, (global const uint*)(iq_grids + OFF_IQ3S), nb, lane); break;
            default: break;
        }
        if (lane == 0) Y[(ulong)m * (ulong)N + r] = val;
    }
}

// ============================================================================
// 5. DEDICATED SPILL-FREE, SLM-CACHED PER-CODEC M=1 MoE KERNELS (128-GRF!)
//    Caches IQ codebook (1-8 KB) in SLM -> ZERO global scattered LUT gathers!
// ============================================================================

SG16 kernel void moe_gu_iq3s_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    ulong exp_bytes, ulong row_bytes)
{
    local uint sh_gt[512];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const uint* g_src = (global const uint*)(iq_grids + OFF_IQ3S);
    for (int i = tid; i < 512; i += lsz) sh_gt[i] = g_src[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int pid = (int)get_group_id(0);
    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < 9; ++sb) {
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
        float xd = xp->d;

        global const uchar* bg = rg + (ulong)sb * 110;
        uchar scg = bg[106 + (ib >> 1)], qhg = bg[66 + ib];
        float dbg = ld_f16_al(bg) * (float)(1 + 2 * ((ib & 1) ? (scg >> 4) : (scg & 15u)));
        uint q4g = ld_u32_u16(bg + 2 + lane * 4), s2g = ld_u16_al(bg + 74 + lane * 2);
        uchar sg0 = (uchar)(s2g & 0xFFu), sg1 = (uchar)(s2g >> 8);
        int idg = __builtin_IB_dp4a_ss(0, apply_sign4_swar(sh_gt[(q4g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 256u)], sg0, 0), x0);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[((q4g >> 8) & 0xFFu) | (((uint)qhg << (7 - 2 * l0)) & 256u)], sg0, 4), x1);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[((q4g >> 16) & 0xFFu) | (((uint)qhg << (6 - 2 * l0)) & 256u)], sg1, 0), x2);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[(q4g >> 24) | (((uint)qhg << (5 - 2 * l0)) & 256u)], sg1, 4), x3);
        ag += (float)idg * (dbg * xd);

        global const uchar* bu = ru + (ulong)sb * 110;
        uchar scu = bu[106 + (ib >> 1)], qhu = bu[66 + ib];
        float dbu = ld_f16_al(bu) * (float)(1 + 2 * ((ib & 1) ? (scu >> 4) : (scu & 15u)));
        uint q4u = ld_u32_u16(bu + 2 + lane * 4), s2u = ld_u16_al(bu + 74 + lane * 2);
        uchar su0 = (uchar)(s2u & 0xFFu), su1 = (uchar)(s2u >> 8);
        int idu = __builtin_IB_dp4a_ss(0, apply_sign4_swar(sh_gt[(q4u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 256u)], su0, 0), x0);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[((q4u >> 8) & 0xFFu) | (((uint)qhu << (7 - 2 * l0)) & 256u)], su0, 4), x1);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[((q4u >> 16) & 0xFFu) | (((uint)qhu << (6 - 2 * l0)) & 256u)], su1, 0), x2);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[(q4u >> 24) | (((uint)qhu << (5 - 2 * l0)) & 256u)], su1, 4), x3);
        au += (float)idu * (dbu * xd);
    }
    float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

SG16 kernel void moe_gu_iq3xxs_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    ulong exp_bytes, ulong row_bytes)
{
    local uint sh_gt[256];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const uint* g_src = (global const uint*)(iq_grids + OFF_IQ3XXS);
    global const uchar* k_src = iq_grids + OFF_KSIGNS;
    for (int i = tid; i < 256; i += lsz) sh_gt[i] = g_src[i];
    for (int i = tid; i < 128; i += lsz) sh_ks[i] = k_src[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int pid = (int)get_group_id(0);
    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < 9; ++sb) {
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
        float xd = xp->d;

        global const uchar* bg = rg + (ulong)sb * 98;
        uint auxg = ld_u32_u16(bg + 66 + ib * 4), q4g = ld_u32_u16(bg + 2 + lane * 4);
        float dbg = ld_f16_al(bg) * (0.5f + (float)(auxg >> 28)) * 0.5f;
        uchar s0g = sh_ks[(auxg >> (7 * l0)) & 127u], s1g = sh_ks[(auxg >> (7 * (l0 + 1))) & 127u];
        int idg = __builtin_IB_dp4a_ss(0, apply_sign4_swar(sh_gt[q4g & 0xFFu], s0g, 0), x0);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[(q4g >> 8) & 0xFFu], s0g, 4), x1);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[(q4g >> 16) & 0xFFu], s1g, 0), x2);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar(sh_gt[q4g >> 24], s1g, 4), x3);
        ag += (float)idg * (dbg * xd);

        global const uchar* bu = ru + (ulong)sb * 98;
        uint auxu = ld_u32_u16(bu + 66 + ib * 4), q4u = ld_u32_u16(bu + 2 + lane * 4);
        float dbu = ld_f16_al(bu) * (0.5f + (float)(auxu >> 28)) * 0.5f;
        uchar s0u = sh_ks[(auxu >> (7 * l0)) & 127u], s1u = sh_ks[(auxu >> (7 * (l0 + 1))) & 127u];
        int idu = __builtin_IB_dp4a_ss(0, apply_sign4_swar(sh_gt[q4u & 0xFFu], s0u, 0), x0);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[(q4u >> 8) & 0xFFu], s0u, 4), x1);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[(q4u >> 16) & 0xFFu], s1u, 0), x2);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar(sh_gt[q4u >> 24], s1u, 4), x3);
        au += (float)idu * (dbu * xd);
    }
    float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

SG16 kernel void moe_gu_iq2xxs_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    ulong exp_bytes, ulong row_bytes)
{
    local ulong sh_gt[256];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const ulong* g_src = (global const ulong*)(iq_grids + OFF_IQ2XXS);
    global const uchar* k_src = iq_grids + OFF_KSIGNS;
    for (int i = tid; i < 256; i += lsz) sh_gt[i] = g_src[i];
    for (int i = tid; i < 128; i += lsz) sh_ks[i] = k_src[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int pid = (int)get_group_id(0);
    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < 9; ++sb) {
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
        float xd = xp->d;

        global const uchar* bg = rg + (ulong)sb * 66;
        uint a0g = ld_u32_u16(bg + 2 + ib * 8), a1g = ld_u32_u16(bg + 6 + ib * 8);
        float dbg = ld_f16_al(bg) * (0.5f + (float)(a1g >> 28)) * 0.25f;
        ulong g0g = sh_gt[(a0g >> (l0 * 8)) & 0xFFu], g1g = sh_gt[(a0g >> ((l0 + 1) * 8)) & 0xFFu];
        uchar s0g = sh_ks[(a1g >> (7 * l0)) & 127u], s1g = sh_ks[(a1g >> (7 * (l0 + 1))) & 127u];
        int idg = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0g, s0g, 0), x0);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g0g >> 32), s0g, 4), x1);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)g1g, s1g, 0), x2);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g1g >> 32), s1g, 4), x3);
        ag += (float)idg * (dbg * xd);

        global const uchar* bu = ru + (ulong)sb * 66;
        uint a0u = ld_u32_u16(bu + 2 + ib * 8), a1u = ld_u32_u16(bu + 6 + ib * 8);
        float dbu = ld_f16_al(bu) * (0.5f + (float)(a1u >> 28)) * 0.25f;
        ulong g0u = sh_gt[(a0u >> (l0 * 8)) & 0xFFu], g1u = sh_gt[(a0u >> ((l0 + 1) * 8)) & 0xFFu];
        uchar s0u = sh_ks[(a1u >> (7 * l0)) & 127u], s1u = sh_ks[(a1u >> (7 * (l0 + 1))) & 127u];
        int idu = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0u, s0u, 0), x0);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g0u >> 32), s0u, 4), x1);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)g1u, s1u, 0), x2);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g1u >> 32), s1u, 4), x3);
        au += (float)idu * (dbu * xd);
    }
    float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

SG16 kernel void moe_gu_iq2xs_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    ulong exp_bytes, ulong row_bytes)
{
    local ulong sh_gt[512];
    local uchar sh_ks[128];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const ulong* g_src = (global const ulong*)(iq_grids + OFF_IQ2XS);
    global const uchar* k_src = iq_grids + OFF_KSIGNS;
    for (int i = tid; i < 512; i += lsz) sh_gt[i] = g_src[i];
    for (int i = tid; i < 128; i += lsz) sh_ks[i] = k_src[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int pid = (int)get_group_id(0);
    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < 9; ++sb) {
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
        float xd = xp->d;

        global const uchar* bg = rg + (ulong)sb * 74;
        uchar scg = bg[66 + ib];
        float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
        uint q32g = ld_u32_u16(bg + 2 + lane * 4);
        uint q0g = q32g & 0xFFFFu, q1g = q32g >> 16;
        ulong g0g = sh_gt[q0g & 511u], g1g = sh_gt[q1g & 511u];
        uchar s0g = sh_ks[q0g >> 9], s1g = sh_ks[q1g >> 9];
        int idg = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0g, s0g, 0), x0);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g0g >> 32), s0g, 4), x1);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)g1g, s1g, 0), x2);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g1g >> 32), s1g, 4), x3);
        ag += (float)idg * (dbg * xd);

        global const uchar* bu = ru + (ulong)sb * 74;
        uchar scu = bu[66 + ib];
        float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
        uint q32u = ld_u32_u16(bu + 2 + lane * 4);
        uint q0u = q32u & 0xFFFFu, q1u = q32u >> 16;
        ulong g0u = sh_gt[q0u & 511u], g1u = sh_gt[q1u & 511u];
        uchar s0u = sh_ks[q0u >> 9], s1u = sh_ks[q1u >> 9];
        int idu = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0u, s0u, 0), x0);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g0u >> 32), s0u, 4), x1);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)g1u, s1u, 0), x2);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g1u >> 32), s1u, 4), x3);
        au += (float)idu * (dbu * xd);
    }
    float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

SG16 kernel void moe_gu_iq2s_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    ulong exp_bytes, ulong row_bytes)
{
    local ulong sh_gt[1024];
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    global const ulong* g_src = (global const ulong*)(iq_grids + OFF_IQ2S);
    for (int i = tid; i < 1024; i += lsz) sh_gt[i] = g_src[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int pid = (int)get_group_id(0);
    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    float ag = 0.0f, au = 0.0f;
    for (int sb = 0; sb < 9; ++sb) {
        global const ActQ8_32* xp = Xq + sb * 8 + ib;
        int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
        float xd = xp->d;

        global const uchar* bg = rg + (ulong)sb * 82;
        uchar scg = bg[74 + ib], qhg = bg[66 + ib];
        float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
        uint q2g = ld_u16_al(bg + 2 + lane * 2), s2g = ld_u16_al(bg + 34 + lane * 2);
        ulong g0g = sh_gt[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 0x300u)];
        ulong g1g = sh_gt[(q2g >> 8) | (((uint)qhg << (6 - 2 * l0)) & 0x300u)];
        uchar s0g = (uchar)(s2g & 0xFFu), s1g = (uchar)(s2g >> 8);
        int idg = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0g, s0g, 0), x0);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g0g >> 32), s0g, 4), x1);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)g1g, s1g, 0), x2);
        idg = __builtin_IB_dp4a_ss(idg, apply_sign4_swar((uint)(g1g >> 32), s1g, 4), x3);
        ag += (float)idg * (dbg * xd);

        global const uchar* bu = ru + (ulong)sb * 82;
        uchar scu = bu[74 + ib], qhu = bu[66 + ib];
        float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
        uint q2u = ld_u16_al(bu + 2 + lane * 2), s2u = ld_u16_al(bu + 34 + lane * 2);
        ulong g0u = sh_gt[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 0x300u)];
        ulong g1u = sh_gt[(q2u >> 8) | (((uint)qhu << (6 - 2 * l0)) & 0x300u)];
        uchar s0u = (uchar)(s2u & 0xFFu), s1u = (uchar)(s2u >> 8);
        int idu = __builtin_IB_dp4a_ss(0, apply_sign4_swar((uint)g0u, s0u, 0), x0);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g0u >> 32), s0u, 4), x1);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)g1u, s1u, 0), x2);
        idu = __builtin_IB_dp4a_ss(idu, apply_sign4_swar((uint)(g1u >> 32), s1u, 4), x3);
        au += (float)idu * (dbu * xd);
    }
    float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

#define DEFINE_MOE_GU_M1(NAME, EXPR_G, EXPR_U) \
SG16 kernel void moe_gu_##NAME##_m1_sg16( \
    global const uchar* exps_base, global const int* topk_idx, \
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    int pid = (int)get_group_id(0); \
    int nsg = (int)get_local_size(0) >> 4; \
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4); \
    int lane = (int)get_local_id(0) & 15; \
    if (j >= 1152) return; \
    global const uchar* eb = exps_base + (ulong)topk_idx[pid] * exp_bytes; \
    global const uchar* rg = eb + (ulong)j * row_bytes; \
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes; \
    float gv = (EXPR_G); \
    float uv = (EXPR_U); \
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv); \
}

DEFINE_MOE_GU_M1(iq1s,
    dot_iq1s_c(rg, Xq, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane),
    dot_iq1s_c(ru, Xq, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane))

DEFINE_MOE_GU_M1(iq1m,
    dot_iq1m_c(rg, Xq, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane),
    dot_iq1m_c(ru, Xq, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane))

SG16 kernel void moe_dn_iq4nl_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs,
    ulong exp_bytes, ulong row_bytes, int P)
{
    int pid = (int)get_group_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (pid >= P || r >= 2304) return;
    global const uchar* row = exps_base + (ulong)topk_idx[pid] * exp_bytes + (ulong)r * row_bytes;
    float val = dot_iq4_nl_coalesced(row, Hq + (ulong)pid * 36ul, 1152, lane);
    if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = val * topk_w[pid];
}

SG16 kernel void moe_dn_q2_0_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs,
    ulong exp_bytes, ulong row_bytes, int P)
{
    int pid = (int)get_group_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (pid >= P || r >= 2304) return;
    global const uchar* row = exps_base + (ulong)topk_idx[pid] * exp_bytes + (ulong)r * row_bytes;
    float val = dot_q2_0_coalesced(row, Hq + (ulong)pid * 36ul, 1152, lane);
    if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = val * topk_w[pid];
}

// ============================================================================
// 6. ON-GPU EXPERT GROUPING (Zero Host Sync! Torque-Graph Safe!)
// ============================================================================

SG16 kernel void moe_plan_sg16(
    global const int* topk_idx, global int* u_exp, global int* u_off, global int* u_cnt,
    global int* sorted_pids, global int* n_uniq_out, int P, int first_exp, int exp_count)
{
    local int cnt[128];
    local int off[128];
    local int cur[128];
    int tid = (int)get_local_id(0);
    if (tid < 128) cnt[tid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = tid; i < P; i += 256) {
        int e = topk_idx[i] - first_exp;
        if ((uint)e < (uint)exp_count) atomic_inc(&cnt[e]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        int running = 0, nu = 0;
        for (int e = 0; e < exp_count; ++e) {
            int c = cnt[e];
            off[e] = running; cur[e] = running;
            if (c > 0) { u_exp[nu] = e; u_off[nu] = running; u_cnt[nu] = c; nu += 1; }
            running += c;
        }
        n_uniq_out[0] = nu;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = tid; i < P; i += 256) {
        int e = topk_idx[i] - first_exp;
        if ((uint)e < (uint)exp_count) sorted_pids[atomic_inc(&cur[e])] = i;
    }
}

// ---- Zero-Spill Scalar TM=4 + SLM-Cached IQ-Grid Grouped MoE Kernels (128-GRF, 0.000e0 bit-exact!) ----
// Eliminates private float ag[8]/au[8]/pids[8] scratch spills that slowed M=4 verify to 1.43 ms/v!

#define MOE_GU_GRP4_BODY(NAME, INIT_SLM, ...) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const ActQ8_32* Xq, \
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int tid = (int)get_local_id(0); \
    int lsz = (int)get_local_size(0); \
    INIT_SLM \
    int nsg = lsz >> 4; \
    int j = (int)get_group_id(1) * nsg + (tid >> 4); \
    int lane = tid & 15; \
    if (j >= 1152) return; \
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug]; \
    global const uchar* eb = exps_base + (ulong)e * exp_bytes; \
    global const uchar* rg = eb + (ulong)j * row_bytes; \
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes; \
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2; \
    if (cnt <= 2) { \
        int pid[2] = { sorted_pids[off], cnt == 2 ? sorted_pids[off + 1] : 0 }; \
        ulong token_base[2] = { (ulong)(pid[0] >> 3) * 72ul, (ulong)(pid[1] >> 3) * 72ul }; \
        float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f}; \
        for (int sb = 0; sb < 9; ++sb) { \
            __VA_ARGS__ \
            int sbi = sb * 8 + ib; \
            _Pragma("unroll") for (int t = 0; t < 2; ++t) { \
                if (t < cnt) { \
                    global const ActQ8_32* xp = Xq + token_base[t] + sbi; \
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3]; \
                    float xd = xp->d; \
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
                } \
            } \
        } \
        _Pragma("unroll") for (int t = 0; t < 2; ++t) { \
            if (t < cnt) { \
                float gv = sub_group_reduce_add(ag[t]), uv = sub_group_reduce_add(au[t]); \
                if (lane == 0) h_act[(ulong)pid[t] * 1152 + j] = situ_act(gv, uv); \
            } \
        } \
        return; \
    } \
    for (int c0 = 0; c0 < cnt; c0 += 4) { \
        int mt = min(4, cnt - c0); \
        int p0 = sorted_pids[off + c0]; \
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0; \
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0; \
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0; \
        ulong tb0 = (ulong)(p0 >> 3) * 72ul; \
        ulong tb1 = (ulong)(p1 >> 3) * 72ul; \
        ulong tb2 = (ulong)(p2 >> 3) * 72ul; \
        ulong tb3 = (ulong)(p3 >> 3) * 72ul; \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f; \
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f; \
        for (int sb = 0; sb < 9; ++sb) { \
            __VA_ARGS__ \
            int sbi = sb * 8 + ib; \
            global const ActQ8_32* xp = Xq + tb0 + sbi; \
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3]; \
            float xd = xp->d; \
            ag0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
            au0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
            if (mt > 1) { \
                xp = Xq + tb1 + sbi; \
                x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
                au1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
            } \
            if (mt > 2) { \
                xp = Xq + tb2 + sbi; \
                x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag2 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
                au2 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
            } \
            if (mt > 3) { \
                xp = Xq + tb3 + sbi; \
                x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag3 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
                au3 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
            } \
        } \
        float gv = sub_group_reduce_add(ag0), uv = sub_group_reduce_add(au0); \
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv, uv); \
        if (mt > 1) { gv = sub_group_reduce_add(ag1); uv = sub_group_reduce_add(au1); if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 2) { gv = sub_group_reduce_add(ag2); uv = sub_group_reduce_add(au2); if (lane == 0) h_act[(ulong)p2 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 3) { gv = sub_group_reduce_add(ag3); uv = sub_group_reduce_add(au3); if (lane == 0) h_act[(ulong)p3 * 1152 + j] = situ_act(gv, uv); } \
    } \
}

#define DP_SLM_IQ3S \
    local uint gt[512]; \
    { global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3S); \
      for (int i = tid; i < 512; i += lsz) gt[i] = gs[i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define DP_SLM_IQ3XXS \
    local uint gt[256]; local uchar ks[128]; \
    { global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3XXS); \
      for (int i = tid; i < 256; i += lsz) gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += lsz) ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define DP_SLM_IQ2XXS \
    local ulong gt[256]; local uchar ks[128]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XXS); \
      for (int i = tid; i < 256; i += lsz) gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += lsz) ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define DP_SLM_IQ2XS \
    local ulong gt[512]; local uchar ks[128]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XS); \
      for (int i = tid; i < 512; i += lsz) gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += lsz) ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define DP_SLM_IQ2S \
    local ulong gt[1024]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2S); \
      for (int i = tid; i < 1024; i += lsz) gt[i] = gs[i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

MOE_GU_GRP4_BODY(moe_gu_grp_iq3s_sg16, DP_SLM_IQ3S,
    global const uchar* bg = rg + (ulong)sb * 110;
    uchar scg = bg[106 + (ib >> 1)], qhg = bg[66 + ib];
    float dbg = ld_f16_al(bg) * (float)(1 + 2 * ((ib & 1) ? (scg >> 4) : (scg & 15u)));
    uint q4g = ld_u32_u16(bg + 2 + lane * 4), s2g = ld_u16_al(bg + 74 + lane * 2);
    uchar sg0 = (uchar)(s2g & 0xFFu), sg1 = (uchar)(s2g >> 8);
    int wg0 = apply_sign4_swar(gt[(q4g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 256u)], sg0, 0);
    int wg1 = apply_sign4_swar(gt[((q4g >> 8) & 0xFFu) | (((uint)qhg << (7 - 2 * l0)) & 256u)], sg0, 4);
    int wg2 = apply_sign4_swar(gt[((q4g >> 16) & 0xFFu) | (((uint)qhg << (6 - 2 * l0)) & 256u)], sg1, 0);
    int wg3 = apply_sign4_swar(gt[(q4g >> 24) | (((uint)qhg << (5 - 2 * l0)) & 256u)], sg1, 4);

    global const uchar* bu = ru + (ulong)sb * 110;
    uchar scu = bu[106 + (ib >> 1)], qhu = bu[66 + ib];
    float dbu = ld_f16_al(bu) * (float)(1 + 2 * ((ib & 1) ? (scu >> 4) : (scu & 15u)));
    uint q4u = ld_u32_u16(bu + 2 + lane * 4), s2u = ld_u16_al(bu + 74 + lane * 2);
    uchar su0 = (uchar)(s2u & 0xFFu), su1 = (uchar)(s2u >> 8);
    int wu0 = apply_sign4_swar(gt[(q4u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 256u)], su0, 0);
    int wu1 = apply_sign4_swar(gt[((q4u >> 8) & 0xFFu) | (((uint)qhu << (7 - 2 * l0)) & 256u)], su0, 4);
    int wu2 = apply_sign4_swar(gt[((q4u >> 16) & 0xFFu) | (((uint)qhu << (6 - 2 * l0)) & 256u)], su1, 0);
    int wu3 = apply_sign4_swar(gt[(q4u >> 24) | (((uint)qhu << (5 - 2 * l0)) & 256u)], su1, 4);
)

#define ZEINK_GU_IQ3XXS(NAME, PACKED) \
MOE_GU_GRP4_BODY(NAME, DP_SLM_IQ3XXS, \
    global const uchar* bg = (PACKED) ? eb + ((ulong)(j) & ~15ul) * row_bytes + (ulong)sb * 1568 : rg + (ulong)sb * 98; \
    uint auxg = ld_u32_u16(bg + ((PACKED) ? 1056 + (j & 15) * 32 : 66) + ib * 4); uint q4g = ld_u32_u16(bg + ((PACKED) ? 32 + (j & 15) * 64 : 2) + lane * 4); \
    float dbg = ld_f16_al(bg + ((PACKED) ? 2 * (j & 15) : 0)) * (0.5f + (float)(auxg >> 28)) * 0.5f; \
    uchar s0g = ks[(auxg >> (7 * l0)) & 127u], s1g = ks[(auxg >> (7 * (l0 + 1))) & 127u]; \
    int wg0 = apply_sign4_swar(gt[q4g & 0xFFu], s0g, 0), wg1 = apply_sign4_swar(gt[(q4g >> 8) & 0xFFu], s0g, 4); \
    int wg2 = apply_sign4_swar(gt[(q4g >> 16) & 0xFFu], s1g, 0), wg3 = apply_sign4_swar(gt[q4g >> 24], s1g, 4); \
 \
    global const uchar* bu = (PACKED) ? eb + ((ulong)(1152 + j) & ~15ul) * row_bytes + (ulong)sb * 1568 : ru + (ulong)sb * 98; \
    uint auxu = ld_u32_u16(bu + ((PACKED) ? 1056 + (j & 15) * 32 : 66) + ib * 4); uint q4u = ld_u32_u16(bu + ((PACKED) ? 32 + (j & 15) * 64 : 2) + lane * 4); \
    float dbu = ld_f16_al(bu + ((PACKED) ? 2 * (j & 15) : 0)) * (0.5f + (float)(auxu >> 28)) * 0.5f; \
    uchar s0u = ks[(auxu >> (7 * l0)) & 127u], s1u = ks[(auxu >> (7 * (l0 + 1))) & 127u]; \
    int wu0 = apply_sign4_swar(gt[q4u & 0xFFu], s0u, 0), wu1 = apply_sign4_swar(gt[(q4u >> 8) & 0xFFu], s0u, 4); \
    int wu2 = apply_sign4_swar(gt[(q4u >> 16) & 0xFFu], s1u, 0), wu3 = apply_sign4_swar(gt[q4u >> 24], s1u, 4); \
)

ZEINK_GU_IQ3XXS(moe_gu_grp_iq3xxs_sg16, false)
ZEINK_GU_IQ3XXS(moe_gu_grp_zeink_iq3xxs, true)
#undef ZEINK_GU_IQ3XXS

#define ZEINK_GU_IQ2XXS(NAME, PACKED) \
MOE_GU_GRP4_BODY(NAME, DP_SLM_IQ2XXS, \
    global const uchar* bg = PACKED ? eb + ((ulong)(j) & ~31ul) * row_bytes + (ulong)sb * 2112 : rg + (ulong)sb * 66; \
    uint a0g = ld_u32_u16(bg + (PACKED ? (64 + (j & 31) * 32 + ib * 4) : (2 + ib * 8))), a1g = ld_u32_u16(bg + (PACKED ? (1088 + (j & 31) * 32 + ib * 4) : (6 + ib * 8))); \
    float dbg = ld_f16_al(bg + (PACKED ? 2 * (j & 31) : 0)) * (0.5f + (float)(a1g >> 28)) * 0.25f; \
    ulong g0g = gt[(a0g >> (l0 * 8)) & 0xFFu], g1g = gt[(a0g >> ((l0 + 1) * 8)) & 0xFFu]; \
    uchar s0g = ks[(a1g >> (7 * l0)) & 127u], s1g = ks[(a1g >> (7 * (l0 + 1))) & 127u]; \
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4); \
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4); \
 \
    global const uchar* bu = PACKED ? eb + ((ulong)(1152 + j) & ~31ul) * row_bytes + (ulong)sb * 2112 : ru + (ulong)sb * 66; \
    uint a0u = ld_u32_u16(bu + (PACKED ? (64 + (j & 31) * 32 + ib * 4) : (2 + ib * 8))), a1u = ld_u32_u16(bu + (PACKED ? (1088 + (j & 31) * 32 + ib * 4) : (6 + ib * 8))); \
    float dbu = ld_f16_al(bu + (PACKED ? 2 * (j & 31) : 0)) * (0.5f + (float)(a1u >> 28)) * 0.25f; \
    ulong g0u = gt[(a0u >> (l0 * 8)) & 0xFFu], g1u = gt[(a0u >> ((l0 + 1) * 8)) & 0xFFu]; \
    uchar s0u = ks[(a1u >> (7 * l0)) & 127u], s1u = ks[(a1u >> (7 * (l0 + 1))) & 127u]; \
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4); \
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4); \
)

ZEINK_GU_IQ2XXS(moe_gu_grp_iq2xxs_sg16, false)
ZEINK_GU_IQ2XXS(moe_gu_grp_zeink_iq2xxs, true)
#undef ZEINK_GU_IQ2XXS

#define ZEINK_GU_IQ2XS(NAME, PACKED) \
MOE_GU_GRP4_BODY(NAME, DP_SLM_IQ2XS, \
    global const uchar* bg = PACKED ? eb + ((ulong)(j) & ~31ul) * row_bytes + (ulong)sb * 2368 : rg + (ulong)sb * 74; \
    uchar scg = bg[PACKED ? (2112 + (j & 31) * 8 + ib) : (66 + ib)]; \
    float dbg = ld_f16_al(bg + (PACKED ? 2 * (j & 31) : 0)) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f; \
    uint q32g = ld_u32_u16(bg + (PACKED ? (64 + (j & 31) * 64 + lane * 4) : (2 + lane * 4))); \
    uint q0g = q32g & 0xFFFFu, q1g = q32g >> 16; \
    ulong g0g = gt[q0g & 511u], g1g = gt[q1g & 511u]; \
    uchar s0g = ks[q0g >> 9], s1g = ks[q1g >> 9]; \
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4); \
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4); \
 \
    global const uchar* bu = PACKED ? eb + ((ulong)(1152 + j) & ~31ul) * row_bytes + (ulong)sb * 2368 : ru + (ulong)sb * 74; \
    uchar scu = bu[PACKED ? (2112 + (j & 31) * 8 + ib) : (66 + ib)]; \
    float dbu = ld_f16_al(bu + (PACKED ? 2 * (j & 31) : 0)) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f; \
    uint q32u = ld_u32_u16(bu + (PACKED ? (64 + (j & 31) * 64 + lane * 4) : (2 + lane * 4))); \
    uint q0u = q32u & 0xFFFFu, q1u = q32u >> 16; \
    ulong g0u = gt[q0u & 511u], g1u = gt[q1u & 511u]; \
    uchar s0u = ks[q0u >> 9], s1u = ks[q1u >> 9]; \
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4); \
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4); \
)

ZEINK_GU_IQ2XS(moe_gu_grp_iq2xs_sg16, false)
ZEINK_GU_IQ2XS(moe_gu_grp_zeink_iq2xs, true)
#undef ZEINK_GU_IQ2XS

MOE_GU_GRP4_BODY(moe_gu_grp_iq2s_sg16, DP_SLM_IQ2S,
    global const uchar* bg = rg + (ulong)sb * 82;
    uchar scg = bg[74 + ib], qhg = bg[66 + ib];
    float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
    uint q2g = ld_u16_al(bg + 2 + lane * 2), s2g = ld_u16_al(bg + 34 + lane * 2);
    ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 0x300u)];
    ulong g1g = gt[(q2g >> 8) | (((uint)qhg << (6 - 2 * l0)) & 0x300u)];
    uchar s0g = (uchar)(s2g & 0xFFu), s1g = (uchar)(s2g >> 8);
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);

    global const uchar* bu = ru + (ulong)sb * 82;
    uchar scu = bu[74 + ib], qhu = bu[66 + ib];
    float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
    uint q2u = ld_u16_al(bu + 2 + lane * 2), s2u = ld_u16_al(bu + 34 + lane * 2);
    ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 0x300u)];
    ulong g1u = gt[(q2u >> 8) | (((uint)qhu << (6 - 2 * l0)) & 0x300u)];
    uchar s0u = (uchar)(s2u & 0xFFu), s1u = (uchar)(s2u >> 8);
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);
)

MOE_GU_GRP4_BODY(moe_gu_grp_zeink_iq2s, DP_SLM_IQ2S,
    global const uchar* bg = eb + ((ulong)(j) & ~31ul) * row_bytes + (ulong)sb * 2624;
    uchar scg = bg[2368 + (j & 31) * 8 + ib], qhg = bg[2112 + (j & 31) * 8 + ib];
    float dbg = ld_f16_al(bg + 2 * (j & 31)) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
    uint q2g = ld_u16_al(bg + 64 + (j & 31) * 32 + lane * 2), s2g = ld_u16_al(bg + 1088 + (j & 31) * 32 + lane * 2);
    ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 0x300u)];
    ulong g1g = gt[(q2g >> 8) | (((uint)qhg << (6 - 2 * l0)) & 0x300u)];
    uchar s0g = (uchar)(s2g & 0xFFu), s1g = (uchar)(s2g >> 8);
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);

    global const uchar* bu = eb + ((ulong)(1152 + j) & ~31ul) * row_bytes + (ulong)sb * 2624;
    uchar scu = bu[2368 + (j & 31) * 8 + ib], qhu = bu[2112 + (j & 31) * 8 + ib];
    float dbu = ld_f16_al(bu + 2 * (j & 31)) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
    uint q2u = ld_u16_al(bu + 64 + (j & 31) * 32 + lane * 2), s2u = ld_u16_al(bu + 1088 + (j & 31) * 32 + lane * 2);
    ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 0x300u)];
    ulong g1u = gt[(q2u >> 8) | (((uint)qhu << (6 - 2 * l0)) & 0x300u)];
    uchar s0u = (uchar)(s2u & 0xFFu), s1u = (uchar)(s2u >> 8);
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);
)

#define ZEINK_GU_IQ1S(NAME, PACKED) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const ActQ8_32* Xq, \
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int nsg = (int)get_local_size(0) >> 4; \
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4); \
    int lane = (int)get_local_id(0) & 15; \
    if (j >= 1152) return; \
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug]; \
    global const uchar* eb = exps_base + (ulong)e * exp_bytes; \
    global const uchar* rg = eb + (ulong)j * row_bytes; \
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes; \
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S); \
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2; \
 \
    for (int c0 = 0; c0 < cnt; c0 += 4) { \
        int mt = min(4, cnt - c0); \
        int p0 = sorted_pids[off + c0]; \
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0; \
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0; \
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0; \
        ulong tb0 = (ulong)(p0 >> 3) * 72ul; \
        ulong tb1 = (ulong)(p1 >> 3) * 72ul; \
        ulong tb2 = (ulong)(p2 >> 3) * 72ul; \
        ulong tb3 = (ulong)(p3 >> 3) * 72ul; \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f; \
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f; \
        for (int sb = 0; sb < 9; ++sb) { \
            global const uchar* bg = PACKED ? eb + ((ulong)(j) & ~31ul) * row_bytes + (ulong)sb * 1600 : rg + (ulong)sb * 50; \
            uint qhg = ld_u16_al(bg + (PACKED ? (1088 + (j & 31) * 16 + ib * 2) : (34 + ib * 2))), q2g = ld_u16_al(bg + (PACKED ? (64 + (j & 31) * 32 + lane * 2) : (2 + lane * 2))); \
            float dlg = ld_f16_al(bg + (PACKED ? 2 * (j & 31) : 0)) * (float)(2 * ((qhg >> 12) & 7u) + 1); \
            float deltag = (qhg & 0x8000u) ? -0.125f : 0.125f; \
            ulong g0g = gt[(q2g & 0xFFu) | (((qhg >> (3 * l0)) & 7u) << 8)]; \
            ulong g1g = gt[(q2g >> 8) | (((qhg >> (3 * (l0 + 1))) & 7u) << 8)]; \
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32); \
 \
            global const uchar* bu = PACKED ? eb + ((ulong)(1152 + j) & ~31ul) * row_bytes + (ulong)sb * 1600 : ru + (ulong)sb * 50; \
            uint qhu = ld_u16_al(bu + (PACKED ? (1088 + (j & 31) * 16 + ib * 2) : (34 + ib * 2))), q2u = ld_u16_al(bu + (PACKED ? (64 + (j & 31) * 32 + lane * 2) : (2 + lane * 2))); \
            float dlu = ld_f16_al(bu + (PACKED ? 2 * (j & 31) : 0)) * (float)(2 * ((qhu >> 12) & 7u) + 1); \
            float deltau = (qhu & 0x8000u) ? -0.125f : 0.125f; \
            ulong g0u = gt[(q2u & 0xFFu) | (((qhu >> (3 * l0)) & 7u) << 8)]; \
            ulong g1u = gt[(q2u >> 8) | (((qhu >> (3 * (l0 + 1))) & 7u) << 8)]; \
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32); \
 \
            int sbi = sb * 8 + ib; \
            global const ActQ8_32* xp = Xq + tb0 + sbi; \
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3]; \
            float xd = xp->d, xs = hi_h ? 0.0f : xp->s; \
            ag0 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs); \
            au0 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs); \
            if (mt > 1) { \
                xp = Xq + tb1 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; xs = hi_h ? 0.0f : xp->s; \
                ag1 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs); \
                au1 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs); \
            } \
            if (mt > 2) { \
                xp = Xq + tb2 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; xs = hi_h ? 0.0f : xp->s; \
                ag2 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs); \
                au2 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs); \
            } \
            if (mt > 3) { \
                xp = Xq + tb3 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; xs = hi_h ? 0.0f : xp->s; \
                ag3 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs); \
                au3 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs); \
            } \
        } \
        float gv = sub_group_reduce_add(ag0), uv = sub_group_reduce_add(au0); \
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv, uv); \
        if (mt > 1) { gv = sub_group_reduce_add(ag1); uv = sub_group_reduce_add(au1); if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 2) { gv = sub_group_reduce_add(ag2); uv = sub_group_reduce_add(au2); if (lane == 0) h_act[(ulong)p2 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 3) { gv = sub_group_reduce_add(ag3); uv = sub_group_reduce_add(au3); if (lane == 0) h_act[(ulong)p3 * 1152 + j] = situ_act(gv, uv); } \
    } \
}

ZEINK_GU_IQ1S(moe_gu_grp_iq1s_sg16, false)
ZEINK_GU_IQ1S(moe_gu_grp_zeink_iq1s, true)
#undef ZEINK_GU_IQ1S

#define ZEINK_GU_IQ1M(NAME, PACKED) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const ActQ8_32* Xq, \
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int nsg = (int)get_local_size(0) >> 4; \
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4); \
    int lane = (int)get_local_id(0) & 15; \
    if (j >= 1152) return; \
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug]; \
    global const uchar* eb = exps_base + (ulong)e * exp_bytes; \
    global const uchar* rg = eb + (ulong)j * row_bytes; \
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes; \
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S); \
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2; \
 \
    for (int c0 = 0; c0 < cnt; c0 += 4) { \
        int mt = min(4, cnt - c0); \
        int p0 = sorted_pids[off + c0]; \
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0; \
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0; \
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0; \
        ulong tb0 = (ulong)(p0 >> 3) * 72ul; \
        ulong tb1 = (ulong)(p1 >> 3) * 72ul; \
        ulong tb2 = (ulong)(p2 >> 3) * 72ul; \
        ulong tb3 = (ulong)(p3 >> 3) * 72ul; \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f; \
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f; \
        for (int sb = 0; sb < 9; ++sb) { \
            global const uchar* bg = PACKED ? eb + ((ulong)(j) & ~31ul) * row_bytes + (ulong)sb * 1792 : rg + (ulong)sb * 56; \
            uint s0g = ld_u16_al(bg + (PACKED ? (1536 + (j & 31) * 8 + 0) : (48))), s1g = ld_u16_al(bg + (PACKED ? (1536 + (j & 31) * 8 + 2) : (50))); \
            uint s2g = ld_u16_al(bg + (PACKED ? (1536 + (j & 31) * 8 + 4) : (52))), s3g = ld_u16_al(bg + (PACKED ? (1536 + (j & 31) * 8 + 6) : (54))); \
            ushort ssg = (ushort)((s0g >> 12) | ((s1g >> 8) & 0x00f0u) | ((s2g >> 4) & 0x0f00u) | (s3g & 0xf000u)); \
            float dsg = (float)as_half(ssg); \
            uint scg = ld_u16_al(bg + (PACKED ? (1536 + (j & 31) * 8 + (ib >> 1) * 2) : (48 + (ib >> 1) * 2))); \
            float dlg = dsg * (float)(2 * ((scg >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1); \
            uchar qhg = bg[PACKED ? (1024 + (j & 31) * 16 + lane) : (32 + lane)]; \
            float d0g = (qhg & 0x08u) ? -0.125f : 0.125f, d1g = (qhg & 0x80u) ? -0.125f : 0.125f; \
            uint q2g = ld_u16_al(bg + (PACKED ? ((j & 31) * 32 + lane * 2) : (lane * 2))); \
            ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << 8) & 0x700u)]; \
            ulong g1g = gt[(q2g >> 8) | (((uint)qhg << 4) & 0x700u)]; \
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32); \
 \
            global const uchar* bu = PACKED ? eb + ((ulong)(1152 + j) & ~31ul) * row_bytes + (ulong)sb * 1792 : ru + (ulong)sb * 56; \
            uint s0u = ld_u16_al(bu + (PACKED ? (1536 + (j & 31) * 8 + 0) : (48))), s1u = ld_u16_al(bu + (PACKED ? (1536 + (j & 31) * 8 + 2) : (50))); \
            uint s2u = ld_u16_al(bu + (PACKED ? (1536 + (j & 31) * 8 + 4) : (52))), s3u = ld_u16_al(bu + (PACKED ? (1536 + (j & 31) * 8 + 6) : (54))); \
            ushort ssu = (ushort)((s0u >> 12) | ((s1u >> 8) & 0x00f0u) | ((s2u >> 4) & 0x0f00u) | (s3u & 0xf000u)); \
            float dsu = (float)as_half(ssu); \
            uint scu = ld_u16_al(bu + (PACKED ? (1536 + (j & 31) * 8 + (ib >> 1) * 2) : (48 + (ib >> 1) * 2))); \
            float dlu = dsu * (float)(2 * ((scu >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1); \
            uchar qhu = bu[PACKED ? (1024 + (j & 31) * 16 + lane) : (32 + lane)]; \
            float d0u = (qhu & 0x08u) ? -0.125f : 0.125f, d1u = (qhu & 0x80u) ? -0.125f : 0.125f; \
            uint q2u = ld_u16_al(bu + (PACKED ? ((j & 31) * 32 + lane * 2) : (lane * 2))); \
            ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << 8) & 0x700u)]; \
            ulong g1u = gt[(q2u >> 8) | (((uint)qhu << 4) & 0x700u)]; \
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32); \
 \
            int sbi = sb * 8 + ib; \
            global const ActQ8_32* xp = Xq + tb0 + sbi; \
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3]; \
            float xd = xp->d; \
            ag0 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g); \
            au0 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u); \
            if (mt > 1) { \
                xp = Xq + tb1 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag1 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g); \
                au1 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u); \
            } \
            if (mt > 2) { \
                xp = Xq + tb2 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag2 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g); \
                au2 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u); \
            } \
            if (mt > 3) { \
                xp = Xq + tb3 + sbi; x0 = xp->q[l0 * 2 + 0]; x1 = xp->q[l0 * 2 + 1]; x2 = xp->q[l0 * 2 + 2]; x3 = xp->q[l0 * 2 + 3]; xd = xp->d; \
                ag3 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g); \
                au3 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u); \
            } \
        } \
        float gv = sub_group_reduce_add(ag0), uv = sub_group_reduce_add(au0); \
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv, uv); \
        if (mt > 1) { gv = sub_group_reduce_add(ag1); uv = sub_group_reduce_add(au1); if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 2) { gv = sub_group_reduce_add(ag2); uv = sub_group_reduce_add(au2); if (lane == 0) h_act[(ulong)p2 * 1152 + j] = situ_act(gv, uv); } \
        if (mt > 3) { gv = sub_group_reduce_add(ag3); uv = sub_group_reduce_add(au3); if (lane == 0) h_act[(ulong)p3 * 1152 + j] = situ_act(gv, uv); } \
    } \
}

ZEINK_GU_IQ1M(moe_gu_grp_iq1m_sg16, false)
ZEINK_GU_IQ1M(moe_gu_grp_zeink_iq1m, true)
#undef ZEINK_GU_IQ1M

SG16 kernel void moe_dn_grp_iq4nl_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;
    int sub = lane >> 2, k = lane & 3;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        float sum = dot_iq4_nl_coalesced(row, Hq + (ulong)pid * 36ul, 1152, lane);
        if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = sum * topk_w[pid];
        return;
    }
    if (cnt == 2) {
        int p[2] = { sorted_pids[off], sorted_pids[off + 1] };
        ulong base[2] = { (ulong)p[0] * 36ul, (ulong)p[1] * 36ul };
        float acc[2] = { 0.0f, 0.0f };
        for (int b0 = 0; b0 < 36; b0 += 4) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uint q4 = ld_u32_u16(blk + 2 + k * 4);
            int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
            uint qh = q4 >> 4;
            int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                global const ActQ8_32* xp = Hq + base[t] + b;
                acc[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]) * (wd * xp->d);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float sum = sub_group_reduce_add(acc[t]);
            if (lane == 0) y_pairs[(ulong)p[t] * 2304 + r] = sum * topk_w[p[t]];
        }
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        int mt = min(4, cnt - c0);
        int p0 = sorted_pids[off + c0];
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0;
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0;
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0;
        ulong b0p = (ulong)p0 * 36ul, b1p = (ulong)p1 * 36ul, b2p = (ulong)p2 * 36ul, b3p = (ulong)p3 * 36ul;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b0 = 0; b0 < 36; b0 += 4) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uint q4 = ld_u32_u16(blk + 2 + k * 4);
            int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
            uint qh = q4 >> 4;
            int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
            global const ActQ8_32* xp = Hq + b0p + b;
            a0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]) * (wd * xp->d);
            if (mt > 1) { xp = Hq + b1p + b; a1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]) * (wd * xp->d); }
            if (mt > 2) { xp = Hq + b2p + b; a2 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]) * (wd * xp->d); }
            if (mt > 3) { xp = Hq + b3p + b; a3 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]) * (wd * xp->d); }
        }
        float s = sub_group_reduce_add(a0);
        if (lane == 0) y_pairs[(ulong)p0 * 2304 + r] = s * topk_w[p0];
        if (mt > 1) { s = sub_group_reduce_add(a1); if (lane == 0) y_pairs[(ulong)p1 * 2304 + r] = s * topk_w[p1]; }
        if (mt > 2) { s = sub_group_reduce_add(a2); if (lane == 0) y_pairs[(ulong)p2 * 2304 + r] = s * topk_w[p2]; }
        if (mt > 3) { s = sub_group_reduce_add(a3); if (lane == 0) y_pairs[(ulong)p3 * 2304 + r] = s * topk_w[p3]; }
    }
}

SG16 kernel void moe_dn_grp_q2_0_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;
    int sub = lane >> 3, k = lane & 7;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        float sum = dot_q2_0_coalesced(row, Hq + (ulong)pid * 36ul, 1152, lane);
        if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = sum * topk_w[pid];
        return;
    }
    if (cnt == 2) {
        int p[2] = { sorted_pids[off], sorted_pids[off + 1] };
        ulong base[2] = { (ulong)p[0] * 36ul, (ulong)p[1] * 36ul };
        float acc[2] = { 0.0f, 0.0f };
        for (int b0 = 0; b0 < 18; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
            int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
            int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                global const ActQ8_32* xp = Hq + base[t] + b * 2;
                acc[t] += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xp[0].q[k]) * xp[0].d + (float)__builtin_IB_dp4a_ss(0, w1, xp[1].q[k]) * xp[1].d);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float sum = sub_group_reduce_add(acc[t]);
            if (lane == 0) y_pairs[(ulong)p[t] * 2304 + r] = sum * topk_w[p[t]];
        }
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        int mt = min(4, cnt - c0);
        int p0 = sorted_pids[off + c0];
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0;
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0;
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0;
        ulong b0p = (ulong)p0 * 36ul, b1p = (ulong)p1 * 36ul, b2p = (ulong)p2 * 36ul, b3p = (ulong)p3 * 36ul;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b0 = 0; b0 < 18; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
            int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
            int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
            global const ActQ8_32* xv0 = Hq + b0p + b * 2;
            a0 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0[0].q[k]) * xv0[0].d + (float)__builtin_IB_dp4a_ss(0, w1, xv0[1].q[k]) * xv0[1].d);
            if (mt > 1) { xv0 = Hq + b1p + b * 2; a1 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0[0].q[k]) * xv0[0].d + (float)__builtin_IB_dp4a_ss(0, w1, xv0[1].q[k]) * xv0[1].d); }
            if (mt > 2) { xv0 = Hq + b2p + b * 2; a2 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0[0].q[k]) * xv0[0].d + (float)__builtin_IB_dp4a_ss(0, w1, xv0[1].q[k]) * xv0[1].d); }
            if (mt > 3) { xv0 = Hq + b3p + b * 2; a3 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0[0].q[k]) * xv0[0].d + (float)__builtin_IB_dp4a_ss(0, w1, xv0[1].q[k]) * xv0[1].d); }
        }
        float s = sub_group_reduce_add(a0);
        if (lane == 0) y_pairs[(ulong)p0 * 2304 + r] = s * topk_w[p0];
        if (mt > 1) { s = sub_group_reduce_add(a1); if (lane == 0) y_pairs[(ulong)p1 * 2304 + r] = s * topk_w[p1]; }
        if (mt > 2) { s = sub_group_reduce_add(a2); if (lane == 0) y_pairs[(ulong)p2 * 2304 + r] = s * topk_w[p2]; }
        if (mt > 3) { s = sub_group_reduce_add(a3); if (lane == 0) y_pairs[(ulong)p3 * 2304 + r] = s * topk_w[p3]; }
    }
}

SG16 kernel void moe_gu_situ_grouped_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const ActQ8_32* Xq,
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf,
    int gu_type, ulong exp_bytes, ulong row_bytes)
{
    local ulong sh_g64[1024]; // 8 KB SLM: holds IQ2_S (1024x8B), IQ2_XS (512x8B), IQ2_XXS (256x8B), IQ3_S (512x4B), IQ3_XXS (256x4B)!
    local uchar sh_ks[128];
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int tid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    if (gu_type == 21) {
        local uint* sh32 = (local uint*)sh_g64;
        global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3S);
        for (int i = tid; i < 512; i += lsz) sh32[i] = gs[i];
    } else if (gu_type == 18) {
        local uint* sh32 = (local uint*)sh_g64;
        global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3XXS);
        global const uchar* ks_s = iq_grids + OFF_KSIGNS;
        for (int i = tid; i < 256; i += lsz) sh32[i] = gs[i];
        for (int i = tid; i < 128; i += lsz) sh_ks[i] = ks_s[i];
    } else if (gu_type == 16) {
        global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XXS);
        global const uchar* ks_s = iq_grids + OFF_KSIGNS;
        for (int i = tid; i < 256; i += lsz) sh_g64[i] = gs[i];
        for (int i = tid; i < 128; i += lsz) sh_ks[i] = ks_s[i];
    } else if (gu_type == 17) {
        global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XS);
        global const uchar* ks_s = iq_grids + OFF_KSIGNS;
        for (int i = tid; i < 512; i += lsz) sh_g64[i] = gs[i];
        for (int i = tid; i < 128; i += lsz) sh_ks[i] = ks_s[i];
    } else if (gu_type == 22) {
        global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2S);
        for (int i = tid; i < 1024; i += lsz) sh_g64[i] = gs[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int nsg = lsz >> 4;
    int j = (int)get_group_id(1) * nsg + (tid >> 4);
    int lane = tid & 15;
    if (j >= 1152) return;

    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* eb = exps_base + (ulong)e * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    const int nb = 9;

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int mt = min(8, cnt - c0);
        int pids[8], tok_base[8];
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        for (int t = 0; t < mt; ++t) { int p = sorted_pids[off + c0 + t]; pids[t] = p; tok_base[t] = (p >> 3) * 72; }

        if (gu_type == 21) { // IQ3_S SLM-cached + coalesced!
            local const uint* gt = (local const uint*)sh_g64;
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 110;
                uchar scg = bg[106 + (ib >> 1)], qhg = bg[66 + ib];
                float dbg = ld_f16_al(bg) * (float)(1 + 2 * ((ib & 1) ? (scg >> 4) : (scg & 15u)));
                uint q4g = ld_u32_u16(bg + 2 + lane * 4), s2g = ld_u16_al(bg + 74 + lane * 2);
                uchar sg0 = (uchar)(s2g & 0xFFu), sg1 = (uchar)(s2g >> 8);
                int wg0 = apply_sign4_swar(gt[(q4g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 256u)], sg0, 0);
                int wg1 = apply_sign4_swar(gt[((q4g >> 8) & 0xFFu) | (((uint)qhg << (7 - 2 * l0)) & 256u)], sg0, 4);
                int wg2 = apply_sign4_swar(gt[((q4g >> 16) & 0xFFu) | (((uint)qhg << (6 - 2 * l0)) & 256u)], sg1, 0);
                int wg3 = apply_sign4_swar(gt[(q4g >> 24) | (((uint)qhg << (5 - 2 * l0)) & 256u)], sg1, 4);

                global const uchar* bu = ru + (ulong)sb * 110;
                uchar scu = bu[106 + (ib >> 1)], qhu = bu[66 + ib];
                float dbu = ld_f16_al(bu) * (float)(1 + 2 * ((ib & 1) ? (scu >> 4) : (scu & 15u)));
                uint q4u = ld_u32_u16(bu + 2 + lane * 4), s2u = ld_u16_al(bu + 74 + lane * 2);
                uchar su0 = (uchar)(s2u & 0xFFu), su1 = (uchar)(s2u >> 8);
                int wu0 = apply_sign4_swar(gt[(q4u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 256u)], su0, 0);
                int wu1 = apply_sign4_swar(gt[((q4u >> 8) & 0xFFu) | (((uint)qhu << (7 - 2 * l0)) & 256u)], su0, 4);
                int wu2 = apply_sign4_swar(gt[((q4u >> 16) & 0xFFu) | (((uint)qhu << (6 - 2 * l0)) & 256u)], su1, 0);
                int wu3 = apply_sign4_swar(gt[(q4u >> 24) | (((uint)qhu << (5 - 2 * l0)) & 256u)], su1, 4);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd);
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd);
                }
            }
        } else if (gu_type == 18) { // IQ3_XXS SLM-cached + coalesced!
            local const uint* gt = (local const uint*)sh_g64;
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 98;
                uint auxg = ld_u32_u16(bg + 66 + ib * 4), q4g = ld_u32_u16(bg + 2 + lane * 4);
                float dbg = ld_f16_al(bg) * (0.5f + (float)(auxg >> 28)) * 0.5f;
                uchar s0g = sh_ks[(auxg >> (7 * l0)) & 127u], s1g = sh_ks[(auxg >> (7 * (l0 + 1))) & 127u];
                int wg0 = apply_sign4_swar(gt[q4g & 0xFFu], s0g, 0), wg1 = apply_sign4_swar(gt[(q4g >> 8) & 0xFFu], s0g, 4);
                int wg2 = apply_sign4_swar(gt[(q4g >> 16) & 0xFFu], s1g, 0), wg3 = apply_sign4_swar(gt[q4g >> 24], s1g, 4);

                global const uchar* bu = ru + (ulong)sb * 98;
                uint auxu = ld_u32_u16(bu + 66 + ib * 4), q4u = ld_u32_u16(bu + 2 + lane * 4);
                float dbu = ld_f16_al(bu) * (0.5f + (float)(auxu >> 28)) * 0.5f;
                uchar s0u = sh_ks[(auxu >> (7 * l0)) & 127u], s1u = sh_ks[(auxu >> (7 * (l0 + 1))) & 127u];
                int wu0 = apply_sign4_swar(gt[q4u & 0xFFu], s0u, 0), wu1 = apply_sign4_swar(gt[(q4u >> 8) & 0xFFu], s0u, 4);
                int wu2 = apply_sign4_swar(gt[(q4u >> 16) & 0xFFu], s1u, 0), wu3 = apply_sign4_swar(gt[q4u >> 24], s1u, 4);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd);
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd);
                }
            }
        } else if (gu_type == 16) { // IQ2_XXS SLM-cached!
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 66;
                uint a0g = ld_u32_u16(bg + 2 + ib * 8), a1g = ld_u32_u16(bg + 6 + ib * 8);
                float dbg = ld_f16_al(bg) * (0.5f + (float)(a1g >> 28)) * 0.25f;
                ulong g0g = sh_g64[(a0g >> (l0 * 8)) & 0xFFu], g1g = sh_g64[(a0g >> ((l0 + 1) * 8)) & 0xFFu];
                uchar s0g = sh_ks[(a1g >> (7 * l0)) & 127u], s1g = sh_ks[(a1g >> (7 * (l0 + 1))) & 127u];
                int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
                int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);

                global const uchar* bu = ru + (ulong)sb * 66;
                uint a0u = ld_u32_u16(bu + 2 + ib * 8), a1u = ld_u32_u16(bu + 6 + ib * 8);
                float dbu = ld_f16_al(bu) * (0.5f + (float)(a1u >> 28)) * 0.25f;
                ulong g0u = sh_g64[(a0u >> (l0 * 8)) & 0xFFu], g1u = sh_g64[(a0u >> ((l0 + 1) * 8)) & 0xFFu];
                uchar s0u = sh_ks[(a1u >> (7 * l0)) & 127u], s1u = sh_ks[(a1u >> (7 * (l0 + 1))) & 127u];
                int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
                int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd);
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd);
                }
            }
        } else if (gu_type == 17) { // IQ2_XS SLM-cached + coalesced!
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 74;
                uchar scg = bg[66 + ib];
                float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
                uint q32g = ld_u32_u16(bg + 2 + lane * 4);
                uint q0g = q32g & 0xFFFFu, q1g = q32g >> 16;
                ulong g0g = sh_g64[q0g & 511u], g1g = sh_g64[q1g & 511u];
                uchar s0g = sh_ks[q0g >> 9], s1g = sh_ks[q1g >> 9];
                int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
                int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);

                global const uchar* bu = ru + (ulong)sb * 74;
                uchar scu = bu[66 + ib];
                float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
                uint q32u = ld_u32_u16(bu + 2 + lane * 4);
                uint q0u = q32u & 0xFFFFu, q1u = q32u >> 16;
                ulong g0u = sh_g64[q0u & 511u], g1u = sh_g64[q1u & 511u];
                uchar s0u = sh_ks[q0u >> 9], s1u = sh_ks[q1u >> 9];
                int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
                int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd);
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd);
                }
            }
        } else if (gu_type == 22) { // IQ2_S SLM-cached + coalesced!
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 82;
                uchar scg = bg[74 + ib], qhg = bg[66 + ib];
                float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
                uint q2g = ld_u16_al(bg + 2 + lane * 2), s2g = ld_u16_al(bg + 34 + lane * 2);
                ulong g0g = sh_g64[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 0x300u)];
                ulong g1g = sh_g64[(q2g >> 8) | (((uint)qhg << (6 - 2 * l0)) & 0x300u)];
                uchar s0g = (uchar)(s2g & 0xFFu), s1g = (uchar)(s2g >> 8);
                int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
                int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);

                global const uchar* bu = ru + (ulong)sb * 82;
                uchar scu = bu[74 + ib], qhu = bu[66 + ib];
                float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
                uint q2u = ld_u16_al(bu + 2 + lane * 2), s2u = ld_u16_al(bu + 34 + lane * 2);
                ulong g0u = sh_g64[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 0x300u)];
                ulong g1u = sh_g64[(q2u >> 8) | (((uint)qhu << (6 - 2 * l0)) & 0x300u)];
                uchar s0u = (uchar)(s2u & 0xFFu), s1u = (uchar)(s2u >> 8);
                int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
                int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd);
                    au[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd);
                }
            }
        } else if (gu_type == 19) { // IQ1_S coalesced!
            global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S);
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 50;
                uint qhg = ld_u16_al(bg + 34 + ib * 2), q2g = ld_u16_al(bg + 2 + lane * 2);
                float dlg = ld_f16_al(bg) * (float)(2 * ((qhg >> 12) & 7u) + 1);
                float deltag = (qhg & 0x8000u) ? -0.125f : 0.125f;
                ulong g0g = gt[(q2g & 0xFFu) | (((qhg >> (3 * l0)) & 7u) << 8)];
                ulong g1g = gt[(q2g >> 8) | (((qhg >> (3 * (l0 + 1))) & 7u) << 8)];
                int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);

                global const uchar* bu = ru + (ulong)sb * 50;
                uint qhu = ld_u16_al(bu + 34 + ib * 2), q2u = ld_u16_al(bu + 2 + lane * 2);
                float dlu = ld_f16_al(bu) * (float)(2 * ((qhu >> 12) & 7u) + 1);
                float deltau = (qhu & 0x8000u) ? -0.125f : 0.125f;
                ulong g0u = gt[(q2u & 0xFFu) | (((qhu >> (3 * l0)) & 7u) << 8)];
                ulong g1u = gt[(q2u >> 8) | (((qhu >> (3 * (l0 + 1))) & 7u) << 8)];
                int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d, xs = hi_h ? 0.0f : xp->s;
                    ag[t] += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs);
                    au[t] += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs);
                }
            }
        } else if (gu_type == 29) { // IQ1_M coalesced!
            global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S);
            for (int sb = 0; sb < nb; ++sb) {
                global const uchar* bg = rg + (ulong)sb * 56;
                uint s0g = ld_u16_al(bg + 48), s1g = ld_u16_al(bg + 50);
                uint s2g = ld_u16_al(bg + 52), s3g = ld_u16_al(bg + 54);
                ushort ssg = (ushort)((s0g >> 12) | ((s1g >> 8) & 0x00f0u) | ((s2g >> 4) & 0x0f00u) | (s3g & 0xf000u));
                float dsg = (float)as_half(ssg);
                uint scg = ld_u16_al(bg + 48 + (ib >> 1) * 2);
                float dlg = dsg * (float)(2 * ((scg >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
                uchar qhg = bg[32 + lane];
                float d0g = (qhg & 0x08u) ? -0.125f : 0.125f, d1g = (qhg & 0x80u) ? -0.125f : 0.125f;
                uint q2g = ld_u16_al(bg + lane * 2);
                ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << 8) & 0x700u)];
                ulong g1g = gt[(q2g >> 8) | (((uint)qhg << 4) & 0x700u)];
                int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);

                global const uchar* bu = ru + (ulong)sb * 56;
                uint s0u = ld_u16_al(bu + 48), s1u = ld_u16_al(bu + 50);
                uint s2u = ld_u16_al(bu + 52), s3u = ld_u16_al(bu + 54);
                ushort ssu = (ushort)((s0u >> 12) | ((s1u >> 8) & 0x00f0u) | ((s2u >> 4) & 0x0f00u) | (s3u & 0xf000u));
                float dsu = (float)as_half(ssu);
                uint scu = ld_u16_al(bu + 48 + (ib >> 1) * 2);
                float dlu = dsu * (float)(2 * ((scu >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
                uchar qhu = bu[32 + lane];
                float d0u = (qhu & 0x08u) ? -0.125f : 0.125f, d1u = (qhu & 0x80u) ? -0.125f : 0.125f;
                uint q2u = ld_u16_al(bu + lane * 2);
                ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << 8) & 0x700u)];
                ulong g1u = gt[(q2u >> 8) | (((uint)qhu << 4) & 0x700u)];
                int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);

                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Xq + tok_base[t] + sb * 8 + ib;
                    int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
                    float xd = xp->d;
                    ag[t] += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g);
                    au[t] += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u);
                }
            }
        }

        for (int t = 0; t < mt; ++t) {
            float gv = sub_group_reduce_add(ag[t]);
            float uv = sub_group_reduce_add(au[t]);
            if (lane == 0) h_act[(ulong)pids[t] * 1152 + j] = situ_act(gv, uv);
        }
    }
}

SG16 kernel void moe_dn_grouped_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf,
    int dn_type, ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;

    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int mt = min(8, cnt - c0);
        int pids[8];
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int t = 0; t < mt; ++t) pids[t] = sorted_pids[off + c0 + t];

        if (dn_type == 42) { // Q2_0 coalesced (2 blocks/iter!)
            int sub = lane >> 3, k = lane & 7;
            for (int b0 = 0; b0 < 18; b0 += 2) {
                int b = b0 + sub;
                global const uchar* blk = row + (ulong)b * 18;
                float wd = ld_f16_al(blk);
                uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
                int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
                int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xv0 = Hq + (ulong)pids[t] * 36ul + b * 2;
                    global const ActQ8_32* xv1 = xv0 + 1;
                    acc[t] += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0->q[k]) * xv0->d
                                  + (float)__builtin_IB_dp4a_ss(0, w1, xv1->q[k]) * xv1->d);
                }
            }
        } else { // IQ4_NL coalesced (4 blocks/iter!)
            int sub = lane >> 2, k = lane & 3;
            for (int b0 = 0; b0 < 36; b0 += 4) {
                int b = b0 + sub;
                global const uchar* blk = row + (ulong)b * 18;
                float wd = ld_f16_al(blk);
                uint q4 = ld_u32_u16(blk + 2 + k * 4);
                int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
                uint qh = q4 >> 4;
                int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
                for (int t = 0; t < mt; ++t) {
                    global const ActQ8_32* xp = Hq + (ulong)pids[t] * 36ul + b;
                    int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]);
                    acc[t] += (float)id * (wd * xp->d);
                }
            }
        }
        for (int t = 0; t < mt; ++t) {
            float s = sub_group_reduce_add(acc[t]);
            if (lane == 0) y_pairs[(ulong)pids[t] * 2304 + r] = s * topk_w[pids[t]];
        }
    }
}

// ---- Subset MoE Kernels for Streamed Cold ONCE Layers (100% Coalesced, 128-GRF!) ----
SG16 kernel void moe_gu_situ_dp4a_subset_sg16(
    global const uchar* exps_base, global const int* gpu_pair_ids, global const int* gpu_exp_slots,
    global const ActQ8_32* Xq, global const uchar* iq_grids, global float* h_act,
    int gu_type, ulong exp_bytes, ulong row_bytes, int n_gpu_pairs)
{
    int gi = (int)get_group_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (gi >= n_gpu_pairs || j >= 1152) return;
    int pid = gpu_pair_ids[gi];
    global const ActQ8_32* xm = Xq + (ulong)(pid >> 3) * 72ul;
    global const uchar* eb = exps_base + (ulong)gpu_exp_slots[gi] * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    global const uchar* ks = iq_grids + OFF_KSIGNS;
    float gv = 0.0f, uv = 0.0f;
    switch (gu_type) {
        case 21: gv = dot_iq3s_c(rg, xm, (global const uint*)(iq_grids + OFF_IQ3S), 9, lane); uv = dot_iq3s_c(ru, xm, (global const uint*)(iq_grids + OFF_IQ3S), 9, lane); break;
        case 18: gv = dot_iq3xxs_c(rg, xm, (global const uint*)(iq_grids + OFF_IQ3XXS), ks, 9, lane); uv = dot_iq3xxs_c(ru, xm, (global const uint*)(iq_grids + OFF_IQ3XXS), ks, 9, lane); break;
        case 16: gv = dot_iq2xxs_c(rg, xm, (global const ulong*)(iq_grids + OFF_IQ2XXS), ks, 9, lane); uv = dot_iq2xxs_c(ru, xm, (global const ulong*)(iq_grids + OFF_IQ2XXS), ks, 9, lane); break;
        case 17: gv = dot_iq2xs_c(rg, xm, (global const ulong*)(iq_grids + OFF_IQ2XS), ks, 9, lane); uv = dot_iq2xs_c(ru, xm, (global const ulong*)(iq_grids + OFF_IQ2XS), ks, 9, lane); break;
        case 22: gv = dot_iq2s_c(rg, xm, (global const ulong*)(iq_grids + OFF_IQ2S), 9, lane); uv = dot_iq2s_c(ru, xm, (global const ulong*)(iq_grids + OFF_IQ2S), 9, lane); break;
        case 19: gv = dot_iq1s_c(rg, xm, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane); uv = dot_iq1s_c(ru, xm, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane); break;
        case 29: gv = dot_iq1m_c(rg, xm, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane); uv = dot_iq1m_c(ru, xm, (global const ulong*)(iq_grids + OFF_IQ1S), 9, lane); break;
        default: break;
    }
    if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
}

SG16 kernel void moe_dn_dp4a_subset_sg16(
    global const uchar* exps_base, global const int* gpu_pair_ids, global const int* gpu_exp_slots,
    global const float* topk_w, global const ActQ8_32* Hq, global const uchar* iq_grids, global float* y_pairs,
    int dn_type, ulong exp_bytes, ulong row_bytes, int n_gpu_pairs)
{
    int gi = (int)get_group_id(0);
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (gi >= n_gpu_pairs || r >= 2304) return;
    int pid = gpu_pair_ids[gi];
    global const uchar* row = exps_base + (ulong)gpu_exp_slots[gi] * exp_bytes + (ulong)r * row_bytes;
    global const ActQ8_32* hm = Hq + (ulong)pid * 36ul;
    float val = (dn_type == 42) ? dot_q2_0_coalesced(row, hm, 1152, lane) : dot_iq4_nl_coalesced(row, hm, 1152, lane);
    if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = val * topk_w[pid];
}

// ============================================================================
// STEP 3: FUSED RMSNORM + ACTQUANT_Q8_32, FAST M=8 Q8_0, FAST M=2..4 Q5_K HEAD,
//         FUSED MARKOV_W2 + ARGMAX, AND ZERO-PADDING TM=2 MICRO-BATCH MoE!
// ============================================================================

/// Bit-exact fused RMSNorm + ActQ8_32 quantization (1 WG = 256 threads per token `m`).
inline void store_rms_q8_32(
    global const float* xp, local const float* staged, global const float* w,
    global float* yp, global ActQ8_32* xo, int D, float inv_rms)
{
    int tid = (int)get_local_id(0);
    int nb = D >> 5;
    int sg = tid >> 4;
    int lane = tid & 15;
    for (int b = sg; b < nb; b += 16) {
        int i0 = b * 32 + lane;
        int i1 = i0 + 16;
        float v0 = (staged ? staged[i0] : xp[i0]) * inv_rms * w[i0];
        float v1 = (staged ? staged[i1] : xp[i1]) * inv_rms * w[i1];
        yp[i0] = v0;
        yp[i1] = v1;

        float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        float d_sc = amax * (1.0f / 127.0f);
        float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = clamp((int)rint(v0 * inv_q), -127, 127);
        int q1 = clamp((int)rint(v1 * inv_q), -127, 127);
        int qsum = sub_group_reduce_add(q0 + q1);

        int base = (lane & 3) * 4;
        int a0 = intel_sub_group_shuffle(q0, base + 0);
        int a1 = intel_sub_group_shuffle(q0, base + 1);
        int a2 = intel_sub_group_shuffle(q0, base + 2);
        int a3 = intel_sub_group_shuffle(q0, base + 3);
        int b0 = intel_sub_group_shuffle(q1, base + 0);
        int b1 = intel_sub_group_shuffle(q1, base + 1);
        int b2 = intel_sub_group_shuffle(q1, base + 2);
        int b3 = intel_sub_group_shuffle(q1, base + 3);
        if (lane < 4) {
            xo[b].q[lane] = pack4_s8(a0, a1, a2, a3);
            xo[b].q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0) {
            xo[b].d = d_sc;
            xo[b].s = d_sc * (float)qsum;
        }
    }
}

SG16 kernel void rms_quant_q8_32_sg16(
    global const float* x_in, global const float* w,
    global float* y_out, global ActQ8_32* x_out, int D, int M)
{
    local float sh[16];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    if (m >= M) return;
    global const float* xp = x_in + (ulong)m * (ulong)D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) ss += xp[d] * xp[d];
    float inv_rms = rsqrt(wg_sum16_dp(ss, sh) / (float)D + 1e-6f);
    store_rms_q8_32(xp, 0, w, y_out + (ulong)m * D, x_out + (ulong)m * (D >> 5), D, inv_rms);
}

SG16 kernel void dflash_add_rms_quant_sg16(
    global const float* update, global float* residual, global const float* w,
    global float* y_out, global ActQ8_32* x_out)
{
    const int D = 2304;
    local float sh[16];
    local float staged[2304];
    int m = (int)get_group_id(0);
    int tid = (int)get_local_id(0);
    int offset = m * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float value = residual[offset + d] + update[offset + d];
        residual[offset + d] = value;
        staged[d] = value;
        ss += value * value;
    }
    float inv_rms = rsqrt(wg_sum16_dp(ss, sh) / (float)D + 1e-6f);
    store_rms_q8_32(0, staged, w, y_out + offset, x_out + (ulong)m * (D >> 5), D, inv_rms);
}

/// Dedicated zero-switch, 100%-coalesced Q8_0 M=8 kernel.
SG16 kernel void linear_q8_0_m8_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, ulong row_bytes)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 5;
    int sub = lane >> 3, k = lane & 7;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int b = b0 + sub;
        global const uchar* blk = row + (ulong)b * 34;
        float wd = ld_f16_al(blk);
        int w4 = (int)ld_u32_u16(blk + 2 + k * 4);
        global const ActQ8_32* x0 = Xq + (ulong)0 * nb + b;
        global const ActQ8_32* x1 = Xq + (ulong)1 * nb + b;
        global const ActQ8_32* x2 = Xq + (ulong)2 * nb + b;
        global const ActQ8_32* x3 = Xq + (ulong)3 * nb + b;
        global const ActQ8_32* x4 = Xq + (ulong)4 * nb + b;
        global const ActQ8_32* x5 = Xq + (ulong)5 * nb + b;
        global const ActQ8_32* x6 = Xq + (ulong)6 * nb + b;
        global const ActQ8_32* x7 = Xq + (ulong)7 * nb + b;
        a0 += (float)__builtin_IB_dp4a_ss(0, w4, x0->q[k]) * (wd * x0->d);
        a1 += (float)__builtin_IB_dp4a_ss(0, w4, x1->q[k]) * (wd * x1->d);
        a2 += (float)__builtin_IB_dp4a_ss(0, w4, x2->q[k]) * (wd * x2->d);
        a3 += (float)__builtin_IB_dp4a_ss(0, w4, x3->q[k]) * (wd * x3->d);
        a4 += (float)__builtin_IB_dp4a_ss(0, w4, x4->q[k]) * (wd * x4->d);
        a5 += (float)__builtin_IB_dp4a_ss(0, w4, x5->q[k]) * (wd * x5->d);
        a6 += (float)__builtin_IB_dp4a_ss(0, w4, x6->q[k]) * (wd * x6->d);
        a7 += (float)__builtin_IB_dp4a_ss(0, w4, x7->q[k]) * (wd * x7->d);
    }
    float s0 = sub_group_reduce_add(a0), s1 = sub_group_reduce_add(a1);
    float s2 = sub_group_reduce_add(a2), s3 = sub_group_reduce_add(a3);
    float s4 = sub_group_reduce_add(a4), s5 = sub_group_reduce_add(a5);
    float s6 = sub_group_reduce_add(a6), s7 = sub_group_reduce_add(a7);
    if (lane == 0) {
        Y[(ulong)0 * N + r] = s0; Y[(ulong)1 * N + r] = s1;
        Y[(ulong)2 * N + r] = s2; Y[(ulong)3 * N + r] = s3;
        Y[(ulong)4 * N + r] = s4; Y[(ulong)5 * N + r] = s5;
        Y[(ulong)6 * N + r] = s6; Y[(ulong)7 * N + r] = s7;
    }
}

/// Dedicated zero-switch Q5_K M=2..4 Head + optional fused Softcap(30.0) (bit-exact to linear_q5k_head_m1_sg16!).
/// Uses scalar a0..a3 + clamped t1..t3 (ZERO private array spill, ZERO branch inside sb loop, local=64 high occupancy!).
SG16 kernel void linear_q5k_head_m4_sg16(
    global const uchar* W, global const ActQ8_32* Xq, global float* Y,
    int N, int K, int M, ulong row_bytes, float softcap)
{
    int nsg = (int)get_local_size(0) >> 4;
    int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    global const uchar* row = W + (ulong)r * row_bytes;
    int nb = K >> 8, nb32 = K >> 5;
    int g = lane >> 3, k = lane & 7;
    int is0 = g * 2, is1 = g * 2 + 1, is2 = 4 + g * 2, is3 = 5 + g * 2;
    ulong o0 = 0;
    ulong o1 = (ulong)min(1, M - 1) * (ulong)nb32;
    ulong o2 = (ulong)min(2, M - 1) * (ulong)nb32;
    ulong o3 = (ulong)min(3, M - 1) * (ulong)nb32;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        uchar sc0, m0b, sc1, m1b, sc2, m2b, sc3, m3b;
        get_scale_min_k4_dev(is0, blk + 4, &sc0, &m0b);
        get_scale_min_k4_dev(is1, blk + 4, &sc1, &m1b);
        get_scale_min_k4_dev(is2, blk + 4, &sc2, &m2b);
        get_scale_min_k4_dev(is3, blk + 4, &sc3, &m3b);
        uint qhv = ((global const uint*)(blk + 16))[k];
        global const uint* ql = (global const uint*)(blk + 48);
        uint qa = ql[lane], qb = ql[lane + 16];
        int w0 = (int)((qa & 0x0F0F0F0Fu) | (((qhv >> is0) & 0x01010101u) << 4));
        int w1 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> is1) & 0x01010101u) << 4));
        int w2 = (int)((qb & 0x0F0F0F0Fu) | (((qhv >> is2) & 0x01010101u) << 4));
        int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> is3) & 0x01010101u) << 4));
        float fs0 = d * (float)sc0, fs1 = d * (float)sc1, fs2 = d * (float)sc2, fs3 = d * (float)sc3;
        float fm0 = dm * (float)m0b, fm1 = dm * (float)m1b, fm2 = dm * (float)m2b, fm3 = dm * (float)m3b;
        int s8 = sb * 8;

        global const ActQ8_32* p0 = Xq + o0 + s8 + is0;
        global const ActQ8_32* p2 = Xq + o0 + s8 + is2;
        a0 += (float)__builtin_IB_dp4a_ss(0, w0, p0[0].q[k]) * (fs0 * p0[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w1, p0[1].q[k]) * (fs1 * p0[1].d)
            + (float)__builtin_IB_dp4a_ss(0, w2, p2[0].q[k]) * (fs2 * p2[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w3, p2[1].q[k]) * (fs3 * p2[1].d);
        if (k == 0) a0 -= fm0 * p0[0].s + fm1 * p0[1].s + fm2 * p2[0].s + fm3 * p2[1].s;

        p0 = Xq + o1 + s8 + is0; p2 = Xq + o1 + s8 + is2;
        a1 += (float)__builtin_IB_dp4a_ss(0, w0, p0[0].q[k]) * (fs0 * p0[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w1, p0[1].q[k]) * (fs1 * p0[1].d)
            + (float)__builtin_IB_dp4a_ss(0, w2, p2[0].q[k]) * (fs2 * p2[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w3, p2[1].q[k]) * (fs3 * p2[1].d);
        if (k == 0) a1 -= fm0 * p0[0].s + fm1 * p0[1].s + fm2 * p2[0].s + fm3 * p2[1].s;

        p0 = Xq + o2 + s8 + is0; p2 = Xq + o2 + s8 + is2;
        a2 += (float)__builtin_IB_dp4a_ss(0, w0, p0[0].q[k]) * (fs0 * p0[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w1, p0[1].q[k]) * (fs1 * p0[1].d)
            + (float)__builtin_IB_dp4a_ss(0, w2, p2[0].q[k]) * (fs2 * p2[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w3, p2[1].q[k]) * (fs3 * p2[1].d);
        if (k == 0) a2 -= fm0 * p0[0].s + fm1 * p0[1].s + fm2 * p2[0].s + fm3 * p2[1].s;

        p0 = Xq + o3 + s8 + is0; p2 = Xq + o3 + s8 + is2;
        a3 += (float)__builtin_IB_dp4a_ss(0, w0, p0[0].q[k]) * (fs0 * p0[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w1, p0[1].q[k]) * (fs1 * p0[1].d)
            + (float)__builtin_IB_dp4a_ss(0, w2, p2[0].q[k]) * (fs2 * p2[0].d)
            + (float)__builtin_IB_dp4a_ss(0, w3, p2[1].q[k]) * (fs3 * p2[1].d);
        if (k == 0) a3 -= fm0 * p0[0].s + fm1 * p0[1].s + fm2 * p2[0].s + fm3 * p2[1].s;
    }
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    float s0 = sub_group_reduce_add(a0);
    float s1 = sub_group_reduce_add(a1);
    float s2 = sub_group_reduce_add(a2);
    float s3 = sub_group_reduce_add(a3);
    if (lane == 0) {
        if (softcap > 0.0f) {
            s0 = softcap * tanh(clamp(s0 * inv_cap, -15.0f, 15.0f));
            s1 = softcap * tanh(clamp(s1 * inv_cap, -15.0f, 15.0f));
            s2 = softcap * tanh(clamp(s2 * inv_cap, -15.0f, 15.0f));
            s3 = softcap * tanh(clamp(s3 * inv_cap, -15.0f, 15.0f));
        }
        Y[(ulong)0 * (ulong)N + r] = s0;
        if (M > 1) Y[(ulong)1 * (ulong)N + r] = s1;
        if (M > 2) Y[(ulong)2 * (ulong)N + r] = s2;
        if (M > 3) Y[(ulong)3 * (ulong)N + r] = s3;
    }
}

// ============================================================================
// ZERO-PADDING MICRO-BATCH (TM=2 + UNROLLED cnt==1 FAST-PATH) GROUPED MoE!
// Eliminates 75-87% wasted TM=8 register/loop overhead on M=2..6 speculative verify!
// Bit-exact (0.000e0) to m1 and TM=8 kernels!
// ============================================================================

#define MOE_GU_GRP2_BODY(NAME, SB_BYTES, ...) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const ActQ8_32* Xq, \
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int nsg = (int)get_local_size(0) >> 4; \
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4); \
    int lane = (int)get_local_id(0) & 15; \
    if (j >= 1152) return; \
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug]; \
    global const uchar* eb = exps_base + (ulong)e * exp_bytes; \
    global const uchar* rg = eb + (ulong)j * row_bytes; \
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes; \
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2; \
    if (cnt == 1) { \
        int pid = sorted_pids[off]; \
        global const ActQ8_32* xbase = Xq + (ulong)(pid >> 3) * 72ul; \
        float ag = 0.0f, au = 0.0f; \
        for (int sb = 0; sb < 9; ++sb) { \
            __VA_ARGS__ \
            global const ActQ8_32* xp = xbase + sb * 8 + ib; \
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3]; \
            float xd = xp->d; \
            ag += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd); \
            au += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd); \
        } \
        float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au); \
        if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv); \
        return; \
    } \
    for (int c0 = 0; c0 < cnt; c0 += 2) { \
        int p0 = sorted_pids[off + c0]; \
        bool has1 = (c0 + 1 < cnt); \
        int p1 = has1 ? sorted_pids[off + c0 + 1] : p0; \
        global const ActQ8_32* xb0 = Xq + (ulong)(p0 >> 3) * 72ul; \
        global const ActQ8_32* xb1 = Xq + (ulong)(p1 >> 3) * 72ul; \
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f; \
        for (int sb = 0; sb < 9; ++sb) { \
            __VA_ARGS__ \
            global const ActQ8_32* xp0 = xb0 + sb * 8 + ib; \
            int x0 = xp0->q[l0 * 2 + 0], x1 = xp0->q[l0 * 2 + 1], x2 = xp0->q[l0 * 2 + 2], x3 = xp0->q[l0 * 2 + 3]; \
            float xd0 = xp0->d; \
            ag0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * (dbg * xd0); \
            au0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * (dbu * xd0); \
            if (has1) { \
                global const ActQ8_32* xp1 = xb1 + sb * 8 + ib; \
                int y0 = xp1->q[l0 * 2 + 0], y1 = xp1->q[l0 * 2 + 1], y2 = xp1->q[l0 * 2 + 2], y3 = xp1->q[l0 * 2 + 3]; \
                float xd1 = xp1->d; \
                ag1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, y0), wg1, y1), wg2, y2), wg3, y3) * (dbg * xd1); \
                au1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, y0), wu1, y1), wu2, y2), wu3, y3) * (dbu * xd1); \
            } \
        } \
        float gv0 = sub_group_reduce_add(ag0), uv0 = sub_group_reduce_add(au0); \
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv0, uv0); \
        if (has1) { \
            float gv1 = sub_group_reduce_add(ag1), uv1 = sub_group_reduce_add(au1); \
            if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv1, uv1); \
        } \
    } \
}

MOE_GU_GRP2_BODY(moe_gu_grp2_iq3s_sg16, 110,
    global const uint* gt = (global const uint*)(iq_grids + OFF_IQ3S);
    global const uchar* bg = rg + (ulong)sb * 110;
    uchar scg = bg[106 + (ib >> 1)], qhg = bg[66 + ib];
    float dbg = ld_f16_al(bg) * (float)(1 + 2 * ((ib & 1) ? (scg >> 4) : (scg & 15u)));
    uint q4g = ld_u32_u16(bg + 2 + lane * 4), s2g = ld_u16_al(bg + 74 + lane * 2);
    uchar sg0 = (uchar)(s2g & 0xFFu), sg1 = (uchar)(s2g >> 8);
    int wg0 = apply_sign4_swar(gt[(q4g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 256u)], sg0, 0);
    int wg1 = apply_sign4_swar(gt[((q4g >> 8) & 0xFFu) | (((uint)qhg << (7 - 2 * l0)) & 256u)], sg0, 4);
    int wg2 = apply_sign4_swar(gt[((q4g >> 16) & 0xFFu) | (((uint)qhg << (6 - 2 * l0)) & 256u)], sg1, 0);
    int wg3 = apply_sign4_swar(gt[(q4g >> 24) | (((uint)qhg << (5 - 2 * l0)) & 256u)], sg1, 4);
    global const uchar* bu = ru + (ulong)sb * 110;
    uchar scu = bu[106 + (ib >> 1)], qhu = bu[66 + ib];
    float dbu = ld_f16_al(bu) * (float)(1 + 2 * ((ib & 1) ? (scu >> 4) : (scu & 15u)));
    uint q4u = ld_u32_u16(bu + 2 + lane * 4), s2u = ld_u16_al(bu + 74 + lane * 2);
    uchar su0 = (uchar)(s2u & 0xFFu), su1 = (uchar)(s2u >> 8);
    int wu0 = apply_sign4_swar(gt[(q4u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 256u)], su0, 0);
    int wu1 = apply_sign4_swar(gt[((q4u >> 8) & 0xFFu) | (((uint)qhu << (7 - 2 * l0)) & 256u)], su0, 4);
    int wu2 = apply_sign4_swar(gt[((q4u >> 16) & 0xFFu) | (((uint)qhu << (6 - 2 * l0)) & 256u)], su1, 0);
    int wu3 = apply_sign4_swar(gt[(q4u >> 24) | (((uint)qhu << (5 - 2 * l0)) & 256u)], su1, 4);
)

MOE_GU_GRP2_BODY(moe_gu_grp2_iq3xxs_sg16, 98,
    global const uint* gt = (global const uint*)(iq_grids + OFF_IQ3XXS);
    global const uchar* ks = iq_grids + OFF_KSIGNS;
    global const uchar* bg = rg + (ulong)sb * 98;
    uint auxg = ld_u32_u16(bg + 66 + ib * 4), q4g = ld_u32_u16(bg + 2 + lane * 4);
    float dbg = ld_f16_al(bg) * (0.5f + (float)(auxg >> 28)) * 0.5f;
    uchar s0g = ks[(auxg >> (7 * l0)) & 127u], s1g = ks[(auxg >> (7 * (l0 + 1))) & 127u];
    int wg0 = apply_sign4_swar(gt[q4g & 0xFFu], s0g, 0), wg1 = apply_sign4_swar(gt[(q4g >> 8) & 0xFFu], s0g, 4);
    int wg2 = apply_sign4_swar(gt[(q4g >> 16) & 0xFFu], s1g, 0), wg3 = apply_sign4_swar(gt[q4g >> 24], s1g, 4);
    global const uchar* bu = ru + (ulong)sb * 98;
    uint auxu = ld_u32_u16(bu + 66 + ib * 4), q4u = ld_u32_u16(bu + 2 + lane * 4);
    float dbu = ld_f16_al(bu) * (0.5f + (float)(auxu >> 28)) * 0.5f;
    uchar s0u = ks[(auxu >> (7 * l0)) & 127u], s1u = ks[(auxu >> (7 * (l0 + 1))) & 127u];
    int wu0 = apply_sign4_swar(gt[q4u & 0xFFu], s0u, 0), wu1 = apply_sign4_swar(gt[(q4u >> 8) & 0xFFu], s0u, 4);
    int wu2 = apply_sign4_swar(gt[(q4u >> 16) & 0xFFu], s1u, 0), wu3 = apply_sign4_swar(gt[q4u >> 24], s1u, 4);
)

MOE_GU_GRP2_BODY(moe_gu_grp2_iq2xxs_sg16, 66,
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ2XXS);
    global const uchar* ks = iq_grids + OFF_KSIGNS;
    global const uchar* bg = rg + (ulong)sb * 66;
    uint a0g = ld_u32_u16(bg + 2 + ib * 8), a1g = ld_u32_u16(bg + 6 + ib * 8);
    float dbg = ld_f16_al(bg) * (0.5f + (float)(a1g >> 28)) * 0.25f;
    ulong g0g = gt[(a0g >> (l0 * 8)) & 0xFFu], g1g = gt[(a0g >> ((l0 + 1) * 8)) & 0xFFu];
    uchar s0g = ks[(a1g >> (7 * l0)) & 127u], s1g = ks[(a1g >> (7 * (l0 + 1))) & 127u];
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);
    global const uchar* bu = ru + (ulong)sb * 66;
    uint a0u = ld_u32_u16(bu + 2 + ib * 8), a1u = ld_u32_u16(bu + 6 + ib * 8);
    float dbu = ld_f16_al(bu) * (0.5f + (float)(a1u >> 28)) * 0.25f;
    ulong g0u = gt[(a0u >> (l0 * 8)) & 0xFFu], g1u = gt[(a0u >> ((l0 + 1) * 8)) & 0xFFu];
    uchar s0u = ks[(a1u >> (7 * l0)) & 127u], s1u = ks[(a1u >> (7 * (l0 + 1))) & 127u];
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);
)

MOE_GU_GRP2_BODY(moe_gu_grp2_iq2xs_sg16, 74,
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ2XS);
    global const uchar* ks = iq_grids + OFF_KSIGNS;
    global const uchar* bg = rg + (ulong)sb * 74;
    uchar scg = bg[66 + ib];
    float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
    uint q32g = ld_u32_u16(bg + 2 + lane * 4);
    uint q0g = q32g & 0xFFFFu, q1g = q32g >> 16;
    ulong g0g = gt[q0g & 511u], g1g = gt[q1g & 511u];
    uchar s0g = ks[q0g >> 9], s1g = ks[q1g >> 9];
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);
    global const uchar* bu = ru + (ulong)sb * 74;
    uchar scu = bu[66 + ib];
    float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
    uint q32u = ld_u32_u16(bu + 2 + lane * 4);
    uint q0u = q32u & 0xFFFFu, q1u = q32u >> 16;
    ulong g0u = gt[q0u & 511u], g1u = gt[q1u & 511u];
    uchar s0u = ks[q0u >> 9], s1u = ks[q1u >> 9];
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);
)

MOE_GU_GRP2_BODY(moe_gu_grp2_iq2s_sg16, 82,
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ2S);
    global const uchar* bg = rg + (ulong)sb * 82;
    uchar scg = bg[74 + ib], qhg = bg[66 + ib];
    float dbg = ld_f16_al(bg) * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f;
    uint q2g = ld_u16_al(bg + 2 + lane * 2), s2g = ld_u16_al(bg + 34 + lane * 2);
    ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * l0)) & 0x300u)];
    ulong g1g = gt[(q2g >> 8) | (((uint)qhg << (6 - 2 * l0)) & 0x300u)];
    uchar s0g = (uchar)(s2g & 0xFFu), s1g = (uchar)(s2g >> 8);
    int wg0 = apply_sign4_swar((uint)g0g, s0g, 0), wg1 = apply_sign4_swar((uint)(g0g >> 32), s0g, 4);
    int wg2 = apply_sign4_swar((uint)g1g, s1g, 0), wg3 = apply_sign4_swar((uint)(g1g >> 32), s1g, 4);
    global const uchar* bu = ru + (ulong)sb * 82;
    uchar scu = bu[74 + ib], qhu = bu[66 + ib];
    float dbu = ld_f16_al(bu) * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f;
    uint q2u = ld_u16_al(bu + 2 + lane * 2), s2u = ld_u16_al(bu + 34 + lane * 2);
    ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * l0)) & 0x300u)];
    ulong g1u = gt[(q2u >> 8) | (((uint)qhu << (6 - 2 * l0)) & 0x300u)];
    uchar s0u = (uchar)(s2u & 0xFFu), s1u = (uchar)(s2u >> 8);
    int wu0 = apply_sign4_swar((uint)g0u, s0u, 0), wu1 = apply_sign4_swar((uint)(g0u >> 32), s0u, 4);
    int wu2 = apply_sign4_swar((uint)g1u, s1u, 0), wu3 = apply_sign4_swar((uint)(g1u >> 32), s1u, 4);
)

SG16 kernel void moe_gu_grp2_iq1s_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const ActQ8_32* Xq,
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (j >= 1152) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* eb = exps_base + (ulong)e * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S);
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        global const ActQ8_32* xbase = Xq + (ulong)(pid >> 3) * 72ul;
        float ag = 0.0f, au = 0.0f;
        for (int sb = 0; sb < 9; ++sb) {
            global const uchar* bg = rg + (ulong)sb * 50;
            uint qhg = ld_u16_al(bg + 34 + ib * 2), q2g = ld_u16_al(bg + 2 + lane * 2);
            float dlg = ld_f16_al(bg) * (float)(2 * ((qhg >> 12) & 7u) + 1);
            float deltag = (qhg & 0x8000u) ? -0.125f : 0.125f;
            ulong g0g = gt[(q2g & 0xFFu) | (((qhg >> (3 * l0)) & 7u) << 8)];
            ulong g1g = gt[(q2g >> 8) | (((qhg >> (3 * (l0 + 1))) & 7u) << 8)];
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);
            global const uchar* bu = ru + (ulong)sb * 50;
            uint qhu = ld_u16_al(bu + 34 + ib * 2), q2u = ld_u16_al(bu + 2 + lane * 2);
            float dlu = ld_f16_al(bu) * (float)(2 * ((qhu >> 12) & 7u) + 1);
            float deltau = (qhu & 0x8000u) ? -0.125f : 0.125f;
            ulong g0u = gt[(q2u & 0xFFu) | (((qhu >> (3 * l0)) & 7u) << 8)];
            ulong g1u = gt[(q2u >> 8) | (((qhu >> (3 * (l0 + 1))) & 7u) << 8)];
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);
            global const ActQ8_32* xp = xbase + sb * 8 + ib;
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
            float xd = xp->d, xs = hi_h ? 0.0f : xp->s;
            ag += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd + deltag * xs);
            au += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd + deltau * xs);
        }
        float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
        if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 2) {
        int p0 = sorted_pids[off + c0];
        bool has1 = (c0 + 1 < cnt);
        int p1 = has1 ? sorted_pids[off + c0 + 1] : p0;
        global const ActQ8_32* xb0 = Xq + (ulong)(p0 >> 3) * 72ul;
        global const ActQ8_32* xb1 = Xq + (ulong)(p1 >> 3) * 72ul;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int sb = 0; sb < 9; ++sb) {
            global const uchar* bg = rg + (ulong)sb * 50;
            uint qhg = ld_u16_al(bg + 34 + ib * 2), q2g = ld_u16_al(bg + 2 + lane * 2);
            float dlg = ld_f16_al(bg) * (float)(2 * ((qhg >> 12) & 7u) + 1);
            float deltag = (qhg & 0x8000u) ? -0.125f : 0.125f;
            ulong g0g = gt[(q2g & 0xFFu) | (((qhg >> (3 * l0)) & 7u) << 8)];
            ulong g1g = gt[(q2g >> 8) | (((qhg >> (3 * (l0 + 1))) & 7u) << 8)];
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);
            global const uchar* bu = ru + (ulong)sb * 50;
            uint qhu = ld_u16_al(bu + 34 + ib * 2), q2u = ld_u16_al(bu + 2 + lane * 2);
            float dlu = ld_f16_al(bu) * (float)(2 * ((qhu >> 12) & 7u) + 1);
            float deltau = (qhu & 0x8000u) ? -0.125f : 0.125f;
            ulong g0u = gt[(q2u & 0xFFu) | (((qhu >> (3 * l0)) & 7u) << 8)];
            ulong g1u = gt[(q2u >> 8) | (((qhu >> (3 * (l0 + 1))) & 7u) << 8)];
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);
            global const ActQ8_32* xp0 = xb0 + sb * 8 + ib;
            int x0 = xp0->q[l0 * 2 + 0], x1 = xp0->q[l0 * 2 + 1], x2 = xp0->q[l0 * 2 + 2], x3 = xp0->q[l0 * 2 + 3];
            float xd0 = xp0->d, xs0 = hi_h ? 0.0f : xp0->s;
            ag0 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3) * xd0 + deltag * xs0);
            au0 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3) * xd0 + deltau * xs0);
            if (has1) {
                global const ActQ8_32* xp1 = xb1 + sb * 8 + ib;
                int y0 = xp1->q[l0 * 2 + 0], y1 = xp1->q[l0 * 2 + 1], y2 = xp1->q[l0 * 2 + 2], y3 = xp1->q[l0 * 2 + 3];
                float xd1 = xp1->d, xs1 = hi_h ? 0.0f : xp1->s;
                ag1 += dlg * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, y0), wg1, y1), wg2, y2), wg3, y3) * xd1 + deltag * xs1);
                au1 += dlu * ((float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, y0), wu1, y1), wu2, y2), wu3, y3) * xd1 + deltau * xs1);
            }
        }
        float gv0 = sub_group_reduce_add(ag0), uv0 = sub_group_reduce_add(au0);
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv0, uv0);
        if (has1) {
            float gv1 = sub_group_reduce_add(ag1), uv1 = sub_group_reduce_add(au1);
            if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv1, uv1);
        }
    }
}

SG16 kernel void moe_gu_grp2_iq1m_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const ActQ8_32* Xq,
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int j = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (j >= 1152) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* eb = exps_base + (ulong)e * exp_bytes;
    global const uchar* rg = eb + (ulong)j * row_bytes;
    global const uchar* ru = eb + (ulong)(1152 + j) * row_bytes;
    global const ulong* gt = (global const ulong*)(iq_grids + OFF_IQ1S);
    int ib = lane >> 1, hi_h = lane & 1, l0 = hi_h * 2;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        global const ActQ8_32* xbase = Xq + (ulong)(pid >> 3) * 72ul;
        float ag = 0.0f, au = 0.0f;
        for (int sb = 0; sb < 9; ++sb) {
            global const uchar* bg = rg + (ulong)sb * 56;
            uint s0g = ld_u16_al(bg + 48), s1g = ld_u16_al(bg + 50);
            uint s2g = ld_u16_al(bg + 52), s3g = ld_u16_al(bg + 54);
            ushort ssg = (ushort)((s0g >> 12) | ((s1g >> 8) & 0x00f0u) | ((s2g >> 4) & 0x0f00u) | (s3g & 0xf000u));
            float dsg = (float)as_half(ssg);
            uint scg = ld_u16_al(bg + 48 + (ib >> 1) * 2);
            float dlg = dsg * (float)(2 * ((scg >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
            uchar qhg = bg[32 + lane];
            float d0g = (qhg & 0x08u) ? -0.125f : 0.125f, d1g = (qhg & 0x80u) ? -0.125f : 0.125f;
            uint q2g = ld_u16_al(bg + lane * 2);
            ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << 8) & 0x700u)];
            ulong g1g = gt[(q2g >> 8) | (((uint)qhg << 4) & 0x700u)];
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);
            global const uchar* bu = ru + (ulong)sb * 56;
            uint s0u = ld_u16_al(bu + 48), s1u = ld_u16_al(bu + 50);
            uint s2u = ld_u16_al(bu + 52), s3u = ld_u16_al(bu + 54);
            ushort ssu = (ushort)((s0u >> 12) | ((s1u >> 8) & 0x00f0u) | ((s2u >> 4) & 0x0f00u) | (s3u & 0xf000u));
            float dsu = (float)as_half(ssu);
            uint scu = ld_u16_al(bu + 48 + (ib >> 1) * 2);
            float dlu = dsu * (float)(2 * ((scu >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
            uchar qhu = bu[32 + lane];
            float d0u = (qhu & 0x08u) ? -0.125f : 0.125f, d1u = (qhu & 0x80u) ? -0.125f : 0.125f;
            uint q2u = ld_u16_al(bu + lane * 2);
            ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << 8) & 0x700u)];
            ulong g1u = gt[(q2u >> 8) | (((uint)qhu << 4) & 0x700u)];
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);
            global const ActQ8_32* xp = xbase + sb * 8 + ib;
            int x0 = xp->q[l0 * 2 + 0], x1 = xp->q[l0 * 2 + 1], x2 = xp->q[l0 * 2 + 2], x3 = xp->q[l0 * 2 + 3];
            float xd = xp->d;
            ag += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp, l0, dlg, d0g, d1g);
            au += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp, l0, dlu, d0u, d1u);
        }
        float gv = sub_group_reduce_add(ag), uv = sub_group_reduce_add(au);
        if (lane == 0) h_act[(ulong)pid * 1152 + j] = situ_act(gv, uv);
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 2) {
        int p0 = sorted_pids[off + c0];
        bool has1 = (c0 + 1 < cnt);
        int p1 = has1 ? sorted_pids[off + c0 + 1] : p0;
        global const ActQ8_32* xb0 = Xq + (ulong)(p0 >> 3) * 72ul;
        global const ActQ8_32* xb1 = Xq + (ulong)(p1 >> 3) * 72ul;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int sb = 0; sb < 9; ++sb) {
            global const uchar* bg = rg + (ulong)sb * 56;
            uint s0g = ld_u16_al(bg + 48), s1g = ld_u16_al(bg + 50);
            uint s2g = ld_u16_al(bg + 52), s3g = ld_u16_al(bg + 54);
            ushort ssg = (ushort)((s0g >> 12) | ((s1g >> 8) & 0x00f0u) | ((s2g >> 4) & 0x0f00u) | (s3g & 0xf000u));
            float dsg = (float)as_half(ssg);
            uint scg = ld_u16_al(bg + 48 + (ib >> 1) * 2);
            float dlg = dsg * (float)(2 * ((scg >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
            uchar qhg = bg[32 + lane];
            float d0g = (qhg & 0x08u) ? -0.125f : 0.125f, d1g = (qhg & 0x80u) ? -0.125f : 0.125f;
            uint q2g = ld_u16_al(bg + lane * 2);
            ulong g0g = gt[(q2g & 0xFFu) | (((uint)qhg << 8) & 0x700u)];
            ulong g1g = gt[(q2g >> 8) | (((uint)qhg << 4) & 0x700u)];
            int wg0 = (int)(uint)g0g, wg1 = (int)(uint)(g0g >> 32), wg2 = (int)(uint)g1g, wg3 = (int)(uint)(g1g >> 32);
            global const uchar* bu = ru + (ulong)sb * 56;
            uint s0u = ld_u16_al(bu + 48), s1u = ld_u16_al(bu + 50);
            uint s2u = ld_u16_al(bu + 52), s3u = ld_u16_al(bu + 54);
            ushort ssu = (ushort)((s0u >> 12) | ((s1u >> 8) & 0x00f0u) | ((s2u >> 4) & 0x0f00u) | (s3u & 0xf000u));
            float dsu = (float)as_half(ssu);
            uint scu = ld_u16_al(bu + 48 + (ib >> 1) * 2);
            float dlu = dsu * (float)(2 * ((scu >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1);
            uchar qhu = bu[32 + lane];
            float d0u = (qhu & 0x08u) ? -0.125f : 0.125f, d1u = (qhu & 0x80u) ? -0.125f : 0.125f;
            uint q2u = ld_u16_al(bu + lane * 2);
            ulong g0u = gt[(q2u & 0xFFu) | (((uint)qhu << 8) & 0x700u)];
            ulong g1u = gt[(q2u >> 8) | (((uint)qhu << 4) & 0x700u)];
            int wu0 = (int)(uint)g0u, wu1 = (int)(uint)(g0u >> 32), wu2 = (int)(uint)g1u, wu3 = (int)(uint)(g1u >> 32);
            global const ActQ8_32* xp0 = xb0 + sb * 8 + ib;
            int x0 = xp0->q[l0 * 2 + 0], x1 = xp0->q[l0 * 2 + 1], x2 = xp0->q[l0 * 2 + 2], x3 = xp0->q[l0 * 2 + 3];
            float xd0 = xp0->d;
            ag0 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, x0), wg1, x1), wg2, x2), wg3, x3), xp0, l0, dlg, d0g, d1g);
            au0 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, x0), wu1, x1), wu2, x2), wu3, x3), xp0, l0, dlu, d0u, d1u);
            if (has1) {
                global const ActQ8_32* xp1 = xb1 + sb * 8 + ib;
                int y0 = xp1->q[l0 * 2 + 0], y1 = xp1->q[l0 * 2 + 1], y2 = xp1->q[l0 * 2 + 2], y3 = xp1->q[l0 * 2 + 3];
                float xd1 = xp1->d;
                ag1 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wg0, y0), wg1, y1), wg2, y2), wg3, y3), xp1, l0, dlg, d0g, d1g);
                au1 += iq1m_dot_term(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wu0, y0), wu1, y1), wu2, y2), wu3, y3), xp1, l0, dlu, d0u, d1u);
            }
        }
        float gv0 = sub_group_reduce_add(ag0), uv0 = sub_group_reduce_add(au0);
        if (lane == 0) h_act[(ulong)p0 * 1152 + j] = situ_act(gv0, uv0);
        if (has1) {
            float gv1 = sub_group_reduce_add(ag1), uv1 = sub_group_reduce_add(au1);
            if (lane == 0) h_act[(ulong)p1 * 1152 + j] = situ_act(gv1, uv1);
        }
    }
}

SG16 kernel void moe_dn_grp2_iq4nl_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;
    int sub = lane >> 2, k = lane & 3;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        global const ActQ8_32* hbase = Hq + (ulong)pid * 36ul;
        float acc = 0.0f;
        for (int b0 = 0; b0 < 36; b0 += 4) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uint q4 = ld_u32_u16(blk + 2 + k * 4);
            int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
            uint qh = q4 >> 4;
            int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
            global const ActQ8_32* xp = hbase + b;
            int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[k]), wh, xp->q[k + 4]);
            acc += (float)id * (wd * xp->d);
        }
        float s = sub_group_reduce_add(acc);
        if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = s * topk_w[pid];
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 2) {
        int p0 = sorted_pids[off + c0];
        bool has1 = (c0 + 1 < cnt);
        int p1 = has1 ? sorted_pids[off + c0 + 1] : p0;
        global const ActQ8_32* hb0 = Hq + (ulong)p0 * 36ul;
        global const ActQ8_32* hb1 = Hq + (ulong)p1 * 36ul;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b0 = 0; b0 < 36; b0 += 4) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uint q4 = ld_u32_u16(blk + 2 + k * 4);
            int wl = pack4_s8(IQ4NL_LUT[q4 & 15u], IQ4NL_LUT[(q4 >> 8) & 15u], IQ4NL_LUT[(q4 >> 16) & 15u], IQ4NL_LUT[(q4 >> 24) & 15u]);
            uint qh = q4 >> 4;
            int wh = pack4_s8(IQ4NL_LUT[qh & 15u], IQ4NL_LUT[(qh >> 8) & 15u], IQ4NL_LUT[(qh >> 16) & 15u], IQ4NL_LUT[(qh >> 24) & 15u]);
            global const ActQ8_32* xp0 = hb0 + b;
            acc0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp0->q[k]), wh, xp0->q[k + 4]) * (wd * xp0->d);
            if (has1) {
                global const ActQ8_32* xp1 = hb1 + b;
                acc1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp1->q[k]), wh, xp1->q[k + 4]) * (wd * xp1->d);
            }
        }
        float s0 = sub_group_reduce_add(acc0);
        if (lane == 0) y_pairs[(ulong)p0 * 2304 + r] = s0 * topk_w[p0];
        if (has1) {
            float s1 = sub_group_reduce_add(acc1);
            if (lane == 0) y_pairs[(ulong)p1 * 2304 + r] = s1 * topk_w[p1];
        }
    }
}

SG16 kernel void moe_dn_grp2_q2_0_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes)
{
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;
    int sub = lane >> 3, k = lane & 7;
    if (cnt == 1) {
        int pid = sorted_pids[off];
        global const ActQ8_32* hbase = Hq + (ulong)pid * 36ul;
        float acc = 0.0f;
        for (int b0 = 0; b0 < 18; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
            int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
            int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
            global const ActQ8_32* xv0 = hbase + b * 2;
            global const ActQ8_32* xv1 = xv0 + 1;
            acc += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0->q[k]) * xv0->d
                       + (float)__builtin_IB_dp4a_ss(0, w1, xv1->q[k]) * xv1->d);
        }
        float s = sub_group_reduce_add(acc);
        if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = s * topk_w[pid];
        return;
    }
    for (int c0 = 0; c0 < cnt; c0 += 2) {
        int p0 = sorted_pids[off + c0];
        bool has1 = (c0 + 1 < cnt);
        int p1 = has1 ? sorted_pids[off + c0 + 1] : p0;
        global const ActQ8_32* hb0 = Hq + (ulong)p0 * 36ul;
        global const ActQ8_32* hb1 = Hq + (ulong)p1 * 36ul;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b0 = 0; b0 < 18; b0 += 2) {
            int b = b0 + sub;
            global const uchar* blk = row + (ulong)b * 18;
            float wd = ld_f16_al(blk);
            uchar b_lo = blk[2 + k], b_hi = blk[10 + k];
            int w0 = pack4_s8((int)(b_lo & 3) - 1, (int)((b_lo >> 2) & 3) - 1, (int)((b_lo >> 4) & 3) - 1, (int)((b_lo >> 6) & 3) - 1);
            int w1 = pack4_s8((int)(b_hi & 3) - 1, (int)((b_hi >> 2) & 3) - 1, (int)((b_hi >> 4) & 3) - 1, (int)((b_hi >> 6) & 3) - 1);
            global const ActQ8_32* xv0 = hb0 + b * 2;
            global const ActQ8_32* xv1 = xv0 + 1;
            acc0 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, xv0->q[k]) * xv0->d
                        + (float)__builtin_IB_dp4a_ss(0, w1, xv1->q[k]) * xv1->d);
            if (has1) {
                global const ActQ8_32* yv0 = hb1 + b * 2;
                global const ActQ8_32* yv1 = yv0 + 1;
                acc1 += wd * ((float)__builtin_IB_dp4a_ss(0, w0, yv0->q[k]) * yv0->d
                            + (float)__builtin_IB_dp4a_ss(0, w1, yv1->q[k]) * yv1->d);
            }
        }
        float s0 = sub_group_reduce_add(acc0);
        if (lane == 0) y_pairs[(ulong)p0 * 2304 + r] = s0 * topk_w[p0];
        if (has1) {
            float s1 = sub_group_reduce_add(acc1);
            if (lane == 0) y_pairs[(ulong)p1 * 2304 + r] = s1 * topk_w[p1];
        }
    }
}

#define ZEINK_DN_BODY(NAME, Q2) \
SG16 kernel void NAME(global const uchar* exps, global const int* ids, \
    global const int* offsets, global const int* counts, global const int* pids, \
    global const float* topk, global const ActQ8_32* h, global float* out, \
    global const int* n_uniq, ulong exp_bytes, ulong row_bytes) { \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq[0]) return; \
    int lane = (int)get_local_id(0) & 15; \
    int r = (int)get_group_id(1) * ((int)get_local_size(0) >> 4) + ((int)get_local_id(0) >> 4); \
    int slot = r & 15; \
    global const uchar* tile = exps + (ulong)ids[ug] * exp_bytes + (ulong)(r & ~15) * row_bytes; \
    int count = counts[ug]; \
    int sub = lane >> ((Q2) ? 3 : 2), k = lane & ((Q2) ? 7 : 3); \
    if (count == 1) { \
        int pid = pids[offsets[ug]]; \
        float acc = 0.0f; \
        for (int step = 0; step < 9; ++step) { \
            int b = step * ((Q2) ? 2 : 4) + sub; \
            global const uchar* blk = tile + b * 288; \
            global const uint* q1 = (global const uint*)(blk + 32 + slot * 16); \
            float d = ld_f16_al(blk + slot * 2); \
            int w0, w1; \
            if (Q2) { \
                uint a = (q1[k >> 2] >> ((k & 3) * 2)) & 0x03030303u; \
                uint bq = (q1[2 + (k >> 2)] >> ((k & 3) * 2)) & 0x03030303u; \
                w0 = as_int((a + 0x7f7f7f7fu) ^ 0x80808080u); \
                w1 = as_int((bq + 0x7f7f7f7fu) ^ 0x80808080u); \
            } else { \
                uint lo = q1[k], hi = lo >> 4; \
                w0 = pack4_s8(IQ4NL_LUT[lo & 15u], IQ4NL_LUT[(lo >> 8) & 15u], IQ4NL_LUT[(lo >> 16) & 15u], IQ4NL_LUT[(lo >> 24) & 15u]); \
                w1 = pack4_s8(IQ4NL_LUT[hi & 15u], IQ4NL_LUT[(hi >> 8) & 15u], IQ4NL_LUT[(hi >> 16) & 15u], IQ4NL_LUT[(hi >> 24) & 15u]); \
            } \
            global const ActQ8_32* x = h + (ulong)pid * 36 + ((Q2) ? 2*b : b); \
            if (Q2) acc += d * ((float)__builtin_IB_dp4a_ss(0, w0, x[0].q[k]) * x[0].d + (float)__builtin_IB_dp4a_ss(0, w1, x[1].q[k]) * x[1].d); \
            else acc += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0, x->q[k]), w1, x->q[k + 4]) * (d * x->d); \
        } \
        float v = sub_group_reduce_add(acc); \
        if (lane == 0) out[(ulong)pid * 2304 + r] = v * topk[pid]; \
        return; \
    } \
    for (int c = 0; c < count; c += 4) { \
        int nt = min(4, count - c); \
        int pid[4]; \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        _Pragma("unroll") for (int t = 0; t < 4; ++t) \
            pid[t] = pids[offsets[ug] + c + min(t, nt - 1)]; \
        for (int step = 0; step < 9; ++step) { \
            int b = step * ((Q2) ? 2 : 4) + sub; \
            global const uchar* blk = tile + b * 288; \
            global const uint* q = (global const uint*)(blk + 32 + slot * 16); \
            float d = ld_f16_al(blk + slot * 2); \
            int w0, w1; \
            if (Q2) { \
                uint a = (q[k >> 2] >> ((k & 3) * 2)) & 0x03030303u; \
                uint bq = (q[2 + (k >> 2)] >> ((k & 3) * 2)) & 0x03030303u; \
                w0 = as_int((a + 0x7f7f7f7fu) ^ 0x80808080u); \
                w1 = as_int((bq + 0x7f7f7f7fu) ^ 0x80808080u); \
            } else { \
                uint lo = q[k], hi = lo >> 4; \
                w0 = pack4_s8(IQ4NL_LUT[lo & 15u], IQ4NL_LUT[(lo >> 8) & 15u], IQ4NL_LUT[(lo >> 16) & 15u], IQ4NL_LUT[(lo >> 24) & 15u]); \
                w1 = pack4_s8(IQ4NL_LUT[hi & 15u], IQ4NL_LUT[(hi >> 8) & 15u], IQ4NL_LUT[(hi >> 16) & 15u], IQ4NL_LUT[(hi >> 24) & 15u]); \
            } \
            _Pragma("unroll") for (int t = 0; t < 4; ++t) if (t < nt) { \
                global const ActQ8_32* x = h + (ulong)pid[t] * 36 + ((Q2) ? 2*b : b); \
                if (Q2) acc[t] += d * ((float)__builtin_IB_dp4a_ss(0, w0, x[0].q[k]) * x[0].d + (float)__builtin_IB_dp4a_ss(0, w1, x[1].q[k]) * x[1].d); \
                else acc[t] += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, w0, x->q[k]), w1, x->q[k + 4]) * (d * x->d); \
            } \
        } \
        _Pragma("unroll") for (int t = 0; t < 4; ++t) if (t < nt) { \
            float v = sub_group_reduce_add(acc[t]); \
            if (lane == 0) out[(ulong)pid[t] * 2304 + r] = v * topk[pid[t]]; \
        } \
    } \
}

ZEINK_DN_BODY(moe_dn_grp_zeink_q2, true)
ZEINK_DN_BODY(moe_dn_grp_zeink_iq4, false)

// ---- Tableless NVFP4 MoE Down Kernels (M=1, Grouped Unpacked, Grouped Packed .zeink) ----
// All apply per-expert F32 `dn_scale[e]` once in the FP32 epilogue.
SG16 kernel void moe_dn_nvfp4_m1_sg16(
    global const uchar* exps_base, global const int* topk_idx, global const float* topk_w,
    global const ActQ8_32* Hq, global float* y_pairs,
    ulong exp_bytes, ulong row_bytes, int K_top, global const float* dn_scale)
{
    int pid = (int)get_group_id(0);
    if (pid >= K_top) return;
    int nsg = (int)get_local_size(0) >> 4;
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (r >= 2304) return;
    int e = topk_idx[pid];
    global const uchar* row = exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes;
    float sum = dot_nvfp4_coalesced(row, Hq + (ulong)pid * 36ul, 1152, lane);
    if (lane == 0) {
        float es = (dn_scale != 0) ? dn_scale[e] : 1.0f;
        y_pairs[(ulong)pid * 2304 + r] = sum * (topk_w[pid] * es);
    }
}

#define NVFP4_DN_GRP_BODY(NAME, PACKED) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const float* topk_w, \
    global const ActQ8_32* Hq, global float* y_pairs, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes, global const float* dn_scale) \
{ \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int nsg = (int)get_local_size(0) >> 4; \
    int r = (int)get_group_id(1) * nsg + ((int)get_local_id(0) >> 4); \
    int lane = (int)get_local_id(0) & 15; \
    if (r >= 2304) return; \
    int e = u_exp[ug], off = u_off[ug], cnt = u_cnt[ug]; \
    float es = (dn_scale != 0) ? dn_scale[e] : 1.0f; \
    int slot = r & 15; \
    global const uchar* base_ptr = (PACKED) \
        ? (exps_base + (ulong)e * exp_bytes + (ulong)(r & ~15) * row_bytes) \
        : (exps_base + (ulong)e * exp_bytes + (ulong)r * row_bytes); \
    int sub = lane >> 3, s = (lane >> 1) & 3, h = lane & 1; \
    int q_lo = (s & 1) * 4 + h, q_hi = q_lo + 2; \
    if (cnt == 1) { \
        int pid = sorted_pids[off]; \
        float acc = 0.0f; \
        for (int b0 = 0; b0 < 18; b0 += 2) { \
            int b = b0 + sub; \
            global const uchar* blk = base_ptr + (ulong)b * ((PACKED) ? 576ul : 36ul); \
            float wd = ue4m3_half_to_f32(blk[(PACKED) ? (slot * 4 + s) : s]); \
            uint q4 = (PACKED) ? ((global const uint*)(blk + 64 + slot * 32))[s * 2 + h] \
                               : ld_u32_u16(blk + 4 + s * 8 + h * 4); \
            int wl = pack4_nvfp4(q4); \
            int wh = pack4_nvfp4(q4 >> 4); \
            global const ActQ8_32* xp = Hq + (ulong)pid * 36ul + b * 2 + (s >> 1); \
            int id = __builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]); \
            acc += (float)id * (wd * xp->d); \
        } \
        float v = sub_group_reduce_add(acc); \
        if (lane == 0) y_pairs[(ulong)pid * 2304 + r] = v * (topk_w[pid] * es); \
        return; \
    } \
    for (int c0 = 0; c0 < cnt; c0 += 4) { \
        int mt = min(4, cnt - c0); \
        int p0 = sorted_pids[off + c0]; \
        int p1 = (mt > 1) ? sorted_pids[off + c0 + 1] : p0; \
        int p2 = (mt > 2) ? sorted_pids[off + c0 + 2] : p0; \
        int p3 = (mt > 3) ? sorted_pids[off + c0 + 3] : p0; \
        ulong b0p = (ulong)p0 * 36ul, b1p = (ulong)p1 * 36ul, b2p = (ulong)p2 * 36ul, b3p = (ulong)p3 * 36ul; \
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
        for (int b0 = 0; b0 < 18; b0 += 2) { \
            int b = b0 + sub; \
            global const uchar* blk = base_ptr + (ulong)b * ((PACKED) ? 576ul : 36ul); \
            float wd = ue4m3_half_to_f32(blk[(PACKED) ? (slot * 4 + s) : s]); \
            uint q4 = (PACKED) ? ((global const uint*)(blk + 64 + slot * 32))[s * 2 + h] \
                               : ld_u32_u16(blk + 4 + s * 8 + h * 4); \
            int wl = pack4_nvfp4(q4); \
            int wh = pack4_nvfp4(q4 >> 4); \
            int xoff = b * 2 + (s >> 1); \
            global const ActQ8_32* xp = Hq + b0p + xoff; \
            a0 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]) * (wd * xp->d); \
            if (mt > 1) { xp = Hq + b1p + xoff; a1 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]) * (wd * xp->d); } \
            if (mt > 2) { xp = Hq + b2p + xoff; a2 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]) * (wd * xp->d); } \
            if (mt > 3) { xp = Hq + b3p + xoff; a3 += (float)__builtin_IB_dp4a_ss(__builtin_IB_dp4a_ss(0, wl, xp->q[q_lo]), wh, xp->q[q_hi]) * (wd * xp->d); } \
        } \
        float v = sub_group_reduce_add(a0); \
        if (lane == 0) y_pairs[(ulong)p0 * 2304 + r] = v * (topk_w[p0] * es); \
        if (mt > 1) { v = sub_group_reduce_add(a1); if (lane == 0) y_pairs[(ulong)p1 * 2304 + r] = v * (topk_w[p1] * es); } \
        if (mt > 2) { v = sub_group_reduce_add(a2); if (lane == 0) y_pairs[(ulong)p2 * 2304 + r] = v * (topk_w[p2] * es); } \
        if (mt > 3) { v = sub_group_reduce_add(a3); if (lane == 0) y_pairs[(ulong)p3 * 2304 + r] = v * (topk_w[p3] * es); } \
    } \
}

NVFP4_DN_GRP_BODY(moe_dn_grp_nvfp4_sg16, false)
NVFP4_DN_GRP_BODY(moe_dn_grp_zeink_nvfp4, true)
#undef NVFP4_DN_GRP_BODY
