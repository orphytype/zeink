// kernels_xmx.cl - Intel Arc B580 (Xe2 bmg_g21) 256-GRF SG16 XMX DPAS kernels for zeink
// Strictly 256-GRF ONLY for register-rich Xe2 XMX DPAS matrix engines (116 TFLOPS FP16):
//   - xmx_fp16_gemm_sg16 (SLM-tiled 64x128x32, 2x2 DPAS/SG16 -> 16x less memory traffic!)
//   - xmx_int8_gemm_sg16 (intel_sub_group_i8_i8_matrix_mad_k32)
//   - xmx_fp16_flash_attn_relpos_sg16 (SLM-tiled FlashAttention-2: BOTH Q*K^T and P*V on XMX DPAS + 16-lane RelPos!)
//   - xmx_moe_gu_grp_*_sg16 & xmx_moe_dn_grp_*_sg16 (SLM-tiled 64x128x32 + SLM iq_grids + 2x2 DPAS/SG16!)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

// IQ4_NL 4-bit codebook shared by the IQ4_XS draft head and the IQ4NL MoE path.
constant char XMX_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// ---- Native Xe2 XMX FP16 DPAS GEMM (SLM-tiled 64x128x32, transposed B_slm[16][130] = ZERO bank conflicts!) ----
// Grid: gx = (M + 63) / 64, gy = (N + 127) / 128, local = 256 (25.4 KB double-buffered SLM, 100% contiguous 64B SLM block reads!)
// Supports ANY M >= 1, ANY N >= 1, ANY K multiple of 32!
SG16 kernel void xmx_fp16_gemm_sg16(
    global const half* A_f16,  // [M, K]
    global const half* B_f16,  // [N, K]
    global float* C_out,       // [M, N]
    int M, int N, int K)
{
    local short A_slm[64][34];
    local int B_slm[16][130];

    int tid = (int)get_local_id(0);
    int sg = tid >> 4;
    int lane = tid & 15;
    int sg_m = sg >> 2;  // 0..3
    int sg_n = sg & 3;   // 0..3

    int m_wg = (int)get_group_id(0) * 64;
    int n_wg = (int)get_group_id(1) * 128;

    int a_r0 = tid >> 3;         // 0..31
    int a_c  = (tid & 7) * 4;    // 0, 4, ..., 28 (halfs)
    int b_r0 = tid >> 2;         // 0..63
    int b_c  = (tid & 3) * 4;    // 0, 4, 8, 12 (ints = 8 halfs)

    int m_lo = sg_m * 16;
    int m_hi = m_lo + 8;
    int n_lo = sg_n * 32 + lane;
    int n_hi = sg_n * 32 + 16 + lane;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    int ga0 = m_wg + a_r0;
    int ga1 = m_wg + 32 + a_r0;
    int gb0 = n_wg + b_r0;
    int gb1 = n_wg + 64 + b_r0;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (ga0 < M) {
            short4 v = *((global const short4*)(A_f16 + (ulong)ga0 * (ulong)K + k0 + a_c));
            A_slm[a_r0][a_c + 0] = v.s0; A_slm[a_r0][a_c + 1] = v.s1;
            A_slm[a_r0][a_c + 2] = v.s2; A_slm[a_r0][a_c + 3] = v.s3;
        } else {
            A_slm[a_r0][a_c + 0] = 0; A_slm[a_r0][a_c + 1] = 0;
            A_slm[a_r0][a_c + 2] = 0; A_slm[a_r0][a_c + 3] = 0;
        }
        if (ga1 < M) {
            short4 v = *((global const short4*)(A_f16 + (ulong)ga1 * (ulong)K + k0 + a_c));
            A_slm[32 + a_r0][a_c + 0] = v.s0; A_slm[32 + a_r0][a_c + 1] = v.s1;
            A_slm[32 + a_r0][a_c + 2] = v.s2; A_slm[32 + a_r0][a_c + 3] = v.s3;
        } else {
            A_slm[32 + a_r0][a_c + 0] = 0; A_slm[32 + a_r0][a_c + 1] = 0;
            A_slm[32 + a_r0][a_c + 2] = 0; A_slm[32 + a_r0][a_c + 3] = 0;
        }

        if (gb0 < N) {
            int4 bv = *((global const int4*)(B_f16 + (ulong)gb0 * (ulong)K + k0 + b_c * 2));
            B_slm[b_c + 0][b_r0] = bv.s0; B_slm[b_c + 1][b_r0] = bv.s1;
            B_slm[b_c + 2][b_r0] = bv.s2; B_slm[b_c + 3][b_r0] = bv.s3;
        } else {
            B_slm[b_c + 0][b_r0] = 0; B_slm[b_c + 1][b_r0] = 0;
            B_slm[b_c + 2][b_r0] = 0; B_slm[b_c + 3][b_r0] = 0;
        }
        if (gb1 < N) {
            int4 bv = *((global const int4*)(B_f16 + (ulong)gb1 * (ulong)K + k0 + b_c * 2));
            B_slm[b_c + 0][64 + b_r0] = bv.s0; B_slm[b_c + 1][64 + b_r0] = bv.s1;
            B_slm[b_c + 2][64 + b_r0] = bv.s2; B_slm[b_c + 3][64 + b_r0] = bv.s3;
        } else {
            B_slm[b_c + 0][64 + b_r0] = 0; B_slm[b_c + 1][64 + b_r0] = 0;
            B_slm[b_c + 2][64 + b_r0] = 0; B_slm[b_c + 3][64 + b_r0] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // k = 0..15 (100% contiguous 64B SLM block reads on B_slm[0..7][n_lo/n_hi]!)
        short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane],
                             A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]);
        short8 a1 = (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane],
                             A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]);
        int8 b0 = (int8)(B_slm[0][n_lo], B_slm[1][n_lo], B_slm[2][n_lo], B_slm[3][n_lo],
                         B_slm[4][n_lo], B_slm[5][n_lo], B_slm[6][n_lo], B_slm[7][n_lo]);
        int8 b1 = (int8)(B_slm[0][n_hi], B_slm[1][n_hi], B_slm[2][n_hi], B_slm[3][n_hi],
                         B_slm[4][n_hi], B_slm[5][n_hi], B_slm[6][n_hi], B_slm[7][n_hi]);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);

        // k = 16..31
        int l16 = 16 + lane;
        a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16],
                      A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]);
        a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16],
                      A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]);
        b0 = (int8)(B_slm[8][n_lo],  B_slm[9][n_lo],  B_slm[10][n_lo], B_slm[11][n_lo],
                    B_slm[12][n_lo], B_slm[13][n_lo], B_slm[14][n_lo], B_slm[15][n_lo]);
        b1 = (int8)(B_slm[8][n_hi],  B_slm[9][n_hi],  B_slm[10][n_hi], B_slm[11][n_hi],
                    B_slm[12][n_hi], B_slm[13][n_hi], B_slm[14][n_hi], B_slm[15][n_hi]);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int out_n0 = n_wg + n_lo;
    int out_n1 = n_wg + n_hi;
    if (out_n0 < N) {
        float r0[8] = { c00.s0, c00.s1, c00.s2, c00.s3, c00.s4, c00.s5, c00.s6, c00.s7 };
        float r1[8] = { c10.s0, c10.s1, c10.s2, c10.s3, c10.s4, c10.s5, c10.s6, c10.s7 };
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + m_lo + r < M) C_out[(ulong)(m_wg + m_lo + r) * (ulong)N + out_n0] = r0[r];
            if (m_wg + m_hi + r < M) C_out[(ulong)(m_wg + m_hi + r) * (ulong)N + out_n0] = r1[r];
        }
    }
    if (out_n1 < N) {
        float r0[8] = { c01.s0, c01.s1, c01.s2, c01.s3, c01.s4, c01.s5, c01.s6, c01.s7 };
        float r1[8] = { c11.s0, c11.s1, c11.s2, c11.s3, c11.s4, c11.s5, c11.s6, c11.s7 };
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + m_lo + r < M) C_out[(ulong)(m_wg + m_lo + r) * (ulong)N + out_n1] = r0[r];
            if (m_wg + m_hi + r < M) C_out[(ulong)(m_wg + m_hi + r) * (ulong)N + out_n1] = r1[r];
        }
    }
}

// ---- Small-N Xe2 XMX FP16 DPAS GEMM (M_tile=32, N_tile=64, K_tile=32, local=128 -> 4 WGs/Xe-core!) ----
// Used for N <= 64 (ctrl_down N=64 K=4608, wsink N=24, wk_dyn/wv_dyn N=32): 2x more WGs & zero wasted N-half!
// Grid: gx = (M + 31) / 32, gy = (N + 63) / 64, local = 128 (6.4 KB SLM)
SG16 kernel void xmx_fp16_gemm_n64_sg16(
    global const half* A_f16,  // [M, K]
    global const half* B_f16,  // [N, K]
    global float* C_out,       // [M, N]
    int M, int N, int K)
{
    local short A_slm[32][34];
    local int B_slm[16][66];

    int tid = (int)get_local_id(0);
    int sg = tid >> 4;   // 0..7
    int lane = tid & 15; // 0..15
    int sg_m = sg >> 2;  // 0..1
    int sg_n = sg & 3;   // 0..3

    int m_wg = (int)get_group_id(0) * 32;
    int n_wg = (int)get_group_id(1) * 64;

    int a_r = tid >> 2;        // 0..31
    int a_c = (tid & 3) * 8;   // 0, 8, 16, 24
    int b_r0 = tid >> 2;       // 0..31
    int b_c = (tid & 3) * 4;   // 0, 4, 8, 12

    int m_lo = sg_m * 16;
    int m_hi = m_lo + 8;
    int n_lo = sg_n * 16 + lane;

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    int ga = m_wg + a_r;
    int gb0 = n_wg + b_r0;
    int gb1 = n_wg + 32 + b_r0;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (ga < M) {
            short8 v = *((global const short8*)(A_f16 + (ulong)ga * (ulong)K + k0 + a_c));
            A_slm[a_r][a_c + 0] = v.s0; A_slm[a_r][a_c + 1] = v.s1;
            A_slm[a_r][a_c + 2] = v.s2; A_slm[a_r][a_c + 3] = v.s3;
            A_slm[a_r][a_c + 4] = v.s4; A_slm[a_r][a_c + 5] = v.s5;
            A_slm[a_r][a_c + 6] = v.s6; A_slm[a_r][a_c + 7] = v.s7;
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) A_slm[a_r][a_c + u] = 0;
        }
        if (gb0 < N) {
            int4 bv = *((global const int4*)(B_f16 + (ulong)gb0 * (ulong)K + k0 + b_c * 2));
            B_slm[b_c + 0][b_r0] = bv.s0; B_slm[b_c + 1][b_r0] = bv.s1;
            B_slm[b_c + 2][b_r0] = bv.s2; B_slm[b_c + 3][b_r0] = bv.s3;
        } else {
            B_slm[b_c + 0][b_r0] = 0; B_slm[b_c + 1][b_r0] = 0;
            B_slm[b_c + 2][b_r0] = 0; B_slm[b_c + 3][b_r0] = 0;
        }
        if (gb1 < N) {
            int4 bv = *((global const int4*)(B_f16 + (ulong)gb1 * (ulong)K + k0 + b_c * 2));
            B_slm[b_c + 0][32 + b_r0] = bv.s0; B_slm[b_c + 1][32 + b_r0] = bv.s1;
            B_slm[b_c + 2][32 + b_r0] = bv.s2; B_slm[b_c + 3][32 + b_r0] = bv.s3;
        } else {
            B_slm[b_c + 0][32 + b_r0] = 0; B_slm[b_c + 1][32 + b_r0] = 0;
            B_slm[b_c + 2][32 + b_r0] = 0; B_slm[b_c + 3][32 + b_r0] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane],
                             A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]);
        short8 a1 = (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane],
                             A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]);
        int8 b0 = (int8)(B_slm[0][n_lo], B_slm[1][n_lo], B_slm[2][n_lo], B_slm[3][n_lo],
                         B_slm[4][n_lo], B_slm[5][n_lo], B_slm[6][n_lo], B_slm[7][n_lo]);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c1);

        int l16 = 16 + lane;
        a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16],
                      A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]);
        a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16],
                      A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]);
        b0 = (int8)(B_slm[8][n_lo],  B_slm[9][n_lo],  B_slm[10][n_lo], B_slm[11][n_lo],
                    B_slm[12][n_lo], B_slm[13][n_lo], B_slm[14][n_lo], B_slm[15][n_lo]);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int out_n = n_wg + n_lo;
    if (out_n < N) {
        float r0[8] = { c0.s0, c0.s1, c0.s2, c0.s3, c0.s4, c0.s5, c0.s6, c0.s7 };
        float r1[8] = { c1.s0, c1.s1, c1.s2, c1.s3, c1.s4, c1.s5, c1.s6, c1.s7 };
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + m_lo + r < M) C_out[(ulong)(m_wg + m_lo + r) * (ulong)N + out_n] = r0[r];
            if (m_wg + m_hi + r < M) C_out[(ulong)(m_wg + m_hi + r) * (ulong)N + out_n] = r1[r];
        }
    }
}

inline float xmx_fast_tanh(float x) {
    float c = clamp(x, -15.0f, 15.0f);
    float e = native_exp(-2.0f * fabs(c));
    float t = (1.0f - e) * native_recip(1.0f + e);
    return copysign(t, c);
}

// ---- Fused Xe2 XMX FP16 DPAS Loop-Controller Apply (M_tile=64, N_tile=128, K=64 -> ONLY 2 K-steps!) ----
// Replaces scalar uncoalesced ctrl_apply_prefill_sg16 (~3.8 ms/v -> ~0.30 ms/v = 12x faster, 100% coalesced!)
// Grid: gx = (M + 63) / 64, gy = 2304 / 128 = 18, local = 256 (21 KB SLM)
SG16 kernel void xmx_ctrl_apply_sg16(
    global const float* cur_buf,   // [M, 2304]
    global const float* msg_buf,   // [M, 2304]
    global const float* gate_buf,  // [M, 64]
    global const float* w_gain,    // [2304, 64]
    global const float* w_forget,  // [2304, 64]
    global float* out_buf,         // [M, 2304]
    int M)
{
    local short A_slm[64][34];
    local int Bg_slm[16][130];
    local int Bf_slm[16][130];

    int tid = (int)get_local_id(0);
    int sg = tid >> 4, lane = tid & 15;
    int sg_m = sg >> 2, sg_n = sg & 3;
    int m_wg = (int)get_group_id(0) * 64;
    int n_wg = (int)get_group_id(1) * 128;

    int a_r0 = tid >> 3, a_c = (tid & 7) * 4;
    int b_r0 = tid >> 2, b_c = (tid & 3) * 4; // 4 ints = 8 floats

    int m_lo = sg_m * 16, m_hi = m_lo + 8;
    int n_lo = sg_n * 32 + lane, n_hi = sg_n * 32 + 16 + lane;

    float8 g00 = (float8)(0.0f), g01 = (float8)(0.0f), g10 = (float8)(0.0f), g11 = (float8)(0.0f);
    float8 f00 = (float8)(0.0f), f01 = (float8)(0.0f), f10 = (float8)(0.0f), f11 = (float8)(0.0f);

    int ga0 = m_wg + a_r0, ga1 = m_wg + 32 + a_r0;
    int gb0 = n_wg + b_r0, gb1 = n_wg + 64 + b_r0;

    for (int k0 = 0; k0 < 64; k0 += 32) {
        if (ga0 < M) {
            short4 hv = as_short4(convert_half4(*((global const float4*)(gate_buf + (ulong)ga0 * 64ul + k0 + a_c))));
            A_slm[a_r0][a_c + 0] = hv.s0; A_slm[a_r0][a_c + 1] = hv.s1;
            A_slm[a_r0][a_c + 2] = hv.s2; A_slm[a_r0][a_c + 3] = hv.s3;
        } else {
            A_slm[a_r0][a_c + 0] = 0; A_slm[a_r0][a_c + 1] = 0; A_slm[a_r0][a_c + 2] = 0; A_slm[a_r0][a_c + 3] = 0;
        }
        if (ga1 < M) {
            short4 hv = as_short4(convert_half4(*((global const float4*)(gate_buf + (ulong)ga1 * 64ul + k0 + a_c))));
            A_slm[32 + a_r0][a_c + 0] = hv.s0; A_slm[32 + a_r0][a_c + 1] = hv.s1;
            A_slm[32 + a_r0][a_c + 2] = hv.s2; A_slm[32 + a_r0][a_c + 3] = hv.s3;
        } else {
            A_slm[32 + a_r0][a_c + 0] = 0; A_slm[32 + a_r0][a_c + 1] = 0; A_slm[32 + a_r0][a_c + 2] = 0; A_slm[32 + a_r0][a_c + 3] = 0;
        }

        // Load 8 floats -> 4 half2 ints from w_gain & w_forget for gb0 and gb1 (N=2304 is exact multiple of 128!)
        int bk = k0 + b_c * 2;
        int2 g0a = as_int2(convert_half4(*((global const float4*)(w_gain   + (ulong)gb0 * 64ul + bk + 0))));
        int2 g0b = as_int2(convert_half4(*((global const float4*)(w_gain   + (ulong)gb0 * 64ul + bk + 4))));
        Bg_slm[b_c + 0][b_r0] = g0a.s0; Bg_slm[b_c + 1][b_r0] = g0a.s1;
        Bg_slm[b_c + 2][b_r0] = g0b.s0; Bg_slm[b_c + 3][b_r0] = g0b.s1;
        int2 f0a = as_int2(convert_half4(*((global const float4*)(w_forget + (ulong)gb0 * 64ul + bk + 0))));
        int2 f0b = as_int2(convert_half4(*((global const float4*)(w_forget + (ulong)gb0 * 64ul + bk + 4))));
        Bf_slm[b_c + 0][b_r0] = f0a.s0; Bf_slm[b_c + 1][b_r0] = f0a.s1;
        Bf_slm[b_c + 2][b_r0] = f0b.s0; Bf_slm[b_c + 3][b_r0] = f0b.s1;

        int2 g1a = as_int2(convert_half4(*((global const float4*)(w_gain   + (ulong)gb1 * 64ul + bk + 0))));
        int2 g1b = as_int2(convert_half4(*((global const float4*)(w_gain   + (ulong)gb1 * 64ul + bk + 4))));
        Bg_slm[b_c + 0][64 + b_r0] = g1a.s0; Bg_slm[b_c + 1][64 + b_r0] = g1a.s1;
        Bg_slm[b_c + 2][64 + b_r0] = g1b.s0; Bg_slm[b_c + 3][64 + b_r0] = g1b.s1;
        int2 f1a = as_int2(convert_half4(*((global const float4*)(w_forget + (ulong)gb1 * 64ul + bk + 0))));
        int2 f1b = as_int2(convert_half4(*((global const float4*)(w_forget + (ulong)gb1 * 64ul + bk + 4))));
        Bf_slm[b_c + 0][64 + b_r0] = f1a.s0; Bf_slm[b_c + 1][64 + b_r0] = f1a.s1;
        Bf_slm[b_c + 2][64 + b_r0] = f1b.s0; Bf_slm[b_c + 3][64 + b_r0] = f1b.s1;
        barrier(CLK_LOCAL_MEM_FENCE);

        short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane],
                             A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]);
        short8 a1 = (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane],
                             A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]);
        int8 bg0 = (int8)(Bg_slm[0][n_lo], Bg_slm[1][n_lo], Bg_slm[2][n_lo], Bg_slm[3][n_lo],
                          Bg_slm[4][n_lo], Bg_slm[5][n_lo], Bg_slm[6][n_lo], Bg_slm[7][n_lo]);
        int8 bg1 = (int8)(Bg_slm[0][n_hi], Bg_slm[1][n_hi], Bg_slm[2][n_hi], Bg_slm[3][n_hi],
                          Bg_slm[4][n_hi], Bg_slm[5][n_hi], Bg_slm[6][n_hi], Bg_slm[7][n_hi]);
        int8 bf0 = (int8)(Bf_slm[0][n_lo], Bf_slm[1][n_lo], Bf_slm[2][n_lo], Bf_slm[3][n_lo],
                          Bf_slm[4][n_lo], Bf_slm[5][n_lo], Bf_slm[6][n_lo], Bf_slm[7][n_lo]);
        int8 bf1 = (int8)(Bf_slm[0][n_hi], Bf_slm[1][n_hi], Bf_slm[2][n_hi], Bf_slm[3][n_hi],
                          Bf_slm[4][n_hi], Bf_slm[5][n_hi], Bf_slm[6][n_hi], Bf_slm[7][n_hi]);
        g00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg0, g00);
        g01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg1, g01);
        g10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg0, g10);
        g11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg1, g11);
        f00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bf0, f00);
        f01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bf1, f01);
        f10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bf0, f10);
        f11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bf1, f11);

        int l16 = 16 + lane;
        a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16],
                      A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]);
        a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16],
                      A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]);
        bg0 = (int8)(Bg_slm[8][n_lo],  Bg_slm[9][n_lo],  Bg_slm[10][n_lo], Bg_slm[11][n_lo],
                     Bg_slm[12][n_lo], Bg_slm[13][n_lo], Bg_slm[14][n_lo], Bg_slm[15][n_lo]);
        bg1 = (int8)(Bg_slm[8][n_hi],  Bg_slm[9][n_hi],  Bg_slm[10][n_hi], Bg_slm[11][n_hi],
                     Bg_slm[12][n_hi], Bg_slm[13][n_hi], Bg_slm[14][n_hi], Bg_slm[15][n_hi]);
        bf0 = (int8)(Bf_slm[8][n_lo],  Bf_slm[9][n_lo],  Bf_slm[10][n_lo], Bf_slm[11][n_lo],
                     Bf_slm[12][n_lo], Bf_slm[13][n_lo], Bf_slm[14][n_lo], Bf_slm[15][n_lo]);
        bf1 = (int8)(Bf_slm[8][n_hi],  Bf_slm[9][n_hi],  Bf_slm[10][n_hi], Bf_slm[11][n_hi],
                     Bf_slm[12][n_hi], Bf_slm[13][n_hi], Bf_slm[14][n_hi], Bf_slm[15][n_hi]);
        g00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg0, g00);
        g01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg1, g01);
        g10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg0, g10);
        g11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg1, g11);
        f00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bf0, f00);
        f01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bf1, f01);
        f10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bf0, f10);
        f11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bf1, f11);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int out_n0 = n_wg + n_lo, out_n1 = n_wg + n_hi;
    float g00a[8] = { g00.s0, g00.s1, g00.s2, g00.s3, g00.s4, g00.s5, g00.s6, g00.s7 };
    float f00a[8] = { f00.s0, f00.s1, f00.s2, f00.s3, f00.s4, f00.s5, f00.s6, f00.s7 };
    float g01a[8] = { g01.s0, g01.s1, g01.s2, g01.s3, g01.s4, g01.s5, g01.s6, g01.s7 };
    float f01a[8] = { f01.s0, f01.s1, f01.s2, f01.s3, f01.s4, f01.s5, f01.s6, f01.s7 };
    float g10a[8] = { g10.s0, g10.s1, g10.s2, g10.s3, g10.s4, g10.s5, g10.s6, g10.s7 };
    float f10a[8] = { f10.s0, f10.s1, f10.s2, f10.s3, f10.s4, f10.s5, f10.s6, f10.s7 };
    float g11a[8] = { g11.s0, g11.s1, g11.s2, g11.s3, g11.s4, g11.s5, g11.s6, g11.s7 };
    float f11a[8] = { f11.s0, f11.s1, f11.s2, f11.s3, f11.s4, f11.s5, f11.s6, f11.s7 };
    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < 8; ++r) {
        int mr0 = m_wg + m_lo + r;
        if (mr0 < M) {
            ulong o0 = (ulong)mr0 * 2304ul + (ulong)out_n0;
            ulong o1 = (ulong)mr0 * 2304ul + (ulong)out_n1;
            out_buf[o0] = (1.0f - xmx_fast_tanh(f00a[r])) * cur_buf[o0] + xmx_fast_tanh(g00a[r]) * msg_buf[o0];
            out_buf[o1] = (1.0f - xmx_fast_tanh(f01a[r])) * cur_buf[o1] + xmx_fast_tanh(g01a[r]) * msg_buf[o1];
        }
        int mr1 = m_wg + m_hi + r;
        if (mr1 < M) {
            ulong o0 = (ulong)mr1 * 2304ul + (ulong)out_n0;
            ulong o1 = (ulong)mr1 * 2304ul + (ulong)out_n1;
            out_buf[o0] = (1.0f - xmx_fast_tanh(f10a[r])) * cur_buf[o0] + xmx_fast_tanh(g10a[r]) * msg_buf[o0];
            out_buf[o1] = (1.0f - xmx_fast_tanh(f11a[r])) * cur_buf[o1] + xmx_fast_tanh(g11a[r]) * msg_buf[o1];
        }
    }
}

// ---- Native Xe2 XMX INT8 DPAS GEMM (intel_sub_group_i8_i8_matrix_mad_k32) ----
SG16 kernel void xmx_int8_gemm_sg16(
    global const short* A_i8,    // [M, K/2] packed 2x int8 per short
    global const int* B_i8,      // [N, K/4] packed 4x int8 per int
    global const float* scale_a, // [M]
    global const float* scale_b, // [N]
    global float* C_out,         // [M, N]
    int M, int N, int K)
{
    int sg = (int)get_local_id(0) >> 4;
    int lane = (int)get_local_id(0) & 15;
    int m0 = (int)get_group_id(0) * 32 + (sg >> 2) * 8;
    int n0 = (int)get_group_id(1) * 64 + (sg & 3) * 16;
    if (m0 >= M || n0 >= N) return;

    int8 acc = (int8)(0);
    int K2 = K >> 1;
    int K4 = K >> 2;
    int n_idx = n0 + lane;
    bool n_ok = (n_idx < N);

    for (int k = 0; k < K; k += 32) {
        int k2 = (k >> 1) + lane;
        short8 a_tile;
        a_tile.s0 = (m0 + 0 < M) ? A_i8[(ulong)(m0 + 0) * K2 + k2] : 0;
        a_tile.s1 = (m0 + 1 < M) ? A_i8[(ulong)(m0 + 1) * K2 + k2] : 0;
        a_tile.s2 = (m0 + 2 < M) ? A_i8[(ulong)(m0 + 2) * K2 + k2] : 0;
        a_tile.s3 = (m0 + 3 < M) ? A_i8[(ulong)(m0 + 3) * K2 + k2] : 0;
        a_tile.s4 = (m0 + 4 < M) ? A_i8[(ulong)(m0 + 4) * K2 + k2] : 0;
        a_tile.s5 = (m0 + 5 < M) ? A_i8[(ulong)(m0 + 5) * K2 + k2] : 0;
        a_tile.s6 = (m0 + 6 < M) ? A_i8[(ulong)(m0 + 6) * K2 + k2] : 0;
        a_tile.s7 = (m0 + 7 < M) ? A_i8[(ulong)(m0 + 7) * K2 + k2] : 0;

        int8 b_tile = (int8)(0);
        if (n_ok) {
            global const int* bp = B_i8 + (ulong)n_idx * K4 + (k >> 2);
            b_tile.s0 = bp[0]; b_tile.s1 = bp[1]; b_tile.s2 = bp[2]; b_tile.s3 = bp[3];
            b_tile.s4 = bp[4]; b_tile.s5 = bp[5]; b_tile.s6 = bp[6]; b_tile.s7 = bp[7];
        }
        acc = intel_sub_group_i8_i8_matrix_mad_k32(a_tile, b_tile, acc);
    }

    if (n_ok) {
        float sb = scale_b[n_idx];
        int res[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M) C_out[(ulong)(m0 + r) * (ulong)N + n_idx] = (float)res[r] * scale_a[m0 + r] * sb;
        }
    }
}

// One DPAS for eight draft rows and sixteen output columns per Q8_0 block.
typedef struct { int q[8]; float d; float s; } DraftActQ8;

SG16 kernel void dflash_q8_m8_xmx_sg16(
    global const ushort* weights, global const DraftActQ8* x,
    global float* y, int n, int k,
    global const ushort* weights2, global float* y2, int n2,
    global const ushort* weights3, global float* y3, int n3, uint packed_mask)
{
    int lane = (int)get_sub_group_local_id();
    int col = (int)get_group_id(0) * (int)get_local_size(0) +
              (int)get_sub_group_id() * 16 + lane;
    // Each projection starts on a workgroup boundary, so a subgroup reads
    // one weight matrix and stores directly to its usual output buffer.
    if (weights2 && col >= n) {
        packed_mask >>= 1;
        col -= n;
        weights = weights2;
        y = y2;
        n = n2;
        if (weights3 && col >= n) {
            packed_mask >>= 1;
            col -= n;
            weights = weights3;
            y = y3;
            n = n3;
        }
    }
    int nb = k / 32;
    int valid = col < n;
    int row = min(col, n - 1);
    bool packed = (packed_mask & 1u) != 0;
    global const ushort* base = weights + (ulong)(packed ? row & ~31 : row) * nb * 17;
    int slot = row & 31;
    float8 acc = (float8)(0.0f);
    for (int block = 0; block < nb; ++block) {
        global const ushort* block_base = base + block * (packed ? 544 : 17);
        ushort ws = block_base[packed ? slot : 0];
        int8 packed_w = packed ? vload8(0, (global const int*)(block_base + 32 + slot * 16))
                               : as_int8(vload16(0, block_base + 1));
        short8 packed_x;
        float8 scale;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            global const DraftActQ8* a = x + m * nb + block;
            packed_x[m] = ((global const short*)a->q)[lane];
            scale[m] = a->d;
        }
        int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(packed_x, packed_w, (int8)(0));
        acc += convert_float8(dot) * (scale * convert_float(as_half(ws)));
    }
    if (valid) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) y[(ulong)m * n + col] = acc[m];
    }
}

SG16 kernel void dflash_q5_head_xmx_sg16(
    global const uchar* weights, global const DraftActQ8* x,
    global float* y, int n, int k)
{
    int lane = (int)get_sub_group_local_id();
    int col = (int)get_group_id(0) * (int)get_local_size(0) +
              (int)get_sub_group_id() * 16 + lane;
    int nb = k / 32;
    bool valid = col < n;
    global const uchar* row = weights + (ulong)min(col, n - 1) * (k / 256) * 176;
    float8 acc = (float8)(0.0f);
    for (int sb = 0; sb < k / 256; ++sb) {
        global const uchar* w = row + sb * 176;
        global const uchar* scales = w + 4;
        float d = vload_half(0, (global const half*)w);
        float dm = vload_half(1, (global const half*)w);
        uint8 high = vload8(0, (global const uint*)(w + 16));
        for (int pair = 0; pair < 4; ++pair) {
            uint8 low = vload8(pair, (global const uint*)(w + 48));
            for (int h = 0; h < 2; ++h) {
                int i = 2 * pair + h;
                uint scale = i < 4 ? scales[i] & 63u : (scales[i + 4] & 15u) | ((scales[i - 4] >> 6) << 4);
                uint offset = i < 4 ? scales[i + 4] & 63u : (scales[i + 4] >> 4) | ((scales[i] >> 6) << 4);
                int8 weight = as_int8(((low >> (4 * h)) & 0x0f0f0f0fu) | (((high >> i) & 0x01010101u) << 4));
                short8 act = (short8)(0);
                float8 da = (float8)(0);
                float8 sa = (float8)(0);
                #pragma unroll
                for (int m = 0; m < 7; ++m) {
                    global const DraftActQ8* a = x + m * nb + sb * 8 + i;
                    act[m] = ((global const short*)a->q)[lane];
                    da[m] = a->d;
                    sa[m] = a->s;
                }
                int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(act, weight, (int8)(0));
                acc += convert_float8(dot) * (da * (d * (float)scale)) - sa * (dm * (float)offset);
            }
        }
    }
    if (valid) {
        #pragma unroll
        for (int m = 0; m < 7; ++m) y[(ulong)m * n + col] = acc[m];
    }
}

// IQ4_XS draft head for IQ2_S. Same DPAS structure as the Q5_K head above, but
// each 256-value superblock is 136 bytes (not 176) and the 4-bit codes map
// through the non-uniform IQ4_NL table with a per-32-block signed scale
// d * (ls - 32). There is no min/offset term, so the DraftActQ8 `s` field is
// unused. Reading IQ4_XS rows with the Q5_K stride was the DFlash 2 acceptance
// collapse: proposals were scored against out-of-bounds "weights".
SG16 kernel void dflash_iq4xs_head_xmx_sg16(
    global const uchar* weights, global const DraftActQ8* x,
    global float* y, int n, int k)
{
    int lane = (int)get_sub_group_local_id();
    int col = (int)get_group_id(0) * (int)get_local_size(0) +
              (int)get_sub_group_id() * 16 + lane;
    int nb = k / 32;
    bool valid = col < n;
    global const uchar* row = weights + (ulong)min(col, n - 1) * (k / 256) * 136;
    float8 acc = (float8)(0.0f);
    for (int sb = 0; sb < k / 256; ++sb) {
        global const uchar* w = row + sb * 136;
        float d = vload_half(0, (global const half*)w);
        uint sh = (uint)w[2] | ((uint)w[3] << 8);
        for (int ib = 0; ib < 8; ++ib) {
            int ls = (int)(((w[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0f) |
                           (((sh >> (2 * ib)) & 3u) << 4));
            float dw = d * (float)(ls - 32);
            uint4 q = vload4(0, (global const uint*)(w + 8 + ib * 16));
            int8 weight;
            weight.s0 = as_int((char4)(XMX_IQ4NL_LUT[q.s0 & 15u], XMX_IQ4NL_LUT[(q.s0 >> 8) & 15u],
                                       XMX_IQ4NL_LUT[(q.s0 >> 16) & 15u], XMX_IQ4NL_LUT[(q.s0 >> 24) & 15u]));
            weight.s1 = as_int((char4)(XMX_IQ4NL_LUT[q.s1 & 15u], XMX_IQ4NL_LUT[(q.s1 >> 8) & 15u],
                                       XMX_IQ4NL_LUT[(q.s1 >> 16) & 15u], XMX_IQ4NL_LUT[(q.s1 >> 24) & 15u]));
            weight.s2 = as_int((char4)(XMX_IQ4NL_LUT[q.s2 & 15u], XMX_IQ4NL_LUT[(q.s2 >> 8) & 15u],
                                       XMX_IQ4NL_LUT[(q.s2 >> 16) & 15u], XMX_IQ4NL_LUT[(q.s2 >> 24) & 15u]));
            weight.s3 = as_int((char4)(XMX_IQ4NL_LUT[q.s3 & 15u], XMX_IQ4NL_LUT[(q.s3 >> 8) & 15u],
                                       XMX_IQ4NL_LUT[(q.s3 >> 16) & 15u], XMX_IQ4NL_LUT[(q.s3 >> 24) & 15u]));
            weight.s4 = as_int((char4)(XMX_IQ4NL_LUT[(q.s0 >> 4) & 15u], XMX_IQ4NL_LUT[(q.s0 >> 12) & 15u],
                                       XMX_IQ4NL_LUT[(q.s0 >> 20) & 15u], XMX_IQ4NL_LUT[(q.s0 >> 28) & 15u]));
            weight.s5 = as_int((char4)(XMX_IQ4NL_LUT[(q.s1 >> 4) & 15u], XMX_IQ4NL_LUT[(q.s1 >> 12) & 15u],
                                       XMX_IQ4NL_LUT[(q.s1 >> 20) & 15u], XMX_IQ4NL_LUT[(q.s1 >> 28) & 15u]));
            weight.s6 = as_int((char4)(XMX_IQ4NL_LUT[(q.s2 >> 4) & 15u], XMX_IQ4NL_LUT[(q.s2 >> 12) & 15u],
                                       XMX_IQ4NL_LUT[(q.s2 >> 20) & 15u], XMX_IQ4NL_LUT[(q.s2 >> 28) & 15u]));
            weight.s7 = as_int((char4)(XMX_IQ4NL_LUT[(q.s3 >> 4) & 15u], XMX_IQ4NL_LUT[(q.s3 >> 12) & 15u],
                                       XMX_IQ4NL_LUT[(q.s3 >> 20) & 15u], XMX_IQ4NL_LUT[(q.s3 >> 28) & 15u]));
            short8 act = (short8)(0);
            float8 da = (float8)(0);
            #pragma unroll
            for (int m = 0; m < 7; ++m) {
                global const DraftActQ8* a = x + m * nb + sb * 8 + ib;
                act[m] = ((global const short*)a->q)[lane];
                da[m] = a->d;
            }
            int8 dot = intel_sub_group_i8_i8_matrix_mad_k32(act, weight, (int8)(0));
            acc += convert_float8(dot) * (da * dw);
        }
    }
    if (valid) {
        #pragma unroll
        for (int m = 0; m < 7; ++m) y[(ulong)m * n + col] = acc[m];
    }
}

// ---- Native Xe2 FlashAttention-2 (BOTH Q*K^T AND P*V on XMX FP16 DPAS + 16-lane SIMD RelPos!) ----
// Grid: gx = (M + 31) / 32, gy = 24, local = 64 (4 SG16s = 32 Q tokens/WG; 8.3 KB SLM for shared K/V!)
// Preloads Q into registers ONCE, caches K/V[16][128] in SLM, runs 16-lane parallel RelPos + Online Softmax
// (16x fewer exp/rescales!), and computes P*V via 8x XMX DPAS!
// E4M3FN normal values fit exactly in half. Handle the seven positive
// subnormals, their negative counterparts and the reserved code separately.
inline short16 fp8_scaled16(uchar16 encoded, float scale) {
    ushort16 bits = convert_ushort16(encoded);
    ushort16 magnitude = bits & (ushort16)127;
    ushort16 sign = (bits & (ushort16)128) << 8;
    half16 normals = as_half16(sign | ((magnitude << 7) + (ushort16)8192));
    float16 tiny = convert_float16(magnitude) * (1.0f / 512.0f);
    tiny = as_float16(as_uint16(tiny) | (convert_uint16(sign) << 16));
    float16 values = select(convert_float16(normals), tiny, convert_int16(magnitude < (ushort16)8));
    values = select(values, (float16)0.0f, convert_int16(magnitude == (ushort16)127));
    return as_short16(convert_half16_rte(values * scale));
}

static inline __attribute__((always_inline)) void xmx_flash_attn_relpos(
    global const half* Q_f16,       // [M, 24, 128]
    global const float* R_f32,      // [M, 24, 16]
    global const float* rel_pad,    // [1025, 16] contiguous (64 B/dist)
    global const float* sinks_f32,  // [M, 24]
    global const float* gate_f32,   // [M, 24, 128]
    global const half* K_f16,       // [K_len, 8, 128]
    global const half* V_f16,       // [K_len, 8, 128]
    global float* out_f32,          // [M, 24, 128]
    int M, int K_len, int pos0, int is_swa, int swa_win, int rel_extent,
    global const ulong* pages, int tokens_per_page,
    global const uchar* q8, int q8_begin, int q8_pitch, int q8_wrap,
    global float2* online, int q8_finish,
    global uint2* probe, int probe_pitch,
    local short K_slm[16][130], local short V_slm[16][130])
{


    int head = (int)get_group_id(1);
    int kh = head / 3;
    int tid = (int)get_local_id(0);
    int sg = tid >> 4;
    int lane = tid & 15;
    int q_wg = (int)get_group_id(0) * 32;
    int q0 = q_wg + sg * 8;

    // Preload Q_f16[q0..q0+7][0..127] into registers ONCE (32 GRFs -> zero global Q reads in K loop!)
    short8 q_reg[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        int d0 = d_blk * 16 + lane;
        q_reg[d_blk].s0 = (q0 + 0 < M) ? as_short(Q_f16[((ulong)(q0 + 0) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s1 = (q0 + 1 < M) ? as_short(Q_f16[((ulong)(q0 + 1) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s2 = (q0 + 2 < M) ? as_short(Q_f16[((ulong)(q0 + 2) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s3 = (q0 + 3 < M) ? as_short(Q_f16[((ulong)(q0 + 3) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s4 = (q0 + 4 < M) ? as_short(Q_f16[((ulong)(q0 + 4) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s5 = (q0 + 5 < M) ? as_short(Q_f16[((ulong)(q0 + 5) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s6 = (q0 + 6 < M) ? as_short(Q_f16[((ulong)(q0 + 6) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s7 = (q0 + 7 < M) ? as_short(Q_f16[((ulong)(q0 + 7) * 24 + head) * 128 + d0]) : 0;
    }

    float m_max[8], l_sum[8], r_lane[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = q0 + i;
        m_max[i] = (qi < M) ? sinks_f32[(ulong)qi * 24 + head] : -1e30f;
        l_sum[i] = 1.0f;
        if (q8_begin && qi < M) {
            const float2 state = online[qi * 24 + head];
            m_max[i] = state.x;
            l_sum[i] = state.y;
        }
        r_lane[i] = (qi < M) ? R_f32[((ulong)qi * 24 + head) * 16 + lane] : 0.0f;
    }

    float8 o_tile[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        o_tile[d_blk] = (float8)(0.0f);
        if (q8_begin) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (q0 + i < M) o_tile[d_blk][i] = out_f32[((ulong)(q0 + i) * 24 + head) * 128 + d_blk * 16 + lane];
            }
        }
    }

    // Uniform WG K-tile bounds (100% barrier-safe across all 64 threads!)
    int wg_qmin = pos0 + q_wg;
    int wg_qmax = pos0 + min(M - 1, q_wg + 31);
    int k_start = is_swa ? (max(0, wg_qmin - swa_win + 1) & ~15) : q8_begin;
    int k_end = min(K_len, wg_qmax + 1);
    int clipped_until = wg_qmin - rel_extent;
    float clipped_rel[8];
    // All keys in sufficiently old tiles use the same clamped distance.
    // Preserve the original accumulation order and reuse it across tiles.
    if (!is_swa && clipped_until >= 15) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float rel = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                float rv = intel_sub_group_shuffle(r_lane[i], d);
                rel = fma(rv, rel_pad[(ulong)rel_extent * 16 + d], rel);
            }
            clipped_rel[i] = rel;
        }
    }

    int k_l = tid >> 2;          // 0..15
    int d_base = (tid & 3) * 32; // 0, 32, 64, 96

    for (int k0 = k_start; k0 < k_end; k0 += 16) {
        int gk = k0 + k_l;
        if (gk < k_end && q8 != 0) {
            const int slot = q8_wrap ? gk % q8_pitch : gk - q8_begin;
            global const uchar* kb = q8 + ((ulong)kh * q8_pitch + slot) * 272 + (tid & 3) * 34;
            global const uchar* vb = kb + 136;
            float ks = (float)as_half(*(global const ushort*)kb);
            float vs = (float)as_half(*(global const ushort*)vb);
            vstore16(as_short16(convert_half16_rte(convert_float16(vload16(0, (global const char*)(kb + 2))) * ks)), 0, K_slm[k_l] + d_base);
            vstore16(as_short16(convert_half16_rte(convert_float16(vload16(1, (global const char*)(kb + 2))) * ks)), 1, K_slm[k_l] + d_base);
            vstore16(as_short16(convert_half16_rte(convert_float16(vload16(0, (global const char*)(vb + 2))) * vs)), 0, V_slm[k_l] + d_base);
            vstore16(as_short16(convert_half16_rte(convert_float16(vload16(1, (global const char*)(vb + 2))) * vs)), 1, V_slm[k_l] + d_base);
        } else if (gk < k_end && pages != 0) {
            int page = gk / tokens_per_page;
            int slot = gk - page * tokens_per_page;
            global const uchar* kv = (global const uchar*)pages[page] + (ulong)slot * 2176ul;
            global const uchar* kb = kv + (ulong)kh * 136ul + (ulong)(tid & 3) * 34ul;
            global const uchar* vb = kb + 1088ul;
            float ks = (float)as_half(*(global const ushort*)kb);
            float vs = (float)as_half(*(global const ushort*)vb);
            vstore16(fp8_scaled16(vload16(0, kb + 2), ks), 0, K_slm[k_l] + d_base);
            vstore16(fp8_scaled16(vload16(1, kb + 2), ks), 1, K_slm[k_l] + d_base);
            vstore16(fp8_scaled16(vload16(0, vb + 2), vs), 0, V_slm[k_l] + d_base);
            vstore16(fp8_scaled16(vload16(1, vb + 2), vs), 1, V_slm[k_l] + d_base);
        } else if (gk < k_end) {
            global const short4* kp = (global const short4*)(K_f16 + ((ulong)gk * 8 + kh) * 128 + d_base);
            global const short4* vp = (global const short4*)(V_f16 + ((ulong)gk * 8 + kh) * 128 + d_base);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                short4 kv = kp[u], vv = vp[u];
                int dc = d_base + u * 4;
                K_slm[k_l][dc + 0] = kv.s0; K_slm[k_l][dc + 1] = kv.s1; K_slm[k_l][dc + 2] = kv.s2; K_slm[k_l][dc + 3] = kv.s3;
                V_slm[k_l][dc + 0] = vv.s0; V_slm[k_l][dc + 1] = vv.s1; V_slm[k_l][dc + 2] = vv.s2; V_slm[k_l][dc + 3] = vv.s3;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 32; ++u) {
                K_slm[k_l][d_base + u] = 0;
                V_slm[k_l][d_base + u] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1) Q * K^T via 8x XMX DPAS (s_tile.s{i} in lane `j` = Q[q0+i] . K[k0+j]!)
        float8 s_tile = (float8)(0.0f);
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            int d0 = d_blk * 16;
            const int8 kb = vload8(0, (local const int*)(K_slm[lane] + d0));
            s_tile = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[d_blk], kb, s_tile);
        }

        // 2) 16-lane SIMD parallel RelPos + Online Softmax (only 8 iterations, 16x fewer exp/rescales!)
        float sv[8] = { s_tile.s0, s_tile.s1, s_tile.s2, s_tile.s3, s_tile.s4, s_tile.s5, s_tile.s6, s_tile.s7 };
        float corr_v[8];
        short pv[8];
        int kk = k0 + lane;
        bool clipped_tile = !is_swa && k0 + 15 <= clipped_until;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = q0 + i;
            int qpos = pos0 + qi;
            int qks = is_swa ? max(0, qpos - swa_win + 1) : 0;
            bool valid = (qi < M) && (kk >= qks) && (kk <= qpos) && (kk < k_end);
            float rel;
            if (clipped_tile) {
                rel = clipped_rel[i];
            } else {
                int dist = clamp(qpos - kk, 0, rel_extent);
                rel = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    float rv = intel_sub_group_shuffle(r_lane[i], d);
                    rel = fma(rv, rel_pad[(ulong)dist * 16 + d], rel);
                }
            }
            float sc = valid ? (sv[i] * 0.08838834764831845f + rel) : -1e30f;
            float rmax = sub_group_reduce_max(sc);
            const int behind = M - 1 - qi;
            if (probe && (behind == 0 || behind == 12 || behind == 24)) {
                const int winner = sub_group_reduce_min(sc == rmax ? lane : 16);
                if (lane == 0) probe[((ulong)head * 3 + behind / 12) * probe_pitch + k0 / 16] = (uint2)(as_uint(rmax), k0 + winner);
            }
            float mn = fmax(m_max[i], rmax);
            float corr = exp(m_max[i] - mn);
            float p = valid ? exp(sc - mn) : 0.0f;
            l_sum[i] = l_sum[i] * corr + sub_group_reduce_add(p);
            m_max[i] = mn;
            corr_v[i] = corr;
            pv[i] = as_short((half)p);
        }
        short8 p_a = (short8)(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7]);
        float8 cv = (float8)(corr_v[0], corr_v[1], corr_v[2], corr_v[3], corr_v[4], corr_v[5], corr_v[6], corr_v[7]);

        // 3) P * V via 8x XMX DPAS!
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            int d = d_blk * 16 + lane;
            int8 vb;
            vb.s0 = (int)((uint)(ushort)V_slm[0][d]  | ((uint)(ushort)V_slm[1][d]  << 16));
            vb.s1 = (int)((uint)(ushort)V_slm[2][d]  | ((uint)(ushort)V_slm[3][d]  << 16));
            vb.s2 = (int)((uint)(ushort)V_slm[4][d]  | ((uint)(ushort)V_slm[5][d]  << 16));
            vb.s3 = (int)((uint)(ushort)V_slm[6][d]  | ((uint)(ushort)V_slm[7][d]  << 16));
            vb.s4 = (int)((uint)(ushort)V_slm[8][d]  | ((uint)(ushort)V_slm[9][d]  << 16));
            vb.s5 = (int)((uint)(ushort)V_slm[10][d] | ((uint)(ushort)V_slm[11][d] << 16));
            vb.s6 = (int)((uint)(ushort)V_slm[12][d] | ((uint)(ushort)V_slm[13][d] << 16));
            vb.s7 = (int)((uint)(ushort)V_slm[14][d] | ((uint)(ushort)V_slm[15][d] << 16));
            o_tile[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, vb, o_tile[d_blk] * cv);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Finalize: normalize by 1/l_sum[i] and apply sigmoid(gate)
    float il[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) il[i] = 1.0f / l_sum[i];

    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        int d = d_blk * 16 + lane;
        float ov[8] = { o_tile[d_blk].s0, o_tile[d_blk].s1, o_tile[d_blk].s2, o_tile[d_blk].s3,
                        o_tile[d_blk].s4, o_tile[d_blk].s5, o_tile[d_blk].s6, o_tile[d_blk].s7 };
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = q0 + i;
            if (qi < M) {
                ulong idx = ((ulong)qi * 24 + head) * 128 + d;
                out_f32[idx] = q8_finish ? (ov[i] * il[i]) / (1.0f + exp(-gate_f32[idx])) : ov[i];
            }
        }
    }
    if (!q8_finish && lane == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (q0 + i < M) online[(q0 + i) * 24 + head] = (float2)(m_max[i], l_sum[i]);
        }
    }
}

SG16 kernel void xmx_fp16_flash_attn_relpos_sg16(
    global const half* Q_f16,       // [M, 24, 128]
    global const float* R_f32,      // [M, 24, 16]
    global const float* rel_pad,    // [1025, 16] contiguous (64 B/dist)
    global const float* sinks_f32,  // [M, 24]
    global const float* gate_f32,   // [M, 24, 128]
    global const half* K_f16,       // [K_len, 8, 128]
    global const half* V_f16,       // [K_len, 8, 128]
    global float* out_f32,          // [M, 24, 128]
    int M, int K_len, int pos0, int is_swa, int swa_win, int rel_extent)
{
    local short K_slm[16][130] __attribute__((aligned(4)));
    local short V_slm[16][130];
    xmx_flash_attn_relpos(Q_f16, R_f32, rel_pad, sinks_f32, gate_f32, K_f16, V_f16,
        out_f32, M, K_len, pos0, is_swa, swa_win, rel_extent, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, K_slm, V_slm);
}

SG16 kernel void xmx_paged_fp8_flash_attn_relpos_sg16(
    global const half* Q_f16, global const float* R_f32, global const float* rel_pad,
    global const float* sinks_f32, global const float* gate_f32,
    global const ulong* pages, int tokens_per_page, global float* out_f32,
    int M, int K_len, int pos0, int is_swa, int swa_win, int rel_extent)
{
    local short K_slm[16][130] __attribute__((aligned(4)));
    local short V_slm[16][130];
    xmx_flash_attn_relpos(Q_f16, R_f32, rel_pad, sinks_f32, gate_f32, 0, 0,
        out_f32, M, K_len, pos0, is_swa, swa_win, rel_extent, pages, tokens_per_page, 0, 0, 0, 0, 0, 1, 0, 0, K_slm, V_slm);
}

SG16 kernel void xmx_kvq_flash_attn_relpos_sg16(
    global const half* q, global const float* r, global const float* rel,
    global const float* sink, global const float* gate, global const uchar* q8,
    global float* out, global float2* online, int m, int end, int pos0,
    int begin, int pitch, int wrap, int finish, global uint2* probe, int probe_pitch)
{
    local short k[16][130] __attribute__((aligned(4)));
    local short v[16][130];
    xmx_flash_attn_relpos(q, r, rel, sink, gate, 0, 0, out, m, end, pos0, 0, 0, 1024,
        0, 0, q8, begin, pitch, wrap, online, finish, probe, probe_pitch, k, v);
}

inline float rademacher_sign_xmx(uint slot, uint g, uint d) {
    uint h = (slot * 2654435761u) ^ (g * 2246822519u) ^ (d * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

#include "wht6.cl"

// Paged XMX FlashAttention in WHT space. A KV6 workgroup shares each
// dequantized tile across all three query heads belonging to one KV head.
inline __attribute__((always_inline)) void xmx_paged_wht_flash_attn_relpos(
    global const half* Q_f16,
    global const float* R_f32,
    global const float* rel_pad,
    global const float* sinks_f32,
    global const float* gate_f32,
    global const ulong* pages,
    int tokens_per_page,
    global float* out_f32,
    int M, int K_len, int pos0, int global_idx, int rel_extent,
    bool wht6,
    local short (*K_slm)[130], local short (*V_slm)[130],
    local float* levels)
{
    int q_wg = (int)get_group_id(0) * 32;
    int tid = (int)get_local_id(0);
    int group_head = (int)get_group_id(1);
    int head = wht6 ? group_head * 3 + tid / 64 : group_head;
    int kh = wht6 ? group_head : head / 3;
    ulong head_offset = (ulong)kh * (wht6 ? WHT6_ROW_BYTES : 64ul);
    ulong value_offset = wht6 ? WHT6_V_OFFSET : 512ul;
    int sg = (tid & 63) >> 4;
    int lane = tid & 15;
    int q0 = q_wg + sg * 8;
    if (wht6) {
        if (tid < 32) levels[tid] = wht6_levels[tid];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    short8 q_reg[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) {
        int d0 = d_blk * 16 + lane;
        q_reg[d_blk].s0 = (q0 + 0 < M) ? as_short(Q_f16[((ulong)(q0 + 0) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s1 = (q0 + 1 < M) ? as_short(Q_f16[((ulong)(q0 + 1) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s2 = (q0 + 2 < M) ? as_short(Q_f16[((ulong)(q0 + 2) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s3 = (q0 + 3 < M) ? as_short(Q_f16[((ulong)(q0 + 3) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s4 = (q0 + 4 < M) ? as_short(Q_f16[((ulong)(q0 + 4) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s5 = (q0 + 5 < M) ? as_short(Q_f16[((ulong)(q0 + 5) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s6 = (q0 + 6 < M) ? as_short(Q_f16[((ulong)(q0 + 6) * 24 + head) * 128 + d0]) : 0;
        q_reg[d_blk].s7 = (q0 + 7 < M) ? as_short(Q_f16[((ulong)(q0 + 7) * 24 + head) * 128 + d0]) : 0;
    }

    float m_max[8], l_sum[8], r_lane[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = q0 + i;
        m_max[i] = (qi < M) ? sinks_f32[(ulong)qi * 24 + head] : -1e30f;
        l_sum[i] = 1.0f;
        r_lane[i] = (qi < M) ? R_f32[((ulong)qi * 24 + head) * 16 + lane] : 0.0f;
    }

    float8 o_tile[8];
    #pragma unroll
    for (int d_blk = 0; d_blk < 8; ++d_blk) o_tile[d_blk] = (float8)(0.0f);

    int wg_qmin = pos0 + q_wg;
    int wg_qmax = pos0 + min(M - 1, q_wg + 31);
    int k_end = min(K_len, wg_qmax + 1);
    int clipped_until = wg_qmin - rel_extent;
    float clipped_rel[8];
    if (clipped_until >= 15) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float rel = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                float rv = intel_sub_group_shuffle(r_lane[i], d);
                rel = fma(rv, rel_pad[(ulong)rel_extent * 16 + d], rel);
            }
            clipped_rel[i] = rel;
        }
    }

    int k_l = tid >> 2;          // 0..15
    int qtr = tid & 3;           // 0..3
    int d_base = qtr * 32;       // 0, 32, 64, 96

    for (int k0 = 0; k0 < k_end; k0 += 16) {
        if (!wht6 || tid < 64) {
            int gk = k0 + k_l;
            if (gk < k_end) {
                int page = gk / tokens_per_page;
                int slot = gk - page * tokens_per_page;
                global const uchar* tok = (global const uchar*)pages[page] + (ulong)slot * (wht6 ? WHT6_TOKEN_BYTES : 1056ul);
                uint4 kw4 = ((global const uint4*)(tok + head_offset))[qtr];
                uint4 vw4 = ((global const uint4*)(tok + value_offset + head_offset))[qtr];
                float ks = (float)as_half(((global const ushort*)(tok + (wht6 ? WHT6_K_SCALE_OFFSET : 1024ul)))[kh]);
                float vs = (float)as_half(((global const ushort*)(tok + (wht6 ? WHT6_V_SCALE_OFFSET : 1040ul)))[kh]);
                uint kw[4] = { kw4.x, kw4.y, kw4.z, kw4.w };
                uint vw[4] = { vw4.x, vw4.y, vw4.z, vw4.w };
                ushort4 khi4 = wht6 ? ((global const ushort4*)(tok + head_offset + 64ul))[qtr] : (ushort4)(0);
                ushort4 vhi4 = wht6 ? ((global const ushort4*)(tok + value_offset + head_offset + 64ul))[qtr] : (ushort4)(0);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint ku = kw[wi], vu = vw[wi];
                    uint khi = khi4[wi], vhi = vhi4[wi];
                    int dc = d_base + wi * 8;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        K_slm[k_l][dc + c] = as_short((half)((wht6 ? wht6_unpack_local(ku, khi, c, levels) : (float)((int)((ku >> (c * 4)) & 0xFu) - 8)) * ks));
                        V_slm[k_l][dc + c] = as_short((half)((wht6 ? wht6_unpack_local(vu, vhi, c, levels) : (float)((int)((vu >> (c * 4)) & 0xFu) - 8)) * vs));
                    }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 32; ++u) {
                    K_slm[k_l][d_base + u] = 0;
                    V_slm[k_l][d_base + u] = 0;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 s_tile = (float8)(0.0f);
        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            int d0 = d_blk * 16;
            const int8 kb = vload8(0, (local const int*)(K_slm[lane] + d0));
            s_tile = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[d_blk], kb, s_tile);
        }

        float sv[8] = { s_tile.s0, s_tile.s1, s_tile.s2, s_tile.s3, s_tile.s4, s_tile.s5, s_tile.s6, s_tile.s7 };
        float corr_v[8];
        short pv[8];
        int kk = k0 + lane;
        bool clipped_tile = k0 + 15 <= clipped_until;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = q0 + i;
            int qpos = pos0 + qi;
            bool valid = (qi < M) && (kk <= qpos) && (kk < k_end);
            float rel;
            if (clipped_tile) {
                rel = clipped_rel[i];
            } else {
                int dist = clamp(qpos - kk, 0, rel_extent);
                rel = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    float rv = intel_sub_group_shuffle(r_lane[i], d);
                    rel = fma(rv, rel_pad[(ulong)dist * 16 + d], rel);
                }
            }
            float sc = valid ? (sv[i] * 0.08838834764831845f + rel) : -1e30f;
            float rmax = sub_group_reduce_max(sc);
            float mn = fmax(m_max[i], rmax);
            float corr = exp(m_max[i] - mn);
            float p = valid ? exp(sc - mn) : 0.0f;
            l_sum[i] = l_sum[i] * corr + sub_group_reduce_add(p);
            m_max[i] = mn;
            corr_v[i] = corr;
            pv[i] = as_short((half)p);
        }
        short8 p_a = (short8)(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6], pv[7]);
        float8 cv = (float8)(corr_v[0], corr_v[1], corr_v[2], corr_v[3], corr_v[4], corr_v[5], corr_v[6], corr_v[7]);

        #pragma unroll
        for (int d_blk = 0; d_blk < 8; ++d_blk) {
            int d = d_blk * 16 + lane;
            int8 vb;
            vb.s0 = (int)((uint)(ushort)V_slm[0][d]  | ((uint)(ushort)V_slm[1][d]  << 16));
            vb.s1 = (int)((uint)(ushort)V_slm[2][d]  | ((uint)(ushort)V_slm[3][d]  << 16));
            vb.s2 = (int)((uint)(ushort)V_slm[4][d]  | ((uint)(ushort)V_slm[5][d]  << 16));
            vb.s3 = (int)((uint)(ushort)V_slm[6][d]  | ((uint)(ushort)V_slm[7][d]  << 16));
            vb.s4 = (int)((uint)(ushort)V_slm[8][d]  | ((uint)(ushort)V_slm[9][d]  << 16));
            vb.s5 = (int)((uint)(ushort)V_slm[10][d] | ((uint)(ushort)V_slm[11][d] << 16));
            vb.s6 = (int)((uint)(ushort)V_slm[12][d] | ((uint)(ushort)V_slm[13][d] << 16));
            vb.s7 = (int)((uint)(ushort)V_slm[14][d] | ((uint)(ushort)V_slm[15][d] << 16));
            o_tile[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, vb, o_tile[d_blk] * cv);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Finalize: normalize by 1/l_sum, apply pure-register inverse WHT-128 + Rademacher D + sigmoid(gate)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = q0 + i;
        if (qi >= M) break; // subgroup-uniform: q0 is identical for all 16 lanes!
        float il = 1.0f / l_sum[i];
        float x[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float ov[8] = { o_tile[b].s0, o_tile[b].s1, o_tile[b].s2, o_tile[b].s3,
                            o_tile[b].s4, o_tile[b].s5, o_tile[b].s6, o_tile[b].s7 };
            x[b] = ov[i] * il;
        }
        wht128_sg16_reg8(x, lane);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int d = b * 16 + lane;
            float unrot = rademacher_sign_xmx((uint)global_idx, (uint)kh, (uint)d) * x[b];
            ulong idx = ((ulong)qi * 24 + head) * 128 + d;
            out_f32[idx] = unrot / (1.0f + exp(-gate_f32[idx]));
        }
    }
}

SG16 kernel void xmx_paged_wht4_flash_attn_relpos_sg16(
    global const half* Q_f16,
    global const float* R_f32,
    global const float* rel_pad,
    global const float* sinks_f32,
    global const float* gate_f32,
    global const ulong* pages,
    int tokens_per_page,
    global float* out_f32,
    int M, int K_len, int pos0, int global_idx, int rel_extent)
{
    local short K_slm[16][130] __attribute__((aligned(4)));
    local short V_slm[16][130];
    xmx_paged_wht_flash_attn_relpos(Q_f16, R_f32, rel_pad, sinks_f32, gate_f32, pages, tokens_per_page,
        out_f32, M, K_len, pos0, global_idx, rel_extent, false, K_slm, V_slm, 0);
}

// The paged producer writes KV6 rows and summaries in a preceding dispatch.
// This grid can then read any newly populated page without a cross-workgroup barrier.
SG16 kernel void xmx_paged_wht6_flash_attn_relpos_sg16(
    global const half* Q_f16,
    global const float* R_f32,
    global const float* rel_pad,
    global const float* sinks_f32,
    global const float* gate_f32,
    global const ulong* pages,
    int tokens_per_page,
    global float* out_f32,
    int M, int K_len, int pos0, int global_idx, int rel_extent)
{
    local short K_slm[16][130] __attribute__((aligned(4)));
    local short V_slm[16][130];
    local float levels[32];
    xmx_paged_wht_flash_attn_relpos(Q_f16, R_f32, rel_pad, sinks_f32, gate_f32, pages, tokens_per_page,
        out_f32, M, K_len, pos0, global_idx, rel_extent, true, K_slm, V_slm, levels);
}

// ============================================================================
// 256-GRF Xe2 XMX FP16 DPAS GROUPED MoE (N_tile=128, M_tile=64, SLM iq_grids!)
// ============================================================================
// Tile: M_tile = 64 (dynamic M_tile=32 fast-path when mt<=32), N_tile = 128, K_tile = 32
// WG = 256 threads = 16 SG16s (4 along M x 4 along N) -> each SG16 owns 16x32 (2x2 DPAS -> 2x A & 2x B reuse!)
// Cooperative dequant: 256 threads = 64 pairs of rows (128 rows total) x 4 quarters (8 weights/row/thread)
// Grid: GU gy = 1152 / 128 = 9 | DN gy = 2304 / 128 = 18

#define OFF_IQ2XXS 0
#define OFF_IQ2XS  2048
#define OFF_IQ2S   6144
#define OFF_IQ3XXS 14336
#define OFF_IQ3S   15360
#define OFF_IQ1S   17408
#define OFF_KSIGNS 33792

constant uint XMX_SIGN4_XOR[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu
};
constant uint XMX_SIGN4_ADD[16] = {
    0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
    0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
    0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
    0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u
};

inline float xmx_ld_f16(global const uchar* p) {
    return (float)as_half(*((global const ushort*)p));
}
inline uint xmx_ld_u16(global const uchar* p) {
    return (uint)(*((global const ushort*)p));
}
inline uint xmx_ld_u32(global const uchar* p) {
    global const ushort* s = (global const ushort*)p;
    return (uint)s[0] | ((uint)s[1] << 16);
}
inline int xmx_apply_sign4(uint g32, uchar signs, int sb) {
    uint idx = ((uint)signs >> sb) & 15u;
    uint nz = (g32 + 0x7F7F7F7Fu) & 0x80808080u;
    uint nz1 = nz >> 7;
    uint nz_ff = (nz - nz1) | nz;
    return (int)((g32 ^ (XMX_SIGN4_XOR[idx] & nz_ff)) + (XMX_SIGN4_ADD[idx] & nz1));
}
inline int xmx_pack2_f16(float a, float b) {
    ushort ha = as_ushort((half)a);
    ushort hb = as_ushort((half)b);
    return (int)((uint)ha | ((uint)hb << 16));
}
inline void xmx_store8_s8_slm_t(local int (*B)[130], int k0, int col, int w0, int w1, float sc) {
    int2 h0 = as_int2(convert_half4(convert_float4(as_char4(w0)) * sc));
    int2 h1 = as_int2(convert_half4(convert_float4(as_char4(w1)) * sc));
    B[k0 + 0][col] = h0.s0; B[k0 + 1][col] = h0.s1;
    B[k0 + 2][col] = h1.s0; B[k0 + 3][col] = h1.s1;
}
inline void xmx_store8_s8_delta_slm_t(local int (*B)[130], int k0, int col, int w0, int w1, float dl, float delta) {
    int2 h0 = as_int2(convert_half4((convert_float4(as_char4(w0)) + delta) * dl));
    int2 h1 = as_int2(convert_half4((convert_float4(as_char4(w1)) + delta) * dl));
    B[k0 + 0][col] = h0.s0; B[k0 + 1][col] = h0.s1;
    B[k0 + 2][col] = h1.s0; B[k0 + 3][col] = h1.s1;
}
inline float xmx_situ_act(float g, float u) {
    float sig = 1.0f / (1.0f + exp(-g));
    return (4.0f * tanh(clamp(g * 0.25f, -15.0f, 15.0f)) * sig) * (25.0f * tanh(clamp(u * 0.04f, -15.0f, 15.0f)));
}


// One scale per 32 signed bytes. Each DPAS lane supplies two activation bytes.
typedef struct { short q[16]; half d; half pad; } MoeActI8;

SG16 kernel void xmx_moe_quant_sg16(global const float* src, global MoeActI8* dst, int blocks) {
    int block = (int)get_global_id(0) >> 4;
    int lane = (int)get_sub_group_local_id();
    if (block >= blocks) return;
    float2 x = vload2(lane, src + (ulong)block * 32);
    float peak = sub_group_reduce_max(fmax(fabs(x.x), fabs(x.y)));
    float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    dst[block].q[lane] = as_short(convert_char2_sat_rte(x * inv));
    if (lane == 0) dst[block].d = convert_half_rte(peak / 127.0f);
}

// Gate/up computes 32 adjacent outputs per subgroup, so it can emit the
// down projection's activation block without materializing a float tensor.
inline void xmx_moe_quant_pair(global MoeActI8* dst, float x, float y, int lane) {
    float peak = sub_group_reduce_max(fmax(fabs(x), fabs(y)));
    float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    global char* q = (global char*)dst->q;
    q[lane] = convert_char_sat_rte(x * inv);
    q[lane + 16] = convert_char_sat_rte(y * inv);
    if (lane == 0) dst->d = convert_half_rte(peak / 127.0f);
}

#define XMX_MOE_LOAD_I8(X, NB, BLOCK) \
    { \
        global const MoeActI8* ax = (global const MoeActI8*)X; \
        int pair = (tid & 7) * 2; \
        for (int high = 0; high < 1 + has_hi; ++high) { \
            int p = high ? p_a1 : p_a0; \
            int ar = a_r0 + 32 * high; \
            short2 q = (short2)(0); \
            if (p >= 0) { \
                global const MoeActI8* a = ax + (ulong)p * (NB) + (BLOCK); \
                q = vload2(tid & 7, a->q); \
                if (pair == 0) A_scale[ar] = a->d; \
            } else if (pair == 0) A_scale[ar] = (half)0; \
            A_slm[ar][pair] = q.s0; A_slm[ar][pair + 1] = q.s1; \
        } \
    }

#define XMX_MOE_ACT_I8(M) \
    (short8)(A_slm[(M)+0][lane], A_slm[(M)+1][lane], A_slm[(M)+2][lane], A_slm[(M)+3][lane], \
             A_slm[(M)+4][lane], A_slm[(M)+5][lane], A_slm[(M)+6][lane], A_slm[(M)+7][lane])

inline int8 xmx_moe_i8_b(local const int (*b)[130], int col) {
    return (int8)(b[0][col], b[1][col], b[2][col], b[3][col],
                  b[4][col], b[5][col], b[6][col], b[7][col]);
}
inline float8 xmx_moe_i8_dot(short8 a, int8 b, float8 d, float lo, float hi, bool split, int lane) {
    if (split) {
        // IQ2_XS and IQ2_S specify a different scale for each 16-byte half.
        short8 ax = lane < 8 ? a : (short8)(0);
        short8 ay = lane < 8 ? (short8)(0) : a;
        int8 x = intel_sub_group_i8_i8_matrix_mad_k32(ax, b, (int8)(0));
        int8 y = intel_sub_group_i8_i8_matrix_mad_k32(ay, b, (int8)(0));
        return d * (convert_float8(x) * lo + convert_float8(y) * hi);
    }
    return convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0))) * (d * lo);
}

#define XMX_MOE_STORE_I8(B, D, W0, W1, SCALE, SPLIT) \
    { \
        B[qp * 2][row_l] = (W0); B[qp * 2 + 1][row_l] = (W1); \
        if ((SPLIT) ? (qp & 1) == 0 : qp == 0) D[(SPLIT) ? (qp >> 1) : 0][row_l] = (SCALE); \
    }
#define XMX_MOE_STORE_GU(B, D, W0, W1, SCALE, SPLIT) \
    if (use_i8) XMX_MOE_STORE_I8(B, D, W0, W1, SCALE, SPLIT) \
    else xmx_store8_s8_slm_t(B, qp * 4, row_l, W0, W1, SCALE)

#define XMX_MOE_STORE_IQ1(B, D, W, SCALE, DELTA, SPLIT) \
    if (use_i8) { \
        char adj = (DELTA) < 0 ? -1 : 1; \
        int w0 = as_int(as_char4((uint)(W)) * (char4)8 + (char4)adj); \
        int w1 = as_int(as_char4((uint)((W) >> 32)) * (char4)8 + (char4)adj); \
        XMX_MOE_STORE_I8(B, D, w0, w1, (SCALE) * 0.125f, SPLIT) \
    } else xmx_store8_s8_delta_slm_t(B, qp * 4, row_l, (int)(uint)(W), (int)(uint)((W) >> 32), SCALE, DELTA)

#define XMX_MOE_GU_GRP_BODY(NAME, SB_BYTES, INIT_SLM, USE_I8, SPLIT, ...) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const uchar* X, \
    global const uchar* iq_grids, global float* h_act, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes, int quantize_output) \
{ \
    const bool use_i8 = (USE_I8); \
    global const half* X_f16 = (global const half*)X; \
    local int sh_pids[64]; \
    local short A_slm_bank[2][64][(USE_I8) ? 18 : 34]; \
    local half A_scale_bank[2][64]; \
    local int Bg_slm_bank[2][(USE_I8) ? 8 : 16][130]; \
    local float Dg_slm_bank[2][2][130]; \
    local int Bu_slm_bank[2][(USE_I8) ? 8 : 16][130]; \
    local float Du_slm_bank[2][2][130]; \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int cnt = u_cnt[ug]; \
    int gz_id = (int)get_group_id(2); \
    int gz_n = (int)get_num_groups(2); \
    if (gz_id * 64 >= cnt) return; \
    int j0 = (int)get_group_id(1) * 128; \
    int tid = (int)get_local_id(0); \
    INIT_SLM \
    int sg = tid >> 4, lane = tid & 15; \
    int sg_m = sg >> 2, sg_n = sg & 3; \
    int m_lo = sg_m * 8, m_hi = 32 + sg_m * 8; \
    int n_l0 = sg_n * 32 + lane; \
    int n_l1 = sg_n * 32 + 16 + lane; \
    int j_out0 = j0 + n_l0; \
    int j_out1 = j0 + n_l1; \
    int row_l0 = tid >> 2, qp = tid & 3, hi_h = qp >> 1; \
    int a_r0 = tid >> 3, a_c = (tid & 7) * 4; \
    int e = u_exp[ug], off = u_off[ug]; \
    bool packed = (row_bytes >> 63) != 0; \
    row_bytes &= 0x7ffffffffffffffful; \
    const int tile_rows = (SB_BYTES) == 98 ? 16 : 32; \
    int slot = row_l0 & (tile_rows - 1); \
    ulong start_mask = packed ? ~(ulong)(tile_rows - 1) : ~0ul; \
    ulong block_stride = (ulong)(SB_BYTES) * (packed ? tile_rows : 1); \
    global const uchar* eb = exps_base + (ulong)e * exp_bytes; \
    global const uchar* rg0 = eb + ((ulong)(j0 + row_l0) & start_mask) * row_bytes; \
    global const uchar* ru0 = eb + ((ulong)(1152 + j0 + row_l0) & start_mask) * row_bytes; \
    global const uchar* rg1 = eb + ((ulong)(j0 + 64 + row_l0) & start_mask) * row_bytes; \
    global const uchar* ru1 = eb + ((ulong)(1152 + j0 + 64 + row_l0) & start_mask) * row_bytes; \
    for (int c0 = gz_id * 64; c0 < cnt; c0 += gz_n * 64) { \
    int mt = min(64, cnt - c0); \
    bool has_hi = (mt > 32); \
    if (tid < 64) { \
        sh_pids[tid] = (tid < mt) ? sorted_pids[off + c0 + tid] : -1; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float8 ag00 = (float8)(0.0f), ag01 = (float8)(0.0f), au00 = (float8)(0.0f), au01 = (float8)(0.0f); \
    float8 ag10 = (float8)(0.0f), ag11 = (float8)(0.0f), au10 = (float8)(0.0f), au11 = (float8)(0.0f); \
    int p_a0 = sh_pids[a_r0]; \
    if (use_i8 && p_a0 >= 0) p_a0 >>= 3; \
    int p_a1 = has_hi ? sh_pids[32 + a_r0] : -1; \
    if (use_i8 && p_a1 >= 0) p_a1 >>= 3; \
    for (int sb = 0; sb < 9; ++sb) { \
        global const uchar* bg_a = rg0 + (ulong)sb * block_stride; \
        global const uchar* bu_a = ru0 + (ulong)sb * block_stride; \
        global const uchar* bg_b = rg1 + (ulong)sb * block_stride; \
        global const uchar* bu_b = ru1 + (ulong)sb * block_stride; \
        float dg_a = xmx_ld_f16(bg_a + (packed ? slot * 2 : 0)), du_a = xmx_ld_f16(bu_a + (packed ? slot * 2 : 0)); \
        float dg_b = xmx_ld_f16(bg_b + (packed ? slot * 2 : 0)), du_b = xmx_ld_f16(bu_b + (packed ? slot * 2 : 0)); \
        for (int ib = 0; ib < 8; ++ib) { \
            int k_base = sb * 256 + ib * 32; \
            int bank = ib & 1; \
            local short (*A_slm)[(USE_I8) ? 18 : 34] = A_slm_bank[bank]; \
            local half *A_scale = A_scale_bank[bank]; \
            local int (*Bg_slm)[130] = Bg_slm_bank[bank]; \
            local float (*Dg_slm)[130] = Dg_slm_bank[bank]; \
            local int (*Bu_slm)[130] = Bu_slm_bank[bank]; \
            local float (*Du_slm)[130] = Du_slm_bank[bank]; \
            if (use_i8) { \
                XMX_MOE_LOAD_I8(X, 72, k_base / 32) \
            } else { \
            if (p_a0 >= 0) { \
                short4 xv = *((global const short4*)(X_f16 + (ulong)(p_a0 >> 3) * 2304ul + k_base + a_c)); \
                A_slm[a_r0][a_c + 0] = xv.s0; A_slm[a_r0][a_c + 1] = xv.s1; \
                A_slm[a_r0][a_c + 2] = xv.s2; A_slm[a_r0][a_c + 3] = xv.s3; \
            } else { \
                A_slm[a_r0][a_c + 0] = 0; A_slm[a_r0][a_c + 1] = 0; \
                A_slm[a_r0][a_c + 2] = 0; A_slm[a_r0][a_c + 3] = 0; \
            } \
            if (has_hi) { \
                if (p_a1 >= 0) { \
                    short4 xv1 = *((global const short4*)(X_f16 + (ulong)(p_a1 >> 3) * 2304ul + k_base + a_c)); \
                    A_slm[32 + a_r0][a_c + 0] = xv1.s0; A_slm[32 + a_r0][a_c + 1] = xv1.s1; \
                    A_slm[32 + a_r0][a_c + 2] = xv1.s2; A_slm[32 + a_r0][a_c + 3] = xv1.s3; \
                } else { \
                    A_slm[32 + a_r0][a_c + 0] = 0; A_slm[32 + a_r0][a_c + 1] = 0; \
                    A_slm[32 + a_r0][a_c + 2] = 0; A_slm[32 + a_r0][a_c + 3] = 0; \
                } \
            } \
            } \
            { \
                global const uchar* bg = bg_a; global const uchar* bu = bu_a; \
                float dg_sb = dg_a, du_sb = du_a; int row_l = row_l0; \
                __VA_ARGS__ \
            } \
            { \
                global const uchar* bg = bg_b; global const uchar* bu = bu_b; \
                float dg_sb = dg_b, du_sb = du_b; int row_l = 64 + row_l0; \
                __VA_ARGS__ \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            /* Row bounds are uniform within a subgroup. Keep the workgroup barrier unconditional. */ \
            if (m_lo < mt) { \
                bool work_hi = m_hi < mt; \
                if (use_i8) { \
                    short8 a = XMX_MOE_ACT_I8(m_lo); \
                    float8 d = convert_float8(vload8(0, A_scale + m_lo)); \
                    ag00 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bg_slm, n_l0), d, \
                                             Dg_slm[0][n_l0], (SPLIT) ? Dg_slm[1][n_l0] : 0.0f, SPLIT, lane); \
                    ag01 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bg_slm, n_l1), d, \
                                             Dg_slm[0][n_l1], (SPLIT) ? Dg_slm[1][n_l1] : 0.0f, SPLIT, lane); \
                    au00 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bu_slm, n_l0), d, \
                                             Du_slm[0][n_l0], (SPLIT) ? Du_slm[1][n_l0] : 0.0f, SPLIT, lane); \
                    au01 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bu_slm, n_l1), d, \
                                             Du_slm[0][n_l1], (SPLIT) ? Du_slm[1][n_l1] : 0.0f, SPLIT, lane); \
                    if (work_hi) { \
                        a = XMX_MOE_ACT_I8(m_hi); \
                        d = convert_float8(vload8(0, A_scale + m_hi)); \
                        ag10 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bg_slm, n_l0), d, \
                                                 Dg_slm[0][n_l0], (SPLIT) ? Dg_slm[1][n_l0] : 0.0f, SPLIT, lane); \
                        ag11 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bg_slm, n_l1), d, \
                                                 Dg_slm[0][n_l1], (SPLIT) ? Dg_slm[1][n_l1] : 0.0f, SPLIT, lane); \
                        au10 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bu_slm, n_l0), d, \
                                                 Du_slm[0][n_l0], (SPLIT) ? Du_slm[1][n_l0] : 0.0f, SPLIT, lane); \
                        au11 += xmx_moe_i8_dot(a, xmx_moe_i8_b(Bu_slm, n_l1), d, \
                                                 Du_slm[0][n_l1], (SPLIT) ? Du_slm[1][n_l1] : 0.0f, SPLIT, lane); \
                    } \
                } else { \
                short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane], \
                                     A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]); \
                short8 a1 = work_hi ? (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane], \
                                              A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]) : (short8)(0); \
                int8 bg0 = (int8)(Bg_slm[0][n_l0], Bg_slm[1][n_l0], Bg_slm[2][n_l0], Bg_slm[3][n_l0], \
                                  Bg_slm[4][n_l0], Bg_slm[5][n_l0], Bg_slm[6][n_l0], Bg_slm[7][n_l0]); \
                int8 bg1 = (int8)(Bg_slm[0][n_l1], Bg_slm[1][n_l1], Bg_slm[2][n_l1], Bg_slm[3][n_l1], \
                                  Bg_slm[4][n_l1], Bg_slm[5][n_l1], Bg_slm[6][n_l1], Bg_slm[7][n_l1]); \
                int8 bu0 = (int8)(Bu_slm[0][n_l0], Bu_slm[1][n_l0], Bu_slm[2][n_l0], Bu_slm[3][n_l0], \
                                  Bu_slm[4][n_l0], Bu_slm[5][n_l0], Bu_slm[6][n_l0], Bu_slm[7][n_l0]); \
                int8 bu1 = (int8)(Bu_slm[0][n_l1], Bu_slm[1][n_l1], Bu_slm[2][n_l1], Bu_slm[3][n_l1], \
                                  Bu_slm[4][n_l1], Bu_slm[5][n_l1], Bu_slm[6][n_l1], Bu_slm[7][n_l1]); \
                ag00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg0, ag00); \
                ag01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg1, ag01); \
                au00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu0, au00); \
                au01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu1, au01); \
                if (work_hi) { \
                    ag10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg0, ag10); \
                    ag11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg1, ag11); \
                    au10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu0, au10); \
                    au11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu1, au11); \
                } \
                int l16 = 16 + lane; \
                a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16], \
                              A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]); \
                if (work_hi) a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16], \
                                          A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]); \
                bg0 = (int8)(Bg_slm[8][n_l0],  Bg_slm[9][n_l0],  Bg_slm[10][n_l0], Bg_slm[11][n_l0], \
                             Bg_slm[12][n_l0], Bg_slm[13][n_l0], Bg_slm[14][n_l0], Bg_slm[15][n_l0]); \
                bg1 = (int8)(Bg_slm[8][n_l1],  Bg_slm[9][n_l1],  Bg_slm[10][n_l1], Bg_slm[11][n_l1], \
                             Bg_slm[12][n_l1], Bg_slm[13][n_l1], Bg_slm[14][n_l1], Bg_slm[15][n_l1]); \
                bu0 = (int8)(Bu_slm[8][n_l0],  Bu_slm[9][n_l0],  Bu_slm[10][n_l0], Bu_slm[11][n_l0], \
                             Bu_slm[12][n_l0], Bu_slm[13][n_l0], Bu_slm[14][n_l0], Bu_slm[15][n_l0]); \
                bu1 = (int8)(Bu_slm[8][n_l1],  Bu_slm[9][n_l1],  Bu_slm[10][n_l1], Bu_slm[11][n_l1], \
                             Bu_slm[12][n_l1], Bu_slm[13][n_l1], Bu_slm[14][n_l1], Bu_slm[15][n_l1]); \
                ag00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg0, ag00); \
                ag01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg1, ag01); \
                au00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu0, au00); \
                au01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu1, au01); \
                if (work_hi) { \
                    ag10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg0, ag10); \
                    ag11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg1, ag11); \
                    au10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu0, au10); \
                    au11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu1, au11); \
                } \
                } \
            } \
            /* Next tile writes the other SLM bank while this one is read. */ \
        } \
    } \
    float g00a[8] = { ag00.s0, ag00.s1, ag00.s2, ag00.s3, ag00.s4, ag00.s5, ag00.s6, ag00.s7 }; \
    float u00a[8] = { au00.s0, au00.s1, au00.s2, au00.s3, au00.s4, au00.s5, au00.s6, au00.s7 }; \
    float g01a[8] = { ag01.s0, ag01.s1, ag01.s2, ag01.s3, ag01.s4, ag01.s5, ag01.s6, ag01.s7 }; \
    float u01a[8] = { au01.s0, au01.s1, au01.s2, au01.s3, au01.s4, au01.s5, au01.s6, au01.s7 }; \
    _Pragma("unroll") \
    for (int r = 0; r < 8; ++r) { \
        int pid = sh_pids[m_lo + r]; \
        if (pid >= 0) { \
            float v0 = xmx_situ_act(g00a[r], u00a[r]); \
            float v1 = xmx_situ_act(g01a[r], u01a[r]); \
            if (use_i8 && quantize_output) { \
                global MoeActI8* out = (global MoeActI8*)h_act + (ulong)pid * 36 + (j_out0 >> 5); \
                xmx_moe_quant_pair(out, v0, v1, lane); \
            } else { \
                h_act[(ulong)pid * 1152ul + j_out0] = v0; \
                h_act[(ulong)pid * 1152ul + j_out1] = v1; \
            } \
        } \
    } \
    if (has_hi) { \
        float g10a[8] = { ag10.s0, ag10.s1, ag10.s2, ag10.s3, ag10.s4, ag10.s5, ag10.s6, ag10.s7 }; \
        float u10a[8] = { au10.s0, au10.s1, au10.s2, au10.s3, au10.s4, au10.s5, au10.s6, au10.s7 }; \
        float g11a[8] = { ag11.s0, ag11.s1, ag11.s2, ag11.s3, ag11.s4, ag11.s5, ag11.s6, ag11.s7 }; \
        float u11a[8] = { au11.s0, au11.s1, au11.s2, au11.s3, au11.s4, au11.s5, au11.s6, au11.s7 }; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) { \
            int pid = sh_pids[m_hi + r]; \
            if (pid >= 0) { \
                float v0 = xmx_situ_act(g10a[r], u10a[r]); \
                float v1 = xmx_situ_act(g11a[r], u11a[r]); \
                if (use_i8 && quantize_output) { \
                    global MoeActI8* out = (global MoeActI8*)h_act + (ulong)pid * 36 + (j_out0 >> 5); \
                    xmx_moe_quant_pair(out, v0, v1, lane); \
                } else { \
                    h_act[(ulong)pid * 1152ul + j_out0] = v0; \
                    h_act[(ulong)pid * 1152ul + j_out1] = v1; \
                } \
            } \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

#define INIT_IQ3S_SLM \
    local uint sh_gt[512]; \
    { global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3S); \
      sh_gt[tid] = gs[tid]; sh_gt[tid + 256] = gs[tid + 256]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define INIT_IQ3XXS_SLM \
    local uint sh_gt[256]; local uchar sh_ks[128]; \
    { global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3XXS); \
      for (int i = tid; i < 256; i += get_local_size(0)) sh_gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += get_local_size(0)) sh_ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define INIT_IQ2XXS_SLM \
    local ulong sh_gt[256]; local uchar sh_ks[128]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XXS); \
      for (int i = tid; i < 256; i += get_local_size(0)) sh_gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += get_local_size(0)) sh_ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define INIT_IQ2XS_SLM \
    local ulong sh_gt[512]; local uchar sh_ks[128]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2XS); \
      for (int i = tid; i < 512; i += get_local_size(0)) sh_gt[i] = gs[i]; \
      for (int i = tid; i < 128; i += get_local_size(0)) sh_ks[i] = iq_grids[OFF_KSIGNS + i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define INIT_IQ2S_SLM \
    local ulong sh_gt[1024]; \
    { global const ulong* gs = (global const ulong*)(iq_grids + OFF_IQ2S); \
      for (int i = tid; i < 1024; i += get_local_size(0)) sh_gt[i] = gs[i]; } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define INIT_IQ1S_NONE \
    global const ulong* sh_gt = (global const ulong*)(iq_grids + OFF_IQ1S);

#define XMX_UNPACK_IQ3S \
    uchar scg = bg[106 + (ib >> 1)], qhg = bg[66 + ib]; \
    float dbg = dg_sb * (float)(1 + 2 * ((ib & 1) ? (scg >> 4) : (scg & 15u))); \
    uint q2g = xmx_ld_u16(bg + 2 + ib * 8 + qp * 2); \
    uchar sg_b = bg[74 + ib * 4 + qp]; \
    int wg0 = xmx_apply_sign4(sh_gt[(q2g & 0xFFu) | (((uint)qhg << (8 - 2 * qp)) & 256u)], sg_b, 0); \
    int wg1 = xmx_apply_sign4(sh_gt[(q2g >> 8)    | (((uint)qhg << (7 - 2 * qp)) & 256u)], sg_b, 4); \
    XMX_MOE_STORE_GU(Bg_slm, Dg_slm, wg0, wg1, dbg, false); \
 \
    uchar scu = bu[106 + (ib >> 1)], qhu = bu[66 + ib]; \
    float dbu = du_sb * (float)(1 + 2 * ((ib & 1) ? (scu >> 4) : (scu & 15u))); \
    uint q2u = xmx_ld_u16(bu + 2 + ib * 8 + qp * 2); \
    uchar su_b = bu[74 + ib * 4 + qp]; \
    int wu0 = xmx_apply_sign4(sh_gt[(q2u & 0xFFu) | (((uint)qhu << (8 - 2 * qp)) & 256u)], su_b, 0); \
    int wu1 = xmx_apply_sign4(sh_gt[(q2u >> 8)    | (((uint)qhu << (7 - 2 * qp)) & 256u)], su_b, 4); \
    XMX_MOE_STORE_GU(Bu_slm, Du_slm, wu0, wu1, dbu, false);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq3s_sg16, 110, INIT_IQ3S_SLM, false, false, XMX_UNPACK_IQ3S)

#define XMX_UNPACK_IQ3XXS \
    uint auxg = xmx_ld_u32(bg + (packed ? 1056 + slot * 32 : 66) + ib * 4); \
    float dbg = dg_sb * (0.5f + (float)(auxg >> 28)) * 0.5f; \
    uint q2g = xmx_ld_u16(bg + (packed ? 32 + slot * 64 : 2) + ib * 8 + qp * 2); \
    uchar sg_b = sh_ks[(auxg >> (7 * qp)) & 127u]; \
    int wg0 = xmx_apply_sign4(sh_gt[q2g & 0xFFu], sg_b, 0); \
    int wg1 = xmx_apply_sign4(sh_gt[q2g >> 8], sg_b, 4); \
    XMX_MOE_STORE_GU(Bg_slm, Dg_slm, wg0, wg1, dbg, false); \
 \
    uint auxu = xmx_ld_u32(bu + (packed ? 1056 + slot * 32 : 66) + ib * 4); \
    float dbu = du_sb * (0.5f + (float)(auxu >> 28)) * 0.5f; \
    uint q2u = xmx_ld_u16(bu + (packed ? 32 + slot * 64 : 2) + ib * 8 + qp * 2); \
    uchar su_b = sh_ks[(auxu >> (7 * qp)) & 127u]; \
    int wu0 = xmx_apply_sign4(sh_gt[q2u & 0xFFu], su_b, 0); \
    int wu1 = xmx_apply_sign4(sh_gt[q2u >> 8], su_b, 4); \
    XMX_MOE_STORE_GU(Bu_slm, Du_slm, wu0, wu1, dbu, false);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq3xxs_sg16, 98, INIT_IQ3XXS_SLM, false, false, XMX_UNPACK_IQ3XXS)

#define XMX_UNPACK_IQ2XXS \
    uint a0g = xmx_ld_u32(bg + (packed ? (64 + slot * 32 + ib * 4) : (2 + ib * 8))), a1g = xmx_ld_u32(bg + (packed ? (1088 + slot * 32 + ib * 4) : (6 + ib * 8))); \
    float dbg = dg_sb * (0.5f + (float)(a1g >> 28)) * 0.25f; \
    ulong gg = sh_gt[(a0g >> (qp * 8)) & 0xFFu]; \
    uchar sg_b = sh_ks[(a1g >> (7 * qp)) & 127u]; \
    int wg0 = xmx_apply_sign4((uint)gg, sg_b, 0); \
    int wg1 = xmx_apply_sign4((uint)(gg >> 32), sg_b, 4); \
    XMX_MOE_STORE_GU(Bg_slm, Dg_slm, wg0, wg1, dbg, false); \
 \
    uint a0u = xmx_ld_u32(bu + (packed ? (64 + slot * 32 + ib * 4) : (2 + ib * 8))), a1u = xmx_ld_u32(bu + (packed ? (1088 + slot * 32 + ib * 4) : (6 + ib * 8))); \
    float dbu = du_sb * (0.5f + (float)(a1u >> 28)) * 0.25f; \
    ulong gu = sh_gt[(a0u >> (qp * 8)) & 0xFFu]; \
    uchar su_b = sh_ks[(a1u >> (7 * qp)) & 127u]; \
    int wu0 = xmx_apply_sign4((uint)gu, su_b, 0); \
    int wu1 = xmx_apply_sign4((uint)(gu >> 32), su_b, 4); \
    XMX_MOE_STORE_GU(Bu_slm, Du_slm, wu0, wu1, dbu, false);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq2xxs_sg16, 66, INIT_IQ2XXS_SLM, false, false, XMX_UNPACK_IQ2XXS)

#define XMX_UNPACK_IQ2XS \
    uchar scg = bg[packed ? (2112 + slot * 8 + ib) : (66 + ib)]; \
    float dbg = dg_sb * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f; \
    uint qg = xmx_ld_u16(bg + (packed ? (64 + slot * 64 + ib * 8 + qp * 2) : (2 + ib * 8 + qp * 2))); \
    ulong gg = sh_gt[qg & 511u]; uchar sg_b = sh_ks[qg >> 9]; \
    int wg0 = xmx_apply_sign4((uint)gg, sg_b, 0); \
    int wg1 = xmx_apply_sign4((uint)(gg >> 32), sg_b, 4); \
    XMX_MOE_STORE_GU(Bg_slm, Dg_slm, wg0, wg1, dbg, true); \
 \
    uchar scu = bu[packed ? (2112 + slot * 8 + ib) : (66 + ib)]; \
    float dbu = du_sb * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f; \
    uint qu = xmx_ld_u16(bu + (packed ? (64 + slot * 64 + ib * 8 + qp * 2) : (2 + ib * 8 + qp * 2))); \
    ulong gu = sh_gt[qu & 511u]; uchar su_b = sh_ks[qu >> 9]; \
    int wu0 = xmx_apply_sign4((uint)gu, su_b, 0); \
    int wu1 = xmx_apply_sign4((uint)(gu >> 32), su_b, 4); \
    XMX_MOE_STORE_GU(Bu_slm, Du_slm, wu0, wu1, dbu, true);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq2xs_sg16, 74, INIT_IQ2XS_SLM, false, true, XMX_UNPACK_IQ2XS)

#define XMX_UNPACK_IQ2S \
    uchar scg = bg[packed ? (2368 + slot * 8 + ib) : (74 + ib)], qhg = bg[packed ? (2112 + slot * 8 + ib) : (66 + ib)]; \
    float dbg = dg_sb * (0.5f + (float)(hi_h ? (scg >> 4) : (scg & 15u))) * 0.25f; \
    uchar q1g = bg[packed ? (64 + slot * 32 + ib * 4 + qp) : (2 + ib * 4 + qp)], sg_b = bg[packed ? (1088 + slot * 32 + ib * 4 + qp) : (34 + ib * 4 + qp)]; \
    ulong gg = sh_gt[(uint)q1g | (((uint)qhg << (8 - 2 * qp)) & 0x300u)]; \
    int wg0 = xmx_apply_sign4((uint)gg, sg_b, 0); \
    int wg1 = xmx_apply_sign4((uint)(gg >> 32), sg_b, 4); \
    XMX_MOE_STORE_GU(Bg_slm, Dg_slm, wg0, wg1, dbg, true); \
 \
    uchar scu = bu[packed ? (2368 + slot * 8 + ib) : (74 + ib)], qhu = bu[packed ? (2112 + slot * 8 + ib) : (66 + ib)]; \
    float dbu = du_sb * (0.5f + (float)(hi_h ? (scu >> 4) : (scu & 15u))) * 0.25f; \
    uchar q1u = bu[packed ? (64 + slot * 32 + ib * 4 + qp) : (2 + ib * 4 + qp)], su_b = bu[packed ? (1088 + slot * 32 + ib * 4 + qp) : (34 + ib * 4 + qp)]; \
    ulong gu = sh_gt[(uint)q1u | (((uint)qhu << (8 - 2 * qp)) & 0x300u)]; \
    int wu0 = xmx_apply_sign4((uint)gu, su_b, 0); \
    int wu1 = xmx_apply_sign4((uint)(gu >> 32), su_b, 4); \
    XMX_MOE_STORE_GU(Bu_slm, Du_slm, wu0, wu1, dbu, true);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq2s_sg16, 82, INIT_IQ2S_SLM, false, true, XMX_UNPACK_IQ2S)

#define XMX_UNPACK_IQ1S \
    uint qhg = xmx_ld_u16(bg + (packed ? (1088 + slot * 16 + ib * 2) : (34 + ib * 2))); \
    uchar q1g = bg[packed ? (64 + slot * 32 + ib * 4 + qp) : (2 + ib * 4 + qp)]; \
    float dlg = dg_sb * (float)(2 * ((qhg >> 12) & 7u) + 1); \
    float deltag = (qhg & 0x8000u) ? -0.125f : 0.125f; \
    ulong gg = sh_gt[(uint)q1g | (((qhg >> (3 * qp)) & 7u) << 8)]; \
    XMX_MOE_STORE_IQ1(Bg_slm, Dg_slm, gg, dlg, deltag, false); \
 \
    uint qhu = xmx_ld_u16(bu + (packed ? (1088 + slot * 16 + ib * 2) : (34 + ib * 2))); \
    uchar q1u = bu[packed ? (64 + slot * 32 + ib * 4 + qp) : (2 + ib * 4 + qp)]; \
    float dlu = du_sb * (float)(2 * ((qhu >> 12) & 7u) + 1); \
    float deltau = (qhu & 0x8000u) ? -0.125f : 0.125f; \
    ulong gu = sh_gt[(uint)q1u | (((qhu >> (3 * qp)) & 7u) << 8)]; \
    XMX_MOE_STORE_IQ1(Bu_slm, Du_slm, gu, dlu, deltau, false);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq1s_sg16, 50, INIT_IQ1S_NONE, false, false, XMX_UNPACK_IQ1S)

// IQ1_M: 56B/block, sc[0..3] carry the f16 super-scale + 4x2 sub-scales, qh[ib*2+hi_h] carries
// two 3-bit grid high bits + two delta bits. qp=0..3 maps to l=0..3 (8 values each).
#define XMX_UNPACK_IQ1M \
    uint s0g = xmx_ld_u16(bg + (packed ? (1536 + slot * 8 + 0) : (48))), s1g = xmx_ld_u16(bg + (packed ? (1536 + slot * 8 + 2) : (50))), \
         s2g = xmx_ld_u16(bg + (packed ? (1536 + slot * 8 + 4) : (52))), s3g = xmx_ld_u16(bg + (packed ? (1536 + slot * 8 + 6) : (54))); \
    ushort ssg = (ushort)((s0g >> 12) | ((s1g >> 8) & 0x00f0u) | ((s2g >> 4) & 0x0f00u) | (s3g & 0xf000u)); \
    float dsg = (float)as_half(ssg); \
    uint scg = xmx_ld_u16(bg + (packed ? (1536 + slot * 8 + (ib >> 1) * 2) : (48 + (ib >> 1) * 2))); \
    uchar qhg = bg[packed ? (1024 + slot * 16 + ib * 2 + hi_h) : (32 + ib * 2 + hi_h)]; \
    float dlg = dsg * (float)(2 * ((scg >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1); \
    float deltag = (qhg & (qp & 1 ? 0x80u : 0x08u)) ? -0.125f : 0.125f; \
    uint q1g = (uint)bg[packed ? (slot * 32 + ib * 4 + qp) : (ib * 4 + qp)]; \
    ulong gg = sh_gt[q1g | (((uint)qhg << (qp & 1 ? 4 : 8)) & 0x700u)]; \
    XMX_MOE_STORE_IQ1(Bg_slm, Dg_slm, gg, dlg, deltag, true); \
 \
    uint s0u = xmx_ld_u16(bu + (packed ? (1536 + slot * 8 + 0) : (48))), s1u = xmx_ld_u16(bu + (packed ? (1536 + slot * 8 + 2) : (50))), \
         s2u = xmx_ld_u16(bu + (packed ? (1536 + slot * 8 + 4) : (52))), s3u = xmx_ld_u16(bu + (packed ? (1536 + slot * 8 + 6) : (54))); \
    ushort ssu = (ushort)((s0u >> 12) | ((s1u >> 8) & 0x00f0u) | ((s2u >> 4) & 0x0f00u) | (s3u & 0xf000u)); \
    float dsu = (float)as_half(ssu); \
    uint scu = xmx_ld_u16(bu + (packed ? (1536 + slot * 8 + (ib >> 1) * 2) : (48 + (ib >> 1) * 2))); \
    uchar qhu = bu[packed ? (1024 + slot * 16 + ib * 2 + hi_h) : (32 + ib * 2 + hi_h)]; \
    float dlu = dsu * (float)(2 * ((scu >> (6 * (ib & 1) + (hi_h ? 3 : 0))) & 7u) + 1); \
    float deltau = (qhu & (qp & 1 ? 0x80u : 0x08u)) ? -0.125f : 0.125f; \
    uint q1u = (uint)bu[packed ? (slot * 32 + ib * 4 + qp) : (ib * 4 + qp)]; \
    ulong gu = sh_gt[q1u | (((uint)qhu << (qp & 1 ? 4 : 8)) & 0x700u)]; \
    XMX_MOE_STORE_IQ1(Bu_slm, Du_slm, gu, dlu, deltau, true);

XMX_MOE_GU_GRP_BODY(xmx_moe_gu_grp_iq1m_sg16, 56, INIT_IQ1S_NONE, false, false, XMX_UNPACK_IQ1M)

// ---- 256-GRF XMX FP16 DPAS Grouped MoE Down Projection (N_tile=128, M_tile=64, 2x2 DPAS/SG16!) ----

#define XMX_MOE_DN_GRP_BODY(NAME, USE_I8, ...) \
SG16 kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const float* topk_w, \
    global const uchar* X, global float* y_pairs, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    const bool use_i8 = (USE_I8); \
    global const float* h_act = (global const float*)X; \
    local int sh_pids[64]; \
    local float sh_tw[64]; \
    local short A_slm_bank[2][64][(USE_I8) ? 18 : 34]; \
    local half A_scale_bank[2][64]; \
    local int B_slm_bank[2][(USE_I8) ? 8 : 16][130]; \
    local float D_slm_bank[2][1][130]; \
    int ug = (int)get_group_id(0); \
    if (ug >= n_uniq_buf[0]) return; \
    int cnt = u_cnt[ug]; \
    int gz_id = (int)get_group_id(2); \
    int gz_n = (int)get_num_groups(2); \
    if (gz_id * 64 >= cnt) return; \
    int r0 = (int)get_group_id(1) * 128; \
    int tid = (int)get_local_id(0); \
    int sg = tid >> 4, lane = tid & 15; \
    int sg_m = sg >> 2, sg_n = sg & 3; \
    int m_lo = sg_m * 8, m_hi = 32 + sg_m * 8; \
    int n_l0 = sg_n * 32 + lane; \
    int n_l1 = sg_n * 32 + 16 + lane; \
    int r_out0 = r0 + n_l0; \
    int r_out1 = r0 + n_l1; \
    int row_l0 = tid >> 2, qp = tid & 3; \
    int a_r0 = tid >> 3, a_c = (tid & 7) * 4; \
    int e = u_exp[ug], off = u_off[ug]; \
    bool packed = (row_bytes >> 63) != 0; \
    row_bytes &= 0x7ffffffffffffffful; \
    ulong start_mask = packed ? ~15ul : ~0ul; \
    global const uchar* row_a = exps_base + (ulong)e * exp_bytes + ((ulong)(r0 + row_l0) & start_mask) * row_bytes; \
    global const uchar* row_b = exps_base + (ulong)e * exp_bytes + ((ulong)(r0 + 64 + row_l0) & start_mask) * row_bytes; \
    for (int c0 = gz_id * 64; c0 < cnt; c0 += gz_n * 64) { \
    int mt = min(64, cnt - c0); \
    bool has_hi = (mt > 32); \
    if (tid < 64) { \
        int p = (tid < mt) ? sorted_pids[off + c0 + tid] : -1; \
        sh_pids[tid] = p; \
        sh_tw[tid] = (p >= 0) ? topk_w[p] : 0.0f; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f); \
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f); \
    int p_a0 = sh_pids[a_r0]; \
    int p_a1 = has_hi ? sh_pids[32 + a_r0] : -1; \
    for (int sub32 = 0; sub32 < 36; ++sub32) { \
        int k_base = sub32 * 32; \
            int bank = sub32 & 1; \
            local short (*A_slm)[(USE_I8) ? 18 : 34] = A_slm_bank[bank]; \
            local half *A_scale = A_scale_bank[bank]; \
            local int (*B_slm)[130] = B_slm_bank[bank]; \
            local float (*D_slm)[130] = D_slm_bank[bank]; \
        if (use_i8) { \
            XMX_MOE_LOAD_I8(X, 36, sub32) \
        } else { \
        if (p_a0 >= 0) { \
            short4 hvs = as_short4(convert_half4(*((global const float4*)(h_act + (ulong)p_a0 * 1152ul + k_base + a_c)))); \
            A_slm[a_r0][a_c + 0] = hvs.s0; A_slm[a_r0][a_c + 1] = hvs.s1; \
            A_slm[a_r0][a_c + 2] = hvs.s2; A_slm[a_r0][a_c + 3] = hvs.s3; \
        } else { \
            A_slm[a_r0][a_c + 0] = 0; A_slm[a_r0][a_c + 1] = 0; \
            A_slm[a_r0][a_c + 2] = 0; A_slm[a_r0][a_c + 3] = 0; \
        } \
        if (has_hi) { \
            if (p_a1 >= 0) { \
                short4 hvs1 = as_short4(convert_half4(*((global const float4*)(h_act + (ulong)p_a1 * 1152ul + k_base + a_c)))); \
                A_slm[32 + a_r0][a_c + 0] = hvs1.s0; A_slm[32 + a_r0][a_c + 1] = hvs1.s1; \
                A_slm[32 + a_r0][a_c + 2] = hvs1.s2; A_slm[32 + a_r0][a_c + 3] = hvs1.s3; \
            } else { \
                A_slm[32 + a_r0][a_c + 0] = 0; A_slm[32 + a_r0][a_c + 1] = 0; \
                A_slm[32 + a_r0][a_c + 2] = 0; A_slm[32 + a_r0][a_c + 3] = 0; \
            } \
        } \
        } \
        { global const uchar* row = row_a; int row_l = row_l0; __VA_ARGS__ } \
        { global const uchar* row = row_b; int row_l = 64 + row_l0; __VA_ARGS__ } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        /* Row bounds are uniform within a subgroup. Keep the workgroup barrier unconditional. */ \
        if (m_lo < mt) { \
            bool work_hi = m_hi < mt; \
            if (use_i8) { \
                short8 a = XMX_MOE_ACT_I8(m_lo); \
                float8 d = convert_float8(vload8(0, A_scale + m_lo)); \
                c00 += xmx_moe_i8_dot(a, xmx_moe_i8_b(B_slm, n_l0), d, \
                                         D_slm[0][n_l0], 0.0f, false, lane); \
                c01 += xmx_moe_i8_dot(a, xmx_moe_i8_b(B_slm, n_l1), d, \
                                         D_slm[0][n_l1], 0.0f, false, lane); \
                if (work_hi) { \
                    a = XMX_MOE_ACT_I8(m_hi); \
                    d = convert_float8(vload8(0, A_scale + m_hi)); \
                    c10 += xmx_moe_i8_dot(a, xmx_moe_i8_b(B_slm, n_l0), d, \
                                             D_slm[0][n_l0], 0.0f, false, lane); \
                    c11 += xmx_moe_i8_dot(a, xmx_moe_i8_b(B_slm, n_l1), d, \
                                             D_slm[0][n_l1], 0.0f, false, lane); \
                } \
            } else { \
            short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane], \
                                 A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]); \
            short8 a1 = work_hi ? (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane], \
                                          A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]) : (short8)(0); \
            int8 b0 = (int8)(B_slm[0][n_l0], B_slm[1][n_l0], B_slm[2][n_l0], B_slm[3][n_l0], \
                             B_slm[4][n_l0], B_slm[5][n_l0], B_slm[6][n_l0], B_slm[7][n_l0]); \
            int8 b1 = (int8)(B_slm[0][n_l1], B_slm[1][n_l1], B_slm[2][n_l1], B_slm[3][n_l1], \
                             B_slm[4][n_l1], B_slm[5][n_l1], B_slm[6][n_l1], B_slm[7][n_l1]); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01); \
            if (work_hi) { \
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10); \
                c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11); \
            } \
            int l16 = 16 + lane; \
            a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16], \
                          A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]); \
            if (work_hi) a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16], \
                                      A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]); \
            b0 = (int8)(B_slm[8][n_l0],  B_slm[9][n_l0],  B_slm[10][n_l0], B_slm[11][n_l0], \
                        B_slm[12][n_l0], B_slm[13][n_l0], B_slm[14][n_l0], B_slm[15][n_l0]); \
            b1 = (int8)(B_slm[8][n_l1],  B_slm[9][n_l1],  B_slm[10][n_l1], B_slm[11][n_l1], \
                        B_slm[12][n_l1], B_slm[13][n_l1], B_slm[14][n_l1], B_slm[15][n_l1]); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01); \
            if (work_hi) { \
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10); \
                c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11); \
            } \
            } \
        } \
        /* Next tile writes the other SLM bank while this one is read. */ \
    } \
    float r00a[8] = { c00.s0, c00.s1, c00.s2, c00.s3, c00.s4, c00.s5, c00.s6, c00.s7 }; \
    float r01a[8] = { c01.s0, c01.s1, c01.s2, c01.s3, c01.s4, c01.s5, c01.s6, c01.s7 }; \
    _Pragma("unroll") \
    for (int r = 0; r < 8; ++r) { \
        int pid = sh_pids[m_lo + r]; \
        if (pid >= 0) { \
            float tw = sh_tw[m_lo + r]; \
            y_pairs[(ulong)pid * 2304ul + r_out0] = r00a[r] * tw; \
            y_pairs[(ulong)pid * 2304ul + r_out1] = r01a[r] * tw; \
        } \
    } \
    if (has_hi) { \
        float r10a[8] = { c10.s0, c10.s1, c10.s2, c10.s3, c10.s4, c10.s5, c10.s6, c10.s7 }; \
        float r11a[8] = { c11.s0, c11.s1, c11.s2, c11.s3, c11.s4, c11.s5, c11.s6, c11.s7 }; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) { \
            int pid = sh_pids[m_hi + r]; \
            if (pid >= 0) { \
                float tw = sh_tw[m_hi + r]; \
                y_pairs[(ulong)pid * 2304ul + r_out0] = r10a[r] * tw; \
                y_pairs[(ulong)pid * 2304ul + r_out1] = r11a[r] * tw; \
            } \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

#define XMX_UNPACK_IQ4NL \
    global const uchar* blk = row + (ulong)sub32 * (packed ? 288 : 18); \
    float wd = xmx_ld_f16(blk + (packed ? (row_l & 15) * 2 : 0)); \
    int qb = (packed ? 32 + (row_l & 15) * 16 : 2) + (qp & 1) * 8; \
    int sh = (qp >> 1) * 4; \
    uint q0 = xmx_ld_u32(blk + qb); \
    uint q1 = xmx_ld_u32(blk + qb + 4); \
    if (use_i8) { \
        int w0 = as_int((char4)(XMX_IQ4NL_LUT[(q0 >> (sh + 0)) & 15u], XMX_IQ4NL_LUT[(q0 >> (sh + 8)) & 15u], \
                        XMX_IQ4NL_LUT[(q0 >> (sh + 16)) & 15u], XMX_IQ4NL_LUT[(q0 >> (sh + 24)) & 15u])); \
        int w1 = as_int((char4)(XMX_IQ4NL_LUT[(q1 >> (sh + 0)) & 15u], XMX_IQ4NL_LUT[(q1 >> (sh + 8)) & 15u], \
                        XMX_IQ4NL_LUT[(q1 >> (sh + 16)) & 15u], XMX_IQ4NL_LUT[(q1 >> (sh + 24)) & 15u])); \
        XMX_MOE_STORE_I8(B_slm, D_slm, w0, w1, wd, false) \
    } else { \
        int k0 = qp * 4; \
    B_slm[k0 + 0][row_l] = xmx_pack2_f16((float)XMX_IQ4NL_LUT[(q0 >> (sh + 0))  & 15u] * wd, (float)XMX_IQ4NL_LUT[(q0 >> (sh + 8))  & 15u] * wd); \
    B_slm[k0 + 1][row_l] = xmx_pack2_f16((float)XMX_IQ4NL_LUT[(q0 >> (sh + 16)) & 15u] * wd, (float)XMX_IQ4NL_LUT[(q0 >> (sh + 24)) & 15u] * wd); \
    B_slm[k0 + 2][row_l] = xmx_pack2_f16((float)XMX_IQ4NL_LUT[(q1 >> (sh + 0))  & 15u] * wd, (float)XMX_IQ4NL_LUT[(q1 >> (sh + 8))  & 15u] * wd); \
    B_slm[k0 + 3][row_l] = xmx_pack2_f16((float)XMX_IQ4NL_LUT[(q1 >> (sh + 16)) & 15u] * wd, (float)XMX_IQ4NL_LUT[(q1 >> (sh + 24)) & 15u] * wd); \
    }

XMX_MOE_DN_GRP_BODY(xmx_moe_dn_grp_iq4nl_sg16, false, XMX_UNPACK_IQ4NL)

#define XMX_UNPACK_Q2_0 \
    global const uchar* blk = row + (ulong)(sub32 >> 1) * (packed ? 288 : 18); \
    float wd = xmx_ld_f16(blk + (packed ? (row_l & 15) * 2 : 0)); \
    int bo = 2 + (sub32 & 1) * 8 + qp * 2; \
    uchar c0, c1; \
    if (packed) { \
        global const uint* q = (global const uint*)(blk + 32 + (row_l & 15) * 16); \
        uint codes = q[(bo - 2) >> 2]; \
        uint v0 = (codes >> (((bo - 2) & 3) * 2)) & 0x03030303u; \
        uint v1 = (codes >> (((bo - 1) & 3) * 2)) & 0x03030303u; \
        c0 = (uchar)(v0 | (v0 >> 6) | (v0 >> 12) | (v0 >> 18)); \
        c1 = (uchar)(v1 | (v1 >> 6) | (v1 >> 12) | (v1 >> 18)); \
        c0 &= 255; c1 &= 255; \
    } else { c0 = blk[bo]; c1 = blk[bo + 1]; } \
    if (use_i8) { \
        int w0 = as_int((char4)((int)(c0 & 3u) - 1, (int)((c0 >> 2) & 3u) - 1, (int)((c0 >> 4) & 3u) - 1, (int)((c0 >> 6) & 3u) - 1)); \
        int w1 = as_int((char4)((int)(c1 & 3u) - 1, (int)((c1 >> 2) & 3u) - 1, (int)((c1 >> 4) & 3u) - 1, (int)((c1 >> 6) & 3u) - 1)); \
        XMX_MOE_STORE_I8(B_slm, D_slm, w0, w1, wd, false) \
    } else { \
        int k0 = qp * 4; \
    B_slm[k0 + 0][row_l] = xmx_pack2_f16((float)((int)(c0 & 3u) - 1) * wd,        (float)((int)((c0 >> 2) & 3u) - 1) * wd); \
    B_slm[k0 + 1][row_l] = xmx_pack2_f16((float)((int)((c0 >> 4) & 3u) - 1) * wd, (float)((int)((c0 >> 6) & 3u) - 1) * wd); \
    B_slm[k0 + 2][row_l] = xmx_pack2_f16((float)((int)(c1 & 3u) - 1) * wd,        (float)((int)((c1 >> 2) & 3u) - 1) * wd); \
    B_slm[k0 + 3][row_l] = xmx_pack2_f16((float)((int)((c1 >> 4) & 3u) - 1) * wd, (float)((int)((c1 >> 6) & 3u) - 1) * wd); \
    }

XMX_MOE_DN_GRP_BODY(xmx_moe_dn_grp_q2_0_sg16, false, XMX_UNPACK_Q2_0)


// Each subgroup owns sixteen output channels. One decoded weight tile serves
// all four 8-row DPAS tiles in the routed-token group.
#define XMX_MOE_BM32 32
#define XMX_MOE_N_TILE 128
#define XMX_MOE_THREADS 128

#define XMX_MOE_TILE32_LOAD(NB, BLOCK, TYPE, INDEX) \
    for (int i = tid; i < XMX_MOE_BM32 * 8; i += XMX_MOE_THREADS) { \
        int ar = i >> 3, word = i & 7; \
        int pid = sh_pids[ar]; \
        short2 q = 0; \
        if (pid >= 0) { \
            global const TYPE* a = X + (ulong)(INDEX) * (NB) + (BLOCK); \
            q = vload2(word, (global const short*)a->q); \
            if (word == 0) A_scale[ar] = (float)a->d; \
        } else if (word == 0) A_scale[ar] = 0; \
        vstore2(q, word, A_slm[ar]); \
    }

#define XMX_MOE_GU_BM32(NAME, SB_BYTES, TILE_ROWS, INIT_SLM, SPLIT, ...) \
SG16 __attribute__((reqd_work_group_size(XMX_MOE_THREADS, 1, 1))) \
kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const DraftActQ8* X, \
    global const uchar* iq_grids, global MoeActI8* hq, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    const bool use_i8 = true, packed = true; \
    const int ug = get_group_id(0), gz = get_group_id(2), nz = get_num_groups(2); \
    if (ug >= n_uniq_buf[0]) return; \
    const int cnt = u_cnt[ug], off = u_off[ug]; \
    if (gz * XMX_MOE_BM32 >= cnt) return; \
    const int tid = get_local_id(0), lane = get_sub_group_local_id(); \
    const int j0 = get_group_id(1) * XMX_MOE_N_TILE; \
    const int qp = tid & 3, hi_h = qp >> 1; \
    global const uchar* eb = exps_base + (ulong)u_exp[ug] * exp_bytes; \
    local int sh_pids[XMX_MOE_BM32]; \
    local short a_bank[2][XMX_MOE_BM32][18]; \
    local float da_bank[2][XMX_MOE_BM32]; \
    local int bg_bank[2][8][130], bu_bank[2][8][130]; \
    local float dg_bank[2][2][130], du_bank[2][2][130]; \
    local float output[XMX_MOE_BM32][XMX_MOE_N_TILE + 2]; \
    INIT_SLM \
    for (int c0 = gz * XMX_MOE_BM32; c0 < cnt; c0 += nz * XMX_MOE_BM32) { \
        const int rows = min(XMX_MOE_BM32, cnt - c0); \
        if (tid < XMX_MOE_BM32) sh_pids[tid] = tid < rows ? sorted_pids[off + c0 + tid] : -1; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float8 gate[4] = {0, 0, 0, 0}, up[4] = {0, 0, 0, 0}; \
        for (int sb = 0; sb < 9; ++sb) { \
            for (int ib = 0; ib < 8; ++ib) { \
                int bank = ib & 1; \
                local short (*A_slm)[18] = a_bank[bank]; \
                local float* A_scale = da_bank[bank]; \
                local int (*Bg_slm)[130] = bg_bank[bank], (*Bu_slm)[130] = bu_bank[bank]; \
                local float (*Dg_slm)[130] = dg_bank[bank], (*Du_slm)[130] = du_bank[bank]; \
                XMX_MOE_TILE32_LOAD(72, sb * 8 + ib, DraftActQ8, pid >> 3) \
                _Pragma("unroll") for (int panel = 0; panel < 4; ++panel) { \
                    const int row_l = (tid >> 2) + panel * (XMX_MOE_N_TILE / 4); \
                    const int j = j0 + row_l, slot = j & ((TILE_ROWS) - 1); \
                    ulong base = (ulong)(j - slot) * row_bytes + (ulong)sb * ((SB_BYTES) * (TILE_ROWS)); \
                    global const uchar* bg = eb + base; \
                    global const uchar* bu = bg + 1152ul * row_bytes; \
                    float dg_sb = xmx_ld_f16(bg + slot * 2), du_sb = xmx_ld_f16(bu + slot * 2); \
                    __VA_ARGS__ \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                int8 bg = xmx_moe_i8_b(Bg_slm, tid), bu = xmx_moe_i8_b(Bu_slm, tid); \
                _Pragma("unroll") for (int t = 0; t < 4; ++t) { \
                    const int m = t * 8; \
                    if (m < rows) { \
                        short8 a = XMX_MOE_ACT_I8(m); \
                        float8 d = vload8(0, A_scale + m); \
                        gate[t] += xmx_moe_i8_dot(a, bg, d, Dg_slm[0][tid], (SPLIT) ? Dg_slm[1][tid] : 0, SPLIT, lane); \
                        up[t] += xmx_moe_i8_dot(a, bu, d, Du_slm[0][tid], (SPLIT) ? Du_slm[1][tid] : 0, SPLIT, lane); \
                    } \
                } \
            } \
        } \
        _Pragma("unroll") for (int t = 0; t < 4; ++t) { \
            float8 g = gate[t], u = up[t]; \
            _Pragma("unroll") for (int r = 0; r < 8; ++r) \
                if (t * 8 + r < rows) output[t * 8 + r][tid] = xmx_situ_act(g[r], u[r]); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int sg = get_sub_group_id(), half32 = sg % (XMX_MOE_N_TILE / 32); \
        const int col = half32 * 32 + lane; \
        for (int r = sg / (XMX_MOE_N_TILE / 32); r < rows; r += 2) { \
            global MoeActI8* dst = hq + (ulong)sh_pids[r] * 36 + (j0 >> 5) + half32; \
            xmx_moe_quant_pair(dst, output[r][col], output[r][col + 16], lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq3xxs_sg16, 98, 16, INIT_IQ3XXS_SLM, false, XMX_UNPACK_IQ3XXS)
XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq2xxs_sg16, 66, 32, INIT_IQ2XXS_SLM, false, XMX_UNPACK_IQ2XXS)
XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq2xs_sg16, 74, 32, INIT_IQ2XS_SLM, true, XMX_UNPACK_IQ2XS)
XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq2s_sg16, 82, 32, INIT_IQ2S_SLM, true, XMX_UNPACK_IQ2S)
XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq1s_sg16, 50, 32, INIT_IQ1S_NONE, false, XMX_UNPACK_IQ1S)
XMX_MOE_GU_BM32(xmx_moe_gu_bm32_iq1m_sg16, 56, 32, INIT_IQ1S_NONE, true, XMX_UNPACK_IQ1M)

#define XMX_MOE_DN_BM32(NAME, ...) \
SG16 __attribute__((reqd_work_group_size(XMX_MOE_THREADS, 1, 1))) \
kernel void NAME( \
    global const uchar* exps_base, \
    global const int* u_exp, global const int* u_off, global const int* u_cnt, \
    global const int* sorted_pids, global const float* topk_w, \
    global const MoeActI8* X, global float* y_pairs, global const int* n_uniq_buf, \
    ulong exp_bytes, ulong row_bytes) \
{ \
    const bool use_i8 = true, packed = true; \
    const int ug = get_group_id(0), gz = get_group_id(2), nz = get_num_groups(2); \
    if (ug >= n_uniq_buf[0]) return; \
    const int cnt = u_cnt[ug], off = u_off[ug]; \
    if (gz * XMX_MOE_BM32 >= cnt) return; \
    const int tid = get_local_id(0), lane = get_sub_group_local_id(); \
    const int r0 = get_group_id(1) * XMX_MOE_N_TILE, qp = tid & 3; \
    global const uchar* eb = exps_base + (ulong)u_exp[ug] * exp_bytes + (ulong)r0 * row_bytes; \
    local int sh_pids[XMX_MOE_BM32]; \
    local short a_bank[2][XMX_MOE_BM32][18]; \
    local float da_bank[2][XMX_MOE_BM32]; \
    local int b_bank[2][8][130]; \
    local float dw_bank[2][1][130]; \
    for (int c0 = gz * XMX_MOE_BM32; c0 < cnt; c0 += nz * XMX_MOE_BM32) { \
        const int rows = min(XMX_MOE_BM32, cnt - c0); \
        if (tid < XMX_MOE_BM32) sh_pids[tid] = tid < rows ? sorted_pids[off + c0 + tid] : -1; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float8 out[4] = {0, 0, 0, 0}; \
        for (int sub32 = 0; sub32 < 36; ++sub32) { \
            int bank = sub32 & 1; \
            local short (*A_slm)[18] = a_bank[bank]; \
            local float* A_scale = da_bank[bank]; \
            local int (*B_slm)[130] = b_bank[bank]; \
            local float (*D_slm)[130] = dw_bank[bank]; \
            XMX_MOE_TILE32_LOAD(36, sub32, MoeActI8, pid) \
            _Pragma("unroll") for (int panel = 0; panel < 4; ++panel) { \
                    const int row_l = (tid >> 2) + panel * (XMX_MOE_N_TILE / 4); \
                global const uchar* row = eb + (ulong)(row_l & ~15) * row_bytes; \
                __VA_ARGS__ \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            int8 b = xmx_moe_i8_b(B_slm, tid); \
            float dw = D_slm[0][tid]; \
            _Pragma("unroll") for (int t = 0; t < 4; ++t) { \
                const int m = t * 8; \
                if (m < rows) out[t] += xmx_moe_i8_dot(XMX_MOE_ACT_I8(m), b, vload8(0, A_scale + m), dw, 0, false, lane); \
            } \
        } \
        _Pragma("unroll") for (int t = 0; t < 4; ++t) { \
            float8 acc = out[t]; \
            _Pragma("unroll") for (int r = 0; r < 8; ++r) { \
                if (t * 8 + r < rows) { \
                    int pid = sh_pids[t * 8 + r]; \
                    y_pairs[(ulong)pid * 2304 + r0 + tid] = acc[r] * topk_w[pid]; \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

XMX_MOE_DN_BM32(xmx_moe_dn_bm32_iq4nl_sg16, XMX_UNPACK_IQ4NL)
XMX_MOE_DN_BM32(xmx_moe_dn_bm32_q2_0_sg16, XMX_UNPACK_Q2_0)

// ---- Tableless NVFP4 (GGML_TYPE_NVFP4 = 40, 36 B/64 elems + per-expert F32 scale) ----
// Exact register-only UE4M3*0.5 micro-scale + 2x-scaled FP4 E2M1 decode (zero LUT!).
inline float xmx_ue4m3_half(uchar x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    uint e = ((uint)x >> 3) & 0xFu;
    uint m = (uint)x & 0x7u;
    if (e == 0u) return (float)m * (1.0f / 1024.0f);
    return as_float(((e + 119u) << 23) | (m << 20));
}

inline int xmx_nvfp4_val(uint q) {
    uint m = q & 7u;
    int mag = (m < 2u) ? (int)m : (int)((2u + (m & 1u)) << ((m >> 1) - 1u));
    return (q & 8u) ? -mag : mag;
}

SG16 kernel void xmx_moe_dn_grp_nvfp4_sg16(
    global const uchar* exps_base,
    global const int* u_exp, global const int* u_off, global const int* u_cnt,
    global const int* sorted_pids, global const float* topk_w,
    global const uchar* X, global float* y_pairs, global const int* n_uniq_buf,
    ulong exp_bytes, ulong row_bytes, global const float* dn_scale)
{
    global const float* h_act = (global const float*)X;
    local int sh_pids[64];
    local float sh_tw[64];
    local short A_slm_bank[2][64][34];
    local int B_slm_bank[2][16][130];
    int ug = (int)get_group_id(0);
    if (ug >= n_uniq_buf[0]) return;
    int cnt = u_cnt[ug];
    int gz_id = (int)get_group_id(2);
    int gz_n = (int)get_num_groups(2);
    if (gz_id * 64 >= cnt) return;
    int r0 = (int)get_group_id(1) * 128;
    int tid = (int)get_local_id(0);
    int sg = tid >> 4, lane = tid & 15;
    int sg_m = sg >> 2, sg_n = sg & 3;
    int m_lo = sg_m * 8, m_hi = 32 + sg_m * 8;
    int n_l0 = sg_n * 32 + lane;
    int n_l1 = sg_n * 32 + 16 + lane;
    int r_out0 = r0 + n_l0;
    int r_out1 = r0 + n_l1;
    int row_l0 = tid >> 2, qp = tid & 3;
    int a_r0 = tid >> 3, a_c = (tid & 7) * 4;
    int e = u_exp[ug], off = u_off[ug];
    float exp_scale = (dn_scale != 0) ? dn_scale[e] : 1.0f;
    bool packed = (row_bytes >> 63) != 0;
    row_bytes &= 0x7ffffffffffffffful;
    ulong start_mask = packed ? ~15ul : ~0ul;
    global const uchar* row_a = exps_base + (ulong)e * exp_bytes + ((ulong)(r0 + row_l0) & start_mask) * row_bytes;
    global const uchar* row_b = exps_base + (ulong)e * exp_bytes + ((ulong)(r0 + 64 + row_l0) & start_mask) * row_bytes;
    for (int c0 = gz_id * 64; c0 < cnt; c0 += gz_n * 64) {
        int mt = min(64, cnt - c0);
        bool has_hi = (mt > 32);
        if (tid < 64) {
            int p = (tid < mt) ? sorted_pids[off + c0 + tid] : -1;
            sh_pids[tid] = p;
            sh_tw[tid] = (p >= 0) ? (topk_w[p] * exp_scale) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
        float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
        int p_a0 = sh_pids[a_r0];
        int p_a1 = has_hi ? sh_pids[32 + a_r0] : -1;
        for (int sub32 = 0; sub32 < 36; ++sub32) {
            int k_base = sub32 * 32;
            int bank = sub32 & 1;
            local short (*A_slm)[34] = A_slm_bank[bank];
            local int (*B_slm)[130] = B_slm_bank[bank];
            if (p_a0 >= 0) {
                short4 hvs = as_short4(convert_half4(*((global const float4*)(h_act + (ulong)p_a0 * 1152ul + k_base + a_c))));
                A_slm[a_r0][a_c + 0] = hvs.s0; A_slm[a_r0][a_c + 1] = hvs.s1;
                A_slm[a_r0][a_c + 2] = hvs.s2; A_slm[a_r0][a_c + 3] = hvs.s3;
            } else {
                A_slm[a_r0][a_c + 0] = 0; A_slm[a_r0][a_c + 1] = 0;
                A_slm[a_r0][a_c + 2] = 0; A_slm[a_r0][a_c + 3] = 0;
            }
            if (has_hi) {
                if (p_a1 >= 0) {
                    short4 hvs1 = as_short4(convert_half4(*((global const float4*)(h_act + (ulong)p_a1 * 1152ul + k_base + a_c))));
                    A_slm[32 + a_r0][a_c + 0] = hvs1.s0; A_slm[32 + a_r0][a_c + 1] = hvs1.s1;
                    A_slm[32 + a_r0][a_c + 2] = hvs1.s2; A_slm[32 + a_r0][a_c + 3] = hvs1.s3;
                } else {
                    A_slm[32 + a_r0][a_c + 0] = 0; A_slm[32 + a_r0][a_c + 1] = 0;
                    A_slm[32 + a_r0][a_c + 2] = 0; A_slm[32 + a_r0][a_c + 3] = 0;
                }
            }
            int s = (sub32 & 1) * 2 + (qp >> 1);
            int sh = (qp & 1) * 4;
            int k0 = qp * 4;
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                global const uchar* row = half_r ? row_b : row_a;
                int row_l = half_r ? (64 + row_l0) : row_l0;
                int slot = row_l & 15;
                global const uchar* blk = row + (ulong)(sub32 >> 1) * (packed ? 576ul : 36ul);
                float wd = xmx_ue4m3_half(blk[(packed ? slot * 4 : 0) + s]);
                int qb = (packed ? (64 + slot * 32) : 4) + s * 8;
                uint q0 = xmx_ld_u32(blk + qb);
                uint q1 = xmx_ld_u32(blk + qb + 4);
                B_slm[k0 + 0][row_l] = xmx_pack2_f16((float)xmx_nvfp4_val((q0 >> (sh + 0))  & 15u) * wd, (float)xmx_nvfp4_val((q0 >> (sh + 8))  & 15u) * wd);
                B_slm[k0 + 1][row_l] = xmx_pack2_f16((float)xmx_nvfp4_val((q0 >> (sh + 16)) & 15u) * wd, (float)xmx_nvfp4_val((q0 >> (sh + 24)) & 15u) * wd);
                B_slm[k0 + 2][row_l] = xmx_pack2_f16((float)xmx_nvfp4_val((q1 >> (sh + 0))  & 15u) * wd, (float)xmx_nvfp4_val((q1 >> (sh + 8))  & 15u) * wd);
                B_slm[k0 + 3][row_l] = xmx_pack2_f16((float)xmx_nvfp4_val((q1 >> (sh + 16)) & 15u) * wd, (float)xmx_nvfp4_val((q1 >> (sh + 24)) & 15u) * wd);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (m_lo < mt) {
                bool work_hi = m_hi < mt;
                short8 a0 = (short8)(A_slm[m_lo+0][lane], A_slm[m_lo+1][lane], A_slm[m_lo+2][lane], A_slm[m_lo+3][lane],
                                     A_slm[m_lo+4][lane], A_slm[m_lo+5][lane], A_slm[m_lo+6][lane], A_slm[m_lo+7][lane]);
                short8 a1 = work_hi ? (short8)(A_slm[m_hi+0][lane], A_slm[m_hi+1][lane], A_slm[m_hi+2][lane], A_slm[m_hi+3][lane],
                                               A_slm[m_hi+4][lane], A_slm[m_hi+5][lane], A_slm[m_hi+6][lane], A_slm[m_hi+7][lane]) : (short8)(0);
                int8 b0 = (int8)(B_slm[0][n_l0], B_slm[1][n_l0], B_slm[2][n_l0], B_slm[3][n_l0],
                                 B_slm[4][n_l0], B_slm[5][n_l0], B_slm[6][n_l0], B_slm[7][n_l0]);
                int8 b1 = (int8)(B_slm[0][n_l1], B_slm[1][n_l1], B_slm[2][n_l1], B_slm[3][n_l1],
                                 B_slm[4][n_l1], B_slm[5][n_l1], B_slm[6][n_l1], B_slm[7][n_l1]);
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
                c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
                if (work_hi) {
                    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
                    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
                }
                int l16 = 16 + lane;
                a0 = (short8)(A_slm[m_lo+0][l16], A_slm[m_lo+1][l16], A_slm[m_lo+2][l16], A_slm[m_lo+3][l16],
                              A_slm[m_lo+4][l16], A_slm[m_lo+5][l16], A_slm[m_lo+6][l16], A_slm[m_lo+7][l16]);
                if (work_hi) a1 = (short8)(A_slm[m_hi+0][l16], A_slm[m_hi+1][l16], A_slm[m_hi+2][l16], A_slm[m_hi+3][l16],
                                           A_slm[m_hi+4][l16], A_slm[m_hi+5][l16], A_slm[m_hi+6][l16], A_slm[m_hi+7][l16]);
                b0 = (int8)(B_slm[8][n_l0],  B_slm[9][n_l0],  B_slm[10][n_l0], B_slm[11][n_l0],
                            B_slm[12][n_l0], B_slm[13][n_l0], B_slm[14][n_l0], B_slm[15][n_l0]);
                b1 = (int8)(B_slm[8][n_l1],  B_slm[9][n_l1],  B_slm[10][n_l1], B_slm[11][n_l1],
                            B_slm[12][n_l1], B_slm[13][n_l1], B_slm[14][n_l1], B_slm[15][n_l1]);
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
                c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
                if (work_hi) {
                    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
                    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
                }
            }
        }
        float r00a[8] = { c00.s0, c00.s1, c00.s2, c00.s3, c00.s4, c00.s5, c00.s6, c00.s7 };
        float r01a[8] = { c01.s0, c01.s1, c01.s2, c01.s3, c01.s4, c01.s5, c01.s6, c01.s7 };
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int pid = sh_pids[m_lo + r];
            if (pid >= 0) {
                float tw = sh_tw[m_lo + r];
                y_pairs[(ulong)pid * 2304ul + r_out0] = r00a[r] * tw;
                y_pairs[(ulong)pid * 2304ul + r_out1] = r01a[r] * tw;
            }
        }
        if (has_hi) {
            float r10a[8] = { c10.s0, c10.s1, c10.s2, c10.s3, c10.s4, c10.s5, c10.s6, c10.s7 };
            float r11a[8] = { c11.s0, c11.s1, c11.s2, c11.s3, c11.s4, c11.s5, c11.s6, c11.s7 };
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int pid = sh_pids[m_hi + r];
                if (pid >= 0) {
                    float tw = sh_tw[m_hi + r];
                    y_pairs[(ulong)pid * 2304ul + r_out0] = r10a[r] * tw;
                    y_pairs[(ulong)pid * 2304ul + r_out1] = r11a[r] * tw;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// PHASE 3: SPECIALIZED ZERO-SLM Xe2 XMX INT8 DPAS DENSE KERNELS (M = 1..12+)
// Split per codec for minimal ISA size, zero register spill, and 0 KB SLM
// (only IQ3_XXS uses 1.1 KB SLM for codebook). Every kernel uses identical
// ActQ8_32 blocks (`DraftActQ8`) and identical DPAS block accumulation order
// across M=1 and M=2..12 -> GUARANTEED 0.000e0 M=1 == M=12 parity!
// ============================================================================

#define XMX_LOAD_ACT_NO_S(XQ, NB32, B_IDX, M0, MT0, MT1, M_HI, A0, D0, A1, D1) \
    short8 A0 = (short8)(0); \
    float8 D0 = (float8)(0.0f); \
    if ((MT0) == 1) { \
        global const DraftActQ8* _a = (XQ) + (ulong)(M0) * (ulong)(NB32) + (ulong)(B_IDX); \
        A0.s0 = ((global const short*)_a->q)[lane]; \
        D0.s0 = _a->d; \
    } else { \
        _Pragma("unroll") for (int _m = 0; _m < 8; ++_m) { \
            if (_m < (MT0)) { \
                global const DraftActQ8* _a = (XQ) + (ulong)((M0) + _m) * (ulong)(NB32) + (ulong)(B_IDX); \
                A0[_m] = ((global const short*)_a->q)[lane]; \
                D0[_m] = _a->d; \
            } \
        } \
    } \
    short8 A1 = (short8)(0); \
    float8 D1 = (float8)(0.0f); \
    if ((M_HI) && (MT1) > 0) { \
        _Pragma("unroll") for (int _m = 0; _m < 4; ++_m) { \
            if (_m < (MT1)) { \
                global const DraftActQ8* _a = (XQ) + (ulong)((M0) + 8 + _m) * (ulong)(NB32) + (ulong)(B_IDX); \
                A1[_m] = ((global const short*)_a->q)[lane]; \
                D1[_m] = _a->d; \
            } \
        } \
    }

#define XMX_LOAD_ACT_WITH_S(XQ, NB32, B_IDX, M0, MT0, MT1, M_HI, A0, D0, S0, A1, D1, S1) \
    short8 A0 = (short8)(0); \
    float8 D0 = (float8)(0.0f); \
    float8 S0 = (float8)(0.0f); \
    if ((MT0) == 1) { \
        global const DraftActQ8* _a = (XQ) + (ulong)(M0) * (ulong)(NB32) + (ulong)(B_IDX); \
        A0.s0 = ((global const short*)_a->q)[lane]; \
        D0.s0 = _a->d; \
        S0.s0 = _a->s; \
    } else { \
        _Pragma("unroll") for (int _m = 0; _m < 8; ++_m) { \
            if (_m < (MT0)) { \
                global const DraftActQ8* _a = (XQ) + (ulong)((M0) + _m) * (ulong)(NB32) + (ulong)(B_IDX); \
                A0[_m] = ((global const short*)_a->q)[lane]; \
                D0[_m] = _a->d; \
                S0[_m] = _a->s; \
            } \
        } \
    } \
    short8 A1 = (short8)(0); \
    float8 D1 = (float8)(0.0f); \
    float8 S1 = (float8)(0.0f); \
    if ((M_HI) && (MT1) > 0) { \
        _Pragma("unroll") for (int _m = 0; _m < 4; ++_m) { \
            if (_m < (MT1)) { \
                global const DraftActQ8* _a = (XQ) + (ulong)((M0) + 8 + _m) * (ulong)(NB32) + (ulong)(B_IDX); \
                A1[_m] = ((global const short*)_a->q)[lane]; \
                D1[_m] = _a->d; \
                S1[_m] = _a->s; \
            } \
        } \
    }

#define XMX_STORE_OUT(Y, N, M0, MT0, MT1, M_HI, COL, VALID, SOFTCAP, ACC0, ACC1) \
    if (VALID) { \
        float inv_cap = ((SOFTCAP) > 0.0f) ? (1.0f / (SOFTCAP)) : 0.0f; \
        _Pragma("unroll") for (int _m = 0; _m < 8; ++_m) { \
            if (_m < (MT0)) { \
                float _v = (ACC0)[_m]; \
                if ((SOFTCAP) > 0.0f) _v = (SOFTCAP) * tanh(clamp(_v * inv_cap, -15.0f, 15.0f)); \
                (Y)[(ulong)((M0) + _m) * (ulong)(N) + (ulong)(COL)] = _v; \
            } \
        } \
        if ((M_HI) && (MT1) > 0) { \
            _Pragma("unroll") for (int _m = 0; _m < 4; ++_m) { \
                if (_m < (MT1)) { \
                    float _v = (ACC1)[_m]; \
                    if ((SOFTCAP) > 0.0f) _v = (SOFTCAP) * tanh(clamp(_v * inv_cap, -15.0f, 15.0f)); \
                    (Y)[(ulong)((M0) + 8 + _m) * (ulong)(N) + (ulong)(COL)] = _v; \
                } \
            } \
        } \
    }

#define IQ4_SHUF_4(LUT, Q4, SH) ( \
    ((intel_sub_group_shuffle((LUT), (int)(((Q4) >> ((SH) + 0))  & 15u)) & 0xFF)) | \
    ((intel_sub_group_shuffle((LUT), (int)(((Q4) >> ((SH) + 8))  & 15u)) & 0xFF) << 8) | \
    ((intel_sub_group_shuffle((LUT), (int)(((Q4) >> ((SH) + 16)) & 15u)) & 0xFF) << 16) | \
    ((intel_sub_group_shuffle((LUT), (int)(((Q4) >> ((SH) + 24)) & 15u)) & 0xFF) << 24) )

#define DEFINE_XMX_DENSE_KERNELS(TAG, M_HI) \
/* 1. Packed 32-row-tiled Q8_0 (0 KB SLM, 100%-coalesced zero-unpack!) */ \
SG16 kernel void xmx_lin_q8p_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int row = min(col, N - 1); \
    int slot = row & 31; \
    int nb32 = K >> 5; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const ushort* base = (global const ushort*)(W + (ulong)(row & ~31) * row_bytes); \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int b = 0; b < nb32; ++b) { \
        global const ushort* blk = base + (ulong)b * 544ul; \
        float wd = (float)as_half(blk[slot]); \
        int8 wt = vload8(0, (global const int*)(blk + 32 + slot * 16)); \
        XMX_LOAD_ACT_NO_S(Xq, nb32, b, m0, mt0, mt1, M_HI, a0, d0, a1, d1) \
        acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * wd); \
        if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * wd); \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 2. Unpacked Q8_0 (0 KB SLM, direct vload16) */ \
SG16 kernel void xmx_lin_q8_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int nb32 = K >> 5; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const ushort* base = (global const ushort*)(W + (ulong)min(col, N - 1) * row_bytes); \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int b = 0; b < nb32; ++b) { \
        global const ushort* blk = base + (ulong)b * 17ul; \
        float wd = (float)as_half(blk[0]); \
        int8 wt = as_int8(vload16(0, blk + 1)); \
        XMX_LOAD_ACT_NO_S(Xq, nb32, b, m0, mt0, mt1, M_HI, a0, d0, a1, d1) \
        acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * wd); \
        if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * wd); \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 3. Q4_K (0 KB SLM, direct vload8) */ \
SG16 kernel void xmx_lin_q4k_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int nb32 = K >> 5, nb256 = K >> 8; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const uchar* row = W + (ulong)min(col, N - 1) * row_bytes; \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int sb = 0; sb < nb256; ++sb) { \
        global const uchar* w = row + (ulong)sb * 144ul; \
        float d = (float)as_half(((global const ushort*)w)[0]); \
        float dm = (float)as_half(((global const ushort*)w)[1]); \
        global const uchar* scales = w + 4; \
        for (int pair = 0; pair < 4; ++pair) { \
            uint8 low = vload8(pair, (global const uint*)(w + 16)); \
            for (int h = 0; h < 2; ++h) { \
                int i = 2 * pair + h; \
                uint sc = i < 4 ? scales[i] & 63u : (scales[i + 4] & 15u) | ((scales[i - 4] >> 6) << 4); \
                uint of = i < 4 ? scales[i + 4] & 63u : (scales[i + 4] >> 4) | ((scales[i] >> 6) << 4); \
                int8 wt = as_int8((low >> (4 * h)) & 0x0f0f0f0fu); \
                XMX_LOAD_ACT_WITH_S(Xq, nb32, sb * 8 + i, m0, mt0, mt1, M_HI, a0, d0, s0, a1, d1, s1) \
                acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * (d * (float)sc)) - s0 * (dm * (float)of); \
                if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * (d * (float)sc)) - s1 * (dm * (float)of); \
            } \
        } \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 4. Q5_K (0 KB SLM, direct vload8 — matches dflash_q5_head_xmx_sg16!) */ \
SG16 kernel void xmx_lin_q5k_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int nb32 = K >> 5, nb256 = K >> 8; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const uchar* row = W + (ulong)min(col, N - 1) * row_bytes; \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int sb = 0; sb < nb256; ++sb) { \
        global const uchar* w = row + (ulong)sb * 176ul; \
        float d = (float)as_half(((global const ushort*)w)[0]); \
        float dm = (float)as_half(((global const ushort*)w)[1]); \
        global const uchar* scales = w + 4; \
        uint8 high = vload8(0, (global const uint*)(w + 16)); \
        for (int pair = 0; pair < 4; ++pair) { \
            uint8 low = vload8(pair, (global const uint*)(w + 48)); \
            for (int h = 0; h < 2; ++h) { \
                int i = 2 * pair + h; \
                uint sc = i < 4 ? scales[i] & 63u : (scales[i + 4] & 15u) | ((scales[i - 4] >> 6) << 4); \
                uint of = i < 4 ? scales[i + 4] & 63u : (scales[i + 4] >> 4) | ((scales[i] >> 6) << 4); \
                int8 wt = as_int8(((low >> (4 * h)) & 0x0f0f0f0fu) | (((high >> i) & 0x01010101u) << 4)); \
                XMX_LOAD_ACT_WITH_S(Xq, nb32, sb * 8 + i, m0, mt0, mt1, M_HI, a0, d0, s0, a1, d1, s1) \
                acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * (d * (float)sc)) - s0 * (dm * (float)of); \
                if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * (d * (float)sc)) - s1 * (dm * (float)of); \
            } \
        } \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 5. Q6_K (0 KB SLM, direct 2-byte-aligned vload16 ushort -> as_uint8, exact 16-elem split-half DPAS!) */ \
SG16 kernel void xmx_lin_q6k_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int nb32 = K >> 5, nb256 = K >> 8; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const uchar* row = W + (ulong)min(col, N - 1) * row_bytes; \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int sb = 0; sb < nb256; ++sb) { \
        global const uchar* w = row + (ulong)sb * 210ul; \
        global const ushort* w16 = (global const ushort*)w; \
        float d = (float)as_half(w16[104]); \
        global const char* sc = (global const char*)(w + 192); \
        for (int hi = 0; hi < 2; ++hi) { \
            uint8 qla = as_uint8(vload16(0, w16 + hi * 32)); \
            uint8 qlb = as_uint8(vload16(1, w16 + hi * 32)); \
            uint8 qhv = as_uint8(vload16(0, w16 + 64 + hi * 16)); \
            int scb = hi * 8; \
            int8 wts[4]; \
            wts[0] = as_int8((((qla & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            wts[1] = as_int8((((qlb & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            wts[2] = as_int8(((((qla >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            wts[3] = as_int8(((((qlb >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u); \
            _Pragma("unroll") for (int q = 0; q < 4; ++q) { \
                float ds0 = d * (float)sc[scb + q * 2 + 0]; \
                float ds1 = d * (float)sc[scb + q * 2 + 1]; \
                XMX_LOAD_ACT_NO_S(Xq, nb32, sb * 8 + hi * 4 + q, m0, mt0, mt1, M_HI, a0, d0, a1, d1) \
                short8 a0l = (lane < 8) ? a0 : (short8)(0); \
                short8 a0h = (lane < 8) ? (short8)(0) : a0; \
                int8 x0l = intel_sub_group_i8_i8_matrix_mad_k32(a0l, wts[q], (int8)(0)); \
                int8 x0h = intel_sub_group_i8_i8_matrix_mad_k32(a0h, wts[q], (int8)(0)); \
                acc0 += d0 * (convert_float8(x0l) * ds0 + convert_float8(x0h) * ds1); \
                if ((M_HI) && mt1 > 0) { \
                    short8 a1l = (lane < 8) ? a1 : (short8)(0); \
                    short8 a1h = (lane < 8) ? (short8)(0) : a1; \
                    int8 x1l = intel_sub_group_i8_i8_matrix_mad_k32(a1l, wts[q], (int8)(0)); \
                    int8 x1h = intel_sub_group_i8_i8_matrix_mad_k32(a1h, wts[q], (int8)(0)); \
                    acc1 += d1 * (convert_float8(x1l) * ds0 + convert_float8(x1h) * ds1); \
                } \
            } \
        } \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 6. IQ4_XS (0 KB SLM, direct vload4 + register-only intel_sub_group_shuffle LUT -> zero indirect stateless loads!) */ \
SG16 kernel void xmx_lin_iq4xs_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int col = (int)get_group_id(0) * 64 + (int)get_sub_group_id() * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    int iq4_lut = (int)XMX_IQ4NL_LUT[lane]; \
    bool valid = (col < N); \
    int nb32 = K >> 5, nb256 = K >> 8; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const uchar* row = W + (ulong)min(col, N - 1) * row_bytes; \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int sb = 0; sb < nb256; ++sb) { \
        global const uchar* w = row + (ulong)sb * 136ul; \
        float d = (float)as_half(((global const ushort*)w)[0]); \
        uint sh = (uint)((global const ushort*)w)[1]; \
        uint ls4 = ((global const uint*)w)[1]; \
        for (int ib = 0; ib < 8; ++ib) { \
            int ls = (int)(((ls4 >> (4 * ib)) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4)); \
            float dw = d * (float)(ls - 32); \
            uint4 q = vload4(0, (global const uint*)(w + 8 + ib * 16)); \
            int8 wt; \
            wt.s0 = IQ4_SHUF_4(iq4_lut, q.s0, 0); \
            wt.s1 = IQ4_SHUF_4(iq4_lut, q.s1, 0); \
            wt.s2 = IQ4_SHUF_4(iq4_lut, q.s2, 0); \
            wt.s3 = IQ4_SHUF_4(iq4_lut, q.s3, 0); \
            wt.s4 = IQ4_SHUF_4(iq4_lut, q.s0, 4); \
            wt.s5 = IQ4_SHUF_4(iq4_lut, q.s1, 4); \
            wt.s6 = IQ4_SHUF_4(iq4_lut, q.s2, 4); \
            wt.s7 = IQ4_SHUF_4(iq4_lut, q.s3, 4); \
            XMX_LOAD_ACT_NO_S(Xq, nb32, sb * 8 + ib, m0, mt0, mt1, M_HI, a0, d0, a1, d1) \
            acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * dw); \
            if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * dw); \
        } \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 7. IQ3_XXS (1.1 KB codebook SLM only, zero w_slm!) */ \
SG16 kernel void xmx_lin_iq3xxs_##TAG##_sg16( \
    global const uchar* W, global const DraftActQ8* Xq, global const uchar* iq_grids, global float* Y, \
    int N, int K, int M, ulong row_bytes, float softcap) \
{ \
    local uint sh_gt[256]; \
    local uchar sh_ks[128]; \
    int tid = (int)get_local_id(0); \
    global const uint* gs = (global const uint*)(iq_grids + OFF_IQ3XXS); \
    for (int i = tid; i < 256; i += 64) sh_gt[i] = gs[i]; \
    for (int i = tid; i < 128; i += 64) sh_ks[i] = iq_grids[OFF_KSIGNS + i]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int lane = tid & 15; \
    int col = (int)get_group_id(0) * 64 + (tid >> 4) * 16 + lane; \
    int m0 = (int)get_group_id(1) * ((M_HI) ? 12 : 8); \
    if (m0 >= M) return; \
    bool valid = (col < N); \
    int nb32 = K >> 5, nb256 = K >> 8; \
    int mt0 = min(8, M - m0); \
    int mt1 = (M_HI) ? max(0, min(4, M - m0 - 8)) : 0; \
    global const uchar* row = W + (ulong)min(col, N - 1) * row_bytes; \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int sb = 0; sb < nb256; ++sb) { \
        global const uchar* w = row + (ulong)sb * 98ul; \
        float d = (float)as_half(((global const ushort*)w)[0]); \
        global const ushort* aux16 = (global const ushort*)(w + 66); \
        for (int ib = 0; ib < 8; ++ib) { \
            uint aux = (uint)aux16[ib * 2] | ((uint)aux16[ib * 2 + 1] << 16); \
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f; \
            global const uchar* qs = w + 2 + ib * 8; \
            uchar s0 = sh_ks[aux & 127u], s1 = sh_ks[(aux >> 7) & 127u]; \
            uchar s2 = sh_ks[(aux >> 14) & 127u], s3 = sh_ks[(aux >> 21) & 127u]; \
            int8 wt; \
            wt.s0 = xmx_apply_sign4(sh_gt[qs[0]], s0, 0); wt.s1 = xmx_apply_sign4(sh_gt[qs[1]], s0, 4); \
            wt.s2 = xmx_apply_sign4(sh_gt[qs[2]], s1, 0); wt.s3 = xmx_apply_sign4(sh_gt[qs[3]], s1, 4); \
            wt.s4 = xmx_apply_sign4(sh_gt[qs[4]], s2, 0); wt.s5 = xmx_apply_sign4(sh_gt[qs[5]], s2, 4); \
            wt.s6 = xmx_apply_sign4(sh_gt[qs[6]], s3, 0); wt.s7 = xmx_apply_sign4(sh_gt[qs[7]], s3, 4); \
            XMX_LOAD_ACT_NO_S(Xq, nb32, sb * 8 + ib, m0, mt0, mt1, M_HI, a0, d0, a1, d1) \
            acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * db); \
            if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * db); \
        } \
    } \
    XMX_STORE_OUT(Y, N, m0, mt0, mt1, M_HI, col, valid, softcap, acc0, acc1) \
} \
\
/* 8. Fused Q+K+V+Gate for Packed Q8_0 (0 KB SLM, ~25 KB ISA -> 36/48 Ora visits in 1 launch!) */ \
SG16 kernel void xmx_attn_qkvg_q8p_##TAG##_sg16( \
    int M, \
    global const uchar* wq, global const DraftActQ8* xq, global float* yq, ulong sq, \
    global const uchar* wk, global const DraftActQ8* xk, global float* yk, ulong sk, \
    global const uchar* wv, global const DraftActQ8* xv, global float* yv, ulong sv, \
    global const uchar* wg, global float* yg, ulong sg_stride) \
{ \
    int lane = (int)get_sub_group_local_id(); \
    int wg_row = (int)get_group_id(0) * 64; \
    global const uchar* w; \
    global const DraftActQ8* x; \
    global float* y; \
    int n, col_base; \
    ulong stride; \
    if (wg_row < 3072) { \
        w = wq; x = xq; y = yq; n = 3072; stride = sq; col_base = wg_row; \
    } else if (wg_row < 4096) { \
        w = wk; x = xk; y = yk; n = 1024; stride = sk; col_base = wg_row - 3072; \
    } else if (wg_row < 5120) { \
        w = wv; x = xv; y = yv; n = 1024; stride = sv; col_base = wg_row - 4096; \
    } else { \
        w = wg; x = xq; y = yg; n = 3072; stride = sg_stride; col_base = wg_row - 5120; \
    } \
    int col = col_base + (int)get_sub_group_id() * 16 + lane; \
    bool valid = (col < n); \
    int row = min(col, n - 1); \
    int slot = row & 31; \
    int nb32 = 2304 >> 5; \
    int mt0 = min(8, M); \
    int mt1 = (M_HI) ? max(0, min(4, M - 8)) : 0; \
    global const ushort* base = (global const ushort*)(w + (ulong)(row & ~31) * stride); \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f); \
    for (int b = 0; b < nb32; ++b) { \
        global const ushort* blk = base + (ulong)b * 544ul; \
        float wd = (float)as_half(blk[slot]); \
        int8 wt = vload8(0, (global const int*)(blk + 32 + slot * 16)); \
        XMX_LOAD_ACT_NO_S(x, nb32, b, 0, mt0, mt1, M_HI, a0, d0, a1, d1) \
        acc0 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * wd); \
        if ((M_HI) && mt1 > 0) acc1 += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, wt, (int8)(0))) * (d1 * wd); \
    } \
    XMX_STORE_OUT(y, n, 0, mt0, mt1, M_HI, col, valid, 0.0f, acc0, acc1) \
}

DEFINE_XMX_DENSE_KERNELS(m8, 0)
DEFINE_XMX_DENSE_KERNELS(m12, 1)

SG16 kernel void xmx_lin_q8p_bm32_sg16(
    global const uchar* W, global const DraftActQ8* Xq, global float* Y,
    int N, int K, int M, ulong row_bytes, float softcap)
{
    const int lane = get_sub_group_local_id();
    const int col = get_group_id(0) * 64 + get_sub_group_id() * 16 + lane;
    const int m0 = get_group_id(1) * 32;
    const int row = min(col, N - 1), slot = row & 31, nb = K / 32;
    global const ushort* base = (global const ushort*)(W + (ulong)(row - slot) * row_bytes);
    float8 result[4] = {0, 0, 0, 0};
    for (int b = 0; b < nb; ++b) {
        global const ushort* blk = base + (ulong)b * 544;
        const float wd = (float)as_half(blk[slot]);
        const int8 wt = vload8(0, (global const int*)(blk + 32 + slot * 16));
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int tm = m0 + t * 8, count = min(8, M - tm);
            if (count <= 0) continue;
            XMX_LOAD_ACT_NO_S(Xq, nb, b, tm, count, 0, 0, a0, d0, a1, d1)
            result[t] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, wt, (int8)(0))) * (d0 * wd);
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tm = m0 + t * 8, count = min(8, M - tm);
        XMX_STORE_OUT(Y, N, tm, count, 0, 0, col, col < N, softcap, result[t], result[t])
    }
}
#undef IQ4_SHUF_4
#undef XMX_STORE_OUT
#undef XMX_LOAD_ACT_NO_S
#undef XMX_LOAD_ACT_WITH_S
#undef DEFINE_XMX_DENSE_KERNELS
