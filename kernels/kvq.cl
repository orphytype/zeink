// kernels/kvq.cl - KVQ two-tier attention kernels (Intel Arc B580, SG16).
//
// Native port of JetBrains Hardware's --kvq (MIT; Stanislav Erokhin and
// Vladimir Sotnikov @ JetBrains). The codec and the golden CPU reference
// live in src/kvq.zig; these kernels are validated against it in
// src/tests.zig.
//
// These are correctness-first kernels: one workgroup per (position, query
// head), 128 threads, one thread per head component. They are not yet the
// final MMA/tiled implementation.

#define KVQ_D 128

// Extract a packed field of `b` bits at bit offset `sh` from a row of
// `nw` 32-bit words (the layout of kvq.packRow).
inline uint kvq_field(global const uint* words, int nw, int w, int sh, int b) {
    if (b == 0) return 0;
    uint u = words[w] >> sh;
    if (sh + b > 32) u |= words[w + 1] << (32 - sh);
    return u & ((1u << b) - 1u);
}

// Code-space coarse attention over one KVQ chunk.
// One workgroup per (position, query head). K2V1 codes are unpacked on the
// fly; V is accumulated in code space and F_V^-1 is applied once.
SG16 kernel void kvq_coarse_attn_sg16(
    global const float* q,      // [n_pos][n_head][D]
    global const uint* kc,     // [n_rows][G][nwk]
    global const uint* vc,     // [n_rows][G][nwv]
    global const char* k_inv,  // [D*D] for one kv head, [i][c] (packTable K)
    global const float* k_aux, // [3D]: step, mu, bits
    global const char* v_inv,  // [D*D] for one kv head, [c][i] (packTable V)
    global const float* v_aux, // [3D]: step, mu, bits
    global const float* sink,  // [n_head]
    global float* out,         // [n_pos][n_head][D]
    int n_pos, int n_head, int G, int n_rep,
    int n_rows, int nwk, int nwv, int v_gain, float scale)
{
    const int tid = (int)get_local_id(0);
    const int ph  = (int)get_group_id(0);
    const int p   = ph / n_head;
    const int h   = ph % n_head;
    const int g   = h / n_rep;

    local float sh[8];
    local float s_q[KVQ_D];
    local float s_kstep[KVQ_D];
    local float s_kmu[KVQ_D];
    local float s_vstep[KVQ_D];
    local float s_vmu[KVQ_D];
    local int   s_kbits[KVQ_D];
    local int   s_vbits[KVQ_D];
    local int   s_kw[KVQ_D];
    local int   s_ksh[KVQ_D];
    local int   s_vw[KVQ_D];
    local int   s_vsh[KVQ_D];
    local char  s_kinv[KVQ_D * KVQ_D]; // [packed][dim]
    local char  s_vinv[KVQ_D * KVQ_D]; // [dim][packed]
    local float s_y[KVQ_D];

    s_q[tid]     = q[((long)p * n_head + h) * KVQ_D + tid];
    s_kstep[tid] = k_aux[2 * KVQ_D + tid] > 0.0f ? k_aux[tid] : 0.0f;
    s_vstep[tid] = v_aux[2 * KVQ_D + tid] > 0.0f ? v_aux[tid] : 0.0f;
    s_kmu[tid]   = k_aux[KVQ_D + tid];
    s_vmu[tid]   = v_aux[KVQ_D + tid];
    s_kbits[tid] = (int)k_aux[2 * KVQ_D + tid];
    s_vbits[tid] = (int)v_aux[2 * KVQ_D + tid];
    for (int i = 0; i < KVQ_D; ++i) {
        s_kinv[tid * KVQ_D + i] = k_inv[i * KVQ_D + tid]; // K table is [dim][packed]
        s_vinv[tid * KVQ_D + i] = v_inv[i * KVQ_D + tid]; // V table is [packed][dim] -> [dim][packed]
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Packed order is index order: the bit offset of packed component tid is
    // the prefix sum of the bits of the components before it.
    int koff = 0, voff = 0;
    for (int j = 0; j < tid; ++j) {
        koff += s_kbits[j];
        voff += s_vbits[j];
    }
    s_kw[tid]  = koff / 32;
    s_ksh[tid] = koff % 32;
    s_vw[tid]  = voff / 32;
    s_vsh[tid] = voff % 32;

    float qcode = 0.0f;
    float qmu   = 0.0f;
    for (int i = 0; i < KVQ_D; ++i) {
        qcode += (float)s_kinv[tid * KVQ_D + i] * s_q[i];
        qmu   += s_q[i] * s_kmu[i];
    }
    qcode *= s_kstep[tid];

    float m = sink[h];
    float z = 1.0f;
    float o = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        const long base = (long)r * G + g;
        const int bk = s_kbits[tid];
        const int bv = s_vbits[tid];
        float ck = 0.0f;
        if (bk > 0) {
            const uint u = kvq_field(kc + base * nwk, nwk, s_kw[tid], s_ksh[tid], bk);
            ck = (float)u - (float)(1u << (bk - 1)) + 0.5f;
        }
        const float dot = wg_sum16(ck * qcode, sh);
        const float s = (dot + qmu) * scale;
        if (s > m) {
            const float a = exp(m - s);
            z *= a;
            o *= a;
            m = s;
        }
        const float pw = exp(s - m);
        z += pw;
        float cv = 0.0f;
        if (bv > 0) {
            const uint u = kvq_field(vc + base * (nwv + v_gain), nwv, s_vw[tid], s_vsh[tid], bv);
            cv = (float)u - (float)(1u << (bv - 1)) + 0.5f;
        }
        if (v_gain) cv *= (float)as_half((ushort)(vc[base * (nwv + 1) + nwv] & 0xffff));
        o += pw * cv;
    }

    const float row_mass = 1.0f - exp(sink[h] - m) / z;
    s_y[tid] = o / z * s_vstep[tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    for (int c = 0; c < KVQ_D; ++c) acc += s_y[c] * (float)s_vinv[tid * KVQ_D + c];
    acc += s_vmu[tid] * row_mass;
    out[((long)p * n_head + h) * KVQ_D + tid] = acc;
}

// Exact Q8_0 attention over a set of precise rows (resident or tail).
// One workgroup per (position, query head); K and V are 136-byte rows.
SG16 kernel void kvq_q8_attn_sg16(
    global const float* q,       // [n_pos][n_head][D]
    global const uchar* kv,      // [n_rows][G][2][136]: K row then V row
    global const float* sink,    // [n_head]
    global float* out,           // [n_pos][n_head][D]
    int n_pos, int n_head, int G, int n_rep, int n_rows, float scale)
{
    const int tid = (int)get_local_id(0);
    const int ph  = (int)get_group_id(0);
    const int p   = ph / n_head;
    const int h   = ph % n_head;
    const int g   = h / n_rep;
    const int b   = tid >> 5;
    const int sub = tid & 31;

    local float sh[8];
    const float qv = q[((long)p * n_head + h) * KVQ_D + tid];

    float m = sink[h];
    float z = 1.0f;
    float o = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        const long base = ((long)r * G + g) * 272;
        const ushort kd_bits = *((global const ushort*)(kv + base + b * 34));
        const char kq = (char)kv[base + b * 34 + 2 + sub];
        const float k = (float)kq * (float)as_half(kd_bits);
        const float s = wg_sum16(qv * k, sh) * scale;
        if (s > m) {
            const float a = exp(m - s);
            z *= a;
            o *= a;
            m = s;
        }
        const float pw = exp(s - m);
        z += pw;
        const ushort vd_bits = *((global const ushort*)(kv + base + 136 + b * 34));
        const char vq = (char)kv[base + 136 + b * 34 + 2 + sub];
        o += pw * (float)vq * (float)as_half(vd_bits);
    }
    out[((long)p * n_head + h) * KVQ_D + tid] = o / z;
}
