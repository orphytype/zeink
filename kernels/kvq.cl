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

// Fused two-tier attention: all sealed K2V1 chunks + the exact Q8_0 tail.
// One workgroup per (position, query head), 128 threads. Each chunk produces
// an (m, z, o) partial in dimension space (F_V^-1 once per chunk); the
// partials are merged with the running LSE. The virtual sink is initialized
// once in the running state, so o/z is already sink-folded.
SG16 kernel void kvq_attn_fused_sg16(
    global const float* q,       // [n_pos][n_head][D]
    global const uint* kc,      // pages of [C][G][nwk]
    global const uint* vc,      // pages of [C][G][nwv + v_gain]
    global const char* tab,     // pages of [2G][table_slot]
    global const int* pt,       // chunk -> page (null: identity)
    global const uchar* tail,    // [n_tail][G][2][136]
    global const float* sink,    // [n_head]
    global float* out,           // [n_pos][n_head][D]
    int n_pos, int n_head, int G, int n_rep,
    int n_chunks, int n_rows, int last_rows, int n_tail,
    int nwk, int nwv, int v_gain,
    int kc_page_stride, int vc_page_stride, int tab_page_stride,
    float scale)
{
    const int tid = (int)get_local_id(0);
    const int ph  = (int)get_group_id(0);
    const int p   = ph / n_head;
    const int h   = ph % n_head;
    const int g   = h / n_rep;
    const int slot = KVQ_D * KVQ_D + 3 * KVQ_D * (int)sizeof(float);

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

    s_q[tid] = q[((long)p * n_head + h) * KVQ_D + tid];

    float m_g = sink[h];
    float z_g = 1.0f;
    float o_g = 0.0f;

    for (int c = 0; c < n_chunks; ++c) {
        const int rows = (c == n_chunks - 1) ? last_rows : n_rows;
        if (rows <= 0) continue;
        const int page = pt ? pt[c] : c;
        const char  * kt = tab + (long)page * tab_page_stride + (2 * g) * slot;
        const char  * vt = tab + (long)page * tab_page_stride + (2 * g + 1) * slot;
        const float * ka = (const float *)(kt + KVQ_D * KVQ_D);
        const float * va = (const float *)(vt + KVQ_D * KVQ_D);
        s_kstep[tid] = ka[2 * KVQ_D + tid] > 0.0f ? ka[tid] : 0.0f;
        s_vstep[tid] = va[2 * KVQ_D + tid] > 0.0f ? va[tid] : 0.0f;
        s_kmu[tid]   = ka[KVQ_D + tid];
        s_vmu[tid]   = va[KVQ_D + tid];
        s_kbits[tid] = (int)ka[2 * KVQ_D + tid];
        s_vbits[tid] = (int)va[2 * KVQ_D + tid];
        for (int i = 0; i < KVQ_D; ++i) {
            s_kinv[tid * KVQ_D + i] = kt[i * KVQ_D + tid];
            s_vinv[tid * KVQ_D + i] = vt[i * KVQ_D + tid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int koff = 0, voff = 0;
        for (int j = 0; j < tid; ++j) {
            koff += s_kbits[j];
            voff += s_vbits[j];
        }
        const int kw = koff / 32, ksh = koff % 32;
        const int vw = voff / 32, vsh = voff % 32;

        float qcode = 0.0f;
        float qmu = 0.0f;
        for (int i = 0; i < KVQ_D; ++i) {
            qcode += (float)s_kinv[tid * KVQ_D + i] * s_q[i];
            qmu   += s_q[i] * s_kmu[i];
        }
        qcode *= s_kstep[tid];

        float m_c = -INFINITY;
        float z_c = 0.0f;
        float o_c = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const long base = (long)page * kc_page_stride + ((long)r * G + g) * nwk;
            const long basev = (long)page * vc_page_stride + ((long)r * G + g) * (nwv + v_gain);
            const int bk = s_kbits[tid];
            const int bv = s_vbits[tid];
            float ck = 0.0f;
            if (bk > 0) {
                const uint u = kvq_field(kc + base, nwk, kw, ksh, bk);
                ck = (float)u - (float)(1u << (bk - 1)) + 0.5f;
            }
            const float dot = wg_sum16(ck * qcode, sh);
            const float s = (dot + qmu) * scale;
            if (s > m_c) {
                const float a = exp(m_c - s);
                z_c *= a;
                o_c *= a;
                m_c = s;
            }
            const float pw = exp(s - m_c);
            z_c += pw;
            float cv = 0.0f;
            if (bv > 0) {
                const uint u = kvq_field(vc + basev, nwv, vw, vsh, bv);
                cv = (float)u - (float)(1u << (bv - 1)) + 0.5f;
            }
            if (v_gain) cv *= (float)as_half((ushort)(vc[basev + nwv] & 0xffff));
            o_c += pw * cv;
        }
        if (z_c > 0.0f) {
            s_y[tid] = o_c / z_c * s_vstep[tid];
            barrier(CLK_LOCAL_MEM_FENCE);
            float oc = s_vmu[tid];
            for (int cc = 0; cc < KVQ_D; ++cc) oc += s_y[cc] * (float)s_vinv[tid * KVQ_D + cc];
            if (m_c > m_g) {
                const float a = exp(m_g - m_c);
                z_g = z_g * a + z_c;
                o_g = o_g * a + oc * z_c;
                m_g = m_c;
            } else {
                const float b = exp(m_c - m_g);
                z_g += b * z_c;
                o_g += b * oc * z_c;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // Exact Q8_0 tail rows.
    {
        const int b = tid >> 5;
        const int sub = tid & 31;
        const float qv = s_q[tid];
        float m_t = -INFINITY;
        float z_t = 0.0f;
        float o_t = 0.0f;
        for (int r = 0; r < n_tail; ++r) {
            const long base = ((long)r * G + g) * 272;
            const ushort kd_bits = *((global const ushort*)(tail + base + b * 34));
            const char kq = (char)tail[base + b * 34 + 2 + sub];
            const float k = (float)kq * (float)as_half(kd_bits);
            const float s = wg_sum16(qv * k, sh) * scale;
            if (s > m_t) {
                const float a = exp(m_t - s);
                z_t *= a;
                o_t *= a;
                m_t = s;
            }
            const float pw = exp(s - m_t);
            z_t += pw;
            const ushort vd_bits = *((global const ushort*)(tail + base + 136 + b * 34));
            const char vq = (char)tail[base + 136 + b * 34 + 2 + sub];
            o_t += pw * (float)vq * (float)as_half(vd_bits);
        }
        if (z_t > 0.0f) {
            if (m_t > m_g) {
                const float a = exp(m_g - m_t);
                z_g = z_g * a + z_t;
                o_g = o_g * a + o_t;
                m_g = m_t;
            } else {
                const float b = exp(m_t - m_g);
                z_g += b * z_t;
                o_g += b * o_t;
            }
        }
    }

    out[((long)p * n_head + h) * KVQ_D + tid] = z_g > 0.0f ? o_g / z_g : 0.0f;
}
