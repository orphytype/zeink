// kernels/kvq.cl - KVQ two-tier attention kernels (Intel Arc B580, SG16).
//
// Native port of JetBrains Hardware's --kvq (MIT; Stanislav Erokhin and
// Vladimir Sotnikov @ JetBrains). The codec and the golden CPU reference
// live in src/kvq.zig; these kernels are validated against it in
// src/tests.zig.
//
// The dense-code kernels also serve as references for the tiled packet path.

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

#define KVQ_TILE 16
#define KVQ_THREADS 128
#define KVQ_FAST_ROWS 1024
#define KVQ_K_PACKETS 36
#define KVQ_V_PACKETS 18
#define KVQ_TABLE_BYTES (KVQ_D * KVQ_D + 3 * KVQ_D * 4)
#define KVQ_PACKET_SLOT (KVQ_TABLE_BYTES + 4 + KVQ_D * 2)

#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

inline global const char* kvq_packet_table(global const char* tab, int chunk, int G, int g, int v) {
    return tab + ((long)chunk * G + g) * (2 * KVQ_PACKET_SLOT) + v * KVQ_PACKET_SLOT;
}

// Project Q once per chunk. An unsigned byte's contribution is linear in
// its eight bits; fold all the mid-rise centers into the constant term.
SG16 __attribute__((reqd_work_group_size(KVQ_THREADS, 1, 1)))
kernel void kvq_packet_query_sg16(
    global const float* q, global const char* tab, global float* projected,
    int G, int n_head, int n_rep, float scale)
{
    const int d = get_local_id(0);
    const int ph = get_group_id(0);
    const int c = get_group_id(1);
    const int g = (ph % n_head) / n_rep;
    global const char* kt = kvq_packet_table(tab, c, G, g, 0);
    global const float* aux = (global const float*)(kt + KVQ_D * KVQ_D);
    global const ushort* field = (global const ushort*)(kt + KVQ_TABLE_BYTES + 4);
    global float* dst = projected + ((long)c * get_num_groups(0) + ph) * (KVQ_K_PACKETS * 8 + 1);
    local float query[KVQ_D];
    local float bit_weight[KVQ_K_PACKETS * 8];
    local float centers[KVQ_D / 16];
    query[d] = q[ph * KVQ_D + d];
    for (int i = d; i < KVQ_K_PACKETS * 8; i += KVQ_THREADS) bit_weight[i] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int bits = (int)aux[2 * KVQ_D + d];
    float center = query[d] * aux[KVQ_D + d] * scale;
    if (bits) {
        float dot = 0.0f;
        for (int i = 0; i < KVQ_D; ++i) dot = fma(query[i], (float)kt[i * KVQ_D + d], dot);
        const float coef = dot * aux[d] * scale;
        const int offset = field[d];
        for (int i = 0; i < bits; ++i) bit_weight[offset + i] = coef * (float)(1 << i);
        center -= coef * ((float)(1 << (bits - 1)) - 0.5f);
    }
    center = sub_group_reduce_add(center);
    if (get_sub_group_local_id() == 0) centers[get_sub_group_id()] = center;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = d; i < KVQ_K_PACKETS * 8; i += KVQ_THREADS) dst[i] = bit_weight[i];
    if (d == 0) {
        float sum = 0.0f;
        for (int i = 0; i < KVQ_D / 16; ++i) sum += centers[i];
        dst[KVQ_K_PACKETS * 8] = sum;
    }
}

// Each subgroup scores sixteen rows at a time with a coalesced byte load.
// In the V pass it owns one byte and accumulates the eight bit marginals
// of its weighted histogram. The marginals suffice for every unsigned field
// in the byte, since each field is a linear combination of those bits.
SG16 __attribute__((reqd_work_group_size(KVQ_THREADS, 1, 1)))
kernel void kvq_packet_part_sg16(
    global const uchar* kc, global const uchar* vc, global const char* tab,
    global const float* projected, global float* part_m, global float* part_l,
    global float* part_y, int total_rows, int chunk_rows, int n_head, int G, int n_rep, int v_gain)
{
    const int d = get_local_id(0);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int ph = get_group_id(0);
    const int part = get_group_id(1);
    const int g = (ph % n_head) / n_rep;
    const int parts_per_chunk = (chunk_rows + KVQ_FAST_ROWS - 1) / KVQ_FAST_ROWS;
    const int chunk = part / parts_per_chunk;
    const int offset = (part % parts_per_chunk) * KVQ_FAST_ROWS;
    const int chunk_size = min(chunk_rows, total_rows - chunk * chunk_rows);
    const int rows = min(KVQ_FAST_ROWS, chunk_size - offset);
    const int tiles = (rows + KVQ_TILE - 1) / KVQ_TILE;
    const int page_rows = (chunk_rows + KVQ_TILE - 1) & -KVQ_TILE;
    const int nk = *(global const int*)(kvq_packet_table(tab, chunk, G, g, 0) + KVQ_TABLE_BYTES);
    global const char* vt = kvq_packet_table(tab, chunk, G, g, 1);
    const int nv = *(global const int*)(vt + KVQ_TABLE_BYTES);
    const int v_stride = nv + 2 * v_gain;
    const long page = (long)chunk * G + g;
    kc += (page * page_rows * KVQ_K_PACKETS) + offset * nk;
    vc += (page * page_rows * (KVQ_V_PACKETS + 2 * v_gain)) + offset * v_stride;
    projected += ((long)chunk * get_num_groups(0) + ph) * (KVQ_K_PACKETS * 8 + 1);
    const float center = projected[KVQ_K_PACKETS * 8];
    local float lut[KVQ_K_PACKETS * 256];
    local float nibble[KVQ_K_PACKETS * 32];
    local float weights[KVQ_FAST_ROWS];
    local float moments[KVQ_V_PACKETS * 8];
    local float maxima[KVQ_THREADS / 16];
    local float sums[KVQ_THREADS / 16];
    local float gain_sums[KVQ_THREADS / 16];

    for (int i = d; i < nk * 32; i += KVQ_THREADS) {
        const int value = i & 15;
        const int bit = (i >> 5) * 8 + ((i >> 4) & 1) * 4;
        float acc = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) acc += (value & (1 << b)) ? projected[bit + b] : 0.0f;
        nibble[i] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = d; i < nk * 256; i += KVQ_THREADS) {
        const int base = (i >> 8) * 32;
        lut[i] = nibble[base + (i & 15)] + nibble[base + 16 + ((i >> 4) & 15)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float mx = -INFINITY;
    for (int tile = sg; tile < tiles; tile += KVQ_THREADS / 16) {
        global const uchar* k = kc + tile * KVQ_TILE * nk;
        float4 acc = (float4)(center, 0.0f, 0.0f, 0.0f);
        const int full = nk;
        int b = 0;
        for (; b + 4 <= full; b += 4) {
            const uchar4 raw = intel_sub_group_block_read_uc4(k + b * KVQ_TILE);
            acc.s0 += lut[(b + 0) * 256 + raw.s0];
            acc.s1 += lut[(b + 1) * 256 + raw.s1];
            acc.s2 += lut[(b + 2) * 256 + raw.s2];
            acc.s3 += lut[(b + 3) * 256 + raw.s3];
        }
        float s = (acc.s0 + acc.s1) + (acc.s2 + acc.s3);
        for (; b < full; ++b) {
            const uchar raw = intel_sub_group_block_read_uc(k + b * KVQ_TILE);
            s += lut[b * 256 + raw];
        }
        const int r = tile * KVQ_TILE + lane;
        s = r < rows ? s : -INFINITY;
        weights[r] = s;
        mx = fmax(mx, s);
    }
    mx = sub_group_reduce_max(mx);
    if (lane == 0) maxima[sg] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    mx = -INFINITY;
    for (int i = 0; i < KVQ_THREADS / 16; ++i) mx = fmax(mx, maxima[i]);

    float sum = 0.0f, gain_sum = 0.0f;
    for (int r = d; r < tiles * KVQ_TILE; r += KVQ_THREADS) {
        const float p = native_exp(weights[r] - mx);
        sum += p;
        float gain = 1.0f;
        if (v_gain && r < rows) {
            global const uchar* v = vc + (r / KVQ_TILE * v_stride + nv) * KVQ_TILE + r % KVQ_TILE;
            gain = (float)as_half((ushort)(v[0] | ((ushort)v[KVQ_TILE] << 8)));
        }
        weights[r] = p * gain;
        gain_sum += p * gain;
    }
    sum = sub_group_reduce_add(sum);
    gain_sum = sub_group_reduce_add(gain_sum);
    if (lane == 0) {
        sums[sg] = sum;
        gain_sums[sg] = gain_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int byte = sg; byte < nv; byte += KVQ_THREADS / 16) {
        float mass[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int tile = 0; tile < tiles; ++tile) {
            global const uchar* v = vc + tile * KVQ_TILE * v_stride;
            const uchar raw = intel_sub_group_block_read_uc(v + byte * KVQ_TILE);
            const float p = weights[tile * KVQ_TILE + lane];
#pragma unroll
            for (int b = 0; b < 8; ++b) mass[b] += (raw & (1 << b)) ? p : 0.0f;
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float m = sub_group_reduce_add(mass[b]);
            if (lane == 0) moments[byte * 8 + b] = m;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    sum = 0.0f;
    gain_sum = 0.0f;
    for (int i = 0; i < KVQ_THREADS / 16; ++i) {
        sum += sums[i];
        gain_sum += gain_sums[i];
    }

    const int idx = ph * get_num_groups(1) + part;
    if (d == 0) {
        part_m[idx] = mx;
        part_l[idx] = sum;
    }
    global const float* va = (global const float*)(vt + KVQ_D * KVQ_D);
    global const ushort* field = (global const ushort*)(vt + KVQ_TABLE_BYTES + 4);
    const int bits = (int)va[2 * KVQ_D + d];
    float y = 0.0f;
    if (bits) {
        y = -gain_sum * ((float)(1 << (bits - 1)) - 0.5f);
        for (int b = 0; b < bits; ++b) y = fma(moments[field[d] + b], (float)(1 << b), y);
    }
    part_y[(long)idx * KVQ_D + d] = y * va[d];
}

// A workgroup shares each K/V packet load across Inkling's three Q heads.
#define KVQ_GQA_THREADS 256
#define KVQ_GQA_LUT 32

inline float3 kvq_gqa_score(local const float* lut, int byte, int raw) {
    return vload3(byte * 256 + raw, lut);
}

SG16 __attribute__((reqd_work_group_size(KVQ_GQA_THREADS, 1, 1)))
kernel void kvq_fast_part_sg16(
    global const uchar* kc, global const uchar* vc, global const char* tab,
    global const float* projected, global float* part_m, global float* part_l,
    global float* part_y, int total_rows, int chunk_rows, int n_head, int G, int n_rep, int v_gain)
{
    const int d = get_local_id(0);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int pgroup = get_group_id(0);
    const int groups = get_num_groups(0);
    const int n_parts = get_num_groups(1);
    const int ph = pgroup * 3;
    const int part = get_group_id(1);
    const int g = pgroup % G;
    const int parts_per_chunk = (chunk_rows + KVQ_FAST_ROWS - 1) / KVQ_FAST_ROWS;
    const int chunk = part / parts_per_chunk;
    const int offset = (part % parts_per_chunk) * KVQ_FAST_ROWS;
    const int chunk_size = min(chunk_rows, total_rows - chunk * chunk_rows);
    const int rows = min(KVQ_FAST_ROWS, chunk_size - offset);
    const int tiles = (rows + KVQ_TILE - 1) / KVQ_TILE;
    const int page_rows = (chunk_rows + KVQ_TILE - 1) & -KVQ_TILE;
    const int nk = *(global const int*)(kvq_packet_table(tab, chunk, G, g, 0) + KVQ_TABLE_BYTES);
    global const char* vt = kvq_packet_table(tab, chunk, G, g, 1);
    const int nv = *(global const int*)(vt + KVQ_TABLE_BYTES);
    const int v_stride = nv + 2 * v_gain;
    const long page = (long)chunk * G + g;
    kc += (page * page_rows * KVQ_K_PACKETS) + offset * nk;
    vc += (page * page_rows * (KVQ_V_PACKETS + 2 * v_gain)) + offset * v_stride;
    const int pitch = KVQ_K_PACKETS * 8 + 1;
    projected += ((long)chunk * groups * 3 + ph) * pitch;
    const float3 center = (float3)(projected[pitch - 1], projected[2 * pitch - 1], projected[3 * pitch - 1]);
    local float lut[KVQ_GQA_LUT * 256 * 3];
    local float nibble[KVQ_K_PACKETS * 32 * 3];
    local float weights[3 * KVQ_FAST_ROWS];
    local float moments[2][KVQ_V_PACKETS * 8 * 3];
    local float maxima[KVQ_GQA_THREADS / 16 * 3];
    local float sums[KVQ_GQA_THREADS / 16 * 3];

    for (int i = d; i < nk * 32; i += KVQ_GQA_THREADS) {
        const int value = i & 15;
        const int bit = (i >> 5) * 8 + ((i >> 4) & 1) * 4;
        float3 acc = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float3 w = (float3)(projected[bit + b], projected[pitch + bit + b], projected[2 * pitch + bit + b]);
            acc += (value & (1 << b)) ? w : (float3)(0.0f);
        }
        vstore3(acc, i, nibble);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int full = min(nk, KVQ_GQA_LUT);
    for (int i = d; i < full * 256; i += KVQ_GQA_THREADS) {
        const int base = (i >> 8) * 32;
        vstore3(vload3(base + (i & 15), nibble) + vload3(base + 16 + ((i >> 4) & 15), nibble), i, lut);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float3 mx = -INFINITY;
    for (int tile = sg; tile < tiles; tile += KVQ_GQA_THREADS / 16) {
        global const uchar* k = kc + tile * KVQ_TILE * nk;
        float3 a = center, b = 0.0f, c = 0.0f, e = 0.0f;
        int i = 0;
        for (; i + 8 <= full; i += 8) {
            const uchar8 raw = intel_sub_group_block_read_uc8(k + i * KVQ_TILE);
            a += kvq_gqa_score(lut, i + 0, raw.s0) + kvq_gqa_score(lut, i + 4, raw.s4);
            b += kvq_gqa_score(lut, i + 1, raw.s1) + kvq_gqa_score(lut, i + 5, raw.s5);
            c += kvq_gqa_score(lut, i + 2, raw.s2) + kvq_gqa_score(lut, i + 6, raw.s6);
            e += kvq_gqa_score(lut, i + 3, raw.s3) + kvq_gqa_score(lut, i + 7, raw.s7);
        }
        for (; i + 4 <= full; i += 4) {
            const uchar4 raw = intel_sub_group_block_read_uc4(k + i * KVQ_TILE);
            a += kvq_gqa_score(lut, i + 0, raw.s0);
            b += kvq_gqa_score(lut, i + 1, raw.s1);
            c += kvq_gqa_score(lut, i + 2, raw.s2);
            e += kvq_gqa_score(lut, i + 3, raw.s3);
        }
        float3 score = (a + b) + (c + e);
        for (; i < full; ++i) score += kvq_gqa_score(lut, i, intel_sub_group_block_read_uc(k + i * KVQ_TILE));
        for (; i < nk; ++i) {
            const uchar raw = intel_sub_group_block_read_uc(k + i * KVQ_TILE);
            score += vload3(i * 32 + (raw & 15), nibble) + vload3(i * 32 + 16 + (raw >> 4), nibble);
        }
        const int r = tile * KVQ_TILE + lane;
        score = r < rows ? score : (float3)(-INFINITY);
        vstore3(score, r, weights);
        mx = fmax(mx, score);
    }
    mx = (float3)(sub_group_reduce_max(mx.s0), sub_group_reduce_max(mx.s1), sub_group_reduce_max(mx.s2));
    if (lane == 0) vstore3(mx, sg, maxima);
    barrier(CLK_LOCAL_MEM_FENCE);
    mx = -INFINITY;
    for (int i = 0; i < KVQ_GQA_THREADS / 16; ++i) mx = fmax(mx, vload3(i, maxima));

    float3 sum = 0.0f;
    float3 gain_sum = 0.0f;
    for (int r = d; r < tiles * KVQ_TILE; r += KVQ_GQA_THREADS) {
        const float3 p = native_exp(vload3(r, weights) - mx);
        sum += p;
        float gain = 1.0f;
        if (v_gain && r < rows) {
            const int tile = r / KVQ_TILE;
            global const uchar* v = vc + tile * KVQ_TILE * v_stride + nv * KVQ_TILE + r % KVQ_TILE;
            gain = (float)as_half((ushort)(v[0] | ((ushort)v[KVQ_TILE] << 8)));
        }
        const float3 pg = p * gain;
        gain_sum += pg;
        vstore3(pg, r, weights);
    }
    sum = (float3)(sub_group_reduce_add(sum.s0), sub_group_reduce_add(sum.s1), sub_group_reduce_add(sum.s2));
    gain_sum = (float3)(sub_group_reduce_add(gain_sum.s0), sub_group_reduce_add(gain_sum.s1), sub_group_reduce_add(gain_sum.s2));
    if (lane == 0) {
        vstore3(sum, sg, sums);
        vstore3(gain_sum, sg, maxima);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Two subgroups cover each byte pair, one for even tiles and one for odd.
    const int half_sgs = KVQ_GQA_THREADS / 32;
    const int tile_parity = sg / half_sgs;
    for (int byte = (sg % half_sgs) * 2; byte < nv; byte += half_sgs * 2) {
        const int paired = byte + 1 < nv;
        float3 mass0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float3 mass1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int tile = tile_parity; tile < tiles; tile += 2) {
            global const uchar* v = vc + (tile * v_stride + byte) * KVQ_TILE;
            const uchar2 raw = paired ? intel_sub_group_block_read_uc2(v) :
                (uchar2)(intel_sub_group_block_read_uc(v), 0);
            const float3 p = vload3(tile * KVQ_TILE + lane, weights);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                mass0[b] += (raw.s0 & (1 << b)) ? p : (float3)(0.0f);
                mass1[b] += (raw.s1 & (1 << b)) ? p : (float3)(0.0f);
            }
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float3 m = (float3)(sub_group_reduce_add(mass0[b].s0), sub_group_reduce_add(mass0[b].s1), sub_group_reduce_add(mass0[b].s2));
            if (lane == 0) vstore3(m, byte * 8 + b, moments[tile_parity]);
        }
        if (paired) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float3 m = (float3)(sub_group_reduce_add(mass1[b].s0), sub_group_reduce_add(mass1[b].s1), sub_group_reduce_add(mass1[b].s2));
                if (lane == 0) vstore3(m, (byte + 1) * 8 + b, moments[tile_parity]);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    sum = 0.0f;
    gain_sum = 0.0f;
    for (int i = 0; i < KVQ_GQA_THREADS / 16; ++i) {
        sum += vload3(i, sums);
        gain_sum += vload3(i, maxima);
    }
    const int idx = ph * n_parts + part;
    if (d == 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            part_m[idx + h * n_parts] = mx[h];
            part_l[idx + h * n_parts] = sum[h];
        }
    }
    if (d < KVQ_D) {
        global const float* va = (global const float*)(vt + KVQ_D * KVQ_D);
        global const ushort* field = (global const ushort*)(vt + KVQ_TABLE_BYTES + 4);
        const int bits = (int)va[2 * KVQ_D + d];
        float3 y = 0.0f;
        if (bits) {
            y = -gain_sum * ((float)(1 << (bits - 1)) - 0.5f);
            for (int b = 0; b < bits; ++b) {
                const int bit = field[d] + b;
                y = fma(vload3(bit, moments[0]) + vload3(bit, moments[1]), (float3)((float)(1 << b)), y);
            }
        }
        y *= va[d];
#pragma unroll
        for (int h = 0; h < 3; ++h) part_y[(long)(idx + h * n_parts) * KVQ_D + d] = y[h];
    }
}

// Combine row partitions in the chunk's code space before applying its
// inverse transform. Each chunk has a different inverse and mean.
SG16 __attribute__((reqd_work_group_size(KVQ_THREADS, 1, 1)))
kernel void kvq_packet_chunk_sg16(
    global const float* part_m, global const float* part_l, global const float* part_y,
    global const char* tab, global float* chunk_m, global float* chunk_l, global float* chunk_o,
    int n_parts, int parts_per_chunk, int n_head, int G, int n_rep)
{
    const int d = get_local_id(0);
    const int ph = get_group_id(0);
    const int c = get_group_id(1);
    const int g = (ph % n_head) / n_rep;
    const int first = ph * n_parts + c * parts_per_chunk;
    const int count = min(parts_per_chunk, n_parts - c * parts_per_chunk);
    float mx = -INFINITY;
    for (int i = 0; i < count; ++i) mx = fmax(mx, part_m[first + i]);
    float sum = 0.0f, y = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float a = native_exp(part_m[first + i] - mx);
        sum += a * part_l[first + i];
        y += a * part_y[(long)(first + i) * KVQ_D + d];
    }
    local float code[KVQ_D];
    code[d] = y;
    barrier(CLK_LOCAL_MEM_FENCE);
    global const char* vt = kvq_packet_table(tab, c, G, g, 1);
    global const float* va = (global const float*)(vt + KVQ_D * KVQ_D);
    float o = va[KVQ_D + d] * sum;
    for (int i = 0; i < KVQ_D; ++i) o = fma(code[i], (float)vt[i * KVQ_D + d], o);
    const int idx = ph * get_num_groups(1) + c;
    chunk_o[(long)idx * KVQ_D + d] = o;
    if (d == 0) {
        chunk_m[idx] = mx;
        chunk_l[idx] = sum;
    }
}

// Merge the fast-path partials (and optionally the exact Q8_0 tail) and fold
// the virtual sink once. Grid: (n_pos*n_head), 128 threads, thread = dim.
SG16 kernel void kvq_lse_merge_sg16(
    global const float* part_m, // [ph][n_parts]
    global const float* part_l,
    global const float* part_o, // [ph][n_parts][D]
    global const float* q,      // [n_pos][n_head][D]
    global const uchar* tail,   // [n_tail][G][2][136], may be null
    global const float* sink,   // [n_head]
    global float* out,          // [n_pos][n_head][D]
    int n_parts, int n_head, int n_rep, int G, int n_tail, float scale)
{
    const int ph = (int)get_group_id(0);
    const int h  = ph % n_head;
    const int g  = h / n_rep;
    const int d  = (int)get_local_id(0);

    local float sh[8];
    float m_g = -INFINITY;
    float z_g = 0.0f;
    float o_g = 0.0f;
    for (int p = 0; p < n_parts; ++p) {
        const float m_p = part_m[ph * n_parts + p];
        const float l_p = part_l[ph * n_parts + p];
        if (l_p <= 0.0f) continue;
        const float o_p = part_o[((long)ph * n_parts + p) * KVQ_D + d];
        if (m_p > m_g) {
            const float a = exp(m_g - m_p);
            z_g = z_g * a + l_p;
            o_g = o_g * a + o_p;
            m_g = m_p;
        } else {
            const float b = exp(m_p - m_g);
            z_g += b * l_p;
            o_g += b * o_p;
        }
    }

    if (tail != 0 && n_tail > 0) {
        const int b = d >> 5;
        const int sub = d & 31;
        const float qv = q[ph * KVQ_D + d];
        float m_t = -INFINITY, z_t = 0.0f, o_t = 0.0f;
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
                const float bb = exp(m_t - m_g);
                z_g += bb * z_t;
                o_g += bb * o_t;
            }
        }
    }

    if (z_g > 0.0f) {
        const float lse = m_g + log(z_g);
        out[ph * KVQ_D + d] = (o_g / z_g) / (1.0f + exp(-(lse - sink[h])));
    } else {
        out[ph * KVQ_D + d] = 0.0f;
    }
}
