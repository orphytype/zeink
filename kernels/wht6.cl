// Positive half of the 64-level Lloyd-Max codebook for a standard normal,
// normalized to an outer reconstruction value of one. Bit 5 stores the sign.
constant float wht6_levels[32] = {
    0.008923238f, 0.026783007f, 0.044682793f, 0.062649744f,
    0.080711718f, 0.098897604f, 0.117237660f, 0.135763897f,
    0.154510519f, 0.173514426f, 0.192815816f, 0.212458905f,
    0.232492800f, 0.252972576f, 0.273960632f, 0.295528395f,
    0.317758537f, 0.340747858f, 0.364611137f, 0.389486360f,
    0.415541972f, 0.442987190f, 0.472087093f, 0.503185439f,
    0.536740568f, 0.573384655f, 0.614027518f, 0.660052872f,
    0.713729048f, 0.779200823f, 0.865477940f, 1.000000000f
};

inline float wht6_level(uint code) {
    return (code & 32u ? -1.0f : 1.0f) * wht6_levels[code & 31u];
}

inline uint wht6_code(float x, float scale) {
    float a = fabs(x) / scale;
    uint lo = 0, hi = 31;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        uint mid = (lo + hi) >> 1;
        float cut = 0.5f * (wht6_levels[mid] + wht6_levels[mid + 1]);
        if (a > cut) lo = mid + 1;
        else hi = mid;
    }
    return lo | (x < 0.0f ? 32u : 0u);
}

#define WHT6_ROW_BYTES 96ul
#define WHT6_V_OFFSET 768ul
#define WHT6_K_SCALE_OFFSET 1536ul
#define WHT6_V_SCALE_OFFSET 1552ul
#define WHT6_TOKEN_BYTES 1568ul

inline uint wht6_high(global const uchar* row, int lane) {
    return ((global const ushort*)(row + 64ul))[lane];
}

inline float wht6_unpack(uint lo, uint hi, int dim) {
    return wht6_level(((lo >> (dim * 4)) & 15u) | (((hi >> (dim * 2)) & 3u) << 4));
}

inline float wht6_unpack_local(uint lo, uint hi, int dim, local const float* levels) {
    uint code = ((lo >> (dim * 4)) & 15u) | (((hi >> (dim * 2)) & 3u) << 4);
    return (code & 32u ? -1.0f : 1.0f) * levels[code & 31u];
}

// Each lane owns eight coordinates at stride 16.
inline void wht128_sg16_reg8(float* x, int lane) {
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float v = x[b];
        float o;
        o = intel_sub_group_shuffle_xor(v, 1); v = (lane & 1) ? (o - v) : (v + o);
        o = intel_sub_group_shuffle_xor(v, 2); v = (lane & 2) ? (o - v) : (v + o);
        o = intel_sub_group_shuffle_xor(v, 4); v = (lane & 4) ? (o - v) : (v + o);
        o = intel_sub_group_shuffle_xor(v, 8); v = (lane & 8) ? (o - v) : (v + o);
        x[b] = v;
    }
    float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    float a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    const float inv_s128 = 0.08838834764831845f;
    x[0] = (b0 + b4) * inv_s128; x[4] = (b0 - b4) * inv_s128;
    x[1] = (b1 + b5) * inv_s128; x[5] = (b1 - b5) * inv_s128;
    x[2] = (b2 + b6) * inv_s128; x[6] = (b2 - b6) * inv_s128;
    x[3] = (b3 + b7) * inv_s128; x[7] = (b3 - b7) * inv_s128;
}
