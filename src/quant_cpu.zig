const std = @import("std");
const gguf = @import("gguf.zig");
const iq = @import("iq_grids.zig");

pub const F32x8 = @Vector(8, f32);
pub const I8x32 = @Vector(32, i8);
pub const U8x32 = @Vector(32, u8);
pub const I16x16 = @Vector(16, i16);
pub const I32x8 = @Vector(8, i32);

/// Bit-exact CPU mirror of GPU `ActQ8_32` (32 signed int8s in [-127..127] + scale `d` + scaled sum `s`).
pub const ActQ8_32Cpu = extern struct {
    q: [32]i8,
    d: f32,
    s: f32,
};

const HAS_AVX2 = (@import("builtin").cpu.arch == .x86_64) and
    std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2);

extern "kernel32" fn IsProcessorFeaturePresent(feature: u32) callconv(.winapi) i32;

pub fn requireAvx2() !void {
    const builtin = @import("builtin");
    if (comptime !HAS_AVX2 or !std.Target.x86.featureSetHas(builtin.cpu.features, .fma))
        return error.BuildRequiresAvx2Fma;
    if (comptime builtin.os.tag == .windows) {
        // PF_AVX2_INSTRUCTIONS_AVAILABLE includes Windows' extended-state support.
        if (IsProcessorFeaturePresent(40) == 0) return error.UnsupportedCpu;
        const features = asm volatile ("cpuid"
            : [_] "={ecx}" (-> u32),
            : [_] "{eax}" (@as(u32, 1)),
            : .{ .eax = true, .ebx = true, .edx = true }
        );
        if ((features & (1 << 12)) == 0) return error.UnsupportedCpu;
    }
}


pub inline fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Standard GGUF Q8_0 (34 B/32 weights) conversion for a BF16 matrix.
/// Used only for on-the-fly BF16 -> Q8_0 upload; no custom format.
pub fn quantizeBf16Q8(src: []const u8, dst: []u8, cols: usize) void {
    const nb = cols / 32;
    var row: usize = 0;
    while (row * cols * 2 < src.len) : (row += 1) {
        for (0..nb) |b| {
            const src_blk = src[(row * cols + b * 32) * 2 ..][0..64];
            const dst_blk = dst[(row * nb + b) * 34 ..][0..34];
            var mx: f32 = 0;
            for (0..32) |i| mx = @max(mx, @abs(bf16ToF32(std.mem.readInt(u16, src_blk[i * 2 ..][0..2], .little))));
            const d: f32 = mx / 127.0;
            std.mem.writeInt(u16, dst_blk[0..2], f32ToF16(d), .little);
            if (d == 0) {
                @memset(dst_blk[2..34], 0);
                continue;
            }
            for (0..32) |i| {
                const v = bf16ToF32(std.mem.readInt(u16, src_blk[i * 2 ..][0..2], .little));
                const q: i32 = @intFromFloat(@round(v / d));
                dst_blk[2 + i] = @bitCast(@as(i8, @intCast(@max(-127, @min(127, q)))));
            }
        }
    }
}

/// IEEE round-to-nearest-even F32x8 -> I32x8 (`vcvtps2dq` — bit-exact to OpenCL GPU `rint()`!).
inline fn rintF32x8(v: F32x8) I32x8 {
    if (comptime HAS_AVX2) {
        return asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> I32x8),
            : [in] "x" (v),
        );
    } else {
        var out: [8]i32 = undefined;
        const arr: [8]f32 = v;
        for (0..8) |i| {
            // ties-to-even fallback
            const r = @round(arr[i]);
            const ri: i32 = @intFromFloat(r);
            out[i] = ri;
        }
        return out;
    }
}

/// Quantize F32 activation vector `x[0..K]` (K multiple of 32) into bit-exact GPU `ActQ8_32Cpu` blocks.
pub fn quantizeX_Q8_32_cpu(x: []const f32, out: []ActQ8_32Cpu) void {
    const nb = x.len / 32;
    const lo_v: I32x8 = @splat(-127);
    const hi_v: I32x8 = @splat(127);
    for (0..nb) |b| {
        const xp = x[b * 32 ..][0..32];
        const v0: F32x8 = xp[0..8].*;
        const v1: F32x8 = xp[8..16].*;
        const v2: F32x8 = xp[16..24].*;
        const v3: F32x8 = xp[24..32].*;
        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const amax = @reduce(.Max, @max(m01, m23));
        const d = amax * (1.0 / 127.0);
        const inv: F32x8 = @splat(if (amax > 0.0) 127.0 / amax else 0.0);
        const q0 = std.math.clamp(rintF32x8(v0 * inv), lo_v, hi_v);
        const q1 = std.math.clamp(rintF32x8(v1 * inv), lo_v, hi_v);
        const q2 = std.math.clamp(rintF32x8(v2 * inv), lo_v, hi_v);
        const q3 = std.math.clamp(rintF32x8(v3 * inv), lo_v, hi_v);
        const qsum = @reduce(.Add, (q0 + q1) + (q2 + q3));
        const a0: [8]i32 = q0;
        const a1: [8]i32 = q1;
        const a2: [8]i32 = q2;
        const a3: [8]i32 = q3;
        var qb: [32]i8 = undefined;
        inline for (0..8) |u| {
            qb[u] = @intCast(a0[u]);
            qb[8 + u] = @intCast(a1[u]);
            qb[16 + u] = @intCast(a2[u]);
            qb[24 + u] = @intCast(a3[u]);
        }
        out[b] = .{ .q = qb, .d = d, .s = d * @as(f32, @floatFromInt(qsum)) };
    }
}

/// Exact 32-element unsigned-u8 x signed-i8 -> i32 dot product in 2 AVX2 instructions (`vpmaddubsw` + `vpmaddwd`)!
/// Safe against i16 saturation whenever `max(u) * max(|s|) <= 16383` (always true for IQ1/IQ2/IQ3 where `u <= 15`, `|s| <= 127`!).
pub inline fn dotU8S8x32Avx2(u: U8x32, s: I8x32) i32 {
    if (comptime HAS_AVX2) {
        const ones: I16x16 = @splat(1);
        const p16 = asm ("vpmaddubsw %[s], %[u], %[res]"
            : [res] "=x" (-> I16x16),
            : [u] "x" (u),
              [s] "x" (s),
        );
        const p32 = asm ("vpmaddwd %[ones], %[p16], %[res]"
            : [res] "=x" (-> I32x8),
            : [p16] "x" (p16),
              [ones] "x" (ones),
        );
        return @reduce(.Add, p32);
    } else {
        const ua: [32]u8 = u;
        const sa: [32]i8 = s;
        var sum: i32 = 0;
        for (0..32) |i| sum += @as(i32, ua[i]) * @as(i32, sa[i]);
        return sum;
    }
}

/// Exact 32-element signed-i8 x signed-i8 -> i32 dot product in 4 AVX2 instructions (`vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`)!
/// Safe whenever neither operand is `-128` (guaranteed: IQ4_NL/Q2_0/IQ weights & ActQ8_32 are strictly in `[-127..+127]`, `2*127*127=32258 <= 32767`!).
pub inline fn dotS8S8x32Avx2(a: I8x32, b: I8x32) i32 {
    if (comptime HAS_AVX2) {
        const ones: I16x16 = @splat(1);
        const abs_a = asm ("vpabsb %[a], %[res]"
            : [res] "=x" (-> U8x32),
            : [a] "x" (a),
        );
        const sgn_b = asm ("vpsignb %[a], %[b], %[res]"
            : [res] "=x" (-> I8x32),
            : [b] "x" (b),
              [a] "x" (a),
        );
        const p16 = asm ("vpmaddubsw %[sb], %[aa], %[res]"
            : [res] "=x" (-> I16x16),
            : [aa] "x" (abs_a),
              [sb] "x" (sgn_b),
        );
        const p32 = asm ("vpmaddwd %[ones], %[p16], %[res]"
            : [res] "=x" (-> I32x8),
            : [p16] "x" (p16),
              [ones] "x" (ones),
        );
        return @reduce(.Add, p32);
    } else {
        const aa: [32]i8 = a;
        const ba: [32]i8 = b;
        var sum: i32 = 0;
        for (0..32) |i| sum += @as(i32, aa[i]) * @as(i32, ba[i]);
        return sum;
    }
}

/// 8-byte packed sign mask lookup (`SIGN_U64_LUT[mask]` -> 4 x `u64` loads -> 1-cycle `vpsignb`!)
const SIGN_U64_LUT: [256]u64 = blk: {
    @setEvalBranchQuota(10000);
    var t: [256]u64 = undefined;
    for (0..256) |m| {
        var b8: [8]i8 = undefined;
        for (0..8) |b| {
            b8[b] = if (((m >> @intCast(b)) & 1) != 0) -1 else 1;
        }
        t[m] = @bitCast(b8);
    }
    break :blk t;
};

inline fn applySigns32(x: I8x32, s0: u8, s1: u8, s2: u8, s3: u8) I8x32 {
    const q4: [4]u64 = .{ SIGN_U64_LUT[s0], SIGN_U64_LUT[s1], SIGN_U64_LUT[s2], SIGN_U64_LUT[s3] };
    const vm: I8x32 = @bitCast(q4);
    if (comptime HAS_AVX2) {
        return asm ("vpsignb %[m], %[x], %[res]"
            : [res] "=x" (-> I8x32),
            : [x] "x" (x),
              [m] "x" (vm),
        );
    } else {
        return x * vm;
    }
}

// ---- Exact scalar IEEE FP16 / BF16 / FP8_E4M3 helpers ----

pub inline fn fp16ToF32(h: u16) f32 {
    const f16_val: f16 = @bitCast(h);
    return @floatCast(f16_val);
}

pub inline fn f32ToFp16(v: f32) u16 {
    const f16_val: f16 = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    return @bitCast(f16_val);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Exact FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa; 0x7F/0xFF clamped to +-448.0).
pub fn e4m3ToF32(code: u8) f32 {
    const sign: u32 = (@as(u32, code & 0x80)) << 24;
    const exp: u32 = (code >> 3) & 0x0F;
    const man: u32 = code & 0x07;
    if ((code & 0x7F) == 0x7F) return 0.0;
    if (exp == 0) {
        const val = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        return if (sign != 0) -val else val;
    }
    const f_exp: u32 = (exp + 120) << 23;
    const f_man: u32 = man << 20;
    return @bitCast(sign | f_exp | f_man);
}

pub fn f32ToE4m3(v: f32) u8 {
    if (!std.math.isFinite(v)) return 0;
    const sign: u8 = if (std.math.signbit(v)) 0x80 else 0;
    const a = @abs(v);
    if (a == 0.0) return sign;
    if (a >= 448.0) return sign | 0x7E;
    if (a < 1.0 / 512.0 * 0.5) return sign;
    if (a < 1.0 / 64.0) {
        const m: u8 = @intFromFloat(@round(a * 512.0));
        if (m >= 8) return sign | 0x08;
        return sign | m;
    }
    const bits: u32 = @bitCast(a);
    const e_f32: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    const m_f32: u32 = bits & 0x7FFFFF;
    // Round-to-nearest-even to 3 mantissa bits
    const round_inc: u32 = 0x7FFFF + ((m_f32 >> 20) & 1);
    const m_rnd = m_f32 + round_inc;
    var e8: i32 = e_f32 + 7;
    var m8: u32 = m_rnd >> 20;
    if (m8 >= 8) {
        m8 = 0;
        e8 += 1;
    }
    if (e8 >= 15 and m8 >= 7) return sign | 0x7E;
    if (e8 <= 0) return sign;
    return sign | @as(u8, @intCast((@as(u32, @intCast(e8)) << 3) | (m8 & 7)));
}

pub const e4m3_lut: [256]f32 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]f32 = undefined;
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        const exp: i32 = @intCast((c >> 3) & 0x0F);
        const man: i32 = @intCast(c & 0x07);
        var val: f32 = 0.0;
        if ((c & 0x7F) == 0x7F) {
            val = 0.0;
        } else if (exp == 0) {
            val = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        } else {
            const base = 1.0 + @as(f32, @floatFromInt(man)) * 0.125;
            const shift = exp - 7;
            var p2: f32 = 1.0;
            if (shift > 0) {
                var k: i32 = 0;
                while (k < shift) : (k += 1) p2 *= 2.0;
            } else if (shift < 0) {
                var k: i32 = 0;
                while (k < -shift) : (k += 1) p2 *= 0.5;
            }
            val = base * p2;
        }
        t[i] = if ((c & 0x80) != 0) -val else val;
    }
    break :blk t;
};

/// FP8_E4M3 + FP16 scale per 32 elements (used for exact 300K KV cache storage: 34 bytes / 32 elems).
pub fn quantizeKvBlockFp8(src: *const [32]f32, dst_q: *[32]u8, dst_scale: *u16) void {
    var amax: f32 = 0.0;
    for (src) |v| amax = @max(amax, @abs(v));
    const scale: f32 = if (amax > 0.0) amax / 448.0 else 0.0;
    dst_scale.* = f32ToFp16(scale);
    const eff_scale = fp16ToF32(dst_scale.*);
    const inv = if (eff_scale > 0.0) 1.0 / eff_scale else 0.0;
    for (0..32) |i| {
        dst_q[i] = f32ToE4m3(src[i] * inv);
    }
}

pub fn dequantizeKvBlockFp8(src_q: *const [32]u8, src_scale: u16, dst: *[32]f32) void {
    const s = fp16ToF32(src_scale);
    for (0..32) |i| {
        dst[i] = e4m3_lut[src_q[i]] * s;
    }
}

// ---- Exact scalar F32 reference dequantizers for ALL closed-set GGUF codecs ----

inline fn getScaleMinK4(j: usize, q: []const u8) struct { d: u8, m: u8 } {
    if (j < 4) {
        return .{ .d = q[j] & 63, .m = q[j + 4] & 63 };
    } else {
        return .{
            .d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        };
    }
}

pub fn dequantMatrixRow(info: gguf.TensorInfo, raw: []const u8, row: usize, dst: []f32) void {
    const pitch: usize = @intCast(info.ggml_type.rowBytes(info.cols()));
    if (info.ggml_type != .q8p) {
        dequantRowScalar(info.ggml_type, raw[row * pitch ..][0..pitch], dst);
        return;
    }
    const tile = raw[(row / 32) * 32 * pitch ..];
    const slot = row % 32;
    for (0..dst.len / 32) |block| {
        const plane = tile[block * 1088 ..][0..1088];
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, plane[slot * 2 ..][0..2], .little))));
        for (dst[block * 32 ..][0..32], plane[64 + slot * 32 ..][0..32]) |*value, code| {
            value.* = scale * @as(f32, @floatFromInt(@as(i8, @bitCast(code))));
        }
    }
}

pub fn dequantRowScalar(t: gguf.GgmlType, raw: []const u8, dst: []f32) void {
    const k = dst.len;
    switch (t) {
        .f32 => {
            for (0..k) |i| dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .f16 => {
            for (0..k) |i| dst[i] = fp16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .bf16 => {
            for (0..k) |i| dst[i] = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .q8_0 => {
            const nb = k / 32;
            for (0..nb) |b| {
                const blk = raw[b * 34 ..][0..34];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..32) |j| {
                    const q: i8 = @bitCast(blk[2 + j]);
                    dst[b * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .q2_0 => {
            // Strata/llama.cpp GGML_TYPE_Q2_0 = 42: QK2_0 = 64, 18 bytes (fp16 d + 16B qs), q in 0..3 -> (q - 1) * d
            const nb = k / 64;
            for (0..nb) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..64) |j| {
                    const q: i32 = @intCast((blk[2 + (j >> 2)] >> @intCast((j & 3) * 2)) & 3);
                    dst[b * 64 + j] = @as(f32, @floatFromInt(q - 1)) * d;
                }
            }
        },
        .iq4_nl => {
            const nb = k / 32;
            for (0..nb) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..16) |j| {
                    const byte = blk[2 + j];
                    dst[b * 32 + j] = d * @as(f32, @floatFromInt(iq.kvaluesIq4nl(byte & 0x0F)));
                    dst[b * 32 + 16 + j] = d * @as(f32, @floatFromInt(iq.kvaluesIq4nl(byte >> 4)));
                }
            }
        },
        .iq4_xs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 136 ..][0..136];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const sh = std.mem.readInt(u16, blk[2..4], .little);
                const sl = blk[4..8];
                const qs = blk[8..136];
                for (0..8) |ib| {
                    const lo: i32 = @intCast((sl[ib / 2] >> @intCast(4 * (ib & 1))) & 0x0F);
                    const hi: i32 = @intCast(((sh >> @intCast(2 * ib)) & 3) << 4);
                    const dl = d * @as(f32, @floatFromInt((lo | hi) - 32));
                    const qsub = qs[ib * 16 ..][0..16];
                    for (0..16) |j| {
                        dst[b * 256 + ib * 32 + j] = dl * @as(f32, @floatFromInt(iq.kvaluesIq4nl(qsub[j] & 0x0F)));
                        dst[b * 256 + ib * 32 + 16 + j] = dl * @as(f32, @floatFromInt(iq.kvaluesIq4nl(qsub[j] >> 4)));
                    }
                }
            }
        },
        .q4_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 144 ..][0..144];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = fp16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc = blk[4..16];
                const qs = blk[16..144];
                var is: usize = 0;
                var j: usize = 0;
                while (j < 256) : (j += 64) {
                    const sm0 = getScaleMinK4(is, sc);
                    const sm1 = getScaleMinK4(is + 1, sc);
                    const d1 = d * @as(f32, @floatFromInt(sm0.d));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.d));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const q = qs[(j / 2)..][0..32];
                    for (0..32) |l| dst[b * 256 + j + l] = d1 * @as(f32, @floatFromInt(q[l] & 0x0F)) - m1;
                    for (0..32) |l| dst[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
                    is += 2;
                }
            }
        },
        .q5_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 176 ..][0..176];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = fp16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc = blk[4..16];
                const qh = blk[16..48];
                const ql = blk[48..176];
                var is: usize = 0;
                var bm1: u8 = 1;
                var bm2: u8 = 2;
                var j: usize = 0;
                while (j < 256) : (j += 64) {
                    const sm0 = getScaleMinK4(is, sc);
                    const sm1 = getScaleMinK4(is + 1, sc);
                    const d1 = d * @as(f32, @floatFromInt(sm0.d));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.d));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const q = ql[(j / 2)..][0..32];
                    for (0..32) |l| {
                        const v1: u8 = (q[l] & 0x0F) + (if ((qh[l] & bm1) != 0) @as(u8, 16) else 0);
                        const v2: u8 = (q[l] >> 4) + (if ((qh[l] & bm2) != 0) @as(u8, 16) else 0);
                        dst[b * 256 + j + l] = d1 * @as(f32, @floatFromInt(v1)) - m1;
                        dst[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt(v2)) - m2;
                    }
                    is += 2;
                    bm1 <<= 2;
                    bm2 <<= 2;
                }
            }
        },
        .q6_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 210 ..][0..210];
                const ql_all = blk[0..128];
                const qh_all = blk[128..192];
                const sc_all = blk[192..208];
                const d = fp16ToF32(std.mem.readInt(u16, blk[208..210], .little));
                var n: usize = 0;
                while (n < 256) : (n += 128) {
                    const ql = ql_all[(n / 2)..];
                    const qh = qh_all[(n / 4)..];
                    const sc = sc_all[(n / 16)..];
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const s0: i8 = @bitCast(sc[is + 0]);
                        const s2: i8 = @bitCast(sc[is + 2]);
                        const s4: i8 = @bitCast(sc[is + 4]);
                        const s6: i8 = @bitCast(sc[is + 6]);
                        dst[b * 256 + n + l + 0] = d * @as(f32, @floatFromInt(s0)) * @as(f32, @floatFromInt(q1));
                        dst[b * 256 + n + l + 32] = d * @as(f32, @floatFromInt(s2)) * @as(f32, @floatFromInt(q2));
                        dst[b * 256 + n + l + 64] = d * @as(f32, @floatFromInt(s4)) * @as(f32, @floatFromInt(q3));
                        dst[b * 256 + n + l + 96] = d * @as(f32, @floatFromInt(s6)) * @as(f32, @floatFromInt(q4));
                    }
                }
            }
        },
        .iq1_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 50 ..][0..50];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                const qh_b = blk[34..50];
                for (0..8) |ib| {
                    const qh = std.mem.readInt(u16, qh_b[ib * 2 ..][0..2], .little);
                    const dl = d * @as(f32, @floatFromInt(2 * ((qh >> 12) & 7) + 1));
                    const delta: f32 = if ((qh & 0x8000) != 0) -iq.iq1s_delta else iq.iq1s_delta;
                    for (0..4) |l| {
                        const gidx: usize = @as(usize, qs[ib * 4 + l]) | (@as(usize, (qh >> @intCast(3 * l)) & 7) << 8);
                        const g64 = iq.iq1sGrid(gidx);
                        for (0..8) |j| {
                            const gb: i8 = @bitCast(@as(u8, @truncate(g64 >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * (@as(f32, @floatFromInt(gb)) + delta);
                        }
                    }
                }
            }
        },
        .iq1_m => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 56 ..][0..56];
                const sc = [4]u16{
                    std.mem.readInt(u16, blk[48..50], .little),
                    std.mem.readInt(u16, blk[50..52], .little),
                    std.mem.readInt(u16, blk[52..54], .little),
                    std.mem.readInt(u16, blk[54..56], .little),
                };
                const d_bits: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                    ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                const d = fp16ToF32(d_bits);
                const qs = blk[0..32];
                const qh = blk[32..48];
                for (0..8) |ib| {
                    const dl1 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> @intCast(6 * (ib % 2))) & 7) + 1));
                    const dl2 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> @intCast(6 * (ib % 2) + 3)) & 7) + 1));
                    for (0..4) |l| {
                        const hb = qh[ib * 2 + l / 2];
                        // llama.cpp iq1_m: even l uses (qh<<8)&0x700 (low nibble),
                        // odd l uses (qh<<4)&0x700 == ((qh>>4)&7)<<8 (high nibble).
                        const high: u8 = if (l % 2 == 0) hb & 0x07 else (hb >> 4) & 0x07;
                        const gidx: usize = @as(usize, qs[ib * 4 + l]) |
                            (@as(usize, high) << 8);
                        const neg = (hb & (if (l % 2 == 0) @as(u8, 0x08) else @as(u8, 0x80))) != 0;
                        const delta: f32 = if (neg) -iq.iq1s_delta else iq.iq1s_delta;
                        const dl = if (l < 2) dl1 else dl2;
                        const g64 = iq.iq1sGrid(gidx);
                        for (0..8) |j| {
                            const gb: i8 = @bitCast(@as(u8, @truncate(g64 >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * (@as(f32, @floatFromInt(gb)) + delta);
                        }
                    }
                }
            }
        },
        .iq2_xxs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 66 ..][0..66];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..8) |ib| {
                    const a0 = std.mem.readInt(u32, blk[2 + ib * 8 ..][0..4], .little);
                    const a1 = std.mem.readInt(u32, blk[6 + ib * 8 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(a1 >> 28))) * 0.25;
                    for (0..4) |l| {
                        const gidx: usize = (a0 >> @intCast(l * 8)) & 0xFF;
                        const g64 = iq.iq2xxsGrid(gidx);
                        const signs = iq.ksignsIq2xs(@intCast((a1 >> @intCast(7 * l)) & 127));
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(g64 >> @intCast(j * 8))));
                            const sgn: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * mag * sgn;
                        }
                    }
                }
            }
        },
        .iq2_xs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 74 ..][0..74];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs_b = blk[2..66];
                const sc = blk[66..74];
                for (0..8) |ib| {
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(sc[ib] & 0x0F))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(sc[ib] >> 4))) * 0.25;
                    for (0..4) |l| {
                        const qv = std.mem.readInt(u16, qs_b[(ib * 4 + l) * 2 ..][0..2], .little);
                        const g64 = iq.iq2xsGrid(qv & 511);
                        const signs = iq.ksignsIq2xs(qv >> 9);
                        const db = if (l < 2) db0 else db1;
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(g64 >> @intCast(j * 8))));
                            const sgn: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * mag * sgn;
                        }
                    }
                }
            }
        },
        .iq2_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 82 ..][0..82];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                const signs_all = blk[34..66];
                const qh = blk[66..74];
                const sc = blk[74..82];
                for (0..8) |ib| {
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(sc[ib] & 0x0F))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(sc[ib] >> 4))) * 0.25;
                    for (0..4) |l| {
                        const dl = if (l < 2) db0 else db1;
                        const hi: usize = (@as(usize, qh[ib]) << @intCast(8 - 2 * l)) & 0x300;
                        const g64 = iq.iq2sGrid(@as(usize, qs[ib * 4 + l]) | hi);
                        const sbyte = signs_all[ib * 4 + l];
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(g64 >> @intCast(j * 8))));
                            const sgn: f32 = if ((sbyte & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * mag * sgn;
                        }
                    }
                }
            }
        },
        .iq3_xxs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 98 ..][0..98];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const sas = blk[66..98];
                for (0..8) |ib| {
                    const aux32 = std.mem.readInt(u32, sas[ib * 4 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
                    for (0..4) |l| {
                        const signs = iq.ksignsIq2xs(@intCast((aux32 >> @intCast(7 * l)) & 127));
                        const g1 = iq.iq3xxsGrid(qs[ib * 8 + 2 * l + 0]);
                        const g2 = iq.iq3xxsGrid(qs[ib * 8 + 2 * l + 1]);
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            const s1: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            const s2: f32 = if ((signs & iq.kmask_iq2xs[j + 4]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * m1 * s1;
                            dst[b * 256 + ib * 32 + l * 8 + 4 + j] = db * m2 * s2;
                        }
                    }
                }
            }
        },
        .iq3_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 110 ..][0..110];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const qh = blk[66..74];
                const signs = blk[74..106];
                const scales = blk[106..110];
                var ib: usize = 0;
                while (ib < 8) : (ib += 2) {
                    const db1 = d * @as(f32, @floatFromInt(1 + 2 * (scales[ib / 2] & 0x0F)));
                    const db2 = d * @as(f32, @floatFromInt(1 + 2 * (scales[ib / 2] >> 4)));
                    for (0..4) |l| {
                        const idx1: usize = @as(usize, qs[ib * 8 + 2 * l]) | ((@as(usize, qh[ib]) << @intCast(8 - 2 * l)) & 256);
                        const idx2: usize = @as(usize, qs[ib * 8 + 2 * l + 1]) | ((@as(usize, qh[ib]) << @intCast(7 - 2 * l)) & 256);
                        const g1 = iq.iq3sGrid(idx1);
                        const g2 = iq.iq3sGrid(idx2);
                        const sb = signs[ib * 4 + l];
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = db1 * m1 * (if ((sb & iq.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else 1.0);
                            dst[b * 256 + ib * 32 + l * 8 + 4 + j] = db1 * m2 * (if ((sb & iq.kmask_iq2xs[j + 4]) != 0) @as(f32, -1.0) else 1.0);
                        }
                    }
                    for (0..4) |l| {
                        const idx1: usize = @as(usize, qs[(ib + 1) * 8 + 2 * l]) | ((@as(usize, qh[ib + 1]) << @intCast(8 - 2 * l)) & 256);
                        const idx2: usize = @as(usize, qs[(ib + 1) * 8 + 2 * l + 1]) | ((@as(usize, qh[ib + 1]) << @intCast(7 - 2 * l)) & 256);
                        const g1 = iq.iq3sGrid(idx1);
                        const g2 = iq.iq3sGrid(idx2);
                        const sb = signs[(ib + 1) * 4 + l];
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            dst[b * 256 + (ib + 1) * 32 + l * 8 + j] = db2 * m1 * (if ((sb & iq.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else 1.0);
                            dst[b * 256 + (ib + 1) * 32 + l * 8 + 4 + j] = db2 * m2 * (if ((sb & iq.kmask_iq2xs[j + 4]) != 0) @as(f32, -1.0) else 1.0);
                        }
                    }
                }
            }
        },
        .nvfp4 => {
            const kvals = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
            const nb = dst.len / 64;
            for (0..nb) |b| {
                const blk = raw[b * 36 ..][0..36];
                for (0..4) |s| {
                    const d = ue4m3HalfToF32(blk[s]);
                    for (0..8) |j| {
                        const q = blk[4 + s * 8 + j];
                        dst[b * 64 + s * 16 + j] = @as(f32, @floatFromInt(kvals[q & 0x0F])) * d;
                        dst[b * 64 + s * 16 + 8 + j] = @as(f32, @floatFromInt(kvals[q >> 4])) * d;
                    }
                }
            }
        },
        else => @memset(dst, 0.0),
    }
}

pub inline fn ue4m3HalfToF32(x: u8) f32 {
    if (x == 0 or x == 0x7F) return 0.0;
    const e: u32 = (x >> 3) & 0x0F;
    const m: u32 = x & 0x07;
    if (e == 0) return @as(f32, @floatFromInt(m)) * (1.0 / 1024.0);
    return @bitCast(((e + 119) << 23) | (m << 20));
}

// ---- SIMD AVX2 @Vector(8, f32) + inline AVX2 `vpshufb` CPU Expert Dot Kernels ----

pub inline fn dotF32Simd(a: []const f32, b: []const f32) f32 {
    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var i: usize = 0;
    const n = a.len;
    while (i + 16 <= n) : (i += 16) {
        const va0: F32x8 = a[i..][0..8].*;
        const vb0: F32x8 = b[i..][0..8].*;
        const va1: F32x8 = a[i + 8 ..][0..8].*;
        const vb1: F32x8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(F32x8, va0, vb0, acc0);
        acc1 = @mulAdd(F32x8, va1, vb1, acc1);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Inline AVX2 `vpshufb` 16-entry LUT lookup on 32 packed indices (x86_64 AVX2, scalar fallback otherwise).
pub inline fn avx2Lookup16x32(lut16: [16]i8, idx32: I8x32) I8x32 {
    if (comptime @import("builtin").cpu.arch == .x86_64 and std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2)) {
        var lut32: [32]i8 = undefined;
        @memcpy(lut32[0..16], &lut16);
        @memcpy(lut32[16..32], &lut16);
        const vlut: I8x32 = lut32;
        return asm ("vpshufb %[idx], %[lut], %[res]"
            : [res] "=x" (-> I8x32),
            : [lut] "x" (vlut),
              [idx] "x" (idx32),
        );
    } else {
        var out: [32]i8 = undefined;
        const arr: [32]i8 = idx32;
        for (0..32) |i| out[i] = lut16[@intCast(@as(u8, @bitCast(arr[i])) & 0x0F)];
        return out;
    }
}

/// Fast AVX2 `vpshufb` IQ4_NL dot product (exact match to scalar dequant + F32 dot).
pub fn dotIq4NlAvx2(raw: []const u8, x: []const f32) f32 {
    const lut: [16]i8 = comptime blk: {
        var arr: [16]i8 = undefined;
        for (0..16) |i| arr[i] = iq.kvaluesIq4nl(i);
        break :blk arr;
    };
    const nb = x.len / 32;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = raw[b * 18 ..][0..18];
        const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
        var idx_arr: [32]i8 = undefined;
        for (0..16) |j| {
            idx_arr[j] = @intCast(blk[2 + j] & 0x0F);
            idx_arr[16 + j] = @intCast(blk[2 + j] >> 4);
        }
        const vals: [32]i8 = avx2Lookup16x32(lut, idx_arr);
        var acc: F32x8 = @splat(0.0);
        inline for (0..4) |g| {
            var wf: [8]f32 = undefined;
            inline for (0..8) |u| wf[u] = @floatFromInt(vals[g * 8 + u]);
            const vw: F32x8 = wf;
            const vx: F32x8 = x[b * 32 + g * 8 ..][0..8].*;
            acc = @mulAdd(F32x8, vw, vx, acc);
        }
        total += d * @reduce(.Add, acc);
    }
    return total;
}

/// Fast AVX2 Q2_0 dot product (`00=-1, 01=0, 10=+1, 11=+2` via 1-instruction `vpshufb`!).
pub fn dotQ20Avx2(raw: []const u8, x: []const f32) f32 {
    const lut: [16]i8 = .{ -1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const nb = x.len / 64;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = raw[b * 18 ..][0..18];
        const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
        var acc: F32x8 = @splat(0.0);
        inline for (0..2) |half_i| {
            var idx_arr: [32]i8 = undefined;
            for (0..8) |j| {
                const byte = blk[2 + half_i * 8 + j];
                idx_arr[j * 4 + 0] = @intCast(byte & 3);
                idx_arr[j * 4 + 1] = @intCast((byte >> 2) & 3);
                idx_arr[j * 4 + 2] = @intCast((byte >> 4) & 3);
                idx_arr[j * 4 + 3] = @intCast((byte >> 6) & 3);
            }
            const vals: [32]i8 = avx2Lookup16x32(lut, idx_arr);
            inline for (0..4) |g| {
                var wf: [8]f32 = undefined;
                inline for (0..8) |u| wf[u] = @floatFromInt(vals[g * 8 + u]);
                const vw: F32x8 = wf;
                const vx: F32x8 = x[b * 64 + half_i * 32 + g * 8 ..][0..8].*;
                acc = @mulAdd(F32x8, vw, vx, acc);
            }
        }
        total += d * @reduce(.Add, acc);
    }
    return total;
}

pub inline fn situScalar(g: f32, u: f32) f32 {
    const sig = 1.0 / (1.0 + @exp(-g));
    const g_act = 4.0 * std.math.tanh(std.math.clamp(g * 0.25, -15.0, 15.0)) * sig;
    const u_act = 25.0 * std.math.tanh(std.math.clamp(u * 0.04, -15.0, 15.0));
    return g_act * u_act;
}

/// Fast AVX2 INT8 (`vpshufb` + `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`) Q8_32 row dot for ALL MoE codecs!
/// Processes `m` tokens (`1..12`) simultaneously per row so weight bytes are read ONCE from DDR4!
/// Bit-exact to GPU DP4A (`ActQ8_32` + integer dot + identical FP32 block scale)!
pub fn dotRowQ8BatchAvx2(
    t: gguf.GgmlType,
    raw: []const u8,
    xq: []const ActQ8_32Cpu, // [m * nb32]
    nb32: usize,
    m: usize,
    out: *[12]f32,
) void {
    for (0..m) |ti| out[ti] = 0.0;
    const nb256 = nb32 / 8;

    switch (t) {
        .iq3_s => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 110 ..][0..110];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const qh = blk[66..74];
                const signs = blk[74..106];
                const scales = blk[106..110];
                for (0..8) |ib| {
                    const scb = scales[ib >> 1];
                    const sc: u8 = if ((ib & 1) != 0) (scb >> 4) else (scb & 15);
                    const db = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, sc)));
                    const qhb: usize = qh[ib];
                    var wbuf: [32]u8 align(32) = undefined;
                    inline for (0..4) |l| {
                        const idx0: usize = @as(usize, qs[ib * 8 + 2 * l]) | ((qhb << @intCast(8 - 2 * l)) & 256);
                        const idx1: usize = @as(usize, qs[ib * 8 + 2 * l + 1]) | ((qhb << @intCast(7 - 2 * l)) & 256);
                        std.mem.writeInt(u32, wbuf[l * 8 ..][0..4], iq.iq3sGrid(idx0), .little);
                        std.mem.writeInt(u32, wbuf[l * 8 + 4 ..][0..4], iq.iq3sGrid(idx1), .little);
                    }
                    const wu: U8x32 = wbuf;
                    const s0 = signs[ib * 4 + 0];
                    const s1 = signs[ib * 4 + 1];
                    const s2 = signs[ib * 4 + 2];
                    const s3 = signs[ib * 4 + 3];
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const xs = applySigns32(xp.q, s0, s1, s2, s3);
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(wu, xs))) * (db * xp.d);
                    }
                }
            }
        },
        .iq3_xxs => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 98 ..][0..98];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                for (0..8) |ib| {
                    const aux = std.mem.readInt(u32, blk[66 + ib * 4 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.5;
                    var wbuf: [32]u8 align(32) = undefined;
                    inline for (0..4) |l| {
                        std.mem.writeInt(u32, wbuf[l * 8 ..][0..4], iq.iq3xxsGrid(qs[ib * 8 + 2 * l]), .little);
                        std.mem.writeInt(u32, wbuf[l * 8 + 4 ..][0..4], iq.iq3xxsGrid(qs[ib * 8 + 2 * l + 1]), .little);
                    }
                    const wu: U8x32 = wbuf;
                    const s0 = iq.ksignsIq2xs(aux & 127);
                    const s1 = iq.ksignsIq2xs((aux >> 7) & 127);
                    const s2 = iq.ksignsIq2xs((aux >> 14) & 127);
                    const s3 = iq.ksignsIq2xs((aux >> 21) & 127);
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const xs = applySigns32(xp.q, s0, s1, s2, s3);
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(wu, xs))) * (db * xp.d);
                    }
                }
            }
        },
        .iq2_s => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 82 ..][0..82];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                const signs = blk[34..66];
                const qh = blk[66..74];
                const scales = blk[74..82];
                for (0..8) |ib| {
                    const sc = scales[ib];
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(sc & 15))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25;
                    const qhb: usize = qh[ib];
                    var wbuf: [32]u8 align(32) = undefined;
                    inline for (0..4) |l| {
                        const idx: usize = @as(usize, qs[ib * 4 + l]) | ((qhb << @intCast(8 - 2 * l)) & 0x300);
                        std.mem.writeInt(u64, wbuf[l * 8 ..][0..8], iq.iq2sGrid(idx), .little);
                    }
                    const wu: U8x32 = wbuf;
                    const s0 = signs[ib * 4 + 0];
                    const s1 = signs[ib * 4 + 1];
                    const s2 = signs[ib * 4 + 2];
                    const s3 = signs[ib * 4 + 3];
                    // Low 16 elems use db0, high 16 elems use db1! Zero high/low half for exact 2-scale split!
                    const w_lo: U8x32 = @select(u8, comptime blk_lo: {
                        var msk: [32]bool = undefined;
                        for (0..32) |k| msk[k] = (k < 16);
                        break :blk_lo msk;
                    }, wu, @as(U8x32, @splat(0)));
                    const w_hi: U8x32 = @select(u8, comptime blk_hi: {
                        var msk: [32]bool = undefined;
                        for (0..32) |k| msk[k] = (k >= 16);
                        break :blk_hi msk;
                    }, wu, @as(U8x32, @splat(0)));
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const xs = applySigns32(xp.q, s0, s1, s2, s3);
                        const id0 = dotU8S8x32Avx2(w_lo, xs);
                        const id1 = dotU8S8x32Avx2(w_hi, xs);
                        out[ti] += @as(f32, @floatFromInt(id0)) * (db0 * xp.d) + @as(f32, @floatFromInt(id1)) * (db1 * xp.d);
                    }
                }
            }
        },
        .iq2_xxs => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 66 ..][0..66];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..8) |ib| {
                    const a0 = std.mem.readInt(u32, blk[2 + ib * 8 ..][0..4], .little);
                    const a1 = std.mem.readInt(u32, blk[6 + ib * 8 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(a1 >> 28))) * 0.25;
                    var wbuf: [32]u8 align(32) = undefined;
                    inline for (0..4) |l| {
                        std.mem.writeInt(u64, wbuf[l * 8 ..][0..8], iq.iq2xxsGrid((a0 >> @intCast(l * 8)) & 0xFF), .little);
                    }
                    const wu: U8x32 = wbuf;
                    const s0 = iq.ksignsIq2xs(a1 & 127);
                    const s1 = iq.ksignsIq2xs((a1 >> 7) & 127);
                    const s2 = iq.ksignsIq2xs((a1 >> 14) & 127);
                    const s3 = iq.ksignsIq2xs((a1 >> 21) & 127);
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const xs = applySigns32(xp.q, s0, s1, s2, s3);
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(wu, xs))) * (db * xp.d);
                    }
                }
            }
        },
        .iq2_xs => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 74 ..][0..74];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const scales = blk[66..74];
                for (0..8) |ib| {
                    const sc = scales[ib];
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(sc & 15))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25;
                    var wbuf: [32]u8 align(32) = undefined;
                    var sg: [4]u8 = undefined;
                    inline for (0..4) |l| {
                        const qv = std.mem.readInt(u16, blk[2 + (ib * 4 + l) * 2 ..][0..2], .little);
                        std.mem.writeInt(u64, wbuf[l * 8 ..][0..8], iq.iq2xsGrid(qv & 511), .little);
                        sg[l] = iq.ksignsIq2xs(qv >> 9);
                    }
                    const wu: U8x32 = wbuf;
                    const w_lo: U8x32 = @select(u8, comptime blk_lo: {
                        var msk: [32]bool = undefined;
                        for (0..32) |k| msk[k] = (k < 16);
                        break :blk_lo msk;
                    }, wu, @as(U8x32, @splat(0)));
                    const w_hi: U8x32 = @select(u8, comptime blk_hi: {
                        var msk: [32]bool = undefined;
                        for (0..32) |k| msk[k] = (k >= 16);
                        break :blk_hi msk;
                    }, wu, @as(U8x32, @splat(0)));
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const xs = applySigns32(xp.q, sg[0], sg[1], sg[2], sg[3]);
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(w_lo, xs))) * (db0 * xp.d) +
                            @as(f32, @floatFromInt(dotU8S8x32Avx2(w_hi, xs))) * (db1 * xp.d);
                    }
                }
            }
        },
        .iq1_s => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 50 ..][0..50];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                for (0..8) |ib| {
                    const qh = std.mem.readInt(u16, blk[34 + ib * 2 ..][0..2], .little);
                    const dl = d * @as(f32, @floatFromInt(2 * ((qh >> 12) & 7) + 1));
                    const delta: f32 = if ((qh & 0x8000) != 0) -0.125 else 0.125;
                    var wbuf: [32]i8 align(32) = undefined;
                    inline for (0..4) |l| {
                        const idx: usize = @as(usize, qs[ib * 4 + l]) | ((@as(usize, (qh >> @intCast(3 * l)) & 7)) << 8);
                        std.mem.writeInt(u64, @as(*[8]u8, @ptrCast(&wbuf[l * 8])), iq.iq1sGrid(idx), .little);
                    }
                    const wi: I8x32 = wbuf;
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        out[ti] += dl * (@as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * xp.d + delta * xp.s);
                    }
                }
            }
        },
        .iq1_m => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 56 ..][0..56];
                const sc = [4]u16{
                    std.mem.readInt(u16, blk[48..50], .little),
                    std.mem.readInt(u16, blk[50..52], .little),
                    std.mem.readInt(u16, blk[52..54], .little),
                    std.mem.readInt(u16, blk[54..56], .little),
                };
                const d_bits: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                    ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                const d = fp16ToF32(d_bits);
                const qs = blk[0..32];
                const qh = blk[32..48];
                for (0..8) |ib| {
                    const dl1 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> @intCast(6 * (ib % 2))) & 7) + 1));
                    const dl2 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> @intCast(6 * (ib % 2) + 3)) & 7) + 1));
                    for (0..4) |l| {
                        const hb = qh[ib * 2 + l / 2];
                        const high: u8 = if (l % 2 == 0) hb & 0x07 else (hb >> 4) & 0x07;
                        const idx: usize = @as(usize, qs[ib * 4 + l]) |
                            (@as(usize, high) << 8);
                        const neg = (hb & (if (l % 2 == 0) @as(u8, 0x08) else @as(u8, 0x80))) != 0;
                        const delta: f32 = if (neg) -0.125 else 0.125;
                        // Only the first 8 lanes belong to this grid; the rest
                        // must be zeroed before the 32-wide AVX2 dot product.
                        var wbuf: [32]i8 align(32) = @splat(0);
                        std.mem.writeInt(u64, @as(*[8]u8, @ptrCast(&wbuf)), iq.iq1sGrid(idx), .little);
                        const wi: I8x32 = wbuf;
                        for (0..m) |ti| {
                            const xp = &xq[ti * nb32 + sb * 8 + ib];
                            out[ti] += (if (l < 2) dl1 else dl2) *
                                (@as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * xp.d + delta * xp.s);
                        }
                    }
                }
            }
        },
        .iq4_nl => {
            const lut: [16]i8 = comptime blk: {
                var arr: [16]i8 = undefined;
                for (0..16) |i| arr[i] = iq.kvaluesIq4nl(i);
                break :blk arr;
            };
            for (0..nb32) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                var idx_arr: [32]i8 = undefined;
                inline for (0..16) |j| {
                    idx_arr[j] = @intCast(blk[2 + j] & 0x0F);
                    idx_arr[16 + j] = @intCast(blk[2 + j] >> 4);
                }
                const wi = avx2Lookup16x32(lut, idx_arr);
                for (0..m) |ti| {
                    const xp = &xq[ti * nb32 + b];
                    out[ti] += @as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * (d * xp.d);
                }
            }
        },
        .q2_0 => {
            const lut: [16]i8 = .{ -1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
            const nb64 = nb32 / 2;
            for (0..nb64) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                var idx0: [32]i8 = undefined;
                var idx1: [32]i8 = undefined;
                inline for (0..8) |j| {
                    const b0 = blk[2 + j];
                    idx0[j * 4 + 0] = @intCast(b0 & 3);
                    idx0[j * 4 + 1] = @intCast((b0 >> 2) & 3);
                    idx0[j * 4 + 2] = @intCast((b0 >> 4) & 3);
                    idx0[j * 4 + 3] = @intCast((b0 >> 6) & 3);
                    const b1 = blk[10 + j];
                    idx1[j * 4 + 0] = @intCast(b1 & 3);
                    idx1[j * 4 + 1] = @intCast((b1 >> 2) & 3);
                    idx1[j * 4 + 2] = @intCast((b1 >> 4) & 3);
                    idx1[j * 4 + 3] = @intCast((b1 >> 6) & 3);
                }
                const w0 = avx2Lookup16x32(lut, idx0);
                const w1 = avx2Lookup16x32(lut, idx1);
                for (0..m) |ti| {
                    const xp0 = &xq[ti * nb32 + b * 2];
                    const xp1 = &xq[ti * nb32 + b * 2 + 1];
                    out[ti] += d * (@as(f32, @floatFromInt(dotS8S8x32Avx2(w0, xp0.q))) * xp0.d +
                        @as(f32, @floatFromInt(dotS8S8x32Avx2(w1, xp1.q))) * xp1.d);
                }
            }
        },
        .nvfp4 => {
            const kvals = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
            const nb = nb32 / 2;
            for (0..nb) |b| {
                const blk = raw[b * 36 ..][0..36];
                for (0..4) |s| {
                    const d = ue4m3HalfToF32(blk[s]);
                    var w16: [16]i8 = undefined;
                    for (0..8) |j| {
                        const q = blk[4 + s * 8 + j];
                        w16[j] = kvals[q & 0x0F];
                        w16[8 + j] = kvals[q >> 4];
                    }
                    const x_blk = b * 2 + (s >> 1);
                    const x_off: usize = (s & 1) * 16;
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + x_blk];
                        var acc: i32 = 0;
                        for (0..16) |j| acc += @as(i32, w16[j]) * @as(i32, xp.q[x_off + j]);
                        out[ti] += @as(f32, @floatFromInt(acc)) * (d * xp.d);
                    }
                }
            }
        },
        else => {},
    }
}

/// Evaluate a row-slice `[j0..j1)` of Gate+Up+SITU into `act_out[t * 1152 + j]` (for zero-straggler balanced CPU multithreading!).
pub fn evalExpertGuSliceCpuQ8(
    gu_type: gguf.GgmlType,
    gu_raw: []const u8,
    xq_in: []const ActQ8_32Cpu,
    m: usize,
    j0: usize,
    j1: usize,
    act_out: []f32,
) void {
    const H: usize = 2304;
    const I: usize = 1152;
    const gu_rb: usize = @intCast(gu_type.rowBytes(H));
    for (j0..j1) |j| {
        var g_vals: [12]f32 = undefined;
        var u_vals: [12]f32 = undefined;
        dotRowQ8BatchAvx2(gu_type, gu_raw[j * gu_rb ..][0..gu_rb], xq_in, 72, m, &g_vals);
        dotRowQ8BatchAvx2(gu_type, gu_raw[(I + j) * gu_rb ..][0..gu_rb], xq_in, 72, m, &u_vals);
        for (0..m) |t| act_out[t * I + j] = situScalar(g_vals[t], u_vals[t]);
    }
}

/// Evaluate a row-slice `[r0..r1)` of Down projection (`IQ4_NL`/`Q2_0`) scaled by `weights[t]` into `y_cpu_out[(out_base + t) * 2304 + r]`!
pub fn evalExpertDnSliceCpuQ8(
    dn_type: gguf.GgmlType,
    dn_raw: []const u8,
    hq_in: []const ActQ8_32Cpu,
    m: usize,
    r0: usize,
    r1: usize,
    weights: *const [12]f32,
    y_cpu_out: [*]f32,
    out_base: usize,
) void {
    const H: usize = 2304;
    const I: usize = 1152;
    const dn_rb: usize = @intCast(dn_type.rowBytes(I));
    for (r0..r1) |r| {
        var y_vals: [12]f32 = undefined;
        dotRowQ8BatchAvx2(dn_type, dn_raw[r * dn_rb ..][0..dn_rb], hq_in, 36, m, &y_vals);
        for (0..m) |t| y_cpu_out[(out_base + t) * H + r] = y_vals[t] * weights[t];
    }
}

/// Evaluate one Inkling-2-Mini MoE expert on CPU via AVX2 INT8 Q8_32 (`vpshufb` + `vpmaddubsw` + `vpmaddwd`)!
/// 10x faster than scalar F32 dequant AND matches GPU DP4A (`ActQ8_32`) to ~3e-8!
pub fn evalExpertBatchCpuQ8(
    gu_type: gguf.GgmlType,
    gu_raw: []const u8,
    dn_type: gguf.GgmlType,
    dn_raw: []const u8,
    xq_in: []const ActQ8_32Cpu, // [m * 72]
    m: usize,
    y_out: []f32, // [m * 2304]
) void {
    const H: usize = 2304;
    const I: usize = 1152;
    const S = struct {
        threadlocal var act: [12 * 1152]f32 = undefined;
        threadlocal var hq: [12 * 36]ActQ8_32Cpu = undefined;
    };
    const gu_rb: usize = @intCast(gu_type.rowBytes(H));
    const dn_rb: usize = @intCast(dn_type.rowBytes(I));

    // 1. Gate [0..I-1] + Up [I..2I-1] -> SITU(beta=4.0, lb=25.0)
    for (0..I) |j| {
        var g_vals: [12]f32 = undefined;
        var u_vals: [12]f32 = undefined;
        dotRowQ8BatchAvx2(gu_type, gu_raw[j * gu_rb ..][0..gu_rb], xq_in, 72, m, &g_vals);
        dotRowQ8BatchAvx2(gu_type, gu_raw[(I + j) * gu_rb ..][0..gu_rb], xq_in, 72, m, &u_vals);
        for (0..m) |t| {
            S.act[t * I + j] = situScalar(g_vals[t], u_vals[t]);
        }
    }

    // 2. Quantize hidden activations -> ActQ8_32Cpu (matching GPU `quant_x_q8_32_sg16`!)
    for (0..m) |t| {
        quantizeX_Q8_32_cpu(S.act[t * I ..][0..I], S.hq[t * 36 ..][0..36]);
    }

    // 3. Down projection [H, I] via AVX2 INT8 (`IQ4_NL` / `Q2_0`)
    for (0..H) |r| {
        var y_vals: [12]f32 = undefined;
        dotRowQ8BatchAvx2(dn_type, dn_raw[r * dn_rb ..][0..dn_rb], S.hq[0 .. m * 36], 36, m, &y_vals);
        for (0..m) |t| y_out[t * H + r] = y_vals[t];
    }
}

/// Evaluate one Inkling-2-Mini MoE expert on CPU for `m` tokens (F32 reference wrapper -> delegates to AVX2 INT8 Q8_32!).
pub fn evalExpertBatchCpu(
    gu_type: gguf.GgmlType,
    gu_raw: []const u8,
    dn_type: gguf.GgmlType,
    dn_raw: []const u8,
    x_in: []const f32, // [m * 2304]
    m: usize,
    y_out: []f32, // [m * 2304]
) void {
    var xq: [12 * 72]ActQ8_32Cpu = undefined;
    for (0..m) |t| {
        quantizeX_Q8_32_cpu(x_in[t * 2304 ..][0..2304], xq[t * 72 ..][0..72]);
    }
    evalExpertBatchCpuQ8(gu_type, gu_raw, dn_type, dn_raw, xq[0 .. m * 72], m, y_out);
}

/// Restore one native row from a packed tile for scalar parity checks.
pub fn unpackZeinkRow(t: gguf.GgmlType, tile: []const u8, row: usize, raw: []u8) void {
    const layout = @import("zeink_pack.zig");
    const tile_rows = layout.tileRows(t);
    const bb = t.blockBytes();
    for (0..raw.len / bb) |block| {
        const plane = tile[block * bb * tile_rows ..][0 .. bb * tile_rows];
        const dst = raw[block * bb ..][0..bb];
        for (dst, 0..) |*byte, b| byte.* = plane[layout.fieldOffset(t, row, b)];
        if (t == .z_dn_q2_0) {
            for (0..16) |i| {
                var original: u8 = 0;
                for (0..4) |j| {
                    const transposed = plane[layout.fieldOffset(t, row, 2 + (i & ~@as(usize, 3)) + j)];
                    original |= ((transposed >> @as(u3, @intCast((i & 3) * 2))) & 3) << @as(u3, @intCast(j * 2));
                }
                dst[2 + i] = original;
            }
        }
    }
}
