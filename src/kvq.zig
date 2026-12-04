//! KVQ: metric-weighted two-tier KV cache codec for Inkling-2-Mini.
//!
//! This is a native Zig port of the algorithm in JetBrains Hardware's
//! `--kvq` (llama.cpp branch `inkling2-mini-500k`, docs/development/
//! kvq-algorithm.md, src/llama-kvq-{codec,pack,fit}.cpp).
//!
//! Original work: Copyright (c) 2026 JetBrains Hardware, Stanislav Erokhin
//! and Vladimir Sotnikov, MIT License. The transform, water-filling and
//! packing rules below follow their implementation exactly; the eigen
//! solver is the EISPACK tred2/tql2 reduction they also use.
//!
//! Layout of a Global KV row for one (layer, kv head):
//!   K: 2 bits/component -> 8 u32 words (D = 128)
//!   V: 1 bit/component  -> 4 u32 words, plus one f16 gain word only when
//!      the model does not RMS-normalize V (Inkling-2-Mini does, so no gain).
//! Per 8,192-row chunk each (layer, head, K|V) gets one table:
//!   mu[D], fwd[D*D], inv[D*D], sigma[D], step[D], bits[D]
//! and the device table slot is `int8 inv[D*D]` scaled per component followed
//! by `aux = [step*scale (D), mu (D), bits (D)]` floats.

const std = @import("std");
const builtin = @import("builtin");

/// Rows per fitted chunk (JetBrains default `--kvq-chunk`).
pub const chunk_rows: usize = 8192;
/// Inkling-2-Mini head dimension and KV heads (`mdl.HD`, `mdl.NKV`).
pub const D: usize = 128;
pub const G: usize = 8;
pub const n_rep: usize = 3;
pub const bits_k: u8 = 2;
pub const bits_v: u8 = 1;
/// The first rows are always kept exact ("attention sinks").
pub const n_sink: usize = 4;

/// MSE-optimal uniform mid-rise step for a unit-variance Gaussian, by bits
/// (Max 1960). Same table as the JetBrains codec.
pub const gauss_step = [9]f32{ 0.0, 1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308 };

pub const table_slot_bytes: usize = D * D + 3 * D * @sizeOf(f32);

pub const Table = struct {
    is_v: bool = false,
    mu: [D]f32 = @splat(0),
    /// y[c] = sum_i (x[i] - mu[i]) * fwd[i*D + c]
    fwd: [D * D]f32 = @splat(0),
    /// x[i] = sum_c y[c] * inv[c*D + i] + mu[i]
    inv: [D * D]f32 = @splat(0),
    sigma: [D]f32 = @splat(0),
    step: [D]f32 = @splat(0),
    bits: [D]u8 = @splat(0),
    gain_den: f32 = 0,
};

// ---------------------------------------------------------------------------
// Linear algebra: symmetric eigen decomposition (EISPACK tred2 + tql2)
// ---------------------------------------------------------------------------

/// Eigenvalues ascending in `w`, eigenvectors as columns of `a`.
/// `a` is row-major and symmetric on input; `w.len == n`.
pub fn eigh(n: usize, a: []f64, w: []f64) bool {
    if (n == 0 or a.len != n * n or w.len != n) return false;
    var d = w[0..n];
    const e = std.heap.page_allocator.alloc(f64, n) catch return false;
    defer std.heap.page_allocator.free(e);
    @memset(e, 0);

    // tred2: Householder reduction to tridiagonal form, accumulating Q.
    for (0..n) |i| d[i] = a[(n - 1) * n + i];
    var ii: usize = n;
    while (ii > 1) {
        ii -= 1;
        const l = ii - 1;
        var scale: f64 = 0;
        var h: f64 = 0;
        for (0..l + 1) |k| scale += @abs(d[k]);
        if (scale == 0) {
            e[ii] = d[l];
            for (0..l + 1) |j| {
                d[j] = a[l * n + j];
                a[ii * n + j] = 0;
                a[j * n + ii] = 0;
            }
        } else {
            for (0..l + 1) |k| {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            var f = d[l];
            var g = @sqrt(h);
            if (f > 0) g = -g;
            e[ii] = scale * g;
            h -= f * g;
            d[l] = f - g;

            for (0..l + 1) |j| e[j] = 0;
            for (0..l + 1) |j| {
                f = d[j];
                a[j * n + ii] = f;
                g = e[j] + a[j * n + j] * f;
                var k = j + 1;
                while (k <= l) : (k += 1) {
                    g += a[k * n + j] * d[k];
                    e[k] += a[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0;
            for (0..l + 1) |j| {
                e[j] /= h;
                f += e[j] * d[j];
            }
            const hh = f / (h + h);
            for (0..l + 1) |j| e[j] -= hh * d[j];
            for (0..l + 1) |j| {
                f = d[j];
                g = e[j];
                var k = j;
                while (k <= l) : (k += 1) {
                    a[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = a[l * n + j];
                a[ii * n + j] = 0;
            }
        }
        d[ii] = h;
    }

    // Accumulate the transformations.
    if (n > 1) {
        for (0..n - 1) |i| {
            a[(n - 1) * n + i] = a[i * n + i];
            a[i * n + i] = 1;
            const h = d[i + 1];
            if (h != 0) {
                for (0..i + 1) |k| d[k] = a[k * n + i + 1] / h;
                for (0..i + 1) |j| {
                    var g: f64 = 0;
                    for (0..i + 1) |k| g += a[k * n + i + 1] * a[k * n + j];
                    for (0..i + 1) |k| a[k * n + j] -= g * d[k];
                }
            }
            for (0..i + 1) |k| a[k * n + i + 1] = 0;
        }
        for (0..n) |j| {
            d[j] = a[(n - 1) * n + j];
            a[(n - 1) * n + j] = 0;
        }
        a[(n - 1) * n + (n - 1)] = 1;
        e[0] = 0;
    } else {
        d[0] = a[0];
        a[0] = 1;
    }

    // tql2: implicit QL with Wilkinson shifts.
    var i: usize = 1;
    while (i < n) : (i += 1) e[i - 1] = e[i];
    e[n - 1] = 0;

    var f: f64 = 0;
    var tst1: f64 = 0;
    const eps = std.math.floatEps(f64);
    for (0..n) |l| {
        tst1 = @max(tst1, @abs(d[l]) + @abs(e[l]));
        var m = l;
        while (m < n - 1 and @abs(e[m]) > eps * tst1) m += 1;
        if (m > l) {
            var iter: usize = 0;
            while (true) {
                iter += 1;
                if (iter > 100) return false;
                var g = d[l];
                var p = (d[l + 1] - g) / (2 * e[l]);
                var r = std.math.hypot(p, 1);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const dl1 = d[l + 1];
                var h = g - d[l];
                for (l + 2..n) |k| d[k] -= h;
                f += h;

                p = d[m];
                var c: f64 = 1;
                var c2: f64 = 1;
                var c3: f64 = 1;
                const el1 = e[l + 1];
                var s: f64 = 0;
                var s2: f64 = 0;
                var k = m;
                while (k > l) {
                    k -= 1;
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[k];
                    h = c * p;
                    r = std.math.hypot(p, e[k]);
                    e[k + 1] = s * r;
                    s = e[k] / r;
                    c = p / r;
                    p = c * d[k] - s * g;
                    d[k + 1] = h + s * (c * g + s * d[k]);
                    for (0..n) |row| {
                        const hh = a[row * n + k + 1];
                        a[row * n + k + 1] = s * a[row * n + k] + c * hh;
                        a[row * n + k] = c * a[row * n + k] - s * hh;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if (@abs(e[l]) <= eps * tst1) break;
            }
        }
        d[l] += f;
        e[l] = 0;
    }

    // Ascending order, stable for equal eigenvalues; swap eigenvector columns.
    for (0..n - 1) |base| {
        var k = base;
        var p = d[base];
        for (base + 1..n) |j| {
            if (d[j] < p) {
                k = j;
                p = d[j];
            }
        }
        if (k != base) {
            d[k] = d[base];
            d[base] = p;
            for (0..n) |j| std.mem.swap(f64, &a[j * n + base], &a[j * n + k]);
        }
    }
    return true;
}

fn cholesky(n: usize, a: []f64) bool {
    for (0..n) |j| {
        var s = a[j * n + j];
        for (0..j) |k| s -= a[j * n + k] * a[j * n + k];
        if (!(s > 0)) return false;
        const ljj = @sqrt(s);
        a[j * n + j] = ljj;
        for (j + 1..n) |i| {
            var v = a[i * n + j];
            for (0..j) |k| v -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = v / ljj;
        }
        for (0..j) |i| a[i * n + j] = 0;
    }
    return true;
}

fn lowerInverse(n: usize, l: []const f64, r: []f64) void {
    @memset(r, 0);
    for (0..n) |j| {
        r[j * n + j] = 1 / l[j * n + j];
        for (j + 1..n) |i| {
            var s: f64 = 0;
            for (j..i) |k| s += l[i * n + k] * r[k * n + j];
            r[i * n + j] = -s / l[i * n + i];
        }
    }
}

// ---------------------------------------------------------------------------
// Bit allocation and the metric-weighted fit
// ---------------------------------------------------------------------------

/// Integer bits per component, sum == round(avg_bits * n), each in [0, max_bits].
/// Reverse water-filling on log2(var), exactly as llama_kvq_alloc_bits.
pub fn allocBits(variance: []const f64, avg_bits: f32, max_bits: u8, out: []u8) void {
    const n = variance.len;
    std.debug.assert(out.len == n);
    @memset(out, 0);
    if (n == 0) return;

    const target: i64 = std.math.clamp(@as(i64, @intFromFloat(@round(@as(f64, avg_bits) * @as(f64, @floatFromInt(n))))), 0, @as(i64, @intCast(n * max_bits)));

    const ideal = std.heap.page_allocator.alloc(f64, n) catch return;
    defer std.heap.page_allocator.free(ideal);
    var lo: f64 = std.math.inf(f64);
    var hi: f64 = -std.math.inf(f64);
    for (0..n) |c| {
        ideal[c] = 0.5 * std.math.log2(@max(variance[c], 1e-30));
        lo = @min(lo, ideal[c]);
        hi = @max(hi, ideal[c]);
    }
    lo -= 20;
    hi += 20;

    var th: f64 = 0;
    for (0..60) |_| {
        th = (lo + hi) / 2;
        var sum: f64 = 0;
        for (0..n) |c| sum += std.math.clamp(ideal[c] - th, 0, @as(f64, @floatFromInt(max_bits)));
        if (sum > @as(f64, @floatFromInt(target))) lo = th else hi = th;
    }

    const b = std.heap.page_allocator.alloc(i32, n) catch return;
    defer std.heap.page_allocator.free(b);
    var sum: i64 = 0;
    for (0..n) |c| {
        ideal[c] -= th;
        b[c] = @intFromFloat(std.math.clamp(@round(ideal[c]), 0, @as(f64, @floatFromInt(max_bits))));
        sum += b[c];
    }

    // One bit per pass; ties go to the lowest index.
    while (sum != target) {
        var best: ?usize = null;
        for (0..n) |c| {
            const d = @as(f64, @floatFromInt(b[c])) - ideal[c];
            if (sum > target) {
                if (b[c] > 0 and (best == null or d > @as(f64, @floatFromInt(b[best.?])) - ideal[best.?])) best = c;
            } else {
                if (b[c] < max_bits and (best == null or d < @as(f64, @floatFromInt(b[best.?])) - ideal[best.?])) best = c;
            }
        }
        const c = best orelse break;
        if (sum > target) b[c] -= 1 else b[c] += 1;
        sum += if (sum > target) -1 else 1;
    }

    for (0..n) |c| out[c] = @intCast(b[c]);
}

/// The fit from row moments. `cov` is sum (x-mu)(x-mu)^T, `metric` is M.
/// Sets mu, fwd, inv, sigma, gain_den. bits/step are set by `fitBits`.
pub fn fitCov(t: *Table, mu: *const [D]f32, cov: *const [D * D]f64, n_tok: usize, metric: *const [D * D]f64, is_v: bool) !void {
    if (n_tok == 0) return error.NoRows;
    const n = D;
    const nn = n * n;
    const alloc = std.heap.page_allocator;

    var tr: f64 = 0;
    for (0..n) |i| tr += metric[i * n + i];

    const work = try alloc.alloc(f64, 5 * nn);
    defer alloc.free(work);
    const l = work[0..nn];
    const tmp = work[nn .. 2 * nn];
    const s = work[2 * nn .. 3 * nn];
    const linv = work[3 * nn .. 4 * nn];
    const acc = work[4 * nn .. 5 * nn];

    var chol = false;
    for ([_]f64{ 1e-6, 1e-4, 1e-2 }) |ridge| {
        @memcpy(l, metric);
        for (0..n) |i| l[i * n + i] += ridge * tr / @as(f64, @floatFromInt(n));
        if (cholesky(n, l)) {
            chol = true;
            break;
        }
    }
    if (!chol) return error.MetricNotPositiveDefinite;

    @memcpy(&t.mu, mu);
    t.is_v = is_v;

    // S = L^T (cov/n_tok) L
    @memset(tmp, 0);
    for (0..n) |i| {
        for (0..n) |k| {
            const v = cov[i * n + k] / @as(f64, @floatFromInt(n_tok));
            for (0..k + 1) |j| tmp[i * n + j] += v * l[k * n + j];
        }
    }
    @memset(s, 0);
    for (0..n) |k| {
        for (0..k + 1) |i| {
            const v = l[k * n + i];
            for (0..n) |j| s[i * n + j] += v * tmp[k * n + j];
        }
    }
    for (0..n) |i| {
        for (0..i) |j| {
            const v = 0.5 * (s[i * n + j] + s[j * n + i]);
            s[i * n + j] = v;
            s[j * n + i] = v;
        }
    }

    var lam: [D]f64 = undefined;
    if (!eigh(n, s, &lam)) return error.EigenFailed;

    lowerInverse(n, l, linv);
    @memset(acc, 0);
    for (0..n) |i| {
        @memset(acc, 0);
        for (0..i + 1) |k| {
            const v = l[i * n + k];
            for (0..n) |c| acc[c] += v * s[k * n + c];
        }
        for (0..n) |c| t.fwd[i * n + c] = @floatCast(acc[c]);
    }
    for (0..n) |c| {
        @memset(acc, 0);
        for (0..n) |k| {
            const v = s[k * n + c];
            for (0..k + 1) |j| acc[j] += v * linv[k * n + j];
        }
        for (0..n) |j| t.inv[c * n + j] = @floatCast(acc[j]);
    }

    var den: f64 = 0;
    for (0..n) |c| {
        t.sigma[c] = @floatCast(@sqrt(@max(lam[c], 1e-30)));
        den += @as(f64, t.sigma[c]) * @as(f64, t.sigma[c]);
    }
    t.gain_den = if (is_v) @floatCast(den) else 0;
}

/// bits (reverse water-filling of sigma^2) and step from sigma.
pub fn fitBits(t: *Table, avg_bits: f32) void {
    fitBitsCapped(t, avg_bits, 8);
}

fn fitBitsCapped(t: *Table, avg_bits: f32, max_bits: u8) void {
    var variance: [D]f64 = undefined;
    for (0..D) |c| {
        const s: f64 = t.sigma[c];
        variance[c] = s * s;
    }
    allocBits(&variance, avg_bits, max_bits, &t.bits);
    for (0..D) |c| t.step[c] = gauss_step[t.bits[c]] * t.sigma[c];
}

/// Mean and covariance of `n_rows` rows of `n` floats each, then fitCov/fitBits.
pub fn fitTable(t: *Table, x: []const f32, n_rows: usize, metric: *const [D * D]f64, avg_bits: f32, is_v: bool) !void {
    if (n_rows == 0 or x.len != n_rows * D) return error.NoRows;
    var mu: [D]f64 = @splat(0);
    for (0..n_rows) |r| {
        for (0..D) |i| mu[i] += x[r * D + i];
    }
    for (0..D) |i| mu[i] /= @as(f64, @floatFromInt(n_rows));

    var cov: [D * D]f64 = @splat(0);
    for (0..n_rows) |r| {
        var centered: [D]f64 = undefined;
        for (&centered, mu, x[r * D ..][0..D]) |*v, mean, value| v.* = @as(f64, value) - mean;
        for (0..D) |i| {
            const xi: @Vector(8, f64) = @splat(centered[i]);
            const begin = i / 8 * 8;
            var j = begin;
            while (j < D) : (j += 8) {
                const y: @Vector(8, f64) = centered[j..][0..8].*;
                const acc: @Vector(8, f64) = cov[i * D + j ..][0..8].*;
                cov[i * D + j ..][0..8].* = acc + xi * y;
            }
        }
    }
    for (0..D) |i| {
        for (0..i) |j| cov[i * D + j] = cov[j * D + i];
    }
    var mu32: [D]f32 = undefined;
    for (0..D) |i| mu32[i] = @floatCast(mu[i]);
    try fitCov(t, &mu32, &cov, n_rows, metric, is_v);
    fitBits(t, avg_bits);
}

// ---------------------------------------------------------------------------
// Encoding / decoding
// ---------------------------------------------------------------------------

/// Transform `x`, split the V gain, and quantize to `code` in
/// [-2^(b-1), 2^(b-1)-1] (0 for b == 0). `gain` receives the V row gain.
pub fn encodeRow(t: *const Table, x: *const [D]f32, code: *[D]i8, gain: ?*f32) void {
    var accumulators: [D / 8]@Vector(8, f32) = @splat(@splat(0));
    for (0..D) |i| {
        const centered: @Vector(8, f32) = @splat(x[i] - t.mu[i]);
        for (&accumulators, 0..) |*acc, block| {
            const coeff: @Vector(8, f32) = t.fwd[i * D + block * 8 ..][0..8].*;
            acc.* += centered * coeff;
        }
    }
    var y: [D]f32 = undefined;
    for (accumulators, 0..) |acc, block| y[block * 8 ..][0..8].* = acc;
    var g: f32 = 1;
    if (t.is_v and gain != null) {
        var ss: f64 = 0;
        for (0..D) |c| ss += @as(f64, y[c]) * @as(f64, y[c]);
        g = @floatCast(@sqrt(ss / t.gain_den) + 1e-8);
        for (0..D) |c| y[c] /= g;
    }
    if (gain) |gp| gp.* = g;
    for (0..D) |c| {
        const b = t.bits[c];
        if (b == 0) {
            code[c] = 0;
            continue;
        }
        const half = @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b - 1)));
        const q = @floor(y[c] / t.step[c]);
        code[c] = @intFromFloat(std.math.clamp(q, -half, half - 1));
    }
}

/// Inverse transform of `code` (and V gain).
pub fn decodeRow(t: *const Table, code: *const [D]i8, gain: f32, x: *[D]f32) void {
    var y: [D]f32 = undefined;
    const g = if (t.is_v) gain else 1;
    for (0..D) |c| y[c] = if (t.bits[c] != 0) (@as(f32, @floatFromInt(code[c])) + 0.5) * t.step[c] * g else 0;
    for (0..D) |i| {
        var acc: f32 = t.mu[i];
        for (0..D) |c| acc += y[c] * t.inv[c * D + i];
        x[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

/// Components in packed order: bits descending, ties by component.
pub fn packPerm(t: *const Table, out: *[D]u8) void {
    for (0..D) |i| out[i] = @intCast(i);
    // stable insertion sort by bits descending (D is tiny and this must be deterministic)
    var i: usize = 1;
    while (i < D) : (i += 1) {
        const v = out[i];
        var j = i;
        while (j > 0 and t.bits[out[j - 1]] < t.bits[v]) : (j -= 1) out[j] = out[j - 1];
        out[j] = v;
    }
}

pub fn packWords(t: *const Table) usize {
    var sum: usize = 0;
    for (0..D) |c| sum += t.bits[c];
    return (sum + 31) / 32;
}

pub const tile_rows = 16;
pub const part_rows = 1024;
pub const k_packet_capacity: usize = 36;
pub const v_packet_capacity: usize = 18;
pub const packet_slot_bytes = table_slot_bytes + @sizeOf(PacketLayout);

/// Coordinates stay in packTable's order. Each field records its starting bit
/// in a row of byte packets. Zero-width coordinates have no field.
pub const PacketLayout = extern struct {
    count: u32,
    field: [D]u16,

    pub fn init(t: *const Table) PacketLayout {
        var perm: [D]u8 = undefined;
        packPerm(t, &perm);
        var layout: PacketLayout = .{ .count = 0, .field = @splat(0) };
        var used: [D]u8 = @splat(0);
        for (perm, 0..) |c, pc| {
            const bits = t.bits[c];
            if (bits == 0) break;
            var b: usize = 0;
            while (used[b] + bits > 8) : (b += 1) {}
            layout.count = @max(layout.count, @as(u32, @intCast(b + 1)));
            layout.field[pc] = @intCast(b * 8 + used[b]);
            used[b] += bits;
        }
        return layout;
    }

    /// Keep the original water-filling allocation whenever it fits. Capping
    /// at two bits guarantees exact packing if the wider widths fragment.
    pub fn fit(t: *Table, is_value: bool) void {
        const capacity = if (is_value) v_packet_capacity else k_packet_capacity;
        const avg_bits: f32 = @floatFromInt(if (is_value) bits_v else bits_k);
        for ([_]u8{ 4, 2 }) |cap| {
            if (init(t).count <= capacity) return;
            fitBitsCapped(t, avg_bits, cap);
        }
        std.debug.assert(init(t).count <= capacity);
    }

    /// Transpose byte packets over sixteen consecutive token rows. The
    /// optional half-precision gain follows the V packets in every tile.
    pub fn pack(self: *const PacketLayout, t: *const Table, perm: *const [D]u8, code: *const [D]i8, gain: ?f32, rows: []u8, r: usize) void {
        const lane = r % tile_rows;
        const stride = self.count + 2 * @as(usize, @intFromBool(gain != null));
        const tile = rows[r / tile_rows * stride * tile_rows ..][0 .. stride * tile_rows];
        for (0..stride) |b| tile[b * tile_rows + lane] = 0;
        for (perm, 0..) |c, pc| {
            const bits = t.bits[c];
            if (bits == 0) break;
            const raw: u8 = @intCast(@as(i16, code[c]) + (@as(i16, 1) << @intCast(bits - 1)));
            const field = self.field[pc];
            tile[@as(usize, field / 8) * tile_rows + lane] |= raw << @as(u3, @truncate(field));
        }
        if (gain) |g| {
            const raw: u16 = @bitCast(@as(f16, @floatCast(g)));
            tile[self.count * tile_rows + lane] = @truncate(raw);
            tile[(self.count + 1) * tile_rows + lane] = @truncate(raw >> 8);
        }
    }
};

/// Pack one row: `words.len == packWords(t)` (K) or `+1` for a V gain word.
pub fn packRow(t: *const Table, code: *const [D]i8, gain: f32, words: []u32) void {
    const nw = packWords(t);
    std.debug.assert(words.len == nw + @intFromBool(t.is_v));
    @memset(words, 0);
    var perm: [D]u8 = undefined;
    packPerm(t, &perm);
    var o: usize = 0;
    for (0..D) |pc| {
        const c = perm[pc];
        const b = t.bits[c];
        if (b == 0) continue;
        const raw: i32 = @as(i32, code[c]) + (@as(i32, 1) << @intCast(b - 1));
        const u: u32 = @as(u32, @bitCast(raw)) & ((@as(u32, 1) << @intCast(b)) - 1);
        words[o / 32] |= u << @intCast(o % 32);
        if (o % 32 + b > 32) words[o / 32 + 1] |= u >> @intCast(32 - o % 32);
        o += b;
    }
    if (t.is_v) {
        const h: f16 = @floatCast(gain);
        words[nw] = @as(u16, @bitCast(h));
    }
}

/// Unpack one row. `gain` is read only for V.
pub fn unpackRow(t: *const Table, words: []const u32, code: *[D]i8, gain: ?*f32) void {
    const nw = packWords(t);
    var perm: [D]u8 = undefined;
    packPerm(t, &perm);
    var o: usize = 0;
    for (0..D) |pc| {
        const c = perm[pc];
        const b = t.bits[c];
        if (b == 0) {
            code[c] = 0;
            continue;
        }
        const lo = words[o / 32] >> @intCast(o % 32);
        const hi: u32 = if (o % 32 + b > 32) words[o / 32 + 1] << @intCast(32 - o % 32) else 0;
        const u = (lo | hi) & ((@as(u32, 1) << @intCast(b)) - 1);
        code[c] = @intCast(@as(i32, @intCast(u)) - (@as(i32, 1) << @intCast(b - 1)));
        o += b;
    }
    if (t.is_v and gain != null) gain.?.* = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(words[nw])))));
}

/// The device table slot: int8 inverse (per-component scale) then
/// `aux = [step*scale (D), mu (D), bits (D)]`.
pub fn packTable(t: *const Table, inv_i8: *[D * D]i8, aux: *[3 * D]f32) void {
    packInverse(t, t.is_v, inv_i8, aux);
}

fn packInverse(t: *const Table, is_value: bool, inv_i8: *[D * D]i8, aux: *[3 * D]f32) void {
    var perm: [D]u8 = undefined;
    packPerm(t, &perm);
    // `c` is the packed position and `pc` the codec component, exactly as in
    // the JetBrains packer: the inverse table and the step/bits aux are
    // indexed by packed position, only mu stays in dimension order.
    for (0..D) |c| {
        const pc = perm[c];
        var m: f32 = 0;
        if (t.bits[pc] != 0) {
            for (0..D) |i| m = @max(m, @abs(t.inv[pc * D + i]));
        }
        const s = m / 127;
        for (0..D) |i| {
            const q: i8 = if (s > 0) @intFromFloat(std.math.clamp(@round(t.inv[pc * D + i] / s), -127, 127)) else 0;
            if (is_value) {
                inv_i8[c * D + i] = q;
            } else {
                inv_i8[i * D + c] = q;
            }
        }
        aux[c] = if (t.bits[pc] != 0) t.step[pc] * s else 0;
        aux[2 * D + c] = @floatFromInt(t.bits[pc]);
    }
    for (0..D) |i| aux[D + i] = t.mu[i];
}

/// Packet kernels always use [packed][dim] for V, including gain-free V.
pub fn packPacketTable(t: *const Table, is_value: bool, dst: []u8) PacketLayout {
    const inv: *[D * D]i8 = @ptrCast(dst[0 .. D * D]);
    const aux: *[3 * D]f32 = @ptrCast(@alignCast(dst[D * D ..].ptr));
    packInverse(t, is_value, inv, aux);
    const layout = PacketLayout.init(t);
    std.debug.assert(layout.count <= if (is_value) v_packet_capacity else k_packet_capacity);
    @memcpy(dst[table_slot_bytes..][0..@sizeOf(PacketLayout)], std.mem.asBytes(&layout));
    return layout;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn matmulVec(n: usize, m: []const f64, v: []const f64, out: []f64) void {
    for (0..n) |i| {
        var s: f64 = 0;
        for (0..n) |j| s += m[i * n + j] * v[j];
        out[i] = s;
    }
}

test "eigh reconstructs a symmetric matrix" {
    const n = 4;
    var a = [n * n]f64{
        4, 1, -2, 2,
        1, 2, 0, 1,
        -2, 0, 3, -2,
        2, 1, -2, -1,
    };
    var w: [n]f64 = undefined;
    const ok = eigh(n, &a, &w);
    try testing.expect(ok);
    // A v = lambda v for every eigenvector column.
    for (0..n) |c| {
        var v: [n]f64 = undefined;
        for (0..n) |r| v[r] = a[r * n + c];
        var av: [n]f64 = undefined;
        const orig = [n * n]f64{
            4, 1, -2, 2,
            1, 2, 0, 1,
            -2, 0, 3, -2,
            2, 1, -2, -1,
        };
        matmulVec(n, &orig, &v, &av);
        for (0..n) |r| try testing.expectApproxEqAbs(w[c] * v[r], av[r], 1e-10);
    }
    for (0..n - 1) |i| try testing.expect(w[i] <= w[i + 1]);
}

test "bit allocation sums to the target and favors high variance" {
    const variance = [_]f64{ 100, 1, 0.01, 1e-9 };
    var bits: [4]u8 = undefined;
    allocBits(&variance, 2, 8, &bits);
    const sum: usize = bits[0] + bits[1] + bits[2] + bits[3];
    try testing.expectEqual(@as(usize, 8), sum);
    try testing.expect(bits[0] >= bits[1]);
    try testing.expect(bits[1] >= bits[2]);
    try testing.expectEqual(@as(u8, 0), bits[3]);
}

test "metric-weighted fit beats scalar quantization in metric error" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rnd = prng.random();
    // Anisotropic rows: strong in dim 0..7, weak elsewhere.
    var x: [512 * D]f32 = undefined;
    for (0..512) |r| {
        for (0..D) |i| {
            const s: f32 = if (i < 8) 4.0 else 0.25;
            x[r * D + i] = rnd.floatNorm(f32) * s + (if (i == 0) @as(f32, 1.5) else 0);
        }
    }
    var metric: [D * D]f64 = @splat(0);
    for (0..D) |i| metric[i * D + i] = if (i < 8) 10 else 0.1;

    var t: Table = .{};
    try fitTable(&t, &x, 512, &metric, 2.0, false);
    try testing.expect(t.bits[0] >= 1);

    var kvq_err: f64 = 0;
    var raw_err: f64 = 0;
    for (0..512) |r| {
        var code: [D]i8 = undefined;
        var gain: f32 = 1;
        encodeRow(&t, x[r * D ..][0..D], &code, &gain);
        var xr: [D]f32 = undefined;
        decodeRow(&t, &code, gain, &xr);
        // Uniform 2-bit scalar quantizer over the same range, for reference.
        const step: f32 = 8.0 / 4.0;
        for (0..D) |i| {
            const e = @as(f64, x[r * D + i]) - @as(f64, xr[i]);
            const eq = @as(f64, x[r * D + i]) - @as(f64, @round(x[r * D + i] / step) * step);
            for (0..D) |j| {
                const ej = @as(f64, x[r * D + j]) - @as(f64, xr[j]);
                const eqj = @as(f64, x[r * D + j]) - @as(f64, @round(x[r * D + j] / step) * step);
                kvq_err += e * metric[i * D + j] * ej;
                raw_err += eq * metric[i * D + j] * eqj;
            }
        }
    }
    try testing.expect(kvq_err < raw_err);
}

test "packed rows round-trip" {
    var t: Table = .{ .is_v = false };
    for (0..D) |i| {
        t.bits[i] = @intCast((i % 5));
        t.step[i] = 0.5;
    }
    var code: [D]i8 = undefined;
    for (0..D) |i| {
        const b = t.bits[i];
        if (b == 0) {
            code[i] = 0;
        } else {
            const half = @as(i32, 1) << @intCast(b - 1);
            code[i] = @intCast(std.math.clamp(@as(i32, @intCast(i % 7)) - 3, -half, half - 1));
        }
    }
    var words: [32]u32 = undefined;
    const nw = packWords(&t);
    packRow(&t, &code, 1, words[0..nw]);
    var back: [D]i8 = undefined;
    unpackRow(&t, words[0..nw], &back, null);
    try testing.expectEqualSlices(i8, &code, &back);
}

test "packet layout keeps every field within one byte across SIMD tiles" {
    var table: Table = .{};
    @memcpy(table.bits[0..6], &[_]u8{ 8, 4, 4, 3, 3, 2 });
    const layout = PacketLayout.init(&table);
    try testing.expectEqual(@as(u32, 3), layout.count);
    var perm: [D]u8 = undefined;
    packPerm(&table, &perm);
    const stride = 3 + 2;
    var tiles: [2 * tile_rows * stride]u8 = @splat(0);
    var code: [D]i8 = @splat(0);
    for (0..tile_rows + 1) |r| {
        for (table.bits[0..6], 0..) |bits, c| {
            const mid = @as(usize, 1) << @intCast(bits - 1);
            code[c] = @intCast(@as(i16, @intCast((r + c) % (2 * mid))) - @as(i16, @intCast(mid)));
        }
        layout.pack(&table, &perm, &code, 1.25, &tiles, r);
        const tile = tiles[r / tile_rows * tile_rows * stride ..];
        const lane = r % tile_rows;
        for (perm[0..6], 0..) |c, pc| {
            const bits = table.bits[c];
            const field = layout.field[pc];
            const shift: u3 = @truncate(field);
            try testing.expect(@as(usize, shift) + bits <= 8);
            const raw = @as(u16, tile[@as(usize, field / 8) * tile_rows + lane]) >> shift;
            const mid = @as(u16, 1) << @intCast(bits - 1);
            const decoded = @as(i16, @intCast(raw & (2 * mid - 1))) - @as(i16, @intCast(mid));
            try testing.expectEqual(@as(i16, code[c]), decoded);
        }
        const gain = @as(u16, tile[3 * tile_rows + lane]) | (@as(u16, tile[4 * tile_rows + lane]) << 8);
        try testing.expectEqual(@as(f16, 1.25), @as(f16, @bitCast(gain)));
    }
}

test "packet fit preserves the bit budget when wide fields fragment" {
    inline for (.{ false, true }) |is_value| {
        const bits = if (is_value) bits_v * D else bits_k * D;
        const capacity = if (is_value) v_packet_capacity else k_packet_capacity;
        var table: Table = .{};
        @memset(&table.sigma, 1);
        @memset(table.bits[0 .. bits / 5], 5);
        table.bits[bits / 5] = bits % 5;
        try testing.expect(PacketLayout.init(&table).count > capacity);
        PacketLayout.fit(&table, is_value);
        var total: usize = 0;
        for (table.bits) |width| total += width;
        try testing.expectEqual(bits, total);
        try testing.expect(PacketLayout.init(&table).count <= capacity);
    }
}

test "packed table preserves the inverse up to int8 scale" {
    var t: Table = .{};
    for (0..D) |i| {
        t.bits[i] = @intCast((i * 3) % 5);
        t.mu[i] = @as(f32, @floatFromInt(i)) * 0.01;
        for (0..D) |j| t.inv[i * D + j] = if (i == j) 1.0 else 0.001 * @as(f32, @floatFromInt((i + j) % 7));
    }
    for (0..D) |i| t.step[i] = 0.25 + @as(f32, @floatFromInt(i % 3));
    var perm: [D]u8 = undefined;
    packPerm(&t, &perm);
    var inv8: [D * D]i8 = undefined;
    var aux: [3 * D]f32 = undefined;
    packTable(&t, &inv8, &aux);
    for (0..D) |c| {
        const pc = perm[c];
        if (t.bits[pc] == 0) {
            // A zero-bit component is represented by mu; its inverse row is unused.
            try testing.expectEqual(@as(f32, 0), aux[c]);
            try testing.expectEqual(@as(f32, 0), aux[2 * D + c]);
            continue;
        }
        var m: f32 = 0;
        for (0..D) |i| m = @max(m, @abs(t.inv[pc * D + i]));
        const s = m / 127;
        for (0..D) |i| {
            try testing.expectApproxEqAbs(t.inv[pc * D + i], @as(f32, @floatFromInt(inv8[i * D + c])) * s, 0.51 * s);
        }
        try testing.expectApproxEqAbs(t.step[pc] * s, aux[c], 1e-6);
        try testing.expectEqual(@as(f32, @floatFromInt(t.bits[pc])), aux[2 * D + c]);
    }
    for (0..D) |i| try testing.expectEqual(t.mu[i], aux[D + i]);
}

// ---------------------------------------------------------------------------
// Q8_0 rows and the per-chunk fitter
// ---------------------------------------------------------------------------

/// GGML Q8_0 block: f16 scale + 32 int8 quants (34 bytes).
pub const Q8Block = extern struct {
    d: f16,
    qs: [32]i8,
};
/// One head's K or V row at D = 128: four Q8_0 blocks (136 bytes).
pub const Q8Row = extern struct {
    blocks: [4]Q8Block,
};
comptime {
    std.debug.assert(@sizeOf(Q8Row) == 136);
}

pub fn dequantQ8(row: *const Q8Row, out: *[D]f32) void {
    for (0..4) |b| {
        const d: f32 = row.blocks[b].d;
        for (0..32) |i| out[32 * b + i] = @as(f32, @floatFromInt(row.blocks[b].qs[i])) * d;
    }
}

pub fn quantQ8(x: *const [D]f32, row: *Q8Row) void {
    for (0..4) |b| {
        var amax: f32 = 0;
        for (0..32) |i| amax = @max(amax, @abs(x[32 * b + i]));
        const d: f32 = if (amax > 0) amax / 127 else 0;
        row.blocks[b].d = @floatCast(d);
        const dd: f32 = row.blocks[b].d;
        for (0..32) |i| {
            const q: f32 = if (dd > 0) @round(x[32 * b + i] / dd) else 0;
            row.blocks[b].qs[i] = @intFromFloat(std.math.clamp(q, -127, 127));
        }
    }
}

/// V metric M_V = sum_r D_r (Wo_r^T Wo_r) D_r, D_r = diag(mean sigmoid(gate)).
pub fn vMetric(wo_gram: *const [n_rep][D * D]f32, gate_mean: *const [n_rep * D]f32, out: *[D * D]f64) void {
    @memset(out, 0);
    for (0..n_rep) |r| {
        const d = gate_mean[r * D ..][0..D];
        const w = &wo_gram[r];
        for (0..D) |i| {
            for (0..D) |j| out[i * D + j] += @as(f64, d[i]) * @as(f64, w[i * D + j]) * @as(f64, d[j]);
        }
    }
}

pub const ChunkTables = struct {
    k: [G]Table = @splat(.{}),
    v: [G]Table = @splat(.{}),
    k_words: usize = 0,
    v_words: usize = 0,
};

/// Fit the 16 tables of one 8K chunk from exact Q8_0 rows.
/// `k_metric[g]` is the query Gram of kv head g, `wo_gram[g][r]` the
/// o_proj Gram of query head g*3+r, `gate_mean[g][r*D+i]` its mean gate.
pub fn fitChunk(
    alloc: std.mem.Allocator,
    k_rows: []const Q8Row,
    v_rows: []const Q8Row,
    n_rows: usize,
    k_metric: *const [G][D * D]f64,
    wo_gram: *const [G][n_rep][D * D]f32,
    gate_mean: *const [G][n_rep * D]f32,
    v_gain: bool,
    out: *ChunkTables,
) !void {
    if (n_rows == 0 or k_rows.len < n_rows * G or v_rows.len < n_rows * G) return error.NoRows;
    const x = try alloc.alloc(f32, n_rows * D);
    defer alloc.free(x);

    for (0..G) |g| {
        for (0..n_rows) |r| {
            var row: [D]f32 = undefined;
            dequantQ8(&k_rows[r * G + g], &row);
            @memcpy(x[r * D ..][0..D], &row);
        }
        try fitTable(&out.k[g], x, n_rows, &k_metric[g], @floatFromInt(bits_k), false);
    }
    var m: [D * D]f64 = undefined;
    for (0..G) |g| {
        for (0..n_rows) |r| {
            var row: [D]f32 = undefined;
            dequantQ8(&v_rows[r * G + g], &row);
            @memcpy(x[r * D ..][0..D], &row);
        }
        vMetric(&wo_gram[g], &gate_mean[g], &m);
        try fitTable(&out.v[g], x, n_rows, &m, @floatFromInt(bits_v), v_gain);
    }
    out.k_words = packWords(&out.k[0]);
    out.v_words = packWords(&out.v[0]);
}

// ---------------------------------------------------------------------------
// Two-tier memory budget
// ---------------------------------------------------------------------------

pub const Budget = struct {
    n_tokens: usize,
    n_chunks: usize,
    /// Exact Q8_0 K+V rows of the 8 Global layers in pinned host RAM.
    host_q8: usize,
    /// Host mirror of the packed K/V codes.
    host_codes: usize,
    /// Host mirror of the per-chunk tables.
    host_tables: usize,
    /// Device packed K/V codes.
    vram_codes: usize,
    /// Device tables.
    vram_tables: usize,
    /// Resident exact Q8_0 rows (sinks + cap + trash) per (layer, kv head).
    resident: usize,
    pub fn hostTotal(self: Budget) usize {
        return self.host_q8 + self.host_codes + self.host_tables;
    }
    pub fn vramCodesTables(self: Budget) usize {
        return self.vram_codes + self.vram_tables;
    }
};

/// Inkling-2-Mini: 8 Global visits, 8 KV heads, D = 128.
/// `resident_cap` evictable slots per (layer, kv head) plus 4 sinks and 1 trash.
pub fn budget(n_tokens: usize, resident_cap: usize) Budget {
    const layers: usize = 8;
    const row_bytes: usize = 2 * 136; // K row + V row
    const n_chunks = (n_tokens + chunk_rows - 1) / chunk_rows;
    const lay: StoreLayout = .{};
    const code_bytes = n_chunks * (lay.kcBytes() + lay.vcBytes());
    const cap_tot = n_sink + resident_cap + 1;
    return .{
        .n_tokens = n_tokens,
        .n_chunks = n_chunks,
        .host_q8 = n_tokens * layers * G * row_bytes,
        .host_codes = code_bytes,
        .host_tables = n_chunks * lay.tabBytes(),
        .vram_codes = code_bytes,
        .vram_tables = n_chunks * lay.tabBytes(),
        .resident = layers * G * cap_tot * row_bytes,
    };
}

test "Q8_0 row round-trip" {
    var x: [D]f32 = undefined;
    for (0..D) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 3.0;
    var row: Q8Row = undefined;
    quantQ8(&x, &row);
    var y: [D]f32 = undefined;
    dequantQ8(&row, &y);
    for (0..D) |i| try testing.expectApproxEqAbs(x[i], y[i], 3.0 * 0.008);
}

test "two-tier budget at 500K" {
    const b = budget(500_000, 4096);
    // Include the worst-case packet capacities and one padded final page.
    try testing.expect(b.vramCodesTables() > 1_500 * 1024 * 1024);
    try testing.expect(b.vramCodesTables() < 1_850 * 1024 * 1024);
    // Exact host rows dominate: 17,408 B/token = 8.3 GiB at 500K.
    try testing.expect(b.host_q8 > 8_000 * 1024 * 1024);
    try testing.expect(b.resident < 100 * 1024 * 1024);
}

test "chunk fitter produces K2V1 tables" {
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rnd = prng.random();
    const n_rows = 24;
    var k_rows: [n_rows * G]Q8Row = undefined;
    var v_rows: [n_rows * G]Q8Row = undefined;
    var x: [D]f32 = undefined;
    for (0..n_rows) |r| {
        for (0..G) |g| {
            for (0..D) |i| x[i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 3.0) else 0.4);
            quantQ8(&x, &k_rows[r * G + g]);
            for (0..D) |i| x[i] = rnd.floatNorm(f32);
            quantQ8(&x, &v_rows[r * G + g]);
        }
    }
    var k_metric: [G][D * D]f64 = undefined;
    for (0..G) |g| {
        k_metric[g] = @splat(0);
        for (0..D) |i| k_metric[g][i * D + i] = if (i < 8) @as(f64, 5) else 0.2;
    }
    var wo_gram: [G][n_rep][D * D]f32 = undefined;
    for (0..G) |g| for (0..n_rep) |r| {
        wo_gram[g][r] = @splat(0);
        for (0..D) |i| wo_gram[g][r][i * D + i] = 1;
    };
    var gate_mean: [G][n_rep * D]f32 = undefined;
    for (0..G) |g| for (0..n_rep * D) |i| {
        gate_mean[g][i] = 0.5;
    };
    var out: ChunkTables = .{};
    try fitChunk(testing.allocator, &k_rows, &v_rows, n_rows, &k_metric, &wo_gram, &gate_mean, false, &out);
    var ksum: usize = 0;
    var vsum: usize = 0;
    for (0..D) |i| {
        ksum += out.k[0].bits[i];
        vsum += out.v[0].bits[i];
    }
    try testing.expectEqual(@as(usize, bits_k * D), ksum);
    try testing.expectEqual(@as(usize, bits_v * D), vsum);
}

// ---------------------------------------------------------------------------
// Paged host tier (lazy, holder-counted)
// ---------------------------------------------------------------------------

/// Bytes of one page of the host tier for a full 8K chunk.
pub const StoreLayout = struct {
    n_layers: usize = 8,
    G: usize = G,
    rows: usize = chunk_rows,
    v_gain: bool = false,
    lazy_packets: bool = false,

    fn tileRows(self: StoreLayout) usize {
        return std.mem.alignForward(usize, self.rows, tile_rows);
    }
    fn kcHeadBytes(self: StoreLayout) usize {
        return self.tileRows() * k_packet_capacity;
    }
    fn vcHeadBytes(self: StoreLayout) usize {
        return self.tileRows() * (v_packet_capacity + 2 * @as(usize, @intFromBool(self.v_gain)));
    }
    pub fn q8Bytes(self: StoreLayout) usize {
        return self.n_layers * self.G * self.rows * 2 * @sizeOf(Q8Row);
    }
    pub fn kcBytes(self: StoreLayout) usize {
        return self.n_layers * self.G * self.kcHeadBytes();
    }
    pub fn vcBytes(self: StoreLayout) usize {
        return self.n_layers * self.G * self.vcHeadBytes();
    }
    pub fn tabBytes(self: StoreLayout) usize {
        return self.n_layers * 2 * self.G * packet_slot_bytes;
    }
    pub fn pageBytes(self: StoreLayout) usize {
        return self.q8Bytes() + self.kcBytes() + self.vcBytes() + self.tabBytes();
    }
};

pub const HostPage = struct {
    q8: []u8,
    kc: []u8,
    vc: []u8,
    tab: []align(@alignOf(f32)) u8,
};

/// A pool of chunk pages. Pages are allocated on first take and their
/// memory is returned by `trim` once the last holder gives them back.
/// The engine transfers these pageable rows through reusable GPU buffers.
pub const PagePool = struct {
    allocator: std.mem.Allocator,
    lay: StoreLayout,
    pages: []?HostPage,
    hold: []u32,

    pub fn init(allocator: std.mem.Allocator, lay: StoreLayout, n_pages: usize) !PagePool {
        const pages = try allocator.alloc(?HostPage, n_pages);
        errdefer allocator.free(pages);
        @memset(pages, null);
        const hold = try allocator.alloc(u32, n_pages);
        @memset(hold, 0);
        return .{ .allocator = allocator, .lay = lay, .pages = pages, .hold = hold };
    }

    pub fn deinit(self: *PagePool) void {
        for (self.pages, 0..) |pg, i| {
            if (pg) |p| self.freePage(p);
            _ = i;
        }
        self.allocator.free(self.pages);
        self.allocator.free(self.hold);
        self.* = undefined;
    }

    fn freePage(self: *PagePool, p: HostPage) void {
        self.allocator.free(p.q8);
        self.allocator.free(p.kc);
        self.allocator.free(p.vc);
        self.allocator.free(p.tab);
    }

    pub fn allocated(self: *const PagePool, page: usize) bool {
        return self.pages[page] != null;
    }

    pub fn hostBytes(self: *const PagePool) usize {
        var n: usize = 0;
        for (self.pages) |pg| {
            if (pg) |p| n += p.q8.len + p.kc.len + p.vc.len + p.tab.len;
        }
        return n;
    }

    /// Allocate the page if needed, then add a holder.
    pub fn take(self: *PagePool, page: usize) !void {
        std.debug.assert(page < self.pages.len);
        if (self.pages[page] == null) {
            const q8 = try self.allocator.alloc(u8, self.lay.q8Bytes());
            errdefer self.allocator.free(q8);
            self.pages[page] = .{ .q8 = q8, .kc = &.{}, .vc = &.{}, .tab = &.{} };
            errdefer self.pages[page] = null;
            if (!self.lay.lazy_packets) try self.takePackets(page);
        }
        self.hold[page] += 1;
    }

    pub fn takePackets(self: *PagePool, page: usize) !void {
        const p = &self.pages[page].?;
        if (p.kc.len != 0) return;
        const kc = try self.allocator.alloc(u8, self.lay.kcBytes());
        errdefer self.allocator.free(kc);
        const vc = try self.allocator.alloc(u8, self.lay.vcBytes());
        errdefer self.allocator.free(vc);
        p.tab = try self.allocator.alignedAlloc(u8, .of(f32), self.lay.tabBytes());
        p.kc = kc;
        p.vc = vc;
    }

    pub fn dropPackets(self: *PagePool, page: usize) void {
        const p = &self.pages[page].?;
        self.allocator.free(p.kc);
        self.allocator.free(p.vc);
        self.allocator.free(p.tab);
        p.kc = &.{};
        p.vc = &.{};
        p.tab = &.{};
    }

    pub fn give(self: *PagePool, page: usize) void {
        std.debug.assert(self.hold[page] > 0);
        self.hold[page] -= 1;
    }

    /// Free the memory of pages nobody holds; returns how many were freed.
    pub fn trim(self: *PagePool) usize {
        var n: usize = 0;
        for (self.pages, 0..) |*pg, i| {
            if (pg.* != null and self.hold[i] == 0) {
                self.freePage(pg.*.?);
                pg.* = null;
                n += 1;
            }
        }
        return n;
    }

    /// Exact Q8_0 K+V row of (layer, head, position) in its page.
    pub fn rowPtr(self: *PagePool, page: usize, layer: usize, head: usize, pos: usize) []u8 {
        const p = self.pages[page].?;
        const stride = self.lay.rows * 2 * @sizeOf(Q8Row);
        const off = (layer * self.lay.G + head) * stride + pos * 2 * @sizeOf(Q8Row);
        return p.q8[off..][0 .. 2 * @sizeOf(Q8Row)];
    }
    /// Tiled K code storage for a head. The table gives the active stride.
    pub fn kcPtr(self: *PagePool, page: usize, layer: usize, head: usize) []u8 {
        const p = self.pages[page].?;
        const bytes = self.lay.kcHeadBytes();
        return p.kc[(layer * self.lay.G + head) * bytes ..][0..bytes];
    }
    pub fn vcPtr(self: *PagePool, page: usize, layer: usize, head: usize) []u8 {
        const p = self.pages[page].?;
        const bytes = self.lay.vcHeadBytes();
        return p.vc[(layer * self.lay.G + head) * bytes ..][0..bytes];
    }
    /// Int8 inverse, aux floats and packet layout of (layer, head, K|V).
    pub fn tabPtr(self: *PagePool, page: usize, layer: usize, head: usize, is_v: bool) []u8 {
        const p = self.pages[page].?;
        const off = ((layer * 2 * self.lay.G) + 2 * head + @intFromBool(is_v)) * packet_slot_bytes;
        return p.tab[off..][0..packet_slot_bytes];
    }
};

test "page pool allocates lazily and frees at zero holders" {
    const lay = StoreLayout{ .n_layers = 2, .G = 2, .rows = 16 };
    var pool = try PagePool.init(testing.allocator, lay, 4);
    defer pool.deinit();
    try testing.expectEqual(@as(usize, 0), pool.hostBytes());
    try pool.take(2);
    try testing.expect(pool.allocated(2));
    try testing.expectEqual(lay.pageBytes(), pool.hostBytes());
    pool.give(2);
    try testing.expectEqual(@as(usize, 1), pool.trim());
    try testing.expectEqual(@as(usize, 0), pool.hostBytes());
    try testing.expect(!pool.allocated(2));
}

// ---------------------------------------------------------------------------
// Resident exact-row set and prefetch planning
// ---------------------------------------------------------------------------

pub const Assignment = struct { head: usize, slot: usize, row: i32 };

const Cand = struct { row: i32, val: f32 };

fn candLess(_: void, a: Cand, b: Cand) bool {
    return a.val > b.val or (a.val == b.val and a.row < b.row);
}

/// The per-(layer, kv head) resident LRU of exact Q8_0 rows.
/// Slots [0, n_sink) are pinned sinks, then `cap` evictable slots, then one
/// trash slot. `plan` takes the union of the top-N selections of every
/// position of a verify batch, removes the already-resident rows, places the
/// misses into the oldest free slots (ties by slot), and truncates a union
/// larger than `cap` by the maximum score over the positions.
pub const ResidentPlanner = struct {
    allocator: std.mem.Allocator,
    G: usize,
    cap: usize,
    n_sink: usize,
    cap_tot: usize,
    n_coarse: usize,
    words: usize,
    ridx: []i32,
    res: []u64,
    req: []u64,
    stamp_of: []u32,
    clock: u32 = 0,
    miss: std.ArrayList(i32),
    free_s: std.ArrayList(usize),
    free_age: std.ArrayList(u8),
    pick: std.ArrayList(usize),
    cand: std.ArrayList(Cand),

    pub fn init(allocator: std.mem.Allocator, n_heads: usize, cap: usize, sinks: usize, n_coarse: usize) !ResidentPlanner {
        const cap_tot = sinks + cap + 1;
        const words = (n_coarse + 63) / 64;
        const ridx = try allocator.alloc(i32, n_heads * cap_tot);
        errdefer allocator.free(ridx);
        const res = try allocator.alloc(u64, n_heads * words);
        errdefer allocator.free(res);
        const req = try allocator.alloc(u64, n_heads * words);
        errdefer allocator.free(req);
        const stamp_of = try allocator.alloc(u32, n_heads * cap_tot);
        var self = ResidentPlanner{
            .allocator = allocator,
            .G = n_heads,
            .cap = cap,
            .n_sink = sinks,
            .cap_tot = cap_tot,
            .n_coarse = n_coarse,
            .words = words,
            .ridx = ridx,
            .res = res,
            .req = req,
            .stamp_of = stamp_of,
            .miss = std.ArrayList(i32).empty,
            .free_s = std.ArrayList(usize).empty,
            .free_age = std.ArrayList(u8).empty,
            .pick = std.ArrayList(usize).empty,
            .cand = std.ArrayList(Cand).empty,
        };
        self.reset();
        return self;
    }

    pub fn deinit(self: *ResidentPlanner) void {
        self.allocator.free(self.ridx);
        self.allocator.free(self.res);
        self.allocator.free(self.req);
        self.allocator.free(self.stamp_of);
        self.miss.deinit(self.allocator);
        self.free_s.deinit(self.allocator);
        self.free_age.deinit(self.allocator);
        self.pick.deinit(self.allocator);
        self.cand.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn reset(self: *ResidentPlanner) void {
        @memset(self.ridx, -1);
        @memset(self.res, 0);
        @memset(self.req, 0);
        @memset(self.stamp_of, 0);
        self.clock = 0;
        for (0..self.G) |g| {
            for (0..self.n_sink) |s| self.ridx[g * self.cap_tot + s] = @intCast(s);
        }
    }

    inline fn bit(b: []const u64, row: usize) bool {
        return (b[row >> 6] >> @intCast(row & 63)) & 1 != 0;
    }
    inline fn set(b: []u64, row: usize) void {
        b[row >> 6] |= @as(u64, 1) << @intCast(row & 63);
    }
    inline fn clear(b: []u64, row: usize) void {
        b[row >> 6] &= ~(@as(u64, 1) << @intCast(row & 63));
    }
    inline fn popcount(b: []const u64) usize {
        var n: usize = 0;
        for (b) |w| n += @popCount(w);
        return n;
    }

    fn cut(self: *ResidentPlanner, req: []u64, sel: []const i32, scores: []const f32) void {
        self.cand.clearRetainingCapacity();
        for (sel, 0..) |row, i| self.cand.append(self.allocator, .{ .row = row, .val = scores[i] }) catch return;
        std.mem.sort(Cand, self.cand.items, {}, candLess);
        var n: usize = 0;
        for (self.cand.items) |c| {
            if (n > 0 and self.cand.items[n - 1].row == c.row) {
                self.cand.items[n - 1].val = @max(self.cand.items[n - 1].val, c.val);
            } else {
                self.cand.items[n] = c;
                n += 1;
            }
        }
        @memset(req, 0);
        for (self.cand.items[0..@min(n, self.cap)]) |c| set(req, @intCast(c.row));
    }

    /// `sel` and `scores` are [G][n_pos][n_top]; returns the number of assignments.
    pub fn plan(self: *ResidentPlanner, sel: []const i32, n_top: usize, n_pos: usize, scores: ?[]const f32, out: []Assignment) usize {
        self.clock +%= 1;
        if (self.clock == 0) self.clock = 1;
        const now = self.clock;
        var n_out: usize = 0;
        for (0..self.G) |g| {
            const rb = self.req[g * self.words ..][0..self.words];
            const sb = self.res[g * self.words ..][0..self.words];
            @memset(rb, 0);
            for (0..n_pos) |p| {
                for (0..n_top) |i| {
                    const row = sel[(g * n_pos + p) * n_top + i];
                    std.debug.assert(row >= self.n_sink and row < self.n_coarse);
                    set(rb, @intCast(row));
                }
            }
            if (scores != null and popcount(rb) > self.cap) {
                self.cut(rb, sel[g * n_pos * n_top ..][0 .. n_pos * n_top], scores.?[g * n_pos * n_top ..][0 .. n_pos * n_top]);
            }

            self.miss.clearRetainingCapacity();
            for (0..self.words) |w| {
                var m = rb[w] & ~sb[w];
                while (m != 0) {
                    self.miss.append(self.allocator, @intCast(64 * w + @ctz(m))) catch return n_out;
                    m &= m - 1;
                }
            }

            const base = g * self.cap_tot;
            self.free_s.clearRetainingCapacity();
            self.free_age.clearRetainingCapacity();
            for (self.n_sink..self.n_sink + self.cap) |s| {
                const row = self.ridx[base + s];
                const requested = row >= 0 and bit(rb, @intCast(row));
                const old = self.stamp_of[base + s];
                if (requested) self.stamp_of[base + s] = now;
                self.free_s.append(self.allocator, s) catch return n_out;
                self.free_age.append(self.allocator, if (row < 0) 255 else @intCast(@min(@as(u32, 255), now -% old))) catch return n_out;
                if (requested) {
                    _ = self.free_s.pop();
                    _ = self.free_age.pop();
                }
            }
            @memset(rb, 0);
            if (self.miss.items.len == 0) continue;
            if (self.free_s.items.len < self.miss.items.len) return n_out; // cap is validated by the caller

            var hist: [256]i64 = @splat(0);
            for (self.free_age.items) |a| hist[a] += 1;
            var a: i32 = 255;
            var older: i64 = 0;
            while (older + hist[@intCast(a)] < self.miss.items.len) {
                older += hist[@intCast(a)];
                a -= 1;
            }
            self.pick.clearRetainingCapacity();
            for (self.free_s.items, self.free_age.items) |s, age| {
                if (age > a) self.pick.append(self.allocator, s) catch return n_out;
            }
            for (self.free_s.items, self.free_age.items) |s, age| {
                if (age == a and self.pick.items.len < self.miss.items.len) self.pick.append(self.allocator, s) catch return n_out;
            }
            for (self.miss.items, 0..) |row, k| {
                const s = self.pick.items[k];
                const old = self.ridx[base + s];
                if (old >= 0) clear(sb, @intCast(old));
                self.ridx[base + s] = row;
                set(sb, @intCast(row));
                self.stamp_of[base + s] = now;
                if (n_out < out.len) {
                    out[n_out] = .{ .head = g, .slot = s, .row = row };
                    n_out += 1;
                }
            }
        }
        return n_out;
    }
};

test "resident planner dedups, keeps hot rows and evicts oldest" {
    var p = try ResidentPlanner.init(testing.allocator, 1, 4, 0, 100);
    defer p.deinit();
    var out: [8]Assignment = undefined;
    // Batch 1: four distinct rows fill every slot in slot order.
    const s1 = [_]i32{ 1, 2, 3, 4 };
    try testing.expectEqual(@as(usize, 4), p.plan(&s1, 1, 4, null, &out));
    try testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4 }, p.ridx[0..4]);
    // Batch 2: 2,3,4 are hot; 5 misses and takes the slot of 1 (oldest).
    const s2 = [_]i32{ 2, 3, 4, 5 };
    try testing.expectEqual(@as(usize, 1), p.plan(&s2, 1, 4, null, &out));
    try testing.expectEqual(@as(i32, 5), out[0].row);
    try testing.expectEqual(@as(usize, 0), out[0].slot);
    try testing.expectEqualSlices(i32, &.{ 5, 2, 3, 4 }, p.ridx[0..4]);
}

test "KVQ can release staged packets without changing the exact rows" {
    var cache = try KvqCache.init(testing.allocator, .{ .n_layers = 1, .rows = 16, .lazy_packets = true }, 2);
    defer cache.deinit();
    const page = try cache.reserve(0);
    @memset(cache.q8(0, 0, 0, 4), 0x3f);
    try testing.expectEqual(cache.lay.q8Bytes(), cache.pool.hostBytes());
    try cache.pool.takePackets(page);
    try testing.expectEqual(cache.lay.pageBytes(), cache.pool.hostBytes());
    cache.pool.dropPackets(page);
    try testing.expectEqual(cache.lay.q8Bytes(), cache.pool.hostBytes());
    try testing.expectEqual(@as(u8, 0x3f), cache.q8(0, 0, 0, 4)[0]);
}

test "resident planner unions positions and cuts by max score" {
    var p = try ResidentPlanner.init(testing.allocator, 1, 2, 0, 100);
    defer p.deinit();
    var out: [8]Assignment = undefined;
    const sel = [_]i32{ 10, 11, 11, 12 };
    const scores = [_]f32{ 0.1, 0.9, 0.8, 0.2 };
    // Union is {10,11,12} = 3 > cap 2: keep 11 (0.9) and 12 (0.2), drop 10.
    try testing.expectEqual(@as(usize, 2), p.plan(&sel, 2, 2, &scores, &out));
    try testing.expectEqual(@as(i32, 11), p.ridx[0]);
    try testing.expectEqual(@as(i32, 12), p.ridx[1]);
}

test "eigh is orthogonal at the real dimension D=128" {
    var prng = std.Random.DefaultPrng.init(0xabc);
    const rnd = prng.random();
    var m: [D * D]f64 = undefined;
    for (0..D) |i| {
        for (0..D) |j| {
            m[i * D + j] = if (i == j) @as(f64, @floatFromInt(i + 1)) else rnd.floatNorm(f64) * 0.05;
        }
    }
    // symmetrize
    for (0..D) |i| for (0..i) |j| {
        const v = 0.5 * (m[i * D + j] + m[j * D + i]);
        m[i * D + j] = v;
        m[j * D + i] = v;
    };
    var w: [D]f64 = undefined;
    try testing.expect(eigh(D, &m, &w));
    // V^T V = I (columns are eigenvectors)
    var max_off: f64 = 0;
    for (0..D) |a| {
        for (0..D) |b| {
            var s: f64 = 0;
            for (0..D) |r| s += m[r * D + a] * m[r * D + b];
            const want: f64 = if (a == b) @as(f64, 1) else 0;
            max_off = @max(max_off, @abs(s - want));
        }
    }
    try testing.expect(max_off < 1e-9);
}

test "fitted forward and inverse transforms are consistent" {
    var prng = std.Random.DefaultPrng.init(0x77);
    const rnd = prng.random();
    var x: [64 * D]f32 = undefined;
    for (0..64) |r| for (0..D) |i| {
        x[r * D + i] = rnd.floatNorm(f32) * (if (i < 12) @as(f32, 2) else 0.5);
    };
    var metric: [D * D]f64 = @splat(0);
    for (0..D) |i| metric[i * D + i] = if (i < 12) @as(f64, 3) else 0.3;
    var t: Table = .{};
    try fitTable(&t, &x, 64, &metric, 3.0, false);
    // inv * fwd = I
    var max_err: f32 = 0;
    for (0..D) |a| {
        for (0..D) |b| {
            var s: f32 = 0;
            for (0..D) |k| s += t.inv[a * D + k] * t.fwd[k * D + b];
            const want: f32 = if (a == b) @as(f32, 1) else 0;
            max_err = @max(max_err, @abs(s - want));
        }
    }
    try testing.expect(max_err < 1e-3);
}

// ---------------------------------------------------------------------------
// CPU reference of the fused two-tier attention math
// ---------------------------------------------------------------------------

/// Attention exactly as the KVQ kernel computes it:
///   K logits in code space: s = scale * (sum_c (code_c+0.5)*qt_c + q.mu),
///     qt_c = step_c * (inv_K^T q)_c
///   V accumulated in code space, the inverse value transform applied once:
///     out = (o/z * step_V * gain) inv_V + mu_V
/// plus a virtual sink logit. `k_words`/`v_words` are [n_rows][n_kv][nw].
/// This is the golden reference for the Xe2 kernels; it is not a fast path.
pub fn attendReference(
    q: []const f32, // [n_pos][n_head][D]
    n_pos: usize,
    n_head: usize,
    n_kv: usize,
    rep: usize,
    k_tab: []const Table,
    v_tab: []const Table,
    k_words: []const u32,
    v_words: []const u32,
    n_rows: usize,
    sink: []const f32, // [n_head]
    scale: f32,
    out: []f32, // [n_pos][n_head][D]
) !void {
    if (n_head != n_kv * rep or k_tab.len < n_kv or v_tab.len < n_kv) return error.BadShape;
    var kc: [D]i8 = undefined;
    var vc: [D]i8 = undefined;
    var qk: [D]f32 = undefined;
    var o: [D]f32 = undefined;
    var y: [D]f32 = undefined;
    for (0..n_pos) |p| {
        for (0..n_head) |h| {
            const g = h / rep;
            const kt = &k_tab[g];
            const vt = &v_tab[g];
            const nwk = packWords(kt);
            const nwv = packWords(vt);
            const nwv_row = nwv + @intFromBool(vt.is_v);
            const qv = q[(p * n_head + h) * D ..][0..D];
            var qmu: f32 = 0;
            for (0..D) |i| qmu += qv[i] * kt.mu[i];
            for (0..D) |c| {
                var acc: f32 = 0;
                for (0..D) |i| acc += kt.inv[c * D + i] * qv[i];
                qk[c] = acc * kt.step[c];
            }
            var mx = sink[h];
            var z: f32 = 1;
            @memset(&o, 0);
            for (0..n_rows) |r| {
                unpackRow(kt, k_words[(r * n_kv + g) * nwk ..][0..nwk], &kc, null);
                var s: f32 = qmu;
                for (0..D) |c| s += (@as(f32, @floatFromInt(kc[c])) + 0.5) * qk[c];
                s *= scale;
                if (s > mx) {
                    const e = @exp(mx - s);
                    z *= e;
                    for (0..D) |c| o[c] *= e;
                    mx = s;
                }
                const pw = @exp(s - mx);
                z += pw;
                var gain: f32 = 1;
                unpackRow(vt, v_words[(r * n_kv + g) * nwv_row ..][0..nwv_row], &vc, if (vt.is_v) &gain else null);
                for (0..D) |c| o[c] += pw * (@as(f32, @floatFromInt(vc[c])) + 0.5) * gain;
            }
            // The sink is a virtual key with value 0: the row mass is 1 - p_sink.
            const row_mass = 1 - @exp(sink[h] - mx) / z;
            for (0..D) |c| y[c] = o[c] / z * vt.step[c];
            for (0..D) |i| {
                var acc: f32 = vt.mu[i] * row_mass;
                for (0..D) |c| acc += y[c] * vt.inv[c * D + i];
                out[(p * n_head + h) * D + i] = acc;
            }
        }
    }
}

test "code-space attention equals direct attention on decoded rows" {
    var prng = std.Random.DefaultPrng.init(0x9090);
    const rnd = prng.random();
    const n_rows = 32;
    const n_pos = 3;
    const n_head = 1;
    const n_kv = 1;
    const rep = 1;

    var xk: [n_rows * D]f32 = undefined;
    var xv: [n_rows * D]f32 = undefined;
    for (0..n_rows) |r| {
        for (0..D) |i| {
            xk[r * D + i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2) else 0.5);
            xv[r * D + i] = rnd.floatNorm(f32);
        }
    }
    var metric: [D * D]f64 = @splat(0);
    for (0..D) |i| metric[i * D + i] = 1;
    var kt: Table = .{};
    var vt: Table = .{ .is_v = true };
    try fitTable(&kt, &xk, n_rows, &metric, 4.0, false);
    try fitTable(&vt, &xv, n_rows, &metric, 4.0, true);
    const nwk = packWords(&kt);
    const nwv = packWords(&vt);
    const v_stride = nwv + 1;

    const k_words = try testing.allocator.alloc(u32, n_rows * nwk);
    defer testing.allocator.free(k_words);
    const v_words = try testing.allocator.alloc(u32, n_rows * v_stride);
    defer testing.allocator.free(v_words);
    var code: [D]i8 = undefined;
    var gain: f32 = 1;
    for (0..n_rows) |r| {
        encodeRow(&kt, xk[r * D ..][0..D], &code, null);
        packRow(&kt, &code, 1, k_words[r * nwk ..][0..nwk]);
        encodeRow(&vt, xv[r * D ..][0..D], &code, &gain);
        packRow(&vt, &code, gain, v_words[r * v_stride ..][0..v_stride]);
    }

    var q: [n_pos * n_head * D]f32 = undefined;
    for (0..q.len) |i| q[i] = rnd.floatNorm(f32);
    var sink = [_]f32{0.3};
    const scale: f32 = 0.08838834764831845;
    const out = try testing.allocator.alloc(f32, n_pos * n_head * D);
    defer testing.allocator.free(out);
    try attendReference(&q, n_pos, n_head, n_kv, rep, &.{kt}, &.{vt}, k_words, v_words, n_rows, &sink, scale, out);

    // Direct attention over the same decoded rows.
    var kdec: [n_rows][D]f32 = undefined;
    var vdec: [n_rows][D]f32 = undefined;
    for (0..n_rows) |r| {
        unpackRow(&kt, k_words[r * nwk ..][0..nwk], &code, null);
        decodeRow(&kt, &code, 1, &kdec[r]);
        unpackRow(&vt, v_words[r * v_stride ..][0..v_stride], &code, &gain);
        decodeRow(&vt, &code, gain, &vdec[r]);
    }
    var max_diff: f32 = 0;
    for (0..n_pos) |p| {
        const qv = q[p * D ..][0..D];
        var logits: [n_rows + 1]f32 = undefined;
        logits[n_rows] = sink[0];
        for (0..n_rows) |r| {
            var s: f32 = 0;
            for (0..D) |i| s += qv[i] * kdec[r][i];
            logits[r] = s * scale;
        }
        var mx = logits[0];
        for (logits) |l| mx = @max(mx, l);
        var z: f32 = 0;
        for (logits) |l| z += @exp(l - mx);
        for (0..D) |i| {
            var acc: f32 = 0;
            for (0..n_rows) |r| acc += @exp(logits[r] - mx) * vdec[r][i];
            acc /= z;
            max_diff = @max(max_diff, @abs(acc - out[p * D + i]));
        }
    }
    try testing.expect(max_diff < 2e-4);
}

// ---------------------------------------------------------------------------
// KVQ cache: chunk pages, Q8_0 rows, K2V1 codes and tables
// ---------------------------------------------------------------------------

/// The per-sequence two-tier store on top of `PagePool`.
/// A chunk maps to one page holding the exact Q8_0 rows, the packed K2V1
/// codes and the per-(layer, head, K|V) tables. Pages are allocated lazily
/// on first use and released with `trim` when no holder remains.
pub const KvqCache = struct {
    allocator: std.mem.Allocator,
    lay: StoreLayout,
    pool: PagePool,
    page_of: []i32,
    fitted: []bool,

    pub fn init(allocator: std.mem.Allocator, lay: StoreLayout, n_chunks: usize) !KvqCache {
        const page_of = try allocator.alloc(i32, n_chunks);
        errdefer allocator.free(page_of);
        @memset(page_of, -1);
        const fitted = try allocator.alloc(bool, n_chunks);
        errdefer allocator.free(fitted);
        @memset(fitted, false);
        var pool = try PagePool.init(allocator, lay, n_chunks);
        errdefer pool.deinit();
        return .{ .allocator = allocator, .lay = lay, .pool = pool, .page_of = page_of, .fitted = fitted };
    }

    pub fn deinit(self: *KvqCache) void {
        self.pool.deinit();
        self.allocator.free(self.page_of);
        self.allocator.free(self.fitted);
        self.* = undefined;
    }

    /// The page of a chunk, allocated on first use.
    pub fn reserve(self: *KvqCache, chunk: usize) !usize {
        if (chunk >= self.page_of.len) return error.ChunkOutOfRange;
        if (self.page_of[chunk] < 0) {
            try self.pool.take(chunk);
            self.page_of[chunk] = @intCast(chunk);
        }
        return @intCast(self.page_of[chunk]);
    }

    pub fn release(self: *KvqCache, chunk: usize) void {
        if (chunk >= self.page_of.len or self.page_of[chunk] < 0) return;
        self.pool.give(@intCast(self.page_of[chunk]));
        self.page_of[chunk] = -1;
        self.fitted[chunk] = false;
    }

    pub fn trim(self: *KvqCache) usize {
        return self.pool.trim();
    }

    pub fn q8(self: *KvqCache, chunk: usize, layer: usize, head: usize, pos: usize) []u8 {
        const pg = self.page_of[chunk];
        std.debug.assert(pg >= 0);
        return self.pool.rowPtr(@intCast(pg), layer, head, pos);
    }

    pub fn kc(self: *KvqCache, chunk: usize, layer: usize, head: usize) []u8 {
        const pg = self.page_of[chunk];
        std.debug.assert(pg >= 0);
        return self.pool.kcPtr(@intCast(pg), layer, head);
    }

    pub fn vc(self: *KvqCache, chunk: usize, layer: usize, head: usize) []u8 {
        const pg = self.page_of[chunk];
        std.debug.assert(pg >= 0);
        return self.pool.vcPtr(@intCast(pg), layer, head);
    }

    pub fn tab(self: *KvqCache, chunk: usize, layer: usize, head: usize, is_v: bool) []u8 {
        const pg = self.page_of[chunk];
        std.debug.assert(pg >= 0);
        return self.pool.tabPtr(@intCast(pg), layer, head, is_v);
    }

    /// Fit a single head and plane directly from the exact tier of a full chunk.
    pub fn fitStoredHead(self: *KvqCache, chunk: usize, layer: usize, head: usize, value: bool, metric: *const [D * D]f64, x: []f32) !void {
        std.debug.assert(x.len == self.lay.rows * D and !self.lay.v_gain);
        const skip: usize = if (value) @sizeOf(Q8Row) else 0;
        for (0..self.lay.rows) |i| {
            const raw = self.q8(chunk, layer, head, i)[skip..][0..@sizeOf(Q8Row)];
            const q: *const Q8Row = @ptrCast(@alignCast(raw.ptr));
            dequantQ8(q, x[i * D ..][0..D]);
        }
        var table: Table = undefined;
        try fitTable(&table, x, self.lay.rows, metric, @floatFromInt(if (value) bits_v else bits_k), false);
        PacketLayout.fit(&table, value);
        const layout = packPacketTable(&table, value, self.tab(chunk, layer, head, value));
        const packet = if (value) self.vc(chunk, layer, head) else self.kc(chunk, layer, head);
        @memset(packet, 0);
        var perm: [D]u8 = undefined;
        var code: [D]i8 = undefined;
        packPerm(&table, &perm);
        for (0..self.lay.rows) |i| {
            encodeRow(&table, x[i * D ..][0..D], &code, null);
            layout.pack(&table, &perm, &code, null, packet, i);
        }
    }

    /// Fit and encode one 8K chunk of one attention layer: K/V tables from
    /// the exact rows and the chunk metrics, then the Q8_0 rows, the packed
    /// codes and the int8 tables into the page.
    pub fn fitAndStoreChunk(
        self: *KvqCache,
        chunk: usize,
        layer: usize,
        k_rows: []const Q8Row,
        v_rows: []const Q8Row,
        n_rows: usize,
        k_metric: *const [G][D * D]f64,
        wo_gram: *const [G][n_rep][D * D]f32,
        gate_mean: *const [G][n_rep * D]f32,
        v_gain: bool,
    ) !void {
        if (n_rows > self.lay.rows or k_rows.len < n_rows * self.lay.G or v_rows.len < n_rows * self.lay.G) return error.NoRows;
        if (self.lay.G != G or layer >= self.lay.n_layers or v_gain != self.lay.v_gain) return error.InvalidLayout;
        var tables: ChunkTables = .{};
        try fitChunk(self.allocator, k_rows, v_rows, n_rows, k_metric, wo_gram, gate_mean, v_gain, &tables);
        _ = try self.reserve(chunk);
        try self.pool.takePackets(@intCast(self.page_of[chunk]));
        var x: [D]f32 = undefined;
        var code: [D]i8 = undefined;
        var gain: f32 = 1;
        for (0..self.lay.G) |g| {
            const kt = &tables.k[g];
            const vt = &tables.v[g];
            PacketLayout.fit(kt, false);
            PacketLayout.fit(vt, true);
            const kp = packPacketTable(kt, false, self.tab(chunk, layer, g, false));
            const vp = packPacketTable(vt, true, self.tab(chunk, layer, g, true));
            const k_codes = self.kc(chunk, layer, g);
            const v_codes = self.vc(chunk, layer, g);
            @memset(k_codes, 0);
            @memset(v_codes, 0);
            var kperm: [D]u8 = undefined;
            var vperm: [D]u8 = undefined;
            packPerm(kt, &kperm);
            packPerm(vt, &vperm);
            for (0..n_rows) |r| {
                const q8k = self.q8(chunk, layer, g, r);
                @memcpy(q8k[0..@sizeOf(Q8Row)], std.mem.asBytes(&k_rows[r * self.lay.G + g]));
                @memcpy(q8k[@sizeOf(Q8Row)..][0..@sizeOf(Q8Row)], std.mem.asBytes(&v_rows[r * self.lay.G + g]));

                dequantQ8(&k_rows[r * self.lay.G + g], &x);
                encodeRow(kt, &x, &code, null);
                kp.pack(kt, &kperm, &code, null, k_codes, r);

                dequantQ8(&v_rows[r * self.lay.G + g], &x);
                encodeRow(vt, &x, &code, if (v_gain) &gain else null);
                vp.pack(vt, &vperm, &code, if (v_gain) gain else null, v_codes, r);
            }
        }
        self.fitted[chunk] = true;
    }
};

test "KVQ cache stores exact rows, codes and tables per chunk" {
    const lay = StoreLayout{ .n_layers = 1, .G = G, .rows = 16 };
    var cache = try KvqCache.init(testing.allocator, lay, 2);
    defer cache.deinit();

    const n_rows = 16;
    var k_rows: [n_rows * G]Q8Row = undefined;
    var v_rows: [n_rows * G]Q8Row = undefined;
    var prng = std.Random.DefaultPrng.init(0x4242);
    const rnd = prng.random();
    var x: [D]f32 = undefined;
    for (0..n_rows) |r| for (0..G) |g| {
        for (0..D) |i| x[i] = rnd.floatNorm(f32) * (if (i < 8) @as(f32, 2) else 0.5);
        quantQ8(&x, &k_rows[r * G + g]);
        for (0..D) |i| x[i] = rnd.floatNorm(f32);
        quantQ8(&x, &v_rows[r * G + g]);
    };
    var k_metric: [G][D * D]f64 = undefined;
    for (0..G) |g| {
        k_metric[g] = @splat(0);
        for (0..D) |i| k_metric[g][i * D + i] = 1;
    }
    var wo: [G][n_rep][D * D]f32 = undefined;
    for (0..G) |g| for (0..n_rep) |r| {
        wo[g][r] = @splat(0);
        for (0..D) |i| wo[g][r][i * D + i] = 1;
    };
    var gate: [G][n_rep * D]f32 = undefined;
    for (0..G) |g| for (0..n_rep * D) |i| {
        gate[g][i] = 0.5;
    };

    try cache.fitAndStoreChunk(0, 0, &k_rows, &v_rows, n_rows, &k_metric, &wo, &gate, false);
    try testing.expect(cache.fitted[0]);
    try testing.expect(cache.pool.allocated(0));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&k_rows[0]), cache.q8(0, 0, 0, 0)[0..@sizeOf(Q8Row)]);

    var nz: usize = 0;
    for (cache.kc(0, 0, 0)) |b| nz += @intFromBool(b != 0);
    try testing.expect(nz > 0);
    const aux = @as([*]f32, @ptrCast(@alignCast(cache.tab(0, 0, 0, false)[D * D ..].ptr)))[0 .. 3 * D];
    var bits: f32 = 0;
    for (0..D) |i| bits += aux[2 * D + i];
    try testing.expectApproxEqAbs(@as(f32, 2 * D), bits, 1e-3);

    cache.release(0);
    try testing.expectEqual(@as(usize, 1), cache.trim());
    try testing.expectEqual(@as(usize, 0), cache.pool.hostBytes());
}
