const std = @import("std");

const grid_bytes = decodeGrid();
pub const raw_blob: []const u8 = &grid_bytes;

fn decodeGrid() [TOTAL_BYTES]u8 {
    @setEvalBranchQuota(1_000_000);
    var out: [TOTAL_BYTES]u8 = undefined;
    var at: usize = 0;
    var lines = std.mem.tokenizeAny(u8, @embedFile("iq_grids_hex"), "\r\n");
    while (lines.next()) |line| {
        const count = line.len / 2;
        _ = std.fmt.hexToBytes(out[at..][0..count], line) catch @compileError("Invalid IQ grid hex");
        at += count;
    }
    if (at != out.len) @compileError("Invalid IQ grid length");
    return out;
}

// Byte offsets into the decoded IQ grid table (33,936 bytes total) — shared identically on CPU & GPU!
pub const OFF_IQ2XXS: usize = 0; // 256 * u64 = 2048
pub const OFF_IQ2XS: usize = 2048; // 512 * u64 = 4096
pub const OFF_IQ2S: usize = 6144; // 1024 * u64 = 8192
pub const OFF_IQ3XXS: usize = 14336; // 256 * u32 = 1024
pub const OFF_IQ3S: usize = 15360; // 512 * u32 = 2048
pub const OFF_IQ1S: usize = 17408; // 2048 * u64 = 16384
pub const OFF_KSIGNS: usize = 33792; // 128 * u8 = 128
pub const OFF_IQ4NL: usize = 33920; // 16 * i8 = 16
pub const TOTAL_BYTES: usize = 33936;

pub const kmask_iq2xs: [8]u8 = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
pub const iq1s_delta: f32 = 0.125;

pub inline fn iq2xxsGrid(idx: usize) u64 {
    return std.mem.readInt(u64, raw_blob[OFF_IQ2XXS + idx * 8 ..][0..8], .little);
}

pub inline fn iq2xsGrid(idx: usize) u64 {
    return std.mem.readInt(u64, raw_blob[OFF_IQ2XS + idx * 8 ..][0..8], .little);
}

pub inline fn iq2sGrid(idx: usize) u64 {
    return std.mem.readInt(u64, raw_blob[OFF_IQ2S + idx * 8 ..][0..8], .little);
}

pub inline fn iq3xxsGrid(idx: usize) u32 {
    return std.mem.readInt(u32, raw_blob[OFF_IQ3XXS + idx * 4 ..][0..4], .little);
}

pub inline fn iq3sGrid(idx: usize) u32 {
    return std.mem.readInt(u32, raw_blob[OFF_IQ3S + idx * 4 ..][0..4], .little);
}

pub inline fn iq1sGrid(idx: usize) u64 {
    return std.mem.readInt(u64, raw_blob[OFF_IQ1S + idx * 8 ..][0..8], .little);
}

pub inline fn ksignsIq2xs(idx: usize) u8 {
    return raw_blob[OFF_KSIGNS + idx];
}

pub inline fn kvaluesIq4nl(idx: usize) i8 {
    return @bitCast(raw_blob[OFF_IQ4NL + idx]);
}
