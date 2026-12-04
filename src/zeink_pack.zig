const std = @import("std");
const gguf = @import("gguf.zig");

const alignment = 4096;
pub fn tileRows(t: gguf.GgmlType) usize {
    return if (t == .q8p or (t.packedGateUp() and t != .z_gu_iq3xxs)) 32 else 16;
}

/// Map native block bytes to field-specific planes across a tile.
pub fn fieldOffset(t: gguf.GgmlType, row: usize, byte: usize) usize {
    if (t == .z_gu_iq1_m) {
        if (byte < 32) return 32 * row + byte;
        if (byte < 48) return 1024 + 16 * row + byte - 32;
        return 1536 + 8 * row + byte - 48;
    }
    if (t == .z_dn_nvfp4) {
        if (byte < 4) return 4 * row + byte;
        return 64 + 32 * row + byte - 4;
    }
    if (byte < 2) return 2 * row + byte;
    switch (t) {
        .z_gu_iq3xxs => {
            if (byte < 66) return 32 + 64 * row + byte - 2;
            return 1056 + 32 * row + byte - 66;
        },
        .z_gu_iq2_s => {
            if (byte < 34) return 64 + 32 * row + byte - 2;
            if (byte < 66) return 1088 + 32 * row + byte - 34;
            if (byte < 74) return 2112 + 8 * row + byte - 66;
            return 2368 + 8 * row + byte - 74;
        },
        .z_gu_iq2_xxs => {
            const at = byte - 2;
            return 64 + 32 * row + ((at & 4) * 256) + (at / 8) * 4 + (at & 3);
        },
        .z_gu_iq2_xs => {
            if (byte < 66) return 64 + 64 * row + byte - 2;
            return 2112 + 8 * row + byte - 66;
        },
        .z_gu_iq1_s => {
            if (byte < 34) return 64 + 32 * row + byte - 2;
            return 1088 + 16 * row + byte - 34;
        },
        else => return 32 + 16 * row + byte - 2,
    }
}

pub fn packTile(t: gguf.GgmlType, row_bytes: usize, src: []const u8, dst: []u8) void {
    const tile_rows = tileRows(t);
    const bb = t.blockBytes();
    for (0..row_bytes / bb) |block| {
        const plane = dst[block * bb * tile_rows ..][0 .. bb * tile_rows];
        for (0..tile_rows) |row| {
            const raw = src[row * row_bytes + block * bb ..][0..bb];
            for (raw, 0..) |byte, b| plane[fieldOffset(t, row, b)] = byte;
            if (t == .z_dn_q2_0) {
                for (0..16) |i| {
                    var transposed: u8 = 0;
                    for (0..4) |j| {
                        const source = raw[2 + (i & ~@as(usize, 3)) + j];
                        transposed |= ((source >> @as(u3, @intCast((i & 3) * 2))) & 3) << @as(u3, @intCast(j * 2));
                    }
                    plane[fieldOffset(t, row, 2 + i)] = transposed;
                }
            }
        }
    }
}

fn packAttentionTile(cols: usize, src: []const u8, dst: []u8, rng: std.Random) !void {
    for (0..cols / 32) |block| {
        const plane = dst[block * 1088 ..][0..1088];
        for (0..32) |row| {
            const raw = src[(row * cols + block * 32) * 2 ..][0..64];
            var values: [32]f32 = undefined;
            var max_abs: f32 = 0;
            for (&values, 0..) |*value, i| {
                value.* = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little))));
                if (!std.math.isFinite(value.*)) return error.InvalidAttentionWeight;
                max_abs = @max(max_abs, @abs(value.*));
            }
            const scale: f16 = @floatCast(max_abs / 127.0);
            std.mem.writeInt(u16, plane[row * 2 ..][0..2], @bitCast(scale), .little);
            const inv = if (scale == 0) 0.0 else 1.0 / @as(f32, scale);
            for (values, plane[64 + row * 32 ..][0..32]) |value, *q| {
                // Nearest rounding can erase a sub-code update on quantized
                // source weights. Seeded stochastic rounding keeps that
                // small change unbiased while producing reproducible files.
                const rounded = @floor(value * inv + rng.float(f32));
                q.* = @bitCast(@as(i8, @intFromFloat(@max(-127, @min(127, rounded)))));
            }
        }
    }
}

fn typeFor(info: gguf.TensorInfo) gguf.GgmlType {
    if (info.ggml_type == .f16 and info.n_dims == 2 and info.cols() % 32 == 0 and
        info.rows() % 32 == 0 and std.mem.startsWith(u8, info.name, "blk."))
    {
        for ([_][]const u8{ ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_gate.weight", ".attn_output.weight" }) |suffix| {
            if (std.mem.endsWith(u8, info.name, suffix)) return .q8p;
        }
    }
    if (info.n_dims != 3 or info.experts() != 128 or info.rows() != 2304) return info.ggml_type;
    if (std.mem.endsWith(u8, info.name, ".ffn_down_exps.weight") and info.cols() == 1152) {
        return switch (info.ggml_type) {
            .q2_0 => .z_dn_q2_0,
            .iq4_nl => .z_dn_iq4_nl,
            .nvfp4 => .z_dn_nvfp4,
            else => info.ggml_type,
        };
    }
    if (std.mem.endsWith(u8, info.name, ".ffn_gate_up_exps.weight") and info.cols() == 2304) {
        return switch (info.ggml_type) {
            .iq2_s => .z_gu_iq2_s,
            .iq2_xxs => .z_gu_iq2_xxs,
            .iq2_xs => .z_gu_iq2_xs,
            .iq1_s => .z_gu_iq1_s,
            .iq1_m => .z_gu_iq1_m,
            .iq3_xxs => .z_gu_iq3xxs,
            else => info.ggml_type,
        };
    }
    return info.ggml_type;
}

fn int(file: std.Io.File, io: std.Io, comptime T: type, value: T) !void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, .little);
    try file.writeStreamingAll(io, &bytes);
}

fn str(file: std.Io.File, io: std.Io, value: []const u8) !void {
    try int(file, io, u64, value.len);
    try file.writeStreamingAll(io, value);
}

fn pad(file: std.Io.File, io: std.Io, offset: u64) !void {
    const zeros: [alignment]u8 = @splat(0);
    const len: usize = @intCast(std.mem.alignForward(u64, offset, alignment) - offset);
    if (len != 0) try file.writeStreamingAll(io, zeros[0..len]);
}

pub fn pack(io: std.Io, alloc: std.mem.Allocator, input: []const u8, output: []const u8) !void {
    var source = try gguf.GgufFile.open(io, alloc, input);
    defer source.close();
    try source.validateTypes();
    if (source.tensor_data_base > source.mappedBytes()) return error.InvalidGguf;
    var packed_count: usize = 0;
    var attention_count: usize = 0;
    var saved_bytes: u64 = 0;
    for (source.tensor_list.items) |info| {
        if (info.ggml_type != info.ggml_type.native()) return error.AlreadyPacked;
        const t = typeFor(info);
        if (t.packedExpert()) packed_count += 1;
        if (t == .q8p) {
            attention_count += 1;
            saved_bytes += info.byte_size - t.tensorBytes(info.dims[0..info.n_dims]);
        }
        if (info.data_offset > source.mappedBytes() - source.tensor_data_base or
            info.byte_size > source.mappedBytes() - source.tensor_data_base - info.data_offset)
            return error.InvalidGguf;
    }
    if (packed_count == 0 and attention_count == 0) return error.NoPackableTensors;
    const dir = std.Io.Dir.cwd();
    const file = try dir.createFile(io, output, .{ .exclusive = true });
    errdefer dir.deleteFile(io, output) catch {};
    defer file.close(io);
    const raw = source.mmap.memory;
    try file.writeStreamingAll(io, "GGUF");
    try int(file, io, u32, 3);
    try int(file, io, u64, source.tensor_list.items.len);
    const original_kvs = std.mem.readInt(u64, raw[16..24], .little);
    try int(file, io, u64, original_kvs + @intFromBool(source.alignment_value_offset == null));
    var header_len: u64 = source.metadata_end;
    if (source.alignment_value_offset) |off| {
        try file.writeStreamingAll(io, raw[24..off]);
        try int(file, io, u32, alignment);
        try file.writeStreamingAll(io, raw[off + 4 .. source.metadata_end]);
    } else {
        try file.writeStreamingAll(io, raw[24..source.metadata_end]);
        try str(file, io, "general.alignment");
        try int(file, io, u32, 4);
        try int(file, io, u32, alignment);
        header_len += 16 + "general.alignment".len;
    }
    var offset: u64 = 0;
    for (source.tensor_list.items) |info| {
        if (info.n_dims == 0 or info.n_dims > info.dims.len) return error.InvalidGguf;
        try str(file, io, info.name);
        try int(file, io, u32, info.n_dims);
        for (info.dims[0..info.n_dims]) |dim| try int(file, io, u64, dim);
        const t = typeFor(info);
        try int(file, io, u32, @backingInt(t));
        try int(file, io, u64, offset);
        header_len += 24 + info.name.len + 8 * @as(u64, info.n_dims);
        offset = std.mem.alignForward(u64, offset + t.tensorBytes(info.dims[0..info.n_dims]), alignment);
    }
    try pad(file, io, header_len);
    const scratch = try alloc.alloc(u8, 2 * 1024 * 1024);
    defer alloc.free(scratch);
    var attention_rng = std.Random.DefaultPrng.init(0x513850);
    for (source.tensor_list.items, 0..) |info, index| {
        const t = typeFor(info);
        const tensor = source.tensorSlice(info);
        if (t == .q8p) {
            const cols: usize = @intCast(info.cols());
            const src_tile_bytes = cols * 32 * 2;
            const dst_tile_bytes = cols * 34;
            for (0..@as(usize, @intCast(info.rows() / 32))) |tile| {
                try packAttentionTile(cols, tensor[tile * src_tile_bytes ..][0..src_tile_bytes], scratch[0..dst_tile_bytes], attention_rng.random());
                try file.writeStreamingAll(io, scratch[0..dst_tile_bytes]);
            }
        } else if (t.packedExpert()) {
            const rb: usize = @intCast(t.rowBytes(info.cols()));
            const tile_bytes = rb * tileRows(t);
            const chunk_bytes = scratch.len / tile_bytes * tile_bytes;
            var at: usize = 0;
            while (at < tensor.len) {
                const len = @min(chunk_bytes, tensor.len - at);
                var tile: usize = 0;
                while (tile < len) : (tile += tile_bytes) {
                    packTile(t, rb, tensor[at + tile ..][0..tile_bytes], scratch[tile..][0..tile_bytes]);
                }
                try file.writeStreamingAll(io, scratch[0..len]);
                at += len;
            }
        } else {
            var at: usize = 0;
            while (at < tensor.len) {
                const len = @min(scratch.len, tensor.len - at);
                try file.writeStreamingAll(io, tensor[at..][0..len]);
                at += len;
            }
        }
        if (index + 1 < source.tensor_list.items.len) try pad(file, io, t.tensorBytes(info.dims[0..info.n_dims]));
    }
    try file.sync(io);
    std.debug.print("Packed {d} expert tensors and {d} Q8P attention matrices into {s} ({d} bytes saved)\n", .{ packed_count, attention_count, output, saved_bytes });
}
