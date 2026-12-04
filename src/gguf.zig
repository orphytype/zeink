const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

/// Win32: (HANDLE)-1 / -1 working-set sizes trim every non-locked page from
/// the process working set. File-backed GGUF pages and pinned Level Zero Host
/// USM (locked) is untouched, so this only drops the redundant mmap resident
/// set after all weights have been copied into GDDR6.
extern "kernel32" fn SetProcessWorkingSetSize(hProcess: ?*anyopaque, dwMinimumWorkingSetSize: usize, dwMaximumWorkingSetSize: usize) c_int;
extern "kernel32" fn GetCurrentProcess() ?*anyopaque;

/// Closed-set GGML tensor quantization types used by Inkling-2-Mini-GSQ-RCO-IQ3_S,
/// Inkling-2-Mini-DFlash2-Draft-Q8_0, and mmproj-Inkling-2-Mini-BF16.
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq1_m = 29,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    bf16 = 30,
    nvfp4 = 40,
    q2_0 = 42,
    z_dn_q2_0 = 100,
    z_dn_iq4_nl = 101,
    z_gu_iq2_s = 102,
    z_gu_iq2_xxs = 103,
    z_gu_iq2_xs = 104,
    z_gu_iq1_s = 105,
    z_gu_iq1_m = 106,
    z_dn_nvfp4 = 107,
    q8p = 108,
    z_gu_iq3xxs = 109,
    _,

    pub fn native(self: GgmlType) GgmlType {
        return switch (self) {
            .z_dn_q2_0 => .q2_0,
            .z_dn_iq4_nl => .iq4_nl,
            .z_dn_nvfp4 => .nvfp4,
            .z_gu_iq2_s => .iq2_s,
            .z_gu_iq2_xxs => .iq2_xxs,
            .z_gu_iq2_xs => .iq2_xs,
            .z_gu_iq1_s => .iq1_s,
            .z_gu_iq1_m => .iq1_m,
            .z_gu_iq3xxs => .iq3_xxs,
            .q8p => .q8_0,
            else => self,
        };
    }

    pub fn packedExpert(self: GgmlType) bool {
        return self != .q8p and self != self.native();
    }

    pub fn packedGateUp(self: GgmlType) bool {
        return switch (self) {
            .z_gu_iq2_s, .z_gu_iq2_xxs, .z_gu_iq2_xs, .z_gu_iq1_s, .z_gu_iq1_m, .z_gu_iq3xxs => true,
            else => false,
        };
    }

    pub fn blockElems(self: GgmlType) u32 {
        return switch (self.native()) {
            .f32, .f16, .bf16 => 1,
            .q8_0, .iq4_nl => 32,
            .q2_0, .nvfp4 => 64,
            .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq1_m, .iq3_s, .iq2_s, .iq4_xs => 256,
            else => 0,
        };
    }

    pub fn blockBytes(self: GgmlType) u32 {
        return switch (self.native()) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q8_0 => 34,
            .iq4_nl => 18,
            .q2_0 => 18,
            .nvfp4 => 36,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq2_s => 82,
            .iq3_xxs => 98,
            .iq3_s => 110,
            .iq1_s => 50,
            .iq1_m => 56,
            .iq4_xs => 136,
            else => 0,
        };
    }

    pub fn rowBytes(self: GgmlType, cols: u64) u64 {
        const be = self.blockElems();
        const bb = self.blockBytes();
        if (be == 0 or cols % be != 0) return 0;
        return (cols / be) * bb;
    }

    pub fn tensorBytes(self: GgmlType, dims: []const u64) u64 {
        if (dims.len == 0) return 0;
        var rows: u64 = 1;
        for (dims[1..]) |d| rows *= d;
        return self.rowBytes(dims[0]) * rows;
    }
};

pub const KvValue = union(enum) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    str: []const u8,
    u64: u64,
    i64: i64,
    f64: f64,
    array_raw: struct { elem_type: u32, count: u64, data_off: usize, data_len: usize },
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    data_offset: u64, // relative to tensor_data_base
    byte_size: u64,

    pub fn cols(self: TensorInfo) u64 {
        return self.dims[0];
    }
    pub fn rows(self: TensorInfo) u64 {
        return if (self.n_dims >= 2) self.dims[1] else 1;
    }
    pub fn experts(self: TensorInfo) u64 {
        return if (self.n_dims >= 3) self.dims[2] else 1;
    }
};

pub const GgufFile = struct {
    file: Io.File,
    mmap: Io.File.MemoryMap,
    io: Io,
    allocator: Allocator,
    version: u32,
    alignment: u64,
    tensor_data_base: u64,
    metadata_end: usize,
    alignment_value_offset: ?usize,
    kvs: std.StringHashMapUnmanaged(KvValue),
    tensors: std.StringHashMapUnmanaged(TensorInfo),
    tensor_list: std.ArrayList(TensorInfo),

    pub fn open(io: Io, allocator: Allocator, path: []const u8) !GgufFile {
        const file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);
        const st = try file.stat(io);
        if (st.size < 24) return error.InvalidGguf;

        var mm = try Io.File.MemoryMap.create(io, file, .{
            .len = @intCast(st.size),
            .protection = .{ .read = true, .write = false },
            .populate = false,
        });
        errdefer mm.destroy(io);

        const buf: []const u8 = mm.memory;
        if (!std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;

        var pos: usize = 4;
        const ver = readInt(u32, buf, &pos);
        if (ver < 2 or ver > 3) return error.UnsupportedGgufVersion;
        const n_tensors = readInt(u64, buf, &pos);
        const n_kv = readInt(u64, buf, &pos);

        var kvs: std.StringHashMapUnmanaged(KvValue) = .{};
        errdefer kvs.deinit(allocator);
        try kvs.ensureTotalCapacity(allocator, @intCast(n_kv));

        var alignment: u64 = 32;
        var alignment_value_offset: ?usize = null;
        var ki: u64 = 0;
        while (ki < n_kv) : (ki += 1) {
            const key = try readStr(buf, &pos);
            const vtype = readInt(u32, buf, &pos);
            const value_offset = pos;
            const val = try parseValue(buf, &pos, vtype);
            if (std.mem.eql(u8, key, "general.alignment")) {
                if (val != .u32) return error.InvalidGguf;
                alignment = val.u32;
                alignment_value_offset = value_offset;
            }
            kvs.putAssumeCapacity(key, val);
        }

        const metadata_end = pos;
        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .{};
        errdefer tensors.deinit(allocator);
        try tensors.ensureTotalCapacity(allocator, @intCast(n_tensors));

        var tensor_list: std.ArrayList(TensorInfo) = .empty;
        errdefer tensor_list.deinit(allocator);
        try tensor_list.ensureTotalCapacity(allocator, @intCast(n_tensors));

        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = try readStr(buf, &pos);
            const nd = readInt(u32, buf, &pos);
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            var d: u32 = 0;
            while (d < nd) : (d += 1) {
                const dim = readInt(u64, buf, &pos);
                if (d < 4) dims[d] = dim;
            }
            const t_raw = readInt(u32, buf, &pos);
            const off = readInt(u64, buf, &pos);
            const gt: GgmlType = @fromBackingInt(@intCast(t_raw));
            const byte_sz = gt.tensorBytes(dims[0..@min(nd, 4)]);
            const info: TensorInfo = .{
                .name = name,
                .n_dims = nd,
                .dims = dims,
                .ggml_type = gt,
                .data_offset = off,
                .byte_size = byte_sz,
            };
            tensors.putAssumeCapacity(name, info);
            tensor_list.appendAssumeCapacity(info);
        }

        const base = std.mem.alignForward(u64, @as(u64, pos), alignment);
        return .{
            .file = file,
            .mmap = mm,
            .io = io,
            .allocator = allocator,
            .version = ver,
            .alignment = alignment,
            .tensor_data_base = base,
            .metadata_end = metadata_end,
            .alignment_value_offset = alignment_value_offset,
            .kvs = kvs,
            .tensors = tensors,
            .tensor_list = tensor_list,
        };
    }

    pub fn close(self: *GgufFile) void {
        self.tensor_list.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.kvs.deinit(self.allocator);
        self.mmap.destroy(self.io);
        self.file.close(self.io);
    }

    pub fn mappedBytes(self: *const GgufFile) usize {
        return self.mmap.memory.len;
    }

    /// Release the physical RAM backing a fully VRAM-resident GGUF while
    /// keeping the virtual mapping valid (cold-layer fallbacks can re-read it).
    /// Call only after all needed tensors have been uploaded to GDDR6.
    pub fn trimResidentPages(self: *const GgufFile) void {
        _ = self;
        if (@import("builtin").os.tag != .windows) return;
        const trim: usize = @bitCast(@as(isize, -1));
        _ = SetProcessWorkingSetSize(GetCurrentProcess(), trim, trim);
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn tensorSlice(self: *const GgufFile, info: TensorInfo) []const u8 {
        const start: usize = @intCast(self.tensor_data_base + info.data_offset);
        const len: usize = @intCast(info.byte_size);
        return self.mmap.memory[start .. start + len];
    }

    /// Fail loudly instead of silently reading an unsupported quantization as
    /// zero-stride / wrong-codec data.
    pub fn validateTypes(self: *const GgufFile) !void {
        for (self.tensor_list.items) |ti| {
            if (ti.ggml_type.blockElems() == 0 or ti.ggml_type.blockBytes() == 0)
                return error.UnsupportedQuantType;
        }
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .u32 => |x| x,
            .i32 => |x| @intCast(x),
            .u64 => |x| @intCast(x),
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .f32 => |x| x,
            .f64 => |x| @floatCast(x),
            else => null,
        };
    }

    pub fn getStr(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.kvs.get(key) orelse return null;
        return switch (v) {
            .str => |s| s,
            else => null,
        };
    }

    pub fn getBool(self: *const GgufFile, key: []const u8) ?bool {
        const value = self.kvs.get(key) orelse return null;
        return if (value == .bool) value.bool else null;
    }

    pub fn readI32Array(self: *const GgufFile, key: []const u8, out: []i32) !void {
        const value = self.kvs.get(key) orelse return error.MissingKey;
        if (value != .array_raw or value.array_raw.elem_type != 5 or
            value.array_raw.count != out.len) return error.InvalidType;
        var pos = value.array_raw.data_off;
        for (out) |*item| item.* = readInt(i32, self.mmap.memory, &pos);
    }

    /// Iterate a string array KV (e.g. `tokenizer.ggml.tokens` or `tokenizer.ggml.merges`) without copying.
    pub fn readStringArray(self: *const GgufFile, key: []const u8, allocator: Allocator) ![][]const u8 {
        const v = self.kvs.get(key) orelse return error.MissingKey;
        if (v != .array_raw or v.array_raw.elem_type != 8) return error.InvalidType;
        const cnt: usize = @intCast(v.array_raw.count);
        const out = try allocator.alloc([]const u8, cnt);
        var pos = v.array_raw.data_off;
        for (0..cnt) |i| {
            out[i] = try readStr(self.mmap.memory, &pos);
        }
        return out;
    }

    pub fn readBoolArray(self: *const GgufFile, key: []const u8, out_buf: []bool) !usize {
        const v = self.kvs.get(key) orelse return error.MissingKey;
        if (v != .array_raw or v.array_raw.elem_type != 7) return error.InvalidType;
        const cnt: usize = @min(@as(usize, @intCast(v.array_raw.count)), out_buf.len);
        for (0..cnt) |i| {
            out_buf[i] = self.mmap.memory[v.array_raw.data_off + i] != 0;
        }
        return cnt;
    }
};

fn readInt(comptime T: type, buf: []const u8, pos: *usize) T {
    const n = @sizeOf(T);
    const val = std.mem.readInt(T, buf[pos.*..][0..n], .little);
    pos.* += n;
    return val;
}

fn readFloat(comptime T: type, buf: []const u8, pos: *usize) T {
    const U = if (T == f32) u32 else u64;
    return @bitCast(readInt(U, buf, pos));
}

fn readStr(buf: []const u8, pos: *usize) ![]const u8 {
    const len: usize = @intCast(readInt(u64, buf, pos));
    if (pos.* + len > buf.len) return error.TruncatedGguf;
    const s = buf[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

fn skipValue(buf: []const u8, pos: *usize, vtype: u32) !void {
    switch (vtype) {
        0, 1, 7 => pos.* += 1,
        2, 3 => pos.* += 2,
        4, 5, 6 => pos.* += 4,
        10, 11, 12 => pos.* += 8,
        8 => _ = try readStr(buf, pos),
        9 => {
            const et = readInt(u32, buf, pos);
            const cnt = readInt(u64, buf, pos);
            const fixed: usize = switch (et) {
                0, 1, 7 => 1,
                2, 3 => 2,
                4, 5, 6 => 4,
                10, 11, 12 => 8,
                else => 0,
            };
            if (fixed > 0) {
                pos.* += fixed * @as(usize, @intCast(cnt));
            } else {
                var i: u64 = 0;
                while (i < cnt) : (i += 1) try skipValue(buf, pos, et);
            }
        },
        else => return error.InvalidGgufValueType,
    }
}

fn parseValue(buf: []const u8, pos: *usize, vtype: u32) !KvValue {
    return switch (vtype) {
        0 => .{ .u8 = readInt(u8, buf, pos) },
        1 => .{ .i8 = readInt(i8, buf, pos) },
        2 => .{ .u16 = readInt(u16, buf, pos) },
        3 => .{ .i16 = readInt(i16, buf, pos) },
        4 => .{ .u32 = readInt(u32, buf, pos) },
        5 => .{ .i32 = readInt(i32, buf, pos) },
        6 => .{ .f32 = readFloat(f32, buf, pos) },
        7 => .{ .bool = readInt(u8, buf, pos) != 0 },
        8 => .{ .str = try readStr(buf, pos) },
        10 => .{ .u64 = readInt(u64, buf, pos) },
        11 => .{ .i64 = readInt(i64, buf, pos) },
        12 => .{ .f64 = readFloat(f64, buf, pos) },
        9 => {
            const et = readInt(u32, buf, pos);
            const cnt = readInt(u64, buf, pos);
            const start = pos.*;
            const fixed: usize = switch (et) {
                0, 1, 7 => 1,
                2, 3 => 2,
                4, 5, 6 => 4,
                10, 11, 12 => 8,
                else => 0,
            };
            if (fixed > 0) {
                pos.* += fixed * @as(usize, @intCast(cnt));
            } else {
                var i: u64 = 0;
                while (i < cnt) : (i += 1) try skipValue(buf, pos, et);
            }
            return .{ .array_raw = .{
                .elem_type = et,
                .count = cnt,
                .data_off = start,
                .data_len = pos.* - start,
            } };
        },
        else => error.InvalidGgufValueType,
    };
}
