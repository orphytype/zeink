const std = @import("std");
const vis = @import("vision.zig");

/// Synthetic QA bitmap: 800x600 RGBA8, every scanline PNG-Paeth filtered.
/// Four unambiguous corners (blue TL, yellow TR, green BL, red circle BR) make
/// channel-order, stride, transpose and non-square-grid bugs impossible to hide.
pub const QA_WIDTH: usize = 800;
pub const QA_HEIGHT: usize = 600;

/// The reference Inkling 2 vision preprocessor pads every image to a multiple
/// of `patch_size * merge_size` (20 * 2 = 40) and normalizes with mean/std 0.5.
pub const ALIGN: usize = 40;
pub const PATCH: usize = 20;
pub const MERGE: usize = 2;

/// Upper bound for decoded image area. Keeps the ephemeral ViT arena inside
/// the 640 MiB elastic reservation while still allowing detailed screenshots.
pub const MAX_PIXELS: usize = 1024 * 1024;

pub const Decoded = struct {
    pixels: []u8, // interleaved RGB, width * height * 3
    width: usize,
    height: usize,

    pub fn deinit(self: *Decoded, alloc: std.mem.Allocator) void {
        alloc.free(self.pixels);
    }
};

extern fn stbi_load_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: *c_int,
    y: *c_int,
    channels_in_file: *c_int,
    desired_channels: c_int,
) ?[*]u8;
extern fn stbi_image_free(retval_from_stbi_load: ?*anyopaque) void;
extern fn stbi_failure_reason() ?[*:0]const u8;

/// Decode PNG/JPEG/BMP/GIF/TGA bytes into interleaved RGB.
pub fn decode(alloc: std.mem.Allocator, bytes: []const u8) !Decoded {
    if (bytes.len == 0) return error.EmptyImage;
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    const ptr = stbi_load_from_memory(
        bytes.ptr,
        @intCast(bytes.len),
        &w,
        &h,
        &channels,
        3,
    ) orelse {
        if (stbi_failure_reason()) |reason| {
            std.debug.print("[zeink] image decode failed: {s}\n", .{std.mem.sliceTo(reason, 0)});
        }
        return error.InvalidImage;
    };
    defer stbi_image_free(ptr);
    if (w <= 0 or h <= 0) return error.InvalidImage;

    const width: usize = @intCast(w);
    const height: usize = @intCast(h);
    const n = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    const pixels = try alloc.alloc(u8, n);
    @memcpy(pixels, ptr[0..n]);
    return .{ .pixels = pixels, .width = width, .height = height };
}

/// Resolve an OpenAI image URL into raw bytes. Supported forms:
///   data:image/png;base64,....
///   file:///C:/path/to/image.png
///   images/example.png
///   raw base64
pub fn loadBytes(alloc: std.mem.Allocator, io: std.Io, url: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, url, "data:")) {
        const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidDataUri;
        const meta = url[5..comma];
        const payload = url[comma + 1 ..];
        if (!std.mem.endsWith(u8, meta, ";base64")) return error.UnsupportedDataUri;
        return decodeBase64(alloc, payload);
    }
    if (std.mem.startsWith(u8, url, "http://") or std.mem.startsWith(u8, url, "https://")) {
        return error.RemoteImageUnsupported;
    }
    if (std.mem.startsWith(u8, url, "file://")) {
        const path = url["file://".len..];
        return std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(64 * 1024 * 1024));
    }

    // Existing local path, otherwise assume raw base64.
    if (std.Io.Dir.cwd().readFileAlloc(io, url, alloc, .limited(64 * 1024 * 1024))) |bytes| {
        return bytes;
    } else |_| {}
    return decodeBase64(alloc, url);
}

fn decodeBase64(alloc: std.mem.Allocator, payload: []const u8) ![]u8 {
    const decoder = std.base64.standard.Decoder;
    const size = decoder.calcSizeForSlice(payload) catch return error.InvalidBase64;
    const out = try alloc.alloc(u8, size);
    errdefer alloc.free(out);
    decoder.decode(out, payload) catch return error.InvalidBase64;
    return out;
}

pub const Preprocessed = struct {
    rgb: []f32, // [pad_h, pad_w, 3], normalized to [-1, 1]
    width: usize,
    height: usize,
    n_tokens: usize,

    pub fn deinit(self: *Preprocessed, alloc: std.mem.Allocator) void {
        alloc.free(self.rgb);
    }
};

/// Resize (if needed), pad to a 40-pixel grid with -1, and normalize to [-1, 1].
pub fn preprocess(alloc: std.mem.Allocator, img: Decoded) !Preprocessed {
    if (img.width == 0 or img.height == 0) return error.InvalidImage;

    var tw = img.width;
    var th = img.height;
    const area = try std.math.mul(usize, img.width, img.height);
    if (area > MAX_PIXELS) {
        const scale = @sqrt(@as(f64, @floatFromInt(MAX_PIXELS)) / @as(f64, @floatFromInt(area)));
        tw = @max(1, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(img.width)) * scale))));
        th = @max(1, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(img.height)) * scale))));
    }

    const pad_w = alignUp(tw, ALIGN);
    const pad_h = alignUp(th, ALIGN);
    const rgb = try alloc.alloc(f32, pad_w * pad_h * 3);
    errdefer alloc.free(rgb);
    @memset(rgb, -1.0);

    const x_scale = @as(f64, @floatFromInt(img.width)) / @as(f64, @floatFromInt(tw));
    const y_scale = @as(f64, @floatFromInt(img.height)) / @as(f64, @floatFromInt(th));

    for (0..th) |y| {
        const sy = (@as(f64, @floatFromInt(y)) + 0.5) * y_scale - 0.5;
        const y0 = clampIndex(@floor(sy), img.height);
        const y1 = @min(y0 + 1, img.height - 1);
        const wy: f32 = @floatCast(@max(0.0, @min(1.0, sy - @floor(sy))));
        for (0..tw) |x| {
            const sx = (@as(f64, @floatFromInt(x)) + 0.5) * x_scale - 0.5;
            const x0 = clampIndex(@floor(sx), img.width);
            const x1 = @min(x0 + 1, img.width - 1);
            const wx: f32 = @floatCast(@max(0.0, @min(1.0, sx - @floor(sx))));
            const dst = (y * pad_w + x) * 3;
            for (0..3) |c| {
                const p00 = @as(f32, @floatFromInt(img.pixels[(y0 * img.width + x0) * 3 + c]));
                const p01 = @as(f32, @floatFromInt(img.pixels[(y0 * img.width + x1) * 3 + c]));
                const p10 = @as(f32, @floatFromInt(img.pixels[(y1 * img.width + x0) * 3 + c]));
                const p11 = @as(f32, @floatFromInt(img.pixels[(y1 * img.width + x1) * 3 + c]));
                const top = p00 + (p01 - p00) * wx;
                const bot = p10 + (p11 - p10) * wx;
                const value = top + (bot - top) * wy;
                rgb[dst + c] = value / 127.5 - 1.0;
            }
        }
    }

    return .{
        .rgb = rgb,
        .width = pad_w,
        .height = pad_h,
        .n_tokens = (pad_w / ALIGN) * (pad_h / ALIGN),
    };
}

/// Decode + preprocess + run the native Xe2 vision encoder.
pub fn encode(
    alloc: std.mem.Allocator,
    venc: *vis.VisionEncoder,
    bytes: []const u8,
) !struct { embeds: []f32, n_tokens: usize } {
    var img = try decode(alloc, bytes);
    defer img.deinit(alloc);
    var pp = try preprocess(alloc, img);
    defer pp.deinit(alloc);
    const res = try venc.encodeRgbEphemeral(alloc, pp.rgb, pp.width, pp.height);
    if (res.n_tokens != pp.n_tokens) {
        alloc.free(res.embeds);
        return error.VisionTokenMismatch;
    }
    return .{ .embeds = res.embeds, .n_tokens = res.n_tokens };
}

fn alignUp(value: usize, alignment: usize) usize {
    // 40 (patch 20 * merge 2) is not a power of two, so alignForward's
    // bitmask implementation is invalid here.
    return std.mem.alignForwardAnyAlign(usize, value, alignment);
}

fn clampIndex(value: f64, limit: usize) usize {
    if (value <= 0.0) return 0;
    const i: usize = @intFromFloat(value);
    return @min(i, limit - 1);
}

fn adler32(bytes: []const u8) u32 {
    var a: u32 = 1;
    var b: u32 = 0;
    for (bytes) |v| {
        a = (a + v) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

fn writeBe32(out: *std.ArrayList(u8), alloc: std.mem.Allocator, v: u32) !void {
    try out.appendSlice(alloc, &.{ @truncate(v >> 24), @truncate(v >> 16), @truncate(v >> 8), @truncate(v) });
}

fn pngChunk(out: *std.ArrayList(u8), alloc: std.mem.Allocator, kind: *const [4]u8, payload: []const u8) !void {
    try writeBe32(out, alloc, @intCast(payload.len));
    try out.appendSlice(alloc, kind);
    try out.appendSlice(alloc, payload);
    var crc = std.hash.Crc32.init();
    crc.update(kind);
    crc.update(payload);
    try writeBe32(out, alloc, crc.final());
}

/// RGBA8 pixel for the QA bitmap: four solid corners on a light-gray field.
pub fn qaPixel(x: usize, y: usize) [4]u8 {
    if (x < 240 and y < 240) return .{ 0, 0, 255, 255 }; // blue top-left
    if (x >= QA_WIDTH - 240 and y < 240) return .{ 255, 255, 0, 255 }; // yellow top-right
    if (x < 240 and y >= QA_HEIGHT - 240) return .{ 0, 255, 0, 255 }; // green bottom-left
    // Red circle in the bottom-right corner.
    if (cx2(x, QA_WIDTH) * cx2(x, QA_WIDTH) + cy2(y, QA_HEIGHT) * cy2(y, QA_HEIGHT) < 120 * 120)
        return .{ 255, 0, 0, 255 };
    return .{ 200, 200, 200, 255 };
}

fn cx2(x: usize, w: usize) i64 {
    return @as(i64, @intCast(x)) - @as(i64, @intCast(w)) + 120;
}
fn cy2(y: usize, h: usize) i64 {
    return @as(i64, @intCast(y)) - @as(i64, @intCast(h)) + 120;
}

fn paeth(a: u8, b: u8, c: u8) u8 {
    const pa = @abs(@as(i16, b) - @as(i16, c));
    const pb = @abs(@as(i16, a) - @as(i16, c));
    const pc = @abs(@as(i16, a) + @as(i16, b) - 2 * @as(i16, c));
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

/// Build a real PNG (color type 6, 8-bit RGBA) with Paeth row filters and a
/// stored-deflate zlib stream. No external encoder/PIL needed by --vision-test.
pub fn makeQaPng(alloc: std.mem.Allocator) ![]u8 {
    const raw_len = QA_HEIGHT * (1 + QA_WIDTH * 4);
    var raw = try alloc.alloc(u8, raw_len);
    defer alloc.free(raw);
    for (0..QA_HEIGHT) |y| {
        const row_off = y * (1 + QA_WIDTH * 4);
        raw[row_off] = 4; // Paeth filter
        for (0..QA_WIDTH) |x| {
            const px = qaPixel(x, y);
            const left: [4]u8 = if (x == 0) .{ 0, 0, 0, 0 } else qaPixel(x - 1, y);
            const up: [4]u8 = if (y == 0) .{ 0, 0, 0, 0 } else qaPixel(x, y - 1);
            const ul: [4]u8 = if (x == 0 or y == 0) .{ 0, 0, 0, 0 } else qaPixel(x - 1, y - 1);
            for (0..4) |c| {
                const predict = paeth(left[c], up[c], ul[c]);
                raw[row_off + 1 + x * 4 + c] = px[c] -% predict;
            }
        }
    }

    var z = std.ArrayList(u8).empty;
    errdefer z.deinit(alloc);
    try z.appendSlice(alloc, &.{ 0x78, 0x01 }); // zlib header, no compression
    // Stored deflate blocks are limited to 65535 bytes; 800x600 RGBA needs ~29.
    var off: usize = 0;
    while (off < raw.len) {
        const n = @min(@as(usize, 65535), raw.len - off);
        const last = off + n == raw.len;
        const len: u16 = @intCast(n);
        try z.append(alloc, if (last) 0x01 else 0x00);
        try z.appendSlice(alloc, &.{ @truncate(len), @truncate(len >> 8), @truncate(~len), @truncate((~len) >> 8) });
        try z.appendSlice(alloc, raw[off .. off + n]);
        off += n;
    }
    const ad = adler32(raw);
    try writeBe32(&z, alloc, ad);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], QA_WIDTH, .big);
    std.mem.writeInt(u32, ihdr[4..8], QA_HEIGHT, .big);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA8
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try pngChunk(&out, alloc, "IHDR", &ihdr);
    try pngChunk(&out, alloc, "IDAT", z.items);
    try pngChunk(&out, alloc, "IEND", &.{});
    z.deinit(alloc);
    return out.toOwnedSlice(alloc);
}

/// Verify the QA bitmap survived decoding with exact channel values and the
/// non-square 800x600 -> 300-token ViT grid. Returns the token count.
pub fn verifyQaBitmap(alloc: std.mem.Allocator, bytes: []const u8) !usize {
    var img = try decode(alloc, bytes);
    defer img.deinit(alloc);
    if (img.width != QA_WIDTH or img.height != QA_HEIGHT) return error.QaGeometryMismatch;
    const samples = [_]struct { x: usize, y: usize, rgb: [3]u8 }{
        .{ .x = 40, .y = 40, .rgb = .{ 0, 0, 255 } },
        .{ .x = QA_WIDTH - 40, .y = 40, .rgb = .{ 255, 255, 0 } },
        .{ .x = 40, .y = QA_HEIGHT - 40, .rgb = .{ 0, 255, 0 } },
        .{ .x = QA_WIDTH - 120, .y = QA_HEIGHT - 120, .rgb = .{ 255, 0, 0 } },
    };
    for (samples) |s| {
        const at = (s.y * img.width + s.x) * 3;
        if (!std.mem.eql(u8, img.pixels[at .. at + 3], &s.rgb)) return error.QaPixelMismatch;
    }
    var pp = try preprocess(alloc, img);
    defer pp.deinit(alloc);
    if (pp.n_tokens != 300) return error.QaTokenMismatch;
    // Normalization must be (v / 127.5) - 1 with RGB channel order preserved.
    const blue_at = (40 * pp.width + 40) * 3;
    if (@abs(pp.rgb[blue_at + 2] - 1.0) > 1e-5) return error.QaNormalizeMismatch;
    if (@abs(pp.rgb[blue_at + 0] + 1.0) > 1e-5) return error.QaNormalizeMismatch;
    return pp.n_tokens;
}

test "preprocess pads non-power-of-two dimensions to the 40px ViT grid" {
    const alloc = std.testing.allocator;
    const pixels = try alloc.alloc(u8, 7 * 5 * 3);
    defer alloc.free(pixels);
    @memset(pixels, 128);
    const decoded = Decoded{ .pixels = pixels, .width = 7, .height = 5 };
    var pp = try preprocess(alloc, decoded);
    defer pp.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 40), pp.width);
    try std.testing.expectEqual(@as(usize, 40), pp.height);
    try std.testing.expectEqual(@as(usize, 1), pp.n_tokens);
    // Right/bottom padding is filled with -1 (normalized black).
    try std.testing.expectEqual(@as(f32, -1.0), pp.rgb[(pp.width - 1) * 3]);
}

test "RGBA8 Paeth PNG decodes with exact channels and a non-square 800x600 -> 300 token grid" {
    const png = try makeQaPng(std.testing.allocator);
    defer std.testing.allocator.free(png);
    try std.testing.expectEqual(@as(usize, 300), try verifyQaBitmap(std.testing.allocator, png));
}
