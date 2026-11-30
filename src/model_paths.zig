const std = @import("std");

pub fn exists(io: std.Io, path: []const u8) bool {
    const dir = std.Io.Dir.cwd();
    const st = dir.statFile(io, path, .{}) catch return false;
    return st.kind == .file;
}

pub const Paths = struct {
    override: ?[]const u8,
    home: ?[]const u8,

    pub fn fromEnv(env: *const std.process.Environ.Map) Paths {
        const dir = env.get("ZEINK_MODELS_DIR");
        return .{
            .override = if (dir) |value| if (value.len == 0) null else value else null,
            .home = env.get("USERPROFILE"),
        };
    }

    pub fn find(self: Paths, io: std.Io, alloc: std.mem.Allocator, name: []const u8, prefer_packed: bool) ![]u8 {
        if (self.override) |dir| return candidate(io, alloc, dir, name, prefer_packed);
        for ([_][]const u8{ "models", ".." }) |dir| {
            const path = try candidate(io, alloc, dir, name, prefer_packed);
            if (exists(io, path)) return path;
            alloc.free(path);
        }
        if (self.home) |home| {
            const dir = try std.fs.path.join(alloc, &.{ home, "llm" });
            defer alloc.free(dir);
            const path = try candidate(io, alloc, dir, name, prefer_packed);
            if (exists(io, path)) return path;
            alloc.free(path);
        }
        return std.fs.path.join(alloc, &.{ "models", name });
    }

    fn candidate(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, name: []const u8, prefer_packed: bool) ![]u8 {
        if (prefer_packed and std.mem.endsWith(u8, name, ".gguf")) {
            const basename = try std.fmt.allocPrint(alloc, "{s}.zeink", .{name[0 .. name.len - ".gguf".len]});
            defer alloc.free(basename);
            const path = try std.fs.path.join(alloc, &.{ dir, basename });
            if (exists(io, path)) return path;
            alloc.free(path);
        }
        return std.fs.path.join(alloc, &.{ dir, name });
    }
};
