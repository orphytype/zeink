const std = @import("std");
const gguf = @import("gguf.zig");
const qc = @import("quant_cpu.zig");

pub const MAX_CPU_GROUPS = 128;
pub const MAX_PAIRS_PER_GROUP = 12;
pub const H: usize = 2304;
const MAX_WORKERS = 16;

pub const ExpertJob = struct {
    gu_type: gguf.GgmlType = .iq3_s,
    dn_type: gguf.GgmlType = .iq4_nl,
    gu_raw: []const u8 = &.{},
    dn_raw: []const u8 = &.{},
    xq_base: [*]const qc.ActQ8_32Cpu = undefined,
    y_cpu_out: [*]f32 = undefined,
    out_base: usize = 0,
    count: usize = 0,
    tok_ids: [MAX_PAIRS_PER_GROUP]u16 = @splat(0),
    pair_ids: [MAX_PAIRS_PER_GROUP]i32 = @splat(0),
    weights: [MAX_PAIRS_PER_GROUP]f32 = @splat(0.0),
};

extern "kernel32" fn CreateEventA(lpEventAttributes: ?*anyopaque, bManualReset: i32, bInitialState: i32, lpName: ?[*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn SetEvent(hEvent: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn ResetEvent(hEvent: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn WaitForSingleObject(hHandle: *anyopaque, dwMilliseconds: u32) callconv(.winapi) u32;
extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;

/// Work-stealing pool for cold CPU experts. Windows schedules workers across available cores.
pub const CpuMoePool = struct {
    n_workers: usize,
    started: bool = false,
    active_workers: u32 = 0,
    wake_ev: ?*anyopaque = null,
    threads: [MAX_WORKERS]?std.Thread = @splat(null),

    // Lock-free atomic work-stealing state (cache-line separated)
    hot: std.atomic.Value(u32) align(64) = .init(0), // 0=parked, 1=hot, 2=shutdown
    gen: std.atomic.Value(u64) align(64) = .init(0),
    next_idx: std.atomic.Value(u32) align(64) = .init(0),
    workers_done: std.atomic.Value(u32) align(64) = .init(0),
    done_cnt: std.atomic.Value(u32) align(64) = .init(0),

    cur_jobs_ptr: [*]const ExpertJob = undefined,
    cur_jobs_len: u32 = 0,
    cur_pids_ptr: [*]i32 = undefined,

    pub fn init() CpuMoePool {
        const logical = std.Thread.getCpuCount() catch 1;
        return .{ .n_workers = @min(MAX_WORKERS, logical -| 1) };
    }

    fn ensureStarted(self: *CpuMoePool) void {
        if (self.started) return;
        self.started = true;
        if (comptime @import("builtin").os.tag == .windows) {
            self.wake_ev = CreateEventA(null, 1, 0, null);
        }
        for (0..self.n_workers) |wi| {
            self.threads[wi] = std.Thread.spawn(.{}, workerMain, .{self}) catch null;
            if (self.threads[wi] != null) self.active_workers += 1;
        }
    }

    pub fn deinit(self: *CpuMoePool) void {
        if (!self.started) return;
        self.hot.store(2, .release);
        if (comptime @import("builtin").os.tag == .windows) {
            if (self.wake_ev) |ev| _ = SetEvent(ev);
        }
        for (0..self.n_workers) |wi| {
            if (self.threads[wi]) |t| {
                t.join();
                self.threads[wi] = null;
            }
        }
        if (comptime @import("builtin").os.tag == .windows) {
            if (self.wake_ev) |ev| {
                _ = CloseHandle(ev);
                self.wake_ev = null;
            }
        }
        self.started = false;
        self.active_workers = 0;
        self.gen.store(0, .monotonic);
    }

    /// Wake workers ahead of the cold Coda window.
    pub fn prewarm(self: *CpuMoePool) void {
        self.ensureStarted();
        if (self.hot.load(.acquire) != 1) {
            self.hot.store(1, .release);
            if (comptime @import("builtin").os.tag == .windows) {
                if (self.wake_ev) |ev| _ = SetEvent(ev);
            }
        }
    }

    /// Park idle workers.
    pub fn park(self: *CpuMoePool) void {
        if (!self.started) return;
        if (self.hot.load(.acquire) == 1) {
            if (comptime @import("builtin").os.tag == .windows) {
                if (self.wake_ev) |ev| _ = ResetEvent(ev);
            }
            self.hot.store(0, .release);
        }
    }

    /// Execute an expert batch with the workers and calling thread.
    pub fn runBatch(self: *CpuMoePool, jobs: []const ExpertJob, cpu_pair_ids: []i32) void {
        if (jobs.len == 0) return;
        if (jobs.len == 1) {
            runOneExpert(&jobs[0], cpu_pair_ids.ptr);
            return;
        }
        self.ensureStarted();
        const was_hot = (self.hot.load(.acquire) == 1);
        if (!was_hot) self.prewarm();

        self.cur_jobs_ptr = jobs.ptr;
        self.cur_jobs_len = @intCast(jobs.len);
        self.cur_pids_ptr = cpu_pair_ids.ptr;
        self.next_idx.store(0, .monotonic);
        self.done_cnt.store(0, .monotonic);
        self.workers_done.store(0, .monotonic);

        const g = self.gen.load(.monotonic);
        self.gen.store(g + 1, .release);

        // The caller also executes jobs.
        self.executeJobs();

        const target: u32 = @intCast(jobs.len);
        while (self.done_cnt.load(.acquire) < target) {
            std.atomic.spinLoopHint();
        }

        // Drain worker readers before the caller can recycle the batch buffers.
        while (self.workers_done.load(.acquire) < self.active_workers) std.atomic.spinLoopHint();
        if (!was_hot) self.park();
    }

    fn executeJobs(self: *CpuMoePool) void {
        const n = self.cur_jobs_len;
        const jobs = self.cur_jobs_ptr;
        const pids = self.cur_pids_ptr;
        while (true) {
            const idx = self.next_idx.fetchAdd(1, .acq_rel);
            if (idx >= n) break;
            runOneExpert(&jobs[idx], pids);
            _ = self.done_cnt.fetchAdd(1, .release);
        }
    }

    fn workerMain(self: *CpuMoePool) void {
        var seen_gen: u64 = 0;
        while (true) {
            const g = self.gen.load(.acquire);
            if (g != seen_gen) {
                seen_gen = g;
                self.executeJobs();
                _ = self.workers_done.fetchAdd(1, .acq_rel);
                continue;
            }
            const st = self.hot.load(.acquire);
            if (st == 2) break;
            if (st == 1) {
                std.atomic.spinLoopHint();
                continue;
            }
            if (comptime @import("builtin").os.tag == .windows) {
                if (self.wake_ev) |ev| {
                    _ = WaitForSingleObject(ev, 0xFFFFFFFF);
                }
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn runOneExpert(job: *const ExpertJob, cpu_pair_ids: [*]i32) void {
        const S = struct {
            threadlocal var xq_loc: [MAX_PAIRS_PER_GROUP * 72]qc.ActQ8_32Cpu = undefined;
            threadlocal var y_loc: [MAX_PAIRS_PER_GROUP * H]f32 = undefined;
        };
        const m = job.count;
        for (0..m) |t| {
            const src = job.xq_base[@as(usize, job.tok_ids[t]) * 72 ..][0..72];
            @memcpy(S.xq_loc[t * 72 ..][0..72], src);
        }
        qc.evalExpertBatchCpuQ8(job.gu_type, job.gu_raw, job.dn_type, job.dn_raw, S.xq_loc[0 .. m * 72], m, S.y_loc[0 .. m * H]);
        for (0..m) |t| {
            const oi = job.out_base + t;
            cpu_pair_ids[oi] = job.pair_ids[t];
            const dst = job.y_cpu_out[oi * H ..][0..H];
            const src = S.y_loc[t * H ..][0..H];
            const w: qc.F32x8 = @splat(job.weights[t]);
            var d: usize = 0;
            while (d + 8 <= H) : (d += 8) {
                const v: qc.F32x8 = src[d..][0..8].*;
                dst[d..][0..8].* = v * w;
            }
        }
    }
};
