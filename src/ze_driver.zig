const std = @import("std");
const windows = std.os.windows;

pub const ZeResult = enum(i32) {
    success = 0,
    not_ready = 1,
    _,
};

pub const ZeDriverHandle = *opaque {};
pub const ZeDeviceHandle = *opaque {};
pub const ZeContextHandle = *opaque {};
pub const ZeCommandQueueHandle = *opaque {};
pub const ZeCommandListHandle = *opaque {};
pub const ZeModuleHandle = *opaque {};
pub const ZeKernelHandle = *opaque {};
pub const ZeEventPoolHandle = *opaque {};
pub const ZeEventHandle = *opaque {};
pub const ZeFenceHandle = *opaque {};
pub const ZeModuleBuildLogHandle = *opaque {};

pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES: u32 = 0x7;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xD;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xE;
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xF;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
pub const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1B;
pub const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1D;

pub const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;
pub const ZE_MODULE_FORMAT_NATIVE: u32 = 1;

pub const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: u32 = 1 << 1; // ZE_BIT(1) — for immediate command lists
pub const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
pub const ZE_COMMAND_LIST_FLAG_IN_ORDER: u32 = 1 << 3; // ZE_BIT(3) — for regular/closed command lists
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1 << 0;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 1 << 1;
pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1 << 0;
pub const ZE_EVENT_SCOPE_FLAG_SUBDEVICE: u32 = 1 << 0;
pub const ZE_EVENT_SCOPE_FLAG_DEVICE: u32 = 1 << 1;
pub const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 1 << 2;

pub const ZeDeviceProperties = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES,
    pNext: ?*anyopaque = null,
    device_type: u32 = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    flags: u32 = 0,
    subdevice_id: u32 = 0,
    core_clock_rate: u32 = 0,
    max_mem_alloc_size: u64 = 0,
    max_hardware_contexts: u32 = 0,
    max_command_queue_priority: u32 = 0,
    num_threads_per_eu: u32 = 0,
    physical_eu_simd_width: u32 = 0,
    num_eus_per_subslice: u32 = 0,
    num_subslices_per_slice: u32 = 0,
    num_slices: u32 = 0,
    timer_resolution: u64 = 0,
    timestamp_valid_bits: u32 = 0,
    kernel_timestamp_valid_bits: u32 = 0,
    uuid: [16]u8 = @splat(0),
    name: [256]u8 = @splat(0),
};

pub const ZeDeviceMemoryProperties = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES,
    pNext: ?*anyopaque = null,
    flags: u32 = 0,
    max_clock_rate: u32 = 0,
    max_bus_width: u32 = 0,
    total_size: u64 = 0,
    name: [256]u8 = @splat(0),
};

pub const ZeCommandQueueGroupProperties = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
    pNext: ?*anyopaque = null,
    flags: u32 = 0,
    max_memory_fill_pattern_size: usize = 0,
    num_queues: u32 = 0,
};

pub const ZeContextDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_CONTEXT_DESC,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
};

pub const ZeCommandQueueDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
    pNext: ?*const anyopaque = null,
    ordinal: u32 = 0,
    index: u32 = 0,
    flags: u32 = 0,
    mode: u32 = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
    priority: u32 = 0,
};

pub const ZeCommandListDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
    pNext: ?*const anyopaque = null,
    ordinal: u32 = 0,
    flags: u32 = ZE_COMMAND_LIST_FLAG_IN_ORDER,
};

pub const ZeEventPoolDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
    pNext: ?*const anyopaque = null,
    flags: u32 = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
    count: u32 = 16,
};

pub const ZeEventDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_EVENT_DESC,
    pNext: ?*const anyopaque = null,
    index: u32 = 0,
    signal: u32 = ZE_EVENT_SCOPE_FLAG_HOST,
    wait: u32 = ZE_EVENT_SCOPE_FLAG_HOST,
};

pub const ZeDeviceMemAllocDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    ordinal: u32 = 0,
};

pub const ZeHostMemAllocDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
};

pub const ZeModuleDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_MODULE_DESC,
    pNext: ?*const anyopaque = null,
    format: u32 = ZE_MODULE_FORMAT_NATIVE,
    input_size: usize = 0,
    p_input_module: [*]const u8,
    p_build_flags: ?[*:0]const u8 = null,
    p_constants: ?*const anyopaque = null,
};

pub const ZeKernelDesc = extern struct {
    stype: u32 = ZE_STRUCTURE_TYPE_KERNEL_DESC,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    p_kernel_name: [*:0]const u8,
};

pub const ZeGroupCount = extern struct {
    x: u32,
    y: u32,
    z: u32,
};

extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetProcAddress(mod: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(mod: *anyopaque) callconv(.winapi) i32;

const ZeFnTable = struct {
    zeInit: *const fn (u32) callconv(.c) ZeResult,
    zeDriverGet: *const fn (*u32, ?[*]ZeDriverHandle) callconv(.c) ZeResult,
    zeDeviceGet: *const fn (ZeDriverHandle, *u32, ?[*]ZeDeviceHandle) callconv(.c) ZeResult,
    zeDeviceGetProperties: *const fn (ZeDeviceHandle, *ZeDeviceProperties) callconv(.c) ZeResult,
    zeDeviceGetMemoryProperties: *const fn (ZeDeviceHandle, *u32, ?[*]ZeDeviceMemoryProperties) callconv(.c) ZeResult,
    zeDeviceGetCommandQueueGroupProperties: *const fn (ZeDeviceHandle, *u32, ?[*]ZeCommandQueueGroupProperties) callconv(.c) ZeResult,
    zeContextCreate: *const fn (ZeDriverHandle, *const ZeContextDesc, *ZeContextHandle) callconv(.c) ZeResult,
    zeContextDestroy: *const fn (ZeContextHandle) callconv(.c) ZeResult,
    zeCommandQueueCreate: *const fn (ZeContextHandle, ZeDeviceHandle, *const ZeCommandQueueDesc, *ZeCommandQueueHandle) callconv(.c) ZeResult,
    zeCommandQueueDestroy: *const fn (ZeCommandQueueHandle) callconv(.c) ZeResult,
    zeCommandQueueExecuteCommandLists: *const fn (ZeCommandQueueHandle, u32, [*]const ZeCommandListHandle, ?ZeFenceHandle) callconv(.c) ZeResult,
    zeCommandQueueSynchronize: *const fn (ZeCommandQueueHandle, u64) callconv(.c) ZeResult,
    zeCommandListCreate: *const fn (ZeContextHandle, ZeDeviceHandle, *const ZeCommandListDesc, *ZeCommandListHandle) callconv(.c) ZeResult,
    zeCommandListCreateImmediate: *const fn (ZeContextHandle, ZeDeviceHandle, *const ZeCommandQueueDesc, *ZeCommandListHandle) callconv(.c) ZeResult,
    zeCommandListDestroy: *const fn (ZeCommandListHandle) callconv(.c) ZeResult,
    zeCommandListClose: *const fn (ZeCommandListHandle) callconv(.c) ZeResult,
    zeCommandListReset: *const fn (ZeCommandListHandle) callconv(.c) ZeResult,
    zeCommandListAppendMemoryCopy: *const fn (ZeCommandListHandle, *anyopaque, *const anyopaque, usize, ?ZeEventHandle, u32, ?[*]const ZeEventHandle) callconv(.c) ZeResult,
    zeCommandListAppendMemoryFill: *const fn (ZeCommandListHandle, *anyopaque, *const anyopaque, usize, usize, ?ZeEventHandle, u32, ?[*]const ZeEventHandle) callconv(.c) ZeResult,
    zeCommandListAppendWriteGlobalTimestamp: *const fn (ZeCommandListHandle, *u64, ?ZeEventHandle, u32, ?[*]const ZeEventHandle) callconv(.c) ZeResult,
    zeCommandListAppendBarrier: *const fn (ZeCommandListHandle, ?ZeEventHandle, u32, ?[*]const ZeEventHandle) callconv(.c) ZeResult,
    zeCommandListAppendLaunchKernel: *const fn (ZeCommandListHandle, ZeKernelHandle, *const ZeGroupCount, ?ZeEventHandle, u32, ?[*]const ZeEventHandle) callconv(.c) ZeResult,
    zeContextMakeMemoryResident: *const fn (ZeContextHandle, ZeDeviceHandle, *anyopaque, usize) callconv(.c) ZeResult,
    zeMemAllocDevice: *const fn (ZeContextHandle, *const ZeDeviceMemAllocDesc, usize, usize, ZeDeviceHandle, *?*anyopaque) callconv(.c) ZeResult,
    zeMemAllocHost: *const fn (ZeContextHandle, *const ZeHostMemAllocDesc, usize, usize, *?*anyopaque) callconv(.c) ZeResult,
    zeMemFree: *const fn (ZeContextHandle, *anyopaque) callconv(.c) ZeResult,
    zeModuleCreate: *const fn (ZeContextHandle, ZeDeviceHandle, *const ZeModuleDesc, *ZeModuleHandle, ?*ZeModuleBuildLogHandle) callconv(.c) ZeResult,
    zeModuleDestroy: *const fn (ZeModuleHandle) callconv(.c) ZeResult,
    zeModuleBuildLogGetString: *const fn (ZeModuleBuildLogHandle, *usize, ?[*]u8) callconv(.c) ZeResult,
    zeModuleBuildLogDestroy: *const fn (ZeModuleBuildLogHandle) callconv(.c) ZeResult,
    zeKernelCreate: *const fn (ZeModuleHandle, *const ZeKernelDesc, *ZeKernelHandle) callconv(.c) ZeResult,
    zeKernelDestroy: *const fn (ZeKernelHandle) callconv(.c) ZeResult,
    zeKernelSetGroupSize: *const fn (ZeKernelHandle, u32, u32, u32) callconv(.c) ZeResult,
    zeKernelSetArgumentValue: *const fn (ZeKernelHandle, u32, usize, ?*const anyopaque) callconv(.c) ZeResult,
    zeEventPoolCreate: *const fn (ZeContextHandle, *const ZeEventPoolDesc, u32, ?[*]const ZeDeviceHandle, *ZeEventPoolHandle) callconv(.c) ZeResult,
    zeEventPoolDestroy: *const fn (ZeEventPoolHandle) callconv(.c) ZeResult,
    zeEventCreate: *const fn (ZeEventPoolHandle, *const ZeEventDesc, *ZeEventHandle) callconv(.c) ZeResult,
    zeEventDestroy: *const fn (ZeEventHandle) callconv(.c) ZeResult,
    zeEventHostSynchronize: *const fn (ZeEventHandle, u64) callconv(.c) ZeResult,
    zeEventHostReset: *const fn (ZeEventHandle) callconv(.c) ZeResult,
};

fn loadProc(comptime T: type, dll: *anyopaque, name: [*:0]const u8) !T {
    const p = GetProcAddress(dll, name) orelse return error.ZeSymbolNotFound;
    return @ptrCast(@alignCast(p));
}

pub fn checkZe(r: ZeResult) !void {
    if (r != .success) {
        std.debug.print("[ze_driver] Level Zero error: 0x{x}\n", .{@as(u32, @bitCast(@backingInt(r)))});
        return error.LevelZeroError;
    }
}

pub const ZeDriver = struct {
    dll: *anyopaque,
    f: ZeFnTable,
    driver: ZeDriverHandle,
    device: ZeDeviceHandle,
    context: ZeContextHandle,
    props: ZeDeviceProperties,
    vram_total_bytes: u64,

    compute_ordinal: u32,
    copy_ordinal: u32,
    compute_queue: ZeCommandQueueHandle,
    copy_queue: ZeCommandQueueHandle,
    imm_compute: ZeCommandListHandle,
    imm_copy: ZeCommandListHandle,

    event_pool: ZeEventPoolHandle,
    copy_events: [4]ZeEventHandle,
    coda_copy_done: [12]ZeEventHandle,
    coda_compute_done: [12]ZeEventHandle,
    sync_event: ZeEventHandle,

    mod_light: ?ZeModuleHandle = null,
    mod_dp4a: ?ZeModuleHandle = null,
    mod_xmx: ?ZeModuleHandle = null,

    pub fn init() !ZeDriver {
        const dll = LoadLibraryA("ze_loader.dll") orelse return error.ZeLoaderNotFound;
        errdefer _ = FreeLibrary(dll);

        var f: ZeFnTable = undefined;
        const sinfo = @typeInfo(ZeFnTable).@"struct";
        inline for (sinfo.field_names, sinfo.field_types) |name, T| {
            @field(f, name) = try loadProc(T, dll, name);
        }

        try checkZe(f.zeInit(1)); // ZE_INIT_FLAG_GPU_ONLY

        var n_drv: u32 = 0;
        try checkZe(f.zeDriverGet(&n_drv, null));
        if (n_drv == 0) return error.NoLevelZeroDriver;
        var drivers: [8]ZeDriverHandle = undefined;
        n_drv = @min(n_drv, 8);
        try checkZe(f.zeDriverGet(&n_drv, &drivers));

        var chosen_drv: ?ZeDriverHandle = null;
        var chosen_dev: ?ZeDeviceHandle = null;
        var chosen_props: ZeDeviceProperties = .{};

        outer: for (drivers[0..n_drv]) |drv| {
            var n_dev: u32 = 0;
            if (f.zeDeviceGet(drv, &n_dev, null) != .success or n_dev == 0) continue;
            var devs: [8]ZeDeviceHandle = undefined;
            n_dev = @min(n_dev, 8);
            if (f.zeDeviceGet(drv, &n_dev, &devs) != .success) continue;
            for (devs[0..n_dev]) |dev| {
                var p: ZeDeviceProperties = .{};
                if (f.zeDeviceGetProperties(dev, &p) == .success and p.device_type == 1) { // GPU
                    chosen_drv = drv;
                    chosen_dev = dev;
                    chosen_props = p;
                    if (p.vendor_id == 0x8086) break :outer;
                }
            }
        }
        const drv = chosen_drv orelse return error.NoGpuDevice;
        const dev = chosen_dev orelse return error.NoGpuDevice;

        var n_mem: u32 = 0;
        _ = f.zeDeviceGetMemoryProperties(dev, &n_mem, null);
        var vram_total: u64 = 0;
        if (n_mem > 0) {
            var mprops: [4]ZeDeviceMemoryProperties = @splat(.{});
            n_mem = @min(n_mem, 4);
            if (f.zeDeviceGetMemoryProperties(dev, &n_mem, &mprops) == .success) {
                vram_total = mprops[0].total_size;
            }
        }

        var n_grp: u32 = 0;
        try checkZe(f.zeDeviceGetCommandQueueGroupProperties(dev, &n_grp, null));
        var grps: [16]ZeCommandQueueGroupProperties = @splat(.{});
        n_grp = @min(n_grp, 16);
        try checkZe(f.zeDeviceGetCommandQueueGroupProperties(dev, &n_grp, &grps));

        var compute_ord: u32 = 0;
        var copy_ord: u32 = 0;
        var found_dedicated_copy = false;
        for (grps[0..n_grp], 0..) |g, idx| {
            if ((g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0) {
                compute_ord = @intCast(idx);
            }
            if ((g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0 and
                (g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) == 0)
            {
                copy_ord = @intCast(idx);
                found_dedicated_copy = true;
            }
        }
        if (!found_dedicated_copy) copy_ord = compute_ord;

        var ctx: ZeContextHandle = undefined;
        const ctx_desc: ZeContextDesc = .{};
        try checkZe(f.zeContextCreate(drv, &ctx_desc, &ctx));

        var cq: ZeCommandQueueHandle = undefined;
        const cq_desc: ZeCommandQueueDesc = .{ .ordinal = compute_ord, .index = 0, .flags = 0 };
        try checkZe(f.zeCommandQueueCreate(ctx, dev, &cq_desc, &cq));

        var copyq: ZeCommandQueueHandle = undefined;
        const copyq_desc: ZeCommandQueueDesc = .{ .ordinal = copy_ord, .index = 0, .flags = 0 };
        try checkZe(f.zeCommandQueueCreate(ctx, dev, &copyq_desc, &copyq));

        var imm_c: ZeCommandListHandle = undefined;
        const imm_c_desc: ZeCommandQueueDesc = .{ .ordinal = compute_ord, .index = 0, .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER };
        try checkZe(f.zeCommandListCreateImmediate(ctx, dev, &imm_c_desc, &imm_c));
        var imm_cp: ZeCommandListHandle = undefined;
        const imm_cp_desc: ZeCommandQueueDesc = .{ .ordinal = copy_ord, .index = 0, .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER };
        try checkZe(f.zeCommandListCreateImmediate(ctx, dev, &imm_cp_desc, &imm_cp));

        var ep: ZeEventPoolHandle = undefined;
        const ep_desc: ZeEventPoolDesc = .{ .count = 29 };
        try checkZe(f.zeEventPoolCreate(ctx, &ep_desc, 1, (&dev)[0..1], &ep));
        var cevs: [4]ZeEventHandle = undefined;
        for (0..4) |i| {
            const ed: ZeEventDesc = .{ .index = @intCast(i) };
            try checkZe(f.zeEventCreate(ep, &ed, &cevs[i]));
        }
        var sev: ZeEventHandle = undefined;
        const sed: ZeEventDesc = .{ .index = 4 };
        try checkZe(f.zeEventCreate(ep, &sed, &sev));

        var coda_copy_done: [12]ZeEventHandle = undefined;
        var coda_compute_done: [12]ZeEventHandle = undefined;
        for (0..12) |i| {
            const ready: ZeEventDesc = .{ .index = @intCast(5 + 2 * i) };
            try checkZe(f.zeEventCreate(ep, &ready, &coda_copy_done[i]));
            const released: ZeEventDesc = .{ .index = @intCast(6 + 2 * i) };
            try checkZe(f.zeEventCreate(ep, &released, &coda_compute_done[i]));
        }
        return .{
            .dll = dll,
            .f = f,
            .driver = drv,
            .device = dev,
            .context = ctx,
            .props = chosen_props,
            .vram_total_bytes = vram_total,
            .compute_ordinal = compute_ord,
            .copy_ordinal = copy_ord,
            .compute_queue = cq,
            .copy_queue = copyq,
            .imm_compute = imm_c,
            .imm_copy = imm_cp,
            .event_pool = ep,
            .copy_events = cevs,
            .coda_copy_done = coda_copy_done,
            .coda_compute_done = coda_compute_done,
            .sync_event = sev,
        };
    }

    pub fn deinit(self: *ZeDriver) void {
        if (self.mod_xmx) |m| _ = self.f.zeModuleDestroy(m);
        if (self.mod_dp4a) |m| _ = self.f.zeModuleDestroy(m);
        if (self.mod_light) |m| _ = self.f.zeModuleDestroy(m);
        _ = self.f.zeEventDestroy(self.sync_event);
        for (self.copy_events) |ev| _ = self.f.zeEventDestroy(ev);
        for (self.coda_copy_done) |ev| _ = self.f.zeEventDestroy(ev);
        for (self.coda_compute_done) |ev| _ = self.f.zeEventDestroy(ev);
        _ = self.f.zeEventPoolDestroy(self.event_pool);
        _ = self.f.zeCommandListDestroy(self.imm_copy);
        _ = self.f.zeCommandListDestroy(self.imm_compute);
        _ = self.f.zeCommandQueueDestroy(self.copy_queue);
        _ = self.f.zeCommandQueueDestroy(self.compute_queue);
        _ = self.f.zeContextDestroy(self.context);
        _ = FreeLibrary(self.dll);
    }

    pub fn deviceName(self: *const ZeDriver) []const u8 {
        return std.mem.sliceTo(&self.props.name, 0);
    }

    pub fn loadNativeModule(self: *ZeDriver, bin: []const u8) !ZeModuleHandle {
        const desc: ZeModuleDesc = .{
            .format = ZE_MODULE_FORMAT_NATIVE,
            .input_size = bin.len,
            .p_input_module = bin.ptr,
        };
        var mod: ZeModuleHandle = undefined;
        var log_h: ZeModuleBuildLogHandle = undefined;
        const r = self.f.zeModuleCreate(self.context, self.device, &desc, &mod, &log_h);
        if (r != .success) {
            _ = self.f.zeModuleBuildLogDestroy(log_h);
            return error.ZeModuleLoadFailed;
        }
        _ = self.f.zeModuleBuildLogDestroy(log_h);
        return mod;
    }

    pub fn loadEmbeddedModules(self: *ZeDriver) !void {
        const light_bin: []const u8 = @embedFile("kernels_light_bin");
        const dp4a_bin: []const u8 = @embedFile("kernels_dp4a_bin");
        const xmx_bin: []const u8 = @embedFile("kernels_xmx_bin");
        self.mod_light = try self.loadNativeModule(light_bin);
        self.mod_dp4a = try self.loadNativeModule(dp4a_bin);
        self.mod_xmx = try self.loadNativeModule(xmx_bin);
    }

    pub fn createKernel(self: *ZeDriver, mod: ZeModuleHandle, name: [*:0]const u8) !ZeKernelHandle {
        const desc: ZeKernelDesc = .{ .p_kernel_name = name };
        var k: ZeKernelHandle = undefined;
        try checkZe(self.f.zeKernelCreate(mod, &desc, &k));
        return k;
    }

    pub fn destroyKernel(self: *ZeDriver, k: ZeKernelHandle) void {
        _ = self.f.zeKernelDestroy(k);
    }

    pub fn allocDevice(self: *ZeDriver, bytes: usize, alignment: usize) ![*]u8 {
        const desc: ZeDeviceMemAllocDesc = .{};
        var ptr: ?*anyopaque = null;
        checkZe(self.f.zeMemAllocDevice(self.context, &desc, bytes, alignment, self.device, &ptr)) catch |err| {
            std.debug.print("[ze_driver] allocDevice failed: {d} bytes ({d:.1} MiB) align={d}\n", .{ bytes, @as(f64, @floatFromInt(bytes)) / (1024 * 1024), alignment });
            return err;
        };
        return @ptrCast(ptr orelse return error.OutOfDeviceMemory);
    }

    pub fn makeMemoryResident(self: *ZeDriver, ptr: [*]u8, bytes: usize) !void {
        try checkZe(self.f.zeContextMakeMemoryResident(self.context, self.device, ptr, bytes));
    }

    pub fn allocHost(self: *ZeDriver, bytes: usize, alignment: usize) ![*]u8 {
        const desc: ZeHostMemAllocDesc = .{};
        var ptr: ?*anyopaque = null;
        checkZe(self.f.zeMemAllocHost(self.context, &desc, bytes, alignment, &ptr)) catch |err| {
            std.debug.print("[ze_driver] allocHost failed: {d} bytes ({d:.1} MiB) align={d}\n", .{ bytes, @as(f64, @floatFromInt(bytes)) / (1024 * 1024), alignment });
            return err;
        };
        return @ptrCast(ptr orelse return error.OutOfHostMemory);
    }

    pub fn freeMem(self: *ZeDriver, ptr: *anyopaque) void {
        _ = self.f.zeMemFree(self.context, ptr);
    }

    pub fn syncImm(self: *ZeDriver) !void {
        try checkZe(self.f.zeEventHostReset(self.sync_event));
        try checkZe(self.f.zeCommandListAppendBarrier(self.imm_compute, self.sync_event, 0, null));
        try checkZe(self.f.zeEventHostSynchronize(self.sync_event, std.math.maxInt(u64)));
    }

    pub fn copySync(self: *ZeDriver, dst: *anyopaque, src: *const anyopaque, bytes: usize) !void {
        try checkZe(self.f.zeCommandListAppendMemoryCopy(self.imm_compute, dst, src, bytes, null, 0, null));
        try self.syncImm();
    }

    pub fn fillZero(self: *ZeDriver, cl: ZeCommandListHandle, dst: *anyopaque, bytes: usize) !void {
        if (bytes == 0) return;
        const zero: u8 = 0;
        try checkZe(self.f.zeCommandListAppendMemoryFill(cl, dst, &zero, @sizeOf(u8), bytes, null, 0, null));
    }

    /// Async PCIe transfer on dedicated CopyQueue (scheduled ONLY during resident GPU core visits to avoid DDR4 contention).
    pub fn copyAsync(self: *ZeDriver, dst: *anyopaque, src: *const anyopaque, bytes: usize, slot: usize) !void {
        const ev = self.copy_events[slot & 3];
        try checkZe(self.f.zeEventHostReset(ev));
        try checkZe(self.f.zeCommandListAppendMemoryCopy(self.imm_copy, dst, src, bytes, ev, 0, null));
    }

    pub fn waitCopy(self: *ZeDriver, slot: usize) !void {
        try checkZe(self.f.zeEventHostSynchronize(self.copy_events[slot & 3], std.math.maxInt(u64)));
    }

    pub fn createClosedCommandList(self: *ZeDriver) !ZeCommandListHandle {
        const desc: ZeCommandListDesc = .{ .ordinal = self.compute_ordinal, .flags = ZE_COMMAND_LIST_FLAG_IN_ORDER };
        var cl: ZeCommandListHandle = undefined;
        try checkZe(self.f.zeCommandListCreate(self.context, self.device, &desc, &cl));
        return cl;
    }

    pub fn createCopyCommandList(self: *ZeDriver) !ZeCommandListHandle {
        const desc: ZeCommandListDesc = .{ .ordinal = self.copy_ordinal, .flags = ZE_COMMAND_LIST_FLAG_IN_ORDER };
        var cl: ZeCommandListHandle = undefined;
        try checkZe(self.f.zeCommandListCreate(self.context, self.device, &desc, &cl));
        return cl;
    }

    /// Out-of-order closed command list (flags = 0): allows independent kernels (e.g., Q/K/V/Gate/R/Sink or 3x loop ctrl)
    /// to execute concurrently on all 20 Xe-cores, with explicit `appendBarrier` ONLY on true data dependencies!
    pub fn createClosedOooCommandList(self: *ZeDriver) !ZeCommandListHandle {
        const desc: ZeCommandListDesc = .{ .ordinal = self.compute_ordinal, .flags = 0 };
        var cl: ZeCommandListHandle = undefined;
        try checkZe(self.f.zeCommandListCreate(self.context, self.device, &desc, &cl));
        return cl;
    }

    pub fn closeCommandList(self: *ZeDriver, cl: ZeCommandListHandle) !void {
        try checkZe(self.f.zeCommandListClose(cl));
    }

    pub fn executeCommandList(self: *ZeDriver, cl: ZeCommandListHandle) !void {
        try checkZe(self.f.zeCommandQueueExecuteCommandLists(self.compute_queue, 1, (&cl)[0..1], null));
    }

    pub fn executeCopyCommandList(self: *ZeDriver, cl: ZeCommandListHandle) !void {
        try checkZe(self.f.zeCommandQueueExecuteCommandLists(self.copy_queue, 1, (&cl)[0..1], null));
    }

    pub fn syncCompute(self: *ZeDriver) !void {
        try checkZe(self.f.zeCommandQueueSynchronize(self.compute_queue, std.math.maxInt(u64)));
    }

    pub fn setArg(self: *ZeDriver, k: ZeKernelHandle, idx: u32, val: anytype) !void {
        const T = @TypeOf(val);
        var copy = val;
        try checkZe(self.f.zeKernelSetArgumentValue(k, idx, @sizeOf(T), @ptrCast(&copy)));
    }

    pub fn launch(
        self: *ZeDriver,
        cl: ZeCommandListHandle,
        k: ZeKernelHandle,
        gx: u32,
        gy: u32,
        gz: u32,
        lx: u32,
        ly: u32,
        lz: u32,
    ) !void {
        try checkZe(self.f.zeKernelSetGroupSize(k, lx, ly, lz));
        const gc: ZeGroupCount = .{ .x = gx, .y = gy, .z = gz };
        try checkZe(self.f.zeCommandListAppendLaunchKernel(cl, k, &gc, null, 0, null));
    }

    pub fn appendBarrier(self: *ZeDriver, cl: ZeCommandListHandle) !void {
        try checkZe(self.f.zeCommandListAppendBarrier(cl, null, 0, null));
    }
};
