//! Contiguous lane buffers reused across streams on one or two ranks (TF_FLASHNEXT_LANE_PARTS=0: allocate each stream).
const std = @import("std");
const cuda = @import("cuda");

/// Fixed-size lane buffers (sequence parts, draft parts, DFlash2 rings) and contiguous KV blocks reused across streams.
pub const Parts = struct {
    on: bool = false,
    seqs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    drafts: std.ArrayList(cuda.DeviceBuffer) = .empty,
    rings: std.ArrayList(cuda.DeviceBuffer) = .empty,
    kvs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    kv_bytes: usize = 0,

    pub const kept = 16;
    pub const max_kv_bytes: usize = 2 * 1024 * 1024 * 1024;

    pub fn take(list: *std.ArrayList(cuda.DeviceBuffer), d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        while (list.pop()) |b| {
            if (b.len >= len) return b;
            var x = b;
            x.free();
        }
        return cuda.DeviceBuffer.alloc(d, len);
    }

    pub fn give(list: *std.ArrayList(cuda.DeviceBuffer), gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        var x = b;
        if (list.items.len >= kept) return x.free();
        list.append(gpa, b) catch x.free();
    }

    fn allocOrEvict(p: *Parts, d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        return cuda.DeviceBuffer.alloc(d, len) catch |err| {
            if (err != error.OutOfDeviceMemory and err != error.OutOfMemory) return err;
            p.trimAll();
            return cuda.DeviceBuffer.alloc(d, len);
        };
    }

    fn takeFixed(p: *Parts, list: *std.ArrayList(cuda.DeviceBuffer), d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        while (list.pop()) |b| {
            if (b.len >= len) return b;
            var x = b;
            x.free();
        }
        return p.allocOrEvict(d, len);
    }

    pub fn takeSeq(p: *Parts, d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        return p.takeFixed(&p.seqs, d, len);
    }
    pub fn giveSeq(p: *Parts, gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        give(&p.seqs, gpa, b);
    }

    pub fn takeDraft(p: *Parts, d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        return p.takeFixed(&p.drafts, d, len);
    }
    pub fn giveDraft(p: *Parts, gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        give(&p.drafts, gpa, b);
    }

    pub fn takeRing(p: *Parts, d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        return p.takeFixed(&p.rings, d, len);
    }
    pub fn giveRing(p: *Parts, gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        give(&p.rings, gpa, b);
    }

    /// Best-fit reuse of an idle KV block within [len, 2 * len], else allocate (evicting idle pools on OOM).
    pub fn takeKv(p: *Parts, d: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
        var best: ?usize = null;
        const hi = len *| 2;
        for (p.kvs.items, 0..) |b, i| {
            if (b.len < len or b.len > hi) continue;
            if (best == null or b.len < p.kvs.items[best.?].len) best = i;
        }
        if (best) |idx| {
            const b = p.kvs.swapRemove(idx);
            p.kv_bytes -= b.len;
            return b;
        }
        return p.allocOrEvict(d, len);
    }

    /// Return a KV block to the idle pool, bounded by both `kept` count and `max_kv_bytes` total idle VRAM.
    pub fn giveKv(p: *Parts, gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        var x = b;
        if (x.len == 0 or x.len > max_kv_bytes) return x.free();
        while (p.kvs.items.len >= kept or p.kv_bytes + x.len > max_kv_bytes) {
            if (p.kvs.items.len == 0) return x.free();
            var old = p.kvs.orderedRemove(0);
            p.kv_bytes -= old.len;
            old.free();
        }
        p.kvs.append(gpa, x) catch return x.free();
        p.kv_bytes += x.len;
    }

    pub fn trimAll(p: *Parts) void {
        for (p.seqs.items) |*b| b.free();
        for (p.drafts.items) |*b| b.free();
        for (p.rings.items) |*b| b.free();
        for (p.kvs.items) |*b| b.free();
        p.seqs.clearRetainingCapacity();
        p.drafts.clearRetainingCapacity();
        p.rings.clearRetainingCapacity();
        p.kvs.clearRetainingCapacity();
        p.kv_bytes = 0;
    }

    pub fn deinit(p: *Parts, gpa: std.mem.Allocator) void {
        p.trimAll();
        p.seqs.deinit(gpa);
        p.drafts.deinit(gpa);
        p.rings.deinit(gpa);
        p.kvs.deinit(gpa);
    }
};

test "lane parts pool: best-fit KV reuse, byte-cap eviction, OOM trimAll retry, and clean deinit" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var next_ptr: u64 = 0x1000_0000;
        var allocs: usize = 0;
        var frees: usize = 0;
        var live: usize = 0;
        var oom_once: bool = false;
        fn alloc(out: *u64, _: usize) callconv(.c) abi.Result {
            if (oom_once) {
                oom_once = false;
                return 2; // CUDA_ERROR_OUT_OF_MEMORY
            }
            allocs += 1;
            live += 1;
            next_ptr += 0x10000;
            out.* = next_ptr;
            return 0;
        }
        fn free(_: u64) callconv(.c) abi.Result {
            frees += 1;
            live -= 1;
            return 0;
        }
        fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "fake";
            return 0;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuMemAlloc_v2 = Fake.alloc;
    drv.api.cuMemFree_v2 = Fake.free;
    drv.api.cuGetErrorName = Fake.errStr;
    drv.api.cuGetErrorString = Fake.errStr;
    var p: Parts = .{ .on = true };
    defer {
        p.deinit(t.allocator);
        std.debug.assert(Fake.live == 0);
    }
    // Fixed-size seq/draft/ring reuse hits pool with zero new allocs
    const s0 = try p.takeSeq(&drv, 1024);
    const d0 = try p.takeDraft(&drv, 2048);
    const r0 = try p.takeRing(&drv, 4096);
    p.giveSeq(t.allocator, s0);
    p.giveDraft(t.allocator, d0);
    p.giveRing(t.allocator, r0);
    const a_before = Fake.allocs;
    const s1 = try p.takeSeq(&drv, 1024);
    const d1 = try p.takeDraft(&drv, 2048);
    const r1 = try p.takeRing(&drv, 4096);
    try t.expectEqual(a_before, Fake.allocs);
    try t.expectEqual(s0.ptr, s1.ptr);
    try t.expectEqual(d0.ptr, d1.ptr);
    try t.expectEqual(r0.ptr, r1.ptr);
    p.giveSeq(t.allocator, s1);
    p.giveDraft(t.allocator, d1);
    p.giveRing(t.allocator, r1);
    // KV best-fit reuse within [len, 2*len]
    const k_small = try p.takeKv(&drv, 1000);
    const k_big = try p.takeKv(&drv, 1800);
    p.giveKv(t.allocator, k_big);
    p.giveKv(t.allocator, k_small);
    const k_got = try p.takeKv(&drv, 950);
    try t.expectEqual(k_small.ptr, k_got.ptr);
    p.giveKv(t.allocator, k_got);
    // Oversized (> max_kv_bytes) KV block is freed immediately rather than hoarded
    const huge = try p.takeKv(&drv, Parts.max_kv_bytes + 4096);
    const f_before = Fake.frees;
    p.giveKv(t.allocator, huge);
    try t.expectEqual(f_before + 1, Fake.frees);
    // OOM on alloc triggers trimAll() freeing all idle buffers and retries cleanly
    const used = cuda.usage(false);
    const prev_lim = try cuda.memory.setAllocationLimit(used.device + used.host + 4096);
    defer _ = cuda.memory.setAllocationLimit(prev_lim) catch {};
    var recovered = try p.takeKv(&drv, 5000);
    try t.expectEqual(@as(usize, 0), p.seqs.items.len);
    try t.expectEqual(@as(usize, 0), p.kvs.items.len);
    try t.expectEqual(@as(usize, 0), p.kv_bytes);
    recovered.free();
}
