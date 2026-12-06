//! Lockstep command broadcast between TP rank 0 and follower ranks (1..world-1) over NCCL broadcast.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");
const round = @import("loop_round.zig");

pub const Op = enum(u32) {
    stop = 0,
    add_slots = 1,
    reset = 2,
    rewind = 3,
    forward = 4,
    forward_batch = 5,
    forward_round = 6,
    snap_save = 7,
    snap_restore = 8,
    snap_drop = 9,
};

pub const Header = extern struct {
    op: u32 = 0,
    slot: u32 = 0,
    arg0: u32 = 0,
    arg1: u32 = 0,
    arg2: u32 = 0,
    arg3: u32 = 0,
    count: u32 = 0,
    payload_bytes: u32 = 0,
};

pub const SegMeta = extern struct {
    slot: u32,
    p0: u32,
    len: u32,
    pad: u32 = 0,
};

const max_payload: usize = 128 * 1024; // covers up to 32K tokens or 128 batch/chain segments

pub const Sync = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    group: *const cuda.tp_group.Group,
    hdr_dev: cuda.DeviceBuffer,
    pay_dev: cuda.DeviceBuffer,
    host_buf: []u8,
    next_snap_id: u64 = 1,
    stopped: bool = false,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, group: *const cuda.tp_group.Group) !Sync {
        var hdr_dev = try cuda.DeviceBuffer.alloc(d, 256);
        errdefer hdr_dev.free();
        var pay_dev = try cuda.DeviceBuffer.alloc(d, max_payload);
        errdefer pay_dev.free();
        const host_buf = try gpa.alloc(u8, max_payload);
        return .{ .gpa = gpa, .d = d, .group = group, .hdr_dev = hdr_dev, .pay_dev = pay_dev, .host_buf = host_buf };
    }

    pub fn deinit(sy: *Sync) void {
        sy.gpa.free(sy.host_buf);
        sy.pay_dev.free();
        sy.hdr_dev.free();
        sy.* = undefined;
    }

    fn sendHeader(sy: *Sync, s: cuda.Stream, hdr: Header, payload: []const u8) !void {
        var h = hdr;
        h.payload_bytes = @intCast(payload.len);
        if (payload.len > max_payload) return error.TpPayloadTooLarge;
        try cuda.copy_source.enqueue(sy.d, sy.hdr_dev.ptr, std.mem.asBytes(&h), s);
        try sy.group.broadcast(s, sy.hdr_dev.ptr, @sizeOf(Header), 0);
        if (payload.len > 0) {
            try cuda.copy_source.enqueue(sy.d, sy.pay_dev.ptr, payload, s);
            try sy.group.broadcast(s, sy.pay_dev.ptr, payload.len, 0);
        }
    }

    fn recvHeader(sy: *Sync, s: cuda.Stream) !Header {
        var h: Header = .{};
        try sy.group.broadcast(s, sy.hdr_dev.ptr, @sizeOf(Header), 0);
        try s.synchronize();
        try sy.hdr_dev.download(0, std.mem.asBytes(&h));
        if (h.payload_bytes > max_payload) return error.TpPayloadTooLarge;
        if (h.payload_bytes > 0) {
            try sy.group.broadcast(s, sy.pay_dev.ptr, h.payload_bytes, 0);
            try s.synchronize();
            try sy.pay_dev.download(0, sy.host_buf[0..h.payload_bytes]);
        }
        return h;
    }

    pub fn sendStop(sy: *Sync, s: cuda.Stream) void {
        if (sy.stopped) return;
        sy.stopped = true;
        sy.sendHeader(s, .{ .op = @intFromEnum(Op.stop) }, &.{}) catch {};
        s.synchronize() catch {};
    }

    pub fn nextSnapId(sy: *Sync) u64 {
        const id = sy.next_snap_id;
        sy.next_snap_id += 1;
        return id;
    }

    pub fn sendSnapSave(sy: *Sync, s: cuda.Stream, slot: usize, at: u32, id: u64) !void {
        try sy.sendHeader(s, .{
            .op = @intFromEnum(Op.snap_save),
            .slot = @intCast(slot),
            .arg0 = at,
            .arg1 = @truncate(id),
            .arg2 = @truncate(id >> 32),
        }, &.{});
    }

    pub fn sendSnapRestore(sy: *Sync, s: cuda.Stream, slot: usize, id: u64) !void {
        try sy.sendHeader(s, .{
            .op = @intFromEnum(Op.snap_restore),
            .slot = @intCast(slot),
            .arg1 = @truncate(id),
            .arg2 = @truncate(id >> 32),
        }, &.{});
    }

    pub fn sendSnapDrop(sy: *Sync, s: cuda.Stream, id: u64) void {
        if (sy.stopped) return;
        sy.sendHeader(s, .{
            .op = @intFromEnum(Op.snap_drop),
            .arg1 = @truncate(id),
            .arg2 = @truncate(id >> 32),
        }, &.{}) catch {};
    }

    pub fn sendAddSlots(sy: *Sync, s: cuda.Stream, n: usize) !void {
        try sy.sendHeader(s, .{ .op = @intFromEnum(Op.add_slots), .arg0 = @intCast(n) }, &.{});
    }

    pub fn sendReset(sy: *Sync, s: cuda.Stream, slot: usize) !void {
        try sy.sendHeader(s, .{ .op = @intFromEnum(Op.reset), .slot = @intCast(slot) }, &.{});
    }

    pub fn sendRewind(sy: *Sync, s: cuda.Stream, slot: usize, kept: usize) !void {
        try sy.sendHeader(s, .{ .op = @intFromEnum(Op.rewind), .slot = @intCast(slot), .arg0 = @intCast(kept) }, &.{});
    }

    pub fn sendForward(sy: *Sync, s: cuda.Stream, slot: usize, tokens: []const u32, p0: usize, head0: usize, heads: usize, record: bool) !void {
        try sy.sendHeader(s, .{
            .op = @intFromEnum(Op.forward),
            .slot = @intCast(slot),
            .arg0 = @intCast(p0),
            .arg1 = @intCast(head0),
            .arg2 = @intCast(heads),
            .arg3 = @intFromBool(record),
            .count = @intCast(tokens.len),
        }, std.mem.sliceAsBytes(tokens));
    }

    fn packSegs(sy: *Sync, comptime T: type, items: []const T) ![]const u8 {
        const meta_bytes = items.len * @sizeOf(SegMeta);
        var tok_bytes: usize = 0;
        for (items) |it| tok_bytes += it.tokens.len * 4;
        const total = meta_bytes + tok_bytes;
        if (total > max_payload) return error.TpPayloadTooLarge;
        for (items, 0..) |it, i| {
            const sm: SegMeta = .{ .slot = @intCast(it.slot), .p0 = @intCast(it.p0), .len = @intCast(it.tokens.len) };
            @memcpy(sy.host_buf[i * @sizeOf(SegMeta) ..][0..@sizeOf(SegMeta)], std.mem.asBytes(&sm));
        }
        var at = meta_bytes;
        for (items) |it| {
            const b = std.mem.sliceAsBytes(it.tokens);
            @memcpy(sy.host_buf[at..][0..b.len], b);
            at += b.len;
        }
        return sy.host_buf[0..total];
    }

    pub fn sendForwardBatch(sy: *Sync, s: cuda.Stream, batch: []const engine.BatchSeg) !void {
        const pay = try sy.packSegs(engine.BatchSeg, batch);
        try sy.sendHeader(s, .{ .op = @intFromEnum(Op.forward_batch), .count = @intCast(batch.len) }, pay);
    }

    pub fn sendForwardRound(sy: *Sync, s: cuda.Stream, chains: []const round.Chain, head0: usize, heads: usize, record: bool) !void {
        const pay = try sy.packSegs(round.Chain, chains);
        try sy.sendHeader(s, .{
            .op = @intFromEnum(Op.forward_round),
            .arg1 = @intCast(head0),
            .arg2 = @intCast(heads),
            .arg3 = @intFromBool(record),
            .count = @intCast(chains.len),
        }, pay);
    }

    /// Follower rank replay loop: waits for rank 0 commands and runs identical Model steps until `stop`.
    pub fn followLoop(sy: *Sync, m: *engine.Model, k: *const engine.Kernels, s: cuda.Stream) !void {
        var batch_buf: [engine.max_slots]engine.BatchSeg = undefined;
        var chain_buf: [engine.max_slots]round.Chain = undefined;
        var snaps: std.AutoHashMapUnmanaged(u64, *engine.Model.Saved) = .empty;
        defer {
            var it = snaps.valueIterator();
            while (it.next()) |sv| m.drop(s, sv.*);
            snaps.deinit(sy.gpa);
        }
        while (true) {
            const h = try sy.recvHeader(s);
            const op: Op = std.enums.fromInt(Op, h.op) orelse return error.BadTpOp;
            switch (op) {
                .stop => return,
                .add_slots => try m.addSlots(s, h.arg0),
                .reset => {
                    m.slot = h.slot;
                    try m.reset(s);
                },
                .rewind => {
                    m.slot = h.slot;
                    try m.rewind(k, s, h.arg0);
                },
                .forward => {
                    m.slot = h.slot;
                    const toks: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, sy.host_buf[0 .. @as(usize, h.count) * 4]));
                    try m.forward(k, s, toks, h.arg0, h.arg1, h.arg2, h.arg3 != 0);
                },
                .forward_batch => {
                    const n: usize = h.count;
                    const meta_bytes = n * @sizeOf(SegMeta);
                    const metas: []const SegMeta = @alignCast(std.mem.bytesAsSlice(SegMeta, sy.host_buf[0..meta_bytes]));
                    var at = meta_bytes;
                    for (metas, 0..) |sm, i| {
                        const len_b = @as(usize, sm.len) * 4;
                        batch_buf[i] = .{ .slot = sm.slot, .p0 = sm.p0, .tokens = @alignCast(std.mem.bytesAsSlice(u32, sy.host_buf[at..][0..len_b])) };
                        at += len_b;
                    }
                    try m.forwardBatch(k, s, batch_buf[0..n]);
                },
                .forward_round => {
                    const n: usize = h.count;
                    const meta_bytes = n * @sizeOf(SegMeta);
                    const metas: []const SegMeta = @alignCast(std.mem.bytesAsSlice(SegMeta, sy.host_buf[0..meta_bytes]));
                    var at = meta_bytes;
                    for (metas, 0..) |sm, i| {
                        const len_b = @as(usize, sm.len) * 4;
                        chain_buf[i] = .{ .slot = sm.slot, .p0 = sm.p0, .tokens = @alignCast(std.mem.bytesAsSlice(u32, sy.host_buf[at..][0..len_b])) };
                        at += len_b;
                    }
                    try round.forward(m, k, s, chain_buf[0..n], h.arg1, h.arg2, h.arg3 != 0);
                },
                .snap_save => {
                    m.slot = h.slot;
                    const id: u64 = (@as(u64, h.arg2) << 32) | h.arg1;
                    const sv = try m.save(s, h.arg0);
                    errdefer m.drop(s, sv);
                    try snaps.put(sy.gpa, id, sv);
                },
                .snap_restore => {
                    m.slot = h.slot;
                    const id: u64 = (@as(u64, h.arg2) << 32) | h.arg1;
                    const sv = snaps.get(id) orelse return error.BadLoopSnapshot;
                    try m.restore(s, sv);
                },
                .snap_drop => {
                    const id: u64 = (@as(u64, h.arg2) << 32) | h.arg1;
                    if (snaps.fetchRemove(id)) |kv| m.drop(s, kv.value);
                },
            }
        }
    }
};
