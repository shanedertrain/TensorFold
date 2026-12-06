//! roll.replayMany with a driver that counts launches: the batched replay's launches when the lanes fit, none on a refu
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const env = @import("sys").env;
const parts = @import("cuda_batch_state.zig");
const roll = @import("cuda_mtp_roll.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;
const Heads = @import("cuda_heads.zig").Heads;
const gdn = @import("cuda_gdn.zig");

const Mock = struct {
    var calls: usize = 0;
    var grids: [64][3]c_uint = undefined;
    fn launch(_: cuda.abi.Function, x: c_uint, y: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        if (calls < grids.len) grids[calls] = .{ x, y, z };
        calls += 1;
        return 0;
    }
};

/// batch_k as replayMany reads it: the lanes' front and chain for a head set, and the rollback's move.
const Kernels = struct {
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    late_roll: cuda.Function,

    pub fn gdnSet(k: *const Kernels, _: Heads) error{RowShape}!*const Kernels {
        return k;
    }
};

const Engine = struct { layers: []Layer, n_layers: usize, batch_k: Kernels, stream: *const cuda.Stream };
const Scratch = struct { cap: usize, gq: u64 = 0x10000, gk: u64 = 0x20000, gv: u64 = 0x30000, ggb: u64 = 0x40000, ys: u64 = 0x50000 };
const Seq = struct { conv: []cuda.DeviceBuffer, state: []cuda.DeviceBuffer, tail: cuda.DeviceBuffer };
const Draft = struct {
    keep: parts.Keep = .{},
    saved: cuda.DeviceBuffer,
    layout: struct { tail_at: usize = 0x100, nrow_at: usize = 0x200 } = .{},
};

fn buf(d: *const cuda.Driver, ptr: u64) cuda.DeviceBuffer {
    return .{ .d = d, .ptr = ptr, .len = 0 };
}

const max_lanes = roll.lanes_max + 1;

/// A rig: two DeltaNet layers around an attention layer, `n` lanes each with its own windows, states and saved rows.
const Rig = struct {
    d: cuda.Driver = undefined,
    stream: cuda.Stream = undefined,
    layers: [3]Layer = undefined,
    e: Engine = undefined,
    conv: [max_lanes][2]cuda.DeviceBuffer = undefined,
    state: [max_lanes][2]cuda.DeviceBuffer = undefined,
    seqs: [max_lanes]Seq = undefined,
    seq_ptrs: [max_lanes]*Seq = undefined,
    drafts: [max_lanes]Draft = undefined,
    draft_ptrs: [max_lanes]*Draft = undefined,

    fn init(r: *Rig) void {
        r.d.api.cuLaunchKernel = Mock.launch;
        r.stream = .{ .d = &r.d, .handle = null };
        @memset(std.mem.asBytes(&r.layers), 0);
        for (&r.layers, 0..) |*lw, i| {
            lw.linear = i != 1;
            lw.heads = .half;
        }
        const f: cuda.Function = .{ .d = &r.d, .handle = @ptrFromInt(1) };
        r.e = .{ .layers = &r.layers, .n_layers = 3, .batch_k = .{ .lanes_front = f, .lanes_chain = f, .late_roll = f }, .stream = &r.stream };
        for (0..max_lanes) |i| {
            for (0..2) |li| {
                r.conv[i][li] = buf(&r.d, 0x100000 + (i * 2 + li) * 0x1000);
                r.state[i][li] = buf(&r.d, 0x400000 + (i * 2 + li) * 0x1000);
            }
            r.seqs[i] = .{ .conv = &r.conv[i], .state = &r.state[i], .tail = buf(&r.d, 0x800000 + i * 0x1000) };
            r.seq_ptrs[i] = &r.seqs[i];
            r.drafts[i] = .{ .saved = buf(&r.d, 0x900000 + i * 0x10000) };
            for (0..3) |layer| r.drafts[i].keep.layers[layer] = .{ .proj = 0xa00000 + (i * 3 + layer) * 0x1000, .hist = 0xc00000 + (i * 3 + layer) * 0x1000 };
            r.draft_ptrs[i] = &r.drafts[i];
        }
    }

    fn run(r: *Rig, s: *const Scratch, keeps: []const usize) !bool {
        Mock.calls = 0;
        return roll.replayMany(&r.e, s, r.seq_ptrs[0..keeps.len], r.draft_ptrs[0..keeps.len], keeps);
    }
};

test "batched rollback replay: a front and a chain for each DeltaNet layer over every lane, then a move a lane" {
    var rig: Rig = .{};
    rig.init();
    _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");
    const s: Scratch = .{ .cap = 64 };
    // control: the counter sees the launches (two DeltaNet layers x (front, chain), then one fn_late_roll a lane)
    for ([_]usize{ 2, 3, roll.lanes_max }) |n| {
        var keeps: [roll.lanes_max]usize = undefined;
        for (keeps[0..n], 0..) |*k, i| k.* = 1 + i % 5;
        try t.expect(try rig.run(&s, keeps[0..n]));
        try t.expectEqual(4 + n, Mock.calls);
    }
    // the front's grid: the widest lane's rows, key and value heads of one rank's half, a z per lane
    const keeps = [_]usize{ 2, 5, 3 };
    try t.expect(try rig.run(&s, &keeps));
    try t.expectEqual([3]c_uint{ 5, 8 + 24, 3 }, Mock.grids[0]);
    // the chain's: value heads, the value dimension in 16s, a z per lane
    try t.expectEqual([3]c_uint{ 24, gdn.dv / 16, 3 }, Mock.grids[1]);
}

test "batched rollback replay: lanes out of the lanes kernels' reach launch nothing and answer false" {
    var rig: Rig = .{};
    rig.init();
    _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");
    defer _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");
    const s: Scratch = .{ .cap = 64 };
    // one lane keeps the lone replay
    try t.expect(!try rig.run(&s, &.{3}));
    try t.expectEqual(@as(usize, 0), Mock.calls);
    // more lanes than the lane table holds
    var many: [max_lanes]usize = @splat(2);
    try t.expect(!try rig.run(&s, &many));
    try t.expectEqual(@as(usize, 0), Mock.calls);
    // a lane of 64 rows (the chain would take fn_gdn_chain_tpr) or none
    try t.expect(!try rig.run(&s, &.{ 2, 64 }));
    try t.expect(!try rig.run(&s, &.{ 2, 0 }));
    // more kept rows than the scratch holds
    const small: Scratch = .{ .cap = 4 };
    try t.expect(!try rig.run(&small, &.{ 2, 3 }));
    try t.expectEqual(@as(usize, 0), Mock.calls);
    // saved rows or windows not 16-byte aligned
    rig.drafts[1].keep.layers[2].proj += 8;
    try t.expect(!try rig.run(&s, &.{ 2, 2 }));
    rig.drafts[1].keep.layers[2].proj -= 8;
    rig.drafts[0].keep.layers[0].hist += 4;
    try t.expect(!try rig.run(&s, &.{ 2, 2 }));
    rig.drafts[0].keep.layers[0].hist -= 4;
    try t.expectEqual(@as(usize, 0), Mock.calls);
    // switched off with the lanes kernels
    _ = env.setenv("TF_FLASHNEXT_GDN_LANES", "0", 1);
    try t.expect(!try rig.run(&s, &.{ 2, 2 }));
    try t.expectEqual(@as(usize, 0), Mock.calls);
}
