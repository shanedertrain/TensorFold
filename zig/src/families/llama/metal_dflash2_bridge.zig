//! Bridge connecting auto-detected Metal DFlash2 drafters to Llama's `backend.Slots` and `drafter.Drafter`.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const fwd = @import("forward.zig");
const backend = @import("backend.zig");
const md = @import("metal_dflash2.zig");
const dr = @import("drafter.zig");

/// Ensure `d.dflash2` is initialized against `m.model` (target) when `d.model.dflash2 != null`.
pub fn ensure(d: *dr.Drafter, m: *backend.Metal) !?*md.Drafter {
    const loaded = d.model.dflash2 orelse return null;
    if (d.dflash2) |df| return df;
    const df = try md.Drafter.initFromLoaded(d.gpa, m.model, loaded.*, false, d.slots.len);
    d.dflash2 = df;
    return df;
}

fn slotIndex(d: *dr.Drafter, stream: *lanes.Stream) ?usize {
    const slot = d.slotFor(stream.proposer) orelse return null;
    return (@intFromPtr(slot) - @intFromPtr(d.slots.ptr)) / @sizeOf(dr.Drafter.Slot);
}

pub fn tapPrepare(ctx: *anyopaque, m: *backend.Metal) anyerror!?fwd.Tap {
    const d: *dr.Drafter = @ptrCast(@alignCast(ctx));
    const df = (try ensure(d, m)) orelse return null;
    return .{ .layers = df.tapList(), .buf = undefined, .pipe = df.pipes.tap };
}

pub fn onPrefillTaps(ctx: *anyopaque, m: *backend.Metal, stream: *lanes.Stream, buf: mtl.Buffer, start: usize, rows: usize) anyerror!void {
    const d: *dr.Drafter = @ptrCast(@alignCast(ctx));
    const df = (try ensure(d, m)) orelse return;
    const idx = slotIndex(d, stream) orelse return;
    try df.absorbTaps(idx, buf, 0, start, rows);
}

pub fn onVerifyTaps(ctx: *anyopaque, m: *backend.Metal, stream: *lanes.Stream, buf: mtl.Buffer, row0: usize, start: usize, rows: usize) void {
    const d: *dr.Drafter = @ptrCast(@alignCast(ctx));
    const df = (ensure(d, m) catch return) orelse return;
    const idx = slotIndex(d, stream) orelse return;
    df.noteVerify(idx, buf, row0, start, rows);
}

pub fn onKeep(ctx: *anyopaque, m: *backend.Metal, stream: *lanes.Stream, kept: usize) anyerror!void {
    const d: *dr.Drafter = @ptrCast(@alignCast(ctx));
    const df = (try ensure(d, m)) orelse return;
    const idx = slotIndex(d, stream) orelse return;
    try df.commitKeep(idx, kept);
}

pub fn onRelease(ctx: *anyopaque, stream: *lanes.Stream) void {
    const d: *dr.Drafter = @ptrCast(@alignCast(ctx));
    const df = d.dflash2 orelse return;
    const idx = slotIndex(d, stream) orelse return;
    df.resetSlot(idx);
}

/// Propose up to `max_draft` tokens from DFlash2 for `r`, trimming at EOS.
pub fn propose(r: *dr.Request, df: *md.Drafter, context: []const u32, max_draft: i64) ![]const u32 {
    if (context.len == 0 or max_draft <= 0) return r.out.items;
    const anchor = context.len - 1;
    const pending = context[anchor];
    var buf: [16]u32 = undefined;
    const want: usize = @intCast(@min(max_draft, @as(i64, @intCast(df.loaded.config.block - 1))));
    const got = try df.proposeBlock(r.slot, pending, anchor, buf[0..want]);
    try r.out.appendSlice(r.gpa, buf[0..got]);
    for (r.out.items, 0..) |t, i| if (std.mem.indexOfScalar(u32, r.eos, t) != null) {
        r.out.shrinkRetainingCapacity(i + 1);
        break;
    };
    return r.out.items;
}
