//! The shared pass's MoE write-back: the s.slots' fp32 sum, the adds and the kept branch.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const LayerKeep = batch.LayerKeep;
const dims = wt.dims;

/// After a layer's experts, when something adds to or keeps its output: the s.slots' fp32 sum, adds, kept branch.
pub fn moeAdds(self: anytype, layer: usize, keep: LayerKeep) !void {
    const add = self.addAt(layer);
    if (add == null and keep.moe_branch == 0) return;
    const s = self.s;
    const n = self.rows;
    // a prompt pass's rank exchange (cuda_moe_exchange.zig) already left the sum in moe_f32
    if (!self.pending_f32) try sumSlots(self, 0, n);
    if (add) |m| try m.add(m.ctx, layer, s.mixed, s.picks, s.wts, s.moe_f32, n);
    if (keep.moe_branch != 0) try self.sumSlices(s.moe_f32, keep.moe_branch, true, n * dims, 1);
    self.pending_f32 = true;
}

/// moe_f32's rows [r0, r0 + rows): each row's s.slots of y times its weights, summed in slot order (fn_moe_sum).
pub fn sumSlots(self: anytype, r0: usize, rows: usize) !void {
    const s = self.s;
    var a: cuda.Args = .{};
    a.add(s.y + r0 * s.slots * dims * 4);
    a.add(s.wts + r0 * s.slots * 4);
    a.add(s.moe_f32 + r0 * dims * 4);
    a.add(batch.cint(dims));
    a.add(batch.cint(s.slots));
    try cuda.launch.launch(self.k.moe_sum, .{ .grid = .{ .x = @intCast(rows), .y = dims / 256 }, .block = .{ .x = 256 } }, self.stream, &a);
}

/// Serving TP2 masked slot sum: skips unowned routed s.slots (picks_ep >= skip) and reads optional BF16 shared down
pub fn sumSlotsMasked(self: anytype, r0: usize, rows: usize, picks_ep: u64, skip: i32, has_shared: bool, shared_bf16: u64) !void {
    const s = self.s;
    var a: cuda.Args = .{};
    a.add(s.y + r0 * s.slots * dims * 4);
    a.add(s.wts + r0 * s.slots * 4);
    a.add(picks_ep + r0 * s.slots * 4);
    a.add(if (shared_bf16 != 0) shared_bf16 + r0 * dims * 2 else @as(u64, 0));
    a.add(s.moe_f32 + r0 * dims * 4);
    a.add(batch.cint(dims));
    a.add(batch.cint(s.slots));
    a.add(skip);
    a.add(@as(c_int, @intFromBool(has_shared)));
    try cuda.launch.launch(self.k.moe_sum_masked, .{ .grid = .{ .x = @intCast(rows), .y = dims / 256 }, .block = .{ .x = 256 } }, self.stream, &a);
}
