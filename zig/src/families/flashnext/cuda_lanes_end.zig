//! A Flash Next lane whose reply finished, stood after its last committed token for the prompt cache (Reuse.end).
const std = @import("std");
const lanes = @import("lanes");

/// TF_FLASHNEXT_PLANT_REPLY_END=1 (proofs only): a kept reply end has its first DeltaNet state zeroed first, so the
fn planted() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_PLANT_REPLY_END", false) catch false;
}

/// Before the lane drops: a reply that ended (stop or length) offers the cache its state where the lane stands one
pub fn offer(self: anytype, s: *lanes.Stream, l: anytype) void {
    const hook = s.reuse.end orelse return;
    if (!s.finished or (s.reason != .stop and s.reason != .length) or l.filled != null) return;
    const at = stand(self, s, l) catch return orelse return;
    if (planted()) plant(self, l) catch return;
    hook.at(hook.ptr, s, at);
}

/// Where the lane stands for a kept state (null: not one token short of its context, as after an end token fed
fn stand(self: anytype, s: *const lanes.Stream, l: anytype) !?u32 {
    const context = s.context.items;
    const fed = l.seq.fed;
    if (fed + 1 != context.len) return null;
    const d = if (l.draft) |*x| x else return @intCast(fed);
    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
    if (l.seq.fed != fed) return null;
    if (!d.has_head) return @intCast(fed);
    if (d.drafted > 0) {
        d.len -= d.drafted;
        d.drafted = 0;
    }
    if (d.len == fed) return @intCast(fed);
    // the head reads row r's streams with the token after it: the window's kept rows, or the prompt's last row
    const rows: u64 = if (d.rows > 0 and d.len + d.rows == fed) d.streams.ptr else if (d.rows == 0 and d.len + 1 == fed) d.prompt_last else return null;
    try self.ops().absorb(d, context[d.len + 1 .. fed + 1], rows, false);
    return if (d.len == fed) @intCast(fed) else null;
}

/// The planted fault: the first linear layer's DeltaNet state zeroed on the lane the cache copies next.
fn plant(self: anytype, l: anytype) !void {
    const st = self.stream;
    const b = l.seq.state[0];
    try st.d.check(st.d.api.cuMemsetD8Async(b.ptr, 0, b.len, st.handle), "cuMemsetD8Async");
    try st.synchronize();
    std.log.warn("flash next: TF_FLASHNEXT_PLANT_REPLY_END planted a zeroed DeltaNet state in a kept reply end", .{});
}
