//! Inkling 2 Mini's loop host layout: 48 private visit caches, whole-state snapshots and one-rank admission.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");

/// Maximum prompt chunk size (high-VRAM GPUs); compact size (<= 32 GiB GPUs) halves SWA rings and cuts scratch ~4x.
pub const max_prompt_rows: u32 = 2048;
pub const compact_prompt_rows: u32 = 512;
pub const compact_vram_limit: usize = 32 * 1024 * 1024 * 1024;

/// Choose prompt chunk rows from total device VRAM (<= 32 GiB -> 512, > 32 GiB -> 2048), honoring an explicit override.
pub fn selectPromptRows(total_vram_bytes: usize, override: ?u32) u32 {
    if (override) |r| if (r == 512 or r == 1024 or r == 2048) return r;
    if (total_vram_bytes > 0 and total_vram_bytes <= compact_vram_limit) return compact_prompt_rows;
    return max_prompt_rows;
}

/// Conservative prompt-pass scratch estimate (FITQ + loop buffers) for sizing prompt chunks against free VRAM.
pub fn promptScratchEstimate(rows: u32) u64 {
    return switch (rows) {
        2048 => 1350 * 1024 * 1024,
        1024 => 650 * 1024 * 1024,
        else => 320 * 1024 * 1024,
    };
}

/// Largest prompt pass (2048/1024/512) whose scratch, `streams` KV caches, and drafter fit `free_budget_bytes`.
pub fn selectPromptRowsForBudget(
    c: *const config.Text,
    p: *const plan_.Plan,
    context: u32,
    streams: u32,
    has_drafter: bool,
    total_vram_bytes: usize,
    free_budget_bytes: ?u64,
    override: ?u32,
) u32 {
    return selectPromptRowsForBudgetOpts(c, p, context, streams, has_drafter, total_vram_bytes, free_budget_bytes, override, false);
}

/// Largest prompt pass (2048/1024/512) fitting `free_budget_bytes`, accounting for `kv_int8` global KV savings.
pub fn selectPromptRowsForBudgetOpts(
    c: *const config.Text,
    p: *const plan_.Plan,
    context: u32,
    streams: u32,
    has_drafter: bool,
    total_vram_bytes: usize,
    free_budget_bytes: ?u64,
    override: ?u32,
    kv_int8: bool,
) u32 {
    if (override) |r| if (r == 512 or r == 1024 or r == 2048) return r;
    const room = free_budget_bytes orelse return selectPromptRows(total_vram_bytes, null);
    if (total_vram_bytes > compact_vram_limit) return max_prompt_rows;
    const n: u64 = @max(streams, 1);
    const draft_bytes: u64 = if (has_drafter) (768 * 1024 * 1024 + n * 48 * 1024 * 1024) else 0;
    const margin: u64 = 512 * 1024 * 1024;
    for ([_]u32{ 2048, 1024, 512 }) |rows| {
        const lay = CacheLayout.initWithOpts(c, p, context, rows, kv_int8) catch continue;
        const need = promptScratchEstimate(rows) + n * lay.bytes + draft_bytes + margin;
        if (need <= room) return rows;
    }
    return compact_prompt_rows;
}

pub fn validateLoad(c: *const config.Config, rank: usize, images: bool) !void {
    return validateLoadTp(c, rank, images);
}

pub fn validateLoadTp(c: *const config.Config, world: usize, images: bool) !void {
    if (images) return error.Inkling2LoopTextOnly;
    if (c.text.loop) |lp| {
        if (world != 1) return error.Inkling2LoopOneRankOnly;
        if (lp.gate_rank != 64) return error.UnsupportedLoopGateRank;
    } else {
        if (world != 1 and world != 2 and world != 4 and world != 8) return error.UnsupportedTpWorld;
        _ = try c.text.localText(@intCast(world));
    }
}

pub const SnapshotSlot = struct {
    kv_offset: u64,
    kv_bytes: u64,
    conv_offset: u64,
    conv_bytes: u64,
};

/// A stream or a saved prompt owns the same complete layout: no visit shares KV or convolution state with another.
pub const CacheLayout = struct {
    slots: [config.max_visits]SnapshotSlot,
    n: u32,
    bytes: u64,
    kv_int8: bool = false,

    pub fn init(c: *const config.Text, p: *const plan_.Plan, context: u32) !CacheLayout {
        return initWithOpts(c, p, context, max_prompt_rows, false);
    }

    /// Build a stream's 48-visit KV and convolution layout for prompt passes of up to `max_rows` tokens.
    pub fn initWithRows(c: *const config.Text, p: *const plan_.Plan, context: u32, max_rows: u32) !CacheLayout {
        return initWithOpts(c, p, context, max_rows, false);
    }

    /// Build a stream's 48-visit layout; `kv_int8` stores global K/V as per-head symmetric int8 + fp16 scale.
    pub fn initWithOpts(c: *const config.Text, p: *const plan_.Plan, context: u32, max_rows: u32, kv_int8: bool) !CacheLayout {
        if (context == 0 or context > c.max_context or p.n_visits != c.visitCount() or max_rows == 0 or max_rows > max_prompt_rows) return error.BadLoopCache;
        var out: CacheLayout = undefined;
        out.n = p.n_visits;
        out.bytes = 0;
        out.kv_int8 = kv_int8;
        const conv_values = 3 * (2 * @as(u64, c.local.kv * c.local.dim) + 2 * @as(u64, c.hidden));
        for (p.visits[0..p.n_visits], 0..) |visit, i| {
            const layer = p.layers[visit.layer];
            const rows: u32 = @min(max_rows, context);
            const tokens = if (layer.kind == .global)
                std.mem.alignForward(u32, context, 64)
            else
                std.mem.alignForward(u32, c.window + rows - 1, 64);
            const head_bytes: u64 = if (layer.kind == .global and kv_int8)
                @as(u64, layer.heads.dim) + 2
            else
                @as(u64, layer.heads.dim) * 2;
            const kv = try std.math.mul(u64, tokens, 2 * @as(u64, layer.heads.kv) * head_bytes);
            // The recurrence rounds each site then widens its complete state to FP32 before the FMAs.
            const conv = try std.math.mul(u64, conv_values, 4);
            out.slots[i] = .{ .kv_offset = out.bytes, .kv_bytes = kv, .conv_offset = 0, .conv_bytes = conv };
            out.bytes = try std.math.add(u64, out.bytes, kv);
        }
        var conv_offset = out.bytes;
        for (out.slots[0..out.n]) |*slot| {
            slot.conv_offset = conv_offset;
            conv_offset = try std.math.add(u64, conv_offset, slot.conv_bytes);
        }
        out.bytes = conv_offset;
        return out;
    }

    pub fn at(l: *const CacheLayout, visit: u32) SnapshotSlot {
        return l.slots[visit];
    }
};

/// The serial lane adapter's admission rule. One request occupies one complete 48-visit stream.
pub const Admission = struct {
    context: u32,

    pub fn fits(a: Admission, prompt: u32, max_tokens: u32) bool {
        return prompt <= a.context and max_tokens <= a.context - prompt;
    }
};

/// A prompt-cache save or restore copies every byte of this layout, including all four convolution recurrences.
pub fn snapshotBytes(l: *const CacheLayout) u64 {
    return l.bytes;
}

pub const Snapshot = struct {
    bytes: []u8,

    pub fn save(gpa: std.mem.Allocator, state: []const u8, l: *const CacheLayout) !Snapshot {
        if (state.len != l.bytes) return error.BadLoopSnapshot;
        return .{ .bytes = try gpa.dupe(u8, state) };
    }

    pub fn restore(s: *const Snapshot, state: []u8, l: *const CacheLayout) !void {
        if (s.bytes.len != l.bytes or state.len != l.bytes) return error.BadLoopSnapshot;
        @memcpy(state, s.bytes);
    }

    pub fn deinit(s: *Snapshot, gpa: std.mem.Allocator) void {
        gpa.free(s.bytes);
        s.* = undefined;
    }
};

test "a saved prompt restores every visit byte and owns its copy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const layout = try CacheLayout.init(&c.text, &p, 1);
    const state = try std.testing.allocator.alloc(u8, @intCast(layout.bytes));
    defer std.testing.allocator.free(state);
    for (state, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    var saved = try Snapshot.save(std.testing.allocator, state, &layout);
    defer saved.deinit(std.testing.allocator);
    @memset(state, 0xa5);
    try saved.restore(state, &layout);
    try std.testing.expectEqualSlices(u8, saved.bytes, state);
    try std.testing.expectError(error.BadLoopSnapshot, Snapshot.save(std.testing.allocator, state[0 .. state.len - 1], &layout));
}

test "Mini has 48 independent KV and convolution slots and a whole-state snapshot" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, config_test.mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const layout = try CacheLayout.init(&c.text, &p, 1_048_576);
    try std.testing.expectEqual(@as(u32, 48), layout.n);
    try std.testing.expectEqual(@as(u64, 3072 * 2 * 8 * 128 * 2), layout.at(0).kv_bytes);
    try std.testing.expectEqual(@as(u64, 1_048_576 * 2 * 8 * 128 * 2), layout.at(5).kv_bytes);
    try std.testing.expectEqual(@as(u64, 34_866_888_704), layout.bytes);
    try std.testing.expectEqual(layout.bytes, snapshotBytes(&layout));
    const compact = try CacheLayout.initWithRows(&c.text, &p, 1_048_576, compact_prompt_rows);
    try std.testing.expectEqual(@as(u64, 1536 * 2 * 8 * 128 * 2), compact.at(0).kv_bytes);
    try std.testing.expectEqual(@as(u64, 34_615_230_464), compact.bytes);
    try std.testing.expectEqual(@as(u32, 512), selectPromptRows(24 * 1024 * 1024 * 1024, null));
    try std.testing.expectEqual(@as(u32, 512), selectPromptRows(32 * 1024 * 1024 * 1024, null));
    try std.testing.expectEqual(@as(u32, 2048), selectPromptRows(64 * 1024 * 1024 * 1024, null));
    try std.testing.expectEqual(@as(u32, 1024), selectPromptRows(64 * 1024 * 1024 * 1024, 1024));
    const gib: u64 = 1024 * 1024 * 1024;
    // 24 GiB GPU after 15.9 GB weights (~7.2 GiB room): 1 stream @ 36K gets 2048; 16 streams @ 4K stays safe at 512.
    try std.testing.expectEqual(@as(u32, 2048), selectPromptRowsForBudget(&c.text, &p, 36000, 1, false, 24 * gib, 7 * gib, null));
    try std.testing.expectEqual(@as(u32, 512), selectPromptRowsForBudget(&c.text, &p, 4096, 16, false, 24 * gib, 7 * gib, null));
    try std.testing.expectEqual(@as(u32, 512), selectPromptRowsForBudget(&c.text, &p, 2048, 16, true, 24 * gib, 7 * gib, null));
    try std.testing.expectEqual(@as(u32, 2048), selectPromptRowsForBudget(&c.text, &p, 4096, 16, false, 24 * gib, 13 * gib, null));
    try std.testing.expectEqual(@as(u32, 1024), selectPromptRowsForBudget(&c.text, &p, 36000, 1, false, 24 * gib, 7 * gib, 1024));
    try std.testing.expect((Admission{ .context = 8192 }).fits(8000, 192));
    try std.testing.expectEqual(@as(u64, 79_872), layout.at(0).conv_bytes);
}

test "Mini loop load is one-rank text-only with rank-64 gated controllers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    try validateLoad(&c, 1, false);
    try std.testing.expectError(error.Inkling2LoopOneRankOnly, validateLoad(&c, 2, false));
    try std.testing.expectError(error.Inkling2LoopTextOnly, validateLoad(&c, 1, true));
}

test "pass two resets and only completed passes with a successor capture message banks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const lp = c.text.loop.?;
    var banks: u32 = 0;
    for (p.visits[0..p.n_visits]) |visit| {
        if (visit.pass == 2 and visit.layer == lp.core_start) try std.testing.expect(visit.hasMessages());
        if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) banks += 1;
    }
    try std.testing.expectEqual(lp.passes - 1, banks);
}

test "pass snapshots and rollback layout cover every visit" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), config_test.mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &precisions);
    const layout = try CacheLayout.init(&c.text, &p, 4096);
    try std.testing.expectEqual(@as(u32, 48), layout.n);
    try std.testing.expect(layout.at(17).kv_offset != layout.at(29).kv_offset);
    try std.testing.expectEqual(@as(u64, layout.at(46).conv_offset + layout.at(46).conv_bytes), layout.at(47).conv_offset);
}

test "global INT8 KV stores 16.25 KiB per token and keeps 256-byte visit alignment" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), config_test.mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &precisions);
    const i8_384k = try CacheLayout.initWithOpts(&c.text, &p, 393_216, compact_prompt_rows, true);
    try std.testing.expect(i8_384k.kv_int8);
    try std.testing.expectEqual(@as(u64, 393_216 * 2 * 8 * 130), i8_384k.at(5).kv_bytes);
    try std.testing.expectEqual(@as(u64, 1536 * 2 * 8 * 128 * 2), i8_384k.at(0).kv_bytes);
    for (0..i8_384k.n) |v| {
        const s = i8_384k.at(@intCast(v));
        try std.testing.expectEqual(@as(u64, 0), s.kv_offset % 256);
        try std.testing.expectEqual(@as(u64, 0), (s.kv_bytes / 2) % 256);
    }
    // 8 global visits * 16.25 KiB/tok * 393,216 + 40 SWA visits + conv fits under 6.5 GiB (leaves room on 24 GB GPU).
    try std.testing.expect(i8_384k.bytes < 6_980_000_000);
    // On 24 GiB GPU with 7 GiB free at 200K context, BF16 KV drops to 512 rows while INT8 KV keeps 2048 rows.
    const gib: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 512), selectPromptRowsForBudgetOpts(&c.text, &p, 200_000, 1, false, 24 * gib, 7 * gib, null, false));
    try std.testing.expectEqual(@as(u32, 2048), selectPromptRowsForBudgetOpts(&c.text, &p, 200_000, 1, false, 24 * gib, 7 * gib, null, true));
}
