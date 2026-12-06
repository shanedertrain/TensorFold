//! Prompt rows a pass: TF_FLASHNEXT_CHUNK while another stream decodes, TF_FLASHNEXT_CHUNK_SOLO when none does.
const std = @import("std");
const batch = @import("cuda_batch.zig");
const solo_chunk = @import("lanes").solo_chunk;

/// TF_FLASHNEXT_CHUNK's rows a pass: unset or blank is the default; 1 to batch.max_chunk, the rest refused.
pub fn parseChunk(v: ?[]const u8) !usize {
    return @import("sys").environment.value(usize, "TF_FLASHNEXT_CHUNK", v, batch.default_chunk) catch return error.BadChunk;
}

pub fn chunkRows() !usize {
    return parseChunk(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK"));
}

/// A pass's rows on a server of one stream: no request waits on a pass there, and this takes most of 16,384's gain.
pub const lone_rows: usize = 8192;
/// A solo pass's rows on two cards (--tp 2, no stream decoding yet): 2,048 rows per F7 half lifts routed MoE into
pub const tp2_solo_rows: usize = 4096;
/// Minimum free device bytes on the tighter card to auto-enable `tp2_solo_rows` (explicit TF_FLASHNEXT_CHUNK_SOLO
pub const tp2_solo_min_free_bytes: u64 = 8 << 30;

/// TF_FLASHNEXT_CHUNK_SOLO's rows with a caller-supplied unset default `default_solo`; below `busy`, refused.
pub fn parseSoloWith(v: ?[]const u8, busy: usize, default_solo: usize) !usize {
    const set = @import("sys").environment.parse("TF_FLASHNEXT_CHUNK_SOLO", v) catch return error.BadChunk;
    if (set == null) return @max(busy, default_solo);
    return solo_chunk.parse(v, .{ .busy = busy, .most = batch.max_chunk }) catch {
        // a value below the busy chunk is the usual mistake, so it is named before the plain refusal
        if (!@import("builtin").is_test and set.? < busy) std.log.err("TF_FLASHNEXT_CHUNK_SOLO=\"{s}\": expected at least TF_FLASHNEXT_CHUNK ({d})", .{ v.?, busy });
        return error.BadChunk;
    };
}

/// TF_FLASHNEXT_CHUNK_SOLO's rows: unset or blank, `lone_rows` when `lone`, else `busy` (off); below `busy`, refused.
pub fn parseSolo(v: ?[]const u8, busy: usize, lone: bool) !usize {
    return parseSoloWith(v, busy, if (lone) lone_rows else busy);
}

pub fn soloRows(busy: usize, lone: bool) !usize {
    return parseSolo(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK_SOLO"), busy, lone);
}

pub fn soloRowsFor(busy: usize, lone: bool, tp2: bool) !usize {
    const def = if (lone) lone_rows else if (tp2) tp2_solo_rows else busy;
    return parseSoloWith(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK_SOLO"), busy, def);
}

/// Keeps auto-selected TP2 solo rows only when the tighter card has at least `tp2_solo_min_free_bytes` left; an
pub fn tp2SoloFits(left_bytes: u64, solo: usize, busy: usize, asked: bool) usize {
    if (solo <= busy or asked) return solo;
    return if (left_bytes >= tp2_solo_min_free_bytes) solo else busy;
}

/// Whether TF_FLASHNEXT_CHUNK_SOLO names the lone pass's rows (a load refuses it rather than narrowing it).
pub fn soloAsked() bool {
    const set = @import("sys").environment.parse("TF_FLASHNEXT_CHUNK_SOLO", @import("sys").environment.rawText("TF_FLASHNEXT_CHUNK_SOLO")) catch return true;
    return set != null;
}

/// The rows the pass of stream `own` takes when it starts: lanes.solo_chunk's rule on the lanes' `filled`.
pub fn passRows(lanes: anytype, own: anytype, solo: usize, busy: usize) usize {
    return solo_chunk.passRows(lanes, own, "filled", solo, busy);
}

/// Rows from which a read-out takes the tiles (TF_FLASHNEXT_READOUT_ROWS, default 64, 0 never), read once at load.
pub fn readoutTileRows() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_READOUT_ROWS", 64) catch 64;
    return if (r == 0) std.math.maxInt(usize) else r;
}

test "TF_FLASHNEXT_CHUNK takes 1 to the largest measured pass and refuses the rest" {
    try std.testing.expectEqual(batch.default_chunk, try parseChunk(null));
    try std.testing.expectEqual(batch.default_chunk, try parseChunk(""));
    try std.testing.expectEqual(@as(usize, 1536), try parseChunk("1536"));
    try std.testing.expectEqual(@as(usize, 4096), try parseChunk("4096"));
    try std.testing.expectEqual(batch.max_chunk, try parseChunk("16384"));
    for ([_][]const u8{ "0", "16385", "-1", "4k" }) |bad| try std.testing.expectError(error.BadChunk, parseChunk(bad));
}

test "TF_FLASHNEXT_CHUNK_SOLO is off unset, takes the busy chunk to the largest pass and refuses the rest" {
    try std.testing.expectEqual(@as(usize, 1536), try parseSolo(null, 1536, false));
    try std.testing.expectEqual(@as(usize, 1536), try parseSolo("", 1536, false));
    try std.testing.expectEqual(@as(usize, 8192), try parseSolo("8192", 1536, false));
    try std.testing.expectEqual(@as(usize, 1536), try parseSolo("1536", 1536, false));
    for ([_][]const u8{ "1024", "0", "16385", "8k" }) |bad| try std.testing.expectError(error.BadChunk, parseSolo(bad, 1536, false));
}

test "a server of one stream takes the larger pass unless the variable or a larger busy chunk says otherwise" {
    try std.testing.expectEqual(lone_rows, try parseSolo(null, 1536, true));
    try std.testing.expectEqual(@as(usize, 8192), try parseSolo("", 1536, true));
    try std.testing.expectEqual(@as(usize, 1536), try parseSolo("1536", 1536, true));
    try std.testing.expectEqual(@as(usize, 16384), try parseSolo(null, 16384, true));
}

test "a pass takes the solo rows unless another lane decodes; prompts still filling do not count" {
    const L = struct { filled: ?usize };
    var m: std.AutoHashMapUnmanaged(u32, L) = .empty;
    defer m.deinit(std.testing.allocator);
    try m.put(std.testing.allocator, 0, .{ .filled = 0 });
    try std.testing.expectEqual(@as(usize, 8192), passRows(&m, 0, 8192, 1536));
    try m.put(std.testing.allocator, 1, .{ .filled = 3072 });
    try std.testing.expectEqual(@as(usize, 8192), passRows(&m, 0, 8192, 1536));
    m.getPtr(1).?.filled = null;
    try std.testing.expectEqual(@as(usize, 1536), passRows(&m, 0, 8192, 1536));
    try std.testing.expectEqual(@as(usize, 1536), passRows(&m, 0, 1536, 1536));
}

test "TP2 auto solo chunk defaults to 4096 when unset, respects explicit overrides and the 8 GiB free-room floor" {
    try std.testing.expectEqual(@as(usize, 4096), try parseSoloWith(null, 1536, tp2_solo_rows));
    try std.testing.expectEqual(@as(usize, 4096), try parseSoloWith("", 1536, tp2_solo_rows));
    try std.testing.expectEqual(@as(usize, 1536), try parseSoloWith("1536", 1536, tp2_solo_rows));
    try std.testing.expectEqual(@as(usize, 6144), try parseSoloWith("6144", 1536, tp2_solo_rows));
    try std.testing.expectEqual(@as(usize, 6144), try parseSoloWith(null, 6144, tp2_solo_rows));
    try std.testing.expectError(error.BadChunk, parseSoloWith("1024", 1536, tp2_solo_rows));
    try std.testing.expectEqual(@as(usize, 4096), tp2SoloFits(8 << 30, 4096, 1536, false));
    try std.testing.expectEqual(@as(usize, 1536), tp2SoloFits((8 << 30) - 1, 4096, 1536, false));
    try std.testing.expectEqual(@as(usize, 4096), tp2SoloFits(1 << 30, 4096, 1536, true));
}
