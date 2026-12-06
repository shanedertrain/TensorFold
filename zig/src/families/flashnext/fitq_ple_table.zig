//! FITQ n-gram table staging for Flash Next Metal (int8row shards or FQNG v2 side file, CPU map/SSD reads).
const std = @import("std");
const load = @import("metal_fitq_load.zig");

pub const NGRAM_HEADS = 16;
pub const NGRAM_DIM: usize = 160;
pub const NGRAM_ROW_MAX: usize = 2 + NGRAM_DIM;

/// Staged n-gram row bytes: fp16 scale plus 160 int8row codes.
pub fn ngramRow(_: bool) usize {
    return NGRAM_ROW_MAX;
}

/// Worker thread cap and default tuning for n-gram random-row staging.
pub const STAGE_WORKERS = 32;
pub const STAGE_WORKERS_DEFAULT = 8;
pub const STAGE_MIN_DEFAULT = 64;

/// N-gram table shards in shard order (int8row only), or a side file holding only the slice's touched rows.
pub const Table = struct {
    rows: []load.Rows,
    starts: []const u64,
    side: ?Side = null,
    eight: bool = true,
    ssd_pages: []const []u8 = &.{},
    workers: u32 = STAGE_WORKERS_DEFAULT,
    stage_min: u32 = STAGE_MIN_DEFAULT,

    pub fn rowBytes(t: *const Table) usize {
        return ngramRow(t.eight);
    }

    pub fn of(a: std.mem.Allocator, shards: []const load.Rows, side: ?Side) !Table {
        const n = shards.len;
        if (side != null and n != 0) return error.FitqNgramRowsBesideTable;
        const rows = try a.alloc(load.Rows, n);
        const starts = try a.alloc(u64, n + 1);
        const seen = try a.alloc(bool, n);
        defer a.free(seen);
        @memset(seen, false);
        for (shards) |t| {
            const name = t.record.name;
            const at = std.mem.lastIndexOf(u8, name, "shard_") orelse return error.FitqUnexpectedRecord;
            const end = std.mem.indexOfScalarPos(u8, name, at, '.') orelse name.len;
            const s = try std.fmt.parseInt(usize, name[at + 6 .. end], 10);
            if (s >= n or seen[s] or t.record.kind != .int8row or t.record.shape[1] != NGRAM_DIM) return error.FitqUnexpectedRecord;
            seen[s] = true;
            rows[s] = t;
        }
        starts[0] = 0;
        for (rows, 0..) |t, s| starts[s + 1] = starts[s] + t.record.shape[0];
        var pages: []const []u8 = &.{};
        if (n > 0) switch (rows[0].source) {
            .ssd => |s| {
                const bufs = try a.alloc([]u8, STAGE_WORKERS);
                for (bufs) |*b| b.* = try a.alloc(u8, s.staging.len);
                pages = bufs;
            },
            .mapped => {},
        };
        return .{ .rows = rows, .starts = starts, .side = side, .eight = true, .ssd_pages = pages };
    }
};

/// Table rows by ascending global id (FQNG v2: int8row rows of 162 bytes).
pub const Side = struct {
    ids: []const u64,
    rows: []const u8,
    eight: bool = true,

    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Side {
        if (bytes.len < 16 or !std.mem.eql(u8, bytes[0..4], "FQNG")) return error.FitqNgramRowsFile;
        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != 2) return error.FitqNgramRowsFile;
        const rb = NGRAM_ROW_MAX;
        const n: usize = @intCast(std.mem.readInt(u64, bytes[8..16], .little));
        if (bytes.len != 16 + n * (8 + rb)) return error.FitqNgramRowsFile;
        const ids = try a.alloc(u64, n);
        const rows = try a.alloc(u8, n * rb);
        for (0..n) |i| {
            const at = 16 + i * (8 + rb);
            ids[i] = std.mem.readInt(u64, bytes[at..][0..8], .little);
            if (i > 0 and ids[i] <= ids[i - 1]) return error.FitqNgramRowsFile;
            @memcpy(rows[i * rb ..][0..rb], bytes[at + 8 ..][0..rb]);
        }
        return .{ .ids = ids, .rows = rows, .eight = true };
    }

    pub fn row(s: Side, id: u64) ![]const u8 {
        const i = std.sort.binarySearch(u64, s.ids, id, struct {
            fn order(x: u64, y: u64) std.math.Order {
                return std.math.order(x, y);
            }
        }.order) orelse return error.FitqNgramRowMissing;
        return s.rows[i * NGRAM_ROW_MAX ..][0..NGRAM_ROW_MAX];
    }
};

fn stageRange(t: *const Table, ids: []const u32, lo: usize, hi: usize, stage: []u8, pages: ?[]u8) !void {
    const rb = t.rowBytes();
    for (lo..hi) |i| {
        const id: u64 = ids[i];
        const dst = stage[i * rb ..][0..rb];
        if (t.side) |sd| {
            @memcpy(dst, try sd.row(id));
            continue;
        }
        if (t.rows.len == 0) return error.FitqNgramTableAbsent;
        var shard: usize = 0;
        while (shard + 1 < t.starts.len and t.starts[shard + 1] <= id) shard += 1;
        var rw = t.rows[shard];
        if (pages) |pg| switch (rw.source) {
            .ssd => |*s| s.staging = pg,
            .mapped => {},
        };
        try rw.read(@intCast(id - t.starts[shard]), dst[0..2], dst[2..]);
    }
}

/// Asynchronous CPU staging pass splitting n-gram row reads across up to Table.workers threads.
pub const StageJob = struct {
    threads: [STAGE_WORKERS]?std.Thread = @splat(null),
    errs: [STAGE_WORKERS]?anyerror = @splat(null),
    busy: bool = false,

    pub fn start(j: *StageJob, t: *const Table, ids: []const u32, rows: usize, stage: []u8) !void {
        try j.wait();
        const n = rows * NGRAM_HEADS;
        if (stage.len < n * t.rowBytes() or ids.len < n) return error.FitqPromptRows;
        const workers = @min(@max(1, @min(t.workers, STAGE_WORKERS)), @max(1, n / @max(1, t.stage_min)));
        j.busy = true;
        for (0..workers) |w| {
            const lo = n * w / workers;
            const hi = n * (w + 1) / workers;
            const pages: ?[]u8 = if (w < t.ssd_pages.len) t.ssd_pages[w] else null;
            if (workers > 1) {
                if (std.Thread.spawn(.{}, run, .{ j, w, t, ids, lo, hi, stage, pages })) |th| {
                    j.threads[w] = th;
                    continue;
                } else |_| {}
            }
            run(j, w, t, ids, lo, hi, stage, pages);
        }
    }

    fn run(j: *StageJob, w: usize, t: *const Table, ids: []const u32, lo: usize, hi: usize, stage: []u8, pages: ?[]u8) void {
        stageRange(t, ids, lo, hi, stage, pages) catch |err| {
            j.errs[w] = err;
        };
    }

    pub fn wait(j: *StageJob) !void {
        if (!j.busy) return;
        for (&j.threads) |*th| if (th.*) |x| {
            x.join();
            th.* = null;
        };
        j.busy = false;
        for (&j.errs) |*e| if (e.*) |err| {
            @memset(&j.errs, null);
            return err;
        };
    }
};

/// Synchronously stage (row, head) ids [rows][16] into `stage`.
pub fn stageRows(t: *const Table, ids: []const u32, rows: usize, stage: []u8) !void {
    var j: StageJob = .{};
    try j.start(t, ids, rows, stage);
    try j.wait();
}
