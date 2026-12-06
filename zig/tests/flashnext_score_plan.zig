//! The Flash-Next score tool's host side: its arguments, items to lanes, each record forward's rows and their replies.
const std = @import("std");
const wire = @import("qwen35_score_wire.zig");
const topk = @import("qwen35_score_topk.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Lanes a request's items share at most (the default).
pub const lanes_max = 16;
/// A lane's rows in one record forward at most (the engine's verify window).
pub const window = 32;
/// A record forward's rows at most, over every lane.
pub const budget = 128;
/// The cache positions a lane holds unless --context says otherwise.
pub const default_context = 8192;

pub const usage =
    \\usage: tf-flashnext-score <model dir> [--context N] [--lanes N] [--file-sha256 HEX] [--self-check]
    \\       [--kv-cache bf16|fp8] [--tp 1|2 --rank 0|1 --device N --master HOST --master-port PORT]
    \\fitq-engine-score/1 over the Flash-Next CUDA engine (JSON lines; stdout carries only the hello and replies, logs go
    \\to stderr). A request's items take lanes in request order (the lowest free lane the next item; --lanes, 1 to 16,
    \\default 16), each lane a cache of --context positions (default 8192) made fresh for its item. A lane's rows before
    \\its first scored position, and unscored gaps of a window or more, go through prompt chunks one lane at a time;
    \\scored rows go through record forwards shared by the lanes, each lane its even share of 128 rows up to 32. A row's
    \\top-k (an item's "topk", up to 256) is one GPU top-k over the forward's rows at the largest k asked, each item
    \\its prefix. argmax: the lowest id among the largest logits; lse: float64 over the bf16 row. --file-sha256: the
    \\served sha256 as given (not hashed); else model.fitq.sha256 (sha256sum's line for model.fitq, written no earlier
    \\than it) when present, else model.fitq hashed. --self-check: each item again in one-row steps, every scored row
    \\compared bit for bit and its top-k against the host's top-k of the same row (exit 1 on a difference), and the
    \\prefix's last prompt-chunk row against a one-row step at that position (reported only). --kv-cache fp8: the lanes'
    \\attention caches as the server's --kv-cache fp8 keeps them (8-bit rows, an fp16 scale a 32 features); bf16 default.
    \\
;

pub const Args = struct {
    model: []const u8,
    context: usize = default_context,
    lanes: usize = lanes_max,
    sha: ?[64]u8 = null,
    self_check: bool = false,
    /// --kv-cache fp8: the lanes' attention caches as kv8 rows.
    kv8: bool = false,
    tp: usize = 1,
    rank: usize = 0,
    device: usize = 0,
    master: []const u8 = "127.0.0.1",
    master_port: u16 = 0,
};

/// The command line after the program name, or null (usage) on anything it does not take.
pub fn parseArgs(args: []const [:0]const u8, max_tokens: usize) ?Args {
    if (args.len == 0 or std.mem.startsWith(u8, args[0], "--")) return null;
    var o: Args = .{ .model = args[0], .context = @min(default_context, max_tokens) };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const x = args[i];
        if (std.mem.eql(u8, x, "--self-check")) {
            o.self_check = true;
        } else if (std.mem.eql(u8, x, "--context") and i + 1 < args.len) {
            i += 1;
            o.context = std.fmt.parseInt(usize, args[i], 10) catch return null;
            if (o.context == 0 or o.context > max_tokens) return null;
        } else if (std.mem.eql(u8, x, "--lanes") and i + 1 < args.len) {
            i += 1;
            o.lanes = std.fmt.parseInt(usize, args[i], 10) catch return null;
            if (o.lanes == 0 or o.lanes > lanes_max) return null;
        } else if (std.mem.eql(u8, x, "--kv-cache") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "fp8")) o.kv8 = true else if (!std.mem.eql(u8, args[i], "bf16")) return null;
        } else if (std.mem.eql(u8, x, "--tp") and i + 1 < args.len) {
            i += 1;
            o.tp = std.fmt.parseInt(usize, args[i], 10) catch return null;
            if (o.tp != 1 and o.tp != 2) return null;
        } else if (std.mem.eql(u8, x, "--rank") and i + 1 < args.len) {
            i += 1;
            o.rank = std.fmt.parseInt(usize, args[i], 10) catch return null;
        } else if (std.mem.eql(u8, x, "--device") and i + 1 < args.len) {
            i += 1;
            o.device = std.fmt.parseInt(usize, args[i], 10) catch return null;
        } else if (std.mem.eql(u8, x, "--master") and i + 1 < args.len) {
            i += 1;
            o.master = args[i];
        } else if (std.mem.eql(u8, x, "--master-port") and i + 1 < args.len) {
            i += 1;
            o.master_port = std.fmt.parseInt(u16, args[i], 10) catch return null;
            if (o.master_port == 0) return null;
        } else if (std.mem.eql(u8, x, "--file-sha256") and i + 1 < args.len) {
            i += 1;
            if (args[i].len != 64) return null;
            var h: [64]u8 = undefined;
            for (&h, args[i]) |*d, c| d.* = switch (c) {
                '0'...'9', 'a'...'f' => c,
                'A'...'F' => c + 32,
                else => return null,
            };
            o.sha = h;
        } else return null;
    }
    if (o.rank >= o.tp) return null;
    if (o.tp == 2 and o.master_port == 0) return null;
    return o;
}

/// One item in a lane: its scored rows in position order, its forwards, where it is.
pub const Lane = struct {
    item: usize,
    sorted: []const wire.Slot,
    segs: []const wire.Seg,
    seg: usize = 0,
    /// The next position the lane feeds.
    at: usize = 0,
    /// The next of `sorted` a row fills.
    next: usize = 0,
    /// Set when the item comes in; the caller makes the lane's cache fresh and clears it.
    fresh: bool = true,

    /// Rows left in the current record forward segment (0: a prompt chunk or nothing is next).
    pub fn left(l: Lane) usize {
        if (l.seg >= l.segs.len or !l.segs[l.seg].record) return 0;
        return l.segs[l.seg].end - l.at;
    }

    /// The prompt chunk next, if a prompt chunk is next.
    pub fn chunk(l: Lane) ?wire.Seg {
        if (l.seg >= l.segs.len or l.segs[l.seg].record) return null;
        return l.segs[l.seg];
    }

    /// `n` more positions fed; the segment closes at its end.
    pub fn passed(l: *Lane, n: usize) void {
        l.at += n;
        std.debug.assert(l.at <= l.segs[l.seg].end);
        if (l.at == l.segs[l.seg].end) l.seg += 1;
    }

    pub fn done(l: Lane) bool {
        return l.seg >= l.segs.len;
    }
};

/// A request's items over `lanes.len` lanes: the lowest free lane takes the next item that scores a row.
pub const Plan = struct {
    items: []const wire.Item,
    lanes: []?Lane,
    next_item: usize = 0,

    /// Frees finished lanes and gives free lanes the next items, lowest lane first; false once nothing is left.
    pub fn fill(p: *Plan, a: std.mem.Allocator) !bool {
        for (p.lanes) |*slot| {
            if (slot.*) |l| if (l.done()) {
                slot.* = null;
            };
            while (slot.* == null and p.next_item < p.items.len) : (p.next_item += 1) {
                const it = p.items[p.next_item];
                const sorted = try wire.slots(a, it.spans);
                if (sorted.len == 0) continue;
                slot.* = .{ .item = p.next_item, .sorted = sorted, .segs = try wire.plan(a, sorted, window) };
            }
        }
        for (p.lanes) |l| if (l != null) return true;
        return false;
    }

    /// Each lane's rows in the next record forward (0: none), by wire.shares over the lanes' rows left.
    pub fn shares(p: *const Plan, left: []usize, take: []usize) usize {
        for (p.lanes, left) |l, *n| n.* = if (l) |x| x.left() else 0;
        wire.shares(left, window, budget, take);
        var total: usize = 0;
        for (take) |n| total += n;
        return total;
    }

    /// The largest top-k an item in a lane taking rows asks.
    pub fn topkAsked(p: *const Plan, take: []const usize) usize {
        var k: usize = 0;
        for (p.lanes, take) |l, n| if (n > 0) {
            k = @max(k, p.items[l.?.item].topk);
        };
        return k;
    }
};

/// One record forward's rows on the host: `rows` bf16 [n, vocab], and the GPU's `k` best ids and logits a row.
pub const Forward = struct { rows: []const u16, vocab: usize, ids: []const u32, vals: []const f32, k: usize };

/// A row's logits' SHA-256: the self-check keeps these, not the rows.
pub const Digest = [Sha256.digest_length]u8;

pub fn digest(row: []const u16) Digest {
    var d: Digest = undefined;
    Sha256.hash(std.mem.sliceAsBytes(row), &d, .{});
    return d;
}

/// Self-check totals: scored rows against one-row steps, prompt-chunk last rows, the card's top-k against the host's.
pub const Tally = struct {
    rows: usize = 0,
    equal: usize = 0,
    argmax: usize = 0,
    chunk_rows: usize = 0,
    chunk_equal: usize = 0,
    chunk_top: usize = 0,
    top_rows: usize = 0,
    top_equal: usize = 0,
};

/// Self-check records of one item: its scored rows' digests in request order, its prefix's last prompt-chunk row.
pub const Kept = struct { rows: []Digest, chunk: ?struct { d: Digest, argmax: u32 } = null };

/// What the self-check takes from a forward: the item's records, the totals, scratch for the host's top-k.
pub const Check = struct { kept: *Kept, tally: *Tally, ids: []u32, vals: []f32 };

/// A lane's `n` rows of `f` from row `r0` into its item's reply; with `check`, digests kept and top-k checked.
pub fn put(l: *Lane, out: *wire.Out, want: []const []const u32, f: Forward, r0: usize, n: usize, st: *wire.Rows, check: ?Check) void {
    for (0..n) |r| {
        const pos = l.at + r;
        if (l.next >= l.sorted.len or l.sorted[l.next].pos != pos) continue;
        const row = f.rows[(r0 + r) * f.vocab ..][0..f.vocab];
        const s = st.stats(row);
        const best: ?wire.Best = if (out.top == 0) null else .{ .ids = f.ids[(r0 + r) * f.k ..][0..f.k], .vals = f.vals[(r0 + r) * f.k ..][0..f.k] };
        if (check) |c| if (best) |b| checkTop(row, b, out.top, c);
        while (l.next < l.sorted.len and l.sorted[l.next].pos == pos) : (l.next += 1) {
            const at = l.sorted[l.next].at;
            out.put(at, row, want[at], s, best);
            if (check) |c| c.kept.rows[at] = digest(row);
        }
    }
    l.passed(n);
}

/// The card's k best of a row against topk.best of the same logits, ids and logits bit for bit.
pub fn checkTop(row: []const u16, got: wire.Best, k: usize, c: Check) void {
    topk.best(row, c.ids[0..k], c.vals[0..k]);
    c.tally.top_rows += 1;
    c.tally.top_equal += @intFromBool(std.mem.eql(u32, c.ids[0..k], got.ids[0..k]) and std.mem.eql(u8, std.mem.sliceAsBytes(c.vals[0..k]), std.mem.sliceAsBytes(got.vals[0..k])));
}

test {
    _ = @import("flashnext_score_plan_test.zig");
}
