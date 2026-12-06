//! Flash-Next per-sequence device state (Seq) and prompt sequence tests.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const pages = @import("cuda_pages.zig");
const prompt = @import("cuda_prompt.zig");
const Heads = @import("cuda_heads.zig").Heads;
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const attn_n = wt.attn_n;
const ple_layer = wt.ple_layer;
const chunks = @import("cuda_chunk.zig");
const linearLayer = wt.linearLayer;
const sizes = @import("cuda_seq_bytes.zig");
const ahead = @import("cuda_load_ahead.zig");
const linearIndex = wt.linearIndex;
const attnIndex = wt.attnIndex;
const made = prompt.made;

pub const Seq = struct {
    /// The owning compute stream; synthetic non-device fixtures may leave it absent.
    stream: ?cuda.Stream = null,
    media: ?@import("cuda_media.zig").State = null,
    rank_id: u64 = 0,
    gen: u64 = 0, // its graphs' keys (cuda_window_graph.nextGen): unique among the engine's sequences
    /// The heads its DeltaNet states and KV caches hold (its engine's), which a snapshot's save and restore read.
    heads: Heads = .full,
    conv: []cuda.DeviceBuffer,
    state: []cuda.DeviceBuffer,
    kc: []cuda.DeviceBuffer,
    vc: []cuda.DeviceBuffer,
    ikc: []cuda.DeviceBuffer,
    pooled: []cuda.DeviceBuffer,
    /// kc, vc, ikc and pooled as borrowed views of page 0 of these pages (null: each its own contiguous buffer).
    paged: ?pages.Paged = null,
    tail: cuda.DeviceBuffer,
    history: [2]i64,
    fed: usize,
    logits: []u8,
    cap: usize,
    /// The model as shipped: no learned neuron acts on its rows (a lesson writer's and its judge's reads).
    untaught: bool = false,

    /// The caches a batched pass reads and leaves; `scores` the engine's block scores (Engine.reserveScores).
    pub fn view(s: *Seq, scores: u64) batch.SeqState {
        return .{ .gen = s.gen, .media = if (s.media) |*m| m.view() else null, .conv = s.conv, .state = s.state, .kc = s.kc, .vc = s.vc, .ikc = s.ikc, .pooled = s.pooled, .tail = s.tail, .history = &s.history, .cap = s.cap, .scores = scores, .pg = s.pg() };
    }

    /// The attention kernels' page argument (zero: contiguous caches).
    pub fn pg(s: *const Seq) @import("cuda_glue.zig").Pg {
        return if (s.paged) |*p| p.pg() else .{};
    }

    pub fn deinit(s: *Seq, gpa: std.mem.Allocator) void {
        if (s.stream) |stream| cuda.completion.drain(stream.d, stream, "Flash Next sequence work did not drain before release");
        if (s.media) |*m| m.deinit();
        freeBufs(s.conv);
        freeBufs(s.state);
        freeBufs(s.kc);
        freeBufs(s.vc);
        freeBufs(s.ikc);
        freeBufs(s.pooled);
        gpa.free(s.conv);
        gpa.free(s.state);
        gpa.free(s.kc);
        gpa.free(s.vc);
        gpa.free(s.ikc);
        gpa.free(s.pooled);
        if (s.paged) |*p| p.deinit(gpa);
        if (s.tail.ptr != 0) s.tail.free();
        gpa.free(s.logits);
    }
};

fn freeBufs(bs: []cuda.DeviceBuffer) void {
    for (bs) |*b| b.free();
}

test "linear layers skip every fourth index and attention starts at 3" {
    try std.testing.expect(linearLayer(0));
    try std.testing.expect(!linearLayer(3));
    try std.testing.expect(!linearLayer(47));
    try std.testing.expectEqual(@as(usize, 0), linearIndex(0));
    try std.testing.expectEqual(@as(usize, 2), linearIndex(2));
    try std.testing.expectEqual(@as(usize, 35), linearIndex(46));
    try std.testing.expectEqual(@as(usize, 0), attnIndex(3));
    try std.testing.expectEqual(@as(usize, 11), attnIndex(47));
}

test "a failed fill frees the buffer it was filling and every one before it" {
    const Fake = struct {
        live: *usize,
        pub fn free(b: *@This()) void {
            b.live.* -= 1;
        }
    };
    const Src = struct {
        live: *usize,
        fills: *usize,
        fail_at: usize,
        pub fn make(s: @This()) !Fake {
            s.live.* += 1;
            return .{ .live = s.live };
        }
        pub fn fill(s: @This(), _: *Fake) !void {
            s.fills.* += 1;
            if (s.fills.* == s.fail_at) return error.FillFailed;
        }
    };
    for ([_]usize{ 1, 2, 4 }) |fail_at| {
        var live: usize = 0;
        var fills: usize = 0;
        try std.testing.expectError(error.FillFailed, made(Fake, std.testing.allocator, 4, Src{ .live = &live, .fills = &fills, .fail_at = fail_at }));
        try std.testing.expectEqual(@as(usize, 0), live);
    }
    var live: usize = 0;
    var fills: usize = 0;
    const all = try made(Fake, std.testing.allocator, 3, Src{ .live = &live, .fills = &fills, .fail_at = 0 });
    defer std.testing.allocator.free(all);
    try std.testing.expectEqual(@as(usize, 3), live);
}

pub const parseChunk = chunks.parseChunk;
pub const chunkRows = chunks.chunkRows;

test {
    _ = @import("cuda_sequence_completion_test.zig");
    _ = chunks;
    _ = sizes;
    _ = ahead;
}
