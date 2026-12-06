//! Drafting on FITQ folders without a card: the head from the engine, its planned FITQ calls, fc_hidden's kit rows.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const fp = @import("cuda_fitq_proj.zig");
const pass = @import("cuda_fitq_pass.zig");
const projection = @import("cuda_projection.zig");
const mtp = @import("cuda_mtp.zig");
const prompt = @import("cuda_prompt.zig");
const load = @import("cuda_prompt_load.zig");
const bytes = @import("cuda_lanes_bytes.zig");

const t = std.testing;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const dims = wt.dims;

/// A FITQ projection of one member whose matrix sits at `w` (the key a planned call is found by).
fn q(w: u64, n: usize, k: usize) Q4 {
    var f: projection.Fitq = .{};
    f.ms[0] = .{ .m = .{ .code = .t3, .w = w, .n = @intCast(n), .k = @intCast(k), .srow = 0, .rot_in = 1, .unit = 1 }, .isign = 0 };
    f.col[0] = 0;
    f.count = 1;
    return .{ .w = undefined, .s = undefined, .b = undefined, .n = n, .k = k, .fitq = f };
}

/// Not FITQ: no call (an attention layer's absent n-gram key).
const none: Q4 = .{ .w = undefined, .s = undefined, .b = undefined, .n = 0, .k = 0 };

fn readout(w: u64) HcW {
    return .{ .scale = undefined, .down = q(w, wt.low, wt.wide), .up = q(w + 1, wt.wide, wt.low), .n_down = wt.low, .has_inj = 0 };
}

/// A full-attention layer whose FITQ matrices start at `w`.
fn layer(w: u64) load.Layer {
    var l: load.Layer = undefined;
    l.attn_hc = readout(w);
    l.mlp_hc = readout(w + 2);
    l.proj = q(w + 4, wt.proj_n, dims);
    l.out = q(w + 5, dims, wt.out_k);
    l.key = none;
    l.val = none;
    l.native_experts = null;
    return l;
}

const Key = struct { w: u64, out: u64 };

fn keys(list: []const fp.Call) ![]Key {
    const out = try t.allocator.alloc(Key, list.len);
    for (list, out) |c, *k| k.* = .{ .w = c.ms[0].m.w, .out = c.outs[0] };
    return out;
}

fn has(ks: []const Key, k: Key) bool {
    for (ks) |x| if (std.meta.eql(x, k)) return true;
    return false;
}

test "FITQ MTP plan: a drafting engine plans every call the head's passes make; drafts off plans the trunk's alone, unchanged" {
    const gpa = t.allocator;
    const trunk = [_]load.Layer{ layer(0x1000), layer(0x2000) };
    const m: parts.Model = .{ .layers = &trunk, .mixer = readout(0x3000), .head = q(0x4000, wt.vocab, dims), .ngram = undefined };
    const s: parts.Scratch = .{ .cap = 64, .proj = 0x10, .hc_up = 0x20, .ple_keys = 0x30, .shared_gate = 0x40, .shared_up = 0x50, .mixed = 0x60 };
    var kit: fp.Kit = undefined;
    kit.ybf = 0x100;
    kit.head = 0x200;
    const head_layer = layer(0x5000);
    const head: pass.Head = .{ .layer = &head_layer, .mixer = readout(0x6000), .fc_e = q(0x7000, dims, dims), .fc_h = q(0x8000, dims, dims) };

    var before: std.ArrayList(fp.Call) = .empty;
    defer before.deinit(gpa);
    try pass.calls(gpa, &before, m, &s, &kit);
    var off: std.ArrayList(fp.Call) = .empty;
    defer off.deinit(gpa);
    try pass.planned(gpa, &off, m, &s, &kit, null);
    var on: std.ArrayList(fp.Call) = .empty;
    defer on.deinit(gpa);
    try pass.planned(gpa, &on, m, &s, &kit, head);

    const kb = try keys(before.items);
    defer gpa.free(kb);
    const koff = try keys(off.items);
    defer gpa.free(koff);
    const kon = try keys(on.items);
    defer gpa.free(kon);
    // drafts off: the trunk's calls, the same ones in the same order
    try t.expectEqualSlices(Key, kb, koff);
    // drafting: the trunk's first, unchanged, then the head's
    try t.expectEqualSlices(Key, kb, kon[0..kb.len]);
    const want = [_]Key{
        .{ .w = 0x7000, .out = kit.ybf }, // fc_embedding, four K slices through the bf16 rows
        .{ .w = 0x8000, .out = kit.ybf }, // fc_hidden, a row's four streams as rows
        .{ .w = 0x6000, .out = kit.ybf }, // the head's mixer: down
        .{ .w = 0x6001, .out = s.hc_up }, // and up
        .{ .w = 0x5000, .out = kit.ybf }, // its layer's read-outs
        .{ .w = 0x5001, .out = s.hc_up },
        .{ .w = 0x5002, .out = kit.ybf },
        .{ .w = 0x5003, .out = s.hc_up },
        .{ .w = 0x5004, .out = s.proj }, // q, k, v and the indexer
        .{ .w = 0x5005, .out = kit.ybf }, // o_proj
    };
    for (want) |k| try t.expect(has(kon[kb.len..], k));
    try t.expectEqual(kb.len + want.len, kon.len);
    // the draft head is the trunk's own: already planned into the kit's head rows, nothing more to plan
    try t.expect(has(kb, .{ .w = 0x4000, .out = kit.head }));
}

test "FITQ shared expert plan: its gate|up and down are side calls into the kit's own down rows when ys is set, else the pass's calls into ybf" {
    const gpa = t.allocator;
    var l = layer(0x1000);
    var owned: @import("cuda_mixed_experts.zig").Owned = undefined;
    owned.shared = .{ q(0x1006, wt.moe_w, dims), q(0x1007, wt.moe_w, dims), q(0x1008, dims, wt.moe_w) };
    l.native_experts = owned;
    const layers = [_]load.Layer{l};
    const m: parts.Model = .{ .layers = &layers, .mixer = readout(0x3000), .head = q(0x4000, wt.vocab, dims), .ngram = undefined };
    const s: parts.Scratch = .{ .cap = 64, .proj = 0x10, .hc_up = 0x20, .ple_keys = 0x30, .shared_gate = 0x40, .shared_up = 0x50, .mixed = 0x60 };
    for ([_]u64{ 0x900, 0 }) |ys| {
        var kit: fp.Kit = undefined;
        kit.ybf = 0x100;
        kit.head = 0x200;
        kit.ys = ys;
        var list: std.ArrayList(fp.Call) = .empty;
        defer list.deinit(gpa);
        try pass.calls(gpa, &list, m, &s, &kit);
        var seen: usize = 0;
        for (list.items) |c| {
            const w = c.ms[0].m.w;
            if (w == 0x1006) {
                // gate and up: one call, one producer, on the side when the kit has the rows
                try t.expectEqual(@as(usize, 2), c.n);
                try t.expectEqual(ys != 0, c.side);
                try t.expectEqual(@as(u64, s.shared_gate), c.outs[0]);
                seen += 1;
            } else if (w == 0x1008) {
                try t.expectEqual(ys != 0, c.side);
                try t.expectEqual(if (ys != 0) ys else kit.ybf, c.outs[0]);
                seen += 1;
            } else try t.expect(!c.side); // everything else stays on the pass's rows
        }
        try t.expectEqual(@as(usize, 2), seen);
    }
}

test "FITQ MTP kit rows: drafts off sizes and lays out the kit's rows as before; a drafting engine's hold four streams a row" {
    const vocab = wt.vocab;
    // the widest exact tail: an attention layer's exact k / v / indexer rows after a coded q (file 2), bf16
    const tail_bytes = @max(2 * @import("cuda_gdn.zig").nv * 2, (wt.proj_n - wt.q_heads * 2 * wt.head_dim) * 2);
    const al = struct {
        fn f(n: usize) usize {
            return std.mem.alignForward(usize, n, 256);
        }
    }.f;
    for ([_]usize{ 1, 16, 32, 64, 128, 1536, 4096, 16384 }) |cap| {
        try t.expectEqual(cap, fp.projRows(cap, false));
        try t.expectEqual(wt.streams * cap, fp.projRows(cap, true));
        // the layout before drafting reached FITQ: bf16 rows, the exact tail's, the head's block of up to 128 rows
        const ybf = al(cap * dims * 2);
        const tail_at = ybf + al(cap * tail_bytes);
        const old = fp.rowsLayout(cap, fp.projRows(cap, false));
        try t.expectEqual(ybf, old.tail);
        try t.expectEqual(tail_at, old.head);
        try t.expectEqual(@min(cap, 128), old.head_rows);
        try t.expectEqual(tail_at + al(@min(cap, 128) * vocab * 2), old.bytes);
        // drafting: only the bf16 rows grow, to fc_hidden's four streams a row
        const on = fp.rowsLayout(cap, fp.projRows(cap, true));
        try t.expectEqual(al(wt.streams * cap * dims * 2), on.tail);
        try t.expectEqual(old.bytes - old.tail + on.tail, on.bytes);
        try t.expectEqual(old.head_rows, on.head_rows);
    }
}

test "FITQ MTP head: loaded from the engine (its open store and kits), never from a folder path" {
    const params = @typeInfo(@TypeOf(mtp.Head.init)).@"fn".param_types;
    var engine = false;
    inline for (params) |p| {
        try t.expect(p.? != []const u8);
        if (p.? == *prompt.Engine) engine = true;
    }
    try t.expect(engine);
    try t.expect(@FieldType(prompt.Engine, "mtp_plan") == ?pass.Head);
}

test "FITQ MTP bytes: a real folder's drafts-off placement is its device bytes alone; drafting adds the head's" {
    const v = std.c.getenv("TF_FLASHNEXT_FITQ_TEST_DIR") orelse return error.SkipZigTest;
    const dir = std.mem.span(v);
    const main = try wt.deviceBytes(t.allocator, t.io, dir);
    try t.expectEqual(main, try bytes.modeBytes(t.allocator, t.io, dir, .fitq, 1, 0, false));
    try t.expectEqual(main + mtp.headBytes(false, .{ .width = wt.moe_w }), try bytes.modeBytes(t.allocator, t.io, dir, .fitq, 1, 0, true));
}

test {
    _ = @import("cuda_mtp_fitq_round_test.zig");
}
