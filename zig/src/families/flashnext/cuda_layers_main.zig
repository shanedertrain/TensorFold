//! `tf-flashnext-layers`: a FITQ folder's decoder layers against the bench's layer references, as a JSON summary.
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");

const plan = flash.layer_plan;
const refs = flash.layer_refs;
const stats = flash.layer_stats;
const Rig = flash.layer_rig.Rig;
const dims = flash.layer_rig.dims;
const wide = refs.streams * dims;
const slots = flash.layer_rig.slots;
const topk = refs.topk;
const layers_n = flash.layer_rig.layers_n;

/// One path's engine output of a layer over the run's rows and tokens.
const Run = struct {
    h: []u8,
    ids: []i32,
    wts: []f32,
    input: []const u8 = "",

    fn alloc(a: std.mem.Allocator, tokens: usize) !Run {
        return .{ .h = try a.alloc(u8, tokens * wide * 2), .ids = try a.alloc(i32, tokens * slots), .wts = try a.alloc(f32, tokens * slots) };
    }

    /// The router's top-10 a token (the pass's slots minus the shared expert's).
    fn top(r: Run, a: std.mem.Allocator) !struct { ids: []i32, wts: []f32 } {
        const n = r.ids.len / slots;
        const ids = try a.alloc(i32, n * topk);
        const wts = try a.alloc(f32, n * topk);
        for (0..n) |t| {
            @memcpy(ids[t * topk ..][0..topk], r.ids[t * slots ..][0..topk]);
            @memcpy(wts[t * topk ..][0..topk], r.wts[t * slots ..][0..topk]);
        }
        return .{ .ids = ids, .wts = wts };
    }
};

/// A reference tensor's first `rows` rows and `tokens` tokens, `per` bytes a token, gathered contiguous.
fn cut(a: std.mem.Allocator, bytes: []const u8, ref_tokens: usize, rows: usize, tokens: usize, per: usize) ![]u8 {
    const out = try a.alloc(u8, rows * tokens * per);
    for (0..rows) |b| @memcpy(out[b * tokens * per ..][0 .. tokens * per], bytes[b * ref_tokens * per ..][0 .. tokens * per]);
    return out;
}

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const argv = try init.minimal.args.toSlice(a);
    var layer_buf: [layers_n]usize = undefined;
    const args = plan.parse(argv[1..], &layer_buf, null) catch {
        std.debug.print("{s}", .{plan.usage});
        return 2;
    };
    // the references: each asked layer's own file and its neighbours' (inputs and outputs they share)
    var ref: [layers_n + 1]?refs.Ref = @splat(null);
    defer for (&ref) |*r| if (r.*) |*x| x.close(io);
    var have: [layers_n + 1]bool = @splat(false);
    var first: ?usize = null;
    for (args.layers) |l| for ([_]usize{ l -| 1, l, l + 1 }) |c| {
        if (have[c]) continue;
        const path = try std.fmt.allocPrint(a, "{s}/{s}_L{d}.safetensors", .{ args.refs, args.tag, c });
        if (!exists(io, path)) continue;
        ref[c] = try refs.Ref.open(gpa, io, path, c, dims, null);
        have[c] = true;
        if (first) |f| if (!ref[f].?.sameIds(&ref[c].?)) {
            std.log.err("tf-flashnext-layers: {s} holds other token ids than layer {d}'s file", .{ path, f });
            return 1;
        };
        if (first == null) first = c;
    };
    const r0 = &(ref[
        first orelse {
            std.log.err("tf-flashnext-layers: no reference {s}/{s}_L<l>.safetensors for the asked layers", .{ args.refs, args.tag });
            return 1;
        }
    ].?);
    const rows = @min(args.rows orelse r0.rows, r0.rows);
    const tokens = @min(args.tokens orelse r0.tokens, r0.tokens);
    for (args.layers, 0..) |l, i| {
        const fed = args.chain and (i > 0 or l == 0);
        if (!fed and plan.sources(l, &have).in == null) {
            std.log.err("tf-flashnext-layers: layer {d}: no reference holds its input", .{l});
            return 1;
        }
    }

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var glue = try flash.Glue.load(&driver);
    defer glue.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    const tri: flash.Tri = .{ .own = &glue, .s = stream };
    const rig = try Rig.init(gpa, io, &driver, &stream, args, tokens);
    defer rig.deinit();
    if (args.chain and args.has(0) and rig.table == null and !have[0]) {
        std.log.err("tf-flashnext-layers: --chain from layer 0 needs the embedding or layer 0's reference", .{});
        return 1;
    }

    const ids = try a.alloc(u32, rows * tokens);
    for (0..rows) |b| for (0..tokens) |t| {
        ids[b * tokens + t] = r0.id(b, t);
    };
    // the engine's embedding (layer 0 asked, the file holding it): layer 0's input in a chain, checked against it
    var emb: ?[]u8 = null;
    if (rig.table != null) {
        const e = try a.alloc(u8, rows * tokens * wide * 2);
        for (0..rows) |b| {
            var seq = try rig.newSeq();
            defer seq.deinit(gpa);
            try rig.embedding(tri, &seq, ids[b * tokens ..][0..tokens], e[b * tokens * wide * 2 ..][0 .. tokens * wide * 2]);
        }
        emb = e;
    }

    const paths = [_]struct { name: []const u8, decode: bool, on: bool }{ .{ .name = "prompt", .decode = false, .on = args.prompt }, .{ .name = "decode", .decode = true, .on = args.decode } };
    var runs: [2][layers_n]?Run = @splat(@splat(null));
    for (paths, 0..) |path, pi| {
        if (!path.on) continue;
        for (args.layers, 0..) |l, i| {
            var run = try Run.alloc(a, rows * tokens);
            // the layer's input: the reference's, or in a chain the engine's own (layer 0: its embedding when loaded)
            const own: ?[]const u8 = if (!args.chain) null else if (i > 0) runs[pi][args.layers[i - 1]].?.h else if (l == 0) emb else null;
            const src = plan.sources(l, &have).in;
            const input = if (own) |h| h else blk: {
                const s = src.?;
                const x = &ref[s.layer].?;
                break :blk try cut(a, if (s.out) x.h_out else x.h_in, x.tokens, rows, tokens, wide * 2);
            };
            run.input = if (own != null) (if (i > 0) "engine: the previous layer" else "engine: embedding") else if (src.?.out) try std.fmt.allocPrint(a, "reference L{d} h_out", .{src.?.layer}) else try std.fmt.allocPrint(a, "reference L{d} h_in", .{src.?.layer});
            for (0..rows) |b| {
                var seq = try rig.newSeq();
                defer seq.deinit(gpa);
                const row = b * tokens;
                const steps: usize = if (path.decode) tokens else 1;
                const n: usize = if (path.decode) 1 else tokens;
                for (0..steps) |t| {
                    const at = row + t;
                    try rig.layer(tri, &seq, l, ids[at..][0..n], t, path.decode, input[at * wide * 2 ..][0 .. n * wide * 2], .{
                        .h = run.h[at * wide * 2 ..][0 .. n * wide * 2],
                        .ids = run.ids[at * slots ..][0 .. n * slots],
                        .wts = run.wts[at * slots ..][0 .. n * slots],
                    });
                }
            }
            runs[pi][l] = run;
            std.log.info("tf-flashnext-layers: layer {d} {s}: {d} rows x {d} tokens", .{ l, path.name, rows, tokens });
        }
    }

    // the engine's streams and picks, then the summary
    var entries: std.ArrayList(refs.Entry) = .empty;
    const h_shape = try a.dupe(usize, &.{ rows, tokens, refs.streams, dims });
    const k_shape = try a.dupe(usize, &.{ rows, tokens, topk });
    if (emb) |e| try entries.append(a, .{ .name = "embed", .dtype = "BF16", .shape = h_shape, .bytes = e });
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\"tool\":\"tf-flashnext-layers\",\"tag\":\"{s}\",\"chain\":{s},\"rows\":{d},\"tokens\":{d},\"layers\":", .{ args.tag, flag(args.chain), rows, tokens });
    try list(a, &out, args.layers);
    try out.appendSlice(a, ",\"layer_set\":");
    if (rig.store.layerSet()) |p| try list(a, &out, p.layers) else try out.appendSlice(a, "null");
    try out.appendSlice(a, ",\"embed\":");
    if (rig.table_error) |err| {
        try out.print(a, "{{\"error\":\"{s}\"}}", .{@errorName(err)});
    } else if (emb) |e| {
        if (have[0]) {
            const want = try cut(a, ref[0].?.h_in, ref[0].?.tokens, rows, tokens, wide * 2);
            try out.print(a, "{{\"reference\":\"reference L0 h_in\",\"bit_equal_tokens\":{d},\"h\":", .{stats.sameTokens(e, want, wide * 2)});
            try stats.writeStreams(a, &out, try stats.streams(a, e, want, wide), tokens, refs.streams, dims);
            try out.append(a, '}');
        } else try out.appendSlice(a, "{\"reference\":null}");
    } else try out.appendSlice(a, "null");
    try out.appendSlice(a, ",\"results\":[");
    var first_entry = true;
    for (args.layers) |l| {
        const src = plan.sources(l, &have);
        for (paths, 0..) |path, pi| {
            const run = runs[pi][l] orelse continue;
            if (!first_entry) try out.append(a, ',');
            first_entry = false;
            const pick = try run.top(a);
            const base = try std.fmt.allocPrint(a, "L{d}.{s}.", .{ l, path.name });
            try entries.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, "h_out" }), .dtype = "BF16", .shape = h_shape, .bytes = run.h });
            try entries.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, "router_ids" }), .dtype = "I32", .shape = k_shape, .bytes = std.mem.sliceAsBytes(pick.ids) });
            try entries.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, "router_weights" }), .dtype = "F32", .shape = k_shape, .bytes = std.mem.sliceAsBytes(pick.wts) });
            try out.print(a, "{{\"layer\":{d},\"path\":\"{s}\",\"input\":\"{s}\",\"h_out\":", .{ l, path.name, run.input });
            if (src.out) |s| {
                const x = &ref[s.layer].?;
                const want = try cut(a, if (s.out) x.h_out else x.h_in, x.tokens, rows, tokens, wide * 2);
                try out.print(a, "{{\"reference\":\"L{d} {s}\",\"h\":", .{ s.layer, if (s.out) "h_out" else "h_in" });
                try stats.writeStreams(a, &out, try stats.streams(a, run.h, want, wide), tokens, refs.streams, dims);
                try out.append(a, '}');
            } else try out.appendSlice(a, "null");
            try out.appendSlice(a, ",\"router\":");
            if (src.router) {
                const x = &ref[l].?;
                const want_ids = try cut(a, x.router_ids, x.tokens, rows, tokens, topk * 4);
                const want_wts = try cut(a, x.router_weights, x.tokens, rows, tokens, topk * 4);
                try stats.writeRouter(a, &out, try stats.router(pick.ids, pick.wts, want_ids, want_wts, topk));
            } else try out.appendSlice(a, "null");
            try out.append(a, '}');
        }
    }
    try out.appendSlice(a, "],\"prompt_vs_decode\":[");
    first_entry = true;
    for (args.layers) |l| {
        const p = runs[0][l] orelse continue;
        const d = runs[1][l] orelse continue;
        if (!first_entry) try out.append(a, ',');
        first_entry = false;
        const same = stats.sameTokens(p.h, d.h, wide * 2);
        const picks = std.mem.eql(i32, p.ids, d.ids) and std.mem.eql(u8, std.mem.sliceAsBytes(p.wts), std.mem.sliceAsBytes(d.wts));
        try out.print(a, "{{\"layer\":{d},\"tokens\":{d},\"bit_equal_tokens\":{d},\"bit_equal\":{s},\"router_bit_equal\":{s},\"rel_l2\":", .{ l, rows * tokens, same, flag(same == rows * tokens), flag(picks) });
        try stats.writeStreams(a, &out, try stats.streams(a, d.h, p.h, wide), tokens, refs.streams, dims);
        try out.append(a, '}');
    }
    try out.appendSlice(a, "]}\n");
    try refs.write(a, io, args.out, entries.items, &.{ .{ "tool", "tf-flashnext-layers" }, .{ "tag", args.tag }, .{ "chain", if (args.chain) "true" else "false" } });
    if (args.json) |j| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = j, .data = out.items });
    try std.Io.File.stdout().writeStreamingAll(io, out.items);
    return 0;
}

fn list(a: std.mem.Allocator, out: *std.ArrayList(u8), xs: []const usize) !void {
    try out.append(a, '[');
    for (xs, 0..) |x, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", x });
    try out.append(a, ']');
}

fn flag(b: bool) []const u8 {
    return if (b) "true" else "false";
}
