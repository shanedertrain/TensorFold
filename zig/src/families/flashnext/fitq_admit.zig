//! Whether the Metal engine's loader (fitq_build.model) builds every lane of a Flash Next FITQ file, decided from
const std = @import("std");
const core = @import("core");
const place = @import("metal_fitq_place.zig");
const expert_layer = @import("fitq_expert_layer.zig");

/// Flash Next's sizes as the Metal engine builds them (fitq_seam's D, WIDTH, EXPERTS; replay.LAYERS: fitq_build
pub const D = 2560;
pub const WIDTH = 640;
pub const EXPERTS = 512;
pub const LAYERS = 48;
const NGRAM_DIM = 160;

// The lanes' members in stitch order (fitq_build.model and fitq_build.B.hc / experts read these lists).
pub const linear_proj = [_][]const u8{ ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight" };
pub const linear_out = [_][]const u8{".linear_attn.out_proj.weight"};
pub const attn_proj = [_][]const u8{ ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.indexer.index_qk_proj.weight" };
pub const attn_out = [_][]const u8{".self_attn.o_proj.weight"};
pub const hc_down_inject = [_][]const u8{ ".input_mix_weight_down.weight", ".block_inject_weight.weight" };
pub const hc_down = [_][]const u8{".input_mix_weight_down.weight"};
pub const hc_up = [_][]const u8{".input_mix_weight_up.weight"};
pub const shared_gu = [_][]const u8{ ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight" };
pub const shared_down = [_][]const u8{".mlp.shared_expert.down_proj.weight"};
pub const ple_kv = [_][]const u8{ ".key_proj.weight", ".value_proj.weight" };
pub const head = [_][]const u8{"lm_head.weight"};
pub const ple_stem = "model.language_model.layers.1.ple";
pub const mtp_stem = "mtp.layers.0";

/// The first refusal: the record (or the name the loader asked for) and why.
pub const Refusal = struct { name: []const u8 = "", why: []const u8 = "" };

pub const Report = struct {
    /// records the walk read (lane members, experts, norms, tables, ...)
    records: usize = 0,
    /// routed-expert layer sides whose experts mix codes (each side counted once)
    mixed_sides: usize = 0,
    /// lane members by storage: coded (packed / plain) and exact BF16
    coded: usize = 0,
    exact: usize = 0,
    refusal: ?Refusal = null,
};

/// The Metal kernels' largest rotation blocks (fitq_experts.metal FQ_ROT_BS, fitq_epi.h `bo`); a record with a
pub const max_rot_in = 4096;
pub const max_rot_out = 128;

/// `records`: a header's records (core fitq.Record or the engine reader's: the same fields); `skipped`: the records
pub fn model(a: std.mem.Allocator, records: anytype, skipped: []const core.fitq.Skipped, slice: bool, drafting: bool) !Report {
    const R = @TypeOf(records[0]);
    var w: Walk(R) = .{ .a = a, .by = .empty, .skipped = .empty, .slice = slice };
    defer w.by.deinit(a);
    defer w.skipped.deinit(a);
    for (records) |*r| try w.by.put(a, r.name, r);
    for (skipped) |*s| try w.skipped.put(a, s.name, s);
    w.run(drafting) catch |err| switch (err) {
        error.Refused => {},
        else => return err,
    };
    return w.report;
}

fn Walk(comptime R: type) type {
    return struct {
        a: std.mem.Allocator,
        by: std.StringHashMapUnmanaged(*const R),
        skipped: std.StringHashMapUnmanaged(*const core.fitq.Skipped),
        slice: bool,
        report: Report = .{},
        buf: [256]u8 = undefined,

        const W = @This();
        const Err = error{ Refused, NoSpaceLeft };

        /// The refusal's name outlives the walk (the caller's allocator; a lookup name sits in `buf`).
        fn refuse(w: *W, name: []const u8, why: []const u8) error{Refused} {
            w.report.refusal = .{ .name = w.a.dupe(u8, name) catch "(out of memory)", .why = why };
            return error.Refused;
        }

        fn get(w: *W, comptime fmt: []const u8, args: anytype) Err!*const R {
            const name = try std.fmt.bufPrint(&w.buf, fmt, args);
            return w.byName(name);
        }

        /// The record `name` the loader needs: missing, or skipped by the reader (refused naming why), is a refusal.
        fn byName(w: *W, name: []const u8) Err!*const R {
            const r = w.by.get(name) orelse {
                if (w.skipped.get(name)) |s| return w.refuse(name, std.fmt.allocPrint(w.a, "{s} (needed)", .{s.why}) catch "a record the reader skipped (needed)");
                return w.refuse(name, "the loader needs this record and the file has none");
            };
            w.report.records += 1;
            return r;
        }

        /// A part the record stores; a planned map without parts (sizes from SPEC §5) has every part.
        fn has(r: *const R, part: []const u8) bool {
            if (r.refs.len == 0) return true;
            for (r.refs) |p| if (std.mem.eql(u8, p.name, part)) return true;
            return false;
        }

        fn exactBf16(w: *W, r: *const R, rank: ?u8) Err!void {
            if (r.kind != .exact or r.dtype == null or r.dtype.? != .bf16) return w.refuse(r.name, "not an exact BF16 record");
            if (rank) |k| if (r.rank != k) return w.refuse(r.name, "an exact record of the wrong rank");
            if (!has(r, "data")) return w.refuse(r.name, "no data part");
        }

        /// fitq_build.B.matrix: packed (a code the Mac decodes) or plain8, with its parts and input signs.
        fn coded(w: *W, r: *const R) Err!void {
            const part: []const u8 = switch (r.kind) {
                .@"packed" => if (place.refusalOf(r) == null) "streams" else return w.refuse(r.name, "a code type with no Mac decoder"),
                .plain8 => "u8",
                else => return w.refuse(r.name, "not a coded record (packed, plain8)"),
            };
            if (r.rank != 2) return w.refuse(r.name, "a coded record that is not a matrix");
            if (!has(r, part) or !has(r, "s_row")) return w.refuse(r.name, "a coded record without its values or row scales");
            if (r.rot_out > 1 and !has(r, "out_signs")) return w.refuse(r.name, "an output rotation without its signs");
            if (r.rot_in > max_rot_in or r.rot_out > max_rot_out) return w.refuse(r.name, "a rotation block past the Metal kernels' (rot_in <= 4096, rot_out <= 128)");
            if (r.sign_in) |s| {
                const sr = w.by.get(s) orelse return w.refuse(r.name, if (w.skipped.get(s) != null) "its input-sign record was skipped by the reader" else "its input-sign record is missing");
                if (sr.kind != .signs or !has(sr, "bits")) return w.refuse(s, "an input-sign record that is not signs bits");
            }
        }

        /// fitq_build.B.lane: members exact BF16 or coded, one input width.
        fn lane(w: *W, stem: []const u8, names: []const []const u8) Err!void {
            var k: usize = 0;
            for (names) |n| {
                const r = try w.get("{s}{s}", .{ stem, n });
                if (r.kind == .exact) {
                    try w.exactBf16(r, 2);
                    w.report.exact += 1;
                } else {
                    try w.coded(r);
                    w.report.coded += 1;
                }
                if (k != 0 and k != r.shape[1]) return w.refuse(r.name, "a lane member with another input width than the lane's");
                k = r.shape[1];
            }
        }

        fn hc(w: *W, stem: []const u8, inject: bool) Err!void {
            try w.exactBf16(try w.get("{s}.hc_norm.weight", .{stem}), null);
            try w.lane(stem, if (inject) &hc_down_inject else &hc_down);
            try w.lane(stem, &hc_up);
        }

        fn vector(w: *W, r: *const R) Err!void {
            if (r.kind != .exact or r.dtype == null or (r.dtype.? != .bf16 and r.dtype.? != .f32)) return w.refuse(r.name, "not an exact BF16 or F32 vector");
        }

        fn conv(w: *W, r: *const R, widen: bool) Err!void {
            if (r.kind != .exact or r.rank != 3 or r.dtype == null) return w.refuse(r.name, "a convolution that is not an exact rank-3 record");
            if (r.dtype.? != .bf16 and (widen or r.dtype.? != .f32)) return w.refuse(r.name, "a convolution of a dtype the loader does not read");
            const cw = r.shape[2] == 1 or (r.shape[1] == 1 and r.shape[2] < r.shape[0]);
            if (!cw and r.shape[1] != 1) return w.refuse(r.name, "a convolution in no layout the loader reads");
        }

        /// fitq_build.B.experts: every expert coded, the layer's shapes, rot_in and gate_up signs
        fn experts(w: *W, stem: []const u8) Err!void {
            var layer: expert_layer.Layer = .{ .dims = D, .width = WIDTH };
            var codes: [2]?[]const u8 = .{ null, null };
            var mixed: [2]bool = .{ false, false };
            for (0..EXPERTS) |e| {
                for ([_]expert_layer.Kind{ .gate_up, .down }, 0..) |kind, j| {
                    const r = try w.get("{s}.mlp.experts.{d}.{s}", .{ stem, e, @tagName(kind) });
                    try w.coded(r);
                    layer.admit(kind, .{ .n = @intCast(r.shape[0]), .k = @intCast(r.shape[1]), .rot_in = @intCast(r.rot_in), .sign_in = r.sign_in }) catch
                        return w.refuse(r.name, "an expert whose shape, input rotation or gate_up input signs differ from its layer's");
                    const c: []const u8 = if (r.kind == .@"packed") @tagName(r.code.?) else @tagName(r.kind);
                    if (codes[j]) |first| {
                        if (!std.mem.eql(u8, first, c)) mixed[j] = true;
                    } else codes[j] = c;
                }
            }
            for (mixed) |m| w.report.mixed_sides += @intFromBool(m);
            try w.lane(stem, &shared_gu);
            try w.lane(stem, &shared_down);
        }

        fn router(w: *W, stem: []const u8) Err!void {
            try w.exactBf16(try w.get("{s}.mlp.gate.weight", .{stem}), null);
            try w.exactBf16(try w.get("{s}.mlp.shared_expert_gate.weight", .{stem}), null);
        }

        fn run(w: *W, drafting: bool) Err!void {
            var stem_buf: [64]u8 = undefined;
            var any = false;
            for (0..LAYERS) |i| {
                const stem = try std.fmt.bufPrint(&stem_buf, "model.language_model.layers.{d}", .{i});
                if (w.slice) {
                    var nb: [128]u8 = undefined;
                    if (w.by.get(try std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{stem})) == null) continue;
                }
                any = true;
                var sb: [96]u8 = undefined;
                try w.hc(try std.fmt.bufPrint(&sb, "{s}.attn_hyper_connection", .{stem}), true);
                try w.hc(try std.fmt.bufPrint(&sb, "{s}.mlp_hyper_connection", .{stem}), true);
                try w.router(stem);
                try w.experts(stem);
                if (i % 4 != 3) {
                    try w.lane(stem, &linear_proj);
                    try w.lane(stem, &linear_out);
                    try w.conv(try w.get("{s}.linear_attn.conv1d.weight", .{stem}), false);
                    try w.vector(try w.get("{s}.linear_attn.A_log", .{stem}));
                    try w.vector(try w.get("{s}.linear_attn.dt_bias", .{stem}));
                    try w.exactBf16(try w.get("{s}.linear_attn.norm.weight", .{stem}), null);
                } else {
                    try w.lane(stem, &attn_proj);
                    try w.lane(stem, &attn_out);
                    for ([_][]const u8{ ".self_attn.q_norm.weight", ".self_attn.k_norm.weight", ".self_attn.indexer.q_layernorm.weight", ".self_attn.indexer.k_layernorm.weight" }) |n|
                        try w.exactBf16(try w.get("{s}{s}", .{ stem, n }), null);
                }
            }
            if (!any) return w.refuse("model.language_model.layers.*", "no decoder layer");
            try w.hc("model.language_model.hyper_connection_mixer", false);
            try w.lane("", &head);
            const h = try w.get("lm_head.weight", .{});
            if (h.kind != .@"packed" and h.kind != .plain8) return w.refuse(h.name, "a head the draft rows cannot be gathered from (packed, plain8)");
            const emb = try w.get("model.language_model.embed_tokens.weight", .{});
            switch (emb.kind) {
                .int8row => if (emb.rank != 2 or emb.shape[1] != D or !has(emb, "u8") or !has(emb, "scale"))
                    return w.refuse(emb.name, "an int8row embedding that is not [vocab][2560] with u8 and scale"),
                .exact => if (emb.dtype == null or emb.dtype.? != .bf16 or emb.rank != 2 or emb.shape[1] != D) return w.refuse(emb.name, "an exact embedding that is not BF16 [vocab][2560]"),
                else => return w.refuse(emb.name, "an embedding other than int8row / exact BF16"),
            }
            try w.lane(ple_stem, &ple_kv);
            for ([_][]const u8{ ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |n| try w.exactBf16(try w.get("{s}{s}", .{ ple_stem, n }), null);
            try w.conv(try w.get("{s}.conv1d.weight", .{ple_stem}), true);
            try w.table();
            if (!drafting or w.by.get("mtp.pre_fc_norm_embedding.weight") == null) return;
            try w.hc(mtp_stem ++ ".attn_hyper_connection", true);
            try w.hc(mtp_stem ++ ".mlp_hyper_connection", true);
            try w.hc("mtp.hyper_connection_mixer", false);
            try w.lane(mtp_stem, &attn_proj);
            try w.lane(mtp_stem, &attn_out);
            try w.lane("mtp", &.{".fc_embedding.weight"});
            try w.lane("mtp", &.{".fc_hidden.weight"});
            for ([_][]const u8{ ".self_attn.q_norm.weight", ".self_attn.k_norm.weight", ".self_attn.indexer.q_layernorm.weight", ".self_attn.indexer.k_layernorm.weight" }) |n|
                try w.exactBf16(try w.get("{s}{s}", .{ mtp_stem, n }), null);
            try w.exactBf16(try w.get("mtp.pre_fc_norm_embedding.weight", .{}), null);
            try w.exactBf16(try w.get("mtp.pre_fc_norm_hidden.weight", .{}), null);
            try w.router(mtp_stem);
            try w.experts(mtp_stem);
        }

        /// fitq_seam.Table.of: shards ..shard_<n>.. numbered 0 .. n-1, 160 values a row, all int8row.
        fn table(w: *W) Err!void {
            var n: usize = 0;
            var kind: ?@FieldType(R, "kind") = null;
            var it = w.by.valueIterator();
            while (it.next()) |rp| {
                const r = rp.*;
                if (std.mem.indexOf(u8, r.name, ".ple_embedding.ngram_embedding.") == null) continue;
                if (r.kind != .int8row) return w.refuse(r.name, "an n-gram table shard other than int8row");
                if (r.shape[1] != NGRAM_DIM) return w.refuse(r.name, "an n-gram table shard without 160 values a row");
                if (kind) |k| if (k != r.kind) return w.refuse(r.name, "n-gram table shards of two kinds");
                kind = r.kind;
                if (std.mem.lastIndexOf(u8, r.name, "shard_") == null) return w.refuse(r.name, "an n-gram table record not named ..shard_<n>..");
                n += 1;
            }
            w.report.records += n;
            if (n == 0 and !w.slice) return w.refuse("ngram_embedding", "no n-gram table");
        }
    };
}

test {
    _ = @import("fitq_admit_test.zig");
}
