//! Where the shared expert lives at two cards (TF_FLASHNEXT_TP2_SHARED): which rank holds which part of each layer's.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");

/// The setting's words, in TF_FLASHNEXT_TP2_SHARED's rule order (platform/environment.zig).
pub const Mode = enum {
    /// gate and up whole on both ranks, the down's output columns halved (one card's bits, per column)
    cols,
    /// the whole shared expert of layer l on rank l % 2, none on the other (one card's bits, per layer)
    layers,
    /// the whole shared expert on rank 0, none on rank 1 (one card's bits)
    rank0,
    /// gate and up rows halved, the down's input columns halved: each rank's full-width partial rides the expert sum
    width,
};

/// What one rank holds of one layer's shared expert.
pub const Part = enum {
    /// gate, up and down, whole
    whole,
    /// gate and up whole; the down's output rows [dims / 2 * rank, +dims / 2)
    cols,
    /// gate and up rows [moe_w / 2 * rank, +moe_w / 2); the down's input columns [moe_w / 2 * rank, +moe_w / 2)
    width,
    /// nothing (the layer's shared expert runs on the other rank)
    none,

    /// Whether the rank runs any shared-expert work for the layer.
    pub fn runs(p: Part) bool {
        return p != .none;
    }

    /// The intermediate width the rank's gate and up make and its down reads.
    pub fn inner(p: Part) usize {
        return if (p == .width) wt.moe_w / 2 else wt.moe_w;
    }
};

/// The part rank `rank` of `world` holds of decoder layer `layer`'s shared expert under `mode`; one rank holds it whole
pub fn partOf(mode: Mode, world: usize, rank: usize, layer: usize) Part {
    if (world == 1) return .whole;
    std.debug.assert(world == 2 and rank < world);
    return switch (mode) {
        .cols => .cols,
        .width => .width,
        .rank0 => if (rank == 0) .whole else .none,
        .layers => if (layer % world == rank) .whole else .none,
    };
}

/// The setting after verification mode: width's down sums its two halves' K in another order than one card's single
pub fn effective(mode: Mode, exact: bool) Mode {
    return if (exact and mode == .width) .cols else mode;
}

/// TF_FLASHNEXT_TP2_SHARED as asked (default layers: the whole shared expert of layer l on card l % 2).
pub fn requested() Mode {
    // the startup check refused every malformed value already, so a plain default stands here
    const word = @import("sys").environment.read(u8, "TF_FLASHNEXT_TP2_SHARED", @intFromEnum(Mode.layers)) catch @intFromEnum(Mode.layers);
    return @enumFromInt(word);
}

/// The mode this process runs: TF_FLASHNEXT_TP2_SHARED as exact mode allows it.
pub fn current() Mode {
    // the startup check refused every malformed value already, so a plain default stands here
    const exact = @import("sys").environment.read(bool, "TF_FLASHNEXT_TP2_EXACT", false) catch false;
    return effective(requested(), exact);
}

/// The decoder layer whose shared-expert record `name` is (`...layers.N.mlp.shared_expert.{gate,up,down}_proj.weight`).
pub fn layerOfRecord(name: []const u8) ?usize {
    if (std.mem.indexOf(u8, name, ".mlp.shared_expert.") == null) return null;
    const at = std.mem.indexOf(u8, name, "layers.") orelse return null;
    const rest = name[at + "layers.".len ..];
    const end = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..end], 10) catch null;
}

const t = std.testing;

test "shared plan: every mode gives each layer's shared expert exactly the work one card does (rows counted)" {
    // gate and up rows a layer, summed over the two ranks: one card's moe_w each; the down's output rows x input column
    for (std.enums.values(Mode)) |mode| for (0..wt.layers_n) |layer| {
        var gate_rows: usize = 0;
        var down_cells: usize = 0;
        for (0..2) |rank| {
            const p = partOf(mode, 2, rank, layer);
            switch (p) {
                .whole => {
                    gate_rows += wt.moe_w;
                    down_cells += wt.dims * wt.moe_w;
                },
                .cols => {
                    gate_rows += wt.moe_w;
                    down_cells += wt.dims / 2 * wt.moe_w;
                },
                .width => {
                    gate_rows += p.inner();
                    down_cells += wt.dims * p.inner();
                },
                .none => {},
            }
        }
        // cols keeps gate and up whole on both ranks (copied); every other mode makes each row of them once
        try t.expectEqual(if (mode == .cols) 2 * wt.moe_w else wt.moe_w, gate_rows);
        try t.expectEqual(wt.dims * wt.moe_w, down_cells);
    };
    try t.expectEqual(Part.whole, partOf(.layers, 1, 0, 7));
}

test "shared plan: layers alternates by parity, rank0 never gives rank 1 work, width halves, exact mode keeps width off" {
    try t.expectEqual(Part.whole, partOf(.layers, 2, 0, 0));
    try t.expectEqual(Part.none, partOf(.layers, 2, 1, 0));
    try t.expectEqual(Part.none, partOf(.layers, 2, 0, 1));
    try t.expectEqual(Part.whole, partOf(.layers, 2, 1, 47));
    try t.expectEqual(Part.none, partOf(.rank0, 2, 1, 5));
    try t.expectEqual(Part.whole, partOf(.rank0, 2, 0, 5));
    try t.expect(!Part.none.runs() and Part.width.runs() and Part.cols.runs() and Part.whole.runs());
    try t.expectEqual(@as(usize, 320), Part.width.inner());
    try t.expectEqual(@as(usize, 640), Part.cols.inner());
    try t.expectEqual(Mode.cols, effective(.width, true));
    try t.expectEqual(Mode.width, effective(.width, false));
    for ([_]Mode{ .cols, .layers, .rank0 }) |m| try t.expectEqual(m, effective(m, true));
    // a layer split's two ranks together run each layer once: the planted fault (rank 0 given both parities) is caught
    var runs: usize = 0;
    for (0..2) |rank| runs += @intFromBool(partOf(.layers, 2, rank, 6).runs());
    try t.expectEqual(@as(usize, 1), runs);
    runs = 0;
    for (0..2) |rank| runs += @intFromBool(partOf(.cols, 2, rank, 6).runs());
    try t.expect(runs != 1); // control: the check above is not vacuous (cols runs on both ranks)
}

test "shared plan: a record name's layer" {
    try t.expectEqual(@as(?usize, 3), layerOfRecord("language_model.model.layers.3.mlp.shared_expert.down_proj.weight"));
    try t.expectEqual(@as(?usize, 47), layerOfRecord("model.language_model.layers.47.mlp.shared_expert.gate_proj.weight"));
    try t.expectEqual(@as(?usize, null), layerOfRecord("language_model.model.layers.3.mlp.experts.0.down"));
    try t.expectEqual(@as(?usize, null), layerOfRecord("language_model.model.layers.3.mlp.shared_expert_gate.weight"));
    try t.expectEqual(@as(?usize, null), layerOfRecord("lm_head.weight"));
}
