//! A FITQ folder's dense projections for Flash Next: attention, DeltaNet, n-gram, read-outs, shared expert, head.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const fm = @import("cuda_fitq_matrix.zig");
const projection = @import("cuda_projection.zig");
const heads_cut = @import("heads_cut.zig");
const Heads = @import("cuda_heads.zig").Heads;
const plan = @import("cuda_shared_plan.zig");

pub const Q4 = wt.Q4;
pub const HcW = wt.HcW;
const Fitq = projection.Fitq;
const dims = wt.dims;
const wide = wt.wide;
const low = wt.low;
const streams = wt.streams;
const vocab = wt.vocab;
const moe_w = wt.moe_w;

/// One record under a module prefix and its rows (k is the projection's).
pub const Member = struct { name: []const u8, n: usize };
/// A projection's FITQ members (stitched in order), exact BF16 rows after them, and its K.
pub const Role = struct { at: []const u8, ms: []const Member, tail: []const Member = &.{}, k: usize };

const qw2 = wt.q_heads * 2 * wt.head_dim;
const kvw = wt.kv_heads * wt.head_dim;
pub const gdn_proj: Role = .{ .at = ".linear_attn", .ms = &.{ .{ .name = ".in_proj_qkv", .n = gdn.conv_dim }, .{ .name = ".in_proj_z", .n = gdn.value_dim } }, .tail = &.{ .{ .name = ".in_proj_b", .n = gdn.nv }, .{ .name = ".in_proj_a", .n = gdn.nv } }, .k = dims };
pub const gdn_out: Role = .{ .at = ".linear_attn", .ms = &.{.{ .name = ".out_proj", .n = dims }}, .k = gdn.value_dim };
pub const attn_proj: Role = .{ .at = ".self_attn", .ms = &.{ .{ .name = ".q_proj", .n = qw2 }, .{ .name = ".k_proj", .n = kvw }, .{ .name = ".v_proj", .n = kvw }, .{ .name = ".indexer.index_qk_proj", .n = wt.proj_n - qw2 - 2 * kvw } }, .k = dims };
pub const attn_out: Role = .{ .at = ".self_attn", .ms = &.{.{ .name = ".o_proj", .n = dims }}, .k = wt.out_k };
pub const ple_key: Role = .{ .at = ".ple", .ms = &.{.{ .name = ".key_proj", .n = wide }}, .k = dims };
pub const ple_val: Role = .{ .at = ".ple", .ms = &.{.{ .name = ".value_proj", .n = dims }}, .k = dims };
pub const hc_down: Role = .{ .at = "", .ms = &.{.{ .name = ".input_mix_weight_down", .n = low }}, .tail = &.{.{ .name = ".block_inject_weight", .n = streams }}, .k = wide };
pub const mix_down: Role = .{ .at = "", .ms = hc_down.ms, .k = wide };
pub const hc_up: Role = .{ .at = "", .ms = &.{.{ .name = ".input_mix_weight_up", .n = wide }}, .k = low };
pub const shared_roles = [3]Role{
    .{ .at = ".shared_expert", .ms = &.{.{ .name = ".gate_proj", .n = moe_w }}, .k = dims },
    .{ .at = ".shared_expert", .ms = &.{.{ .name = ".up_proj", .n = moe_w }}, .k = dims },
    .{ .at = ".shared_expert", .ms = &.{.{ .name = ".down_proj", .n = dims }}, .k = moe_w },
};
pub const head_name = "lm_head.weight";
/// The plain8 (or packed) head [vocab, dims], read by head().
pub const head_role: Role = .{ .at = "", .ms = &.{.{ .name = "lm_head", .n = vocab }}, .k = dims };
/// The trunk's final mixer: a read-out without inject, kept exact by a converter or coded.
pub const final_mixer = "language_model.model.hyper_connection_mixer";
/// The MTP head's records under `mtp_root`: fc_embedding, fc_hidden, its final mixer and one full-attention layer.
pub const mtp_root = "language_model.mtp";
pub const mtp_mixer = mtp_root ++ ".hyper_connection_mixer";
pub const mtp_layer = mtp_root ++ ".layers.0";
pub const mtp_fc = [2]Role{
    .{ .at = "", .ms = &.{.{ .name = ".fc_embedding", .n = dims }}, .k = dims },
    .{ .at = "", .ms = &.{.{ .name = ".fc_hidden", .n = dims }}, .k = dims },
};
const hc_names = [2][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" };

fn nameOf(buf: []u8, root: []const u8, role: Role, m: Member) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}{s}.weight", .{ root, role.at, m.name });
}

/// An exact BF16 [n, k] record's bytes, or a refusal naming what it holds.
fn exactRows(store: anytype, name: []const u8, n: usize, k: usize) ![]const u8 {
    const r = try store.record(name);
    if (r.kind != .exact or r.dtype.? != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) {
        std.log.warn("FITQ record {s}: {t} {any}, expected exact BF16 [{d}, {d}]", .{ name, r.kind, r.shape[0..r.rank], n, k });
        return error.UnexpectedTensor;
    }
    return r.parts.data;
}

/// Whether `role` under `root` is wholly exact BF16 (native lane); exact members after coded ones form asStored's tail.
pub fn exactRole(store: anytype, root: []const u8, role: Role) !bool {
    return (try codedMembers(store, root, role)) == 0;
}

/// How many of `role`'s members, from the first, are coded; the rest are exact (refused when the kinds interleave).
fn codedMembers(store: anytype, root: []const u8, role: Role) !usize {
    var buf: [256]u8 = undefined;
    var coded: usize = 0;
    for (role.ms, 0..) |m, i| {
        if ((try store.record(try nameOf(&buf, root, role, m))).kind == .exact) continue;
        if (coded != i) {
            std.log.warn("FITQ role {s}{s}: coded {s} after an exact member: exact members only after the coded ones", .{ root, role.at, m.name });
            return error.UnexpectedTensor;
        }
        coded += 1;
    }
    return coded;
}

/// Most members and tail rows a role has (attention: four members; DeltaNet: two members, two tail rows).
pub const most_members = 8;

/// `role` as stored under `root`: coded members, then exact members joined to the front of its exact tail.
pub fn asStored(store: anytype, root: []const u8, role: Role, tail: *[most_members]Member) !Role {
    const coded = try codedMembers(store, root, role);
    if (coded == 0 or coded == role.ms.len) return role;
    const rest = role.ms[coded..];
    if (rest.len + role.tail.len > most_members) return error.UnexpectedTensor;
    @memcpy(tail[0..rest.len], rest);
    @memcpy(tail[rest.len..][0..role.tail.len], role.tail);
    return .{ .at = role.at, .ms = role.ms[0..coded], .tail = tail[0 .. rest.len + role.tail.len], .k = role.k };
}

/// Every record of `role` under `root` admitted at the role's shapes (no card).
pub fn admit(store: anytype, root: []const u8, role_: Role) !void {
    var buf: [256]u8 = undefined;
    var tail: [most_members]Member = undefined;
    const role = try asStored(store, root, role_, &tail);
    if (try exactRole(store, root, role)) {
        for (role.ms) |m| _ = try exactRows(store, try nameOf(&buf, root, role, m), m.n, role.k);
    } else for (role.ms) |m| _ = try fm.admit(store, try nameOf(&buf, root, role, m), m.n, role.k);
    for (role.tail) |m| _ = try exactRows(store, try nameOf(&buf, root, role, m), m.n, role.k);
}

/// A decoder layer's dense role groups, admitted in turn by admitLayer; a dry run (cuda_fitq_admit.zig) reports each.
pub const LayerGroup = enum {
    attn_readout,
    mlp_readout,
    /// full attention or the DeltaNet, by the layer's type
    mixer,
    /// the n-gram key / value (the PLE layer alone; nothing to admit elsewhere)
    ngram,
    shared_expert,
};

/// Group `g` of decoder layer `root`'s dense FITQ records at their roles' shapes.
pub fn admitLayerGroup(store: anytype, root: []const u8, linear: bool, with_ple: bool, g: LayerGroup, buf: []u8) !void {
    switch (g) {
        .attn_readout, .mlp_readout => try admitMixer(store, try std.fmt.bufPrint(buf, "{s}{s}", .{ root, hc_names[@backingInt(g)] }), hc_down),
        .mixer => for (if (linear) [2]Role{ gdn_proj, gdn_out } else [2]Role{ attn_proj, attn_out }) |r| try admit(store, root, r),
        .ngram => if (with_ple) {
            for ([2]Role{ ple_key, ple_val }) |r| try admit(store, root, r);
            try sameKind(store, root, ple_key, ple_val);
        },
        .shared_expert => {
            const mlp = try std.fmt.bufPrint(buf, "{s}.mlp", .{root});
            for (shared_roles) |r| try admit(store, mlp, r);
        },
    }
}

/// Decoder layer `root`'s dense FITQ records at their roles' shapes (its experts are the experts loader's).
pub fn admitLayer(store: anytype, root: []const u8, linear: bool, with_ple: bool, buf: []u8) !void {
    for (std.enums.values(LayerGroup)) |g| try admitLayerGroup(store, root, linear, with_ple, g, buf);
}

/// A read-out under `prefix`: `down` (hc_down with block_inject's rows, or mix_down) and its up, one kind.
pub fn admitMixer(store: anytype, prefix: []const u8, down: Role) !void {
    try admit(store, prefix, down);
    try admit(store, prefix, hc_up);
    try sameKind(store, prefix, down, hc_up);
}

/// The MTP head's fc_embedding and fc_hidden.
pub fn admitFc(store: anytype) !void {
    for (mtp_fc) |r| try admit(store, mtp_root, r);
}

/// The MTP head's dense FITQ records at their roles' shapes; a mixer stored exact is admitted as an exact role.
pub fn admitHead(store: anytype, buf: []u8) !void {
    try admitFc(store);
    try admitMixer(store, mtp_mixer, mix_down);
    try admitLayer(store, mtp_layer, false, false, buf);
}

/// A read-out's down and up, and the n-gram key and value, are stored as one kind: both exact or both coded.
fn sameKind(store: anytype, root: []const u8, a: Role, b: Role) !void {
    if (try exactRole(store, root, a) == try exactRole(store, root, b)) return;
    std.log.warn("FITQ {s}: {s}{s} and {s}{s} stored as different kinds (one exact, one coded)", .{ root, a.at, a.ms[0].name, b.at, b.ms[0].name });
    return error.UnexpectedTensor;
}

/// A rank's share of a FITQ folder at `world` ranks (tensor split, SPEC §9.4 repacking at load): DeltaNet and attention
pub const Split = struct {
    world: usize,
    rank: usize,
    /// What the rank holds of the layer's shared expert (cuda_shared_plan.partOf); cols is the rank's share of an
    shared: plan.Part = .cols,

    /// The share of `world` ranks, null at one (every record whole, as one card loads it).
    pub fn of(world: usize, rank: usize) !?Split {
        if (world == 0 or rank >= world) return error.BadRank;
        if (world == 1) return null;
        _ = try Heads.split(world);
        return .{ .world = world, .rank = rank };
    }

    /// The same share with its shared expert's part `part`.
    pub fn withShared(sp: Split, part: plan.Part) Split {
        var out = sp;
        out.shared = part;
        return out;
    }

    /// The rank's heads of every model layer.
    pub fn heads(sp: Split) Heads {
        return Heads.split(sp.world) catch unreachable;
    }

    /// The rank's even share of `n` rows (the shared-expert down's 1,280 of 2,560, the head's 124,160 of 248,320).
    pub fn even(sp: Split, n: usize) ![2]usize {
        if (n % sp.world != 0) return error.UnevenHeadSplit;
        const part = n / sp.world;
        return .{ sp.rank * part, (sp.rank + 1) * part };
    }
};

/// Output-row ranges a member keeps at most (in_proj_qkv: the rank's q, k and v channels).
pub const most_ranges = 4;

/// The rows the rank keeps of member `m` of `role` (written to `out`), or null: the member whole on every rank.
pub fn memberRows(sp: Split, role: Role, m: Member, out: *[most_ranges][2]usize) !?[]const [2]usize {
    const h = sp.heads();
    if (!h.eql(.full)) {
        const parts = [2][]const []const u8{ &heads_cut.delta_parts, &heads_cut.attention_parts };
        for ([2][]const u8{ gdn_proj.at, attn_proj.at }, parts, 0..) |at, names, c| {
            if (!std.mem.eql(u8, role.at, at)) continue;
            for (names, 0..) |part, i| if (std.mem.eql(u8, m.name, part)) {
                const st = if (c == 0) try heads_cut.delta(h, sp.rank) else try heads_cut.attention(h, sp.rank);
                const cuts = st.ranges[i].items();
                for (cuts, 0..) |cu, j| out[j] = .{ cu.from, cu.to };
                return out[0..cuts.len];
            };
        }
    }
    const down = shared_roles[2];
    if (std.mem.eql(u8, role.at, down.at)) {
        // the shared expert: cols halves the down's output rows, width the gate's and up's rows (the down's columns are
        const is_down = std.mem.eql(u8, m.name, down.ms[0].name);
        if ((sp.shared == .cols and is_down) or (sp.shared == .width and !is_down)) {
            out[0] = try sp.even(m.n);
            return out[0..1];
        }
        return null;
    }
    if (std.mem.eql(u8, m.name, head_role.ms[0].name)) {
        out[0] = try sp.even(m.n);
        return out[0..1];
    }
    return null;
}

/// The input columns the rank keeps of member `m` of `role` (every kept row's), or null: all of them. Only the shared
pub fn memberCols(sp: Split, role: Role, m: Member) !?[2]usize {
    const down = shared_roles[2];
    if (sp.shared != .width or !std.mem.eql(u8, role.at, down.at) or !std.mem.eql(u8, m.name, down.ms[0].name)) return null;
    const cols = try sp.even(role.k);
    if (cols[0] % 64 != 0 or (cols[1] - cols[0]) % 64 != 0) return error.UnevenHeadSplit;
    return cols;
}

fn keptRows(rows: ?[]const [2]usize, whole: usize) usize {
    const rs = rows orelse return whole;
    var n: usize = 0;
    for (rs) |r| n += r[1] - r[0];
    return n;
}

/// Exact BF16 [n, k] rows `rows` (null: all), and of each row the columns `cols` (null: all), of record `name`
pub fn putExact(bytes: []u8, at: *usize, store: anytype, name: []const u8, m: Member, k: usize, rows: ?[]const [2]usize, cols: ?[2]usize) !usize {
    const data = try exactRows(store, name, m.n, k);
    const whole = [1][2]usize{.{ 0, m.n }};
    const rs = rows orelse &whole;
    for (rs) |r| if (cols) |c| {
        const len = (c[1] - c[0]) * 2;
        for (r[0]..r[1]) |row| {
            @memcpy(bytes[at.*..][0..len], data[(row * k + c[0]) * 2 ..][0..len]);
            at.* += len;
        }
    } else {
        const len = (r[1] - r[0]) * k * 2;
        @memcpy(bytes[at.*..][0..len], data[r[0] * k * 2 ..][0..len]);
        at.* += len;
    };
    return keptRows(rows, m.n);
}

/// `role` under `root` as one projection: FITQ members then exact rows on the native lane, or all native if exact.
pub fn load(gpa: std.mem.Allocator, u: *fm.Uploads, store: anytype, root: []const u8, role_: Role) !Q4 {
    return loadSplit(gpa, u, store, root, role_, null);
}

/// load() of the rank's share under `split` (null: whole): each member's kept rows, stitched in the role's order.
pub fn loadSplit(gpa: std.mem.Allocator, u: *fm.Uploads, store: anytype, root: []const u8, role_: Role, split: ?Split) !Q4 {
    var buf: [256]u8 = undefined;
    var tail: [most_members]Member = undefined;
    var ranges: [most_ranges][2]usize = undefined;
    const role = try asStored(store, root, role_, &tail);
    if (try exactRole(store, root, role)) return exactLoad(gpa, u.d, store, root, role, split);
    var f: Fitq = .{};
    var col: usize = 0;
    for (role.ms) |m| {
        if (f.count == Fitq.most) return error.UnexpectedTensor;
        const name = try nameOf(&buf, root, role, m);
        const rows = if (split) |sp| try memberRows(sp, role, m, &ranges) else null;
        // a coded matrix's inputs are never cut (its 8-bit scale and rotation blocks span them): refused, not read whol
        if (split) |sp| if (try memberCols(sp, role, m) != null) return error.UnsupportedQuantization;
        f.ms[f.count] = if (rows) |rs| try fm.uploadRows(u, store, name, m.n, role.k, rs) else try fm.upload(u, store, name, m.n, role.k);
        if (f.ms[f.count].m.code.hasVsum()) f.ms[f.count].m.vsum = try fm.rowSums(u, f.ms[f.count].m);
        f.col[f.count] = @intCast(col);
        f.count += 1;
        col += keptRows(rows, m.n);
    }
    var p = Q4.empty(u.d);
    if (role.tail.len > 0) {
        var most: usize = 0;
        for (role.tail) |m| most += m.n;
        const bytes = try gpa.alloc(u8, most * role.k * 2);
        defer gpa.free(bytes);
        var at: usize = 0;
        var rows: usize = 0;
        for (role.tail) |m| {
            const kept = if (split) |sp| try memberRows(sp, role, m, &ranges) else null;
            rows += try putExact(bytes, &at, store, try nameOf(&buf, root, role, m), m, role.k, kept, null);
        }
        p = try exactDense(gpa, u.d, bytes[0..at], rows, most, role.k);
        f.tail = p.native;
        f.tail_col = @intCast(col);
        p.native = null;
        col += rows;
    }
    p.n = col;
    p.k = role.k;
    p.fitq = f;
    return p;
}

/// Exact BF16 rows `bytes` [rows, k] on the native lane; a rank's cut of `whole` rows keeps the whole's K slices
fn exactDense(gpa: std.mem.Allocator, d: anytype, bytes: []const u8, rows: usize, whole: usize, k: usize) !Q4 {
    const sk = (try cuda.qmmf.pinned(cuda.modelopt.bf16Weight(0, rows, k), cuda.qmmf.splitK(whole, k))).sk;
    var p = try projection.dense(gpa, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, k, 1, 1, 1 }, .bytes = bytes });
    if (rows != whole) p.native.?.sk = sk;
    return p;
}

/// An exact role's members and tail rows (the rank's share under `split`), stitched in order, as one BF16 projection
fn exactLoad(gpa: std.mem.Allocator, d: anytype, store: anytype, root: []const u8, role: Role, split: ?Split) !Q4 {
    var buf: [256]u8 = undefined;
    var ranges: [most_ranges][2]usize = undefined;
    var most: usize = 0;
    for (role.ms) |m| most += m.n;
    for (role.tail) |m| most += m.n;
    // the input columns kept (the shared down under .width: one member, no tail); k is the matrix's own otherwise
    const cols: ?[2]usize = if (split) |sp| (if (role.ms.len == 1 and role.tail.len == 0) try memberCols(sp, role, role.ms[0]) else null) else null;
    const k = if (cols) |c| c[1] - c[0] else role.k;
    const bytes = try gpa.alloc(u8, most * k * 2);
    defer gpa.free(bytes);
    var at: usize = 0;
    var rows: usize = 0;
    for ([2][]const Member{ role.ms, role.tail }) |ms| for (ms) |m| {
        const kept = if (split) |sp| try memberRows(sp, role, m, &ranges) else null;
        rows += try putExact(bytes, &at, store, try nameOf(&buf, root, role, m), m, role.k, kept, cols);
    };
    return exactDense(gpa, d, bytes[0..at], rows, most, k);
}

/// A read-out's down (with block_inject's rows when `inject`), up and hc_norm scale, stored exact as BF16 lanes.
pub fn hc(gpa: std.mem.Allocator, driver: *cuda.Driver, u: *fm.Uploads, store: anytype, prefix: []const u8, inject: bool) !HcW {
    var buf: [256]u8 = undefined;
    const stored = try store.record(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, hc_down.ms[0].name }));
    if (stored.kind == .exact) return wt.loadHc(gpa, driver, store, prefix, inject);
    const gamma = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
    defer gpa.free(gamma);
    if (gamma.len != wide) return error.UnexpectedTensor;
    var down = try load(gpa, u, store, prefix, if (inject) hc_down else mix_down);
    errdefer down.free();
    var up = try load(gpa, u, store, prefix, hc_up);
    errdefer up.free();
    const scale = try cuda.DeviceBuffer.fromHost(u.d, std.mem.sliceAsBytes(gamma));
    return .{ .scale = scale, .down = down, .up = up, .n_down = down.n, .has_inj = @intFromBool(inject) };
}

/// The shared expert's gate, up and down under `mlp` (exactly 640 wide: a taught pocket is not a FITQ record); under
pub fn shared(gpa: std.mem.Allocator, u: *fm.Uploads, store: anytype, mlp: []const u8, split: ?Split) ![3]Q4 {
    var out: [3]Q4 = undefined;
    if (split) |sp| if (sp.shared == .none) {
        for (&out) |*p| p.* = Q4.empty(u.d);
        return out;
    };
    var made: usize = 0;
    errdefer for (out[0..made]) |*p| p.free();
    for (shared_roles, &out) |r, *p| {
        p.* = try loadSplit(gpa, u, store, mlp, r, split);
        made += 1;
    }
    return out;
}

/// The plain8 (or packed) head [vocab, dims]; under `split` the rank's vocabulary rows (rank 1's ids from 124,160).
pub fn head(gpa: std.mem.Allocator, u: *fm.Uploads, store: anytype, split: ?Split) !Q4 {
    return loadSplit(gpa, u, store, "", head_role, split);
}

test {
    _ = @import("cuda_fitq_load_test.zig");
}
