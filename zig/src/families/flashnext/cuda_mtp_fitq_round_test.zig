//! A drafted round on a FITQ folder's MTP head without a card: every projection through the kit or a non-empty lane.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const batch = @import("cuda_batch.zig");
const fp = @import("cuda_fitq_proj.zig");
const fitq_pass = @import("cuda_fitq_pass.zig");
const fitq_experts = @import("cuda_fitq_experts.zig");
const mixed = @import("cuda_mixed_experts.zig");
const projection = @import("cuda_projection.zig");
const pieces = @import("cuda_mtp_pieces.zig");
const mtp = @import("cuda_mtp.zig");
const load = @import("cuda_prompt_load.zig");
const Tri = @import("cuda_launch.zig").Tri;
const Glue = @import("cuda_glue.zig").Glue;

const t = std.testing;
const fq = cuda.fitq;
const moe = fq.moe;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const dims = wt.dims;
const wide = wt.wide;
const low = wt.low;
const streams = wt.streams;

// launch handles by owner: the lane's tiles, its reduce and strided shared down, the FITQ kit, everything else
const lane_id = 0x100;
const reduce_id = 0x200;
const strided_id = 0x300;
const fitq_id = 0x400;
const widen_id = 0x500;
const moe_id = 0x600;
const other_id = 0x700;

/// Each launch's handle and the arguments that name its weight: lane tiles (codes, n, k), FITQ decodes (segments).
const Rec = struct {
    const Call = struct { f: usize, a: [3]i64 = @splat(0) };
    var calls: [512]Call = undefined;
    var n: usize = 0;

    fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) i64 {
        const v = @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
        return if (T == u64) @bitCast(v) else @intCast(v);
    }

    fn push(id: usize, args: ?[*]?*anyopaque) cuda.abi.Result {
        if (n == calls.len) return 1;
        calls[n] = .{ .f = id, .a = switch (id) {
            lane_id => .{ arg(u64, args, 1), arg(i32, args, 7), arg(i32, args, 8) },
            strided_id => .{ arg(u64, args, 1), arg(i32, args, 5), arg(i32, args, 6) },
            fitq_id => .{ arg(u64, args, 0), 0, 0 },
            else => @splat(0),
        } };
        n += 1;
        return 0;
    }

    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return push(@intFromPtr(f), args);
    }

    fn launchEx(_: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return push(@intFromPtr(f), args);
    }

    fn memset(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn copy(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn recorded() []const Call {
        return calls[0..n];
    }
};

/// Every function handle under `p` (nested structs and arrays, optional ones too) set to `id`; other fields kept.
fn fill(comptime T: type, p: *T, d: *const cuda.Driver, id: usize) void {
    const f: cuda.Function = .{ .d = d, .handle = @ptrFromInt(id) };
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            if (T == cuda.Function) {
                p.* = f;
            } else if (T != cuda.Module) inline for (s.field_names) |name| fill(@FieldType(T, name), &@field(p.*, name), d, id);
        },
        .array => |a| for (p) |*x| fill(a.child, x, d, id),
        .optional => |o| if (o.child == cuda.Function) {
            p.* = f;
        },
        else => {},
    }
}

fn zeroed(comptime T: type) T {
    var v: T = undefined;
    @memset(std.mem.asBytes(&v), 0);
    return v;
}

fn buf(d: *const cuda.Driver, ptr: u64) cuda.DeviceBuffer {
    return .{ .d = d, .ptr = ptr, .len = 0, .borrowed = true };
}

/// A FITQ projection of one member whose matrix sits at `w` (the key its planned call is found by).
fn q(d: *const cuda.Driver, w: u64, n: usize, k: usize, rot_in: u32) Q4 {
    var f: projection.Fitq = .{};
    f.ms[0] = .{ .m = .{ .code = .t4, .w = w, .n = @intCast(n), .k = @intCast(k), .srow = w + 0x80, .rot_in = rot_in, .unit = 1 }, .isign = 0 };
    f.col[0] = 0;
    f.count = 1;
    var p = Q4.empty(d);
    p.n = n;
    p.k = k;
    p.fitq = f;
    return p;
}

/// A read-out as the folder stores it: coded down and up, block_inject's exact rows the down's native tail.
fn readout(d: *const cuda.Driver, w: u64, inject: bool) HcW {
    var down = q(d, w, low, wide, 2048);
    if (inject) {
        down.fitq.?.tail = cuda.modelopt.bf16Weight(w + 0x100, streams, wide);
        down.fitq.?.tail_col = low;
        down.n = low + streams;
    }
    return .{ .scale = buf(d, w + 0x200), .down = down, .up = q(d, w + 0x1000, wide, low, 64), .n_down = down.n, .has_inj = @intFromBool(inject) };
}

/// fnG_fin's MTP head on one card: every dense role coded (block_inject exact), routed experts on the FITQ tables.
const Rig = struct {
    d: cuda.Driver,
    stream: cuda.Stream,
    glue: Glue,
    k: parts.Kernels,
    kit: fp.Kit,
    fq_k: fq.Kernels,
    ex_kit: fitq_experts.Kit,
    s: parts.Scratch,
    layer: load.Layer,
    h: mtp.Head,
    ids: [8]u32,
    one: [1]cuda.DeviceBuffer,
    history: [2]i64,
    drafts: [2]mtp.Draft,

    fn init(r: *Rig) !void {
        r.d = zeroed(cuda.Driver);
        r.d.api.cuLaunchKernel = Rec.launch;
        r.d.api.cuLaunchKernelEx = Rec.launchEx;
        r.d.api.cuMemsetD8Async = Rec.memset;
        r.d.api.cuMemcpyDtoDAsync_v2 = Rec.copy;
        const d = &r.d;
        r.stream = .{ .d = d, .handle = null };
        r.glue = zeroed(Glue);
        fill(Glue, &r.glue, d, other_id);
        r.k = zeroed(parts.Kernels);
        fill(parts.Kernels, &r.k, d, other_id);
        r.k.forms = .{};
        r.k.native_lane.prompt = null;
        r.k.native_lane.prompt_k32 = null;
        fill(@TypeOf(r.k.native_lane.fns), &r.k.native_lane.fns, d, lane_id);
        fill(@TypeOf(r.k.native_lane.f32_fns), &r.k.native_lane.f32_fns, d, lane_id);
        fill(@TypeOf(r.k.native_lane.half), &r.k.native_lane.half, d, lane_id);
        fill(@TypeOf(r.k.native_lane.reduce), &r.k.native_lane.reduce, d, reduce_id);
        fill(@TypeOf(r.k.native_lane.reduce_cols), &r.k.native_lane.reduce_cols, d, reduce_id);
        fill(@TypeOf(r.k.native_lane.shared_down), &r.k.native_lane.shared_down, d, strided_id);
        // the FITQ kit: its decodes recorded by segment table (here each call's first matrix), widen apart
        r.fq_k = zeroed(fq.Kernels);
        fill(fq.Kernels, &r.fq_k, d, fitq_id);
        r.fq_k.dec_grid = @splat(@splat(@splat(1)));
        r.fq_k.fq10p_grid = @splat(@splat(@splat(1)));
        r.fq_k.dec64_grid = @splat(@splat(1));
        r.fq_k.sms = 1;
        r.fq_k.smem_optin = 160 * 1024;
        r.fq_k.rows_fn = .{ .d = d, .handle = @ptrFromInt(widen_id) };
        r.kit = .{ .k = r.fq_k, .up = undefined, .experts = undefined, .pw = undefined, .widen_fn = .{ .d = d, .handle = @ptrFromInt(widen_id) } };
        r.kit.cap = fp.projRows(64, true);
        r.kit.ybf = 0x7_0000_0000;
        r.kit.tail = 0x7_1000_0000;
        r.kit.head = 0x7_2000_0000;
        r.kit.head_rows = 8;
        r.kit.x = .{ .xq = 0x7_3000_0000, .ldx = fq.host.rowPitch(wt.out_k), .amax = 0x7_4000_0000, .sum = 0x7_5000_0000 };
        r.k.fitq = &r.kit;
        r.ex_kit = .{ .fq = &r.fq_k, .experts = zeroed(moe.Experts) };
        fill(moe.Experts, &r.ex_kit.experts, d, moe_id);
        r.ex_kit.experts.gu_occ = @splat(1);
        r.ex_kit.experts.dn_occ = @splat(1);
        r.ex_kit.experts.guf_occ = @splat(1);
        r.ex_kit.experts.dnf_occ = @splat(1);
        r.ex_kit.experts.v_occ = @splat(@splat(1));
        r.ex_kit.experts.mix10_occ = @splat(1);
        r.ex_kit.experts.mix10f_occ = @splat(1);
        r.ex_kit.experts.mix10df_occ = 1;
        r.ex_kit.experts.mix10v_occ = @splat(1);
        r.ex_kit.work = .{ .buf = buf(d, 0x8_0000_0000), .cap = 64, .slots = wt.slots, .experts = wt.experts_n, .width = wt.moe_w, .dims = dims, .off = @splat(256) };
        // every scratch row block at its own address, 256 bytes aligned
        r.s = .{ .cap = 64 };
        var at: u64 = 0x1_0000_0000;
        inline for (@typeInfo(parts.Scratch).@"struct".field_names) |name| if (@FieldType(parts.Scratch, name) == u64) {
            @field(r.s, name) = at;
            at += 0x1000_0000;
        };
        r.s.part_zero = false;
        r.s.hc_part_bytes = 64 * (low + streams) * 4;
        r.layer = r.headLayer();
        r.h = undefined;
        r.h.norm_e = buf(d, 0x9_0000_0000);
        r.h.norm_h = buf(d, 0x9_0000_1000);
        r.h.fc_e = q(d, 0xa_0000_0000, dims, dims, 512);
        r.h.fc_h = q(d, 0xa_0100_0000, dims, dims, 512);
        r.h.layer = r.layer;
        r.h.mixer = readout(d, 0xa_0200_0000, false);
        // a FITQ folder drafts with the trunk's plain8 head over every id
        r.h.draft = q(d, 0xa_0300_0000, wt.vocab, dims, 1);
        r.h.shared = true;
        r.h.ids = &r.ids;
        for (&r.ids, 0..) |*id, i| id.* = @intCast(i);
        r.one = .{buf(d, 0xb_0000_0000)};
        for (&r.drafts, 0..) |*x, i| {
            x.* = undefined;
            x.media = null;
            x.len = 9;
            x.out = buf(d, 0xc_0000_0000 + i * 0x100_0000);
            x.dlogits = buf(d, 0xc_1000_0000 + i * 0x100_0000);
        }
        try r.plan();
        Rec.n = 0;
    }

    fn deinit(r: *Rig) void {
        r.kit.map.deinit(t.allocator);
        r.kit.tabs.deinit(t.allocator);
    }

    fn headLayer(r: *Rig) load.Layer {
        const d = &r.d;
        var l: load.Layer = undefined;
        l.attn_hc = readout(d, 0xd_0000_0000, true);
        l.mlp_hc = readout(d, 0xd_0100_0000, true);
        l.proj = q(d, 0xd_0200_0000, wt.proj_n, dims, 512);
        l.out = q(d, 0xd_0300_0000, dims, wt.out_k, 2048);
        l.router = buf(d, 0xd_0400_0000);
        l.linear = false;
        for ([_]*cuda.DeviceBuffer{ &l.q_scale, &l.k_scale, &l.i_scale, &l.ik_scale }, 0..) |b, i| b.* = buf(d, 0xd_0500_0000 + i * 0x1000);
        l.key = Q4.empty(d);
        l.val = Q4.empty(d);
        l.dense_cut = null;
        l.heads = .full;
        const shared = [3]Q4{ q(d, 0xd_0600_0000, wt.moe_w, dims, 512), q(d, 0xd_0700_0000, wt.moe_w, dims, 512), q(d, 0xd_0800_0000, dims, wt.moe_w, 128) };
        const none = buf(d, 0);
        const kind = struct {
            fn of(n: usize, k: usize, rot_in: u32, w: u64) moe.Kind {
                return .{ .code = .t4, .n = @intCast(n), .k = @intCast(k), .rot_in = rot_in, .signs = w + 0x100, .w = w };
            }
        }.of;
        const lay: moe.Layer = .{ .experts = wt.experts_n, .gu = kind(2 * wt.moe_w, dims, 512, 0xd_0900_0000), .dn = kind(dims, wt.moe_w, 128, 0xd_0a00_0000), .width = wt.moe_w, .dims = dims };
        l.native_experts = .{
            .experts = .{ .up = none, .down = none, .up_scale = none, .down_scale = none, .width = wt.moe_w, .dims = dims, .count = wt.experts_n, .format = .fitq },
            .shared = shared,
            .rank = 0,
            .world = 1,
            .fitq = .{ .owned = .{ .layer = lay, .buf = none }, .kit = &r.ex_kit },
        };
        return l;
    }

    /// The engine's plan: the trunk's calls (no layers here, its mixer and head) and the drafting head's.
    fn plan(r: *Rig) !void {
        var list: std.ArrayList(fp.Call) = .empty;
        defer list.deinit(t.allocator);
        const m = r.model();
        try fitq_pass.planned(t.allocator, &list, m, &r.s, &r.kit, .{ .layer = &r.h.layer, .mixer = r.h.mixer, .fc_e = r.h.fc_e, .fc_h = r.h.fc_h });
        for (list.items) |c| {
            const f = c.ms[0];
            // the decode launches' table: one segment naming the call's first matrix (its first word is what Rec reads)
            var seg = std.mem.zeroes(fq.Seg);
            seg.w = f.m.w;
            try r.kit.tabs.append(t.allocator, @splat(seg));
            var tab: fp.Table = .{ .count = 1 };
            tab.l[0] = .{ .segs = f.m.w, .nseg = 1, .blocks = 1, .code = f.m.code, .k = f.m.k, .rot_in = f.m.rot_in, .isign = f.isign, .produce = false, .tab = @intCast(r.kit.tabs.items.len - 1) };
            try r.kit.map.put(t.allocator, .{ .w = f.m.w, .out = c.outs[0] }, tab);
        }
    }

    fn model(r: *Rig) parts.Model {
        return .{ .layers = &.{}, .mixer = r.h.mixer, .head = r.h.draft, .ngram = undefined };
    }

    fn pass(r: *Rig, rows: usize) batch.Pass(Tri) {
        const seq: parts.SeqState = .{ .conv = &.{}, .state = &.{}, .kc = &r.one, .vc = &r.one, .ikc = &r.one, .pooled = &r.one, .tail = r.one[0], .history = &r.history, .cap = 4096, .scores = 0xb_1000_0000 };
        return .{ .gpa = t.allocator, .io = undefined, .stream = r.stream, .tri = .{ .own = &r.glue, .s = r.stream }, .k = &r.k, .s = &r.s, .m = r.model(), .seq = seq, .hooks = .{ .logits = .none }, .rows = rows };
    }
};

/// The engine's token table as the head's embedding reads it: BF16 rows.
const Table = struct {
    pub fn view(_: *const Table) @import("cuda_embed.zig").Rows {
        return .{ .w = 0xe_0000_0000, .kind = .bf16 };
    }
};
const Engine = struct { table: Table = .{}, stream: *const cuda.Stream };
const Ops = struct { e: *const Engine, tri: Tri, h: *const mtp.Head };

/// Every lane launch reads a weight with rows, columns and codes; the FITQ calls each matrix in `want` ran.
fn expectRouted(want: []const u64) !void {
    var lanes: usize = 0;
    for (Rec.recorded()) |c| if (c.f == lane_id or c.f == strided_id) {
        lanes += 1;
        try t.expect(c.a[0] != 0 and c.a[1] > 0 and c.a[2] > 0);
    };
    // block_inject's exact rows beside each coded read-out down: the round's only native projections
    try t.expect(lanes >= 2);
    for (want) |w| {
        var ran = false;
        for (Rec.recorded()) |c| ran = ran or (c.f == fitq_id and c.a[0] == @as(i64, @intCast(w)));
        if (!ran) std.debug.print("FITQ matrix 0x{x} never ran through the kit\n", .{w});
        try t.expect(ran);
    }
    var experts = false;
    for (Rec.recorded()) |c| experts = experts or c.f == moe_id;
    try t.expect(experts);
}

/// The head's coded matrices a scored pass runs: fc, read-outs, attention, shared expert, mixer and the head.
fn headMatrices(r: *const Rig) [13]u64 {
    const l = &r.layer;
    const sh = l.native_experts.?.shared;
    var out: [13]u64 = undefined;
    const ps = [_]Q4{ r.h.fc_e, r.h.fc_h, l.attn_hc.down, l.attn_hc.up, l.mlp_hc.down, l.mlp_hc.up, l.proj, l.out, sh[0], sh[2], r.h.mixer.down, r.h.mixer.up, r.h.draft };
    for (ps, &out) |p, *w| w.* = p.fitq.?.first();
    return out;
}

test "FITQ drafted round: one request's head piece runs every projection through the kit or a non-empty lane" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const r = try t.allocator.create(Rig);
    defer t.allocator.destroy(r);
    try r.init();
    defer r.deinit();
    const e: Engine = .{ .stream = &r.stream };
    var p = r.pass(1);
    const P = @TypeOf(p);
    const piece: pieces.Piece(Ops, P) = .{ .o = .{ .e = &e, .tri = p.tri, .h = &r.h }, .p = &p, .d = &r.drafts[0], .input = 0xf_0000_0000, .m = 1, .last = true, .score = true };
    try piece.run();
    try expectRouted(&headMatrices(r));
}

test "FITQ drafted round: two requests' heads in one group run every projection through the kit or a non-empty lane" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const r = try t.allocator.create(Rig);
    defer t.allocator.destroy(r);
    try r.init();
    defer r.deinit();
    const e: Engine = .{ .stream = &r.stream };
    var p = r.pass(2);
    const P = @TypeOf(p);
    const ds = [_]*mtp.Draft{ &r.drafts[0], &r.drafts[1] };
    const nexts = [_][]const u32{ &.{5}, &.{7} };
    const G = struct { ds: []const *mtp.Draft, nexts: []const []const u32, rows: []const u64, scores: bool };
    const group: pieces.Group(Ops, P, G) = .{ .o = .{ .e = &e, .tri = p.tri, .h = &r.h }, .p = &p, .group = .{ .ds = &ds, .nexts = &nexts, .rows = &.{ 0xf_0000_0000, 0xf_1000_0000 }, .scores = true }, .total = 2 };
    try group.run();
    try expectRouted(&headMatrices(r));
}
