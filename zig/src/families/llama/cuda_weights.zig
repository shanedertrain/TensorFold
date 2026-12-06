//! Llama CUDA weights (FITQ 1.0 or BF16 safetensors).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dense = @import("cuda_dense");
const cfg = @import("config.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;
const fq = cuda.fitq;
const fqd = cuda.fitq_dense;
const Record = core.fitq.Record;

/// A dense projection on CUDA: exact BF16 lane weight or repacked FITQ 1.0 matrix.
pub const Dense = union(enum) {
    exact: Weight,
    coded: fqd.Mat,
};

/// Token embedding storage on CUDA: exact BF16 or FITQ int8row (u8 + fp16 per-row scale).
pub const Embed = union(enum) {
    exact: u64,
    int8row: struct { u8_ptr: u64, scale_ptr: u64 },
};

/// Wave-matched split-K decode plan for a single-launch FITQ group (exact int32 split-K sums, no wave stragglers).
pub const WavePlan = struct {
    segs: [fq.host.seg_tab]fq.Seg = undefined,
    vs: [fq.host.seg_tab]u64 = @splat(0),
    member_idx: [fq.host.seg_tab]u8 = @splat(0),
    nseg: u8 = 0,
    code: fq.Code = .t6,
    has_vsum: bool = false,
    max_rows: u32 = fq.host.decode_rows,
};

pub const Layer = struct {
    ln1: u64,
    ln2: u64,
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    gate: Dense,
    up: Dense,
    down: Dense,
    qkv_tab: ?usize = null,
    q_tab: ?usize = null,
    k_tab: ?usize = null,
    v_tab: ?usize = null,
    o_tab: ?usize = null,
    gu_tab: ?usize = null,
    gate_tab: ?usize = null,
    up_tab: ?usize = null,
    down_tab: ?usize = null,
    qkv_wave: ?WavePlan = null,
    o_wave: ?WavePlan = null,
    gu_wave: ?WavePlan = null,
    down_wave: ?WavePlan = null,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: cfg.Config,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    layers: []Layer = &.{},
    embed: Embed = .{ .exact = 0 },
    norm: u64 = 0,
    head: Dense = undefined,
    head_tab: ?usize = null,
    fitq_kit: ?fqd.Kit = null,
    fitq_target: ?core.fitq.Target = null,
    spread_scr: u64 = 0, // zeroed scratch for 64-slot multi-CTA SwiGLU+RHT(512) spread producer
    prompt_rows: u32 = dense.model.prompt_rows,

    pub fn deinit(w: *Weights) void {
        if (w.fitq_kit) |*kit| kit.deinit();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !DeviceBuffer {
        try w.buffers.ensureUnusedCapacity(w.gpa, 1);
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        w.buffers.appendAssumeCapacity(b);
        return b;
    }

    fn uploadBytes(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try w.alloc(d, bytes.len);
        if (bytes.len > 0) try b.upload(0, bytes);
        return b.ptr;
    }
};

fn admitCodedRecord(index: core.fitq.Index, r: *const Record, n: usize, k: usize) !void {
    if ((r.kind != .@"packed" and r.kind != .plain8) or r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return error.UnexpectedLlamaTensor;
    const code: fq.Code = switch (r.kind) {
        .plain8 => .plain8,
        else => fq.Code.parse(@tagName(r.code orelse return error.UnexpectedLlamaTensor)) orelse return error.UnexpectedLlamaTensor,
    };
    _ = try fq.layout(code, @intCast(n), @intCast(k));
    if (!std.math.isPowerOfTwo(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0) return error.UnexpectedLlamaTensor;
    if (r.rot_out != 0 and (!std.math.isPowerOfTwo(r.rot_out) or n % r.rot_out != 0)) return error.UnexpectedLlamaTensor;
    if (r.sign_in) |sn| {
        const sr = index.find(sn) orelse return error.UnexpectedLlamaTensor;
        if (sr.kind != .signs or sr.rank != 1 or sr.shape[0] != k) return error.UnexpectedLlamaTensor;
    }
}

fn admitDense(index: core.fitq.Index, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !void {
    var buf: [256]u8 = undefined;
    const r = index.find(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.UnexpectedLlamaTensor;
    if (r.kind == .exact) {
        if (r.dtype != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedLlamaTensor;
        return;
    }
    try admitCodedRecord(index, r, n, k);
}

fn admitNorm(index: core.fitq.Index, comptime fmt: []const u8, args: anytype, h: usize) !void {
    var buf: [256]u8 = undefined;
    const r = index.find(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.UnexpectedLlamaTensor;
    if (r.kind != .exact or r.dtype != .bf16 or r.rank != 1 or r.shape[0] != h) return error.UnexpectedLlamaTensor;
}

/// Pure host-side FITQ 1.0 schema admission for Llama checkpoints.
pub fn admitFitq(index: core.fitq.Index, c: cfg.Config) !void {
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const emb = index.find("model.embed_tokens.weight") orelse return error.UnexpectedLlamaTensor;
    if (emb.rank != 2 or emb.shape[0] != c.vocab or emb.shape[1] != h) return error.UnexpectedLlamaTensor;
    switch (emb.kind) {
        .exact => if (emb.dtype != .bf16) return error.UnexpectedLlamaTensor,
        .int8row => {},
        else => return error.UnexpectedLlamaTensor,
    }
    try admitNorm(index, "model.norm.weight", .{}, h);
    try admitDense(index, "lm_head.weight", .{}, c.vocab, h);
    for (0..c.layers) |i| {
        try admitNorm(index, "model.layers.{d}.input_layernorm.weight", .{i}, h);
        try admitNorm(index, "model.layers.{d}.post_attention_layernorm.weight", .{i}, h);
        try admitDense(index, "model.layers.{d}.self_attn.q_proj.weight", .{i}, qw, h);
        try admitDense(index, "model.layers.{d}.self_attn.k_proj.weight", .{i}, kvw, h);
        try admitDense(index, "model.layers.{d}.self_attn.v_proj.weight", .{i}, kvw, h);
        try admitDense(index, "model.layers.{d}.self_attn.o_proj.weight", .{i}, h, qw);
        try admitDense(index, "model.layers.{d}.mlp.gate_proj.weight", .{i}, m, h);
        try admitDense(index, "model.layers.{d}.mlp.up_proj.weight", .{i}, m, h);
        try admitDense(index, "model.layers.{d}.mlp.down_proj.weight", .{i}, h, m);
    }
}

/// Device weight bytes of a Llama checkpoint (FITQ file size or BF16 parameter bytes).
pub fn weightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const c = try cfg.Config.read(gpa, io, dir);
    if (try core.fitq.present(io, dir)) {
        var file = try core.fitq.File.open(gpa, io, dir, .{});
        defer file.close(io);
        try admitFitq(file.index, c);
        return file.base.map.memory.len - file.base.data;
    }
    return bf16Bytes(c);
}

/// Exact BF16 tensor byte count for a Llama config (embed, head, final norm, layers).
pub fn bf16Bytes(c: cfg.Config) u64 {
    const h: u64 = c.hidden;
    const qw: u64 = c.queryWidth();
    const kvw: u64 = c.kvWidth();
    const m: u64 = c.intermediate;
    const per_layer = 2 * h + (qw + 2 * kvw) * h + h * qw + 3 * m * h;
    return (2 * @as(u64, c.vocab) * h + h + @as(u64, c.layers) * per_layer) * 2;
}

const Loader = struct {
    gpa: std.mem.Allocator,
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    fk: ?*const fq.Kernels = null,
    stage: ?DeviceBuffer = null,
    ones: ?DeviceBuffer = null,
    signs: std.StringHashMapUnmanaged(u64) = .empty,

    fn deinit(l: *Loader) void {
        if (l.ones) |*b| b.free();
        if (l.stage) |*b| b.free();
        l.signs.deinit(l.gpa);
    }

    fn ensureOnes(l: *Loader, k: u32) !u64 {
        const need = fq.rowPitch(k);
        if (l.ones == null or l.ones.?.len < need) {
            if (l.ones) |*old| {
                try l.s.synchronize();
                old.free();
            }
            const b = try DeviceBuffer.alloc(l.d, @max(need, 256));
            try b.fill8(1, l.s.handle);
            l.ones = b;
        }
        return l.ones.?.ptr;
    }

    fn ensureStage(l: *Loader, len: usize) !*DeviceBuffer {
        if (l.stage == null or l.stage.?.len < len) {
            if (l.stage) |*old| old.free();
            l.stage = try DeviceBuffer.alloc(l.d, @max(len, 256));
        }
        return &l.stage.?;
    }

    fn packBf16(l: *Loader, bytes: []const u8, n: usize, k: usize) !Weight {
        const stg = try l.ensureStage(bytes.len);
        try stg.upload(0, bytes);
        const b = try l.w.alloc(l.d, cuda.modelopt.padded(n) * k * 2);
        try l.pack.bf16Lane(l.s, stg.ptr, b.ptr, n, k);
        try l.s.synchronize();
        return cuda.modelopt.bf16Weight(b.ptr, n, k);
    }

    fn signPtr(l: *Loader, file: *const core.fitq.File, name: []const u8) !u64 {
        if (l.signs.get(name)) |ptr| return ptr;
        const r = file.record(name) orelse return error.UnexpectedLlamaTensor;
        if (r.kind != .signs) return error.UnexpectedLlamaTensor;
        const ptr = try l.w.uploadBytes(l.d, r.parts.bits);
        try l.signs.put(l.gpa, name, ptr);
        return ptr;
    }

    fn fitqDense(l: *Loader, file: *const core.fitq.File, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Dense {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const r = file.record(name) orelse return error.UnexpectedLlamaTensor;
        if (r.kind == .exact) return .{ .exact = try l.packBf16(r.parts.data, n, k) };
        const code: fq.Code = if (r.kind == .plain8) .plain8 else fq.Code.parse(@tagName(r.code.?)).?;
        const src = if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
        const stg = try l.ensureStage(src.len);
        try stg.upload(0, src);
        const need = try fq.layout(code, @intCast(n), @intCast(k));
        const wb = try l.w.alloc(l.d, need);
        try l.fk.?.repack(l.s, code, stg.ptr, @intCast(n), @intCast(k), wb.ptr);
        try l.s.synchronize();
        const srow = try l.w.uploadBytes(l.d, r.parts.s_row);
        const osign: u64 = if (r.rot_out > 1) try l.w.uploadBytes(l.d, r.parts.out_signs) else 0;
        const isign: u64 = if (r.sign_in) |sn| try l.signPtr(file, sn) else 0;
        var mat: fq.Matrix = .{ .code = code, .n = @intCast(n), .k = @intCast(k), .w = wb.ptr, .srow = srow, .osign = osign, .unit = if (r.kind == .@"packed") r.unit else 1.0, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(@max(r.rot_out, 1)) };
        if (code.hasVsum()) {
            const vb = try l.w.alloc(l.d, fq.host.rows128(@intCast(n)) * 4);
            try fqd.rowSumsInto(l.s, l.fk.?, try l.ensureOnes(@intCast(k)), mat, vb.ptr);
            mat.vsum = vb.ptr;
        }
        return .{ .coded = .{ .m = mat, .isign = isign } };
    }

    fn fitqNorm(l: *Loader, file: *const core.fitq.File, comptime fmt: []const u8, args: anytype) !u64 {
        var buf: [256]u8 = undefined;
        const r = file.record(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.UnexpectedLlamaTensor;
        return l.w.uploadBytes(l.d, r.parts.data);
    }

    fn ckDense(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Dense {
        var buf: [256]u8 = undefined;
        const t = try ck.expect(try std.fmt.bufPrint(&buf, fmt, args), .bf16, &.{ n, k });
        return .{ .exact = try l.packBf16(t.bytes, n, k) };
    }

    fn ckNorm(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, h: usize) !u64 {
        var buf: [256]u8 = undefined;
        const t = try ck.expect(try std.fmt.bufPrint(&buf, fmt, args), .bf16, &.{h});
        return l.w.uploadBytes(l.d, t.bytes);
    }
};

/// Choose an exact wave-filling K-split count (1..8) for `blocks` 128-row blocks on `slots = 2 * sms` decode slots.
pub fn bestWaveSplit(blocks: u32, kt: u32, sms: u32) ?u32 {
    return fq.host.bestWaveSplit(blocks, kt, 2 * sms);
}

fn makeWavePlan(kit: *const fqd.Kit, tab: ?usize, sms: u32) ?WavePlan {
    const t = kit.at(tab orelse return null);
    if (t.count != 1) return null;
    const l = t.l[0];
    if (l.nseg == 0 or l.nseg > fq.host.seg_tab) return null;
    const base = kit.tabs.items[l.tab][0..l.nseg];
    const f = bestWaveSplit(l.blocks, @intCast(base[0].kt), sms) orelse return null;
    // Wide projections (> 1 block/SM, e.g. gate|up 344 blocks) contend on atomics at >4 rows; cap wave split at 4.
    var wp: WavePlan = .{ .nseg = @intCast(l.nseg), .code = l.code, .member_idx = l.member_idx, .max_rows = if (l.blocks > sms) 4 else fq.host.decode_rows };
    @memcpy(wp.segs[0..l.nseg], base);
    _ = fq.plan(wp.segs[0..l.nseg], sms, f);
    if (l.vs) |vs| {
        wp.vs = vs;
        wp.has_vsum = true;
    }
    return wp;
}

/// Build coalesced FITQ dense Calls for `w`: [Q,K,V], O, [gate,up], down per layer, and capped lm_head.
pub fn buildCalls(gpa: std.mem.Allocator, calls: *std.ArrayList(fqd.Call), w: *Weights) !void {
    const c = w.config;
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    if (w.head == .coded) {
        var hc = try fqd.Call.of(w.head.coded, 0, @intCast(c.vocab));
        hc.max_rows = dense.model.round_rows;
        w.head_tab = calls.items.len;
        try calls.append(gpa, hc);
    }
    for (w.layers) |*ly| {
        if (ly.q == .coded and ly.k == .coded and ly.v == .coded) {
            var qkv: fqd.Call = .{};
            try qkv.add(ly.q.coded, 0, @intCast(qw));
            try qkv.add(ly.k.coded, 0, @intCast(kvw));
            try qkv.add(ly.v.coded, 0, @intCast(kvw));
            ly.qkv_tab = calls.items.len;
            try calls.append(gpa, qkv);
        } else {
            if (ly.q == .coded) {
                ly.q_tab = calls.items.len;
                try calls.append(gpa, try fqd.Call.of(ly.q.coded, 0, @intCast(qw)));
            }
            if (ly.k == .coded) {
                ly.k_tab = calls.items.len;
                try calls.append(gpa, try fqd.Call.of(ly.k.coded, 0, @intCast(kvw)));
            }
            if (ly.v == .coded) {
                ly.v_tab = calls.items.len;
                try calls.append(gpa, try fqd.Call.of(ly.v.coded, 0, @intCast(kvw)));
            }
        }
        if (ly.o == .coded) {
            ly.o_tab = calls.items.len;
            try calls.append(gpa, try fqd.Call.of(ly.o.coded, 0, @intCast(h)));
        }
        if (ly.gate == .coded and ly.up == .coded) {
            var gu: fqd.Call = .{};
            try gu.add(ly.gate.coded, 0, @intCast(m));
            try gu.add(ly.up.coded, 0, @intCast(m));
            ly.gu_tab = calls.items.len;
            try calls.append(gpa, gu);
        } else {
            if (ly.gate == .coded) {
                ly.gate_tab = calls.items.len;
                try calls.append(gpa, try fqd.Call.of(ly.gate.coded, 0, @intCast(m)));
            }
            if (ly.up == .coded) {
                ly.up_tab = calls.items.len;
                try calls.append(gpa, try fqd.Call.of(ly.up.coded, 0, @intCast(m)));
            }
        }
        if (ly.down == .coded) {
            ly.down_tab = calls.items.len;
            try calls.append(gpa, try fqd.Call.of(ly.down.coded, 0, @intCast(h)));
        }
    }
}

/// Load a Llama checkpoint (model.fitq or BF16 safetensors) into device buffers.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    const c = try cfg.Config.read(gpa, io, dir);
    var pack = try cuda.modelopt.Packer.load(d);
    defer pack.unload();
    var w: Weights = .{ .gpa = gpa, .config = c };
    errdefer w.deinit();
    w.layers = try gpa.alloc(Layer, c.layers);
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    if (try core.fitq.present(io, dir)) {
        var file = try core.fitq.File.open(gpa, io, dir, .{});
        defer file.close(io);
        try admitFitq(file.index, c);
        w.fitq_target = file.target;
        var fk = try fq.Kernels.load(d);
        defer fk.unload();
        var l: Loader = .{ .gpa = gpa, .w = &w, .d = d, .s = s, .pack = &pack, .fk = &fk };
        defer l.deinit();
        const emb = file.record("model.embed_tokens.weight").?;
        w.embed = switch (emb.kind) {
            .exact => .{ .exact = try w.uploadBytes(d, emb.parts.data) },
            .int8row => .{ .int8row = .{ .u8_ptr = try w.uploadBytes(d, emb.parts.u8), .scale_ptr = try w.uploadBytes(d, emb.parts.scale) } },
            else => return error.UnexpectedLlamaTensor,
        };
        w.norm = try l.fitqNorm(&file, "model.norm.weight", .{});
        w.head = try l.fitqDense(&file, "lm_head.weight", .{}, c.vocab, h);
        for (w.layers, 0..) |*ly, i| {
            ly.* = .{
                .ln1 = try l.fitqNorm(&file, "model.layers.{d}.input_layernorm.weight", .{i}),
                .ln2 = try l.fitqNorm(&file, "model.layers.{d}.post_attention_layernorm.weight", .{i}),
                .q = try l.fitqDense(&file, "model.layers.{d}.self_attn.q_proj.weight", .{i}, qw, h),
                .k = try l.fitqDense(&file, "model.layers.{d}.self_attn.k_proj.weight", .{i}, kvw, h),
                .v = try l.fitqDense(&file, "model.layers.{d}.self_attn.v_proj.weight", .{i}, kvw, h),
                .o = try l.fitqDense(&file, "model.layers.{d}.self_attn.o_proj.weight", .{i}, h, qw),
                .gate = try l.fitqDense(&file, "model.layers.{d}.mlp.gate_proj.weight", .{i}, m, h),
                .up = try l.fitqDense(&file, "model.layers.{d}.mlp.up_proj.weight", .{i}, m, h),
                .down = try l.fitqDense(&file, "model.layers.{d}.mlp.down_proj.weight", .{i}, h, m),
            };
        }
        try s.synchronize();
        var calls: std.ArrayList(fqd.Call) = .empty;
        defer calls.deinit(gpa);
        try buildCalls(gpa, &calls, &w);
        if (calls.items.len > 0) {
            w.fitq_kit = try fqd.Kit.init(gpa, d, &fk, w.prompt_rows, calls.items);
            const kit = &w.fitq_kit.?;
            for (w.layers) |*ly| {
                ly.qkv_wave = makeWavePlan(kit, ly.qkv_tab, fk.sms);
                ly.o_wave = makeWavePlan(kit, ly.o_tab, fk.sms);
                ly.gu_wave = makeWavePlan(kit, ly.gu_tab, fk.sms);
                ly.down_wave = makeWavePlan(kit, ly.down_tab, fk.sms);
            }
            const scr = try w.alloc(d, fq.host.decode_rows * 128 * 4);
            try scr.fill8(0, s.handle);
            try s.synchronize();
            w.spread_scr = scr.ptr;
        }
        return w;
    }
    if (c.weights != .bf16) return error.UnsupportedLlamaPrecision;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var l: Loader = .{ .gpa = gpa, .w = &w, .d = d, .s = s, .pack = &pack };
    defer l.deinit();
    const emb = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, h });
    w.embed = .{ .exact = try w.uploadBytes(d, emb.bytes) };
    w.norm = try l.ckNorm(&ck, "model.norm.weight", .{}, h);
    w.head = try l.ckDense(&ck, "lm_head.weight", .{}, c.vocab, h);
    for (w.layers, 0..) |*ly, i| {
        ly.* = .{
            .ln1 = try l.ckNorm(&ck, "model.layers.{d}.input_layernorm.weight", .{i}, h),
            .ln2 = try l.ckNorm(&ck, "model.layers.{d}.post_attention_layernorm.weight", .{i}, h),
            .q = try l.ckDense(&ck, "model.layers.{d}.self_attn.q_proj.weight", .{i}, qw, h),
            .k = try l.ckDense(&ck, "model.layers.{d}.self_attn.k_proj.weight", .{i}, kvw, h),
            .v = try l.ckDense(&ck, "model.layers.{d}.self_attn.v_proj.weight", .{i}, kvw, h),
            .o = try l.ckDense(&ck, "model.layers.{d}.self_attn.o_proj.weight", .{i}, h, qw),
            .gate = try l.ckDense(&ck, "model.layers.{d}.mlp.gate_proj.weight", .{i}, m, h),
            .up = try l.ckDense(&ck, "model.layers.{d}.mlp.up_proj.weight", .{i}, m, h),
            .down = try l.ckDense(&ck, "model.layers.{d}.mlp.down_proj.weight", .{i}, h, m),
        };
    }
    if (ck.unused() != 0) return error.UnexpectedLlamaTensor;
    return w;
}

fn testConfig() cfg.Config {
    const q = cfg.qualified[0];
    return .{ .hidden = q.hidden, .intermediate = q.intermediate, .layers = q.layers, .heads = q.heads, .kv_heads = q.kv_heads, .vocab = q.vocab, .eps = 1e-6, .theta = q.theta, .context = q.context };
}

fn addRec(a: std.mem.Allocator, list: *std.ArrayList(Record), comptime fmt: []const u8, args: anytype, r: Record) !void {
    var rec = r;
    rec.name = try std.fmt.allocPrint(a, fmt, args);
    try list.append(a, rec);
}

fn buildIndex(a: std.mem.Allocator, c: cfg.Config) ![]Record {
    var list: std.ArrayList(Record) = .empty;
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const exact1 = struct {
        fn f(n: usize, layer: i32) Record {
            return .{ .name = "", .kind = .exact, .dtype = .bf16, .layer = layer, .role = "norm", .rank = 1, .shape = .{ n, 1, 1, 1, 1 } };
        }
    }.f;
    const coded = struct {
        fn f(code: core.fitq.Code, layer: i32, role: []const u8, n: usize, k: usize, rot_in: usize, sn: ?[]const u8) Record {
            return .{ .name = "", .kind = .@"packed", .code = code, .layer = layer, .role = role, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .rot_in = rot_in, .sign_in = sn };
        }
    }.f;
    try addRec(a, &list, "model.embed_tokens.weight", .{}, .{ .name = "", .kind = .int8row, .layer = -1, .role = "embedding", .rank = 2, .shape = .{ c.vocab, h, 1, 1, 1 } });
    try addRec(a, &list, "model.norm.weight", .{}, exact1(h, -1));
    try addRec(a, &list, "lm_head.weight", .{}, .{ .name = "", .kind = .plain8, .layer = -1, .role = "head", .rank = 2, .shape = .{ c.vocab, h, 1, 1, 1 }, .rot_in = 1 });
    const codes = [_]core.fitq.Code{ .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6 };
    for (0..c.layers) |i| {
        const li: i32 = @intCast(i);
        const sn_in = try std.fmt.allocPrint(a, "L{d}.in.h", .{i});
        try addRec(a, &list, "{s}", .{sn_in}, .{ .name = "", .kind = .signs, .layer = li, .role = "signs", .rank = 1, .shape = .{ h, 1, 1, 1, 1 }, .n = h, .block = 256 });
        try addRec(a, &list, "model.layers.{d}.input_layernorm.weight", .{i}, exact1(h, li));
        try addRec(a, &list, "model.layers.{d}.post_attention_layernorm.weight", .{i}, exact1(h, li));
        const cd = codes[i % codes.len];
        try addRec(a, &list, "model.layers.{d}.self_attn.q_proj.weight", .{i}, coded(cd, li, "attn", qw, h, 256, sn_in));
        try addRec(a, &list, "model.layers.{d}.self_attn.k_proj.weight", .{i}, coded(cd, li, "attn", kvw, h, 256, sn_in));
        try addRec(a, &list, "model.layers.{d}.self_attn.v_proj.weight", .{i}, coded(cd, li, "attn", kvw, h, 256, sn_in));
        try addRec(a, &list, "model.layers.{d}.self_attn.o_proj.weight", .{i}, coded(cd, li, "attn", h, qw, 256, null));
        try addRec(a, &list, "model.layers.{d}.mlp.gate_proj.weight", .{i}, coded(cd, li, "mlp", m, h, 256, sn_in));
        try addRec(a, &list, "model.layers.{d}.mlp.up_proj.weight", .{i}, coded(cd, li, "mlp", m, h, 256, sn_in));
        try addRec(a, &list, "model.layers.{d}.mlp.down_proj.weight", .{i}, coded(cd, li, "mlp", h, m, 256, null));
    }
    std.mem.sort(Record, list.items, {}, struct {
        fn lt(_: void, x: Record, y: Record) bool {
            return std.mem.order(u8, x.name, y.name) == .lt;
        }
    }.lt);
    return list.toOwnedSlice(a);
}

test "Llama FITQ 1.0 host admission accepts all 52 Nanbeige4.3-33B layers and catches planted faults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = testConfig();
    const recs = try buildIndex(a, c);
    const idx: core.fitq.Index = .{ .records = recs };
    try admitFitq(idx, c);
    for (recs) |*r| if (std.mem.eql(u8, r.name, "model.layers.0.self_attn.q_proj.weight")) {
        r.rot_in = 192;
        try std.testing.expectError(error.UnexpectedLlamaTensor, admitFitq(idx, c));
        r.rot_in = 256;
        r.shape[0] = 64;
        try std.testing.expectError(error.UnexpectedLlamaTensor, admitFitq(idx, c));
        r.shape[0] = c.queryWidth();
        const saved = r.sign_in;
        r.sign_in = "missing.sign";
        try std.testing.expectError(error.UnexpectedLlamaTensor, admitFitq(idx, c));
        r.sign_in = saved;
    };
    const short_idx: core.fitq.Index = .{ .records = recs[0 .. recs.len - 1] };
    try std.testing.expectError(error.UnexpectedLlamaTensor, admitFitq(short_idx, c));
}

test "Llama FITQ buildCalls coalesces QKV and gate/up and caps lm_head max_rows" {
    const t = std.testing;
    const c = testConfig();
    const mk = struct {
        fn f(code: fq.Code, n: usize, k: usize, rot_in: u32, isign: u64, w: u64) Dense {
            return .{ .coded = .{ .m = .{ .code = code, .w = w, .n = @intCast(n), .k = @intCast(k), .srow = 0x100, .rot_in = rot_in, .unit = 1.0 }, .isign = isign } };
        }
    }.f;
    var layers = [_]Layer{.{
        .ln1 = 0x10,
        .ln2 = 0x20,
        .q = mk(.t6, c.queryWidth(), c.hidden, 1024, 0x400, 0x1000),
        .k = mk(.t6, c.kvWidth(), c.hidden, 1024, 0x400, 0x2000),
        .v = mk(.t6, c.kvWidth(), c.hidden, 1024, 0x400, 0x3000),
        .o = mk(.t6, c.hidden, c.queryWidth(), 1024, 0x500, 0x4000),
        .gate = mk(.t4, c.intermediate, c.hidden, 1024, 0x600, 0x5000),
        .up = mk(.t4, c.intermediate, c.hidden, 1024, 0x600, 0x6000),
        .down = mk(.t4, c.hidden, c.intermediate, 512, 0x700, 0x7000),
    }};
    var w: Weights = .{ .gpa = t.allocator, .config = c, .layers = &layers, .head = mk(.plain8, c.vocab, c.hidden, 1024, 0x800, 0x8000) };
    var calls: std.ArrayList(fqd.Call) = .empty;
    defer calls.deinit(t.allocator);
    try buildCalls(t.allocator, &calls, &w);
    try t.expectEqual(@as(usize, 5), calls.items.len); // head + qkv + o + gu + down
    try t.expectEqual(@as(?usize, 0), w.head_tab);
    try t.expectEqual(@as(u32, dense.model.round_rows), calls.items[0].max_rows);
    try t.expectEqual(@as(?usize, 1), layers[0].qkv_tab);
    try t.expectEqual(@as(usize, 3), calls.items[1].n);
    try t.expectEqual(@as(?usize, 2), layers[0].o_tab);
    try t.expectEqual(@as(?usize, 3), layers[0].gu_tab);
    try t.expectEqual(@as(usize, 2), calls.items[3].n);
    try t.expectEqual(@as(?usize, 4), layers[0].down_tab);
    var order: [fqd.most]usize = undefined;
    var sp: [fqd.most]fqd.Span = undefined;
    try t.expectEqual(@as(usize, 1), fqd.spans(calls.items[1], &order, &sp));
    try t.expectEqual(@as(usize, 1), fqd.spans(calls.items[3], &order, &sp));
    try t.expectEqual(@as(?u32, 2), bestWaveSplit(72, 112, 74)); // QKV: 144/148 slots (97.3%)
    try t.expectEqual(@as(?u32, 2), bestWaveSplit(56, 112, 74)); // o_proj: 112/148 slots (1 wave)
    try t.expectEqual(@as(?u32, 3), bestWaveSplit(344, 112, 74)); // gate|up: 1032/1036 slots (99.6%)
    try t.expectEqual(@as(?u32, 5), bestWaveSplit(56, 344, 74)); // down_proj: 280/296 slots (94.6%)
}
