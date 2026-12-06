//! CUDA DFlash2 per-stream KV ring entries, device scratch buffers, and FITQ dense Kit table planning.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");
const dfw = @import("dflash2_weights.zig");
const dfo = @import("dflash2_ops.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const fd = cuda.fitq_dense;

pub const max_streams = engine.max_slots;
pub const absorb_rows: usize = 256;

pub const Entry = struct {
    k: [dfw.layers_n]DeviceBuffer,
    v: [dfw.layers_n]DeviceBuffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [dfw.depth]u32 = @splat(0),
    count: usize = 0,

    pub fn init(d: *const cuda.Driver) !Entry {
        const bytes = dfw.ring_size * dfw.kv_width * 2;
        var e: Entry = .{ .k = undefined, .v = undefined };
        var made: usize = 0;
        errdefer for (0..made) |i| {
            e.k[i].free();
            e.v[i].free();
        };
        for (0..dfw.layers_n) |i| {
            e.k[i] = try DeviceBuffer.alloc(d, bytes);
            e.v[i] = DeviceBuffer.alloc(d, bytes) catch |err| {
                e.k[i].free();
                return err;
            };
            made += 1;
        }
        return e;
    }

    pub fn deinit(e: *Entry) void {
        for (0..dfw.layers_n) |i| {
            e.k[i].free();
            e.v[i].free();
        }
        e.* = undefined;
    }
};

pub const Scratch = struct {
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    ids: u64 = 0,
    pos0: u64 = 0,
    streams: u64 = 0,
    emb_tmp: u64 = 0,
    emb_bf16: u64 = 0,
    resid: u64 = 0,
    x: u64 = 0,
    xc: u64 = 0,
    dyn: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    kb: u64 = 0,
    vb: u64 = 0,
    part: u64 = 0,
    attn: u64 = 0,
    y: u64 = 0,
    yc: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    x_draft: u64 = 0,
    logits_exact: u64 = 0,
    hid: u64 = 0,
    tval: u64 = 0,
    tid: u64 = 0,
    tval_part: u64 = 0,
    tid_part: u64 = 0,
    seq: u64 = 0,
    fcx: u64 = 0,
    hctx: u64 = 0,
    ckv: u64 = 0,
    qmmf_part: u64 = 0,

    fn alloc(sc: *Scratch, gpa: std.mem.Allocator, d: *const cuda.Driver, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(d, @max(len, 256));
        errdefer b.free();
        try sc.buffers.append(gpa, b);
        return b.ptr;
    }

    fn maxPartBytes(lane: *const cuda.qmmf.Lane, max_m: usize, wt: cuda.qmmf.Weight) usize {
        var best = lane.partBytes(max_m, wt);
        if (max_m >= cuda.qmmf.fused_rows) {
            best = @max(best, lane.partBytes(cuda.qmmf.fused_rows - 1, wt));
        }
        return best;
    }

    fn qmmfPartBytes(lane: *const cuda.qmmf.Lane, w: *const dfw.Weights, batch: usize, drafts: usize) usize {
        if (w.is_fitq) return 0;
        var partial: usize = maxPartBytes(lane, absorb_rows, w.fc.bf16);
        partial = @max(partial, maxPartBytes(lane, drafts, w.hidden_proj.bf16));
        for (w.layers) |l| {
            partial = @max(partial, maxPartBytes(lane, absorb_rows, l.ctx_kv.bf16));
            for ([_]cuda.qmmf.Weight{ l.qkv.bf16, l.o.bf16, l.gu.bf16, l.down.bf16, l.attn_conv_proj.bf16, l.mlp_conv_proj.bf16 }) |wt| {
                partial = @max(partial, maxPartBytes(lane, batch, wt));
            }
        }
        return partial;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lane: *const cuda.qmmf.Lane, w: *const dfw.Weights, need_exact_logits: bool) !Scratch {
        var sc: Scratch = .{};
        errdefer sc.deinit(gpa);
        const batch = max_streams * dfw.block_size;
        const drafts = max_streams * dfw.depth;
        const partial = qmmfPartBytes(lane, w, batch, drafts);
        sc.ids = try sc.alloc(gpa, d, batch * 4);
        sc.pos0 = try sc.alloc(gpa, d, max_streams * 4);
        sc.streams = try sc.alloc(gpa, d, max_streams * @sizeOf(dfo.StreamDesc));
        sc.emb_tmp = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.emb_bf16 = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.resid = try sc.alloc(gpa, d, batch * dfw.hidden * 4);
        sc.x = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.xc = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.dyn = try sc.alloc(gpa, d, batch * dfw.dyn_width * 2);
        sc.qkv = try sc.alloc(gpa, d, batch * (dfw.query_width + 2 * dfw.kv_width) * 2);
        sc.q = try sc.alloc(gpa, d, batch * dfw.query_width * 2);
        sc.kb = try sc.alloc(gpa, d, batch * dfw.kv_width * 2);
        sc.vb = try sc.alloc(gpa, d, batch * dfw.kv_width * 2);
        sc.part = try sc.alloc(gpa, d, batch * dfw.q_heads * dfw.max_chunks * dfo.part_stride * 4);
        sc.attn = try sc.alloc(gpa, d, batch * dfw.query_width * 2);
        sc.y = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.yc = try sc.alloc(gpa, d, batch * dfw.hidden * 2);
        sc.gu = try sc.alloc(gpa, d, batch * 2 * dfw.intermediate * 2);
        sc.act = try sc.alloc(gpa, d, batch * dfw.intermediate * 2);
        sc.x_draft = try sc.alloc(gpa, d, drafts * dfw.hidden * 2);
        if (need_exact_logits) sc.logits_exact = try sc.alloc(gpa, d, drafts * dfw.valid_vocab * 2);
        sc.hid = try sc.alloc(gpa, d, drafts * dfw.rank * 2);
        sc.tval = try sc.alloc(gpa, d, drafts * dfw.top_k * 4);
        sc.tid = try sc.alloc(gpa, d, drafts * dfw.top_k * 4);
        sc.tval_part = try sc.alloc(gpa, d, drafts * dfo.topk_parts * dfw.top_k * 4);
        sc.tid_part = try sc.alloc(gpa, d, drafts * dfo.topk_parts * dfw.top_k * 4);
        sc.seq = try sc.alloc(gpa, d, batch * 4);
        sc.fcx = try sc.alloc(gpa, d, absorb_rows * dfw.hidden * 2);
        sc.hctx = try sc.alloc(gpa, d, absorb_rows * dfw.hidden * 2);
        sc.ckv = try sc.alloc(gpa, d, absorb_rows * 2 * dfw.kv_width * 2);
        if (partial > 0) sc.qmmf_part = try sc.alloc(gpa, d, partial);
        return sc;
    }

    pub fn deinit(sc: *Scratch, gpa: std.mem.Allocator) void {
        for (sc.buffers.items) |*b| b.free();
        sc.buffers.deinit(gpa);
        sc.* = undefined;
    }
};

pub const LayerTbls = struct {
    ctx_kv: ?usize = null,
    qkv: ?usize = null,
    o: ?usize = null,
    gu: ?usize = null,
    down: ?usize = null,
    attn_conv_proj: ?usize = null,
    mlp_conv_proj: ?usize = null,
};

pub const KitTables = struct {
    fc: ?usize = null,
    hidden_proj: ?usize = null,
    layers: [dfw.layers_n]LayerTbls = @splat(.{}),

    fn pushLin(gpa: std.mem.Allocator, calls: *std.ArrayList(fd.Call), lin: dfw.Linear, out: u64, max_r: u32) !?usize {
        return switch (lin) {
            .bf16 => null,
            .fitq => |fl| blk: {
                const idx = calls.items.len;
                try calls.append(gpa, try fl.toCall(out, max_r));
                break :blk idx;
            },
        };
    }

    pub fn build(gpa: std.mem.Allocator, d: *const cuda.Driver, fk: ?*const cuda.fitq.Kernels, weights: *const dfw.Weights, scratch: *const Scratch) !struct { kit: ?fd.Kit, tbls: KitTables } {
        var tbls: KitTables = .{};
        var calls: std.ArrayList(fd.Call) = .empty;
        defer calls.deinit(gpa);
        const cap: u32 = @intCast(@max(absorb_rows, max_streams * dfw.block_size));
        const batch_cap: u32 = @intCast(max_streams * dfw.block_size);
        const draft_cap: u32 = @intCast(max_streams * dfw.depth);
        if (weights.is_fitq) {
            tbls.fc = try pushLin(gpa, &calls, weights.fc, scratch.fcx, @intCast(absorb_rows));
            tbls.hidden_proj = try pushLin(gpa, &calls, weights.hidden_proj, scratch.hid, draft_cap);
            for (weights.layers, &tbls.layers) |l, *lt| {
                lt.ctx_kv = try pushLin(gpa, &calls, l.ctx_kv, scratch.ckv, @intCast(absorb_rows));
                lt.qkv = try pushLin(gpa, &calls, l.qkv, scratch.qkv, batch_cap);
                lt.o = try pushLin(gpa, &calls, l.o, scratch.y, batch_cap);
                lt.gu = try pushLin(gpa, &calls, l.gu, scratch.gu, batch_cap);
                lt.down = try pushLin(gpa, &calls, l.down, scratch.y, batch_cap);
                lt.attn_conv_proj = try pushLin(gpa, &calls, l.attn_conv_proj, scratch.dyn, batch_cap);
                lt.mlp_conv_proj = try pushLin(gpa, &calls, l.mlp_conv_proj, scratch.dyn, batch_cap);
            }
        }
        const kit: ?fd.Kit = if (calls.items.len > 0) try fd.Kit.init(gpa, d, fk.?, cap, calls.items) else null;
        return .{ .kit = kit, .tbls = tbls };
    }
};
