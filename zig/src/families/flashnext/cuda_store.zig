//! The checkpoint's weights by name for the CUDA loaders: safetensors shards through the index, or one FITQ file.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");

const Tensor = core.safetensors.Tensor;
const Record = core.fitq.Record;

const Held = struct { rel: []u8, file: Shard };

/// MADV_WILLNEED over `bytes` one 128 KiB readahead window a call: one call over a whole tensor reads its first window.
fn prefetch(bytes: []const u8) void {
    if (@import("builtin").os.tag != .linux or bytes.len == 0) return;
    const page = std.heap.pageSize();
    const step = 128 << 10;
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
    var at = lo;
    while (at < hi) : (at += step) _ = std.os.linux.madvise(@ptrFromInt(at), @min(step, hi - at), std.os.linux.MADV.WILLNEED);
}

/// One mapped shard: core.safetensors.File.
const Shard = struct {
    f: core.safetensors.File,
    io: std.Io,

    fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Shard {
        return .{ .f = try core.safetensors.File.open(gpa, io, path), .io = io };
    }

    fn close(self: *Shard) void {
        // A shard may mix loaded tensors with the n-gram table still read at runtime.
        if (!runtimePages(self.f.names.keys())) self.f.release(std.heap.page_allocator); // no keep list: scratch unused
        self.f.close(self.io);
    }

    fn get(self: *const Shard, name: []const u8) ?Tensor {
        return self.f.get(name);
    }
};

/// A name of the n-gram table, which the engine reads from its mapping while serving.
pub fn tableName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null;
}

fn runtimePages(names: []const []const u8) bool {
    for (names) |name| if (tableName(name)) return true;
    return false;
}

/// Where the names live: the safetensors index (shards opened on demand) or a FITQ folder's one mapped file.
pub const Names = union(enum) {
    index: std.json.Parsed(std.json.Value),
    fitq: core.Checkpoint,
};

/// A mapped FITQ file as a reader of its records sees it: the records, the open file, its mapping (file offset 0).
pub const FitqView = struct { index: core.fitq.Index, file: std.Io.File, memory: []const u8 };

pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    names: Names,
    rel: []u8 = &.{},
    file: ?Shard = null,
    held: std.ArrayList(Held) = .empty, // as many shards as one layer's borrowed planes span (no fixed cap)
    /// Pinned upload staging for this store's loaders, grown on demand; freed by dropStaging or deinit.
    staging: ?cuda.HostBuffer = null,
    /// Shards a load already opened, kept open until it ends (loaded or deinit): reopening one parses its header again.
    released: std.ArrayList(Held) = .empty,
    norm_offset: f32 = 0,
    /// Where a FITQ refusal (missing record, wrong kind or shape) is written instead of the log.
    why: ?*core.fitq.Why = null,
    /// A FITQ load that leaves the file in the page cache (the next process to read it finds it in memory): set before
    keep_cache: bool = false,

    /// `dir`'s weights: model.fitq if present (all FITQ checks run here), else the safetensors index; partials refused.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Store {
        return openWhy(gpa, io, dir, null);
    }

    /// `open` with a FITQ refusal's field and reason written to `why` instead of the log.
    pub fn openWhy(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: ?*core.fitq.Why) !Store {
        if (try core.fitq.present(io, dir)) return .{ .gpa = gpa, .io = io, .dir = dir, .names = .{ .fitq = try core.Checkpoint.openModelWhy(gpa, io, dir, &.{}, why) }, .why = why };
        return openIndex(gpa, io, dir);
    }

    /// A layer check's weights: as open, except that a FITQ layer-set file opens (layerSet names its layers).
    pub fn openLayerCheck(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: ?*core.fitq.Why) !Store {
        if (try core.fitq.present(io, dir)) return .{ .gpa = gpa, .io = io, .dir = dir, .names = .{ .fitq = try core.Checkpoint.openLayerCheck(gpa, io, dir, why) }, .why = why };
        return openIndex(gpa, io, dir);
    }

    fn openIndex(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Store {
        const index = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
        defer gpa.free(index);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index, gpa, .limited(1 << 26));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        errdefer parsed.deinit();
        _ = try core.safetensors.index.weightMap(parsed.value);
        return .{ .gpa = gpa, .io = io, .dir = dir, .names = .{ .index = parsed } };
    }

    /// Whether the folder's weights are one FITQ file.
    pub fn fitq(self: *const Store) bool {
        return self.names == .fitq;
    }

    /// A FITQ layer-set file's decoder layers (openLayerCheck alone opens one); null: every layer is there.
    pub fn layerSet(self: *const Store) ?core.fitq.Partial {
        return switch (self.names) {
            .fitq => |*ck| ck.partial,
            .index => null,
        };
    }

    /// The FITQ file's identity a FITQ drafter names (core.fitq.pairDrafter; null: safetensors).
    pub fn target(self: *const Store) ?core.fitq.Target {
        return switch (self.names) {
            .fitq => |*ck| ck.target,
            .index => null,
        };
    }

    /// The FITQ file as its readers see it (null for safetensors): the n-gram table borrows it for the store's life.
    pub fn fitqView(self: *const Store) ?FitqView {
        return switch (self.names) {
            .fitq => |*ck| .{ .index = ck.records.?, .file = ck.files.items[0].file, .memory = ck.files.items[0].map.memory },
            .index => null,
        };
    }

    /// The FITQ file's index (its records and the ones its reader skipped); called only once `fitq()` holds.
    pub fn fitqIndex(self: *const Store) core.fitq.Index {
        return self.names.fitq.records.?;
    }

    /// The safetensors weight map; a FITQ folder has none.
    pub fn weightMap(self: *const Store) !std.json.ObjectMap {
        return switch (self.names) {
            .index => |p| (p.value.object.get("weight_map") orelse return error.MissingTensor).object,
            .fitq => error.UnsupportedQuantization,
        };
    }

    /// exllamav3's file holding the MTP head's final mixer outside the index (another pack lists it in its shards).
    pub const mixer_patch = "mtp_hyper_connection_mixer_patch.safetensors";

    /// The mixer patch's tensors added to the weight map (listed names keep their shard); false: no patch, or FITQ.
    pub fn addMixerPatch(self: *Store) !bool {
        const p = switch (self.names) {
            .index => |*p| p,
            .fitq => return false,
        };
        const path = try std.fs.path.join(self.gpa, &.{ self.dir, mixer_patch });
        defer self.gpa.free(path);
        var meta = core.safetensors.Metadata.read(self.gpa, self.io, path) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        defer meta.deinit();
        const wm = &(p.value.object.getPtr("weight_map") orelse return error.MissingTensor).object;
        const a = p.arena.allocator();
        var it = meta.names.iterator();
        while (it.next()) |e| {
            if (wm.contains(e.key_ptr.*)) continue;
            try wm.put(a, try a.dupe(u8, e.key_ptr.*), .{ .string = mixer_patch });
        }
        return true;
    }

    /// `err`, its reason written to `why` when set (a test or a layer check reads it), else logged.
    pub fn refuse(self: *const Store, err: anyerror, comptime fmt: []const u8, args: anytype) anyerror {
        if (self.why) |w| {
            w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |t| t.len else |_| 0;
        } else std.log.err("flashnext: " ++ fmt, args);
        return err;
    }

    /// Infer one checkpoint-wide convention from every decoder HC norm (a layer set's own), never the final mixer's.
    pub fn detectNorms(self: *Store) !void {
        var means: [wt.layers_n]f64 = undefined;
        var buf: [160]u8 = undefined;
        var n: usize = 0;
        for (0..wt.layers_n) |i| {
            if (self.layerSet()) |p| if (!p.has(i)) continue;
            const name = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{i});
            const values = try wt.asF32(self.gpa, try self.tensor(name));
            defer self.gpa.free(values);
            if (values.len != wt.wide) return error.UnexpectedTensor;
            var sum: f64 = 0;
            for (values) |v| {
                if (!std.math.isFinite(v)) return error.InvalidNormConvention;
                sum += v;
            }
            means[n] = sum / @as(f64, @floatFromInt(values.len));
            n += 1;
        }
        self.norm_offset = try @import("cuda_norms.zig").offset(means[0..n]);
    }

    pub fn normScale(self: *const Store, gpa: std.mem.Allocator, t: Tensor) ![]f32 {
        const values = try wt.asF32(gpa, t);
        errdefer gpa.free(values);
        for (values) |*v| {
            if (!std.math.isFinite(v.*)) return error.InvalidNormConvention;
            v.* += self.norm_offset;
        }
        return values;
    }

    pub fn deinit(self: *Store) void {
        self.dropStaging();
        self.release();
        self.held.deinit(self.gpa);
        self.closeReleased();
        self.released.deinit(self.gpa);
        self.closeFile();
        switch (self.names) {
            .index => |*p| p.deinit(),
            .fitq => |*ck| ck.close(),
        }
    }

    /// `len` bytes of the store's pinned staging, grown (reallocated) when a larger request comes.
    pub fn pinned(self: *Store, d: *const cuda.Driver, len: usize) ![]align(16) u8 {
        if (self.staging) |p| if (p.d == d and p.bytes.len >= len) return p.bytes[0..len];
        self.dropStaging();
        self.staging = try cuda.HostBuffer.alloc(d, len);
        return self.staging.?.bytes[0..len];
    }

    /// Frees the pinned staging, if any (a loader calls it once its layers are on the device).
    pub fn dropStaging(self: *Store) void {
        if (self.staging) |*p| p.free();
        self.staging = null;
    }

    /// A finished load: the pinned staging freed, borrowed planes released, every open shard closed.
    pub fn loaded(self: *Store) void {
        self.dropStaging();
        self.release();
        self.closeReleased();
        self.closeFile();
    }

    /// Borrowers expire here; shards stay open, pages dropped, until the load ends; a FITQ file stays mapped (n-gram).
    pub fn release(self: *Store) void {
        if (self.names == .fitq) return self.releaseFitq();
        for (self.held.items) |h| {
            // the borrowers' pages leave this process (their bytes are copied), except the n-gram table's (Shard.close)
            if (!runtimePages(h.file.f.names.keys())) h.file.f.release(self.gpa);
            self.released.append(self.gpa, h) catch {
                var kept = h.file;
                kept.close();
                self.gpa.free(h.rel);
            };
        }
        self.held.clearRetainingCapacity();
    }

    fn releaseFitq(self: *Store) void {
        const ck = &self.names.fitq;
        const f = &ck.files.items[0];
        var keep: std.ArrayList([]const u8) = .empty;
        defer keep.deinit(self.gpa);
        for (ck.records.?.records) |*r| if (tableName(r.name)) {
            const e = f.names.get(r.name) orelse continue;
            keep.append(self.gpa, f.map.memory[f.data + e.begin .. f.data + e.end]) catch return; // no list: pages stay
        };
        ck.releaseExceptCache(keep.items, !self.keep_cache);
    }

    fn closeReleased(self: *Store) void {
        for (self.released.items) |*h| {
            h.file.close();
            self.gpa.free(h.rel);
        }
        self.released.clearRetainingCapacity();
    }

    /// The held shards as core.direct_gather reads them: each one's path and mapping.
    pub fn sources(self: *const Store, out: []core.direct_gather.Source) ![]core.direct_gather.Source {
        if (self.held.items.len > out.len) return error.TooManySources;
        for (self.held.items, out[0..self.held.items.len]) |h, *o| o.* = .{ .path = h.file.f.path, .memory = h.file.f.map.memory };
        return out[0..self.held.items.len];
    }

    /// hold, the tensor's pages read ahead: only for a reader that copies all of it (the one-GPU threaded loader).
    pub fn holdAhead(self: *Store, requested: []const u8) !Tensor {
        const t = try self.hold(requested);
        prefetch(t.bytes);
        return t;
    }

    pub fn hold(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        if (self.names == .fitq) return self.exact(key);
        const file = try self.shard(key);
        for (self.held.items) |*h| {
            if (std.mem.eql(u8, h.rel, file)) return h.file.get(key) orelse return error.MissingTensor;
        }
        try self.held.ensureUnusedCapacity(self.gpa, 1);
        for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) {
                self.held.appendAssumeCapacity(cached);
                _ = self.released.swapRemove(i);
                return self.held.items[self.held.items.len - 1].file.get(key) orelse return error.MissingTensor;
            }
        }
        self.held.appendAssumeCapacity(try self.openShard(file));
        return self.held.items[self.held.items.len - 1].file.get(key) orelse {
            std.debug.print("absent {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    /// A FITQ `exact` record as the tensor safetensors would hold; any other kind is refused, naming it.
    fn exact(self: *Store, key: []const u8) !Tensor {
        const ck = &self.names.fitq;
        const r = ck.records.?.find(key).?;
        if (r.kind != .exact) return self.refuse(error.NotATensor, "{s} is a FITQ {t} record, not a tensor", .{ key, r.kind });
        return ck.get(key);
    }

    /// The FITQ record named `requested` (any kind; the same aliases as tensor); a safetensors folder has none.
    pub fn record(self: *Store, requested: []const u8) !Record {
        if (self.names != .fitq) return self.refuse(error.NotFitq, "{s}: the folder is not FITQ", .{requested});
        var mapped: [512]u8 = undefined;
        return self.names.fitq.record(try self.resolveKey(requested, &mapped));
    }

    /// A record of `kind` and `shape`, or an error naming what the file holds instead.
    pub fn want(self: *Store, requested: []const u8, kind: core.fitq.Kind, shape: []const usize) !Record {
        return wantOf(self, requested, kind, shape);
    }

    pub fn closeFile(self: *Store) void {
        if (self.file) |*f| f.close();
        self.file = null;
        if (self.rel.len != 0) self.gpa.free(self.rel);
        self.rel = &.{};
    }

    fn contains(self: *const Store, name: []const u8) bool {
        return switch (self.names) {
            .index => |p| if (p.value.object.get("weight_map")) |wm| wm.object.contains(name) else false,
            .fitq => |*ck| ck.has(name),
        };
    }

    pub fn resolveKey(self: *const Store, requested: []const u8, buf: []u8) ![]const u8 {
        if (self.names == .fitq) return fitqKey(self, requested, buf);
        return (try self.lookup(requested, buf)) orelse error.MissingTensor;
    }

    fn lookup(self: *const Store, requested: []const u8, buf: []u8) !?[]const u8 {
        return storedName(self, requested, buf);
    }

    fn shard(self: *Store, key: []const u8) ![]const u8 {
        const wm = try self.weightMap();
        const v = wm.get(key) orelse {
            std.debug.print("missing {s}\n", .{key});
            return error.MissingTensor;
        };
        return v.string;
    }

    /// `file` (relative to the checkpoint) opened, its header parsed, with its own copy of the name.
    fn openShard(self: *Store, file: []const u8) !Held {
        const rel = try self.gpa.dupe(u8, file);
        errdefer self.gpa.free(rel);
        const path = try std.fs.path.join(self.gpa, &.{ self.dir, file });
        defer self.gpa.free(path);
        return .{ .rel = rel, .file = try Shard.load(self.gpa, self.io, path) };
    }

    /// Switches shards through `released`: the next one taken from there or opened, the current one parked there.
    fn use(self: *Store, key: []const u8) !void {
        const file = try self.shard(key);
        if (self.file != null and std.mem.eql(u8, file, self.rel)) return;
        try self.released.ensureUnusedCapacity(self.gpa, 1);
        const next: Held = for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) break self.released.swapRemove(i);
        } else try self.openShard(file);
        if (self.file) |*f| {
            // its pages dropped as close drops them: the n-gram table's stay
            if (!runtimePages(f.f.names.keys())) f.f.release(self.gpa);
            self.released.appendAssumeCapacity(.{ .rel = self.rel, .file = f.* });
        }
        self.rel = next.rel;
        self.file = next.file;
    }

    pub fn tensor(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        if (self.names == .fitq) return self.exact(key);
        try self.use(key);
        return self.file.?.get(key) orelse {
            std.debug.print("absent {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    /// Check the exact or compatibility name without mapping its shard.
    pub fn has(self: *const Store, requested: []const u8) bool {
        var mapped: [512]u8 = undefined;
        return (self.lookup(requested, &mapped) catch null) != null;
    }

    /// Checkpoint-reader adapter: the borrowed tensor stays mapped until release().
    pub fn get(self: *Store, key: []const u8) !Tensor {
        return self.hold(key);
    }

    pub fn copyOf(self: *Store, key: []const u8) ![]u8 {
        const t = try self.tensor(key);
        const out = try self.gpa.alloc(u8, t.bytes.len);
        @memcpy(out, t.bytes);
        return out;
    }
};

/// The stored name of `requested` in `store` (any with `contains`): itself or its alias, null when neither is there.
pub fn storedName(store: anytype, requested: []const u8, buf: []u8) !?[]const u8 {
    if (store.contains(requested)) return requested;
    const aliases = .{
        .{ "language_model.model.", "model.language_model." },
        .{ "language_model.lm_head.", "lm_head." },
        .{ "language_model.mtp.", "mtp." },
    };
    inline for (aliases) |pair| {
        if (std.mem.startsWith(u8, requested, pair[0])) {
            const name = try std.fmt.bufPrint(buf, "{s}{s}", .{ pair[1], requested[pair[0].len..] });
            if (store.contains(name)) return name;
        }
    }
    return null;
}

/// A FITQ file's stored name of `requested` (storedName), or a refusal naming it (`store.refuse`); a record the reader
pub fn fitqKey(store: anytype, requested: []const u8, buf: []u8) ![]const u8 {
    if (try storedName(store, requested, buf)) |key| return key;
    const skips: Skips = .{ .index = store.fitqIndex() };
    if (try storedName(skips, requested, buf)) |key| {
        const s = skips.index.skip(key).?;
        return store.refuse(s.err, "{s} (needed)", .{s.why});
    }
    return store.refuse(error.MissingTensor, "the FITQ file has no record {s}", .{requested});
}

/// The records a FITQ file's reader skipped, as storedName looks names up.
const Skips = struct {
    index: core.fitq.Index,

    fn contains(s: Skips, name: []const u8) bool {
        return s.index.skip(name) != null;
    }
};

/// `store`'s record `requested` of `kind` and `shape`, or a refusal naming what the file holds instead.
pub fn wantOf(store: anytype, requested: []const u8, kind: core.fitq.Kind, shape: []const usize) !Record {
    const r = try store.record(requested);
    if (r.kind != kind) return store.refuse(error.WrongFitqKind, "{s}: a FITQ {t} record, expected {t}", .{ r.name, r.kind, kind });
    if (r.rank != shape.len or !std.mem.eql(usize, r.shape[0..r.rank], shape))
        return store.refuse(error.UnexpectedTensor, "{s}: shape {any}, expected {any}", .{ r.name, r.shape[0..r.rank], shape });
    return r;
}

test "Flash Next load cache: a mixed PLE shard keeps its runtime pages" {
    try std.testing.expect(runtimePages(&.{ "language_model.model.norm.weight", "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight" }));
    try std.testing.expect(!runtimePages(&.{ "language_model.model.norm.weight", "language_model.mtp.norm.weight" }));
}

test {
    _ = @import("cuda_store_fitq_test.zig");
}
