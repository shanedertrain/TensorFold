//! Flash Next on Metal from a FITQ file: the load. The file is opened with every FITQ check (core.fitq.File.open)
const std = @import("std");
const builtin = @import("builtin");
// relative, as the engine's own files reach core (its module has no `core` import)
const core = struct {
    const fitq = @import("../../core/fitq.zig");
    const proposal_vocab = @import("../../core/proposal_vocab.zig");
};
const platform = @import("sys");
const place = @import("metal_fitq_place.zig");

const Record = core.fitq.Record;

/// One loaded record: its arena and the byte offset of each part inside it (in the record's part order).
pub const Slot = struct {
    arena: u32,
    offsets: [3]u64 = @splat(0),
    sizes: [3]u64 = @splat(0),
    parts: u8 = 0,

    pub fn part(s: Slot, r: *const Record, name: []const u8) ?struct { offset: u64, bytes: u64 } {
        for (r.refs[0..s.parts], 0..) |p, i| if (std.mem.eql(u8, p.name, name)) return .{ .offset = s.offsets[i], .bytes = s.sizes[i] };
        return null;
    }
};

/// The n-gram table's (or any int8row record's) rows, from the pageable map or from SSD.
pub const Rows = struct {
    record: *const Record,
    /// bytes a row: its scale and its codes
    scale_row: usize,
    code_row: usize,
    /// file offsets of the two parts (SSD reads)
    scale_at: u64,
    code_at: u64,
    source: union(enum) {
        /// the file's map: a row is two slices, the CPU copies them into the step's row buffer
        mapped,
        /// uncached reads (F_NOCACHE on macOS) of whole pages into `staging`
        ssd: struct { fd: platform.c.fd_t, staging: []u8 },
    },

    pub fn of(r: *const Record, payload_at: u64) !Rows {
        if (r.kind != .int8row) return error.NotRowRecord;
        const rows = r.shape[0];
        if (rows == 0) return error.NotRowRecord;
        const scale = r.parts.scale;
        const codes = r.parts.u8;
        if (scale.len % rows != 0 or codes.len % rows != 0) return error.NotRowRecord;
        var scale_off: u64 = 0;
        var code_off: u64 = 0;
        for (r.refs) |p| {
            if (std.mem.eql(u8, p.name, "scale")) scale_off = p.offset;
            if (std.mem.eql(u8, p.name, "u8")) code_off = p.offset;
        }
        return .{ .record = r, .scale_row = scale.len / rows, .code_row = codes.len / rows, .scale_at = payload_at + scale_off, .code_at = payload_at + code_off, .source = .mapped };
    }

    /// Row `i`'s scale and code bytes into `scale_out` / `code_out` (exactly scale_row / code_row bytes each).
    pub fn read(rw: *Rows, i: usize, scale_out: []u8, code_out: []u8) !void {
        if (i >= rw.record.shape[0] or scale_out.len != rw.scale_row or code_out.len != rw.code_row) return error.RowOutOfRange;
        switch (rw.source) {
            .mapped => {
                const codes = rw.record.parts.u8;
                @memcpy(scale_out, rw.record.parts.scale[i * rw.scale_row ..][0..rw.scale_row]);
                @memcpy(code_out, codes[i * rw.code_row ..][0..rw.code_row]);
            },
            .ssd => |s| {
                try pageRead(s.fd, s.staging, rw.scale_at + i * rw.scale_row, scale_out);
                try pageRead(s.fd, s.staging, rw.code_at + i * rw.code_row, code_out);
            },
        }
    }
};

/// `out.len` bytes at `at`, read as whole pages (F_NOCACHE bypasses the cache only for page-aligned reads).
fn pageRead(fd: platform.c.fd_t, staging: []u8, at: u64, out: []u8) !void {
    const pg = std.heap.pageSize();
    const start = at / pg * pg;
    const end = std.mem.alignForward(u64, at + out.len, pg);
    if (end - start > staging.len) return error.StagingTooSmall;
    const span = staging[0..@intCast(end - start)];
    var done: usize = 0;
    while (done < span.len) {
        const n = platform.c.pread(fd, span.ptr + done, span.len - done, @intCast(start + done));
        if (n < 0) {
            if (platform.c._errno().* == @backingInt(platform.posix.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (n == 0) break; // the file's last page: its tail reads short
        done += @intCast(n);
    }
    if (done < at - start + out.len) return error.ReadFailed;
    @memcpy(out, span[@intCast(at - start)..][0..out.len]);
}

/// madvise(MADV_RANDOM) over the map's pages holding `part` (a slice of the file's read-only map): a page fault then
fn adviseRandom(part: []const u8) void {
    if (part.len == 0) return;
    const pg = std.heap.pageSize();
    const lo = @intFromPtr(part.ptr) / pg * pg;
    const hi = std.mem.alignForward(usize, @intFromPtr(part.ptr) + part.len, pg);
    const p: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(lo);
    std.posix.madvise(p, hi - lo, std.posix.MADV.RANDOM) catch {};
}

/// Opens `path` for the table's SSD rows: page cache bypassed on macOS (as FSR requires); elsewhere plain reads.
fn openUncached(path: [:0]const u8) !platform.c.fd_t {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.OpenFailed;
    errdefer _ = platform.c.close(fd);
    if (builtin.os.tag == .macos) try @import("../../core/fsr/file.zig").requireCacheBypass(platform.c, fd);
    return fd;
}

pub fn Loader(comptime Device: type, comptime shared: usize) type {
    const Buffer = @typeInfo(@typeInfo(@TypeOf(Device.buffer)).@"fn".return_type.?).error_union.payload;
    return struct {
        const Self = @This();
        file: core.fitq.File,
        arena: std.heap.ArenaAllocator,
        plan: place.Plan,
        /// one per plan arena, in plan order; null for the draft arena with drafting off
        buffers: []?Buffer,
        slots: std.StringHashMapUnmanaged(Slot) = .empty,
        /// the head's draft-vocabulary rows: [rows x K] values one byte each, then [rows] scale entries (null
        draft_head: ?Buffer = null,
        draft_ids: []const u32 = &.{},
        /// the n-gram table's shards, in name order (shard_0, shard_1, shard_10, ...: the names sort as text)
        table: []Rows = &.{},
        fd: ?platform.c.fd_t = null,

        /// Every record placed and copied, or a refusal (the plan's report on `log`) before any device buffer is
        pub fn open(gpa: std.mem.Allocator, io: std.Io, device: Device, path: []const u8, opt: place.Options, fitq_options: core.fitq.Options, log: *std.Io.Writer) !*Self {
            const self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            self.* = .{ .file = try core.fitq.File.open(gpa, io, path, fitq_options), .arena = .init(gpa), .plan = undefined, .buffers = &.{} };
            errdefer {
                self.file.close(io);
                self.arena.deinit();
            }
            const a = self.arena.allocator();
            const records = self.file.records();
            var o = opt;
            const head = try self.file.index.lookup("lm_head.weight", null);
            if (o.drafting and try self.file.index.lookup("mtp.pre_fc_norm_embedding.weight", null) == null) o.drafting = false;
            if (o.drafting) {
                const vocab: u32 = @intCast(if (head) |h| h.shape[0] else return error.NoDraftHead);
                // the engine's draft ids: sorted, padded to whole 64-row tiles (pack.draftIdList)
                self.draft_ids = try core.proposal_vocab.legacy.ids(a, @import("proposal_table.zig").text, .{ .vocab = vocab, .skip_past_vocab = true, .delimiters = " \t\r\n,", .tile = 64 });
                o.draft_rows = self.draft_ids.len;
            }
            self.plan = try place.plan(a, records, o);
            if (!self.plan.ok()) {
                try place.report(&self.plan, o, log);
                return error.FitqMacPlacementRefused;
            }
            self.buffers = try a.alloc(?Buffer, self.plan.arenas.len);
            @memset(self.buffers, null);
            errdefer self.release();
            var used = try a.alloc(u64, self.plan.arenas.len);
            @memset(used, 0);
            for (self.plan.arenas, self.buffers) |ar, *buf| {
                if (ar.key == -2 and !o.drafting) continue;
                buf.* = try device.buffer(@intCast(ar.bytes), shared);
            }
            const payload = self.file.base.data;
            var table: std.ArrayList(Rows) = .empty;
            for (records) |*r| {
                const home = place.homeOf(r);
                if (home == .table) try table.append(a, try Rows.of(r, payload));
                const at = arenaIndex(&self.plan, r, home) orelse continue;
                const buf = self.buffers[at] orelse continue;
                var slot: Slot = .{ .arena = @intCast(at), .parts = @intCast(r.refs.len) };
                const dst = buf.contents();
                for (r.refs, 0..) |p, i| {
                    const src = self.file.base.map.memory[payload + p.offset ..][0..p.nbytes];
                    // kernel order is the file's tile order: the decoders read it as stored (DESIGN.md §4.2)
                    @memcpy(dst[used[at]..][0..p.nbytes], src);
                    slot.offsets[i] = used[at];
                    slot.sizes[i] = p.nbytes;
                    used[at] += std.mem.alignForward(u64, p.nbytes, place.part_align);
                }
                try self.slots.put(a, r.name, slot);
            }
            self.table = table.items;
            if (o.drafting) self.draft_head = try self.gatherHead(device, head.?);
            if (o.table == .ssd and self.table.len > 0) {
                self.fd = try openUncached(self.file.base.path);
                const pg = std.heap.pageSize();
                const staging = try a.alloc(u8, @intCast(std.mem.alignForward(u64, @max(self.table[0].code_row, self.table[0].scale_row), pg) + pg));
                for (self.table) |*rw| rw.source = .{ .ssd = .{ .fd = self.fd.?, .staging = staging } };
            }
            // paged: rows come from the map on demand; random advice so a fault reads its page, not a read-ahead run
            if (o.table == .paged) for (self.table) |rw| {
                adviseRandom(rw.record.parts.scale);
                adviseRandom(rw.record.parts.u8);
            };
            return self;
        }

        fn arenaIndex(p: *const place.Plan, r: *const Record, home: place.Home) ?usize {
            const key: i64 = switch (home) {
                .experts, .dense => r.layer,
                .ends => -1,
                .draft => -2,
                .vision => -3,
                .table, .host => return null,
            };
            for (p.arenas, 0..) |ar, i| if (ar.key == key) return i;
            unreachable; // the plan made an arena for every wired record
        }

        /// The draft ids' rows of the head: codes [rows x K] one byte a value (headRows), then each row's scale
        fn gatherHead(self: *Self, device: Device, head: *const Record) !Buffer {
            const k = head.shape[1];
            const s_row = head.parts.s_row;
            const entry = s_row.len / head.shape[0];
            const buf = try device.buffer(@intCast(self.plan.draft_head), shared);
            const dst = buf.contents();
            const codes_end = self.draft_ids.len * k;
            try headRows(self.arena.allocator(), head, self.draft_ids, dst[0..codes_end]);
            for (self.draft_ids, 0..) |id, i| @memcpy(dst[codes_end + i * entry ..][0..entry], s_row[id * entry ..][0..entry]);
            return buf;
        }

        /// The device buffer and part offset of record `name`'s part `part`.
        pub fn locate(self: *const Self, name: []const u8, part: []const u8) ?struct { buffer: Buffer, offset: u64, bytes: u64 } {
            const slot = self.slots.get(name) orelse return null;
            const r = self.file.record(name).?;
            const p = slot.part(r, part) orelse return null;
            return .{ .buffer = self.buffers[slot.arena].?, .offset = p.offset, .bytes = p.bytes };
        }

        /// Every loaded buffer, for the residency set (Resident.holdUnder under the plan's load ceiling).
        pub fn wired(self: *const Self, out: *std.ArrayList(Buffer), gpa: std.mem.Allocator) !void {
            for (self.buffers) |b| if (b) |buf| try out.append(gpa, buf);
            if (self.draft_head) |h| try out.append(gpa, h);
        }

        fn release(self: *Self) void {
            for (self.buffers) |b| if (b) |buf| buf.deinit();
            if (self.draft_head) |h| h.deinit();
            if (self.fd) |fd| _ = platform.c.close(fd);
        }

        pub fn close(self: *Self, gpa: std.mem.Allocator, io: std.Io) void {
            self.release();
            self.file.close(io);
            self.arena.deinit();
            gpa.destroy(self);
        }
    };
}

/// Host memory standing in for an MTLDevice: the Lab's load checks and the tests (Metal's shared storage is the same
pub const HostDevice = struct {
    gpa: std.mem.Allocator,

    pub const Buffer = struct {
        bytes: []u8,
        gpa: std.mem.Allocator,

        pub fn contents(b: Buffer) [*]u8 {
            return b.bytes.ptr;
        }

        pub fn length(b: Buffer) usize {
            return b.bytes.len;
        }

        pub fn deinit(b: Buffer) void {
            b.gpa.free(b.bytes);
        }
    };

    pub fn buffer(d: HostDevice, len: usize, _: usize) !Buffer {
        const bytes = try d.gpa.alloc(u8, len);
        @memset(bytes, 0);
        return .{ .bytes = bytes, .gpa = d.gpa };
    }
};

pub const HostLoad = Loader(HostDevice, 0);

/// Rows `ids` (ascending) of the head, one byte a value, into `out` ([ids][K]): the values the decoders read (a
pub fn headRows(a: std.mem.Allocator, head: *const Record, ids: []const u32, out: []u8) !void {
    const k = head.shape[1];
    const group: usize = switch (head.kind) {
        .@"packed" => 16,
        .plain8 => 1,
        else => return error.DraftHeadKind,
    };
    const q = try a.alloc(u8, group * k);
    defer a.free(q);
    const w = try a.alloc(f32, group * k);
    defer a.free(w);
    var have: ?usize = null;
    for (ids, 0..) |id, i| {
        const g = id / group;
        if (have != g) {
            core.fitq.decode.rows(head, g * group, g * group + group, q, w);
            have = g;
        }
        @memcpy(out[i * k ..][0..k], q[(id - g * group) * k ..][0..k]);
    }
}

/// Every placed part byte-equal to the file, the draft head's rows equal the head's, and `samples` table rows the
pub fn verify(l: *HostLoad, samples: usize) !usize {
    var checked: usize = 0;
    const payload = l.file.base.data;
    for (l.file.records()) |*r| {
        const slot = l.slots.get(r.name) orelse continue;
        const buf = l.buffers[slot.arena].?.bytes;
        for (r.refs, 0..) |p, i| {
            const want = l.file.base.map.memory[payload + p.offset ..][0..p.nbytes];
            if (!std.mem.eql(u8, buf[slot.offsets[i]..][0..p.nbytes], want)) return error.PartMismatch;
            if (slot.offsets[i] % place.part_align != 0) return error.PartMisaligned;
        }
        checked += 1;
    }
    if (l.draft_head) |h| {
        // each row on its own (every 16th of a packed head: a tile row decoded per row), against the gathered bytes
        const head = l.file.record("lm_head.weight").?;
        const k = head.shape[1];
        const entry = head.parts.s_row.len / head.shape[0];
        const codes_end = l.draft_ids.len * k;
        const a = l.arena.allocator();
        const want = try a.alloc(u8, k);
        const stride: usize = if (head.kind == .@"packed") 16 else 1;
        var i: usize = 0;
        while (i < l.draft_ids.len) : (i += stride) {
            const id = l.draft_ids[i];
            try headRows(a, head, &.{id}, want);
            if (!std.mem.eql(u8, h.bytes[i * k ..][0..k], want)) return error.DraftRowMismatch;
            if (!std.mem.eql(u8, h.bytes[codes_end + i * entry ..][0..entry], head.parts.s_row[id * entry ..][0..entry])) return error.DraftRowMismatch;
        }
    }
    if (samples > 0 and l.table.len > 0) {
        // the same rows through the SSD path: uncached whole-page reads of the file, against the map
        const fd = try openUncached(l.file.base.path);
        defer _ = platform.c.close(fd);
        var staging: [3 * 16384]u8 = undefined;
        var scale_a: [64]u8 = undefined;
        var scale_b: [64]u8 = undefined;
        var code_a: [1024]u8 = undefined;
        var code_b: [1024]u8 = undefined;
        for (l.table) |*m| {
            var d = m.*;
            d.source = .{ .ssd = .{ .fd = fd, .staging = &staging } };
            const rows = m.record.shape[0];
            if (m.scale_row > scale_a.len or m.code_row > code_a.len) return error.RowTooWide;
            for (0..samples) |j| {
                // spread over the shard, its first and last rows included
                const i = if (samples < 2) 0 else j * (rows - 1) / (samples - 1);
                try m.read(i, scale_a[0..m.scale_row], code_a[0..m.code_row]);
                try d.read(i, scale_b[0..m.scale_row], code_b[0..m.code_row]);
                if (!std.mem.eql(u8, scale_a[0..m.scale_row], scale_b[0..m.scale_row]) or !std.mem.eql(u8, code_a[0..m.code_row], code_b[0..m.code_row])) return error.TableRowMismatch;
            }
        }
    }
    return checked;
}

test {
    _ = @import("metal_fitq_load_test.zig");
}
