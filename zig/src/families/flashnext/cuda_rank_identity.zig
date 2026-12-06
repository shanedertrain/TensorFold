//! Flash-Next rank identity digest binding checkpoint, config, index and execution settings.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");

pub const Identity = extern struct {
    config: [32]u8,
    index: [32]u8,
    program: [32]u8,
    checkpoint: [32]u8,
    context: u64,
    chunk: u64,
    decode_graph: u64 = 0,
    mtp: u64 = 0,
    head_sharded: u64 = 0,
    image_tokens: u64 = 0,
    max_images: u64 = 0,
    dense_split: u64 = 0,
    auto_streams: u64 = 0,
};

fn fileHash(a: std.mem.Allocator, io: std.Io, path: []const u8) ![32]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
    defer a.free(bytes);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// A FITQ folder's checkpoint as both ranks see it: model.fitq's length and header (every record's code, shape, parts
fn fitqIdentity(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![32]u8 {
    const core = @import("core");
    const head = try @import("cuda_fitq_bytes.zig").header(a, io, dir);
    defer a.free(head);
    const path = (try core.fitq.resolveInDir(a, io, dir, null)) orelse return error.FileNotFound;
    defer a.free(path);
    const size = size: {
        var file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        break :size try file.length(io);
    };
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TensorFold FITQ checkpoint v1");
    h.update(std.mem.asBytes(&size));
    h.update(head);
    const sum_path = try std.fmt.allocPrint(a, "{s}.sha256", .{path});
    defer a.free(sum_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, sum_path, a, .limited(1 << 12))) |text| {
        defer a.free(text);
        h.update(text);
    } else |err| if (err != error.FileNotFound) return err;
    return h.finalResult();
}

/// The checkpoint's bytes as both ranks see them: TENSORFOLD_CHECKPOINT_SHA256 when set, else the cached full digest
pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize) !Identity {
    const fitq: ?[32]u8 = if (try @import("core").fitq.present(io, dir)) try fitqIdentity(a, io, dir) else null;
    var checkpoint: [32]u8 = undefined;
    const given = @import("sys").environment.rawText("TENSORFOLD_CHECKPOINT_SHA256");
    @import("sys").environment.check("TENSORFOLD_CHECKPOINT_SHA256", given) catch return error.NoCheckpointIdentity;
    if (given) |digest| {
        if (digest.len != 64) return error.NoCheckpointIdentity;
        _ = std.fmt.hexToBytes(&checkpoint, digest) catch return error.NoCheckpointIdentity;
    } else checkpoint = fitq orelse try @import("core").checkpoint_identity.fullIdentity(a, io, dir);
    const config = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(config);
    const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(index);
    return .{ .config = try fileHash(a, io, config), .index = fitq orelse try fileHash(a, io, index), .program = try @import("sys").file_identity.running(a, io), .checkpoint = checkpoint, .context = context, .chunk = chunk, .decode_graph = @import("cuda_round_graph.zig").setting(), .head_sharded = @intFromBool(try @import("cuda_head.zig").enabled()), .dense_split = @intFromBool(try @import("cuda_dense_split.zig").appliesDir(a, io, dir, 2)) };
}

/// How long a rank waits for its peer: a minute with a given digest, 30 when the peer may be hashing every byte.
pub fn linkWait() u64 {
    return if (@import("sys").environment.rawText("TENSORFOLD_CHECKPOINT_SHA256") != null) 60_000 else 30 * 60_000;
}

