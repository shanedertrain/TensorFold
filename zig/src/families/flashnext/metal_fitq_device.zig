//! The FITQ load on a Mac: metal_fitq_load.zig's Loader over the MTLDevice, its buffers held wired by a residency
const std = @import("std");
const mtl = @import("metal");
const load = @import("metal_fitq_load.zig");
const place = @import("metal_fitq_place.zig");
const resident = mtl.resident;

pub const Load = load.Loader(mtl.Device, mtl.ResourceOptions.shared);

pub const Opened = struct {
    load: *Load,
    held: resident.Resident,

    pub fn close(o: *Opened, gpa: std.mem.Allocator, io: std.Io) void {
        o.held.deinit();
        o.load.close(gpa, io);
    }
};

/// `path` loaded, placed and held wired; a placement refusal is reported on `log`, a residency refusal by Resident.
pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, work: mtl.Queue, path: []const u8, opt: place.Options, log: *std.Io.Writer) !Opened {
    const l = try Load.open(gpa, io, device, path, opt, .{}, log);
    errdefer l.close(gpa, io);
    var buffers: std.ArrayList(mtl.Buffer) = .empty;
    defer buffers.deinit(gpa);
    try l.wired(&buffers, gpa);
    const held = try resident.Resident.holdUnder(gpa, io, device, work, buffers.items, "flash next fitq", l.plan.load_ceiling) orelse return error.FlashNextMemoryShortfall;
    return .{ .load = l, .held = held };
}
