//! Flash Next on Metal from a FITQ file, host side, on every OS: the placement planner's tests and tf-mac-fitq-place.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, strip: bool, all: *std.Build.Step) void {
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, .Debug, "zig/src/flashnext_mac_place.zig") }));
    tests.setCwd(b.path("."));
    const step = b.step("test-mac-fitq-place", "Flash Next Metal FITQ placement: homes, Mac code admission, arenas, KV and the 128 GB limits, no GPU");
    step.dependOn(&tests.step);
    all.dependOn(&tests.step);
    const root = module(b, target, .ReleaseSafe, "zig/src/flashnext_mac_place_main.zig");
    root.strip = strip;
    const exe = b.addExecutable(.{ .name = "tf-mac-fitq-place", .root_module = root });
    b.step("mac-fitq-place", "Install tf-mac-fitq-place: where Flash Next on Metal puts a FITQ file's records and whether it fits a Mac").dependOn(&b.addInstallArtifact(exe, .{}).step);
}

fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, root: []const u8) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("core", m);
    return m;
}
