//! `zig build fitq-admit`: installs tf-fitq-admit, a host-only FITQ admission dry run listing every refusal.
const std = @import("std");

pub fn step(b: *std.Build, target: std.Build.ResolvedTarget, strip: bool, flashnext: *std.Build.Module) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/flashnext/cuda_fitq_admit_main.zig"),
        .target = target,
        .optimize = .fast,
        .link_libc = true,
        .strip = strip,
        .imports = &.{.{ .name = "flashnext", .module = flashnext }},
    });
    const exe = b.addExecutable(.{ .name = "tf-fitq-admit", .root_module = root });
    b.step("fitq-admit", "Install tf-fitq-admit: whether Flash Next admits every role group of a FITQ header or planned tensors map").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
