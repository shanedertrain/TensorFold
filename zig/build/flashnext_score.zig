//! `zig build flashnext-score`: tf-flashnext-score (fitq-engine-score/1) and its host test step.
const std = @import("std");

pub fn step(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, cuda: *std.Build.Module, flashnext: *std.Build.Module, build_options: *std.Build.Step.Options) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/flashnext_score_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    root.addImport("cuda", cuda);
    root.addImport("flashnext", flashnext);
    root.addOptions("build_options", build_options);
    const exe = b.addExecutable(.{ .name = "tf-flashnext-score", .root_module = root });
    b.step("flashnext-score", "Install tf-flashnext-score: teacher-forced rows of the Flash-Next CUDA engine").dependOn(&b.addInstallArtifact(exe, .{}).step);
}

/// The host tests, also under `all` (test-cuda-host).
pub fn hostTests(b: *std.Build, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/flashnext_score_plan.zig"), .target = b.graph.host }) }));
    b.step("test-flashnext-score-tool-host", "tf-flashnext-score's arguments, refusals, lanes plan and replies").dependOn(&run.step);
    all.dependOn(&run.step);
}
