//! Llama (Nanbeige4.3-33B) CUDA family over runtime, core, lanes and cuda_dense; its host tests.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, dense: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/llama/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "cuda_dense", .module = dense } } });
    if (cuda.import_table.get("fatbin_llama_dflash2")) |img| m.addImport("fatbin_llama_dflash2", img);
    return m;
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-llama-cuda-host", "Llama CUDA: Nanbeige4.3-33B geometry, FITQ 1.0 admission, Native decls without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}

pub fn proof(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, cuda: *std.Build.Module, lanes: *std.Build.Module, llama: *std.Build.Module) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/llama_dflash2_proof.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = lanes }, .{ .name = "llama_cuda", .module = llama } },
    });
    const exe = b.addExecutable(.{ .name = "tf-llama-dflash2-proof", .root_module = mod });
    b.step("install-llama-dflash2-proof", "Install tf-llama-dflash2-proof GPU verification binary").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
