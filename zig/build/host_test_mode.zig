//! -Dhost-test-optimize (default safe): switches ReleaseSafe host tests to debug with Zig's x86 backend when asked.
const std = @import("std");
const Step = std.Build.Step;

pub fn apply(b: *std.Build) void {
    const mode = b.option(std.builtin.OptimizeMode, "host-test-optimize", "Host test binaries that ask for ReleaseSafe (default safe; debug = x86 backend)") orelse .safe;
    if (mode == .safe) return;
    var seen: std.AutoHashMapUnmanaged(*Step, void) = .empty;
    var compiles: std.ArrayList(*Step.Compile) = .empty;
    for (b.top_level_steps.values()) |top| collect(b, &top.step, &seen, &compiles);
    const host = b.graph.host.result;
    for (compiles.items) |c| {
        if (!c.kind.isTest() or c.root_module.optimize != .safe) continue;
        const t = (c.root_module.resolved_target orelse continue).result;
        if (t.cpu.arch != host.cpu.arch or t.os.tag != host.os.tag or t.abi != host.abi) continue;
        const m = b.allocator.create(std.Build.Module) catch @panic("OOM");
        m.* = c.root_module.*;
        m.optimize = mode;
        m.cached_graph = .{ .modules = &.{}, .names = &.{} };
        c.root_module = m;
        if (mode == .debug) c.use_llvm = false; // Debug uses the x86 backend regardless of imports.
    }
}

fn collect(b: *std.Build, s: *Step, seen: *std.AutoHashMapUnmanaged(*Step, void), out: *std.ArrayList(*Step.Compile)) void {
    if ((seen.getOrPut(b.allocator, s) catch @panic("OOM")).found_existing) return;
    if (s.cast(Step.Compile)) |c| out.append(b.allocator, c) catch @panic("OOM");
    for (s.dependencies.items) |dep| collect(b, dep, seen, out);
}
