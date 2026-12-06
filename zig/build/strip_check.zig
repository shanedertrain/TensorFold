//! -Dstrip=true: every executable the release steps install is stripped, so no build machine path leaves with it.
const std = @import("std");
const Step = std.Build.Step;

/// The steps a release build runs (a step this target does not declare is skipped).
const release = [_][]const u8{ "install", "native", "tf-lfm3-check", "tf-tp-test", "tf-fitq-check" };

/// Last in build.zig: -Dstrip (a CUDA target's option) fails `test-strip-host` and the step of an unstripped tool.
pub fn wire(b: *std.Build, target: std.Build.ResolvedTarget, strip: bool) void {
    const step = b.step("test-strip-host", "With -Dstrip=true: every executable the release steps install is stripped");
    if (!strip or target.result.os.tag == .macos) return;
    var seen: std.AutoHashMapUnmanaged(*Step, void) = .empty;
    for (release) |name| {
        const top = b.top_level_steps.get(name) orelse continue;
        var names: std.ArrayList(u8) = .empty;
        walk(b, &top.step, &seen, &names);
        if (names.items.len == 0) continue;
        const fail = b.addFail(b.fmt("-Dstrip=true, yet `{s}` installs unstripped executables:{s}", .{ name, names.items }));
        step.dependOn(&fail.step);
        top.step.dependOn(&fail.step);
    }
}

fn walk(b: *std.Build, step: *Step, seen: *std.AutoHashMapUnmanaged(*Step, void), names: *std.ArrayList(u8)) void {
    const entry = seen.getOrPut(b.allocator, step) catch @panic("OOM");
    if (entry.found_existing) return;
    if (step.cast(Step.InstallArtifact)) |install| {
        const exe = install.artifact;
        if (exe.kind == .exe and !stripped(exe)) names.print(b.allocator, " {s}", .{exe.name}) catch @panic("OOM");
    }
    for (step.dependencies.items) |dep| walk(b, dep, seen, names);
}

/// No debug info, and no symbol table: Zig's own x86_64 backend (a debug build's) keeps .symtab under strip.
fn stripped(exe: *Step.Compile) bool {
    const m = exe.root_module;
    if (m.strip != true) return false;
    const x86_64 = if (m.resolved_target) |t| t.result.cpu.arch == .x86_64 else false;
    return !(x86_64 and (m.optimize orelse .debug) == .debug and exe.use_llvm != true);
}
