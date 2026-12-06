//! --kv-cache: unset stays null so the engine picks its default; explicit bf16/fp8/int8 are mapped and validated.
const std = @import("std");
const cli = @import("cli.zig");

test "--kv-cache is null unless given and keeps explicit bf16, fp8, and int8" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    try std.testing.expectEqualStrings("bf16", (try cli.parse(a, &.{ "m", "--kv-cache", "bf16" }, &u)).kv_cache.?);
    try std.testing.expectEqualStrings("fp8", (try cli.parse(a, &.{ "m", "--kv-cache", "fp8" }, &u)).kv_cache.?);
    try std.testing.expectEqualStrings("int8", (try cli.parse(a, &.{ "m", "--kv-cache", "int8" }, &u)).kv_cache.?);
    try std.testing.expect((try cli.parse(a, &.{"m"}, &u)).kv_cache == null);
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--kv-cache", "int4" }, &u));
}

test "--kv-cache int8 maps to api.Open.kv_int8 and refuses unsupported backends or families" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const int8_args = try cli.parse(a, &.{ "m", "--kv-cache", "int8" }, &u);
    const open_i8 = try cli.request(a, "m", "inkling2_loop", int8_args);
    try std.testing.expect(open_i8.kv_int8 and !open_i8.kv8 and open_i8.kv_asked);
    const fp8_args = try cli.parse(a, &.{ "m", "--kv-cache", "fp8" }, &u);
    const open_fp8 = try cli.request(a, "m", "inkling2_loop", fp8_args);
    try std.testing.expect(open_fp8.kv8 and !open_fp8.kv_int8 and open_fp8.kv_asked);
    const def_args = try cli.parse(a, &.{"m"}, &u);
    const open_def = try cli.request(a, "m", "inkling2_loop", def_args);
    try std.testing.expect(!open_def.kv8 and !open_def.kv_int8 and !open_def.kv_asked);

    try std.testing.expect(cli.kvInt8Refusal("cuda", "inkling2_loop", "int8") == null);
    try std.testing.expect(cli.kvInt8Refusal("cuda", "qwen3_5", "bf16") == null);
    try std.testing.expect(cli.kvInt8Refusal("cuda", "qwen3_5", null) == null);
    try std.testing.expectStringStartsWith(cli.kvInt8Refusal("cuda", "qwen3_5", "int8") orelse "", "--kv-cache int8:");
    try std.testing.expectStringStartsWith(cli.kvInt8Refusal("cuda", "flashnext", "int8") orelse "", "--kv-cache int8:");
    try std.testing.expectStringStartsWith(cli.kvInt8Refusal("mlx", "inkling2_loop", "int8") orelse "", "--kv-cache int8");
    try std.testing.expectStringStartsWith(cli.kvInt8Refusal("rocm", "inkling2_loop", "int8") orelse "", "--kv-cache int8");
}
