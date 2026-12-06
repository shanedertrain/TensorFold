//! Strict environment rules for FITQ runtime controls and deterministic fast-math opt-outs.
const std = @import("std");
const env = @import("environment.zig");

pub const rules = [_]env.Rule{
    .{ .name = "TF_FITQ_LLAMA_FUSE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables fused norm/SwiGLU FITQ producers in Llama/Nanbeige)" },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables CUDA step graphs in Inkling-2-Mini)" },
    .{ .name = "TF_INKLING2_TP_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables CUDA step graphs under TP)" },
    .{ .name = "TF_INKLING2_TP_MAILBOX", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables direct P2P mailbox all-reduce under TP)" },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .scope = .cuda, .kind = .u32, .only = &.{ 512, 1024, 2048 }, .forms = "512, 1024 or 2048 (default auto: 512 on <= 32 GiB GPUs, 2048 above 32 GiB)" },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables CUDA step graphs in cuda_dense)" },
    .{ .name = "TF_DENSE_FAST_ATTN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses legacy 8-segment chunk/merge decode attention in cuda_dense)" },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses scalar bit-exact QSA indexer scores instead of BF16 tensor cores)" },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses strict bit-exact v4_2w GDN chunk scan instead of shared-K-head khead_v8_k2)" },
    .{ .name = "TF_HC_ROWDOT_WARP_MAX", .scope = .cuda, .kind = .u32, .forms = "whole rows (hill-climb E01; default 128, 0 = stock rowdot_tiles for every 32+ row call)" },
    .{ .name = "TF_HC_CONV_SPLIT", .scope = .cuda, .kind = .u32, .forms = "1, 2, 3, 4, 6 or 9 (hill-climb E02; default 1 = stock 288-thread conv_static_p5 blocks)" },
    .{ .name = "TF_HC_D64_SPLIT", .scope = .cuda, .kind = .u32, .forms = "K splits (hill-climb E03; default 0 = stock unsplit 33..64-row halves decode)" },
    .{ .name = "TF_HC_DEC_Q16W8", .scope = .cuda, .kind = .u32, .forms = "0 or 1 (hill-climb; default 1 = 16-row-slice q16w8 decode; 0 = stock 17..64-row plain8/t6 decode)" },
    .{ .name = "TF_INKLING_PROMPT_FAST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses standard exp2f 32-key prompt attention instead of 64-key fast-ex2 prompt attention)" },
};

pub const Case = @import("environment_valid_cases.zig").Case;
pub const valid = [_]Case{
    .{ .name = "TENSORFOLD_PREFILL_TOGETHER", .raw = " 1\t", .n = 1 },
    .{ .name = "TENSORFOLD_FITQ_CHECK_THREADS", .raw = "8", .n = 8 },
    .{ .name = "TENSORFOLD_FITQ_RECHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_TP_INBOX", .raw = "auto", .n = 2 },
    .{ .name = "TF_FITQ_LLAMA_FUSE", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_LLAMA_FUSE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "512", .n = 512 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "1024", .n = 1024 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "2048", .n = 2048 },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .raw = "0", .n = 0 },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .raw = "1", .n = 1 },
    .{ .name = "TF_DENSE_FAST_ATTN", .raw = "0", .n = 0 },
    .{ .name = "TF_DENSE_FAST_ATTN", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING_PROMPT_FAST", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING_PROMPT_FAST", .raw = "1", .n = 1 },
};

test "environment_fitq: all switches accept valid values and refuse invalid text" {
    const t = std.testing;
    for (rules) |r| {
        if (r.kind == .flag) {
            try t.expectEqual(@as(?u64, 0), try env.parse(r.name, "0"));
            try t.expectEqual(@as(?u64, 1), try env.parse(r.name, "1"));
            for ([_]?[]const u8{ null, "", " ", "\t" }) |raw| try t.expectEqual(@as(?u64, null), try env.parse(r.name, raw));
            for ([_][]const u8{ "2", "yes", "true", "00", "-1" }) |bad| try t.expectError(error.InvalidEnvironment, env.parse(r.name, bad));
        } else if (r.kind == .u32 and r.only.len > 0) {
            for (r.only) |v| {
                var buf: [32]u8 = undefined;
                const text = try std.fmt.bufPrint(&buf, "{d}", .{v});
                try t.expectEqual(@as(?u64, v), try env.parse(r.name, text));
            }
            for ([_]?[]const u8{ null, "", " ", "\t" }) |raw| try t.expectEqual(@as(?u64, null), try env.parse(r.name, raw));
            for ([_][]const u8{ "0", "256", "4096", "abc" }) |bad| try t.expectError(error.InvalidEnvironment, env.parse(r.name, bad));
        }
    }
}
