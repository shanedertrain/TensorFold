//! FITQ 1.0 Metal kernel texts compiled at run time per code type; headers in include order.
const std = @import("std");

pub const simt = @embedFile("fitq_simt.h") ++ "\n" ++ @embedFile("fitq_simt_coop.h");
pub const decode = @embedFile("fitq_decode.h") ++ "\n" ++ @embedFile("fitq_decode_8q.h");
pub const rows = @embedFile("fitq_rows.h") ++ "\n" ++ @embedFile("fitq_rows_v2.h") ++ "\n" ++ @embedFile("fitq_rows_mpp.h");
pub const rows_metal = @embedFile("fitq_rows.metal");
pub const dtime_metal = @embedFile("fitq_dtime.metal");
pub const num = @embedFile("fitq_num.h");
pub const rot = @embedFile("fitq_rot.h");
pub const epi = @embedFile("fitq_epi.h");
pub const moe = @embedFile("fitq_moe.h") ++ "\n" ++ @embedFile("fitq_moe_v2.h") ++ "\n" ++ @embedFile("fitq_moe_gemm.h") ++ "\n" ++ @embedFile("fitq_moe_pgemm.h");
pub const experts_metal = @embedFile("fitq_experts.metal");
pub const seam = @embedFile("fitq_seam.metal");

/// The decoder type of a FITQ 1.0 code type name (`t2`..`t6`, `plain8`), as fitq_decode.h names it.
pub fn decoder(code: []const u8) ?[]const u8 {
    const map = [_][2][]const u8{
        .{ "t2", "Fq10T2" },
        .{ "t2p5", "Fq10T2p5" },
        .{ "t3", "Fq10T3" },
        .{ "t3p5", "Fq10T3p5" },
        .{ "t4", "Fq10T4" },
        .{ "t5", "Fq10T5" },
        .{ "t6", "Fq10T6" },
        .{ "plain8", "FqT8" },
    };
    for (map) |m| if (std.mem.eql(u8, m[0], code)) return m[1];
    return null;
}

/// How a row library is built: `right_kn` sets FQ_RIGHT_KN, `fill` sets FQ_FILL (0..4).
pub const RowsOptions = struct { right_kn: bool = true, fill: u3 = 0 };

/// The one-matrix int8 row library of `code` (fitq_rows_sums, fitq_rows_finish, fitq_prompt_sums, fitq_rows_fill_mode).
pub fn rowsLibrary(a: std.mem.Allocator, code: []const u8, o: RowsOptions) ![]u8 {
    const dec = decoder(code) orelse return error.NoDecoder;
    const head = try std.fmt.allocPrint(a, "#define FQ_MPP 1\n#define FQ_DEC {s}\n#define FQ_RIGHT_KN {d}\n#define FQ_FILL {d}\n", .{ dec, @intFromBool(o.right_kn), o.fill });
    defer a.free(head);
    return std.mem.concat(a, u8, &.{ head, simt, "\n", decode, "\n", rows, "\n", rows_metal });
}

/// The decode-only timing library of `code` (fitq_dtime_decode, fitq_bw_read, fitq_bw_copy); no matrix units.
pub fn dtimeLibrary(a: std.mem.Allocator, code: []const u8) ![]u8 {
    const dec = decoder(code) orelse return error.NoDecoder;
    const head = try std.fmt.allocPrint(a, "#define FQ_MPP 0\n#define FQ_DEC {s}\n", .{dec});
    defer a.free(head);
    return std.mem.concat(a, u8, &.{ head, simt, "\n", decode, "\n", rows, "\n", dtime_metal });
}
