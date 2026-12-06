//! Flash Next on CUDA declares `chunk_invariant`: a prompt's replies are the same bytes at every chunk cut (replies equ
const std = @import("std");
const Cuda = @import("cuda_launch.zig").native.Cuda;

test "Flash Next CUDA: chunk_invariant, so --decode-share's row cap applies (lane_host_decode_share_test.zig)" {
    var c: Cuda = undefined; // backend() reads only its head and ranks: no device
    c.head = null;
    c.dflash = null;
    c.ranks = null;
    try std.testing.expect(c.backend().chunk_invariant);
}
