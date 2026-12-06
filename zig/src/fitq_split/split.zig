//! FITQ 1.0 matrix splitting across tensor-parallel ranks at load time.
pub const cut = @import("cut.zig");
pub const choose = @import("choose.zig");

test {
    _ = cut;
    _ = choose;
}
