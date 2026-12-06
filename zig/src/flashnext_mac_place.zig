//! Flash Next on Metal from a FITQ file, host side: the placement planner, the loader over a host device, and the
pub const place = @import("families/flashnext/metal_fitq_place.zig");
pub const load = @import("families/flashnext/metal_fitq_load.zig");
pub const map = @import("families/flashnext/fitq_map.zig");
pub const admit = @import("families/flashnext/fitq_admit.zig");
// `core` for these files is this module itself (zig/build/mac_fitq_place.zig): the core files they name
pub const fitq = @import("core/fitq.zig");
pub const safetensors = @import("core/safetensors.zig");

test {
    _ = place;
    _ = load;
    _ = admit;
}
