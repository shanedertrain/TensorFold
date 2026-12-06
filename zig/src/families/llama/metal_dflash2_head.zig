//! Unified BF16/FITQ linear dispatch for Llama DFlash2 on Metal.
const mtl = @import("metal");
const mw = @import("metal_dflash2_weights.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;

/// Dispatch a BF16 or FITQ drafter linear projection on Metal.
pub fn dispatchLinear(w: *const mw.Loaded, target: *const Model, e: mtl.ComputeEncoder, lin: mw.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, rows: usize, ldy: usize) void {
    switch (lin) {
        .bf16 => |d| fwd.denseBf16Off(target, e, d, in, in_off, out, out_off, rows, ldy),
        .coded => |d| w.fitq.?.denseOff(e, d, in, in_off, out, out_off, rows, ldy),
    }
}
