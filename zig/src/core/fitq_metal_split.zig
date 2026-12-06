//! Core-aware Metal work-splitting policy for FITQ 1-16 row GEMMs and persistent threadgroup sizing. On Apple
const std = @import("std");

/// Target work units per GPU core before K-splitting stops (Owner, 24 Nov: >= 8 units/core).
pub const units_per_core: u32 = 8;
/// Resident persistent threadgroups per GPU core (4 per core: 40 M4, 48 M6, 160 M5 Max, 320 M5 Ultra).
pub const resident_per_core: u32 = 4;
/// Maximum K-splits for routed-expert Work.addSplit buffers.
pub const ksplit_max: u32 = 8;
/// Maximum K-splits for dense projections (fits inside Seam.split = MAXR * 2 * units_per_core * cores * 128 * 4 B).
pub const dense_ksplit_max: u32 = 32;
/// Fallback core count when IORegistry does not report AGXAccelerator "gpu-core-count".
pub const cores_fallback: u32 = 10;

/// Default persistent threadgroups for `cores` GPU cores (4 per core, >= 4).
pub fn defaultGroups(cores: u32) u32 {
    return resident_per_core * @max(cores, 1);
}

/// Canonical split count for `k` over `kt` k-tiles (each split takes ceil(kt / k) k-tiles; empty trailing splits
fn canonicalSplits(kt: u32, k: u32) u32 {
    if (k <= 1 or kt <= 1) return 1;
    const run = (kt + k - 1) / k;
    return (kt + run - 1) / run;
}

/// Wave-aligned, K-balanced split count for `units` output blocks over `kt` k-tiles on `cores` GPU cores, capped at
pub fn ksplitOfMax(units: u32, kt: u32, cores: u32, want: u32, max_splits: u32) u32 {
    const cap = @min(kt, max_splits);
    if (cap <= 1) return 1;
    if (want > 0) return canonicalSplits(kt, @min(want, cap));
    if (units == 0) return 1;
    const c = @max(cores, 1);
    const target: u64 = @as(u64, units_per_core) * c;
    if (units >= target) return 1;

    const min_res: u64 = @as(u64, resident_per_core) * c;
    var best_k: u32 = 1;
    var best_cost: u64 = (@as(u64, units) + c - 1) / c * kt;
    var best_tier: u2 = if (units >= target) 2 else if (units >= min_res) 1 else 0;

    var k: u32 = 2;
    while (k <= cap) : (k += 1) {
        if (canonicalSplits(kt, k) != k) continue;
        const run: u64 = (kt + k - 1) / k;
        const total: u64 = @as(u64, units) * k;
        const waves: u64 = (total + c - 1) / c;
        const cost: u64 = waves * run;
        const tier: u2 = if (total >= target) 2 else if (total >= min_res) 1 else 0;
        const better = if (cost != best_cost)
            cost < best_cost
        else if (tier != best_tier)
            tier > best_tier
        else
            k < best_k;
        if (better) {
            best_k = k;
            best_cost = cost;
            best_tier = tier;
        }
    }
    return best_k;
}

/// Routed-expert K-split policy (capped at `ksplit_max = 8`).
pub fn ksplitOf(units: u32, kt: u32, cores: u32, want: u32) u32 {
    return ksplitOfMax(units, kt, cores, want, ksplit_max);
}

test "M5 Ultra (80 cores): wave-aligned K-splits eliminate 96-block wave tail and narrow-matrix starvation" {
    // defaultGroups: 4 x cores across all Apple Silicon tiers
    try std.testing.expectEqual(@as(u32, 320), defaultGroups(80));
    try std.testing.expectEqual(@as(u32, 160), defaultGroups(40));
    try std.testing.expectEqual(@as(u32, 48), defaultGroups(12));
    try std.testing.expectEqual(@as(u32, 40), defaultGroups(10));

    // attn_q (12288x2560 -> 96 blocks, kt=40): k=10 gives 960 TGs = 12 exact waves, 4 k-tiles/split exact
    const k_attn_q = ksplitOfMax(96, 40, 80, 0, dense_ksplit_max);
    try std.testing.expectEqual(@as(u32, 10), k_attn_q);
    try std.testing.expectEqual(@as(u32, 0), (96 * k_attn_q) % 80);
    try std.testing.expectEqual(@as(u32, 0), 40 % k_attn_q);

    // inproj_gdn qkv (10240x2560 -> 80 blocks, kt=40): k=8 gives 640 TGs = 8 exact waves
    try std.testing.expectEqual(@as(u32, 8), ksplitOfMax(80, 40, 80, 0, dense_ksplit_max));

    // inproj_gdn z (6144x2560 -> 48 blocks, kt=40): k=20 gives 960 TGs = 12 exact waves, 2 k-tiles/split exact
    const k_z = ksplitOfMax(48, 40, 80, 0, dense_ksplit_max);
    try std.testing.expectEqual(@as(u32, 20), k_z);
    try std.testing.expectEqual(@as(u32, 0), (48 * k_z) % 80);

    // out_proj (2560x6144 -> 20 blocks, kt=96): k=32 gives 640 TGs = 8 exact waves, 3 k-tiles/split exact
    try std.testing.expectEqual(@as(u32, 32), ksplitOfMax(20, 96, 80, 0, dense_ksplit_max));

    // hc_down (320x10240 -> 3 blocks, kt=160): k=23 gives 69 TGs in 1 wave (cost 7 vs old k=8 cost 20)
    try std.testing.expectEqual(@as(u32, 23), ksplitOfMax(3, 160, 80, 0, dense_ksplit_max));

    // attn_k / attn_v (512x2560 -> 4 blocks, kt=40): k=20 gives 80 TGs = 1 exact wave (cost 2 vs old cost 5)
    try std.testing.expectEqual(@as(u32, 20), ksplitOfMax(4, 40, 80, 0, dense_ksplit_max));

    // shared_gu / attn_idx (640x2560 -> 5 blocks, kt=40): k=14 gives 70 TGs in 1 wave (cost 3 vs old cost 5)
    try std.testing.expectEqual(@as(u32, 14), ksplitOfMax(5, 40, 80, 0, dense_ksplit_max));

    // shared_down (2560x640 -> 20 blocks, kt=10): k=4 gives 80 TGs = 1 exact wave (cost 3 vs old k=5 cost 4)
    try std.testing.expectEqual(@as(u32, 4), ksplitOfMax(20, 10, 80, 0, dense_ksplit_max));

    // Routed gate_up @ 1 tok (100 units, kt=40, cap=8): k=8 gives 800 TGs = 10 exact waves
    try std.testing.expectEqual(@as(u32, 8), ksplitOf(100, 40, 80, 0));

    // Routed down @ 1 tok (200 units, kt=10, cap=8): k=2 gives 400 TGs = 5 exact waves (fixes unbalanced [3,3,3,1])
    try std.testing.expectEqual(@as(u32, 2), ksplitOf(200, 10, 80, 0));
}

test "M4 (10c), M6 (12c), M5 Max (40c): no unnecessary splits on small GPUs and forced want respected" {
    // M4 (10c) and M6 (12c): 96 blocks already >= 8 * cores -> k=1 (zero reduce overhead)
    try std.testing.expectEqual(@as(u32, 1), ksplitOfMax(96, 40, 10, 0, dense_ksplit_max));
    try std.testing.expectEqual(@as(u32, 1), ksplitOfMax(96, 40, 12, 0, dense_ksplit_max));
    try std.testing.expectEqual(@as(u32, 1), ksplitOf(100, 40, 12, 0));
    // M6 out_proj (20, kt=96): k=6 gives 120 TGs = 10 exact waves on 12 cores
    try std.testing.expectEqual(@as(u32, 6), ksplitOfMax(20, 96, 12, 0, dense_ksplit_max));
    // M5 Max (40c): attn_q (96, kt=40) -> k=5 gives 480 TGs = 12 exact waves
    try std.testing.expectEqual(@as(u32, 5), ksplitOfMax(96, 40, 40, 0, dense_ksplit_max));
    try std.testing.expectEqual(@as(u32, 16), ksplitOfMax(20, 96, 40, 0, dense_ksplit_max));
    // Forced want > 0 is clamped and canonicalized (zero empty splits)
    try std.testing.expectEqual(@as(u32, 1), ksplitOf(20, 40, 80, 1));
    try std.testing.expectEqual(@as(u32, 5), ksplitOf(20, 10, 80, 8));
    // Invariant: returned k is always canonical (no empty trailing split) and <= min(kt, cap)
    for ([_]u32{ 10, 12, 40, 80 }) |cores| {
        for ([_]u32{ 3, 4, 5, 20, 48, 80, 96, 129, 200 }) |units| {
            for ([_]u32{ 1, 5, 10, 40, 96, 160 }) |kt| {
                const k = ksplitOfMax(units, kt, cores, 0, dense_ksplit_max);
                try std.testing.expect(k >= 1 and k <= @min(kt, dense_ksplit_max));
                try std.testing.expectEqual(k, canonicalSplits(kt, k));
            }
        }
    }
}
