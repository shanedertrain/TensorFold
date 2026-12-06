// High-occupancy 2-stage cp.async global split-K attention for Inkling 2 (all 4 warps active, bit-exact).
#pragma once

namespace ink2 {

constexpr int kSkHalf = 32;
constexpr int kSkTile = kSkHalf * kDim;

__device__ __forceinline__ int skPiece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

__device__ __forceinline__ void skLoadHalf(uint16_t* dst, const uint16_t* __restrict__ src, size_t head_base,
                                           int ring, int kt_half, int k_lo, int k_hi) {
    const size_t slot0 = static_cast<size_t>(kt_half % ring);
    for (int e = threadIdx.x; e < kSkHalf * (kDim / 8); e += 128) {
        const int key = e >> 4, c = e & 15;
        const int kp = kt_half + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + c * 8 : head_base;
        tf_common::cp16z(dst + skPiece(key, c), src + at, in);
    }
    tf_common::cp_commit();
}

template <int WARPS_PER_M, bool KV_I8 = false>
__device__ __forceinline__ void attnSplitKBody(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
    float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int chunk,
    int c0, int chunks, float scale) {
    constexpr int kMGroups = 4 / WARPS_PER_M;
    constexpr int kNPerWarp = 16 / WARPS_PER_M;
    constexpr int kJPerHalf = 4 / WARPS_PER_M;
    constexpr int kJPerWarp = 2 * kJPerHalf;

    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_pos_min = s.p0 + m0 / group;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z) / subs;
    const int sub = static_cast<int>(blockIdx.z) % subs;
    const int b_lo = c * chunk + sub * kSub;
    const int b_hi = b_lo + kSub - 1;
    if (b_lo > tile_hi) return;

    __shared__ __align__(16) uint16_t buf[KV_I8 ? kSkTile : (2 * kSkTile)];
    __shared__ __align__(16) uint8_t qbuf[KV_I8 ? 2 : 1][KV_I8 ? (kSkHalf * kDim) : 1];
    __shared__ __align__(16) uint16_t sbuf[KV_I8 ? 2 : 1][KV_I8 ? kSkHalf : 1];
    __shared__ float sh_mx[kMGroups][16][WARPS_PER_M > 1 ? WARPS_PER_M : 1];
    __shared__ __align__(16) uint16_t sh_p[WARPS_PER_M > 1 ? kMGroups : 1][WARPS_PER_M > 1 ? 16 : 1][WARPS_PER_M > 1 ? kKeys : 1];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int mg = warp / WARPS_PER_M, mw = warp % WARPS_PER_M;
    const bool busy = m0 + mg * 16 < total;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;

    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = m0 + mg * 16 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? __ldg(src) : 0u;
            qa[k][i + 2] = ok[i] ? __ldg(src + 4) : 0u;
        }
    }

    float acc[kNPerWarp][4];
#pragma unroll
    for (int ni = 0; ni < kNPerWarp; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const uint8_t* kq = KV_I8 ? ink2kv8::qHeadPtr(kc, s.off, ring, kvh) : nullptr;
    const uint16_t* ks_p = KV_I8 ? ink2kv8::sHeadPtr(kc, s.off, kv_heads, ring, kvh) : nullptr;
    const uint8_t* vq = KV_I8 ? ink2kv8::qHeadPtr(vc, s.off, ring, kvh) : nullptr;
    const uint16_t* vs_p = KV_I8 ? ink2kv8::sHeadPtr(vc, s.off, kv_heads, ring, kvh) : nullptr;
    const int k_lo = b_lo, k_hi = min(b_hi, tile_hi);
    const int kt0 = k_lo & ~(kKeys - 1);
    const int n_base = mw * kNPerWarp;

    if constexpr (KV_I8) {
        ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[0], sbuf[0], kq, ks_p, ring, kt0, k_lo, k_hi);
        tf_common::cp_commit();
        ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[1], sbuf[1], kq, ks_p, ring, kt0 + kSkHalf, k_lo, k_hi);
        tf_common::cp_commit();
    } else {
        skLoadHalf(buf, kc, head_base, ring, kt0, k_lo, k_hi);
        skLoadHalf(buf + kSkTile, kc, head_base, ring, kt0 + kSkHalf, k_lo, k_hi);
    }

    for (int kt = kt0; kt <= k_hi; kt += kKeys) {
        const bool has_next = kt + kKeys <= k_hi;
        float sc[kJPerWarp][4];

        tf_common::cp_wait<1>();
        __syncthreads();
        if constexpr (KV_I8) {
            ink2kv8::unpackSwizI8<kSkHalf, 128>(buf, qbuf[0], sbuf[0], kt, k_lo, k_hi);
            __syncthreads();
            ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[0], sbuf[0], vq, vs_p, ring, kt, k_lo, k_hi);
            tf_common::cp_commit();
        }
        if (busy) {
            const uint16_t* ks0 = buf;
#pragma unroll
            for (int jj = 0; jj < kJPerHalf; ++jj) {
                const int jl = mw * kJPerHalf + jj;
                sc[jj][0] = sc[jj][1] = sc[jj][2] = sc[jj][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks0 + skPiece(8 * jl + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[jj], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[jj], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
        }
        if constexpr (!KV_I8) {
            __syncthreads();
            skLoadHalf(buf, vc, head_base, ring, kt, k_lo, k_hi);
        }

        tf_common::cp_wait<1>();
        __syncthreads();
        if constexpr (KV_I8) {
            ink2kv8::unpackSwizI8<kSkHalf, 128>(buf, qbuf[1], sbuf[1], kt + kSkHalf, k_lo, k_hi);
            __syncthreads();
            ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[1], sbuf[1], vq, vs_p, ring, kt + kSkHalf, k_lo, k_hi);
            tf_common::cp_commit();
        }
        float mx[2] = {-INFINITY, -INFINITY};
        if (busy) {
            const uint16_t* ks1 = KV_I8 ? buf : (buf + kSkTile);
#pragma unroll
            for (int jj = 0; jj < kJPerHalf; ++jj) {
                const int jl = mw * kJPerHalf + jj;
                const int idx = kJPerHalf + jj;
                sc[idx][0] = sc[idx][1] = sc[idx][2] = sc[idx][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks1 + skPiece(8 * jl + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[idx], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[idx], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            const bool no_bias = kt + kKeys - 1 + kExtent <= tile_pos_min && kt >= b_lo && kt + kKeys - 1 <= b_hi;
            if (no_bias) {
#pragma unroll
                for (int idx = 0; idx < kJPerWarp; ++idx) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        sc[idx][e] = ok[i] ? (sc[idx][e] * scale) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[idx][e]);
                    }
                }
            } else {
                const uint16_t* tb[2] = {tab + prow[0] * kExtent, tab + prow[1] * kExtent};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int jj = 0; jj < kJPerHalf; ++jj) {
                        const int idx = h * kJPerHalf + jj;
                        const int j = h * 4 + mw * kJPerHalf + jj;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp <= pos[i] && kp >= b_lo && kp <= b_hi;
                            const int d = pos[i] - kp;
                            const float bias = (live && d < kExtent) ? bf(__ldg(tb[i] + d)) : 0.0f;
                            sc[idx][e] = live ? (sc[idx][e] * scale + bias) * kLog2e : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[idx][e]);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                if constexpr (WARPS_PER_M > 1) {
                    if (t == 0) sh_mx[mg][g + 8 * i][mw] = mx[i];
                }
            }
        }
        __syncthreads();
        if constexpr (!KV_I8) skLoadHalf(buf + kSkTile, vc, head_base, ring, kt + kSkHalf, k_lo, k_hi);

        float alpha[2] = {1.0f, 1.0f};
        uint32_t pk[WARPS_PER_M == 1 ? 8 : 1][2];
        if (busy) {
            float mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (WARPS_PER_M > 1) {
                    float m_all = sh_mx[mg][g + 8 * i][0];
#pragma unroll
                    for (int w = 1; w < WARPS_PER_M; ++w) m_all = fmaxf(m_all, sh_mx[mg][g + 8 * i][w]);
                    mx[i] = m_all;
                }
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
            }
            if constexpr (WARPS_PER_M > 1) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int jj = 0; jj < kJPerHalf; ++jj) {
                        const int idx = h * kJPerHalf + jj;
                        const int j = h * 4 + mw * kJPerHalf + jj;
                        const int col = 8 * j + 2 * t;
                        sh_p[mg][g][col] = tobf(exp2f(sc[idx][0] - mu[0]));
                        sh_p[mg][g][col + 1] = tobf(exp2f(sc[idx][1] - mu[0]));
                        sh_p[mg][g + 8][col] = tobf(exp2f(sc[idx][2] - mu[1]));
                        sh_p[mg][g + 8][col + 1] = tobf(exp2f(sc[idx][3] - mu[1]));
                    }
                }
            } else {
                l[0] *= alpha[0];
                l[1] *= alpha[1];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint16_t pv[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        pv[e] = tobf(exp2f(sc[j][e] - mu[i]));
                        l[i] += bf(pv[e]);
                    }
                    pk[j][0] = pack(pv[0], pv[1]);
                    pk[j][1] = pack(pv[2], pv[3]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < kNPerWarp; ++ni) {
                acc[ni][0] *= alpha[0];
                acc[ni][1] *= alpha[0];
                acc[ni][2] *= alpha[1];
                acc[ni][3] *= alpha[1];
            }
        }

        tf_common::cp_wait<1>();
        __syncthreads();
        if constexpr (KV_I8) {
            ink2kv8::unpackSwizI8<kSkHalf, 128>(buf, qbuf[0], sbuf[0], kt, k_lo, k_hi);
            __syncthreads();
            if (has_next) ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[0], sbuf[0], kq, ks_p, ring, kt + kKeys, k_lo, k_hi);
            tf_common::cp_commit();
        }
        if (busy) {
            if constexpr (WARPS_PER_M > 1) {
                if (mw == 0) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        l[i] *= alpha[i];
                        const uint16_t* pr = sh_p[mg][g + 8 * i];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            l[i] += bf(pr[8 * j + 2 * t]);
                            l[i] += bf(pr[8 * j + 2 * t + 1]);
                        }
                    }
                }
            }
            const uint16_t* vs0 = buf;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t a0, a1, a2, a3;
                if constexpr (WARPS_PER_M > 1) {
                    const int koff = 16 * u + 2 * t;
                    a0 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g][koff]);
                    a1 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g + 8][koff]);
                    a2 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g][koff + 8]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g + 8][koff + 8]);
                } else {
                    a0 = pk[2 * u][0];
                    a1 = pk[2 * u][1];
                    a2 = pk[2 * u + 1][0];
                    a3 = pk[2 * u + 1][1];
                }
#pragma unroll
                for (int ni = 0; ni < kNPerWarp; ni += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs0 + skPiece(16 * u + v_row, n_base + ni + v_pc)));
                    qmm_frag::mma(acc[ni], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[ni + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if constexpr (!KV_I8) {
            __syncthreads();
            if (has_next) skLoadHalf(buf, kc, head_base, ring, kt + kKeys, k_lo, k_hi);
            else tf_common::cp_commit();
        }

        tf_common::cp_wait<1>();
        __syncthreads();
        if constexpr (KV_I8) {
            ink2kv8::unpackSwizI8<kSkHalf, 128>(buf, qbuf[1], sbuf[1], kt + kSkHalf, k_lo, k_hi);
            __syncthreads();
            if (has_next) ink2kv8::cpRowsI8<kSkHalf, 128>(qbuf[1], sbuf[1], kq, ks_p, ring, kt + kKeys + kSkHalf, k_lo, k_hi);
            tf_common::cp_commit();
        }
        if (busy) {
            const uint16_t* vs1 = KV_I8 ? buf : (buf + kSkTile);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t a0, a1, a2, a3;
                if constexpr (WARPS_PER_M > 1) {
                    const int koff = 32 + 16 * u + 2 * t;
                    a0 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g][koff]);
                    a1 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g + 8][koff]);
                    a2 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g][koff + 8]);
                    a3 = *reinterpret_cast<const uint32_t*>(&sh_p[mg][g + 8][koff + 8]);
                } else {
                    a0 = pk[4 + 2 * u][0];
                    a1 = pk[4 + 2 * u][1];
                    a2 = pk[4 + 2 * u + 1][0];
                    a3 = pk[4 + 2 * u + 1][1];
                }
#pragma unroll
                for (int ni = 0; ni < kNPerWarp; ni += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs1 + skPiece(16 * u + v_row, n_base + ni + v_pc)));
                    qmm_frag::mma(acc[ni], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[ni + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if constexpr (!KV_I8) {
            if (has_next) {
                __syncthreads();
                skLoadHalf(buf + kSkTile, kc, head_base, ring, kt + kKeys + kSkHalf, k_lo, k_hi);
            }
        }
    }
    tf_common::cp_wait<0>();

    if (!busy) return;
    if (mw == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = prow[i] * chunks + (c - c0) * subs + sub;
        if (mw == 0 && t == 0) part_ml[at] = make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 8 * n_base + 2 * t;
#pragma unroll
        for (int ni = 0; ni < kNPerWarp; ++ni) {
            *reinterpret_cast<float2*>(o + 8 * ni) = make_float2(acc[ni][2 * i], acc[ni][2 * i + 1]);
        }
    }
}

}  // namespace ink2

#define TF_INK2_SPLITK_ARGS                                                                                        \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,              \
        const uint16_t *__restrict__ tab, const Seg *__restrict__ segs, const int2 *__restrict__ tiles,            \
        float *__restrict__ part_o, float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk,    \
        int c0, int chunks, float scale
#define TF_INK2_SPLITK_PASS q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale

// Global split-K for <= 16 pairs/tile (M=1..5): 4 warps share 16 pairs, 4 CTAs/SM.
extern "C" __global__ void __launch_bounds__(128, 4) tf_ink2_attn_splitk_w4(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<4>(TF_INK2_SPLITK_PASS);
}

// Global split-K for <= 32 pairs/tile (M=6..10, e.g. M=8 draft verify): 2 warps/16 pairs, 4 CTAs/SM.
extern "C" __global__ void __launch_bounds__(128, 4) tf_ink2_attn_splitk_w2(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<2>(TF_INK2_SPLITK_PASS);
}

// Global split-K for <= 64 pairs/tile (M=11..64): 1 warp/16 pairs, 2-stage cp.async 16 KiB smem.
extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_attn_splitk_w1(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<1, false>(TF_INK2_SPLITK_PASS);
}

// Per-head symmetric INT8 global KV variants of split-K (halves HBM reads at long context).
extern "C" __global__ void __launch_bounds__(128, 4) tf_ink2_attn_splitk_w4_i8(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<4, true>(TF_INK2_SPLITK_PASS);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_ink2_attn_splitk_w2_i8(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<2, true>(TF_INK2_SPLITK_PASS);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_attn_splitk_w1_i8(TF_INK2_SPLITK_ARGS) {
    ink2::attnSplitKBody<1, true>(TF_INK2_SPLITK_PASS);
}
