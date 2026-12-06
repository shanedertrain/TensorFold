// Phase-5 DFlash2 kernels: TC m16n8k16 GQA 4:1 attend (merge-free when part_chunks==1) and 8-warp parallel walk.
#pragma once

#include "common/qmm_frag.cuh"

namespace ink2_df2 {

constexpr float kDf2Log2e = 1.4426950408889634f;
constexpr float kDf2Ln2 = 0.6931471805599453f;

__device__ __forceinline__ int df2Piece(int key, int c) { return key * kD + ((c ^ (key & 7)) << 3); }

__device__ __forceinline__ uint32_t df2Pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void loadKvTileP5(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ K_ring,
                                             const uint16_t* __restrict__ V_ring, const uint16_t* __restrict__ KB,
                                             const uint16_t* __restrict__ VB, const StreamDesc& st, int s, int kh,
                                             int block, uint32_t ring, uint32_t base, uint32_t last) {
    for (int e = static_cast<int>(threadIdx.x); e < 32 * (kD / 8); e += 64) {
        const int ki = e >> 4;
        const int pc = e & 15;
        const int col = pc * 8;
        const uint32_t key = base + static_cast<uint32_t>(ki);
        const bool in = key < last;
        const bool is_ctx = key < st.retained;
        const size_t krow = in ? (is_ctx ? static_cast<size_t>((st.lo + key) % ring)
                                         : static_cast<size_t>(s * block) + static_cast<size_t>(key - st.retained))
                               : 0u;
        const size_t off = (krow * kKVH + kh) * kD + col;
        const uint16_t* ksrc = (is_ctx ? K_ring : KB) + off;
        const uint16_t* vsrc = (is_ctx ? V_ring : VB) + off;
        tf_common::cp16z(ks + df2Piece(ki, pc), ksrc, in);
        tf_common::cp16z(vs + df2Piece(ki, pc), vsrc, in);
    }
    tf_common::cp_commit();
}

}  // namespace ink2_df2

// TC m16n8k16 GQA 4:1 DFlash2 attention: 2 warps cover 32 (row, head) pairs, direct BF16 out when part_chunks == 1.
extern "C" __global__ void __launch_bounds__(64) tf_ink2_df2_attend_p5(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KB, const uint16_t* __restrict__ VB,
    const ink2_df2::StreamDesc* __restrict__ streams, float* __restrict__ part, uint16_t* __restrict__ out,
    int layer, int rows, int block, uint32_t window, uint32_t ring, int part_chunks, float scale) {
    using namespace ink2_df2;
    const int kh = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y), chunk = static_cast<int>(blockIdx.z);
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, t = lane & 3;
    if (kh >= kKVH || s * block >= rows) return;
    const StreamDesc st = streams[s];
    const uint32_t keys = st.retained + static_cast<uint32_t>(block);
    const uint32_t first = static_cast<uint32_t>(chunk * kChunk);
    if (first >= keys) return;
    const uint32_t last = min(keys, first + static_cast<uint32_t>(kChunk));
    const uint16_t* K_ring = st.k_ring[layer];
    const uint16_t* V_ring = st.v_ring[layer];

    __shared__ __align__(16) uint16_t ks_s[2][32 * kD];
    __shared__ __align__(16) uint16_t vs_s[2][32 * kD];

    int b_idx[2], gh_idx[2], row_idx[2];
    bool ok[2];
    uint32_t row_lo[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int qi = warp * 16 + g + i * 8;
        b_idx[i] = qi >> 2;
        gh_idx[i] = qi & 3;
        row_idx[i] = s * block + b_idx[i];
        ok[i] = b_idx[i] < block && row_idx[i] < rows;
        const uint32_t reach = st.anchor + static_cast<uint32_t>(b_idx[i]) + 1u;
        row_lo[i] = max(st.from, reach > window ? reach - window : 0u);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            if (ok[i]) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    Q + (static_cast<size_t>(row_idx[i]) * kQH + kh * kG + gh_idx[i]) * kD + 16 * k + 2 * t);
                qa[k][i] = src[0];
                qa[k][i + 2] = src[4];
            } else {
                qa[k][i] = 0u;
                qa[k][i + 2] = 0u;
            }
        }
    }

    loadKvTileP5(ks_s[0], vs_s[0], K_ring, V_ring, KB, VB, st, s, kh, block, ring, first, last);

    float O[16][4];
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;

    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const float sc_log2 = scale * kDf2Log2e;

    for (uint32_t base = first; base < last; base += 32u) {
        const int cur = static_cast<int>((base - first) >> 5) & 1;
        const bool has_next = base + 32u < last;
        if (has_next) {
            loadKvTileP5(ks_s[cur ^ 1], vs_s[cur ^ 1], K_ring, V_ring, KB, VB, st, s, kh, block, ring, base + 32u, last);
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        const uint16_t* ks = ks_s[cur];
        const uint16_t* vs = vs_s[cur];
        float sc[4][4];
        for (int j = 0; j < 4; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, tf_common::smem(ks + df2Piece(8 * j + k_row, 2 * k + k_pc)));
                qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
            }
        }
        float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
        for (int j = 0; j < 4; ++j) {
            for (int e = 0; e < 4; ++e) {
                const int i = e >> 1;
                const uint32_t key = base + static_cast<uint32_t>(8 * j + 2 * t + (e & 1));
                const bool in_range = key < last;
                const bool is_ctx = key < st.retained;
                const bool live = ok[i] && in_range && (!is_ctx || (st.lo + key) >= row_lo[i]);
                sc[j][e] = live ? sc[j][e] * sc_log2 : -CUDART_INF_F;
                mx[i] = fmaxf(mx[i], sc[j][e]);
            }
        }
        float alpha[2], mu[2];
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float mn = fmaxf(m[i], mx[i]);
            mu[i] = (mn == -CUDART_INF_F) ? 0.0f : mn;
            alpha[i] = (m[i] == -CUDART_INF_F) ? 0.0f : exp2f(m[i] - mu[i]);
            m[i] = mn;
            l[i] *= alpha[i];
        }
        uint32_t pk[4][2];
        for (int j = 0; j < 4; ++j) {
            uint16_t p[4];
            for (int e = 0; e < 4; ++e) {
                const int i = e >> 1;
                const float pv = (sc[j][e] == -CUDART_INF_F) ? 0.0f : exp2f(sc[j][e] - mu[i]);
                p[e] = tobf(pv);
                l[i] += bf(p[e]);
            }
            pk[j][0] = df2Pack(p[0], p[1]);
            pk[j][1] = df2Pack(p[2], p[3]);
        }
        for (int n = 0; n < 16; ++n) {
            O[n][0] *= alpha[0];
            O[n][1] *= alpha[0];
            O[n][2] *= alpha[1];
            O[n][3] *= alpha[1];
        }
        for (int u = 0; u < 2; ++u) {
            const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                qmm_frag::ldmatrix4t(b, tf_common::smem(vs + df2Piece(16 * u + v_row, n + v_pc)));
                qmm_frag::mma(O[n], a0, a1, a2, a3, b[0], b[1]);
                qmm_frag::mma(O[n + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
        if (has_next) __syncthreads();
    }

    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!ok[i]) continue;
        if (part_chunks == 1 && out != nullptr) {
            const float inv = (l[i] == 0.0f) ? 0.0f : (1.0f / l[i]);
            uint16_t* dst = out + (static_cast<size_t>(row_idx[i]) * kQH + kh * kG + gh_idx[i]) * kD + 2 * t;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<uint32_t*>(dst + 8 * n) = df2Pack(tobf(O[n][2 * i] * inv), tobf(O[n][2 * i + 1] * inv));
            }
        } else {
            float* o = part + ((((static_cast<size_t>(row_idx[i]) * kKVH + kh) * part_chunks + chunk) * kG + gh_idx[i]) * kPart);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(o + 8 * n + 2 * t) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
            }
            if (t == 0) {
                o[kD] = (m[i] == -CUDART_INF_F) ? -CUDART_INF_F : (m[i] * kDf2Ln2);
                o[kD + 1] = l[i];
            }
        }
    }
}

// Phase-5 parallel DFlash2 selector walk: 8 warps score candidates in parallel with bit-exact chunk reduction order.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_walk_p5(
    const float* __restrict__ UV, const uint32_t* __restrict__ UI, const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, uint32_t* __restrict__ seq,
    int streams, int block, int slots, int rank, int top, uint32_t vocab, float softcap) {
    using namespace ink2_df2;
    const int s = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5, lane = t & 31, chunks = rank >> 5;
    if (s >= streams) return;
    __shared__ float ah_sh[256];
    __shared__ float cand_uv[kTopK];
    __shared__ float cand_sc[kTopK];
    __shared__ uint32_t cand_id[kTopK];
    __shared__ uint32_t prev;
    uint32_t* s_seq = seq + static_cast<size_t>(s) * block;
    if (t == 0) prev = s_seq[0];
    __syncthreads();
    for (int e = 0; e < slots; ++e) {
        if (prev >= vocab) {
            if (t == 0) s_seq[1 + e] = 0xffffffffu;
            __syncthreads();
            continue;
        }
        const size_t row = static_cast<size_t>(s) * slots + e;
        if (t < rank) ah_sh[t] = bfr(bf(__ldg(A + static_cast<size_t>(prev) * rank + t)) * bf(__ldg(H + row * rank + t)));
        if (t < top) {
            cand_id[t] = UI[row * top + t];
            cand_uv[t] = UV[row * top + t];
        }
        __syncthreads();
        for (int c = warp; c < top; c += 8) {
            const uint32_t cand = cand_id[c];
            float sc = cand_uv[c];
            if (cand < vocab) {
                const uint16_t* bp = B + static_cast<size_t>(cand) * rank;
                for (int k = 0; k < chunks; ++k) {
                    const int idx = k * 32 + lane;
                    sc += warp_sum(ah_sh[idx] * bf(__ldg(bp + idx)));
                }
            }
            if (lane == 0) cand_sc[c] = sc;
        }
        __syncthreads();
        if (t == 0) {
            float best = -CUDART_INF_F;
            uint32_t best_id = 0xffffffffu;
            for (int c = 0; c < top; ++c) {
                const uint32_t cand = cand_id[c];
                if (cand >= vocab) continue;
                float sc = cand_sc[c];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                if (isfinite(sc) && sc > best) {
                    best = sc;
                    best_id = cand;
                }
            }
            prev = best_id;
            s_seq[1 + e] = prev;
        }
        __syncthreads();
    }
}

// Fused widen BF16 embedding into FP32 residual + RMSNorm (layer 0 entry, bit-exact with widen_bf16 + norm).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_widen_norm_p5(
    const uint16_t* __restrict__ src, float* __restrict__ R, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int rows, int width, float eps) {
    using namespace ink2_df2;
    const int row = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    __shared__ float sh[8];
    const uint16_t* x = src + static_cast<size_t>(row) * width;
    float* r = R + static_cast<size_t>(row) * width;
    float sum = 0.0f;
    for (int i = t; i < width; i += 256) {
        const float v = bf(x[i]);
        r[i] = v;
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(block_sum_256(sum, sh) / static_cast<float>(width) + eps);
    uint16_t* y = out + static_cast<size_t>(row) * width;
    for (int i = t; i < width; i += 256) y[i] = tobf(bf(w[i]) * bfr(r[i] * inv));
}

// Fused conv(side=1) + residual add + RMSNorm (eliminates 10 launches and yc HBM traffic per round, bit-exact).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_conv1_norm_p5(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ D, const uint16_t* __restrict__ base,
    float* __restrict__ R, const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
    int rows, int width, int block, int groups, float eps) {
    using namespace ink2_df2;
    const int row = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    __shared__ float sh[8];
    const int gw = width / groups;
    const bool has_prev = (row % block) >= 1;
    const uint16_t* d = D + static_cast<size_t>(row) * 4 * groups + 2 * groups;
    const uint16_t* x0 = X + static_cast<size_t>(row) * width;
    const uint16_t* xp = has_prev ? (X + static_cast<size_t>(row - 1) * width) : x0;
    float* r = R + static_cast<size_t>(row) * width;
    float sum = 0.0f;
    for (int i = t; i < width; i += 256) {
        const int g = i / gw;
        const float c0 = bfr(bf(base[2 * width + i]) + bf(d[g]));
        const float c1 = bfr(bf(base[3 * width + i]) + bf(d[groups + g]));
        float yc = bfr(c0 * bf(x0[i]));
        if (has_prev) yc = bfr(yc + bfr(c1 * bf(xp[i])));
        const float v = bfr(r[i] + bfr(yc));
        r[i] = v;
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(block_sum_256(sum, sh) / static_cast<float>(width) + eps);
    uint16_t* y = out + static_cast<size_t>(row) * width;
    for (int i = t; i < width; i += 256) y[i] = tobf(bf(w[i]) * bfr(r[i] * inv));
}
