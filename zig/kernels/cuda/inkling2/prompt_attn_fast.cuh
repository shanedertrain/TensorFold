// Fast 4-warp, 32-key, 48 KiB 0-spill occ86=2 direct online-softmax fused prompt attention (bf16 & int8 KV).
#pragma once

namespace ink2p {

template <int kKeysF, int kThreadsF>
__device__ __forceinline__ void loadTileF(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                          const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                          int k_lo, int k_hi) {
    const size_t slot0 = static_cast<size_t>(kt % ring);
#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < kKeysF * (kDim / 8); e += kThreadsF) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
        tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
    }
    tf_common::cp_commit();
}

template <bool SLIDING, bool KV_I8 = false>
__device__ __forceinline__ void promptTileFast(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                               const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                               const Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
                                               const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
                                               int heads, int kv_heads, int ring, int window, int chunk, float scale,
                                               uint16_t* smem) {
    constexpr int kPairsF = 64, kThreadsF = 128, kKeysF = 32, kStagesF = 3;
    constexpr int kTileF = kKeysF * kDim, kStageF = 2 * kTileF;
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int m0 = bx * kPairsF;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairsF - 1, total - 1) / group;
    const int tile_lo = SLIDING ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int kvh = blockIdx.y;
    const int b_lo = SLIDING ? (tile_lo & ~(kKeysF - 1)) : 0;
    const int b_hi = SLIDING ? tile_hi : (chunk - 1);
    if (b_lo > tile_hi) return;
    const int k_lo = SLIDING ? tile_lo : b_lo;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeysF + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    const int w_lo = SLIDING ? max(0, w_first - window + 1) : 0;
    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = SLIDING ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const float sc_log2e = scale * kLog2e;
    const uint8_t* kq = KV_I8 ? ink2kv8::qHeadPtr(kc, s.off, ring, kvh) : nullptr;
    const uint16_t* ks_p = KV_I8 ? ink2kv8::sHeadPtr(kc, s.off, kv_heads, ring, kvh) : nullptr;
    const uint8_t* vq = KV_I8 ? ink2kv8::qHeadPtr(vc, s.off, ring, kvh) : nullptr;
    const uint16_t* vs_p = KV_I8 ? ink2kv8::sHeadPtr(vc, s.off, kv_heads, ring, kvh) : nullptr;
    uint8_t* qst = reinterpret_cast<uint8_t*>(smem + kStageF);
    uint16_t* sst = reinterpret_cast<uint16_t*>(qst + 2 * 2 * kKeysF * kDim);
    constexpr int kQStageF = 2 * kKeysF * kDim;
    if constexpr (KV_I8) {
        if (n_tiles > 0) {
            ink2kv8::cpRowsI8<kKeysF, kThreadsF>(qst, sst, kq, ks_p, ring, b_lo, k_lo, k_hi);
            ink2kv8::cpRowsI8<kKeysF, kThreadsF>(qst + kKeysF * kDim, sst + kKeysF, vq, vs_p, ring, b_lo, k_lo, k_hi);
            tf_common::cp_commit();
        }
    } else {
        for (int st = 0; st < kStagesF - 1; ++st) {
            if (st < n_tiles) loadTileF<kKeysF, kThreadsF>(smem + st * kStageF, smem + st * kStageF + kTileF, kc, vc, head_base, ring, b_lo + st * kKeysF, k_lo, k_hi);
            else tf_common::cp_commit();
        }
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeysF;
        const uint16_t* ks;
        const uint16_t* vs;
        if constexpr (KV_I8) {
            tf_common::cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) {
                const int nxt = (it + 1) & 1, nkt = kt + kKeysF;
                ink2kv8::cpRowsI8<kKeysF, kThreadsF>(qst + nxt * kQStageF, sst + nxt * (2 * kKeysF), kq, ks_p, ring, nkt, k_lo, k_hi);
                ink2kv8::cpRowsI8<kKeysF, kThreadsF>(qst + nxt * kQStageF + kKeysF * kDim, sst + nxt * (2 * kKeysF) + kKeysF, vq, vs_p, ring, nkt, k_lo, k_hi);
                tf_common::cp_commit();
            }
            const int cur = it & 1;
            ink2kv8::unpackSwizI8<kKeysF, kThreadsF>(smem, qst + cur * kQStageF, sst + cur * (2 * kKeysF), kt, k_lo, k_hi);
            ink2kv8::unpackSwizI8<kKeysF, kThreadsF>(smem + kTileF, qst + cur * kQStageF + kKeysF * kDim, sst + cur * (2 * kKeysF) + kKeysF, kt, k_lo, k_hi);
            __syncthreads();
            ks = smem;
            vs = smem + kTileF;
        } else {
            tf_common::cp_wait<kStagesF - 2>();
            __syncthreads();
            if (it + kStagesF - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + kStagesF - 1) % kStagesF) * kStageF;
                loadTileF<kKeysF, kThreadsF>(nx, nx + kTileF, kc, vc, head_base, ring, kt + (kStagesF - 1) * kKeysF, k_lo, k_hi);
            } else {
                tf_common::cp_commit();
            }
            ks = smem + (it % kStagesF) * kStageF;
            vs = ks + kTileF;
        }
        if (busy && kt <= w_last && (!SLIDING || kt + kKeysF - 1 >= w_lo)) {
            float sc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (!SLIDING && full && kt + kKeysF - 1 + kExtent <= w_first) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sc[j][0] *= sc_log2e; sc[j][1] *= sc_log2e;
                    sc[j][2] *= sc_log2e; sc[j][3] *= sc_log2e;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else if (SLIDING && full && window <= kExtent && kt >= max(0, w_last - window + 1) && kt + kKeysF - 1 <= w_first) {
                const uint16_t* tb0 = tab + prow[0] * kExtent;
                const uint16_t* tb1 = tab + prow[1] * kExtent;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kp0 = kt + 8 * j + 2 * t;
                    sc[j][0] = sc[j][0] * sc_log2e + bf(__ldg(tb0 + (pos[0] - kp0))) * kLog2e;
                    sc[j][1] = sc[j][1] * sc_log2e + bf(__ldg(tb0 + (pos[0] - kp0 - 1))) * kLog2e;
                    sc[j][2] = sc[j][2] * sc_log2e + bf(__ldg(tb1 + (pos[1] - kp0))) * kLog2e;
                    sc[j][3] = sc[j][3] * sc_log2e + bf(__ldg(tb1 + (pos[1] - kp0 - 1))) * kLog2e;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                const uint16_t* tb[2] = {tab + prow[0] * kExtent, tab + prow[1] * kExtent};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= lo[i] && kp <= pos[i];
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(__ldg(tb[i] + d)) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t p0 = tobf(exp2f(sc[j][0] - mu[0])), p1 = tobf(exp2f(sc[j][1] - mu[0]));
                const uint16_t p2 = tobf(exp2f(sc[j][2] - mu[1])), p3 = tobf(exp2f(sc[j][3] - mu[1]));
                l[0] += bf(p0) + bf(p1);
                l[1] += bf(p2) + bf(p3);
                pk[j][0] = pack(p0, p1);
                pk[j][1] = pack(p2, p3);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
    }
    if (busy) {
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || b_lo > pos[i]) continue;
        const float sk = bf(__ldg(sink + prow[i])) * kLog2e;
        const float mf = fmaxf(m[i], sk);
        const float a = exp2f(m[i] - mf);
        const float inv_d = a / (l[i] * a + exp2f(sk - mf));
        const uint16_t* gp = gate + prow[i] * kDim + 2 * t;
        uint16_t* op = out + prow[i] * kDim + 2 * t;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * n));
            const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
            const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
            const uint16_t r0 = tobf((acc[n][2 * i] * inv_d) * (1.0f / (1.0f + expf(-gv0))));
            const uint16_t r1 = tobf((acc[n][2 * i + 1] * inv_d) * (1.0f / (1.0f + expf(-gv1))));
            *reinterpret_cast<uint32_t*>(op + 8 * n) = pack(r0, r1);
        }
    }
}

}  // namespace ink2p
