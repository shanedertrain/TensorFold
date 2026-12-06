// Unified 64-key fast-ex2 prompt attention: 4w, 64k, 48.0/48.25 KiB SMEM, 168 regs, 0-spill, L1 rel_proj, INT8 KV.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ink2w3 {

using ink2p::Seg;
using ink2p::kDim;
using ink2p::kExtent;
using ink2p::kLog2e;
using ink2p::bf;
using ink2p::piece;

constexpr int kRelW3 = 16;
constexpr int kWarpsW3 = 4;
constexpr int kPairsW3 = kWarpsW3 * 16;   // 64 (row, head) pairs per CTA
constexpr int kThreadsW3 = kWarpsW3 * 32; // 128 threads per CTA
constexpr int kKeysW3 = 64;               // 64 keys per tile
constexpr int kTileW3 = kKeysW3 * kDim;   // 8192 bf16 = 16 KiB
// Dynamic SMEM: BF16 49,152 B (48.0 KiB); KV_I8 49,408 B (48.25 KiB) -> occ86=2 (3090), occ80=3 (170HX).
constexpr int kSmemBf16W3 = (kPairsW3 * kDim + 2 * kTileW3) * 2;
constexpr int kSmemI8W3 = (kPairsW3 * kDim + kTileW3) * 2 + 2 * (kKeysW3 * kDim + kKeysW3 * 2);

__device__ __forceinline__ float fast_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void divmod_grp(int x, int group, int& q, int& r) {
    if (group == 3) {
        q = static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(x)) * 0x55555556ull) >> 32);
        r = x - q * 3;
    } else {
        q = x / group;
        r = x - q * group;
    }
}

template <int KEYS, int THREADS>
__device__ __forceinline__ void cpTileFast(uint16_t* dst, const uint16_t* __restrict__ src, int ring, int slot0,
                                           int kt, int k_lo, int k_hi) {
    if (kt >= k_lo && kt + KEYS - 1 <= k_hi && slot0 + KEYS <= ring) {
        const uint16_t* base = src + static_cast<size_t>(slot0) * kDim;
#pragma unroll
        for (int e = static_cast<int>(threadIdx.x); e < KEYS * (kDim / 8); e += THREADS) {
            const int key = e >> 4, c = e & 15;
            tf_common::cp16(dst + piece(key, c), base + static_cast<size_t>(key) * kDim + c * 8);
        }
    } else {
#pragma unroll
        for (int e = static_cast<int>(threadIdx.x); e < KEYS * (kDim / 8); e += THREADS) {
            const int key = e >> 4, c = e & 15;
            const int kp = kt + key;
            const bool in = kp >= k_lo && kp <= k_hi;
            int sl = slot0 + key;
            if (sl >= ring) sl -= ring;
            const size_t at = in ? static_cast<size_t>(sl) * kDim + c * 8 : 0;
            tf_common::cp16z(dst + piece(key, c), src + at, in);
        }
    }
}

// Pack 2-chunk quad-shuffle routing for 1 row (shift = w_last - pos in {0..5}) into 16 bits (group >= 3).
__device__ __forceinline__ uint32_t packRoute2(int g, int t, int shift) {
    const int u0 = 2 * t + shift;
    const int u1 = u0 + 1;
    const uint32_t sl0 = static_cast<uint32_t>((g << 2) | ((u0 & 7) >> 1));
    const uint32_t sl1 = static_cast<uint32_t>((g << 2) | ((u1 & 7) >> 1));
    const uint32_t c0 = static_cast<uint32_t>(u0 >> 3);
    const uint32_t c1 = static_cast<uint32_t>(u1 >> 3);
    const uint32_t odd = static_cast<uint32_t>(shift & 1);
    return sl0 | (sl1 << 5) | (c0 << 10) | (c1 << 11) | (odd << 12);
}

__device__ __forceinline__ void shfl2(const float ba[4], uint32_t route,
                                      float& e00, float& e01, float& e10, float& e11) {
    const uint32_t r0 = route & 0xffffu;
    const uint32_t r1 = route >> 16;
    const int p0 = (r0 >> 12) & 1;
    const int p1 = (r1 >> 12) & 1;
    e00 = __shfl_sync(0xffffffffu, p0 ? ba[1] : ba[0], r0 & 31);
    e01 = __shfl_sync(0xffffffffu, p0 ? ba[0] : ba[1], (r0 >> 5) & 31);
    e10 = __shfl_sync(0xffffffffu, p1 ? ba[3] : ba[2], r1 & 31);
    e11 = __shfl_sync(0xffffffffu, p1 ? ba[2] : ba[3], (r1 >> 5) & 31);
}

__device__ __forceinline__ void loadProjB(const uint16_t* __restrict__ p_base, int d,
                                          uint32_t& b0, uint32_t& b1) {
    if (static_cast<uint32_t>(d) < static_cast<uint32_t>(kExtent)) {
        const uint32_t x0 = __ldg(p_base + d);
        const uint32_t x1 = __ldg(p_base + kExtent + d);
        const uint32_t x8 = __ldg(p_base + 8 * kExtent + d);
        const uint32_t x9 = __ldg(p_base + 9 * kExtent + d);
        b0 = x0 | (x1 << 16);
        b1 = x8 | (x9 << 16);
    } else {
        b0 = 0u;
        b1 = 0u;
    }
}

// Software-pipelined L1-direct 2-chunk TC rel_proj: 0 SMEM, 9 MMAs for 64 keys, 0 spills <= 168 regs (sm_80/86).
template <int kNj>
__device__ __forceinline__ void addRelL1Pipe(float sc[kNj][4], const uint32_t ra[4],
                                             const uint16_t* __restrict__ p_base, int d_top_g,
                                             uint32_t route, float scale) {
    const bool c00 = (route >> 10) & 1u, c01 = (route >> 11) & 1u;
    const bool c10 = (route >> 26) & 1u, c11 = (route >> 27) & 1u;

    uint32_t b0_cur, b1_cur, b0_nxt, b1_nxt;
    loadProjB(p_base, d_top_g, b0_cur, b1_cur);
    loadProjB(p_base, d_top_g - 8, b0_nxt, b1_nxt);

    float f00, f01, f10, f11;
    {
        float ba[4] = {};
        qmm_frag::mma(ba, ra[0], ra[1], ra[2], ra[3], b0_cur, b1_cur);
        shfl2(ba, route, f00, f01, f10, f11);
    }
    b0_cur = b0_nxt; b1_cur = b1_nxt;

#pragma unroll
    for (int j = 0; j < kNj; ++j) {
        if (j + 1 < kNj) {
            loadProjB(p_base, d_top_g - 8 * (j + 2), b0_nxt, b1_nxt);
        }
        float ba[4] = {};
        qmm_frag::mma(ba, ra[0], ra[1], ra[2], ra[3], b0_cur, b1_cur);
        b0_cur = b0_nxt; b1_cur = b1_nxt;

        float n00, n01, n10, n11;
        shfl2(ba, route, n00, n01, n10, n11);
        sc[j][0] = fmaf(sc[j][0], scale, c00 ? n00 : f00);
        sc[j][1] = fmaf(sc[j][1], scale, c01 ? n01 : f01);
        sc[j][2] = fmaf(sc[j][2], scale, c10 ? n10 : f10);
        sc[j][3] = fmaf(sc[j][3], scale, c11 ? n11 : f11);
        f00 = n00; f01 = n01; f10 = n10; f11 = n11;
    }
}

// Unified 64-key prompt attention (SLIDING or global BF16/INT8 KV with L1-direct rel_proj and scale-free INT8 unpack).
template <bool SLIDING, bool KV_I8 = false>
__device__ __forceinline__ void promptTileW3(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, int chunk, float scale, uint16_t* smem) {
    constexpr int kPairs = kPairsW3, kThreads = kThreadsW3, KEYS = kKeysW3;
    constexpr int kTile = kTileW3, kNj = KEYS / 8, kNu = KEYS / 16;

    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int m0 = bx * kPairs;
    if (m0 >= total) return;

    int q_tmp, r_tmp;
    divmod_grp(m0, group, q_tmp, r_tmp);
    const int tile_p0 = s.p0 + q_tmp;
    divmod_grp(min(m0 + kPairs - 1, total - 1), group, q_tmp, r_tmp);
    const int tile_hi = s.p0 + q_tmp;
    const int tile_lo = SLIDING ? max(0, tile_p0 - window + 1) : 0;
    const int kvh = static_cast<int>(blockIdx.y);
    const int b_lo = SLIDING ? (tile_lo & ~(KEYS - 1)) : 0;
    const int b_hi = SLIDING ? tile_hi : (chunk - 1);
    if (b_lo > tile_hi) return;
    const int k_lo = SLIDING ? tile_lo : b_lo;
    const int k_hi = min(b_hi, tile_hi);
    if (k_hi < b_lo) return;
    const int n_tiles = (k_hi - b_lo) / KEYS + 1;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    divmod_grp(w0, group, q_tmp, r_tmp);
    const int w_first = s.p0 + q_tmp;
    divmod_grp(min(w0 + 15, total - 1), group, q_tmp, r_tmp);
    const int w_last = s.p0 + q_tmp;
    const int w_lo = SLIDING ? max(0, w_first - window + 1) : 0;

    uint32_t pos_ok_pack = 0u;
    uint32_t route = 0u;
    uint32_t ra[4];

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        const bool oki = mr < total;
        int lr = 0, hr = 0;
        if (oki) divmod_grp(mr, group, lr, hr);
        const int posi = oki ? s.p0 + lr : tile_p0;
        pos_ok_pack |= (static_cast<uint32_t>(posi - tile_p0) & 63u) << (8 * i);
        pos_ok_pack |= static_cast<uint32_t>(oki) << (16 + i);
        const int shift = oki ? (w_last - posi) : 0;
        route |= packRoute2(g, t, shift) << (16 * i);

        const size_t pr = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hr;
        const uint32_t* rsrc = reinterpret_cast<const uint32_t*>(rel + pr * kRelW3 + 2 * t);
        ra[i] = oki ? rsrc[0] : 0u;
        ra[i + 2] = oki ? rsrc[4] : 0u;
    }

    uint16_t* qs = smem;
    uint16_t* ks = qs + kPairs * kDim;
    uint16_t* vs = KV_I8 ? ks : (ks + kTile);
    // For KV_I8: 2 raw i8 stages (K then V) + 256 B fp16 scales = 49,408 B (48.25 KiB) total.
    uint8_t* qst = reinterpret_cast<uint8_t*>(ks + kTile);
    uint16_t* sst = reinterpret_cast<uint16_t*>(qst + 2 * KEYS * kDim);

#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < kPairs * (kDim / 8); e += kThreads) {
        const int qr = e >> 4, c = e & 15;
        const int mr = m0 + qr;
        const bool in = mr < total;
        int lr = 0, hr = 0;
        if (in) divmod_grp(mr, group, lr, hr);
        const size_t pr = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hr;
        tf_common::cp16z(qs + piece(qr, c), q + (in ? pr * kDim + c * 8 : 0), in);
    }

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const uint16_t* kc_h = kc + head_base;
    const uint16_t* vc_h = vc + head_base;
    const uint8_t* kq = KV_I8 ? ink2kv8::qHeadPtr(kc, s.off, ring, kvh) : nullptr;
    const uint16_t* ks_p = KV_I8 ? ink2kv8::sHeadPtr(kc, s.off, kv_heads, ring, kvh) : nullptr;
    const uint8_t* vq = KV_I8 ? ink2kv8::qHeadPtr(vc, s.off, ring, kvh) : nullptr;
    const uint16_t* vs_p = KV_I8 ? ink2kv8::sHeadPtr(vc, s.off, kv_heads, ring, kvh) : nullptr;
    const uint16_t* p_base = proj + static_cast<size_t>(2 * t) * kExtent;

    float acc[16][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    const int kb_row = ((lane >> 4) << 3) | (lane & 7), kb_pc = (lane >> 3) & 1;
    const int v_row = lane & 15, v_pc = lane >> 4;

    int slot0 = b_lo % ring;
    if (n_tiles > 0) {
        if constexpr (KV_I8) {
            ink2kv8::cpRowsI8<KEYS, kThreads>(qst, sst, kq, ks_p, ring, b_lo, k_lo, k_hi);
        } else {
            cpTileFast<KEYS, kThreads>(ks, kc_h, ring, slot0, b_lo, k_lo, k_hi);
        }
    }
    tf_common::cp_commit();

    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * KEYS;
        int next_slot0 = slot0 + KEYS;
        if (next_slot0 >= ring) next_slot0 -= ring;

        tf_common::cp_wait<0>();
        __syncthreads();

        if constexpr (KV_I8) {
            ink2kv8::cpRowsI8<KEYS, kThreads>(qst + KEYS * kDim, sst + KEYS, vq, vs_p, ring, kt, k_lo, k_hi);
            tf_common::cp_commit();
            ink2kv8::unpackSwizI8NoScale<KEYS, kThreads>(ks, qst);
            __syncthreads();
        } else {
            cpTileFast<KEYS, kThreads>(vs, vc_h, ring, slot0, kt, k_lo, k_hi);
            tf_common::cp_commit();
        }

        const bool active = busy && kt <= w_last && (!SLIDING || kt + KEYS - 1 >= w_lo);
        uint32_t pk[kNj][2];
        float alpha[2];

        if (active) {
            float sc[kNj][4];
#pragma unroll
            for (int j = 0; j < kNj; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;

            uint32_t qa_cur[4], kb_cur[4], kb_nxt[4];
            qmm_frag::ldmatrix4(qa_cur, tf_common::smem(qs + piece(warp * 16 + v_row, v_pc)));
            qmm_frag::ldmatrix4(kb_cur, tf_common::smem(ks + piece(kb_row, kb_pc)));
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t qa_nxt[4];
                if (k + 1 < 8)
                    qmm_frag::ldmatrix4(qa_nxt, tf_common::smem(qs + piece(warp * 16 + v_row, 2 * (k + 1) + v_pc)));
#pragma unroll
                for (int j = 0; j < kNj; j += 2) {
                    if (j + 2 < kNj) {
                        qmm_frag::ldmatrix4(kb_nxt, tf_common::smem(ks + piece(8 * (j + 2) + kb_row, 2 * k + kb_pc)));
                    } else if (k + 1 < 8) {
                        qmm_frag::ldmatrix4(kb_nxt, tf_common::smem(ks + piece(kb_row, 2 * (k + 1) + kb_pc)));
                    }
                    qmm_frag::mma(sc[j], qa_cur[0], qa_cur[1], qa_cur[2], qa_cur[3], kb_cur[0], kb_cur[1]);
                    qmm_frag::mma(sc[j + 1], qa_cur[0], qa_cur[1], qa_cur[2], qa_cur[3], kb_cur[2], kb_cur[3]);
                    kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1]; kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
                }
                if (k + 1 < 8) {
                    qa_cur[0] = qa_nxt[0]; qa_cur[1] = qa_nxt[1]; qa_cur[2] = qa_nxt[2]; qa_cur[3] = qa_nxt[3];
                }
            }

            const bool w_has_rel = (w_last - kt >= 0) && (w_first - (kt + KEYS - 1) < kExtent);
            if constexpr (KV_I8) {
                const __half2* sk_h2 = reinterpret_cast<const __half2*>(sst);
                if (w_has_rel) {
#pragma unroll
                    for (int j = 0; j < kNj; ++j) {
                        const float2 skf = __half22float2(sk_h2[4 * j + t]);
                        sc[j][0] *= skf.x; sc[j][1] *= skf.y;
                        sc[j][2] *= skf.x; sc[j][3] *= skf.y;
                    }
                    addRelL1Pipe<kNj>(sc, ra, p_base, (w_last - kt) - g, route, scale);
                } else {
#pragma unroll
                    for (int j = 0; j < kNj; ++j) {
                        const float2 skf = __half22float2(sk_h2[4 * j + t]);
                        const float s0 = skf.x * scale, s1 = skf.y * scale;
                        sc[j][0] *= s0; sc[j][1] *= s1;
                        sc[j][2] *= s0; sc[j][3] *= s1;
                    }
                }
            } else {
                if (w_has_rel) {
                    addRelL1Pipe<kNj>(sc, ra, p_base, (w_last - kt) - g, route, scale);
                } else {
#pragma unroll
                    for (int j = 0; j < kNj; ++j) {
                        sc[j][0] *= scale; sc[j][1] *= scale;
                        sc[j][2] *= scale; sc[j][3] *= scale;
                    }
                }
            }

            float mx[2] = {-INFINITY, -INFINITY};
            const bool all_live = full && (!SLIDING || kt >= max(0, w_last - window + 1)) &&
                                  kt + KEYS - 1 <= w_first && (!KV_I8 || kt + KEYS - 1 <= k_hi);
            if (all_live) {
#pragma unroll
                for (int j = 0; j < kNj; ++j) {
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                int p0_r = tile_p0 + static_cast<int>(pos_ok_pack & 63u);
                int p1_r = tile_p0 + static_cast<int>((pos_ok_pack >> 8) & 63u);
                if constexpr (KV_I8) {
                    p0_r = min(p0_r, k_hi);
                    p1_r = min(p1_r, k_hi);
                }
                const bool ok0 = (pos_ok_pack >> 16) & 1u;
                const bool ok1 = (pos_ok_pack >> 17) & 1u;
                const int lo0 = SLIDING ? max(0, p0_r - window + 1) : 0;
                const int lo1 = SLIDING ? max(0, p1_r - window + 1) : 0;
#pragma unroll
                for (int j = 0; j < kNj; ++j) {
                    const int kp0 = kt + 8 * j + 2 * t;
                    if (!(ok0 && kp0 >= lo0 && kp0 <= p0_r)) sc[j][0] = -INFINITY;
                    if (!(ok0 && kp0 + 1 >= lo0 && kp0 + 1 <= p0_r)) sc[j][1] = -INFINITY;
                    if (!(ok1 && kp0 >= lo1 && kp0 <= p1_r)) sc[j][2] = -INFINITY;
                    if (!(ok1 && kp0 + 1 >= lo1 && kp0 + 1 <= p1_r)) sc[j][3] = -INFINITY;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            }

            float neg_mu_l2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                const float mu = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = fast_ex2((m[i] - mu) * kLog2e);
                neg_mu_l2[i] = -mu * kLog2e;
                m[i] = mn;
                l[i] *= alpha[i];
            }
#pragma unroll
            for (int j = 0; j < kNj; ++j) {
                const float e0 = fast_ex2(fmaf(sc[j][0], kLog2e, neg_mu_l2[0]));
                const float e1 = fast_ex2(fmaf(sc[j][1], kLog2e, neg_mu_l2[0]));
                const float e2 = fast_ex2(fmaf(sc[j][2], kLog2e, neg_mu_l2[1]));
                const float e3 = fast_ex2(fmaf(sc[j][3], kLog2e, neg_mu_l2[1]));
                l[0] += e0 + e1;
                l[1] += e2 + e3;
                pk[j][0] = pack_bf16x2(e0, e1);
                pk[j][1] = pack_bf16x2(e2, e3);
            }
        }

        tf_common::cp_wait<0>();
        __syncthreads();

        if constexpr (KV_I8) {
            // CTA-uniform tail-scale zeroing guards against NaNs in uninitialized ring tail slots.
            if (kt + KEYS - 1 > k_hi) {
                if (static_cast<int>(threadIdx.x) < KEYS && kt + static_cast<int>(threadIdx.x) > k_hi) {
                    sst[KEYS + threadIdx.x] = 0u;
                }
                __syncthreads();
            }
            if (it + 1 < n_tiles) {
                ink2kv8::cpRowsI8<KEYS, kThreads>(qst, sst, kq, ks_p, ring, kt + KEYS, k_lo, k_hi);
                tf_common::cp_commit();
            }
            ink2kv8::unpackSwizI8NoScale<KEYS, kThreads>(vs, qst + KEYS * kDim);
            if (active) {
                const __half2* sv_h2 = reinterpret_cast<const __half2*>(sst + KEYS);
#pragma unroll
                for (int j = 0; j < kNj; ++j) {
                    const float2 svf = __half22float2(sv_h2[4 * j + t]);
                    const __nv_bfloat162 sv_bf = __floats2bfloat162_rn(svf.x, svf.y);
                    const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&pk[j][0]), sv_bf);
                    const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&pk[j][1]), sv_bf);
                    pk[j][0] = *reinterpret_cast<const uint32_t*>(&p0);
                    pk[j][1] = *reinterpret_cast<const uint32_t*>(&p1);
                }
            }
            __syncthreads();
        } else {
            if (it + 1 < n_tiles) {
                cpTileFast<KEYS, kThreads>(ks, kc_h, ring, next_slot0, kt + KEYS, k_lo, k_hi);
                tf_common::cp_commit();
            }
        }
        slot0 = next_slot0;

        if (active) {
            if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
                }
            }
            uint32_t b_cur[4], b_nxt[4];
            qmm_frag::ldmatrix4t(b_cur, tf_common::smem(vs + piece(v_row, v_pc)));
#pragma unroll
            for (int u = 0; u < kNu; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    if (n + 2 < 16) {
                        qmm_frag::ldmatrix4t(b_nxt, tf_common::smem(vs + piece(16 * u + v_row, (n + 2) + v_pc)));
                    } else if (u + 1 < kNu) {
                        qmm_frag::ldmatrix4t(b_nxt, tf_common::smem(vs + piece(16 * (u + 1) + v_row, v_pc)));
                    }
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b_cur[0], b_cur[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b_cur[2], b_cur[3]);
                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                }
            }
        }
    }

    if (busy) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool oki = (pos_ok_pack >> (16 + i)) & 1u;
        const int posi = tile_p0 + static_cast<int>((pos_ok_pack >> (8 * i)) & 63u);
        if (!oki || b_lo > posi) continue;
        const int mr = w0 + g + i * 8;
        int lr, hr;
        divmod_grp(mr, group, lr, hr);
        const size_t pr = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + hr;
        const float sk = bf(__ldg(sink + pr));
        const float mf = fmaxf(m[i], sk);
        const float a = fast_ex2((m[i] - mf) * kLog2e);
        const float inv_d = a * fast_rcp(l[i] * a + fast_ex2((sk - mf) * kLog2e));
        const uint16_t* gp = gate + pr * kDim + 2 * t;
        uint16_t* op = out + pr * kDim + 2 * t;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * n));
            const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
            const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
            const float y0 = (acc[n][2 * i] * inv_d) * fast_rcp(1.0f + fast_ex2(-gv0 * kLog2e));
            const float y1 = (acc[n][2 * i + 1] * inv_d) * fast_rcp(1.0f + fast_ex2(-gv1 * kLog2e));
            *reinterpret_cast<uint32_t*>(op + 8 * n) = pack_bf16x2(y0, y1);
        }
    }
}

}  // namespace ink2w3

// Sliding-window 64-key fast-ex2 prompt attention (4w, 64k, 48 KiB, 168 regs, 0-spill, occ86=2, occ80=3).
extern "C" __global__ void __launch_bounds__(ink2w3::kThreadsW3, 3) tf_ink2_attn_prompt_sliding_w3(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const ink2p::Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2w3::promptTileW3<true, false>(q, kc, vc, rel, proj, segs, sink, gate, out, heads, kv_heads, ring, window, 256, scale, smem);
}

// Global BF16 64-key fast-ex2 prompt attention (4w, 64k, 48 KiB, 168 regs, 0-spill, occ86=2, occ80=3).
extern "C" __global__ void __launch_bounds__(ink2w3::kThreadsW3, 3) tf_ink2_attn_prompt_w3(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const ink2p::Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int chunk, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2w3::promptTileW3<false, false>(q, kc, vc, rel, proj, segs, sink, gate, out, heads, kv_heads, ring, 0, chunk, scale, smem);
}

// Global INT8 KV 64-key fast-ex2 prompt attention (4w, 64k, 48.25 KiB, 168 regs, 0-spill, occ86=2, occ80=3).
extern "C" __global__ void __launch_bounds__(ink2w3::kThreadsW3, 3) tf_ink2_attn_prompt_w3_i8(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const ink2p::Seg* __restrict__ segs,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int chunk, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2w3::promptTileW3<false, true>(q, kc, vc, rel, proj, segs, sink, gate, out, heads, kv_heads, ring, 0, chunk, scale, smem);
}
