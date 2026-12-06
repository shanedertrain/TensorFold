// Fast Inkling-2-Mini DFlash2 kernels: shared-tile cp.async attend, parallel bitonic topk16, and indirect ctx_kv.
#pragma once

#include "common/cp_async.cuh"

namespace ink2_df2 {

constexpr int kFastPad = kD + 8;
constexpr int kTopKParts = 32;

__device__ __forceinline__ void load_kv_tile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ K_ring,
                                             const uint16_t* __restrict__ V_ring, const uint16_t* __restrict__ KB,
                                             const uint16_t* __restrict__ VB, const StreamDesc& st, int s, int kh,
                                             int block, uint32_t ring, uint32_t base, uint32_t last) {
    for (int e = threadIdx.x; e < 32 * (kD / 8); e += 256) {
        const int ki = e >> 4;
        const int col = (e & 15) * 8;
        const uint32_t key = base + static_cast<uint32_t>(ki);
        const bool in = key < last;
        const bool is_ctx = key < st.retained;
        const size_t krow = in ? (is_ctx ? static_cast<size_t>((st.lo + key) % ring)
                                         : static_cast<size_t>(s * block) + static_cast<size_t>(key - st.retained))
                               : 0u;
        const size_t off = (krow * kKVH + kh) * kD + col;
        const uint16_t* ksrc = (is_ctx ? K_ring : KB) + off;
        const uint16_t* vsrc = (is_ctx ? V_ring : VB) + off;
        tf_common::cp16z(ks + ki * kFastPad + col, ksrc, in);
        tf_common::cp16z(vs + ki * kD + col, vsrc, in);
    }
    tf_common::cp_commit();
}

__device__ __forceinline__ void bitonic_cmp(float& v, uint32_t& id, int lane, int dist, bool desc) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, dist);
    const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, dist);
    const bool take_hi = ((lane & dist) == 0) == desc;
    if (take_hi ? beats(ov, oi, v, id) : beats(v, id, ov, oi)) {
        v = ov;
        id = oi;
    }
}

__device__ __forceinline__ void warp_sort32_desc(float& v, uint32_t& id, int lane) {
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool desc = (lane & sz) == 0;
#pragma unroll
        for (int dist = sz >> 1; dist > 0; dist >>= 1) bitonic_cmp(v, id, lane, dist, desc);
    }
}

__device__ __forceinline__ void warp_merge16(float& rv, uint32_t& ri, float nv, uint32_t ni, int lane) {
    const float bv = __shfl_sync(0xffffffffu, nv, 31 - lane);
    const uint32_t bi = __shfl_sync(0xffffffffu, ni, 31 - lane);
    float mv = lane < 16 ? rv : bv;
    uint32_t mi = lane < 16 ? ri : bi;
#pragma unroll
    for (int dist = 16; dist > 0; dist >>= 1) bitonic_cmp(mv, mi, lane, dist, true);
    if (lane < 16) {
        rv = mv;
        ri = mi;
    }
}

__device__ __forceinline__ void warp_offer32(float& rv, uint32_t& ri, float val, uint32_t uid, int lane, int k) {
    const float thr_v = __shfl_sync(0xffffffffu, rv, k - 1);
    const uint32_t thr_i = __shfl_sync(0xffffffffu, ri, k - 1);
    if (!__any_sync(0xffffffffu, beats(val, uid, thr_v, thr_i))) return;
    warp_sort32_desc(val, uid, lane);
    warp_merge16(rv, ri, val, uid, lane);
}

}  // namespace ink2_df2

// Indirect ctx_kv reading ring pointers and pos0 from StreamDesc so absorbRows can be CUDA-graphed.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_df2_ctx_kv_indirect(
    const uint16_t* __restrict__ KV_raw, const uint16_t* __restrict__ kw,
    const ink2_df2::StreamDesc* __restrict__ desc, int layer, int rows, uint32_t ring, float eps, float theta) {
    using namespace ink2_df2;
    __shared__ float nrm[kD];
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (head >= kKVH || row >= rows) return;
    const StreamDesc st = *desc;
    const uint32_t pos = st.anchor + static_cast<uint32_t>(row);
    const size_t slot = pos % ring;
    const uint16_t* rbase = KV_raw + static_cast<size_t>(row) * (2 * kKVH * kD);
    const uint16_t* ks = rbase + head * kD;
    uint16_t* kd = const_cast<uint16_t*>(st.k_ring[layer]) + (slot * kKVH + head) * kD;
    head_norm_rope(ks, kw, pos, eps, theta, kd, nrm, lane);
    const uint16_t* vs = rbase + (kKVH + head) * kD;
    uint16_t* vd = const_cast<uint16_t*>(st.v_ring[layer]) + (slot * kKVH + head) * kD;
#pragma unroll
    for (int j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

// Shared-tile cp.async GQA 4:1 attention: 8 warps share 32-key K/V tiles across all block rows (bit-exact).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_attend_fast(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KB, const uint16_t* __restrict__ VB,
    const ink2_df2::StreamDesc* __restrict__ streams, float* __restrict__ part,
    int layer, int rows, int block, uint32_t window, uint32_t ring, int part_chunks, float scale) {
    using namespace ink2_df2;
    const int kh = blockIdx.x, s = blockIdx.y, chunk = blockIdx.z;
    const int b = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (kh >= kKVH || s * block >= rows) return;
    const StreamDesc st = streams[s];
    const uint32_t keys = st.retained + static_cast<uint32_t>(block);
    const uint32_t first = static_cast<uint32_t>(chunk * kChunk);
    if (first >= keys) return;
    const uint32_t last = min(keys, first + static_cast<uint32_t>(kChunk));
    const int row = s * block + b;
    const bool active = b < block && row < rows;
    const uint32_t reach = st.anchor + static_cast<uint32_t>(b) + 1u;
    const uint32_t row_lo = max(st.from, reach > window ? reach - window : 0u);
    const uint16_t* K_ring = st.k_ring[layer];
    const uint16_t* V_ring = st.v_ring[layer];

    __shared__ __align__(16) uint16_t ks_s[2][32 * kFastPad];
    __shared__ __align__(16) uint16_t vs_s[2][32 * kD];
    __shared__ __align__(16) uint16_t qs[8][kG][kD];

    if (active) {
        const uint16_t* q_src = Q + (static_cast<size_t>(row) * kQH + kh * kG) * kD;
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            *reinterpret_cast<uint2*>(&qs[b][g][lane * 4]) =
                __ldg(reinterpret_cast<const uint2*>(q_src + g * kD + lane * 4));
        }
    }
    load_kv_tile(ks_s[0], vs_s[0], K_ring, V_ring, KB, VB, st, s, kh, block, ring, first, last);

    float out[kG][4];
    float maximum[kG], total[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        maximum[g] = -CUDART_INF_F;
        total[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[g][j] = 0.0f;
    }

    for (uint32_t base = first; base < last; base += 32u) {
        const int cur = static_cast<int>((base - first) >> 5) & 1;
        const bool has_next = base + 32u < last;
        if (has_next) {
            load_kv_tile(ks_s[cur ^ 1], vs_s[cur ^ 1], K_ring, V_ring, KB, VB, st, s, kh, block, ring, base + 32u,
                         last);
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        if (active) {
            const uint32_t key = base + static_cast<uint32_t>(lane);
            const bool in_range = key < last;
            const bool is_ctx = key < st.retained;
            const bool live = in_range && (!is_ctx || (st.lo + key) >= row_lo);
            float dot[kG] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (in_range) {
                const uint16_t* krow = ks_s[cur] + lane * kFastPad;
#pragma unroll
                for (int d = 0; d < kD; d += 8) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(krow + d);
                    const float k0 = bf(static_cast<uint16_t>(kv.x & 0xffffu));
                    const float k1 = bf(static_cast<uint16_t>(kv.x >> 16));
                    const float k2 = bf(static_cast<uint16_t>(kv.y & 0xffffu));
                    const float k3 = bf(static_cast<uint16_t>(kv.y >> 16));
                    const float k4 = bf(static_cast<uint16_t>(kv.z & 0xffffu));
                    const float k5 = bf(static_cast<uint16_t>(kv.z >> 16));
                    const float k6 = bf(static_cast<uint16_t>(kv.w & 0xffffu));
                    const float k7 = bf(static_cast<uint16_t>(kv.w >> 16));
#pragma unroll
                    for (int g = 0; g < kG; ++g) {
                        const uint4 qv = *reinterpret_cast<const uint4*>(&qs[b][g][d]);
                        float dg = dot[g];
                        dg = fmaf(bf(static_cast<uint16_t>(qv.x & 0xffffu)), k0, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.x >> 16)), k1, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.y & 0xffffu)), k2, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.y >> 16)), k3, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.z & 0xffffu)), k4, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.z >> 16)), k5, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.w & 0xffffu)), k6, dg);
                        dg = fmaf(bf(static_cast<uint16_t>(qv.w >> 16)), k7, dg);
                        dot[g] = dg;
                    }
                }
            }
            float p[kG];
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float score = live ? dot[g] * scale : -CUDART_INF_F;
                const bool has_nan = __any_sync(0xffffffffu, isnan(score)) || isnan(maximum[g]);
                const float next = has_nan ? CUDART_NAN_F : fmaxf(maximum[g], warp_max(score));
                const float old_w = maximum[g] == -CUDART_INF_F ? 0.0f : expf(maximum[g] - next);
                p[g] = live ? expf(score - next) : 0.0f;
                total[g] = fmaf(total[g], old_w, warp_sum(p[g]));
#pragma unroll
                for (int j = 0; j < 4; ++j) out[g][j] *= old_w;
                maximum[g] = next;
            }
            const uint32_t count = min(32u, last - base);
            const uint16_t* vbase = vs_s[cur];
            for (uint32_t j = 0; j < count; ++j) {
                const bool seen = __shfl_sync(0xffffffffu, live ? 1 : 0, static_cast<int>(j)) != 0;
                const uint2 vv = *reinterpret_cast<const uint2*>(vbase + j * kD + lane * 4);
                const float v0 = seen ? bf(static_cast<uint16_t>(vv.x & 0xffffu)) : 0.0f;
                const float v1 = seen ? bf(static_cast<uint16_t>(vv.x >> 16)) : 0.0f;
                const float v2 = seen ? bf(static_cast<uint16_t>(vv.y & 0xffffu)) : 0.0f;
                const float v3 = seen ? bf(static_cast<uint16_t>(vv.y >> 16)) : 0.0f;
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    const float pj = __shfl_sync(0xffffffffu, p[g], static_cast<int>(j));
                    out[g][0] = fmaf(pj, v0, out[g][0]);
                    out[g][1] = fmaf(pj, v1, out[g][1]);
                    out[g][2] = fmaf(pj, v2, out[g][2]);
                    out[g][3] = fmaf(pj, v3, out[g][3]);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if (!active) return;
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        float* o = part + ((((static_cast<size_t>(row) * kKVH + kh) * part_chunks + chunk) * kG + g) * kPart);
        *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g][0], out[g][1], out[g][2], out[g][3]);
        if (lane == 0) {
            o[kD] = maximum[g];
            o[kD + 1] = total[g];
        }
    }
}

// Parallel exact top-k (k <= 16) stage 1: `parts` CTAs per row with warp-bitonic filter and vectorized uint4 loads.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_topk16_part(
    const uint16_t* __restrict__ logits, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids,
    int rows, int vocab, int k, int stride, int parts) {
    using namespace ink2_df2;
    const int part = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    if (row >= rows || part >= parts) return;

    const int chunk = (((vocab + parts - 1) / parts) + 7) & ~7;
    const int lo = part * chunk;
    const int hi = min(vocab, lo + chunk);
    const uint16_t* x = logits + static_cast<size_t>(row) * stride;

    float rv = -CUDART_INF_F;
    uint32_t ri = 0xffffffffu;
    uint32_t local_bad = 0u;

    const bool vec_ok = ((stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    if (lo < hi && vec_ok) {
        const int hi8 = hi & ~7;
        for (int base = lo + warp * 256; base < hi8; base += 8 * 256) {
            const int tok0 = base + lane * 8;
            uint4 raw4 = make_uint4(0u, 0u, 0u, 0u);
            const bool in8 = tok0 < hi8;
            if (in8) raw4 = __ldg(reinterpret_cast<const uint4*>(x + tok0));
            const uint32_t words[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t w = words[e >> 1];
                const uint16_t raw = static_cast<uint16_t>((e & 1) ? (w >> 16) : (w & 0xffffu));
                float val = -CUDART_INF_F;
                uint32_t uid = 0xffffffffu;
                if (in8) {
                    if ((raw & 0x7f80u) == 0x7f80u) {
                        local_bad = 1u;
                    } else {
                        val = bf(raw);
                        uid = static_cast<uint32_t>(tok0 + e);
                    }
                }
                warp_offer32(rv, ri, val, uid, lane, k);
            }
        }
        if (hi > hi8 && warp == 0) {
            const int tok = hi8 + lane;
            float val = -CUDART_INF_F;
            uint32_t uid = 0xffffffffu;
            if (tok < hi) {
                const uint16_t raw = x[tok];
                if ((raw & 0x7f80u) == 0x7f80u) {
                    local_bad = 1u;
                } else {
                    val = bf(raw);
                    uid = static_cast<uint32_t>(tok);
                }
            }
            warp_offer32(rv, ri, val, uid, lane, k);
        }
    } else if (lo < hi) {
        for (int base = lo + warp * 32; base < hi; base += 256) {
            const int tok = base + lane;
            float val = -CUDART_INF_F;
            uint32_t uid = 0xffffffffu;
            if (tok < hi) {
                const uint16_t raw = x[tok];
                if ((raw & 0x7f80u) == 0x7f80u) {
                    local_bad = 1u;
                } else {
                    val = bf(raw);
                    uid = static_cast<uint32_t>(tok);
                }
            }
            warp_offer32(rv, ri, val, uid, lane, k);
        }
    }

    __shared__ float sh_v[8][kTopK];
    __shared__ uint32_t sh_i[8][kTopK];
    __shared__ uint32_t bad_flag;
    if (t == 0) bad_flag = 0u;
    __syncthreads();
    if (__any_sync(0xffffffffu, local_bad != 0u) && lane == 0) atomicOr(&bad_flag, 1u);
    if (lane < kTopK) {
        sh_v[warp][lane] = rv;
        sh_i[warp][lane] = ri;
    }
    __syncthreads();

    const size_t out_off = (static_cast<size_t>(row) * parts + part) * k;
    if (bad_flag != 0u) {
        if (t < k) {
            part_vals[out_off + t] = CUDART_NAN_F;
            part_ids[out_off + t] = 0xffffffffu;
        }
        return;
    }
    if (warp == 0) {
        float bv = lane < kTopK ? sh_v[0][lane] : -CUDART_INF_F;
        uint32_t bi = lane < kTopK ? sh_i[0][lane] : 0xffffffffu;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float nv = lane < kTopK ? sh_v[w][lane] : -CUDART_INF_F;
            const uint32_t ni = lane < kTopK ? sh_i[w][lane] : 0xffffffffu;
            warp_merge16(bv, bi, nv, ni, lane);
        }
        if (lane < k) {
            part_vals[out_off + lane] = bv;
            part_ids[out_off + lane] = bi;
        }
    }
}

// Parallel exact top-k (k <= 16) stage 2: merge `parts` sorted partials per row and apply optional hot_to_full remap.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_topk16_merge(
    const float* __restrict__ part_vals, const uint32_t* __restrict__ part_ids, float* __restrict__ vals_out,
    uint32_t* __restrict__ ids_out, const uint32_t* __restrict__ hot_to_full, int rows, int vocab, int k, int parts) {
    using namespace ink2_df2;
    const int row = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (row >= rows) return;

    __shared__ float sh_v[8][kTopK];
    __shared__ uint32_t sh_i[8][kTopK];
    __shared__ uint32_t bad_flag;
    if (t == 0) bad_flag = 0u;
    __syncthreads();

    float rv = -CUDART_INF_F;
    uint32_t ri = 0xffffffffu;
    uint32_t local_bad = 0u;
    const size_t rbase = static_cast<size_t>(row) * parts * k;
    for (int p = warp; p < parts; p += 8) {
        const size_t off = rbase + static_cast<size_t>(p) * k;
        const float nv = lane < k ? part_vals[off + lane] : -CUDART_INF_F;
        const uint32_t ni = lane < k ? part_ids[off + lane] : 0xffffffffu;
        if (lane == 0 && isnan(nv)) local_bad = 1u;
        warp_merge16(rv, ri, nv, ni, lane);
    }
    if (__any_sync(0xffffffffu, local_bad != 0u) && lane == 0) atomicOr(&bad_flag, 1u);
    if (lane < kTopK) {
        sh_v[warp][lane] = rv;
        sh_i[warp][lane] = ri;
    }
    __syncthreads();

    if (bad_flag != 0u) {
        if (t < k) {
            vals_out[static_cast<size_t>(row) * k + t] = -CUDART_INF_F;
            ids_out[static_cast<size_t>(row) * k + t] = 0xffffffffu;
        }
        return;
    }
    if (warp == 0) {
        float bv = lane < kTopK ? sh_v[0][lane] : -CUDART_INF_F;
        uint32_t bi = lane < kTopK ? sh_i[0][lane] : 0xffffffffu;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float nv = lane < kTopK ? sh_v[w][lane] : -CUDART_INF_F;
            const uint32_t ni = lane < kTopK ? sh_i[w][lane] : 0xffffffffu;
            warp_merge16(bv, bi, nv, ni, lane);
        }
        if (lane < k) {
            vals_out[static_cast<size_t>(row) * k + lane] = bv;
            ids_out[static_cast<size_t>(row) * k + lane] =
                (hot_to_full != nullptr && bi < static_cast<uint32_t>(vocab)) ? hot_to_full[bi] : bi;
        }
    }
}
