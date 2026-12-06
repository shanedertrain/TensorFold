// Phase-3 Inkling-2-Mini glue kernels: bit-exact zero-smem parallel rowdot, cp.async TC rowdot, topk_pad, conv, top1.
#pragma once

namespace ink2p3 {

using namespace ink2f;

__device__ __forceinline__ void emitRowdot(void* __restrict__ out, size_t idx, float s, int out_bf16, int act) {
    if (act == 1) s = 1.0f / (1.0f + expf(-s));
    else if (act == 2) s = bfr(s);
    if (out_bf16) static_cast<uint16_t*>(out)[idx] = tobf(s);
    else static_cast<float*>(out)[idx] = s;
}

// Exact tf_ink2_rowdot_warp reduction order (c = c0 + m*32 + lane, --fmad=false), batched MLP loads, zero smem.
__device__ __forceinline__ float dotWarpExact(const uint16_t* __restrict__ xr, const uint16_t* __restrict__ wr,
                                              int C, int lane) {
    float s = 0.0f;
    for (int c0 = 0; c0 < C; c0 += 256) {
        uint16_t xv[8], wv[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int c = c0 + m * 32 + lane;
            xv[m] = __ldg(xr + c);
            wv[m] = __ldg(wr + c);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) s += bf(xv[m]) * bf(wv[m]);
    }
    return warpSum(s);
}

__device__ __forceinline__ bool betterTop1(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace ink2p3

// Bit-exact zero-smem parallel rowdot: 1 warp per (j,row) or multi-warp L1-shared W[j] when blockDim.y > 1.
extern "C" __global__ void tf_ink2_rowdot_reg(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p3;
    const int lane = static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.x);
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    if (blockDim.y == 1) {
        const int r = static_cast<int>(blockIdx.y);
        if (r >= rows) return;
        const float s = dotWarpExact(x + static_cast<size_t>(r) * C, wr, C, lane);
        if (lane == 0) emitRowdot(out, static_cast<size_t>(r) * J + j, s, out_bf16, act);
        return;
    }
    const int r0 = static_cast<int>(threadIdx.y);
    if (r0 >= rows) return;
    const int r1 = r0 + static_cast<int>(blockDim.y);
    if (r1 >= rows) {
        const float s = dotWarpExact(x + static_cast<size_t>(r0) * C, wr, C, lane);
        if (lane == 0) emitRowdot(out, static_cast<size_t>(r0) * J + j, s, out_bf16, act);
        return;
    }
    const uint16_t* x0 = x + static_cast<size_t>(r0) * C;
    const uint16_t* x1 = x + static_cast<size_t>(r1) * C;
    float s0 = 0.0f, s1 = 0.0f;
    for (int c0 = 0; c0 < C; c0 += 256) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int c = c0 + m * 32 + lane;
            const float wv = bf(__ldg(wr + c));
            s0 += bf(__ldg(x0 + c)) * wv;
            s1 += bf(__ldg(x1 + c)) * wv;
        }
    }
    s0 = warpSum(s0);
    s1 = warpSum(s1);
    if (lane == 0) {
        emitRowdot(out, static_cast<size_t>(r0) * J + j, s0, out_bf16, act);
        emitRowdot(out, static_cast<size_t>(r1) * J + j, s1, out_bf16, act);
    }
}

// Batched k_dynamic + v_dynamic bit-exact zero-smem rowdot (grid: J x 2*rows, full SM saturation across 1u/8u/16u).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_rowdot_pair(
    const uint16_t* __restrict__ x0, const uint16_t* __restrict__ w0, void* __restrict__ o0,
    const uint16_t* __restrict__ x1, const uint16_t* __restrict__ w1, void* __restrict__ o1,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p3;
    const int lane = static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const bool second = by >= rows;
    const int r = second ? (by - rows) : by;
    const uint16_t* x = second ? x1 : x0;
    const uint16_t* W = second ? w1 : w0;
    void* out = second ? o1 : o0;
    const float s = dotWarpExact(x + static_cast<size_t>(r) * C, W + static_cast<size_t>(j) * C, C, lane);
    if (lane == 0) emitRowdot(out, static_cast<size_t>(r) * J + j, s, out_bf16, act);
}

// 2-stage cp.async BF16 TC rowdot for prefill (supports FP32 out act=0/1/2 and BF16 out when out_bf16 != 0).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc_fast(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p3;
    __shared__ __align__(16) uint16_t sx[2][32][40], sw[2][64][40];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = w >> 1, wc = w & 1;
    const int r0 = static_cast<int>(blockIdx.x) * 32, j0 = static_cast<int>(blockIdx.y) * 64;
    const int ar = tid >> 2, ac = (tid & 3) * 8;
    const bool a_ok = r0 + ar < rows;
    auto stage = [&](int st, int k0) {
        tf_common::cp16z(&sx[st][ar][ac], x + static_cast<size_t>(a_ok ? r0 + ar : 0) * C + k0 + ac, a_ok);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 128 * i, br = idx >> 2, bc = (idx & 3) * 8;
            const bool b_ok = j0 + br < J;
            tf_common::cp16z(&sw[st][br][bc], W + static_cast<size_t>(b_ok ? j0 + br : 0) * C + k0 + bc, b_ok);
        }
        tf_common::cp_commit();
    };
    stage(0, 0);
    float acc[4][4] = {};
    int cur = 0;
    for (int k0 = 0; k0 < C; k0 += 32) {
        if (k0 + 32 < C) stage(cur ^ 1, k0 + 32);
        else tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sx[cur][wr * 16 + g][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][wr * 16 + g + 8][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][wr * 16 + g][ks + 2 * t + 8]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][wr * 16 + g + 8][ks + 2 * t + 8]),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nr = wc * 32 + j * 8 + g;
                qmm_frag::mma(acc[j], av, *reinterpret_cast<const uint32_t*>(&sw[cur][nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sw[cur][nr][ks + 2 * t + 8]));
            }
        }
        __syncthreads();
        cur ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + wr * 16 + g + (e >= 2 ? 8 : 0), col = j0 + wc * 32 + j * 8 + 2 * t + (e & 1);
            if (r < rows && col < J) emitRowdot(out, static_cast<size_t>(r) * J + col, acc[j][e], out_bf16, act);
        }
}

// Register-only E=128 K=8 topk with optional sentinel padding (stride K+1) eliminating pad_slots launches.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_topk_pad(
    const float* __restrict__ scores, const float* __restrict__ bias, int* __restrict__ pick,
    float* __restrict__ wts, int E, int K, float scale, int pad_sentinel) {
    const size_t row = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x);
    const int stride = pad_sentinel >= 0 ? (K + 1) : K;
    if (E == 128 && K == 8) {
        float sc[4], sel[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = lane + (i << 5);
            sc[i] = __ldg(scores + row * 128 + e);
            sel[i] = sc[i] + __ldg(bias + e);
        }
        int my_id = 0;
        float my_sc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = sel[0]; int id = lane;
            if (sel[1] > v) { v = sel[1]; id = lane + 32; }
            if (sel[2] > v) { v = sel[2]; id = lane + 64; }
            if (sel[3] > v) { v = sel[3]; id = lane + 96; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, id, o);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            const int got = __shfl_sync(0xffffffffu, id, 0);
            const int gl = got & 31, gi = got >> 5;
            const float gs = __shfl_sync(0xffffffffu, gi == 0 ? sc[0] : (gi == 1 ? sc[1] : (gi == 2 ? sc[2] : sc[3])), gl);
            if (lane == k) { my_id = got; my_sc = gs; }
            if (gl == lane) {
                if (gi == 0) sel[0] = -INFINITY;
                else if (gi == 1) sel[1] = -INFINITY;
                else if (gi == 2) sel[2] = -INFINITY;
                else sel[3] = -INFINITY;
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += __shfl_sync(0xffffffffu, my_sc, k);
        if (lane < 8) {
            pick[row * stride + lane] = my_id;
            wts[row * stride + lane] = my_sc / (sum + 1e-20f) * scale;
        } else if (pad_sentinel >= 0 && lane == 8) {
            pick[row * stride + 8] = pad_sentinel;
            wts[row * stride + 8] = 0.0f;
        }
        return;
    }
    __shared__ float chosen[32];
    __shared__ int chosen_id[32];
    const int per = (E + 31) >> 5;
    float sel[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + (i << 5);
        sel[i] = (i < per && e < E) ? scores[row * E + e] + bias[e] : -INFINITY;
    }
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY; int id = 0x7fffffff;
        for (int i = 0; i < per; ++i) {
            const int e = lane + (i << 5);
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        const int got = __shfl_sync(0xffffffffu, id, 0);
        if (lane == 0) { chosen_id[k] = got; chosen[k] = scores[row * E + got]; }
        if ((got & 31) == lane) sel[got >> 5] = -INFINITY;
    }
    if (lane == 0) {
        float t = 0.0f;
        for (int k = 0; k < K; ++k) t += chosen[k];
        for (int k = 0; k < K; ++k) { pick[row * stride + k] = chosen_id[k]; wts[row * stride + k] = chosen[k] / (t + 1e-20f) * scale; }
        if (pad_sentinel >= 0) { pick[row * stride + K] = pad_sentinel; wts[row * stride + K] = 0.0f; }
    }
}

// Expert-parallel pick remap for TP ranks: keep [e0, e1) shifted to [0, e1-e0), mask others to sentinel with weight 0.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_ep_remap(
    int* __restrict__ pick, float* __restrict__ wts, int total, int e0, int e1, int sentinel) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const int id = pick[i];
    if (id >= e0 && id < e1) {
        pick[i] = id - e0;
    } else {
        pick[i] = sentinel;
        wts[i] = 0.0f;
    }
}

// Copy [rows, dst_cols] BF16 slice starting at column col0 from [rows, src_cols].
extern "C" __global__ void __launch_bounds__(256) tf_ink2_slice_cols_bf16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int rows, int src_cols, int dst_cols, int col0) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = rows * dst_cols;
    if (i >= total) return;
    const int r = i / dst_cols;
    const int c = i - r * dst_cols;
    dst[i] = src[static_cast<size_t>(r) * src_cols + col0 + c];
}

// Fast hoisted-weight static short causal conv for attn_conv (mode=1) and mlp_conv (mode=2), bit-exact with ops.cu.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv_static(const ink2f::ConvArgs a) {
    using namespace ink2p3;
    const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int C = a.C, r0 = static_cast<int>(blockIdx.z) * 32;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    const uint16_t* x16 = static_cast<const uint16_t*>(a.x);
    const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(a.w + static_cast<size_t>(c) * 4));
    const float w0 = bf(static_cast<uint16_t>(w4.x & 0xffffu));
    const float w1 = bf(static_cast<uint16_t>(w4.x >> 16));
    const float w2 = bf(static_cast<uint16_t>(w4.y & 0xffffu));
    const float w3 = bf(static_cast<uint16_t>(w4.y >> 16));
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : bf(__ldg(x16 + static_cast<size_t>(t0 - 3) * C + c));
    float h1 = r0 == 0 ? state[C + c] : bf(__ldg(x16 + static_cast<size_t>(t0 - 2) * C + c));
    float h2 = r0 == 0 ? state[2 * C + c] : bf(__ldg(x16 + static_cast<size_t>(t0 - 1) * C + c));
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = bf(__ldg(x16 + at));
        if (a.hist) a.hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2 * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        if (a.mode == 1) a.resid[at] = (a.base ? bf(__ldg(a.base + at)) : 0.0f) + bfr(y);
        else a.out[at] = tobf(__ldg(a.resid + at) + bfr(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;
    state[c] = last ? h0 : bf(__ldg(x16 + static_cast<size_t>(end - 3) * C + c));
    state[C + c] = last ? h1 : bf(__ldg(x16 + static_cast<size_t>(end - 2) * C + c));
    state[2 * C + c] = last ? h2 : bf(__ldg(x16 + static_cast<size_t>(end - 1) * C + c));
}

// Multi-CTA float4 top1 stage 1: grid (32, rows), 256t/CTA -> 32 partial (val, id) pairs per row.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_top1_p1(
    const float* __restrict__ x, long long stride, int n, float* __restrict__ pval, int* __restrict__ pid) {
    using namespace ink2p3;
    __shared__ float sv[8];
    __shared__ int si[8];
    const size_t row = blockIdx.y;
    const int blk = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const float* r = x + row * stride;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int idx0 = blk * 256 + tid, step = static_cast<int>(gridDim.x) * 256;
    if ((reinterpret_cast<uintptr_t>(r) & 15) == 0) {
        const int n4 = n >> 2;
        for (int i4 = idx0; i4 < n4; i4 += step) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(r + i4 * 4));
            const int b = i4 * 4;
            if (betterTop1(v.x, b, bv, bi)) { bv = v.x; bi = b; }
            if (betterTop1(v.y, b + 1, bv, bi)) { bv = v.y; bi = b + 1; }
            if (betterTop1(v.z, b + 2, bv, bi)) { bv = v.z; bi = b + 2; }
            if (betterTop1(v.w, b + 3, bv, bi)) { bv = v.w; bi = b + 3; }
        }
        if (blk == 0 && tid < (n & 3)) {
            const int i = n4 * 4 + tid;
            if (betterTop1(r[i], i, bv, bi)) { bv = r[i]; bi = i; }
        }
    } else if ((reinterpret_cast<uintptr_t>(r) & 7) == 0) {
        const int n2 = n >> 1;
        for (int i2 = idx0; i2 < n2; i2 += step) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(r + i2 * 2));
            const int b = i2 * 2;
            if (betterTop1(v.x, b, bv, bi)) { bv = v.x; bi = b; }
            if (betterTop1(v.y, b + 1, bv, bi)) { bv = v.y; bi = b + 1; }
        }
        if (blk == 0 && tid == 0 && (n & 1)) {
            if (betterTop1(r[n - 1], n - 1, bv, bi)) { bv = r[n - 1]; bi = n - 1; }
        }
    } else {
        for (int i = idx0; i < n; i += step) if (betterTop1(r[i], i, bv, bi)) { bv = r[i]; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (betterTop1(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (betterTop1(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { pval[row * 32 + blk] = bv; pid[row * 32 + blk] = bi; }
}

// Multi-CTA float4 top1 stage 2: 1 warp/row reduces 32 partials into final (val, id + base).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_top1_p2(
    const float* __restrict__ pval, const int* __restrict__ pid, int base, float* __restrict__ val, int* __restrict__ id) {
    using namespace ink2p3;
    const size_t row = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x);
    float bv = pval[row * 32 + lane];
    int bi = pid[row * 32 + lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (betterTop1(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { val[row] = bv; id[row] = (bi == 0x7fffffff ? 0 : bi) + base; }
}
