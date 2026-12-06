// Phase-5 Inkling-2-Mini glue kernels: TC m16n8k16 split-K router+topk (1..16r) and compact small-J TC rowdot.
#pragma once

namespace ink2p5 {

using namespace ink2p4;

__device__ __forceinline__ float4 ld_cg_f32x4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p)
                 : "memory");
    return r;
}

}  // namespace ink2p5

// Single-wave 288t register-W router (E=128, C=2304, 1..16r, grid=64 CTAs x 2 experts) + last-arriver K=8 topk_pad.
extern "C" __global__ void __launch_bounds__(288) tf_ink2_router_topk_tc16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ scores, int* __restrict__ pick, float* __restrict__ wts,
    unsigned* __restrict__ done, int rows, int C, float scale, int pad_sentinel) {
    using namespace ink2p5;
    __shared__ float sh[2][16][9];
    __shared__ int is_last;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
    const int e0 = static_cast<int>(blockIdx.x) * 2;
    const uint4 w0u = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(e0) * C + base));
    const uint4 w1u = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(e0 + 1) * C + base));
    const uint32_t w0a[4] = {w0u.x, w0u.y, w0u.z, w0u.w};
    const uint32_t w1a[4] = {w1u.x, w1u.y, w1u.z, w1u.w};
    float wf0[8], wf1[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0[2 * i] = bf(static_cast<uint16_t>(w0a[i] & 0xffffu));
        wf0[2 * i + 1] = bf(static_cast<uint16_t>(w0a[i] >> 16));
        wf1[2 * i] = bf(static_cast<uint16_t>(w1a[i] & 0xffffu));
        wf1[2 * i + 1] = bf(static_cast<uint16_t>(w1a[i] >> 16));
    }
    for (int r = 0; r < rows; ++r) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * C + base));
        const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w};
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x0 = bf(static_cast<uint16_t>(xa[i] & 0xffffu));
            const float x1 = bf(static_cast<uint16_t>(xa[i] >> 16));
            s0 = __fadd_rn(s0, __fmul_rn(x0, wf0[2 * i]));
            s0 = __fadd_rn(s0, __fmul_rn(x1, wf0[2 * i + 1]));
            s1 = __fadd_rn(s1, __fmul_rn(x0, wf1[2 * i]));
            s1 = __fadd_rn(s1, __fmul_rn(x1, wf1[2 * i + 1]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, o));
            s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, o));
        }
        if (lane == 0) {
            sh[0][r][w] = s0;
            sh[1][r][w] = s1;
        }
    }
    __syncthreads();
    if (w < 2) {
        for (int r = 0; r < rows; ++r) {
            float v = lane < 9 ? sh[w][r][lane] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) st_cg_f32(scores + static_cast<size_t>(r) * 128 + e0 + w, 1.0f / (1.0f + expf(-v)));
        }
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned old = arrive_acq_rel(done, 1u);
        is_last = (old == 63u) ? 1 : 0;
        if (old == 63u) st_release_u32(done, 0u);
    }
    __syncthreads();
    if (!is_last) return;

    const int stride = pad_sentinel >= 0 ? 9 : 8;
    for (int r = w; r < rows; r += 9) {
        float sc[4], sel[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ex = lane + (i << 5);
            sc[i] = ld_cg_f32(scores + static_cast<size_t>(r) * 128 + ex);
            sel[i] = sc[i] + __ldg(bias + ex);
        }
        int my_id = 0;
        float my_sc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = sel[0];
            int id = lane;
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
            const float gs = __shfl_sync(
                0xffffffffu, gi == 0 ? sc[0] : (gi == 1 ? sc[1] : (gi == 2 ? sc[2] : sc[3])), gl);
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
            pick[static_cast<size_t>(r) * stride + lane] = my_id;
            wts[static_cast<size_t>(r) * stride + lane] = my_sc / (sum + 1e-20f) * scale;
        } else if (pad_sentinel >= 0 && lane == 8) {
            pick[static_cast<size_t>(r) * stride + 8] = pad_sentinel;
            wts[static_cast<size_t>(r) * stride + 8] = 0.0f;
        }
    }
}

// Compact 64x32 2-stage cp.async BF16 TC rowdot for prefill small-J (sink J=24, k/v_dynamic J=32).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc_small(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p5;
    __shared__ __align__(16) uint16_t sx[2][64][40], sw[2][32][40];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64, j0 = static_cast<int>(blockIdx.y) * 32;
    auto stage = [&](int st, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 128 * i, ar = idx >> 2, ac = (idx & 3) * 8;
            const bool a_ok = r0 + ar < rows;
            tf_common::cp16z(&sx[st][ar][ac], x + static_cast<size_t>(a_ok ? r0 + ar : 0) * C + k0 + ac, a_ok);
        }
        const int br = tid >> 2, bc = (tid & 3) * 8;
        const bool b_ok = j0 + br < J;
        tf_common::cp16z(&sw[st][br][bc], W + static_cast<size_t>(b_ok ? j0 + br : 0) * C + k0 + bc, b_ok);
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
                *reinterpret_cast<const uint32_t*>(&sx[cur][w * 16 + g][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][w * 16 + g + 8][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][w * 16 + g][ks + 2 * t + 8]),
                *reinterpret_cast<const uint32_t*>(&sx[cur][w * 16 + g + 8][ks + 2 * t + 8]),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nr = j * 8 + g;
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
            const int r = r0 + w * 16 + g + (e >= 2 ? 8 : 0), col = j0 + j * 8 + 2 * t + (e & 1);
            if (r < rows && col < J) emitRowdot(out, static_cast<size_t>(r) * J + col, acc[j][e], out_bf16, act);
        }
}

// Mid-prefill (32..511r) 16x8 4-warp intra-CTA split-K TC rowdot (C % 64 == 0; high CTA count at 64..256r).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc_mid(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p5;
    __shared__ __align__(16) uint16_t sx[2][16][72], sw[2][8][72];
    __shared__ float red[4][16][8];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16, j0 = static_cast<int>(blockIdx.y) * 8;
    const int ar = tid >> 3, ac = (tid & 7) * 8;
    const bool a_ok = r0 + ar < rows, b_ok = tid < 64 && j0 + ar < J;
    auto stage = [&](int st, int k0) {
        tf_common::cp16z(&sx[st][ar][ac], x + static_cast<size_t>(a_ok ? r0 + ar : 0) * C + k0 + ac, a_ok);
        if (tid < 64) tf_common::cp16z(&sw[st][ar][ac], W + static_cast<size_t>(b_ok ? j0 + ar : 0) * C + k0 + ac, b_ok);
        tf_common::cp_commit();
    };
    stage(0, 0);
    float acc[4] = {};
    int cur = 0;
    const int ks = w * 16;
    for (int k0 = 0; k0 < C; k0 += 64) {
        if (k0 + 64 < C) stage(cur ^ 1, k0 + 64);
        else tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
        const uint32_t av[4] = {
            *reinterpret_cast<const uint32_t*>(&sx[cur][g][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sx[cur][g + 8][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sx[cur][g][ks + 2 * t + 8]),
            *reinterpret_cast<const uint32_t*>(&sx[cur][g + 8][ks + 2 * t + 8]),
        };
        qmm_frag::mma(acc, av, *reinterpret_cast<const uint32_t*>(&sw[cur][g][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sw[cur][g][ks + 2 * t + 8]));
        __syncthreads();
        cur ^= 1;
    }
    red[w][g][2 * t] = acc[0];
    red[w][g][2 * t + 1] = acc[1];
    red[w][g + 8][2 * t] = acc[2];
    red[w][g + 8][2 * t + 1] = acc[3];
    __syncthreads();
    const int rr = tid >> 3, cc = tid & 7, r = r0 + rr, col = j0 + cc;
    if (r < rows && col < J) {
        const float v = red[0][rr][cc] + red[1][rr][cc] + red[2][rr][cc] + red[3][rr][cc];
        emitRowdot(out, static_cast<size_t>(r) * J + col, v, out_bf16, act);
    }
}

// 288t uint4/float4 vectorized static causal conv for C=2304 (attn_conv mode=1, mlp_conv mode=2; bit-exact).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_conv_static_p5(const ink2f::ConvArgs a, int chunk) {
    using namespace ink2p5;
    // hill-climb E02: blockIdx.z splits the 2304 channels over gridDim.z blocks (each channel is independent: same bits).
    const int base = static_cast<int>(blockIdx.z * blockDim.x + threadIdx.x) * 8, C = a.C;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    const int r0 = static_cast<int>(blockIdx.x) * chunk;
    if (r0 >= sg.y || base >= C) return;
    float* state = a.state + sg.z * a.state_stride;
    const uint16_t* x16 = static_cast<const uint16_t*>(a.x);
    float w0[8], w1[8], w2[8], w3[8];
    const uint4* wp = reinterpret_cast<const uint4*>(a.w + static_cast<size_t>(base) * 4);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 w4 = __ldg(wp + p);
        const uint2 ws[2] = {make_uint2(w4.x, w4.y), make_uint2(w4.z, w4.w)};
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = 2 * p + q;
            w0[k] = bf(static_cast<uint16_t>(ws[q].x & 0xffffu));
            w1[k] = bf(static_cast<uint16_t>(ws[q].x >> 16));
            w2[k] = bf(static_cast<uint16_t>(ws[q].y & 0xffffu));
            w3[k] = bf(static_cast<uint16_t>(ws[q].y >> 16));
        }
    }
    auto unpackU4 = [&](const uint16_t* p, float out8[8]) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
        const uint32_t ua[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out8[2 * i] = bf(static_cast<uint16_t>(ua[i] & 0xffffu));
            out8[2 * i + 1] = bf(static_cast<uint16_t>(ua[i] >> 16));
        }
    };
    auto ldF8 = [&](const float* p, float out8[8]) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(p));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        out8[0] = v0.x; out8[1] = v0.y; out8[2] = v0.z; out8[3] = v0.w;
        out8[4] = v1.x; out8[5] = v1.y; out8[6] = v1.z; out8[7] = v1.w;
    };
    auto stF8 = [&](float* p, const float v[8]) {
        *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
    };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + chunk), end = sg.x + sg.y;
    float h0[8], h1[8], h2[8];
    if (r0 == 0) {
        ldF8(state + base, h0);
        ldF8(state + C + base, h1);
        ldF8(state + 2 * C + base, h2);
    } else {
        unpackU4(x16 + static_cast<size_t>(t0 - 3) * C + base, h0);
        unpackU4(x16 + static_cast<size_t>(t0 - 2) * C + base, h1);
        unpackU4(x16 + static_cast<size_t>(t0 - 1) * C + base, h2);
    }
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + base;
        float xv[8], res[8];
        unpackU4(x16 + at, xv);
        if (a.hist) stF8(a.hist + at, xv);
        if (a.mode == 1) {
            float bv[8] = {};
            if (a.base) unpackU4(a.base + at, bv);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = w0[k] * h0[k] + w1[k] * h1[k];
                y += w2[k] * h2[k];
                y += w3[k] * xv[k];
                y = (y + xv[k]) / 2.2360679774997896f;
                res[k] = bv[k] + bfr(y);
                h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = xv[k];
            }
            stF8(a.resid + at, res);
        } else {
            ldF8(a.resid + at, res);
            uint32_t p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k0 = 2 * i, k1 = k0 + 1;
                float y0 = w0[k0] * h0[k0] + w1[k0] * h1[k0];
                y0 += w2[k0] * h2[k0]; y0 += w3[k0] * xv[k0];
                y0 = (y0 + xv[k0]) / 2.2360679774997896f;
                float y1 = w0[k1] * h0[k1] + w1[k1] * h1[k1];
                y1 += w2[k1] * h2[k1]; y1 += w3[k1] * xv[k1];
                y1 = (y1 + xv[k1]) / 2.2360679774997896f;
                p[i] = static_cast<uint32_t>(tobf(res[k0] + bfr(y0))) | (static_cast<uint32_t>(tobf(res[k1] + bfr(y1))) << 16);
                h0[k0] = h1[k0]; h1[k0] = h2[k0]; h2[k0] = xv[k0];
                h0[k1] = h1[k1]; h1[k1] = h2[k1]; h2[k1] = xv[k1];
            }
            *reinterpret_cast<uint4*>(a.out + at) = make_uint4(p[0], p[1], p[2], p[3]);
        }
    }
    if (r0 != 0) return;
    if (t1 < end) {
        unpackU4(x16 + static_cast<size_t>(end - 3) * C + base, h0);
        unpackU4(x16 + static_cast<size_t>(end - 2) * C + base, h1);
        unpackU4(x16 + static_cast<size_t>(end - 1) * C + base, h2);
    }
    stF8(state + base, h0);
    stF8(state + C + base, h1);
    stF8(state + 2 * C + base, h2);
}
