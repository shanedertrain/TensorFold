// Phase-4 bit-exact 288t uint4 parallel-mul rowdot and fused last-arriver router+topk (C=2304, rows<=16).
#pragma once

namespace ink2p4 {

using namespace ink2p3;

__device__ __forceinline__ void prod8(uint4 xu, uint4 wu, float* dst) {
    const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w}, wa[4] = {wu.x, wu.y, wu.z, wu.w};
    float p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[2 * i] = bf(static_cast<uint16_t>(xa[i] & 0xffffu)) * bf(static_cast<uint16_t>(wa[i] & 0xffffu));
        p[2 * i + 1] = bf(static_cast<uint16_t>(xa[i] >> 16)) * bf(static_cast<uint16_t>(wa[i] >> 16));
    }
    *reinterpret_cast<float4*>(dst) = make_float4(p[0], p[1], p[2], p[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(p[4], p[5], p[6], p[7]);
}

// Bank-conflict-free exact sum of pre-multiplied sp[2304] (inkling2_rows uses --fmad=false -> exact match).
__device__ __forceinline__ float sumProdExact(const float* __restrict__ sp, int lane) {
    float s = 0.0f;
#pragma unroll
    for (int c0 = 0; c0 < 2304; c0 += 256) {
#pragma unroll
        for (int m = 0; m < 8; ++m) s += sp[c0 + m * 32 + lane];
    }
    return warpSum(s);
}

__device__ __forceinline__ float dotWarpLdgSmemExact(
    const uint16_t* __restrict__ xr, const uint16_t* __restrict__ sw, int lane) {
    float s = 0.0f;
#pragma unroll
    for (int c0 = 0; c0 < 2304; c0 += 256) {
        uint16_t xv[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) xv[m] = __ldg(xr + c0 + m * 32 + lane);
#pragma unroll
        for (int m = 0; m < 8; ++m) s += bf(xv[m]) * bf(sw[c0 + m * 32 + lane]);
    }
    return warpSum(s);
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory");
    return r;
}

__device__ __forceinline__ unsigned arrive_acq_rel(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_release_u32(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

}  // namespace ink2p4

// Bit-exact 288t uint4 parallel-mul rowdot: 1 CTA/j, 9.2 KB smem (C=2304, rows<=16).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_v288(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p4;
    __shared__ __align__(16) union { float sp[2304]; uint16_t sw[2304]; } sm;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int j = static_cast<int>(blockIdx.x), base = tid * 8;
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(j) * C + base));
    if (rows == 1) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + base));
        prod8(xu, wu, sm.sp + base);
        __syncthreads();
        if (w == 0) {
            const float tot = sumProdExact(sm.sp, lane);
            if (lane == 0) emitRowdot(out, static_cast<size_t>(j), tot, out_bf16, act);
        }
        return;
    }
    *reinterpret_cast<uint4*>(sm.sw + base) = wu;
    __syncthreads();
    for (int r = w; r < rows; r += 9) {
        const float tot = dotWarpLdgSmemExact(x + static_cast<size_t>(r) * C, sm.sw, lane);
        if (lane == 0) emitRowdot(out, static_cast<size_t>(r) * J + j, tot, out_bf16, act);
    }
}

// Bit-exact 288t uint4 batched pair rowdot for k_dynamic + v_dynamic (grid: J x 2, C=2304, rows<=16).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_pair_v288(
    const uint16_t* __restrict__ x0, const uint16_t* __restrict__ w0, void* __restrict__ o0,
    const uint16_t* __restrict__ x1, const uint16_t* __restrict__ w1, void* __restrict__ o1,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p4;
    __shared__ __align__(16) union { float sp[2304]; uint16_t sw[2304]; } sm;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int j = static_cast<int>(blockIdx.x), second = static_cast<int>(blockIdx.y), base = tid * 8;
    const uint16_t* x = second ? x1 : x0;
    const uint16_t* W = second ? w1 : w0;
    void* out = second ? o1 : o0;
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(j) * C + base));
    if (rows == 1) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + base));
        prod8(xu, wu, sm.sp + base);
        __syncthreads();
        if (w == 0) {
            const float tot = sumProdExact(sm.sp, lane);
            if (lane == 0) emitRowdot(out, static_cast<size_t>(j), tot, out_bf16, act);
        }
        return;
    }
    *reinterpret_cast<uint4*>(sm.sw + base) = wu;
    __syncthreads();
    for (int r = w; r < rows; r += 9) {
        const float tot = dotWarpLdgSmemExact(x + static_cast<size_t>(r) * C, sm.sw, lane);
        if (lane == 0) emitRowdot(out, static_cast<size_t>(r) * J + j, tot, out_bf16, act);
    }
}

// Bit-exact fused 288t uint4 router (E=128, C=2304) + last-arriver register-only K=8 topk_pad (rows<=16).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_router_topk_v288(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ scores, int* __restrict__ pick, float* __restrict__ wts,
    unsigned* __restrict__ done, int rows, int C, float scale, int pad_sentinel) {
    using namespace ink2p4;
    __shared__ __align__(16) union { float sp[2304]; uint16_t sw[2304]; } sm;
    __shared__ int is_last;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int e = static_cast<int>(blockIdx.x), base = tid * 8;
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(e) * C + base));
    if (rows == 1) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + base));
        prod8(xu, wu, sm.sp + base);
        __syncthreads();
        if (w == 0) {
            const float tot = sumProdExact(sm.sp, lane);
            if (lane == 0) {
                st_cg_f32(scores + e, 1.0f / (1.0f + expf(-tot)));
                const unsigned old = arrive_acq_rel(done, 1u);
                is_last = (old == 127u) ? 1 : 0;
                if (old == 127u) st_release_u32(done, 0u);
            }
        }
    } else {
        *reinterpret_cast<uint4*>(sm.sw + base) = wu;
        __syncthreads();
        for (int r = w; r < rows; r += 9) {
            const float tot = dotWarpLdgSmemExact(x + static_cast<size_t>(r) * C, sm.sw, lane);
            if (lane == 0) st_cg_f32(scores + static_cast<size_t>(r) * 128 + e, 1.0f / (1.0f + expf(-tot)));
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned old = arrive_acq_rel(done, 1u);
            is_last = (old == 127u) ? 1 : 0;
            if (old == 127u) st_release_u32(done, 0u);
        }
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
            pick[static_cast<size_t>(r) * stride + lane] = my_id;
            wts[static_cast<size_t>(r) * stride + lane] = my_sc / (sum + 1e-20f) * scale;
        } else if (pad_sentinel >= 0 && lane == 8) {
            pick[static_cast<size_t>(r) * stride + 8] = pad_sentinel;
            wts[static_cast<size_t>(r) * stride + 8] = 0.0f;
        }
    }
}

// Fast 288t 2x-uint4 rowdot for C=4608, rows<=16, J<=512 (zero smem bank conflicts, 9 warps/row).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_v576(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p4;
    __shared__ float sh[9];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int j = static_cast<int>(blockIdx.x);
    const size_t row = blockIdx.y;
    const int b0 = tid * 8, b1 = b0 + 2304;
    const uint16_t* xr = x + row * C;
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr + b0));
    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wr + b0));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr + b1));
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wr + b1));
    float acc = 0.0f;
    const uint32_t xa0[4] = {x0.x, x0.y, x0.z, x0.w}, wa0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t xa1[4] = {x1.x, x1.y, x1.z, x1.w}, wa1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += bf(static_cast<uint16_t>(xa0[i] & 0xffffu)) * bf(static_cast<uint16_t>(wa0[i] & 0xffffu));
        acc += bf(static_cast<uint16_t>(xa0[i] >> 16)) * bf(static_cast<uint16_t>(wa0[i] >> 16));
        acc += bf(static_cast<uint16_t>(xa1[i] & 0xffffu)) * bf(static_cast<uint16_t>(wa1[i] & 0xffffu));
        acc += bf(static_cast<uint16_t>(xa1[i] >> 16)) * bf(static_cast<uint16_t>(wa1[i] >> 16));
    }
    acc = warpSum(acc);
    if (lane == 0) sh[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = lane < 9 ? sh[lane] : 0.0f;
        tot = warpSum(tot);
        if (lane == 0) emitRowdot(out, row * J + j, tot, out_bf16, act);
    }
}

// Fused 288t 2x-uint4 pair rowdot (k_dynamic + v_dynamic) for C=4608, rows<=16 (grid=(J, 2, rows), block=288).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_pair_v576(
    const uint16_t* __restrict__ xa, const uint16_t* __restrict__ Wa, void* __restrict__ outa,
    const uint16_t* __restrict__ xb, const uint16_t* __restrict__ Wb, void* __restrict__ outb,
    int rows, int J, int C, int out_bf16, int act) {
    using namespace ink2p4;
    __shared__ float sh[9];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int j = static_cast<int>(blockIdx.x);
    const int kind = static_cast<int>(blockIdx.y);
    const size_t row = blockIdx.z;
    const uint16_t* xr = (kind == 0 ? xa : xb) + row * C;
    const uint16_t* wr = (kind == 0 ? Wa : Wb) + static_cast<size_t>(j) * C;
    void* out = kind == 0 ? outa : outb;
    const int b0 = tid * 8, b1 = b0 + 2304;
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr + b0));
    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wr + b0));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr + b1));
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wr + b1));
    float acc = 0.0f;
    const uint32_t xa0[4] = {x0.x, x0.y, x0.z, x0.w}, wa0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t xa1[4] = {x1.x, x1.y, x1.z, x1.w}, wa1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += bf(static_cast<uint16_t>(xa0[i] & 0xffffu)) * bf(static_cast<uint16_t>(wa0[i] & 0xffffu));
        acc += bf(static_cast<uint16_t>(xa0[i] >> 16)) * bf(static_cast<uint16_t>(wa0[i] >> 16));
        acc += bf(static_cast<uint16_t>(xa1[i] & 0xffffu)) * bf(static_cast<uint16_t>(wa1[i] & 0xffffu));
        acc += bf(static_cast<uint16_t>(xa1[i] >> 16)) * bf(static_cast<uint16_t>(wa1[i] >> 16));
    }
    acc = warpSum(acc);
    if (lane == 0) sh[w] = acc;
    __syncthreads();
    if (w == 0) {
        float tot = lane < 9 ? sh[lane] : 0.0f;
        tot = warpSum(tot);
        if (lane == 0) emitRowdot(out, row * J + j, tot, out_bf16, act);
    }
}

// Fused 288t 2-row-per-CTA quad rowdot (wk + wv + wr + sink) for C=4608, rows<=16, out_bf16=1, act=0.
// grid=(n0+n1+n2+n3, rows), block=288 where nk = (Jk + 1) >> 1. Bit-exact with 4x tf_ink2_rowdot_v576.
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_quad_v576(
    const uint16_t* __restrict__ x0p, const uint16_t* __restrict__ W0, uint16_t* __restrict__ o0, int J0,
    const uint16_t* __restrict__ x1p, const uint16_t* __restrict__ W1, uint16_t* __restrict__ o1, int J1,
    const uint16_t* __restrict__ x2p, const uint16_t* __restrict__ W2, uint16_t* __restrict__ o2, int J2,
    const uint16_t* __restrict__ x3p, const uint16_t* __restrict__ W3, uint16_t* __restrict__ o3, int J3,
    int C) {
    using namespace ink2p4;
    __shared__ float sh[2][9];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int n0 = (J0 + 1) >> 1, n1 = (J1 + 1) >> 1, n2 = (J2 + 1) >> 1;
    int bid = static_cast<int>(blockIdx.x);
    const size_t row = blockIdx.y;

    const uint16_t* xp;
    const uint16_t* Wp;
    uint16_t* outp;
    int J;
    if (bid < n0) {
        xp = x0p; Wp = W0; outp = o0; J = J0;
    } else if ((bid -= n0) < n1) {
        xp = x1p; Wp = W1; outp = o1; J = J1;
    } else if ((bid -= n1) < n2) {
        xp = x2p; Wp = W2; outp = o2; J = J2;
    } else {
        bid -= n2;
        xp = x3p; Wp = W3; outp = o3; J = J3;
    }
    const int j0 = bid * 2;
    const int j1 = j0 + 1;
    const bool has1 = (j1 < J);

    const int b0 = tid * 8, b1 = b0 + 2304;
    const uint16_t* xr = xp + row * C;
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xr + b0));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xr + b1));
    const uint32_t xa0[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
    const uint32_t xa1[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
    float xf0[8], xf1[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf0[2 * i]     = bf(static_cast<uint16_t>(xa0[i] & 0xffffu));
        xf0[2 * i + 1] = bf(static_cast<uint16_t>(xa0[i] >> 16));
        xf1[2 * i]     = bf(static_cast<uint16_t>(xa1[i] & 0xffffu));
        xf1[2 * i + 1] = bf(static_cast<uint16_t>(xa1[i] >> 16));
    }

    const uint16_t* wr0 = Wp + static_cast<size_t>(j0) * C;
    const uint4 w0a = __ldg(reinterpret_cast<const uint4*>(wr0 + b0));
    const uint4 w0b = __ldg(reinterpret_cast<const uint4*>(wr0 + b1));
    const uint32_t wa0[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
    const uint32_t wb0[4] = {w0b.x, w0b.y, w0b.z, w0b.w};
    float acc0 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc0 += xf0[2 * i]     * bf(static_cast<uint16_t>(wa0[i] & 0xffffu));
        acc0 += xf0[2 * i + 1] * bf(static_cast<uint16_t>(wa0[i] >> 16));
        acc0 += xf1[2 * i]     * bf(static_cast<uint16_t>(wb0[i] & 0xffffu));
        acc0 += xf1[2 * i + 1] * bf(static_cast<uint16_t>(wb0[i] >> 16));
    }
    acc0 = warpSum(acc0);

    float acc1 = 0.0f;
    if (has1) {
        const uint16_t* wr1 = Wp + static_cast<size_t>(j1) * C;
        const uint4 w1a = __ldg(reinterpret_cast<const uint4*>(wr1 + b0));
        const uint4 w1b = __ldg(reinterpret_cast<const uint4*>(wr1 + b1));
        const uint32_t wa1[4] = {w1a.x, w1a.y, w1a.z, w1a.w};
        const uint32_t wb1[4] = {w1b.x, w1b.y, w1b.z, w1b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc1 += xf0[2 * i]     * bf(static_cast<uint16_t>(wa1[i] & 0xffffu));
            acc1 += xf0[2 * i + 1] * bf(static_cast<uint16_t>(wa1[i] >> 16));
            acc1 += xf1[2 * i]     * bf(static_cast<uint16_t>(wb1[i] & 0xffffu));
            acc1 += xf1[2 * i + 1] * bf(static_cast<uint16_t>(wb1[i] >> 16));
        }
        acc1 = warpSum(acc1);
    }

    if (lane == 0) {
        sh[0][w] = acc0;
        sh[1][w] = acc1;
    }
    __syncthreads();
    if (w < 2) {
        if (w == 0 || has1) {
            float tot = lane < 9 ? sh[w][lane] : 0.0f;
            tot = warpSum(tot);
            if (lane == 0) emitRowdot(outp, row * J + j0 + w, tot, 1, 0);
        }
    }
}

// Multi-row W-reuse quad rowdot (wk + wv + wr + sink) for C=4608, rows=2..16:
// loads W[j0], W[j1] once across all rows in 358 CTAs x 288 threads; 1 barrier, 9-warp parallel reduce.
extern "C" __global__ void __launch_bounds__(288) tf_ink2_rowdot_quad_nr_v576(
    const uint16_t* __restrict__ x0p, const uint16_t* __restrict__ W0, uint16_t* __restrict__ o0, int J0,
    const uint16_t* __restrict__ x1p, const uint16_t* __restrict__ W1, uint16_t* __restrict__ o1, int J1,
    const uint16_t* __restrict__ x2p, const uint16_t* __restrict__ W2, uint16_t* __restrict__ o2, int J2,
    const uint16_t* __restrict__ x3p, const uint16_t* __restrict__ W3, uint16_t* __restrict__ o3, int J3,
    int rows, int C) {
    using namespace ink2p4;
    __shared__ float sh[16][2][9];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int n0 = (J0 + 1) >> 1, n1 = (J1 + 1) >> 1, n2 = (J2 + 1) >> 1;
    int bid = static_cast<int>(blockIdx.x);

    const uint16_t* xp;
    const uint16_t* Wp;
    uint16_t* outp;
    int J;
    if (bid < n0) {
        xp = x0p; Wp = W0; outp = o0; J = J0;
    } else if ((bid -= n0) < n1) {
        xp = x1p; Wp = W1; outp = o1; J = J1;
    } else if ((bid -= n1) < n2) {
        xp = x2p; Wp = W2; outp = o2; J = J2;
    } else {
        bid -= n2;
        xp = x3p; Wp = W3; outp = o3; J = J3;
    }
    const int j0 = bid * 2;
    const int j1 = j0 + 1;
    const bool has1 = (j1 < J);
    const int b0 = tid * 8, b1 = b0 + 2304;

    const uint16_t* wr0 = Wp + static_cast<size_t>(j0) * C;
    const uint4 w0a = __ldg(reinterpret_cast<const uint4*>(wr0 + b0));
    const uint4 w0b = __ldg(reinterpret_cast<const uint4*>(wr0 + b1));
    const uint32_t wa0[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
    const uint32_t wb0[4] = {w0b.x, w0b.y, w0b.z, w0b.w};
    float wf0a[8], wf0b[8], wf1a[8], wf1b[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0a[2 * i]     = bf(static_cast<uint16_t>(wa0[i] & 0xffffu));
        wf0a[2 * i + 1] = bf(static_cast<uint16_t>(wa0[i] >> 16));
        wf0b[2 * i]     = bf(static_cast<uint16_t>(wb0[i] & 0xffffu));
        wf0b[2 * i + 1] = bf(static_cast<uint16_t>(wb0[i] >> 16));
    }
    if (has1) {
        const uint16_t* wr1 = Wp + static_cast<size_t>(j1) * C;
        const uint4 w1a = __ldg(reinterpret_cast<const uint4*>(wr1 + b0));
        const uint4 w1b = __ldg(reinterpret_cast<const uint4*>(wr1 + b1));
        const uint32_t wa1[4] = {w1a.x, w1a.y, w1a.z, w1a.w};
        const uint32_t wb1[4] = {w1b.x, w1b.y, w1b.z, w1b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf1a[2 * i]     = bf(static_cast<uint16_t>(wa1[i] & 0xffffu));
            wf1a[2 * i + 1] = bf(static_cast<uint16_t>(wa1[i] >> 16));
            wf1b[2 * i]     = bf(static_cast<uint16_t>(wb1[i] & 0xffffu));
            wf1b[2 * i + 1] = bf(static_cast<uint16_t>(wb1[i] >> 16));
        }
    }

    for (int row = 0; row < rows; ++row) {
        const uint16_t* xr = xp + static_cast<size_t>(row) * C;
        const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xr + b0));
        const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xr + b1));
        const uint32_t xa0[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
        const uint32_t xa1[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x0l = bf(static_cast<uint16_t>(xa0[i] & 0xffffu));
            const float x0h = bf(static_cast<uint16_t>(xa0[i] >> 16));
            const float x1l = bf(static_cast<uint16_t>(xa1[i] & 0xffffu));
            const float x1h = bf(static_cast<uint16_t>(xa1[i] >> 16));
            acc0 += x0l * wf0a[2 * i];
            acc0 += x0h * wf0a[2 * i + 1];
            acc0 += x1l * wf0b[2 * i];
            acc0 += x1h * wf0b[2 * i + 1];
            if (has1) {
                acc1 += x0l * wf1a[2 * i];
                acc1 += x0h * wf1a[2 * i + 1];
                acc1 += x1l * wf1b[2 * i];
                acc1 += x1h * wf1b[2 * i + 1];
            }
        }
        acc0 = warpSum(acc0);
        if (has1) acc1 = warpSum(acc1);
        if (lane == 0) {
            sh[row][0][w] = acc0;
            sh[row][1][w] = acc1;
        }
    }
    __syncthreads();
    for (int idx = w; idx < rows * 2; idx += 9) {
        const int row = idx >> 1, ew = idx & 1;
        if (ew == 0 || has1) {
            float tot = lane < 9 ? sh[row][ew][lane] : 0.0f;
            tot = warpSum(tot);
            if (lane == 0) emitRowdot(outp, static_cast<size_t>(row) * J + j0 + ew, tot, 1, 0);
        }
    }
}
