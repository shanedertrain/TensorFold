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
