// Optimized HC dense mix with SMEM sigmoid LUT and streaming stores (100% bit-exact).
#pragma once
namespace fn_hc_opt {
using namespace tf_glue;
__device__ __forceinline__ uint4 hcr_pack8(const float (&x)[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(x[0], x[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(x[2], x[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(x[4], x[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(x[6], x[7]);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                      *reinterpret_cast<const uint32_t*>(&b1),
                      *reinterpret_cast<const uint32_t*>(&b2),
                      *reinterpret_cast<const uint32_t*>(&b3));
}

__device__ __forceinline__ void stcs_uint4(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}


__device__ __forceinline__ float mix_sig_smem(uint32_t ub, const uint16_t* __restrict__ s_lut) {
    const uint32_t e = (ub >> 7) & 0xFFu;
    const uint32_t sign = ub >> 15;
    uint32_t out_u16;
    if (e - fn_hro_lut::LUT_E0 < static_cast<uint32_t>(fn_hro_lut::LUT_NE)) {
        out_u16 = s_lut[(sign * fn_hro_lut::LUT_NE + (e - fn_hro_lut::LUT_E0)) * 128 + (ub & 127u)];
    } else if (e < static_cast<uint32_t>(fn_hro_lut::LUT_E0)) {
        out_u16 = 0x3f00u;
    } else if (e < 255u) {
        out_u16 = sign ? 0x0000u : 0x3f80u;
    } else {
        out_u16 = (ub & 127u) ? 0x7fc0u : (sign ? 0x0000u : 0x3f80u);
    }
    return __uint_as_float(out_u16 << 16);
}

__device__ __forceinline__ float mix_sig_ldg_noexp(uint32_t ub) {
    const uint32_t e = (ub >> 7) & 0xFFu;
    const uint32_t sign = ub >> 15;
    uint32_t out_u16;
    if (e - fn_hro_lut::LUT_E0 < static_cast<uint32_t>(fn_hro_lut::LUT_NE)) {
        out_u16 = __ldg(&fn_hro_lut::BSIG_LUT[(sign * fn_hro_lut::LUT_NE + (e - fn_hro_lut::LUT_E0)) * 128 + (ub & 127u)]);
    } else if (e < static_cast<uint32_t>(fn_hro_lut::LUT_E0)) {
        out_u16 = 0x3f00u;
    } else if (e < 255u) {
        out_u16 = sign ? 0x0000u : 0x3f80u;
    } else {
        out_u16 = (ub & 127u) ? 0x7fc0u : (sign ? 0x0000u : 0x3f80u);
    }
    return __uint_as_float(out_u16 << 16);
}

template <bool USE_SMEM_LUT>
__device__ __forceinline__ void hc_dense_mix_lut_impl(
        const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ NORMED,
        __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
        int M, int D, int SS, int plant_fault) {
    __shared__ uint16_t s_lut[USE_SMEM_LUT ? fn_hro_lut::LUT_N : 1];
    if constexpr (USE_SMEM_LUT) {
        const uint4* src = reinterpret_cast<const uint4*>(fn_hro_lut::BSIG_LUT);
        uint4* dst = reinterpret_cast<uint4*>(s_lut);
        for (int idx = static_cast<int>(threadIdx.x); idx < fn_hro_lut::LUT_N / 8; idx += static_cast<int>(blockDim.x))
            dst[idx] = __ldg(src + idx);
        __syncthreads();
    }

    const int q = static_cast<int>(threadIdx.x) & 3;
    const int d8 = D >> 3;
    const int d32 = D >> 5;

    if (SS == 4 && blockDim.x == d8) {
        const int col8 = static_cast<int>(threadIdx.x) * 8;
        const int grp = static_cast<int>(threadIdx.x) >> 2;
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const long long rbase = static_cast<long long>(r) * 4 * D + col8;
            const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(UP + rbase));
            const uint4 n0 = __ldg(reinterpret_cast<const uint4*>(NORMED + rbase));
            const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(UP + rbase + D));
            const uint4 n1 = __ldg(reinterpret_cast<const uint4*>(NORMED + rbase + D));
            const uint4 u2 = __ldg(reinterpret_cast<const uint4*>(UP + rbase + 2 * D));
            const uint4 n2 = __ldg(reinterpret_cast<const uint4*>(NORMED + rbase + 2 * D));
            const uint4 u3 = __ldg(reinterpret_cast<const uint4*>(UP + rbase + 3 * D));
            const uint4 n3 = __ldg(reinterpret_cast<const uint4*>(NORMED + rbase + 3 * D));

            float total[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            auto acc_stream = [&](const uint4& uw, const uint4& nw) {
                const uint32_t uw4[4] = {uw.x, uw.y, uw.z, uw.w};
                const uint32_t nw4[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ub0 = uw4[k] & 0xFFFFu, ub1 = uw4[k] >> 16;
                    const float nv0 = __uint_as_float(nw4[k] << 16);
                    const float nv1 = __uint_as_float(nw4[k] & 0xFFFF0000u);
                    const float s0 = USE_SMEM_LUT ? mix_sig_smem(ub0, s_lut) : mix_sig_ldg_noexp(ub0);
                    const float s1 = USE_SMEM_LUT ? mix_sig_smem(ub1, s_lut) : mix_sig_ldg_noexp(ub1);
                    total[2 * k]     = __fadd_rn(total[2 * k],     rbf(__fmul_rn(s0, nv0)));
                    total[2 * k + 1] = __fadd_rn(total[2 * k + 1], rbf(__fmul_rn(s1, nv1)));
                }
            };
            acc_stream(u0, n0);
            acc_stream(u1, n1);
            acc_stream(u2, n2);
            acc_stream(u3, n3);

            float m[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) m[j] = rbf(__fmul_rn(total[j], 0.25f));
            if (plant_fault && r == 0 && threadIdx.x == 0) m[0] = rbf(m[0] + 1.0f);
            stcs_uint4(MIXED + static_cast<long long>(r) * D + col8, hcr_pack8(m));

            float sum = 0.f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                if (q == qq) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, m[j]);
                }
                const float before = __shfl_up_sync(0xffffffffu, sum, 1);
                if (q == qq + 1) sum = before;
            }
            if (q == 3) XSM[static_cast<long long>(r) * d32 + grp] = sum;
        }
        return;
    }

    const bool pow4 = (SS == 4);
    for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
        for (int i = static_cast<int>(threadIdx.x); i < d8; i += static_cast<int>(blockDim.x)) {
            float total[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int stream = 0; stream < SS; ++stream) {
                const long long at = (static_cast<long long>(r) * SS + stream) * D + 8 * i;
                const uint4 uw = __ldg(reinterpret_cast<const uint4*>(UP + at));
                const uint4 nw = __ldg(reinterpret_cast<const uint4*>(NORMED + at));
                const uint32_t uw4[4] = {uw.x, uw.y, uw.z, uw.w};
                const uint32_t nw4[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ub0 = uw4[k] & 0xFFFFu, ub1 = uw4[k] >> 16;
                    const float nv0 = __uint_as_float(nw4[k] << 16);
                    const float nv1 = __uint_as_float(nw4[k] & 0xFFFF0000u);
                    const float s0 = USE_SMEM_LUT ? mix_sig_smem(ub0, s_lut) : mix_sig_ldg_noexp(ub0);
                    const float s1 = USE_SMEM_LUT ? mix_sig_smem(ub1, s_lut) : mix_sig_ldg_noexp(ub1);
                    total[2 * k]     = __fadd_rn(total[2 * k],     rbf(__fmul_rn(s0, nv0)));
                    total[2 * k + 1] = __fadd_rn(total[2 * k + 1], rbf(__fmul_rn(s1, nv1)));
                }
            }
            float m[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                m[j] = rbf(pow4 ? __fmul_rn(total[j], 0.25f) : __fdiv_rn(total[j], static_cast<float>(SS)));
            if (plant_fault && r == 0 && i == 0) m[0] = rbf(m[0] + 1.0f);
            stcs_uint4(MIXED + static_cast<long long>(r) * D + 8 * i, hcr_pack8(m));
            float sum = 0.f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                if (q == qq) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, m[j]);
                }
                const float before = __shfl_up_sync(0xffffffffu, sum, 1);
                if (q == qq + 1) sum = before;
            }
            if (q == 3) XSM[static_cast<long long>(r) * d32 + (i >> 2)] = sum;
        }
    }
}

extern "C" __global__ void __launch_bounds__(320) fn_hc_dense_mix_lut_smem_opt(
        const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
        __nv_bfloat16* MIXED, float* XSM, int M, int D, int SS, int plant_fault = 0) {
    hc_dense_mix_lut_impl<true>(UP, NORMED, MIXED, XSM, M, D, SS, plant_fault);
}
}  // namespace fn_hc_opt
