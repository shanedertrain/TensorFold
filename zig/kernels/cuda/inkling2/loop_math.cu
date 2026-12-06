// Inkling 2 Mini: raw block residuals, two-bank messages, rank-64 gates and three-input QKV projection.
#include <cstdint>
#include <cuda_bf16.h>
#include "common/qmm_frag.cuh"

namespace ink2l {

constexpr int kRank = 64;
constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Every call has the same reduction tree: lanes' strided chains, each warp's butterfly, then warp 0 over partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

// A14(a): Mini's queried residual and message dot products scale after the dot, by binary32(1 / 48).
__device__ __forceinline__ float queryScale(int c) {
    return c == 2304 ? 1.0f / 48.0f : rsqrtf(static_cast<float>(c));
}

__device__ __forceinline__ void softmax2(float l0, float l1, float* w) {
    const float m = fmaxf(l0, l1);
    const float e0 = expf(l0 - m), e1 = expf(l1 - m);
    const float d = __fadd_rn(e0, e1);
    w[0] = __fdiv_rn(e0, d);
    w[1] = __fdiv_rn(e1, d);
}

struct ArArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, C], one completed state a pointer
    const void* partial;                 // the final source, BF16 or FP32 according to partial_bf16
    const float* query;                  // fp32 [nq, C]
    float* out;                          // fp32 [nq, rows, C], deliberately neither normalized nor rounded
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

template <int MN, int NQ>
__device__ __forceinline__ void arFast(const ArArgs& a, size_t row, int n, float* sh,
                                       float (&wts)[kMaxQueries][kMaxBlocks + 1], float* rr) {
    float vals[MN][5], ss[MN] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * 512;
        if (c < a.C) {
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float x = j < a.n_blocks ? bf(a.blocks[j][row * a.C + c])
                    : (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * a.C + c])
                                      : static_cast<const float*>(a.partial)[row * a.C + c]);
                vals[j][k] = x;
                ss[j] = __fmaf_rn(x, x, ss[j]);
            }
        }
    }
    blockSums<MN>(ss, sh);
    if (threadIdx.x < n) rr[threadIdx.x] = rsqrtf(__fadd_rn(__fdiv_rn(ss[threadIdx.x], static_cast<float>(a.C)), a.eps));
    __syncthreads();
    float dots[MN * NQ] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * 512;
        if (c < a.C) {
            float qv[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) qv[q] = a.query[static_cast<size_t>(q) * a.C + c];
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float normalized = __fmul_rn(vals[j][k], rr[j]);
                vals[j][k] = normalized;
#pragma unroll
                for (int q = 0; q < NQ; ++q) dots[j * NQ + q] = __fmaf_rn(qv[q], normalized, dots[j * NQ + q]);
            }
        }
    }
    blockSums<MN * NQ>(dots, sh);
    if (threadIdx.x == 0)
        for (int j = 0; j < n; ++j)
            for (int q = 0; q < NQ; ++q) wts[q][j] = __fmul_rn(dots[j * NQ + q], queryScale(a.C));
    __syncthreads();
    if (threadIdx.x < NQ) {
        float* l = wts[threadIdx.x]; float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            if (c < a.C) {
                float h = 0.0f;
#pragma unroll
                for (int j = 0; j < MN; ++j) if (j < n) h = __fmaf_rn(wts[q][j], vals[j][k], h);
                out[c] = h;
            }
        }
    }
}

// The AR half of Small's residual mix, without its fused RMSNorm. Needed before Mini's controller, not just after it.
__device__ void ar(const ArArgs a) {
    __shared__ float sh[32 * 15], wts[kMaxQueries][kMaxBlocks + 1], rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (a.C <= 5 * 512 && n <= 5 && (a.nq == 1 || a.nq == 3)) {
        if (n <= 2) { if (a.nq == 1) arFast<2, 1>(a, row, n, sh, wts, rr); else arFast<2, 3>(a, row, n, sh, wts, rr); }
        else if (n <= 4) { if (a.nq == 1) arFast<4, 1>(a, row, n, sh, wts, rr); else arFast<4, 3>(a, row, n, sh, wts, rr); }
        else { if (a.nq == 1) arFast<5, 1>(a, row, n, sh, wts, rr); else arFast<5, 3>(a, row, n, sh, wts, rr); }
        return;
    }
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * a.C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * a.C + c]) : static_cast<const float*>(a.partial)[row * a.C + c];
    };
    for (int j = 0; j < n; ++j) {
        float ss[1] = {0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) { const float x = entry(j, c); ss[0] = __fmaf_rn(x, x, ss[0]); }
        blockSums<1>(ss, sh);
        if (threadIdx.x == 0) rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(a.C)), a.eps));
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        float dots[kMaxQueries] = {};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float normalized = __fmul_rn(entry(j, c), rr[j]);
            for (int q = 0; q < a.nq; ++q) dots[q] = __fmaf_rn(a.query[static_cast<size_t>(q) * a.C + c], normalized, dots[q]);
        }
        blockSums<kMaxQueries>(dots, sh);
        if (threadIdx.x == 0) for (int q = 0; q < a.nq; ++q) wts[q][j] = __fmul_rn(dots[q], queryScale(a.C));
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        float* l = wts[threadIdx.x]; float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) h = __fmaf_rn(wts[q][j], __fmul_rn(entry(j, c), rr[j]), h);
            out[c] = h;
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar(const ink2l::ArArgs a) {
    ink2l::ar(a);
}

namespace ink2l {

// One block handles one token and role, sharing each bank's normalization across all 12 core queries.
__device__ void messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1, const float* __restrict__ qm, const float* __restrict__ qkv, float* __restrict__ out, int rows, int core_layers, int c, float eps) {
    __shared__ float sh[2 * 32], inv[2], w[2];
    const size_t row = blockIdx.x;
    const int role = blockIdx.y, odd = role == 3 || role == 2;
    const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
    const float* role_queries = role == 0 || role == 3 ? qm : qkv;
    float ss[2] = {};
    for (int i = threadIdx.x; i < c; i += blockDim.x) { const float x0 = bf(banks[0][i]), x1 = bf(banks[1][i]); ss[0] = __fmaf_rn(x0, x0, ss[0]); ss[1] = __fmaf_rn(x1, x1, ss[1]); }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) { inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps)); inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps)); }
    __syncthreads();
    for (int j = 0; j < core_layers; ++j) {
        const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
        float dots[2] = {};
        for (int i = threadIdx.x; i < c; i += blockDim.x) { const float q = query[i]; dots[0] = __fmaf_rn(q, __fmul_rn(bf(banks[0][i]), inv[0]), dots[0]); dots[1] = __fmaf_rn(q, __fmul_rn(bf(banks[1][i]), inv[1]), dots[1]); }
        blockSums<2>(dots, sh);
        if (threadIdx.x == 0) softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
        __syncthreads();
        float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
        for (int i = threadIdx.x; i < c; i += blockDim.x) dst[i] = __fadd_rn(__fmul_rn(w[0], __fmul_rn(bf(banks[0][i]), inv[0])), __fmul_rn(w[1], __fmul_rn(bf(banks[1][i]), inv[1])));
    }
}
// One gate a block: the frozen baseline the down/up halves are gated bit-equal against in the contract (not served).
__device__ void gate(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* __restrict__ out, int c, float eps) {
    __shared__ float sh[2 * 32], inv_h, inv_m;
    __shared__ uint16_t zeta[kRank];
    const size_t row = blockIdx.x;
    const float *hr = h + row * c, *mr = m + row * c;
    float ss[2] = {};
    for (int i = threadIdx.x; i < c; i += blockDim.x) { ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]); ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]); }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) { inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps)); inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps)); }
    __syncthreads();
    for (int r = 0; r < kRank; r += 2) {
        float acc[2] = {};
        const uint16_t *d0 = down + static_cast<size_t>(r) * (2 * c), *d1 = d0 + 2 * c;
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            const bool message = i >= c;
            const float n = bfr(__fmul_rn(message ? mr[i - c] : hr[i], message ? inv_m : inv_h));
            acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]); acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
        }
        blockSums<2>(acc, sh);
        if (threadIdx.x == 0) { zeta[r] = tobf(acc[0]); zeta[r + 1] = tobf(acc[1]); }
    }
    __syncthreads();
    float* dst = out + row * c;
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const uint16_t *f = forget + static_cast<size_t>(i) * kRank, *g = gain + static_cast<size_t>(i) * kRank;
        float sf = 0.0f, sg = 0.0f;
        for (int r = 0; r < kRank; ++r) { const float z = bf(zeta[r]); sf = __fmaf_rn(bf(f[r]), z, sf); sg = __fmaf_rn(bf(g[r]), z, sg); }
        dst[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(sf)), hr[i]), __fmul_rn(tanhf(sg), mr[i]));
    }
}

// A gate's down half, a block a row and rank pair: register-cached h/m (single read), exact 256-thread reduction.
__device__ void gateDown(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                         uint16_t* __restrict__ zeta, int c, float eps) {
    __shared__ float sh[64], inv_h, inv_m;
    const size_t row = blockIdx.x; const int r = 2 * static_cast<int>(blockIdx.y);
    const float *hr = h + row * c, *mr = m + row * c;
    const uint16_t *d0 = down + static_cast<size_t>(r) * (2 * c), *d1 = d0 + 2 * c;
    if (c <= 9 * 256) {
        float hv[9], mv[9], ss[2] = {};
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 256;
            if (i < c) { hv[k] = hr[i]; mv[k] = mr[i]; ss[0] = __fmaf_rn(hv[k], hv[k], ss[0]); ss[1] = __fmaf_rn(mv[k], mv[k], ss[1]); }
        }
        blockSums<2>(ss, sh);
        if (threadIdx.x == 0) { inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps)); inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps)); }
        __syncthreads();
        const float ih = inv_h, im = inv_m;
        float acc[2] = {};
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 256;
            if (i < c) { const float n = bfr(__fmul_rn(hv[k], ih)); acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]); acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]); }
        }
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 256;
            if (i < c) { const float n = bfr(__fmul_rn(mv[k], im)); acc[0] = __fmaf_rn(bf(d0[c + i]), n, acc[0]); acc[1] = __fmaf_rn(bf(d1[c + i]), n, acc[1]); }
        }
        blockSums<2>(acc, sh);
        if (threadIdx.x == 0) { zeta[row * kRank + r] = tobf(acc[0]); zeta[row * kRank + r + 1] = tobf(acc[1]); }
        return;
    }
    float ss[2] = {};
    for (int i = threadIdx.x; i < c; i += blockDim.x) { ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]); ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]); }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) { inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps)); inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps)); }
    __syncthreads();
    float acc[2] = {};
    for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
        const bool message = i >= c;
        const float n = bfr(__fmul_rn(message ? mr[i - c] : hr[i], message ? inv_m : inv_h));
        acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]); acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
    }
    blockSums<2>(acc, sh);
    if (threadIdx.x == 0) { zeta[row * kRank + r] = tobf(acc[0]); zeta[row * kRank + r + 1] = tobf(acc[1]); }
}

// A gate's up half: a thread an output column, forget/gain FP32 through tanh (A7(a)), the same ascending rank chains.
__device__ void gateUp(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                       const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) {
    __shared__ float z[kRank];
    const size_t row = blockIdx.x;
    if (threadIdx.x < kRank) z[threadIdx.x] = bf(zeta[row * kRank + threadIdx.x]);
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i >= c) return;
    const uint4* f = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(i) * kRank);
    const uint4* g = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(i) * kRank);
    float sf = 0.0f, sg = 0.0f;
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float zr = z[8 * q + t];
            const uint16_t fb = static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1)));
            const uint16_t gb = static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1)));
            sf = __fmaf_rn(bf(fb), zr, sf);
            sg = __fmaf_rn(bf(gb), zr, sg);
        }
    }
    const float fg = tanhf(sf), gg = tanhf(sg);
    // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
    const float keep = __fsub_rn(1.0f, fg);
    const float old = __fmul_rn(keep, h[row * c + i]);
    const float added = __fmul_rn(gg, m[row * c + i]);
    out[row * c + i] = __fadd_rn(old, added);
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv, float* __restrict__ out,
                          int rows, int core_layers, int c, float eps) { ink2l::messages(bank0, bank1, qm, qkv, out, rows, core_layers, c, eps); }
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                      const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* __restrict__ out,
                      int rows, int c, float eps) { (void)rows; ink2l::gate(h, m, down, forget, gain, out, c, eps); }
// Gate down: grid (rows, 32 rank pairs). Gate up: grid (rows, c / 64); it may write `out` in place of h.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta, int c, float eps) { ink2l::gateDown(h, m, down, zeta, c, eps); }
extern "C" __global__ void __launch_bounds__(64)
    tf_ink2_loop_gate_up(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta, const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) { ink2l::gateUp(h, m, zeta, forget, gain, out, c); }

// Mini QKV launch uses three independently normalized inputs; other kernels and cache/partial layouts are unchanged.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_project_qkv(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                             const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                             const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                             uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kRows = 16, kOutputs = 16, kSlice = 32;
    __shared__ uint16_t sx[kRows * kSlice], sw[kOutputs * kSlice];
    const int role = blockIdx.z;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = static_cast<int>(blockIdx.y) * kOutputs;
    if (j0 >= width) return;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int tr = threadIdx.x / kOutputs, tj = threadIdx.x % kOutputs;
    const int row = row0 + tr, j = j0 + tj;
    float sum = 0.0f;
    // A block reuses each normalized tile for 16 outputs and each weight tile for 16 prompt rows.
    for (int k0 = 0; k0 < c; k0 += kSlice) {
        for (int e = threadIdx.x; e < kRows * kSlice; e += blockDim.x) {
            const int r = e / kSlice, k = k0 + e % kSlice;
            sx[e] = row0 + r < rows && k < c ? x[static_cast<size_t>(row0 + r) * c + k] : 0;
            sw[e] = j0 + r < width && k < c ? w[static_cast<size_t>(j0 + r) * c + k] : 0;
        }
        __syncthreads();
        for (int k = 0; k < kSlice && k0 + k < c; ++k)
            sum = __fmaf_rn(ink2l::bf(sx[tr * kSlice + k]), ink2l::bf(sw[tj * kSlice + k]), sum);
        __syncthreads();
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
    if (row < rows && j < width) out[static_cast<size_t>(row) * width + j] = ink2l::tobf(sum);
}

namespace ink2l {

// Decode QKV, rows <= R, c % 64 == 0: a warp stages 32 weight rows in 64-column tiles, a thread sums one row in order.
template <int R>
__device__ __forceinline__ void qkvRows(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                                        const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                                        const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                        uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                                        uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kStride = 72;  // 64 columns + 8: a thread's 16-byte row reads fall in distinct banks
    __shared__ __align__(16) uint16_t ws[32 * kStride];
    __shared__ __align__(16) uint16_t xs[R * 64];
    const int role = blockIdx.y;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int j0 = static_cast<int>(blockIdx.x) * 32;
    if (j0 >= width) return;
    const int lane = threadIdx.x;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    // Lane l loads 16 bytes e = l + 32 i of the tile: row e / 8, columns 8 (e % 8) on.
    uint4 next[8];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i, row = j0 + (e >> 3);
            next[i] = row < width ? __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * c + k0) + (e & 7))
                                  : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    load(0);
    for (int k0 = 0; k0 < c; k0 += 64) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i;
            *reinterpret_cast<uint4*>(&ws[(e >> 3) * kStride + 8 * (e & 7)]) = next[i];
        }
        for (int e = lane; e < rows * 8; e += 32)
            *reinterpret_cast<uint4*>(&xs[8 * e]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(e >> 3) * c + k0) + (e & 7));
        __syncwarp();
        if (k0 + 64 < c) load(k0 + 64);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint4 wv8 = *reinterpret_cast<const uint4*>(&ws[lane * kStride + 8 * m]);
            const uint32_t ww[4] = {wv8.x, wv8.y, wv8.z, wv8.w};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= rows) break;
                const uint4 xv8 = *reinterpret_cast<const uint4*>(&xs[r * 64 + 8 * m]);
                const uint32_t xx[4] = {xv8.x, xv8.y, xv8.z, xv8.w};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float xf = bf(static_cast<uint16_t>(xx[t >> 1] >> (16 * (t & 1))));
                    const float wf = bf(static_cast<uint16_t>(ww[t >> 1] >> (16 * (t & 1))));
                    sum[r] = __fmaf_rn(xf, wf, sum[r]);
                }
            }
        }
    }
    const int j = j0 + lane;
    if (j >= width) return;
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) out[static_cast<size_t>(r) * width + j] = tobf(sum[r]);
}

}  // namespace ink2l

#define TF_INK2_QKV_ROWS(NAME, R)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32)                                                                 \
        NAME(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk, const uint16_t* __restrict__ uv,     \
             const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,     \
             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k, uint16_t* __restrict__ raw_v, int rows,     \
             int c, int q_width, int kv_width) {                                                                     \
        ink2l::qkvRows<R>(uq, uk, uv, wq, wk, wv, raw_q, raw_k, raw_v, rows, c, q_width, kv_width);                 \
    }
// Names spelled out for the kernel_symbols test: tf_ink2_loop_qkv_rows1 tf_ink2_loop_qkv_rows4 tf_ink2_loop_qkv_rows16
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows1, 1)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows4, 4)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows16, 16)

// Global dynamic taps: dot in FP32, store as BF16, and widen to FP32 before the convolution.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_round_bf16(const float* __restrict__ in, float* __restrict__ out, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ink2l::bf(ink2l::tobf(in[i]));
}
// Widen BF16 [rows][src_stride] (first cols entries per row) to FP32 [rows][cols] for FITQ unembed logits.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_bf16_to_f32_rows(const uint16_t* __restrict__ in, float* __restrict__ out, int rows, int cols, int src_stride) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(rows) * cols) return;
    const long long r = i / cols, c = i - r * cols;
    out[i] = ink2l::bf(in[r * src_stride + c]);
}

// Fast FP32->BF16 RMSNorm (replaces heavy tf_ink2_mix with n_blocks=0, query=0); explicit no-FMA matches ops.cu glue.
struct RmsNormArgs { const float* in[3]; const uint16_t* w[3]; uint16_t* out[3]; int c; float eps; };
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_rms_norm(const RmsNormArgs a) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const int role = blockIdx.y;
    const float* x = a.in[role] + row * a.c;
    const uint16_t* w = a.w[role];
    uint16_t* o = a.out[role] + row * a.c;
    if (a.c <= 5 * 512) {
        float v[5], s[1] = {0.0f};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            const float val = c < a.c ? x[c] : 0.0f;
            v[k] = val;
            s[0] = __fadd_rn(s[0], __fmul_rn(val, val));
        }
        ink2l::blockSums<1>(s, sh);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(a.c)), a.eps));
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            if (c < a.c) o[c] = ink2l::tobf(__fmul_rn(ink2l::bf(w[c]), __fmul_rn(v[k], r)));
        }
        return;
    }
    float s[1] = {0.0f};
    for (int c = threadIdx.x; c < a.c; c += blockDim.x) s[0] = __fadd_rn(s[0], __fmul_rn(x[c], x[c]));
    ink2l::blockSums<1>(s, sh);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(a.c)), a.eps));
    for (int c = threadIdx.x; c < a.c; c += blockDim.x) o[c] = ink2l::tobf(__fmul_rn(ink2l::bf(w[c]), __fmul_rn(x[c], r)));
}

// Batched 3-role attention controller decode (blockIdx.z = role 0..2), bit-equal to gateDown/gateUp.
struct Gate3Args {
    const float* h[3]; const float* m[3]; const uint16_t* down[3]; const uint16_t* forget[3];
    const uint16_t* gain[3]; uint16_t* zeta[3]; float* out[3]; int c; float eps;
};
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down3(const Gate3Args a) {
    const int role = blockIdx.z;
    ink2l::gateDown(a.h[role], a.m[role], a.down[role], a.zeta[role], a.c, a.eps);
}
extern "C" __global__ void __launch_bounds__(64) tf_ink2_loop_gate_up3(const Gate3Args a) {
    const int role = blockIdx.z;
    ink2l::gateUp(a.h[role], a.m[role], a.zeta[role], a.forget[role], a.gain[role], a.out[role], a.c);
}

// Prefill controller step 1: normalize h and m once per row into BF16 joined[rows][2*C].
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_norm_join(const float* __restrict__ h, const float* __restrict__ m, uint16_t* __restrict__ joined, int c, float eps) {
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const float *hr = h + row * c, *mr = m + row * c;
    uint16_t* jr = joined + row * (2 * c);
    float ss[2] = {};
    for (int i = threadIdx.x; i < c; i += blockDim.x) { ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]); ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]); }
    ink2l::blockSums<2>(ss, sh);
    const float ih = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
    const float im = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    for (int i = threadIdx.x; i < c; i += blockDim.x) { jr[i] = ink2l::tobf(__fmul_rn(hr[i], ih)); jr[c + i] = ink2l::tobf(__fmul_rn(mr[i], im)); }
}

// Prefill controller step 2: BF16 Tensor-Core GEMM joined[rows, 2C] @ down[64, 2C]^T -> zeta[rows, 64] BF16.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_down_tc(const uint16_t* __restrict__ joined, const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta, int rows, int k2) {
    __shared__ __align__(16) uint16_t sa[32][40], sb[64][40];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = w >> 1, wc = w & 1, row0 = static_cast<int>(blockIdx.x) * 32;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k2; k0 += 32) {
        const int ar = tid >> 2, ac = (tid & 3) * 8;
        *reinterpret_cast<uint4*>(&sa[ar][ac]) = (row0 + ar < rows) ? *reinterpret_cast<const uint4*>(joined + static_cast<size_t>(row0 + ar) * k2 + k0 + ac) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int idx = tid + 128 * i, br = idx >> 2, bc = (idx & 3) * 8; *reinterpret_cast<uint4*>(&sb[br][bc]) = *reinterpret_cast<const uint4*>(down + static_cast<size_t>(br) * k2 + k0 + bc); }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const uint32_t a[4] = { *reinterpret_cast<const uint32_t*>(&sa[wr * 16 + g][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sa[wr * 16 + g + 8][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sa[wr * 16 + g][ks + 2 * t + 8]), *reinterpret_cast<const uint32_t*>(&sa[wr * 16 + g + 8][ks + 2 * t + 8]) };
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int nr = wc * 32 + j * 8 + g; qmm_frag::mma(acc[j], a, *reinterpret_cast<const uint32_t*>(&sb[nr][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sb[nr][ks + 2 * t + 8])); }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = wc * 32 + j * 8 + 2 * t, r0 = row0 + wr * 16 + g, r1 = r0 + 8;
        if (r0 < rows) { zeta[static_cast<size_t>(r0) * ink2l::kRank + col] = ink2l::tobf(acc[j][0]); zeta[static_cast<size_t>(r0) * ink2l::kRank + col + 1] = ink2l::tobf(acc[j][1]); }
        if (r1 < rows) { zeta[static_cast<size_t>(r1) * ink2l::kRank + col] = ink2l::tobf(acc[j][2]); zeta[static_cast<size_t>(r1) * ink2l::kRank + col + 1] = ink2l::tobf(acc[j][3]); }
    }
}

// Prefill controller step 3: BF16 Tensor-Core GEMM zeta[rows,64] @ {forget,gain}[C,64]^T + fused tanh & 4-step blend.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_up_tc(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                            const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int rows, int c) {
    __shared__ __align__(16) uint16_t sz[32][72], sf[64][72], sg[64][72];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = w >> 1, wc = w & 1;
    const int row0 = static_cast<int>(blockIdx.x) * 32, col0 = static_cast<int>(blockIdx.y) * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) { const int idx = tid + 128 * i, r = idx >> 3, kc = (idx & 7) * 8; *reinterpret_cast<uint4*>(&sz[r][kc]) = (row0 + r < rows) ? *reinterpret_cast<const uint4*>(zeta + static_cast<size_t>(row0 + r) * ink2l::kRank + kc) : make_uint4(0u, 0u, 0u, 0u); }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + 128 * i, n = idx >> 3, kc = (idx & 7) * 8; const bool ok = col0 + n < c;
        *reinterpret_cast<uint4*>(&sf[n][kc]) = ok ? *reinterpret_cast<const uint4*>(forget + static_cast<size_t>(col0 + n) * ink2l::kRank + kc) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sg[n][kc]) = ok ? *reinterpret_cast<const uint4*>(gain + static_cast<size_t>(col0 + n) * ink2l::kRank + kc) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    float af[4][4] = {}, ag[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < ink2l::kRank; ks += 16) {
        const uint32_t a[4] = { *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t + 8]), *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t + 8]) };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nr = wc * 32 + j * 8 + g;
            qmm_frag::mma(af[j], a, *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t + 8]));
            qmm_frag::mma(ag[j], a, *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t]), *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t + 8]));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = row0 + wr * 16 + g + (e >= 2 ? 8 : 0), col = col0 + wc * 32 + j * 8 + 2 * t + (e & 1);
            if (r < rows && col < c) { const size_t at = static_cast<size_t>(r) * c + col; out[at] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[j][e])), h[at]), __fmul_rn(tanhf(ag[j][e]), m[at])); }
        }
}

#include "loop_math_fast.cuh"
#include "loop_math_p4.cuh"
#include "loop_math_p5.cuh"
#include "loop_fuse_w3.cuh"
