// Bit-exact 512t smem-direct decode + 288t uint4 prefill FITQ rot_256_8 producers and fused combine+conv.
#pragma once

namespace ink2fq2 {

constexpr int kMaxBlocks = 8, kMaxQueries = 3, kRotThreads = 288, kRotWarps = 9;

__device__ __forceinline__ float bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int N>
__device__ __forceinline__ void bsum1(float (&v)[N], float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = wsum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xffffffffu, wsum(lane < nw ? sh[i * 32 + lane] : 0.f), 0);
}

__device__ __forceinline__ void unpack8(uint4 u, float (&dst)[8]) {
  const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[2 * i] = bf16(static_cast<uint16_t>(ww[i] & 0xffffu));
    dst[2 * i + 1] = bf16(static_cast<uint16_t>(ww[i] >> 16));
  }
}

__device__ __forceinline__ void store8(uint16_t* dst, const uint16_t (&ob)[8]) {
  *reinterpret_cast<uint4*>(dst) = make_uint4(pack2(ob[0], ob[1]), pack2(ob[2], ob[3]), pack2(ob[4], ob[5]), pack2(ob[6], ob[7]));
}

// Register-direct rot_256_8 for 288 threads (uses named barrier rbar(288) so 512t callers can exit warps 9..15 early).
__device__ __forceinline__ void rot256_vals(
    size_t row, int tid, int D, const uint16_t (&ob)[8], const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum,
    float* r_mx, int* r_sum) {
  const int lane = tid & 31, w = tid >> 5, base = tid * 8;
  float x[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = (base + j < D) ? tf_fitq::bf2f_bits(ob[j]) : 0.f;
  if (isign) {
    const uint32_t word = __ldg(isign + (base >> 5));
    const int shft = base & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (base + j < D) x[j] = tf_fitq::fneg_if(x[j], (word >> (shft + j)) & 1u);
  }
  tf_fitq::fwht_cta<8, 256>(x, tid, kRotThreads, lane, nullptr);
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = fabsf(x[j]);
    m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
  }
  m = tf_fitq::warp_max(m);
  if (lane == 0) r_mx[w] = m;
  tf_fitq::rbar(kRotThreads);
  float amax = r_mx[0];
#pragma unroll
  for (int i = 1; i < kRotWarps; ++i) amax = fmaxf(amax, r_mx[i]);
  const bool bad = amax == __int_as_float(0x7F800000);
  if (bad) {
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = 0.f;
  }
  const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
  int sum = 0;
  uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(x[4 * k + i], s), 12582912.f));
      sum += int(int8_t(q[i] & 255u));
    }
    if (base + 4 * k < ldq) dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
  }
  sum = tf_fitq::warp_isum(sum);
  if (lane == 0) r_sum[w] = sum;
  tf_fitq::rbar(kRotThreads);
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int i = 0; i < kRotWarps; ++i) tot += r_sum[i];
    xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
    xsum[row] = tot;
  }
}

__device__ __forceinline__ void rot256_smem(
    size_t row, int tid, int D, const uint16_t* s_out, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum,
    float* r_mx, int* r_sum) {
  const uint4 u = *reinterpret_cast<const uint4*>(s_out + tid * 8);
  const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
  uint16_t ob[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) { ob[2 * i] = static_cast<uint16_t>(ww[i] & 0xffffu); ob[2 * i + 1] = static_cast<uint16_t>(ww[i] >> 16); }
  rot256_vals(row, tid, D, ob, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

struct MultiRotOut {
  const uint32_t* isign[4];
  int8_t* xq[4];
  float* xamax[4];
  int* xsum[4];
  int ldq;
  int pad;
};

struct RmsMultiRotArgs {
  const float* in[3];
  const uint16_t* w[3];
  uint16_t* out[3];
  MultiRotOut rot;
  int c;
  float eps;
};

// Bit-exact 512-thread single-query residual mix with only 3 __syncthreads() (register rr & softmax, split sh).
template <int MN>
__device__ __forceinline__ void mixOneQ512(
    const ink2fq::MixArgs& a, size_t row, int n, int q_idx, bool write_out,
    float* sh1, float* sh2, float* sh3, uint16_t* s_out) {
  const int C = a.C, tid = static_cast<int>(threadIdx.x);
  float vals[MN][5], ss[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) {
        const float x = j < a.n_blocks ? bf16(__ldg(a.blocks[j] + row * C + c))
            : (a.partial_bf16 ? bf16(__ldg(static_cast<const uint16_t*>(a.partial) + row * C + c))
                              : __ldg(static_cast<const float*>(a.partial) + row * C + c));
        vals[j][k] = x;
        ss[j] = __fadd_rn(ss[j], __fmul_rn(x, x));
      }
    }
  }
  bsum1<MN>(ss, sh1);
  float rr[MN];
#pragma unroll
  for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), 1e-6f)) : 0.f;
  const float* qp = a.query + static_cast<size_t>(q_idx) * C;
  float dots[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
      const float qv = __ldg(qp + c);
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) {
        const float nv = __fmul_rn(vals[j][k], rr[j]);
        vals[j][k] = nv;
        dots[j] = __fadd_rn(dots[j], __fmul_rn(qv, nv));
      }
    }
  }
  bsum1<MN>(dots, sh2);
  const float sc = rsqrtf(static_cast<float>(C));
  float wts[MN], m = -INFINITY, t = 0.f;
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) { wts[j] = __fmul_rn(dots[j], sc); m = fmaxf(m, wts[j]); }
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) t = __fadd_rn(t, expf(__fsub_rn(wts[j], m)));
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) wts[j] = __fdiv_rn(expf(__fsub_rn(wts[j], m)), t);
  float s[1] = {0.f}, hc[5];
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    float h = 0.f;
    if (c < C) {
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) h = __fadd_rn(h, __fmul_rn(wts[j], vals[j][k]));
    }
    s[0] = __fadd_rn(s[0], __fmul_rn(h, h));
    hc[k] = h;
  }
  bsum1<1>(s, sh3);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  const uint16_t* np = a.norm[q_idx];
  uint16_t* go = a.out + (static_cast<size_t>(q_idx) * a.rows + row) * C;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
      const uint16_t ob = tobf16(__fmul_rn(bf16(__ldg(np + c)), __fmul_rn(hc[k], r)));
      s_out[c] = ob;
      if (write_out) go[c] = ob;
    }
  }
}

// 288-thread uint4/float4 prefill mix (rows >= 64, 3 __syncthreads(), zero s_out smem).
template <int MN, int NQ>
__device__ __forceinline__ void mixVec288(
    const ink2fq::MixArgs& a, size_t row, int n, float* sh1, float* sh2, float* sh3, uint16_t (&ob)[NQ][8]) {
  const int C = a.C, base = static_cast<int>(threadIdx.x) * 8;
  float vals[MN][8], ss[MN] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    if (j < a.n_blocks) unpack8(__ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base)), vals[j]);
    else if (a.partial_bf16) unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), vals[j]);
    else {
      const float* pp = static_cast<const float*>(a.partial) + row * C + base;
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(pp)), f1 = __ldg(reinterpret_cast<const float4*>(pp + 4));
      vals[j][0] = f0.x; vals[j][1] = f0.y; vals[j][2] = f0.z; vals[j][3] = f0.w;
      vals[j][4] = f1.x; vals[j][5] = f1.y; vals[j][6] = f1.z; vals[j][7] = f1.w;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) ss[j] = __fadd_rn(ss[j], __fmul_rn(vals[j][k], vals[j][k]));
  }
  bsum1<MN>(ss, sh1);
  float rr[MN], qv[NQ][8], dots[MN * NQ] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), 1e-6f)) : 0.f;
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const float* qp = a.query + static_cast<size_t>(q) * C + base;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp)), q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
    qv[q][0] = q0.x; qv[q][1] = q0.y; qv[q][2] = q0.z; qv[q][3] = q0.w;
    qv[q][4] = q1.x; qv[q][5] = q1.y; qv[q][6] = q1.z; qv[q][7] = q1.w;
  }
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    const float rj = rr[j];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float nv = __fmul_rn(vals[j][k], rj);
      vals[j][k] = nv;
#pragma unroll
      for (int q = 0; q < NQ; ++q) dots[j * NQ + q] = __fadd_rn(dots[j * NQ + q], __fmul_rn(qv[q][k], nv));
    }
  }
  bsum1<MN * NQ>(dots, sh2);
  const float sc = rsqrtf(static_cast<float>(C));
  float wts[NQ][MN];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float m = -INFINITY, t = 0.f;
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) { wts[q][j] = __fmul_rn(dots[j * NQ + q], sc); m = fmaxf(m, wts[q][j]); }
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) t = __fadd_rn(t, expf(__fsub_rn(wts[q][j], m)));
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) wts[q][j] = __fdiv_rn(expf(__fsub_rn(wts[q][j], m)), t);
  }
  float s[NQ] = {}, hc[NQ][8];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float h = 0.f;
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) h = __fadd_rn(h, __fmul_rn(wts[q][j], vals[j][k]));
      s[q] = __fadd_rn(s[q], __fmul_rn(h, h));
      hc[q][k] = h;
    }
  }
  bsum1<NQ>(s, sh3);
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[q], static_cast<float>(C)), a.eps));
    float nw[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(a.norm[q] + base)), nw);
#pragma unroll
    for (int k = 0; k < 8; ++k) ob[q][k] = tobf16(__fmul_rn(nw[k], __fmul_rn(hc[q][k], r)));
    store8(a.out + (static_cast<size_t>(q) * a.rows + row) * C + base, ob[q]);
  }
}

}  // namespace ink2fq2

// Bit-exact 512t RMSNorm + rbar(288) smem-direct rot_256_8 (decode rows < 64).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_rms_rot256_v2(
    const float* __restrict__ in, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int C, float eps,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq2;
  __shared__ __align__(16) uint16_t s_out[2304];
  __shared__ float sh[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xp = in + row * C;
  uint16_t* op = out + row * C;
  float v[5], s[1] = {0.f};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    const float val = c < C ? __ldg(xp + c) : 0.f;
    v[k] = val;
    s[0] = __fadd_rn(s[0], __fmul_rn(val, val));
  }
  bsum1<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), eps));
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) { const uint16_t ob = tobf16(__fmul_rn(bf16(__ldg(w + c)), __fmul_rn(v[k], r))); s_out[c] = ob; op[c] = ob; }
  }
  __syncthreads();
  if (tid >= kRotThreads) return;
  rot256_smem(row, tid, C, s_out, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Bit-exact 512t mix (nq=1, n<=5) + rbar(288) smem-direct rot_256_8 (decode rows < 64).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_mix_rot256_v2(
    const ink2fq::MixArgs a, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq2;
  __shared__ __align__(16) uint16_t s_out[2304];
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
  if (!a.query) {
    float v[5], s[1] = {0.f};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int c = tid + k * 512;
      const float val = c < C ? (a.partial_bf16 ? bf16(__ldg(static_cast<const uint16_t*>(a.partial) + row * C + c))
                                                : __ldg(static_cast<const float*>(a.partial) + row * C + c)) : 0.f;
      v[k] = val;
      s[0] = __fadd_rn(s[0], __fmul_rn(val, val));
    }
    bsum1<1>(s, sh1);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
    uint16_t* op = a.out + row * C;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int c = tid + k * 512;
      if (c < C) { const uint16_t ob = tobf16(__fmul_rn(bf16(__ldg(a.norm[0] + c)), __fmul_rn(v[k], r))); s_out[c] = ob; op[c] = ob; }
    }
  } else if (n == 1) mixOneQ512<1>(a, row, n, 0, true, sh1, sh2, sh3, s_out);
  else if (n == 2) mixOneQ512<2>(a, row, n, 0, true, sh1, sh2, sh3, s_out);
  else if (n <= 4) mixOneQ512<4>(a, row, n, 0, true, sh1, sh2, sh3, s_out);
  else mixOneQ512<5>(a, row, n, 0, true, sh1, sh2, sh3, s_out);
  __syncthreads();
  if (tid >= kRotThreads) return;
  rot256_smem(row, tid, C, s_out, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Bit-exact 512t parallel 4-slot RMSNorm + rbar(288) rot_256_8 (grid.y=4 on decode rows < 64).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_rms_rot_multi256(const ink2fq2::RmsMultiRotArgs a) {
  using namespace ink2fq2;
  __shared__ __align__(16) uint16_t s_out[2304];
  __shared__ float sh[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int sl = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), C = a.c;
  const int role = sl <= 1 ? 0 : sl - 1;
  const bool write_out = sl != 1;
  const float* xp = a.in[role] + row * C;
  const uint16_t* wp = a.w[role];
  uint16_t* op = a.out[role] + row * C;
  float v[5], s[1] = {0.f};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    const float val = c < C ? __ldg(xp + c) : 0.f;
    v[k] = val;
    s[0] = __fadd_rn(s[0], __fmul_rn(val, val));
  }
  bsum1<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
      const uint16_t ob = tobf16(__fmul_rn(bf16(__ldg(wp + c)), __fmul_rn(v[k], r)));
      s_out[c] = ob;
      if (write_out) op[c] = ob;
    }
  }
  __syncthreads();
  if (tid >= kRotThreads) return;
  rot256_smem(row, tid, C, s_out, a.rot.isign[sl], a.rot.xq[sl], a.rot.ldq, a.rot.xamax[sl], a.rot.xsum[sl], r_mx, r_sum);
}

// Bit-exact 512t parallel 4-slot single-query mix + rbar(288) rot_256_8 (lean 4.6 KB smem, grid.y=4, rows < 64).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_mix_rot_multi256(
    const ink2fq::MixArgs a, const ink2fq2::MultiRotOut ro) {
  using namespace ink2fq2;
  __shared__ __align__(16) uint16_t s_out[2304];
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int sl = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
  const int q_idx = a.nq == 1 ? 0 : (sl <= 1 ? 0 : sl - 1);
  const bool write_out = a.nq == 1 ? (sl == 0) : (sl != 1);
  if (n == 1) mixOneQ512<1>(a, row, n, q_idx, write_out, sh1, sh2, sh3, s_out);
  else if (n == 2) mixOneQ512<2>(a, row, n, q_idx, write_out, sh1, sh2, sh3, s_out);
  else if (n <= 4) mixOneQ512<4>(a, row, n, q_idx, write_out, sh1, sh2, sh3, s_out);
  else mixOneQ512<5>(a, row, n, q_idx, write_out, sh1, sh2, sh3, s_out);
  __syncthreads();
  if (tid >= kRotThreads) return;
  rot256_smem(row, tid, C, s_out, ro.isign[sl], ro.xq[sl], ro.ldq, ro.xamax[sl], ro.xsum[sl], r_mx, r_sum);
}

#include "modelopt_fitq_pf.cuh"

// Fused warp-sorted float4 MoE combine + static mlp_conv (mode=2) for single-row-per-stream decode (bit-exact).
extern "C" __global__ void __launch_bounds__(64) tf_ink2moe_combine_conv_f32(
    const int32_t* __restrict__ pick, const float* __restrict__ wts, const float* __restrict__ ey,
    float* __restrict__ state, const uint16_t* __restrict__ conv_w, const float* __restrict__ resid,
    uint16_t* __restrict__ out, const int4* __restrict__ segs, long long state_stride,
    int rows, int hidden, int slots, int experts) {
  using namespace ink2fq2;
  __shared__ int ord_slot[32];
  __shared__ float ord_wt[32];
  __shared__ int ord_n;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  if (threadIdx.x < 32) {
    const int lane = static_cast<int>(threadIdx.x);
    int ex = (lane < slots) ? pick[r * slots + lane] : 0x7fffffff;
    if (ex < 0 || ex >= experts) ex = 0x7fffffff;
    const float wv = (lane < slots && ex != 0x7fffffff) ? wts[r * slots + lane] : 0.f;
    int cnt = 0;
    for (int n = 0; n < slots; ++n) {
      int mv = ex, ml = lane;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int ol = __shfl_xor_sync(0xffffffffu, ml, o);
        if (ov < mv || (ov == mv && ol < ml)) { mv = ov; ml = ol; }
      }
      const int best_ex = __shfl_sync(0xffffffffu, mv, 0);
      if (best_ex == 0x7fffffff) break;
      const int best_l = __shfl_sync(0xffffffffu, ml, 0);
      const float best_w = __shfl_sync(0xffffffffu, wv, best_l);
      if (lane == 0) { ord_slot[cnt] = best_l; ord_wt[cnt] = best_w; }
      if (lane == best_l) ex = 0x7fffffff;
      ++cnt;
    }
    if (lane == 0) ord_n = cnt;
  }
  __syncthreads();
  const int h0 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x) * 4;
  if (h0 >= hidden) return;
  const int cnt = ord_n;
  float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
  for (int k = 0; k < cnt; ++k) {
    const float w = ord_wt[k];
    const size_t pair = static_cast<size_t>(r) * slots + ord_slot[k];
    const float4 v = __ldg(reinterpret_cast<const float4*>(ey + pair * hidden + h0));
    t0 = __fadd_rn(t0, __fmul_rn(w, v.x)); t1 = __fadd_rn(t1, __fmul_rn(w, v.y));
    t2 = __fadd_rn(t2, __fmul_rn(w, v.z)); t3 = __fadd_rn(t3, __fmul_rn(w, v.w));
  }
  const float x[4] = {bf16(tobf16(t0)), bf16(tobf16(t1)), bf16(tobf16(t2)), bf16(tobf16(t3))};
  const int slot = segs ? segs[r].z : 0;
  float* st = state + slot * state_stride;
  const float4 s0 = *reinterpret_cast<const float4*>(st + h0);
  const float4 s1 = *reinterpret_cast<const float4*>(st + hidden + h0);
  const float4 s2 = *reinterpret_cast<const float4*>(st + 2 * hidden + h0);
  const float4 rv = __ldg(reinterpret_cast<const float4*>(resid + static_cast<size_t>(r) * hidden + h0));
  const float h0a[4] = {s0.x, s0.y, s0.z, s0.w}, h1a[4] = {s1.x, s1.y, s1.z, s1.w};
  const float h2a[4] = {s2.x, s2.y, s2.z, s2.w}, ra[4] = {rv.x, rv.y, rv.z, rv.w};
  const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(h0) * 4));
  const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(h0 + 2) * 4));
  const uint2 ws[4] = {make_uint2(w01.x, w01.y), make_uint2(w01.z, w01.w), make_uint2(w23.x, w23.y), make_uint2(w23.z, w23.w)};
  uint16_t ob[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float y = __fadd_rn(__fmul_rn(bf16(ws[j].x & 0xffffu), h0a[j]), __fmul_rn(bf16(ws[j].x >> 16), h1a[j]));
    y = __fadd_rn(y, __fmul_rn(bf16(ws[j].y & 0xffffu), h2a[j]));
    y = __fadd_rn(y, __fmul_rn(bf16(ws[j].y >> 16), x[j]));
    y = __fdiv_rn(__fadd_rn(y, x[j]), 2.2360679774997896f);
    ob[j] = tobf16(__fadd_rn(ra[j], bf16(tobf16(y))));
  }
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(r) * hidden + h0) = make_uint2(pack2(ob[0], ob[1]), pack2(ob[2], ob[3]));
  *reinterpret_cast<float4*>(st + h0) = s1;
  *reinterpret_cast<float4*>(st + hidden + h0) = s2;
  *reinterpret_cast<float4*>(st + 2 * hidden + h0) = make_float4(x[0], x[1], x[2], x[3]);
}

#include "modelopt_fitq_p4.cuh"
