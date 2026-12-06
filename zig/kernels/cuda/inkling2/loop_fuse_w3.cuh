// Inkling-2-Mini fused and vectorized loop kernels (sm_80/sm_86, 0 spills, 0 ULP bit-exact).
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include "common/qmm_frag.cuh"
#include "fitq_rot.cuh"

namespace ink2lw3 {

constexpr int kRank = 64;
constexpr int kRotThreads = 288;
constexpr int kRotWarps = 9;

__device__ __forceinline__ float bf(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t tobf(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float fastTanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int N>
__device__ __forceinline__ void bsum288(float (&v)[N], float* sh) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int w = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = wsum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xffffffffu, wsum(lane < kRotWarps ? sh[i * 32 + lane] : 0.0f), 0);
}

__device__ __forceinline__ void unpack8(uint4 u, float (&dst)[8]) {
  const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[2 * i] = bf(static_cast<uint16_t>(ww[i] & 0xffffu));
    dst[2 * i + 1] = bf(static_cast<uint16_t>(ww[i] >> 16));
  }
}

__device__ __forceinline__ void store8(uint16_t* dst, const uint16_t (&ob)[8]) {
  *reinterpret_cast<uint4*>(dst) = make_uint4(pack2(ob[0], ob[1]), pack2(ob[2], ob[3]), pack2(ob[4], ob[5]), pack2(ob[6], ob[7]));
}

__device__ __forceinline__ void loadF8(const float* src, float (&dst)[8]) {
  const float4 v0 = __ldg(reinterpret_cast<const float4*>(src));
  const float4 v1 = __ldg(reinterpret_cast<const float4*>(src + 4));
  dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
  dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

__device__ __forceinline__ void storeF8(float* dst, const float (&src)[8]) {
  *reinterpret_cast<float4*>(dst) = make_float4(src[0], src[1], src[2], src[3]);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(src[4], src[5], src[6], src[7]);
}

__device__ __forceinline__ unsigned arrive_acq_rel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ void st_cg_f32x2(float* p, float a, float b) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}

__device__ __forceinline__ float4 ld_cg_f32x4(const float* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p)
               : "memory");
  return r;
}

__device__ __forceinline__ void st_release_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Register-direct rot_256_8 identical to ink2fq2::rot256_vals (288 threads, 0 ULP bit-exact).
__device__ __forceinline__ void rot256_vals(
    size_t row, int tid, int D, const uint16_t (&ob)[8], const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum,
    float* r_mx, int* r_sum) {
  const int lane = tid & 31, w = tid >> 5, base = tid * 8;
  float x[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = (base + j < D) ? tf_fitq::bf2f_bits(ob[j]) : 0.0f;
  if (isign) {
    const uint32_t word = __ldg(isign + (base >> 5));
    const int shft = base & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (base + j < D) x[j] = tf_fitq::fneg_if(x[j], (word >> (shft + j)) & 1u);
  }
  tf_fitq::fwht_cta<8, 256>(x, tid, kRotThreads, lane, nullptr);
  float m = 0.0f;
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
    for (int j = 0; j < 8; ++j) x[j] = 0.0f;
  }
  const float s = amax > 0.0f && !bad ? tf_fitq::fdiv(127.0f, amax) : 0.0f;
  int sum = 0;
  uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(x[4 * k + i], s), 12582912.0f));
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

struct GateUpFastArgs {
  const float* h[3];
  const float* m[3];
  const uint16_t* forget[3];
  const uint16_t* gain[3];
  const uint16_t* zeta[3];
  float* out[3];
  int rows;
  int c;
};

struct ArJoinNq1Args {
  const uint16_t* blocks[8];
  const void* partial;
  const float* query;
  float* out;            // [rows][C] FP32 h
  const float* m[3];     // [3][rows][C] FP32 m
  uint16_t* joined[3];   // [3][rows][2*C] BF16
  int n_blocks;
  int partial_bf16;
  int rows;
  int c;
  float eps;
  int pad;
};

struct GateUpRmsRotArgs {
  const float* h[3];
  const float* m[3];
  const uint16_t* zeta[3];
  const uint16_t* forget[3];
  const uint16_t* gain[3];
  const uint16_t* norm_w[3];
  uint16_t* norm_out[3];
  const uint32_t* isign[4];
  int8_t* xq[4];
  float* xamax[4];
  int* xsum[4];
  int rows;
  int c;
  int ldq;
  int is_multi;
  float eps;
  int pad;
};

struct GateUpRmsRot1uArgs {
  GateUpRmsRotArgs base;
  float* tmp_raw[3];     // [3][C] L2-resident scratch (9 KiB/role)
  unsigned* done;        // [3] atomic arrival counters (zeroed on last arrival)
};

template <int MN>
__device__ __forceinline__ void arOneQ(
    const ArJoinNq1Args& a, size_t row, int n, const float (&tv)[8],
    float (&h_out)[8], float* sh1, float* sh2) {
  const int C = a.c, base = static_cast<int>(threadIdx.x) * 8;
  float vals[MN][8], ss[MN] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    if (j < a.n_blocks) {
      unpack8(__ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base)), vals[j]);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) vals[j][k] = tv[k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) ss[j] = __fmaf_rn(vals[j][k], vals[j][k], ss[j]);
  }
  bsum288<MN>(ss, sh1);
  float rr[MN], qv[8], dots[MN] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), a.eps)) : 0.0f;
  loadF8(a.query + base, qv);
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    const float rj = rr[j];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float nv = __fmul_rn(vals[j][k], rj);
      vals[j][k] = nv;
      dots[j] = __fmaf_rn(qv[k], nv, dots[j]);
    }
  }
  bsum288<MN>(dots, sh2);
  const float sc = rsqrtf(static_cast<float>(C));
  float wts[MN], mx = -INFINITY, d = 0.0f;
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) { wts[j] = __fmul_rn(dots[j], sc); mx = fmaxf(mx, wts[j]); }
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) d = __fadd_rn(d, expf(wts[j] - mx));
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) wts[j] = __fdiv_rn(expf(wts[j] - mx), d);

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float hv = 0.0f;
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) hv = __fmaf_rn(wts[j], vals[j][k], hv);
    h_out[k] = hv;
  }
  storeF8(a.out + row * C + base, h_out);
}

}  // namespace ink2lw3

// Coalesced 128x64 TC gate_up (float4 h/m/out via SMEM epilogue, 39.4 KiB SMEM, 0 spills, 0 ULP).
extern "C" __global__ void __launch_bounds__(128, 2)
tf_ink2_loop_gate_up_tc_w3(const ink2lw3::GateUpFastArgs a) {
  using namespace ink2lw3;
  __shared__ __align__(16) uint16_t sz[32][72], sf[64][72], sg[64][72];
  __shared__ __align__(16) float st_f[32][64], st_g[32][64];

  const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = w >> 1, wc = w & 1, role = static_cast<int>(blockIdx.z);
  const int row_base = static_cast<int>(blockIdx.x) * 128, col0 = static_cast<int>(blockIdx.y) * 64, c = a.c;
  const uint16_t* forget = a.forget[role];
  const uint16_t* gain = a.gain[role];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + 128 * i, n = idx >> 3, kc = (idx & 7) * 8;
    const bool ok = col0 + n < c;
    tf_common::cp16z(&sf[n][kc], forget + static_cast<size_t>(ok ? col0 + n : 0) * kRank + kc, ok);
    tf_common::cp16z(&sg[n][kc], gain + static_cast<size_t>(ok ? col0 + n : 0) * kRank + kc, ok);
  }
  tf_common::cp_commit();
  tf_common::cp_wait<0>();

  const float* hp = a.h[role];
  const float* mp = a.m[role];
  float* op = a.out[role];
  const uint16_t* zeta = a.zeta[role];

  for (int sub = 0; sub < 4; ++sub) {
    const int row0 = row_base + sub * 32;
    if (row0 >= a.rows) break;
    if (sub > 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 128 * i, r = idx >> 3, kc = (idx & 7) * 8;
      const bool ok = row0 + r < a.rows;
      tf_common::cp16z(&sz[r][kc], zeta + static_cast<size_t>(ok ? row0 + r : 0) * kRank + kc, ok);
    }
    tf_common::cp_commit();
    tf_common::cp_wait<0>();
    __syncthreads();

    float af[4][4] = {}, ag[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < kRank; ks += 16) {
      const uint32_t av[4] = {
          *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t]),
          *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t]),
          *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t + 8]),
          *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t + 8]),
      };
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int nr = wc * 32 + j * 8 + g;
        qmm_frag::mma(af[j], av, *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t + 8]));
        qmm_frag::mma(ag[j], av, *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t + 8]));
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lc = wc * 32 + j * 8 + 2 * t, lr0 = wr * 16 + g, lr1 = lr0 + 8;
      st_f[lr0][lc] = af[j][0]; st_f[lr0][lc + 1] = af[j][1];
      st_f[lr1][lc] = af[j][2]; st_f[lr1][lc + 1] = af[j][3];
      st_g[lr0][lc] = ag[j][0]; st_g[lr0][lc + 1] = ag[j][1];
      st_g[lr1][lc] = ag[j][2]; st_g[lr1][lc + 1] = ag[j][3];
    }
    __syncthreads();
    const int er0 = tid >> 4, ec = (tid & 15) * 4;
    if (col0 + ec < c) {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int lr = er0 + step * 8;
        const int r = row0 + lr;
        if (r < a.rows) {
          const size_t at = static_cast<size_t>(r) * c + col0 + ec;
          const float4 hv = __ldg(reinterpret_cast<const float4*>(hp + at));
          const float4 mv = __ldg(reinterpret_cast<const float4*>(mp + at));
          const float4 fv = *reinterpret_cast<const float4*>(&st_f[lr][ec]);
          const float4 gv = *reinterpret_cast<const float4*>(&st_g[lr][ec]);
          *reinterpret_cast<float4*>(op + at) = make_float4(
              __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(fv.x)), hv.x), __fmul_rn(fastTanh(gv.x), mv.x)),
              __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(fv.y)), hv.y), __fmul_rn(fastTanh(gv.y), mv.y)),
              __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(fv.z)), hv.z), __fmul_rn(fastTanh(gv.z), mv.z)),
              __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(fv.w)), hv.w), __fmul_rn(fastTanh(gv.w), mv.w)));
        }
      }
    }
  }
}

// Fused sliding+msg AR(nq=1) + 3-role norm_join into BF16 joined[0..2] (grid=rows, block=288, 0 ULP).
extern "C" __global__ void __launch_bounds__(288)
tf_ink2_loop_ar_join_nq1_3r_w3(const ink2lw3::ArJoinNq1Args a) {
  using namespace ink2lw3;
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32 * 4];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), C = a.c, base = tid * 8, n = a.n_blocks + 1;

  float tv[8];
  if (a.partial_bf16) {
    unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), tv);
  } else {
    loadF8(static_cast<const float*>(a.partial) + row * C + base, tv);
  }
  float hv[8];
  if (n <= 2) arOneQ<2>(a, row, n, tv, hv, sh1, sh2);
  else if (n <= 4) arOneQ<4>(a, row, n, tv, hv, sh1, sh2);
  else arOneQ<5>(a, row, n, tv, hv, sh1, sh2);

  float mv0[8], mv1[8], mv2[8], ss[4] = {};
  loadF8(a.m[0] + row * C + base, mv0);
  loadF8(a.m[1] + row * C + base, mv1);
  loadF8(a.m[2] + row * C + base, mv2);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[0] = __fmaf_rn(hv[k], hv[k], ss[0]);
    ss[1] = __fmaf_rn(mv0[k], mv0[k], ss[1]);
    ss[2] = __fmaf_rn(mv1[k], mv1[k], ss[2]);
    ss[3] = __fmaf_rn(mv2[k], mv2[k], ss[3]);
  }
  bsum288<4>(ss, sh3);
  const float ih = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), a.eps));
  const float im0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), a.eps));
  const float im1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[2], static_cast<float>(C)), a.eps));
  const float im2 = rsqrtf(__fadd_rn(__fdiv_rn(ss[3], static_cast<float>(C)), a.eps));

  uint16_t hb[8], mb0[8], mb1[8], mb2[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    hb[k] = tobf(__fmul_rn(hv[k], ih));
    mb0[k] = tobf(__fmul_rn(mv0[k], im0));
    mb1[k] = tobf(__fmul_rn(mv1[k], im1));
    mb2[k] = tobf(__fmul_rn(mv2[k], im2));
  }
  const uint4 h_u4 = make_uint4(pack2(hb[0], hb[1]), pack2(hb[2], hb[3]), pack2(hb[4], hb[5]), pack2(hb[6], hb[7]));
  *reinterpret_cast<uint4*>(a.joined[0] + row * (2 * C) + base) = h_u4;
  *reinterpret_cast<uint4*>(a.joined[1] + row * (2 * C) + base) = h_u4;
  *reinterpret_cast<uint4*>(a.joined[2] + row * (2 * C) + base) = h_u4;
  store8(a.joined[0] + row * (2 * C) + C + base, mb0);
  store8(a.joined[1] + row * (2 * C) + C + base, mb1);
  store8(a.joined[2] + row * (2 * C) + C + base, mb2);
}

// Fused 1u decode gate_up TC + last-arriver RMSNorm + rot_256_8 (grid=36x1xroles, block=288, 0 ULP).
extern "C" __global__ void __launch_bounds__(288)
tf_ink2_loop_gate_up_rms_rot_1u_w3(const ink2lw3::GateUpRmsRot1uArgs args) {
  using namespace ink2lw3;
  const GateUpRmsRotArgs& a = args.base;
  __shared__ __align__(16) uint16_t sz[72];
  __shared__ float sh_ss[32], r_mx[32];
  __shared__ int r_sum[32];
  __shared__ int is_last;

  const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int role = static_cast<int>(blockIdx.z);
  const int blk = static_cast<int>(blockIdx.x);
  const int C = a.c;

  if (tid < 8) {
    *reinterpret_cast<uint4*>(&sz[tid * 8]) = __ldg(reinterpret_cast<const uint4*>(a.zeta[role] + tid * 8));
  }
  __syncthreads();

  if (w < 8) {
    const int col_base = blk * 64 + w * 8;
    const uint16_t* forget = a.forget[role];
    const uint16_t* gain = a.gain[role];
    const float* hp = a.h[role];
    const float* mp = a.m[role];
    float* op = args.tmp_raw[role];
    const int nr = col_base + g;
    float af[4] = {}, ag[4] = {};
#pragma unroll
    for (int ks = 0; ks < kRank; ks += 16) {
      const uint32_t av[4] = {
          g == 0 ? *reinterpret_cast<const uint32_t*>(&sz[ks + 2 * t]) : 0u,
          0u,
          g == 0 ? *reinterpret_cast<const uint32_t*>(&sz[ks + 2 * t + 8]) : 0u,
          0u,
      };
      const uint16_t* fp = forget + static_cast<size_t>(nr) * kRank + ks + 2 * t;
      const uint16_t* gp = gain + static_cast<size_t>(nr) * kRank + ks + 2 * t;
      qmm_frag::mma(af, av, __ldg(reinterpret_cast<const uint32_t*>(fp)),
                    __ldg(reinterpret_cast<const uint32_t*>(fp + 8)));
      qmm_frag::mma(ag, av, __ldg(reinterpret_cast<const uint32_t*>(gp)),
                    __ldg(reinterpret_cast<const uint32_t*>(gp + 8)));
    }
    if (g == 0) {
      const int col = col_base + 2 * t;
      const float2 hv = __ldg(reinterpret_cast<const float2*>(hp + col));
      const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + col));
      const float v0 = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[0])), hv.x), __fmul_rn(fastTanh(ag[0]), mv.x));
      const float v1 = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[1])), hv.y), __fmul_rn(fastTanh(ag[1]), mv.y));
      st_cg_f32x2(op + col, v0, v1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    const unsigned old = arrive_acq_rel(args.done + role, 1u);
    is_last = (old == 35u) ? 1 : 0;
    if (old == 35u) st_release_u32(args.done + role, 0u);
  }
  __syncthreads();
  if (!is_last) return;

  const int base = tid * 8;
  float v[8];
  const float* xp = args.tmp_raw[role] + base;
  const float4 f0 = ld_cg_f32x4(xp);
  const float4 f1 = ld_cg_f32x4(xp + 4);
  v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
  v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
  float s[1] = {0.0f};
#pragma unroll
  for (int k = 0; k < 8; ++k) s[0] = __fadd_rn(s[0], __fmul_rn(v[k], v[k]));
  bsum288<1>(s, sh_ss);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  float nw[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(a.norm_w[role] + base)), nw);
  uint16_t ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = tobf(__fmul_rn(nw[k], __fmul_rn(v[k], inv)));
  store8(a.norm_out[role] + base, ob);
  if (!a.is_multi) {
    rot256_vals(0, tid, C, ob, a.isign[0], a.xq[0], a.ldq, a.xamax[0], a.xsum[0], r_mx, r_sum);
  } else if (role == 0) {
    rot256_vals(0, tid, C, ob, a.isign[0], a.xq[0], a.ldq, a.xamax[0], a.xsum[0], r_mx, r_sum);
    tf_fitq::rbar(kRotThreads);
    rot256_vals(0, tid, C, ob, a.isign[1], a.xq[1], a.ldq, a.xamax[1], a.xsum[1], r_mx, r_sum);
  } else {
    const int sl = role + 1;
    rot256_vals(0, tid, C, ob, a.isign[sl], a.xq[sl], a.ldq, a.xamax[sl], a.xsum[sl], r_mx, r_sum);
  }
}
