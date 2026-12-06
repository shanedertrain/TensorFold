// Inkling-2-Mini 1u router, small-J TC rowdot, and register-sliding prep_conv_kv_pf (sm_80/86).
#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace ink2rw3 {

__device__ __forceinline__ float bf(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t tobf(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float bfr(float f) {
  return bf(tobf(f));
}

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float fastTanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fastSigmoid(float x) {
  return __fmaf_rn(0.5f, fastTanh(__fmul_rn(0.5f, x)), 0.5f);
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

__device__ __forceinline__ void emitRowdot(void* __restrict__ out, size_t idx, float s, int out_bf16, int act) {
  if (act == 1) s = 1.0f / (1.0f + expf(-s));
  else if (act == 2) s = bfr(s);
  if (out_bf16) static_cast<uint16_t*>(out)[idx] = tobf(s);
  else static_cast<float*>(out)[idx] = s;
}

}  // namespace ink2rw3

#if !defined(INK2_W3_SELECT) || defined(INK2_W3_OPS)
#include "common/qmm_frag.cuh"

// Fast 1u router + top-K (E=128, C=2304, K=8): 32 CTAs x 4 experts/CTA (grid=32, block=288, 0 ULP).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_router_topk_1u_w3(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ scores, int* __restrict__ pick, float* __restrict__ wts,
    unsigned* __restrict__ done, int C, float scale, int pad_sentinel) {
  using namespace ink2rw3;
  __shared__ float sh[4][9];
  __shared__ int is_last;

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
  const int e0 = static_cast<int>(blockIdx.x) * 4;

  // Load x[base..base+7] once into registers and reuse across all 4 experts.
  const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + base));
  const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w};
  float xf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xf[2 * i] = bf(static_cast<uint16_t>(xa[i] & 0xffffu));
    xf[2 * i + 1] = bf(static_cast<uint16_t>(xa[i] >> 16));
  }

  float s[4] = {};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(e0 + k) * C + base));
    const uint32_t wa[4] = {wu.x, wu.y, wu.z, wu.w};
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = __fadd_rn(acc, __fmul_rn(xf[2 * i], bf(static_cast<uint16_t>(wa[i] & 0xffffu))));
      acc = __fadd_rn(acc, __fmul_rn(xf[2 * i + 1], bf(static_cast<uint16_t>(wa[i] >> 16))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    s[k] = acc;
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) sh[k][w] = s[k];
  }
  __syncthreads();

  // 4 warps reduce the 4 experts in parallel!
  if (w < 4) {
    float v = lane < 9 ? sh[w][lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) st_cg_f32(scores + e0 + w, 1.0f / (1.0f + expf(-v)));
  }
  __syncthreads();

  if (tid == 0) {
    const unsigned old = arrive_acq_rel(done, 1u);
    is_last = (old == 31u) ? 1 : 0;
    if (old == 31u) st_release_u32(done, 0u);
  }
  __syncthreads();
  if (!is_last || w != 0) return;

  float sc[4], sel[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ex = lane + (i << 5);
    sc[i] = ld_cg_f32(scores + ex);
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
    pick[lane] = my_id;
    wts[lane] = my_sc / (sum + 1e-20f) * scale;
  } else if (pad_sentinel >= 0 && lane == 8) {
    pick[8] = pad_sentinel;
    wts[8] = 0.0f;
  }
}

// Fast 1u router + top-K for Inkling-2-Small (E=384, C=4608, K=8): 96 CTAs x 4 experts/CTA (grid=96, block=288).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_router_topk_1u_w3_384_4608(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ scores, int* __restrict__ pick, float* __restrict__ wts,
    unsigned* __restrict__ done, int C, float scale, int pad_sentinel, int ep_e0, int ep_e1, int ep_loc) {
  using namespace ink2rw3;
  __shared__ float sh[2][9];
  __shared__ int is_last;

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
  const int b0 = tid * 8, b1 = b0 + 2304;
  const int e0 = static_cast<int>(blockIdx.x) * 2;

  const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x + b0));
  const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x + b1));
  const uint16_t* wk0 = W + static_cast<size_t>(e0) * C;
  const uint16_t* wk1 = W + static_cast<size_t>(e0 + 1) * C;
  const uint4 w0a = __ldg(reinterpret_cast<const uint4*>(wk0 + b0));
  const uint4 w0b = __ldg(reinterpret_cast<const uint4*>(wk0 + b1));
  const uint4 w1a = __ldg(reinterpret_cast<const uint4*>(wk1 + b0));
  const uint4 w1b = __ldg(reinterpret_cast<const uint4*>(wk1 + b1));

  const uint32_t xa0[4] = {x0.x, x0.y, x0.z, x0.w};
  const uint32_t xa1[4] = {x1.x, x1.y, x1.z, x1.w};
  float xf0[8], xf1[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xf0[2 * i] = bf(static_cast<uint16_t>(xa0[i] & 0xffffu));
    xf0[2 * i + 1] = bf(static_cast<uint16_t>(xa0[i] >> 16));
    xf1[2 * i] = bf(static_cast<uint16_t>(xa1[i] & 0xffffu));
    xf1[2 * i + 1] = bf(static_cast<uint16_t>(xa1[i] >> 16));
  }

  const uint32_t wa0[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
  const uint32_t wb0[4] = {w0b.x, w0b.y, w0b.z, w0b.w};
  float acc0 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc0 = __fadd_rn(acc0, __fmul_rn(xf0[2 * i], bf(static_cast<uint16_t>(wa0[i] & 0xffffu))));
    acc0 = __fadd_rn(acc0, __fmul_rn(xf0[2 * i + 1], bf(static_cast<uint16_t>(wa0[i] >> 16))));
    acc0 = __fadd_rn(acc0, __fmul_rn(xf1[2 * i], bf(static_cast<uint16_t>(wb0[i] & 0xffffu))));
    acc0 = __fadd_rn(acc0, __fmul_rn(xf1[2 * i + 1], bf(static_cast<uint16_t>(wb0[i] >> 16))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, o));

  const uint32_t wa1[4] = {w1a.x, w1a.y, w1a.z, w1a.w};
  const uint32_t wb1[4] = {w1b.x, w1b.y, w1b.z, w1b.w};
  float acc1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc1 = __fadd_rn(acc1, __fmul_rn(xf0[2 * i], bf(static_cast<uint16_t>(wa1[i] & 0xffffu))));
    acc1 = __fadd_rn(acc1, __fmul_rn(xf0[2 * i + 1], bf(static_cast<uint16_t>(wa1[i] >> 16))));
    acc1 = __fadd_rn(acc1, __fmul_rn(xf1[2 * i], bf(static_cast<uint16_t>(wb1[i] & 0xffffu))));
    acc1 = __fadd_rn(acc1, __fmul_rn(xf1[2 * i + 1], bf(static_cast<uint16_t>(wb1[i] >> 16))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, o));

  if (lane == 0) {
    sh[0][w] = acc0;
    sh[1][w] = acc1;
  }
  __syncthreads();

  if (w < 2) {
    float v = lane < 9 ? sh[w][lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) st_cg_f32(scores + e0 + w, 1.0f / (1.0f + expf(-v)));
  }
  __syncthreads();

  if (tid == 0) {
    const unsigned old = arrive_acq_rel(done, 1u);
    is_last = (old == 191u) ? 1 : 0;
    if (old == 191u) st_release_u32(done, 0u);
  }
  __syncthreads();
  if (!is_last || w != 0) return;

  float sc[12], sel[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    const int ex = lane + (i << 5);
    sc[i] = ld_cg_f32(scores + ex);
    sel[i] = sc[i] + __ldg(bias + ex);
  }
  int my_id = 0;
  float my_sc = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = sel[0];
    int id = lane;
#pragma unroll
    for (int i = 1; i < 12; ++i) {
      if (sel[i] > v) { v = sel[i]; id = lane + (i << 5); }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    const int got = __shfl_sync(0xffffffffu, id, 0);
    const int gl = got & 31, gi = got >> 5;
    float local_sc = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) if (gi == i) local_sc = sc[i];
    const float gs = __shfl_sync(0xffffffffu, local_sc, gl);
    if (lane == k) { my_id = got; my_sc = gs; }
    if (gl == lane) {
#pragma unroll
      for (int i = 0; i < 12; ++i) if (gi == i) sel[i] = -INFINITY;
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += __shfl_sync(0xffffffffu, my_sc, k);
  if (lane < 8) {
    float w_val = my_sc / (sum + 1e-20f) * scale;
    int p_val = my_id;
    if (ep_loc > 0) {
      if (p_val >= ep_e0 && p_val < ep_e1) p_val -= ep_e0;
      else { p_val = ep_loc; w_val = 0.0f; }
    }
    pick[lane] = p_val;
    wts[lane] = w_val;
  } else if (pad_sentinel >= 0 && lane == 8) {
    pick[8] = ep_loc > 0 ? ep_loc : pad_sentinel;
    wts[8] = 0.0f;
  }
}

// Multi-row router + top-K + EP remap for Inkling-2-Small (E=384, C=4608, K=8, rows=2..32):
// loads W[e0], W[e0+1] once across all rows in 192 CTAs x 288 threads; last CTA runs top-8 across 9 warps.
extern "C" __global__ void __launch_bounds__(288) tf_ink2_router_topk_nr_w3_384_4608(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ scores, int* __restrict__ pick, float* __restrict__ wts,
    unsigned* __restrict__ done, int rows, int C, float scale, int pad_sentinel, int ep_e0, int ep_e1, int ep_loc) {
  using namespace ink2rw3;
  __shared__ float sh[32][2][9];
  __shared__ int is_last;

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
  const int b0 = tid * 8, b1 = b0 + 2304;
  const int e0 = static_cast<int>(blockIdx.x) * 2;

  const uint16_t* wk0 = W + static_cast<size_t>(e0) * C;
  const uint16_t* wk1 = W + static_cast<size_t>(e0 + 1) * C;
  const uint4 w0a = __ldg(reinterpret_cast<const uint4*>(wk0 + b0));
  const uint4 w0b = __ldg(reinterpret_cast<const uint4*>(wk0 + b1));
  const uint4 w1a = __ldg(reinterpret_cast<const uint4*>(wk1 + b0));
  const uint4 w1b = __ldg(reinterpret_cast<const uint4*>(wk1 + b1));
  const uint32_t wa0[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
  const uint32_t wb0[4] = {w0b.x, w0b.y, w0b.z, w0b.w};
  const uint32_t wa1[4] = {w1a.x, w1a.y, w1a.z, w1a.w};
  const uint32_t wb1[4] = {w1b.x, w1b.y, w1b.z, w1b.w};
  float wf0a[8], wf0b[8], wf1a[8], wf1b[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    wf0a[2 * i] = bf(static_cast<uint16_t>(wa0[i] & 0xffffu));
    wf0a[2 * i + 1] = bf(static_cast<uint16_t>(wa0[i] >> 16));
    wf0b[2 * i] = bf(static_cast<uint16_t>(wb0[i] & 0xffffu));
    wf0b[2 * i + 1] = bf(static_cast<uint16_t>(wb0[i] >> 16));
    wf1a[2 * i] = bf(static_cast<uint16_t>(wa1[i] & 0xffffu));
    wf1a[2 * i + 1] = bf(static_cast<uint16_t>(wa1[i] >> 16));
    wf1b[2 * i] = bf(static_cast<uint16_t>(wb1[i] & 0xffffu));
    wf1b[2 * i + 1] = bf(static_cast<uint16_t>(wb1[i] >> 16));
  }

  for (int row = 0; row < rows; ++row) {
    const uint16_t* xr = x + static_cast<size_t>(row) * C;
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr + b0));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr + b1));
    const uint32_t xa0[4] = {x0.x, x0.y, x0.z, x0.w};
    const uint32_t xa1[4] = {x1.x, x1.y, x1.z, x1.w};
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x0l = bf(static_cast<uint16_t>(xa0[i] & 0xffffu));
      const float x0h = bf(static_cast<uint16_t>(xa0[i] >> 16));
      const float x1l = bf(static_cast<uint16_t>(xa1[i] & 0xffffu));
      const float x1h = bf(static_cast<uint16_t>(xa1[i] >> 16));
      acc0 = __fadd_rn(acc0, __fmul_rn(x0l, wf0a[2 * i]));
      acc0 = __fadd_rn(acc0, __fmul_rn(x0h, wf0a[2 * i + 1]));
      acc0 = __fadd_rn(acc0, __fmul_rn(x1l, wf0b[2 * i]));
      acc0 = __fadd_rn(acc0, __fmul_rn(x1h, wf0b[2 * i + 1]));
      acc1 = __fadd_rn(acc1, __fmul_rn(x0l, wf1a[2 * i]));
      acc1 = __fadd_rn(acc1, __fmul_rn(x0h, wf1a[2 * i + 1]));
      acc1 = __fadd_rn(acc1, __fmul_rn(x1l, wf1b[2 * i]));
      acc1 = __fadd_rn(acc1, __fmul_rn(x1h, wf1b[2 * i + 1]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, o));
      acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, o));
    }
    if (lane == 0) {
      sh[row][0][w] = acc0;
      sh[row][1][w] = acc1;
    }
  }
  __syncthreads();
  for (int idx = w; idx < rows * 2; idx += 9) {
    const int row = idx >> 1, ew = idx & 1;
    float v = lane < 9 ? sh[row][ew][lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) st_cg_f32(scores + static_cast<size_t>(row) * 384 + e0 + ew, 1.0f / (1.0f + expf(-v)));
  }
  __syncthreads();

  if (tid == 0) {
    const unsigned old = arrive_acq_rel(done, 1u);
    is_last = (old == 191u) ? 1 : 0;
    if (old == 191u) st_release_u32(done, 0u);
  }
  __syncthreads();
  if (!is_last) return;

  const int stride = pad_sentinel >= 0 ? 9 : 8;
  for (int row = w; row < rows; row += 9) {
    const float* rs = scores + static_cast<size_t>(row) * 384;
    float sc[12], sel[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      const int ex = lane + (i << 5);
      sc[i] = ld_cg_f32(rs + ex);
      sel[i] = sc[i] + __ldg(bias + ex);
    }
    int my_id = 0;
    float my_sc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = sel[0];
      int id = lane;
#pragma unroll
      for (int i = 1; i < 12; ++i) {
        if (sel[i] > v) { v = sel[i]; id = lane + (i << 5); }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      const int got = __shfl_sync(0xffffffffu, id, 0);
      const int gl = got & 31, gi = got >> 5;
      float local_sc = 0.0f;
#pragma unroll
      for (int i = 0; i < 12; ++i) if (gi == i) local_sc = sc[i];
      const float gs = __shfl_sync(0xffffffffu, local_sc, gl);
      if (lane == k) { my_id = got; my_sc = gs; }
      if (gl == lane) {
#pragma unroll
        for (int i = 0; i < 12; ++i) if (gi == i) sel[i] = -INFINITY;
      }
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += __shfl_sync(0xffffffffu, my_sc, k);
    int* rp = pick + static_cast<size_t>(row) * stride;
    float* rw = wts + static_cast<size_t>(row) * stride;
    if (lane < 8) {
      float w_val = my_sc / (sum + 1e-20f) * scale;
      int p_val = my_id;
      if (ep_loc > 0) {
        if (p_val >= ep_e0 && p_val < ep_e1) p_val -= ep_e0;
        else { p_val = ep_loc; w_val = 0.0f; }
      }
      rp[lane] = p_val;
      rw[lane] = w_val;
    } else if (pad_sentinel >= 0 && lane == 8) {
      rp[8] = ep_loc > 0 ? ep_loc : pad_sentinel;
      rw[8] = 0.0f;
    }
  }
}

// Full-occupancy 16x32 4-warp intra-CTA split-K TC rowdot (C%64==0, J<=32, 22 KiB SMEM, block=128).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc_small_w3(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int J, int C, int out_bf16, int act) {
  using namespace ink2rw3;
  __shared__ __align__(16) uint16_t sx[2][16][72], sw[2][32][72];
  __shared__ float red[4][16][32];

  const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = static_cast<int>(blockIdx.x) * 16, j0 = static_cast<int>(blockIdx.y) * 32;
  const int ar = tid >> 3, ac = (tid & 7) * 8;
  const bool a_ok = r0 + ar < rows;

  auto stage = [&](int st, int k0) {
    tf_common::cp16z(&sx[st][ar][ac], x + static_cast<size_t>(a_ok ? r0 + ar : 0) * C + k0 + ac, a_ok);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 128 * i, br = idx >> 3, bc = (idx & 7) * 8;
      const bool b_ok = j0 + br < J;
      tf_common::cp16z(&sw[st][br][bc], W + static_cast<size_t>(b_ok ? j0 + br : 0) * C + k0 + bc, b_ok);
    }
    tf_common::cp_commit();
  };

  stage(0, 0);
  float acc[4][4] = {};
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
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int nr = j * 8 + g;
      qmm_frag::mma(acc[j], av, *reinterpret_cast<const uint32_t*>(&sw[cur][nr][ks + 2 * t]),
                    *reinterpret_cast<const uint32_t*>(&sw[cur][nr][ks + 2 * t + 8]));
    }
    __syncthreads();
    cur ^= 1;
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    red[w][g][j * 8 + 2 * t] = acc[j][0];
    red[w][g][j * 8 + 2 * t + 1] = acc[j][1];
    red[w][g + 8][j * 8 + 2 * t] = acc[j][2];
    red[w][g + 8][j * 8 + 2 * t + 1] = acc[j][3];
  }
  __syncthreads();

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = tid + p * 128, rr = idx >> 5, cc = idx & 31;
    const int r = r0 + rr, col = j0 + cc;
    if (r < rows && col < J) {
      const float v = (red[0][rr][cc] + red[1][rr][cc]) + (red[2][rr][cc] + red[3][rr][cc]);
      emitRowdot(out, static_cast<size_t>(r) * J + col, v, out_bf16, act);
    }
  }
}
#endif

#if !defined(INK2_W3_SELECT) || defined(INK2_W3_ATTN)
// Register-sliding multi-row prep_conv_kv_pf_w3 (block=256, chunk>=3, 0 ULP bit-exact with P5).
namespace ink2rw3 {

template <bool KV_I8>
__device__ __forceinline__ void prepConvKvPfW3Impl(const ink2p5a::PrepConvP5Args& pa, int chunk) {
  using namespace ink2;
  const PrepConvArgs& a = pa.base;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int y = static_cast<int>(blockIdx.y);
  const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * chunk;
  const int r1 = min(pa.rows, r0 + chunk);

  if (y < a.heads) {
    if (r0 >= pa.rows) return;
    // Load q_scale and rel_scale ONCE per strip.
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(a.q_scale + y * kDim + lane * 4));
    const float qs[4] = {
        bf(static_cast<uint16_t>(sv.x & 0xffffu)), bf(static_cast<uint16_t>(sv.x >> 16)),
        bf(static_cast<uint16_t>(sv.y & 0xffffu)), bf(static_cast<uint16_t>(sv.y >> 16)),
    };
    const float rs = lane < kRel ? bf(__ldg(a.rel_scale + y * kRel + lane)) : 0.0f;
    for (int row = r0; row < r1; ++row) {
      const int pos = a.rpos[row];
      const float tau = a.global ? 1.0f + a.alpha * logf(fmaxf(static_cast<float>(pos + 1) / a.floor_pos, 1.0f)) : 1.0f;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(a.q_raw + (static_cast<size_t>(row) * a.heads + y) * kDim + lane * 4));
      float x[4] = {
          bf(static_cast<uint16_t>(qv.x & 0xffffu)) * qs[0], bf(static_cast<uint16_t>(qv.x >> 16)) * qs[1],
          bf(static_cast<uint16_t>(qv.y & 0xffffu)) * qs[2], bf(static_cast<uint16_t>(qv.y >> 16)) * qs[3],
      };
      clip(x, a.qk_clip);
      uint16_t qd[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) qd[i] = a.global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
      *reinterpret_cast<uint2*>(a.q_out + (static_cast<size_t>(row) * a.heads + y) * kDim + lane * 4) =
          make_uint2(pack(qd[0], qd[1]), pack(qd[2], qd[3]));
      float r = lane < kRel ? bf(__ldg(a.rel_raw + (static_cast<size_t>(row) * a.heads + y) * kRel + lane)) * rs : 0.0f;
      const float norm = sqrtf(warpSum(r * r));
      r *= fminf(a.rel_clip / (norm + 1e-6f), 1.0f);
      if (lane < kRel) {
        a.rel_out[(static_cast<size_t>(row) * a.heads + y) * kRel + lane] = a.global ? tobf(bf(tobf(r)) * tau) : tobf(r);
      }
    }
    return;
  }

  const bool key = y < a.heads + a.kv_heads;
  const int h = key ? y - a.heads : y - a.heads - a.kv_heads;
  const int kv_c = a.kv_heads * kDim, c0 = h * kDim + lane * 4;
  const uint16_t* raw_ptr = key ? a.k_raw : a.v_raw;
  const uint16_t* cw = key ? a.k_w : a.v_w;
  const float* dyn = key ? a.k_dyn : a.v_dyn;
  const float* st_in = key ? pa.k_state_in : pa.v_state_in;

  auto ldRaw = [&](int rr, float dst[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(raw_ptr + static_cast<size_t>(rr) * kv_c + c0));
    dst[0] = bf(static_cast<uint16_t>(u.x & 0xffffu)); dst[1] = bf(static_cast<uint16_t>(u.x >> 16));
    dst[2] = bf(static_cast<uint16_t>(u.y & 0xffffu)); dst[3] = bf(static_cast<uint16_t>(u.y >> 16));
  };
  auto ldF4 = [&](const float* p, float dst[4]) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
  };

  if (r0 < pa.rows) {
    // Load static conv weights ONCE for the entire row strip.
    float wa[4], wb[4], wc[4], wd[4];
    if (dyn) {
      const uint2 w0v = __ldg(reinterpret_cast<const uint2*>(cw + c0));
      const uint2 w1v = __ldg(reinterpret_cast<const uint2*>(cw + kv_c + c0));
      const uint2 w2v = __ldg(reinterpret_cast<const uint2*>(cw + 2 * kv_c + c0));
      const uint2 w3v = __ldg(reinterpret_cast<const uint2*>(cw + 3 * kv_c + c0));
      wa[0] = bf(w0v.x & 0xffffu); wa[1] = bf(w0v.x >> 16); wa[2] = bf(w0v.y & 0xffffu); wa[3] = bf(w0v.y >> 16);
      wb[0] = bf(w1v.x & 0xffffu); wb[1] = bf(w1v.x >> 16); wb[2] = bf(w1v.y & 0xffffu); wb[3] = bf(w1v.y >> 16);
      wc[0] = bf(w2v.x & 0xffffu); wc[1] = bf(w2v.x >> 16); wc[2] = bf(w2v.y & 0xffffu); wc[3] = bf(w2v.y >> 16);
      wd[0] = bf(w3v.x & 0xffffu); wd[1] = bf(w3v.x >> 16); wd[2] = bf(w3v.y & 0xffffu); wd[3] = bf(w3v.y >> 16);
    } else {
      const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(cw + static_cast<size_t>(c0) * 4));
      const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(cw + static_cast<size_t>(c0 + 2) * 4));
      const uint2 ws[4] = {make_uint2(w01.x, w01.y), make_uint2(w01.z, w01.w), make_uint2(w23.x, w23.y), make_uint2(w23.z, w23.w)};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wa[i] = bf(ws[i].x & 0xffffu);
        wb[i] = bf(ws[i].x >> 16);
        wc[i] = bf(ws[i].y & 0xffffu);
        wd[i] = bf(ws[i].y >> 16);
      }
    }

    // Initialize sliding 3-tap history once at r0.
    float h0[4], h1[4], h2[4];
    if (r0 >= 3) ldRaw(r0 - 3, h0); else ldF4(st_in + static_cast<size_t>(r0) * kv_c + c0, h0);
    if (r0 >= 2) ldRaw(r0 - 2, h1); else ldF4(st_in + static_cast<size_t>(r0 + 1) * kv_c + c0, h1);
    if (r0 >= 1) ldRaw(r0 - 1, h2); else ldF4(st_in + static_cast<size_t>(r0 + 2) * kv_c + c0, h2);

    const Seg s = a.segs[a.rseg[r0]];
    for (int row = r0; row < r1; ++row) {
      float rx[4], x[4];
      ldRaw(row, rx);
      if (dyn) {
        const float4 dv = __ldg(reinterpret_cast<const float4*>(dyn + (static_cast<size_t>(row) * a.kv_heads + h) * 4));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float cy = __fadd_rn(__fmul_rn(__fadd_rn(wa[i], dv.x), rx[i]), __fmul_rn(__fadd_rn(wb[i], dv.y), h2[i]));
          cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(wc[i], dv.z), h1[i]));
          cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(wd[i], dv.w), h0[i]));
          x[i] = bf(tobf(__fdiv_rn(__fadd_rn(cy, rx[i]), 3.0f)));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float cy = __fadd_rn(__fmul_rn(wa[i], h0[i]), __fmul_rn(wb[i], h1[i]));
          cy = __fadd_rn(cy, __fmul_rn(wc[i], h2[i]));
          cy = __fadd_rn(cy, __fmul_rn(wd[i], rx[i]));
          x[i] = bf(tobf(__fdiv_rn(__fadd_rn(cy, rx[i]), 2.2360679774997896f)));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) { h0[i] = h1[i]; h1[i] = h2[i]; h2[i] = rx[i]; }
      if (key) {
        clip(x, a.qk_clip);
      } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + a.eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= r;
      }
      const int pos = a.rpos[row];
      if constexpr (KV_I8) {
        ink2kv8::storeHeadI8(key ? a.kc : a.vc, s.off, a.kv_heads, a.ring, h, pos % a.ring, x, lane);
      } else {
        uint16_t* dst = (key ? a.kc : a.vc) + s.off + (static_cast<size_t>(h) * a.ring + pos % a.ring) * kDim;
        *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(pack(tobf(x[0]), tobf(x[1])), pack(tobf(x[2]), tobf(x[3])));
      }
    }
  }

  // Only blockIdx.x == 0, warp == 0 updates state after reading (zero inter-block race; requires chunk >= 3).
  if (blockIdx.x == 0) {
    __syncthreads();
    if (warp == 0) {
      float* st_out = key ? a.k_state : a.v_state;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(raw_ptr + static_cast<size_t>(pa.rows - 3 + k) * kv_c + c0));
        *reinterpret_cast<float4*>(st_out + static_cast<size_t>(k) * kv_c + c0) =
            make_float4(bf(u.x & 0xffffu), bf(u.x >> 16), bf(u.y & 0xffffu), bf(u.y >> 16));
      }
    }
  }
}

}  // namespace ink2rw3

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_prep_conv_kv_pf_w3(const ink2p5a::PrepConvP5Args pa, int chunk) {
  ink2rw3::prepConvKvPfW3Impl<false>(pa, chunk);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_prep_conv_kv_pf_w3_i8(const ink2p5a::PrepConvP5Args pa, int chunk) {
  ink2rw3::prepConvKvPfW3Impl<true>(pa, chunk);
}
#endif

