// Inkling-2-Mini MoE gather-combine and parallel pre8_u8 table builder (sm_80/sm_86, 0 spills, 0 ULP).
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

namespace ink2w3 {

// Binary-identical mirror of tf_fitq::MoeW / MoeSide / MoePlan (fitq_grouped_core.cuh).
struct MoeW {
  const void* w;
  const uint16_t* srow;
  const uint32_t* osign;
  float g, c;
  int bo, pad;
};

struct MoeSide {
  const MoeW* w;
  int n, kt, n128;
  const int8_t* xq;
  int ldx;
  const float* xamax;
  const int* xsum;
  uint16_t* out;
  int ldo;
  int* acc;
  unsigned* cnt;
  tf_fitq::Seg* segs;
};

struct MoePlan {
  const int* items;
  const int* counts;
  const int* members;
  int nitems, slots, experts;
  int* tok;
  int* sidx;
  const int* picks;
  int npairs;
};

__device__ __forceinline__ float bf(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t tobf(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ int block_scan(int v, int* total) {
  __shared__ int wsum[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < static_cast<int>(blockDim.x >> 5) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    wsum[lane] = w;
  }
  __syncthreads();
  const int before = (warp ? wsum[warp - 1] : 0) + x - v;
  *total = wsum[31];
  __syncthreads();
  return before;
}

__device__ __forceinline__ void fill_seg(
    tf_fitq::Seg& s, const MoeSide& m, const MoeW* w, int ntok, const int* tok_in, int xrow, int orow, int unit0) {
  tf_fitq::Seg t = {};
  t.unit0 = unit0;
  t.b0 = unit0;
  t.nks = 1;
  if (ntok > 0) {
    t.w = w->w;
    t.kt = m.kt;
    t.kts = m.kt;
    t.N = m.n;
    t.n128 = m.n128;
    t.ntok = ntok;
    t.tok_in = tok_in;
    t.xq = m.xq + static_cast<size_t>(xrow) * m.ldx;
    t.ldx = m.ldx;
    t.xamax = m.xamax + xrow;
    t.xsum = m.xsum + xrow;
    t.acc = m.acc;
    t.cnt = m.cnt;
    t.out = m.out + static_cast<size_t>(orow) * m.ldo;
    t.ldo = m.ldo;
    t.srow = w->srow;
    t.osign = w->osign;
    t.bo = w->bo;
    t.g = w->g;
    t.c = w->c;
    t.units = m.n128 / 128;
  }
  s = t;
}

// Warp-level ascending-(expert, slot) sort for one token row; writes grouped row indices and weights to smem.
__device__ __forceinline__ void sort_row_inv(
    int lane, int r, int slots, int experts, const int32_t* __restrict__ pick, const float* __restrict__ wts,
    const int* __restrict__ inv_pos, int* __restrict__ ord_g, float* __restrict__ ord_wt, int* __restrict__ ord_n) {
  const size_t base = static_cast<size_t>(r) * slots;
  int ex = (lane < slots) ? __ldg(pick + base + lane) : 0x7fffffff;
  if (ex < 0 || ex >= experts) ex = 0x7fffffff;
  const float wv = (lane < slots && ex != 0x7fffffff) ? __ldg(wts + base + lane) : 0.0f;
  const int gv = (lane < slots && ex != 0x7fffffff) ? __ldg(inv_pos + base + lane) : 0;
  int cnt = 0;
  for (int n = 0; n < slots; ++n) {
    int mv = ex, ml = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const int ov = __shfl_xor_sync(0xffffffffu, mv, o);
      const int ol = __shfl_xor_sync(0xffffffffu, ml, o);
      if (ov < mv || (ov == mv && ol < ml)) {
        mv = ov;
        ml = ol;
      }
    }
    const int best_ex = __shfl_sync(0xffffffffu, mv, 0);
    if (best_ex == 0x7fffffff) break;
    const int best_l = __shfl_sync(0xffffffffu, ml, 0);
    const float best_w = __shfl_sync(0xffffffffu, wv, best_l);
    const int best_g = __shfl_sync(0xffffffffu, gv, best_l);
    if (lane == 0) {
      ord_g[cnt] = best_g;
      ord_wt[cnt] = best_w;
    }
    if (lane == best_l) ex = 0x7fffffff;
    ++cnt;
  }
  if (lane == 0) *ord_n = cnt;
}

}  // namespace ink2w3

// Phase 1 parallel MoE table build: active-segment exclusive prefix seg_prefix[i] (grid=1, block=512).
extern "C" __global__ void __launch_bounds__(512)
tf_ink2_moe_table_segs_w3(ink2w3::MoePlan p, int* __restrict__ seg_prefix) {
  const int live = min(p.counts[0], p.nitems);
  int base = 0;
  for (int i0 = 0; i0 < p.nitems; i0 += static_cast<int>(blockDim.x)) {
    const int i = i0 + static_cast<int>(threadIdx.x);
    int e = -1, cnt = 0;
    if (i < live) {
      e = p.items[3 * i];
      cnt = p.items[3 * i + 2];
    }
    const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
    int tot;
    const int before = base + ink2w3::block_scan(real ? 1 : 0, &tot);
    base += tot;
    if (i < p.nitems) seg_prefix[i] = before;
  }
}

// Phase 2 parallel MoE table build: fill gu/dn segs, tok, sidx, and inv_pos (grid=nitems, block=128).
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_moe_table_fill_w3(ink2w3::MoePlan p, ink2w3::MoeSide gu, ink2w3::MoeSide dn,
                          const int* __restrict__ seg_prefix, int* __restrict__ inv_pos) {
  const int live = min(p.counts[0], p.nitems);
  const int i = static_cast<int>(blockIdx.x);
  if (i >= p.nitems) return;
  int e = -1, first = 0, cnt = 0;
  if (i < live) {
    e = p.items[3 * i];
    first = p.items[3 * i + 1];
    cnt = p.items[3 * i + 2];
  }
  const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
  if (threadIdx.x == 0) {
    const int pref = seg_prefix[i];
    const int u_gu = pref * (gu.n128 / 128);
    const int u_dn = pref * (dn.n128 / 128);
    const int n = real ? cnt : 0;
    ink2w3::fill_seg(gu.segs[i], gu, real ? gu.w + e : nullptr, n, p.tok + first, 0, first, u_gu);
    ink2w3::fill_seg(dn.segs[i], dn, real ? dn.w + e : nullptr, n, nullptr, first, first, u_dn);
  }
  if (i >= live) return;
  for (int j = static_cast<int>(threadIdx.x); j < cnt; j += static_cast<int>(blockDim.x)) {
    const int g = first + j;
    const int m = p.members[g];
    p.tok[g] = real ? (m / p.slots) : 0;
    p.sidx[g] = real ? e : 0;
    if (real && inv_pos) inv_pos[m] = g;
  }
}

// Direct BF16-grouped gather + ascending-expert FP32 combine -> BF16 out (grid=rows, block=hidden/8).
extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_gather_combine_f32_w3(
    const int32_t* __restrict__ pick, const float* __restrict__ wts, const int* __restrict__ inv_pos,
    const uint16_t* __restrict__ hdn, int ldh, uint16_t* __restrict__ out,
    int rows, int hidden, int slots, int experts) {
  __shared__ int ord_g[32];
  __shared__ float ord_wt[32];
  __shared__ int ord_n;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 32) {
    ink2w3::sort_row_inv(tid, r, slots, experts, pick, wts, inv_pos, ord_g, ord_wt, &ord_n);
  }
  __syncthreads();
  const int c0 = tid * 8;
  if (c0 >= hidden) return;
  const int cnt = ord_n;
  float t[8] = {};
  for (int k = 0; k < cnt; ++k) {
    const float w = ord_wt[k];
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(hdn + static_cast<size_t>(ord_g[k]) * ldh + c0));
    const uint32_t ua[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      t[2 * i] = __fadd_rn(t[2 * i], __fmul_rn(w, ink2w3::bf(static_cast<uint16_t>(ua[i] & 0xffffu))));
      t[2 * i + 1] = __fadd_rn(t[2 * i + 1], __fmul_rn(w, ink2w3::bf(static_cast<uint16_t>(ua[i] >> 16))));
    }
  }
  uint32_t p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = ink2w3::pack2(ink2w3::tobf(t[2 * i]), ink2w3::tobf(t[2 * i + 1]));
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * hidden + c0) = make_uint4(p[0], p[1], p[2], p[3]);
}
