// Phase-4 bit-exact 512t vec-load FITQ producers, fused conv+mix+rot256, and act+rot128 (C=2304).
#pragma once

namespace ink2fq4 {

using namespace ink2fq2;

struct ConvMixArgs {
  ink2fq::MixArgs mix;
  const uint16_t* attn_out;
  float* state;
  const uint16_t* conv_w;
  const uint16_t* base_in;
  uint16_t* copy_dst;
  float* resid_out;
  const int4* segs;
  long long state_stride;
};

__device__ __forceinline__ void loadF8(const float* p, float (&d)[8]) {
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(p)), f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
  d[0] = f0.x; d[1] = f0.y; d[2] = f0.z; d[3] = f0.w; d[4] = f1.x; d[5] = f1.y; d[6] = f1.z; d[7] = f1.w;
}

__device__ __forceinline__ void storeF8(float* p, const float (&s)[8]) {
  *reinterpret_cast<float4*>(p) = make_float4(s[0], s[1], s[2], s[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(s[4], s[5], s[6], s[7]);
}

__device__ __forceinline__ void stageQueryNorm(
    const float* qp, const uint16_t* np, int tid, float* s_q, uint16_t* s_w) {
  if (tid >= kRotThreads) {
    const int i = tid - kRotThreads;
    if (qp) {
      for (int f = i; f < 576; f += 224) {
        *reinterpret_cast<float4*>(&s_q[f * 4]) = __ldg(reinterpret_cast<const float4*>(qp + f * 4));
      }
    }
    for (int f = i; f < 288; f += 224) {
      *reinterpret_cast<uint4*>(&s_w[f * 8]) = __ldg(reinterpret_cast<const uint4*>(np + f * 8));
    }
  }
}

// Bit-exact 512t single-query mix from pre-staged smem blocks, s_tv, s_q, and s_w (C=2304).
template <int MN>
__device__ __forceinline__ void mixOneQ512Smem(
    const ink2fq::MixArgs& a, int n, const uint16_t (*s_blk)[2304], const float* s_tv,
    const float* s_q, const uint16_t* s_w, float* sh1, float* sh2, float* sh3, uint16_t* s_out) {
  const int C = a.C, tid = static_cast<int>(threadIdx.x);
  float vals[MN][5], ss[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) {
        const float x = j < a.n_blocks ? bf16(s_blk[j][c]) : s_tv[c];
        vals[j][k] = x;
        ss[j] = __fadd_rn(ss[j], __fmul_rn(x, x));
      }
    }
  }
  bsum1<MN>(ss, sh1);
  float rr[MN];
#pragma unroll
  for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), 1e-6f)) : 0.f;
  float dots[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) {
      const float qv = s_q[c];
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
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = tid + k * 512;
    if (c < C) s_out[c] = tobf16(__fmul_rn(bf16(s_w[c]), __fmul_rn(hc[k], r)));
  }
}

__device__ __forceinline__ void stageMixInputs(
    const ink2fq::MixArgs& a, size_t row, int q_idx, int tid,
    uint16_t (*s_blk)[2304], float* s_tv, float* s_q, uint16_t* s_w) {
  if (tid < kRotThreads) {
    const int C = a.C, base = tid * 8;
    for (int j = 0; j < a.n_blocks; ++j) {
      *reinterpret_cast<uint4*>(&s_blk[j][base]) =
          __ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base));
    }
    float tv[8];
    if (a.partial_bf16) {
      unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), tv);
    } else {
      loadF8(static_cast<const float*>(a.partial) + row * C + base, tv);
    }
    storeF8(&s_tv[base], tv);
  } else {
    stageQueryNorm(a.query ? a.query + static_cast<size_t>(q_idx) * a.C : nullptr, a.norm[q_idx], tid, s_q, s_w);
  }
  __syncthreads();
}

}  // namespace ink2fq4

// Bit-exact 512t fused optional boundary copy + attn_conv (mode=1, non-FMA) + mix + rot_256_8 (C=2304, n<=5).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_conv_mix_rot256(
    const ink2fq4::ConvMixArgs cm, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq4;
  __shared__ __align__(16) uint16_t s_blk[4][2304];
  __shared__ __align__(16) float s_tv[2304];
  __shared__ __align__(16) float s_q[2304];
  __shared__ __align__(16) uint16_t s_w[2304];
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), C = cm.mix.C, n = cm.mix.n_blocks + 1;
  if (tid < kRotThreads) {
    const int base = tid * 8;
    const int slot = cm.segs ? cm.segs[row].z : 0;
    float* st = cm.state + static_cast<long long>(slot) * cm.state_stride;
    float ax[8], h0[8], h1[8], h2[8], bv[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(cm.attn_out + row * C + base)), ax);
    loadF8(st + base, h0); loadF8(st + C + base, h1); loadF8(st + 2 * C + base, h2);
    const uint4 pv = __ldg(reinterpret_cast<const uint4*>(cm.base_in + row * C + base));
    if (cm.copy_dst) *reinterpret_cast<uint4*>(cm.copy_dst + row * C + base) = pv;
    unpack8(pv, bv);
    float tv[8];
    const uint4* wp = reinterpret_cast<const uint4*>(cm.conv_w + static_cast<size_t>(base) * 4);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint4 w4 = __ldg(wp + p);
      const uint2 ws[2] = {make_uint2(w4.x, w4.y), make_uint2(w4.z, w4.w)};
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int k = 2 * p + q;
        float y = __fadd_rn(__fmul_rn(bf16(ws[q].x & 0xffffu), h0[k]), __fmul_rn(bf16(ws[q].x >> 16), h1[k]));
        y = __fadd_rn(y, __fmul_rn(bf16(ws[q].y & 0xffffu), h2[k]));
        y = __fadd_rn(y, __fmul_rn(bf16(ws[q].y >> 16), ax[k]));
        y = __fdiv_rn(__fadd_rn(y, ax[k]), 2.2360679774997896f);
        tv[k] = __fadd_rn(cm.copy_dst ? 0.0f : bv[k], bf16(tobf16(y)));
      }
    }
    storeF8(cm.resid_out + row * C + base, tv);
    storeF8(st + base, h1); storeF8(st + C + base, h2); storeF8(st + 2 * C + base, ax);
    storeF8(&s_tv[base], tv);
    for (int j = 0; j < cm.mix.n_blocks; ++j) {
      if (cm.copy_dst && j == cm.mix.n_blocks - 1) {
        *reinterpret_cast<uint4*>(&s_blk[j][base]) = pv;
      } else {
        *reinterpret_cast<uint4*>(&s_blk[j][base]) =
            __ldg(reinterpret_cast<const uint4*>(cm.mix.blocks[j] + row * C + base));
      }
    }
  } else {
    stageQueryNorm(cm.mix.query, cm.mix.norm[0], tid, s_q, s_w);
  }
  __syncthreads();
  uint16_t* s_out = s_blk[0];
  if (n == 1) mixOneQ512Smem<1>(cm.mix, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n == 2) mixOneQ512Smem<2>(cm.mix, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n <= 4) mixOneQ512Smem<4>(cm.mix, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else mixOneQ512Smem<5>(cm.mix, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  __syncthreads();
  if (tid >= kRotThreads) return;
  *reinterpret_cast<uint4*>(cm.mix.out + row * C + tid * 8) = *reinterpret_cast<const uint4*>(&s_out[tid * 8]);
  rot256_smem(row, tid, C, s_out, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Bit-exact 512t vectorized-load single-slot mix + rot_256_8 (C=2304, n<=5).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_mix_rot256_p4(
    const ink2fq::MixArgs a, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq4;
  __shared__ __align__(16) uint16_t s_blk[4][2304];
  __shared__ __align__(16) float s_tv[2304];
  __shared__ __align__(16) float s_q[2304];
  __shared__ __align__(16) uint16_t s_w[2304];
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
  stageMixInputs(a, row, 0, tid, s_blk, s_tv, s_q, s_w);
  uint16_t* s_out = s_blk[0];
  if (!a.query) {
    float v[5], s[1] = {0.f};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int c = tid + k * 512;
      const float val = c < C ? s_tv[c] : 0.f;
      v[k] = val;
      s[0] = __fadd_rn(s[0], __fmul_rn(val, val));
    }
    bsum1<1>(s, sh1);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int c = tid + k * 512;
      if (c < C) s_out[c] = tobf16(__fmul_rn(bf16(s_w[c]), __fmul_rn(v[k], r)));
    }
  } else if (n == 1) mixOneQ512Smem<1>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n == 2) mixOneQ512Smem<2>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n <= 4) mixOneQ512Smem<4>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else mixOneQ512Smem<5>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  __syncthreads();
  if (tid >= kRotThreads) return;
  *reinterpret_cast<uint4*>(a.out + row * C + tid * 8) = *reinterpret_cast<const uint4*>(&s_out[tid * 8]);
  rot256_smem(row, tid, C, s_out, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Bit-exact 512t vectorized-load 4-slot single-query mix + rot_256_8 (grid.y=4, C=2304, n<=5).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_mix_rot_multi256_p4(
    const ink2fq::MixArgs a, const ink2fq2::MultiRotOut ro) {
  using namespace ink2fq4;
  __shared__ __align__(16) uint16_t s_blk[4][2304];
  __shared__ __align__(16) float s_tv[2304];
  __shared__ __align__(16) float s_q[2304];
  __shared__ __align__(16) uint16_t s_w[2304];
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int sl = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
  const int q_idx = a.nq == 1 ? 0 : (sl <= 1 ? 0 : sl - 1);
  const bool write_out = a.nq == 1 ? (sl == 0) : (sl != 1);
  stageMixInputs(a, row, q_idx, tid, s_blk, s_tv, s_q, s_w);
  uint16_t* s_out = s_blk[0];
  if (n == 1) mixOneQ512Smem<1>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n == 2) mixOneQ512Smem<2>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else if (n <= 4) mixOneQ512Smem<4>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  else mixOneQ512Smem<5>(a, n, s_blk, s_tv, s_q, s_w, sh1, sh2, sh3, s_out);
  __syncthreads();
  if (tid >= kRotThreads) return;
  if (write_out) {
    uint16_t* go = a.out + (static_cast<size_t>(q_idx) * a.rows + row) * C;
    *reinterpret_cast<uint4*>(go + tid * 8) = *reinterpret_cast<const uint4*>(&s_out[tid * 8]);
  }
  rot256_smem(row, tid, C, s_out, ro.isign[sl], ro.xq[sl], ro.ldq, ro.xamax[sl], ro.xsum[sl], r_mx, r_sum);
}

// Bit-exact fused softcapped SwiGLU + rot_128_8 producer for Inkling-2 MoE down (width=1152, 160t/row).
extern "C" __global__ void __launch_bounds__(160) tf_ink2moe_act_rot128_8(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  __shared__ float r_mx[8];
  __shared__ int r_sum[8];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
  float x[8] = {};
  if (base < D) {
    const __nv_bfloat16* gr = gu + row * 2 * D + base;
    const __nv_bfloat16* ur = gr + D;
    const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gr));
    const uint4 u8 = __ldg(reinterpret_cast<const uint4*>(ur));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (base + j < D) {
        const __nv_bfloat16 v = actEval(gp[j], up[j], gc, uc);
        x[j] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(v));
      }
    }
    if (isign) {
      const uint32_t* sg = isign + (sidx ? static_cast<size_t>(sidx[row]) * sstride : 0);
      const uint32_t word = __ldg(sg + (base >> 5));
      const int shft = base & 31;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (base + j < D) x[j] = tf_fitq::fneg_if(x[j], (word >> (shft + j)) & 1u);
    }
  }
  tf_fitq::fwht_cta<8, 128>(x, tid, 160, lane, nullptr);
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = fabsf(x[j]);
    m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
  }
  m = tf_fitq::warp_max(m);
  if (lane == 0) r_mx[w] = m;
  __syncthreads();
  float amax = r_mx[0];
#pragma unroll
  for (int i = 1; i < 5; ++i) amax = fmaxf(amax, r_mx[i]);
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
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) tot += r_sum[i];
    xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
    xsum[row] = tot;
  }
}

template <int ROT>
__device__ __forceinline__ void actRot288Body(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  __shared__ float r_mx[9];
  __shared__ int r_sum[9];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
  float x[8] = {};
  if (base < D) {
    const __nv_bfloat16* gr = gu + row * 2 * D + base;
    const __nv_bfloat16* ur = gr + D;
    const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gr));
    const uint4 u8 = __ldg(reinterpret_cast<const uint4*>(ur));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (base + j < D) {
        const __nv_bfloat16 v = actEval(gp[j], up[j], gc, uc);
        x[j] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(v));
      }
    }
    if (isign) {
      const uint32_t* sg = isign + (sidx ? static_cast<size_t>(sidx[row]) * sstride : 0);
      const uint32_t word = __ldg(sg + (base >> 5));
      const int shft = base & 31;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (base + j < D) x[j] = tf_fitq::fneg_if(x[j], (word >> (shft + j)) & 1u);
    }
  }
  tf_fitq::fwht_cta<8, ROT>(x, tid, 288, lane, nullptr);
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = fabsf(x[j]);
    m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
  }
  m = tf_fitq::warp_max(m);
  if (lane == 0) r_mx[w] = m;
  __syncthreads();
  float amax = r_mx[0];
#pragma unroll
  for (int i = 1; i < 9; ++i) amax = fmaxf(amax, r_mx[i]);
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
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) tot += r_sum[i];
    xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
    xsum[row] = tot;
  }
}

extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_act_rot64_8_288(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  actRot288Body<64>(gu, D, gc, uc, isign, sidx, sstride, xq, ldq, xamax, xsum);
}

extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_act_rot128_8_288(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  actRot288Body<128>(gu, D, gc, uc, isign, sidx, sstride, xq, ldq, xamax, xsum);
}

extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_act_rot256_8_288(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  actRot288Body<256>(gu, D, gc, uc, isign, sidx, sstride, xq, ldq, xamax, xsum);
}
