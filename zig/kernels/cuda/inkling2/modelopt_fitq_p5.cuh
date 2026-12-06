// Phase-5 FITQ fused kernels: fast act_rot128, 288t reg-direct multi-rot/conv_mix_rot, 1-warp combine_conv_f32.
#pragma once

namespace ink2fq5 {

using namespace ink2fq4;

__device__ __forceinline__ float fastTanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fastSigmoid(float x) {
  return __fmaf_rn(0.5f, fastTanh(__fmul_rn(0.5f, x)), 0.5f);
}

__device__ __forceinline__ __nv_bfloat16 actEvalFast(
    __nv_bfloat16 gb, __nv_bfloat16 ub, float gc, float inv_gc, float uc, float inv_uc) {
  const float raw = __bfloat162float(gb);
  const float g = __fmul_rn(gc, fastTanh(__fmul_rn(raw, inv_gc)));
  const float u = __fmul_rn(uc, fastTanh(__fmul_rn(__bfloat162float(ub), inv_uc)));
  return __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, fastSigmoid(raw)), u));
}

struct ConvMixP5Args {
  ink2fq::MixArgs mix;
  const uint16_t* attn_out;
  const float* state_in;
  float* state_out;
  const uint16_t* conv_w;
  const uint16_t* base_in;
  uint16_t* copy_dst;
  float* resid_out;
  const int4* segs;
  float* hist;
  long long state_stride;
  int multi_row_stream;
};

// 288t register-direct single-query mix from regs tv[8] + blocks -> writes normalized BF16 ob[8].
template <int MN>
__device__ __forceinline__ void mix288OneQFromRegs(
    const ink2fq::MixArgs& a, size_t row, int n, int q_idx, bool write_out, const float (&tv)[8],
    float* sh1, float* sh2, float* sh3, uint16_t (&ob)[8],
    int extra_blk_idx = -1, const float* extra_blk_f = nullptr) {
  const int C = a.C, base = static_cast<int>(threadIdx.x) * 8;
  float vals[MN][8], ss[MN] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    if (j < a.n_blocks) {
      if (extra_blk_f && j == extra_blk_idx) {
#pragma unroll
        for (int k = 0; k < 8; ++k) vals[j][k] = extra_blk_f[k];
      } else {
        unpack8(__ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base)), vals[j]);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) vals[j][k] = tv[k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) ss[j] = __fadd_rn(ss[j], __fmul_rn(vals[j][k], vals[j][k]));
  }
  bsum1<MN>(ss, sh1);
  float rr[MN], qv[8], dots[MN] = {};
#pragma unroll
  for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), 1e-6f)) : 0.f;
  loadF8(a.query + static_cast<size_t>(q_idx) * C + base, qv);
#pragma unroll
  for (int j = 0; j < MN; ++j) if (j < n) {
    const float rj = rr[j];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float nv = __fmul_rn(vals[j][k], rj);
      vals[j][k] = nv;
      dots[j] = __fadd_rn(dots[j], __fmul_rn(qv[k], nv));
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
  float s[1] = {0.f}, hc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float h = 0.f;
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) h = __fadd_rn(h, __fmul_rn(wts[j], vals[j][k]));
    s[0] = __fadd_rn(s[0], __fmul_rn(h, h));
    hc[k] = h;
  }
  bsum1<1>(s, sh3);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  float nw[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(a.norm[q_idx] + base)), nw);
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = tobf16(__fmul_rn(nw[k], __fmul_rn(hc[k], r)));
  if (write_out) store8(a.out + (static_cast<size_t>(q_idx) * a.rows + row) * C + base, ob);
}

__device__ __forceinline__ float halfWarpMax(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ int halfWarpSum(int v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

}  // namespace ink2fq5

// Phase-5 160t decode fast-SFU softcapped SwiGLU + rot_128_8 producer (width=1152).
extern "C" __global__ void __launch_bounds__(160) tf_ink2moe_act_rot128_8_p5(
    const __nv_bfloat16* __restrict__ gu, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq5;
  __shared__ float r_mx[8];
  __shared__ int r_sum[8];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
  const float inv_gc = 1.0f / gc, inv_uc = 1.0f / uc;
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
        const __nv_bfloat16 v = actEvalFast(gp[j], up[j], gc, inv_gc, uc, inv_uc);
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

// Phase-5 288t 2-rows/CTA (0% wasted lanes!) fast-SFU softcapped SwiGLU + rot_128_8 for prefill (width=1152).
extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_act_rot128_8_pf_p5(
    const __nv_bfloat16* __restrict__ gu, int rows, int D, float gc, float uc, const uint32_t* __restrict__ isign,
    const int* __restrict__ sidx, int sstride, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq5;
  __shared__ float r_mx[2][9];
  __shared__ int r_sum[2][9];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
  const int sub = tid >= 144 ? 1 : 0;
  const int ltid = sub ? (tid - 144) : tid;
  const int hw = ltid >> 4, hlane = ltid & 15;
  const size_t row = static_cast<size_t>(blockIdx.x) * 2 + sub;
  const bool valid = row < static_cast<size_t>(rows);
  const int base = ltid * 8;
  const float inv_gc = 1.0f / gc, inv_uc = 1.0f / uc;
  float x[8] = {};
  if (valid) {
    const __nv_bfloat16* gr = gu + row * 2 * D + base;
    const __nv_bfloat16* ur = gr + D;
    const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gr));
    const uint4 u8 = __ldg(reinterpret_cast<const uint4*>(ur));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat16 v = actEvalFast(gp[j], up[j], gc, inv_gc, uc, inv_uc);
      x[j] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(v));
    }
    if (isign) {
      const uint32_t* sg = isign + (sidx ? static_cast<size_t>(sidx[row]) * sstride : 0);
      const uint32_t word = __ldg(sg + (base >> 5));
      const int shft = base & 31;
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = tf_fitq::fneg_if(x[j], (word >> (shft + j)) & 1u);
    }
  }
  // fwht_cta<8, 128> only uses lane xor 1,2,4,8 so half-warps 0..15 and 16..31 are strictly isolated!
  tf_fitq::fwht_cta<8, 128>(x, ltid, 288, lane, nullptr);
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = fabsf(x[j]);
    m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
  }
  m = halfWarpMax(m);
  if (hlane == 0) r_mx[sub][hw] = m;
  __syncthreads();
  float amax = r_mx[sub][0];
#pragma unroll
  for (int i = 1; i < 9; ++i) amax = fmaxf(amax, r_mx[sub][i]);
  const bool bad = amax == __int_as_float(0x7F800000);
  if (bad) {
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = 0.f;
  }
  const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
  int sum = 0;
  if (valid) {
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
  }
  sum = halfWarpSum(sum);
  if (hlane == 0) r_sum[sub][hw] = sum;
  __syncthreads();
  if (ltid == 0 && valid) {
    int tot = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) tot += r_sum[sub][i];
    xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
    xsum[row] = tot;
  }
}

// Phase-5 288t float4 parallel 4-slot RMSNorm + register-direct rot_256_8 (grid: rows x 4, zero s_out smem).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_rms_rot_multi256_p5(const ink2fq2::RmsMultiRotArgs a) {
  using namespace ink2fq5;
  __shared__ float sh[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int sl = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), base = tid * 8, C = a.c;
  const int role = sl <= 1 ? 0 : sl - 1;
  const bool write_out = sl != 1;
  float v[8], s[1] = {0.f};
  loadF8(a.in[role] + row * C + base, v);
#pragma unroll
  for (int k = 0; k < 8; ++k) s[0] = __fadd_rn(s[0], __fmul_rn(v[k], v[k]));
  bsum1<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  float nw[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(a.w[role] + base)), nw);
  uint16_t ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = tobf16(__fmul_rn(nw[k], __fmul_rn(v[k], r)));
  if (write_out) store8(a.out[role] + row * C + base, ob);
  rot256_vals(row, tid, C, ob, a.rot.isign[sl], a.rot.xq[sl], a.rot.ldq, a.rot.xamax[sl], a.rot.xsum[sl], r_mx, r_sum);
}

// Phase-5 288t uint4/float4 4-slot mix + register-direct rot_256_8 (grid: rows x 4, zero smem staging).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_mix_rot_multi256_p5(
    const ink2fq::MixArgs a, const ink2fq2::MultiRotOut ro) {
  using namespace ink2fq5;
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int sl = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), base = tid * 8, C = a.C, n = a.n_blocks + 1;
  const int q_idx = a.nq == 1 ? 0 : (sl <= 1 ? 0 : sl - 1);
  const bool write_out = a.nq == 1 ? (sl == 0) : (sl != 1);
  float tv[8];
  if (a.partial_bf16) unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), tv);
  else loadF8(static_cast<const float*>(a.partial) + row * C + base, tv);
  uint16_t ob[8];
  if (n == 1) mix288OneQFromRegs<1>(a, row, n, q_idx, write_out, tv, sh1, sh2, sh3, ob);
  else if (n == 2) mix288OneQFromRegs<2>(a, row, n, q_idx, write_out, tv, sh1, sh2, sh3, ob);
  else if (n <= 4) mix288OneQFromRegs<4>(a, row, n, q_idx, write_out, tv, sh1, sh2, sh3, ob);
  else mix288OneQFromRegs<5>(a, row, n, q_idx, write_out, tv, sh1, sh2, sh3, ob);
  rot256_vals(row, tid, C, ob, ro.isign[sl], ro.xq[sl], ro.ldq, ro.xamax[sl], ro.xsum[sl], r_mx, r_sum);
}

// Phase-5 288t zero-smem fused copy + attn_conv (with record/hist) + mix + reg-direct rot_256_8 (C=2304, n<=5).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_conv_mix_rot256_p5(
    const ink2fq5::ConvMixP5Args cm, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq5;
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const int r = static_cast<int>(blockIdx.x);
  const size_t row = static_cast<size_t>(r);
  const int tid = static_cast<int>(threadIdx.x), base = tid * 8, C = cm.mix.C, n = cm.mix.n_blocks + 1;
  const int slot = (!cm.multi_row_stream && cm.segs) ? cm.segs[r].z : 0;
  const float* st_in = cm.state_in + static_cast<long long>(slot) * cm.state_stride;
  float* st_out = cm.state_out + static_cast<long long>(slot) * cm.state_stride;
  float ax[8], h0[8], h1[8], h2[8], bv[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(cm.attn_out + row * C + base)), ax);
  if (cm.hist) storeF8(cm.hist + row * C + base, ax);
  if (cm.multi_row_stream) {
    if (r >= 3) unpack8(__ldg(reinterpret_cast<const uint4*>(cm.attn_out + static_cast<size_t>(r - 3) * C + base)), h0);
    else loadF8(st_in + static_cast<size_t>(r) * C + base, h0);
    if (r >= 2) unpack8(__ldg(reinterpret_cast<const uint4*>(cm.attn_out + static_cast<size_t>(r - 2) * C + base)), h1);
    else loadF8(st_in + static_cast<size_t>(r + 1) * C + base, h1);
    if (r >= 1) unpack8(__ldg(reinterpret_cast<const uint4*>(cm.attn_out + static_cast<size_t>(r - 1) * C + base)), h2);
    else loadF8(st_in + static_cast<size_t>(r + 2) * C + base, h2);
  } else {
    loadF8(st_in + base, h0);
    loadF8(st_in + C + base, h1);
    loadF8(st_in + 2 * C + base, h2);
  }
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
  if (!cm.multi_row_stream || r == cm.mix.rows - 1) {
    storeF8(st_out + base, h1);
    storeF8(st_out + C + base, h2);
    storeF8(st_out + 2 * C + base, ax);
  }
  const int extra_idx = cm.copy_dst ? (cm.mix.n_blocks - 1) : -1;
  const float* extra_f = cm.copy_dst ? bv : nullptr;
  uint16_t ob[8];
  if (n == 1) mix288OneQFromRegs<1>(cm.mix, row, n, 0, true, tv, sh1, sh2, sh3, ob, extra_idx, extra_f);
  else if (n == 2) mix288OneQFromRegs<2>(cm.mix, row, n, 0, true, tv, sh1, sh2, sh3, ob, extra_idx, extra_f);
  else if (n <= 4) mix288OneQFromRegs<4>(cm.mix, row, n, 0, true, tv, sh1, sh2, sh3, ob, extra_idx, extra_f);
  else mix288OneQFromRegs<5>(cm.mix, row, n, 0, true, tv, sh1, sh2, sh3, ob, extra_idx, extra_f);
  rot256_vals(row, tid, C, ob, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Phase-5 parallel 8-warp (256t, 64 cols/CTA, float2) combine + mlp_conv for single-stream verify/record (rows <= 8).
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine_conv_f32_p5(
    const int32_t* __restrict__ pick, const float* __restrict__ wts, const float* __restrict__ ey,
    float* __restrict__ state, const uint16_t* __restrict__ conv_w, const float* __restrict__ resid,
    uint16_t* __restrict__ out, const int4* __restrict__ segs, float* __restrict__ hist,
    long long state_stride, int rows, int hidden, int slots, int experts, int mode) {
  using namespace ink2fq5;
  (void)segs;
  (void)state_stride;
  (void)mode;
  __shared__ float x_sh[8][64];
  const int r = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int h0 = static_cast<int>(blockIdx.y) * 64 + lane * 2;
  if (h0 >= hidden) return;
  float x0 = 0.f, x1 = 0.f;
  if (r < rows) {
    int ex = (lane < slots) ? pick[r * slots + lane] : 0x7fffffff;
    if (ex < 0 || ex >= experts) ex = 0x7fffffff;
    const float wv = (lane < slots && ex != 0x7fffffff) ? wts[r * slots + lane] : 0.f;
    float t0 = 0.f, t1 = 0.f;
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
      const float w = __shfl_sync(0xffffffffu, wv, best_l);
      if (lane == best_l) ex = 0x7fffffff;
      const size_t pair = static_cast<size_t>(r) * slots + best_l;
      const float2 v = __ldg(reinterpret_cast<const float2*>(ey + pair * hidden + h0));
      t0 = __fadd_rn(t0, __fmul_rn(w, v.x));
      t1 = __fadd_rn(t1, __fmul_rn(w, v.y));
    }
    x0 = bf16(tobf16(t0));
    x1 = bf16(tobf16(t1));
    x_sh[r][lane * 2] = x0;
    x_sh[r][lane * 2 + 1] = x1;
    if (hist) *reinterpret_cast<float2*>(hist + static_cast<size_t>(r) * hidden + h0) = make_float2(x0, x1);
  }
  __syncthreads();
  float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f), s2 = make_float2(0.f, 0.f);
  if (r < rows) {
    s0 = (r >= 3) ? make_float2(x_sh[r - 3][lane * 2], x_sh[r - 3][lane * 2 + 1])
                  : *reinterpret_cast<const float2*>(state + static_cast<size_t>(r) * hidden + h0);
    s1 = (r >= 2) ? make_float2(x_sh[r - 2][lane * 2], x_sh[r - 2][lane * 2 + 1])
                  : *reinterpret_cast<const float2*>(state + static_cast<size_t>(r + 1) * hidden + h0);
    s2 = (r >= 1) ? make_float2(x_sh[r - 1][lane * 2], x_sh[r - 1][lane * 2 + 1])
                  : *reinterpret_cast<const float2*>(state + static_cast<size_t>(r + 2) * hidden + h0);
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(h0) * 4));
    const float2 rv = __ldg(reinterpret_cast<const float2*>(resid + static_cast<size_t>(r) * hidden + h0));
    const uint2 ws[2] = {make_uint2(w4.x, w4.y), make_uint2(w4.z, w4.w)};
    const float h0a[2] = {s0.x, s0.y}, h1a[2] = {s1.x, s1.y}, h2a[2] = {s2.x, s2.y};
    const float xa[2] = {x0, x1}, ra[2] = {rv.x, rv.y};
    uint16_t ob[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float y = __fadd_rn(__fmul_rn(bf16(ws[j].x & 0xffffu), h0a[j]), __fmul_rn(bf16(ws[j].x >> 16), h1a[j]));
      y = __fadd_rn(y, __fmul_rn(bf16(ws[j].y & 0xffffu), h2a[j]));
      y = __fadd_rn(y, __fmul_rn(bf16(ws[j].y >> 16), xa[j]));
      y = __fdiv_rn(__fadd_rn(y, xa[j]), 2.2360679774997896f);
      ob[j] = tobf16(__fadd_rn(ra[j], bf16(tobf16(y))));
    }
    *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r) * hidden + h0) = pack2(ob[0], ob[1]);
  }
  __syncthreads();
  if (r == rows - 1) {
    *reinterpret_cast<float2*>(state + h0) = s1;
    *reinterpret_cast<float2*>(state + hidden + h0) = s2;
    *reinterpret_cast<float2*>(state + 2 * hidden + h0) = make_float2(x0, x1);
  }
}
