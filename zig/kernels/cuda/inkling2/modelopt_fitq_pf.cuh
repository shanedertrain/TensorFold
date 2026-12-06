// Prefill 288t uint4/float4 FITQ rot_256_8 producers (rows >= 64, register-direct, zero s_out smem).
#pragma once

// Prefill 288t float4 RMSNorm + register-direct rot_256_8 (rows >= 64, 5 CTAs/SM).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_rms_rot256_pf(
    const float* __restrict__ in, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int C, float eps,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq2;
  __shared__ float sh[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), base = tid * 8;
  const float* xp = in + row * C + base;
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(xp)), f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
  const float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
  float s[1] = {0.f};
#pragma unroll
  for (int k = 0; k < 8; ++k) s[0] = __fadd_rn(s[0], __fmul_rn(v[k], v[k]));
  bsum1<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), eps));
  float nw[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(w + base)), nw);
  uint16_t ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = tobf16(__fmul_rn(nw[k], __fmul_rn(v[k], r)));
  store8(out + row * C + base, ob);
  rot256_vals(row, tid, C, ob, isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Prefill 288t uint4/float4 mix (nq=1, n<=5) + register-direct rot_256_8 (rows >= 64).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_mix_rot256_pf(
    const ink2fq::MixArgs a, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  using namespace ink2fq2;
  __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), base = tid * 8, C = a.C, n = a.n_blocks + 1;
  uint16_t ob[1][8];
  if (!a.query) {
    float v[8], s[1] = {0.f};
    if (a.partial_bf16) unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), v);
    else {
      const float* pp = static_cast<const float*>(a.partial) + row * C + base;
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(pp)), f1 = __ldg(reinterpret_cast<const float4*>(pp + 4));
      v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w; v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) s[0] = __fadd_rn(s[0], __fmul_rn(v[k], v[k]));
    bsum1<1>(s, sh1);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
    float nw[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(a.norm[0] + base)), nw);
#pragma unroll
    for (int k = 0; k < 8; ++k) ob[0][k] = tobf16(__fmul_rn(nw[k], __fmul_rn(v[k], r)));
    store8(a.out + row * C + base, ob[0]);
  } else if (n == 1) mixVec288<1, 1>(a, row, n, sh1, sh2, sh3, ob);
  else if (n == 2) mixVec288<2, 1>(a, row, n, sh1, sh2, sh3, ob);
  else if (n <= 4) mixVec288<4, 1>(a, row, n, sh1, sh2, sh3, ob);
  else mixVec288<5, 1>(a, row, n, sh1, sh2, sh3, ob);
  rot256_vals(row, tid, C, ob[0], isign, xq, ldq, xamax, xsum, r_mx, r_sum);
}

// Prefill 288t float4 3-role RMSNorm + 4-slot register-direct rot_256_8 (rows >= 64, grid.y=3).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_rms_rot_multi256_pf(const ink2fq2::RmsMultiRotArgs a) {
  using namespace ink2fq2;
  __shared__ float sh[32], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int role = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x), base = tid * 8, C = a.c;
  const float* xp = a.in[role] + row * C + base;
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(xp)), f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
  const float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
  float s[1] = {0.f};
#pragma unroll
  for (int k = 0; k < 8; ++k) s[0] = __fadd_rn(s[0], __fmul_rn(v[k], v[k]));
  bsum1<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  float nw[8];
  unpack8(__ldg(reinterpret_cast<const uint4*>(a.w[role] + base)), nw);
  uint16_t ob[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) ob[k] = tobf16(__fmul_rn(nw[k], __fmul_rn(v[k], r)));
  store8(a.out[role] + row * C + base, ob);
  if (role == 0) {
    rot256_vals(row, tid, C, ob, a.rot.isign[0], a.rot.xq[0], a.rot.ldq, a.rot.xamax[0], a.rot.xsum[0], r_mx, r_sum);
    tf_fitq::rbar(kRotThreads);
    rot256_vals(row, tid, C, ob, a.rot.isign[1], a.rot.xq[1], a.rot.ldq, a.rot.xamax[1], a.rot.xsum[1], r_mx, r_sum);
  } else {
    const int sl = role + 1;
    rot256_vals(row, tid, C, ob, a.rot.isign[sl], a.rot.xq[sl], a.rot.ldq, a.rot.xamax[sl], a.rot.xsum[sl], r_mx, r_sum);
  }
}

// Prefill 288t uint4/float4 mix + 4-slot register-direct rot_256_8 (rows >= 64, grid.y=1).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_fitq_mix_rot_multi256_pf(
    const ink2fq::MixArgs a, const ink2fq2::MultiRotOut ro) {
  using namespace ink2fq2;
  __shared__ float sh1[32 * 5], sh2[32 * 15], sh3[32 * 3], r_mx[32];
  __shared__ int r_sum[32];
  const size_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
  if (a.nq == 1) {
    uint16_t ob[1][8];
    if (n == 1) mixVec288<1, 1>(a, row, n, sh1, sh2, sh3, ob);
    else if (n == 2) mixVec288<2, 1>(a, row, n, sh1, sh2, sh3, ob);
    else if (n <= 4) mixVec288<4, 1>(a, row, n, sh1, sh2, sh3, ob);
    else mixVec288<5, 1>(a, row, n, sh1, sh2, sh3, ob);
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      if (sl > 0) tf_fitq::rbar(kRotThreads);
      rot256_vals(row, tid, C, ob[0], ro.isign[sl], ro.xq[sl], ro.ldq, ro.xamax[sl], ro.xsum[sl], r_mx, r_sum);
    }
    return;
  }
  uint16_t ob[3][8];
  if (n == 1) mixVec288<1, 3>(a, row, n, sh1, sh2, sh3, ob);
  else if (n == 2) mixVec288<2, 3>(a, row, n, sh1, sh2, sh3, ob);
  else if (n <= 4) mixVec288<4, 3>(a, row, n, sh1, sh2, sh3, ob);
  else mixVec288<5, 3>(a, row, n, sh1, sh2, sh3, ob);
  rot256_vals(row, tid, C, ob[0], ro.isign[0], ro.xq[0], ro.ldq, ro.xamax[0], ro.xsum[0], r_mx, r_sum);
  tf_fitq::rbar(kRotThreads);
  rot256_vals(row, tid, C, ob[0], ro.isign[1], ro.xq[1], ro.ldq, ro.xamax[1], ro.xsum[1], r_mx, r_sum);
  tf_fitq::rbar(kRotThreads);
  rot256_vals(row, tid, C, ob[1], ro.isign[2], ro.xq[2], ro.ldq, ro.xamax[2], ro.xsum[2], r_mx, r_sum);
  tf_fitq::rbar(kRotThreads);
  rot256_vals(row, tid, C, ob[2], ro.isign[3], ro.xq[3], ro.ldq, ro.xamax[3], ro.xsum[3], r_mx, r_sum);
}
