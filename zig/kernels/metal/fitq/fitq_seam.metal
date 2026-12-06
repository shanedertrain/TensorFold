// FITQ 1.0 Flash-Next Metal glue kernels: routing, hyper-connections, int8row/bf16 embed, int8row PLE, SwiGLU.
#include <metal_stdlib>
using namespace metal;

constant constexpr int FQS_S = 4;       // residual streams
constant constexpr int FQS_D = 2560;    // hidden size
constant constexpr int FQS_W = FQS_S * FQS_D;
constant constexpr int FQS_LOW = 320;   // hyper-connection width
constant constexpr int FQS_TOPK = 10;   // routed experts a row
constant constexpr int FQS_NE = 512;    // experts
constant constexpr int FQS_NL = 513;    // router logits a row (the experts, then the shared expert's gate)
constant constexpr int FQS_H = 16;      // n-gram heads
constant constexpr int FQS_HD = 160;    // n-gram row width

inline float fqs_bsig(float x) { return float(bfloat(1.0f / (1.0f + metal::exp(-x)))); }
inline float fqs_bsilu(float x) { return float(bfloat(x / (1.0f + metal::exp(-x)))); }

// Stream inverse RMS from D / 256 partial sums of squares (q4_hc_norm_* layout).
inline float fqs_rinv(const device float* ssp, int r, int s, float eps) {
  constexpr int NT = FQS_D / 256;
  float total = 0.0f;
  for (int j = 0; j < NT; j++) total += ssp[(r * NT + j) * FQS_S + s];
  return metal::rsqrt(total / float(FQS_D) + eps);
}

// Routing top-k (lowest id on ties) and softmax: PICK [R][10], PICK11 [R][11] (slot 10 = shared_id), WTS [R][10].
[[kernel, max_total_threads_per_threadgroup(512)]] void fitq_route(const device float* LOGITS [[buffer(0)]],
    const constant int* rows [[buffer(1)]], device uint* PICK [[buffer(2)]], device int* PICK11 [[buffer(3)]],
    device float* WTS [[buffer(4)]], constant int& shared_id [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int r = int(sgi);
  if (r >= rows[0]) return;
  float v[FQS_NE / 32];
  for (int j = 0; j < FQS_NE / 32; j++) v[j] = LOGITS[r * FQS_NL + j * 32 + int(lane)];
  int ids[FQS_TOPK];
  float picked[FQS_TOPK];
  for (int round = 0; round < FQS_TOPK; round++) {
    float best = -INFINITY;
    int bid = FQS_NE;
    for (int j = 0; j < FQS_NE / 32; j++) {
      const int e = j * 32 + int(lane);
      if (v[j] > best || (v[j] == best && e < bid)) { best = v[j]; bid = e; }
    }
    for (int off = 16; off > 0; off /= 2) {
      const float ob = simd_shuffle_xor(best, off);
      const int oi = simd_shuffle_xor(bid, off);
      if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
    }
    picked[round] = best;
    ids[round] = bid;
    if (int(lane) == bid % 32) v[bid / 32] = -INFINITY;
  }
  if (lane != 0) return;
  float total = 0.0f;
  float ex[FQS_TOPK];
  for (int k = 0; k < FQS_TOPK; k++) { ex[k] = metal::exp(picked[k] - picked[0]); total += ex[k]; }
  for (int k = 0; k < FQS_TOPK; k++) {
    WTS[r * FQS_TOPK + k] = float(bfloat(ex[k] / total));
    PICK[r * FQS_TOPK + k] = uint(ids[k]);
    PICK11[r * (FQS_TOPK + 1) + k] = ids[k];
  }
  PICK11[r * (FQS_TOPK + 1) + FQS_TOPK] = shared_id;
}

// Hyper-connection normed streams: XN [R][W] = bf16(bf16-in * rinv * NW). grid (W, R) threads.
[[kernel]] void fitq_hc_norm(const device bfloat* HN [[buffer(0)]], const device float* SSP [[buffer(1)]],
    const device float* NW [[buffer(2)]], const constant float* eps [[buffer(3)]], device bfloat* XN [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int e = int(gid.x), r = int(gid.y);
  const float ri = fqs_rinv(SSP, r, e / FQS_D, eps[0]);
  XN[size_t(r) * FQS_W + e] = bfloat((float(HN[size_t(r) * FQS_W + e]) * ri) * NW[e]);
}

// Hyper-connection down outputs into ACT [R][LOW] and INJ [R][S]. grid (ND, R) threads.
[[kernel]] void fitq_hc_act(const device bfloat* Y [[buffer(0)]], const constant int* nd [[buffer(1)]],
    device bfloat* ACT [[buffer(2)]], device bfloat* INJ [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int cc = int(gid.x), r = int(gid.y), ND = nd[0];
  if (cc >= ND) return;
  const float v4 = float(bfloat(float(Y[r * ND + cc]) / float(FQS_S)));
  if (cc < FQS_LOW) ACT[r * FQS_LOW + cc] = bfloat(fqs_bsilu(v4));
  else INJ[r * FQS_S + (cc - FQS_LOW)] = bfloat(2.0f * fqs_bsig(v4));
}

// Hyper-connection up outputs and normed streams into MIXED [R][D]. grid (D, R) threads.
[[kernel]] void fitq_hc_mix(const device bfloat* YUP [[buffer(0)]], const device bfloat* XN [[buffer(1)]],
    device bfloat* MIXED [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), r = int(gid.y);
  float total = 0.0f;
  for (int s = 0; s < FQS_S; s++) {
    const size_t o = size_t(r) * FQS_W + s * FQS_D + d;
    total += float(bfloat(fqs_bsig(float(YUP[o])) * float(XN[o])));
  }
  MIXED[size_t(r) * FQS_D + d] = bfloat(total / float(FQS_S));
}

// The int8row embedding (SPEC 5.6): OUT [R][D] = bf16(fp16 scale * (u - 128)). grid (D, R) threads.
[[kernel]] void fitq_embed_i8(const device uint* IDS [[buffer(0)]], const device uchar* U8 [[buffer(1)]],
    const device half* SC [[buffer(2)]], device bfloat* OUT [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), r = int(gid.y);
  const size_t row = size_t(IDS[r]);
  OUT[size_t(r) * FQS_D + d] = bfloat(float(SC[row]) * (float(U8[row * FQS_D + d]) - 128.0f));
}

// The exact (BF16) embedding: OUT [R][D] = W [IDS[r]][D]. grid (D, R) threads.
[[kernel]] void fitq_embed_bf16(const device uint* IDS [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device half* UNUSED [[buffer(2)]], device bfloat* OUT [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), r = int(gid.y);
  OUT[size_t(r) * FQS_D + d] = W[size_t(IDS[r]) * FQS_D + d];
}

// Staged int8row n-gram rows (SPEC 5.6): STAGE [R][H] rows of 2 + 160 bytes -> OUT [R][H][160] bf16.
[[kernel]] void fitq_ple_rows8(const device uchar* STAGE [[buffer(0)]], device bfloat* OUT [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), h = int(gid.y), r = int(gid.z);
  const device uchar* row = STAGE + size_t(r * FQS_H + h) * (2 + FQS_HD);
  const float scale = float(as_type<half>(ushort(row[0] | (row[1] << 8))));
  OUT[size_t(r * FQS_H + h) * FQS_HD + d] = bfloat(scale * (float(row[2 + d]) - 128.0f));
}

// Shared expert activation (bf16 SwiGLU): ACT [R][I] = bf16(bf16(silu(gate)) * up). grid (I, R) threads.
[[kernel]] void fitq_swiglu(const device bfloat* GU [[buffer(0)]], const constant int* width [[buffer(1)]],
    device bfloat* ACT [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x), r = int(gid.y), I = width[0];
  if (i >= I) return;
  const float g = float(GU[size_t(r) * 2 * I + i]), u = float(GU[size_t(r) * 2 * I + I + i]);
  ACT[size_t(r) * I + i] = bfloat(fqs_bsilu(g) * u);
}
