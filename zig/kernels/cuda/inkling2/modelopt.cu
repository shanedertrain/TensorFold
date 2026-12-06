// Mini routed experts: checkpoint NVFP4/MXFP8 codes decode to BF16 mma fragments; no activation quantization.
#include <cuda_bf16.h>
#include <stdint.h>
#include "experts.cuh"
#include "fitq_rot.cuh"

namespace ink2o {

struct Weight {
  const uint8_t* codes;
  const uint8_t* scales;
  const float* amax;
  const float* den;
  long long E, N, K;
  int G, format, row0, row_step;
};

__device__ __forceinline__ float e2m1(uint32_t n) {
  const uint32_t s = (n & 8) ? 0x80000000u : 0;
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0));
  return __uint_as_float(s | ((e + 126) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3(uint32_t n) {
  const uint32_t s = (n & 128) ? 0x80000000u : 0;
  const uint32_t e = (n >> 3) & 15, m = n & 7;
  if (e == 15 && m == 7) return __uint_as_float(s | 0x7fc00000u);
  if (!e) return (s ? -1.f : 1.f) * (float)m * 0.001953125f;
  return __uint_as_float(s | ((e + 120) << 23) | (m << 20));
}

__device__ __forceinline__ float e8m0(uint32_t n) {
  if (n == 0) return 0x1p-127f;
  return __uint_as_float(n << 23);
}

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t pair(float lo, float hi) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(lo)) | (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16;
}

// An NVFP4 expert's outer factor: the same quotient every element of expert e used to recompute.
__device__ __forceinline__ float outer_of(const Weight& w, long long e) {
  return w.format ? 0.f : __fdiv_rn(bf(__ldg(w.amax + e)), bf(__ldg(w.den)));
}

// A half-fragment's stored bytes: columns col..col+3 and col+16..col+19 of one row, their two scale bytes.
struct Raw {
  uint32_t lo, hi, sc;
};

constexpr int kDecodeTiles = 1;  // n8 tiles a decode warp (modelopt.zig decode_columns = 8 x this); prompt: NTW
constexpr int kRowBytes = 144;  // a staged row: 128 code bytes + 16, so the 8 rows a load touches use distinct banks

// A warp's tile in registers: up to 128 code bytes of its 8 NT rows (8 lanes a row), the lane's row's scales
template <int NT>
struct Tile {  // K % 32 == 0
  uint4 codes[2 * NT];
  uint32_t scales[4];
};

// Up to four scale bytes as one little-endian word, none read past `n`: a tail or an unaligned row's scales.
__device__ __forceinline__ uint32_t scale_word(const uint8_t* p, int n) {
  uint32_t v = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b)
    if (b < n) v |= (uint32_t)__ldg(p + b) << (8 * b);
  return v;
}

template <int NT>
__device__ __forceinline__ void fetch(const Weight& w, long long e, int cb, int g0, int steps, int lane, Tile<NT>& t) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 >= bytes) continue;
    const long long row = w.row0 + w.row_step * (cb * 8 * NT + lr);
    const long long z = (e * w.N + row) * w.K + 32LL * g0;  // first element of the tile
    t.codes[i] = __ldg(reinterpret_cast<const uint4*>(w.codes + (w.format ? z : z / 2) + chunk * 16));
  }
  if (lane >= 8 * NT) return;
  const long long row = w.row0 + w.row_step * (cb * 8 * NT + lane);
  const long long z = (e * w.N + row) * w.K + 32LL * g0;
  const int n = w.format ? steps : 2 * steps;  // the row's scale bytes in this tile; unpadded, the last ends the data
  const uint8_t* src = w.scales + z / w.G;
  if (((reinterpret_cast<uintptr_t>(src) | n) & 3) == 0) {  // aligned, no partial word (Mini's shapes): whole words
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (4 * i < n) t.scales[i] = __ldg(reinterpret_cast<const uint32_t*>(src) + i);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (4 * i < n) t.scales[i] = scale_word(src + 4 * i, n - 4 * i);
}

template <int NT>
__device__ __forceinline__ void put(const Weight& w, int steps, int lane, const Tile<NT>& t,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 < bytes) *reinterpret_cast<uint4*>(codes + lr * kRowBytes + chunk * 16) = t.codes[i];
  }
  if (lane < 8 * NT)
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint32_t*>(scales + lane * 16)[i] = t.scales[i];
}

// Step gg of a staged tile, fragment rows 8j + lane / 4: the bytes ld_w used to read from global memory.
__device__ __forceinline__ Raw staged(const Weight& w, const uint8_t* codes, const uint8_t* scales, int gg, int lane,
                                      int j) {
  const int lr = 8 * j + (lane >> 2), t = lane & 3;
  const uint8_t* c = codes + lr * kRowBytes;
  Raw r;
  if (w.format) {
    r.lo = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t);
    r.hi = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t + 16);
    r.sc = scales[lr * 16 + gg] * 0x101u;  // one MXFP8 scale covers both halves
  } else {
    r.lo = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t);
    r.hi = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t + 8);
    r.sc = scales[lr * 16 + 2 * gg] | (uint32_t)scales[lr * 16 + 2 * gg + 1] << 8;
  }
  return r;
}

// Eight BF16 weights in experts_bf16.cu's fragment layout: each the checkpoint's per-element product, rounded alike.
__device__ __forceinline__ uint4 decode(const Weight& w, const Raw& r, float outer) {
  float v[8];
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = e4m3(r.sc & 255), s1 = e4m3(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(__fmul_rn(e2m1((r.lo >> (4 * i)) & 15), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1((r.hi >> (4 * i)) & 15), s1), outer);
    }
  }
  uint4 o;
  o.x = pair(v[0], v[1]);
  o.y = pair(v[2], v[3]);
  o.z = pair(v[4], v[5]);
  o.w = pair(v[6], v[7]);
  return o;
}

// experts.cuh's bf16 epilogue for NT n8 tiles; with `up`, w13 rows: even to gate[col / 2], odd to up[col / 2].
template <int RT, int NT>
__device__ __forceinline__ void store(const float (&acc)[1][RT][NT][4], int r, void* out, void* up, int N, int col0,
                                      int pr0, int pr1, bool v0, bool v1) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h ? v1 : v0)) continue;
    const size_t row = (size_t)(h ? pr1 : pr0) * N;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(acc[0][r][j][2 * h], acc[0][r][j][2 * h + 1]);
      if (up) {
        reinterpret_cast<__nv_bfloat16*>(out)[row + (col0 + 8 * j) / 2] = o.x;
        reinterpret_cast<__nv_bfloat16*>(up)[row + (col0 + 8 * j) / 2] = o.y;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col0 + 8 * j) = o;
      }
    }
  }
}

template <int RT, int WARPS, int NT>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, Weight w,
                                     int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
                                     const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                     void* __restrict__ up = nullptr) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(item_count) * NB;
  __shared__ __align__(16) uint8_t tiles[WARPS][8 * NT * kRowBytes];
  __shared__ __align__(16) uint8_t tile_scales[WARPS][8 * NT * 16];
  uint8_t* codes = tiles[threadIdx.x >> 5];
  uint8_t* scales = tile_scales[threadIdx.x >> 5];
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const float outer = outer_of(w, e);
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[1][RT][NT][4];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[0][r][j][0] = acc[0][r][j][1] = acc[0][r][j][2] = acc[0][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      const int ts = w.format ? 4 : 8;  // steps a staged tile
      uint2 xn[2][2] = {{zero, zero}, {zero, zero}};  // decode: the next step's inputs
      if constexpr (RT == 1)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          xn[0][q] = v[0][0] ? __ldg(reinterpret_cast<const uint2*>(x[0][0] + 16 * q)) : zero;
          xn[1][q] = v[0][1] ? __ldg(reinterpret_cast<const uint2*>(x[0][1] + 16 * q)) : zero;
        }
      Tile<NT> next;  // decode (RT 1) fetches the next tile while this one sums; prompt tiles load in place
      if (RT == 1) fetch(w, e, cb, 0, KG < ts ? KG : ts, lane, next);
      for (int g0 = 0; g0 < KG; g0 += ts) {
        const int steps = KG - g0 < ts ? KG - g0 : ts;
        __syncwarp();
        if (RT != 1) fetch(w, e, cb, g0, steps, lane, next);
        put(w, steps, lane, next, codes, scales);
        __syncwarp();
        if (RT == 1 && g0 + ts < KG) fetch(w, e, cb, g0 + ts, KG - g0 - ts < ts ? KG - g0 - ts : ts, lane, next);
        for (int gg = 0; gg < steps; ++gg) {
          const int g = g0 + gg;
          uint2 cur[2][2];  // decode: this step's inputs, fetched a step early
          if constexpr (RT == 1) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              cur[0][q] = xn[0][q];
              cur[1][q] = xn[1][q];
              const uint2* pa = reinterpret_cast<const uint2*>(x[0][0] + 32 * (g + 1) + 16 * q);
              const uint2* pb = reinterpret_cast<const uint2*>(x[0][1] + 32 * (g + 1) + 16 * q);
              xn[0][q] = g + 1 < KG && v[0][0] ? __ldg(pa) : zero;
              xn[1][q] = g + 1 < KG && v[0][1] ? __ldg(pb) : zero;
            }
          }
          uint4 ww[NT];
#pragma unroll
          for (int j = 0; j < NT; ++j) ww[j] = decode(w, staged(w, codes, scales, gg, lane, j), outer);
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            uint2 xa[2], xb[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              if constexpr (RT == 1) {
                xa[q] = cur[0][q];
                xb[q] = cur[1][q];
              } else {
                xa[q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
                xb[q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
              }
            }
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int j = 0; j < NT; ++j)
                mma(acc[0][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? ww[j].z : ww[j].x, q ? ww[j].w : ww[j].y);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (NT == NTW)
          epilogue<3, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
        else
          store<RT, NT>(acc, r, out, up, N, cb * 8 * NT + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1]);
      }
    }
  }
}

__device__ __forceinline__ void act(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                    __nv_bfloat16* __restrict__ out, int n, float gate_cap, float up_cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float raw = __bfloat162float(gate[i]);
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(__bfloat162float(up[i]) / up_cap);
  // σ(raw) is its own FP32 rounding before the two left-to-right products (§6.4).
  const float sigmoid = 1.f / (1.f + expf(-raw));
  const float a = g * sigmoid * u;
  out[i] = __float2bfloat16_rn(a);
}

__device__ __forceinline__ float combineElem(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float combineElem(float v) { return v; }

template <typename Elem>
__device__ __forceinline__ void combine(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                                        const Elem* __restrict__ ey, __nv_bfloat16* __restrict__ out,
                                        int rows, int hidden, int slots, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int r = i / hidden, h = i - r * hidden;
  float total = 0.f;
  uint32_t seen = 0;
  for (int n = 0; n < slots; ++n) {
    int best = -1;
    int32_t id = 0;
    for (int s = 0; s < slots; ++s) {
      if (seen & (1u << s)) continue;
      const int32_t expert = pick[r * slots + s];
      if (expert < 0 || expert >= experts) continue;
      if (best < 0 || expert < id) {
        best = s;
        id = expert;
      }
    }
    if (best < 0) break;
    seen |= 1u << best;
    const size_t pair = (size_t)r * slots + best;
    const float term = __fmul_rn(__ldg(wts + pair), combineElem(ey[pair * hidden + h]));
    total = __fadd_rn(total, term);
  }
  out[i] = __float2bfloat16_rn(total);
}

} // namespace ink2o

// Pair indices are row * slots + slot. Items hold a physical expert ID, a global member offset and a count.
extern "C" __global__ void __launch_bounds__(32) tf_ink2moe_plan(const int32_t* __restrict__ pick,
    int* __restrict__ items, int* __restrict__ members, int* __restrict__ item_count,
    int rows, int slots, int experts, int tile) {
  if (blockIdx.x || threadIdx.x) return;
  const int pairs = rows * slots;
  int used = 0, at = 0;
  for (int e = 0; e < experts; ++e) {
    const int first = used;
    for (int pair = 0; pair < pairs; ++pair) {
      if (pick[pair] == e) members[used++] = pair;
    }
    const int count = used - first;
    for (int off = 0; off < count; off += tile) {
      items[3 * at] = e;
      items[3 * at + 1] = first + off;
      items[3 * at + 2] = (count - off < tile) ? count - off : tile;
      ++at;
    }
  }
  *item_count = at;
}

#define TF_INK2_MOE(NAME, RT, NT)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128) NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, \
      ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,            \
      const int* __restrict__ members, void* __restrict__ out, int N, int skip) {                                    \
    ink2o::body<RT, 4, NT>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip);                   \
  }
// Decode: `up` set means the gate and up projections at once over w13's rows in order (row_step 1).
extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_up(const __nv_bfloat16* __restrict__ X, int x_stride,
    int slots, ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, void* __restrict__ out, int N, int skip, void* __restrict__ up) {
  ink2o::body<1, 4, ink2o::kDecodeTiles>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip, up);
}
TF_INK2_MOE(tf_ink2moe_prompt_up, 4, NTW)
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_act(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* o, int n, float gc, float uc) {
  ink2o::act(g, u, o, n, gc, uc);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_act_split(const __nv_bfloat16* gu, __nv_bfloat16* o, int rows, int width, float gc, float uc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width) return;
  const int r = i / width, j = i - r * width;
  const float raw = __bfloat162float(gu[(size_t)r * 2 * width + j]);
  const float g = gc * tanhf(raw / gc);
  const float u = uc * tanhf(__bfloat162float(gu[(size_t)r * 2 * width + width + j]) / uc);
  o[i] = __float2bfloat16_rn(g * (1.f / (1.f + expf(-raw))) * u);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_pad_slots(const int32_t* pick, const float* wts,
    int32_t* pick_out, float* wts_out, int rows, int topk, int sentinel) {
  const int slots = topk + 1;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * slots) return;
  const int r = i / slots, s = i - r * slots;
  pick_out[i] = (s < topk) ? pick[r * topk + s] : sentinel;
  wts_out[i] = (s < topk) ? wts[r * topk + s] : 0.f;
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine(const int32_t* p, const float* w, const __nv_bfloat16* e,
    __nv_bfloat16* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine<__nv_bfloat16>(p, w, e, o, rows, hidden, slots, experts);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine_f32(const int32_t* p, const float* w, const float* e,
    __nv_bfloat16* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine<float>(p, w, e, o, rows, hidden, slots, experts);
}

__device__ __forceinline__ __nv_bfloat16 actEval(__nv_bfloat16 gb, __nv_bfloat16 ub, float gc, float uc) {
  const float raw = __bfloat162float(gb);
  const float g = gc * tanhf(raw / gc);
  const float u = uc * tanhf(__bfloat162float(ub) / uc);
  return __float2bfloat16_rn(g * (1.f / (1.f + expf(-raw))) * u);
}

// Vectorized 4-wide uint2 softcapped SwiGLU for [rows][2*width] gate-then-up BF16 (bit-exact with act_split).
extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_act_split_fast(
    const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ o, int rows, int width, float gc, float uc) {
  const int r = blockIdx.y, j0 = blockIdx.x * 512 + threadIdx.x * 4;
  if (r >= rows || j0 >= width) return;
  const __nv_bfloat16* gr = gu + (size_t)r * 2 * width + j0;
  const __nv_bfloat16* ur = gr + width;
  __nv_bfloat16* dst = o + (size_t)r * width + j0;
  if (j0 + 3 < width && ((width & 3) == 0)) {
    const uint2 g4 = __ldg(reinterpret_cast<const uint2*>(gr));
    const uint2 u4 = __ldg(reinterpret_cast<const uint2*>(ur));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g4);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u4);
    __nv_bfloat16 out4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) out4[k] = actEval(gp[k], up[k], gc, uc);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out4);
  } else {
    for (int k = 0; k < 4 && j0 + k < width; ++k) dst[k] = actEval(gr[k], ur[k], gc, uc);
  }
}

// Fast warp-sorted float4 ascending-expert combine over FP32 [rows][slots][hidden] (64t, 9 CTAs/row, bit-exact).
extern "C" __global__ void __launch_bounds__(64) tf_ink2moe_combine_f32_fast(
    const int32_t* __restrict__ pick, const float* __restrict__ wts, const float* __restrict__ ey,
    __nv_bfloat16* __restrict__ out, int rows, int hidden, int slots, int experts) {
  __shared__ int ord_slot[32];
  __shared__ float ord_wt[32];
  __shared__ int ord_n;
  const int r = blockIdx.x;
  if (r >= rows) return;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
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
  const int h0 = blockIdx.y * 256 + threadIdx.x * 4;
  if (h0 >= hidden) return;
  const int cnt = ord_n;
  if (h0 + 3 < hidden && ((hidden & 3) == 0)) {
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
    for (int k = 0; k < cnt; ++k) {
      const float w = ord_wt[k];
      const size_t pair = (size_t)r * slots + ord_slot[k];
      const float4 v = __ldg(reinterpret_cast<const float4*>(ey + pair * hidden + h0));
      t0 = __fadd_rn(t0, __fmul_rn(w, v.x));
      t1 = __fadd_rn(t1, __fmul_rn(w, v.y));
      t2 = __fadd_rn(t2, __fmul_rn(w, v.z));
      t3 = __fadd_rn(t3, __fmul_rn(w, v.w));
    }
    __nv_bfloat16 o4[4] = {__float2bfloat16_rn(t0), __float2bfloat16_rn(t1), __float2bfloat16_rn(t2), __float2bfloat16_rn(t3)};
    *reinterpret_cast<uint2*>(out + (size_t)r * hidden + h0) = *reinterpret_cast<const uint2*>(o4);
  } else {
    for (int j = 0; j < 4 && h0 + j < hidden; ++j) {
      float t = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const size_t pair = (size_t)r * slots + ord_slot[k];
        t = __fadd_rn(t, __fmul_rn(ord_wt[k], ey[pair * hidden + h0 + j]));
      }
      out[(size_t)r * hidden + h0 + j] = __float2bfloat16_rn(t);
    }
  }
}

namespace ink2fq {
constexpr int kMaxBlocks = 8, kMaxQueries = 3;
__device__ __forceinline__ float bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
template <int N> __device__ __forceinline__ void bsum(float (&v)[N], float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int i = 0; i < N; ++i) v[i] = wsum(v[i]);
  __syncthreads();
  if (lane == 0) for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
  __syncthreads();
  for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xffffffffu, wsum(lane < nw ? sh[i * 32 + lane] : 0.f), 0);
}
struct MixArgs { const uint16_t* blocks[kMaxBlocks]; const void* partial; const float* query; const uint16_t* norm[kMaxQueries]; uint16_t* out; int n_blocks, partial_bf16, nq, rows, C; float eps; };
template <int MN> __device__ __forceinline__ void mix1(const MixArgs& a, size_t row, int n, float* sh, float* wts, float* rr) {
  const int C = a.C; float vals[MN][5], ss[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = static_cast<int>(threadIdx.x) + k * 512;
    if (c < C) {
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) {
        const float x = j < a.n_blocks ? bf16(a.blocks[j][row * C + c]) : (a.partial_bf16 ? bf16(static_cast<const uint16_t*>(a.partial)[row * C + c]) : static_cast<const float*>(a.partial)[row * C + c]);
        vals[j][k] = x; ss[j] = __fadd_rn(ss[j], __fmul_rn(x, x));
      }
    }
  }
  bsum<MN>(ss, sh);
  if (threadIdx.x < n) rr[threadIdx.x] = rsqrtf(__fadd_rn(__fdiv_rn(ss[threadIdx.x], static_cast<float>(C)), 1e-6f));
  __syncthreads();
  float dots[MN] = {};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = static_cast<int>(threadIdx.x) + k * 512;
    if (c < C) {
      const float qv = a.query[c];
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) { const float nv = __fmul_rn(vals[j][k], rr[j]); vals[j][k] = nv; dots[j] = __fadd_rn(dots[j], __fmul_rn(qv, nv)); }
    }
  }
  bsum<MN>(dots, sh);
  if (threadIdx.x == 0) {
    const float sc = rsqrtf(static_cast<float>(C)); float m = -INFINITY, t = 0.f;
    for (int j = 0; j < n; ++j) { wts[j] = __fmul_rn(dots[j], sc); m = fmaxf(m, wts[j]); }
    for (int j = 0; j < n; ++j) t = __fadd_rn(t, expf(__fsub_rn(wts[j], m)));
    for (int j = 0; j < n; ++j) wts[j] = __fdiv_rn(expf(__fsub_rn(wts[j], m)), t);
  }
  __syncthreads();
  float s[1] = {0.f}, hc[5];
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c = static_cast<int>(threadIdx.x) + k * 512; float h = 0.f;
    if (c < C) {
#pragma unroll
      for (int j = 0; j < MN; ++j) if (j < n) h = __fadd_rn(h, __fmul_rn(wts[j], vals[j][k]));
    }
    s[0] = __fadd_rn(s[0], __fmul_rn(h, h)); hc[k] = h;
  }
  bsum<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), a.eps));
  uint16_t* o = a.out + row * C;
#pragma unroll
  for (int k = 0; k < 5; ++k) { const int c = static_cast<int>(threadIdx.x) + k * 512; if (c < C) o[c] = tobf16(__fmul_rn(bf16(a.norm[0][c]), __fmul_rn(hc[k], r))); }
}
} // namespace ink2fq

// Fused MLP FP32->BF16 RMSNorm + FITQ rot_256_8 producer (writes normalized BF16 + INT8 xin in 1 launch, bit-exact).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_rms_rot256(
    const float* __restrict__ in, const uint16_t* __restrict__ w, uint16_t* out, int C, float eps,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
  __shared__ float sh[32]; const size_t row = blockIdx.x;
  const float* x = in + row * C; uint16_t* o = out + row * C;
  float v[5], s[1] = {0.f};
#pragma unroll
  for (int k = 0; k < 5; ++k) { const int c = static_cast<int>(threadIdx.x) + k * 512; const float val = c < C ? x[c] : 0.f; v[k] = val; s[0] = __fadd_rn(s[0], __fmul_rn(val, val)); }
  ink2fq::bsum<1>(s, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), eps));
#pragma unroll
  for (int k = 0; k < 5; ++k) { const int c = static_cast<int>(threadIdx.x) + k * 512; if (c < C) o[c] = ink2fq::tobf16(__fmul_rn(ink2fq::bf16(w[c]), __fmul_rn(v[k], r))); }
  __syncthreads();
  const int nt = tf_fitq::rot_threads(C, 8);
  if ((int)threadIdx.x >= nt) return;
  tf_fitq::rot_row<8, 256>(row, threadIdx.x, nt, out, C, C, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

// Fused MLP residual mix (nq=1, n<=5) + FITQ rot_256_8 producer (BF16 + INT8 xin in 1 launch, bit-exact).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_fitq_mix_rot256(
    const ink2fq::MixArgs a, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
  __shared__ float sh[32 * 5], wts[ink2fq::kMaxBlocks + 1], rr[ink2fq::kMaxBlocks + 1];
  const size_t row = blockIdx.x; const int C = a.C, n = a.n_blocks + 1;
  if (n == 1) ink2fq::mix1<1>(a, row, n, sh, wts, rr);
  else if (n == 2) ink2fq::mix1<2>(a, row, n, sh, wts, rr);
  else if (n <= 4) ink2fq::mix1<4>(a, row, n, sh, wts, rr);
  else ink2fq::mix1<5>(a, row, n, sh, wts, rr);
  __syncthreads();
  const int nt = tf_fitq::rot_threads(C, 8);
  if ((int)threadIdx.x >= nt) return;
  tf_fitq::rot_row<8, 256>(row, threadIdx.x, nt, a.out, C, C, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

#include "modelopt_fitq.cuh"
#include "modelopt_fitq_p5.cuh"
#include "pre8_u8_p5.cuh"
#include "moe_gather_w3.cuh"
