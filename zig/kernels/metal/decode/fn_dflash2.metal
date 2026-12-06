// Flash Next's DFlash2 drafter (incoai/Qwen3.8-Flash-Next-DFlash2): the target's taps, the 8-row block and selector.
#include <metal_stdlib>
using namespace metal;

struct df_tap_args { uint rows, width, slot, taps, cap; int shift; };

// Row r of the 4 hyper-connection streams [rows][4][width]: their mean into tap slot `slot` of row r + shift.
kernel void df_tap(const device bfloat* H [[buffer(0)]], constant df_tap_args& a [[buffer(1)]],
                   device bfloat* T [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const int dst = int(p.y) + a.shift;
  if (dst < 0 || dst >= int(a.cap)) return;
  const device bfloat* h = H + size_t(p.y) * 4 * a.width + p.x;
  const float s = ((float(h[0]) + float(h[a.width])) + float(h[2 * a.width])) + float(h[3 * a.width]);
  T[(size_t(dst) * a.taps + a.slot) * a.width + p.x] = bfloat(s / 4.0f);
}

struct df_linear_args { uint rows, n, k, x_stride, y_stride; };

// Y[r][c] = sum_k X[r][k] W[c][k] (bf16, or fp32 for T = float) for up to R rows: a simdgroup a column, each weight
template <uint R, typename T = bfloat>
inline void df_linear_rows(const device bfloat* X, const device bfloat* W, constant df_linear_args& a,
                           device T* Y, uint col, uint lane) {
  float acc[R];
  for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
  const device bfloat4* w = (const device bfloat4*)(W + size_t(col) * a.k);
  for (uint i = lane; i < a.k / 4; i += 32) {
    const float4 wv = float4(w[i]);
    for (uint r = 0; r < R; ++r)
      if (r < a.rows) acc[r] += dot(wv, float4(((const device bfloat4*)(X + size_t(r) * a.x_stride))[i]));
  }
  for (uint r = 0; r < R; ++r) {
    if (r >= a.rows) break;
    const float s = simd_sum(acc[r]);
    if (lane == 0) Y[size_t(r) * a.y_stride + col] = T(s);
  }
}

// The same product over 4-bit affine weights (8 codes a word, a bf16 scale and bias every 64 inputs).
template <uint R>
inline void df_q4_rows(const device bfloat* X, const device uint* Q, const device bfloat* S, const device bfloat* B,
                       constant df_linear_args& a, device bfloat* Y, uint col, uint lane) {
  float acc[R];
  for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
  const uint words = a.k / 8;
  const device uint* q = Q + size_t(col) * words;
  const device bfloat* s = S + size_t(col) * (a.k / 64);
  const device bfloat* b = B + size_t(col) * (a.k / 64);
  for (uint i = lane; i < words; i += 32) {
    const uint v = q[i];
    const float sc = float(s[i / 8]), bi = float(b[i / 8]);
    const float4 w0 = float4(uint4(v & 15u, (v >> 4) & 15u, (v >> 8) & 15u, (v >> 12) & 15u)) * sc + bi;
    const float4 w1 = float4(uint4((v >> 16) & 15u, (v >> 20) & 15u, (v >> 24) & 15u, v >> 28)) * sc + bi;
    for (uint r = 0; r < R; ++r)
      if (r < a.rows) {
        const device bfloat4* x = (const device bfloat4*)(X + size_t(r) * a.x_stride) + 2 * i;
        acc[r] += dot(w0, float4(x[0])) + dot(w1, float4(x[1]));
      }
  }
  for (uint r = 0; r < R; ++r) {
    if (r >= a.rows) break;
    const float t = simd_sum(acc[r]);
    if (lane == 0) Y[size_t(r) * a.y_stride + col] = bfloat(t);
  }
}

kernel void df_linear8(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                       constant df_linear_args& a [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                       uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g * 8 + sg;
  if (col < a.n) df_linear_rows<8>(X, W, a, Y, col, lane);
}

kernel void df_linear32(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                        constant df_linear_args& a [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g * 8 + sg;
  if (col < a.n) df_linear_rows<32>(X, W, a, Y, col, lane);
}

// The selector's projection kept in fp32 (as the CUDA drafter's wide product leaves it).
kernel void df_linear8f(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                        constant df_linear_args& a [[buffer(2)]], device float* Y [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g * 8 + sg;
  if (col < a.n) df_linear_rows<8, float>(X, W, a, Y, col, lane);
}

kernel void df_q4_8(const device bfloat* X [[buffer(0)]], const device uint* Q [[buffer(1)]],
                    const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                    constant df_linear_args& a [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g * 8 + sg;
  if (col < a.n) df_q4_rows<8>(X, Q, S, B, a, Y, col, lane);
}

kernel void df_q4_32(const device bfloat* X [[buffer(0)]], const device uint* Q [[buffer(1)]],
                     const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                     constant df_linear_args& a [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                     uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g * 8 + sg;
  if (col < a.n) df_q4_rows<32>(X, Q, S, B, a, Y, col, lane);
}

struct df_norm_args { uint width; float eps; };

// Qwen3's RMSNorm of a row: bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w); one threadgroup of 256 a row.
kernel void df_norm(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                    constant df_norm_args& a [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  const device bfloat* x = X + size_t(row) * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += 256) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  if (lane == 0) part[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < 8; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 256)
    Y[size_t(row) * a.width + i] = bfloat(float(bfloat(float(x[i]) * inv)) * float(W[i]));
}

struct df_conv_args { uint rows, width, group, block, branch, residual; };

// The grouped two-tap block convolution at the CUDA drafter's (glm_dflash.cu df_conv) order: y = (b0 + d0) x[r]
kernel void df_conv(const device bfloat* X [[buffer(0)]], const device bfloat* Dy [[buffer(1)]],
                    const device bfloat* Bk [[buffer(2)]], const device bfloat* R [[buffer(3)]],
                    constant df_conv_args& a [[buffer(4)]], device bfloat* Y [[buffer(5)]],
                    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint groups = a.width / a.group, g = p.x / a.group;
  const device bfloat* base = Bk + a.branch * 2 * a.width + p.x;
  const device bfloat* dyn = Dy + size_t(p.y) * 4 * groups + a.branch * 2 * groups + g;
  const float c0 = float(base[0]) + float(dyn[0]);
  float y = c0 * float(X[size_t(p.y) * a.width + p.x]);
  if (p.y % a.block != 0) y = fma(float(base[a.width]) + float(dyn[groups]), float(X[size_t(p.y - 1) * a.width + p.x]), y);
  const size_t at = size_t(p.y) * a.width + p.x;
  Y[at] = a.residual ? bfloat(float(R[at]) + float(bfloat(y))) : bfloat(y);
}

struct df_qk_args { uint rows, heads, x_stride, v_stride, ring, kv; float eps, theta; int pos_word, keep_word; uint pos0, keep0; };

// Head (unit, row) of X RMS-normed by W, then rotated (rotate-half, bf16 cos and sin) at the arena's word pos_word
kernel void df_qk(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                  const device bfloat* Vx [[buffer(2)]], const device int* ar [[buffer(3)]],
                  constant df_qk_args& a [[buffer(4)]], device bfloat* Y [[buffer(5)]], device bfloat* Vy [[buffer(6)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  const uint keep = a.keep_word >= 0 ? uint(ar[a.keep_word]) : a.keep0;
  if (a.kv && row >= keep) return;
  const uint p = (a.pos_word >= 0 ? uint(ar[a.pos_word]) : a.pos0) + row;
  const device bfloat* x = X + size_t(row) * a.x_stride + head * 128;
  float v[4], n[4];
  float sum = 0.0f;
  for (uint j = 0; j < 4; ++j) {
    v[j] = float(x[lane + 32 * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  for (uint j = 0; j < 4; ++j) n[j] = float(bfloat(float(bfloat(v[j] * inv)) * float(W[lane + 32 * j])));
  const size_t at = a.kv ? (size_t(p % a.ring) * a.heads + head) * 128 : (size_t(row) * a.heads + head) * 128;
  for (uint j = 0; j < 2; ++j) {
    const uint d = lane + 32 * j; // the pair (d, d + 64)
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2 * d) / 128.0f));
    const float c = float(bfloat(precise::cos(angle))), s = float(bfloat(precise::sin(angle)));
    const float l = n[j], r = n[j + 2];
    Y[at + d] = bfloat(float(bfloat(l * c)) - float(bfloat(r * s)));
    Y[at + d + 64] = bfloat(float(bfloat(r * c)) + float(bfloat(l * s)));
  }
  if (!a.kv) return;
  const device bfloat* vs = Vx + size_t(row) * a.v_stride + head * 128;
  for (uint j = 0; j < 4; ++j) Vy[at + lane + 32 * j] = vs[lane + 32 * j];
}

struct df_attn_args { uint heads, kv_heads, ring, window, block, begin; int pos_word; uint pos0; float scale; };

// Block row q (position P = base + q) of head h over the keys [max(begin, P + 1 - window), base + block): its
kernel void df_attn(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                    const device bfloat* V [[buffer(2)]], const device int* ar [[buffer(3)]],
                    constant df_attn_args& a [[buffer(4)]], device bfloat* O [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tm[4], tl[4];
  threadgroup float4 tacc[4][32];
  const uint h = tg.x, q = tg.y, kvh = h / (a.heads / a.kv_heads);
  const uint base = a.pos_word >= 0 ? uint(ar[a.pos_word]) : a.pos0;
  const uint P = base + q;
  const uint lo = max(a.begin, P + 1 > a.window ? P + 1 - a.window : 0u);
  const uint hi = base + a.block;
  const float4 qv = float4(((const device bfloat4*)(Q + (size_t(q) * a.heads + h) * 128))[lane]) * a.scale;
  float m = -INFINITY, l = 0.0f;
  float4 acc = 0.0f;
  for (uint p = lo + sg; p < hi; p += 4) {
    const size_t at = (size_t(p % a.ring) * a.kv_heads + kvh) * 128;
    const float s = simd_sum(dot(qv, float4(((const device bfloat4*)(K + at))[lane])));
    const float mn = max(m, s);
    const float c = exp(m - mn), e = exp(s - mn);
    l = l * c + e;
    acc = acc * c + e * float4(((const device bfloat4*)(V + at))[lane]);
    m = mn;
  }
  if (lane == 0) {
    tm[sg] = m;
    tl[sg] = l;
  }
  tacc[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const float M = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
  float L = 0.0f;
  float4 A = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    const float c = tm[i] == -INFINITY ? 0.0f : exp(tm[i] - M);
    L += tl[i] * c;
    A += tacc[i][lane] * c;
  }
  const float4 o = A / L;
  device bfloat* y = O + (size_t(q) * a.heads + h) * 128 + 4 * lane;
  for (uint j = 0; j < 4; ++j) y[j] = bfloat(o[j]);
}

struct df_act_args { uint rows, width; };

// Qwen3's MLP activation at tf_draft_swiglu's bf16 steps: silu(g) * u.
kernel void df_swiglu(const device bfloat* G [[buffer(0)]], const device bfloat* U [[buffer(1)]],
                      constant df_act_args& a [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                      uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = size_t(p.y) * a.width + p.x;
  const float gate = float(G[at]);
  const bfloat g = bfloat(gate), u = U[at];
  const bfloat exponential = bfloat(exp(abs(gate)));
  const bfloat denominator = bfloat(1.0f + float(exponential));
  const bfloat inverse = bfloat(1.0f / float(denominator));
  const bfloat sigmoid = gate < 0.0f ? inverse : bfloat(1.0f - float(inverse));
  const bfloat activation = bfloat(float(g) * float(sigmoid));
  Y[at] = bfloat(float(activation) * float(u));
}

// The block's ids: the pending token (the window's first id after the verdict) and `mask` after it.
kernel void df_ids(const device uint* wids [[buffer(0)]], constant uint& mask [[buffer(1)]],
                   device uint* ids [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  ids[t] = t == 0 ? wids[0] : mask;
}

struct df_topk_args { uint n, stride, chunks, from_ids, k; };

inline bool df_before(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

// The best k (at most 32) of a row's 2048-value chunk (value desc, id asc) by a bitonic sort, out at (row * chunks +
kernel void df_topk(const device bfloat* L [[buffer(0)]], const device float* VIN [[buffer(1)]],
                    const device uint* IIN [[buffer(2)]], constant df_topk_args& a [[buffer(3)]],
                    device float* VOUT [[buffer(4)]], device uint* IOUT [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float v[2048];
  threadgroup uint id[2048];
  const uint row = tg.y, chunk = tg.x;
  for (uint i = t; i < 2048; i += 1024) {
    const uint at = chunk * 2048 + i;
    if (at < a.n) {
      const size_t src = size_t(row) * a.stride + at;
      v[i] = a.from_ids ? VIN[src] : float(L[src]);
      id[i] = a.from_ids ? IIN[src] : at;
    } else {
      v[i] = -INFINITY;
      id[i] = 0xffffffffu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= 2048; k <<= 1)
    for (uint j = k >> 1; j > 0; j >>= 1) {
      for (uint i = t; i < 2048; i += 1024) {
        const uint l = i ^ j;
        if (l > i) {
          const bool down = (i & k) == 0;
          const bool swap = down ? df_before(v[l], id[l], v[i], id[i]) : df_before(v[i], id[i], v[l], id[l]);
          if (swap) {
            const float tv = v[i];
            v[i] = v[l];
            v[l] = tv;
            const uint ti = id[i];
            id[i] = id[l];
            id[l] = ti;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  if (t < a.k) {
    VOUT[(size_t(row) * a.chunks + chunk) * a.k + t] = v[t];
    IOUT[(size_t(row) * a.chunks + chunk) * a.k + t] = id[t];
  }
}

struct df_walk_args { uint slots, rank, top, vocab, hot_n; };

// The selector's path as the CUDA drafter's host selector (dflash_select.zig) scores it: slot e takes, among its
kernel void df_walk(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
                    const device float* H [[buffer(2)]], const device bfloat* P [[buffer(3)]],
                    const device bfloat* S [[buffer(4)]], constant df_walk_args& a [[buffer(5)]],
                    device uint* wids [[buffer(6)]], const device uint* HOT [[buffer(7)]],
                    uint t [[thread_position_in_threadgroup]]) {
#pragma clang fp contract(off)
  threadgroup float pg[256];
  threadgroup float sc[32];
  threadgroup uint prev;
  if (t == 0) prev = min(wids[0], a.vocab - 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0; e < a.slots; ++e) {
    if (t < a.rank) pg[t] = float(P[size_t(prev) * a.rank + t]) * H[e * a.rank + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < a.top) {
      const uint raw = UI[e * a.top + t];
      const uint cand = a.hot_n > 0 ? min(HOT[min(raw, a.hot_n - 1)], a.vocab - 1) : min(raw, a.vocab - 1);
      const device bfloat* s = S + size_t(cand) * a.rank;
      float dot = 0.0f;
      for (uint r = 0; r < a.rank; ++r) dot += pg[r] * float(s[r]);
      sc[t] = UV[e * a.top + t] + dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      uint best = 0;
      for (uint c = 1; c < a.top; ++c)
        if (sc[c] > sc[best]) best = c;
      const uint raw = UI[e * a.top + best];
      prev = a.hot_n > 0 ? min(HOT[min(raw, a.hot_n - 1)], a.vocab - 1) : min(raw, a.vocab - 1);
      wids[1 + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
