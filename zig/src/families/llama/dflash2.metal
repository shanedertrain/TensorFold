// Llama/Nanbeige4.3-33B DFlash2 Metal kernels: tap copy, RMSNorm, conv2, QK norm+RoPE, full GQA, top-32, walk.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant uint DF2_D = 128;
constant uint DF2_MAX_G = 8;
constant uint DF2_CHUNK = 128;
constant uint DF2_PART = 132;
constant uint DF2_TOPK = 32;

struct Df2TapArgs { uint rows, width, ntaps, slot; };
struct Df2NormArgs { uint rows, width; float eps; uint add; };
struct Df2ConvArgs { uint rows, width, block, gs, side, add; };
struct Df2CtxArgs { uint rows, pos0, kv_heads, cap, win; float eps; };
struct Df2BlockQkvArgs { uint rows, block, pos0, q_heads, kv_heads; float eps; };
struct Df2AttendArgs { uint rows, anchor, lo, retained, keys, q_heads, kv_heads, cap, win, chunks; float scale; };
struct Df2ActArgs { uint count; };
struct Df2TopkArgs { uint rows, vocab, use_hot; };
struct Df2WalkArgs { uint slots, rank, top_k, vocab; float out_mult; };

// Copy post-layer BF16 residual [rows, width] into slot `slot` of [rows, ntaps, width].
[[kernel, max_total_threads_per_threadgroup(256)]] void ll_df2_tap(
    const device bfloat* resid [[buffer(0)]], constant Df2TapArgs& a [[buffer(1)]],
    device bfloat* out [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t dst = ((size_t)p.y * a.ntaps + a.slot) * a.width + p.x;
  out[dst] = resid[(size_t)p.y * a.width + p.x];
}

// Qwen3 BF16 RMSNorm with optional in-place BF16 residual add (H = bf16(H + R)).
[[kernel, max_total_threads_per_threadgroup(256)]] void ll_df2_norm(
    device bfloat* H [[buffer(0)]], const device bfloat* R [[buffer(1)]],
    const device bfloat* W [[buffer(2)]], constant Df2NormArgs& a [[buffer(3)]],
    device bfloat* out [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[8];
  device bfloat* h = H + (size_t)row * a.width;
  const device bfloat* r = R + (size_t)row * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    float v = float(h[i]);
    if (a.add) {
      bfloat b = bfloat(v + float(r[i]));
      h[i] = b;
      v = float(b);
    }
    sum = fma(v, v, sum);
  }
  const float sg_sum = simd_sum(sum);
  if (lane == 0) part[sg] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < 8; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* y = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += 256) y[i] = bfloat(float(W[i]) * float(bfloat(float(h[i]) * inv)));
}

// Two-tap grouped dynamic block convolution: side 0 prepare (add=0), side 1 finish (add=1 into resid).
[[kernel, max_total_threads_per_threadgroup(256)]] void ll_df2_conv(
    const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], constant Df2ConvArgs& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint ch = p.x, r = p.y, groups = a.width / a.gs, g = ch / a.gs;
  const device bfloat* d = D + (size_t)r * 4 * groups + a.side * 2 * groups;
  const float c0 = float(base[(size_t)(a.side * 2) * a.width + ch]) + float(d[g]);
  const float c1 = float(base[(size_t)(a.side * 2 + 1) * a.width + ch]) + float(d[groups + g]);
  float y = c0 * float(X[(size_t)r * a.width + ch]);
  if (r % a.block >= 1) y += c1 * float(X[(size_t)(r - 1) * a.width + ch]);
  device bfloat* o = Y + (size_t)r * a.width + ch;
  *o = a.add ? bfloat(float(*o) + float(bfloat(y))) : bfloat(y);
}

inline void df2_head_norm_rope(const device bfloat* src, const device bfloat* w, const device float* inv_f,
                               uint pos, float eps, device bfloat* dst, threadgroup float* nrm, uint lane) {
  float v[4];
  float sum = 0.0f;
  for (uint j = 0; j < 4; ++j) {
    v[j] = float(src[lane + 32 * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + eps);
  for (uint j = 0; j < 4; ++j) nrm[lane + 32 * j] = float(bfloat(float(w[lane + 32 * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 4; ++j) {
    const uint d = lane + 32 * j;
    const uint i = d % 64;
    const float angle = float(pos) * inv_f[i];
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = bfloat(nrm[d] * c + rot * s);
  }
}

// Normalize + RoPE context keys into [cap, kv_heads, 128] cache and copy context values.
[[kernel, max_total_threads_per_threadgroup(32)]] void ll_df2_ctx_kv(
    const device bfloat* K_raw [[buffer(0)]], const device bfloat* V_raw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], const device float* inv_f [[buffer(3)]],
    constant Df2CtxArgs& a [[buffer(4)]], device bfloat* K_cache [[buffer(5)]],
    device bfloat* V_cache [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float nrm[128];
  const uint kh = tg.x, row = tg.y;
  if (kh >= a.kv_heads || row >= a.rows) return;
  const uint pos = a.pos0 + row;
  const size_t slot = a.win > 0 ? (pos % a.win) : pos;
  if (slot >= a.cap) return;
  const size_t src = ((size_t)row * a.kv_heads + kh) * DF2_D;
  const size_t dst = (slot * a.kv_heads + kh) * DF2_D;
  df2_head_norm_rope(K_raw + src, kw, inv_f, pos, a.eps, K_cache + dst, nrm, lane);
  for (uint j = 0; j < 4; ++j) V_cache[dst + lane + 32 * j] = V_raw[src + lane + 32 * j];
}

// Normalize + RoPE block Q and K, copying block V.
[[kernel, max_total_threads_per_threadgroup(32)]] void ll_df2_block_qkv(
    const device bfloat* Q_raw [[buffer(0)]], const device bfloat* K_raw [[buffer(1)]],
    const device bfloat* V_raw [[buffer(2)]], const device bfloat* qw [[buffer(3)]],
    const device bfloat* kw [[buffer(4)]], const device float* inv_f [[buffer(5)]],
    constant Df2BlockQkvArgs& a [[buffer(6)]], device bfloat* Q [[buffer(7)]],
    device bfloat* KB [[buffer(8)]], device bfloat* VB [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float nrm[128];
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.q_heads + a.kv_heads || row >= a.rows) return;
  const uint pos = a.pos0 + (row % a.block);
  if (unit < a.q_heads) {
    const size_t off = ((size_t)row * a.q_heads + unit) * DF2_D;
    df2_head_norm_rope(Q_raw + off, qw, inv_f, pos, a.eps, Q + off, nrm, lane);
    return;
  }
  const uint kh = unit - a.q_heads;
  const size_t off = ((size_t)row * a.kv_heads + kh) * DF2_D;
  df2_head_norm_rope(K_raw + off, kw, inv_f, pos, a.eps, KB + off, nrm, lane);
  for (uint j = 0; j < 4; ++j) VB[off + lane + 32 * j] = V_raw[off + lane + 32 * j];
}

// Full/windowed bidirectional GQA attention over context cache + block keys, 128 keys per chunk.
[[kernel, max_total_threads_per_threadgroup(32)]] void ll_df2_attend(
    const device bfloat* Q [[buffer(0)]], const device bfloat* KB [[buffer(1)]],
    const device bfloat* VB [[buffer(2)]], const device bfloat* K_cache [[buffer(3)]],
    const device bfloat* V_cache [[buffer(4)]], constant Df2AttendArgs& a [[buffer(5)]],
    device float* part [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint kh = tg.x, row = tg.y, chunk = tg.z;
  if (kh >= a.kv_heads || row >= a.rows || chunk * DF2_CHUNK >= a.keys) return;
  const uint G = a.q_heads / a.kv_heads;
  const uint reach = a.anchor + row + 1;
  const uint row_lo = (a.win > 0 && reach > a.win) ? (reach - a.win) : 0u;
  const device bfloat4* q = (const device bfloat4*)(Q + ((size_t)row * a.q_heads + kh * G) * DF2_D);
  float4 out[DF2_MAX_G];
  float maximum[DF2_MAX_G], total[DF2_MAX_G];
  for (uint g = 0; g < G; ++g) {
    maximum[g] = -INFINITY;
    total[g] = 0.0f;
    out[g] = float4(0.0f);
  }
  const uint first = chunk * DF2_CHUNK;
  const uint last = min(a.keys, first + DF2_CHUNK);
  for (uint base = first; base < last; base += 32) {
    const uint key = base + lane;
    const bool in_range = key < last;
    const bool is_ctx = key < a.retained;
    const bool live = in_range && (!is_ctx || (a.lo + key) >= row_lo);
    float dot[DF2_MAX_G];
    for (uint g = 0; g < G; ++g) dot[g] = 0.0f;
    size_t row_off = 0;
    if (in_range) {
      const size_t krow = is_ctx ? (size_t)(a.win > 0 ? ((a.lo + key) % a.win) : (a.lo + key)) : (size_t)(key - a.retained);
      row_off = (krow * a.kv_heads + kh) * DF2_D;
      const device bfloat4* k = (const device bfloat4*)((is_ctx ? K_cache : KB) + row_off);
      for (uint d = 0; d < 32; ++d) {
        const float4 kv = float4(k[d]);
        for (uint g = 0; g < G; ++g) {
          const float4 qv = float4(q[g * 32 + d]);
          dot[g] = fma(qv.w, kv.w, fma(qv.z, kv.z, fma(qv.y, kv.y, fma(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[DF2_MAX_G];
    for (uint g = 0; g < G; ++g) {
      const float score = live ? dot[g] * a.scale : -INFINITY;
      const bool nan = simd_any(isnan(score)) || isnan(maximum[g]);
      const float next = nan ? NAN : max(maximum[g], simd_max(score));
      const float old_w = maximum[g] == -INFINITY ? 0.0f : precise::exp(maximum[g] - next);
      p[g] = live ? precise::exp(score - next) : 0.0f;
      total[g] = fma(total[g], old_w, simd_sum(p[g]));
      out[g] *= old_w;
      maximum[g] = next;
    }
    const uint count = min(32u, last - base);
    const uint off_lo = uint(row_off & 0xffffffffu);
    const uint off_hi = uint(row_off >> 32);
    for (uint j = 0; j < count; ++j) {
      const bool seen = simd_shuffle(uint(live), ushort(j)) != 0;
      const size_t oj = (size_t(simd_shuffle(off_hi, ushort(j))) << 32) | size_t(simd_shuffle(off_lo, ushort(j)));
      const device bfloat* vsrc = (base + j < a.retained ? V_cache : VB) + oj;
      const float4 x = seen ? float4(((const device bfloat4*)vsrc)[lane]) : float4(0.0f);
      for (uint g = 0; g < G; ++g) out[g] = fma(float4(simd_shuffle(p[g], ushort(j))), x, out[g]);
    }
  }
  for (uint g = 0; g < G; ++g) {
    device float* o = part + ((((size_t)row * a.kv_heads + kh) * a.chunks + chunk) * G + g) * DF2_PART;
    ((device float4*)o)[lane] = out[g];
    if (lane == 0) { o[DF2_D] = maximum[g]; o[DF2_D + 1] = total[g]; }
  }
}

// Merge attention chunk partials for each (head, row) into BF16 output [rows, q_heads * 128].
[[kernel, max_total_threads_per_threadgroup(32)]] void ll_df2_attend_merge(
    const device float* part [[buffer(0)]], constant Df2AttendArgs& a [[buffer(1)]],
    device bfloat* O [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.q_heads || row >= a.rows) return;
  const uint G = a.q_heads / a.kv_heads;
  const uint kh = head / G, g = head % G;
  const device float* first = part + (((size_t)row * a.kv_heads + kh) * a.chunks * G + g) * DF2_PART;
  const size_t step = (size_t)G * DF2_PART;
  float maximum = -INFINITY;
  for (uint c = 0; c < a.chunks; ++c) {
    const float m = first[c * step + DF2_D];
    maximum = (isnan(maximum) || isnan(m)) ? NAN : max(maximum, m);
  }
  float4 out = float4(0.0f);
  float total = 0.0f;
  for (uint c = 0; c < a.chunks; ++c) {
    const device float* p = first + c * step;
    if (p[DF2_D] == -INFINITY) continue;
    const float w = precise::exp(p[DF2_D] - maximum);
    total = fma(p[DF2_D + 1], w, total);
    out = fma(((const device float4*)p)[lane], float4(w), out);
  }
  const size_t qi = ((size_t)row * a.q_heads + head) * DF2_D;
  ((device bfloat4*)(O + qi))[lane] = bfloat4(total == 0.0f ? float4(0.0f) : out / total);
}

// Qwen3 SwiGLU over separate BF16 gate and up projections: bf16(bf16(silu(g)) * u).
[[kernel, max_total_threads_per_threadgroup(256)]] void ll_df2_silu_mul(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    constant Df2ActArgs& a [[buffer(2)]], device bfloat* out [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const float g = float(gate[i]);
  const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y;
  out[i] = bfloat(float(bfloat(g * s)) * float(up[i]));
}

inline ulong df2_top_key(float v, uint id) {
  if (isnan(v)) return 0ul;
  uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (ulong(u) << 32) | ulong(~id);
}

inline ulong df2_shfl_xor_u64(ulong x, ushort mask) {
  const uint2 p = simd_shuffle_xor(uint2(uint(x), uint(x >> 32)), mask);
  return ulong(p.x) | (ulong(p.y) << 32);
}

inline ulong df2_shfl_u64(ulong x, ushort lane) {
  const uint2 p = simd_shuffle(uint2(uint(x), uint(x >> 32)), lane);
  return ulong(p.x) | (ulong(p.y) << 32);
}

inline void df2_sort_down_32(thread ulong& k, thread uint& v, uint lane) {
  for (uint s = 2; s <= 32; s <<= 1) {
    for (uint j = s >> 1; j > 0; j >>= 1) {
      const ulong ok = df2_shfl_xor_u64(k, ushort(j));
      const uint ov = simd_shuffle_xor(v, ushort(j));
      const bool down = (lane & s) == 0, lower = (lane & j) == 0;
      if ((lower == down) ? (ok > k) : (ok < k)) { k = ok; v = ov; }
    }
  }
}

inline void df2_merge_sorted32(thread ulong& ak, thread uint& av, ulong bk, uint bv, uint lane) {
  const ulong rk = df2_shfl_u64(bk, ushort(31 - lane));
  const uint rv = simd_shuffle(bv, ushort(31 - lane));
  if (rk > ak) { ak = rk; av = rv; }
  df2_sort_down_32(ak, av, lane);
}

// Exact SIMD bitonic top-32 over BF16 logits [rows, vocab] with optional hot-to-full ID remap.
[[kernel, max_total_threads_per_threadgroup(256)]] void ll_df2_topk32(
    const device bfloat* logits [[buffer(0)]], constant Df2TopkArgs& a [[buffer(1)]],
    device float* vals_out [[buffer(2)]], device uint* ids_out [[buffer(3)]],
    const device uint* hot_to_full [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup ulong sk[8 * DF2_TOPK];
  threadgroup uint sv[8 * DF2_TOPK];
  const device bfloat* x = logits + (size_t)row * a.vocab;
  ulong ak = 0ul;
  uint av = 0u;
  for (uint base = sg * 32; base < a.vocab; base += 256) {
    const uint id = base + lane;
    ulong bk = 0ul;
    uint bv = 0u;
    if (id < a.vocab) {
      const float f = float(x[id]);
      const uint tok_id = a.use_hot ? hot_to_full[id] : id;
      bk = df2_top_key(f, tok_id);
      bv = as_type<uint>(f);
    }
    df2_sort_down_32(bk, bv, lane);
    df2_merge_sorted32(ak, av, bk, bv, lane);
  }
  sk[sg * DF2_TOPK + lane] = ak;
  sv[sg * DF2_TOPK + lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 4; step >= 1; step >>= 1) {
    if (sg < step) {
      df2_merge_sorted32(ak, av, sk[(sg + step) * DF2_TOPK + lane], sv[(sg + step) * DF2_TOPK + lane], lane);
      sk[sg * DF2_TOPK + lane] = ak;
      sv[sg * DF2_TOPK + lane] = av;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {
    const size_t dst = (size_t)row * DF2_TOPK + lane;
    vals_out[dst] = ak != 0ul ? as_type<float>(av) : -INFINITY;
    ids_out[dst] = ak != 0ul ? (~uint(ak)) : 0xffffffffu;
  }
}

// Candidate selector greedy walk for top_k <= 32, rank multiple of 32. Grid: (1, 1), Block: 128 (4 simdgroups).
[[kernel, max_total_threads_per_threadgroup(128)]] void ll_df2_walk32(
    const device float* top_v [[buffer(0)]], const device uint* top_i [[buffer(1)]],
    const device bfloat* hid [[buffer(2)]], const device bfloat* pred_cb [[buffer(3)]],
    const device bfloat* succ_cb [[buffer(4)]], constant Df2WalkArgs& a [[buffer(5)]],
    device uint* seq [[buffer(6)]], uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float wsum[4];
  threadgroup float sc[DF2_TOPK];
  threadgroup uint prev;
  if (t == 0) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0; e < a.slots; ++e) {
    const uint p = prev;
    if (p >= a.vocab) {
      if (t == 0) { prev = 0xffffffffu; seq[1 + e] = 0xffffffffu; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }
    const device bfloat* hr = hid + (size_t)e * a.rank;
    const device bfloat* pr = pred_cb + (size_t)p * a.rank;
    for (uint c = 0; c < a.top_k; ++c) {
      const uint cand = top_i[(size_t)e * DF2_TOPK + c];
      float dot = 0.0f;
      if (cand < a.vocab) {
        const device bfloat* sr = succ_cb + (size_t)cand * a.rank;
        for (uint k = t; k < a.rank; k += 128) dot += (float(pr[k]) * float(hr[k])) * float(sr[k]);
      }
      dot = simd_sum(dot);
      if (lane == 0) wsum[sg] = dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0) {
        const float tot = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
        const float v = top_v[(size_t)e * DF2_TOPK + c];
        sc[c] = (cand < a.vocab && !isnan(v)) ? (v * a.out_mult + tot) : -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
      uint best = 0xffffffffu;
      float best_sc = -INFINITY;
      for (uint c = 0; c < a.top_k; ++c) {
        const uint cand = top_i[(size_t)e * DF2_TOPK + c];
        if (cand >= a.vocab) continue;
        const float v = sc[c];
        if (isfinite(v) && (best == 0xffffffffu || v > best_sc)) { best = c; best_sc = v; }
      }
      prev = best != 0xffffffffu ? top_i[(size_t)e * DF2_TOPK + best] : 0xffffffffu;
      seq[1 + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
