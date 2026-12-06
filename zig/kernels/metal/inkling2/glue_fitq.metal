// FITQ 1.0 Inkling 2 Mini glue kernels, after glue.metal.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_fitq_embed_norm(
    const device uint* ids [[buffer(0)]], const device uchar* u8 [[buffer(1)]],
    const device half* scale [[buffer(2)]], const device bfloat* weight [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkEmbedArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const size_t id = size_t(ids[row]);
  const float sc = float(scale[id]);
  const device uchar* src = u8 + id * 2304;
  float part = 0.0f;
  for (uint d = t; d < 2304; d += 256) {
    const float v = float(bfloat(sc * (float(src[d]) - 128.0f)));
    part += v * v;
  }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0) red[t / 32] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float total = 0.0f;
    for (uint j = 0; j < 8; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < 2304; d += 256) {
    const float v = float(bfloat(sc * (float(src[d]) - 128.0f)));
    out[size_t(row) * 2304 + d] = bfloat(float(weight[d]) * (v * inverse));
  }
}

kernel void tf_inkling2_fitq_swiglu(
    const device bfloat* gu [[buffer(0)]], device bfloat* out [[buffer(1)]],
    constant InkActArgs& a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const uint j = at.x, r = at.y;
  if (j >= a.width || r >= a.rows) return;
  const size_t base = size_t(r) * 2 * a.width;
  const float g = float(gu[base + j]);
  const float up = float(gu[base + a.width + j]);
  out[size_t(r) * a.width + j] = bfloat(ink_cap(g, 4.0f) * ink_sigmoid(g) * ink_cap(up, 25.0f));
}

struct InkCapArgs { uint rows, cols, stride; };
kernel void tf_inkling2_fitq_softcap30(
    const device bfloat* in [[buffer(0)]], device float* out [[buffer(1)]],
    constant InkCapArgs& a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const uint v = at.x, r = at.y;
  if (v >= a.cols || r >= a.rows) return;
  out[size_t(r) * a.cols + v] = ink_cap(float(in[size_t(r) * a.stride + v]), 30.0f);
}

struct InkARRowsArgs { uint sources, queries, rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_rows(
    const device bfloat* blocks_all [[buffer(0)]], const device float* partial_all [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* out_all [[buffer(3)]],
    constant InkARRowsArgs& a [[buffer(4)]], uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tid.x, q = gid.x, r = gid.y;
  if (q >= a.queries || r >= a.rows || a.sources == 0 || a.sources > 5) return;
  const device bfloat* blocks = blocks_all + size_t(r) * 4 * 2304;
  const device float* partial = partial_all + size_t(r) * 2304;
  threadgroup float red[2 * 5 * 8], means[5], weights[5];
  for (uint s = 0; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint d = t; d < 2304; d += 256) {
      const float x = ink_value(blocks, partial, s, a.sources, d);
      ss += x * x;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0) red[s * 8 + t / 32] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) for (uint s = 0; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint j = 0; j < 8; ++j) ss += red[s * 8 + j];
    means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* dots = red + 40;
  for (uint s = 0; s < a.sources; ++s) {
    float dot = 0.0f;
    for (uint d = t; d < 2304; d += 256) {
      const float z = ink_value(blocks, partial, s, a.sources, d) * means[s];
      dot += queries[size_t(q) * 2304 + d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0) dots[s * 8 + t / 32] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float peak = -INFINITY;
    for (uint s = 0; s < a.sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0; j < 8; ++j) dot += dots[s * 8 + j];
      weights[s] = dot * INKLING_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* out = out_all + (size_t(q) * a.rows + r) * 2304;
  for (uint d = t; d < 2304; d += 256) {
    float acc = 0.0f;
    for (uint s = 0; s < a.sources; ++s)
      acc += weights[s] * (ink_value(blocks, partial, s, a.sources, d) * means[s]);
    out[d] = acc;
  }
}

struct InkCommitArgs { uint rows, tap_rows; };
kernel void tf_inkling2_commit_histories(
    const device bfloat* taps [[buffer(0)]], device bfloat* conv [[buffer(1)]],
    constant InkCommitArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  constexpr uint row_vals = 6656;
  constexpr uint slot_vals = 3 * row_vals;
  if (i >= 48u * slot_vals) return;
  const uint slot = i / slot_vals;
  const uint rem = i - slot * slot_vals;
  uint base_src, width, local;
  if (rem < 3072u) { base_src = 0u; width = 1024u; local = rem; }
  else if (rem < 6144u) { base_src = a.tap_rows * 1024u; width = 1024u; local = rem - 3072u; }
  else if (rem < 13056u) { base_src = a.tap_rows * 2048u; width = 2304u; local = rem - 6144u; }
  else { base_src = a.tap_rows * 4352u; width = 2304u; local = rem - 13056u; }
  conv[i] = taps[size_t(slot) * a.tap_rows * row_vals + base_src + size_t(a.rows) * width + local];
}

struct InkFitqLoopArgs { uint rows, m_stride; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_fitq_loop_down(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down [[buffer(1)]],
    device float* zeta [[buffer(2)]], constant InkFitqLoopArgs& a [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = gid.x, row = gid.y, t = tid.x;
  if (r >= 64u || row >= a.rows) return;
  const device bfloat4* x4 = (const device bfloat4*)(normalized + size_t(row) * 4608u);
  const device bfloat4* w4 = (const device bfloat4*)(down + size_t(r) * 4608u);
  float acc = 0.0f;
  for (uint d = t; d < 1152u; d += 256u) {
    const float4 xv = float4(x4[d]), wv = float4(w4[d]);
    acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
  }
  threadgroup float red[8];
  const float s = simd_sum(acc);
  if (lane == 0u) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    zeta[size_t(row) * 64u + r] = float(bfloat(tot));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_fitq_loop_apply(
    const device float* h [[buffer(0)]], const device float* m [[buffer(1)]], const device float* zeta [[buffer(2)]],
    const device bfloat* forget [[buffer(3)]], const device bfloat* gain [[buffer(4)]], device float* out [[buffer(5)]],
    constant InkFitqLoopArgs& a [[buffer(6)]], uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint d = gid.x * 256u + tid.x, row = gid.y;
  if (row >= a.rows) return;
  threadgroup float z[64];
  if (tid.x < 64u) z[tid.x] = zeta[size_t(row) * 64u + tid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d >= 2304u) return;
  const device bfloat4* f4 = (const device bfloat4*)(forget + size_t(d) * 64u);
  const device bfloat4* g4 = (const device bfloat4*)(gain + size_t(d) * 64u);
  float fdot = 0.0f, gdot = 0.0f;
  for (uint q = 0u; q < 16u; ++q) {
    const float4 fv = float4(f4[q]), gv = float4(g4[q]);
    const uint r = 4u * q;
    fdot += fv.x * z[r] + fv.y * z[r + 1u] + fv.z * z[r + 2u] + fv.w * z[r + 3u];
    gdot += gv.x * z[r] + gv.y * z[r + 1u] + gv.z * z[r + 2u] + gv.w * z[r + 3u];
  }
  const float f = precise::tanh(fdot);
  const float g = precise::tanh(gdot);
  const float keep = 1.0f - f;
  const float left = keep * h[size_t(row) * 2304u + d];
  const float right = g * m[size_t(row) * a.m_stride + d];
  out[size_t(row) * 2304u + d] = left + right;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_fitq_route_scores(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkRouteArgs& a [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)tid;
  const uint e = gid.x * 8u + sg, row = gid.y;
  if (e >= 128u || row >= a.rows) return;
  const device bfloat4* x4 = (const device bfloat4*)(x + size_t(row) * 2304u);
  const device bfloat4* w4 = (const device bfloat4*)(weight + size_t(e) * 2304u);
  float acc = 0.0f;
  for (uint d = lane; d < 576u; d += 32u) {
    const float4 xv = float4(x4[d]), wv = float4(w4[d]);
    acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
  }
  const float s = simd_sum(acc);
  if (lane == 0u) scores[size_t(row) * 128u + e] = ink_sigmoid(s);
}

kernel void tf_inkling2_fitq_conv_static(
    device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant InkConvArgs& a [[buffer(4)]], uint c [[thread_position_in_grid]]) {
  if (c >= a.channels) return;
  const uint C = a.channels;
  const float w0 = float(weight[c * 4u + 0u]), w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]), w3 = float(weight[c * 4u + 3u]);
  bfloat h0 = hist[c], h1 = hist[C + c], h2 = hist[2u * C + c];
  const float inv = precise::sqrt(5.0f);
  for (uint r = 0u; r < a.rows; ++r) {
    const bfloat h3 = raw[size_t(r) * C + c];
    float sum = float(h3);
    sum += w0 * float(h0);
    sum += w1 * float(h1);
    sum += w2 * float(h2);
    sum += w3 * float(h3);
    out[size_t(r) * C + c] = bfloat(precise::divide(sum, inv));
    h0 = h1; h1 = h2; h2 = h3;
  }
  hist[c] = h0; hist[C + c] = h1; hist[2u * C + c] = h2;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_fitq_conv_dyn_proj(
    const device bfloat* input [[buffer(0)]], const device bfloat* projection [[buffer(1)]],
    device float* projected [[buffer(2)]], constant InkRouteArgs& a [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint k = gid.x, r = gid.y, t = tid.x;
  if (k >= 32u || r >= a.rows) return;
  const device bfloat4* x4 = (const device bfloat4*)(input + size_t(r) * 2304u);
  const device bfloat4* w4 = (const device bfloat4*)(projection + size_t(k) * 2304u);
  float acc = 0.0f;
  for (uint d = t; d < 576u; d += 128u) {
    const float4 xv = float4(x4[d]), wv = float4(w4[d]);
    acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
  }
  threadgroup float red[4];
  const float s = simd_sum(acc);
  if (lane == 0u) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) projected[size_t(r) * 32u + k] = float(bfloat(red[0] + red[1] + red[2] + red[3]));
}

kernel void tf_inkling2_fitq_conv_dyn_apply(
    device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* static_w [[buffer(2)]], const device float* projected [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkConvArgs& a [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= a.channels) return;
  const uint C = a.channels, grp = 4u * (c / 128u);
  const float sw0 = float(static_w[c]), sw1 = float(static_w[C + c]);
  const float sw2 = float(static_w[2u * C + c]), sw3 = float(static_w[3u * C + c]);
  bfloat h0 = hist[c], h1 = hist[C + c], h2 = hist[2u * C + c];
  for (uint r = 0u; r < a.rows; ++r) {
    const bfloat h3 = raw[size_t(r) * C + c];
    const uint pb = r * 32u + grp;
    float sum = float(h3);
    sum += (sw0 + projected[pb + 0u]) * float(h3);
    sum += (sw1 + projected[pb + 1u]) * float(h2);
    sum += (sw2 + projected[pb + 2u]) * float(h1);
    sum += (sw3 + projected[pb + 3u]) * float(h0);
    out[size_t(r) * C + c] = bfloat(precise::divide(sum, 3.0f));
    h0 = h1; h1 = h2; h2 = h3;
  }
  hist[c] = h0; hist[C + c] = h1; hist[2u * C + c] = h2;
}

struct InkSplitArgs { uint rows, n0, n1, n2; };
kernel void tf_inkling2_fitq_split3(
    const device bfloat* src [[buffer(0)]], device bfloat* d0 [[buffer(1)]],
    device bfloat* d1 [[buffer(2)]], device bfloat* d2 [[buffer(3)]],
    constant InkSplitArgs& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y, tot = a.n0 + a.n1 + a.n2;
  if (c >= tot || r >= a.rows) return;
  const bfloat v = src[size_t(r) * tot + c];
  if (c < a.n0) d0[size_t(r) * a.n0 + c] = v;
  else if (c < a.n0 + a.n1) d1[size_t(r) * a.n1 + (c - a.n0)] = v;
  else d2[size_t(r) * a.n2 + (c - a.n0 - a.n1)] = v;
}

kernel void tf_inkling2_fitq_split2(
    const device bfloat* src [[buffer(0)]], device bfloat* d0 [[buffer(1)]],
    device bfloat* d1 [[buffer(2)]], constant InkSplitArgs& a [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y, tot = a.n0 + a.n1;
  if (c >= tot || r >= a.rows) return;
  const bfloat v = src[size_t(r) * tot + c];
  if (c < a.n0) d0[size_t(r) * a.n0 + c] = v;
  else d1[size_t(r) * a.n1 + (c - a.n0)] = v;
}
