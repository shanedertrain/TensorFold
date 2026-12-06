// Fast bit-exact QSA top-K selection: 11-bit top radix + SMEM compaction (2 global passes, 44 KiB dynamic SMEM).

__device__ __forceinline__ float4 fn_qsa_load4(const float* __restrict__ row, bool aligned4, int i) {
    if (aligned4) return reinterpret_cast<const float4*>(row)[i];
    const int b = i << 2;
    return make_float4(row[b], row[b + 1], row[b + 2], row[b + 3]);
}

extern "C" __global__ void __launch_bounds__(256)
fn_qsa_select_fast(const float* __restrict__ sc, const int* __restrict__ pos0, int* __restrict__ ids,
                   int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    constexpr int THREADS = 256, BINS = 2048, MAX_CAND = 4096, MAX_TOP = 1024;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int* hist = reinterpret_cast<int*>(smem_raw);
    uint32_t* cand_k = reinterpret_cast<uint32_t*>(hist + BINS);
    int* cand_b = reinterpret_cast<int*>(cand_k + MAX_CAND);
    int* gt_b = cand_b + MAX_CAND;
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s, cut_bin_s, bin_cnt_s, n_gt_s, n_cand_s;

    const int r = blockIdx.x;
    const int end = *pos0 + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const bool out_aligned4 = (ratio == 4) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = THREADS >> 5;

    // Pass 0: 11-bit top histogram (sign + 8 exp + 2 mant) with unrolled 4-wide loads.
    for (int i = tid; i < BINS; i += THREADS) hist[i] = 0;
    __syncthreads();
    const int n4 = complete >> 2;
    for (int i = tid; i < n4; i += THREADS * 2) {
        const float4 v0 = fn_qsa_load4(row, aligned4, i);
        const int i1 = i + THREADS;
        const float4 v1 = i1 < n4 ? fn_qsa_load4(row, aligned4, i1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        atomicAdd(&hist[fn_qsa_key(v0.x) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.y) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.z) >> 21], 1);
        atomicAdd(&hist[fn_qsa_key(v0.w) >> 21], 1);
        if (i1 < n4) {
            atomicAdd(&hist[fn_qsa_key(v1.x) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.y) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.z) >> 21], 1);
            atomicAdd(&hist[fn_qsa_key(v1.w) >> 21], 1);
        }
    }
    if (tid < (complete & 3)) atomicAdd(&hist[fn_qsa_key(row[(n4 << 2) + tid]) >> 21], 1);
    __syncthreads();

    // Suffix sum across 2048 bins (8 bins per thread).
    constexpr int PER_T = BINS / THREADS;
    int cs[PER_T], local_sum = 0;
    const int b_base = tid * PER_T;
#pragma unroll
    for (int j = 0; j < PER_T; ++j) {
        cs[j] = hist[b_base + j];
        local_sum += cs[j];
    }
    int w_tot = local_sum;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w_tot += __shfl_xor_sync(0xffffffffu, w_tot, o);
    if (lane == 0) warp_sums[warp] = w_tot;
    __syncthreads();
    if (warp == 0) {
        const int v = lane < warps ? warp_sums[lane] : 0;
        int suf = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_down_sync(0xffffffffu, suf, o);
            if (lane + o < 32) suf += n;
        }
        if (lane < warps) warp_sums[lane] = suf - v;
    }
    __syncthreads();
    int above = local_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above = warp_sums[warp] + (above - local_sum);
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = PER_T - 1; j >= 0; --j) {
        if (best < 0 && s + cs[j] >= top) {
            best = b_base + j;
            rest = top - s;
        }
        s += cs[j];
    }
    if (best >= 0 && above < top) {
        cut_bin_s = best;
        need_s = rest;
        bin_cnt_s = hist[best];
    }
    __syncthreads();

    const uint32_t cut_bin = static_cast<uint32_t>(cut_bin_s);
    const int need_rem = need_s, bin_cnt = bin_cnt_s;

    // Fast path: <= 4096 boundary candidates -> compact in Pass 1 and resolve remaining 21 bits in SMEM.
    if (bin_cnt <= MAX_CAND && top <= MAX_TOP) {
        if (tid == 0) {
            n_gt_s = 0;
            n_cand_s = 0;
        }
        __syncthreads();
        for (int i = tid; i < n4; i += THREADS) {
            const float4 v = fn_qsa_load4(row, aligned4, i);
            const int b0 = i << 2;
            const uint32_t ks[4] = {fn_qsa_key(v.x), fn_qsa_key(v.y), fn_qsa_key(v.z), fn_qsa_key(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = ks[j] >> 21;
                if (hi > cut_bin) {
                    gt_b[atomicAdd(&n_gt_s, 1)] = b0 + j;
                } else if (hi == cut_bin) {
                    const int idx = atomicAdd(&n_cand_s, 1);
                    cand_k[idx] = ks[j];
                    cand_b[idx] = b0 + j;
                }
            }
        }
        if (tid < (complete & 3)) {
            const int b = (n4 << 2) + tid;
            const uint32_t k = fn_qsa_key(row[b]);
            const uint32_t hi = k >> 21;
            if (hi > cut_bin) {
                gt_b[atomicAdd(&n_gt_s, 1)] = b;
            } else if (hi == cut_bin) {
                const int idx = atomicAdd(&n_cand_s, 1);
                cand_k[idx] = k;
                cand_b[idx] = b;
            }
        }
        __syncthreads();

        const int n_gt = n_gt_s, n_cand = n_cand_s;
        if (bin_cnt == need_rem) {
            for (int i = tid; i < n_cand; i += THREADS) gt_b[n_gt + i] = cand_b[i];
            __syncthreads();
        } else {
            uint32_t cut = cut_bin << 21;
            int need = need_rem;
            for (int p = 0; p < 3; ++p) {
                const int shift = 14 - 7 * p;
                const uint32_t mask_hi = ~((1u << (shift + 7)) - 1u);
                hist[tid] = 0;
                __syncthreads();
                for (int i = tid; i < n_cand; i += THREADS) {
                    const uint32_t k = cand_k[i];
                    if ((k & mask_hi) == cut) atomicAdd(&hist[(k >> shift) & 0x7F], 1);
                }
                __syncthreads();
                if (tid < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
                __syncthreads();
                cut = cut_s;
                need = need_s;
                __syncthreads();
            }
            if (tid == 0) {
                n_gt_s = n_gt;
                n_cand_s = 0;
            }
            __syncthreads();
            for (int i = tid; i < n_cand; i += THREADS) {
                const uint32_t k = cand_k[i];
                if (k > cut) gt_b[atomicAdd(&n_gt_s, 1)] = cand_b[i];
                cand_k[i] = (k == cut) ? 1u : 0u;
            }
            __syncthreads();
            int local_eq[16], local_cnt = 0;
            for (int i = tid; i < n_cand; i += THREADS) {
                if (cand_k[i]) local_eq[local_cnt++] = cand_b[i];
            }
            __syncthreads();
            int* eq_b = reinterpret_cast<int*>(cand_k);
            for (int j = 0; j < local_cnt; ++j) eq_b[atomicAdd(&n_cand_s, 1)] = local_eq[j];
            __syncthreads();
            const int n_eq = n_cand_s, cur_gt = n_gt_s;
            if (need > 0) {
                if (n_eq <= need) {
                    for (int i = tid; i < n_eq; i += THREADS) gt_b[cur_gt + i] = eq_b[i];
                } else {
                    int p2 = 1;
                    while (p2 < n_eq) p2 <<= 1;
                    for (int i = tid + n_eq; i < p2; i += THREADS) eq_b[i] = 0x7fffffff;
                    __syncthreads();
                    for (int size = 2; size <= p2; size <<= 1) {
                        for (int stride = size >> 1; stride > 0; stride >>= 1) {
                            for (int i = tid; i < (p2 >> 1); i += THREADS) {
                                const int pos = 2 * i - (i & (stride - 1));
                                const bool asc = ((pos & size) == 0);
                                const int a = eq_b[pos], b = eq_b[pos + stride];
                                if ((a > b) == asc) {
                                    eq_b[pos] = b;
                                    eq_b[pos + stride] = a;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    for (int i = tid; i < need; i += THREADS) gt_b[cur_gt + i] = eq_b[i];
                }
            }
            __syncthreads();
        }
        int p2 = 1;
        while (p2 < top) p2 <<= 1;
        for (int i = tid + top; i < p2; i += THREADS) gt_b[i] = 0x7fffffff;
        __syncthreads();
        for (int size = 2; size <= p2; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < (p2 >> 1); i += THREADS) {
                    const int pos = 2 * i - (i & (stride - 1));
                    const bool asc = ((pos & size) == 0);
                    const int a = gt_b[pos], b = gt_b[pos + stride];
                    if ((a > b) == asc) {
                        gt_b[pos] = b;
                        gt_b[pos + stride] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (out_aligned4) {
            int4* out4 = reinterpret_cast<int4*>(out);
            for (int i = tid; i < top; i += THREADS) {
                const int b = gt_b[i] * 4;
                out4[i] = make_int4(b, b + 1, b + 2, b + 3);
            }
        } else {
            for (int i = tid; i < top; i += THREADS) {
                const int b = gt_b[i];
                for (int j = 0; j < ratio; ++j) out[i * ratio + j] = b * ratio + j;
            }
        }
        if (tid < ratio) {
            const int tail = ratio * complete + tid;
            if (tail < end) out[top * ratio + tid] = tail;
        }
        if (tid == 0) {
            nkr[r] = top * ratio + end - ratio * complete;
            spr[r] = 1;
        }
        return;
    }

    // Degenerate fallback (> 4096 elements in cut_bin): finish remaining 21 bits on global memory.
    uint32_t cut = cut_bin << 21;
    int need = need_rem;
    for (int p = 0; p < 3; ++p) {
        const int shift = 14 - 7 * p;
        const uint32_t mask_hi = ~((1u << (shift + 7)) - 1u);
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n4; i += THREADS) {
            const float4 v = fn_qsa_load4(row, aligned4, i);
            const uint32_t ks[4] = {fn_qsa_key(v.x), fn_qsa_key(v.y), fn_qsa_key(v.z), fn_qsa_key(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((ks[j] & mask_hi) == cut) atomicAdd(&hist[(ks[j] >> shift) & 0x7F], 1);
            }
        }
        if (tid < (complete & 3)) {
            const uint32_t k = fn_qsa_key(row[(n4 << 2) + tid]);
            if ((k & mask_hi) == cut) atomicAdd(&hist[(k >> shift) & 0x7F], 1);
        }
        __syncthreads();
        if (tid < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            if (out_aligned4) *reinterpret_cast<int4*>(out + at * 4) = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
            else for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (tid < ratio) {
        const int tail = ratio * complete + tid;
        if (tail < end) out[top * ratio + tid] = tail;
    }
    if (tid == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
        spr[r] = 1;
    }
}
