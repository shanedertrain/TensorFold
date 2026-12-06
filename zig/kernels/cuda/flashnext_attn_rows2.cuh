// fn_attn_fused for two query rows a block (prompt rows), included by flashnext_attn.cu after attn_chunks.

// Each row keeps fn_attn_fused's program on its own four warps (half 0: warps 0-3, row 2 b; half 1: warps 4-7, row 2
namespace fn_attn {

constexpr int R2_ROWS = 2;
constexpr int R2_THREADS = 128 * R2_ROWS;
// dynamic shared bytes: each half's query tile, key/value tile and probabilities
constexpr int R2_SMEM = R2_ROWS * ((QR + TK) * (HD + 8) * 2 + QR * (TK + 8) * 2);

__device__ __forceinline__ void r2_load(__nv_bfloat16 (*dst)[HD + 8], const __nv_bfloat16* __restrict__ src, const int* keys, int hk,
                                        int HK, int tid, int nt) {
    for (int e = tid; e < TK * HD / 8; e += nt) {
        const int k = e / (HD / 8), v = e % (HD / 8), key = keys[k];
        qmm_frag::cp16z(&dst[k][8 * v], src + (static_cast<long long>(max(key, 0)) * HK + hk) * HD + 8 * v, key >= 0);
    }
    qmm_frag::commit();
}

}  // namespace fn_attn

extern "C" __global__ void __launch_bounds__(fn_attn::R2_THREADS) fn_attn_fused2(
        const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC, const __nv_bfloat16* __restrict__ VC,
        const int* __restrict__ POS0, float* __restrict__ OUT_, const int* __restrict__ IDS, const int* __restrict__ NKR,
        const int* __restrict__ SPR, int M, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    using namespace fn_attn;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    __shared__ float red_m[R2_ROWS][4][QR], red_l[R2_ROWS][4][QR];
    __shared__ int key_ids[R2_ROWS][TK];
    __shared__ int key_any[TK];
    const int half = threadIdx.x >> 7, ht = threadIdx.x & 127;
    Row* qs = reinterpret_cast<Row*>(smem_raw) + half * QR;                      // [QR] this row's query heads
    Row* tiles = reinterpret_cast<Row*>(smem_raw) + R2_ROWS * QR;                // [R2_ROWS][TK] each half's tile
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(tiles + R2_ROWS * TK) + half * QR;
    const int hk = blockIdx.y;
    const int warp = ht >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    // both rows' key counts and kinds, in every thread
    int n2[R2_ROWS];
    bool sp2[R2_ROWS];
#pragma unroll
    for (int h = 0; h < R2_ROWS; ++h) {
        const int rr = blockIdx.x * R2_ROWS + h;
        n2[h] = rr < M ? POS0[0] + rr + 1 : 0;
        sp2[h] = false;
        if (QSA && rr < M) {
            sp2[h] = SPR[rr] != 0;
            if (sp2[h]) n2[h] = NKR[rr];
        }
    }
    const bool shared_kv = !sp2[0] && !sp2[1];
    const int r = blockIdx.x * R2_ROWS + half, n = n2[half];
    const bool sparse = sp2[half];
    const int nlo = min(n2[0], n2[1]), nhi = max(n2[0], n2[1]);
    const int longer = n2[1] > n2[0] ? 1 : 0;
    for (int e = ht; e < QR * HD / 8; e += 128) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(min(r, M - 1)) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G && r < M);
    }
    Row* kv_k = tiles + (shared_kv ? 0 : half * TK);
    Row* kv_v = tiles + (shared_kv ? TK : half * TK);
    const int c_end = (n + CH - 1) / CH, c_most = (nhi + CH - 1) / CH;
    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[8][4] = {};
    for (int cc = 0; cc < c_most; ++cc) {
        const int start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[8][4] = {};
        const int tiles_n = max(0, min(n - start, CH)), tiles_most = max(0, min(nhi - start, CH));
        for (int t0 = 0; t0 < tiles_most; t0 += TK) {
            const bool act = t0 < tiles_n;
            if (ht < TK) {
                const int ki = start + t0 + ht;
                key_ids[half][ht] = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
                if (half == 0) key_any[ht] = ki < nhi ? ki : -1;
            }
            __syncthreads();
            if (shared_kv) {
                r2_load(kv_k, KC, key_any, hk, HK, threadIdx.x, R2_THREADS);
                r2_load(kv_v, VC, key_any, hk, HK, threadIdx.x, R2_THREADS);
                qmm_frag::wait<1>();
            } else {
                r2_load(kv_k, KC, key_ids[half], hk, HK, ht, 128);
                qmm_frag::wait<0>();
            }
            __syncthreads();
            const int* keys = key_ids[half];
            float s[1][4] = {};
            if (act) {
#pragma unroll 4
                for (int ks = 0; ks < HD / 16; ks += 2) {
                    uint32_t a0[4], a1[4];
                    qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                    qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, &kv_k[warp * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
                    qmm_frag::mma(s[0], a0, b[0], b[1]);
                    qmm_frag::mma(s[0], a1, b[2], b[3]);
                }
            }
            if (!shared_kv) {
                __syncthreads();  // every warp has read the keys: the values take their place
                r2_load(kv_v, VC, key_ids[half], hk, HK, ht, 128);
            }
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = keys[warp * 8 + 2 * t + (e & 1)] >= 0;
                s[0][e] = valid ? __fmul_rn(s[0][e], SCALE) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[0][e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[half][warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();
            float next_m[2], alpha[2], rows[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[half][0][row], red_m[half][1][row]), fmaxf(red_m[half][2][row], red_m[half][3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows[h] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = s[0][e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[0][e], next_m[h]));
                rows[h] = __fadd_rn(rows[h], p);
                if (act) ps[g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                if (t == 0) red_l[half][warp][g + 8 * h] = rows[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();
            if (act) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = g + 8 * h;
                    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[half][0][row], red_l[half][1][row]), red_l[half][2][row]), red_l[half][3][row]);
                    l[h] = __fmaf_rn(l[h], alpha[h], sum);
                    m[h] = next_m[h];
                }
#pragma unroll
                for (int q = 0; q < 8; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
            }
            // a shared tile holding keys only the longer row has: its products first, then those value rows zeroed
            const int t_lo = start + t0, t_hi = start + t0 + TK;
            const bool split = shared_kv && nlo < nhi && nlo < t_hi && nhi > t_lo;
            for (int pass = 0; pass < (split ? 2 : 1); ++pass) {
                const bool mine = split ? (pass == 0) == (half == longer) : true;
                if (act && mine) {
                    for (int ks = 0; ks < TK / 16; ++ks) {
                        uint32_t a[4];
                        qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
                        for (int q = 0; q < 8; q += 2) {
                            uint32_t b[4];
                            ldmatrix4t(b, &kv_v[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                            qmm_frag::mma(o[q], a, b[0], b[1]);
                            qmm_frag::mma(o[q + 1], a, b[2], b[3]);
                        }
                    }
                }
                if (split && pass == 0) {
                    __syncthreads();
                    for (int e = threadIdx.x; e < TK * HD / 8; e += R2_THREADS) {
                        const int k = e / (HD / 8), ki = t_lo + k;
                        if (ki >= nlo && ki < nhi) *reinterpret_cast<uint4*>(&kv_v[k][8 * (e % (HD / 8))]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    __syncthreads();
                }
            }
            __syncthreads();
        }
        if (cc < c_end) {  // fn_attn_merge's step for this chunk, element by element
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const bool active = l[h] > 0.0f;
                const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
                const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
                const float bb = active ? tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q)
#pragma unroll
                    for (int e = 0; e < 2; ++e) oo[q][2 * h + e] = __fmaf_rn(o[q][2 * h + e], bb, __fmul_rn(oo[q][2 * h + e], a));
                ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
                mm[h] = next;
            }
        }
    }
    if (r >= M) return;
    __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(OUT_);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long row = (static_cast<long long>(r) * H + hk * G + i) * HD;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 2; ++e) OUT[row + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][2 * h + e], ll[h]));
    }
}
