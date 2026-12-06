// flashnext_attn.cu's kv8 decode chunks (up to ahead_rows rows) on eight warps, included at its end: attn_chunks<2

namespace fn_pairs {
constexpr int CHMAX = 512;               // key ids staged a chunk (the chunk the engine launches: 512 keys)
constexpr int RB = HD + HD / kv8::GROUP * 2;  // a staged key row: its head's codes, then its scales
typedef uint8_t Row8[RB];
// dynamic shared bytes for G query heads: the heads and one zero row (the A fragments' rows G..15 read it), two
__host__ __device__ constexpr int smem(int g) { return (g + 1) * (HD + 8) * 2 + 2 * 2 * 2 * TK * RB + 2 * QR * (TK + 8) * 2 + CHMAX * 4; }
static_assert(RB % 128 == 16, "eight staged rows of one ldmatrix fall on distinct banks");
}  // namespace fn_pairs

// p V's B fragments for step ks from the staged values (`rows`: the tile's first row, fn_pairs::RB bytes a row)
__device__ __forceinline__ void fn_pairs_values(uint32_t (&b)[2][4], const uint8_t* rows, int ks, int band, int half,
                                                int lane) {
    const int t = lane & 3, k = ks * 16 + 2 * t;
    kv8::Scale s[4];  // keys k, k + 1, k + 8, k + 9: the scale of the group the two pieces share
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h = reinterpret_cast<const __half2*>(rows + (k + (i & 1) + 8 * (i >> 1)) * fn_pairs::RB + HD)[band];
        s[i] = kv8::scale(half ? __high2float(h) : __low2float(h));
    }
    uint32_t r[4];
    qmm_frag::ldmatrix4t(r, rows + (ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * fn_pairs::RB + 16 * (4 * band + 2 * half + (lane >> 4)));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t lo = r[2 * j] ^ 0x80808080u, hi = r[2 * j + 1] ^ 0x80808080u;
        b[j][0] = kv8::two(lo, 0, 2, s[0], s[1]);
        b[j][1] = kv8::two(hi, 0, 2, s[2], s[3]);
        b[j][2] = kv8::two(lo, 1, 3, s[0], s[1]);
        b[j][3] = kv8::two(hi, 1, 3, s[2], s[3]);
    }
}

// A row, KV head and chunk over kv8 caches KC, VC at POS0 (attn_chunks<2, ..., KV8>'s arguments and outputs).
__device__ __forceinline__ void fn_attn_chunks8_pairs(const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC,
                                                      const uint8_t* __restrict__ VC, const int* __restrict__ POS0,
                                                      float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                      const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                      const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                      float SCALE, int IDW, int QSA) {
    using fn_pairs::Row8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);  // [G + 1] the query heads, a zero row
    Row8* kv = reinterpret_cast<Row8*>(smem_raw + (G + 1) * sizeof(Row));         // [2 bufs][2 tiles][keys, values][TK]
    __nv_bfloat16 (*ps)[QR][TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[QR][TK + 8]>(kv + 2 * 2 * 2 * TK);
    int* ids = reinterpret_cast<int*>(ps + 2);                                    // [CHMAX] the chunk's key ids
    __shared__ float red_m[2][4][QR], red_l[2][4][QR];
    const int r = blockIdx.x, hk = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tl = warp >> 2, gw = warp & 3;       // scores: the pair's tile and the four-warp CTA's warp
    const int band = warp >> 1, half = warp & 1;   // p V: the four-warp CTA's warp and which half of its features
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    const int start = c * CH;
    if (start >= n) return;
    const int tiles = (min(n - start, CH) + TK - 1) / TK;
    for (int e = threadIdx.x; e < (G + 1) * HD / 8; e += blockDim.x) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    const int qrow = min(lane % 16, G);  // rows G..15 of the A fragments: zeros, as attn_chunks stages them
    for (int k = threadIdx.x; k < tiles * TK; k += blockDim.x) {
        const int ki = start + k;
        ids[k] = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
    }
    __syncthreads();
    const long long row_bytes = kv8::row_bytes(HK);
    // pair p0 / 2's two tiles of keys and values into buffer buf: a row's 16 code pieces, then its scales; past the
    auto load = [&](int p0, int buf) {
        for (int e = threadIdx.x; e < 2 * 2 * TK * (HD / 16 + 1); e += blockDim.x) {
            const int piece = e % (HD / 16 + 1), row = e / (HD / 16 + 1);
            const int k = row % TK, which = (row / TK) & 1, ti = p0 + row / (2 * TK);
            const int key = ti < tiles ? ids[ti * TK + k] : -1;
            const uint8_t* src = (which ? VC : KC) + static_cast<long long>(max(key, 0)) * row_bytes;
            uint8_t* dst = kv[buf * 4 * TK + row];
            if (piece < HD / 16) qmm_frag::cp16z(dst + 16 * piece, src + hk * HD + 16 * piece, key >= 0);
            else qmm_frag::cp16z(dst + HD, src + HK * HD + hk * (HD / kv8::GROUP) * 2, key >= 0);
        }
        qmm_frag::commit();
    };
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[4][4] = {};  // the four-warp CTA's o[4 half .. 4 half + 3] of warp `band`
    load(0, 0);
    for (int p0 = 0, it = 0; p0 < tiles; p0 += 2, ++it) {
        const int buf = it & 1;
        const bool ahead = p0 + 2 < tiles, two = p0 + 1 < tiles;
        if (ahead) load(p0 + 2, buf ^ 1);
        if (ahead) qmm_frag::wait<1>(); else qmm_frag::wait<0>();
        __syncthreads();
        const bool mine = tl == 0 || two;  // a lone last tile: the second group waits
        float s[4] = {};
        float tile_m[2] = {-INFINITY, -INFINITY};
        if (mine) {
            const Row8* kt = kv + (buf * 2 + tl) * 2 * TK;
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                qmm_frag::ldmatrix4(a0, &qs[qrow][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[qrow][(ks + 1) * 16 + (lane / 16) * 8]);
                kv8::keys(b, kt[gw * 8 + g], ks, t);
                qmm_frag::mma(s, a0, b[0], b[1]);
                qmm_frag::mma(s, a1, b[2], b[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = ids[(p0 + tl) * TK + gw * 8 + 2 * t + (e & 1)] >= 0;
                s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[tl][gw][g + 8 * h] = tile_m[h];
            }
        }
        __syncthreads();
        // the running max through the pair's first tile, then its second (attn_chunks' step, in order)
        float next_m[2][2], alpha[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            float mm = m[h];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                next_m[u][h] = mm;
                alpha[u][h] = 1.0f;
                if (u == 1 && !two) break;
                const float tm = fmaxf(fmaxf(red_m[u][0][row], red_m[u][1][row]), fmaxf(red_m[u][2][row], red_m[u][3][row]));
                const bool active = tm != -INFINITY;
                next_m[u][h] = active ? fmaxf(mm, tm) : mm;
                alpha[u][h] = active ? (mm == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm, next_m[u][h]))) : 1.0f;
                mm = next_m[u][h];
            }
        }
        if (mine) {
            float rows[2] = {0.0f, 0.0f};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = s[e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[e], next_m[tl][h]));
                rows[h] = __fadd_rn(rows[h], p);
                ps[tl][g + 8 * h][gw * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                if (t == 0) red_l[tl][gw][g + 8 * h] = rows[h];
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !two) break;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[u][0][row], red_l[u][1][row]), red_l[u][2][row]), red_l[u][3][row]);
                l[h] = __fmaf_rn(l[h], alpha[u][h], sum);
                m[h] = next_m[u][h];
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[u][e >> 1]);
            const Row8* vt = kv + ((buf * 2 + u) * 2 + 1) * TK;
#pragma unroll
            for (int ks = 0; ks < TK / 16; ++ks) {
                uint32_t a[4], b[2][4];
                qmm_frag::ldmatrix4(a, &ps[u][lane % 16][ks * 16 + (lane / 16) * 8]);
                fn_pairs_values(b, vt[0], ks, band, half, lane);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    qmm_frag::mma(o[2 * j], a, b[j][0], b[j][1]);
                    qmm_frag::mma(o[2 * j + 1], a, b[j][2], b[j][3]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
#pragma unroll
        for (int q = 0; q < 4; q += 2) {  // the four-warp CTA's o[4 half + q], o[4 half + q + 1]: piece 2 half + q / 2
            const float4 v = make_float4(o[q][2 * h], o[q + 1][2 * h], o[q][2 * h + 1], o[q + 1][2 * h + 1]);
            *reinterpret_cast<float4*>(PO + base * HD + kv8::value_at(band, 4 * half + q, 2 * t)) = v;
        }
        if (warp == 0 && t == 0) {
            PM[base] = m[h];
            PL[base] = l[h];
        }
    }
}

// A row's chunk over kv8 caches: attn_chunks<2, ..., KV8>'s arguments and bits, fn_pairs::smem(G) dynamic shared
extern "C" __global__ void __launch_bounds__(256, 2)
    fn_attn_chunks_pairs8(const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC, const uint8_t* __restrict__ VC,
                          const int* __restrict__ POS0, float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                          const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK,
                          int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    fn_attn_chunks8_pairs(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// fn_attn_chunks_pairs8 over a shared round's rows: each row's kv8 caches and position from its lane.
extern "C" __global__ void __launch_bounds__(256, 2)
    fn_attn_chunks_pairs8_lanes(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                                const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM,
                                float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                                int QSA) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    fn_attn_chunks8_pairs(Q, reinterpret_cast<const uint8_t*>(LP[4 * l]), reinterpret_cast<const uint8_t*>(LP[4 * l + 1]),
                          fn_lanes::shift(LI, l), PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}
