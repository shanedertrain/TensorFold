// flashnext_attn.cu's kv8 rows, included inside namespace fn_attn.

// --kv-cache fp8's rows: a position's NKV heads of HD int8 codes, then fp16 scales (absmax / 127), 16-byte aligned.
namespace kv8 {
constexpr int GROUP = 32;

__device__ __forceinline__ long long row_bytes(int nkv) { return static_cast<long long>(nkv) * HD * (GROUP + 2) / GROUP; }

// Feature d of head h, one warp a group: the warp's absmax sets the group's scale, x / scale rounded and clamped.
__device__ __forceinline__ void store(uint8_t* __restrict__ row, int h, int nkv, int d, float x) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const __half sh = __float2half_rn(__fdiv_rn(a, 127.0f));
    const float s = __half2float(sh);
    const int q = s > 0.0f ? max(-127, min(127, __float2int_rn(__fdiv_rn(x, s)))) : 0;
    row[h * HD + d] = static_cast<uint8_t>(static_cast<int8_t>(q));
    if ((d & (GROUP - 1)) == 0) reinterpret_cast<__half*>(row + nkv * HD)[h * (HD / GROUP) + d / GROUP] = sh;
}

// kv8 staging: cp.async puts a key's codes and scales into its bf16 tile row; lanes widen their fragments' codes.
static_assert(HD / GROUP * 2 == 16, "a key head's scales fill a tile row's padding");
static_assert(GROUP == 32, "a scores step pair (32 features) shares one scale");

// Piece v of key `key`, head hk (v < HD / 16: 16 codes; v == HD / 16: the scales) into tile row `row` (key < 0: 0).
__device__ __forceinline__ void put(__nv_bfloat16* row, const uint8_t* __restrict__ cache, int key, int hk, int nkv, int v) {
    const uint8_t* src = cache + static_cast<long long>(max(key, 0)) * row_bytes(nkv);
    if (v < HD / 16) qmm_frag::cp16z(reinterpret_cast<uint8_t*>(row) + 16 * v, src + hk * HD + 16 * v, key >= 0);
    else qmm_frag::cp16z(row + HD, src + nkv * HD + hk * (HD / GROUP) * 2, key >= 0);
}

// A group's scale as `two` takes it: m = s / 256, c = -(2^23 + 2^15) m, both exact; a zero scale takes m = 2^-149.
struct Scale {
    float m, c;
};
__device__ __forceinline__ Scale scale(float s) {
    const float m = s == 0.0f ? 0x1p-149f : __fmul_rn(s, 0x1p-8f);
    return {m, __fmul_rn(-8421376.0f, m)};
}

// Bytes i and j of a word (codes xor 0x80) as bf16x2(code_i * si, code_j * sj) via an exact fma, i's low.
__device__ __forceinline__ uint32_t two(uint32_t x, int i, int j, Scale si, Scale sj) {
    const float lo = __fmaf_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7504u | (i << 4))), si.m, si.c);
    const float hi = __fmaf_rn(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7504u | (j << 4))), sj.m, sj.c);
    const __nv_bfloat162 o = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&o);
}

// The B fragments ldmatrix4 takes from a widened key row for scores steps ks and ks + 1 (ks even), from its codes.
template <typename Row>
__device__ __forceinline__ void keys(uint32_t (&b)[4], const Row& row, int ks, int t) {
    const Scale s = scale(__half2float(reinterpret_cast<const __half*>(row + HD)[ks / 2]));
    const uint8_t* codes = reinterpret_cast<const uint8_t*>(row);
    const int i = 2 * (t & 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(codes + 16 * (ks + h));
        b[2 * h] = two(w[t >> 1] ^ 0x80808080u, i, i + 1, s, s);
        b[2 * h + 1] = two(w[2 + (t >> 1)] ^ 0x80808080u, i, i + 1, s, s);
    }
}

// p V's B fragments for step ks and warp `warp`'s 64 features from the codes (ldmatrix4t); columns permuted.
template <typename Row>
__device__ __forceinline__ void values(uint32_t (&b)[4][4], const Row* rows, int ks, int warp, int lane) {
    const int t = lane & 3, k = ks * 16 + 2 * t;
    Scale s[4][2];  // keys k, k + 1, k + 8, k + 9: the scales of the band's two groups
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h = reinterpret_cast<const __half2*>(rows[k + (i & 1) + 8 * (i >> 1)] + HD)[warp];
        s[i][0] = scale(__low2float(h));
        s[i][1] = scale(__high2float(h));
    }
#pragma unroll
    for (int c = 0; c < 4; c += 2) {
        uint32_t r[4];  // pieces c (r[0]: keys 0..7, r[1]: 8..15) and c + 1 (r[2], r[3])
        qmm_frag::ldmatrix4t(r, reinterpret_cast<const uint8_t*>(rows[ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)]) + 16 * (4 * warp + c + (lane >> 4)));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int grp = (c + j) / 2;
            const uint32_t lo = r[2 * j] ^ 0x80808080u, hi = r[2 * j + 1] ^ 0x80808080u;
            b[c + j][0] = two(lo, 0, 2, s[0][grp], s[1][grp]);
            b[c + j][1] = two(hi, 0, 2, s[2][grp], s[3][grp]);
            b[c + j][2] = two(lo, 1, 3, s[0][grp], s[1][grp]);
            b[c + j][3] = two(hi, 1, 3, s[2][grp], s[3][grp]);
        }
    }
}

// The feature of o[q]'s column n under `values`: piece q / 2's even (q even) or odd features of warp `warp`'s band.
__device__ __forceinline__ int value_at(int warp, int q, int n) { return warp * 64 + 16 * (q / 2) + 2 * n + (q & 1); }
}  // namespace kv8
