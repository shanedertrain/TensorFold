// FITQ Metal cooperative_tensor CPU shim (split from fitq_simt.h).
struct execution_simdgroup {};

// Lane / element -> (row, column) of a logical rows x cols operand over 32 lanes: a seeded permutation (salted per
struct Layout {
    int rows = 0, cols = 0, salt = 0, tf = 0;
    std::vector<int32_t> pos;   // [lane * cap + i] -> row * cols + col
};
// The CPU layout in use: seeded permutations (0) or nax.h's fragments (1); FQ_SIMT_LAYOUT=tf sets 1 at start, a host
inline int& layoutTf() {
    static int tf = [] {
        const char* m = std::getenv("FQ_SIMT_LAYOUT");
        return m && std::string(m) == "tf" ? 1 : 0;
    }();
    return tf;
}
inline const Layout& layoutOf(int rows, int cols, int salt) {
    static std::mutex mu;
    static std::vector<Layout*> cache;
    std::lock_guard<std::mutex> lk(mu);
    const int tf = layoutTf();
    for (auto* l : cache)
        if (l->rows == rows && l->cols == cols && l->salt == salt && l->tf == tf) return *l;
    if ((rows * cols) % 32 != 0) fail("cooperative tensor not a multiple of 32 elements");
    auto* L = new Layout;
    L->rows = rows;
    L->cols = cols;
    L->salt = salt;
    L->tf = tf;
    const int cap = rows * cols / 32;
    L->pos.resize(size_t(rows) * cols);
    if (tf) {
        if (rows % 16 || cols % 16) fail("FQ_SIMT_LAYOUT=tf needs 16 x 16 fragments");
        // nax.h frag_home: lane holds rows hy, hy + 8, columns hx .. hx + 3 of each 16 x 16 block (row-major blocks)
        for (int l = 0; l < 32; ++l) {
            const int hx = (l & 8) + ((l & 1) << 2), hy = ((l & 16) >> 2) | ((l >> 1) & 3);
            for (int i = 0; i < cap; ++i) {
                const int f = i / 8, e = i % 8, fr = f / (cols / 16), fc = f % (cols / 16);
                L->pos[size_t(l) * cap + i] = (16 * fr + hy + (e >> 2) * 8) * cols + 16 * fc + hx + (e & 3);
            }
        }
    } else {
        uint64_t s = uint64_t(envInt("FQ_SIMT_SEED", 12345)) * 0x9E3779B97F4A7C15ull + uint64_t(rows) * 131 +
                     uint64_t(cols) + uint64_t(salt) * 0x1234567ull;
        for (int i = 0; i < rows * cols; ++i) L->pos[i] = i;
        for (int i = rows * cols - 1; i > 0; --i) {
            s ^= s >> 33;
            s *= 0xFF51AFD7ED558CCDull;
            s ^= s >> 33;
            std::swap(L->pos[i], L->pos[size_t(s % uint64_t(i + 1))]);
        }
    }
    cache.push_back(L);
    return *L;
}

// One lane's share of a logical R x C operand; get_multidimensional_index(i) = {column, row} in that operand's own
template <int R, int C, class T, int SALT> struct cooperative_tensor {
    using value_type = T;
    static constexpr int ROWS = R, COLS = C, CAP = R * C / 32, SALT_ID = SALT;
    T v[CAP];
    uint lane = 0;
    const int32_t* map = nullptr;   // this operand's layout, [lane * CAP + i] -> row * C + column
    T& operator[](int i) { return v[i]; }
    const T& operator[](int i) const { return v[i]; }
    static constexpr int get_capacity() { return CAP; }
    array<int32_t, 2> get_multidimensional_index(int i) const {
        const int32_t p = (map ? map : layoutOf(R, C, SALT).pos.data())[size_t(lane) * CAP + i];
        return {p % C, p / C};
    }
    // This lane's elements to / from a rank-2 tensor at their (column, row); elements outside its extents untouched.
    template <class TT> void store(const TT& t) const {
        for (int i = 0; i < CAP; ++i) {
            const auto ix = get_multidimensional_index(i);
            t.set(ix[0], ix[1], v[i]);
        }
    }
    template <class TT> void load(const TT& t) {
        for (int i = 0; i < CAP; ++i) {
            const auto ix = get_multidimensional_index(i);
            v[i] = T(t.get(ix[0], ix[1]));
        }
    }
};

template <class T> struct is_coop : std::false_type {};
template <int R, int C, class T, int S> struct is_coop<cooperative_tensor<R, C, T, S>> : std::true_type {};

// A whole operand gathered from the 32 lanes' cooperative tensors, read like a tensor: get(column, row).
struct Gathered {
    std::vector<double> v;
    int rows = 0, cols = 0;
    double get(int c, int r) const { return v[size_t(r) * cols + c]; }
};
template <class CT> Gathered gather(void* const* parts) {
    Gathered g;
    g.rows = CT::ROWS;
    g.cols = CT::COLS;
    g.v.resize(size_t(g.rows) * g.cols);
    for (int l = 0; l < 32; ++l) {
        const CT* c = static_cast<const CT*>(parts[l]);
        for (int i = 0; i < CT::CAP; ++i) {
            const auto ix = c->get_multidimensional_index(i);
            g.v[size_t(ix[1]) * g.cols + ix[0]] = double(c->v[i]);
        }
    }
    return g;
}

template <class TL, class TR> struct MatKey {
    TL l;
    TR r;
};
// A lane's request: its destination and, for cooperative inputs, its left and right parts.
template <class TL, class TR, class TD> struct MatReq {
    TD* dest;
    const TL* l;
    const TR* r;
};

template <matmul2d_descriptor D, class TL, class TR, class TD> void matFn(void* const* lanes, int, const void* key) {
    using CT = typename TD::value_type;
    using Req = MatReq<TL, TR, TD>;
    void* lp[32];
    void* rp[32];
    for (int l = 0; l < 32; ++l) {
        lp[l] = const_cast<TL*>(static_cast<Req*>(lanes[l])->l);
        rp[l] = const_cast<TR*>(static_cast<Req*>(lanes[l])->r);
    }
    Gathered gl, gr;
    if constexpr (is_coop<TL>::value) gl = gather<TL>(lp);
    if constexpr (is_coop<TR>::value) gr = gather<TR>(rp);
    const auto* k = static_cast<const MatKey<TL, TR>*>(key);
    auto left = [&](int c, int r) -> double {
        if constexpr (is_coop<TL>::value) return gl.get(c, r);
        else return double(k->l.get(c, r));
    };
    auto right = [&](int c, int r) -> double {
        if constexpr (is_coop<TR>::value) return gr.get(c, r);
        else return double(k->r.get(c, r));
    };
    std::vector<CT> acc(size_t(D.m) * D.n);
    for (int l = 0; l < 32; ++l) {
        TD* d = static_cast<Req*>(lanes[l])->dest;
        for (int i = 0; i < TD::CAP; ++i) {
            const auto ix = d->get_multidimensional_index(i);
            acc[size_t(ix[1]) * D.n + ix[0]] = d->v[i];
        }
    }
    for (int m = 0; m < D.m; ++m)
        for (int n = 0; n < D.n; ++n) {
            CT& s = acc[size_t(m) * D.n + n];
            if (D.md == matmul2d_descriptor::mode::multiply) s = CT(0);
            if constexpr (std::is_integral_v<CT>) {
                int64_t t = 0;
                for (int q = 0; q < D.k; ++q)
                    t += int64_t(D.tl ? left(m, q) : left(q, m)) * int64_t(D.tr ? right(q, n) : right(n, q));
                const int64_t r = int64_t(s) + t;
                if (r > INT32_MAX || r < INT32_MIN) fail("matmul2d int32 destination overflow");
                s = CT(r);
            } else {
                for (int q = 0; q < D.k; ++q) s += CT((D.tl ? left(m, q) : left(q, m)) * (D.tr ? right(q, n) : right(n, q)));
            }
        }
    for (int l = 0; l < 32; ++l) {
        TD* d = static_cast<Req*>(lanes[l])->dest;
        for (int i = 0; i < TD::CAP; ++i) {
            const auto ix = d->get_multidimensional_index(i);
            d->v[i] = acc[size_t(ix[1]) * D.n + ix[0]];
        }
    }
}

template <matmul2d_descriptor D, class Exec> struct matmul2d {
    static_assert(std::is_same_v<Exec, execution_simdgroup>, "fqsim: execution_simdgroup only");
    template <class C> static C bound() {
        C c{};
        if (!cur.f) fail("cooperative tensor outside a launch");
        c.lane = cur.f->ids.lane;
        c.map = layoutOf(C::ROWS, C::COLS, C::SALT_ID).pos.data();
        return c;
    }
    template <class TL, class TR, class T> using Dest = cooperative_tensor<D.m, D.n, T, 0>;
    template <class A, class B, class T> using Left = cooperative_tensor<D.tl ? D.k : D.m, D.tl ? D.m : D.k, A, 1>;
    template <class A, class B, class T> using Right = cooperative_tensor<D.tr ? D.n : D.k, D.tr ? D.k : D.n, B, 2>;
    template <class TL, class TR, class T> Dest<TL, TR, T> get_destination_cooperative_tensor() const {
        return bound<Dest<TL, TR, T>>();
    }
    // Input cooperative tensors of element types A (left) and B (right), destination T.
    template <class A, class B, class T> Left<A, B, T> get_left_input_cooperative_tensor() const { return bound<Left<A, B, T>>(); }
    template <class A, class B, class T> Right<A, B, T> get_right_input_cooperative_tensor() const {
        return bound<Right<A, B, T>>();
    }
    // Left M x K (transposed: K x M), right K x N (transposed: N x K); tensors or this op's input cooperative
    template <class TL, class TR, class T, int S> void run(const TL& l, const TR& r, cooperative_tensor<D.m, D.n, T, S>& d) const {
        static_assert(S == 0, "destination cooperative tensor expected");
        using TD = cooperative_tensor<D.m, D.n, T, S>;
        if constexpr (is_coop<TL>::value)
            static_assert(TL::ROWS == (D.tl ? D.k : D.m) && TL::COLS == (D.tl ? D.m : D.k), "left shape");
        if constexpr (is_coop<TR>::value)
            static_assert(TR::ROWS == (D.tr ? D.n : D.k) && TR::COLS == (D.tr ? D.k : D.n), "right shape");
        struct Empty {};
        constexpr bool cl = is_coop<TL>::value, cr = is_coop<TR>::value;
        MatKey<std::conditional_t<cl, Empty, TL>, std::conditional_t<cr, Empty, TR>> key;
        std::memset(static_cast<void*>(&key), 0, sizeof(key));   // padding too: lanes compare keys bytewise
        if constexpr (!cl) key.l = l;
        if constexpr (!cr) key.r = r;
        MatReq<TL, TR, TD> req{&d, &l, &r};
        park(Scope::simd, 7, &matFnK<D, TL, TR, TD, decltype(key)>, &key, sizeof(key), &req);
    }
    template <matmul2d_descriptor DD, class TL, class TR, class TD, class K>
    static void matFnK(void* const* lanes, int n, const void* key) {
        // the key holds only the tensor operands; matFn reads it through MatKey<TL, TR> where both are tensors
        if constexpr (!is_coop<TL>::value && !is_coop<TR>::value) matFn<DD, TL, TR, TD>(lanes, n, key);
        else matFnMixed<DD, TL, TR, TD, K>(lanes, n, key);
    }
    template <matmul2d_descriptor DD, class TL, class TR, class TD, class K>
    static void matFnMixed(void* const* lanes, int n, const void* key) {
        // rebuild a full MatKey<TL, TR> with the cooperative sides default-constructed (matFn gathers those)
        const K& kk = *static_cast<const K*>(key);
        MatKey<TL, TR> full{};
        if constexpr (!is_coop<TL>::value) full.l = kk.l;
        if constexpr (!is_coop<TR>::value) full.r = kk.r;
        matFn<DD, TL, TR, TD>(lanes, n, &full);
    }
};

}  // namespace fqsim

using fqsim::array;
using fqsim::cooperative_tensor;
using fqsim::dextents;
using fqsim::execution_simdgroup;
using fqsim::matmul2d;
using fqsim::matmul2d_descriptor;
using fqsim::tensor;
using fqsim::tensor_inline;

FQ_FN float fq_shfl_xor(float v, uint m) { return fqsim::shflXor(v, m); }
FQ_FN int fq_shfl_xor(int v, uint m) { return fqsim::shflXor(v, m); }
FQ_FN uint fq_shfl_xor(uint v, uint m) { return fqsim::shflXor(v, m); }
FQ_FN uint fq_shfl(uint v, uint l) { return fqsim::shfl(v, l); }
FQ_FN float fq_simd_max(float v) {
    fqsim::ValReq<float> r{v, 0.f};
    fqsim::park(fqsim::Scope::simd, 1, &fqsim::maxFn, nullptr, 0, &r);
    return r.out;
}
FQ_FN int fq_simd_sum(int v) {
    fqsim::ValReq<int> r{v, 0};
    fqsim::park(fqsim::Scope::simd, 2, &fqsim::sumFn<int>, nullptr, 0, &r);
    return r.out;
}
FQ_FN uint fq_simd_sum(uint v) {
    fqsim::ValReq<uint> r{v, 0};
    fqsim::park(fqsim::Scope::simd, 2, &fqsim::sumFn<uint>, nullptr, 0, &r);
    return r.out;
}
FQ_FN int fq_simd_bcast(int v, uint l) {
    fqsim::BcastReq<int> r{v, l, 0};
    fqsim::park(fqsim::Scope::simd, 3, &fqsim::bcastFn<int>, nullptr, 0, &r);
    return r.out;
}
FQ_FN uint fq_simd_bcast(uint v, uint l) {
    fqsim::BcastReq<uint> r{v, l, 0};
    fqsim::park(fqsim::Scope::simd, 3, &fqsim::bcastFn<uint>, nullptr, 0, &r);
    return r.out;
}
FQ_FN int fq_simd_prefix_excl(int v) {
    fqsim::ValReq<int> r{v, 0};
    fqsim::park(fqsim::Scope::simd, 4, &fqsim::prefixFn<int>, nullptr, 0, &r);
    return r.out;
}
FQ_FN void fq_sg_barrier() { fqsim::park(fqsim::Scope::simd, 5, nullptr, nullptr, 0, nullptr); }
FQ_FN void fq_tg_barrier() { fqsim::park(fqsim::Scope::group, 6, nullptr, nullptr, 0, nullptr); }
FQ_FN void fq_tg_barrier_dev() { fq_tg_barrier(); }

FQ_FN float fq_as_float(uint u) { float f; std::memcpy(&f, &u, 4); return f; }
FQ_FN uint fq_as_uint(float f) { uint u; std::memcpy(&u, &f, 4); return u; }
FQ_FN float fq_div(float a, float b) { return a / b; }
FQ_FN float fq_exp(float x) { return std::exp(x); }
FQ_FN float fq_fabs(float x) { return std::fabs(x); }
FQ_FN float fq_fmax(float a, float b) { return std::fmax(a, b); }
FQ_FN uint fq_atomic_add(uint* p, uint v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
// threadgroup memory: one host thread runs a threadgroup's fibers, which switch only at collectives
FQ_FN int fq_tg_atomic_add(int* p, int v) {
    const int o = *p;
    *p = o + v;
    return o;
}
FQ_FN int min(int a, int b) { return a < b ? a : b; }
FQ_FN int max(int a, int b) { return a > b ? a : b; }
FQ_FN uint min(uint a, uint b) { return a < b ? a : b; }
FQ_FN uint max(uint a, uint b) { return a > b ? a : b; }

#endif
