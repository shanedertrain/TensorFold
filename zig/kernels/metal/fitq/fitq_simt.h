// FITQ Metal kernels' common text: one source compiles as Metal Shading Language (on the Mac) and as C++20 (the
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#if FQ_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#if FQ_MPP
using namespace mpp::tensor_ops;
#endif
// FITQ's float steps are exact IEEE single operations, each rounded once (fitq_num.h): never contracted into FMAs.
#pragma METAL fp contract(off)
#pragma clang fp contract(off)

#define FQ_DEV device
#define FQ_TG threadgroup
#define FQ_TH thread
#define FQ_CONST constant
#define FQ_FN inline
#define FQ_UNROLL _Pragma("clang loop unroll(full)")
#define FQ_METAL 1

typedef uint fq_u32;
typedef int fq_i32;
typedef ushort fq_u16;
typedef short fq_i16;
typedef uchar fq_u8;
typedef char fq_i8;

// One thread's place in a 1-D dispatch (the entry point fills it from its attributes).
struct fq_ids {
    uint tid, ntid;   // thread in threadgroup, threads a threadgroup
    uint sg, nsg;     // simdgroup in threadgroup, simdgroups a threadgroup
    uint lane;        // thread in simdgroup (simdgroups of 32)
    uint tg, ntg;     // threadgroup in grid, threadgroups in grid
};
#define FQ_IDS_ARGS                                                                                                     \
    uint fq_tid_ [[thread_position_in_threadgroup]], uint fq_ntid_ [[threads_per_threadgroup]],                     \
        uint fq_sg_ [[simdgroup_index_in_threadgroup]], uint fq_nsg_ [[simdgroups_per_threadgroup]],                \
        uint fq_lane_ [[thread_index_in_simdgroup]], uint fq_tg_ [[threadgroup_position_in_grid]],                  \
        uint fq_ntg_ [[threadgroups_per_grid]]
#define FQ_IDS fq_ids{fq_tid_, fq_ntid_, fq_sg_, fq_nsg_, fq_lane_, fq_tg_, fq_ntg_}

FQ_FN float fq_shfl_xor(float v, uint m) { return simd_shuffle_xor(v, ushort(m)); }
FQ_FN int fq_shfl_xor(int v, uint m) { return simd_shuffle_xor(v, ushort(m)); }
FQ_FN uint fq_shfl_xor(uint v, uint m) { return simd_shuffle_xor(v, ushort(m)); }
FQ_FN uint fq_shfl(uint v, uint l) { return simd_shuffle(v, ushort(l)); }
FQ_FN float fq_simd_max(float v) { return simd_max(v); }
FQ_FN int fq_simd_sum(int v) { return simd_sum(v); }
FQ_FN uint fq_simd_sum(uint v) { return simd_sum(v); }
FQ_FN int fq_simd_bcast(int v, uint l) { return simd_broadcast(v, ushort(l)); }
FQ_FN uint fq_simd_bcast(uint v, uint l) { return simd_broadcast(v, ushort(l)); }
FQ_FN int fq_simd_prefix_excl(int v) { return simd_prefix_exclusive_sum(v); }
FQ_FN void fq_tg_barrier() { threadgroup_barrier(mem_flags::mem_threadgroup); }
FQ_FN void fq_sg_barrier() { simdgroup_barrier(mem_flags::mem_threadgroup); }
// Device writes of this threadgroup visible to the next dispatch only (no cross-threadgroup waiting in FITQ kernels).
FQ_FN void fq_tg_barrier_dev() { threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); }

FQ_FN float fq_as_float(uint u) { return as_type<float>(u); }
FQ_FN uint fq_as_uint(float f) { return as_type<uint>(f); }
// IEEE division and exp: `precise::` (the pipelines compile with MTLMathModeSafe; division must be correctly rounded)
FQ_FN float fq_div(float a, float b) { return precise::divide(a, b); }
FQ_FN float fq_exp(float x) { return precise::exp(x); }
FQ_FN float fq_fabs(float x) { return fabs(x); }
FQ_FN float fq_fmax(float a, float b) { return fmax(a, b); }
FQ_FN uint fq_atomic_add(FQ_DEV uint* p, uint v) {
    return atomic_fetch_add_explicit((FQ_DEV atomic_uint*)p, v, memory_order_relaxed);
}
FQ_FN int fq_tg_atomic_add(FQ_TG int* p, int v) {
    return atomic_fetch_add_explicit((FQ_TG atomic_int*)p, v, memory_order_relaxed);
}

#else  // ------------------------------------------------------------------------------------------- CPU emulation

// macOS's <ucontext.h> needs _XOPEN_SOURCE before the first system include of the file that includes this one, and
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <ucontext.h>

#pragma STDC FP_CONTRACT OFF

#define FQ_DEV
#define FQ_TG
#define FQ_TH
#define FQ_CONST
#define FQ_FN static inline
#define FQ_UNROLL
#define FQ_METAL 0

typedef uint32_t fq_u32;
typedef int32_t fq_i32;
typedef uint16_t fq_u16;
typedef int16_t fq_i16;
typedef uint8_t fq_u8;
typedef int8_t fq_i8;
typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;

struct fq_ids {
    uint tid, ntid;
    uint sg, nsg;
    uint lane;
    uint tg, ntg;
};

namespace fqsim {

[[noreturn]] inline void fail(const char* what, const fq_ids* at = nullptr) {
    if (at) std::fprintf(stderr, "fqsim: %s (threadgroup %u, thread %u)\n", what, at->tg, at->tid);
    else std::fprintf(stderr, "fqsim: %s\n", what);
    std::fflush(stderr);
    std::abort();
}

// A collective: every member parks its request; the scheduler runs `fn` over the members' data once all arrived.
enum class Scope : uint8_t { simd, group };
using CollFn = void (*)(void* const* lanes, int n, const void* key);

struct Fiber {
    ucontext_t ctx;
    std::vector<unsigned char> stack;
    enum State : uint8_t { ready, parked, done } state = ready;
    Scope scope = Scope::simd;
    CollFn fn = nullptr;
    int kind = 0;
    const void* key = nullptr;
    size_t key_len = 0;
    void* data = nullptr;
    fq_ids ids{};
};

struct Group;
struct Current {
    Group* g = nullptr;
    Fiber* f = nullptr;
};
inline thread_local Current cur;

struct Group {
    ucontext_t sched;
    std::vector<Fiber> fibers;
    std::function<void(const fq_ids&)> body;
    uint tg = 0, ntg = 0;
};

inline void fiber_main(unsigned lo, unsigned hi) {
    Fiber* f = reinterpret_cast<Fiber*>((uintptr_t(hi) << 32) | uintptr_t(lo));
    cur.g->body(f->ids);
    f->state = Fiber::done;
    // uc_link returns to the scheduler
}

// Park the calling fiber on a collective and run the others until the scheduler resolves it.
inline void park(Scope scope, int kind, CollFn fn, const void* key, size_t key_len, void* data) {
    Fiber* f = cur.f;
    if (!f) fail("collective outside a launch");
    f->state = Fiber::parked;
    f->scope = scope;
    f->kind = kind;
    f->fn = fn;
    f->key = key;
    f->key_len = key_len;
    f->data = data;
    swapcontext(&f->ctx, &cur.g->sched);
}

inline const char* kindName(int k) {
    static const char* n[] = {"shuffle_xor", "max", "sum", "broadcast", "prefix", "simdgroup_barrier", "threadgroup_barrier", "matmul2d", "shuffle"};
    return k >= 0 && k < 9 ? n[k] : "?";
}

inline bool sameReq(const Fiber& a, const Fiber& b) {
    return a.scope == b.scope && a.kind == b.kind && a.fn == b.fn && a.key_len == b.key_len &&
           (a.key_len == 0 || std::memcmp(a.key, b.key, a.key_len) == 0);
}

// One threadgroup to completion: run every ready fiber to its next collective, then resolve whole scopes.
inline void runGroup(Group& g, size_t stack_bytes) {
    const uint n = uint(g.fibers.size());
    for (uint t = 0; t < n; ++t) {
        Fiber& f = g.fibers[t];
        if (f.stack.size() != stack_bytes) f.stack.assign(stack_bytes, 0);
        f.state = Fiber::ready;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data();
        f.ctx.uc_stack.ss_size = f.stack.size();
        f.ctx.uc_link = &g.sched;
        const uintptr_t p = reinterpret_cast<uintptr_t>(&f);
        makecontext(&f.ctx, (void (*)())fiber_main, 2, unsigned(p & 0xFFFFFFFFu), unsigned(p >> 32));
    }
    cur.g = &g;
    std::vector<void*> lanes;
    for (;;) {
        for (uint t = 0; t < n; ++t) {
            Fiber& f = g.fibers[t];
            if (f.state != Fiber::ready) continue;
            cur.f = &f;
            swapcontext(&g.sched, &f.ctx);
            cur.f = nullptr;
        }
        bool all_done = true, moved = false;
        for (uint t = 0; t < n; ++t) all_done = all_done && g.fibers[t].state == Fiber::done;
        if (all_done) break;
        // simdgroups: every lane parked on the same simd collective
        for (uint s = 0; s < n / 32; ++s) {
            Fiber* L = &g.fibers[32 * s];
            int parked_simd = 0, done = 0;
            for (int l = 0; l < 32; ++l) {
                if (L[l].state == Fiber::done) ++done;
                else if (L[l].state == Fiber::parked && L[l].scope == Scope::simd) ++parked_simd;
            }
            if (parked_simd == 0) continue;
            if (done) fail("simdgroup collective with exited lanes", &L[0].ids);
            if (parked_simd != 32) continue;
            for (int l = 1; l < 32; ++l)
                if (!sameReq(L[0], L[l])) {
                    std::fprintf(stderr, "fqsim: lane 0 at %s, lane %d at %s\n", kindName(L[0].kind), l, kindName(L[l].kind));
                    fail("divergent simdgroup collective", &L[l].ids);
                }
            lanes.resize(32);
            for (int l = 0; l < 32; ++l) lanes[l] = L[l].data;
            if (L[0].fn) L[0].fn(lanes.data(), 32, L[0].key);
            for (int l = 0; l < 32; ++l) L[l].state = Fiber::ready;
            moved = true;
        }
        if (moved) continue;
        // threadgroup barrier: every thread parked on it
        int parked_group = 0, done = 0;
        for (uint t = 0; t < n; ++t) {
            if (g.fibers[t].state == Fiber::done) ++done;
            else if (g.fibers[t].state == Fiber::parked && g.fibers[t].scope == Scope::group) ++parked_group;
        }
        if (parked_group > 0 && done > 0) fail("threadgroup_barrier with exited threads", &g.fibers[0].ids);
        if (parked_group == int(n)) {
            for (uint t = 0; t < n; ++t) g.fibers[t].state = Fiber::ready;
            continue;
        }
        for (uint t = 0; t < n; ++t)
            if (g.fibers[t].state == Fiber::parked)
                std::fprintf(stderr, "fqsim: thread %u parked at %s\n", t, kindName(g.fibers[t].kind));
        fail("deadlock: no collective can complete", &g.fibers[0].ids);
    }
    cur.g = nullptr;
}

inline int envInt(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : dflt;
}

// Threads of the host that run threadgroups (FQ_SIMT_THREADS, default 1).
inline int hostThreads() { return envInt("FQ_SIMT_THREADS", 1); }

// A 1-D dispatch of `ntg` threadgroups of `ntid` threads (a multiple of 32, <= 1024). `body(ids, smem)` gets the
template <class Smem, class Body>
void launch(uint ntg, uint ntid, Body body, size_t stack_bytes = 0) {
    if (ntid == 0 || ntid % 32 != 0 || ntid > 1024) fail("threads a threadgroup must be a multiple of 32, at most 1024");
    if (stack_bytes == 0) stack_bytes = size_t(envInt("FQ_SIMT_STACK_KB", 96)) * 1024;
    const int nh = std::max(1, std::min<int>(hostThreads(), int(ntg)));
    std::atomic<uint> next{0};
    auto worker = [&]() {
        Group g;
        g.fibers.resize(ntid);
        std::vector<unsigned char> sm(sizeof(Smem) + 64);
        for (uint tg; (tg = next.fetch_add(1)) < ntg;) {
            std::fill(sm.begin(), sm.end(), 0);
            Smem* smem = reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(sm.data()) + 63) & ~uintptr_t(63));
            g.tg = tg;
            g.ntg = ntg;
            for (uint t = 0; t < ntid; ++t) g.fibers[t].ids = fq_ids{t, ntid, t / 32, ntid / 32, t % 32, tg, ntg};
            g.body = [&](const fq_ids& ids) { body(ids, smem); };
            runGroup(g, stack_bytes);
        }
    };
    if (nh == 1) worker();
    else {
        std::vector<std::thread> ts;
        for (int i = 0; i < nh; ++i) ts.emplace_back(worker);
        for (auto& t : ts) t.join();
    }
}

// ---- simdgroup collectives
template <class T> struct XorReq { T v; uint m; T out; };
template <class T> void xorFn(void* const* lanes, int, const void*) {
    T in[32];
    for (int l = 0; l < 32; ++l) in[l] = static_cast<XorReq<T>*>(lanes[l])->v;
    for (int l = 0; l < 32; ++l) {
        auto* r = static_cast<XorReq<T>*>(lanes[l]);
        r->out = in[(l ^ int(r->m)) & 31];
    }
}
template <class T> T shflXor(T v, uint m) {
    XorReq<T> r{v, m, T()};
    park(Scope::simd, 0, &xorFn<T>, nullptr, 0, &r);
    return r.out;
}
// simd_shuffle: each lane reads lane l's value (l per lane).
inline void shflFn(void* const* lanes, int, const void*) {
    uint in[32];
    for (int l = 0; l < 32; ++l) in[l] = static_cast<XorReq<uint>*>(lanes[l])->v;
    for (int l = 0; l < 32; ++l) {
        auto* r = static_cast<XorReq<uint>*>(lanes[l]);
        r->out = in[r->m & 31];
    }
}
inline uint shfl(uint v, uint l) {
    XorReq<uint> r{v, l, 0};
    park(Scope::simd, 8, &shflFn, nullptr, 0, &r);
    return r.out;
}
template <class T> struct ValReq { T v; T out; };
inline void maxFn(void* const* lanes, int, const void*) {
    float m = static_cast<ValReq<float>*>(lanes[0])->v;
    for (int l = 1; l < 32; ++l) m = std::fmax(m, static_cast<ValReq<float>*>(lanes[l])->v);
    for (int l = 0; l < 32; ++l) static_cast<ValReq<float>*>(lanes[l])->out = m;
}
template <class T> void sumFn(void* const* lanes, int, const void*) {
    T s = 0;
    for (int l = 0; l < 32; ++l) s += static_cast<ValReq<T>*>(lanes[l])->v;
    for (int l = 0; l < 32; ++l) static_cast<ValReq<T>*>(lanes[l])->out = s;
}
template <class T> void prefixFn(void* const* lanes, int, const void*) {
    T s = 0;
    for (int l = 0; l < 32; ++l) {
        auto* r = static_cast<ValReq<T>*>(lanes[l]);
        r->out = s;
        s += r->v;
    }
}
template <class T> struct BcastReq { T v; uint src; T out; };
template <class T> void bcastFn(void* const* lanes, int, const void*) {
    const uint src = static_cast<BcastReq<T>*>(lanes[0])->src & 31;
    const T v = static_cast<BcastReq<T>*>(lanes[src])->v;
    for (int l = 0; l < 32; ++l) {
        auto* r = static_cast<BcastReq<T>*>(lanes[l]);
        if ((r->src & 31) != src) fail("simd_broadcast: source lane not uniform");
        r->out = v;
    }
}

// ---- M5 matrix-unit subset (MetalPerformancePrimitives), CPU semantics
using std::array;
struct tensor_inline {};
template <class I, int R> struct dextents {
    I e[R];
    template <class... A> constexpr dextents(A... a) : e{I(a)...} {}
    constexpr I extent(int i) const { return e[i]; }
};
// Rank-2 view: element (column c, row r) at p[c s0 + r s1]; reads outside the extents give 0 (as nax.h relies on).
template <class T, class E, class K> struct tensor {
    using elem = std::remove_cv_t<T>;
    T* p = nullptr;
    int32_t e0 = 0, e1 = 0, s0 = 1, s1 = 0;
    tensor() = default;
    tensor(T* q, E ext) : p(q), e0(int32_t(ext.e[0])), e1(int32_t(ext.e[1])), s0(1), s1(int32_t(ext.e[0])) {}
    tensor(T* q, E ext, array<int32_t, 2> st) : p(q), e0(int32_t(ext.e[0])), e1(int32_t(ext.e[1])), s0(st[0]), s1(st[1]) {}
    tensor slice(int c, int r) const {
        tensor t = *this;
        t.p = p + ptrdiff_t(c) * s0 + ptrdiff_t(r) * s1;
        t.e0 = e0 - c;
        t.e1 = e1 - r;
        return t;
    }
    bool in(int c, int r) const { return c >= 0 && r >= 0 && c < e0 && r < e1; }
    elem get(int c, int r) const { return in(c, r) ? elem(p[ptrdiff_t(c) * s0 + ptrdiff_t(r) * s1]) : elem(0); }
    template <class V> void set(int c, int r, V v) const {
        if (in(c, r)) p[ptrdiff_t(c) * s0 + ptrdiff_t(r) * s1] = elem(v);
    }
    int32_t get_extent(int i) const { return i == 0 ? e0 : e1; }
};

struct matmul2d_descriptor {
    enum class mode : int { multiply = 0, multiply_accumulate = 1 };
    int m, n, k;
    bool tl, tr, relaxed;
    mode md;
    constexpr matmul2d_descriptor(int m_, int n_, int k_, bool tl_ = false, bool tr_ = false, bool rp = false, mode md_ = mode::multiply)
        : m(m_), n(n_), k(k_), tl(tl_), tr(tr_), relaxed(rp), md(md_) {}
};
