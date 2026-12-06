// FITQ decode timing (stage 2b step 1, tf-metal-fitq-dtime; any Apple GPU): how fast each code unpacks, against the

// grid: one thread a tile (nk = (N, K)); out[tile] = fq_dtime_tile (fitq_rows.h): the XOR of its quads, one store
[[kernel]] void fitq_dtime_decode(const device uint* w [[buffer(0)]], device uint* out [[buffer(1)]],
                                  constant int2& nk [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const int kc = nk.y / 16;
    if (int(gid) >= nk.x / 16 * kc) return;
    out[gid] = fq_dtime_tile<FQ_DEC>(w, nk.y, int(gid) / kc, int(gid) % kc);
}

// grid: 64 / QCHUNK threads a tile (nk = (N, K)); out[tile * that + t] = fq_dtime_chunk: more threads for the small
[[kernel]] void fitq_dtime_decode_par(const device uint* w [[buffer(0)]], device uint* out [[buffer(1)]],
                                      constant int2& nk [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const int per = 64 / FQ_DEC::QCHUNK, kc = nk.y / 16, tile = int(gid) / per;
    if (tile >= nk.x / 16 * kc) return;
    out[gid] = fq_dtime_chunk<FQ_DEC>(w, nk.y, tile / kc, tile % kc, int(gid) % per);
}

// grid: G persistent threadgroups of 128 threads; the routed-expert layer's decode as one grouped launch lays it out
[[kernel]] void fitq_dtime_decode_units(const device uint* w [[buffer(0)]], device uint* out [[buffer(1)]],
                                        constant int4& nkew [[buffer(2)]], FQ_IDS_ARGS) {
    const fq_ids id = FQ_IDS;
    const int kc = nkew.y / 16, rows = nkew.x / 16, nblk = (rows + 7) / 8, units = nkew.z * nblk;
    const int f = int(id.lane) & 15, h = int(id.lane) >> 4;
    uint x = 0;
    for (int u = int(id.tg); u < units; u += int(id.ntg)) {
        const int e = u / nblk, tr0 = 8 * (u % nblk), trows = min(8, rows - tr0);
        const device uint* we = w + size_t(e) * size_t(nkew.w);
        for (int tr = int(id.sg); tr < trows; tr += int(id.nsg))
            for (int c = h; c < kc; c += 2) {
                uint q[4];
                fq_regs<FQ_DEC>(FqTileOf<FQ_DEC>::at(we, nkew.y, tr0 + tr, c), f, q);
                x ^= q[0] ^ q[1] ^ q[2] ^ q[3];
            }
        fq_tg_barrier();
    }
    out[id.tg * id.ntid + id.tid] = x;
}

// The same grouped launch with the integer unit's layout (fq_unit_int: thread t takes whole tiles t, t + 128, ... of
[[kernel]] void fitq_dtime_decode_units_tile(const device uint* w [[buffer(0)]], device uint* out [[buffer(1)]],
                                             constant int4& nkew [[buffer(2)]], FQ_IDS_ARGS) {
    const fq_ids id = FQ_IDS;
    const int kc = nkew.y / 16, rows = nkew.x / 16, nblk = (rows + 7) / 8, units = nkew.z * nblk;
    uint x = 0;
    for (int u = int(id.tg); u < units; u += int(id.ntg)) {
        const int e = u / nblk, tr0 = 8 * (u % nblk), trows = min(8, rows - tr0);
        const device uint* we = w + size_t(e) * size_t(nkew.w);
        for (int t = int(id.tid); t < trows * kc; t += int(id.ntid))
            x ^= fq_dtime_tile<FQ_DEC>(we, nkew.y, tr0 + t / kc, t % kc);
        fq_tg_barrier();
    }
    out[id.tg * id.ntid + id.tid] = x;
}

// grid: ceil(N / 16) threadgroups of 128 threads; acc [nt][lda] = the int32 sums (fq_rows_simt, M1-M4's full matmul)
[[kernel]] void fitq_rows_simt(const device uint* w [[buffer(0)]], const device char* xq [[buffer(1)]],
                               device int* acc [[buffer(2)]], constant FqSimtArgs& a [[buffer(3)]], FQ_IDS_ARGS) {
    threadgroup int red[4 * FQ_SIMT_TOK * 16];
    fq_rows_simt<FQ_DEC>(FQ_IDS, red, w, xq, acc, a);
}

// grid: ceil(N / 16) threadgroups of 128 threads; acc [nt][lda] = the int32 sums by float multiply-adds (fq_rows_fma)
[[kernel]] void fitq_rows_fma(const device uint* w [[buffer(0)]], const device float* xf [[buffer(1)]],
                              device int* acc [[buffer(2)]], constant FqSimtArgs& a [[buffer(3)]], FQ_IDS_ARGS) {
    threadgroup uint stage[4 * FQ_FMA_STAGE];
    threadgroup int red[4 * FQ_SIMT_TOK * 16];
    fq_rows_fma<FQ_DEC>(FQ_IDS, stage, red, w, xf, acc, a);
}

// Integer issue rates: 8 independent chains a thread, `iters` steps each. fitq_alu_mul: one 32-bit multiply a step
[[kernel]] void fitq_alu_mul(device uint* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                             uint gid [[thread_position_in_grid]]) {
    uint a[8];
    for (uint j = 0; j < 8; ++j) a[j] = gid * 8 + j + 1;
    for (uint i = 0; i < iters; ++i)
        for (uint j = 0; j < 8; ++j) a[j] *= 0x9E3779B1u;
    out[gid] = a[0] ^ a[1] ^ a[2] ^ a[3] ^ a[4] ^ a[5] ^ a[6] ^ a[7];
}
[[kernel]] void fitq_alu_simple(device uint* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    uint a[8];
    for (uint j = 0; j < 8; ++j) a[j] = gid * 8 + j + 1;
    for (uint i = 0; i < iters; ++i)
        for (uint j = 0; j < 8; ++j) a[j] ^= a[j] >> 3;
    out[gid] = a[0] ^ a[1] ^ a[2] ^ a[3] ^ a[4] ^ a[5] ^ a[6] ^ a[7];
}

// Memory speed: every 16-byte word of src read once (grid-strided) and folded into one word a thread.
[[kernel]] void fitq_bw_read(const device uint4* src [[buffer(0)]], device uint* out [[buffer(1)]],
                             constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    uint4 x = uint4(0);
    for (uint i = gid; i < n4; i += grid) x ^= src[i];
    out[gid] = x.x ^ x.y ^ x.z ^ x.w;
}

// Memory speed: src copied to dst (grid-strided 16-byte words).
[[kernel]] void fitq_bw_copy(const device uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                             constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < n4; i += grid) dst[i] = src[i];
}
