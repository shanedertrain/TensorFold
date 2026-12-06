// FITQ one-matrix int8 rows on M5 (1-16 token rows): the entry points of fitq_rows.h. Compiled at run time per code

// grid: (n128 / 128) x nks threadgroups; part as fq_rows_sums says (nks = 1: the CUDA acc [rows][n128] itself)
[[kernel]] void fitq_rows_sums(const device uint* w [[buffer(0)]], const device char* xq [[buffer(1)]],
                               const device int* xsum [[buffer(2)]], device int* part [[buffer(3)]],
                               constant FqRowsArgs& a [[buffer(4)]], FQ_IDS_ARGS) {
    threadgroup int plane[FQ_UNIT_TOK * FQ_UNIT_ROWS];
    fq_rows_sums<FQ_DEC>(FQ_IDS, plane, w, xq, xsum, part, a);
}

// grid: nt x n128 threads (any threadgroup size); only after fitq_rows_sums with nks > 1
[[kernel]] void fitq_rows_finish(const device int* part [[buffer(0)]], device int* acc [[buffer(1)]],
                                 constant FqRowsArgs& a [[buffer(2)]], FQ_IDS_ARGS) {
    fq_rows_finish(FQ_IDS, part, acc, a);
}

// prompt rows (more than 16): grid (n128 / 128) x ceil(m / 64) threadgroups of 128 threads; acc [m][lda]
[[kernel]] void fitq_prompt_sums(const device uint* w [[buffer(0)]], const device char* xq [[buffer(1)]],
                                 const device int* xsum [[buffer(2)]], device int* acc [[buffer(3)]],
                                 constant FqPromptArgs& a [[buffer(4)]], FQ_IDS_ARGS) {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    threadgroup fq_u32 w_tg[2 * 64 * 16];
    const int nblk = (a.n + FQ_UNIT_ROWS - 1) / FQ_UNIT_ROWS;
    const int blk = int(fq_tg_) % nblk, m0 = int(fq_tg_) / nblk * FQ_PROMPT_TOK;
    const int mt = a.m - m0 < FQ_PROMPT_TOK ? a.m - m0 : FQ_PROMPT_TOK;
    fq_prompt_v2_tile<FQ_DEC>(FQ_IDS, w_tg, w, a.n, a.kt, blk, m0, mt, xq, a.ldx, xsum, acc, a.lda);
#else
    fq_prompt_sums<FQ_DEC>(FQ_IDS, w, xq, xsum, acc, a);
#endif
}

// stage 2b: the fill each simdgroup runs on this GPU (FQ_FILL, or 0 where the lane layout has no quad runs)
[[kernel]] void fitq_rows_fill_mode(device int* out [[buffer(0)]], FQ_IDS_ARGS) {
    fq_rows_fill_mode<FQ_DEC>(FQ_IDS, out);
}
