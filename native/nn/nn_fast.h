/* Faster forward for x86-64 with AVX2 (27.12.2026), included by nn_move.c; logits and V bit for bit those of
 * forward_v3 with the older products:
 *  - integer products: the same exact sums with more independent accumulators per loop (see nn_fast_vnni.h), and the m2
 *    input skipped per token (its own list of non-zero k blocks), with several output blocks side by side;
 *  - quantization, the split into bytes, ReLU of the m2 input and its block lists in one AVX2 pass per row;
 *  - float code in the same order of operations per value, with 8 values in lanes: LayerNorm sums for 8 tokens at once,
 *    q.k for 48 keys at once, value sums with the output kept in registers, the sums of the softmax for 8 queries
 *    side by side, expf as the FMA variant in glibc (e_expf.c) computes it (nf_exp8).
 * Used when d % 32 == 0 and d / H % 8 == 0; other nets keep the older code. */

#define TPT(k) do { if (Q->tid == 0) TP(k); } while (0)
#define NF_T1(X) X(0)
#define NF_T2(X) X(0) X(1)
#define NF_T3(X) X(0) X(1) X(2)
#define NF_T4(X) NF_T3(X) X(3)
#define NF_T6(X) NF_T4(X) X(4) X(5)
#define NF_T8(X) NF_T6(X) X(6) X(7)
#define NF_T12(X) NF_T8(X) X(8) X(9) X(10) X(11)

/* functions without the fma target: gcc would fuse a multiply and an add into FMA there (-ffp-contract=fast) */
#define NFA __attribute__((target("avx2"), noinline))
#define NFF __attribute__((target("avx2,fma"), noinline))

/* buffers of one thread; rows counted from its first token */
typedef struct {
    uint8_t *hi, *lo; /* quantized activations as bytes (nf_quant), [rows][K] */
    int16_t *q16;     /* or as int16 */
    uint16_t *L;      /* non-zero blocks of the m2 input, [rows][bkw] */
    int *cnt;         /* their number */
    float *sa;        /* activation scales */
    float *t;         /* [d][8]: 8 rows transposed for LayerNorm */
    float *v;         /* values packed by head: one head [n][dh], or all [H][n][dh] (shared, more threads) */
    float *s;         /* 8 rows of attention scores, n rounded up to 8 */
    float *h, *m;     /* outputs of LayerNorm and attention [rows][d], of m1 [rows][4d] */
    int tid;
} Ctx;
#define NF_MAXT 64
static float *nf_t, *nf_v, *nf_s; /* t, v and s of the calling thread */
static uint8_t *nf_scr;    /* more than one thread: the buffers of every thread for nf_rows rows, nf_stride bytes each */
static size_t nf_stride;
static int nf_rows;
static int nthr = 1;       /* threads of the forward (mlk_threads) */
static int bkw;            /* list entries per token in Ctx.L */

static void nf_alloc(int n, int d) {
    al64_free(nf_t); al64_free(nf_v); al64_free(nf_s); al64_free(nf_scr);
    nf_t = al64(sizeof(float) * 8 * (size_t)d);
    nf_v = al64(sizeof(float) * (size_t)n * d);
    nf_s = al64(sizeof(float) * 8 * ((size_t)n + 8));
    nf_rows = n / 6 + 4;
    size_t R = nf_rows, D = d;
    nf_stride = (R * D * (4 + 4 + 8 + 4 + 4 + 16) + R * 8 + D * 32 + 32 * ((size_t)n + 8) + 16 * 64 + 63) & ~(size_t)63;
    nf_scr = nthr > 1 ? al64(nf_stride * nthr) : NULL;
}

/* output blocks (of 8) in the next sparse tile: O while they last, then smaller tiles; the number of blocks is a multiple of 4 */
static inline int grp(int rem, int O) {
    if (rem >= O) return O;
    if (O == 12) return rem >= 8 ? 8 : 4;
    return rem >= 4 ? 4 : 2;
}

/* m2 weights for the sparse tiles: [group of o output blocks][K / bw][o][8 outputs][bw], int8 with bw = 4 or int16 with bw = 2 */
static const void *wgr(int l, int N, int K, int bw, int O) {
    if (M.wg[l] && M.wgo[l] == O * 8 + bw) return M.wg[l];
    size_t es = bw == 4 ? 1 : 2;
    free(M.wgraw[l]);
    M.wgraw[l] = malloc(es * N * K + 64);
    uint8_t *w = (uint8_t *)(((uintptr_t)M.wgraw[l] + 63) & ~(uintptr_t)63);
    const int8_t *s = M.wq[l][3];
    int nb = N / 8;
    for (int jb = 0, o; jb < nb; jb += o) {
        o = grp(nb - jb, O);
        for (int kb = 0; kb < K / bw; kb++)
            for (int b = 0; b < o; b++)
                for (int c = 0; c < 8; c++)
                    for (int e = 0; e < bw; e++) {
                        size_t at = (size_t)jb * 8 * K + ((((size_t)kb * o + b) * 8 + c) * bw + e);
                        int8_t v = s[(size_t)((jb + b) * 8 + c) * K + (size_t)kb * bw + e];
                        if (bw == 4) ((int8_t *)w)[at] = v;
                        else ((int16_t *)w)[at] = v;
                    }
    }
    M.wg[l] = w;
    M.wgo[l] = O * 8 + bw;
    return w;
}

/* indices of the set bits of a byte, 8 at a time, for the lists of non-zero blocks */
static uint16_t nz_tab[256][8];
static uint8_t nz_cnt[256];
static int nz_ready;
static void nz_init(void) {
    if (nz_ready) return;
    for (int m = 0; m < 256; m++) {
        int c = 0;
        for (int b = 0; b < 8; b++)
            if (m >> b & 1) nz_tab[m][c++] = (uint16_t)b;
        nz_cnt[m] = (uint8_t)c;
    }
    nz_ready = 1;
}

/* a row with a NaN, an infinity or sa < FLT_MIN: the scalar code of quant16 (quant) */
static __attribute__((noinline)) void nf_qrow(const Ctx *Q, const float *r, int K, int i, float qmax, int relu) {
    float amax = 0;
    int16_t *q = Q->q16 + (size_t)i * K;
    for (int k = 0; k < K; k++) {
        float a = fabsf(relu && r[k] < 0 ? 0 : r[k]);
        if (a > amax) amax = a;
    }
    float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
    for (int k = 0; k < K; k++) q[k] = (int16_t)lrintf((relu && r[k] < 0 ? 0 : r[k]) * inv);
    Q->sa[i] = sa;
}

/* quantization of the rows of x (K a multiple of 32) to |q| <= qmax, scale to Q->sa. ReLU first when relu = 1 (the m2
 * input); then every q >= 0 and the lists of non-zero blocks are written. mode 0: int16 q in q16, lists of pairs;
 * mode 1: q + 16384 (relu: q) as bytes in hi and lo, lists of 4; mode 2 (qmax 127): q + 128 (relu: q) in lo,
 * lists of 4 */
static inline __attribute__((always_inline, target("avx2"))) void nf_quant_impl(const Ctx *Q, const float *x, int n, int K, float qmax,
                                                                                 int relu, const int mode) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), zf = _mm256_setzero_ps();
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), zi = _mm256_setzero_si256();
    const __m256i off = relu ? zi : _mm256_set1_epi16(16384), low = _mm256_set1_epi16(255), sgn = relu ? zi : _mm256_set1_epi8(-128);
    for (int i = 0; i < n; i++) {
        const float *r = x + (size_t)i * K;
        __m256 m0 = zf, m1 = zf, m2 = zf, m3 = zf, un = zf;
#define NF_MX(M_, O_)                                                                       \
    do {                                                                                    \
        __m256 v = _mm256_loadu_ps(r + k + O_);                                             \
        un = _mm256_or_ps(un, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));                           \
        M_ = _mm256_max_ps(relu ? v : _mm256_and_ps(v, absm), M_);                          \
    } while (0)
        for (int k = 0; k < K; k += 32) { NF_MX(m0, 0); NF_MX(m1, 8); NF_MX(m2, 16); NF_MX(m3, 24); }
#undef NF_MX
        m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        float amax = _mm_cvtss_f32(h);
        float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
        int bad = _mm256_movemask_ps(un) || !(amax <= FLT_MAX) || sa < FLT_MIN;
        if (bad) nf_qrow(Q, r, K, i, qmax, relu);
        __m256 iv = _mm256_set1_ps(inv);
        int16_t *q16 = Q->q16 + (size_t)i * K;
        uint8_t *hi = Q->hi + (size_t)i * K, *lo = Q->lo + (size_t)i * K;
        uint16_t *L = Q->L + (size_t)i * bkw;
        int c = 0;
#define NF_LIST(Z)                                                                                                 \
    do {                                                                                                           \
        int m_ = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(Z, zi))) & 255;                         \
        _mm_storeu_si128((__m128i *)(L + c), _mm_add_epi16(_mm_loadu_si128((const __m128i *)nz_tab[m_]), base));     \
        base = _mm_add_epi16(base, _mm_set1_epi16(8));                                                             \
        c += nz_cnt[m_];                                                                                           \
    } while (0)
#define NF_CVT(O_) (_mm256_cvtps_epi32(_mm256_mul_ps(relu ? _mm256_max_ps(zf, _mm256_loadu_ps(r + k + O_)) : _mm256_loadu_ps(r + k + O_), iv)))
        __m128i base = _mm_setzero_si128();
        for (int k = 0; k < K; k += 32) {
            __m256i a, b;
            if (bad) {
                a = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(q16 + k)), 0xD8);
                b = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(q16 + k + 16)), 0xD8);
                /* undo the lane order below: a = packs(x, y) has the quarters x0 y0 x1 y1 */
            } else {
                a = _mm256_packs_epi32(NF_CVT(0), NF_CVT(8));
                b = _mm256_packs_epi32(NF_CVT(16), NF_CVT(24));
            }
            if (mode == 0) {
                a = _mm256_permute4x64_epi64(a, 0xD8);
                b = _mm256_permute4x64_epi64(b, 0xD8);
                _mm256_storeu_si256((__m256i *)(q16 + k), a);
                _mm256_storeu_si256((__m256i *)(q16 + k + 16), b);
                if (relu) { NF_LIST(a); NF_LIST(b); }
            } else if (mode == 1) {
                a = _mm256_add_epi16(a, off);
                b = _mm256_add_epi16(b, off);
                __m256i h8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8)), perm);
                __m256i l8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_and_si256(a, low), _mm256_and_si256(b, low)), perm);
                _mm256_storeu_si256((__m256i *)(hi + k), h8);
                _mm256_storeu_si256((__m256i *)(lo + k), l8);
                if (relu) NF_LIST(_mm256_or_si256(h8, l8));
            } else {
                __m256i q8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), perm);
                _mm256_storeu_si256((__m256i *)(lo + k), _mm256_xor_si256(q8, sgn));
                if (relu) NF_LIST(q8);
            }
        }
#undef NF_LIST
#undef NF_CVT
        if (relu) Q->cnt[i] = c;
        if (!bad) Q->sa[i] = sa;
    }
}
NFA static void nf_quant(const Ctx *Q, const float *x, int n, int K, float qmax, int relu, int mode) {
    if (mode == 0) { if (relu) nf_quant_impl(Q, x, n, K, qmax, 1, 0); else nf_quant_impl(Q, x, n, K, qmax, 0, 0); }
    else if (mode == 1) { if (relu) nf_quant_impl(Q, x, n, K, qmax, 1, 1); else nf_quant_impl(Q, x, n, K, qmax, 0, 1); }
    else { if (relu) nf_quant_impl(Q, x, n, K, qmax, 1, 2); else nf_quant_impl(Q, x, n, K, qmax, 0, 2); }
}

/* ---- products, VNNI ---- */
#define VN(x) nf_vex_##x
#define VT __attribute__((target("avx2,avxvnni"), noinline))
#define DP _mm256_dpbusd_avx_epi32
#include "nn_fast_vnni.h"
#undef VN
#undef VT
#undef DP
#define VN(x) nf_evex_##x
#define VT __attribute__((target("avx2,avx512f,avx512vl,avx512vnni"), noinline))
#define DP _mm256_dpbusd_epi32
#include "nn_fast_vnni.h"
#undef VN
#undef VT
#undef DP

/* ---- products, AVX2 ---- */
#define A2_OUT(A, I, JB, CORR, SJ)                                                                                 \
    do {                                                                                                           \
        __m256 v_ = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(A, CORR)), _mm256_set1_ps(Q->sa[I])), SJ); \
        float *o_ = out + (size_t)(I) * N + (size_t)(JB) * 8;                                                      \
        _mm256_storeu_ps(o_, add ? _mm256_add_ps(_mm256_loadu_ps(o_), v_) : v_);                                   \
    } while (0)

/* int16 activations x int16 weights (wil16 layout), vpmaddwd: 2 output blocks x 4 tokens */
#define A16_DECL(t) __m256i a##t = z, b##t = z; const int16_t *p##t = Q->q16 + (size_t)(i + t) * K;
#define A16_STEP(t) { __m256i c = _mm256_set1_epi32(ld32(p##t + kp)); a##t = _mm256_add_epi32(a##t, _mm256_madd_epi16(c, va)); \
    b##t = _mm256_add_epi32(b##t, _mm256_madd_epi16(c, vb)); }
#define A16_FIN(t) A2_OUT(a##t, i + t, jb, z, sa); A2_OUT(b##t, i + t, jb + 1, z, sb);
#define A16_TILE(TT) { TT(A16_DECL) for (int kp = 0; kp < K; kp += 2) { \
    __m256i va = _mm256_loadu_si256((const __m256i *)(wa + (size_t)kp * 8)), vb = _mm256_loadu_si256((const __m256i *)(wb + (size_t)kp * 8)); \
    TT(A16_STEP) } TT(A16_FIN) }
NFA static void nf_a2_dense16(const Ctx *Q, int n, int K, const int16_t *WI, const float *s, int N, float *out, int add, int jb0, int jb1) {
    const __m256i z = _mm256_setzero_si256();
    for (int jb = jb0; jb < jb1; jb += 2) {
        const int16_t *wa = WI + (size_t)jb * K * 8, *wb = wa + (size_t)K * 8;
        __m256 sa = _mm256_loadu_ps(s + jb * 8), sb = _mm256_loadu_ps(s + jb * 8 + 8);
        int i = 0;
        for (; i + 4 <= n; i += 4) A16_TILE(NF_T4)
        for (; i + 2 <= n; i += 2) A16_TILE(NF_T2)
        for (; i < n; i++) A16_TILE(NF_T1)
    }
}
#define A16S_DECL(c) __m256i a##c = z;
#define A16S_STEP(c) a##c = _mm256_add_epi32(a##c, _mm256_madd_epi16(b_, _mm256_loadu_si256((const __m256i *)(q + 16 * c))));
#define A16S_FIN(c) A2_OUT(a##c, i, jb + c, z, _mm256_loadu_ps(s + (jb + c) * 8));
#define A16S_TILE(OO, o) for (int i = 0; i < n; i++) { const uint16_t *L = Q->L + (size_t)i * bkw; int cnt = Q->cnt[i]; \
    const int16_t *p = Q->q16 + (size_t)i * K; OO(A16S_DECL) \
    for (int e = 0; e < cnt; e++) { size_t kp = L[e]; const int16_t *q = w + kp * (16 * o); \
        __m256i b_ = _mm256_set1_epi32(ld32(p + 2 * kp)); OO(A16S_STEP) } OO(A16S_FIN) }
NFA static void nf_a2_sparse16(const Ctx *Q, int n, int K, const int16_t *WG, const float *s, int N, float *out, int add) {
    const __m256i z = _mm256_setzero_si256();
    int nb = N / 8;
    for (int jb = 0, o; jb < nb; jb += o) {
        const int16_t *w = WG + (size_t)jb * K * 8;
        o = grp(nb - jb, 12);
        if (o == 12) A16S_TILE(NF_T12, 12)
        else if (o == 8) A16S_TILE(NF_T8, 8)
        else A16S_TILE(NF_T4, 4)
    }
}

/* 8-bit activations x small int8 weights (|w| <= M8_WMAX): vpmaddubsw summed in int16 over st steps (m8_step) */
#define AM_DECL(t) __m256i a##t = z, b##t = z; const uint8_t *p##t = Q->lo + (size_t)(i + t) * K;
#define AM_ZERO(t) __m256i g##t = z, h##t = z;
#define AM_STEP(t) { __m256i c = _mm256_set1_epi32(ld32(p##t + kb)); g##t = _mm256_add_epi16(g##t, _mm256_maddubs_epi16(c, va)); \
    h##t = _mm256_add_epi16(h##t, _mm256_maddubs_epi16(c, vb)); }
#define AM_FLUSH(t) a##t = _mm256_add_epi32(a##t, _mm256_madd_epi16(g##t, one)); b##t = _mm256_add_epi32(b##t, _mm256_madd_epi16(h##t, one));
#define AM_FIN(t) A2_OUT(a##t, i + t, jb, ca, sa); A2_OUT(b##t, i + t, jb + 1, cb, sb);
#define AM_TILE(TT) { TT(AM_DECL) for (int k0 = 0; k0 < K; k0 += 4 * st) { int k1 = k0 + 4 * st < K ? k0 + 4 * st : K; TT(AM_ZERO) \
    for (int kb = k0; kb < k1; kb += 4) { \
        __m256i va = _mm256_loadu_si256((const __m256i *)(wa + (size_t)kb * 8)), vb = _mm256_loadu_si256((const __m256i *)(wb + (size_t)kb * 8)); \
        TT(AM_STEP) } TT(AM_FLUSH) } TT(AM_FIN) }
NFA static void nf_a2_dense8(const Ctx *Q, int n, int K, const int8_t *WI, const float *s, const int32_t *ws, int N, float *out, int add,
                             int jb0, int jb1, int st) {
    const __m256i z = _mm256_setzero_si256(), one = _mm256_set1_epi16(1);
    for (int jb = jb0; jb < jb1; jb += 2) {
        const int8_t *wa = WI + (size_t)jb * K * 8, *wb = wa + (size_t)K * 8;
        __m256i ca = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 7);
        __m256i cb = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8 + 8)), 7);
        __m256 sa = _mm256_loadu_ps(s + jb * 8), sb = _mm256_loadu_ps(s + jb * 8 + 8);
        int i = 0;
        for (; i + 4 <= n; i += 4) AM_TILE(NF_T4)
        for (; i + 2 <= n; i += 2) AM_TILE(NF_T2)
        for (; i < n; i++) AM_TILE(NF_T1)
    }
}
#define AMS_ZERO(c) __m256i h##c = z;
#define AMS_STEP(c) h##c = _mm256_add_epi16(h##c, _mm256_maddubs_epi16(b_, _mm256_loadu_si256((const __m256i *)(q + 32 * c))));
#define AMS_FLUSH(c) a##c = _mm256_add_epi32(a##c, _mm256_madd_epi16(h##c, one));
#define AMS_TILE(OO, o) for (int i = 0; i < n; i++) { const uint16_t *L = Q->L + (size_t)i * bkw; int cnt = Q->cnt[i]; \
    const uint8_t *p = Q->lo + (size_t)i * K; OO(A16S_DECL) \
    for (int e0 = 0; e0 < cnt; e0 += st) { int e1 = e0 + st < cnt ? e0 + st : cnt; OO(AMS_ZERO) \
        for (int e = e0; e < e1; e++) { size_t kb = L[e]; const int8_t *q = w + kb * (32 * o); \
            __m256i b_ = _mm256_set1_epi32(ld32(p + 4 * kb)); OO(AMS_STEP) } OO(AMS_FLUSH) } OO(A16S_FIN) }
NFA static void nf_a2_sparse8(const Ctx *Q, int n, int K, const int8_t *WG, const float *s, int N, float *out, int add, int st) {
    const __m256i z = _mm256_setzero_si256(), one = _mm256_set1_epi16(1);
    int nb = N / 8;
    for (int jb = 0, o; jb < nb; jb += o) {
        const int8_t *w = WG + (size_t)jb * K * 8;
        o = grp(nb - jb, 12);
        if (o == 12) AMS_TILE(NF_T12, 12)
        else if (o == 8) AMS_TILE(NF_T8, 8)
        else AMS_TILE(NF_T4, 4)
    }
}

/* mm for the fast forward (d % 32 == 0), rows of one thread. m = 3 takes the m1 output before ReLU; ql = 1 (qkv of the last
 * layer): only k and v, 2: also q of the first row (token 0) */
static float nf_qmax(int K) {
    return abits == 8 ? 127.0f : K <= 1024 ? 16383.0f : (float)(2147483647LL / (127LL * K));
}
static void nf_mm(const Ctx *Q, const float *x, int n, int K, int l, int m, int N, float *out, int add, int ql) {
    int p = mlk_path(), relu = m == 3, nb = N / 8, q0 = ql ? N / 24 : 0, a8 = abits == 8;
    const float *s = M.ws[l][m];
    const int32_t *ws = M.wsum[l][m];
    int wm = p == 1 && a8 ? wmax(l, m, N, K) : 0;
    if (p == 2 || (a8 && wm <= M8_WMAX)) {
        nf_quant(Q, x, n, K, nf_qmax(K), relu, a8 ? 2 : 1);
        TPT(T_QUANT);
        if (relu) {
            const int8_t *wg = wgr(l, N, K, 4, p == 2 && !a8 ? 6 : 12);
            if (p == 1) nf_a2_sparse8(Q, n, K, wg, s, N, out, add, m8_step(wm));
            else (evex ? (a8 ? nf_evex_sparse8 : nf_evex_sparse16) : (a8 ? nf_vex_sparse8 : nf_vex_sparse16))(Q, n, K, wg, s, N, out, add);
            return;
        }
        const int8_t *wi = wil(l, m, N, K);
        for (int part = 0; part < (ql == 2 ? 2 : 1); part++) { /* part 1: q of token 0 */
            int nn = part ? 1 : n, j0 = part ? 0 : q0, j1 = part ? q0 : nb;
            if (p == 1) nf_a2_dense8(Q, nn, K, wi, s, ws, N, out, add, j0, j1, m8_step(wm));
            else (evex ? (a8 ? nf_evex_dense8 : nf_evex_dense16) : (a8 ? nf_vex_dense8 : nf_vex_dense16))(Q, nn, K, wi, s, ws, N, out, add, j0, j1);
        }
        return;
    }
    nf_quant(Q, x, n, K, nf_qmax(K), relu, 0);
    TPT(T_QUANT);
    if (relu) {
        nf_a2_sparse16(Q, n, K, wgr(l, N, K, 2, 12), s, N, out, add);
        return;
    }
    const int16_t *wi = wil16(l, m, N, K);
    nf_a2_dense16(Q, n, K, wi, s, N, out, add, q0, nb);
    if (ql == 2) nf_a2_dense16(Q, 1, K, wi, s, N, out, add, 0, q0);
}

/* the weight layouts nf_mm uses, built before the threads start */
static void nf_prepare(void) {
    int p = mlk_path(), d = M.d;
    static const int Nm[4] = {3, 1, 4, 1}, Km[4] = {1, 1, 1, 4};
    for (int l = 0; l < M.L; l++)
        for (int m = 0; m < 4; m++) {
            int N = Nm[m] * d, K = Km[m] * d, wide = p == 1 && !(abits == 8 && wmax(l, m, N, K) <= M8_WMAX);
            if (m == 3) wgr(l, N, K, wide ? 2 : 4, p == 2 && abits != 8 ? 6 : 12);
            else if (wide) wil16(l, m, N, K);
            else wil(l, m, N, K);
        }
}

/* ---- float code ---- */
#define NF_TR8(a0, a1, a2, a3, a4, a5, a6, a7)                                                        \
    do {                                                                                              \
        __m256 u0 = _mm256_unpacklo_ps(a0, a1), u1 = _mm256_unpackhi_ps(a0, a1);                       \
        __m256 u2 = _mm256_unpacklo_ps(a2, a3), u3 = _mm256_unpackhi_ps(a2, a3);                       \
        __m256 u4 = _mm256_unpacklo_ps(a4, a5), u5 = _mm256_unpackhi_ps(a4, a5);                       \
        __m256 u6 = _mm256_unpacklo_ps(a6, a7), u7 = _mm256_unpackhi_ps(a6, a7);                       \
        __m256 w0 = _mm256_shuffle_ps(u0, u2, 0x44), w1 = _mm256_shuffle_ps(u0, u2, 0xEE);             \
        __m256 w2 = _mm256_shuffle_ps(u1, u3, 0x44), w3 = _mm256_shuffle_ps(u1, u3, 0xEE);             \
        __m256 w4 = _mm256_shuffle_ps(u4, u6, 0x44), w5 = _mm256_shuffle_ps(u4, u6, 0xEE);             \
        __m256 w6 = _mm256_shuffle_ps(u5, u7, 0x44), w7 = _mm256_shuffle_ps(u5, u7, 0xEE);             \
        a0 = _mm256_permute2f128_ps(w0, w4, 0x20); a1 = _mm256_permute2f128_ps(w1, w5, 0x20);          \
        a2 = _mm256_permute2f128_ps(w2, w6, 0x20); a3 = _mm256_permute2f128_ps(w3, w7, 0x20);          \
        a4 = _mm256_permute2f128_ps(w0, w4, 0x31); a5 = _mm256_permute2f128_ps(w1, w5, 0x31);          \
        a6 = _mm256_permute2f128_ps(w2, w6, 0x31); a7 = _mm256_permute2f128_ps(w3, w7, 0x31);          \
    } while (0)

/* mean and 1 / sqrt(var + 1e-5) of 8 rows (lane = row), the sums in order over k as in ln; no fma target (the sum of
 * squares in forward_v3 multiplies and adds with two roundings) */
NFA static void nf_ln_stat(const float *const *r, int d, float *mo, float *so, float *tb) {
    __m256 m = _mm256_setzero_ps(), v = m, dv = _mm256_set1_ps((float)d);
    for (int k = 0; k < d; k += 8) {
        __m256 a0 = _mm256_loadu_ps(r[0] + k), a1 = _mm256_loadu_ps(r[1] + k), a2 = _mm256_loadu_ps(r[2] + k), a3 = _mm256_loadu_ps(r[3] + k);
        __m256 a4 = _mm256_loadu_ps(r[4] + k), a5 = _mm256_loadu_ps(r[5] + k), a6 = _mm256_loadu_ps(r[6] + k), a7 = _mm256_loadu_ps(r[7] + k);
        NF_TR8(a0, a1, a2, a3, a4, a5, a6, a7);
        float *t = tb + (size_t)k * 8;
#define NF_ACC(c) _mm256_storeu_ps(t + 8 * c, a##c); m = _mm256_add_ps(m, a##c);
        NF_T8(NF_ACC)
#undef NF_ACC
    }
    m = _mm256_div_ps(m, dv);
    for (int k = 0; k < d; k++) {
        __m256 e = _mm256_sub_ps(_mm256_loadu_ps(tb + (size_t)k * 8), m);
        v = _mm256_add_ps(v, _mm256_mul_ps(e, e));
    }
    v = _mm256_add_ps(_mm256_div_ps(v, dv), _mm256_set1_ps(1e-5f));
    _mm256_storeu_ps(mo, m);
    _mm256_storeu_ps(so, _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(v)));
}

NFF static void nf_ln(const Ctx *Q, const float *x, float *y, int n, int d, const float *g, const float *b) {
    for (int i = 0; i < n; i += 8) {
        const float *r[8];
        float m[8], s[8];
        int c = n - i < 8 ? n - i : 8;
        for (int t = 0; t < 8; t++) r[t] = x + (size_t)(i + (t < c ? t : 0)) * d;
        nf_ln_stat(r, d, m, s, Q->t);
        for (int t = 0; t < c; t++) {
            __m256 mv = _mm256_set1_ps(m[t]), sv = _mm256_set1_ps(s[t]);
            float *o = y + (size_t)(i + t) * d;
            for (int k = 0; k < d; k += 8)
                _mm256_storeu_ps(o + k, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r[t] + k), mv), sv),
                                                        _mm256_loadu_ps(g + k), _mm256_loadu_ps(b + k)));
        }
    }
}

/* keys b [n][stride] (d wide) transposed to kt [d][ld], ld = n rounded up to 8, zeros in the padding */
NFA static void nf_keys(const float *b, int n, int stride, int d, float *kt, int ld) {
    static const float zero[1024];
    for (int j = 0; j < n; j += 8) {
        const float *r[8];
        for (int t = 0; t < 8; t++) r[t] = j + t < n ? b + (size_t)(j + t) * stride : zero;
        for (int k = 0; k < d; k += 8) {
            __m256 a0 = _mm256_loadu_ps(r[0] + k), a1 = _mm256_loadu_ps(r[1] + k), a2 = _mm256_loadu_ps(r[2] + k), a3 = _mm256_loadu_ps(r[3] + k);
            __m256 a4 = _mm256_loadu_ps(r[4] + k), a5 = _mm256_loadu_ps(r[5] + k), a6 = _mm256_loadu_ps(r[6] + k), a7 = _mm256_loadu_ps(r[7] + k);
            NF_TR8(a0, a1, a2, a3, a4, a5, a6, a7);
            float *t = kt + (size_t)k * ld + j;
#define NF_ST(c) _mm256_storeu_ps(t + (size_t)c * ld, a##c);
            NF_T8(NF_ST)
#undef NF_ST
        }
    }
}

/* q.k * scale for ld keys (as qk8, up to 48 keys side by side) */
#define QK_DECL(c) __m256 s##c = _mm256_setzero_ps();
#define QK_STEP(c) s##c = _mm256_add_ps(s##c, _mm256_mul_ps(qe, _mm256_loadu_ps(k + 8 * c)));
#define QK_FIN(c) _mm256_storeu_ps(out + j + 8 * c, _mm256_mul_ps(s##c, sc));
#define QK_TILE(CC) { CC(QK_DECL) for (int e = 0; e < dh; e++) { __m256 qe = _mm256_set1_ps(q[e]); const float *k = kt + (size_t)e * ld + j; CC(QK_STEP) } CC(QK_FIN) }
NFA static void nf_qk(const float *q, const float *kt, int ld, int dh, float scale, float *out) {
    __m256 sc = _mm256_set1_ps(scale);
    int j = 0;
    for (; j + 48 <= ld; j += 48) QK_TILE(NF_T6)
    for (; j + 32 <= ld; j += 32) QK_TILE(NF_T4)
    for (; j + 16 <= ld; j += 16) QK_TILE(NF_T2)
    for (; j < ld; j += 8) QK_TILE(NF_T1)
}

#include "nn_fast_exp.h"

/* row ba of ld scores (n valid): minus the maximum (starting from -1e30 as in forward_impl), exp */
NFF static void nf_expmax(float *a, int ld, int n) {
    float mx = -1e30f;
    for (int j = n; j < ld; j++) a[j] = -INFINITY;
    __m256 m = _mm256_set1_ps(mx);
    for (int j = 0; j < ld; j += 8) m = _mm256_max_ps(_mm256_loadu_ps(a + j), m);
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
    m = _mm256_broadcastss_ps(h);
    for (int j = 0; j < ld; j += 8) _mm256_storeu_ps(a + j, nf_exp8(_mm256_sub_ps(_mm256_loadu_ps(a + j), m)));
}

/* sums of the first n values of c rows (stride ld), each in order over j */
static void nf_sums(const float *a, int ld, int n, int c, float *z) {
    const float *a1 = a + (c > 1) * ld, *a2 = a + 2 * (c > 2) * ld, *a3 = a + 3 * (c > 3) * ld, *a4 = a + 4 * (c > 4) * ld;
    const float *a5 = a + 5 * (c > 5) * ld, *a6 = a + 6 * (c > 6) * ld, *a7 = a + 7 * (c > 7) * ld;
    float z0 = 0, z1 = 0, z2 = 0, z3 = 0, z4 = 0, z5 = 0, z6 = 0, z7 = 0;
    for (int j = 0; j < n; j++) {
        z0 += a[j]; z1 += a1[j]; z2 += a2[j]; z3 += a3[j];
        z4 += a4[j]; z5 += a5[j]; z6 += a6[j]; z7 += a7[j];
    }
    z[0] = z0; z[1] = z1; z[2] = z2; z[3] = z3; z[4] = z4; z[5] = z5; z[6] = z6; z[7] = z7;
}

/* o[dh] = sum over j of (a[j] / z) * v[j][dh], one FMA per value in order over j */
#define VS_DECL(c) __m256 s##c = _mm256_setzero_ps();
#define VS_STEP(c) s##c = _mm256_fmadd_ps(w, _mm256_loadu_ps(r + 8 * c), s##c);
#define VS_FIN(c) _mm256_storeu_ps(o + e + 8 * c, s##c);
#define VS_TILE(CC) { CC(VS_DECL) const float *r = v + e; for (int j = 0; j < n; j++, r += dh) { __m256 w = _mm256_broadcast_ss(a + j); CC(VS_STEP) } CC(VS_FIN) }
NFF static void nf_vsum(float *a, float z, const float *v, int n, int ld, int dh, float *o) {
    __m256 zv = _mm256_set1_ps(z);
    for (int j = 0; j < ld; j += 8) _mm256_storeu_ps(a + j, _mm256_div_ps(_mm256_loadu_ps(a + j), zv));
    int e = 0;
    for (; e + 64 <= dh; e += 64) VS_TILE(NF_T8)
    for (; e + 32 <= dh; e += 32) VS_TILE(NF_T4)
    for (; e < dh; e += 8) VS_TILE(NF_T1)
}

/* token embeddings: cat + typ + sum of the non-zero features, r += v * w fused as in forward_v3 */
#define EM_DECL(c) __m256 s##c = _mm256_add_ps(_mm256_loadu_ps(ct + k + 8 * c), _mm256_loadu_ps(ty + k + 8 * c));
#define EM_STEP(c) s##c = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8 * c), s##c);
#define EM_FIN(c) _mm256_storeu_ps(r + k + 8 * c, s##c);
NFF static void nf_embed(const float *feat, const int32_t *cat, const int32_t *typ, int n, int d, float *x) {
    for (int i = 0; i < n; i++) {
        const float *ct = M.cat + (size_t)cat[i] * d, *ty = M.typ + (size_t)typ[i] * d, *fv = feat + (size_t)i * M.F;
        float *r = x + (size_t)i * d;
        for (int k = 0; k < d; k += 32) {
            NF_T4(EM_DECL)
            for (int f = 0; f < M.F; f++) {
                if (fv[f] == 0.0f) continue;
                const float *w = M.inp + (size_t)f * d + k;
                __m256 v = _mm256_set1_ps(fv[f]);
                NF_T4(EM_STEP)
            }
            NF_T4(EM_FIN)
        }
    }
}

static int nf_ok(void) {
    return M.d % 32 == 0 && M.d % M.H == 0 && (M.d / M.H) % 8 == 0;
}

/* attention of one head for the rows of q from qr (stride 3d) over all n tokens: v [n][dh] the values, kt [dh][ld] the keys;
 * att (stride d) the output */
NFF static void nf_head(const Ctx *Q, const float *qr, const float *v, const float *kt, int n, int rows, int d, int dh,
                        float scale, float *att) {
    int ld = (n + 7) & ~7;
    for (int i = 0; i < rows; i += 8) {
        int c = rows - i < 8 ? rows - i : 8;
        float z[8];
        for (int t = 0; t < c; t++) nf_qk(qr + (size_t)(i + t) * 3 * d, kt, ld, dh, scale, Q->s + (size_t)t * ld);
        TPT(T_QK);
        for (int t = 0; t < c; t++) nf_expmax(Q->s + (size_t)t * ld, ld, n);
        nf_sums(Q->s, ld, n, c, z);
        TPT(T_SOFT);
        for (int t = 0; t < c; t++) nf_vsum(Q->s + (size_t)t * ld, z[t], v, n, ld, dh, att + (size_t)(i + t) * d);
        TPT(T_VSUM);
    }
}

/* values of head e (dh wide) of all tokens side by side */
static void nf_pack(float *v, const float *b, int n, int d, int dh, int e) {
    for (int j = 0; j < n; j++) memcpy(v + (size_t)j * dh, b + ((size_t)j * 3 + 2) * d + (size_t)e * dh, sizeof(float) * dh);
}

/* layer l up to q, k, v for r rows: x to b [r][3d] (ql as in nf_mm) */
static void nf_qkv(const Ctx *Q, const float *x, float *b, int r, int l, int ql) {
    nf_ln(Q, x, Q->h, r, M.d, M.g1[l], M.b1[l]);
    TPT(T_LN);
    nf_mm(Q, Q->h, r, M.d, l, 0, 3 * M.d, b, 0, ql);
    TPT(T_MM + 0);
}

/* the rest of layer l for r rows with their q in b; pack: the values of all tokens still in bh2 */
static void nf_rest(const Ctx *Q, float *x, const float *b, int n, int r, int l, int pack) {
    int d = M.d, dh = d / M.H, ld = (n + 7) & ~7;
    float *h = Q->h, scale = 1.0f / sqrtf((float)dh);
    for (int e = 0; e < M.H; e++) {
        float *v = pack ? Q->v : Q->v + (size_t)e * n * dh;
        if (pack) nf_pack(v, bh2, n, d, dh, e);
        nf_head(Q, b + e * dh, v, bkt + (size_t)e * dh * ld, n, r, d, dh, scale, h + e * dh);
    }
    nf_mm(Q, h, r, d, l, 1, d, x, 1, 0);
    TPT(T_MM + 1);
    nf_ln(Q, x, h, r, d, M.g2[l], M.b2[l]);
    TPT(T_LN);
    nf_mm(Q, h, r, d, l, 2, 4 * d, Q->m, 0, 0);
    TPT(T_MM + 2);
    nf_mm(Q, Q->m, r, 4 * d, l, 3, d, x, 1, 0);
    TPT(T_MM + 3);
}

static struct { const float *feat; const int32_t *cat, *typ; int n, T, c; } job; /* c: tokens per chunk (T > 1) */

/* the whole forward on the calling thread; m1 writes over q, k, v */
static void nf_one(void) {
    int n = job.n, d = M.d;
    Ctx C = {(uint8_t *)bq, blo, bq16, bkl, bkn, bsa, nf_t, nf_v, nf_s, bh, bh2, 0}, *Q = &C;
    nf_embed(job.feat, job.cat, job.typ, n, d, bx);
    TPT(T_EMB);
    for (int l = 0; l < M.L; l++) {
        int last = l >= M.full; /* last layers: token 0 only */
        nf_qkv(Q, bx, bh2, n, l, last ? 2 : 0);
        nf_keys(bh2 + d, n, 3 * d, d, bkt, (n + 7) & ~7);
        TPT(T_KT);
        nf_rest(Q, bx, bh2, n, last ? 1 : n, l, 1);
    }
    nf_ln(Q, bx, bh, 1, d, M.gf, M.bf);
}

#include "nn_fast_threads.h"

static int nf_forward(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits, float *value) {
    ensure(n);
    nz_init();
    bkw = 2 * M.d;
    nf_prepare();
    TP0();
    job.feat = feat; job.cat = cat; job.typ = typ; job.n = n;
    job.T = n < nf_min || n / 3 < 2 ? 1 : nthr < n / 3 ? nthr : n / 3;
    if (job.T > 1) nf_run();
    else nf_one();
    head_v3(bh, logits, value);
    TP(T_HEAD);
    return 0;
}
