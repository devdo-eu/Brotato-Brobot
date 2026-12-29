/* VNNI products of nn_fast.h, included once per encoding of vpdpbusd: VN(x) names the functions, VT is the target
 * attribute, DP the intrinsic. AVX-VNNI is the VEX encoding (Intel since Alder Lake, AMD since Zen 5); AVX512_VNNI with
 * AVX512VL is the EVEX encoding on the same 256-bit registers (Intel Ice Lake to Rocket Lake, AMD Zen 4).
 * vpdpbusd has a latency of 4-5 cycles and two run per cycle, so a loop needs about 10 independent sums to keep both
 * units busy: the dense tiles are 2 output blocks x 3 tokens x (hi, lo), or x 6 tokens with 8-bit activations, and the
 * sparse ones 6 (12) output blocks of one token. */

/* the barrier keeps the product rounded before the sum: avx512f turns on fma in gcc, which would fuse the two (other logits than on
 * the other paths) */
#define VN_OUT(A, I, JB, CORR, SJ)                                                                                  \
    do {                                                                                                           \
        __m256 v_ = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(A, CORR)), _mm256_set1_ps(Q->sa[I])), SJ); \
        __asm__("" : "+v"(v_));                                                                                     \
        float *o_ = out + (size_t)(I) * N + (size_t)(JB) * 8;                                                      \
        _mm256_storeu_ps(o_, add ? _mm256_add_ps(_mm256_loadu_ps(o_), v_) : v_);                                   \
    } while (0)
#define VN_HL(H, L) _mm256_add_epi32(_mm256_slli_epi32(H, 8), L)

/* dense, 15-bit activations: a + 16384 = 256 * hi + lo in Q->hi, Q->lo */
#define D16_DECL(t) __m256i ha##t = z, hb##t = z, la##t = z, lb##t = z; \
    const uint8_t *p##t = hi + (size_t)(i + t) * K, *r##t = lo + (size_t)(i + t) * K;
#define D16_STEP(t) { __m256i c = _mm256_set1_epi32(ld32(p##t + kb)); ha##t = DP(ha##t, c, va); hb##t = DP(hb##t, c, vb); \
    c = _mm256_set1_epi32(ld32(r##t + kb)); la##t = DP(la##t, c, va); lb##t = DP(lb##t, c, vb); }
#define D16_FIN(t) VN_OUT(VN_HL(ha##t, la##t), i + t, jb, ca, sa); VN_OUT(VN_HL(hb##t, lb##t), i + t, jb + 1, cb, sb);
#define D16_TILE(TT) { TT(D16_DECL) for (int kb = 0; kb < K; kb += 4) { \
    __m256i va = _mm256_loadu_si256((const __m256i *)(wa + (size_t)kb * 8)), vb = _mm256_loadu_si256((const __m256i *)(wb + (size_t)kb * 8)); \
    TT(D16_STEP) } TT(D16_FIN) }

VT static void VN(dense16)(const Ctx *Q, int n, int K, const int8_t *WI, const float *s, const int32_t *ws, int N, float *out, int add,
                           int jb0, int jb1) {
    const uint8_t *hi = Q->hi, *lo = Q->lo;
    const __m256i z = _mm256_setzero_si256();
    for (int jb = jb0; jb < jb1; jb += 2) {
        const int8_t *wa = WI + (size_t)jb * K * 8, *wb = wa + (size_t)K * 8;
        __m256i ca = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 14);
        __m256i cb = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8 + 8)), 14);
        __m256 sa = _mm256_loadu_ps(s + jb * 8), sb = _mm256_loadu_ps(s + jb * 8 + 8);
        int i = 0;
        for (; i + 3 <= n; i += 3) D16_TILE(NF_T3)
        for (; i + 2 <= n; i += 2) D16_TILE(NF_T2)
        for (; i < n; i++) D16_TILE(NF_T1)
    }
}

/* dense, 8-bit activations: q + 128 in Q->lo */
#define D8_DECL(t) __m256i a##t = z, b##t = z; const uint8_t *p##t = Q->lo + (size_t)(i + t) * K;
#define D8_STEP(t) { __m256i c = _mm256_set1_epi32(ld32(p##t + kb)); a##t = DP(a##t, c, va); b##t = DP(b##t, c, vb); }
#define D8_FIN(t) VN_OUT(a##t, i + t, jb, ca, sa); VN_OUT(b##t, i + t, jb + 1, cb, sb);
#define D8_TILE(TT) { TT(D8_DECL) for (int kb = 0; kb < K; kb += 4) { \
    __m256i va = _mm256_loadu_si256((const __m256i *)(wa + (size_t)kb * 8)), vb = _mm256_loadu_si256((const __m256i *)(wb + (size_t)kb * 8)); \
    TT(D8_STEP) } TT(D8_FIN) }

VT static void VN(dense8)(const Ctx *Q, int n, int K, const int8_t *WI, const float *s, const int32_t *ws, int N, float *out, int add,
                          int jb0, int jb1) {
    const __m256i z = _mm256_setzero_si256();
    for (int jb = jb0; jb < jb1; jb += 2) {
        const int8_t *wa = WI + (size_t)jb * K * 8, *wb = wa + (size_t)K * 8;
        __m256i ca = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 7);
        __m256i cb = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8 + 8)), 7);
        __m256 sa = _mm256_loadu_ps(s + jb * 8), sb = _mm256_loadu_ps(s + jb * 8 + 8);
        int i = 0;
        for (; i + 6 <= n; i += 6) D8_TILE(NF_T6)
        for (; i + 3 <= n; i += 3) D8_TILE(NF_T3)
        for (; i < n; i++) D8_TILE(NF_T1)
    }
}

/* sparse m2 input (activations >= 0, no offset): one token at a time over its list of non-zero k blocks, o output blocks
 * side by side, weights in the wgr layout [group][K/4][o][32] */
#define S16_DECL(c) __m256i h##c = z, l##c = z;
#define S16_STEP(c) { __m256i v = _mm256_loadu_si256((const __m256i *)(q + 32 * c)); h##c = DP(h##c, bh_, v); l##c = DP(l##c, bl_, v); }
#define S16_FIN(c) VN_OUT(VN_HL(h##c, l##c), i, jb + c, z, _mm256_loadu_ps(s + (jb + c) * 8));
#define S16_TILE(OO, o) for (int i = 0; i < n; i++) { const uint16_t *L = Q->L + (size_t)i * bkw; int cnt = Q->cnt[i]; \
    const uint8_t *p = hi + (size_t)i * K, *r = lo + (size_t)i * K; OO(S16_DECL) \
    for (int e = 0; e < cnt; e++) { size_t kb = L[e]; const int8_t *q = w + kb * (32 * o); \
        __m256i bh_ = _mm256_set1_epi32(ld32(p + 4 * kb)), bl_ = _mm256_set1_epi32(ld32(r + 4 * kb)); OO(S16_STEP) } OO(S16_FIN) }

VT static void VN(sparse16)(const Ctx *Q, int n, int K, const int8_t *WG, const float *s, int N, float *out, int add) {
    const uint8_t *hi = Q->hi, *lo = Q->lo;
    const __m256i z = _mm256_setzero_si256();
    int nb = N / 8;
    for (int jb = 0, o; jb < nb; jb += o) {
        const int8_t *w = WG + (size_t)jb * K * 8;
        o = grp(nb - jb, 6);
        if (o == 6) S16_TILE(NF_T6, 6)
        else if (o == 4) S16_TILE(NF_T4, 4)
        else S16_TILE(NF_T2, 2)
    }
}

#define S8_DECL(c) __m256i a##c = z;
#define S8_STEP(c) a##c = DP(a##c, b_, _mm256_loadu_si256((const __m256i *)(q + 32 * c)));
#define S8_FIN(c) VN_OUT(a##c, i, jb + c, z, _mm256_loadu_ps(s + (jb + c) * 8));
#define S8_TILE(OO, o) for (int i = 0; i < n; i++) { const uint16_t *L = Q->L + (size_t)i * bkw; int cnt = Q->cnt[i]; \
    const uint8_t *p = Q->lo + (size_t)i * K; OO(S8_DECL) \
    for (int e = 0; e < cnt; e++) { size_t kb = L[e]; const int8_t *q = w + kb * (32 * o); \
        __m256i b_ = _mm256_set1_epi32(ld32(p + 4 * kb)); OO(S8_STEP) } OO(S8_FIN) }

VT static void VN(sparse8)(const Ctx *Q, int n, int K, const int8_t *WG, const float *s, int N, float *out, int add) {
    const __m256i z = _mm256_setzero_si256();
    int nb = N / 8;
    for (int jb = 0, o; jb < nb; jb += o) {
        const int8_t *w = WG + (size_t)jb * K * 8;
        o = grp(nb - jb, 12);
        if (o == 12) S8_TILE(NF_T12, 12)
        else if (o == 8) S8_TILE(NF_T8, 8)
        else S8_TILE(NF_T4, 4)
    }
}

#undef VN_OUT
#undef VN_HL
#undef D16_DECL
#undef D16_STEP
#undef D16_FIN
#undef D16_TILE
#undef D8_DECL
#undef D8_STEP
#undef D8_FIN
#undef D8_TILE
#undef S16_DECL
#undef S16_STEP
#undef S16_FIN
#undef S16_TILE
#undef S8_DECL
#undef S8_STEP
#undef S8_FIN
#undef S8_TILE
