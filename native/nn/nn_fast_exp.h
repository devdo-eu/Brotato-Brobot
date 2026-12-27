/* expf for 8 floats: the algorithm of glibc's expf (sysdeps/ieee754/flt-32/e_expf.c, from Arm Optimized Routines) in
 * double, with the FMA contractions of its x86-64 FMA variant. Checked on every float from -110 to 0 against
 * expf of glibc 2.39 (runs of exp_pelny.c). Only for x <= 0 (and NaN): x < -103.97 gives 0. */
static const uint64_t nf_exp_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};
static inline __attribute__((always_inline, target("avx2,fma"))) __m128 nf_exp4(__m128 xf) {
    const __m256d shift = _mm256_set1_pd(0x1.8p+52), one = _mm256_set1_pd(1.0);
    const __m256d ln2n = _mm256_set1_pd(0x1.71547652b82fep+0 * 32);
    const __m256d c0 = _mm256_set1_pd(0x1.c6af84b912394p-5 / 32 / 32 / 32), c1 = _mm256_set1_pd(0x1.ebfce50fac4f3p-3 / 32 / 32);
    const __m256d c2 = _mm256_set1_pd(0x1.62e42ff0c52d6p-1 / 32);
    __m256d x = _mm256_cvtps_pd(xf);
    __m256d kd = _mm256_fmadd_pd(ln2n, x, shift);
    __m256i ki = _mm256_castpd_si256(kd);
    kd = _mm256_sub_pd(kd, shift);
    __m256d r = _mm256_fmsub_pd(ln2n, x, kd);
    __m256i t = _mm256_i64gather_epi64((const long long *)nf_exp_tab, _mm256_and_si256(ki, _mm256_set1_epi64x(31)), 8);
    __m256d s = _mm256_castsi256_pd(_mm256_add_epi64(t, _mm256_slli_epi64(ki, 47)));
    __m256d z = _mm256_fmadd_pd(c0, r, c1);
    __m256d y = _mm256_fmadd_pd(c2, r, one);
    y = _mm256_fmadd_pd(z, _mm256_mul_pd(r, r), y);
    return _mm256_cvtpd_ps(_mm256_mul_pd(y, s));
}
static inline __attribute__((always_inline, target("avx2,fma"))) __m256 nf_exp8(__m256 x) {
    __m256 y = _mm256_set_m128(nf_exp4(_mm256_extractf128_ps(x, 1)), nf_exp4(_mm256_castps256_ps128(x)));
    return _mm256_andnot_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-0x1.9fe368p6f), _CMP_LT_OQ), y);
}
