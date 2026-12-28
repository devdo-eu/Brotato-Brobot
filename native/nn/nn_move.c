/* C kernel of the ml move model, based on ml/mlk.c: the same computation as mlmodel.forward with int8 weights in the
 * layer matrices (per-column scale as in mlmodel.save int8), activations quantized dynamically per row: 15 bits by
 * default (int16, scale amax/16383; KL vs fp32 about 0.0003 on the u106 model), mlk_abits(8) gives int8 (amax/127,
 * KL about 0.004). Embeddings, pi and v in float without quantization (.nn files from nn_move.py), LayerNorm and
 * softmax in float.
 * Differences from ml/mlk.c:
 *  - int8 products selected at run time: AVX-VNNI (vpdpbusd, activations u8 = q + 128, correction 128 * weight row
 *    sum), without it AVX2 (weights and activations in int16, vpmaddwd, exact), without AVX2 a scalar loop; the
 *    integer result is the same on every path, so are the logits (apart from float summation order outside products);
 *  - 4 tokens per weight row (a weight row is loaded once per 4 tokens);
 *  - float math outside products in an AVX2+FMA copy (CPU with AVX2) and a base copy;
 * Faster version (bit for bit with the previous one on a dump of 17 014 decisions, VNNI, AVX2 and scalar paths): VNNI
 * products with 15-bit activations and 8 outputs in lanes (mm_vnni16x, no horizontal sums) and q.k for 8 keys in lanes
 * (qk8) in the AVX2+FMA copy; forward 3.5 -> about 2.6-2.8 ms on 1 core.
 *  - in the last layer attention, o and MLP only for token 0 (the player), since the output takes x[0]; k and v from
 *    all tokens.
 * Faster again (23.12.2026, logits bit for bit with the previous version on 39 595 recorded decisions, VNNI,
 * AVX2 and scalar paths, .so and the .dll under Wine): activation quantization in AVX2 (quant16_avx2), the m2 product
 * without the +16384 offset with zero blocks skipped (mm_vnni16r; 88% of m2 input activations are zero after ReLU),
 * the AVX2 path with 8 outputs in lanes (mm_avx2x) and zero pairs skipped in m2, q of the last layer only for token 0.
 * Forward on 1 core (i9-13900K, WSL): move_rl VNNI 1.38 -> about 1.1 ms, AVX2 1.70 -> about 1.2 ms.
 * Measurement (u106 d256 L4, i9-13900K, 1 core, 2479 states): numpy fp32 median 6.45 ms, p99 16.8;
 * abits 15 VNNI 3.57 / 11.5 ms, AVX2 3.71 / 11.4 ms (KL vs fp32 0.00032, argmax 99.4%); abits 8 VNNI 2.44 / 10.0 ms
 * (KL 0.0047, argmax 98.4%). ml/mlk.c median 12 ms.
 * Weights are passed by the caller (ctypes) as pointers and must stay alive; matrices transposed [N][K]. One thread
 * unless mlk_threads says otherwise (nn_fast_threads.h).
 * arm64 (24.12.2026): NEON products (vmlal_lane_s16, with FEAT_DotProd sdot) and quantization, the integer sums of
 * mm_scalar16, so the logits are bit for bit those of the scalar path of the same build when the build does not fuse
 * multiply-adds (clang, or -ffp-contract=off as in build_nn_mac.sh; gcc's default -ffp-contract=fast changes the last
 * bits of path 1).
 * Nets with 8-bit activations (24.12.2026): a version 3 .nn file with flag bit 0 (or the packed
 * MLK3 file with the flag) sets the 8-bit mode on load. On x86 the 8-bit products have 8 outputs in lanes (mm_v8 on
 * AVX-VNNI, mm_m8 on AVX2 for weights checked on load as |w| <= 7, else mm_avx2x on q widened to int16), quantization
 * in AVX2 (quant8_avx2) and q of the last layer only for token 0; the logits and V are bit for bit those of the
 * previous 8-bit kernels (mm_vnni / mm_avx2 with mlk_abits(8)) on every path. arm64 and the scalar path
 * keep the previous 8-bit code (quant, mm_scalar).
 * Build: build_nn.sh (Linux .so and Windows .dll with mingw), build_nn_mac.sh (macOS). */
/* x86-64: the AVX2 / AVX-VNNI paths; arm64 (Apple Silicon, Linux aarch64): the NEON paths (NN_ARM); other CPUs build
 * only the scalar path. */
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#define NN_X86 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define NN_ARM 1
/* sdot for mm_neon_dp only: the compiler target already has it (Apple clang for arm64 macOS targets apple-m1 by
 * default), otherwise a function target attribute; the path is selected at run time (detect) */
#if defined(__ARM_FEATURE_DOTPROD)
#define NN_DOTPROD
#elif defined(__clang__)
#define NN_DOTPROD __attribute__((target("dotprod")))
#else
#define NN_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

#define MAXL 8
#define MAXN 4096

typedef struct {
    int d, L, H, F, n_cat, n_typ;
    const float *inp, *cat, *typ, *pi; /* inp [F][d], cat [n_cat][d], typ [n_typ][d], pi [d][9] (float) */
    const int8_t *wq[MAXL][4];         /* qkv [3d][d], o [d][d], m1 [4d][d], m2 [d][4d] (transposed) */
    const float *ws[MAXL][4];          /* output scales */
    int32_t *wsum[MAXL][4];            /* row sum of WT[j] (VNNI path correction) */
    int16_t *w16[MAXL][4];             /* WT widened to int16 (AVX2 path, built on first use) */
    int8_t *wi[MAXL][4];               /* WT interleaved [N/8][K/4][8][4] (VNNI path, 8 outputs in lanes) */
    int16_t *wi16[MAXL][4];            /* WT int16 interleaved [N/8][K/2][8][2] (AVX2 path, 8 outputs in lanes) */
    const void *wg[MAXL];              /* m2 weights in the layout of the sparse tiles (nn_fast.h) */
    void *wgraw[MAXL];                 /* its allocation */
    int wgo[MAXL];                     /* its layout code, see wgr */
    signed char wmx[MAXL][4];          /* max |w| of the matrix (127 for -128); -1 not checked yet */
    const float *g1[MAXL], *b1[MAXL], *g2[MAXL], *b2[MAXL], *gf, *bf;
    const float *v;                    /* value head [d] (version 2 .nn file), NULL without it */
    int full;                          /* first layers computed for all tokens, later ones only for token 0 (version 4), else L - 1 */
} Model;

static Model M;
/* section timers of the forward in TSC cycles, only in test builds with -DNN_PROF (mlk_prof, read by tern_run --prof) */
enum { T_EMB, T_LN, T_QUANT, T_KT, T_QK, T_SOFT, T_VSUM, T_HEAD, T_MM, T_N = T_MM + 4 }; /* T_MM + m: products of qkv, o, m1, m2 */
#if defined(NN_PROF) && defined(NN_X86)
static uint64_t tp_all[T_N], tp_last;
#define TP0() (tp_last = __rdtsc())
#define TP(k) do { uint64_t t_ = __rdtsc(); tp_all[k] += t_ - tp_last; tp_last = t_; } while (0)
API uint64_t *mlk_prof(void) { return tp_all; }
API int mlk_prof_n(void) { return T_N; }
#else
#define TP0() ((void)0)
#define TP(k) ((void)0)
#endif

/* 64-byte aligned buffers: a 32-byte load at an odd 16-byte offset (plain malloc) crosses a cache line every second time */
static void *al64(size_t n) {
    uint8_t *r = malloc(n + 64 + sizeof(void *));
    if (!r) return NULL;
    uint8_t *a = (uint8_t *)(((uintptr_t)r + sizeof(void *) + 63) & ~(uintptr_t)63);
    memcpy(a - sizeof(void *), &r, sizeof(void *));
    return a;
}
static void al64_free(void *a) {
    void *r;
    if (!a) return;
    memcpy(&r, (uint8_t *)a - sizeof(void *), sizeof(void *));
    free(r);
}

static float *bx, *bh, *bh2, *ba, *bkt; /* bkt: attention keys transposed [d][n rounded up to 8] */
static int8_t *bq;   /* int8 activations (abits 8); with abits 15 the high byte (a + 16384) >> 8 for VNNI */
static uint8_t *blo; /* with abits 15 the low byte (a + 16384) & 255 for VNNI */
static int16_t *bq16;
static uint16_t *bkl; /* non-zero k blocks per token group (nz_lists) */
static int *bkn;
static int abits = 15; /* activation bits: 15 (int16, default) or 8 (int8, the first version) */
static float bsa[MAXN];
static int cap_n = 0, cap_d = 0; /* activation buffers for cap_n tokens at width cap_d */
static int path = -1; /* see mlk_path; -1 not selected yet */
static int evex;      /* path 2 with the EVEX encoding: AVX512_VNNI + AVX512VL without AVX-VNNI (Zen 4, Ice Lake .. Rocket Lake) */

/* x86-64 features from cpuid (gcc, clang and mingw; clang rejects __builtin_cpu_supports("avxvnni")): AVX2 with
 * FMA (forward_v3 has the avx2,fma target) and the YMM state enabled by the OS (OSXSAVE, XCR0 bits 1 and 2), AVX-VNNI
 * on top for path 2 */
static int detect(void) {
#ifdef NN_X86
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    int fma = (c >> 12) & 1, osx = (c >> 27) & 1, avx = (c >> 28) & 1;
    if (!osx || !avx) return 0;
    unsigned xlo, xhi;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    (void)xhi;
    if ((xlo & 6) != 6) return 0;
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    __cpuid_count(7, 0, a, b, c, d);
    int avx2 = (b >> 5) & 1;
    if (!avx2 || !fma) return 0;
    /* AVX512F (EBX bit 16), AVX512VL (EBX bit 31), AVX512_VNNI (ECX bit 11), opmask and ZMM state enabled by the OS
     * (XCR0 bits 5-7): vpdpbusd with the EVEX encoding on 256-bit registers */
    int ev = (xlo & 0xe6) == 0xe6 && (b >> 16 & 1) && (b >> 31 & 1) && (c >> 11 & 1);
    evex = ev;
    if (a < 1) return ev ? 2 : 1; /* a: highest subleaf of leaf 7, AVX-VNNI is in subleaf 1 */
    __cpuid_count(7, 1, a, b, c, d);
    if (a >> 4 & 1) evex = 0;     /* AVX-VNNI: CPUID.(7,1):EAX bit 4, preferred (the older products use only it) */
    return (a >> 4 & 1) || ev ? 2 : 1;
#elif defined(NN_ARM)
    /* NEON is part of arm64; 2 with the sdot instructions (FEAT_DotProd: every Apple M chip, most cores since
     * Cortex-A55/A76), otherwise 1 (vmlal) */
    int dp = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    dp = 1; /* the build target has sdot (Apple clang for arm64 macOS: apple-m1), no run-time check needed */
#elif defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, NULL, 0) == 0) dp = v != 0;
#elif defined(__linux__)
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
    dp = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
    return dp ? 2 : 1;
#else
    return 0;
#endif
}

/* product path: 2 VNNI, 1 AVX2, 0 scalar on x86-64; 2 NEON sdot, 1 NEON, 0 scalar on arm64 */
API int mlk_path(void) {
    if (path < 0) path = detect();
    return path;
}

/* activation bits: 8 (int8, KL about 0.004 vs fp32 on u106) or 15 (int16, KL about 0.0003); any other value only reads */
API int mlk_abits(int b) {
    if (b == 8 || b == 15) abits = b;
    return abits;
}

/* force a path (tests, timing); -1 = automatic selection; a path the CPU lacks cannot be forced */
API int mlk_force(int p) {
    int best = detect();
    path = (p < 0 || p > best) ? best : p;
    return path;
}

API void mlk_set(int d, int L, int H, int F, int n_cat, int n_typ, const float *inp, const float *cat,
                 const float *typ, const float *pi, const float *gf, const float *bf) {
    M.d = d; M.L = L; M.H = H; M.F = F; M.n_cat = n_cat; M.n_typ = n_typ;
    M.inp = inp; M.cat = cat; M.typ = typ; M.pi = pi; M.gf = gf; M.bf = bf; M.v = NULL;
    M.full = L - 1;
}

API void mlk_set_layer(int l, const int8_t *qkv, const float *sqkv, const int8_t *o, const float *so,
                       const int8_t *m1, const float *sm1, const int8_t *m2, const float *sm2, const float *g1,
                       const float *b1, const float *g2, const float *b2) {
    M.wq[l][0] = qkv; M.ws[l][0] = sqkv; M.wq[l][1] = o; M.ws[l][1] = so;
    M.wq[l][2] = m1; M.ws[l][2] = sm1; M.wq[l][3] = m2; M.ws[l][3] = sm2;
    M.g1[l] = g1; M.b1[l] = b1; M.g2[l] = g2; M.b2[l] = b2;
    free(M.wgraw[l]);
    M.wgraw[l] = NULL; M.wg[l] = NULL;
    int d = M.d, Ns[4] = {3 * d, d, 4 * d, d}, Ks[4] = {d, d, d, 4 * d};
    for (int m = 0; m < 4; m++) {
        free(M.w16[l][m]);
        M.w16[l][m] = NULL;
        al64_free(M.wi[l][m]);
        al64_free(M.wi16[l][m]);
        M.wi16[l][m] = NULL;
        M.wmx[l][m] = -1;
        M.wi[l][m] = NULL;
        free(M.wsum[l][m]);
        M.wsum[l][m] = malloc(sizeof(int32_t) * Ns[m]);
        for (int j = 0; j < Ns[m]; j++) {
            int32_t s = 0;
            for (int k = 0; k < Ks[m]; k++) s += M.wq[l][m][(size_t)j * Ks[m] + k];
            M.wsum[l][m][j] = s;
        }
    }
}

/* Weights from a .nn file (nn_tool.py export) passed as an in-memory buffer; the kernel makes a copy, so the caller
 * may free the buffer.
 * Layout (little endian): "MLK2", int32 version (1 or 2), d, L, H, F, n_cat, n_typ; then arrays, each at an
 * offset aligned to 64 B: inp f32 [F][d], cat f32 [n_cat][d], typ f32 [n_typ][d], pi f32 [d][9], gf f32 [d],
 * bf f32 [d], in version 2 the value head v f32 [d],
 * for each layer: qkv i8 [3d][d], s f32 [3d], o i8 [d][d], s f32 [d], m1 i8 [4d][d], s f32 [4d], m2 i8 [d][4d],
 * s f32 [d], g1, b1, g2, b2 f32 [d] (matrices transposed as in mlk_set_layer).
 * Version 3 (24.12.2026): version 2 plus int32 flags at offset 32 (the first array still starts at 64, so the arrays
 * are laid out as in version 2); flag bit 0: the net uses 8-bit activations (as mlk_abits(8)), other bits must be 0.
 * Loading a version 3 file sets the activation bits from the flag; a version 1 or 2 file loaded after it goes back to
 * 15 bits (otherwise versions 1 and 2 leave mlk_abits as it was, as before).
 * Version 4 (28.12.2026): version 3 plus int32 full at offset 36, 0..L-1: layers l >= full compute q, o and the MLP only for
 * token 0 (the player); k and v still come from all tokens, tokens 1.. stay as layer full - 1 left them. Versions 1-3 have
 * full = L - 1 (only the last layer, whose other tokens nobody reads), so a version 4 file with L - 1 gives their logits.
 * "MLK3": the packed weight file for nets with few weight levels, expanded here to the version 2
 * (MLK3 version 1), version 3 (MLK3 versions 2 and 3, flags in byte 37) or version 4 (MLK3 version 4) layout and loaded as
 * such; see mlk3_expand.
 * Returns 0, -1 bad header, -2 bad version or dimensions, -3 bad size, -4 out of memory, -5 unknown flags or packed
 * format codes. */
static uint8_t *wbuf;
static int abits_file; /* the activation bits came from a version 3 or 4 file */

static int64_t mlk3_expand(const uint8_t *b, size_t size, uint8_t *out, size_t cap);

API int mlk_load_mem(const void *buf, size_t size) {
    const uint8_t *b = (const uint8_t *)buf;
    if (size >= 4 && memcmp(b, "MLK3", 4) == 0) {
        int64_t n = mlk3_expand(b, size, NULL, 0);
        if (n < 0) return (int)n;
        uint8_t *e = malloc((size_t)n);
        if (!e) return -4;
        int64_t r = mlk3_expand(b, size, e, (size_t)n);
        int rc = r < 0 ? (int)r : mlk_load_mem(e, (size_t)n);
        free(e);
        return rc;
    }
    if (size < 32 || memcmp(b, "MLK2", 4) != 0) return -1;
    int32_t h[7];
    memcpy(h, b + 4, sizeof h);
    int d = h[1], L = h[2], H = h[3], F = h[4], nc = h[5], nt = h[6];
    int ver = h[0];
    if (ver < 1 || ver > 4 || d <= 0 || d > 1024 || d % 32 != 0 || L <= 0 || L > MAXL || H <= 0 ||
        d % H != 0 || F <= 0 || nc <= 0 || nt <= 0)
        return -2;
    int32_t flags = 0, full = L - 1;
    if (ver >= 3) {
        if (size < 40) return -3;
        memcpy(&flags, b + 32, 4);
        if (flags & ~1) return -5;
        if (ver == 4) memcpy(&full, b + 36, 4);
        if (full < 0 || full > L - 1) return -2;
    }
    size_t off = ver == 4 ? 40 : ver == 3 ? 36 : 32, sz[7 + MAXL * 12];
    int na = 0;
    sz[na++] = 4 * (size_t)F * d; sz[na++] = 4 * (size_t)nc * d; sz[na++] = 4 * (size_t)nt * d;
    sz[na++] = 4 * (size_t)d * 9; sz[na++] = 4 * (size_t)d; sz[na++] = 4 * (size_t)d;
    if (ver >= 2) sz[na++] = 4 * (size_t)d; /* v */
    for (int l = 0; l < L; l++) {
        size_t N[4] = {3 * (size_t)d, (size_t)d, 4 * (size_t)d, (size_t)d}, K[4] = {(size_t)d, (size_t)d, (size_t)d, 4 * (size_t)d};
        for (int m = 0; m < 4; m++) { sz[na++] = N[m] * K[m]; sz[na++] = 4 * N[m]; }
        for (int m = 0; m < 4; m++) sz[na++] = 4 * (size_t)d;
    }
    size_t at[7 + MAXL * 12];
    for (int i = 0; i < na; i++) {
        off = (off + 63) & ~(size_t)63;
        at[i] = off;
        off += sz[i];
    }
    if (off != size) return -3;
    uint8_t *w = malloc(size + 64);
    if (!w) return -4;
    uint8_t *a = (uint8_t *)(((uintptr_t)w + 63) & ~(uintptr_t)63); /* file offsets aligned to 64, here too */
    memcpy(a, b, size);
    for (int l = 0; l < MAXL; l++) for (int m = 0; m < 4; m++) { free(M.w16[l][m]); M.w16[l][m] = NULL; al64_free(M.wi[l][m]); M.wi[l][m] = NULL; al64_free(M.wi16[l][m]); M.wi16[l][m] = NULL; }
    for (int l = 0; l < MAXL; l++) { free(M.wgraw[l]); M.wgraw[l] = NULL; M.wg[l] = NULL; }
    free(wbuf);
    wbuf = w;
    int i = 0;
#define F32(k) ((const float *)(a + at[k]))
    mlk_set(d, L, H, F, nc, nt, F32(0), F32(1), F32(2), F32(3), F32(4), F32(5));
    M.full = full;
    i = 6;
    if (ver >= 2) M.v = F32(i++);
    for (int l = 0; l < L; l++, i += 12)
        mlk_set_layer(l, (const int8_t *)(a + at[i]), F32(i + 1), (const int8_t *)(a + at[i + 2]), F32(i + 3),
                      (const int8_t *)(a + at[i + 4]), F32(i + 5), (const int8_t *)(a + at[i + 6]), F32(i + 7),
                      F32(i + 8), F32(i + 9), F32(i + 10), F32(i + 11));
#undef F32
    if (ver >= 3) {
        abits = flags & 1 ? 8 : 15;
        abits_file = 1;
    } else if (abits_file) {
        abits = 15;
        abits_file = 0;
    }
    return 0;
}

/* MLK3, the packed weight file: "MLK3", int32 version
 * (1, 2 with flags, 3 with a packing per matrix), d, L, H, F, n_cat, n_typ, then 8 bytes: et (format of cat and
 * typ), em (inp, pi, v), wp (layer weights: 0 int8, 1 B bits, 2 base 3), wb (B), keep (1: typ stores only listed
 * rows), flags (versions 2 and 3: bit 0 = 8-bit activations; version 1: 0), 0, 0. Version 3 (mixed nets,
 * e.g. layer 0 in 4 bits and the other layers -1/0/1) has wp = wb = 0 in the header and
 * after it 8 L bytes, a pair (wp, wb) for each layer and matrix (qkv, o, m1, m2), with the pairs allowed in the
 * header of versions 1 and 2. Version 4 is version 3 with full (as in MLK2 version 4) in byte 38. Then without padding, in the order of the MLK2 arrays (with v):
 *  - embeddings: f32 (0) raw; f16 (1) IEEE half; i8 (2) int8 values, then fp32 scales: one per row, for pi one per
 *    column (9), for v one; value = (float)q * scale (code 3, fp8, is not used in nets and gives -5);
 *    typ with keep = 1: uint16 count, uint16 row numbers, then those rows; the other rows are 0;
 *  - layer matrices: int8 (wb 8), or B = wb bits per weight, wb 2 or 4 (little-endian bit stream, value = u - qmax,
 *    qmax = 2^(B-1) - 1, u > 2 qmax gives -5), or base 3 (wb 2; 5 weights per byte, digit j = byte / 3^j % 3,
 *    value = digit - 1), then the fp32 output scales;
 *  - LayerNorm and gf, bf: fp32.
 * Output: the MLK2 version 2 (MLK3 version 1), version 3 (MLK3 versions 2 and 3) or version 4 bytes (MLK3 version 4); the arrays
 * from byte 64 are those of the MLK2 version 2 file of the same net. With out = NULL
 * only checks the input and returns the size; returns the size or the mlk_load_mem error code. */
static float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { /* subnormal: normalise */
            int k = -1;
            do { k++; m <<= 1; } while (!(m & 1024));
            u = s | ((uint32_t)(127 - 15 - k) << 23) | ((m & 1023) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int64_t mlk3_expand(const uint8_t *b, size_t size, uint8_t *out, size_t cap) {
    if (size < 40 || memcmp(b, "MLK3", 4) != 0) return -1;
    int32_t h[7];
    memcpy(h, b + 4, sizeof h);
    int ver = h[0], d = h[1], L = h[2], H = h[3], F = h[4], nc = h[5], nt = h[6];
    if (ver < 1 || ver > 4 || d <= 0 || d > 1024 || d % 32 != 0 || L <= 0 || L > MAXL || H <= 0 || d % H != 0 ||
        F <= 0 || nc <= 0 || nt <= 0 || nt > 65535)
        return -2;
    int et = b[32], em = b[33], wp = b[34], wb = b[35], keep = b[36], flags = b[37], full = ver == 4 ? b[38] : L - 1;
    /* allowed wb: 8 for int8, 2 or 4 for bits, 2 for base 3 (so no shift by a bad wb below) */
#define BAD_PACK(p, w) ((p) > 2 || ((p) == 0 && (w) != 8) || ((p) == 1 && (w) != 2 && (w) != 4) || ((p) == 2 && (w) != 2))
    if (et > 2 || em > 2 || (ver < 3 && BAD_PACK(wp, wb)) || (ver >= 3 && (wp || wb)) ||
        keep > 1 || (ver < 4 && b[38]) || b[39] ||
        (ver == 1 && flags) || (flags & ~1))
        return -5;
    if (full > L - 1) return -2;
    /* packing per matrix: from the header (versions 1, 2) or from the table after it (versions 3, 4) */
    uint8_t pk[MAXL][4][2];
    size_t off = 40;
    if (ver >= 3) {
        if (size - off < 8 * (size_t)L) return -3;
        for (int l = 0; l < L; l++)
            for (int m = 0; m < 4; m++) {
                pk[l][m][0] = b[off + 8 * l + 2 * m];
                pk[l][m][1] = b[off + 8 * l + 2 * m + 1];
                if (BAD_PACK(pk[l][m][0], pk[l][m][1])) return -5;
            }
        off += 8 * (size_t)L;
    } else
        for (int l = 0; l < L; l++)
            for (int m = 0; m < 4; m++) { pk[l][m][0] = (uint8_t)wp; pk[l][m][1] = (uint8_t)wb; }
#undef BAD_PACK
    /* output layout (as mlk_load_mem) */
    size_t n_arr = 7 + (size_t)L * 12, osz[7 + MAXL * 12], oat[7 + MAXL * 12], o = ver == 4 ? 40 : ver >= 2 ? 36 : 32;
    {
        size_t k = 0;
        osz[k++] = 4 * (size_t)F * d; osz[k++] = 4 * (size_t)nc * d; osz[k++] = 4 * (size_t)nt * d;
        osz[k++] = 4 * (size_t)d * 9; osz[k++] = 4 * (size_t)d; osz[k++] = 4 * (size_t)d; osz[k++] = 4 * (size_t)d;
        for (int l = 0; l < L; l++) {
            size_t N[4] = {3 * (size_t)d, (size_t)d, 4 * (size_t)d, (size_t)d}, K[4] = {(size_t)d, (size_t)d, (size_t)d, 4 * (size_t)d};
            for (int m = 0; m < 4; m++) { osz[k++] = N[m] * K[m]; osz[k++] = 4 * N[m]; }
            for (int m = 0; m < 4; m++) osz[k++] = 4 * (size_t)d;
        }
        for (k = 0; k < n_arr; k++) { o = (o + 63) & ~(size_t)63; oat[k] = o; o += osz[k]; }
    }
    if (out) {
        if (cap < o) return -4;
        memset(out, 0, o);
        memcpy(out, "MLK2", 4);
        int32_t oh[9] = {ver == 4 ? 4 : ver >= 2 ? 3 : 2, d, L, H, F, nc, nt, flags, full};
        memcpy(out + 4, oh, ver == 4 ? 36 : ver >= 2 ? 32 : 28);
    }
#define NEED(k) do { if ((k) > size - off) return -3; } while (0)
    for (size_t k = 0; k < n_arr; k++) {
        float *of = out ? (float *)(out + oat[k]) : NULL;
        size_t li = k >= 7 ? (k - 7) % 12 : 0;
        int is_q = k >= 7 && li < 8 && li % 2 == 0, is_s = k >= 7 && li < 8 && li % 2 == 1;
        if (k <= 3 || k == 6) { /* inp, cat, typ, pi, v: embeddings */
            int fmt = (k == 1 || k == 2) ? et : em;
            size_t rows = k == 0 ? (size_t)F : k == 1 ? (size_t)nc : k == 2 ? (size_t)nt : k == 3 ? (size_t)d : 1;
            size_t cols = k == 3 ? 9 : (size_t)d;
            const uint16_t *idx = NULL;
            uint16_t cnt = 0;
            size_t ir = rows;
            if (k == 2 && keep) {
                NEED(2);
                memcpy(&cnt, b + off, 2);
                off += 2;
                NEED(2 * (size_t)cnt);
                idx = (const uint16_t *)(b + off); /* read through memcpy below */
                for (size_t r = 0; r < cnt; r++) {
                    uint16_t v;
                    memcpy(&v, b + off + 2 * r, 2);
                    if (v >= nt) return -5;
                }
                off += 2 * (size_t)cnt;
                ir = cnt;
            }
            size_t n = ir * cols, esz = fmt == 0 ? 4 : fmt == 1 ? 2 : 1; /* fmt 2: i8 */
            size_t ns = fmt == 2 ? (k == 3 ? 9 : k == 6 ? 1 : ir) : 0;
            NEED(n * esz + 4 * ns);
            if (of) {
                const uint8_t *q = b + off, *sc = b + off + n * esz;
                for (size_t r = 0; r < ir; r++) {
                    size_t orow = r;
                    if (idx) { uint16_t v; memcpy(&v, (const uint8_t *)idx + 2 * r, 2); orow = v; }
                    for (size_t c = 0; c < cols; c++) {
                        size_t t = r * cols + c;
                        float v;
                        if (fmt == 0) memcpy(&v, q + 4 * t, 4);
                        else if (fmt == 1) { uint16_t hh; memcpy(&hh, q + 2 * t, 2); v = half_to_float(hh); }
                        else {
                            float s;
                            memcpy(&s, sc + 4 * (k == 3 ? c : k == 6 ? 0 : r), 4);
                            v = (float)(int8_t)q[t] * s;
                        }
                        of[orow * cols + c] = v;
                    }
                }
            }
            off += n * esz + 4 * ns;
        } else if (is_q) { /* layer matrix with its output scales (next array) */
            int mp = pk[(k - 7) / 12][li / 2][0], mb = pk[(k - 7) / 12][li / 2][1];
            size_t n = osz[k], N = osz[k + 1] / 4, nb = mp == 0 ? n : mp == 1 ? (n * (size_t)mb + 7) / 8 : (n + 4) / 5;
            NEED(nb + 4 * N);
            if (out) {
                int8_t *ow = (int8_t *)(out + oat[k]);
                const uint8_t *q = b + off;
                int qmax = mp == 1 ? (1 << (mb - 1)) - 1 : 0; /* mb 2 or 4 here */
                for (size_t t = 0; t < n; t++) {
                    int v;
                    if (mp == 0) v = (int8_t)q[t];
                    else if (mp == 1) {
                        unsigned u = 0;
                        for (int i = 0; i < mb; i++) {
                            size_t bit = t * (size_t)mb + i;
                            u |= (unsigned)((q[bit >> 3] >> (bit & 7)) & 1) << i;
                        }
                        if (u > 2u * (unsigned)qmax) return -5; /* code outside -qmax..qmax (e.g. 3 with 2 bits) */
                        v = (int)u - qmax;
                    } else {
                        unsigned by = q[t / 5];
                        for (size_t j = t % 5; j > 0; j--) by /= 3;
                        v = (int)(by % 3) - 1;
                    }
                    ow[t] = (int8_t)v;
                }
                memcpy(out + oat[k + 1], b + off + nb, 4 * N);
            }
            off += nb + 4 * N;
        } else if (is_s) {
            continue; /* read with its matrix */
        } else { /* gf, bf, LayerNorm: fp32 */
            NEED(osz[k]);
            if (out) memcpy(out + oat[k], b + off, osz[k]);
            off += osz[k];
        }
    }
#undef NEED
    if (off != size) return -3;
    return (int64_t)o;
}

/* expanded .nn bytes of an MLK3 file (tests, tools): returns the size (out = NULL: only the size) or an error code.
 * With out = NULL the header and sizes are checked, the weight codes only while expanding: a file with a bit code
 * outside -qmax..qmax gets a size first and -5 from the call with out (mlk_load_mem makes both calls). */
API int64_t mlk_expand(const void *buf, size_t size, void *out, size_t cap) {
    return mlk3_expand((const uint8_t *)buf, size, (uint8_t *)out, cap);
}

/* dimensions of the loaded model: out[0..5] = d, L, H, F, n_cat, n_typ */
API void mlk_dims(int32_t *out) {
    out[0] = M.d; out[1] = M.L; out[2] = M.H; out[3] = M.F; out[4] = M.n_cat; out[5] = M.n_typ;
}

/* first layers of the loaded model computed for all tokens (L - 1 without a version 4 file) */
API int mlk_full(void) {
    return M.full;
}

static void nf_alloc(int n, int d);

static void ensure(int n) {
    /* d of the current model: after a wider model is loaded in the same process (e.g. the zone net of RLMove.ZONE_W)
     * buffers sized for the old d would be too small */
    if (n <= cap_n && M.d <= cap_d) return;
    if (n < cap_n) n = cap_n;
    int d = M.d;
    al64_free(bx); al64_free(bh); al64_free(bh2); al64_free(ba); al64_free(bq); al64_free(blo); al64_free(bq16);
    al64_free(bkt); al64_free(bkl); free(bkn);
    bx = al64(sizeof(float) * n * d);
    bh = al64(sizeof(float) * n * 4 * d);
    bh2 = al64(sizeof(float) * n * 4 * d);
    ba = al64(sizeof(float) * n * n);
    bq = al64((size_t)n * 4 * d);
    blo = al64((size_t)n * 4 * d);
    bq16 = al64(sizeof(int16_t) * (size_t)n * 4 * d);
    bkt = al64(sizeof(float) * (size_t)d * ((n + 7) & ~7));
    bkl = al64(sizeof(uint16_t) * ((size_t)n * 2 * d + 8)); /* at most 2d blocks per group or token (m2, pairs of k); lists are written 8 at a time */
    bkn = malloc(sizeof(int) * (size_t)n);
    nf_alloc(n, d);
    cap_n = n; cap_d = d;
}

static inline __attribute__((always_inline)) void ln(const float *x, float *y, int n, int d, const float *g, const float *b) {
    for (int i = 0; i < n; i++) {
        const float *r = x + i * d;
        float m = 0, v = 0;
        for (int k = 0; k < d; k++) m += r[k];
        m /= d;
        for (int k = 0; k < d; k++) v += (r[k] - m) * (r[k] - m);
        float s = 1.0f / sqrtf(v / d + 1e-5f);
        for (int k = 0; k < d; k++) y[i * d + k] = (r[k] - m) * s * g[k] + b[k];
    }
}

/* activations: int8 per row (q in -127..127), scale to bsa */
static inline __attribute__((always_inline)) void quant(const float *x, int n, int K) {
    for (int i = 0; i < n; i++) {
        const float *r = x + i * K;
        float amax = 0;
        for (int k = 0; k < K; k++) { float a = fabsf(r[k]); if (a > amax) amax = a; }
        float sa = amax > 0 ? amax / 127.0f : 1.0f, inv = 1.0f / sa;
        int8_t *q = bq + (size_t)i * K;
        for (int k = 0; k < K; k++) q[k] = (int8_t)lrintf(r[k] * inv);
        bsa[i] = sa;
    }
}

/* int16 activations per row into bq16, |q| <= qmax: 16383 (15 bits), less for K > 1024 so that the sum of K
 * products qmax * 127 fits in int32 on the AVX2 path */
static inline __attribute__((always_inline)) void quant16(const float *x, int n, int K) {
    float qmax = K <= 1024 ? 16383.0f : (float)(2147483647LL / (127LL * K));
    for (int i = 0; i < n; i++) {
        const float *r = x + i * K;
        float amax = 0;
        for (int k = 0; k < K; k++) { float a = fabsf(r[k]); if (a > amax) amax = a; }
        float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
        int16_t *q = bq16 + (size_t)i * K;
        for (int k = 0; k < K; k++) q[k] = (int16_t)lrintf(r[k] * inv);
        bsa[i] = sa;
    }
}

/* row i of quant16 (the same code): for the rows quant16_avx2 leaves to scalar code */
static __attribute__((noinline)) void quant16_row(const float *r, int K, int i) {
    float qmax = K <= 1024 ? 16383.0f : (float)(2147483647LL / (127LL * K));
    float amax = 0;
    for (int k = 0; k < K; k++) { float a = fabsf(r[k]); if (a > amax) amax = a; }
    float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
    int16_t *q = bq16 + (size_t)i * K;
    for (int k = 0; k < K; k++) q[k] = (int16_t)lrintf(r[k] * inv);
    bsa[i] = sa;
}

/* quant16 in AVX2 (CPU with AVX2, K a multiple of 16): the same numbers as quant16. amax with vmaxps on |x| (max is
 * exact, so the order does not matter), the scale in scalar code as in quant16, rounding with vcvtps2dq (round to
 * nearest even, like lrintf in the default rounding mode); for a finite row with sa >= FLT_MIN every |x * inv| <= qmax,
 * so the int16 pack does not saturate. A row with a NaN, an infinity or sa < FLT_MIN (inv infinite or huge) goes to
 * quant16_row: there vcvtps2dq and the pack give -32768 where (int16_t)lrintf gives 0 */
#ifdef NN_X86
__attribute__((target("avx2"), noinline)) static void quant16_avx2(const float *x, int n, int K) {
    float qmax = K <= 1024 ? 16383.0f : (float)(2147483647LL / (127LL * K));
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int i = 0; i < n; i++) {
        const float *r = x + (size_t)i * K;
        __m256 m = _mm256_setzero_ps(), un = m;
        for (int k = 0; k < K; k += 8) {
            __m256 v = _mm256_loadu_ps(r + k);
            un = _mm256_or_ps(un, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            m = _mm256_max_ps(_mm256_and_ps(v, absm), m);
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        float amax = _mm_cvtss_f32(h);
        float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
        if (_mm256_movemask_ps(un) || !(amax <= FLT_MAX) || sa < FLT_MIN) {
            quant16_row(r, K, i);
            continue;
        }
        __m256 iv = _mm256_set1_ps(inv);
        int16_t *q = bq16 + (size_t)i * K;
        for (int k = 0; k < K; k += 16) {
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k), iv));
            __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k + 8), iv));
            _mm256_storeu_si256((__m256i *)(q + k), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8));
        }
        bsa[i] = sa;
    }
}
#else
#define quant16_avx2(...) abort()
#endif

static inline __attribute__((always_inline)) void put(float *out, int N, int i, int j, int64_t acc, float sj, int add) {
    float v = (float)acc * bsa[i] * sj;
    float *o = out + (size_t)i * N + j;
    *o = add ? *o + v : v;
}

#ifdef NN_X86
__attribute__((target("avx2"))) static inline int32_t hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
#endif

/* VNNI: u8 (q + 128) x s8, int32 accumulation; K a multiple of 32 */
#ifdef NN_X86
__attribute__((target("avx2,avxvnni"))) static void mm_vnni(int n, int K, const int8_t *WT, const float *s,
                                                            const int32_t *ws, int N, float *out, int add) {
    uint8_t *bu = (uint8_t *)bq;
    for (size_t k = 0; k < (size_t)n * K; k++) bu[k] = (uint8_t)(bq[k] + 128);
    for (int j = 0; j < N; j++) {
        const int8_t *w = WT + (size_t)j * K;
        int32_t corr = 128 * ws[j];
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            const uint8_t *q0 = bu + (size_t)i * K, *q1 = q0 + K, *q2 = q1 + K, *q3 = q2 + K;
            for (int k = 0; k < K; k += 32) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k));
                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_loadu_si256((const __m256i *)(q0 + k)), wv);
                a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_loadu_si256((const __m256i *)(q1 + k)), wv);
                a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_loadu_si256((const __m256i *)(q2 + k)), wv);
                a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_loadu_si256((const __m256i *)(q3 + k)), wv);
            }
            put(out, N, i, j, hsum(a0) - corr, s[j], add);
            put(out, N, i + 1, j, hsum(a1) - corr, s[j], add);
            put(out, N, i + 2, j, hsum(a2) - corr, s[j], add);
            put(out, N, i + 3, j, hsum(a3) - corr, s[j], add);
        }
        for (; i < n; i++) {
            __m256i a0 = _mm256_setzero_si256();
            const uint8_t *q0 = bu + (size_t)i * K;
            for (int k = 0; k < K; k += 32)
                a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_loadu_si256((const __m256i *)(q0 + k)),
                                             _mm256_loadu_si256((const __m256i *)(w + k)));
            put(out, N, i, j, hsum(a0) - corr, s[j], add);
        }
    }
}
#else
/* without x86 code the AVX2 / VNNI paths are never selected (detect() returns 0); the macros keep the call sites compiling */
#define mm_vnni(...) abort()
#endif

/* AVX2: weights and activations in int16 from bq16 (weights widened once), vpmaddwd (a pair of products up to
 * 2 * 16383 * 127, no saturation; the sum over K fits in int32 thanks to qmax from quant16); K a multiple of 16 */
#ifdef NN_X86
__attribute__((target("avx2"))) static void mm_avx2(int n, int K, const int16_t *W16, const float *s, int N,
                                                    float *out, int add) {
    for (int j = 0; j < N; j++) {
        const int16_t *w = W16 + (size_t)j * K;
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            const int16_t *q0 = bq16 + (size_t)i * K, *q1 = q0 + K, *q2 = q1 + K, *q3 = q2 + K;
            for (int k = 0; k < K; k += 16) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(q0 + k)), wv));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(q1 + k)), wv));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(q2 + k)), wv));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(q3 + k)), wv));
            }
            put(out, N, i, j, hsum(a0), s[j], add);
            put(out, N, i + 1, j, hsum(a1), s[j], add);
            put(out, N, i + 2, j, hsum(a2), s[j], add);
            put(out, N, i + 3, j, hsum(a3), s[j], add);
        }
        for (; i < n; i++) {
            __m256i a0 = _mm256_setzero_si256();
            const int16_t *q0 = bq16 + (size_t)i * K;
            for (int k = 0; k < K; k += 16)
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(q0 + k)),
                                                            _mm256_loadu_si256((const __m256i *)(w + k))));
            put(out, N, i, j, hsum(a0), s[j], add);
        }
    }
}
#else
#define mm_avx2(...) abort()
#endif

static const int16_t *w16(int l, int m, int N, int K) {
    if (!M.w16[l][m]) {
        int16_t *w = malloc(sizeof(int16_t) * (size_t)N * K);
        for (size_t k = 0; k < (size_t)N * K; k++) w[k] = M.wq[l][m][k];
        M.w16[l][m] = w;
    }
    return M.w16[l][m];
}

/* VNNI with 15-bit activations: a + 16384 = 256 * hi + lo (hi 0..127, lo 0..255, both u8), two vpdpbusd per 32
 * elements with int8 weights; dot(a, w) = 256 * dot(hi, w) + dot(lo, w) - 16384 * row sum, in int64.
 * Same integer result as mm_avx2 and mm_scalar16. K a multiple of 32 */
#ifdef NN_X86
__attribute__((target("avx2,avxvnni"))) static void mm_vnni16(int n, int K, const int8_t *WT, const float *s,
                                                              const int32_t *ws, int N, float *out, int add) {
    uint8_t *bh8 = (uint8_t *)bq;
    for (size_t k = 0; k < (size_t)n * K; k++) {
        int u = bq16[k] + 16384;
        bh8[k] = (uint8_t)(u >> 8);
        blo[k] = (uint8_t)(u & 255);
    }
    for (int j = 0; j < N; j++) {
        const int8_t *w = WT + (size_t)j * K;
        int64_t corr = 16384LL * ws[j];
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i h0 = _mm256_setzero_si256(), h1 = h0, h2 = h0, h3 = h0, l0 = h0, l1 = h0, l2 = h0, l3 = h0;
            const uint8_t *p0 = bh8 + (size_t)i * K, *p1 = p0 + K, *p2 = p1 + K, *p3 = p2 + K;
            const uint8_t *r0 = blo + (size_t)i * K, *r1 = r0 + K, *r2 = r1 + K, *r3 = r2 + K;
            for (int k = 0; k < K; k += 32) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k));
                h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_loadu_si256((const __m256i *)(p0 + k)), wv);
                l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_loadu_si256((const __m256i *)(r0 + k)), wv);
                h1 = _mm256_dpbusd_avx_epi32(h1, _mm256_loadu_si256((const __m256i *)(p1 + k)), wv);
                l1 = _mm256_dpbusd_avx_epi32(l1, _mm256_loadu_si256((const __m256i *)(r1 + k)), wv);
                h2 = _mm256_dpbusd_avx_epi32(h2, _mm256_loadu_si256((const __m256i *)(p2 + k)), wv);
                l2 = _mm256_dpbusd_avx_epi32(l2, _mm256_loadu_si256((const __m256i *)(r2 + k)), wv);
                h3 = _mm256_dpbusd_avx_epi32(h3, _mm256_loadu_si256((const __m256i *)(p3 + k)), wv);
                l3 = _mm256_dpbusd_avx_epi32(l3, _mm256_loadu_si256((const __m256i *)(r3 + k)), wv);
            }
            put(out, N, i, j, 256LL * hsum(h0) + hsum(l0) - corr, s[j], add);
            put(out, N, i + 1, j, 256LL * hsum(h1) + hsum(l1) - corr, s[j], add);
            put(out, N, i + 2, j, 256LL * hsum(h2) + hsum(l2) - corr, s[j], add);
            put(out, N, i + 3, j, 256LL * hsum(h3) + hsum(l3) - corr, s[j], add);
        }
        for (; i < n; i++) {
            __m256i h0 = _mm256_setzero_si256(), l0 = h0;
            const uint8_t *p0 = bh8 + (size_t)i * K, *r0 = blo + (size_t)i * K;
            for (int k = 0; k < K; k += 32) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k));
                h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_loadu_si256((const __m256i *)(p0 + k)), wv);
                l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_loadu_si256((const __m256i *)(r0 + k)), wv);
            }
            put(out, N, i, j, 256LL * hsum(h0) + hsum(l0) - corr, s[j], add);
        }
    }
}
#else
#define mm_vnni16(...) abort()
#endif

static const int8_t *wil(int l, int m, int N, int K) {
    if (!M.wi[l][m]) {
        int8_t *w = al64((size_t)N * K);
        const int8_t *s = M.wq[l][m];
        for (int jb = 0; jb < N / 8; jb++)
            for (int kb = 0; kb < K / 4; kb++)
                for (int c = 0; c < 8; c++)
                    memcpy(w + (((size_t)jb * (K / 4) + kb) * 8 + c) * 4, s + (size_t)(jb * 8 + c) * K + kb * 4, 4);
        M.wi[l][m] = w;
    }
    return M.wi[l][m];
}

/* VNNI with 15-bit activations, 8 outputs j in 8 lanes: weights WI [N/8][K/4][8][4], activations hi and lo
 * broadcast 4 bytes at a time; no horizontal sums. The integer sum is the same as in mm_vnni16 (exact in any order),
 * computed modulo 2^32: dot(a, w) fits in int32 (|a| <= 16383 with K <= 1024, qmax in quant16 for larger K), so
 * 256 * hi + lo - correction gives the same number as int64 in mm_vnni16. Conversion and scales as put. N and K
 * multiples of 8 and 32 */
#ifdef NN_X86
__attribute__((target("avx2,avxvnni"))) static void mm_vnni16x(int n, int K, const int8_t *WI, const float *s,
                                                                   const int32_t *ws, int N, float *out, int add, int jb0, int jb1) {
    uint8_t *bh8 = (uint8_t *)bq;
    for (size_t k = 0; k < (size_t)n * K; k++) {
        int u = bq16[k] + 16384;
        bh8[k] = (uint8_t)(u >> 8);
        blo[k] = (uint8_t)(u & 255);
    }
    int K4 = K / 4;
    for (int jb = jb0; jb < jb1; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32;
        __m256i corr = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 14);
        __m256 sj = _mm256_loadu_ps(s + jb * 8);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i h0 = _mm256_setzero_si256(), h1 = h0, h2 = h0, h3 = h0, l0 = h0, l1 = h0, l2 = h0, l3 = h0;
            const int32_t *p0 = (const int32_t *)(bh8 + (size_t)i * K), *p1 = p0 + K4, *p2 = p1 + K4, *p3 = p2 + K4;
            const int32_t *r0 = (const int32_t *)(blo + (size_t)i * K), *r1 = r0 + K4, *r2 = r1 + K4, *r3 = r2 + K4;
            for (int kb = 0; kb < K4; kb++) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32));
                h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_set1_epi32(p0[kb]), wv);
                l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_set1_epi32(r0[kb]), wv);
                h1 = _mm256_dpbusd_avx_epi32(h1, _mm256_set1_epi32(p1[kb]), wv);
                l1 = _mm256_dpbusd_avx_epi32(l1, _mm256_set1_epi32(r1[kb]), wv);
                h2 = _mm256_dpbusd_avx_epi32(h2, _mm256_set1_epi32(p2[kb]), wv);
                l2 = _mm256_dpbusd_avx_epi32(l2, _mm256_set1_epi32(r2[kb]), wv);
                h3 = _mm256_dpbusd_avx_epi32(h3, _mm256_set1_epi32(p3[kb]), wv);
                l3 = _mm256_dpbusd_avx_epi32(l3, _mm256_set1_epi32(r3[kb]), wv);
            }
            __m256i hh[4] = {h0, h1, h2, h3}, ll[4] = {l0, l1, l2, l3};
            for (int t = 0; t < 4; t++) {
                __m256i a = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(hh[t], 8), ll[t]), corr);
                __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(bsa[i + t]));
                float *o = out + (size_t)(i + t) * N + jb * 8;
                { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
            }
        }
        for (; i < n; i++) {
            __m256i h0 = _mm256_setzero_si256(), l0 = h0;
            const int32_t *p0 = (const int32_t *)(bh8 + (size_t)i * K), *r0 = (const int32_t *)(blo + (size_t)i * K);
            for (int kb = 0; kb < K4; kb++) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32));
                h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_set1_epi32(p0[kb]), wv);
                l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_set1_epi32(r0[kb]), wv);
            }
            __m256i a = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(h0, 8), l0), corr);
            __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(bsa[i]));
            float *o = out + (size_t)i * N + jb * 8;
            { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
        }
    }
}
#else
#define mm_vnni16x(...) abort()
#endif

/* Token groups of the product kernels below: 4 tokens while 4 are left, then single tokens (as in mm_vnni16x).
 * For the m2 input (after ReLU, so every activation >= 0) a list of the k blocks of each group with at least one
 * non-zero activation (bkl, count in bkn); a block that is zero in every token of the group adds 0 to the integer sum,
 * so skipping it does not change the result. About 88% of m2 input activations are zero. */
/* 4 bytes as one int32 (memcpy: no aliasing of the int16 / uint8 activation buffers through int32_t *) */
static inline int32_t ld32(const void *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int nz_lists(int n, int K, int bw) {
    int nb = K / bw, ng = 0;
    for (int i = 0; i < n; ng++) {
        int nt = i + 4 <= n ? 4 : 1, c = 0;
        uint16_t *L = bkl + (size_t)ng * nb;
        for (int b = 0; b < nb; b++) {
            int nz = 0;
            for (int t = 0; t < nt && !nz; t++) {
                const int16_t *q = bq16 + (size_t)(i + t) * K + (size_t)b * bw;
                for (int k = 0; k < bw; k++) nz |= q[k];
            }
            if (nz) L[c++] = (uint16_t)b;
        }
        bkn[ng] = c;
        i += nt;
    }
    return ng;
}

/* mm_vnni16x for the m2 input (activations 0..16383 after ReLU): a = 256 * hi + lo without the +16384 offset, so no
 * row sum correction, and k blocks of 4 that are zero in the whole token group are skipped (nz_lists). The integer
 * sum is the same as in mm_vnni16x, conversion and scales as there. N and K multiples of 8 and 32 */
#ifdef NN_X86
__attribute__((target("avx2,avxvnni"), noinline)) static void mm_vnni16r(int n, int K, const int8_t *WI, const float *s, int N,
                                                                   float *out, int add) {
    uint8_t *bh8 = (uint8_t *)bq;
    for (size_t k = 0; k < (size_t)n * K; k++) {
        int u = bq16[k];
        bh8[k] = (uint8_t)(u >> 8);
        blo[k] = (uint8_t)(u & 255);
    }
    int K4 = K / 4, ng = nz_lists(n, K, 4);
    for (int jb = 0; jb < N / 8; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32;
        __m256 sj = _mm256_loadu_ps(s + jb * 8);
        int i = 0;
        for (int g = 0; g < ng; g++) {
            const uint16_t *L = bkl + (size_t)g * K4;
            int c = bkn[g];
            if (i + 4 <= n) {
                __m256i h0 = _mm256_setzero_si256(), h1 = h0, h2 = h0, h3 = h0, l0 = h0, l1 = h0, l2 = h0, l3 = h0;
                const uint8_t *p0 = bh8 + (size_t)i * K, *p1 = p0 + K, *p2 = p1 + K, *p3 = p2 + K;
                const uint8_t *r0 = blo + (size_t)i * K, *r1 = r0 + K, *r2 = r1 + K, *r3 = r2 + K;
                for (int e = 0; e < c; e++) {
                    int kb = L[e];
                    __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32));
                    h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_set1_epi32(ld32(4 * kb + p0)), wv);
                    l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_set1_epi32(ld32(4 * kb + r0)), wv);
                    h1 = _mm256_dpbusd_avx_epi32(h1, _mm256_set1_epi32(ld32(4 * kb + p1)), wv);
                    l1 = _mm256_dpbusd_avx_epi32(l1, _mm256_set1_epi32(ld32(4 * kb + r1)), wv);
                    h2 = _mm256_dpbusd_avx_epi32(h2, _mm256_set1_epi32(ld32(4 * kb + p2)), wv);
                    l2 = _mm256_dpbusd_avx_epi32(l2, _mm256_set1_epi32(ld32(4 * kb + r2)), wv);
                    h3 = _mm256_dpbusd_avx_epi32(h3, _mm256_set1_epi32(ld32(4 * kb + p3)), wv);
                    l3 = _mm256_dpbusd_avx_epi32(l3, _mm256_set1_epi32(ld32(4 * kb + r3)), wv);
                }
                __m256i hh[4] = {h0, h1, h2, h3}, ll[4] = {l0, l1, l2, l3};
                for (int t = 0; t < 4; t++) {
                    __m256i a = _mm256_add_epi32(_mm256_slli_epi32(hh[t], 8), ll[t]);
                    __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(bsa[i + t]));
                    float *o = out + (size_t)(i + t) * N + jb * 8;
                    { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
                }
                i += 4;
            } else {
                __m256i h0 = _mm256_setzero_si256(), l0 = h0;
                const uint8_t *p0 = bh8 + (size_t)i * K, *r0 = blo + (size_t)i * K;
                for (int e = 0; e < c; e++) {
                    int kb = L[e];
                    __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32));
                    h0 = _mm256_dpbusd_avx_epi32(h0, _mm256_set1_epi32(ld32(4 * kb + p0)), wv);
                    l0 = _mm256_dpbusd_avx_epi32(l0, _mm256_set1_epi32(ld32(4 * kb + r0)), wv);
                }
                __m256i a = _mm256_add_epi32(_mm256_slli_epi32(h0, 8), l0);
                __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(bsa[i]));
                float *o = out + (size_t)i * N + jb * 8;
                { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
                i++;
            }
        }
    }
}
#else
#define mm_vnni16r(...) abort()
#endif

/* AVX2 with 8 outputs j in 8 lanes (as mm_vnni16x): weights int16 WI16 [N/8][K/2][8][2], a pair of activations
 * (two int16 as one int32) broadcast, vpmaddwd gives a_k * w_kj + a_k+1 * w_k+1,j per lane, int32 accumulation; no
 * horizontal sums. The same exact integer sums as mm_avx2 (the order does not matter), conversion and scales as
 * mm_vnni16x (the same logits as the VNNI path, as before). relu = 1 (m2 input): pairs of k that are zero in the whole
 * token group are skipped (nz_lists). N and K multiples of 8 and 16 */
#ifdef NN_X86
/* noinline: inlined into forward_v3 (avx2,fma) gcc would fuse the output multiply and add into FMA and change the
 * rounding (-ffp-contract=fast); kept a separate function the rounding is as in mm_vnni16x */
__attribute__((target("avx2"), noinline)) static void mm_avx2x(int n, int K, const int16_t *WI, const float *s, int N, float *out,
                                                     int add, int relu, int jb0, int jb1) {
    int K2 = K / 2;
    if (relu) nz_lists(n, K, 2);
    for (int jb = jb0; jb < jb1; jb++) {
        const int16_t *w = WI + (size_t)jb * K2 * 16;
        __m256 sj = _mm256_loadu_ps(s + jb * 8);
        int i = 0;
        for (int g = 0; i < n; g++) {
            const uint16_t *L = relu ? bkl + (size_t)g * K2 : NULL;
            int c = relu ? bkn[g] : K2;
            if (i + 4 <= n) {
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                const int16_t *p0 = bq16 + (size_t)i * K, *p1 = p0 + K, *p2 = p1 + K, *p3 = p2 + K;
#define AVX2X_STEP4(kp)                                                                                   \
    do {                                                                                                  \
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)(kp) * 16));                        \
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p0 + 2 * (kp))), wv));                     \
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p1 + 2 * (kp))), wv));                     \
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p2 + 2 * (kp))), wv));                     \
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p3 + 2 * (kp))), wv));                     \
    } while (0)
                if (L) for (int e = 0; e < c; e++) AVX2X_STEP4(L[e]);
                else for (int kp = 0; kp < K2; kp++) AVX2X_STEP4(kp);
#undef AVX2X_STEP4
                __m256i aa[4] = {a0, a1, a2, a3};
                for (int t = 0; t < 4; t++) {
                    __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(aa[t]), _mm256_set1_ps(bsa[i + t]));
                    float *o = out + (size_t)(i + t) * N + jb * 8;
                    { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
                }
                i += 4;
            } else {
                __m256i a0 = _mm256_setzero_si256();
                const int16_t *p0 = bq16 + (size_t)i * K;
                if (L)
                    for (int e = 0; e < c; e++) {
                        int kp = L[e];
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p0 + 2 * (kp))),
                                                                    _mm256_loadu_si256((const __m256i *)(w + (size_t)kp * 16))));
                    }
                else
                    for (int kp = 0; kp < K2; kp++)
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_set1_epi32(ld32(p0 + 2 * (kp))),
                                                                    _mm256_loadu_si256((const __m256i *)(w + (size_t)kp * 16))));
                __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(a0), _mm256_set1_ps(bsa[i]));
                float *o = out + (size_t)i * N + jb * 8;
                { __m256 v = _mm256_mul_ps(u, sj); _mm256_storeu_ps(o, add ? _mm256_add_ps(_mm256_loadu_ps(o), v) : v); }
                i++;
            }
        }
    }
}
#else
#define mm_avx2x(...) abort()
#endif

static const int16_t *wil16(int l, int m, int N, int K) {
    if (!M.wi16[l][m]) {
        int16_t *w = al64(sizeof(int16_t) * (size_t)N * K);
        const int8_t *s = M.wq[l][m];
        for (int jb = 0; jb < N / 8; jb++)
            for (int kp = 0; kp < K / 2; kp++)
                for (int c = 0; c < 8; c++)
                    for (int e = 0; e < 2; e++)
                        w[(((size_t)jb * (K / 2) + kp) * 8 + c) * 2 + e] = s[(size_t)(jb * 8 + c) * K + 2 * kp + e];
        M.wi16[l][m] = w;
    }
    return M.wi16[l][m];
}

/* 8-bit activations (mlk_abits(8) or flag bit 0 of a version 3 .nn file): products with 8 outputs in lanes, the same
 * integer sums as mm_vnni and mm_avx2 (8-bit branch of mm), conversion and scales in the order of put, so the logits
 * are bit for bit those of the previous 8-bit kernels.
 *  - wmax: the largest |w| of the matrix (checked once per loaded matrix);
 *  - weights in the wil layout (int8 [N/8][K/4][8][4], as mm_vnni16x). Weights packed as 2-bit planes and unpacked per
 *    block of 8 outputs were tried and were slower: the whole decision under Wine on AVX-VNNI 1.541 vs 1.524 ms, the
 *    forward on AVX2 0.99 vs 0.89 ms (a -1/0/1 net), so the kernel keeps int8;
 *  - mm_v8 (AVX-VNNI): one vpdpbusd per 4 k, a = q + 128 with the correction 128 * row sum; on the m2 input (relu,
 *    q >= 0) a = q without a correction and k blocks that are zero in the whole token group skipped (nz_lists8);
 *  - mm_m8 (AVX2, |w| <= M8_WMAX): vpmaddubsw(u8, s8) gives the sum of a pair u * w in int16, at most
 *    2 * 255 * wmax in absolute value, so with wmax <= 64 there is no saturation (with any int8 weights there could
 *    be); int16 sums over st = min(64, 32767 / (510 * wmax)) steps (64 for -1/0/1, 9 for |w| <= 7: 9 * 3570 < 32768),
 *    then vpmaddwd with ones into int32. The sums are exact integers, so the step does not change the result.
 * With larger weights the AVX2 path uses mm_avx2x on the 8-bit q (int16 in bq16). */
#define M8_WMAX 7
_Static_assert(M8_WMAX <= 64, "mm_m8: 510 * wmax must fit in int16, and m8_step must be at least 1");
static int wmax(int l, int m, int N, int K) {
    if (M.wmx[l][m] < 0) {
        const int8_t *w = M.wq[l][m];
        int t = 0;
        for (size_t i = 0; i < (size_t)N * K; i++) {
            int a = w[i] < 0 ? -w[i] : w[i];
            if (a > t) t = a;
        }
        M.wmx[l][m] = (signed char)(t > 127 ? 127 : t);
    }
    return M.wmx[l][m];
}

static int m8_step(int wm) {
    int st = wm > 0 ? 32767 / (510 * wm) : 64;
    return st > 64 ? 64 : st;
}

/* k blocks of 4 with a non-zero 8-bit activation per token group (as nz_lists, on bq) */
static int nz_lists8(int n, int K) {
    int nb = K / 4, ng = 0;
    for (int i = 0; i < n; ng++) {
        int nt = i + 4 <= n ? 4 : 1, c = 0;
        uint16_t *L = bkl + (size_t)ng * nb;
        for (int b = 0; b < nb; b++) {
            int32_t nz = 0;
            for (int t = 0; t < nt; t++) nz |= ld32(bq + (size_t)(i + t) * K + 4 * b);
            if (nz) L[c++] = (uint16_t)b;
        }
        bkn[ng] = c;
        i += nt;
    }
    return ng;
}

#ifdef NN_X86
/* quant in AVX2 (K a multiple of 32): the same numbers as quant (amax exact in any order, the scale in scalar code,
 * vcvtps2dq rounds as lrintf, |q| <= 127 so the packs do not saturate); a row with a NaN, an infinity or sa < FLT_MIN
 * in scalar code, as quant16_avx2 does */
__attribute__((target("avx2"), noinline)) static void quant8_avx2(const float *x, int n, int K) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int i = 0; i < n; i++) {
        const float *r = x + (size_t)i * K;
        __m256 m = _mm256_setzero_ps(), un = m;
        for (int k = 0; k < K; k += 8) {
            __m256 v = _mm256_loadu_ps(r + k);
            un = _mm256_or_ps(un, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            m = _mm256_max_ps(_mm256_and_ps(v, absm), m);
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        float amax = _mm_cvtss_f32(h);
        float sa = amax > 0 ? amax / 127.0f : 1.0f, inv = 1.0f / sa;
        int8_t *q = bq + (size_t)i * K;
        if (_mm256_movemask_ps(un) || !(amax <= FLT_MAX) || sa < FLT_MIN) {
            for (int k = 0; k < K; k++) q[k] = (int8_t)lrintf(r[k] * inv);
            bsa[i] = sa;
            continue;
        }
        __m256 iv = _mm256_set1_ps(inv);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int k = 0; k < K; k += 32) {
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k), iv));
            __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k + 8), iv));
            __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k + 16), iv));
            __m256i e = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + k + 24), iv));
            __m256i z = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, e));
            _mm256_storeu_si256((__m256i *)(q + k), _mm256_permutevar8x32_epi32(z, perm));
        }
        bsa[i] = sa;
    }
}

/* the 8 outputs of block jb for token i: (acc - corr) converted, * bsa[i], * sj, stored or added (order of put) */
#define OUT8(I, ACC)                                                                                               \
    do {                                                                                                           \
        __m256 u_ = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ACC, corr)), _mm256_set1_ps(bsa[I]));        \
        float *o_ = out + (size_t)(I) * N + jb * 8;                                                                \
        __m256 v_ = _mm256_mul_ps(u_, sj);                                                                         \
        _mm256_storeu_ps(o_, add ? _mm256_add_ps(_mm256_loadu_ps(o_), v_) : v_);                                   \
    } while (0)


/* noinline (both): kept out of forward_v3 (avx2,fma), where gcc would fuse the output multiply and add */
__attribute__((target("avx2,avxvnni"), noinline)) static void mm_v8(int n, int K, const int8_t *WI,
                                                                    const float *s, const int32_t *ws, int N, float *out,
                                                                    int add, int relu, int jb0, int jb1) {
    const uint8_t *bu = relu ? (const uint8_t *)bq : blo; /* blo: q + 128, bq keeps q (second call with qlast) */
    if (!relu) for (size_t k = 0; k < (size_t)n * K; k++) blo[k] = (uint8_t)(bq[k] + 128);
    int K4 = K / 4;
    if (relu) nz_lists8(n, K);
    for (int jb = jb0; jb < jb1; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32; /* wil block of the 8 outputs */
        __m256i corr = relu ? _mm256_setzero_si256() : _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 7);
        __m256 sj = _mm256_loadu_ps(s + jb * 8);
        int i = 0;
        for (int g = 0; i < n; g++) {
            const uint16_t *L = relu ? bkl + (size_t)g * K4 : NULL;
            int c = relu ? bkn[g] : K4;
            if (i + 4 <= n) {
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                const uint8_t *p0 = bu + (size_t)i * K, *p1 = p0 + K, *p2 = p1 + K, *p3 = p2 + K;
#define ST(kb)                                                                                                     \
    do {                                                                                                           \
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)(kb) * 32));                                  \
        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_set1_epi32(ld32(4 * (kb) + p0)), wv);                               \
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_set1_epi32(ld32(4 * (kb) + p1)), wv);                               \
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_set1_epi32(ld32(4 * (kb) + p2)), wv);                               \
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_set1_epi32(ld32(4 * (kb) + p3)), wv);                               \
    } while (0)
                /* two loops: the k block list (relu) or all of K, so the second one unrolls */
                if (L) for (int e = 0; e < c; e++) ST(L[e]);
                else for (int kb = 0; kb < K4; kb++) ST(kb);
#undef ST
                OUT8(i, a0);
                OUT8(i + 1, a1);
                OUT8(i + 2, a2);
                OUT8(i + 3, a3);
                i += 4;
            } else {
                __m256i a0 = _mm256_setzero_si256();
                const uint8_t *p0 = bu + (size_t)i * K;
#define ST(kb) a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_set1_epi32(ld32(4 * (kb) + p0)), _mm256_loadu_si256((const __m256i *)(w + (size_t)(kb) * 32)))
                if (L) for (int e = 0; e < c; e++) ST(L[e]);
                else for (int kb = 0; kb < K4; kb++) ST(kb);
#undef ST
                OUT8(i, a0);
                i++;
            }
        }
    }
}

__attribute__((target("avx2"), noinline)) static void mm_m8(int n, int K, const int8_t *WI, const float *s,
                                                            const int32_t *ws, int N, float *out, int add, int relu,
                                                            int jb0, int jb1, int st) {
    const uint8_t *bu = relu ? (const uint8_t *)bq : blo;
    if (!relu) for (size_t k = 0; k < (size_t)n * K; k++) blo[k] = (uint8_t)(bq[k] + 128);
    int K4 = K / 4;
    if (relu) nz_lists8(n, K);
    const __m256i one = _mm256_set1_epi16(1);
    for (int jb = jb0; jb < jb1; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32; /* wil block of the 8 outputs */
        __m256i corr = relu ? _mm256_setzero_si256() : _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ws + jb * 8)), 7);
        __m256 sj = _mm256_loadu_ps(s + jb * 8);
        int i = 0;
        for (int g = 0; i < n; g++) {
            const uint16_t *L = relu ? bkl + (size_t)g * K4 : NULL;
            int c = relu ? bkn[g] : K4;
            if (i + 4 <= n) {
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, h0 = a0, h1 = a0, h2 = a0, h3 = a0;
                const uint8_t *p0 = bu + (size_t)i * K, *p1 = p0 + K, *p2 = p1 + K, *p3 = p2 + K;
                for (int e = 0, r = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32));
                    h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(_mm256_set1_epi32(ld32(4 * kb + p0)), wv));
                    h1 = _mm256_add_epi16(h1, _mm256_maddubs_epi16(_mm256_set1_epi32(ld32(4 * kb + p1)), wv));
                    h2 = _mm256_add_epi16(h2, _mm256_maddubs_epi16(_mm256_set1_epi32(ld32(4 * kb + p2)), wv));
                    h3 = _mm256_add_epi16(h3, _mm256_maddubs_epi16(_mm256_set1_epi32(ld32(4 * kb + p3)), wv));
                    if (++r == st || e == c - 1) {
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(h0, one));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(h1, one));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(h2, one));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(h3, one));
                        h0 = h1 = h2 = h3 = _mm256_setzero_si256();
                        r = 0;
                    }
                }
                OUT8(i, a0);
                OUT8(i + 1, a1);
                OUT8(i + 2, a2);
                OUT8(i + 3, a3);
                i += 4;
            } else {
                __m256i a0 = _mm256_setzero_si256(), h0 = a0;
                const uint8_t *p0 = bu + (size_t)i * K;
                for (int e = 0, r = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(_mm256_set1_epi32(ld32(4 * kb + p0)),
                                                                  _mm256_loadu_si256((const __m256i *)(w + (size_t)kb * 32))));
                    if (++r == st || e == c - 1) {
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(h0, one));
                        h0 = _mm256_setzero_si256();
                        r = 0;
                    }
                }
                OUT8(i, a0);
                i++;
            }
        }
    }
}
#undef OUT8
#else
#define mm_v8(...) abort()
#define mm_m8(...) abort()
#define quant8_avx2(...) abort()
#endif

static void mm_scalar16(int n, int K, const int8_t *WT, const float *s, int N, float *out, int add) {
    for (int j = 0; j < N; j++) {
        const int8_t *w = WT + (size_t)j * K;
        for (int i = 0; i < n; i++) {
            const int16_t *q = bq16 + (size_t)i * K;
            int64_t acc = 0;
            for (int k = 0; k < K; k++) acc += (int32_t)q[k] * w[k];
            put(out, N, i, j, acc, s[j], add);
        }
    }
}

static void mm_scalar(int n, int K, const int8_t *WT, const float *s, int N, float *out, int add) {
    for (int j = 0; j < N; j++) {
        const int8_t *w = WT + (size_t)j * K;
        for (int i = 0; i < n; i++) {
            const int8_t *q = bq + (size_t)i * K;
            int32_t acc = 0;
            for (int k = 0; k < K; k++) acc += (int16_t)q[k] * (int16_t)w[k];
            put(out, N, i, j, acc, s[j], add);
        }
    }
}

/* arm64 (Apple Silicon, Linux aarch64): NEON products with the same exact integer sums as mm_scalar16 and the same
 * conversion and scales as put (the float code outside products is the base copy on every arm64 path), so the logits
 * are bit for bit those of the scalar path of the same build. Path 1: vmlal_lane_s16 (int16 activations x int8 weights
 * widened to int16, int32 accumulation), path 2 (FEAT_DotProd, detected at run time): sdot with a = 128 * hi + lo,
 * hi = a >> 7 in -128..127 and lo = a & 127 in 0..127, both int8, so no offset and no row sum correction. Weights in
 * the wil layout [N/8][K/4][8][4]; 8 outputs j in two int32x4 lanes, token groups as nz_lists, k blocks of 4 that are
 * zero in the whole group skipped on the m2 input (relu = 1). jb0..jb1: output blocks of 8 as in mm_vnni16x */
#ifdef NN_ARM
static void quant16_neon(const float *x, int n, int K) { /* quant16 with NEON, K a multiple of 8: the same numbers */
    float qmax = K <= 1024 ? 16383.0f : (float)(2147483647LL / (127LL * K));
    for (int i = 0; i < n; i++) {
        const float *r = x + (size_t)i * K;
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = m0;
        uint32x4_t ok = vdupq_n_u32(~0u);
        /* max is exact in any order; ok drops to 0 in a lane that saw a NaN (x == x is false) */
        for (int k = 0; k < K; k += 8) {
            float32x4_t v0 = vld1q_f32(r + k), v1 = vld1q_f32(r + k + 4);
            ok = vandq_u32(ok, vandq_u32(vceqq_f32(v0, v0), vceqq_f32(v1, v1)));
            m0 = vmaxnmq_f32(m0, vabsq_f32(v0));
            m1 = vmaxnmq_f32(m1, vabsq_f32(v1));
        }
        float amax = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
        float sa = amax > 0 ? amax / qmax : 1.0f, inv = 1.0f / sa;
        /* a NaN, an infinity or sa < FLT_MIN: fcvtns and vqmovn saturate where (int16_t)lrintf truncates, so the
         * row goes to the scalar code (as quant16_avx2) */
        if (vminvq_u32(ok) == 0 || !(amax <= FLT_MAX) || sa < FLT_MIN) {
            quant16_row(r, K, i);
            continue;
        }
        float32x4_t iv = vdupq_n_f32(inv);
        int16_t *q = bq16 + (size_t)i * K;
        /* fcvtns: round to nearest even, as lrintf in the default rounding mode; |q| <= qmax here, no saturation */
        for (int k = 0; k < K; k += 8) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k), iv));
            int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k + 4), iv));
            vst1q_s16(q + k, vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
        }
        bsa[i] = sa;
    }
}

static inline void neon_out(float *out, int N, int i, int jb, int32x4_t a0, int32x4_t a1, float32x4_t s0,
                            float32x4_t s1, int add) {
    float32x4_t b = vdupq_n_f32(bsa[i]);
    float *o = out + (size_t)i * N + jb * 8;
    float32x4_t v0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a0), b), s0);
    float32x4_t v1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a1), b), s1);
    if (add) {
        v0 = vaddq_f32(vld1q_f32(o), v0);
        v1 = vaddq_f32(vld1q_f32(o + 4), v1);
    }
    vst1q_f32(o, v0);
    vst1q_f32(o + 4, v1);
}

/* path 1: one k block (4 k) of one token x: lane u of x times the 8 weights of k = 4 kb + u (vld4 de-interleaves wil) */
#define NEON_MLAL(A0, A1, X, W)                                                                     \
    do {                                                                                            \
        int16x8_t w0_ = vmovl_s8((W).val[0]), w1_ = vmovl_s8((W).val[1]);                           \
        int16x8_t w2_ = vmovl_s8((W).val[2]), w3_ = vmovl_s8((W).val[3]);                           \
        int16x4_t x_ = (X);                                                                         \
        A0 = vmlal_lane_s16(A0, vget_low_s16(w0_), x_, 0); A1 = vmlal_lane_s16(A1, vget_high_s16(w0_), x_, 0); \
        A0 = vmlal_lane_s16(A0, vget_low_s16(w1_), x_, 1); A1 = vmlal_lane_s16(A1, vget_high_s16(w1_), x_, 1); \
        A0 = vmlal_lane_s16(A0, vget_low_s16(w2_), x_, 2); A1 = vmlal_lane_s16(A1, vget_high_s16(w2_), x_, 2); \
        A0 = vmlal_lane_s16(A0, vget_low_s16(w3_), x_, 3); A1 = vmlal_lane_s16(A1, vget_high_s16(w3_), x_, 3); \
    } while (0)

static void mm_neon(int n, int K, const int8_t *WI, const float *s, int N, float *out, int add, int relu, int jb0,
                    int jb1) {
    int K4 = K / 4;
    if (relu) nz_lists(n, K, 4);
    for (int jb = jb0; jb < jb1; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32;
        float32x4_t s0 = vld1q_f32(s + jb * 8), s1 = vld1q_f32(s + jb * 8 + 4);
        int i = 0;
        for (int g = 0; i < n; g++) {
            const uint16_t *L = relu ? bkl + (size_t)g * K4 : NULL;
            int c = relu ? bkn[g] : K4;
            if (i + 4 <= n) {
                int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
                const int16_t *q0 = bq16 + (size_t)i * K, *q1 = q0 + K, *q2 = q1 + K, *q3 = q2 + K;
                for (int e = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    int8x8x4_t wv = vld4_s8(w + (size_t)kb * 32);
                    NEON_MLAL(a00, a01, vld1_s16(q0 + 4 * kb), wv);
                    NEON_MLAL(a10, a11, vld1_s16(q1 + 4 * kb), wv);
                    NEON_MLAL(a20, a21, vld1_s16(q2 + 4 * kb), wv);
                    NEON_MLAL(a30, a31, vld1_s16(q3 + 4 * kb), wv);
                }
                neon_out(out, N, i, jb, a00, a01, s0, s1, add);
                neon_out(out, N, i + 1, jb, a10, a11, s0, s1, add);
                neon_out(out, N, i + 2, jb, a20, a21, s0, s1, add);
                neon_out(out, N, i + 3, jb, a30, a31, s0, s1, add);
                i += 4;
            } else {
                int32x4_t a00 = vdupq_n_s32(0), a01 = a00;
                const int16_t *q0 = bq16 + (size_t)i * K;
                for (int e = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    int8x8x4_t wv = vld4_s8(w + (size_t)kb * 32);
                    NEON_MLAL(a00, a01, vld1_s16(q0 + 4 * kb), wv);
                }
                neon_out(out, N, i, jb, a00, a01, s0, s1, add);
                i++;
            }
        }
    }
}
#undef NEON_MLAL

/* 4 bytes of activations (one k block) broadcast to the 4 lanes of an int8x16 */
static inline int8x16_t neon_bc4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return vreinterpretq_s8_s32(vdupq_n_s32(v));
}

/* 128 * h + l modulo 2^32 in unsigned lanes: the sum fits in int32 (as on the other paths), 128 * h alone may not,
 * and a signed vector overflow or a left shift of a negative value is undefined in C */
static inline int32x4_t neon_hl(int32x4_t h, int32x4_t l) {
    return vreinterpretq_s32_u32(vaddq_u32(vshlq_n_u32(vreinterpretq_u32_s32(h), 7), vreinterpretq_u32_s32(l)));
}

NN_DOTPROD static void mm_neon_dp(int n, int K, const int8_t *WI, const float *s, int N, float *out, int add, int relu,
                                  int jb0, int jb1) {
    int8_t *hi = bq, *lo = (int8_t *)blo;
    for (size_t k = 0; k < (size_t)n * K; k++) {
        int a = bq16[k];
        hi[k] = (int8_t)(a >> 7); /* arithmetic shift: floor(a / 128) */
        lo[k] = (int8_t)(a & 127);
    }
    int K4 = K / 4;
    if (relu) nz_lists(n, K, 4);
    for (int jb = jb0; jb < jb1; jb++) {
        const int8_t *w = WI + (size_t)jb * K4 * 32;
        float32x4_t s0 = vld1q_f32(s + jb * 8), s1 = vld1q_f32(s + jb * 8 + 4);
        int i = 0;
        for (int g = 0; i < n; g++) {
            const uint16_t *L = relu ? bkl + (size_t)g * K4 : NULL;
            int c = relu ? bkn[g] : K4;
            int nt = i + 4 <= n ? 4 : 1;
            int32x4_t h[4][2], l[4][2];
            for (int t = 0; t < 4; t++) h[t][0] = h[t][1] = l[t][0] = l[t][1] = vdupq_n_s32(0);
            if (nt == 4) {
                const int8_t *p0 = hi + (size_t)i * K, *r0 = lo + (size_t)i * K;
                for (int e = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    int8x16_t w0 = vld1q_s8(w + (size_t)kb * 32), w1 = vld1q_s8(w + (size_t)kb * 32 + 16);
                    for (int t = 0; t < 4; t++) {
                        int8x16_t xh = neon_bc4(p0 + (size_t)t * K + 4 * kb), xl = neon_bc4(r0 + (size_t)t * K + 4 * kb);
                        h[t][0] = vdotq_s32(h[t][0], w0, xh); h[t][1] = vdotq_s32(h[t][1], w1, xh);
                        l[t][0] = vdotq_s32(l[t][0], w0, xl); l[t][1] = vdotq_s32(l[t][1], w1, xl);
                    }
                }
            } else {
                const int8_t *p0 = hi + (size_t)i * K, *r0 = lo + (size_t)i * K;
                for (int e = 0; e < c; e++) {
                    int kb = L ? L[e] : e;
                    int8x16_t w0 = vld1q_s8(w + (size_t)kb * 32), w1 = vld1q_s8(w + (size_t)kb * 32 + 16);
                    int8x16_t xh = neon_bc4(p0 + 4 * kb), xl = neon_bc4(r0 + 4 * kb);
                    h[0][0] = vdotq_s32(h[0][0], w0, xh); h[0][1] = vdotq_s32(h[0][1], w1, xh);
                    l[0][0] = vdotq_s32(l[0][0], w0, xl); l[0][1] = vdotq_s32(l[0][1], w1, xl);
                }
            }
            /* 128 * hi + lo: the exact dot product (it fits in int32 as on the other paths) */
            for (int t = 0; t < nt; t++)
                neon_out(out, N, i + t, jb, neon_hl(h[t][0], l[t][0]), neon_hl(h[t][1], l[t][1]), s0, s1, add);
            i += nt;
        }
    }
}
#endif

/* out[n][N] (= or +=) x[n][K] @ W, W int8 transposed [N][K] with scale s[N]; qlast = 1 (qkv of the last layer, only
 * token 0 reads its q): on the VNNI and AVX2 paths the q outputs (the first N / 3) only for token 0, the others are
 * never read (k and v for all tokens) */
static inline __attribute__((always_inline)) void mm(const float *x, int n, int K, int l, int m, int N, float *out, int add,
                                                      int qlast) {
    int p = mlk_path();
    if (p == 2 && evex) p = 1; /* the older VNNI products have only the VEX encoding */
#if defined(NN_ARM)
    if (abits == 15 && p >= 1 && K % 32 == 0 && N % 8 == 0) {
        quant16_neon(x, n, K);
        const int8_t *wi = wil(l, m, N, K);
        void (*f)(int, int, const int8_t *, const float *, int, float *, int, int, int, int) = p == 2 ? mm_neon_dp : mm_neon;
        if (qlast && N % 24 == 0) {
            f(n, K, wi, M.ws[l][m], N, out, add, 0, N / 24, N / 8);
            f(1, K, wi, M.ws[l][m], N, out, add, 0, 0, N / 24);
        } else f(n, K, wi, M.ws[l][m], N, out, add, m == 3, 0, N / 8);
        return;
    }
    if (abits == 15) {
        quant16(x, n, K);
        mm_scalar16(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
        return;
    }
    quant(x, n, K);
    mm_scalar(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
#elif !defined(NN_X86)
    /* no SIMD products outside x86-64: the scalar path */
    (void)p;
    (void)qlast;
    if (abits == 15) {
        quant16(x, n, K);
        mm_scalar16(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
    } else {
        quant(x, n, K);
        mm_scalar(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
    }
#else
    if (abits == 15) {
        if (p >= 1 && K % 16 == 0) quant16_avx2(x, n, K);
        else quant16(x, n, K);
        /* m2: input after ReLU (activations >= 0) */
        if (p == 2 && m == 3 && K % 32 == 0 && N % 8 == 0) mm_vnni16r(n, K, wil(l, m, N, K), M.ws[l][m], N, out, add);
        else if (p == 2 && K % 32 == 0 && N % 8 == 0) {
            const int8_t *wi = wil(l, m, N, K);
            if (qlast && N % 24 == 0) {
                mm_vnni16x(n, K, wi, M.ws[l][m], M.wsum[l][m], N, out, add, N / 24, N / 8);
                mm_vnni16x(1, K, wi, M.ws[l][m], M.wsum[l][m], N, out, add, 0, N / 24);
            } else mm_vnni16x(n, K, wi, M.ws[l][m], M.wsum[l][m], N, out, add, 0, N / 8);
        } else if (p == 1 && K % 16 == 0 && N % 8 == 0) {
            const int16_t *wi = wil16(l, m, N, K);
            if (qlast && N % 24 == 0) {
                mm_avx2x(n, K, wi, M.ws[l][m], N, out, add, 0, N / 24, N / 8);
                mm_avx2x(1, K, wi, M.ws[l][m], N, out, add, 0, 0, N / 24);
            } else mm_avx2x(n, K, wi, M.ws[l][m], N, out, add, m == 3, 0, N / 8);
        }
        else if (p == 2 && K % 32 == 0) mm_vnni16(n, K, M.wq[l][m], M.ws[l][m], M.wsum[l][m], N, out, add);
        else if (p >= 1 && K % 16 == 0) mm_avx2(n, K, w16(l, m, N, K), M.ws[l][m], N, out, add);
        else mm_scalar16(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
        return;
    }
    if (p >= 1 && K % 32 == 0 && N % 8 == 0) { /* 8-bit activations, 8 outputs in lanes */
        quant8_avx2(x, n, K);
        int wm = p == 2 ? 0 : wmax(l, m, N, K), t = wm <= M8_WMAX, st = m8_step(wm), relu = m == 3, ql = qlast && N % 24 == 0;
        if (p == 2 || t) {
            const int8_t *wi = wil(l, m, N, K);
            const int32_t *ws = M.wsum[l][m];
            if (ql) {
                if (p == 2) {
                    mm_v8(n, K, wi, M.ws[l][m], ws, N, out, add, 0, N / 24, N / 8);
                    mm_v8(1, K, wi, M.ws[l][m], ws, N, out, add, 0, 0, N / 24);
                } else {
                    mm_m8(n, K, wi, M.ws[l][m], ws, N, out, add, 0, N / 24, N / 8, st);
                    mm_m8(1, K, wi, M.ws[l][m], ws, N, out, add, 0, 0, N / 24, st);
                }
            } else if (p == 2) mm_v8(n, K, wi, M.ws[l][m], ws, N, out, add, relu, 0, N / 8);
            else mm_m8(n, K, wi, M.ws[l][m], ws, N, out, add, relu, 0, N / 8, st);
        } else { /* AVX2 with any int8 weights: mm_avx2x on q widened to int16 */
            for (size_t k = 0; k < (size_t)n * K; k++) bq16[k] = bq[k];
            const int16_t *wi = wil16(l, m, N, K);
            if (ql) {
                mm_avx2x(n, K, wi, M.ws[l][m], N, out, add, 0, N / 24, N / 8);
                mm_avx2x(1, K, wi, M.ws[l][m], N, out, add, 0, 0, N / 24);
            } else mm_avx2x(n, K, wi, M.ws[l][m], N, out, add, relu, 0, N / 8);
        }
        return;
    }
    quant(x, n, K);
    if (p == 2 && K % 32 == 0) mm_vnni(n, K, M.wq[l][m], M.ws[l][m], M.wsum[l][m], N, out, add);
    else if (p >= 1 && K % 16 == 0) {
        for (size_t k = 0; k < (size_t)n * K; k++) bq16[k] = bq[k];
        mm_avx2(n, K, w16(l, m, N, K), M.ws[l][m], N, out, add);
    } else mm_scalar(n, K, M.wq[l][m], M.ws[l][m], N, out, add);
#endif
}

/* q.k for 8 keys in 8 lanes (only the AVX2+FMA copy and dh divisible by 8): lane j computes s + q[e] * k_j[e]
 * in order over e from s = 0, the product and the sum rounded separately. This is how the scalar loop s += q[e] * kk[e]
 * in forward_v3 computes it: gcc vectorises the products (vmulps) and adds them in order (vaddss), FMA only in the
 * remainder dh % 8. The function has no fma target, so gcc cannot fuse mul and add into FMA (-ffp-contract=fast) */
#ifdef NN_X86
__attribute__((target("avx2"))) static __attribute__((noinline)) void qk8(const float *q, const float *kt, int ld, int dh, float scale,
                                                            float *out) {
    __m256 s = _mm256_setzero_ps();
    for (int e = 0; e < dh; e++) s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_set1_ps(q[e]), _mm256_loadu_ps(kt + (size_t)e * ld)));
    _mm256_storeu_ps(out, _mm256_mul_ps(s, _mm256_set1_ps(scale)));
}
#else
#define qk8(...) abort()
#endif

/* logits and V from the normalized token 0 */
static inline __attribute__((always_inline)) void head(const float *z, float *logits, float *value) {
    int d = M.d;
    for (int a = 0; a < 9; a++) {
        float s = 0;
        for (int k = 0; k < d; k++) s += z[k] * M.pi[k * 9 + a];
        logits[a] = s;
    }
    if (value) {
        float s = 0;
        if (M.v)
            for (int k = 0; k < d; k++) s += z[k] * M.v[k];
        *value = s;
    }
}
#ifdef NN_X86
__attribute__((target("avx2,fma"), noinline)) static void head_v3(const float *z, float *logits, float *value) { head(z, logits, value); }
#endif

/* shared body of mlk_forward (copies forward_v3 and forward_base at the end of the file); v3 = 1 in the AVX2+FMA copy */
static inline __attribute__((always_inline)) int forward_impl(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits,
                                                         float *value, int v3) {
    int d = M.d, H = M.H, dh = d / H;
    ensure(n);
    float *x = bx;
    for (int i = 0; i < n; i++) {
        float *r = x + i * d;
        const float *c = M.cat + cat[i] * d, *t = M.typ + typ[i] * d;
        for (int k = 0; k < d; k++) r[k] = c[k] + t[k];
        for (int f = 0; f < M.F; f++) {
            float v = feat[i * M.F + f];
            if (v == 0.0f) continue;
            const float *w = M.inp + f * d;
            for (int k = 0; k < d; k++) r[k] += v * w[k];
        }
    }
    float scale = 1.0f / sqrtf((float)dh);
    for (int l = 0; l < M.L; l++) {
        ln(x, bh, n, d, M.g1[l], M.b1[l]);
        mm(bh, n, d, l, 0, 3 * d, bh2, 0, l >= M.full); /* bh2 [n][3d] */
        int nq = l >= M.full ? 1 : n;      /* last layers: token 0 only */
        float *att = bh;                   /* [nq][d] head output */
        int ld = (n + 7) & ~7, n8 = v3 && dh % 8 == 0 ? n & ~7 : 0;
        if (n8)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < d; k++) bkt[(size_t)k * ld + j] = bh2[j * 3 * d + d + k];
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < nq; i++) {
                const float *q = bh2 + i * 3 * d + h * dh;
                float mx = -1e30f;
                for (int j = 0; j < n8; j += 8) qk8(q, bkt + (size_t)h * dh * ld + j, ld, dh, scale, ba + j);
                for (int j = n8; j < n; j++) {
                    const float *kk = bh2 + j * 3 * d + d + h * dh;
                    float s = 0;
                    for (int e = 0; e < dh; e++) s += q[e] * kk[e];
                    s *= scale;
                    ba[j] = s;
                }
                for (int j = 0; j < n; j++)
                    if (ba[j] > mx) mx = ba[j];
                float z = 0;
                for (int j = 0; j < n; j++) { ba[j] = expf(ba[j] - mx); z += ba[j]; }
                float *o = att + i * d + h * dh;
                for (int e = 0; e < dh; e++) o[e] = 0;
                for (int j = 0; j < n; j++) {
                    const float *vv = bh2 + j * 3 * d + 2 * d + h * dh;
                    float w = ba[j] / z;
                    for (int e = 0; e < dh; e++) o[e] += w * vv[e];
                }
            }
        }
        mm(att, nq, d, l, 1, d, x, 1, 0);
        ln(x, bh, nq, d, M.g2[l], M.b2[l]);
        mm(bh, nq, d, l, 2, 4 * d, bh2, 0, 0);
        for (int k = 0; k < nq * 4 * d; k++) if (bh2[k] < 0) bh2[k] = 0;
        mm(bh2, nq, 4 * d, l, 3, d, x, 1, 0);
    }
    float z[1024];
    ln(x, z, 1, d, M.gf, M.bf);
    head(z, logits, value);
    return 0;
}

/* rest of the math (embeddings, LayerNorm, attention) in two copies: AVX2+FMA and base x86-64; selected like the product path */
#ifdef NN_X86
__attribute__((target("avx2,fma"))) static int forward_v3(const float *feat, const int32_t *cat, const int32_t *typ,
                                                          int n, float *logits, float *value) {
    return forward_impl(feat, cat, typ, n, logits, value, 1);
}
#else
#define forward_v3(...) forward_base(__VA_ARGS__)
#endif

static int forward_base(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits,
                        float *value) {
    return forward_impl(feat, cat, typ, n, logits, value, 0);
}

#ifdef NN_X86
#include "nn_fast.h"
#else
static void nf_alloc(int n, int d) { (void)n; (void)d; }
#endif

/* feat [n][F], cat [n], typ [n] -> logits [9] and value (value V, 0 without the v head); returns 0, -1 for n outside 1..MAXN */
API int mlk_forward_v(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits, float *value) {
    if (n < 1 || n > MAXN) return -1;
#ifdef NN_X86
    if (mlk_path() >= 1 && nf_ok()) return nf_forward(feat, cat, typ, n, logits, value);
#endif
    return mlk_path() >= 1 ? forward_v3(feat, cat, typ, n, logits, value) : forward_base(feat, cat, typ, n, logits, value);
}

/* without the value V (as in ml/mlk.c) */
API int mlk_forward(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits) {
    return mlk_forward_v(feat, cat, typ, n, logits, NULL);
}

/* 1 when the loaded model has a value head (version 2 .nn file) */
API int mlk_has_value(void) {
    return M.v != NULL;
}
