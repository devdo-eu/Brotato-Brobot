/* C kernel of the move model: the same computation as mlmodel.forward, int8 matrices
 * (per-column scale, as mlmodel.save int8), activations dynamically quantized to int8 per row (scale amax/127),
 * int8 x int8 products with int32 accumulation (vectorized by the compiler), LayerNorm, softmax and embeddings in float.
 * Weights are passed by the caller (ctypes) as pointers; matrices transposed [N][K] so the product runs along contiguous K.
 * No dependencies beyond libm; single thread. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXL 8

typedef struct {
    int d, L, H, F, n_cat, n_typ;
    const float *inp, *cat, *typ, *pi; /* inp [F][d], cat [n_cat][d], typ [n_typ][d], pi [d][9] (float) */
    const int8_t *wq[MAXL][4];         /* qkv [3d][d], o [d][d], m1 [4d][d], m2 [d][4d] (transponowane) */
    const float *ws[MAXL][4];          /* output scales */
    const float *g1[MAXL], *b1[MAXL], *g2[MAXL], *b2[MAXL], *gf, *bf;
} Model;

static Model M;
static float *bx, *bh, *bh2, *ba;
static int8_t *bq;
static int cap_n = 0;

void mlk_set(int d, int L, int H, int F, int n_cat, int n_typ, const float *inp, const float *cat, const float *typ,
             const float *pi, const float *gf, const float *bf) {
    M.d = d; M.L = L; M.H = H; M.F = F; M.n_cat = n_cat; M.n_typ = n_typ;
    M.inp = inp; M.cat = cat; M.typ = typ; M.pi = pi; M.gf = gf; M.bf = bf;
}

void mlk_set_layer(int l, const int8_t *qkv, const float *sqkv, const int8_t *o, const float *so, const int8_t *m1,
                   const float *sm1, const int8_t *m2, const float *sm2, const float *g1, const float *b1,
                   const float *g2, const float *b2) {
    M.wq[l][0] = qkv; M.ws[l][0] = sqkv; M.wq[l][1] = o; M.ws[l][1] = so;
    M.wq[l][2] = m1; M.ws[l][2] = sm1; M.wq[l][3] = m2; M.ws[l][3] = sm2;
    M.g1[l] = g1; M.b1[l] = b1; M.g2[l] = g2; M.b2[l] = b2;
}

static void ensure(int n) {
    if (n <= cap_n) return;
    int d = M.d;
    free(bx); free(bh); free(bh2); free(ba); free(bq);
    bx = malloc(sizeof(float) * n * d);
    bh = malloc(sizeof(float) * n * 4 * d);
    bh2 = malloc(sizeof(float) * n * 4 * d);
    ba = malloc(sizeof(float) * n * n);
    bq = malloc(n * 4 * d);
    cap_n = n;
}

static void ln(const float *x, float *y, int n, int d, const float *g, const float *b) {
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

static int32_t dot8(const int8_t *a, const int8_t *b, int K) {
    int32_t acc = 0;
    for (int k = 0; k < K; k++) acc += (int16_t)a[k] * (int16_t)b[k];
    return acc;
}

/* out[n][N] (= or +=) x[n][K] @ W, W int8 transposed [N][K] with scale s[N] */
static float bsa[4096];

static void mm(const float *x, int n, int K, const int8_t *WT, const float *s, int N, float *out, int add) {
    /* first quantize all rows, then loop over the weight rows: the W row (K bytes) stays in L1 for
       all n tokens, so the weights are read from memory once per call */
    for (int i = 0; i < n; i++) {
        const float *r = x + i * K;
        float amax = 0;
        for (int k = 0; k < K; k++) { float a = fabsf(r[k]); if (a > amax) amax = a; }
        float sa = amax > 0 ? amax / 127.0f : 1.0f, inv = 1.0f / sa;
        int8_t *q = bq + (size_t)i * K;
        for (int k = 0; k < K; k++) q[k] = (int8_t)lrintf(r[k] * inv);
        bsa[i] = sa;
    }
    for (int j = 0; j < N; j++) {
        const int8_t *w = WT + (size_t)j * K;
        float sj = s[j];
        for (int i = 0; i < n; i++) {
            float v = (float)dot8(bq + (size_t)i * K, w, K) * bsa[i] * sj;
            float *o = out + (size_t)i * N + j;
            *o = add ? *o + v : v;
        }
    }
}

/* feat [n][F], cat [n], typ [n] → logits [9]; zwraca 0 */
int mlk_forward(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits) {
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
        mm(bh, n, d, M.wq[l][0], M.ws[l][0], 3 * d, bh2, 0); /* bh2 [n][3d] */
        float *att = bh;                                     /* [n][d] head output */
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < n; i++) {
                const float *q = bh2 + i * 3 * d + h * dh;
                float mx = -1e30f;
                for (int j = 0; j < n; j++) {
                    const float *kk = bh2 + j * 3 * d + d + h * dh;
                    float s = 0;
                    for (int e = 0; e < dh; e++) s += q[e] * kk[e];
                    s *= scale;
                    ba[j] = s;
                    if (s > mx) mx = s;
                }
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
        mm(att, n, d, M.wq[l][1], M.ws[l][1], d, x, 1);
        ln(x, bh, n, d, M.g2[l], M.b2[l]);
        mm(bh, n, d, M.wq[l][2], M.ws[l][2], 4 * d, bh2, 0);
        for (int k = 0; k < n * 4 * d; k++) if (bh2[k] < 0) bh2[k] = 0;
        mm(bh2, n, 4 * d, M.wq[l][3], M.ws[l][3], d, x, 1);
    }
    float z[1024];
    ln(x, z, 1, d, M.gf, M.bf);
    for (int a = 0; a < 9; a++) {
        float s = 0;
        for (int k = 0; k < d; k++) s += z[k] * M.pi[k * 9 + a];
        logits[a] = s;
    }
    return 0;
}
