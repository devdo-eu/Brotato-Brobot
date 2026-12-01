/* C kernel of the S3 shop model: the same computation as harness/shop_model.forward (numpy float32) without numpy, for
 * BotPlayer.exe (the RL CPU type buys with the shop model). The caller passes the dequantized weights (float32, as
 * shop_model.load) as one contiguous buffer in the order of nn_shop.order; the function has no global state shared with
 * the movement model in nn_move.c (same library botplayer_nn.dll).
 * Dot products are summed in double and rounded to float once per result; bias additions, LayerNorm and softmax in
 * float in the order of shop_model.forward. numpy (sgemm) sums in float32 in another order, so the logits differ by about
 * 1e-6 relative; the decision (argmax after the mask) can differ only on a tie at that level. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

#define MS_T 64
#define MS_D 128
#define MS_MAXL 4
#define MS_MAXF 256

/* y[t][j] = (float)(x[t] · W[j]) + b[j]; W in the torch layout [N][K] */
static void ms_lin(const float *x, int n, int K, const float *W, const float *b, int N, float *y) {
    for (int t = 0; t < n; t++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            const float *xr = x + (size_t)t * K, *wr = W + (size_t)j * K;
            for (int k = 0; k < K; k++) acc += (double)xr[k] * (double)wr[k];
            float m = (float)acc;
            y[(size_t)t * N + j] = b ? m + b[j] : m;
        }
}

static void ms_ln(const float *x, int n, int d, const float *g, const float *b, float *y) {
    for (int t = 0; t < n; t++) {
        const float *r = x + (size_t)t * d;
        double s = 0.0;
        for (int i = 0; i < d; i++) s += r[i];
        float m = (float)(s / d);
        double sv = 0.0;
        for (int i = 0; i < d; i++) {
            float e = r[i] - m;
            sv += (double)e * e;
        }
        float v = (float)(sv / d);
        float den = sqrtf(v + 1e-5f);
        for (int i = 0; i < d; i++) y[(size_t)t * d + i] = (r[i] - m) / den * g[i] + b[i];
    }
}

/* One state: cat, ids [T], X [T][F], tm [T] (1 = token present) -> logits [16] (buy 0-3, lock 0-3, reroll, go,
 * discard 0-5; N_W = 6, N_O = 4 as in shop_encode). n_emb: rows of emb.weight (an id out of range is an error).
 * Returns 0, or a negative code on bad dimensions. */
API int mls_forward(const float *Wb, int d, int L, int H, int F, int n_emb, int n_cat, int T, const int32_t *cat,
                    const int32_t *ids, const float *X, const int32_t *tm, float *logits) {
    if (d <= 0 || d > MS_D || L <= 0 || L > MS_MAXL || H <= 0 || d % H || F <= 0 || F > MS_MAXF || T < 11 || T > MS_T)
        return -1;
    static float h[MS_T * MS_D], x[MS_T * MS_D], qkv[MS_T * 3 * MS_D], att[MS_T * MS_D], tmp[MS_T * MS_D],
        mlp[MS_T * 4 * MS_D], to[MS_T * 3];
    const float *p = Wb;
    const float *inpW = p; p += (size_t)d * F;
    const float *inpB = p; p += d;
    const float *emb = p; p += (size_t)n_emb * d;
    const float *catW = p; p += (size_t)n_cat * d;
    for (int t = 0; t < T; t++)
        if (ids[t] < 0 || ids[t] >= n_emb || cat[t] < 0 || cat[t] >= n_cat) return -2;
    ms_lin(X, T, F, inpW, inpB, d, h);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < d; i++) {
            float a = h[(size_t)t * d + i] + emb[(size_t)ids[t] * d + i];
            h[(size_t)t * d + i] = a + catW[(size_t)cat[t] * d + i];
        }
    int dh = d / H;
    float sc = sqrtf((float)dh);
    for (int l = 0; l < L; l++) {
        const float *ipW = p; p += (size_t)3 * d * d;
        const float *ipB = p; p += 3 * d;
        const float *opW = p; p += (size_t)d * d;
        const float *opB = p; p += d;
        const float *l1W = p; p += (size_t)4 * d * d;
        const float *l1B = p; p += 4 * d;
        const float *l2W = p; p += (size_t)4 * d * d;
        const float *l2B = p; p += d;
        const float *n1g = p; p += d;
        const float *n1b = p; p += d;
        const float *n2g = p; p += d;
        const float *n2b = p; p += d;
        ms_ln(h, T, d, n1g, n1b, x);
        ms_lin(x, T, d, ipW, ipB, 3 * d, qkv);
        for (int hh = 0; hh < H; hh++) {
            int o = hh * dh;
            for (int i = 0; i < T; i++) {
                float s[MS_T], mx = -INFINITY;
                const float *q = qkv + (size_t)i * 3 * d + o;
                for (int j = 0; j < T; j++) {
                    if (!tm[j]) {
                        s[j] = -1e9f;
                    } else {
                        const float *k = qkv + (size_t)j * 3 * d + d + o;
                        double acc = 0.0;
                        for (int e = 0; e < dh; e++) acc += (double)q[e] * (double)k[e];
                        s[j] = (float)acc / sc;
                    }
                    if (s[j] > mx) mx = s[j];
                }
                double sum = 0.0;
                for (int j = 0; j < T; j++) {
                    s[j] = expf(s[j] - mx);
                    sum += s[j];
                }
                float fs = (float)sum;
                for (int j = 0; j < T; j++) s[j] /= fs;
                for (int e = 0; e < dh; e++) {
                    double acc = 0.0;
                    for (int j = 0; j < T; j++) acc += (double)s[j] * (double)qkv[(size_t)j * 3 * d + 2 * d + o + e];
                    att[(size_t)i * d + o + e] = (float)acc;
                }
            }
        }
        ms_lin(att, T, d, opW, NULL, d, tmp);
        for (int t = 0; t < T * d; t++) h[t] = (h[t] + tmp[t]) + opB[t % d];
        ms_ln(h, T, d, n2g, n2b, x);
        ms_lin(x, T, d, l1W, l1B, 4 * d, mlp);
        for (int t = 0; t < T * 4 * d; t++)
            if (!(mlp[t] > 0.0f)) mlp[t] = 0.0f;
        ms_lin(mlp, T, 4 * d, l2W, NULL, d, tmp);
        for (int t = 0; t < T * d; t++) h[t] = (h[t] + tmp[t]) + l2B[t % d];
    }
    const float *nfg = p; p += d;
    const float *nfb = p; p += d;
    const float *tokW = p; p += (size_t)3 * d;
    const float *tokB = p; p += 3;
    const float *glW = p; p += (size_t)2 * d;
    const float *glB = p; p += 2;
    ms_ln(h, T, d, nfg, nfb, x);
    ms_lin(x, T, d, tokW, tokB, 3, to);
    float g[2];
    ms_lin(x, 1, d, glW, glB, 2, g);
    const int NW = 6, NO = 4, off = 1 + 6;
    for (int s = 0; s < NO; s++) {
        logits[s] = to[(off + s) * 3 + 0];
        logits[NO + s] = to[(off + s) * 3 + 1];
    }
    logits[8] = g[0];
    logits[9] = g[1];
    for (int k = 0; k < NW; k++) logits[10 + k] = to[(1 + k) * 3 + 0];
    return 0;
}

API int mls_blob_len(int d, int L, int F, int n_emb, int n_cat) {
    return d * F + d + n_emb * d + n_cat * d + L * (3 * d * d + 3 * d + d * d + d + 4 * d * d + 4 * d + 4 * d * d + d + 4 * d) +
           2 * d + 3 * d + 3 + 2 * d + 2;
}
