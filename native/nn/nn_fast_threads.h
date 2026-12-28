/* Worker threads of the fast forward (nn_fast.h). mlk_threads(T) starts T - 1 workers. A layer has two steps, each cut into
 * tasks that the threads take from a shared counter: chunks of tokens (the previous layer after q, k, v, then q, k, v of
 * this one) and heads (keys and values of all tokens). A barrier follows each step. Every task writes only its own rows or
 * its own head with the code of the single-threaded forward, so the logits do not depend on the number of threads. */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HANDLE nf_sem;
static void nf_sem_init(nf_sem *s) { *s = CreateSemaphoreA(NULL, 0, 1, NULL); }
static void nf_sem_post(nf_sem *s) { ReleaseSemaphore(*s, 1, NULL); }
static void nf_sem_wait(nf_sem *s) { WaitForSingleObject(*s, INFINITE); }
static void nf_yield(void) { SwitchToThread(); }
#else
#include <pthread.h>
#include <sched.h>
typedef struct { pthread_mutex_t m; pthread_cond_t c; int v; } nf_sem;
static void nf_sem_init(nf_sem *s) { pthread_mutex_init(&s->m, NULL); pthread_cond_init(&s->c, NULL); s->v = 0; }
static void nf_sem_post(nf_sem *s) { pthread_mutex_lock(&s->m); s->v++; pthread_cond_signal(&s->c); pthread_mutex_unlock(&s->m); }
static void nf_sem_wait(nf_sem *s) {
    pthread_mutex_lock(&s->m);
    while (s->v == 0) pthread_cond_wait(&s->c, &s->m);
    s->v--;
    pthread_mutex_unlock(&s->m);
}
static void nf_yield(void) { sched_yield(); }
#endif

#define NF_AL64 __attribute__((aligned(64)))
static int nf_min = 40;      /* fewer tokens: the calling thread alone */
static int nf_spin;          /* pauses a worker spins for the next forward before it sleeps (0: sleeps at once, < 0: never sleeps) */
static int nf_started = 1;   /* threads that exist, with the caller */
static struct { unsigned go; int asleep; nf_sem s; } NF_AL64 nf_w[NF_MAXT]; /* go: forwards given to the worker */
static struct { int v; } NF_AL64 nf_ctr[2 * MAXL]; /* next task of every step */
static int nf_in NF_AL64;    /* threads that reached the current barrier */
static unsigned nf_gen NF_AL64; /* barriers passed */

/* one step of waiting: a pause, after a long wait the core goes to another thread (fewer free cores than threads) */
static inline void nf_relax(int *k) {
    if (*k < 2000) { ++*k; _mm_pause(); }
    else nf_yield();
}

static void nf_barrier(int T) {
    unsigned g = __atomic_load_n(&nf_gen, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&nf_in, 1, __ATOMIC_ACQ_REL) == T) {
        __atomic_store_n(&nf_in, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&nf_gen, g + 1, __ATOMIC_RELEASE);
        return;
    }
    int k = 0;
    while (__atomic_load_n(&nf_gen, __ATOMIC_ACQUIRE) == g) nf_relax(&k);
}

static inline int nf_take(int step) { return __atomic_fetch_add(&nf_ctr[step].v, 1, __ATOMIC_RELAXED); }

static void nf_part(int tid) {
    int n = job.n, T = job.T, c = job.c, L = M.L, full = M.full, d = M.d, H = M.H, dh = d / H, ld = (n + 7) & ~7, nc = (n + c - 1) / c;
    uint8_t *p = nf_scr + nf_stride * tid;
    size_t R = nf_rows, D = d;
    Ctx C, *Q = &C;
#define NF_CUT(f, bytes) C.f = (void *)p; p += ((bytes) + 63) & ~(size_t)63
    NF_CUT(hi, 4 * R * D); NF_CUT(lo, 4 * R * D); NF_CUT(q16, 8 * R * D); NF_CUT(L, 4 * R * D + 16); NF_CUT(cnt, 4 * R);
    NF_CUT(sa, 4 * R); NF_CUT(t, 32 * D); NF_CUT(s, 32 * (size_t)ld); NF_CUT(h, 4 * R * D); NF_CUT(m, 16 * R * D);
#undef NF_CUT
    C.v = nf_v;
    C.tid = tid;
    for (int l = 0; l < L; l++) {
        for (int j; (j = nf_take(2 * l)) < nc;) {
            int i0 = j * c, r = n - i0 < c ? n - i0 : c;
            float *x = bx + (size_t)i0 * d, *b = bh2 + (size_t)i0 * 3 * d;
            if (l > full) { if (!j) nf_rest(Q, x, b, n, 1, l - 1, 0); } /* layer l - 1: token 0 only */
            else if (l) nf_rest(Q, x, b, n, r, l - 1, 0);
            else nf_embed(job.feat + (size_t)i0 * M.F, job.cat + i0, job.typ + i0, r, d, x);
            nf_qkv(Q, x, b, r, l, l < full ? 0 : j ? 1 : 2);
        }
        nf_barrier(T);
        for (int e; (e = nf_take(2 * l + 1)) < H;) {
            nf_keys(bh2 + d + e * dh, n, 3 * d, dh, bkt + (size_t)e * dh * ld, ld);
            nf_pack(nf_v + (size_t)e * n * dh, bh2, n, d, dh, e);
        }
        nf_barrier(T);
        TPT(T_KT);
    }
    if (tid) return;
    nf_rest(Q, bx, bh2, n, 1, L - 1, 0); /* last layer: token 0 only */
    nf_ln(Q, bx, bh, 1, d, M.gf, M.bf);
}

static void nf_worker(int tid) {
    for (unsigned seen = 0;; seen++) {
        for (int k = 0; __atomic_load_n(&nf_w[tid].go, __ATOMIC_ACQUIRE) == seen;) {
            int s = __atomic_load_n(&nf_spin, __ATOMIC_RELAXED);
            if (s < 0 || k < s) { nf_relax(&k); continue; }
            __atomic_store_n(&nf_w[tid].asleep, 1, __ATOMIC_SEQ_CST);
            /* given a forward meanwhile and not posted: nobody will post, so do not wait */
            if (__atomic_load_n(&nf_w[tid].go, __ATOMIC_SEQ_CST) != seen && __atomic_exchange_n(&nf_w[tid].asleep, 0, __ATOMIC_SEQ_CST)) break;
            nf_sem_wait(&nf_w[tid].s);
        }
        nf_part(tid);
    }
}
#ifdef _WIN32
static DWORD WINAPI nf_main(LPVOID p) { nf_worker((int)(intptr_t)p); return 0; }
#else
static void *nf_main(void *p) { nf_worker((int)(intptr_t)p); return NULL; }
#endif

/* a worker reads nothing shared after its last barrier, so the caller may load another model right after the forward */
static void nf_run(void) {
    int T = job.T;
    job.c = 3 * (job.n / (9 * T) > 0 ? job.n / (9 * T) : 1); /* about 3 chunks per thread; the dense tiles take 3 tokens */
    for (int s = 0; s < 2 * M.L; s++) nf_ctr[s].v = 0;
    for (int t = 1; t < T; t++) {
        __atomic_store_n(&nf_w[t].go, nf_w[t].go + 1, __ATOMIC_SEQ_CST);
        if (__atomic_exchange_n(&nf_w[t].asleep, 0, __ATOMIC_SEQ_CST)) nf_sem_post(&nf_w[t].s);
    }
    nf_part(0);
}

/* threads of the forward, 1..NF_MAXT (1: no workers, the default); returns the number in use; other values only read.
 * The workers do not survive fork(): after it the forward of the child waits for them forever, so fork before the first call
 * with t > 1 or start the child with exec. */
API int mlk_threads(int t) {
    if (t < 1 || t > NF_MAXT) return nthr;
    while (nf_started < t) {
        nf_sem_init(&nf_w[nf_started].s);
#ifdef _WIN32
        HANDLE h = CreateThread(NULL, 0, nf_main, (LPVOID)(intptr_t)nf_started, 0, NULL);
        if (!h) break;
        CloseHandle(h);
#else
        pthread_t h;
        if (pthread_create(&h, NULL, nf_main, (void *)(intptr_t)nf_started)) break;
        pthread_detach(h);
#endif
        nf_started++;
    }
    nthr = t < nf_started ? t : nf_started;
    cap_n = 0; /* buffers of every thread: allocated again on the next forward */
    return nthr;
}

/* trials: tokens from which the workers help, and nf_spin */
API void mlk_threads_set(int min, int spin) {
    nf_min = min;
    if (spin > 2000) spin = 2000;
    __atomic_store_n(&nf_spin, spin, __ATOMIC_RELAXED);
}
