/* eca-neighbors' exact search: each row's k nearest other rows of X (n rows x d dimensions, float32). Exact: the
 * k nearest are those with the smallest squared distance computed in double (sum over the dimensions, in order, of
 * (x - y)^2), ties to the lower row; the distances returned are the square roots of those sums. The search finds
 * candidates with float32 distances ||x||^2 + ||y||^2 - 2 x.y (AVX2, 6 rows x 16 candidates per pass) and keeps every
 * candidate the float32 error bound cannot rule out, so the result depends neither on the number of threads nor on
 * the k-means cells that order and prune the search.
 *
 * Search: the rows are grouped into k-means cells, rows of a cell sorted by distance to its centre (rho), largest
 * first. A block of rows of one cell visits the cells nearest first; for a cell b, a row q needs only its rows with
 * rho >= |q - c_b| - r (triangle inequality, r = an upper bound of q's k-th distance): a prefix. Candidates under q's
 * threshold go into q's buffer (AVX2 compress store); when it fills, a selection of the (k+1)-th smallest (q itself
 * is a candidate) tightens the threshold.
 *
 * Ported from eca-doublet's knn_count.h (2026-12-06; the search and its bounds unchanged), which counts the simulated
 * doublets among the neighbours; here the last step returns the neighbours and their distances. */
#ifndef ECA_NEIGHBORS_KNN_H
#define ECA_NEIGHBORS_KNN_H

#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define EN_W 16 /* candidates per group: two AVX2 vectors */
#define EN_R 6  /* points per pass */

static int32_t en_lut[256][8]; /* lanes of each 8-bit mask, set bits first: AVX2 compress store */

static void en_lut_init(void) {
    for (int m = 0; m < 256; m++) {
        int c = 0;
        for (int b = 0; b < 8; b++)
            if (m >> b & 1) en_lut[m][c++] = b;
        while (c < 8) en_lut[m][c++] = 0;
    }
}

/* dot products of EN_R points (q[r], d floats each) with the 16 candidates of group g (d x 16 floats) */
static inline void en_dots(const float *const *q, const float *g, int d, __m256 *a) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0, a8 = a0,
           a9 = a0, a10 = a0, a11 = a0;
    const float *q0 = q[0], *q1 = q[1], *q2 = q[2], *q3 = q[3], *q4 = q[4], *q5 = q[5];
    for (int t = 0; t < d; t++) {
        __m256 c0 = _mm256_load_ps(g + 16 * t), c1 = _mm256_load_ps(g + 16 * t + 8), b;
        b = _mm256_broadcast_ss(q0 + t); a0 = _mm256_fmadd_ps(b, c0, a0); a1 = _mm256_fmadd_ps(b, c1, a1);
        b = _mm256_broadcast_ss(q1 + t); a2 = _mm256_fmadd_ps(b, c0, a2); a3 = _mm256_fmadd_ps(b, c1, a3);
        b = _mm256_broadcast_ss(q2 + t); a4 = _mm256_fmadd_ps(b, c0, a4); a5 = _mm256_fmadd_ps(b, c1, a5);
        b = _mm256_broadcast_ss(q3 + t); a6 = _mm256_fmadd_ps(b, c0, a6); a7 = _mm256_fmadd_ps(b, c1, a7);
        b = _mm256_broadcast_ss(q4 + t); a8 = _mm256_fmadd_ps(b, c0, a8); a9 = _mm256_fmadd_ps(b, c1, a9);
        b = _mm256_broadcast_ss(q5 + t); a10 = _mm256_fmadd_ps(b, c0, a10); a11 = _mm256_fmadd_ps(b, c1, a11);
    }
    a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4; a[5] = a5;
    a[6] = a6; a[7] = a7; a[8] = a8; a[9] = a9; a[10] = a10; a[11] = a11;
}

/* float32 squared distances of EN_R points to the 16 candidates of group g: (nq + nc) - 2 dot, one rounding */
static inline void en_dist(const float *const *q, const float *nq, const float *g, const float *gn, int d, __m256 *o) {
    __m256 a[2 * EN_R], two = _mm256_set1_ps(2.0f), n0 = _mm256_load_ps(gn), n1 = _mm256_load_ps(gn + 8);
    en_dots(q, g, d, a);
    for (int r = 0; r < EN_R; r++) {
        __m256 s = _mm256_set1_ps(nq[r]);
        o[2 * r] = _mm256_fnmadd_ps(two, a[2 * r], _mm256_add_ps(n0, s));
        o[2 * r + 1] = _mm256_fnmadd_ps(two, a[2 * r + 1], _mm256_add_ps(n1, s));
    }
}

static inline int en_put3(__m256 uv, __m256 lv, __m256i iv, int mask, float *bu, float *bl, int32_t *bi, int cnt) {
    __m256i p = _mm256_loadu_si256((const __m256i *)en_lut[mask]);
    _mm256_storeu_ps(bu + cnt, _mm256_permutevar8x32_ps(uv, p));
    _mm256_storeu_ps(bl + cnt, _mm256_permutevar8x32_ps(lv, p));
    _mm256_storeu_si256((__m256i *)(bi + cnt), _mm256_permutevar8x32_epi32(iv, p));
    return cnt + __builtin_popcount(mask);
}

static inline void en_swapf(float *a, float *b) { float t = *a; *a = *b; *b = t; }

/* the r-th smallest (0-based) of a[0..m), reordering a */
static float en_select(float *a, int m, int r) {
    int lo = 0, hi = m - 1;
    while (hi > lo) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] < a[lo]) en_swapf(a + mid, a + lo);
        if (a[hi] < a[lo]) en_swapf(a + hi, a + lo);
        if (a[hi] < a[mid]) en_swapf(a + hi, a + mid);
        float p = a[mid];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { en_swapf(a + i, a + j); i++; j--; }
        }
        if (r <= j) hi = j;
        else if (r >= i) lo = i;
        else return a[r];
    }
    return a[lo];
}

static inline float en_up(double x) { /* the float nearest above x */
    float f = (float)x;
    return (double)f < x ? nextafterf(f, INFINITY) : f;
}

static inline float en_down(double x) {
    float f = (float)x;
    return (double)f > x ? nextafterf(f, -INFINITY) : f;
}

static inline double en_d64(const float *x, const float *y, int d) {
    double s = 0;
    for (int t = 0; t < d; t++) {
        double u = (double)x[t] - (double)y[t];
        s += u * u;
    }
    return s;
}

/* squared norm in double, rounded to float */
static inline float en_norm(const float *x, int d) {
    double s = 0;
    for (int t = 0; t < d; t++) s += (double)x[t] * (double)x[t];
    return (float)s;
}

/* rows x d (row-major) into groups of 16: g x d x 16 floats, norms (+inf in padding) and ids (-1 in padding) */
static void en_pack(const float *x, const int32_t *ids, int rows, int d, float *P, float *PN, int32_t *PI) {
    int ng = (rows + EN_W - 1) / EN_W;
    memset(P, 0, sizeof(float) * (size_t)ng * d * EN_W);
    for (int i = 0; i < ng * EN_W; i++) {
        int g = i / EN_W, l = i % EN_W;
        if (i < rows) {
            for (int t = 0; t < d; t++) P[((size_t)g * d + t) * EN_W + l] = x[(size_t)i * d + t];
            PN[i] = en_norm(x + (size_t)i * d, d);
            if (PI) PI[i] = ids ? ids[i] : i;
        } else {
            PN[i] = INFINITY;
            if (PI) PI[i] = -1;
        }
    }
}

static const float en_zero_row[1024]; /* query rows past the end of a block (d <= 1024) */

/* nearest centre of each of n rows (lowest centre on ties) among C centres packed by en_pack */
static void en_assign(const float *x, int n, int d, const float *CP, const float *CPN, int C, int *out, int threads) {
    int ng = (C + EN_W - 1) / EN_W, ntile = (n + EN_R - 1) / EN_R;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int tile = 0; tile < ntile; tile++) {
        const float *q[EN_R];
        float nq[EN_R], best[EN_R];
        int arg[EN_R];
        for (int r = 0; r < EN_R; r++) {
            int i = tile * EN_R + r;
            q[r] = i < n ? x + (size_t)i * d : en_zero_row;
            nq[r] = i < n ? en_norm(q[r], d) : 0;
            best[r] = INFINITY;
            arg[r] = 0;
        }
        for (int g = 0; g < ng; g++) {
            __m256 o[2 * EN_R];
            float v[2 * EN_R * 8];
            en_dist(q, nq, CP + (size_t)g * d * EN_W, CPN + g * EN_W, d, o);
            for (int j = 0; j < 2 * EN_R; j++) _mm256_storeu_ps(v + 8 * j, o[j]);
            for (int r = 0; r < EN_R; r++)
                for (int l = 0; l < EN_W; l++)
                    if (v[r * EN_W + l] < best[r]) { best[r] = v[r * EN_W + l]; arg[r] = g * EN_W + l; }
        }
        for (int r = 0; r < EN_R; r++)
            if (tile * EN_R + r < n) out[tile * EN_R + r] = arg[r];
    }
}

static uint64_t en_rand(uint64_t *s) { /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

typedef struct { double rho; int32_t id; } en_rid;

static int en_cmp_rid(const void *a, const void *b) { /* rho descending, then id */
    const en_rid *x = a, *y = b;
    if (x->rho != y->rho) return x->rho > y->rho ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

typedef struct { double key; int32_t c; } en_key;

static int en_cmp_key(const void *a, const void *b) {
    const en_key *x = a, *y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return (x->c > y->c) - (x->c < y->c);
}

typedef struct { double d; int32_t id; } en_did;

static int en_cmp_did(const void *a, const void *b) {
    const en_did *x = a, *y = b;
    if (x->d != y->d) return x->d < y->d ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/* tau: the (k+1)-th smallest upper bound among a row's candidates (itself among them once its cell has been
 * searched), so an upper bound of its k-th distance to another row; candidates whose lower bound exceeds it go. When
 * the float32 bounds are too wide to free room in the buffer (many duplicates, rows far from the origin), the
 * candidates are ranked by their double distance and the k + 1 nearest by (distance, row) stay, with bounds that
 * distance rounded outwards: the others cannot be among the k nearest other rows. */
static float en_tighten(float *bu, float *bl, int32_t *bi, int *cnt, int k, float *scr, int B, const float *X,
                        const float *xs, int d, en_did *band) {
    int c = *cnt, j = 0;
    memcpy(scr, bu, sizeof(float) * c);
    float t = en_select(scr, c, k);
    for (int e = 0; e < c; e++)
        if (bl[e] <= t) { bu[j] = bu[e]; bl[j] = bl[e]; bi[j++] = bi[e]; }
    if (j > B - 2 * EN_W) {
        for (int e = 0; e < j; e++) {
            band[e].id = bi[e];
            band[e].d = en_d64(xs, X + (size_t)bi[e] * d, d);
        }
        qsort(band, j, sizeof(en_did), en_cmp_did);
        j = k + 1;
        for (int e = 0; e < j; e++) {
            bi[e] = band[e].id;
            bu[e] = en_up(band[e].d);
            bl[e] = en_down(band[e].d);
        }
        t = bu[k];
    }
    *cnt = j;
    return t;
}

static void *en_alloc(size_t bytes) { /* 64-byte aligned, at least 64 bytes */
    size_t b = (bytes + 63) / 64 * 64;
    return aligned_alloc(64, b ? b : 64);
}

static double en_now(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return 0;
#endif
}

/* Rows ids[0..rows) of X (row-major, d floats each) into groups of 16, as en_pack */
static void en_pack_rows(const float *X, const int32_t *ids, int rows, int d, float *P, float *PN, int32_t *PI) {
    int ng = (rows + EN_W - 1) / EN_W;
    memset(P, 0, sizeof(float) * (size_t)ng * d * EN_W);
    for (int i = 0; i < ng * EN_W; i++) {
        int g = i / EN_W, l = i % EN_W;
        if (i < rows) {
            const float *x = X + (size_t)ids[i] * d;
            for (int t = 0; t < d; t++) P[((size_t)g * d + t) * EN_W + l] = x[t];
            PN[i] = en_norm(x, d);
            PI[i] = ids[i];
        } else {
            PN[i] = INFINITY;
            PI[i] = -1;
        }
    }
}

/* A stable counting sort of m keys in [0, C): off[0..C] the start of each key's run, ord[0..m) the items in key
 * order, each run in item order. Threads count and fill contiguous ranges of items; the result is the same for
 * any number of threads. Returns -1 when out of memory. */
static int en_bucket(const int *key, int m, int C, int *off, int *ord, int threads) {
    if (threads > m) threads = m > 0 ? m : 1;
    int *cnt = calloc((size_t)threads * C, sizeof(int));
    if (!cnt) return -1;
#pragma omp parallel num_threads(threads)
    {
#ifdef _OPENMP
        int t = omp_get_thread_num();
#else
        int t = 0;
#endif
        int a = (int)((int64_t)m * t / threads), b = (int)((int64_t)m * (t + 1) / threads);
        int *ct = cnt + (size_t)t * C;
        for (int i = a; i < b; i++) ct[key[i]]++;
#pragma omp barrier
#pragma omp single
        {
            int pos = 0;
            for (int c = 0; c < C; c++) {
                off[c] = pos;
                for (int u = 0; u < threads; u++) {
                    int v = cnt[(size_t)u * C + c];
                    cnt[(size_t)u * C + c] = pos;
                    pos += v;
                }
            }
            off[C] = pos;
        }
        for (int i = a; i < b; i++) ord[ct[key[i]]++] = i;
    }
    free(cnt);
    return 0;
}

/* acc[c] = the sum, in double, of the rows of x in cell c (asg) in row order (the order of a serial loop over the
 * rows), cnum[c] their number; cells in parallel. Returns -1 when out of memory. */
static int en_cell_sums(const float *x, int m, int d, const int *asg, int C, double *acc, int *cnum, int threads) {
    int *off = malloc(sizeof(int) * (C + 1)), *ord = malloc(sizeof(int) * (m > 0 ? m : 1));
    if (!off || !ord || en_bucket(asg, m, C, off, ord, threads)) { free(off); free(ord); return -1; }
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int c = 0; c < C; c++) {
        double *a = acc + (size_t)c * d;
        memset(a, 0, sizeof(double) * d);
        for (int j = off[c]; j < off[c + 1]; j++)
            for (int t = 0; t < d; t++) a[t] += x[(size_t)ord[j] * d + t];
        cnum[c] = off[c + 1] - off[c];
    }
    free(off);
    free(ord);
    return 0;
}

/* The index of the search: the rows in k-means cells; a cell's rows by rho (distance to its centre) descending,
 * then by row, at sorted positions co[c] .. co[c + 1); packed in groups of 16 from group cg0[c]. */
typedef struct {
    int n, d, C, ngc;
    int *co, *cnum, *cg0;
    float *cen, *CP, *CPN;     /* centres, C x d, and packed by en_pack */
    float *P, *PN, *QN;        /* packed rows; QN[p]: the norm of the row at sorted position p */
    int32_t *PI, *qid;         /* qid[p]: the row at sorted position p */
    double *rho;
} en_index;

static void en_index_free(en_index *ix) {
    free(ix->co); free(ix->cnum); free(ix->cg0); free(ix->cen); free(ix->CP); free(ix->CPN);
    free(ix->P); free(ix->PN); free(ix->QN); free(ix->PI); free(ix->qid); free(ix->rho);
    memset(ix, 0, sizeof(*ix));
}

/* k-means cells: C = n / cell centres drawn without replacement, Lloyd on a sample of up to 32 C rows, every row to
 * its nearest centre, the centres as the means of their rows, empty cells dropped; then the rows sorted and packed.
 * Returns 0, or -1 when out of memory. */
static int en_index_build(const float *X, int n, int d, int cell, int threads, en_index *ix) {
    memset(ix, 0, sizeof(*ix));
    ix->n = n;
    ix->d = d;
    int C = n / cell;
    if (C < 1) C = 1;
    int ms = 32 * C < n ? 32 * C : n;
    int ret = -1;
    int32_t *perm = malloc(sizeof(int32_t) * n);
    int *asg = malloc(sizeof(int) * n), *cnum = calloc(C, sizeof(int));
    float *cen = en_alloc(sizeof(float) * (size_t)C * d), *smp = en_alloc(sizeof(float) * (size_t)ms * d);
    double *acc = malloc(sizeof(double) * (size_t)C * d);
    int ngc = (C + EN_W - 1) / EN_W;
    float *CP = en_alloc(sizeof(float) * (size_t)ngc * d * EN_W), *CPN = en_alloc(sizeof(float) * ngc * EN_W);
    en_rid *rid = NULL;
    int *co = NULL;
    if (!perm || !asg || !cnum || !cen || !smp || !acc || !CP || !CPN) goto done;
    uint64_t seed = 0x5C2B1E7ull;
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = 0; i < ms; i++) { /* partial Fisher-Yates: perm[0..ms) a sample without replacement */
        int j = i + (int)(en_rand(&seed) % (uint64_t)(n - i));
        int32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (int i = 0; i < ms; i++) memcpy(smp + (size_t)i * d, X + (size_t)perm[i] * d, sizeof(float) * d);
    memcpy(cen, smp, sizeof(float) * (size_t)C * d);
    for (int it = 0; it < 4 && C > 1; it++) {
        en_pack(cen, NULL, C, d, CP, CPN, NULL);
        en_assign(smp, ms, d, CP, CPN, C, asg, threads);
        if (en_cell_sums(smp, ms, d, asg, C, acc, cnum, threads)) goto done;
        for (int c = 0; c < C; c++)
            if (cnum[c])
                for (int t = 0; t < d; t++) cen[(size_t)c * d + t] = (float)(acc[(size_t)c * d + t] / cnum[c]);
    }
    if (C > 1) {
        en_pack(cen, NULL, C, d, CP, CPN, NULL);
        en_assign(X, n, d, CP, CPN, C, asg, threads);
    } else
        memset(asg, 0, sizeof(int) * n);
    if (en_cell_sums(X, n, d, asg, C, acc, cnum, threads)) goto done;
    { /* drop empty cells */
        int c2 = 0;
        int *map = perm; /* reuse as scratch: old cell -> new */
        for (int c = 0; c < C; c++) {
            map[c] = cnum[c] ? c2 : -1;
            if (cnum[c]) {
                for (int t = 0; t < d; t++) cen[(size_t)c2 * d + t] = (float)(acc[(size_t)c * d + t] / cnum[c]);
                cnum[c2++] = cnum[c];
            }
        }
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < n; i++) asg[i] = map[asg[i]];
        C = c2;
    }
    ngc = (C + EN_W - 1) / EN_W;
    en_pack(cen, NULL, C, d, CP, CPN, NULL);
    /* rows sorted by cell (in row order), then within a cell by rho descending */
    co = ix->co = malloc(sizeof(int) * (C + 1));
    ix->cg0 = malloc(sizeof(int) * (C + 1));
    rid = malloc(sizeof(en_rid) * n);
    ix->qid = malloc(sizeof(int32_t) * n);
    if (!ix->co || !ix->cg0 || !rid || !ix->qid) goto done;
    if (en_bucket(asg, n, C, co, ix->qid, threads)) goto done;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < n; p++) {
        int i = ix->qid[p];
        rid[p].id = i;
        rid[p].rho = sqrt(en_d64(X + (size_t)i * d, cen + (size_t)asg[i] * d, d));
    }
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int c = 0; c < C; c++) qsort(rid + co[c], cnum[c], sizeof(en_rid), en_cmp_rid);
    ix->cg0[0] = 0;
    for (int c = 0; c < C; c++) ix->cg0[c + 1] = ix->cg0[c] + (cnum[c] + EN_W - 1) / EN_W;
    size_t ng = ix->cg0[C];
    ix->P = en_alloc(sizeof(float) * ng * d * EN_W);
    ix->PN = en_alloc(sizeof(float) * ng * EN_W);
    ix->PI = en_alloc(sizeof(int32_t) * ng * EN_W);
    ix->QN = en_alloc(sizeof(float) * n);
    ix->rho = malloc(sizeof(double) * n);
    if (!ix->P || !ix->PN || !ix->PI || !ix->QN || !ix->rho) goto done;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < n; p++) {
        ix->qid[p] = rid[p].id;
        ix->rho[p] = rid[p].rho;
        ix->QN[p] = en_norm(X + (size_t)rid[p].id * d, d);
    }
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int c = 0; c < C; c++)
        en_pack_rows(X, ix->qid + co[c], cnum[c], d, ix->P + (size_t)ix->cg0[c] * d * EN_W,
                     ix->PN + (size_t)ix->cg0[c] * EN_W, ix->PI + (size_t)ix->cg0[c] * EN_W);
    ix->C = C;
    ix->ngc = ngc;
    ix->cnum = cnum;
    ix->cen = cen;
    ix->CP = CP;
    ix->CPN = CPN;
    cnum = NULL; cen = NULL; CP = NULL; CPN = NULL;
    ret = 0;
done:
    free(perm); free(asg); free(cnum); free(cen); free(smp); free(acc); free(CP); free(CPN); free(rid);
    if (ret) en_index_free(ix);
    return ret;
}

/* Returns 0, or -1 when out of memory. Output, n x k (input order): each row's k nearest other rows nearest first
 * and their distances, into idx/dist (int64, double) or idx32/dist32 (int32, float); or, with neither, counts: n
 * int32, how many of each row's k nearest other rows are marked (marked: n bytes, 0 or 1), the candidates certainly
 * among the k nearest counted without their double distance. stats (optional, EN_NSTATS int64): candidate pairs
 * computed (x16 lanes, padding included), candidates kept, threshold selections, k-means cells, pairs a prefix per
 * row would compute, then nanoseconds: setup (k-means, packing; wall), and summed over threads: bounds, search,
 * final selection. cell: target rows per k-means cell. */
#define EN_NSTATS 9
static int en_knn(const float *X, int n, int d, int k, int threads, int cell, int64_t *idx, double *dist,
                  int32_t *idx32, float *dist32, const uint8_t *marked, int32_t *counts, int64_t *stats) {
    if (threads < 1) threads = 1;
    if (cell < 16) cell = 16;
    en_lut_init();
    const double mc = (4.0 * d + 8.0) * ldexp(1.0, -24); /* float32 error of a distance <= mc (|x|^2 + |y|^2) */
    const int out = idx || idx32;
    int ret = -1;
    double t_setup = en_now();
    en_index ix;
    int *blk = NULL;
    if (en_index_build(X, n, d, cell, threads, &ix)) return -1;
    const int C = ix.C, ngc = ix.ngc, *co = ix.co, *cnum = ix.cnum, *cg0 = ix.cg0;
    const float *CP = ix.CP, *CPN = ix.CPN, *P = ix.P, *PN = ix.PN, *QN = ix.QN;
    const int32_t *PI = ix.PI, *qid = ix.qid;
    const double *rho = ix.rho;
    /* blocks: up to 256 consecutive rows of one cell */
    int nblk = 0;
    for (int c = 0; c < C; c++) nblk += (cnum[c] + 255) / 256;
    blk = malloc(sizeof(int) * 3 * nblk);
    if (!blk) goto done;
    {
        int b = 0;
        for (int c = 0; c < C; c++) {
            int parts = (cnum[c] + 255) / 256;
            for (int j = 0; j < parts; j++) {
                blk[3 * b] = co[c] + (int)((int64_t)cnum[c] * j / parts);
                blk[3 * b + 1] = co[c] + (int)((int64_t)cnum[c] * (j + 1) / parts);
                blk[3 * b + 2] = c;
                b++;
            }
        }
    }
    const int B = ((2 * (k + 1) + 64) + 15) / 16 * 16, cap = B + 2 * EN_W; /* buffer: tighten past B */
    int maxg = 1; /* groups of 16 rows in the largest cell */
    for (int c = 0; c < C; c++)
        if ((cnum[c] + EN_W - 1) / EN_W > maxg) maxg = (cnum[c] + EN_W - 1) / EN_W;
    const float mcf = (float)mc;
    int64_t s_pairs = 0, s_kept = 0, s_sel = 0, fail = 0, s_need = 0;
    double t_b = 0, t_m = 0, t_f = 0;
    t_setup = en_now() - t_setup;
#pragma omp parallel num_threads(threads) reduction(+ : s_pairs, s_kept, s_sel, fail, s_need, t_b, t_m, t_f)
    {
        /* per point of a block: its candidates' distance bounds (float32 distance -+ its error bound) and ids, and
         * tau, an upper bound of its (k+1)-th distance with itself counted (FLT_MAX: none yet) */
        float *bu = en_alloc(sizeof(float) * 256 * cap), *bl = en_alloc(sizeof(float) * 256 * cap);
        float *scr = en_alloc(sizeof(float) * cap), *tau = malloc(sizeof(float) * 256);
        int32_t *bi = en_alloc(sizeof(int32_t) * 256 * cap);
        int *cnt = malloc(sizeof(int) * 256);
        float *L = en_alloc(sizeof(float) * 256 * (size_t)ngc * EN_W);
        en_key *ord = malloc(sizeof(en_key) * C);
        en_did *band = malloc(sizeof(en_did) * cap);
        int *nrow = malloc(sizeof(int) * 256), *nkey = malloc(sizeof(int) * 256), *srow = malloc(sizeof(int) * 256);
        int *hist = malloc(sizeof(int) * (maxg + 1));
        if (!bu || !bl || !scr || !tau || !bi || !cnt || !L || !ord || !band || !nrow || !nkey || !srow || !hist) fail++;
#pragma omp for schedule(dynamic, 1)
        for (int bb = 0; bb < nblk; bb++) {
            if (fail) continue;
            double t0w = en_now();
            const int p0 = blk[3 * bb], p1 = blk[3 * bb + 1], nr = p1 - p0;
            /* lower bounds of |q - c_b| from float32 distances to the centres */
            for (int t0 = 0; t0 < nr; t0 += EN_R) {
                const float *q[EN_R];
                float nq[EN_R];
                for (int r = 0; r < EN_R; r++) {
                    int ok = t0 + r < nr;
                    q[r] = ok ? X + (size_t)qid[p0 + t0 + r] * d : en_zero_row;
                    nq[r] = ok ? QN[p0 + t0 + r] : 0;
                }
                for (int g = 0; g < ngc; g++) {
                    __m256 o[2 * EN_R];
                    float w[2 * EN_R * 8];
                    en_dist(q, nq, CP + (size_t)g * d * EN_W, CPN + g * EN_W, d, o);
                    for (int j = 0; j < 2 * EN_R; j++) _mm256_storeu_ps(w + 8 * j, o[j]);
                    /* en_down(sqrt(max(w - mc (|q|^2 + |c|^2), 0))) four lanes at a time, the same values as the
                     * scalar expression; the padding lanes past C are written and never read */
                    for (int r = 0; r < EN_R && t0 + r < nr; r++) {
                        const __m256d nqr = _mm256_set1_pd((double)nq[r]), mcv = _mm256_set1_pd(mc);
                        float *Lr = L + (size_t)(t0 + r) * ngc * EN_W + g * EN_W;
                        for (int h = 0; h < EN_W; h += 4) {
                            __m256d cn = _mm256_cvtps_pd(_mm_loadu_ps(CPN + g * EN_W + h));
                            __m256d lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + r * EN_W + h)),
                                                       _mm256_mul_pd(mcv, _mm256_add_pd(nqr, cn)));
                            __m256d s = _mm256_sqrt_pd(_mm256_max_pd(lo, _mm256_setzero_pd()));
                            __m128 f = _mm256_cvtpd_ps(s);
                            __m256 gt = _mm256_castpd_ps(_mm256_cmp_pd(_mm256_cvtps_pd(f), s, _CMP_GT_OQ));
                            __m128 m = _mm_shuffle_ps(_mm256_castps256_ps128(gt), _mm256_extractf128_ps(gt, 1), 0x88);
                            /* rounded above: the float below (f > 0 there, so one less in its bits) */
                            _mm_storeu_ps(Lr + h, _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(f), _mm_castps_si128(m))));
                        }
                    }
                }
            }
            for (int c = 0; c < C; c++) {
                ord[c].key = 0;
                ord[c].c = c;
            }
            for (int r = 0; r < nr; r++) /* row by row: each sum in the same order, read along L's rows */
                for (int c = 0; c < C; c++) ord[c].key += L[(size_t)r * ngc * EN_W + c];
            qsort(ord, C, sizeof(en_key), en_cmp_key);
            for (int r = 0; r < nr; r++) {
                cnt[r] = 0;
                tau[r] = FLT_MAX;
            }
            double t1w = en_now();
            t_b += t1w - t0w;
            for (int oi = 0; oi < C; oi++) {
                const int b = ord[oi].c, nb = cnum[b];
                const double *rb = rho + co[b];
                /* each row's prefix of b in groups of 16 rows: those with rho >= |q - c_b| - r (all of b while the
                 * row has no tau yet); a cell entirely beyond r needs no search. The rows that need any, by groups
                 * needed, most first (counting sort, stable): tiles of 6 rows with similar needs. */
                int nn = 0, top = 0;
                for (int i = 0; i < nr; i++) {
                    int lo = nb;
                    if (tau[i] != FLT_MAX) {
                        /* a row x of b with |q - c_b| - rho_x > sqrt(tau) is farther than tau: skipped */
                        double bound = (double)L[(size_t)i * ngc * EN_W + b] - sqrt((double)tau[i]) * (1 + 1e-6);
                        int hi = nb;
                        lo = 0;
                        if (bound <= rb[0])
                            while (lo < hi) { /* rows with rho >= bound: a prefix */
                                int mid = (lo + hi) / 2;
                                if (rb[mid] >= bound) lo = mid + 1;
                                else hi = mid;
                            }
                    }
                    s_need += lo;
                    if (lo) {
                        int gk = (lo + EN_W - 1) / EN_W;
                        nrow[nn] = i;
                        nkey[nn++] = gk;
                        if (gk > top) top = gk;
                    }
                }
                if (!nn) continue;
                memset(hist, 0, sizeof(int) * (top + 1));
                for (int j = 0; j < nn; j++) hist[nkey[j]]++;
                for (int g = top, pos = 0; g >= 1; g--) { int c = hist[g]; hist[g] = pos; pos += c; }
                for (int j = 0; j < nn; j++) srow[hist[nkey[j]]++] = j;
                for (int t0 = 0; t0 < nn; t0 += EN_R) {
                    const float *q[EN_R];
                    float nq[EN_R], th[EN_R];
                    int rows[EN_R];
                    for (int r = 0; r < EN_R; r++) {
                        int ok = t0 + r < nn;
                        rows[r] = ok ? nrow[srow[t0 + r]] : -1;
                        q[r] = ok ? X + (size_t)qid[p0 + rows[r]] * d : en_zero_row;
                        nq[r] = ok ? QN[p0 + rows[r]] : 0;
                        th[r] = ok ? tau[rows[r]] : -FLT_MAX;
                    }
                    const int g1 = cg0[b] + nkey[srow[t0]];
                    s_pairs += (int64_t)(g1 - cg0[b]) * EN_R * EN_W;
                    const __m256 two = _mm256_set1_ps(2.0f), mv = _mm256_set1_ps(mcf);
                    for (int g = cg0[b]; g < g1; g++) {
                        __m256 a[2 * EN_R];
                        en_dots(q, P + (size_t)g * d * EN_W, d, a);
                        const __m256 n0 = _mm256_load_ps(PN + (size_t)g * EN_W), n1 = _mm256_load_ps(PN + (size_t)g * EN_W + 8);
                        for (int r = 0; r < EN_R; r++) {
                            __m256 nqv = _mm256_set1_ps(nq[r]), s0 = _mm256_add_ps(n0, nqv), s1 = _mm256_add_ps(n1, nqv);
                            __m256 d0 = _mm256_fnmadd_ps(two, a[2 * r], s0), d1 = _mm256_fnmadd_ps(two, a[2 * r + 1], s1);
                            __m256 l0 = _mm256_fnmadd_ps(mv, s0, d0), l1 = _mm256_fnmadd_ps(mv, s1, d1);
                            __m256 tv = _mm256_set1_ps(th[r]);
                            int m0 = _mm256_movemask_ps(_mm256_cmp_ps(l0, tv, _CMP_LE_OQ));
                            int m1 = _mm256_movemask_ps(_mm256_cmp_ps(l1, tv, _CMP_LE_OQ));
                            if (!(m0 | m1)) continue;
                            const int i = rows[r];
                            float *bui = bu + (size_t)i * cap, *bli = bl + (size_t)i * cap;
                            int32_t *bii = bi + (size_t)i * cap;
                            if (m0)
                                cnt[i] = en_put3(_mm256_fmadd_ps(mv, s0, d0), l0,
                                                 _mm256_load_si256((const __m256i *)(PI + (size_t)g * EN_W)), m0, bui, bli,
                                                 bii, cnt[i]);
                            if (m1)
                                cnt[i] = en_put3(_mm256_fmadd_ps(mv, s1, d1), l1,
                                                 _mm256_load_si256((const __m256i *)(PI + (size_t)g * EN_W + 8)), m1, bui,
                                                 bli, bii, cnt[i]);
                            s_kept += __builtin_popcount(m0) + __builtin_popcount(m1);
                            if (cnt[i] > B) {
                                th[r] = tau[i] = en_tighten(bui, bli, bii, cnt + i, k, scr, B, X, X + (size_t)qid[p0 + i] * d, d, band);
                                s_sel++;
                            }
                        }
                    }
                }
                for (int i = 0; i < nr; i++) /* a first tau as soon as there are k + 1 candidates */
                    if (tau[i] == FLT_MAX && cnt[i] > k) {
                        tau[i] = en_tighten(bu + (size_t)i * cap, bl + (size_t)i * cap, bi + (size_t)i * cap, cnt + i, k, scr, B, X,
                                         X + (size_t)qid[p0 + i] * d, d, band);
                        s_sel++;
                    }
            }
            double t2w = en_now();
            t_m += t2w - t1w;
            /* the k nearest by the double distance among the candidates whose lower bound is within the k-th
             * smallest upper bound; when only counted, those whose upper bound is below the k-th smallest lower
             * bound are certainly among them */
            for (int i = 0; i < nr; i++) {
                const int self = qid[p0 + i];
                float *bui = bu + (size_t)i * cap, *bli = bl + (size_t)i * cap;
                int32_t *bii = bi + (size_t)i * cap;
                int c = cnt[i];
                for (int e = 0; e < c; e++)
                    if (bii[e] == self) {
                        c--;
                        bui[e] = bui[c]; bli[e] = bli[c]; bii[e] = bii[c];
                        break;
                    }
                if (c < k) { fail++; continue; }
                memcpy(scr, bui, sizeof(float) * c);
                const float tk = en_select(scr, c, k - 1);
                float lk = -INFINITY;
                if (!out) {
                    memcpy(scr, bli, sizeof(float) * c);
                    lk = en_select(scr, c, k - 1);
                }
                const float *xs = X + (size_t)self * d;
                int na = 0, nm = 0, nbd = 0;
                for (int e = 0; e < c; e++) {
                    if (bui[e] < lk) { na++; nm += marked[bii[e]]; }
                    else if (bli[e] <= tk) {
                        band[nbd].id = bii[e];
                        band[nbd++].d = en_d64(xs, X + (size_t)bii[e] * d, d);
                    }
                }
                qsort(band, nbd, sizeof(en_did), en_cmp_did);
                for (int e = 0; e < k - na; e++) {
                    if (idx) {
                        idx[(size_t)self * k + e] = band[e].id;
                        dist[(size_t)self * k + e] = sqrt(band[e].d);
                    } else if (idx32) {
                        idx32[(size_t)self * k + e] = band[e].id;
                        dist32[(size_t)self * k + e] = (float)sqrt(band[e].d);
                    } else
                        nm += marked[band[e].id];
                }
                if (!out) counts[self] = nm;
            }
            t_f += en_now() - t2w;
        }
        free(bu); free(bl); free(scr); free(tau); free(bi); free(cnt); free(L); free(ord); free(band); free(nrow); free(nkey); free(srow); free(hist);
    }
    if (stats) {
        int64_t st[EN_NSTATS] = {s_pairs, s_kept, s_sel, C, s_need, (int64_t)(t_setup * 1e9), (int64_t)(t_b * 1e9),
                                 (int64_t)(t_m * 1e9), (int64_t)(t_f * 1e9)};
        memcpy(stats, st, sizeof(st));
    }
    ret = fail ? -1 : 0;
done:
    en_index_free(&ix);
    free(blk);
    return ret;
}

#endif
