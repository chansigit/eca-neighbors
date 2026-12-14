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
 * doublets among the neighbours; here the last step returns the neighbours and their distances.
 *
 * Approximate search (0.0.3): cells from two-level k-means; a block of rows searches only its cell and the cell's M
 * nearest cells (by centre), each row those nearest it by its lower bound until they hold R rows, and returns the
 * exact k nearest among their rows. R is calibrated on sampled rows whose exact neighbours are known: a true
 * neighbour is found exactly when its cell is searched, so the recall of every R on the sample is known exactly
 * (en_calibrate). */
#ifndef ECA_NEIGHBORS_KNN_H
#define ECA_NEIGHBORS_KNN_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE /* sched_getaffinity, pthread_setaffinity_np */
#endif
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__) && defined(_OPENMP)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
#define EN_INT8 1 /* the x86-64-v4 build: the search on int8 residuals (en_pack8, en_quant8) */
#endif

#define EN_W 16 /* candidates per group: two AVX2 vectors */
#define EN_R 6  /* points per pass */

static int32_t en_lut[256][8]; /* lanes of each 8-bit mask, set bits first: AVX2 compress store */

static void en_lut_fill(void) {
    for (int m = 0; m < 256; m++) {
        int c = 0;
        for (int b = 0; b < 8; b++)
            if (m >> b & 1) en_lut[m][c++] = b;
        while (c < 8) en_lut[m][c++] = 0;
    }
}

/* once per process: calls may run in several threads at once (the C interface, eca_neighbors.h) */
#if defined(__linux__) && defined(_OPENMP)
static pthread_once_t en_lut_once = PTHREAD_ONCE_INIT;
static void en_lut_init(void) { pthread_once(&en_lut_once, en_lut_fill); }
#else
static void en_lut_init(void) { en_lut_fill(); }
#endif

/* dot products of EN_R points (q[r], d floats each) with the 16 candidates of group g (d x 16 floats), a[2 r] and
 * a[2 r + 1] the first and the last 8. With AVX-512 (the x86-64-v4 build) each point's 16 in one register: every
 * lane the same fused multiply-adds in the same order, so the same values. */
static inline void en_dots(const float *const *q, const float *g, int d, __m256 *a) {
#ifdef __AVX512F__
    __m512 z0 = _mm512_setzero_ps(), z1 = z0, z2 = z0, z3 = z0, z4 = z0, z5 = z0;
    const float *p0 = q[0], *p1 = q[1], *p2 = q[2], *p3 = q[3], *p4 = q[4], *p5 = q[5];
    for (int t = 0; t < d; t++) {
        __m512 c = _mm512_load_ps(g + 16 * t);
        z0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[t]), c, z0);
        z1 = _mm512_fmadd_ps(_mm512_set1_ps(p1[t]), c, z1);
        z2 = _mm512_fmadd_ps(_mm512_set1_ps(p2[t]), c, z2);
        z3 = _mm512_fmadd_ps(_mm512_set1_ps(p3[t]), c, z3);
        z4 = _mm512_fmadd_ps(_mm512_set1_ps(p4[t]), c, z4);
        z5 = _mm512_fmadd_ps(_mm512_set1_ps(p5[t]), c, z5);
    }
#define EN_HALVES(z, i) a[i] = _mm512_castps512_ps256(z); a[i + 1] = _mm512_extractf32x8_ps(z, 1)
    EN_HALVES(z0, 0); EN_HALVES(z1, 2); EN_HALVES(z2, 4); EN_HALVES(z3, 6); EN_HALVES(z4, 8); EN_HALVES(z5, 10);
#undef EN_HALVES
#else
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
#endif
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
static float en_select_scalar(float *a, int m, int r) {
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

/* the r-th smallest (0-based) of a[0..m) (no NaN), reordering a: quickselect partitioning 8 values at a time into
 * those below and above the pivot (AVX2 compress stores, en_lut; the last 8 masked: a must have 7 floats of room
 * past m), the scalar one from 8 values down */
static float en_select(float *a, int m, int r) {
    if (m > 4096) return en_select_scalar(a, m, r);
    float b0[m + 8], b1[m + 8], b2[m + 8], *buf[3] = {b0, b1, b2}, *src = a;
    int cur = -1; /* src = buf[cur], or a */
    while (m > 8) {
        const float x = src[0], y = src[m / 2], z = src[m - 1];
        const float p = fmaxf(fminf(x, y), fminf(fmaxf(x, y), z)); /* median of three */
        float *lt = buf[cur == 0 ? 1 : 0], *gt = buf[cur == 2 ? 1 : 2];
        const __m256 pv = _mm256_set1_ps(p);
        int nl = 0, ng = 0;
        for (int i = 0; i < m; i += 8) {
            const int valid = m - i >= 8 ? 0xFF : (1 << (m - i)) - 1;
            __m256 v = _mm256_loadu_ps(src + i);
            int ml = _mm256_movemask_ps(_mm256_cmp_ps(v, pv, _CMP_LT_OQ)) & valid;
            int mg = _mm256_movemask_ps(_mm256_cmp_ps(v, pv, _CMP_GT_OQ)) & valid;
            _mm256_storeu_ps(lt + nl, _mm256_permutevar8x32_ps(v, _mm256_loadu_si256((const __m256i *)en_lut[ml])));
            _mm256_storeu_ps(gt + ng, _mm256_permutevar8x32_ps(v, _mm256_loadu_si256((const __m256i *)en_lut[mg])));
            nl += __builtin_popcount(ml);
            ng += __builtin_popcount(mg);
        }
        if (r < nl) { src = lt; m = nl; }
        else if (r < m - ng) return p;
        else { src = gt; r -= m - ng; m = ng; }
        cur = src == b0 ? 0 : src == b1 ? 1 : 2;
    }
    return en_select_scalar(src, m, r);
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

/* en_d64(x, row ids[j] of X) for j < m into out, four rows in the lanes of one vector: each lane sums in the same
 * order with the same roundings (a multiply, then an add: no fused multiply-add), so the same values */
static void en_d64s(const float *x, const float *X, const int32_t *ids, int m, int d, double *out) {
    for (int e = 0; e < m; e++) /* every row's lines requested first: they are seldom in cache */
        for (int t = 0; t < d; t += 16) _mm_prefetch((const char *)(X + (size_t)ids[e] * d + t), _MM_HINT_T0);
    for (int e = 0; e < m; e++) _mm_prefetch((const char *)(X + (size_t)ids[e] * d + d - 1), _MM_HINT_T0);
    int j = 0;
    for (; j + 4 <= m; j += 4) {
        const float *y0 = X + (size_t)ids[j] * d, *y1 = X + (size_t)ids[j + 1] * d, *y2 = X + (size_t)ids[j + 2] * d,
                    *y3 = X + (size_t)ids[j + 3] * d;
        __m256d s = _mm256_setzero_pd();
        for (int t = 0; t < d; t++) {
            __m256d u = _mm256_sub_pd(_mm256_set1_pd((double)x[t]),
                                      _mm256_cvtps_pd(_mm_set_ps(y3[t], y2[t], y1[t], y0[t])));
            s = _mm256_add_pd(s, _mm256_mul_pd(u, u));
        }
        _mm256_storeu_pd(out + j, s);
    }
    for (; j < m; j++) out[j] = en_d64(x, X + (size_t)ids[j] * d, d);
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

/* by (distance, row): insertion sort for the few of a final band, qsort beyond */
static void en_sort_did(en_did *a, int m) {
    if (m > 48) {
        qsort(a, m, sizeof(en_did), en_cmp_did);
        return;
    }
    for (int i = 1; i < m; i++) {
        en_did v = a[i];
        int j = i - 1;
        while (j >= 0 && (a[j].d > v.d || (a[j].d == v.d && a[j].id > v.id))) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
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
    const __m256 tv = _mm256_set1_ps(t);
    for (int e = 0; e < c; e += 8) { /* in place: the 8 read before any of them is written (j <= e) */
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(bl + e), tv, _CMP_LE_OQ));
        if (c - e < 8) mask &= (1 << (c - e)) - 1;
        j = en_put3(_mm256_loadu_ps(bu + e), _mm256_loadu_ps(bl + e), _mm256_loadu_si256((const __m256i *)(bi + e)),
                    mask, bu, bl, bi, j);
    }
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


/* k-means of the m rows ids[0..m) of X (ids NULL: the rows 0..m-1) into C <= m centres: C rows of a sample of up to
 * 32 C rows drawn without replacement (splitmix64 from seed) start Lloyd's algorithm, 4 iterations on the sample, then
 * every row goes to its nearest centre (asg, m values). cen: C x d; a cell empty in the sample keeps its centre.
 * Returns -1 when out of memory. */
static int en_kmeans(const float *X, const int32_t *ids, int m, int d, int C, uint64_t seed, int threads, float *cen,
                     int *asg) {
    const int ms = (int64_t)32 * C < m ? 32 * C : m, ngc = (C + EN_W - 1) / EN_W;
    int ret = -1;
    int32_t *perm = malloc(sizeof(int32_t) * (m > 0 ? m : 1));
    int *sasg = malloc(sizeof(int) * (ms > 0 ? ms : 1)), *cnum = calloc(C, sizeof(int));
    float *smp = en_alloc(sizeof(float) * (size_t)ms * d), *xs = NULL;
    double *acc = malloc(sizeof(double) * (size_t)C * d);
    float *CP = en_alloc(sizeof(float) * (size_t)ngc * d * EN_W), *CPN = en_alloc(sizeof(float) * ngc * EN_W);
    if (!perm || !sasg || !cnum || !smp || !acc || !CP || !CPN) goto done;
    for (int i = 0; i < m; i++) perm[i] = i;
    for (int i = 0; i < ms; i++) { /* partial Fisher-Yates: perm[0..ms) a sample without replacement */
        int j = i + (int)(en_rand(&seed) % (uint64_t)(m - i));
        int32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (int i = 0; i < ms; i++)
        memcpy(smp + (size_t)i * d, X + (size_t)(ids ? ids[perm[i]] : perm[i]) * d, sizeof(float) * d);
    memcpy(cen, smp, sizeof(float) * (size_t)C * d);
    for (int it = 0; it < 4 && C > 1; it++) {
        en_pack(cen, NULL, C, d, CP, CPN, NULL);
        en_assign(smp, ms, d, CP, CPN, C, sasg, threads);
        if (en_cell_sums(smp, ms, d, sasg, C, acc, cnum, threads)) goto done;
        for (int c = 0; c < C; c++)
            if (cnum[c])
                for (int t = 0; t < d; t++) cen[(size_t)c * d + t] = (float)(acc[(size_t)c * d + t] / cnum[c]);
    }
    if (C > 1) {
        const float *x = X;
        if (ids) { /* the rows contiguous, for en_assign */
            if (!(xs = en_alloc(sizeof(float) * (size_t)m * d))) goto done;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < m; i++) memcpy(xs + (size_t)i * d, X + (size_t)ids[i] * d, sizeof(float) * d);
            x = xs;
        }
        en_pack(cen, NULL, C, d, CP, CPN, NULL);
        en_assign(x, m, d, CP, CPN, C, asg, threads);
    } else
        memset(asg, 0, sizeof(int) * m);
    ret = 0;
done:
    free(perm); free(sasg); free(cnum); free(smp); free(xs); free(acc); free(CP); free(CPN);
    return ret;
}

/* The index of the search: the rows in k-means cells; a cell's rows by rho (distance to its centre) descending,
 * then by row, at sorted positions co[c] .. co[c + 1); packed in groups of 16 from group cg0[c]. */
typedef struct {
    int n, d, C, ngc;
    int *co, *cnum, *cg0, *rc; /* rc[i]: the cell of row i */
    float *cen, *CP, *CPN;     /* centres, C x d, and packed by en_pack */
    float *P, *PN, *QN;        /* packed rows; QN[p]: the norm of the row at sorted position p */
    int32_t *PI, *qid;         /* qid[p]: the row at sorted position p */
    double *rho;
    /* EN_INT8 (instead of P, PN): each row's residual from its cell's centre in int8 (en_pack8), ns steps of 4
     * dimensions, a group of 16 rows ns x 64 bytes; per packed row |x - c|^2 (R2) and the sum of its |int8| (SA);
     * per cell and dimension the scale (S, C x d) */
    uint8_t *P8;
    float *R2, *SA, *RQN, *EN, *S; /* RQN: |rq| per packed row, EN: |r - s rq| (rounded up) */
    int ns;
} en_index;

static void en_index_free(en_index *ix) {
    free(ix->co); free(ix->cnum); free(ix->cg0); free(ix->rc); free(ix->cen); free(ix->CP); free(ix->CPN);
    free(ix->P); free(ix->PN); free(ix->QN); free(ix->PI); free(ix->qid); free(ix->rho);
    free(ix->P8); free(ix->R2); free(ix->SA); free(ix->RQN); free(ix->EN); free(ix->S);
    memset(ix, 0, sizeof(*ix));
}

#ifdef EN_INT8
/* The int8 form of the search (the x86-64-v4 build). A row x of cell b: r = x - c_b; per cell and dimension the
 * scale s_t = max |r_t| over the cell / 127, r_t ~ s_t rq_t with rq_t = round(r_t / s_t) in [-127, 127], stored as
 * rq_t + 128 (unsigned, for vpdpbusd). A query q against cell b (en_quant8): u = q - c_b, w_t = u_t s_t, its scale
 * sw = max |w_t| / 127, wq_t = round(w_t / sw). Then u.r = sw sum(wq rq) + e with |e| <= (sw / 2) sum|rq_t| +
 * sum |u_t| s_t / 2 (both roundings), so |q - x|^2 = |u|^2 + |r|^2 - 2 u.r lies within 2 |e| of its estimate:
 * margin sw SA_x + B_q with SA_x = sum |rq_t|, B_q = sum |u_t| s_t, each widened for the float32 arithmetic (below).
 * Each of the two errors is also within its Cauchy-Schwarz bound, sw |eta| |rq| and |u| |e| (eta_t = w_t / sw - wq_t,
 * e = r - s rq): the margin takes the smaller of each pair (band of t1m's rows ranked exactly: 34 -> 27 median).
 * The bounds only filter: the result is the exact ranking of the candidates, as in the float32 form. */
static void en_pack8(const float *X, const int32_t *ids, int rows, int d, int ns, const float *c, float *S, uint8_t *P8,
                     float *R2, float *SA, float *RQN, float *EN, int32_t *PI) {
    for (int t = 0; t < d; t++) {
        float mx = 0;
        for (int i = 0; i < rows; i++) {
            float r = fabsf(X[(size_t)ids[i] * d + t] - c[t]);
            if (r > mx) mx = r;
        }
        S[t] = mx > 0 ? mx / 127.0f : 1.0f;
    }
    const int ng = (rows + EN_W - 1) / EN_W;
    memset(P8, 128, (size_t)ng * ns * 64); /* 0 in the padding dimensions and rows */
    for (int i = 0; i < ng * EN_W; i++) {
        const int g = i / EN_W, l = i % EN_W;
        if (i < rows) {
            const float *x = X + (size_t)ids[i] * d;
            double r2 = 0, e2 = 0;
            int sa = 0, q2 = 0;
            for (int t = 0; t < d; t++) {
                const float r = x[t] - c[t];
                const double rr = (double)x[t] - (double)c[t];
                int v = (int)rintf(r / S[t]);
                v = v > 127 ? 127 : v < -127 ? -127 : v;
                P8[(size_t)g * ns * 64 + (size_t)(t / 4) * 64 + l * 4 + t % 4] = (uint8_t)(v + 128);
                const double e = rr - (double)S[t] * v;
                r2 += rr * rr;
                e2 += e * e;
                sa += v < 0 ? -v : v;
                q2 += v * v;
            }
            R2[i] = (float)r2;
            SA[i] = (float)sa;
            RQN[i] = en_up(sqrt((double)q2) * (1 + 0x1p-40));
            EN[i] = en_up(sqrt(e2) * (1 + 0x1p-40));
            PI[i] = ids[i];
        } else {
            R2[i] = INFINITY;
            SA[i] = RQN[i] = EN[i] = 0;
            PI[i] = -1;
        }
    }
}

/* q against the cell of centre c and scales S: wq (4 ns bytes, + 16 of room; zero past d) and prm: 2 sw, the margin's
 * factor of SA (sw, widened by 2^-11 for the rounding of w / sw as w * (127 / max)), B (widened by 2^-12 for the float
 * residuals and their rounding), |u|^2, 128 sum(wq) (the unsigned offset of the rows' bytes), 2 sw |eta| (widened, and
 * 2^-14 sqrt(d) for the rounding of w * (127 / max) against w / sw), 2 |u| (widened). wt: d + 16 floats. */
static inline void en_quant8(const float *x, const float *c, const float *S, int d, int ns, int8_t *wq, float *prm,
                             float *wt) {
    __m512 vmx = _mm512_setzero_ps(), vu2 = vmx, vb = vmx;
    for (int t = 0; t < d; t += 16) {
        const __mmask16 m = d - t >= 16 ? 0xFFFF : (__mmask16)((1u << (d - t)) - 1);
        __m512 u = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + t), _mm512_maskz_loadu_ps(m, c + t));
        __m512 sv = _mm512_maskz_loadu_ps(m, S + t), w = _mm512_mul_ps(u, sv);
        vmx = _mm512_max_ps(vmx, _mm512_abs_ps(w));
        vu2 = _mm512_fmadd_ps(u, u, vu2);
        vb = _mm512_fmadd_ps(_mm512_abs_ps(u), sv, vb);
        _mm512_storeu_ps(wt + t, w);
    }
    const float mx = _mm512_reduce_max_ps(vmx), sw = mx > 0 ? mx / 127.0f : 1.0f;
    const __m512 inv = _mm512_set1_ps(mx > 0 ? 127.0f / mx : 0.0f);
    __m512i vs = _mm512_setzero_si512();
    __m512 ve = _mm512_setzero_ps();
    for (int t = 0; t < 4 * ns; t += 16) {
        const __mmask16 m = d - t >= 16 ? 0xFFFF : d > t ? (__mmask16)((1u << (d - t)) - 1) : 0;
        __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_maskz_loadu_ps(m, wt + t), inv)); /* nearest, ties even */
        v = _mm512_max_epi32(_mm512_min_epi32(v, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
        const __m512 eta = _mm512_sub_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m, wt + t), inv), _mm512_cvtepi32_ps(v));
        ve = _mm512_fmadd_ps(eta, eta, ve);
        vs = _mm512_add_epi32(vs, v);
        _mm_storeu_si128((__m128i *)(wq + t), _mm512_cvtepi32_epi8(v));
    }
    prm[0] = 2 * sw;
    prm[1] = sw * (1 + 0x1p-11f);
    prm[2] = _mm512_reduce_add_ps(vb) * (1 + 0x1p-12f);
    prm[3] = _mm512_reduce_add_ps(vu2);
    prm[4] = 128.0f * (float)_mm512_reduce_add_epi32(vs);
    prm[5] = 2 * sw * (sqrtf(_mm512_reduce_add_ps(ve)) * (1 + 0x1p-12f) + sqrtf((float)d) * 0x1p-14f);
    prm[6] = 2 * sqrtf(prm[3]) * (1 + 0x1p-12f);
}

static inline int en_put16(__m512 uv, __m512 lv, __m512i iv, __mmask16 m, float *bu, float *bl, int32_t *bi, int cnt) {
    _mm512_storeu_ps(bu + cnt, _mm512_maskz_compress_ps(m, uv));
    _mm512_storeu_ps(bl + cnt, _mm512_maskz_compress_ps(m, lv));
    _mm512_storeu_si512((void *)(bi + cnt), _mm512_maskz_compress_epi32(m, iv));
    return cnt + __builtin_popcount(m);
}
#endif

/* k-means cells of about `cell` rows. One level: n / cell centres (en_kmeans over all rows). Two levels: sqrt(n /
 * cell) top centres over all rows, then each top cluster's rows into (its rows / cell) cells of their own: n x
 * 2 sqrt(n / cell) distances to centres instead of n x n / cell. Every cell's centre is the mean of its rows, empty
 * cells dropped; then the rows sorted and packed. Returns 0, or -1 when out of memory. */
static int en_index_build(const float *X, int n, int d, int cell, int two_level, int threads, en_index *ix) {
    memset(ix, 0, sizeof(*ix));
    ix->n = n;
    ix->d = d;
    int C = n / cell;
    if (C < 1) C = 1;
    int C1 = two_level ? (int)sqrt((double)C) : 1;
    int ret = -1;
    int *asg = malloc(sizeof(int) * n), *cnum = NULL, *map = NULL, *a1 = NULL, *off1 = NULL, *base = NULL;
    int32_t *ord1 = NULL;
    float *cen = NULL, *cen1 = NULL, *CP = NULL, *CPN = NULL;
    double *acc = NULL;
    en_rid *rid = NULL;
    int *co = NULL;
    if (!asg) goto done;
    if (C1 < 2) { /* one level */
        if (!(cen = en_alloc(sizeof(float) * (size_t)C * d))) goto done;
        if (en_kmeans(X, NULL, n, d, C, 0x5C2B1E7ull, threads, cen, asg)) goto done;
    } else {
        cen1 = en_alloc(sizeof(float) * (size_t)C1 * d);
        a1 = malloc(sizeof(int) * n);
        off1 = malloc(sizeof(int) * (C1 + 1));
        ord1 = malloc(sizeof(int32_t) * n);
        base = malloc(sizeof(int) * (C1 + 1));
        if (!cen1 || !a1 || !off1 || !ord1 || !base) goto done;
        if (en_kmeans(X, NULL, n, d, C1, 0x5C2B1E7ull, threads, cen1, a1)) goto done;
        if (en_bucket(a1, n, C1, off1, ord1, threads)) goto done;
        base[0] = 0;
        for (int t = 0; t < C1; t++) {
            int m = off1[t + 1] - off1[t], c2 = m / cell;
            base[t + 1] = base[t] + (m ? (c2 > 1 ? c2 : 1) : 0);
        }
        C = base[C1];
        if (!(cen = en_alloc(sizeof(float) * (size_t)C * d))) goto done;
        for (int t = 0; t < C1; t++) { /* the top clusters one after the other, each with every thread */
            int m = off1[t + 1] - off1[t];
            if (!m) continue;
            uint64_t s = 0x5C2B1E7ull + (uint64_t)(t + 1);
            if (en_kmeans(X, ord1 + off1[t], m, d, base[t + 1] - base[t], en_rand(&s), threads, cen + (size_t)base[t] * d,
                          a1 + off1[t]))
                goto done;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < m; i++) asg[ord1[off1[t] + i]] = base[t] + a1[off1[t] + i];
        }
    }
    cnum = calloc(C, sizeof(int));
    acc = malloc(sizeof(double) * (size_t)C * d);
    map = malloc(sizeof(int) * C);
    if (!cnum || !acc || !map) goto done;
    if (en_cell_sums(X, n, d, asg, C, acc, cnum, threads)) goto done;
    { /* drop empty cells */
        int c2 = 0;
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
    const int ngc = (C + EN_W - 1) / EN_W;
    CP = en_alloc(sizeof(float) * (size_t)ngc * d * EN_W);
    CPN = en_alloc(sizeof(float) * ngc * EN_W);
    if (!CP || !CPN) goto done;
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
#ifdef EN_INT8
    ix->ns = (d + 3) / 4;
    ix->P8 = en_alloc((size_t)ng * ix->ns * 64);
    ix->R2 = en_alloc(sizeof(float) * ng * EN_W);
    ix->SA = en_alloc(sizeof(float) * ng * EN_W);
    ix->RQN = en_alloc(sizeof(float) * ng * EN_W);
    ix->EN = en_alloc(sizeof(float) * ng * EN_W);
    ix->S = malloc(sizeof(float) * (size_t)C * d);
    if (!ix->P8 || !ix->R2 || !ix->SA || !ix->RQN || !ix->EN || !ix->S) goto done;
#else
    ix->P = en_alloc(sizeof(float) * ng * d * EN_W);
    ix->PN = en_alloc(sizeof(float) * ng * EN_W);
    if (!ix->P || !ix->PN) goto done;
#endif
    ix->PI = en_alloc(sizeof(int32_t) * ng * EN_W);
    ix->QN = en_alloc(sizeof(float) * n);
    ix->rho = malloc(sizeof(double) * n);
    if (!ix->PI || !ix->QN || !ix->rho) goto done;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < n; p++) {
        ix->qid[p] = rid[p].id;
        ix->rho[p] = rid[p].rho;
        ix->QN[p] = en_norm(X + (size_t)rid[p].id * d, d);
    }
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int c = 0; c < C; c++)
#ifdef EN_INT8
        en_pack8(X, ix->qid + co[c], cnum[c], d, ix->ns, cen + (size_t)c * d, ix->S + (size_t)c * d,
                 ix->P8 + (size_t)ix->cg0[c] * ix->ns * 64, ix->R2 + (size_t)ix->cg0[c] * EN_W,
                 ix->SA + (size_t)ix->cg0[c] * EN_W, ix->RQN + (size_t)ix->cg0[c] * EN_W, ix->EN + (size_t)ix->cg0[c] * EN_W,
                 ix->PI + (size_t)ix->cg0[c] * EN_W);
#else
        en_pack_rows(X, ix->qid + co[c], cnum[c], d, ix->P + (size_t)ix->cg0[c] * d * EN_W,
                     ix->PN + (size_t)ix->cg0[c] * EN_W, ix->PI + (size_t)ix->cg0[c] * EN_W);
#endif
    ix->C = C;
    ix->ngc = ngc;
    ix->cnum = cnum;
    ix->rc = asg;
    ix->cen = cen;
    ix->CP = CP;
    ix->CPN = CPN;
    cnum = NULL; asg = NULL; cen = NULL; CP = NULL; CPN = NULL;
    ret = 0;
done:
    free(asg); free(cnum); free(map); free(a1); free(off1); free(base); free(ord1); free(cen); free(cen1); free(CP);
    free(CPN); free(acc); free(rid);
    if (ret) en_index_free(ix);
    return ret;
}

/* lower bounds of |q - c| for nr query rows q (sorted positions pos(a + r), pos(e) = bp ? bp[e] : e) and the centres
 * packed in ngb groups (CPu, CPNu), from float32 distances: en_down(sqrt(max(w - mc (|q|^2 + |c|^2), 0))), four lanes
 * at a time (the same values as the scalar expression), into L[r * Lw + centre]; the padding lanes are written too. */
static void en_bounds(const en_index *ix, const float *X, const int32_t *bp, int a, int nr, const float *CPu,
                      const float *CPNu, int ngb, double mc, float *L, int Lw) {
    const int d = ix->d;
    for (int t0 = 0; t0 < nr; t0 += EN_R) {
        const float *q[EN_R];
        float nq[EN_R];
        for (int r = 0; r < EN_R; r++) {
            int ok = t0 + r < nr, p = ok ? (bp ? bp[a + t0 + r] : a + t0 + r) : 0;
            q[r] = ok ? X + (size_t)ix->qid[p] * d : en_zero_row;
            nq[r] = ok ? ix->QN[p] : 0;
        }
        for (int g = 0; g < ngb; g++) {
            __m256 o[2 * EN_R];
            float w[2 * EN_R * 8];
            en_dist(q, nq, CPu + (size_t)g * d * EN_W, CPNu + g * EN_W, d, o);
            for (int j = 0; j < 2 * EN_R; j++) _mm256_storeu_ps(w + 8 * j, o[j]);
            for (int r = 0; r < EN_R && t0 + r < nr; r++) {
                const __m256d nqr = _mm256_set1_pd((double)nq[r]), mcv = _mm256_set1_pd(mc);
                float *Lr = L + (size_t)(t0 + r) * Lw + g * EN_W;
                for (int h = 0; h < EN_W; h += 4) {
                    __m256d cn = _mm256_cvtps_pd(_mm_loadu_ps(CPNu + g * EN_W + h));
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
}

/* the candidate cells of a block of cell c: c and its M neighbour cells (nbr, M per cell), their centres packed */
static void en_cands(const en_index *ix, int c, const int32_t *nbr, int M, int32_t *cl, float *cb, float *CPb,
                     float *CPNb) {
    const int d = ix->d;
    cl[0] = c;
    memcpy(cl + 1, nbr + (size_t)c * M, sizeof(int32_t) * M);
    for (int j = 0; j <= M; j++) memcpy(cb + (size_t)j * d, ix->cen + (size_t)cl[j] * d, sizeof(float) * d);
    en_pack(cb, NULL, M + 1, d, CPb, CPNb, NULL);
}

/* Blocks of the m entries pos(0..m) (sorted positions, so grouped by cell): each run of one cell in parts of at most
 * 256 entries, blk[3 b .. 3 b + 2] = first entry, end, cell. Returns the number of blocks, -1 when out of memory. */
static int en_blocks(const en_index *ix, const int32_t *bp, int m, int **blkp, int *maxnr) {
    int nblk = 0, mx = 1;
    for (int pass = 0; pass < 2; pass++) {
        int b = 0;
        for (int s = 0; s < m;) {
            int c = ix->rc[ix->qid[bp ? bp[s] : s]], t = s + 1;
            while (t < m && ix->rc[ix->qid[bp ? bp[t] : t]] == c) t++;
            int parts = (t - s + 255) / 256;
            for (int j = 0; j < parts; j++, b++)
                if (pass) {
                    (*blkp)[3 * b] = s + (int)((int64_t)(t - s) * j / parts);
                    (*blkp)[3 * b + 1] = s + (int)((int64_t)(t - s) * (j + 1) / parts);
                    (*blkp)[3 * b + 2] = c;
                    if ((*blkp)[3 * b + 1] - (*blkp)[3 * b] > mx) mx = (*blkp)[3 * b + 1] - (*blkp)[3 * b];
                }
            s = t;
        }
        if (!pass && !(*blkp = malloc(sizeof(int) * 3 * (b > 0 ? b : 1)))) return -1;
        nblk = b;
    }
    *maxnr = mx;
    return nblk;
}

/* search statistics, EN_NSTATS int64: candidate pairs computed (x16 lanes, padding included), candidates kept,
 * threshold selections, k-means cells, pairs a prefix per row would compute, then nanoseconds: setup (k-means,
 * packing, neighbour cells; wall), summed over threads: bounds, search, final selection; then the row budget R (0:
 * exact search), the recall the calibration predicts for it (x 1e6), calibration (wall ns), neighbour cells M */
#define EN_NSTATS 13

/* The search of the entries in blocks (en_blocks; bp NULL: every sorted position) for their k nearest other rows.
 * nbr NULL: exact, every cell searched as the bounds require. nbr (M neighbour cells per cell): approximate, each row
 * searches the cells of its block's candidates (en_cands) nearest first by its lower bound (ties to the lower cell)
 * until they hold R rows, and finds the exact k nearest among their rows (every row of a searched cell the bounds
 * cannot rule out is a candidate). Output row of entry e: orow ? orow[e] : the row itself (see en_knn). Returns 0,
 * or -1 when out of memory or a row had fewer than k candidates. */
static int en_search(const en_index *ix, const float *X, int k, int threads, int nblk, const int *blk, int maxnr,
                     const int32_t *bp, const int32_t *nbr, int M, int64_t R, const int32_t *orow, int64_t *idx,
                     double *dist, int32_t *idx32, float *dist32, const uint8_t *marked, int32_t *counts,
                     int64_t *st) {
    const int d = ix->d, C = ix->C, *co = ix->co, *cnum = ix->cnum, *cg0 = ix->cg0;
    const float *QN = ix->QN;
#ifdef EN_INT8
    const int ns = ix->ns, wqs = 4 * ns + 16; /* bytes per row's quantized query */
    static const int8_t wq0[4 * 256 + 16];  /* padding rows of a tile */
#else
    const float *P = ix->P, *PN = ix->PN;
#endif
    const int32_t *PI = ix->PI, *qid = ix->qid;
    const double *rho = ix->rho;
    const double mc = (4.0 * d + 8.0) * ldexp(1.0, -24); /* float32 error of a distance <= mc (|x|^2 + |y|^2) */
    const float mcf = (float)mc;
    const int out = idx || idx32;
    const int nc = nbr ? M + 1 : C, ngb = (nc + EN_W - 1) / EN_W, Lw = ngb * EN_W;
    const int B = ((2 * (k + 1) + 64) + 15) / 16 * 16, cap = B + 2 * EN_W; /* buffer: tighten past B */
    int maxg = 1; /* groups of 16 rows in the largest cell */
    for (int c = 0; c < C; c++)
        if ((cnum[c] + EN_W - 1) / EN_W > maxg) maxg = (cnum[c] + EN_W - 1) / EN_W;
    int64_t s_pairs = 0, s_kept = 0, s_sel = 0, fail = 0, s_need = 0;
    double t_b = 0, t_m = 0, t_f = 0;
#pragma omp parallel num_threads(threads) reduction(+ : s_pairs, s_kept, s_sel, fail, s_need, t_b, t_m, t_f)
    {
        /* per row of a block: its candidates' distance bounds (float32 distance -+ its error bound) and ids, and
         * tau, an upper bound of its (k+1)-th distance with itself counted (FLT_MAX: none yet) */
        float *bu = en_alloc(sizeof(float) * maxnr * cap), *bl = en_alloc(sizeof(float) * maxnr * cap);
        float *scr = en_alloc(sizeof(float) * cap), *tau = malloc(sizeof(float) * maxnr);
        int32_t *bi = en_alloc(sizeof(int32_t) * maxnr * cap);
        int *cnt = malloc(sizeof(int) * maxnr);
        float *L = en_alloc(sizeof(float) * maxnr * (size_t)Lw);
        en_key *ord = malloc(sizeof(en_key) * nc);
        en_did *band = malloc(sizeof(en_did) * cap);
        int32_t *bid = malloc(sizeof(int32_t) * cap);
        double *bdd = malloc(sizeof(double) * cap);
        int *nrow = malloc(sizeof(int) * maxnr), *nkey = malloc(sizeof(int) * maxnr), *srow = malloc(sizeof(int) * maxnr);
        int *hist = malloc(sizeof(int) * (maxg + 1));
        int32_t *cl = nbr ? malloc(sizeof(int32_t) * nc) : NULL;
        float *cb = nbr ? en_alloc(sizeof(float) * (size_t)nc * d) : NULL;
        float *CPb = nbr ? en_alloc(sizeof(float) * (size_t)ngb * d * EN_W) : NULL;
        float *CPNb = nbr ? en_alloc(sizeof(float) * ngb * EN_W) : NULL;
        uint8_t *need = nbr ? malloc((size_t)maxnr * nc) : NULL;
        int64_t *key = nbr ? malloc(sizeof(int64_t) * nc) : NULL;
#ifdef EN_INT8
        int8_t *WQ = en_alloc((size_t)maxnr * wqs);
        float *PRM = malloc(sizeof(float) * 7 * maxnr), *wt = malloc(sizeof(float) * (d + 16));
        if (!WQ || !PRM || !wt) fail++;
#endif
        if (!bu || !bl || !scr || !tau || !bi || !cnt || !L || !ord || !band || !bid || !bdd || !nrow || !nkey || !srow ||
            !hist || (nbr && (!cl || !cb || !CPb || !CPNb || !need || !key)))
            fail++;
#pragma omp for schedule(dynamic, 1)
        for (int bb = 0; bb < nblk; bb++) {
            if (fail) continue;
            double t0w = en_now();
            const int a = blk[3 * bb], nr = blk[3 * bb + 1] - a;
#define EN_POS(e) (bp ? bp[e] : (e))
            const float *CPu = ix->CP, *CPNu = ix->CPN;
            if (nbr) {
                en_cands(ix, blk[3 * bb + 2], nbr, M, cl, cb, CPb, CPNb);
                CPu = CPb;
                CPNu = CPNb;
            }
            en_bounds(ix, X, bp, a, nr, CPu, CPNu, ngb, mc, L, Lw);
            if (nbr) /* each row's cells: nearest first by (bound, cell) until they hold R rows */
                for (int r = 0; r < nr; r++) {
                    uint8_t *nd = need + (size_t)r * nc;
                    const float *Lr = L + (size_t)r * Lw;
                    memset(nd, 0, nc);
                    /* (bound, cell) as one integer (bound >= 0: its bits order like it), INT64_MAX once taken; a
                     * minimum and its place by two loops the compiler vectorizes */
                    for (int j = 0; j < nc; j++) {
                        int32_t lb;
                        memcpy(&lb, Lr + j, 4);
                        key[j] = (int64_t)lb << 32 | (uint32_t)cl[j];
                    }
                    for (int64_t cum = 0, taken = 0; cum < R && taken < nc; taken++) {
                        int64_t mn = INT64_MAX;
                        for (int j = 0; j < nc; j++) mn = key[j] < mn ? key[j] : mn;
                        int best = 0;
                        while (key[best] != mn) best++;
                        key[best] = INT64_MAX;
                        nd[best] = 1;
                        cum += cnum[cl[best]];
                    }
                }
            for (int j = 0; j < nc; j++) {
                ord[j].key = 0;
                ord[j].c = j;
            }
            for (int r = 0; r < nr; r++) /* row by row: each sum in the same order, read along L's rows */
                for (int j = 0; j < nc; j++) ord[j].key += L[(size_t)r * Lw + j];
            qsort(ord, nc, sizeof(en_key), en_cmp_key);
            for (int r = 0; r < nr; r++) {
                cnt[r] = 0;
                tau[r] = FLT_MAX;
            }
            double t1w = en_now();
            t_b += t1w - t0w;
            for (int oi = 0; oi < nc; oi++) {
                const int j = ord[oi].c, b = nbr ? cl[j] : j, nb = cnum[b];
                const double *rb = rho + co[b];
                /* each row's prefix of b in groups of 16 rows: those with rho >= |q - c_b| - r (all of b while the
                 * row has no tau yet); a cell entirely beyond r needs no search. The rows that need any, by groups
                 * needed, most first (counting sort, stable): tiles of 6 rows with similar needs. */
                int nn = 0, top = 0;
                for (int i = 0; i < nr; i++) {
                    int lo = nb;
                    if (nbr && !need[(size_t)i * nc + j])
                        lo = 0;
                    else if (tau[i] != FLT_MAX) {
                        /* a row x of b with |q - c_b| - rho_x > sqrt(tau) is farther than tau: skipped */
                        double bound = (double)L[(size_t)i * Lw + j] - sqrt((double)tau[i]) * (1 + 1e-6);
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
                for (int u = 0; u < nn; u++) hist[nkey[u]]++;
                for (int g = top, pos = 0; g >= 1; g--) { int c = hist[g]; hist[g] = pos; pos += c; }
                for (int u = 0; u < nn; u++) srow[hist[nkey[u]]++] = u;
#ifdef EN_INT8
                for (int u = 0; u < nn; u++) {
                    const int i = nrow[u];
                    en_quant8(X + (size_t)qid[EN_POS(a + i)] * d, ix->cen + (size_t)b * d, ix->S + (size_t)b * d, d, ns,
                              WQ + (size_t)i * wqs, PRM + 7 * i, wt);
                }
                for (int t0 = 0; t0 < nn; t0 += EN_R) {
                    const int8_t *wq[EN_R];
                    float th[EN_R];
                    const float *pr[EN_R];
                    int rows[EN_R];
                    static const float prm0[7];
                    for (int r = 0; r < EN_R; r++) {
                        int ok = t0 + r < nn;
                        rows[r] = ok ? nrow[srow[t0 + r]] : -1;
                        wq[r] = ok ? WQ + (size_t)rows[r] * wqs : wq0;
                        pr[r] = ok ? PRM + 7 * rows[r] : prm0;
                        th[r] = ok ? tau[rows[r]] : -FLT_MAX;
                    }
                    const int g1 = cg0[b] + nkey[srow[t0]];
                    s_pairs += (int64_t)(g1 - cg0[b]) * EN_R * EN_W;
                    const __m512 epsv = _mm512_set1_ps(0x1p-16f);
                    for (int g = cg0[b]; g < g1; g++) {
                        const uint8_t *p8 = ix->P8 + (size_t)g * ns * 64;
                        __m512i z0 = _mm512_setzero_si512(), z1 = z0, z2 = z0, z3 = z0, z4 = z0, z5 = z0;
                        for (int t = 0; t < ns; t++) {
                            const __m512i cv = _mm512_load_si512((const void *)(p8 + 64 * t));
                            int32_t w4[EN_R];
                            for (int r = 0; r < EN_R; r++) memcpy(w4 + r, wq[r] + 4 * t, 4);
                            z0 = _mm512_dpbusd_epi32(z0, cv, _mm512_set1_epi32(w4[0]));
                            z1 = _mm512_dpbusd_epi32(z1, cv, _mm512_set1_epi32(w4[1]));
                            z2 = _mm512_dpbusd_epi32(z2, cv, _mm512_set1_epi32(w4[2]));
                            z3 = _mm512_dpbusd_epi32(z3, cv, _mm512_set1_epi32(w4[3]));
                            z4 = _mm512_dpbusd_epi32(z4, cv, _mm512_set1_epi32(w4[4]));
                            z5 = _mm512_dpbusd_epi32(z5, cv, _mm512_set1_epi32(w4[5]));
                        }
                        const __m512i zz[EN_R] = {z0, z1, z2, z3, z4, z5};
                        const __m512 r2v = _mm512_load_ps(ix->R2 + (size_t)g * EN_W), sav = _mm512_load_ps(ix->SA + (size_t)g * EN_W),
                                     rqv = _mm512_load_ps(ix->RQN + (size_t)g * EN_W), env = _mm512_load_ps(ix->EN + (size_t)g * EN_W);
                        for (int r = 0; r < EN_R; r++) {
                            const float *q5 = pr[r];
                            const __m512 If = _mm512_cvtepi32_ps(_mm512_sub_epi32(zz[r], _mm512_set1_epi32((int)q5[4])));
                            const __m512 sv = _mm512_add_ps(_mm512_set1_ps(q5[3]), r2v);
                            const __m512 est = _mm512_fnmadd_ps(_mm512_set1_ps(q5[0]), If, sv);
                            const __m512 fv = _mm512_fmadd_ps(epsv, sv, _mm512_set1_ps(q5[2])), tv = _mm512_set1_ps(th[r]);
                            if (!_mm512_cmp_ps_mask(_mm512_sub_ps(est, _mm512_fmadd_ps(_mm512_set1_ps(q5[1]), sav, fv)), tv, _CMP_LE_OQ))
                                continue; /* the plain margin rules out most groups; the smaller one below is never wider */
                            const __m512 e1 = _mm512_min_ps(_mm512_mul_ps(_mm512_set1_ps(q5[1]), sav), _mm512_mul_ps(_mm512_set1_ps(q5[5]), rqv));
                            const __m512 e2 = _mm512_min_ps(_mm512_set1_ps(q5[2]), _mm512_mul_ps(_mm512_set1_ps(q5[6]), env));
                            const __m512 mg = _mm512_add_ps(e1, _mm512_fmadd_ps(epsv, sv, e2));
                            const __m512 lv = _mm512_sub_ps(est, mg);
                            const __mmask16 m = _mm512_cmp_ps_mask(lv, tv, _CMP_LE_OQ);
                            if (!m) continue;
                            const int i = rows[r];
                            float *bui = bu + (size_t)i * cap, *bli = bl + (size_t)i * cap;
                            int32_t *bii = bi + (size_t)i * cap;
                            cnt[i] = en_put16(_mm512_add_ps(est, mg), lv, _mm512_load_si512((const void *)(PI + (size_t)g * EN_W)),
                                              m, bui, bli, bii, cnt[i]);
                            s_kept += __builtin_popcount(m);
                            if (cnt[i] > B) {
                                th[r] = tau[i] = en_tighten(bui, bli, bii, cnt + i, k, scr, B, X,
                                                            X + (size_t)qid[EN_POS(a + i)] * d, d, band);
                                s_sel++;
                            }
                        }
                    }
                }
#else
                for (int t0 = 0; t0 < nn; t0 += EN_R) {
                    const float *q[EN_R];
                    float nq[EN_R], th[EN_R];
                    int rows[EN_R];
                    for (int r = 0; r < EN_R; r++) {
                        int ok = t0 + r < nn;
                        rows[r] = ok ? nrow[srow[t0 + r]] : -1;
                        q[r] = ok ? X + (size_t)qid[EN_POS(a + rows[r])] * d : en_zero_row;
                        nq[r] = ok ? QN[EN_POS(a + rows[r])] : 0;
                        th[r] = ok ? tau[rows[r]] : -FLT_MAX;
                    }
                    const int g1 = cg0[b] + nkey[srow[t0]];
                    s_pairs += (int64_t)(g1 - cg0[b]) * EN_R * EN_W;
                    const __m256 two = _mm256_set1_ps(2.0f), mv = _mm256_set1_ps(mcf);
                    for (int g = cg0[b]; g < g1; g++) {
                        __m256 av[2 * EN_R];
                        en_dots(q, P + (size_t)g * d * EN_W, d, av);
                        const __m256 n0 = _mm256_load_ps(PN + (size_t)g * EN_W), n1 = _mm256_load_ps(PN + (size_t)g * EN_W + 8);
                        for (int r = 0; r < EN_R; r++) {
                            __m256 nqv = _mm256_set1_ps(nq[r]), s0 = _mm256_add_ps(n0, nqv), s1 = _mm256_add_ps(n1, nqv);
                            __m256 d0 = _mm256_fnmadd_ps(two, av[2 * r], s0), d1 = _mm256_fnmadd_ps(two, av[2 * r + 1], s1);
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
                                th[r] = tau[i] = en_tighten(bui, bli, bii, cnt + i, k, scr, B, X,
                                                            X + (size_t)qid[EN_POS(a + i)] * d, d, band);
                                s_sel++;
                            }
                        }
                    }
                }
#endif
                for (int i = 0; i < nr; i++) /* a first tau as soon as there are k + 1 candidates */
                    if (tau[i] == FLT_MAX && cnt[i] > k) {
                        tau[i] = en_tighten(bu + (size_t)i * cap, bl + (size_t)i * cap, bi + (size_t)i * cap, cnt + i, k,
                                            scr, B, X, X + (size_t)qid[EN_POS(a + i)] * d, d, band);
                        s_sel++;
                    }
            }
            double t2w = en_now();
            t_m += t2w - t1w;
            /* the k nearest by the double distance among the candidates whose lower bound is within the k-th
             * smallest upper bound; when only counted, those whose upper bound is below the k-th smallest lower
             * bound are certainly among them */
            for (int i = 0; i < nr; i++) {
                const int self = qid[EN_POS(a + i)], o = orow ? orow[a + i] : self;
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
                    else if (bli[e] <= tk) bid[nbd++] = bii[e];
                }
                en_d64s(xs, X, bid, nbd, d, bdd);
                for (int e = 0; e < nbd; e++) {
                    band[e].id = bid[e];
                    band[e].d = bdd[e];
                }
                en_sort_did(band, nbd);
                for (int e = 0; e < k - na; e++) {
                    if (idx) {
                        idx[(size_t)o * k + e] = band[e].id;
                        dist[(size_t)o * k + e] = sqrt(band[e].d);
                    } else if (idx32) {
                        idx32[(size_t)o * k + e] = band[e].id;
                        dist32[(size_t)o * k + e] = (float)sqrt(band[e].d);
                    } else
                        nm += marked[band[e].id];
                }
                if (!out) counts[o] = nm;
            }
#undef EN_POS
            t_f += en_now() - t2w;
        }
        free(bu); free(bl); free(scr); free(tau); free(bi); free(cnt); free(L); free(ord); free(band); free(nrow);
        free(nkey); free(srow); free(hist); free(cl); free(bid); free(bdd); free(cb); free(CPb); free(CPNb); free(need); free(key);
#ifdef EN_INT8
        free(WQ); free(PRM); free(wt);
#endif
    }
    st[0] += s_pairs; st[1] += s_kept; st[2] += s_sel; st[4] += s_need;
    st[6] += (int64_t)(t_b * 1e9); st[7] += (int64_t)(t_m * 1e9); st[8] += (int64_t)(t_f * 1e9);
    return fail ? -1 : 0;
}

static int en_cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

#define EN_CALIB 4000 /* rows sampled to calibrate the approximate search */

static int32_t *en_cell_nbrs(const en_index *ix, int M, int threads);

/* The neighbour cells and row budget of the approximate search: the smallest R whose recall (true neighbours found /
 * k, averaged) on EN_CALIB rows is at least `recall` over each cell's *Mp nearest cells; *Mp doubled (up to C - 1)
 * while no budget reaches it (Tahoe, k 15, 0.95: 64 cells reach 0.993 of the neighbours at 1M rows, 0.944 at 10M). The rows: one drawn in each of EN_CALIB equal ranges of sorted positions (by
 * cell, so cells in proportion to their rows; splitmix64, fixed seed); their exact neighbours from the exact search.
 * Inside a searched cell no true neighbour is lost (the bounds only drop rows farther than the k-th nearest found),
 * so a true neighbour is found exactly when its cell is searched: when the rows of the cells before it in the row's
 * order (en_search) are fewer than R. R is the smallest budget at which enough of those counts fall below it, and
 * the predicted recall is exact for the sample. *nbrp: the C x *Mp neighbour cells (en_cell_nbrs), the caller frees
 * it. Returns 0, 1 when no budget reaches `recall` even over C - 1 cells, -1 when out of memory. */
/* the calibration's rows: one drawn in each of S equal ranges of n sorted positions (splitmix64, fixed seed) */
static void en_calib_rows(int n, int S, int32_t *sp) {
    uint64_t s = 0xCA11B8A7Eull;
    for (int j = 0; j < S; j++) {
        int64_t lo = (int64_t)n * j / S, hi = (int64_t)n * (j + 1) / S;
        sp[j] = (int32_t)(lo + (int64_t)(en_rand(&s) % (uint64_t)(hi - lo)));
    }
}

static int en_calib_budget(const en_index *ix, const float *X, int k, int threads, int S, const int32_t *sp,
                           const int32_t *ti, int32_t **nbrp, int *Mp, double recall, int64_t *Rout, double *pred);

static int en_calibrate(const en_index *ix, const float *X, int k, int threads, int32_t **nbrp, int *Mp,
                        double recall, int64_t *Rout, double *pred) {
    const int n = ix->n, S = n < EN_CALIB ? n : EN_CALIB;
    int ret = -1;
    int32_t *sp = malloc(sizeof(int32_t) * S), *orow = malloc(sizeof(int32_t) * S);
    int32_t *ti = malloc(sizeof(int32_t) * (size_t)S * k);
    float *td = malloc(sizeof(float) * (size_t)S * k);
    int64_t st[EN_NSTATS] = {0};
    if (!sp || !orow || !ti || !td) goto done;
    en_calib_rows(n, S, sp);
    for (int j = 0; j < S; j++) orow[j] = j;
    { /* the exact search in blocks of up to 24 consecutive sampled rows (of nearby cells; one or two of a cell would
       * leave most of each 6-row tile empty) */
        const int G = 24, nb2 = (S + G - 1) / G;
        int *b2 = malloc(sizeof(int) * 3 * nb2);
        if (!b2) goto done;
        for (int b = 0; b < nb2; b++) {
            b2[3 * b] = b * G;
            b2[3 * b + 1] = (b + 1) * G < S ? (b + 1) * G : S;
            b2[3 * b + 2] = -1;
        }
        int e = en_search(ix, X, k, threads, nb2, b2, G, sp, NULL, 0, 0, orow, NULL, NULL, ti, td, NULL, NULL, st);
        free(b2);
        if (e) goto done;
    }
    ret = en_calib_budget(ix, X, k, threads, S, sp, ti, nbrp, Mp, recall, Rout, pred);
done:
    free(sp); free(orow); free(ti); free(td);
    return ret;
}

/* en_calibrate's budget from the S calibration rows (sorted positions sp) and their exact k nearest rows (ti, S x k):
 * uses the index's n, d, C, qid, rc, cnum, cen and QN (at the positions sp only). */
static int en_calib_budget(const en_index *ix, const float *X, int k, int threads, int S, const int32_t *sp,
                           const int32_t *ti, int32_t **nbrp, int *Mp, double recall, int64_t *Rout, double *pred) {
    const int d = ix->d;
    const double mc = (4.0 * d + 8.0) * ldexp(1.0, -24);
    int ret = -1, nblk, maxnr;
    int64_t *v = malloc(sizeof(int64_t) * (size_t)S * k);
    int *blk = NULL;
    if (!v) goto done;
    if ((nblk = en_blocks(ix, sp, S, &blk, &maxnr)) < 0) goto done;
    for (;; *Mp = 2 * *Mp < ix->C - 1 ? 2 * *Mp : ix->C - 1) {
        const int M = *Mp, nc = M + 1, ngb = (nc + EN_W - 1) / EN_W;
        free(*nbrp);
        const int32_t *nbr = *nbrp = en_cell_nbrs(ix, M, threads);
        if (!nbr) goto done;
        int fail = 0;
#pragma omp parallel num_threads(threads) reduction(+ : fail)
        {
            int32_t *cl = malloc(sizeof(int32_t) * nc);
            float *cb = en_alloc(sizeof(float) * (size_t)nc * d), *CPb = en_alloc(sizeof(float) * (size_t)ngb * d * EN_W);
            float *CPNb = en_alloc(sizeof(float) * ngb * EN_W), *L = en_alloc(sizeof(float) * (size_t)maxnr * ngb * EN_W);
            en_key *o = malloc(sizeof(en_key) * nc);
            int64_t *cum = malloc(sizeof(int64_t) * nc);
            if (!cl || !cb || !CPb || !CPNb || !L || !o || !cum) fail++;
#pragma omp for schedule(dynamic, 1)
            for (int bb = 0; bb < nblk; bb++) {
                if (fail) continue;
                const int a = blk[3 * bb], nr = blk[3 * bb + 1] - a;
                en_cands(ix, blk[3 * bb + 2], nbr, M, cl, cb, CPb, CPNb);
                en_bounds(ix, X, sp, a, nr, CPb, CPNb, ngb, mc, L, ngb * EN_W);
                for (int r = 0; r < nr; r++) {
                    for (int j = 0; j < nc; j++) { /* en_search's order: by bound, ties to the lower cell */
                        o[j].key = L[(size_t)r * ngb * EN_W + j];
                        o[j].c = cl[j];
                    }
                    qsort(o, nc, sizeof(en_key), en_cmp_key);
                    int64_t before = 0;
                    for (int j = 0; j < nc; j++) { /* cum[j]: rows of the cells before cl[j] */
                        int u = 0;
                        while (cl[u] != o[j].c) u++;
                        cum[u] = before;
                        before += ix->cnum[o[j].c];
                    }
                    for (int e = 0; e < k; e++) {
                        int c = ix->rc[ti[(size_t)(a + r) * k + e]], u = 0;
                        while (u < nc && cl[u] != c) u++;
                        v[(size_t)(a + r) * k + e] = u < nc ? cum[u] : INT64_MAX;
                    }
                }
            }
            free(cl); free(cb); free(CPb); free(CPNb); free(L); free(o); free(cum);
        }
        if (fail) goto done;
        {
            const int64_t tot = (int64_t)S * k;
            qsort(v, tot, sizeof(int64_t), en_cmp_i64);
            int64_t want = (int64_t)ceil(recall * (double)tot - 1e-9);
            if (want < 1) want = 1;
            if (want > tot) want = tot;
            if (v[want - 1] == INT64_MAX) {
                if (M >= ix->C - 1) { ret = 1; goto done; }
                continue;
            }
            int64_t R = v[want - 1] + 1, got = 0;
            if (R < k + 1) R = k + 1;
            while (got < tot && v[got] < R) got++;
            *Rout = R;
            *pred = (double)got / (double)tot;
        }
        break;
    }
    ret = 0;
done:
    free(v); free(blk);
    return ret;
}

static int en_knn(const float *X, int n, int d, int k, int threads, int cell, int approx, double recall,
                  int64_t budget, int M, int64_t *idx, double *dist, int32_t *idx32, float *dist32,
                  const uint8_t *marked, int32_t *counts, int64_t *stats);

/* When the team has one thread per CPU of the calling thread's CPU set, thread t runs only on the t-th of those CPUs
 * for the call (en_pin returns 1; en_unpin gives every thread the set back). Unpinned, the threads that spin at the
 * barriers get stacked on one CPU by the scheduler now and then: the index build of Tahoe 1M took 3-12 s instead of
 * 0.4 s in 9 of 16 runs on 4 CPUs (docs/experiments.md; eca-umap's "Threads and NUMA nodes"). With fewer threads than
 * CPUs nothing is pinned, and a call from inside a pinned call (one CPU) keeps it. Every parallel region here runs
 * with all the threads (or fewer on tiny inputs: the first ones, still pinned), so libgomp keeps the same threads. */
#if defined(__linux__) && defined(_OPENMP)
static int en_pin(int threads, cpu_set_t *set) {
    if (threads < 2 || omp_in_parallel() || sched_getaffinity(0, sizeof(*set), set) || CPU_COUNT(set) != threads)
        return 0;
    int cpus[CPU_SETSIZE], nc = 0, full = 0;
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, set)) cpus[nc++] = c;
#pragma omp parallel num_threads(threads)
    {
        if (omp_get_num_threads() == threads) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpus[omp_get_thread_num()], &one);
            pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
#pragma omp master
        full = omp_get_num_threads() == threads;
    }
    return full;
}

static void en_unpin(int threads, const cpu_set_t *set) {
#pragma omp parallel num_threads(threads)
    pthread_setaffinity_np(pthread_self(), sizeof(*set), set);
}
#endif

/* each cell's M nearest other cells by their centres (the exact search), C x M; NULL when out of memory */
static int32_t *en_cell_nbrs(const en_index *ix, int M, int threads) {
    int32_t *nbr = malloc(sizeof(int32_t) * (size_t)ix->C * M);
    float *dd = malloc(sizeof(float) * (size_t)ix->C * M);
    if (!nbr || !dd || en_knn(ix->cen, ix->C, ix->d, M, threads, 512, 0, 0, 0, 0, NULL, NULL, nbr, dd, NULL, NULL, NULL)) {
        free(nbr);
        nbr = NULL;
    }
    free(dd);
    return nbr;
}

/* en_knn's first part: the index and, for the approximate search, each cell's *Mp neighbour cells (*nbrp) and the row
 * budget *Rp (0: the exact search, *nbrp NULL). Returns 0, or -1 when out of memory; the caller frees ix and *nbrp
 * either way. */
static int en_prep(const float *X, int n, int d, int k, int threads, int cell, int approx, double recall,
                   int64_t budget, int *Mp, en_index *ix, int32_t **nbrp, int64_t *Rp, int64_t *st) {
    int M = *Mp;
    *nbrp = NULL;
    *Rp = 0;
    if (en_index_build(X, n, d, cell, approx, threads, ix)) return -1; /* ix zeroed: freeing it again is a no-op */
    st[3] = ix->C;
    if (approx && M > ix->C - 1) M = ix->C - 1;
    if (approx && M >= 1) {
        double tc = en_now(), pred = 0;
        if (budget > 0) {
            if (!(*nbrp = en_cell_nbrs(ix, M, threads))) return -1;
            *Rp = budget;
        } else {
            int c = en_calibrate(ix, X, k, threads, nbrp, &M, recall, Rp, &pred);
            if (c < 0) return -1;
            if (c > 0) *Rp = 0;
        }
        st[10] = (int64_t)(pred * 1e6);
        st[11] = (int64_t)((en_now() - tc) * 1e9);
        st[12] = M;
        if (*Rp >= n) *Rp = 0;
        if (!*Rp) {
            free(*nbrp);
            *nbrp = NULL;
            st[10] = 1000000;
        }
    }
    st[9] = *Rp;
    *Mp = M;
    return 0;
}

/* How many of the m values at X are NaN, infinite or beyond 1e15 in magnitude, read as bits (no float compare, so
 * no compiler option can let a NaN pass): 0x58635fa9 is float 1e15 = 999999986991104, the largest float <= 1e15. */
static int64_t en_unbounded(const float *X, int64_t m, int threads) {
    int64_t bad = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static) num_threads(threads)
    for (int64_t i = 0; i < m; i++) {
        uint32_t u;
        memcpy(&u, X + i, 4);
        bad += (u & 0x7fffffffu) > 0x58635fa9u;
    }
    return bad;
}

/* The approximate search's plan for another device (eca_neighbors' GPU search, _gpu.cu): en_knn's index and
 * calibration, then the row at each sorted position (qid, n, the caller's) and, malloc'ed for the caller to free,
 * the cell offsets in sorted positions (*cop, C + 1) and the centres (*cenp, C x d), and each cell's *Mp neighbour
 * cells (*nbrp, C x *Mp). *Rp 0: the exact search, *nbrp NULL. Returns 0, or -1 when out of memory. */
static int en_plan(const float *X, int n, int d, int k, int threads, int cell, double recall, int64_t budget, int M,
                   int32_t *qid, int *Cp, int32_t **cop, float **cenp, int32_t **nbrp, int *Mp, int64_t *Rp,
                   int64_t *stats) {
    if (threads < 1) threads = 1;
    if (cell < 16) cell = 16;
    en_lut_init();
#if defined(__linux__) && defined(_OPENMP)
    cpu_set_t pin_set;
    const int pinned = en_pin(threads, &pin_set);
#endif
    int ret = -1;
    int64_t st[EN_NSTATS] = {0}, R = 0;
    double t0 = en_now();
    en_index ix;
    int32_t *nbr = NULL;
    *cop = NULL;
    *cenp = NULL;
    *nbrp = NULL;
    if (en_prep(X, n, d, k, threads, cell, 1, recall, budget, &M, &ix, &nbr, &R, st)) goto done;
    if (!(*cop = malloc(sizeof(int32_t) * (ix.C + 1))) || !(*cenp = malloc(sizeof(float) * (size_t)ix.C * d))) goto done;
    memcpy(qid, ix.qid, sizeof(int32_t) * n);
    memcpy(*cop, ix.co, sizeof(int32_t) * (ix.C + 1));
    memcpy(*cenp, ix.cen, sizeof(float) * (size_t)ix.C * d);
    *Cp = ix.C;
    *Mp = M;
    *Rp = R;
    *nbrp = nbr;
    nbr = NULL;
    st[5] = (int64_t)((en_now() - t0) * 1e9) - st[11];
    ret = 0;
done:
    if (ret) {
        free(*cop);
        free(*cenp);
        *cop = NULL;
        *cenp = NULL;
    }
    if (stats) memcpy(stats, st, sizeof(st));
    en_index_free(&ix);
    free(nbr);
#if defined(__linux__) && defined(_OPENMP)
    if (pinned) en_unpin(threads, &pin_set);
#endif
    return ret;
}

/* en_prep's neighbour cells and row budget for another device (eca_neighbors' GPU search, _gpu.cu) from its index
 * (qid, rc, co: C + 1, cen: C x d, en_index_build's) and the exact k nearest rows (ti, S x k) of the calibration's S
 * rows (en_calib_rows): *nbrp (C x *Mp, malloc'ed for the caller to free; NULL with *Rp 0: the exact search).
 * Returns 0, or -1 when out of memory. */
static int en_calib(const float *X, int n, int d, int k, int threads, const int32_t *qid, const int32_t *rc,
                    const int32_t *co, int C, const float *cen, const int32_t *ti, int S, double recall,
                    int64_t budget, int M, int32_t **nbrp, int *Mp, int64_t *Rp, int64_t *stats) {
    if (threads < 1) threads = 1;
    en_lut_init();
#if defined(__linux__) && defined(_OPENMP)
    cpu_set_t pin_set;
    const int pinned = en_pin(threads, &pin_set);
#endif
    int ret = -1;
    int64_t st[EN_NSTATS] = {0}, R = 0;
    en_index ix;
    memset(&ix, 0, sizeof(ix));
    int32_t *sp = malloc(sizeof(int32_t) * (S > 0 ? S : 1));
    ix.n = n;
    ix.d = d;
    ix.C = C;
    ix.qid = (int32_t *)qid;
    ix.rc = (int *)rc;
    ix.co = (int *)co;
    ix.cen = (float *)cen;
    ix.cnum = malloc(sizeof(int) * (C > 0 ? C : 1));
    ix.QN = calloc(n > 0 ? n : 1, sizeof(float)); /* only the calibration rows' are read */
    *nbrp = NULL;
    if (!sp || !ix.cnum || !ix.QN) goto done;
    for (int c = 0; c < C; c++) ix.cnum[c] = co[c + 1] - co[c];
    en_calib_rows(n, S, sp);
    for (int j = 0; j < S; j++) ix.QN[sp[j]] = en_norm(X + (size_t)qid[sp[j]] * d, d);
    st[3] = C;
    if (M > C - 1) M = C - 1;
    if (M >= 1) {
        double tc = en_now(), pred = 0;
        if (budget > 0) {
            if (!(*nbrp = en_cell_nbrs(&ix, M, threads))) goto done;
            R = budget;
        } else {
            if (S != (n < EN_CALIB ? n : EN_CALIB)) goto done;
            int c = en_calib_budget(&ix, X, k, threads, S, sp, ti, nbrp, &M, recall, &R, &pred);
            if (c < 0) goto done;
            if (c > 0) R = 0;
        }
        st[10] = (int64_t)(pred * 1e6);
        st[11] = (int64_t)((en_now() - tc) * 1e9);
        st[12] = M;
        if (R >= n) R = 0;
        if (!R) {
            free(*nbrp);
            *nbrp = NULL;
            st[10] = 1000000;
        }
    }
    st[9] = R;
    *Mp = M;
    *Rp = R;
    ret = 0;
done:
    if (ret) {
        free(*nbrp);
        *nbrp = NULL;
    }
    if (stats) memcpy(stats, st, sizeof(st));
    free(sp);
    free(ix.cnum);
    free(ix.QN);
#if defined(__linux__) && defined(_OPENMP)
    if (pinned) en_unpin(threads, &pin_set);
#endif
    return ret;
}

/* Returns 0, or -1 when out of memory. Output, n x k (input order): each row's k nearest other rows nearest first
 * and their distances, into idx/dist (int64, double) or idx32/dist32 (int32, float); or, with neither, counts: n
 * int32, how many of each row's k nearest other rows are marked (marked: n bytes, 0 or 1), the candidates certainly
 * among the k nearest counted without their double distance. stats: NULL or EN_NSTATS int64 (above). cell: target
 * rows per k-means cell. approx: the approximate search (en_search) over each cell's M nearest cells with a row
 * budget R: `budget` when > 0, else calibrated to `recall` (en_calibrate); the exact search when no budget reaches it
 * or the budget is n or more. Every result is the same for any number of threads. */
static int en_knn(const float *X, int n, int d, int k, int threads, int cell, int approx, double recall,
                  int64_t budget, int M, int64_t *idx, double *dist, int32_t *idx32, float *dist32,
                  const uint8_t *marked, int32_t *counts, int64_t *stats) {
    if (threads < 1) threads = 1;
    if (cell < 16) cell = 16;
    en_lut_init();
#if defined(__linux__) && defined(_OPENMP)
    cpu_set_t pin_set;
    const int pinned = en_pin(threads, &pin_set);
#endif
    int ret = -1, nblk, maxnr;
    int64_t st[EN_NSTATS] = {0};
    double t0 = en_now();
    en_index ix;
    int *blk = NULL;
    int32_t *nbr = NULL;
    int64_t R = 0;
    if (en_prep(X, n, d, k, threads, cell, approx, recall, budget, &M, &ix, &nbr, &R, st)) goto done;
    if ((nblk = en_blocks(&ix, NULL, n, &blk, &maxnr)) < 0) goto done;
    st[5] = (int64_t)((en_now() - t0) * 1e9) - st[11];
    ret = en_search(&ix, X, k, threads, nblk, blk, maxnr, NULL, nbr, M, R, NULL, idx, dist, idx32, dist32, marked,
                    counts, st);
done:
    if (stats) memcpy(stats, st, sizeof(st));
    en_index_free(&ix);
    free(blk);
    free(nbr);
#if defined(__linux__) && defined(_OPENMP)
    if (pinned) en_unpin(threads, &pin_set);
#endif
    return ret;
}

#endif
