/* eca_neighbors.h's functions: en_knn of _knn.h as the Python package calls it (_core.pyx), its defaults (cell 512,
 * budget 0, 64 neighbour cells). Built by setup.py into libeca_neighbors.so (x86-64-v3) and libeca_neighbors_v4.so
 * (x86-64-v4 + VNNI) with the flags of _core / _core_v4; ECA_NEIGHBORS_VERSION is the package's version. Only the
 * functions below are exported (-fvisibility=hidden). */
#include "_knn.h" /* first: it defines _GNU_SOURCE */
#include "eca_neighbors.h"

#include <stdio.h>

#define API __attribute__((visibility("default")))
/* code that runs before the CPU is known: no instructions beyond the x86-64 baseline */
#define BASE __attribute__((target("arch=x86-64")))

API BASE int eca_neighbors_abi(void) { return ECA_NEIGHBORS_ABI; }

API BASE const char *eca_neighbors_version(void) { return ECA_NEIGHBORS_VERSION; }

API BASE const char *eca_neighbors_init(void) {
    __builtin_cpu_init();
#ifdef EN_INT8
    if (!__builtin_cpu_supports("x86-64-v4") || !__builtin_cpu_supports("avx512vnni"))
        return "this CPU lacks x86-64-v4 with AVX-512 VNNI (use libeca_neighbors.so)";
#else
    if (!__builtin_cpu_supports("x86-64-v3")) return "this CPU lacks x86-64-v3 (AVX2, FMA)";
#endif
    return NULL;
}

static int bad(char *err, int errlen, const char *why) {
    if (err && errlen > 0) snprintf(err, (size_t)errlen, "eca_neighbors: %s", why);
    return 1;
}

static int checked(int64_t n, int d, int k, int approx, double recall, int threads, char *err, int errlen) {
    if (d < 1 || d > 1024) return bad(err, errlen, "d must be 1 to 1024");
    if (n > INT32_MAX) return bad(err, errlen, "at most 2^31 - 1 rows");
    if (k < 1 || k >= n) return bad(err, errlen, "k must be 1 to n - 1");
    if (approx && !(recall > 0 && recall <= 1)) return bad(err, errlen, "recall must be in (0, 1]");
    if (threads < 1) return bad(err, errlen, "threads must be 1 or more");
    return 0;
}

static int run(const float *X, int64_t n, int d, int k, int approx, double recall, int threads, int32_t *idx,
               float *dist, const uint8_t *marked, int32_t *counts, char *err, int errlen) {
    if (checked(n, d, k, approx, recall, threads, err, errlen)) return 1;
    if (en_knn(X, (int)n, d, k, threads, 512, approx != 0, recall, 0, 64, NULL, NULL, idx, dist, marked, counts,
               NULL)) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "eca_neighbors: out of memory in the neighbour search");
        return 2;
    }
    return 0;
}

API int eca_neighbors_knn(const float *X, int64_t n, int d, int k, int approx, double recall, int threads,
                          int32_t *idx, float *dist, char *err, int errlen) {
    return run(X, n, d, k, approx, recall, threads, idx, dist, NULL, NULL, err, errlen);
}

API int eca_neighbors_knn_counts(const float *X, int64_t n, int d, int k, int approx, double recall, int threads,
                                 const uint8_t *marked, int32_t *counts, char *err, int errlen) {
    return run(X, n, d, k, approx, recall, threads, NULL, NULL, marked, counts, err, errlen);
}
