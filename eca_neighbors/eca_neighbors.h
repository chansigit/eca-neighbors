/* eca-neighbors' C interface (since 0.0.5): the search of eca_neighbors.knn and knn_counts without Python.
 *
 * Two builds of the same code, in the wheel's eca_neighbors/ directory: libeca_neighbors.so (x86-64-v3: AVX2, FMA)
 * and libeca_neighbors_v4.so (x86-64-v4 + AVX-512 VNNI), the same results from both. Load one with dlopen, check
 * eca_neighbors_abi() == ECA_NEIGHBORS_ABI, then eca_neighbors_init() (NULL: this build runs on this CPU; try v4
 * first, then v3). libgomp comes with the wheel (eca_neighbors.libs/, found through the libraries' RUNPATH).
 *
 * Results: the same, bit for bit, as eca_neighbors.knn(X, k, approx=, recall=, compact=True) and
 * eca_neighbors.knn_counts(X, k, marked, approx=, recall=) of the same version, for any number of threads and from
 * either build; approximate results are fixed by X, k, recall and the version (fixed seeds, the package's defaults:
 * cell 512, the budget calibrated to recall, 64 neighbour cells). The functions read X (and marked) only, write only
 * their outputs and err, read no environment variable and no file, and may run in several threads at once (each call
 * its own OpenMP team; do not call them from inside an OpenMP parallel region: that call runs on one thread). When
 * `threads` equals the number of CPUs in the calling thread's affinity mask, the team's threads are pinned one per
 * CPU for the call and get the mask back before it returns.
 *
 * Checked here (else a non-zero return and the reason in err): 1 <= d <= 1024, 1 <= k < n, n <= 2^31 - 1,
 * 0 < recall <= 1 when approx, threads >= 1. Not checked: that X is finite with |x| <= 1e15 (the Python package
 * refuses other values; the search assumes them), that marked holds only 0 and 1.
 * Returns: 0; 1 an argument out of range; 2 out of memory. */
#ifndef ECA_NEIGHBORS_H
#define ECA_NEIGHBORS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECA_NEIGHBORS_ABI 1 /* raised when a signature or a contract above changes */

int eca_neighbors_abi(void);

/* the package version ("0.0.5"); a build from an unreleased commit adds it ("0.0.5+g1234567"); both builds the same */
const char *eca_neighbors_version(void);

/* NULL when this build can run on this CPU, else why not */
const char *eca_neighbors_init(void);

/* each row's k nearest other rows of X (n x d, row-major float32): idx and dist, n x k each, allocated by the caller;
 * nearest first by the squared distance summed in double, ties to the lower row; dist the square roots, as float32.
 * approx: the approximate search with mean recall `recall` on the calibration sample (ignored when 0). */
int eca_neighbors_knn(const float *X, int64_t n, int d, int k, int approx, double recall, int threads, int32_t *idx,
                      float *dist, char *err, int errlen);

/* for each row, how many of its k nearest other rows (as eca_neighbors_knn) are marked (n bytes, 0 or 1): counts, n
 * int32, allocated by the caller (Scrublet's simulated doublets among the neighbours) */
int eca_neighbors_knn_counts(const float *X, int64_t n, int d, int k, int approx, double recall, int threads,
                             const uint8_t *marked, int32_t *counts, char *err, int errlen);

#ifdef __cplusplus
}
#endif

#endif
