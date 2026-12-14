// eca-neighbors' approximate search on NVIDIA GPUs (0.0.4). eng_index builds the index as en_plan in _knn.h does and
// finds the calibration rows' exact neighbours; the CPU computes the row budget from them (en_calib_budget). Then
// eng_search: each row chooses its cells as en_search does (the lower bounds of its distance to its
// cell's centre and to its M neighbour cells' by the same float and double operations, nearest first by (bound,
// cell) until they hold R rows) and gets the exact k nearest among their rows (the squared distance summed in double,
// ties to the lower row): the same neighbours and distances as knn(approx=True) on the CPU, bit for bit.
//
// The search: groups of up to QG rows of one cell, a thread block each (taken from a counter; a group is searched
// whole by one block, so the result does not depend on the schedule), go through the union of their rows' cells; for
// each, the rows that chose it, TQ at a time, against its rows, TC at a time: float32 dot products in shared-memory
// tiles; a candidate is kept when its distance's lower bound (the float32 estimate minus en_search's error bound) is
// within the row's threshold tau. A row's candidates gather in a buffer; when it fills, tau becomes the k-th smallest
// upper bound and the candidates beyond it go (en_tighten). Last, those within the k-th smallest upper bound are
// ranked by their double distance. The float32 part only filters: its order of operations does not change the result.
// On compute capability 8.0 and later the dot products run on the tensor cores in TF32, of the rows' differences from
// the centre of the cell searched (small, so the wider error bound costs little); the result is the same. There the
// tiles hold whole rows: the candidates' differences from their own cell's centre are computed once (k_resid) and
// copied TB rows at a time by cp.async, the next chunk's copy during this one's test.
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

namespace {

void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("eca-neighbors CUDA: ") + what + ": " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)

constexpr int QG = 1024;  // rows of one cell per group (a block)
constexpr int TQ = 64;   // of those per tile
constexpr int TC = 128;  // candidate rows per tile
constexpr int DK = 8;    // dimensions per step of a tile
constexpr int NT = 256;  // threads per block of the search: 16 x 16, each 4 rows x 8 candidates
constexpr int NW = NT / 32;
constexpr int TB = 128;  // on the tensor cores: candidate rows per tile (whole rows; TQ rows, 4 threads each)
constexpr int NWN = TB / 32, NWM = NW / NWN, MI = TQ / NWM / 16;  // warps along the candidates, the rows; m16 a warp
static_assert(NT == 4 * TQ && NWN * NWM == NW && MI * 16 * NWM == TQ && 2 * TB >= TC, "the tensor-core tiles");
constexpr unsigned FULL = 0xffffffffu;
constexpr int ENG_NSTATS = 13;

__device__ __forceinline__ uint32_t tf32(float x) {  // rounded to TF32 (10 bits of mantissa), to nearest
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

// c += a b on the tensor cores: 16 x 8 (row-major) times 8 x 8 (column-major), TF32 in, float32 accumulated
__device__ __forceinline__ void mma8(float *c, const uint32_t *a, const uint32_t *b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();  // the host runs the tensor-core search on compute capability 8.0 and later only
#endif
}

// 16 bytes from global to shared memory, asynchronously; n < 16: the rest zeros (n 0: nothing read)
__device__ __forceinline__ void cp16(void *dst, const void *src, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src),
                 "r"(n)
                 : "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ void cp_wait() {  // this thread's copies done (cp.async.wait_all: a commit and a wait)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

template <class T>
struct Dev {  // device memory, freed with the object
    T *p = nullptr;
    explicit Dev(size_t n) {
        if (n) check(cudaMalloc(&p, n * sizeof(T)), ("cudaMalloc of " + std::to_string(n * sizeof(T)) + " bytes").c_str());
    }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev &) = delete;
    Dev &operator=(const Dev &) = delete;
};

template <class T>
struct Pinned {  // page-locked host memory
    T *p = nullptr;
    explicit Pinned(size_t n) { if (n) CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable)); }  // any device's
    ~Pinned() { if (p) cudaFreeHost(p); }
    Pinned(const Pinned &) = delete;
    Pinned &operator=(const Pinned &) = delete;
};

// The rows eng_index leaves on its devices for eng_search (input order, padded to dp), each freed by the search there
// or with the object
struct Kept {
    int64_t n = 0;
    int d = 0;
    std::vector<int> dev;
    std::vector<float *> Xd;  // Xd[i] on dev[i]
    float *take(int dv) {  // device dv's rows, once
        for (size_t i = 0; i < dev.size(); i++)
            if (dev[i] == dv) return __atomic_exchange_n(&Xd[i], (float *)nullptr, __ATOMIC_ACQ_REL);
        return nullptr;
    }
    ~Kept() {
        int cur = 0;
        cudaGetDevice(&cur);
        for (size_t i = 0; i < dev.size(); i++)
            if (Xd[i]) {
                cudaSetDevice(dev[i]);
                cudaFree(Xd[i]);
            }
        cudaSetDevice(cur);
    }
};

struct Stream {  // a stream that does not wait for the default one
    cudaStream_t s = nullptr;
    Stream() { CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

struct Events {  // CUDA events, destroyed with the object
    cudaEvent_t e[8] = {};
    Events() { for (auto &x : e) CK(cudaEventCreate(&x)); }
    ~Events() { for (auto x : e) if (x) cudaEventDestroy(x); }
};

template <class T>
void up(T *dst, const T *src, size_t n) { CK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice)); }

// Xs[p] = Xd[qid[p]] (rows of dp floats)
__global__ void k_rows_by(const float *Xd, const int32_t *qid, int64_t n, int dp, float *Xs) {
    const int64_t tot = n * (dp / 4);
    for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < tot; e += (int64_t)gridDim.x * blockDim.x) {
        const int64_t p = e / (dp / 4), t = e - p * (dp / 4);
        ((float4 *)Xs)[e] = ((const float4 *)(Xd + (int64_t)qid[p] * dp))[t];
    }
}

// squared norms summed in double, rounded to float (en_norm)
__global__ void k_norms(const float *A, int64_t m, int d, int dp, float *out) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x) {
        const float *x = A + i * dp;
        double s = 0;
        for (int t = 0; t < d; t++) {
            const double v = x[t];
            s = __dadd_rn(s, __dmul_rn(v, v));
        }
        out[i] = __double2float_rn(s);
    }
}

template <class T>
__device__ __forceinline__ T wsum(T v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

__device__ __forceinline__ int wsum(int v) {  // one instruction on compute capability 8.0 and later
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(FULL, v);
#else
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
#endif
}

__device__ __forceinline__ uint32_t wmin(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(FULL, v);
#else
    for (int o = 16; o; o >>= 1) v = min(v, __shfl_xor_sync(FULL, v, o));
    return v;
#endif
}

__device__ __forceinline__ uint32_t wmax(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(FULL, v);
#else
    for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(FULL, v, o));
    return v;
#endif
}

__device__ __forceinline__ float lfinish(float a, float nq, float cb, double mc);

// A lower bound of |q - y| (y a centre, cb its squared norm, nq q's), en_bounds' operations: the dot product a chain
// of fused multiply-adds in dimension order (by float4 loads: rows padded to dp, 16-byte aligned), then (|y|^2 + |q|^2)
// - 2 a in one rounding, then in double the error bound off, the square root, rounded down to a float.
__device__ __forceinline__ float lbound(const float *q, float nq, const float *y, float cb, int d, double mc) {
    float a = 0.f;
    for (int t = 0; t < d >> 2; t++) {
        const float4 x4 = ((const float4 *)q)[t], y4 = ((const float4 *)y)[t];
        a = __fmaf_rn(x4.x, y4.x, a);
        a = __fmaf_rn(x4.y, y4.y, a);
        a = __fmaf_rn(x4.z, y4.z, a);
        a = __fmaf_rn(x4.w, y4.w, a);
    }
    for (int t = d & ~3; t < d; t++) a = __fmaf_rn(q[t], y[t], a);
    return lfinish(a, nq, cb, mc);
}

__device__ __forceinline__ float lfinish(float a, float nq, float cb, double mc) {  // lbound from the dot product a
    const float w = __fmaf_rn(-2.f, a, __fadd_rn(cb, nq));
    const double lo = __dsub_rn((double)w, __dmul_rn(mc, __dadd_rn((double)nq, (double)cb)));
    const double s = __dsqrt_rn(fmax(lo, 0.0));
    float f = __double2float_rn(s);
    if ((double)f > s) f = __uint_as_float(__float_as_uint(f) - 1u);  // f > 0 there
    return f;
}

// Each row's cells as en_search chooses them: one bit per candidate cell j of the row's cell c (j 0: c, j > 0:
// nbr[c M + j - 1]), W words a row (rows from pbase), for the groups g0 .. g1. A block per group, a warp per row. The
// bound: en_bounds' operations (the dot product a chain of fused multiply-adds in dimension order, then (|c|^2 +
// |q|^2) - 2 a in one rounding, then in double the error bound off, the square root, rounded down to a float). The
// cells nearest first by (bound, cell) until they hold R rows: up to F, the smallest bound whose cells up to it hold R
// rows, found bit by bit (the bounds are >= 0: their bits order as they do; all cells when they hold fewer), and of
// the cells at F those up to cell I, found the same way when there are several.
__global__ void k_cells(const float *__restrict__ Xs, const float *__restrict__ QN, const float *__restrict__ cen,
                        const float *__restrict__ CN, const int32_t *__restrict__ co, const int32_t *__restrict__ nbr,
                        int d, int dp, int M, int64_t R, double mc, const int4 *__restrict__ grp, int g0, int g1, int64_t pbase,
                        int W, uint32_t *__restrict__ sel, unsigned long long *__restrict__ stat) {
    extern __shared__ __align__(16) unsigned char sh[];
    const int nc = M + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    uint32_t *fb = (uint32_t *)sh + (size_t)warp * nc;  // the bounds' bits, lane-strided: each lane its own
    int32_t *cl = (int32_t *)sh + (size_t)nw * nc, *cn = cl + nc;
    long long rows = 0;
    for (int g = g0 + blockIdx.x; g < g1; g += gridDim.x) {
        const int4 G = grp[g];
        __syncthreads();
        for (int j = threadIdx.x; j < nc; j += blockDim.x) {
            const int b = j ? nbr[(int64_t)G.x * M + j - 1] : G.x;
            cl[j] = b;
            cn[j] = co[b + 1] - co[b];
        }
        __syncthreads();
        for (int p = G.y + warp; p < G.z; p += nw) {
            const float *q = Xs + (int64_t)p * dp;
            const float nq = QN[p];
            for (int j = lane; j < nc; j += 32) {
                const int b = cl[j];
                fb[j] = __float_as_uint(lbound(q, nq, cen + (int64_t)b * dp, CN[b], d, mc));
            }
            uint32_t F = 0, I = 0xffffffffu;
            for (int bit = 30; bit >= 0; bit--) {
                const uint32_t T = F | ((1u << bit) - 1);
                int h = 0;
                for (int j = lane; j < nc; j += 32) h += fb[j] <= T ? cn[j] : 0;
                if (wsum(h) < R) F |= 1u << bit;
            }
            int below = 0, at = 0;
            for (int j = lane; j < nc; j += 32) {
                below += fb[j] < F ? cn[j] : 0;
                at += fb[j] == F;
            }
            below = wsum(below);
            if (wsum(at) > 1) {
                I = 0;
                for (int bit = 30; bit >= 0; bit--) {
                    const uint32_t T = I | ((1u << bit) - 1);
                    int h = 0;
                    for (int j = lane; j < nc; j += 32) h += fb[j] == F && (uint32_t)cl[j] <= T ? cn[j] : 0;
                    if (below + wsum(h) < R) I |= 1u << bit;
                }
            }
            for (int j0 = 0; j0 < nc; j0 += 32) {
                const int j = j0 + lane;
                const bool tk = j < nc && (fb[j] < F || (fb[j] == F && (uint32_t)cl[j] <= I));
                if (tk) rows += cn[j];
                const unsigned m = __ballot_sync(FULL, tk);
                if (!lane) sel[(p - pbase) * W + (j0 >> 5)] = m;
            }
        }
    }
    rows = wsum(rows);
    if (!lane && rows) atomicAdd(stat, (unsigned long long)rows);
}

// k_cells for up to 32 NI cells: lane's cells j = lane + 32 i held in registers, their dot products side by side (each
// still a chain in dimension order), F searched from the highest bit where the smallest and largest bound differ (the
// same F: the smallest bound whose cells up to it hold R rows). The same choice as k_cells.
template <int NI>
__global__ void k_cells_r(const float *__restrict__ Xs, const float *__restrict__ QN, const float *__restrict__ cen,
                          const float *__restrict__ CN, const int32_t *__restrict__ co, const int32_t *__restrict__ nbr,
                          int d, int dp, int M, int64_t R, double mc, const int4 *__restrict__ grp, int g0, int g1,
                          int64_t pbase, int W, uint32_t *__restrict__ sel, unsigned long long *__restrict__ stat) {
    const int nc = M + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    long long rows = 0;
    for (int g = g0 + blockIdx.x; g < g1; g += gridDim.x) {
        const int4 G = grp[g];
        int cid[NI], cnt[NI], tot = 0;  // past nc: cell 0, no rows
#pragma unroll
        for (int i = 0; i < NI; i++) {
            const int j = lane + 32 * i;
            cid[i] = j >= nc ? 0 : j ? nbr[(int64_t)G.x * M + j - 1] : G.x;
            cnt[i] = j < nc ? co[cid[i] + 1] - co[cid[i]] : 0;
            tot += cnt[i];
        }
        tot = wsum(tot);
        for (int p = G.y + warp; p < G.z; p += nw) {
            const float *q = Xs + (int64_t)p * dp;
            const float nq = QN[p];
            float a[NI];
#pragma unroll
            for (int i = 0; i < NI; i++) a[i] = 0.f;
            for (int t = 0; t < d >> 2; t++) {
                const float4 x4 = ((const float4 *)q)[t];
#pragma unroll
                for (int i = 0; i < NI; i++) {
                    const float4 y4 = ((const float4 *)(cen + (int64_t)cid[i] * dp))[t];
                    a[i] = __fmaf_rn(x4.x, y4.x, a[i]);
                    a[i] = __fmaf_rn(x4.y, y4.y, a[i]);
                    a[i] = __fmaf_rn(x4.z, y4.z, a[i]);
                    a[i] = __fmaf_rn(x4.w, y4.w, a[i]);
                }
            }
            for (int t = d & ~3; t < d; t++)
#pragma unroll
                for (int i = 0; i < NI; i++) a[i] = __fmaf_rn(q[t], cen[(int64_t)cid[i] * dp + t], a[i]);
            uint32_t f[NI], lo = 0xffffffffu, hi = 0;  // past nc: all ones, above every F (F < 2^31)
#pragma unroll
            for (int i = 0; i < NI; i++) {
                f[i] = 0xffffffffu;
                if (lane + 32 * i < nc) {
                    f[i] = __float_as_uint(lfinish(a[i], nq, CN[cid[i]], mc));
                    lo = min(lo, f[i]);
                    hi = max(hi, f[i]);
                }
            }
            uint32_t F = 0x7fffffffu, I = 0xffffffffu;  // all cells when they hold fewer than R rows
            if (tot >= R) {
                lo = wmin(lo);
                hi = wmax(hi);
                F = lo;
                if (lo != hi) {
                    const int top = 31 - __clz(lo ^ hi);  // < 31: the bounds are >= 0
                    F = lo & ~((2u << top) - 1);
                    for (int bit = top; bit >= 0; bit--) {
                        const uint32_t T = F | ((1u << bit) - 1);
                        int h = 0;
#pragma unroll
                        for (int i = 0; i < NI; i++) h += f[i] <= T ? cnt[i] : 0;
                        if (wsum(h) < R) F |= 1u << bit;
                    }
                }
                int below = 0, at = 0;
#pragma unroll
                for (int i = 0; i < NI; i++) {
                    below += f[i] < F ? cnt[i] : 0;
                    at += f[i] == F;
                }
                below = wsum(below);
                if (wsum(at) > 1) {
                    I = 0;
                    for (int bit = 30; bit >= 0; bit--) {
                        const uint32_t T = I | ((1u << bit) - 1);
                        int h = 0;
#pragma unroll
                        for (int i = 0; i < NI; i++) h += f[i] == F && (uint32_t)cid[i] <= T ? cnt[i] : 0;
                        if (below + wsum(h) < R) I |= 1u << bit;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NI; i++) {
                if (32 * i >= nc) break;
                const bool tk = f[i] < F || (f[i] == F && (uint32_t)cid[i] <= I);
                if (tk) rows += cnt[i];
                const unsigned m = __ballot_sync(FULL, tk);
                if (!lane) sel[(p - pbase) * W + i] = m;
            }
        }
    }
    rows = wsum(rows);
    if (!lane && rows) atomicAdd(stat, (unsigned long long)rows);
}

__device__ __forceinline__ uint32_t okey(float f) {  // a float's bits as an unsigned key in the same order
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

constexpr int KR = 12;        // keys per lane kept in registers by kth (m up to 384)
constexpr int KTH_BITS = 10;  // kth's rounds: any bound above the exact one is valid; this one is within about 2^-7

// a bound on the r-th smallest (0-based) of U[0..m) (r < m) from above: the same in every lane of the warp. Bit by bit
// on their okey()s, below the bits the smallest and the largest share, for up to `rounds` bits: the smallest key with
// more than r keys up to it, its bits below those set (the exact value when the bits run out first; within about
// 2^-(rounds - 3) of it otherwise).
__device__ float kth(const float *U, int m, int r, int rounds) {
    const int lane = threadIdx.x & 31, nv = (m - lane + 31) / 32;  // this lane's: U[lane + 32 i], i < nv
    // past them all ones: above every T below (T < hi | the bits searched, and hi < 0xffffffff: U is finite)
    uint32_t v[KR], lo = 0xffffffffu, hi = 0;
#pragma unroll
    for (int i = 0; i < KR; i++) {
        v[i] = 0xffffffffu;
        if (i < nv) {
            v[i] = okey(U[lane + 32 * i]);
            lo = min(lo, v[i]);
            hi = max(hi, v[i]);
        }
    }
    for (int e = lane + 32 * KR; e < m; e += 32) {
        lo = min(lo, okey(U[e]));
        hi = max(hi, okey(U[e]));
    }
    lo = wmin(lo);
    hi = wmax(hi);
    if (lo == hi) return __uint_as_float(lo & 0x80000000u ? lo ^ 0x80000000u : ~lo);
    const int top = 31 - __clz(lo ^ hi), stop = max(0, top + 1 - rounds);  // top: the highest bit where they differ
    uint32_t K = top == 31 ? 0 : lo & ~((2u << top) - 1);
    for (int bit = top; bit >= stop; bit--) {
        const uint32_t T = K | ((1u << bit) - 1);
        int h = 0;
#pragma unroll
        for (int i = 0; i < KR; i++) h += v[i] <= T;
        for (int e = lane + 32 * KR; e < m; e += 32) h += okey(U[e]) <= T;
        if (wsum(h) <= r) K |= 1u << bit;
    }
    K |= (1u << stop) - 1;
    const float f = __uint_as_float(K & 0x80000000u ? K ^ 0x80000000u : ~K);
    return fminf(f, __uint_as_float(hi & 0x80000000u ? hi ^ 0x80000000u : ~hi));  // never past the largest (nor NaN)
}

// the candidates with lower bound <= t moved to the front, in order; returns their number. CU chunks of 32 are read
// before any is written (the loads in flight together; a write never goes past the element it moves)
constexpr int CU = 4;
__device__ int compact(float *U, float *L, int32_t *P, int m, float t) {
    const int lane = threadIdx.x & 31;
    int j = 0;
    for (int e0 = 0; e0 < m; e0 += 32 * CU) {
        float u[CU], l[CU];
        int32_t p[CU];
#pragma unroll
        for (int c = 0; c < CU; c++) {
            const int e = e0 + 32 * c + lane;
            l[c] = FLT_MAX;
            if (e < m) {
                u[c] = U[e];
                l[c] = L[e];
                p[c] = P[e];
            }
        }
        __syncwarp();  // every lane's reads before any lane's writes
#pragma unroll
        for (int c = 0; c < CU; c++) {
            const bool keep = e0 + 32 * c + lane < m && l[c] <= t;
            const unsigned b = __ballot_sync(FULL, keep);
            if (keep) {
                const int o = j + __popc(b & ((1u << lane) - 1));
                U[o] = u[c];
                L[o] = l[c];
                P[o] = p[c];
            }
            j += __popc(b);
        }
        __syncwarp();
    }
    return j;
}

// en_d64: the squared distance summed in double in dimension order, a multiply then an add (no fused multiply-add)
// (x and y rows of Xs: 16-byte aligned, read 4 floats at a time; the same order)
__device__ __forceinline__ double d64(const float *x, const float *y, int d) {
    double s = 0;
    auto add = [&](float a, float c) {
        const double u = __dsub_rn((double)a, (double)c);
        s = __dadd_rn(s, __dmul_rn(u, u));
    };
    for (int t = 0; t < d >> 2; t++) {
        const float4 a = ((const float4 *)x)[t], c = ((const float4 *)y)[t];
        add(a.x, c.x);
        add(a.y, c.y);
        add(a.z, c.z);
        add(a.w, c.w);
    }
    for (int t = d & ~3; t < d; t++) add(x[t], y[t]);
    return s;
}

__device__ __forceinline__ float fup(double x) {  // en_up
    const float f = __double2float_rn(x);
    return (double)f < x ? nextafterf(f, INFINITY) : f;
}

__device__ __forceinline__ float fdown(double x) {  // en_down
    const float f = __double2float_rn(x);
    return (double)f > x ? nextafterf(f, -INFINITY) : f;
}

// en_tighten's last resort: the k nearest of the m candidates by (double distance, row) to the front, their bounds
// the distance rounded outwards; returns the k-th's upper bound. dd, id: 2 cap of scratch.
__device__ float nearest_k(float *U, float *L, int32_t *P, double *dd, int32_t *id, int m, int k, int cap,
                           const float *Xs, const int32_t *qid, const float *x, int d, int dp) {
    const int lane = threadIdx.x & 31;
    for (int e = lane; e < m; e += 32) {
        dd[e] = d64(x, Xs + (int64_t)P[e] * dp, d);
        id[e] = qid[P[e]];
    }
    __syncwarp();
    for (int e = lane; e < m; e += 32) {
        const double v = dd[e];
        const int32_t w = id[e];
        int r = 0;
        for (int f = 0; f < m; f++) {
            const double vf = dd[f];
            r += vf < v || (vf == v && id[f] < w);
        }
        if (r < k) {
            dd[cap + r] = v;
            id[cap + r] = P[e];
        }
    }
    __syncwarp();
    for (int r = lane; r < k; r += 32) {
        const double v = dd[cap + r];
        U[r] = fup(v);
        L[r] = fdown(v);
        P[r] = id[cap + r];
    }
    __syncwarp();
    return fup(dd[cap + k - 1]);
}

// The tensor-core search's candidates: each row's float32 difference from its cell's centre in TF32 (Rt, rows padded
// to dp) and its squared norm (RN2). A block per cell, a warp per row, 4 floats a lane.
__global__ void k_resid(const float *__restrict__ Xs, const float *__restrict__ cen, const int32_t *__restrict__ co, int C,
                        int dp, uint32_t *__restrict__ Rt, float *__restrict__ RN2) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int b = blockIdx.x; b < C; b += gridDim.x) {
        const float *c = cen + (int64_t)b * dp;
        for (int p = co[b] + warp; p < co[b + 1]; p += nw) {
            const float *x = Xs + (int64_t)p * dp;
            float s = 0.f;
            for (int t = 4 * lane; t < dp; t += 128) {
                const float4 a = *(const float4 *)(x + t), m = *(const float4 *)(c + t);
                const float v[4] = {__fsub_rn(a.x, m.x), __fsub_rn(a.y, m.y), __fsub_rn(a.z, m.z), __fsub_rn(a.w, m.w)};
                for (int i = 0; i < 4; i++) s = __fmaf_rn(v[i], v[i], s);
                *(uint4 *)(Rt + (int64_t)p * dp + t) = make_uint4(tf32(v[0]), tf32(v[1]), tf32(v[2]), tf32(v[3]));
            }
            s = wsum(s);
            if (!lane) RN2[p] = s;
        }
    }
}

// The search of the groups g0 .. g1 (see the top): a group is up to QG rows of one cell; for each cell of the union of
// their cells, the rows that chose it, TQ at a time, against its rows, TC at a time. Per block (blockIdx a slot) QG
// rows' buffers of cap candidates (bu, bl: upper and lower bounds, bp: sorted position) and per warp 2 cap of scratch
// (bd, bi). Out: per row (from pbase) its k nearest's rows (oid) and distances (odist), nearest first. stat: [0] pairs
// of the tiles (TQ x candidates), [1] pairs of a row's own cells, [2] candidates kept, [3] tightenings, [4] last
// resorts.
// TF: the dot products on the tensor cores (compute capability 8.0 and later), of the rows' differences from the
// centre of the cell searched (float32, then rounded to TF32; the candidates' from Rt, their squared norms RN2, TB at a
// time); the estimate is |u|^2 + |r|^2 - 2 u.r with the squared norms of the float32 differences, the error bound mcf
// (|u|^2 + |r|^2) (see search()). Otherwise float32 dot products of the rows themselves, TC candidates at a time, with
// en_search's bound mcf (|q|^2 + |y|^2).
template <bool TF>
__global__ void __launch_bounds__(NT, 2)
    k_search(const float *__restrict__ Xs, const float *__restrict__ QN, const float *__restrict__ cen,
             const uint32_t *__restrict__ Rt, const float *__restrict__ RN2,
             const int32_t *__restrict__ qid, const int32_t *__restrict__ co, const int32_t *__restrict__ nbr, int d,
             int dp, int M, int k, int B, int cap, float mcf, const int4 *__restrict__ grp, int g0, int g1, int64_t pbase,
             int W, const uint32_t *__restrict__ sel, int *next, float *bu, float *bl, int32_t *bp, double *bd,
             int32_t *bi, int32_t *oid, double *odist, unsigned long long *stat, int *fail) {
    // the staged tiles of float32: by dimension, Qs[2][DK][TQ + 4] and Cs[2][DK][TC + 4] (+ 4: no bank conflicts when
    // they are stored); TF32: in the dynamic shared memory
    constexpr int STG = TF ? 4 : 2 * DK * (TQ + 4) + 2 * DK * (TC + 4);
    __shared__ __align__(16) float stg[STG];
    float(*Qs)[DK][TQ + 4] = (float(*)[DK][TQ + 4])stg;
    float(*Cs)[DK][TC + 4] = (float(*)[DK][TC + 4])(stg + 2 * DK * (TQ + 4));
    // squared norms: the candidates' (float32; TF32: two chunks of TB), the tile's rows' and theirs (TF32); 8-byte
    // aligned: read in pairs
    __shared__ __align__(8) float cnrm[2 * TB], qnrm[TQ];
    __shared__ __align__(8) int32_t cpos[2 * TB];
    __shared__ int gsh, nsel;
    extern __shared__ __align__(16) unsigned char dsh[];
    uint32_t *um = (uint32_t *)dsh;  // W words: the union of the group's rows' cells
    float *qn = (float *)(um + W), *tau = qn + QG;
    int *cnt = (int *)(tau + QG), *ql = cnt + QG;  // ql: the rows that chose the cell
    // TF32: the tile's rows (As, TQ x SA2) and a chunk of the cell's rows (Bs, TB x SA2), whole rows (SA2 = dp + 4: no
    // bank conflicts reading the fragments)
    const int SA2 = dp + 4;
    uint32_t *As = (uint32_t *)(dsh + ((4 * (size_t)W + 16 * (size_t)QG + 15) & ~(size_t)15)), *Bs = As + TQ * SA2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tx = tid & 15, ty = tid >> 4;
    const int64_t slot = (int64_t)blockIdx.x * QG, wslot = ((int64_t)blockIdx.x * NW + warp) * 2 * cap;
    double *dd = bd + wslot;
    int32_t *id = bi + wslot;
    unsigned long long npairs = 0, nown = 0, nkept = 0, ntight = 0, nlast = 0;
    int p0 = 0;  // the group's first row
    // row q's buffer (the warp's): tau the k-th smallest upper bound, the candidates beyond it out, en_tighten's last
    // resort when too many stay
    auto tighten = [&](int q) {
        int m = cnt[q];
        const int64_t o = (slot + q) * cap;
        float *U = bu + o, *L = bl + o;
        int32_t *P = bp + o;
        float t = kth(U, m, k - 1, KTH_BITS);
        m = compact(U, L, P, m, t);
        if (m > B - 32) {
            t = nearest_k(U, L, P, dd, id, m, k, cap, Xs, qid, Xs + (int64_t)(p0 + q) * dp, d, dp);
            m = k;
            if (!lane) nlast++;
        }
        if (!lane) {
            ntight++;
            cnt[q] = m;
            tau[q] = t;
        }
        __syncwarp();
    };
    // keep candidate cp of row q (not the row itself) when the estimate's lower bound is within th
    auto test = [&](int q, int cp, float dot, float s, float th) {
        const float est = fmaf(-2.f, dot, s), lo = fmaf(-mcf, s, est);
        if (lo <= th) {
            const int e = atomicAdd(&cnt[q], 1);
            const int64_t o = (slot + q) * cap + e;
            bu[o] = fmaf(mcf, s, est);
            bl[o] = lo;
            bp[o] = cp;
            nkept++;
        }
    };
    // tighten the rows ql[qt ..] (nqt <= TQ of them) for which need(q): every warp lists them all (then a barrier: none
    // is tightened while another warp lists), the j-th tightened by warp j mod NW (the work spread evenly)
    auto make_room = [&](int qt, int nqt, auto need) {
        static_assert(TQ <= 64, "make_room's lists");
        unsigned bal[2];
        int qr[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int qq = 32 * h + lane;
            qr[h] = qq < nqt ? ql[qt + qq] : 0;
            bal[h] = __ballot_sync(FULL, qq < nqt && need(qr[h]));
        }
        __syncthreads();
        int j = 0;
#pragma unroll
        for (int h = 0; h < 2; h++)
            for (unsigned v = bal[h]; v; v &= v - 1, j++)
                if (j % NW == warp) tighten(__shfl_sync(FULL, qr[h], __ffs(v) - 1));
    };
    for (;;) {
        __syncthreads();  // the previous group is done with the shared state
        if (!tid) gsh = atomicAdd(next, 1);
        __syncthreads();
        const int g = g0 + gsh;
        if (g >= g1) break;
        const int4 G = grp[g];
        const int c = G.x, nq = G.z - G.y;
        p0 = G.y;
        for (int q = tid; q < nq; q += NT) {
            qn[q] = QN[p0 + q];
            tau[q] = FLT_MAX;
            cnt[q] = 0;
        }
        for (int w = tid; w < W; w += NT) um[w] = 0;
        __syncthreads();
        for (int e = tid; e < nq * W; e += NT) {
            const int q = e / W, w = e - q * W;
            const uint32_t v = sel[(p0 + q - pbase) * W + w];
            if (v) atomicOr(um + w, v);
        }
        __syncthreads();
        for (int w = 0; w < W; w++) {
            for (uint32_t bits = um[w]; bits; bits &= bits - 1) {
                const int j = w * 32 + __ffs(bits) - 1;
                const int b = j ? nbr[(int64_t)c * M + j - 1] : c, b0 = co[b], b1 = co[b + 1];
                if (!tid) nsel = 0;
                __syncthreads();
                for (int q = tid; q < nq; q += NT)  // in any order: each row's search is its own
                    if (sel[(p0 + q - pbase) * W + w] >> (j & 31) & 1u) ql[atomicAdd(&nsel, 1)] = q;
                __syncthreads();
                const int ns = nsel;
                for (int qt = 0; qt < ns; qt += TQ) {
                    const int nqt = min(TQ, ns - qt);
                    if constexpr (TF) {
                        // whole rows on the tensor cores: the tile's rows minus the centre of the cell searched (As,
                        // staged once a tile), the cell's rows TB at a time as their differences from it (Bs, from Rt
                        // by cp.async: the next chunk's copy runs during this one's test)
                        const float *cb = cen + (int64_t)b * dp;
                        const int Q = dp >> 2, wm = warp / NWN, wn = warp % NWN, g = lane >> 2, t4 = lane & 3;
                        auto issue = [&](int s, int bf) {
                            const int nt = min(TB, b1 - s);
                            static_assert(NT == 2 * TB, "issue: two threads a row");
                            const int r = tid >> 1;
                            const uint32_t *src = Rt + (int64_t)(r < nt ? s + r : s) * dp;
                            for (int t = 4 * (tid & 1); t < dp; t += 8) cp16(Bs + r * SA2 + t, src + t, r < nt ? 16 : 0);
                            if (tid < TB) {
                                cpos[bf * TB + tid] = tid < nt ? s + tid : -1;
                                cnrm[bf * TB + tid] = tid < nt ? RN2[s + tid] : __int_as_float(0x7fc00000);  // NaN
                            }
                        };
                        issue(b0, 0);
                        {  // row tid / 4, its float4s tid % 4, + 4, ...; the squared norm of its float32 differences
                            const int r = tid >> 2, j0 = tid & 3;
                            const float *x = Xs + (int64_t)(p0 + ql[qt + min(r, nqt - 1)]) * dp;
                            float nrm = 0.f;
                            for (int j = j0; j < Q; j += 4) {
                                float v[4] = {0.f, 0.f, 0.f, 0.f};
                                if (r < nqt) {
                                    const float4 a = *(const float4 *)(x + 4 * j), m = *(const float4 *)(cb + 4 * j);
                                    v[0] = __fsub_rn(a.x, m.x);
                                    v[1] = __fsub_rn(a.y, m.y);
                                    v[2] = __fsub_rn(a.z, m.z);
                                    v[3] = __fsub_rn(a.w, m.w);
                                }
                                for (int i = 0; i < 4; i++) nrm = __fmaf_rn(v[i], v[i], nrm);
                                *(uint4 *)(As + r * SA2 + 4 * j) = make_uint4(tf32(v[0]), tf32(v[1]), tf32(v[2]), tf32(v[3]));
                            }
                            nrm += __shfl_xor_sync(FULL, nrm, 1);
                            nrm += __shfl_xor_sync(FULL, nrm, 2);
                            if (!j0) qnrm[r] = nrm;
                        }
                        cp_wait();
                        __syncthreads();
                        int bf = 0;
                        for (int s0 = b0; s0 < b1; s0 += TB, bf ^= 1) {
                            const int nt = min(TB, b1 - s0);
                            // warp (wm, wn): rows wm 16 MI .., candidates wn 32 ..; fragment rows g, columns t4
                            float acc[MI * 16];
#pragma unroll
                            for (int i = 0; i < MI * 16; i++) acc[i] = 0.f;
                            if (wm * 16 * MI < nqt && wn * 32 < nt) {
                                const uint32_t *A0 = As + (wm * 16 * MI + g) * SA2 + t4, *B0 = Bs + (wn * 32 + g) * SA2 + t4;
                                for (int ks = 0; ks < dp; ks += 8) {
                                    uint32_t a[MI][4], bb[4][2];
#pragma unroll
                                    for (int mi = 0; mi < MI; mi++) {
                                        const uint32_t *Am = A0 + mi * 16 * SA2 + ks;
                                        a[mi][0] = Am[0];
                                        a[mi][1] = Am[8 * SA2];
                                        a[mi][2] = Am[4];
                                        a[mi][3] = Am[8 * SA2 + 4];
                                    }
#pragma unroll
                                    for (int ni = 0; ni < 4; ni++) {
                                        bb[ni][0] = B0[ni * 8 * SA2 + ks];
                                        bb[ni][1] = B0[ni * 8 * SA2 + ks + 4];
                                    }
#pragma unroll
                                    for (int mi = 0; mi < MI; mi++)
#pragma unroll
                                        for (int ni = 0; ni < 4; ni++) mma8(acc + mi * 16 + ni * 4, a[mi], bb[ni]);
                                }
                            }
                            __syncthreads();  // Bs read by every warp; the last chunk's tightenings done
                            if (s0 + TB < b1) issue(s0 + TB, bf ^ 1);
                            // fragment element (mi, ni, 2 h + e): row wm 16 MI + mi 16 + 8 h + g, column wn 32 + ni 8
                            // + 2 t4 + e
#pragma unroll
                            for (int mh = 0; mh < 2 * MI; mh++) {
                                const int mi = mh >> 1, h = mh & 1, rr = wm * 16 * MI + mi * 16 + 8 * h + g;
                                if (rr >= nqt) continue;
                                const int q = ql[qt + rr], pq = p0 + q;
                                const float th = tau[q], nu = qnrm[rr];
#pragma unroll
                                for (int ni = 0; ni < 4; ni++) {
                                    const int c0 = bf * TB + wn * 32 + ni * 8 + 2 * t4;  // its columns c0, c0 + 1
                                    const int2 cp = *(const int2 *)(cpos + c0);
                                    const float2 cn = *(const float2 *)(cnrm + c0);  // NaN past the chunk: never kept
                                    const float *a = acc + mi * 16 + ni * 4 + 2 * h;
                                    if (cp.x != pq) test(q, cp.x, a[0], nu + cn.x, th);
                                    if (cp.y != pq) test(q, cp.y, a[1], nu + cn.y, th);
                                }
                            }
                            if (!tid) {
                                npairs += (unsigned long long)TQ * nt;
                                nown += (unsigned long long)nqt * nt;
                            }
                            cp_wait();
                            __syncthreads();  // the candidates kept, the next chunk in Bs
                            // the buffers that must make room, the first once TC candidates are in (as the float32 tiles)
                            make_room(qt, nqt, [&](int q) {
                                const int m = cnt[q];
                                return m > cap - TC || (tau[q] == FLT_MAX && m >= max(k, TC));
                            });
                        }
                    } else {
                        for (int s0 = b0; s0 < b1; s0 += TC) {
                            const int nt = min(TC, b1 - s0);
                            if (tid < TC) {
                                cpos[tid] = tid < nt ? s0 + tid : -1;
                                cnrm[tid] = tid < nt ? QN[s0 + tid] : 0.f;
                            }
                            float acc[32];  // 4 rows x 8 candidates
#pragma unroll
                            for (int i = 0; i < 32; i++) acc[i] = 0.f;
                            float rq[2], rc[4];
                            auto load = [&](int t0) {
                                for (int r = 0; r < 2; r++) {
                                    const int e = tid + NT * r, q = e / DK, t = t0 + e % DK;
                                    rq[r] = q < nqt && t < d ? Xs[(int64_t)(p0 + ql[qt + q]) * dp + t] : 0.f;
                                }
                                for (int r = 0; r < 4; r++) {
                                    const int e = tid + NT * r, cc = e / DK, t = t0 + e % DK;
                                    rc[r] = cc < nt && t < d ? Xs[(int64_t)(s0 + cc) * dp + t] : 0.f;
                                }
                            };
                            auto store = [&](int buf) {
                                for (int r = 0; r < 2; r++) {
                                    const int e = tid + NT * r;
                                    Qs[buf][e % DK][e / DK] = rq[r];
                                }
                                for (int r = 0; r < 4; r++) {
                                    const int e = tid + NT * r;
                                    Cs[buf][e % DK][e / DK] = rc[r];
                                }
                            };
                            const bool busy = ty * 4 < nqt;  // rows past the tile's need nothing computed
                            load(0);
                            store(0);
                            __syncthreads();
                            for (int t0 = 0, cur = 0; t0 < d; t0 += DK, cur ^= 1) {
                                const bool more = t0 + DK < d;
                                if (more) load(t0 + DK);
                                if (busy) {
#pragma unroll
                                    for (int kk = 0; kk < DK; kk++) {
                                        const float4 a = *(const float4 *)&Qs[cur][kk][ty * 4];
                                        const float4 c0 = *(const float4 *)&Cs[cur][kk][tx * 4];
                                        const float4 c1 = *(const float4 *)&Cs[cur][kk][64 + tx * 4];
                                        const float av[4] = {a.x, a.y, a.z, a.w};
                                        const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                                        for (int i = 0; i < 4; i++)
#pragma unroll
                                            for (int jj = 0; jj < 8; jj++)
                                                acc[i * 8 + jj] = fmaf(av[i], cv[jj], acc[i * 8 + jj]);
                                    }
                                }
                                if (more) store(cur ^ 1);
                                __syncthreads();
                            }
#pragma unroll
                            for (int i = 0; i < 4; i++) {
                                if (ty * 4 + i >= nqt) continue;
                                const int q = ql[qt + ty * 4 + i], pq = p0 + q;
                                const float th = tau[q], nqq = qn[q];
#pragma unroll
                                for (int jj = 0; jj < 8; jj++) {
                                    const int cc = jj < 4 ? tx * 4 + jj : 64 + tx * 4 + jj - 4, cp = cpos[cc];
                                    if (cp >= 0 && cp != pq) test(q, cp, acc[i * 8 + jj], nqq + cnrm[cc], th);
                                }
                            }
                            if (!tid) {
                                npairs += (unsigned long long)TQ * nt;
                                nown += (unsigned long long)nqt * nt;
                            }
                            __syncthreads();
                            make_room(qt, nqt, [&](int q) {  // the buffers that must make room, the first
                                const int m = cnt[q];
                                return m > cap - TC || (tau[q] == FLT_MAX && m >= k);
                            });
                        }
                    }
                    __syncthreads();  // the last tile's tightenings done
                    make_room(qt, nqt, [&](int q) { return cnt[q] > B; });  // after the cell: those past B
                    __syncthreads();
                }
            }
        }
        for (int q = warp; q < nq; q += NW) {  // the k nearest of each row by the double distance
            int m = cnt[q];
            if (m < k) {
                if (!lane) atomicExch(fail, 1);
                continue;
            }
            const int64_t o = (slot + q) * cap, row = p0 + q - pbase;
            float *U = bu + o, *L = bl + o;
            int32_t *P = bp + o;
            m = compact(U, L, P, m, kth(U, m, k - 1, KTH_BITS));
            const float *x = Xs + (int64_t)(p0 + q) * dp;
            for (int e = lane; e < m; e += 32) {
                dd[e] = d64(x, Xs + (int64_t)P[e] * dp, d);
                id[e] = qid[P[e]];
            }
            __syncwarp();
            for (int e = lane; e < m; e += 32) {
                const double v = dd[e];
                const int32_t w = id[e];
                int r = 0;
                for (int f = 0; f < m; f++) {
                    const double vf = dd[f];
                    r += vf < v || (vf == v && id[f] < w);
                }
                if (r < k) {
                    oid[row * k + r] = w;
                    odist[row * k + r] = __dsqrt_rn(v);
                }
            }
            __syncwarp();
        }
    }
    if (npairs) atomicAdd(stat, npairs);
    if (nown) atomicAdd(stat + 1, nown);
    if (nkept) atomicAdd(stat + 2, nkept);
    if (ntight) atomicAdd(stat + 3, ntight);
    if (nlast) atomicAdd(stat + 4, nlast);
}

int64_t ns_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
}

// ---- The cells of the approximate search on the GPU: en_index_build's two-level k-means (en_kmeans), bit for bit:
// the same samples (splitmix64, partial Fisher-Yates), the same float32 distances (en_assign: the dot product a chain
// of fused multiply-adds in dimension order, then (|c|^2 + |q|^2) - 2 a in one rounding, the first centre of the
// smallest) and the same means (en_cell_sums: in double, in the rows' order, divided, rounded to float).

constexpr int AT = 64, ADK = 16;  // k_assign: rows and centres per tile, dimensions per step

uint64_t en_rand(uint64_t *s) {  // splitmix64 (_knn.h)
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// en_kmeans' sample: the first ms entries of a partial Fisher-Yates shuffle of 0 .. m - 1 from the splitmix64 state
// seed (an entry is never read again once its step is past: only the swapped ones are kept, in a hash map)
void fy_sample(int64_t m, int64_t ms, uint64_t seed, int32_t *out) {
    std::unordered_map<int64_t, int32_t> sw;
    sw.reserve((size_t)(2 * ms));
    for (int64_t i = 0; i < ms; i++) {
        const int64_t j = i + (int64_t)(en_rand(&seed) % (uint64_t)(m - i));
        const auto gi = sw.find(i), gj = sw.find(j);
        const int32_t vi = gi == sw.end() ? (int32_t)i : gi->second, vj = gj == sw.end() ? (int32_t)j : gj->second;
        out[i] = vj;
        sw[j] = vi;
    }
}

// The nearest centre of each row, as en_assign: blocks of up to AT rows (rid[b.x .. b.y), rid NULL: the rows
// themselves) of one set b.z, whose centres are sb[b.z] .. sb[b.z + 1]; out[b.x + r]: the centre's number. RN: the rows'
// squared norms (en_norm), CN the centres'.
__global__ void __launch_bounds__(256) k_assign(const float *__restrict__ X, int d, int dp, const int32_t *__restrict__ rid,
                                                const float *__restrict__ RN, const int4 *__restrict__ blk,
                                                const int32_t *__restrict__ sb, const float *__restrict__ cen,
                                                const float *__restrict__ CN, int32_t *__restrict__ out) {
    __shared__ __align__(16) float Rs[ADK][AT + 4], Cs[ADK][AT + 4];
    const int4 b = blk[blockIdx.x];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, nr = b.y - b.x, c0 = sb[b.z], c1 = sb[b.z + 1];
    float nq[4], bv[4];
    int bj[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = ty * 4 + i;
        nq[i] = r < nr ? RN[rid ? rid[b.x + r] : b.x + r] : 0.f;
        bv[i] = INFINITY;
        bj[i] = 0x7fffffff;
    }
    for (int cs = c0; cs < c1; cs += AT) {
        const int nct = min(AT, c1 - cs);
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
        for (int t0 = 0; t0 < d; t0 += ADK) {
            const int kd = min(ADK, d - t0);
            __syncthreads();
            for (int e = tid; e < ADK * AT; e += 256) {
                const int r = e / ADK, kk = e % ADK;
                Rs[kk][r] = r < nr && kk < kd ? X[(int64_t)(rid ? rid[b.x + r] : b.x + r) * dp + t0 + kk] : 0.f;
                Cs[kk][r] = r < nct && kk < kd ? cen[(int64_t)(cs + r) * dp + t0 + kk] : 0.f;
            }
            __syncthreads();
            for (int kk = 0; kk < kd; kk++) {  // only the d dimensions: the chain as en_dots has it
                const float4 a = *(const float4 *)&Rs[kk][ty * 4], c = *(const float4 *)&Cs[kk][tx * 4];
                const float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[i][j] = __fmaf_rn(av[i], cv[j], acc[i][j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (tx * 4 + j >= nct) continue;
            const int c = cs + tx * 4 + j;
            const float cn = CN[c];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float v = __fmaf_rn(-2.f, acc[i][j], __fadd_rn(cn, nq[i]));
                if (v < bv[i]) {  // this thread's centres in increasing order: the first of the smallest
                    bv[i] = v;
                    bj[i] = c;
                }
            }
        }
    }
#pragma unroll
    for (int o = 8; o; o >>= 1)  // a row's 16 threads: the smallest (distance, centre)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float v = __shfl_xor_sync(FULL, bv[i], o);
            const int j = __shfl_xor_sync(FULL, bj[i], o);
            if (v < bv[i] || (v == bv[i] && j < bj[i])) {
                bv[i] = v;
                bj[i] = j;
            }
        }
    if (!tx)
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (ty * 4 + i < nr) out[b.x + ty * 4 + i] = bj[i];
}

// acc[c d + t]: the sum in double of dimension t of the entries ord[off[c] .. off[c + 1]) (rows rid[e], rid NULL: e),
// in that order (en_cell_sums); a warp per cell and 32 dimensions
__global__ void k_sums(const float *__restrict__ X, int d, int dp, const int32_t *__restrict__ rid,
                       const int32_t *__restrict__ ord, const int32_t *__restrict__ off, int C, double *acc) {
    const int lane = threadIdx.x & 31, nd = (d + 31) / 32;
    const int64_t nw = (int64_t)gridDim.x * blockDim.x / 32;
    for (int64_t w = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) / 32; w < (int64_t)C * nd; w += nw) {
        const int c = (int)(w / nd), t = (int)(w % nd) * 32 + lane;
        if (t >= d) continue;
        double s = 0;
        for (int j = off[c]; j < off[c + 1]; j++) {
            const int e = ord[j];
            s = __dadd_rn(s, (double)X[(int64_t)(rid ? rid[e] : e) * dp + t]);
        }
        acc[(int64_t)c * d + t] = s;
    }
}

// the centres with entries: their means, rounded to float
__global__ void k_means(const double *__restrict__ acc, const int32_t *__restrict__ off, int C, int d, int dp, float *cen) {
    for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < (int64_t)C * d; e += (int64_t)gridDim.x * blockDim.x) {
        const int c = (int)(e / d), m = off[c + 1] - off[c];
        if (m) cen[(int64_t)c * dp + (e - (int64_t)c * d)] = __double2float_rn(__ddiv_rn(acc[e], (double)m));
    }
}

__global__ void k_iota(int32_t *a, int64_t m) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x) a[i] = (int32_t)i;
}

__global__ void k_hist(const int32_t *key, int64_t m, int32_t *cnt) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x)
        atomicAdd(cnt + key[i], 1);
}

// dst[i] = src[idx[i]] (idx NULL: src[i]) + add[i] (add NULL: 0)
__global__ void k_gather(const int32_t *src, const int32_t *idx, int64_t m, int32_t *dst) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x) dst[i] = src[idx[i]];
}

__global__ void k_scatter_i(const int32_t *val, const int32_t *pos, int64_t m, int32_t *dst) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x) dst[pos[i]] = val[i];
}

// centre c = row smp[src[c]]
__global__ void k_rows(const float *X, int d, int dp, const int32_t *smp, const int32_t *src, int C, float *cen) {
    for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < (int64_t)C * d; e += (int64_t)gridDim.x * blockDim.x) {
        const int c = (int)(e / d), t = (int)(e - (int64_t)c * d);
        cen[(int64_t)c * dp + t] = X[(int64_t)smp[src[c]] * dp + t];
    }
}

// en_bucket on the device: the positions 0 .. m - 1 by key (< C), in order within a key (ord), and the offsets (off,
// C + 1)
void bucket(const int32_t *key, int64_t m, int C, int32_t *ord, int32_t *off, int nb) {
    Dev<int32_t> iota(m), kout(m), cnt(C + 1);
    k_iota<<<nb, 256>>>(iota.p, m);
    CK(cudaMemset(cnt.p, 0, sizeof(int32_t) * (C + 1)));
    k_hist<<<nb, 256>>>(key, m, cnt.p);
    int bits = 1;
    while ((1ll << bits) < C) bits++;
    size_t a = 0, b = 0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr, a, key, kout.p, iota.p, ord, (int)m, 0, bits));
    CK(cub::DeviceScan::ExclusiveSum(nullptr, b, cnt.p, off, C + 1));
    Dev<unsigned char> tmp(std::max(a, b));
    CK(cub::DeviceRadixSort::SortPairs(tmp.p, a, key, kout.p, iota.p, ord, (int)m, 0, bits));
    CK(cub::DeviceScan::ExclusiveSum(tmp.p, b, cnt.p, off, C + 1));
}

// blocks of up to AT entries of each set s: entries a[s] .. a[s + 1)
Dev<int4> *blocks(const std::vector<int64_t> &a, int *nblk) {
    std::vector<int4> v;
    for (size_t s = 0; s + 1 < a.size(); s++)
        for (int64_t e = a[s]; e < a[s + 1]; e += AT) v.push_back(make_int4((int)e, (int)std::min(e + AT, a[s + 1]), (int)s, 0));
    *nblk = (int)v.size();
    auto *d = new Dev<int4>(v.size());
    if (!v.empty()) up(d->p, v.data(), v.size());
    return d;
}

// en_kmeans for S sets at once. Set s: the sample rows smp[sp[s] .. sp[s + 1]) (row numbers, on the device), the
// centres sb[s] .. sb[s + 1] (the set's first sample rows to begin with); 4 iterations, then each row of the set's
// rows (entries ro[s] .. ro[s + 1] of rid, rid NULL: those rows) to its nearest centre: out (centre numbers, by entry).
void kmeans(const float *X, int d, int dp, const float *RN, const std::vector<int64_t> &sp, const int32_t *smp,
            const std::vector<int> &sbh, const std::vector<int64_t> &ro, const int32_t *rid, int32_t *out, int nb) {
    const int S = (int)sbh.size() - 1, Ct = sbh[S];
    const int64_t ms = sp[S];
    Dev<int32_t> sb(S + 1), key(ms), ord(ms), off(Ct + 1), src(Ct);
    up(sb.p, sbh.data(), S + 1);
    {
        std::vector<int32_t> h(Ct);
        for (int s = 0; s < S; s++)
            for (int c = sbh[s]; c < sbh[s + 1]; c++) h[c] = (int32_t)(sp[s] + (c - sbh[s]));
        if (Ct) up(src.p, h.data(), Ct);
    }
    Dev<float> cen((size_t)Ct * dp), CN(Ct);
    Dev<double> acc((size_t)Ct * d);
    CK(cudaMemset(cen.p, 0, sizeof(float) * (size_t)Ct * dp));
    k_rows<<<nb, 256>>>(X, d, dp, smp, src.p, Ct, cen.p);
    int ns = 0, nr = 0;
    std::unique_ptr<Dev<int4>> bs(blocks(sp, &ns)), br(blocks(ro, &nr));
    for (int it = 0; it < 4; it++) {
        k_norms<<<nb, 256>>>(cen.p, Ct, d, dp, CN.p);
        if (ns) k_assign<<<ns, 256>>>(X, d, dp, smp, RN, bs->p, sb.p, cen.p, CN.p, key.p);
        bucket(key.p, ms, Ct, ord.p, off.p, nb);
        k_sums<<<nb, 256>>>(X, d, dp, smp, ord.p, off.p, Ct, acc.p);
        k_means<<<nb, 256>>>(acc.p, off.p, Ct, d, dp, cen.p);
    }
    k_norms<<<nb, 256>>>(cen.p, Ct, d, dp, CN.p);
    if (nr) k_assign<<<nr, 256>>>(X, d, dp, rid, RN, br->p, sb.p, cen.p, CN.p, out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}

// en_index_build's cells on the device (two levels, cell >= 16): a1 (n, the cell of each row, before the empty
// cells are dropped); returns their number. Xd: the rows padded to dp, RN their squared norms (en_norm).
int kcells(const float *Xd, const float *RN, int64_t n, int d, int dp, int cell, int threads, int nb, int32_t *a1) {
    int C = (int)(n / cell);
    if (C < 1) C = 1;
    const int C1 = (int)std::sqrt((double)C);
    const int Ct = C1 < 2 ? C : C1;  // one level: C centres over all rows
    if (Ct < 2) {
        CK(cudaMemset(a1, 0, sizeof(int32_t) * n));
    } else {
        const int64_t ms = std::min<int64_t>(32 * (int64_t)Ct, n);
        std::vector<int32_t> h(ms);
        fy_sample(n, ms, 0x5C2B1E7ull, h.data());
        Dev<int32_t> smp(ms);
        up(smp.p, h.data(), ms);
        kmeans(Xd, d, dp, RN, {0, ms}, smp.p, {0, Ct}, {0, n}, nullptr, a1, nb);
    }
    if (C1 < 2) return C;
    // the top clusters' rows (in row order) into cells of their own, all at once
    Dev<int32_t> ord1(n), off1(C1 + 1);
    bucket(a1, n, C1, ord1.p, off1.p, nb);
    std::vector<int32_t> o1(C1 + 1);
    CK(cudaMemcpy(o1.data(), off1.p, sizeof(int32_t) * (C1 + 1), cudaMemcpyDeviceToHost));
    std::vector<int> base(C1 + 1, 0);
    std::vector<int64_t> sp(C1 + 1, 0), ro(C1 + 1, 0);
    for (int t = 0; t < C1; t++) {
        const int m = o1[t + 1] - o1[t], c2 = m / cell, nc = m ? (c2 > 1 ? c2 : 1) : 0;
        base[t + 1] = base[t] + nc;
        sp[t + 1] = sp[t] + (m ? std::min<int64_t>(32 * (int64_t)nc, m) : 0);
        ro[t + 1] = o1[t + 1];
    }
    std::vector<int32_t> loc(sp[C1]);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int t = 0; t < C1; t++) {
        const int m = o1[t + 1] - o1[t];
        if (!m) continue;
        uint64_t s = 0x5C2B1E7ull + (uint64_t)(t + 1);
        fy_sample(m, sp[t + 1] - sp[t], en_rand(&s), loc.data() + sp[t]);
        for (int64_t i = sp[t]; i < sp[t + 1]; i++) loc[i] += o1[t];  // entries of ord1
    }
    Dev<int32_t> li(std::max<int64_t>(sp[C1], 1)), smp(std::max<int64_t>(sp[C1], 1)), a2(n);
    if (sp[C1]) up(li.p, loc.data(), sp[C1]);
    k_gather<<<nb, 256>>>(ord1.p, li.p, sp[C1], smp.p);
    kmeans(Xd, d, dp, RN, sp, smp.p, base, ro, ord1.p, a2.p, nb);
    k_scatter_i<<<nb, 256>>>(a2.p, ord1.p, n, a1);
    CK(cudaGetLastError());
    return base[C1];
}

// rho, en_index_build's: sqrt(en_d64(row, its centre)); its bits as the key (rho >= 0: they order as it does)
__global__ void k_rho(const float *__restrict__ X, int d, int dp, const int32_t *__restrict__ rc,
                      const float *__restrict__ cen, int64_t n, unsigned long long *key) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        key[i] = (unsigned long long)__double_as_longlong(__dsqrt_rn(d64(X + i * dp, cen + (int64_t)rc[i] * dp, d)));
}

// ---- The calibration rows' exact k nearest other rows (en_calibrate's; any exact search gives the same rows, by
// (double distance, row)). Each row's own cell bounds its k-th distance from above (ub; k_ub); every cell its prefix
// can reach (|q - c| - rho <= ub, en_search's bound) is searched for its candidates (float32 estimate's lower bound
// <= ub^2), a block per cell with the rows that need it (k_cand); each row's k nearest of its candidates by (en_d64,
// row) (k_final). A row with more than XCAP candidates is searched again with the k-th of those as its bound.

constexpr int XU = 1024;    // k_ub: rows of the own cell (and after it) bounding the k-th distance
constexpr int XCAP = 4096;  // candidates kept per row

// a calibration row j (sorted position sp[j]): ub2[j] the k-th smallest upper bound (en_search's float32 estimate and
// error bound) of its squared distances to the m rows at the sorted positions from its cell's first on (wrapping
// around, itself skipped): m = its cell's other rows, at least k, at most XU; ub[j] its square root rounded up. A block
// per row, U: XU per row of scratch.
__global__ void k_ub(const float *__restrict__ Xd, const float *__restrict__ RN, const int32_t *__restrict__ qid,
                     const int32_t *__restrict__ rc, const int32_t *__restrict__ co, int64_t n, int d, int dp, int k,
                     float mcf, const int32_t *__restrict__ sp, float *U, float *ub2, float *ub) {
    const int j = blockIdx.x, p = sp[j], row = qid[p], c = rc[row], b0 = co[c];
    const float *q = Xd + (int64_t)row * dp, nq = RN[row];
    int m = max(k, min(XU, co[c + 1] - b0 - 1));
    if (m > n - 1) m = (int)(n - 1);
    float *u = U + (int64_t)j * XU;
    for (int e = threadIdx.x; e < m; e += blockDim.x) {
        int64_t pp = b0 + e;
        if (pp >= p && p >= b0) pp++;  // itself skipped (it is in its own cell)
        pp %= n;
        const int r = qid[pp];
        const float *y = Xd + (int64_t)r * dp, s2 = nq + RN[r];
        float a = 0.f;
        for (int t = 0; t < d; t++) a = fmaf(q[t], y[t], a);
        u[e] = fmaf(mcf, s2, fmaf(-2.f, a, s2));
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float t = kth(u, m, k - 1, 32);
        if (!threadIdx.x) {
            ub2[j] = t;
            ub[j] = fup(sqrt((double)fmaxf(t, 0.f)));
        }
    }
}

// Each cell's candidates for the calibration rows that need it (ub[j] < 0: row j done): the rows whose cell bound
// passes, their prefix (rows by rho descending: those with rho >= |q - c| - ub), and of the prefix the rows whose
// float32 estimate's lower bound is within ub2 go to cand[j XCAP ..] (sorted positions; cnt[j] counts them all). Per
// block and cell: the list of (row, prefix) sorted by the number of CT-row chunks the prefix needs, most first
// (counting sort, up to KMAX); then each chunk of the cell's rows against the listed rows that need it, CT x CT a
// tile, 4 x 4 a thread (the dot products in steps of ADK dimensions, as k_assign); a tile's rows past their prefix are
// tested too (they cannot pass, or are candidates all the same).
constexpr int CT = 64, KMAX = 64;
__global__ void __launch_bounds__(256) k_cand(const float *__restrict__ Xd, const float *__restrict__ RN,
                                              const int32_t *__restrict__ qid, const int32_t *__restrict__ co, int C,
                                              const float *__restrict__ cen, const float *__restrict__ CN,
                                              const double *__restrict__ rs, int d, int dp, double mc, float mcf,
                                              const int32_t *__restrict__ sp, int S, const float *__restrict__ ub2,
                                              const float *__restrict__ ub, int32_t *cnt, int32_t *cand) {
    extern __shared__ __align__(16) unsigned char sh[];
    int *lst = (int *)sh, *srt = lst + S;  // row j | chunks needed << 16 (S <= 4000), S each
    __shared__ __align__(16) float Qs[ADK][CT + 4], Rs[ADK][CT + 4];
    __shared__ float qn[CT], xn[CT], th[CT];
    __shared__ int qj[CT], qp[CT], qr[CT], xr[CT], hist[KMAX + 1];
    __shared__ int ns, mx;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    for (int c = blockIdx.x; c < C; c += gridDim.x) {
        const int b0 = co[c], m = co[c + 1] - b0;
        const double rmax = rs[b0];
        const float *y = cen + (int64_t)c * dp, cb = CN[c];
        __syncthreads();
        if (!tid) ns = mx = 0;
        for (int h = tid; h < KMAX + 1; h += blockDim.x) hist[h] = 0;
        __syncthreads();
        for (int j = tid; j < S; j += blockDim.x) {
            const double u = (double)ub[j] * (1 + 1e-6);
            if (u < 0) continue;
            const int row = qid[sp[j]];
            // a row x with |q - c| - rho_x > ub is farther than ub (rho within 2^-40 of |x - c|)
            const double bound = (double)lbound(Xd + (int64_t)row * dp, RN[row], y, cb, d, mc) - u;
            if (rmax * (1 + 0x1p-40) < bound) continue;  // the whole cell
            int lo = 0, hi = m;  // rows with rho >= bound: a prefix
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (rs[b0 + mid] * (1 + 0x1p-40) >= bound) lo = mid + 1;
                else hi = mid;
            }
            if (lo) {
                const int key = min(KMAX, (lo + CT - 1) / CT);
                lst[atomicAdd(&ns, 1)] = j | key << 16;
                atomicAdd(&hist[key], 1);
                atomicMax(&mx, lo);
            }
        }
        __syncthreads();
        if (!tid) {  // hist[h]: the first entry of key h, keys from KMAX down
            int pos = 0;
            for (int h = KMAX; h >= 1; h--) {
                const int v = hist[h];
                hist[h] = pos;
                pos += v;
            }
            hist[0] = pos;
        }
        __syncthreads();
        const int nl = ns, top = mx;
        for (int e = tid; e < nl; e += blockDim.x) srt[atomicAdd(&hist[lst[e] >> 16], 1)] = lst[e];
        __syncthreads();
        // after the scatter hist[h] is the end of key h's entries: those with key > ch are srt[0 .. hist[ch + 1])
        for (int r0 = 0, ch = 0; r0 < top; r0 += CT, ch++) {
            const int nr = min(CT, top - r0), nreq = hist[min(ch + 1, KMAX)];
            __syncthreads();
            for (int i = tid; i < nr; i += blockDim.x) {
                xr[i] = qid[b0 + r0 + i];
                xn[i] = RN[xr[i]];
            }
            for (int s0 = 0; s0 < nreq; s0 += CT) {
                const int nq = min(CT, nreq - s0);
                __syncthreads();
                for (int i = tid; i < nq; i += blockDim.x) {
                    const int j = srt[s0 + i] & 0xffff;
                    qj[i] = j;
                    qp[i] = sp[j];
                    qr[i] = qid[qp[i]];
                    qn[i] = RN[qr[i]];
                    th[i] = ub2[j] * (1 + 0x1p-20f);
                }
                float acc[4][4];
#pragma unroll
                for (int a = 0; a < 4; a++)
#pragma unroll
                    for (int b = 0; b < 4; b++) acc[a][b] = 0.f;
                for (int t0 = 0; t0 < d; t0 += ADK) {
                    const int kd = min(ADK, d - t0);
                    __syncthreads();
                    for (int e = tid; e < ADK * CT; e += blockDim.x) {
                        const int r = e / ADK, kk = e % ADK;
                        Qs[kk][r] = r < nq && kk < kd ? Xd[(int64_t)qr[r] * dp + t0 + kk] : 0.f;
                        Rs[kk][r] = r < nr && kk < kd ? Xd[(int64_t)xr[r] * dp + t0 + kk] : 0.f;
                    }
                    __syncthreads();
                    for (int kk = 0; kk < kd; kk++) {
                        const float4 a4 = *(const float4 *)&Qs[kk][ty * 4], b4 = *(const float4 *)&Rs[kk][tx * 4];
                        const float av[4] = {a4.x, a4.y, a4.z, a4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
                        for (int a = 0; a < 4; a++)
#pragma unroll
                            for (int b = 0; b < 4; b++) acc[a][b] = fmaf(av[a], bv[b], acc[a][b]);
                    }
                }
#pragma unroll
                for (int a = 0; a < 4; a++) {
                    const int q = ty * 4 + a;
                    if (q >= nq) continue;
#pragma unroll
                    for (int b = 0; b < 4; b++) {
                        const int r = tx * 4 + b, pp = b0 + r0 + r;
                        if (r >= nr) continue;
                        const float s2 = qn[q] + xn[r], lo = fmaf(-mcf, s2, fmaf(-2.f, acc[a][b], s2));
                        if (lo <= th[q] && pp != qp[q]) {
                            const int f = atomicAdd(cnt + qj[q], 1);
                            if (f < XCAP) cand[(int64_t)qj[q] * XCAP + f] = pp;
                        }
                    }
                }
            }
        }
    }
}

// (en_d64, row) of entry e of row j's candidates, +inf once taken
__device__ __forceinline__ bool dless(double a, int ia, double b, int ib) { return a < b || (a == b && ia < ib); }

// Each calibration row's k nearest of its candidates by (en_d64, row): ti[j k ..] (rows). With more than XCAP
// candidates: ub2, ub from the k-th of the XCAP kept (rows, so an upper bound), cnt[j] 0, *again counts it. ub[j] -1
// once done. A block of 256 per row; dd: XCAP per row of scratch.
__global__ void __launch_bounds__(256) k_final(const float *__restrict__ Xd, const int32_t *__restrict__ qid, int d,
                                               int dp, int k, const int32_t *__restrict__ sp, int32_t *cnt,
                                               const int32_t *__restrict__ cand, double *dd, float *ub2, float *ub,
                                               int32_t *ti, int *again, int *fail) {
    __shared__ double wv[8];
    __shared__ int wi[8], we[8];
    const int j = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (ub[j] < 0) return;
    const int m = cnt[j], mm = min(m, XCAP);
    const float *x = Xd + (int64_t)qid[sp[j]] * dp;
    double *D = dd + (int64_t)j * XCAP;
    const int32_t *P = cand + (int64_t)j * XCAP;
    for (int e = tid; e < mm; e += blockDim.x) D[e] = d64(x, Xd + (int64_t)qid[P[e]] * dp, d);
    if (mm < k) {
        if (!tid) atomicAdd(fail, 1);
        return;
    }
    const bool over = m > XCAP;
    for (int r = 0; r < k; r++) {  // the smallest by (distance, row) not taken yet, k times
        __syncthreads();
        double bv = INFINITY;
        int bi = 0x7fffffff, be = -1;
        for (int e = tid; e < mm; e += blockDim.x) {
            const double v = D[e];
            const int id = qid[P[e]];
            if (v != INFINITY && (be < 0 || dless(v, id, bv, bi))) {
                bv = v;
                bi = id;
                be = e;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const double v = __shfl_xor_sync(FULL, bv, o);
            const int id = __shfl_xor_sync(FULL, bi, o), ee = __shfl_xor_sync(FULL, be, o);
            if (ee >= 0 && (be < 0 || dless(v, id, bv, bi))) {
                bv = v;
                bi = id;
                be = ee;
            }
        }
        if (!lane) {
            wv[warp] = bv;
            wi[warp] = bi;
            we[warp] = be;
        }
        __syncthreads();
        if (!tid) {
            for (int w = 1; w < (int)(blockDim.x >> 5); w++)
                if (we[w] >= 0 && (we[0] < 0 || dless(wv[w], wi[w], wv[0], wi[0]))) {
                    wv[0] = wv[w];
                    wi[0] = wi[w];
                    we[0] = we[w];
                }
            D[we[0]] = INFINITY;
            if (!over) ti[(int64_t)j * k + r] = wi[0];
            else if (r == k - 1) {  // a bound from rows (en_d64 within 2^-40 of the squared distance)
                ub2[j] = fup(wv[0] * (1 + 0x1p-40));
                ub[j] = fup(sqrt(wv[0] * (1 + 0x1p-40)));
            }
        }
    }
    if (!tid) {
        if (over) {
            cnt[j] = 0;
            atomicAdd(again, 1);
        } else {
            ub[j] = -1.f;
        }
    }
}

__global__ void k_gather64(const unsigned long long *src, const int32_t *idx, int64_t m, double *dst) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < m; i += (int64_t)gridDim.x * blockDim.x)
        dst[i] = __longlong_as_double((long long)src[idx[i]]);
}

// The calibration rows (en_calibrate's: one drawn in each of S equal ranges of sorted positions, splitmix64 from a
// fixed seed) and their exact k nearest (rows, ti: S x k) from the index on the device (Xd: the rows padded to dp,
// RN their norms, qid, rc, co, cend: C x dp, rk: rho's bits by row). Returns S.
int calib_rows(const float *Xd, const float *RN, const int32_t *qid, const int32_t *rc, const std::vector<int32_t> &co,
               const float *cend, const unsigned long long *rk, int64_t n, int d, int dp, int k, int nb,
               std::vector<int32_t> &ti) {
    const int S = (int)std::min<int64_t>(n, 4000);  // EN_CALIB
    std::vector<int32_t> sph(S);
    uint64_t sd0 = 0xCA11B8A7Eull;
    for (int j = 0; j < S; j++) {
        const int64_t lo = n * j / S, hi = n * (j + 1) / S;
        sph[j] = (int32_t)(lo + (int64_t)(en_rand(&sd0) % (uint64_t)(hi - lo)));
    }
    const int C = (int)co.size() - 1;
    const double mc = (4.0 * d + 8.0) * std::ldexp(1.0, -24);
    const float mcf = (float)mc;
    Dev<int32_t> spd(S), cod(C + 1), cnt(S), cand((size_t)S * XCAP), tid((size_t)S * k), flags(2);
    Dev<float> U((size_t)S * XU), ub2(S), ub(S), CN(C);
    Dev<double> rs(n), dd((size_t)S * XCAP);
    up(spd.p, sph.data(), S);
    up(cod.p, co.data(), C + 1);
    k_gather64<<<nb, 256>>>(rk, qid, n, rs.p);
    k_norms<<<nb, 256>>>(cend, C, d, dp, CN.p);
    k_ub<<<S, 128>>>(Xd, RN, qid, rc, cod.p, n, d, dp, k, mcf, spd.p, U.p, ub2.p, ub.p);
    CK(cudaMemset(cnt.p, 0, sizeof(int32_t) * S));
    CK(cudaMemset(flags.p, 0, sizeof(int) * 2));
    const size_t csh = 8 * (size_t)S;
    CK(cudaFuncSetAttribute(k_cand, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)csh));
    for (int round = 0;; round++) {
        k_cand<<<std::min(C, nb * 4), 256, csh>>>(Xd, RN, qid, cod.p, C, cend, CN.p, rs.p, d, dp, mc, mcf, spd.p, S,
                                                    ub2.p, ub.p, cnt.p, cand.p);
        k_final<<<S, 256>>>(Xd, qid, d, dp, k, spd.p, cnt.p, cand.p, dd.p, ub2.p, ub.p, tid.p, flags.p, flags.p + 1);
        CK(cudaGetLastError());
        int f[2];
        CK(cudaMemcpy(f, flags.p, sizeof(f), cudaMemcpyDeviceToHost));
        if (f[1]) throw std::runtime_error("eca-neighbors CUDA: a calibration row had fewer than k candidates");
        if (!f[0]) break;
        if (round == 20) throw std::runtime_error("eca-neighbors CUDA: the calibration's search did not converge");
        CK(cudaMemset(flags.p, 0, sizeof(int)));
    }
    ti.resize((size_t)S * k);
    CK(cudaMemcpy(ti.data(), tid.p, sizeof(int32_t) * (size_t)S * k, cudaMemcpyDeviceToHost));
    return S;
}

// X (n x d) onto the devices dv in input order, rows padded to dp with zeros (Xd[i] on dv[i], n x dp floats): the
// host's threads fill two page-locked buffers in turn, each copied to every device while the other is filled
void upload(const float *X, int64_t n, int d, int dp, const std::vector<int> &dv, float *const *Xd, int threads) {
    const int64_t ch = std::min<int64_t>(n, std::max<int64_t>(1, (16 << 20) / (4 * (int64_t)dp)));  // 16 MB
    Pinned<float> hb((size_t)2 * ch * dp);
    std::vector<std::unique_ptr<Events>> ev;  // device i's: [h] buffer h copied
    for (int v : dv) {
        CK(cudaSetDevice(v));
        ev.emplace_back(new Events);
    }
    for (int64_t a = 0, it = 0; a < n; a += ch, it++) {
        const int h = it & 1;
        const int64_t m = std::min(ch, n - a);
        float *b = hb.p + (size_t)h * ch * dp;
        for (auto &e : ev) CK(cudaEventSynchronize(e->e[h]));
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t r = 0; r < m; r++) {
            std::memcpy(b + r * dp, X + (a + r) * d, sizeof(float) * d);
            std::memset(b + r * dp + d, 0, sizeof(float) * (dp - d));
        }
        for (size_t i = 0; i < dv.size(); i++) {
            CK(cudaSetDevice(dv[i]));
            CK(cudaMemcpyAsync(Xd[i] + a * dp, b, sizeof(float) * m * dp, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(ev[i]->e[h]));
        }
    }
    for (int v : dv) {
        CK(cudaSetDevice(v));
        CK(cudaDeviceSynchronize());
    }
}

// en_index_build's index, bit for bit, on the first of the devices devs (ndev 0: the current one): the k-means cells
// (above), their means (en_cell_sums: in double, in the rows' order; the empty cells dropped), each row's rho, the rows
// by cell, then rho descending, then row; then (k > 0, n > k) the calibration rows' k nearest (calib_rows). Out: qid
// (n: the row at each sorted position), rc (n: each row's cell), co (C + 1: the cells' first sorted positions), cen
// (C x d), ti (S x k); kept (not NULL): the rows left on every device for the search, X read once for all. st: [0] ns
// upload, [1] ns k-means, [2] ns the rest of the index, [3] ns the calibration rows' search.
void build_index(const float *X, int64_t n, int d, int k, int cell, int threads, const int *devs, int ndev,
                 int32_t *qid, int32_t *rc, std::vector<int32_t> &co, std::vector<float> &cen,
                 std::vector<int32_t> &ti, Kept *kept, int64_t *st) {
    auto t0 = std::chrono::steady_clock::now();
    int dev = 0;
    CK(cudaGetDevice(&dev));
    const int dp = (d + 7) / 8 * 8;
    Kept rows;  // X on the index's device, and with kept on the others too
    rows.n = n;
    rows.d = d;
    rows.dev.assign(devs, devs + (kept ? ndev : std::min(ndev, 1)));
    if (rows.dev.empty()) rows.dev.push_back(dev);
    for (int v : rows.dev) {
        CK(cudaSetDevice(v));
        rows.Xd.push_back(nullptr);
        check(cudaMalloc(&rows.Xd.back(), sizeof(float) * (size_t)n * dp), "cudaMalloc of the rows");
    }
    upload(X, n, d, dp, rows.dev, rows.Xd.data(), threads);
    dev = rows.dev[0];
    CK(cudaSetDevice(dev));
    const float *Xd = rows.Xd[0];
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    const int nb = pr.multiProcessorCount * 8;
    Dev<float> RN(n);
    k_norms<<<nb, 256>>>(Xd, n, d, dp, RN.p);
    CK(cudaDeviceSynchronize());
    st[0] = ns_since(t0);
    t0 = std::chrono::steady_clock::now();
    Dev<int32_t> a1(n);
    const int Ct = kcells(Xd, RN.p, n, d, dp, cell, threads, nb, a1.p);
    CK(cudaDeviceSynchronize());
    st[1] = ns_since(t0);
    t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> map(Ct);
    {  // the means, on the host as en_index_build has them
        Dev<int32_t> ord(n), off(Ct + 1);
        Dev<double> acc((size_t)Ct * d);
        bucket(a1.p, n, Ct, ord.p, off.p, nb);
        k_sums<<<nb, 256>>>(Xd, d, dp, nullptr, ord.p, off.p, Ct, acc.p);
        CK(cudaGetLastError());
        std::vector<int32_t> oh(Ct + 1);
        std::vector<double> ah((size_t)Ct * d);
        CK(cudaMemcpy(oh.data(), off.p, sizeof(int32_t) * (Ct + 1), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ah.data(), acc.p, sizeof(double) * (size_t)Ct * d, cudaMemcpyDeviceToHost));
        co.assign(1, 0);
        cen.clear();
        for (int c = 0; c < Ct; c++) {
            const int m = oh[c + 1] - oh[c];
            map[c] = m ? (int)co.size() - 1 : -1;
            if (!m) continue;
            co.push_back(co.back() + m);
            for (int t = 0; t < d; t++) cen.push_back((float)(ah[(size_t)c * d + t] / m));
        }
    }
    const int C = (int)co.size() - 1;
    Dev<float> cend((size_t)C * dp);
    Dev<int32_t> mapd(Ct), rcd(n), v0(n), v1(n), ck(n), ck2(n);
    Dev<unsigned long long> key(n), key2(n);
    CK(cudaMemset(cend.p, 0, sizeof(float) * (size_t)C * dp));
    CK(cudaMemcpy2D(cend.p, dp * sizeof(float), cen.data(), d * sizeof(float), d * sizeof(float), C,
                    cudaMemcpyHostToDevice));
    up(mapd.p, map.data(), Ct);
    k_gather<<<nb, 256>>>(mapd.p, a1.p, n, rcd.p);
    k_rho<<<nb, 256>>>(Xd, d, dp, rcd.p, cend.p, n, key.p);
    k_iota<<<nb, 256>>>(v0.p, n);
    int bits = 1;
    while ((1ll << bits) < C) bits++;
    size_t a = 0, b = 0;
    CK(cub::DeviceRadixSort::SortPairsDescending(nullptr, a, key.p, key2.p, v0.p, v1.p, (int)n));
    CK(cub::DeviceRadixSort::SortPairs(nullptr, b, ck.p, ck2.p, v1.p, v0.p, (int)n, 0, bits));
    {
        Dev<unsigned char> tmp(std::max(a, b));
        // by rho descending, then row (the sort is stable, the rows in order to begin with); then by cell, stable
        CK(cub::DeviceRadixSort::SortPairsDescending(tmp.p, a, key.p, key2.p, v0.p, v1.p, (int)n));
        k_gather<<<nb, 256>>>(rcd.p, v1.p, n, ck.p);
        CK(cub::DeviceRadixSort::SortPairs(tmp.p, b, ck.p, ck2.p, v1.p, v0.p, (int)n, 0, bits));
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(qid, v0.p, sizeof(int32_t) * n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rc, rcd.p, sizeof(int32_t) * n, cudaMemcpyDeviceToHost));
    st[2] = ns_since(t0);
    t0 = std::chrono::steady_clock::now();
    ti.clear();
    if (k > 0 && n > k) calib_rows(Xd, RN.p, v0.p, rcd.p, co, cend.p, key.p, n, d, dp, k, nb, ti);
    st[3] = ns_since(t0);
    if (kept) {  // the rows stay on the devices for the search
        kept->n = n;
        kept->d = d;
        kept->dev.swap(rows.dev);
        kept->Xd.swap(rows.Xd);
    }
}

// The search of the groups ga .. gb on device dev (-1: the current one), see search(); stats as there.
void run(int dev, const std::vector<int4> &grp, int ga, int gb, const float *X, int64_t n, int d, int k,
         const int32_t *qid, const int32_t *co, int C, const float *cen, const int32_t *nbr, int M, int64_t R,
         int threads, Kept *kept, int64_t *idx64, double *dist64, int32_t *idx32, float *dist32, int64_t *st) {
    auto t0 = std::chrono::steady_clock::now();
    if (dev >= 0) CK(cudaSetDevice(dev));
    CK(cudaGetDevice(&dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    // B: the buffer's size after which it is tightened at the end of a cell; it may grow by up to two tiles first
    const int nc = M + 1, W = (nc + 31) / 32, B = ((2 * (k + 1) + 64) + 15) / 16 * 16, cap = B + 2 * TC;
    const double mc = (4.0 * d + 8.0) * std::ldexp(1.0, -24);
    // k_cells: a warp's bounds and the cells in shared memory
    const size_t cell_sh = 8 * (size_t)nc;
    if (cell_sh + 4 * (size_t)nc > 48 * 1024)
        throw std::runtime_error("eca-neighbors CUDA: more neighbour cells than the GPU search takes (4,095)");
    const int nw1 = (int)std::min<size_t>(8, (48 * 1024 - cell_sh) / (4 * (size_t)nc));
    // up to 17 cells a lane in registers (M up to 543); k_cells' shared memory past that
    auto cells_r = W <= 1 ? k_cells_r<1> : W <= 2 ? k_cells_r<2> : W <= 3 ? k_cells_r<3> : W <= 5 ? k_cells_r<5>
                 : W <= 9 ? k_cells_r<9> : W <= 17 ? k_cells_r<17> : nullptr;
    if (const char *e = std::getenv("ENG_CELLS_SH"); e && std::strcmp(e, "1") == 0) cells_r = nullptr;  // tests
    const size_t search_sh = 4 * (size_t)W + 16 * (size_t)QG;

    const int G = (int)grp.size();
    const int dp = (d + 7) / 8 * 8;  // rows and centres padded with zeros: aligned, read 4 floats at a time
    Dev<float> Xs((size_t)n * dp), QN(n), cend((size_t)C * dp), CN(C);
    CK(cudaMemset(cend.p, 0, (size_t)C * dp * sizeof(float)));
    Dev<int32_t> qidd(n), cod(C + 1), nbrd((size_t)C * M);
    Dev<int4> grpd(G);
    up(qidd.p, qid, n);
    up(cod.p, co, C + 1);
    CK(cudaMemcpy2D(cend.p, dp * sizeof(float), cen, d * sizeof(float), d * sizeof(float), C, cudaMemcpyHostToDevice));
    up(nbrd.p, nbr, (size_t)C * M);
    up(grpd.p, grp.data(), G);
    const int nb = pr.multiProcessorCount * 8;
    {  // the rows in sorted order, from eng_index's on this device (the first of this device's shares) or from X's
        Dev<float> xi(0);
        xi.p = kept && kept->n == n && kept->d == d ? kept->take(dev) : nullptr;
        if (!xi.p) {
            check(cudaMalloc(&xi.p, sizeof(float) * (size_t)n * dp), "cudaMalloc of the rows");
            upload(X, n, d, dp, {dev}, &xi.p, threads);
        }
        k_rows_by<<<nb, 256>>>(xi.p, qidd.p, n, dp, Xs.p);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }
    k_norms<<<nb, 256>>>(Xs.p, n, d, dp, QN.p);
    k_norms<<<nb, 256>>>(cend.p, C, d, dp, CN.p);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    st[0] += ns_since(t0);

    // The tensor cores (compute capability 8.0 and later; ECA_NEIGHBORS_CUDA_TF32=0 turns them off). Their estimate's
    // error, with S = |u|^2 + |r|^2 (u, r: the rows' float32 differences from the centre, u' r' those in TF32, their
    // products exact): TF32 rounding (2^-11 each) moves 2 u.r by at most (2^-10 + 2^-22) S; the accumulation in
    // float32 (truncating at worst, 9 terms an instruction) by less than (2 d + 40) 2^-22 S; the norms, the sum S and
    // the two fused multiply-adds by (2 d + 16) 2^-24 S; the float32 differences against the exact ones and the double
    // distance by less than that again; 1 + 2^-6 for the margin's own rounding.
    const char *tfe = std::getenv("ECA_NEIGHBORS_CUDA_TF32");
    // Their tiles take whole rows in shared memory (float32 when they do not fit: about 1,000 dimensions on sm_80)
    const size_t tf_sh = ((search_sh + 15) & ~(size_t)15) + 4 * (size_t)(TQ + TB) * (dp + 4);
    const bool tf = pr.major >= 8 && !(tfe && std::strcmp(tfe, "0") == 0) && tf_sh + 2048 <= pr.sharedMemPerBlockOptin;
    const size_t ksh = tf ? tf_sh : search_sh;
    const double mt = (std::ldexp(1.0, -10) + (2.0 * d + 40) * std::ldexp(1.0, -22) +
                       (4.0 * d + 32) * std::ldexp(1.0, -24)) * (1 + std::ldexp(1.0, -6));
    auto kern = tf ? k_search<true> : k_search<false>;
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ksh));
    int bps = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, NT, ksh));
    // the candidates for the tensor cores: their differences from their cells' centres in TF32, their squared norms
    Dev<uint32_t> Rt(tf ? (size_t)n * dp : 0);
    Dev<float> RN2(tf ? n : 0);
    if (tf) {
        auto t2 = std::chrono::steady_clock::now();
        k_resid<<<std::min(C, nb), 256>>>(Xs.p, cend.p, cod.p, C, dp, Rt.p, RN2.p);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        st[0] += ns_since(t2);
    }
    const int slots = std::max(1, std::min(gb - ga, bps * pr.multiProcessorCount));
    Dev<float> bu((size_t)slots * QG * cap), bl((size_t)slots * QG * cap);
    Dev<int32_t> bp((size_t)slots * QG * cap), bi((size_t)slots * NW * 2 * cap);
    Dev<double> bd((size_t)slots * NW * 2 * cap);
    // rows per batch: their cells and two batches' results in about 1 GB, at most an eighth of this device's rows:
    // the host puts a batch's results in place while the device searches the next
    const int64_t share = grp[gb - 1].z - grp[ga].y;
    const int64_t brows =
        std::max<int64_t>(QG, std::min<int64_t>((share + 7) / 8, (int64_t)(1 << 30) / (4 * W + 24 * (int64_t)k)));
    const size_t ob = (size_t)std::min(brows, n) * k;  // a batch's results
    Dev<uint32_t> seld((size_t)std::min(brows, n) * W);
    Dev<int32_t> oid(2 * ob);
    Dev<double> od(2 * ob);
    // the results come back in pieces of about 8 MB, two at a time: the host puts one in place while the next copies
    const int64_t pc = std::max<int64_t>(1, (8 << 20) / (12 * (int64_t)k));
    Pinned<int32_t> hid((size_t)2 * pc * k);
    Pinned<double> hd((size_t)2 * pc * k);
    Stream cs;
    Events pe;  // piece buffer j & 1 copied
    Dev<unsigned long long> stat(8);
    Dev<int> next(1), fail(1);
    CK(cudaMemset(stat.p, 0, 8 * sizeof(unsigned long long)));
    CK(cudaMemset(fail.p, 0, sizeof(int)));
    Events ev;  // batch h & 1: [4 h] before k_cells, [4 h + 1] before k_search, [4 h + 2] after it
    int64_t pb[2] = {0, 0}, nr[2] = {0, 0};
    auto put = [&](int h) {  // batch h's results to their rows' places
        float ms = 0;
        CK(cudaEventSynchronize(ev.e[4 * h + 2]));
        CK(cudaEventElapsedTime(&ms, ev.e[4 * h], ev.e[4 * h + 1]));
        st[1] += (int64_t)(ms * 1e6);
        CK(cudaEventElapsedTime(&ms, ev.e[4 * h + 1], ev.e[4 * h + 2]));
        st[2] += (int64_t)(ms * 1e6);
        auto t1 = std::chrono::steady_clock::now();
        const int np = (int)((nr[h] + pc - 1) / pc);
        auto get = [&](int j) {  // piece j's copy into buffer j & 1
            const int64_t a = j * pc, m = std::min(pc, nr[h] - a);
            const size_t b = (size_t)(j & 1) * pc * k;
            const size_t o = h * ob + a * k;
            CK(cudaMemcpyAsync(hid.p + b, oid.p + o, m * k * sizeof(int32_t), cudaMemcpyDeviceToHost, cs.s));
            CK(cudaMemcpyAsync(hd.p + b, od.p + o, m * k * sizeof(double), cudaMemcpyDeviceToHost, cs.s));
            CK(cudaEventRecord(pe.e[j & 1], cs.s));
        };
        get(0);
        for (int j = 0; j < np; j++) {
            if (j + 1 < np) get(j + 1);  // into the buffer of piece j - 1, already put
            CK(cudaEventSynchronize(pe.e[j & 1]));
            const int64_t a = j * pc, m = std::min(pc, nr[h] - a);
            const int32_t *hi = hid.p + (size_t)(j & 1) * pc * k;
            const double *hdd = hd.p + (size_t)(j & 1) * pc * k;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int64_t r = 0; r < m; r++) {
                const int64_t o = (int64_t)qid[pb[h] + a + r] * k;
                const int32_t *si = hi + r * k;
                const double *sd = hdd + r * k;
                if (idx64)
                    for (int e = 0; e < k; e++) {
                        idx64[o + e] = si[e];
                        dist64[o + e] = sd[e];
                    }
                else
                    for (int e = 0; e < k; e++) {
                        idx32[o + e] = si[e];
                        dist32[o + e] = (float)sd[e];
                    }
            }
        }
        st[3] += ns_since(t1);
    };
    int nbat = 0;
    for (int g0 = ga; g0 < gb; nbat++) {
        int g1 = g0 + 1;
        while (g1 < gb && grp[g1].z - grp[g0].y <= brows) g1++;
        const int h = nbat & 1;
        pb[h] = grp[g0].y;
        nr[h] = grp[g1 - 1].z - pb[h];
        CK(cudaEventRecord(ev.e[4 * h]));
        if (cells_r)
            cells_r<<<std::min(g1 - g0, pr.multiProcessorCount * 16), 256>>>(
                Xs.p, QN.p, cend.p, CN.p, cod.p, nbrd.p, d, dp, M, R, mc, grpd.p, g0, g1, pb[h], W, seld.p, stat.p + 7);
        else
            k_cells<<<std::min(g1 - g0, pr.multiProcessorCount * 16), 32 * nw1, (size_t)nw1 * 4 * nc + cell_sh>>>(
                Xs.p, QN.p, cend.p, CN.p, cod.p, nbrd.p, d, dp, M, R, mc, grpd.p, g0, g1, pb[h], W, seld.p, stat.p + 7);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev.e[4 * h + 1]));
        CK(cudaMemsetAsync(next.p, 0, sizeof(int)));
        kern<<<std::min(slots, g1 - g0), NT, ksh>>>(
            Xs.p, QN.p, cend.p, Rt.p, RN2.p, qidd.p, cod.p, nbrd.p, d, dp, M, k, B, cap, (float)(tf ? mt : mc), grpd.p,
            g0, g1, pb[h], W, seld.p, next.p, bu.p, bl.p, bp.p, bd.p, bi.p, oid.p + h * ob, od.p + h * ob, stat.p, fail.p);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev.e[4 * h + 2]));
        if (nbat) put(h ^ 1);  // the previous batch's, during this one (its device buffers are written after put)
        g0 = g1;
    }
    put((nbat - 1) & 1);
    int f = 0;
    unsigned long long s[8];
    CK(cudaMemcpy(&f, fail.p, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s, stat.p, sizeof(s), cudaMemcpyDeviceToHost));
    if (f) throw std::runtime_error("eca-neighbors CUDA: a row had fewer than k candidates");
    st[4] += (int64_t)s[7];
    for (int i = 0; i < 5; i++) st[5 + i] += (int64_t)s[i];
    st[10] += gb - ga;
    st[11] += slots;
    st[12] = tf;
}

// stats (ENG_NSTATS): [0] ns upload and sort, [1] ns cells (k_cells), [2] ns search (k_search), [3] ns the host's
// putting the results in place, during the next batch's search but the last's (the slowest device's), [4] rows of
// the rows' own cells (summed), [5] pairs computed, [6] pairs of a row's own cells, [7] candidates kept, [8]
// tightenings, [9] last resorts, [10] groups, [11] blocks, [12] 1 on the tensor cores. devs: the devices (ndev 0: the
// current one); each searches whole groups, those of about n / ndev rows, with all of X: the result does not depend
// on the devices.
void search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C, const float *cen,
            const int32_t *nbr, int M, int64_t R, int threads, const int *devs, int ndev, Kept *kept, int64_t *idx64,
            double *dist64, int32_t *idx32, float *dist32, int64_t *st) {
    // the groups: each cell's rows in parts of at most QG, of even size
    std::vector<int4> grp;
    for (int c = 0; c < C; c++) {
        const int a = co[c], m = co[c + 1] - a, parts = (m + QG - 1) / QG;
        for (int j = 0; j < parts; j++)
            grp.push_back(make_int4(c, a + (int)((int64_t)m * j / parts), a + (int)((int64_t)m * (j + 1) / parts), 0));
    }
    const int G = (int)grp.size();
    if (ndev <= 1) {
        run(ndev ? devs[0] : -1, grp, 0, G, X, n, d, k, qid, co, C, cen, nbr, M, R, threads, kept, idx64, dist64,
            idx32, dist32, st);
        return;
    }
    std::vector<int> cut(ndev + 1, G);  // device i: groups cut[i] .. cut[i + 1]
    for (int i = 0, g = 0; i < ndev; i++) {
        cut[i] = g;
        while (g < G && grp[g].y < n * (i + 1) / ndev) g++;
    }
    std::vector<std::vector<int64_t>> sts(ndev, std::vector<int64_t>(ENG_NSTATS, 0));
    std::vector<std::string> errs(ndev);
    std::vector<std::thread> th;
    const int tpd = std::max(1, threads / ndev);
    for (int i = 0; i < ndev; i++)
        th.emplace_back([&, i] {
            if (cut[i] == cut[i + 1]) return;  // more devices than groups
            try {
                run(devs[i], grp, cut[i], cut[i + 1], X, n, d, k, qid, co, C, cen, nbr, M, R, tpd, kept, idx64,
                    dist64, idx32, dist32, sts[i].data());
            } catch (const std::exception &e) {
                errs[i] = std::string(e.what()) + " (device " + std::to_string(devs[i]) + ")";
            }
        });
    for (auto &t : th) t.join();
    for (auto &e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    st[12] = 1;
    for (int i = 0; i < ndev; i++) {
        if (cut[i] == cut[i + 1]) continue;
        for (int j = 0; j < 4; j++) st[j] = std::max(st[j], sts[i][j]);  // times: the slowest device's
        for (int j = 4; j < 12; j++) st[j] += sts[i][j];
        st[12] &= sts[i][12];
    }
}

}  // namespace

extern "C" int eng_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

// The index on the first of the devices devs (ndev 0: the current one); see build_index() above. co (C + 1) and cen
// (C x d) malloc'ed, for the caller to free. Returns 0, or -1 with the reason in err.
extern "C" int eng_index(const float *X, int64_t n, int d, int k, int cell, int threads, const int *devs, int ndev,
                         int32_t *qid, int32_t *rc, int *Cp, int32_t **cop, float **cenp, int *Sp, int32_t **tip,
                         void **keptp, int64_t *stats, char *err, int errlen) {
    *cop = nullptr;
    *cenp = nullptr;
    *tip = nullptr;
    std::unique_ptr<Kept> kept(keptp ? new Kept : nullptr);
    if (keptp) *keptp = nullptr;
    try {
        std::vector<int32_t> co, ti;
        std::vector<float> cen;
        build_index(X, n, d, k, cell, threads, devs, ndev, qid, rc, co, cen, ti, kept.get(), stats);
        const int C = (int)co.size() - 1;
        *cop = (int32_t *)std::malloc(sizeof(int32_t) * (C + 1));
        *cenp = (float *)std::malloc(sizeof(float) * std::max<size_t>(1, (size_t)C * d));
        *tip = (int32_t *)std::malloc(sizeof(int32_t) * std::max<size_t>(1, ti.size()));
        if (!*cop || !*cenp || !*tip) throw std::runtime_error("eca-neighbors CUDA: out of host memory");
        std::memcpy(*cop, co.data(), sizeof(int32_t) * (C + 1));
        std::memcpy(*cenp, cen.data(), sizeof(float) * (size_t)C * d);
        std::memcpy(*tip, ti.data(), sizeof(int32_t) * ti.size());
        *Cp = C;
        *Sp = k > 0 ? (int)(ti.size() / k) : 0;
        if (keptp) *keptp = kept.release();
        return 0;
    } catch (const std::exception &e) {
        std::free(*cop);
        std::free(*cenp);
        std::free(*tip);
        *cop = nullptr;
        *cenp = nullptr;
        *tip = nullptr;
        snprintf(err, errlen, "%s", e.what());
        return -1;
    }
}

// eng_index's rows left on the devices, freed (NULL: nothing)
extern "C" void eng_kept_free(void *kept) { delete (Kept *)kept; }

// The search on the devices devs (ndev 0: the current one); see search() above. kept (NULL or eng_index's): the rows
// on that device already, used by the search there (and freed then) instead of X's. Returns 0, or -1 with the reason in
// err.
extern "C" int eng_search(const float *X, int64_t n, int d, int k, const int32_t *qid, const int32_t *co, int C,
                          const float *cen, const int32_t *nbr, int M, int64_t R, int threads, const int *devs,
                          int ndev, void *kept, int64_t *idx64, double *dist64, int32_t *idx32, float *dist32,
                          int64_t *stats, char *err, int errlen) {
    try {
        search(X, n, d, k, qid, co, C, cen, nbr, M, R, threads, devs, ndev, (Kept *)kept, idx64, dist64, idx32,
               dist32, stats);
        return 0;
    } catch (const std::exception &e) {
        snprintf(err, errlen, "%s", e.what());
        return -1;
    }
}
