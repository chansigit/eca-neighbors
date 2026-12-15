# Experiments

Every experiment, kept or rejected, with its numbers. Scripts and outputs are in
`$GROUP_SCRATCH/chensj16/eca/runs/eca-neighbors-20261205/` (abbreviated `$R` below).

## Inputs and how they are measured

| name  | rows    | dims | what |
|-------|---------|------|------|
| ln    | 122,695 | 30   | PCA of Lymph_Node (TS-clean), the cross-sample PCA of a real run |
| scrub | 60,000  | 30   | Scrublet's manifold for 20,000 PBMC68k cells: observed cells + 40,000 simulated doublets on the observed cells' PCs |
| bigh  | 411,827 | 30   | Harmony-corrected PCA of five TS-clean organs (95 samples) |

`$R/build_data.py` builds scrub and bigh. `$R/truth.py` computes exact neighbours in float64 (blocked GEMM, ties by
index) for every row (ln, scrub) or a seeded sample (bigh). Recall = fraction of returned neighbours whose distance is
within the true k-th distance (`$R/bench.py`); "ids" = fraction of the true neighbour IDs returned. Both agree in
every run below.

brisc = `cellgraph._knn` (what the kernels use today): a faiss IndexIVFFlat-like search, C = ceil(min(4 sqrt(n),
n / 100)) cells, 64 cells probed, 2 k-means iterations. It is approximate.

Machine: the session's allocation on sh02-06n71 (Intel Xeon Gold 5118, 2.3 GHz, AVX-512, no hyperthreading), shared
with other jobs: the load is printed with every line. CPU seconds (process time) are the stable number; wall clock
moves with the load.

## Open: ideas not yet tried (2026-12-14, after 0.0.6)

Measured on 10M x 50 rows (t10m), k 15, 4 x L40S unless said; the numbers are in the 0.0.6 section below.

- **The upload to four GPUs varies, 0.12 to 0.57 s** (one GPU: 0.11 s in the same process). It moved with the call
  order in one job and stayed slow in another; changing the pinned buffers' size (8 / 16 / 64 MB) did not help. The
  L40S node has its 4 GPUs on 4 NUMA nodes (SNC4) and the two pinned buffers live on one of them. To try: time each
  device's copies apart (events per device) to see whether one link or the host's packing is slow; a buffer pair per
  NUMA node of the GPUs; or copy X to the first GPU only and from there to the others by peer copies (where peers
  work). At 4 GPUs the upload is 0.57 of the 1.39 s total when slow.
- **The host's putting of results in place, 0.134 s at 4 GPUs** (the search itself 0.345 s): the rows come back in
  sorted order and the host scatters them to their input positions by qid. To try: scatter on the GPU into mapped
  (zero-copy) host memory, or permute each piece on the GPU so that the host copies whole runs.
- **One GPU: knn() 2.18 s against 1.76 s for its parts** (bench_devs in the same job). About 0.4 s outside the
  timed parts on one GPU only (four GPUs: knn() = the parts). Not looked at yet: time knn() step by step on one GPU.
- **The index runs on the first GPU only** (k-means 0.04, the rest 0.06, calibration 0.05 s at 10M rows): small now,
  splitting it pays only at 1e8 rows; measure there first.
- **The first call of a process** costs about 0.5 s more (CUDA contexts on every GPU). Allocating every GPU's rows
  in parallel threads (m4t) did not help; creating the contexts while the host checks X might, untested.

## 0.0.6: several GPUs (2026-12-09, branch `multi`)

Owner: "要测多卡". Runs in `$GROUP_SCRATCH/chensj16/eca/runs/eca-neighbors-multi-20261209/` (`$M` below); builds by
`eca-neighbors-gpu-20261207/build.sh` into its `snap/`.

### How much of X a device reads (`$M/need.py`, CPU only)

A device's groups read their own cell and its M neighbour cells, nothing else. The share of all rows that a device
with 1/ndev of the groups reads (all its groups' cells and their neighbour cells; an upper bound, the budget R stops
most rows short of M cells):

| data | n | cells | M | 2 devices | 4 devices | 8 devices |
|---|---|---|---|---|---|---|
| t1m | 1,067,882 | 2,066 | 64 | 0.84-0.86 | 0.59-0.77 | 0.33-0.56 |
| t10m | 10,014,612 | 19,490 | 128 | 0.83-0.86 | 0.55-0.64 | 0.32-0.44 |

Uploading only those rows saves at most 40 % of the upload at 4 devices.

### m1: those rows only, gathered by the host into page-locked buffers (job 55316523, `$M/parts2.sh`)

0.0.5 copies all of X to each device but the first from pageable memory in 64 MB pieces (synchronous `cudaMemcpy`),
then scatters it to the sorted order on the device. m1: the host's threads (threads / devices of them) gather the rows
of the cells a device reads, in sorted order and padded, into two page-locked buffers of 32 MB, one filled while the
other is copied (`cudaMemcpyAsync`, one copy per run of adjacent cells); the other rows stay zeros (never read).
k_inverse and k_scatter are gone.

sh04-01n09, 4 L40S, 16 cores; t10m, k 15, recall 0.95, `bench_devs.py` (index on device 0 with its rows kept, budget
on the CPU, search on the first n devices; the parts in parentheses are the slowest device's). The suite on m1: 25
passed; every count's result equal to the first count's.

| version | devices | total | index | budget | search | (setup | cells | search | host) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0.5 | 1 | 2.641 | 1.033 | 0.110 | 1.498 | 0.034 | 0.059 | 1.140 | 0.118 |
| 0.0.5 | 2 | 2.067 | 0.961 | 0.103 | 1.004 | 0.209 | 0.033 | 0.610 | 0.131 |
| 0.0.5 | 3 | 1.457 | 0.378 | 0.103 | 0.976 | 0.240 | 0.025 | 0.431 | 0.153 |
| 0.0.5 | 4 | 1.397 | 0.390 | 0.106 | 0.901 | 0.248 | 0.020 | 0.345 | 0.163 |
| m1 | 1 | 3.021 | 1.396 | 0.110 | 1.515 | 0.035 | 0.059 | 1.141 | 0.119 |
| m1 | 2 | 1.642 | 0.593 | 0.109 | 0.940 | 0.145 | 0.033 | 0.610 | 0.119 |
| m1 | 3 | 1.447 | 0.408 | 0.109 | 0.930 | 0.224 | 0.025 | 0.432 | 0.202 |
| m1 | 4 | 1.609 | 0.615 | 0.108 | 0.886 | 0.294 | 0.020 | 0.345 | 0.227 |
| m1 (4 first) | 4 | 1.929 | 0.988 | 0.113 | 0.827 | 0.322 | 0.021 | 0.345 | 0.246 |

- The search kernels scale (1.14 -> 0.61 -> 0.43 -> 0.345 s), the device's setup does not: 0.25 s (0.0.5) and
  0.29-0.32 s (m1) at 4 devices. m1 is no faster: gathering 55-64 % of the rows in random order with 4 threads a
  device costs about what the pageable copy of all of them did. Kept only if the trace below finds the gather's cost.
- The index on device 0 moves between 0.38 and 1.40 s from one call to the next (same input): at 4 devices it is
  as large as the search. The host's putting of results grows with devices (0.12 -> 0.23 s; 4 threads a device,
  rows written in input order).
- The earlier table (4.26 / 2.59 / 2.81 s) was knn() end to end (`bench_multi.py`, its checks and copies); the
  parts here leave those out.

### Trace of m1 (job 55511694, `$M/trace.sh`, snap m2t = m1 + ENG_TRACE)

ENG_TRACE=1 prints each device's phases (ms from the start of its run()); `bench_devs.py` now also prints the index's
parts. sh04-11n09, 4 L40S, t10m as above. The second 4-device call (ms):

| device | allocations | page-locked buffers | gather (host) | k_resid etc. | result buffers | batches | last put |
|---|---|---|---|---|---|---|---|
| 0 (rows kept) | 15 | - | k_rows_by 20 | 24 | 58 | 499 | 5 |
| 1 | 13 | 33 | 153 | 57 | 70 | 375 | 7 |
| 2 | 13 | 26 | 159 | 37 | 45 | 371 | 4 |
| 3 | 13 | 30 | 135 | 28 | 41 | 365 | 9 |

- The index's own copy of X is the noise: upload 0.24, 0.25, 0.33, 0.35, 0.76, 1.02, 1.02, 1.06 s over the 8 calls
  (about 1 s on the first large call of a process); k-means 0.04, the rest 0.06, the calibration rows 0.05 s every
  time. One `cudaMemcpy2D` from pageable memory.
- The gather of m1 (the threads' time alone) does not get faster with threads: 4 a device 124-145 ms, 8 a device
  115-230 ms, 16 a device 107-245 ms (all devices at once). Each device gathers 5.5-6.4 M of the 10 M rows.
- "result buffers" is mostly the page-locked result buffers (two batches of an eighth of the device's rows: 113 MB a
  device at 4 devices, 450 MB at 1; 125 ms there).
- Device 0's batches take 499 ms against 365-375 ms on the others; at 2 devices both take about 670 ms.
- The search's call takes about 130 ms (4 devices) and 70 ms (1 device) past the last device's "last put"; the
  freeing of the buffers is the likely part (measured next).

### m3: X read once, copied to every device during the index

eng_index takes the device list. The host's threads copy X in input order, rows padded, into two page-locked buffers
of 16 MB in turn, and each buffer goes to every device (`cudaMemcpyAsync`) while the other is filled: one read of X
for all devices, no 2D copy from pageable memory. Every device keeps its copy (Kept: one per device); its run() puts
it in sorted order with k_rows_by, as device 0 did alone. The search without kept rows (tests) copies X the same way.
The m1 gather is gone. Device memory: each device holds X twice during k_rows_by, as device 0 did in 0.0.5.

Job 55583106 (`$M/trace2.sh`, snap m3t, sh04-11n09, the same node as the trace above): the suite 25 passed; every
count's result equal to the first count's.

| devices | total | index | (upload) | budget | search | (setup | cells | search | host) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.347 | 0.738 | 0.564 | 0.109 | 1.500 | 0.030 | 0.059 | 1.139 | 0.121 |
| 2 | 1.747 | 0.733 | 0.557 | 0.106 | 0.908 | 0.031 | 0.033 | 0.609 | 0.146 |
| 3 | 1.257 | 0.287 | 0.117 | 0.108 | 0.862 | 0.032 | 0.024 | 0.432 | 0.127 |
| 4 | 1.177 | 0.294 | 0.123 | 0.115 | 0.768 | 0.038 | 0.037 | 0.344 | 0.149 |
| 4 | 1.183 | 0.300 | 0.129 | 0.104 | 0.779 | 0.034 | 0.020 | 0.344 | 0.170 |

- 4 devices: 1.18 s against 1.40 (0.0.5) and 1.38-1.39 (m1). The copy of X to all 4 devices took 0.12-0.13 s
  where 0.0.5's copy to one took 0.24-1.06 s; the setup of devices 1-3 is the kernel k_rows_by (10 ms) now.
- The copy still varies between calls: 0.56 s on the first two calls of the process above; with buffers of 8 MB
  0.69, 0.69 (4 devices), 0.30 (1); of 64 MB 0.64, 0.43 (4), 0.16 (1). The order of the calls, not the number of
  devices or the buffers' size, goes with it: the node is shared (other jobs' memory traffic). 16 MB stays.
- Each device's run() (ms, first 4-device call): allocations 10-12, k_rows_by 10, k_resid etc. 21-26, result
  buffers 56 on the device that got there first and 146-149 on the other three, batches 449 there and 366-375 on the
  others, freed 66-85 ms after its end. The page-locked result buffers (113 MB a device) are allocated one device
  after the other (the driver's lock), and the first device's batches wait for the others' allocations.
- One knn() call in a fresh process (`$M/cold.py`, 1 / 4 devices, cold then warm): 0.0.5 3.94 / 4.80 and 3.61 /
  2.87 s; m3 3.73 / 3.65 and 3.42 / 2.70 s. knn() takes 1.5 s more than its parts: `_checked`'s
  `np.isfinite(X).all()` and `np.abs(X).max()` (one thread, 2.5 GB of temporaries; 0.10 + 0.30 s per 10^8 values on
  sh02-06n66), and the first call of a process about 0.7 s more (contexts).

## 0.0.5: a C interface (2026-12-08, branch `capi`)

eca-olap (a Rust service that dlopens the engines) asked for the search without Python (its session
eca-olap-b-neighbors-7f; owner: "做，发 0.0.5"), and its doublet part (eca-olap-d-doublet-2d) for `knn_counts`.
`eca_neighbors.h` and `capi.c` (en_knn as `_core.pyx` calls it, the package's defaults), built by setup.py into
`libeca_neighbors.so` and `libeca_neighbors_v4.so` with the flags of `_core` and `_core_v4`, only the five functions
exported. `en_lut_init` now runs once per process (pthread_once): calls may run in several threads at once, and
each wrote the same table again. Runs: `runs/eca-neighbors-capi-20261208/`.

- Tests (`tests/test_capi.py`, ctypes): 28 passed, 3 skipped (GPU) on Zen 4 (EPYC 8224P, dev).
- Tahoe 1M (`bigcheck.py`, Zen 4, 4 CPUs): both libraries at 4 and 2 threads give `knn(compact=True)`'s result bit
  for bit, approximate (recall 0.95, all 1,067,882 rows) and exact (the first 200,000); `knn_counts` (30 % marked)
  too. Time against the Python call (the v4 module): approximate 3.03 s; v4 library 2.94 s, v3 3.51 s; exact 1.63 s,
  1.61 s, 1.79 s.
- Memory of one call beyond X and the outputs (`mem.py`: peak RSS reset before the call, 1M rows, 4 threads), bytes
  a row:

  | library | d | exact | approximate |
  |---|---|---|---|
  | v3 | 10 | 81-93 | 88-93 |
  | v3 | 50 | 244 | 254 |
  | v4 | 10 | 65-93 | 73-93 |
  | v4 | 50 | 107 | 117 |

  The v3 build keeps a copy of X in its cells' order (4 d bytes a row), the v4 build int8 residuals (d bytes);
  k (15, 30) changes nothing beyond the outputs.

## 0.0.4: GPU search (2026-12-07, branch `gpu`)

Owner 2026-12-07: the approximate search on the GPU, the same index and calibration as the CPU's, rival cuVS. At
first the CPU built the index and calibrated (`_core.plan`; since c3 the GPU does, below); `_gpu.cu` chooses each row's cells and searches them; the result
must be the CPU's bit for bit. Runs in `runs/eca-neighbors-gpu-20261207/` (build.sh: nvcc 12.8 + gcc 12.4, then the
extension in the trixie image; bench_gpu.py: plan + GPU search, recall, and with `cpu` the CPU's search of the same
input compared). Machine: the dev partition's GPU, a MIG slice of an A30 (14 SMs, 28 blocks of the search; about 2.6
TFLOPS float32), and 4 cores of an EPYC 7543P (Zen 3; the CPU's plan and its comparison search). k 15, Tahoe
nested subsets (t1m: 1,067,882 rows, t10m: 10,014,612 rows, 50 PCs).

| build | what | data | recall | plan s | GPU search s | own pairs | total s | CPU search s | same as CPU |
|---|---|---|---|---|---|---|---|---|---|
| g1 | groups of 64 rows of one cell, the union of their cells | t1m | 0.95 | 0.74 | 1.95 | 0.357 | 2.97 | 3.21 | yes |
| g1 | | t1m | 0.99 | 0.74 | 2.77 | 0.541 | 3.79 | | |
| g1 | | t10m | 0.95 | 7.10 | 62.8 | 0.297 | 73.3 | 77.3 | yes |
| g1 | | t10m | 0.99 | 7.35 | 100.3 | 0.412 | 112.5 | | |
| g2 | groups of up to 512 rows; a cell searched by the rows that chose it only | t1m | 0.95 | 0.74 | 1.25 | 0.696 | 2.28 | 3.22 | yes |
| g2 | | t1m | 0.99 | 0.74 | 1.96 | 0.807 | 2.99 | | |
| g2 | | t10m | 0.95 | 7.16 | 28.5 | 0.687 | 38.9 | | |
| g3 | TF32 tensor cores (residuals from the cell's centre) | t1m | 0.95 | 0.74 | 1.10 | 0.696 | 2.14 | 3.22 | yes |
| g3 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.75 | 1.24 | 0.696 | 2.28 | | |
| g3 | | t1m | 0.99 | 0.74 | 1.59 | 0.807 | 2.62 | | |
| g3 | | t10m | 0.95 | 7.05 | 23.3 | 0.687 | 33.6 | 76.8 | yes |
| g4 | cells: 31-step search on the bounds' bits | t1m | 0.95 | 0.66 | 1.10 (cells 0.141 -> 0.087) | 0.696 | 1.99 | 3.12 | yes |
| g4 | | t10m | 0.95 | 6.81 | 23.2 (cells 2.07 -> 1.46) | 0.687 | 33.3 | 76.1 | yes |
| g5 | kth by a 32-step bit search | t1m | 0.95 | 0.67 | 0.95 | 0.696 | 1.85 | 3.12 | yes |
| g5 | | t1m | 0.99 | 0.66 | 1.43 | 0.807 | 2.34 | | |
| g5 | | t10m | 0.95 | 7.21 | 21.8 | 0.687 | 31.8 | 76.1 | yes |
| g12 | g6 to g12 (next section) | t1m | 0.95 | 0.66 | 0.528 (cells 0.058) | 0.696 | 1.39 | 3.12 | yes |
| g12 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.66 | 0.779 | 0.696 | 1.64 | | |
| g12 | | t1m | 0.99 | 0.66 | 0.902 | 0.807 | 1.77 | | |
| g12 | | t10m | 0.95 | 7.30 | 14.2 (cells 0.92) | 0.687 | 23.7 | 76.0 | yes |
| g19 | g13 to g19 (next section) | t1m | 0.95 | 0.67 | 0.462 | 0.696 | 1.33 | 3.12 | yes |
| g19 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.66 | 0.770 | 0.696 | 1.64 | | |
| g19 | | t1m | 0.99 | 0.67 | 0.795 | 0.807 | 1.66 | | |
| g19 | | t10m | 0.95 | 7.28 | 12.3 (cells 0.91) | 0.687 | 21.9 | 76.1 | yes |
| c1 | the k-means of the index on the GPU (below) | t1m | 0.95 | 0.58 (k-means 0.054) | 0.462 | 0.696 | 1.25 | 3.12 | yes |
| c1 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.58 | 0.770 | 0.696 | 1.56 | | |
| c1 | | t1m | 0.99 | 0.59 | 0.797 | 0.807 | 1.59 | | |
| c1 | | t10m | 0.95 | 5.72 (k-means 0.66) | 12.3 | 0.687 | 20.0 | 76.0 | yes |
| c3 | the index and the calibration's exact search on the GPU (below) | t1m | 0.95 | 0.25 | 0.462 | 0.696 | 0.94 | 3.10 | yes |
| c3 | | t10m | 0.95 | 1.86 | 12.3 | 0.687 | 16.4 | 76.3 | yes |
| c4 | the candidates by tiles; the rows kept on the GPU for the search | t1m | 0.95 | 0.17 | 0.461 | 0.696 | 0.81 | 3.11 | yes |
| c4 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.17 | 0.770 | 0.696 | 1.12 | | |
| c4 | | t1m | 0.99 | 0.17 | 0.795 | 0.807 | 1.15 | | |
| c4 | | t10m | 0.95 | 1.48 | 12.3 | 0.687 | 15.5 | 76.5 | yes |
| s8 | the search's tiles of whole rows by cp.async, its tightenings spread, groups of 1,024 rows (below) | t1m | 0.95 | 0.17 | 0.396 | 0.755 | 0.76 | 3.10 | yes |
| s8 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.17 | 0.703 | 0.755 | 1.06 | | |
| s8 | | t1m | 0.99 | 0.17 | 0.648 | 0.854 | 1.01 | | |
| s8 | | t10m | 0.95 | 1.49 | 9.62 | 0.764 | 12.9 | 76.4 | yes |
| o2 | the results put in place during the next batch's search (o1); the cells chosen in registers (below) | t1m | 0.95 | 0.17 | 0.426 (cells 0.035) | 0.755 | 0.69 | 3.14 | yes |
| o2 | same build, ECA_NEIGHBORS_CUDA_TF32=0 | t1m | 0.95 | 0.17 | 0.756 | 0.755 | 1.01 | | |
| o2 | | t1m | 0.99 | 0.17 | 0.703 | 0.854 | 0.96 | | |
| o2 | | t10m | 0.95 | 1.53 | 9.68 (cells 0.58) | 0.764 | 12.2 | 76.5 | yes |

"own pairs" = the fraction of the computed pairs that belong to a row's own chosen cells (the rest is tile padding and
cells chosen by other rows of the group). g1 computed each group's union of cells for all its 64 rows: two thirds of
its work was wasted. g2 lists, per cell, the rows that chose it (in shared memory) and tiles only those: 2.2x faster
on t10m. Total = plan (CPU: index 4.6 s, calibration 2.5 s on t10m) + GPU (upload and sort 0.4 s, cells 2.1 s,
search, results 0.4 s). The search runs at about a quarter of the slice's float32 peak; next: the dot products on the
tensor cores.

g3, the tensor cores: mma.sync m16n8k8 in TF32 on the rows' float32 differences from the centre of the cell searched
(the candidates' cell), the estimate |u|^2 + |r|^2 - 2 u.r with float32 norms, the error bound (2^-10 + (2d + 40)
2^-22 + (4d + 32) 2^-24)(1 + 2^-6) (|u|^2 + |r|^2), derived in `search()`: TF32 rounding (2^-11 an operand) is the
main term; the accumulation is bounded as truncating with 9 terms an instruction, about twice the error reported for
A100 tensor cores. The differences from the centre are small, so the wider bound keeps only 0.5 % more candidates.
The search got only 11 to 18 % faster: the dot products were no longer the bottleneck.

ncu on g4 (300,000 rows of t1m, `prof.sh`, lineinfo build; the MIG slice needs `--clock-control none`): occupancy 25
% (2 blocks of 8 warps an SM; 128 registers, 47 KB shared), no warp eligible 58 % of the cycles; the rank-based kth
(every candidate against every other) 36 % of the stall samples and 57 % of the instructions; the barrier after a
tile's tightening 26 % (the warps without a row to tighten wait for those with one); the staging loads 9 %; the
tensor-core instructions 0.8 % of the instructions. g5's bit-search kth removed most of those instructions but only
13 % of the time: what is left is the tightening's latency (32 dependent warp sums) with the rest of the block waiting.

### g6 to g10: the tightening (t1m, recall 0.95, `exp.sh`; GPU search only, the plan unchanged)

Every result below is the same as g5's (same recall to the last digit; g10 checked against the CPU, next table). The
final result does not depend on when a row's buffer is tightened nor on how tight the threshold is: any threshold at
or above the true k-th smallest upper bound discards only candidates that can never be among the k nearest. That is
what makes the deferred tightening and the approximate kth below exact.

| build | change | B / tiles of slack / kth bits | search s | kept (M) | tightenings (M) |
|---|---|---|---|---|---|
| g5 | | 96 / 1 / 32 | 0.949 | 376 | 3.04 |
| g6 | warp sums by `__reduce_add_sync` (sm_80+) | 96 / 1 / 32 | 0.882 | 376 | 3.04 |
| g6 | | 160 / 1 / 32 | 0.866 | 442 | 2.55 |
| g6 | | 256 / 1 / 32 | 0.840 | 518 | 2.22 |
| g6m3 | 3 blocks an SM (`__launch_bounds__(NT, 3)`) | 96 / 1 / 32 | 0.856 | 376 | 3.04 |
| g6m3 | | 256 / 1 / 32 | 0.843 | 518 | 2.22 |
| g7 | kth keeps its keys in registers (12 a lane), starts below the bits the smallest and the largest share (`__reduce_min/max_sync`) | 96 / 1 / 32 | 0.726 | 376 | 3.04 |
| g7 | | 256 / 1 / 32 | 0.732 | 518 | 2.22 |
| g8a | kth reads the upper bounds themselves (no copy of their keys to shared memory: 36 KB less shared) | 96 / 1 / 32 | 0.707 | 376 | 3.04 |
| g8a | | 160 / 1 / 32 | 0.712 | 442 | 2.55 |
| g8b | deferred: during a cell only rows near the buffer's end (or the first time k are in) are tightened; the rest once, after the cell | 96 / 1 / 32 | 0.712 | 376 | 3.04 |
| g8b | | 96 / 2 / 32 | **0.687** | 458 | 2.59 |
| g8b | | 96 / 4 / 32 | 0.711 | 543 | 2.29 |
| g8b | | 160 / 2 / 32 | 0.691 | 507 | 2.31 |
| g8b | | 64 / 2 / 32 | 0.689 | 430 | 2.86 |
| g8m3 | g8b, 3 blocks an SM | 96 / 2 / 32 | 0.739 | 458 | 2.59 |
| g9 | kth stops after a number of bits, its threshold an upper bound | 96 / 2 / 16 | 0.647 | 458 | 2.59 |
| g9 | | 96 / 2 / 12 | 0.629 | 458 | 2.59 |
| g9 | | 96 / 2 / 10 | **0.621** | 459 | 2.60 |
| g9 | | 96 / 2 / 8 | 0.615 | 464 | 2.63 (2 last resorts) |
| g10 | rows and centres padded to a multiple of 8 floats on the GPU; the TF32 staging by float4 loads, 4 threads a row | 96 / 2 / 10 | **0.528** | 459 | 2.60 |
| g11 | the settings above as constants | 96 / 2 / 10 | 0.528 (cells 0.096) | 459 | 2.60 |
| g12 | cells: the bounds' dot products by float4 loads (the same order of operations) | 96 / 2 / 10 | 0.527 (cells **0.058**) | 459 | 2.60 |
| g13 | TF32 staging: the rows' loads issued before the step's products, the centre subtracted after them (it waited on the loads) | 96 / 2 / 10 | 0.508 | 459 | 2.60 |
| g14 | compact: 4 chunks of 32 loaded before any is written (4 loads in flight; `__syncwarp` between reads and writes) | 96 / 2 / 10 | 0.491 | 459 | 2.60 |
| g15 | g14, the squared norms published at the last staging barrier (one barrier less) and no barrier after a tile's tightening | 96 / 2 / 10 | 0.497 | 459 | 2.60 |
| g16 | g14, only the norms at the last staging barrier | 96 / 2 / 10 | 0.494 | 459 | 2.60 |
| g17 | g14, only no barrier after a tile's tightening (a row's buffer stays its warp's until the next tile's first barrier) | 96 / 2 / 10 | 0.488 | 459 | 2.60 |
| g18 | g17, the double distances (d64) by float4 loads, the same order | 96 / 2 / 10 | **0.482** | 459 | 2.60 |
| g19 | the pair test reads a thread's two adjacent candidates' positions and norms as one int2 and one float2 (half the shared-memory loads) | 96 / 2 / 10 | **0.461** | 459 | 2.60 |

B = the buffer's size after which a row is tightened (from k: (2(k + 1) + 64) rounded up to 16, 96 at k 15); slack =
tiles of 16 candidates the buffer may grow past B within a cell before it must be tightened at once. Kept: candidates
written to the buffers; tightenings: kth calls. Rejected: 3 blocks an SM (g6m3, g8m3: the registers capped, 528-564
bytes spilled; slower once the tightening was fast), a larger B (more candidates kept than tightenings saved once kth was
cheap), 4 tiles of slack, 8 kth bits (2 rows fell to the last resort, `nearest_k`, for 1 % more speed). Taken as
constants: 2 blocks an SM, B as before, 2 tiles of slack, 10 bits (`KTH_BITS`).

ncu on g8b (`prof-g8bp`, 300,000 rows): 136 ms (g5 197 ms); staging 15 % of the stall samples, kth about 20 %, barriers
about 13 %, the pair test 8 %, the final double-precision step 5 %. g10 then cut the staging (float4 loads of padded
rows instead of one float a thread) and the rest of kth (10 bits). The cells step rose from 0.080 to 0.096 s with
the padded rows; g12 reads the rows and centres there by float4 (the d dimensions in order, the rest one by one, so
the bounds stay en_bounds' to the bit): 0.058 s. g12 on t10m: search 21.8 -> 14.2 s, total 31.8 -> 23.7 s (CPU 76.0
s), the same result; the plan (CPU, 4 threads, 7.3 s) is now a third of the total there. The ncu profile of g12 (300,000 rows, 104.6 ms; g8b 136 ms): stalls
on global loads 29.5 % (the candidates' staging 15 %, compact 5 %, the double distances 4 %), fixed-latency
dependencies 17.7 %, barriers 15.6 %, shared-memory loads 12.5 % (the pair test); issue slots busy 39 %, occupancy 25
% (128 registers). g13 to g18 took the loads out of the way (g15, g16 rejected: folding the norms into the staging
barrier cost more than the barrier). ncu of g18: 94.9 ms (stalls: global loads 28 %, fixed latency 18.5 %, shared
loads 15 %, barriers 12.7 %); the test's shared loads were the largest single item left, g19 halved them.

Several GPUs (`devices=`): the groups are split by rows into contiguous ranges, one per GPU, each with a full copy of
the data; a row's result does not depend on the other rows', so the result is the same for any number of GPUs (tested
with the same GPU listed three times; no multi-GPU node used yet).

### The plan on the GPU, step 1: the k-means (c1)

After g19 the CPU's plan was a third of the total on t10m (7.3 of 21.9 s). perf of the plan alone (`perf.sh`,
`plan_perf.py`, t10m, 4 threads of an EPYC 8224P, Zen 4, 6.09 s: setup 4.41, calibration 1.61): the k-means'
assignment `en_assign` 31 % of the samples, `en_search` (the calibration's exact search of its 4,000 rows and the
cells' neighbours) 21 %, the loops of `en_index_build` 29 % (the rows' distances to their centre, the sort within the
cells, the rows' norms and packing), the cells' sums 2.4 %, the sorts' comparisons 3.5 %.

c1 moves both levels of the k-means to the GPU (`_gpu.cells`) and gives the CPU's plan the assignment
(`plan(..., asg=, ncell=)`); the CPU builds the rest from it as before. The same as the CPU's to the bit: the same
samples (the partial Fisher-Yates draw with splitmix64 stays on the host, one cluster a thread), the same seeds, 4
Lloyd iterations; the distance fma(-2, dot, |c|^2 + |x|^2) with the dot an fma chain in the dimensions' order and ties
to the lower centre (`k_assign`: 64 rows and 64 centres a block, 4 x 4 a thread); the sums in double in the rows'
order (a warp a cell, a dimension a lane), the centres (float)(sum / count); empty cells dropped. Test
`test_gpu_cells_same_as_cpu`: 7 inputs (300 duplicates of each of a few points, 37 dimensions, half the rows one
point, one level, one cell) give the CPU's plan exactly.

| data | k-means on the GPU s (upload, k-means) | CPU setup s before -> after | plan s | total s |
|---|---|---|---|---|
| t1m | 0.054 (0.024, 0.029) | 0.36 -> 0.22 | 0.665 -> 0.583 | 1.33 -> 1.25 |
| t10m | 0.66 (0.26, 0.40) | 4.43 -> 2.29 | 7.28 -> 5.72 | 21.9 -> 20.0 |

Left on the CPU: the rows' distances to their centre and the sort, the packing of the rows (which only the CPU's
search uses: here only the calibration's), the centres' neighbours, the calibration (2.7 s on t10m); and the data is
uploaded twice (0.26 s on t10m). Step 2 moves those.

### The plan on the GPU, step 2: the index and the calibration's exact search (c2 to c4)

c2 builds the whole index on the GPU (`_gpu.index`; c1's `_gpu.cells` and `plan(asg=)` are gone): c1's k-means,
the cells' sums and centres as before, each row's distance to its centre rho = sqrt(d64(x, centre)), and the CPU's
order (cell ascending, rho descending, id ascending) by two stable CUB radix sorts (rho's bits descending with the
ids as values, then by cell). The same as `en_index_build` to the bit (`tidx.sh`, c2: t1m 0.067 s against the CPU's
plan 0.669 s; t10m 0.808 s (upload 0.311, k-means 0.384, the rest 0.099) against 7.23 s (setup 4.40); qid, the cells'
offsets, the centres and each row's cell the same).

The calibration draws S = min(n, 4,000) rows (splitmix64 over S equal ranges of the sorted positions), finds their k
nearest exactly, then derives the budget from them (`en_calib_budget`: the centres' neighbours, the bounds, the recall
of each R). Any exact search gives the same k nearest by (double distance, id), so the exact part can run on the GPU
and the budget stays on the CPU (`_core.calibrate`, `en_calib`: 0.26 s on t10m). Measured first (`passing*.py`, t10m,
4,000 samples): an upper bound from the sample's own cell is a median 1.068 times the true k-th distance (p90 1.124;
from the nearest cells up to 2,048 rows 1.025); the cells whose lower bound passes hold 1.79 M rows a sample, but only
275,130 (2.75 %) are in the prefix of each cell by rho that the triangle inequality leaves; samples grouped to share
tiles of rows wasted most of the work (groups of 64 samples: 10 % of the pairs useful).

c3: `k_ub` takes the upper bound from up to 1,024 rows of the sample's own cell (kth by 32 bits, exact); `k_cand`, a
block a cell, lists the samples whose bound passes and the prefix of the cell by rho each needs, and keeps the pairs
whose float lower bound (with its margin) is at most the bound (up to 4,096 a sample); `k_final` computes their double
distances and takes the k smallest by (distance, id); a sample whose candidates overflowed runs again with the k-th
of the kept ones as its bound. The whole pipeline the same as the CPU's (tests: 24 passed; t1m and t10m every row the
same). t10m: index 1.61 s (calibration rows 0.79), budget 0.26 s, total 20.0 -> 16.4 s; t1m 1.25 -> 0.94 s. nsys of c3
on t10m (`nsys.sh`, `prof_idx.py`): `k_cand` 741 ms (one thread a pair, no reuse of the rows), the uploads 0.31 s for
the index and 0.51 s again for the search.

c4: `k_cand` by tiles as `k_assign` (64 samples x 64 rows, 4 x 4 a thread, 16 dimensions a step), the samples of a cell
sorted by the number of 64-row chunks of their prefix (a counting sort in shared memory), so a tile computes only the
chunks its samples need; the index keeps the rows on the GPU for the search (`index(keep=True)`, `search(kept=)`).
t10m: calibration rows 0.79 -> 0.46 s (`k_cand` 396 ms, then two rounds of 33 ms for the samples that overflowed), the
search's upload 0.51 -> 0.07 s, total 16.4 -> 15.5 s (the CPU 76.5 s), the same result. Left at t10m: the plan 1.48 s
(upload 0.26, k-means 0.39, index 0.10, calibration rows 0.46, budget on the CPU 0.26), cells 0.91, the search 12.3 s
(79 % of the total), results 0.45.

Rejected for the search: the triangle prefix within the cells searched (`k_search` computes every row of a chosen
cell; the CPU's exact search computes only the prefix by rho). `passing4.py`, t10m, 1,000 random rows, R 18,224: a row
searches 28.0 cells, 18,611 rows; the prefix (rho >= |q - c| - r) keeps 99.7 % of them with r the own cell's k-th
distance, 99.6 % with the k-th so far (cells in the order searched) and 99.6 % even with the final k-th. In 50
dimensions a cell's rows are all about as far from its centre as a row near it: the bound prunes the exact search's
far cells (2.75 % kept, above), nothing among the nearest ones.

### The search again (s1 to s6, t1m 0.95, `exp.sh`)

ncu of c4's search (`prof.sh`, 300,000 rows of t1m, 92.4 ms; issue slots busy 43 %, occupancy 25 %), by the warp
instructions: kth 22 %, the TF32 staging with its conversions 22 %, the pair test and the fragments' epilogue 20 %,
the tensor-core loop 10 %, the checks for tightening 5 %, compaction 5 %, the final double-precision step 7 %; stalls:
global loads 29 %, fixed latency 18 %, shared loads 13 %, barriers 13 %. A tile computes 64 x 128 pairs in 7 steps of 8
dimensions: the tensor cores do little of the work.

| build | change | search s | kept (M) | tightenings (M) |
|---|---|---|---|---|
| c4 | g19's search | 0.462 | 459 | 2.60 |
| s1 | the candidates' differences from their cell's centre in TF32 computed once (`k_resid`: Rt, n x dp, and their squared norms) and copied by cp.async, whole rows, 64 a chunk, the next chunk's copy during this one's test; the tile's rows staged once a cell, not once a chunk | 0.483 | 462 | 3.02 |
| s2a | s1, the first tightening once 128 candidates are in, as before (s1 tightened after the first 64) | 0.475 | 451 | 2.61 |
| s2b | s2a, chunks of 128 rows (warps 2 x 4 of 32 x 32) | 0.426 | 467 | 2.53 |
| s3 | s2b, the rows to tighten listed by every warp (then a barrier) and spread evenly: the j-th by warp j mod 8 (before: the rows of the tile round robin, often one warp's) | **0.406** | 467 | 2.53 |
| s4k8 | s3, 8 kth bits during the search (10 at the end) | 0.402 | 472 | 2.56 (2 last resorts) |
| s4k6 | 6 bits | 0.406 | 490 | 2.71 (1,828) |
| s4k4 | 4 bits | 0.913 | 513 | 2.89 (652,414) |
| s5 | s3, a thread's 8 candidates of a row tested into a mask, one atomicAdd a row, predicated stores | 0.449 | 467 | 2.53 |
| s6 | s3, NaN norms past a chunk's end (no check of the column a pair) | 0.404 | 467 | 2.53 |
| s7 | s6, kth's keys past m all ones (no check a key and round); the copies without a division | 0.407 | 467 | 2.53 |
| s8 | s7, groups of up to 1,024 rows (512 split most cells in two: 3,198 groups of 2,066 cells, now 2,213); own pairs 0.696 -> 0.755 | **0.395** | 467 | 2.53 |

ncu of s6 (82.2 ms, c4 92.4 ms; 3.0 G warp instructions, c4 3.44 G): kth 24 % of the instructions, the copies and the
tile's staging 14 %, the test with its atomics 16 %, the epilogue 10 %, the tensor-core loop 9 %; stalls: global loads
24 %, fixed latency 23 %, barriers 12 %, shared loads 12 %; issue slots busy 42 %. s7 removed instructions without a
change in time: the search waits on latency (the buffers' loads in kth and compaction, the final step's rows, the
atomics' results) and on barriers, not on issue.

s8 on t10m (`tb3.sh`): search 12.3 -> 9.62 s, total 15.5 -> 12.9 s; 0.99 on t1m: total 1.15 -> 1.01 s; every row the
same as the CPU's (t1m, t10m), 24 passed.

s1 alone was slower: smaller chunks, more barriers, and the first tightening after 64 candidates (a looser threshold,
16 % more tightenings). Rejected: fewer kth bits during the search (s4: 1 % at 8 bits for 2 last resorts; 6 and 4 keep
more and fall to the last resort), the masked test (s5: the predicated stores cost more than the branches they
replace; 12 bytes spilled).

### Around the search (o1, o2, `tb3.sh`)

s8's GPU part of t10m, 11.46 s: upload 0.10, cells (k_cells) 0.93, search 9.62, results 0.46 (copied back and put
in each row's place by the host, 4 threads), one after the other in batches of about 1 GB (2 on t10m).

- o1: batches of at most an eighth of the rows, two sets of result buffers (device and pinned host); the host puts
  batch b's results in place while the device chooses and searches batch b + 1 (the copies and the kernels in stream
  order on the default stream, an event a batch; kernel times from events since). GPU part 11.46 -> 11.04 s, total 12.94
  -> 12.51 s on t10m; t1m total 0.760 -> 0.714 s. The search's own time rose a little (t1m 0.396 -> 0.426 s: eight
  launches, eight tails).
- o2: k_cells spent most of its instructions in the 31-step search for F, each step reading every cell's bound and
  size from shared memory again (ncu on t1m, M 64: 61 ms, 2,437 warp instructions a row, issue slots busy 58 %,
  occupancy 47 %). k_cells_r holds a lane's cells (j = lane + 32 i, i < NI; NI 1, 2, 3, 5, 9, 17: up to 543
  neighbour cells) and their bounds in registers, computes a lane's dot products side by side (each still a chain in
  dimension order) and starts the search at the highest bit where the smallest and largest bound differ (F lies
  between them). Past 543 cells k_cells as before (tested with ENG_CELLS_SH=1). Cells t1m 0.064 -> 0.035 s, t10m 0.94
  -> 0.58 s; GPU part of t10m 10.69 s, total 12.22 s.

Same result as the CPU's, bit for bit (t1m, t10m); 24 passed, 1 skipped (both k_cells kernels); the build for every
architecture (70, 75, 80, 86, 89, 90; `snap/s8a`) passed the same tests on the A30.

### cuVS 26.10 on the same GPU (2026-12-07, `cuvs.sh`, `bench_cuvs.py`, job 55100720)

cuvs-cu12 26.10.0, cupy-cuda12x 14.2.0 (`cuvs-venv`), the same MIG slice, t1m k 15, end to end (the input copied to
the GPU, index, every row searched, results back; a 20,000-row warm-up first), recall as bench_ann.py (the row itself
dropped from k + 1). eca = plan + GPU search of g5.

| method | settings | s | recall |
|---|---|---|---|
| eca g5 | recall 0.95 | 1.85 | 0.949 |
| eca g5 | recall 0.99 | 2.34 | 0.990 |
| eca g12 | recall 0.95 | 1.39 | 0.949 |
| eca g12 | recall 0.99 | 1.77 | 0.990 |
| IVF-Flat | 4,096 lists, 10 probes | 5.96 | 0.931 |
| IVF-Flat | 20 probes | 8.87 | 0.985 |
| IVF-Flat | 50 probes | 17.3 | 0.9986 |
| all_neighbors NN-descent | graph degree 16, intermediate 32 | 22.2 | 0.979 |
| all_neighbors NN-descent | 32 / 64 | 23.2 | 0.988 |
| all_neighbors NN-descent | 48 / 96 | 23.8 | 0.993 |
| CAGRA | graph degree 32, intermediate 64, itopk 32 | 371 | 0.969 |
| CAGRA | itopk 64 | 713 | 0.993 |

CAGRA spends nearly all of its time building its graph on this slice; graph degree 64 and brute force did not finish
in the job's 40 minutes. At 0.95 eca g5 is about 3.5x faster than the fastest cuVS method (IVF-Flat, interpolated),
at 0.99 about 4x; NN-descent about 10x slower than eca at 0.99. g12: about 4.5x IVF-Flat at 0.95, 5x at 0.99.

### One H100 (2026-12-08, `job-tall.sh`, job 55132512, snap/o2a = 75214da, all architectures)

gpu partition, one H100 80GB HBM3 (SXM5, 132 SMs; 264 blocks of the search) and 16 cores of a Xeon Platinum 8462Y+
(Sapphire Rapids; the CPU's budget, its search for the comparison: the v4 build, 16 threads). k 15, recall 0.95.

| data | index s | plan s (with budget) | cells s | search s | out s | GPU part s | total s | recall | CPU search s | same as CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| t10m (10.0M) | 0.51 | 0.61 | 0.051 | 0.953 | 0.086 | 1.22 | 1.82 | 0.9496 | 12.1 | yes |
| all of Tahoe (95.6M) | 4.36 | 7.11 | 2.71 | 29.2 | 2.64 | 32.7 | 39.8 | 0.9494 | 376.9 | yes |

All of Tahoe: C 186,555 cells, M 512, R 72,128; own pairs 0.748; the index's upload 2.75 s (21 GB from pageable
memory), the budget on the CPU 2.74 s. The search is 9.7x the dev A30 slice's on t10m (132 SMs against 14). Against the
CPU: 9.5x the 16 Sapphire Rapids cores of the same node, 7.9x the 314 s of 24 EPYC 8224P cores (0.0.3, S9). Peak
host memory of the process 52 GB (X, the GPU's and the CPU's results); the device memory was not measured (X and the
residuals 21.4 GB each, by the sizes).

### Four GPUs (2026-12-08, `job-multi.sh`, job 55132510, snap/o2a = 75214da)

gpu partition sh04-01n12: 4 L40S (46 GB, sm_89; PCIe, `SYS` between every pair: the GPUs hang off the two sockets'
NUMA nodes), 16 cores of Xeon Gold 6426Y. The suite with every device: 25 passed (the test on several devices ran).
t10m, k 15, recall 0.95, end to end by knn(device="cuda", devices=n) after a warm-up (`bench_multi.py`):

| devices | total s, TF32 | total s, float32 | same as 1 device |
|---|---|---|---|
| 1 | 4.260 | 4.465 | |
| 2 | 2.589 | 2.922 | yes |
| 4 | 2.805 | 3.066 | yes |

The CPU's search of the same input (16 threads, v4) 15.95 s, the same result bit for bit; recall 0.94955 on every
count. Two devices 1.65x, four slower than two: each device gets all of X from pageable host memory (2 GB here,
devices 1 to 3 at the same time; device 0 has it from the index) and computes every row's residual, a cost that
does not shrink with more devices, and the index and the budget (about 0.6 s) stay serial. Not measured part by
part (`bench_devs.py` prints the parts; next GPU job). Ways for later: copy device 0's sorted rows and residuals to
the others peer to peer instead of from the host; give a device only the cells its groups search.

### Wheels with the GPU search (2026-12-08, `wheels-try.n5LW`, `relcheck.sh`, `cpucheck.sh`)

`tools/build-wheels.sh` of 75214da with CUDA 12.8 (one object, every architecture 70 to 90, per kind), 8 to 9 minutes
a kind on the session node. general (manylinux_2_28 image): about 6 MB a wheel, tagged manylinux_2_24 (the GPU module
needs GLIBCXX_3.4.22; the CUDA runtime linked in, no libcudart needed). manylinux2014 (Sherlock's GCC 14.2 in the
manylinux2014 image): about 9 MB, GLIBC_2.17 at most, no libstdc++ needed, no GNU-unique symbols. Two first tries
failed: pip built numpy 2.3+ from source in the 2014 image (no 2014 wheels; now PIP_PREFER_BINARY=1), and CentOS 7's
assembler (binutils 2.27) knows no vpdpbusd (the v4 build; now the image's devtoolset-10 binutils 2.35).

| wheel (cp312) | where | suite | t1m GPU s | same as CPU |
|---|---|---|---|---|
| general | dev A30 slice, trixie image | 24 passed, 1 skipped | 0.813 | yes |
| manylinux2014 | dev A30 slice, CentOS 7 host Python (numpy 2.2.6, scipy 1.16.3) | 24 passed, 1 skipped | 0.812 | yes |
| general, v4 / v3 | dev EPYC 8224P (Zen 4), no GPU | 22 passed, 3 skipped each | | |
| manylinux2014, v4 / v3 | the same, host Python | 22 passed, 3 skipped each | | |

The manylinux2014 module imported before scipy's cKDTree works (the GNU-unique trap).

## 0.0.3: approximate search (2026-12-06, branch `approx`)

Owner 2026-12-06: the next version adds an approximate search, the fastest anywhere at the same recall; default
recall 0.95, the exact search stays the default (eca-rsi's decision 0035), CPU first, GPU in 0.0.4. Runs in
`runs/eca-neighbors-ann-20261206/` (bench_ann.py: one all-points run, end to end, index included; recall against
exact neighbours of 10,000 seeded rows from truth_faiss.py: faiss brute force, then ranked in double).

Inputs added: Tahoe-100M's PCs (`runs/eca-leiden-scale-20261206/pcs`, 50 dims, read only), nested subsets in that
directory's seed-0 file order: t1m 1,067,882 rows (18 files), t10m 10,014,612 (141), tall 95,624,334 (1,344).

**S1 (ac342cd), no change in results.** The index (k-means cells, sorted and packed rows) built apart from the
search; the copy of the query matrix gone (rows read through `qid`); `compact=True` returns int32 and float32.
knn and knn_counts equal to the 0.0.2 wheel bit for bit on ln k 14, scrub k 212 and 150,000 rows of bigh k 29, at
1 and 4 threads.

**S2-S4 (28cf7f3), the approximate search.** Two-level k-means (sqrt(n / cell) top centres, then cells of about
`cell` rows in each top cluster: n x 2 sqrt(n / cell) distances instead of n x n / cell); each cell's 64 nearest
cells by centre (the exact search on the centres); a block of rows of one cell searches that cell and those 64,
each row the ones nearest it by its lower bound until they hold R rows, and the exact k nearest among their rows
come back. Inside a searched cell no true neighbour is lost (the bounds only drop rows beyond the k-th nearest
found), so a true neighbour is found exactly when its cell is searched: on 4,000 rows sampled one per stratum of
the sorted positions, whose exact neighbours the exact search finds, the recall of every R is known exactly, and R
is the smallest that reaches the target. Bitwise the same at 1-4 threads (test).

First numbers, k 15, 4 threads, EPYC 8224P (dev partition), wall s, recall measured on the 10,000 truth rows:

| t1m (1,067,882 x 50) | wall | recall | R |
|---|---|---|---|
| exact | 37.4 | 1 | |
| approx 0.90 | 5.17 | 0.9006 | 3,132 |
| approx 0.95 | 5.75 | 0.9493 | 4,557 |
| approx 0.99 | 8.43 | 0.9903 | 11,535 |
| pynndescent 0.8.0 (scanpy's), defaults | 17.1 | 0.9128 | |
| hnswlib 0.8.0 M 16 efc 100, ef 24 / 48 / 96 | 56.6 / 63.5 / 80.7 | 0.924 / 0.970 / 0.989 | |
| faiss 1.16.1 HNSW M 16 efc 100, ef 24 / 48 / 96 | 54.0 / 70.7 / 78.0 | 0.924 / 0.969 / 0.988 | |
| faiss NN-descent K 32, 10 iterations | 148.7 | 0.931 | |

At 0.95 that is 3.0x faster than pynndescent at 0.91 and 11x faster than HNSW at 0.97. The 0.95 run's time at
4,557 rows a row: setup 0.39 s, calibration 0.64 s, and of the CPU time 1.27 s bounds, 14.3 s search, 3.2 s the
final ranking. Lymph_Node (smaller, 234 cells): exact 2.06 s, approx 0.90 / 0.95 / 0.99 0.99 / 1.09 / 1.24 s
(2 threads); bigh (411,827, 792 cells): exact 4.52 s, approx 0.95 2.14 s. The measured recall is 0.0006-0.0008
below the target on t1m and ln (another sample than the calibration's; within its sampling error, 0.003).

Seen once each: the setup took 3.4-5.1 s instead of 0.25-0.6 s in 3 of 12 fresh processes on the dev nodes (CPU
time with it, so not waiting), never in 5 repeats on the session's node. bench_ann.py now records system time and
page faults to see whether it is the kernel (page compaction; transparent huge pages are `always` there).

### S5: rivals tuned, settings, where the time goes (2026-12-06)

faiss IVF-Flat swept (`runs/rivals2.txt`, same node type, 4 threads, k 15, t1m): nlist 1024, nprobe 4 / 8 / 16 / 32:
23.9 / 43.5 / 78.8 / 136.7 s at recall 0.940 / 0.990 / 0.998 / 1.000; nlist 4096, nprobe 4 / 8 / 16 / 32: 17.3 /
23.2 / 35.0 / 57.2 s at 0.764 / 0.909 / 0.979 / 0.997. Our 0.95 and 0.99 (5.75 and 8.4 s then) are 4-5x faster.
faiss reaches 0.909 searching 2 x 4096-row lists per row; we need R 3,132 rows for 0.90: its finer cells (260
rows) and free choice among all lists cost it more distance computations per row than ours save.

Settings (same run, approx, wall s at the recall reached): cell 256: 5.07 / 5.75 / 9.00 s at 0.90 / 0.95 / 0.99 (16 %
fewer pairs, but the bounds and the calibration cost twice as much); cell 1024: 5.39 / 6.07 / 8.67 s; ncells 32:
5.46 s at 0.949, ncells 128: 5.87 s at 0.950 (ncells 64: 5.75 s). Kept: cell 512, ncells 64 (32 is within the
noise of the other changes below; revisit at 10M).

The same after the kept commits below (snap/2b600d5, `exp/grid1.sh` -> `exp/grid1.out`, approx 0.95, wall s; pairs;
bounds / search thread-s): cell 512 ncells 64: 3.53; 5.56e9; 0.64 / 9.35. 256 / 64: 3.35; 4.66e9; 0.85 / 8.10.
256 / 128: 3.48. 128 / 128: 3.66; 3.93e9; 1.76 / 7.39. 128 / 256: 4.03. 128 / 512: 4.81. Finer cells need fewer
pairs, but the bounds (every row against its cells' neighbours) grow with the number of cells. Cell 256 is 5 %
faster on t1m; open until the 10M and Sapphire Rapids runs. The two-level k-means' sample and iterations
(`exp/km.sh` on a copy reading `EN_KM_S` / `EN_KM_IT`, -> `exp/km.out`): 32 C x 4 (now): R 4,557, 3.53 s; 64 C x 4:
4,384, 3.45 s; 32 C x 10: 4,341, 3.46 s; 64 C x 10: 4,251, 3.44 s; 128 C x 10: 3,978, 3.41 s (setup 0.36 -> 0.53 s);
256 C x 20: 3,946, 3.87 s (setup 1.01 s). Better centres save 3 % at 1M, but 128 C x 10 passes over a quarter of
the rows 10 times, 2.5 times the assignment of all rows; kept 32 C x 4 until the 10M run shows the setup's share.

Rejected:
- **One round of neighbours of neighbours** after a smaller budget (`exp/refine.py`, the 10,000 truth rows refined
  from the full table): R 2,000 -> recall 0.819 -> 0.883, R 3,132 -> 0.901 -> 0.938: short of 0.95 even from 0.90,
  and its ~167 candidates a row are random reads, dearer than the ~1,400 rows more of the packed search that reach
  0.95 directly.
- **Partial distances on the leading PCs** as a cheaper filter (`exp/partial.py`: 200 rows, their 5,000 / 1,500
  nearest as what a search visits, at the final k-th distance): the first 16 of 50 PCs hold 62 % of Tahoe's
  variance and rule out 7.8 % / 1.0 % of the pairs, the first 24 31 % / 9 %. The local distances are spread over
  all dimensions; nothing to gain.
- **Ordering a row's cells by bound minus beta x cell radius** (the radius at the median or the 90th percentile of
  its rows, `exp/keysrc`): R for 0.95 at beta 0.5 / 1.0: 5,017 / 6,085 (median), 5,439 / 7,392 (90th); beta -0.25
  / -0.5: 4,622 / 4,856; beta 0 (the distance to the centre): 4,557. The centre distance stays.

Kept (each bitwise the same output, sha256 of the t1m result; dev EPYC 8224P, 4 threads, t1m k 15 approx 0.95,
alternating A/B runs in fresh processes):

| commit | change | before -> after |
|---|---|---|
| 3e1c260 | perf: a quarter of the samples in the scalar quickselect (`en_select`, branch misses): AVX2 quickselect, 8 values a step into those below and above the pivot by compress stores; `en_tighten`'s filter likewise | 5.52 -> 4.46 s |
| 59e895a | the vector quickselect down to 8 values (its last 8 masked) | 4.56 -> 4.26 s |
| e87ca28 | final ranking: prefetch the band rows (the search reads the packed copy; the rows are cold) | final 2.03 -> 1.62 thread-s, 4.26 -> 4.15 s |
| 6643e9e | each row's cells: (bound, cell) as one 64-bit integer, minimum by vectorized loops (was a branchy scan per cell taken) | bounds 1.28 -> 0.65 thread-s, 4.17 -> 4.00 s |
| 9736c2c | calibration's exact search in blocks of 24 consecutive sampled rows (was one block per cell: one or two rows, most of each 6-row tile empty); the same true neighbours, so the same budget | calibration 0.64 -> 0.27 s, 3.97 -> 3.60 s |
| 7e98518 | S7: a second build for x86-64-v4 (`_core_v4`, the kernel 16 lanes per AVX-512 FMA, each lane the same FMAs in the same order), picked at import from /proc/cpuinfo (`ECA_NEIGHBORS_ARCH=v3|v4`) | Zen 4: 3.60 s both (512-bit operations run as two halves there); exact 200k rows 1.88 -> 1.81 s; Sapphire Rapids (two 512-bit FMA units) to be measured |

Exact search, 200,000 rows of t1m: 2.04 -> 1.81 s over the same commits. t1m approx 0.95 is now 3.60 s: setup 0.39 s,
calibration 0.27 s, and of the CPU time bounds 0.65, search 9.43 (the FMA kernel about 60 % of all samples), final
1.64 thread-s. The kernel: 1.7 ns a pair per thread, about 60 % of Zen 4's FMA peak with the epilogue included.

Setup spikes again, now with the data in memory before the timing (the A/B script first read a memmap, whose
first full pass inside the timing read Lustre: that explained the 12.5 s one): 2.66 and 2.17 s instead of 0.39 s
in 2 of about 22 uninstrumented runs, none in 28 runs of a build that prints the phases. Cause (`exp/spike3-5.sh`:
user / system time, page faults, context switches and `perf` around the call): unpinned OpenMP threads, two of
them put on one CPU by the kernel while the others spin at a barrier; the instrumented build only changed the
timing enough to hide it. 2b600d5 pins thread t to the t-th CPU of the caller's set for the call when there are as
many threads as CPUs (eca-umap's rule) and restores the caller's mask after it: 16 of 16 runs 3.50-3.55 s, no spike.

### S8: int8 residuals with VNNI in the v4 build (2026-12-06)

The v4 build (now x86-64-v4 + `-mavx512vnni`; picked only on CPUs with `avx512_vnni`) bounds the distances from int8
instead of float32; v3 is unchanged. Per cell and dimension a scale s_t = max |x_t - c_t| / 127 over the cell; a row
is stored as rq = round((x - c) / s) + 128 (unsigned bytes, 4 dimensions a lane: `en_pack8`), with |x - c|^2, sum
|rq|, |rq| and |x - c - s rq|. A query against a cell (`en_quant8`, once per row and searched cell): u = q - c,
w = u s, wq = round(w / sw) with one scale sw = max |w| / 127. The tile kernel is `vpdpbusd` (6 rows x 16 rows, 4
dimensions an instruction); |q - x|^2 = |u|^2 + |x - c|^2 - 2 u.(x - c) within the rigorous margin
min(sw sum|rq|, 2 sw |eta| |rq|) + min(sum |u_t| s_t, 2 |u| |e|) (eta, e: the query's and the row's rounding; each
term widened for float32), the Cauchy-Schwarz form checked only for groups the plain margin lets through. The bounds
only filter: the candidates are ranked by the same double distances, so the output is the v3 build's bit for bit,
and the calibration's exact search, run on the same path, finds the same budget. The packed copy: 68 bytes a row
instead of 204 at 50 dimensions (1e8 rows: 6.8 instead of 20.4 GB).

Probes first (`exp/kbench/kb.c`, inside the image): the kernel alone 0.372 against 1.113 ns a pair (3.0x).
`exp/int8band.py` / `int8band2.py` (300 rows of t1m, R 4,500, rows that must be ranked exactly, median / p90): float32
15 / 15; int8 plain margin 34 / 44; with the Cauchy-Schwarz minimum 27 / 35; a second int8 pass on eta (one more
`vpdpbusd`) 24 / 30, both 21 / 26. At the true neighbours the query term is 0.015 and the data term 0.022 of the
k-th squared distance.

Measured (alternating fresh processes, sha256 of the output the same in every row; `exp/ab4.sh` - `ab6.sh` on dev
EPYC 8224P, 4 threads; `runs/spr2.sh` on Xeon 8462Y+, 8 threads; t1m k 15, wall s):

| build | Zen 4 0.95 | Zen 4 0.99 | Zen 4 exact 200k | SPR 0.95 | SPR 0.99 | SPR exact 200k |
|---|---|---|---|---|---|---|
| 2b600d5 v3 (AVX2 float32) | 3.51 | 5.86 | 1.79 | 1.68 | 2.76 | 0.83 |
| 2b600d5 v4 (AVX-512 float32, S7) | 3.51 | - | 1.81 | 1.50 | 2.36 | 0.73 |
| int8, plain margin (`snap/int8a`) | 3.02 | 4.19 | 1.55 | - | - | - |
| int8, Cauchy-Schwarz margin (`snap/csb2`, kept) | 2.92 | 4.15 | 1.64 | 1.21 | 1.68 | 0.66 |

Kept against float32 on the same CPU: 17 % (Zen 4) and 19.7 % (SPR, against S7's AVX-512) at recall 0.95, 29 % at
0.99, 9-10 % exact. The plan asked for 20 % on both at 0.95; the owner kept it anyway (2026-12-06: faster in every
case, same output, a third of the memory). Where it goes (Zen 4, 0.95, thread-s): search 9.36 -> 6.49, final ranking
1.51 -> 2.30 (more rows within the looser bounds, each a cold row read: the plain margin's 2.81). S7 on SPR, now
measured: AVX-512 float32 is 10 % faster than AVX2 there (Zen 4: the same).

Rejected or fixed on the way:
- **The final double distances for 8 rows at once**, transposed in registers (same operations, same order): fp32
  1.52 -> 1.48 thread-s, int8 2.82 -> 2.68, wall within the noise: the step waits on memory, not arithmetic. Dropped.
- **The Cauchy-Schwarz terms without their factor 2** (first `snap/csb`): narrower than the error, so a true neighbour
  could be dropped; the first test failed at once. Its 2.68 s is void.
- **The Cauchy-Schwarz margin for every group** (`snap/csb`): the exact search slowed (search 5.12 -> 5.66 thread-s,
  most groups have no lane through); checked after the plain margin since.
- **A second int8 pass on eta** (band 27 -> 24): one more `vpdpbusd` per 4 dimensions, while the kernel is about half
  the search; not tried.

### S9: 10M rows and all of Tahoe; the neighbour cells doubled (2026-12-07)

The first run on all of Tahoe (`runs/tall2.sh`, 95.6M x 50, k 15, recall 0.95, whole EPYC 8224P node, 24 threads,
`snap/4956414`) hit its 1 h limit with no output. (`bench_ann.py` imported `_core`, the v3 build, whatever the CPU:
that run and the 10M ones through it below were float32 v3; it takes `_lib()` since.) On 10M rows (`runs/t10m-dev-4956414.txt`, dev EPYC 8224P, 4
threads) the cause showed: budget R 0, the exact search, 1,912 s (recall 1.0; setup 4.6 s, calibration 1.7 s). The
calibration found no budget: over each cell's 64 nearest cells (M) too few of the sampled rows' true neighbours could
be reached. `exp/calM.py` (`snap/calM`, prints the reach and the budgets, then stops; dev, 4 threads):

| rows (cells) | M | reach | R for 0.90 | 0.95 | 0.98 | 0.99 |
|---|---|---|---|---|---|---|
| 1M (2,066) | 64 | 0.9926 | 3,132 | 4,557 | 7,089 | 11,535 |
| | 128 | 0.9946 | 3,116 | 4,518 | 6,923 | 10,163 |
| | 256 | 0.9962 | 3,104 | 4,469 | 6,743 | 9,397 |
| | 512 | 0.9975 | 3,082 | 4,436 | 6,556 | 8,834 |
| | 1024 | 0.9991 | 3,072 | 4,413 | 6,468 | 8,459 |
| 10M (19,490) | 64 | 0.9438 | 13,193 | - | - | - |
| | 128 | 0.9844 | 11,391 | 18,224 | 36,587 | - |
| | 256 | 0.9946 | 11,157 | 17,162 | 28,309 | 42,028 |
| | 512 | 0.9970 | 11,055 | 16,896 | 27,346 | 38,059 |
| | 1024 | 0.9983 | 11,000 | 16,734 | 26,707 | 36,233 |

The budget for 0.95 grows with the input (4,557 rows at 1M, 18,224 at 10M), and so does the reach M needs. More cells
than needed cost more in bounds than the smaller budget saves (`exp/Mtime.py`, `snap/4956414` with M set, recall
0.95, wall s; thread-s for bounds / search / final ranking):

| input | M | wall | R | recall | bounds | search | final |
|---|---|---|---|---|---|---|---|
| t1m | 64 | 2.91 | 4,557 | 0.9492 | 0.5 | 6.5 | 2.2 |
| t1m | 128 | 2.99 | 4,518 | 0.9497 | 0.8 | 6.5 | 2.3 |
| t1m | 256 | 3.17 | 4,469 | 0.9495 | 1.2 | 6.6 | 2.3 |
| t1m | 512 | 3.57 | 4,436 | 0.9493 | 2.2 | 6.8 | 2.3 |
| t10m | 128 | 57.56 | 18,224 | 0.9495 | 15.9 | 162.8 | 27.1 |
| t10m | 256 | 59.10 | 17,162 | 0.9495 | 23.4 | 160.7 | 27.5 |
| t10m | 512 | 63.44 | 16,896 | 0.9500 | 36.7 | 163.2 | 27.6 |

Kept: the calibration starts at 64 cells and doubles M (up to C - 1) while no budget reaches the recall, the sample's
exact neighbours computed once; the exact search only when even C - 1 cells do not reach it. The smallest M that
reaches is also the fastest above. M is search statistic 12. On t10m (`exp/Mab.out`, alternating fresh processes, dev,
4 threads, v4) it picks M 128 and gives the output of M 128 set by hand bit for bit (the same sha256), 57.79 / 57.64 s
against 57.62 / 57.53 s; the extra round costs 0.27 s of calibration (1.62 against 1.35 s). The same t10m search on
the v3 build (through `bench_ann.py`, one run, `exp/Mdbl.out`): 86.90 s, so int8 saves 34 % at 10M (17 % at 1M, S8).
Tests (`snap/Mdbl`, dev EPYC 8224P): 20 passed on v4 and on v3; the new test sets one neighbour cell at recall 0.99 and
checks that M is doubled and gives the same result as that M set directly.

All of Tahoe on it (`runs/tall3.sh`, `snap/37589e4`, v4, whole EPYC 8224P node, 24 threads, 95,624,334 x 50, k 15,
compact, recall 0.95; job 5 min 28 s with loading the 19 GB input): the search 313.9 s wall (7,456 s CPU), recall
0.9494 on the 10,000 rows of `truth_tall.npz`, peak 39.7 GB resident (input 19.1, output 11.5). 186,555 cells; M
doubled to 512 (256 did not reach 0.95), R 72,128 rows. Setup 16.9 s, calibration 4.3 s; thread-s: bounds 1,272,
search 5,349, final ranking 368. The budget grows about as n^0.6 (R 4,557 at 1M, 18,224 at 10M, 72,128 at 95.6M), so
the time per row does too: 10.9 thread-us a row at 1M (v4, 4 threads, wall x threads), 23.0 at 10M, 78.0 at 95.6M
(CPU time). The bounds over 513 cells are 18 % of the bounds, search and final thread time here (5 % at 1M, M 64).

**Against the rivals on a whole node** (`runs/rivals5.sh`, job 55010171, EPYC 8224P sh04-14n25, all 24 cores, k 15,
`snap/37589e4`; end to end, index included, after a warm-up on a small slice; eca the median of 3 runs, the others
one run each; faiss IVF-Flat with nlist 4 sqrt(n); wall s at the recall reached, peak GB in brackets):

| t1m (1,067,882 x 50) | wall | recall | t10m (10,014,612 x 50) | wall | recall |
|---|---|---|---|---|---|
| eca 0.90 | 0.53 | 0.9006 | eca 0.90 | 8.53 | 0.8986 |
| eca 0.95 (v4, int8) | 0.58 (0.6) | 0.9493 | eca 0.95 (v4, int8) | 10.37 (5.4) | 0.9496 |
| eca 0.95, v3 (float32) | 0.69 (0.8) | 0.9493 | eca 0.95, v3 (float32) | 15.32 (6.7) | 0.9496 |
| eca 0.99 | 0.78 | 0.9903 | eca 0.99 | 18.07 | 0.9901 |
| eca exact | 5.44 | 1 | | | |
| pynndescent 0.8.0, defaults | 2.89 (1.1) | 0.9141 | pynndescent | 34.48 (8.3) | 0.7971 |
| faiss IVF-Flat nprobe 8 / 16 / 32 | 13.0 / 14.2 / 19.1 (1.6) | 0.910 / 0.980 / 0.997 | faiss IVF nprobe 8 / 16 / 32 | 197 / 284 / 456 (10) | 0.830 / 0.939 / 0.987 |
| hnswlib M 16 efc 100, ef 24 / 48 | 11.1 / 12.7 (1.4) | 0.922 / 0.969 | hnswlib ef 24 / 48 | 152 / 172 (13) | 0.826 / 0.905 |

At 0.95 on t1m: 5.0x faster than pynndescent (at 0.914), 22x than hnswlib (0.969), 25x than faiss IVF (0.980). On
t10m every rival loses recall at its settings and we do not (the budget is calibrated per input): pynndescent 3.3x
slower at 0.797, hnswlib 17x slower at 0.905, faiss 27x slower at 0.939 and 25x slower at 0.987 than our 0.99. The
int8 v4 build against float32 v3 at 24 threads: 16 % faster on t1m, 32 % on t10m (the dev runs at 4 threads: 17 %,
34 %). Our peak memory is the lowest (the input alone is 0.2 / 2.0 GB). Each eca setting's 3 runs give the same recall to
the last digit. Not run here: Annoy and ParlayANN (below, at 4 threads), brisc (S0's list); faiss HNSW and
NN-descent lost at 4 threads already (S2-S4 table).

**The same on Sapphire Rapids** (`runs/rivals6.sh`, job 55041020, 2026-12-08, bigmem sh04-01n16, Xeon Platinum 8462Y+,
32 cores of its 64 (bigmem's 256 GB minimum), the same snapshot, runs and settings; eca the median of 3):

| t1m | wall | recall | t10m | wall | recall |
|---|---|---|---|---|---|
| eca 0.90 | 0.47 | 0.9006 | eca 0.90 | 7.33 | 0.8986 |
| eca 0.95 (v4, int8) | 0.50 (0.6) | 0.9493 | eca 0.95 (v4, int8) | 8.38 (5.4) | 0.9496 |
| eca 0.95, v3 (float32) | 0.63 (0.8) | 0.9493 | eca 0.95, v3 (float32) | 13.27 (6.7) | 0.9496 |
| eca 0.99 | 0.63 | 0.9903 | eca 0.99 | 12.53 | 0.9901 |
| eca exact, v4 / v3 | 3.43 / 4.67 | 1 | | | |
| pynndescent 0.8.0, defaults | 6.26 (1.4) | 0.9129 | pynndescent | 39.9 (8.3) | 0.7960 |
| faiss IVF-Flat nprobe 8 / 16 / 32 | 12.9 / 12.9 / 15.0 (1.7-2.0) | 0.910 / 0.980 / 0.997 | faiss IVF nprobe 8 / 16 / 32 | 171 / 255 / 380 (10-11) | 0.830 / 0.939 / 0.986 |
| hnswlib M 16 efc 100, ef 24 / 48 | 8.84 / 9.96 (1.4) | 0.923 / 0.970 | hnswlib ef 24 / 48 | 120 / 135 (13) | 0.825 / 0.904 |

At 0.95 on t1m: 12.5x faster than pynndescent (at 0.913), 20x than hnswlib (0.970), 26x than faiss IVF (0.980); our
0.99 is 24x faster than faiss's 0.997. On t10m: pynndescent 4.8x slower at 0.796, hnswlib 16x slower at 0.904,
faiss 30x slower at 0.939, and at 0.986 30x slower than our 0.99. The int8 v4 build against float32 v3 here (two
512-bit FMA units, where Zen 4 has one): 21 % faster on t1m, 37 % on t10m, the exact search 27 %. Against the 24 Zen 4
cores: eca 0.95 0.58 -> 0.50 s on t1m, 10.37 -> 8.38 s on t10m, 0.99 18.07 -> 12.53 s; pynndescent was slower here
(2.89 -> 6.26 s on t1m), the others faster. The fastest on both CPUs at every recall measured.

**Annoy 1.17.3** (`runs/annoy1.txt`, dev EPYC 8224P, 4 threads, t1m, k 15, end to end; job 55077265). Annoy has no
batch query: bench_ann.py now splits the rows over the threads (its query releases the GIL: 100k rows 2.36 s on 1
thread, 0.69 s on 4). eca (37589e4) in the same allocation: 0.95 2.94 s (recall 0.9493), 0.99 4.16 s (0.9903).

| Annoy | wall s | recall | peak GB |
|---|---|---|---|
| 10 trees | 17.8 | 0.405 | 1.58 |
| 25 trees | 34.2 | 0.628 | 1.82 |
| 50 trees | 62.2 | 0.784 | 2.26 |
| 50 trees, search_k 5,000 | 167.4 | 0.975 | 2.26 |

Annoy's best (0.975) took 40x our 0.99 time (2.26 GB against our 0.61); at 0.78 it is 21x slower than our 0.95.
Not run on t10m.

**ParlayANN** (cmuparlay/ParlayANN a48c6a3, `runs/parlay1.txt`, job 55079587, the same dev node and setting). Its
Python bindings do not compile at that commit (`is_metric` and `PointRange` changed under them), so its C++ apps,
built for znver4 (gcc 14, homegrown scheduler, PARLAY_NUM_THREADS=4). Each builds a graph on all rows, then sweeps
beam widths over the 10,000 truth rows (k 16: the row itself and 15). All rows' time = build + 1,067,882 / QPS:
an estimate, not end to end. Recall converted to ours (self excluded): (16 r16 - 1) / 15.

| ParlayANN | build s | recall | all rows s (est.) | peak GB |
|---|---|---|---|---|
| Vamana R 32 L 64 alpha 1.2 (its docs) | 64.9 | 0.955 / 0.990 | 85.5 / 112.7 | 0.61 |
| Vamana R 64 L 128 alpha 1.2 | 113.9 | 0.951 / 0.990 | 138.5 / 148.9 | 0.91 |
| pyNNDescent R 40, 10 clusterings of 100, alpha 1.2, delta 0.05 (docs) | 153.1 | 0.948 / 0.990 | 173.7 / 183.3 | 5.64 |

Its best, Vamana R 32, is 29x our 0.95 time (2.94 s) and 27x our 0.99 time (4.16 s), about where hnswlib is at 4
threads (S2-S4 table). Its HNSW app has no Makefile (CMake only) and was not built.

## 0.0.2: eca-doublet's search, in C (2026-12-06)

Owner 2026-12-06: "要把它的做法搬到 eca-neighbors". Scripts and outputs in
`$GROUP_SCRATCH/chensj16/eca/runs/eca-neighbors-20261206/` (`$R2`); `$R2/v001/` is 0.0.1 frozen. Machine: dev
partition, sh04-18n31 (AMD EPYC 8224P, 4 CPUs of the job, load 0-3), 4 threads, CPU seconds (two repetitions agree
within 0.02 s unless a range is given). Every run returned exactly the neighbours of `$R/truth.py`.

**The search** (eca-doublet's `knn_count.h`, now `_knn.h`):
1. k-means cells: C = n / cell, 4 Lloyd iterations on a sample of 32 C rows (seeded), centres as means, then every
   row assigned. Rows sorted by cell, within a cell by distance to the centre (rho), largest first.
2. Blocks of up to 256 rows of one cell. Per block, a lower bound of every row's distance to every centre (float32
   AVX2 distances minus their error bound, rounded down); the cells are visited in order of the bounds summed over
   the block's rows.
3. Per cell and row: the triangle prefix (rows with rho >= bound - r, r the row's current k-th distance; a cell whose
   nearest row is beyond r is skipped). Distances in float32 AVX2 tiles of 6 rows x 16 candidates,
   (|q|^2 + |x|^2) - 2 q.x with the error bound (4 d + 8) 2^-24 (|q|^2 + |x|^2) per pair: every candidate whose lower
   bound is below r is kept, in a buffer per row tightened by selection when it fills.
4. The band (lower bound <= the k-th smallest upper bound) is ranked by the squared distance summed in double over
   the float32 values, ties to the lower row; distances = square roots. `knn_counts` counts the candidates whose
   upper bound is below the k-th smallest lower bound without their double distance.

Exact by that definition, and the same for any number of threads and cell size (tests: 1-4 threads, cell 16-100000).
Against 0.0.1: the same indices on all five input/k pairs below, and the same distances bit for bit on ln k 14 and 29
(`$R2/distcmp.py`).

**Steps, kept and rejected** (CPU s, 4 threads; 0.0.1 in the same jobs):

| step | ln k 14 | ln k 29 | bigh k 14 | bigh k 29 | scrub k 212 |
|---|---|---|---|---|---|
| 0.0.1 (numba) | 3.75-3.80 | 4.91-5.32 | 23.1-23.5 | 27.8-28.3 | 9.44-9.48 |
| straight port, cell 256 (`$R2/bench5.txt`) | 5.11-5.13 | 5.70-5.90 | 40.1 | 42.6 | 6.24-6.33 |
| + rows sorted into tiles, far cells skipped, cell 1024 (`stats6.txt`) | 3.46 | 4.20 | 19.7 | 22.7 | 6.62 (cell 256: 6.05) |
| + vectorized cell bounds, cell 512 (`stats7.txt`, kept) | 3.11 | 3.76 | 17.7 | 20.4 | 5.97 (cell 256: 5.80) |

- **Straight port: rejected as is.** Slower than 0.0.1 except at k 212. Its counters (`$R2/stats5.py`): a tile of
  6 rows computed the longest of their six prefixes (bigh k 14: 35,221 pairs per row where the rows' own prefixes
  needed 22,595; 1.25-1.85x over the inputs), and the cell bounds cost 13.4 s of bigh's 40 at cell 256 (a scalar sqrt and float rounding per row
  and centre).
- **Rows sorted into tiles by prefix length** (in groups of 16, counting sort, before the tiles) and **far cells
  skipped** (no binary search when a cell's nearest row is beyond r): pairs per row 1.04-1.25x the needed ones (bigh
  k 14: 25,404 at cell 256). Kept.
- **Vectorized cell bounds** (four lanes of double sqrt and rounding, the same values bit for bit; the summed bounds
  accumulated row by row, the same sums): bounds 8.0-8.6x cheaper (bigh cell 256: 13.2 -> 1.64 s, cell 1024: 3.27 ->
  0.38 s). Kept.
- **Smaller cells** for the straight port (`bench5.txt`, ln k 14): cell 64 11.4 s, 128 7.0 s. Rejected.

**Cell size** (`stats7.txt`, CPU s; the result does not depend on it):

| cell | ln k 14 | ln k 29 | bigh k 14 | bigh k 29 | scrub k 212 | knn_counts scrub k 212 |
|---|---|---|---|---|---|---|
| 128 | | | | | 6.23 | 4.75 |
| 256 | 3.29 | 3.86-3.89 | 20.9 | 23.5 | 5.80 | 4.35 |
| 512 | **3.11** | **3.76** | 17.7 | 20.4 | 5.97 | 4.54 |
| 1024 | 3.22 | 3.93 | **16.9** | **19.8** | 6.55 | 5.11 |
| 2048 | 3.71 | | 17.7 | 21.0 | | |

Default 512: at most 5 % above the best cell size on every input (bigh k 14 +5.0 %, k 29 +2.7 %, scrub +2.9 %,
knn_counts +4.4 %).
Larger cells mean fewer bounds but longer prefixes and more candidates kept per row.

**knn_counts against eca-doublet's own count** (same job, scrub k 212, 20,000 observed + 40,000 simulated rows,
counts checked against the exact neighbours: 0 rows differ for both): eca-neighbors 4.35 CPU s (1.10 s wall) at cell
256, 4.54 (1.14) at the default 512; eca-doublet's `sim_neighbor_counts` (c2ecc80, cell 256) 4.77-4.78 (1.20-1.21).
The difference is the sorted tiles (33,741 pairs per row against eca-doublet's 38,974). knn() itself spends 1.45 s
more on the same input, in the double distances of the band.

**Duplicates and rows far from the origin.** The straight port overran a row's candidate buffer when the float32
bounds could not drop any candidate (1,000 copies of one row; rows near 3,000 from the origin): MALLOC_CHECK_ aborts.
eca-doublet ae1aeba had the same (reported; fixed there in c2ecc80). Fix: when more candidates survive than the
buffer can take, the k + 1 nearest by double (distance, row) are kept and the rest dropped. Tests for both.

**First call in a fresh process** (`$R2/cold2.py`, 3,000 x 30, k 14, 2 threads, compute image, session node at load
22): import (numpy, scipy) 1.9 s, first knn() 0.03-0.04 s, second 0.02-0.03 s. No compilation: numba is gone.

## The method of 0.0.1 (numba; replaced by eca-doublet's search in 0.0.2, next section)

1. k-means index (C = n / 600 cells, 4 iterations on a sample of 64 C rows, then one assignment of all rows; n / 200
   until the measurements below).
2. Rows sorted by cell; within a cell by distance to its centroid, largest first (rho).
3. Queries in blocks of 256 rows of one cell. For each candidate cell b, the Voronoi half-space bound
   (distance from the query to the bisector between its cell and b) skips b when it exceeds the current k-th
   distance r. For a cell that passes, the triangle bound |q - c_b| - rho_x <= r gives a prefix of the cell's rows
   (rho sorted descending) that can contain a neighbour; only that prefix is computed.
4. Distances by a register-blocked kernel (4 queries x 3 dimensions per pass, dimensions padded to a multiple of 3),
   heaps of k + 2 per query, final exact float64 distances and sort (ties by index).

slack s >= 1 divides the bounds by s (s = 1 exact; s > 1 skips cells and rows that can hold a neighbour only near the
k-th distance).

## Kernel micro-benchmarks (one thread, ns per query-point pair)

- **numba `np.dot` (sgemm) per block** (`$R/mk2.py`): 11.15 ns at 4 queries x 100 points, 4.08 at 16, 1.84-1.97 at
  64-100, 1.33 at 256 x 512. A hand-written transposed loop: 3.1-3.9 ns at every size. Small blocks dominate the
  search, so sgemm per block is out.
- **Register-blocked shapes** (`$R/mk3.py`, `$R/mk8.py`): 4 queries x 3 dimensions per pass is the package's `_dots`.
- **Panel-packed kernels** (`$R/mk9.py`, points in panels of L lanes, Q queries per pass, scalar accumulators):
  8.7-16.0 ns against `_dots`' 1.3-2.1 ns at p = 64-600; LLVM did not vectorise them. Rejected. (A 6-query shape
  corrupted the heap: 256 queries are not a multiple of 6.)
- **`_dots` and `_scan` alone** (`$R/mk4.py`): `_dots` 1.5-2.2 ns; `_scan` 1.7-2.7 ns when no pair enters a heap, 11-27
  ns when every pair does. Heap insertions are what cost: prune before computing, not after.
- **Cache misses** (`$R/mk7.py`, cells spread over a 122k-column array against one hot cell): 2.60 vs 1.54 ns at 8
  points per cell, 1.85 vs 1.57 at 36, 1.71 vs 1.53 at 100. Small.

## Index

- First version (all rows in every k-means iteration, `$R/prof.py`, 4 threads, bigh k 29): k-means 19.8 CPU s / 10.4-11.1
  s wall of a 43-45 s wall total; search 54.7 CPU s / 29.6 s wall, 33,717 pairs per query. ln: k-means 0.9 s wall,
  search 4.4 s.
- k-means trained on a seeded sample of 64 C rows, then one assignment of every row (`$R/kmt.py`, bigh, 2,059 cells):
  sampling 0.02 s, training assignments 1.02 s (1 CPU) / 0.63 s (4), assignment of all rows 3.15 s / 2.28 s (did not
  scale: one scratch array shared by the threads). Index 10.4-11.1 s -> 3.3-4.5 s wall; pairs per query 33,717 ->
  34,094 (+1 %).
- Assignment chunked over centroids (128 at a time, so the 4 output rows stay in L1) with scratch per group of rows:
  all rows 2.57 s (1 CPU) / 0.88-1.39 s (4). `numba.get_thread_id` for per-thread scratch disables numba's cache, so
  the scratch is per group instead.
- Stage times after this, bigh k 29, 4 threads, before the triangle bound (`$R/prof2.py`): index 3.3-3.7 s, search
  15.4-18.0 s, finish 0.85-0.89 s; 34,094 pairs per query exact, 13,805 at slack 1.5.

## How much an exact search must compare

- **Voronoi bound** (`$R/exp_bound.py`, bigh, final k-th distance): with C = 1,000 a query needs on average 70 cells,
  31,840 points (7.7 % of n; p90 59,804); with C = 4,118, 259 cells and 28,044 points (6.8 %). Using the half-spaces of
  the 2, 4, 8 nearest centroids instead of the own one: 28,171, 25,103, 23,059 points (C = 1,000). Not done: 8
  half-spaces per cell cost more than the 28 % they save.
- **Triangle bound** (`$R/exp_rho.py`): of the points in the cells that pass, those with |q - c_b| - rho_x <= r: 65 %
  (bigh, k 29), 56 % (ln, k 29), 70 % (scrub, k 14). The lower side alone (rho_x >= |q - c_b| - r) keeps the same
  (28,686 vs 28,679 on bigh): one-sided prefix scan of rows sorted by rho descending.

## Triangle bound in the search (exact, k 29, pairs per query)

| version | ln | bigh |
|---|---|---|
| Voronoi only | 16,614 | 34,094 |
| triangle bound with one prefix per group of queries (largest need) | 13,105 | 28,183 |
| prefix per query, candidates sorted by need, groups of 32 | 9,857 (-41 %) | 22,389 (-34 %) |

ln: CPU 9.6-9.9 s -> 9.4-9.6 s at 4 threads (`$R/grid.py`); bigh wall 30.2 -> 29.4 s on a loaded node.

## Settings (`$R/grid.py`, ln k 29, 4 threads, two interleaved repetitions)

| setting | CPU s | pairs/query | recall |
|---|---|---|---|
| default | 9.39-9.46 | 9,857 | 1.0 |
| iterations 2 | 9.02-9.11 | 10,076 | 1.0 |
| cells n / 100 (1,227) | 13.30-13.40 | 9,296 | 1.0 |
| slack 1.5 | 7.18-7.21 | 5,496 | 0.99979 |

(The grid also set `_SUB` 16 and 64 through the module, which changes nothing: numba compiles module constants
into the kernels, so those rows were the default again. Not measured.) Defaults kept; iterations 2 saves 0.3-0.4 s here but adds 2 % pairs, so it would lose on larger inputs.

Fewer k-means cells (`$R/grid.py`, ln k 29, ONE thread on a quieter node, two interleaved repetitions; recall 1.0):

| cells | CPU s | index s | search s | pairs/query |
|---|---|---|---|---|
| 818 (n / 150) | 9.39-9.53 | 1.28-1.33 | 7.44-7.65 | 9,596 |
| 613 (n / 200, default) | 8.62-8.87 | 0.86-0.89 | 7.17-7.30 | 9,857 |
| 409 (n / 300) | 7.65-7.70 | 0.52-0.56 | 6.51-6.55 | 10,465 |
| 306 (n / 400) | 6.97-7.51 | 0.35-0.43 | 5.99-6.56 | 10,988 |
| 204 (n / 600) | 7.11-7.22 | 0.22-0.24 | 6.31-6.40 | 11,967 |
| 153 (n / 800) | 7.58-7.76 | 0.18-0.20 | 6.80-6.96 | 13,076 |
| 102 (n / 1200) | 7.90-8.42 | 0.15-0.19 | 7.16-7.62 | 14,191 |

More pairs but fewer cells to visit per block and a cheaper index: n / 400 to n / 600 is 14-19 % faster than n / 200
on ln.

Where the exact search's time goes (`$R/variant.py walkcount`, ln k 29, 1 thread, CPU 8.06-8.10 s): 9,857 pairs,
about 1,478 heap-threshold walks and 158 insertions per query; about 400 candidate cells visited per block of 256
queries. Ideas not done: a vectorised candidate test, fewer recomputations of r.

## Against brisc

### Earlier version (`$R/bench_all-1.txt`, before the triangle bound, CPUs of the whole allocation, load 12-20)

CPU seconds, three repetitions:

| input | k | threads | brisc | exact | slack 1.5 |
|---|---|---|---|---|---|
| ln | 14 | 1 | 10.0-10.8 | 9.6-11.3 | 6.0-6.4 |
| ln | 29 | 4 | 11.7-12.5 | 11.5-12.0 | 8.0-8.1 |
| scrub | 14 | 1 | 4.0-4.1 | 6.1-6.2 | 3.9-4.1 |
| scrub | 29 | 4 | 5.7-6.0 | 7.6-8.0 | 5.6-5.8 |
| bigh | 14 | 4 | 49.0-50.0 | 71.6-71.9 | 47.6-48.2 |
| bigh | 29 | 4 | 52.7-53.7 | 76.5-78.1 | 51.5-53.8 |

Recall: brisc 0.99959 / 0.99952 (ln), 0.99661 / 0.99562 (scrub), 0.99942 / 0.99927 (bigh); exact 1.0; slack 1.5
0.99978-0.99990.

### Current version (`$R/bench_all-2.txt`, CPUs 0, 2, 4, 6 of one socket)

Wall seconds (CPU seconds), three repetitions, methods interleaved; load 2.5-12.9 from other jobs:

| input | k | threads | brisc | exact | slack 1.5 |
|---|---|---|---|---|---|
| ln | 14 | 1 | 9.09-9.21 (9.1-9.2) | 6.69-7.07 (6.7-7.1) | 4.84-4.96 (4.8-4.9) |
| ln | 14 | 4 | 5.28-5.42 (10.6-11.0) | 3.88-4.23 (8.2-8.4) | 3.13-3.24 (6.1-6.3) |
| ln | 29 | 1 | 10.51-10.80 (10.5-10.8) | 8.72-8.99 (8.7-9.0) | 5.97-6.86 (6.0-6.8) |
| ln | 29 | 4 | 2.97-3.08 (10.6-10.9) | 2.53-2.69 (9.2-9.7) | 1.91-2.06 (7.1-7.2) |
| scrub | 14 | 1 | 3.50-3.76 (3.5-3.7) | 5.58-5.69 (5.6-5.7) | 3.74-3.80 (3.7-3.8) |
| scrub | 14 | 4 | 1.14-1.21 (4.3-4.5) | 1.80-1.85 (6.4-6.5) | 1.21-1.27 (4.4-4.6) |
| scrub | 29 | 1 | 3.73-3.83 (3.7-3.8) | 6.65-7.02 (6.6-7.0) | 4.74-4.91 (4.7-4.9) |
| scrub | 29 | 4 | 1.37-1.42 (5.0-5.1) | 2.11-2.22 (7.5-7.8) | 1.49-1.52 (5.3-5.5) |
| bigh | 14 | 4 | 14.00-14.26 (49.8-51.0) | 16.52-17.43 (52.7-54.9) | 11.43-12.22 (38.0-38.8) |
| bigh | 29 | 4 | 14.85-15.07 (52.8-53.7) | 18.14-18.37 (58.6-59.1) | 12.49-13.11 (42.0-44.0) |

Recall: brisc 0.99959 / 0.99952 (ln k 14 / 29), 0.99661 / 0.99562 (scrub), 0.99942 / 0.99927 (bigh); exact 1.0
everywhere; slack 1.5 0.99988 / 0.99979, 0.99974 / 0.99972, 0.99985 / 0.99979.

- ln: exact is faster than brisc in every setting (10-28 % less wall), slack 1.5 31-47 % less.
- scrub (doublets between the clusters, an exact query needs 40 % of the rows): exact 1.5-1.8x slower; slack 1.5 as
  fast as brisc to 1.3x slower, with 13-16x fewer missed neighbours.
- bigh: exact 1.2x slower; slack 1.5 12-20 % faster than brisc with 3.5-4x fewer missed neighbours.
- These runs use the default cells (n / 200); fewer cells is faster (above).

### Fewer cells on bigh, and Scrublet's own k (`$R/bench3.txt`, CPUs 0, 2, 4, 6, load 5-12)

bigh k 29, 4 threads, exact, two interleaved repetitions (`$R/grid.py`):

| cells | wall s | CPU s | index s | search s | pairs/query |
|---|---|---|---|---|---|
| 2,059 (n / 200) | 18.79-20.28 | 59.8-61.0 | 2.90-4.34 | 15.12-15.17 | 22,389 |
| 1,030 (n / 400) | 14.83-15.85 | 46.3-49.0 | 1.34-1.38 | 12.77-13.70 | 24,147 |
| 686 (n / 600) | 13.64-15.08 | 43.8-46.8 | 0.96-1.03 | 11.95-13.29 | 25,228 |
| 515 (n / 800) | 13.99-14.66 | 43.9-45.5 | 0.79-0.94 | 12.48-12.95 | 26,336 |

brisc in the same setting (above): 14.85-15.07 s wall, 52.8-53.7 CPU s. At n / 600 the exact search is as fast as
brisc on wall clock and uses 11-18 % less CPU. The best cell count was n / 400 to n / 600 on ln, n / 400 to n / 800
on scrub, n / 600 to n / 800 on bigh: **the default is n / 600 from here on.**

Scrublet's k: `cellgraph.scrublet` asks for k_adj - 1 neighbours, k_adj = round(round(0.5 sqrt(n_obs)) x 3): 212 at
20,000 observed cells (scrub). Measured at k 211, one short (the inner rounding was left out; found after the run).
4 threads, two repetitions:

| method | wall s | CPU s | recall |
|---|---|---|---|
| brisc | 3.00-3.05 | 9.9-10.1 | 0.98664 |
| exact (n / 200) | 4.04-4.08 | 14.6-14.7 | 1.0 |
| exact, 150 cells (n / 400) | 3.97-4.02 | 14.5-14.6 | 1.0 |
| slack 1.5 (n / 200) | 4.24-4.61 | 12.6-13.0 | 0.99946 |
| slack 1.5, 150 cells | 3.56-4.84 | 12.9-13.5 | 0.99949 |

brisc misses 1.3 % of Scrublet's neighbours; exact is 1.3x slower. slack 1.5 barely helps at this k (why is not
measured).

### The default n / 600 against brisc (`$R/bench4.txt`, CPUs 0, 2, 4, 6, 4 threads, load 6.6-16.9)

CPU seconds (wall seconds), three repetitions, methods interleaved. The load rose during the scrub and bigh runs:
compare CPU seconds.

| input | k | brisc | exact | slack 1.5 |
|---|---|---|---|---|
| ln | 14 | 10.3-11.2 (2.90-3.68) | 6.6-6.7 (1.83-1.87) | 4.9-5.1 (1.36-1.46) |
| ln | 29 | 10.5-11.0 (2.93-3.09) | 8.0-8.3 (2.22-2.31) | 6.5-6.9 (1.81-1.92) |
| scrub | 14 | 4.4-4.6 (1.17-1.23) | 5.7-6.8 (1.59-2.59) | 4.4-5.3 (1.40-2.37) |
| scrub | 29 | 6.0-6.3 (2.44-2.89) | 7.0-7.4 (2.90-3.12) | 5.8-6.1 (2.40-2.95) |
| scrub | 211 | 11.1-11.5 (5.12-5.95) | 15.8-16.1 (5.75-6.28) | 13.7-14.7 (3.77-5.56) |
| bigh | 14 | 52.3-53.4 (19.63-20.71) | 38.6-39.6 (13.28-16.36) | 27.9-28.3 (9.05-11.73) |
| bigh | 29 | 53.6-54.0 (20.46-22.86) | 44.2-46.4 (17.50-19.61) | 33.5-34.1 (14.19-15.12) |

Recall: brisc as above (scrub k 211: 0.98664); exact 1.0; slack 1.5 0.99959-0.99992.

- Cell embeddings (ln, bigh): exact uses 13-41 % less CPU than brisc at k 14 and 29.
- Scrublet's manifold: exact uses 1.1-1.5x brisc's CPU (k 211: 1.4x); slack 1.5 is level with brisc at k 14 and
  29 and 1.2-1.3x at k 211, still with 18-33x fewer missed neighbours. Not yet faster than brisc there.

### First call in a fresh process (`$R/cold.py`, 3,000 x 30, k 14, 2 threads, inside the compute image)

| numba cache | import | first knn() | second knn() |
|---|---|---|---|
| empty (compiles) | 3.16 s | 37.76 s | 0.049 s |
| filled by the run before | 3.12 s | 1.34 s | 0.045 s |

The import is numpy, scipy and numba. The pool keeps numba's cache per node and image (`NUMBA_CACHE_DIR`), so a node
compiles once.


### m5: the input check in C, the results back in pieces (snap m5t, sm_89)

- **Input check**: `_checked` read X twice with numpy on one thread (`np.isfinite(X).all()`, `np.abs(X).max()`, 2.5 GB
  of temporaries at 10M x 50). Now `en_unbounded` in `_knn.h`: one OpenMP pass over the bits, `(u & 0x7fffffff) >
  0x58635fa9` (float 1e15 = 999999986991104, the largest float <= 1e15), so NaN, infinities and |x| > 1e15 are refused
  exactly as before and no compiler option can let a NaN through. 10^8 values on sh02-06n66 (16 cores, shared): numpy
  0.395 s; C 0.052 s on 1 thread, 0.021 s on 4, 0.012 s on 8. The test adds the edge values (the largest float <= 1e15
  passes; the next float, -inf and NaN in the last value are refused).
- **Results**: each device allocated two pinned buffers of two batches' results (113 MB at 4 devices, 450 MB at 1),
  one device after the other under the driver's lock (about 150 ms on the critical path, 66-85 ms to free). Now two
  buffers of about 8 MB per device; the host copies a batch's results piece by piece on a non-blocking stream (the
  legacy default stream would wait for the next batch's search) and puts each piece in place while the next copies.
- Job 55711548 (4 x L40S, sh04-01n12, 10M x 50, k 15, recall 0.95, compact): 25 tests pass. One knn() in a fresh
  process, then a second (s):

  | | 1 device cold | warm | 4 devices cold | warm |
  |---|---|---|---|---|
  | 0.0.5 | 3.70 | 3.54 | 3.81 | 2.62 |
  | m3t | 3.62 | 3.79 | 2.89 | 2.72 |
  | m4t | 3.77 | 3.57 | 2.95 | 2.58 |
  | m5t | 2.39 | 2.18 | 1.95 | 1.39 |

  - The input check was most of the gap: m5t's warm knn() on 4 devices (1.39 s) equals the sum of its parts in
    bench_devs (1.38-1.39 s).
  - m4t (each device's rows allocated in parallel threads) gains nothing cold over m3t (2.95 against 2.89 s):
    **rejected**, back to the loop.
  - Result buffers: from the end of k_resid to the loop's start 46 ms on 4 devices (the device buffers alone).
  - Parts at 4 devices: index 0.74-0.75 (upload 0.57 of it, again the slow kind; 0.11 to one device in the same
    process), budget 0.11, search 0.53-0.54 (search 0.345, the host's putting 0.134). At 1 device 1.76 s.
- **0.0.6** = m5t without m4t's threads (the rows allocated one device after the other, as m3t) and without the
  trace code (`ENG_TRACE`, `ENG_UPMB`).
