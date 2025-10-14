# Supporting Code: Utilities, Timing, Validation

Beyond the kernels themselves, the host-side code orchestrates memory management, timing, and correctness. This section explains the helper functions so you can answer “how do you know the kernel is correct?” or “how is timing measured?” during an interview.

## 1. Error Handling & Device Info (`src/util.cu/.cuh`)
- `cudaCheck(cudaError_t error, const char *file, int line)` wraps every CUDA API call in `gemm.cu`. The macro `#define cudaCheck(err) (cudaCheck(err, __FILE__, __LINE__))` injects file/line information automatically.
- `CudaDeviceInfo()` queries `cudaDeviceProp` and prints:
  - Max threads per block, registers per SM/block, shared memory limits.
  - These numbers justify tile choices: e.g., `sharedMemPerBlock` must exceed `(BM + BN) * BK * 4` bytes.
- **Talking point:** Mention that before autotuning you inspect these limits to prune infeasible tile configs.

## 2. Matrix Helpers
- `randomize_matrix(float *mat, int N)` seeds with microsecond precision to ensure runs start from different data.
- `range_init_matrix`, `zero_init_matrix`, `copy_matrix` provide deterministic initialization options when debugging.
- `verify_matrix(float *matRef, float *matOut, int N)` checks absolute difference ≤ 0.01. It prints the first divergence and returns `false` to trigger failure in `gemm.cu`.
- `print_matrix` writes matrices to `matrixValidationFailure.txt` when mismatch occurs for small sizes (≤128), enabling offline inspection.

## 3. Timing Infrastructure (`gemm.cu` and `src/runner.cu`)
- Uses CUDA events (`cudaEventCreate`, `cudaEventRecord`, `cudaEventElapsedTime`) to time GPU-only work. CUDA events run on the GPU timeline, so they exclude host scheduling overhead.
- Host-to-device copy timing uses a separate event pair (`h2d_start`, `h2d_end`) to estimate transfer overhead. The output prints the fraction `H2D: (h2d_time / kernel_time) * 100` to show when transfers start to dominate.
- Metric formulas:
  - FLOPS: `2 * M * N * K` (each multiply-add counts as two floating-point ops).
  - GFLOPS: `flops / kernel_time_seconds / 1e9`.
  - Bandwidth: `total_bytes / kernel_time_seconds / 1e9` where `total_bytes = (M*K + K*N + M*N) * sizeof(float)`.
  - Arithmetic Intensity (AI): `flops / total_bytes` → essential for roofline analysis.
- `repeat_times` currently equals 1 but can be increased when measuring smaller matrices to reduce variance.

## 4. `run_kernel` Dispatcher (`src/runner.cu`)
- Converts high-level algorithm choices into kernel launches. Each branch sets `dim3 gridDim` and `dim3 blockDim` based on compile-time constants.
- Example: 2D block tiling uses `dim3 gridDim(DIV(N, tile_BN), DIV(M, tile_BM));` so `blockIdx.x` maps to columns and `blockIdx.y` maps to rows, matching the kernel’s expectations.
- If the interviewer asks how to add a new kernel, mention you would:
  1. Write `src/kernels/new_kernel.cuh` with your implementation.
  2. Include it in `src/kernels.cuh`.
  3. Add a branch in `run_kernel` that sets up tile sizes and calls it.

## 5. Scripts as Part of the Pipeline
- `run_kernels.sh`
  - Sequentially runs all kernels, capturing logs under `results/` for later graphing.
  - Useful when updating tile sizes: re-run and compare GFLOPS directly.
- `profile_kernels_csv.sh`
  - Automates Nsight Compute data collection. Metrics include SM utilization, memory throughput, and FLOP counts.
  - CSV output is easy to load into pandas/Excel for charting. You can mention this as the basis for roofline plots and SM occupancy graphs on your resume bullet.
- `autotune_2d.py`
  - Outlined in detail in Section 05, but from the host perspective it rewrites the constants in `run_2D_blocktiling_gemm` to try new tile shapes.

## 6. Validation Workflow Recap
1. For each matrix size, `gemm.cu` runs cuBLAS once to compute `dC_ref`.
2. Runs the chosen kernel to get `dC`.
3. Copies both back to host and calls `verify_matrix`.
4. If mismatch, dumps matrices when `m <= 128` and aborts. Otherwise proceeds to timing.
5. After timing, restores `dC` = `dC_ref` to keep the baseline consistent for the next size.

Being fluent in this supporting logic demonstrates that you can reason about correctness checks, measurement accuracy, and the surrounding tooling—not just the kernels themselves.