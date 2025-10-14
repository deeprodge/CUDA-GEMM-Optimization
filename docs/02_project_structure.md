# Project Structure & Execution Flow

Understanding how control moves across files tells you which components to discuss in an interview. This section maps the host pipeline and the build system.

## 1. Build System (`CMakeLists.txt`)
- Sets CUDA architecture to `89` (Ada / RTX 4090 / L40). Adjust if running on A100 (`80`) or other GPUs.
- Gathers all `.cu` sources under `src/` plus `gemm.cu`, producing a single executable `gemm`.
- Links against `CUDA::cublas`. The CUDA runtime library is pulled transitively.
- In Debug builds, passes `-G` to embed device debug symbols and `-src-in-ptx` to emit PTX with source mapping.

**Interview angle:** Know how to change compute capability or add compiler flags if asked about porting to a different GPU.

## 2. Entry Point (`gemm.cu`)
1. Validates the command-line argument to select the kernel ID `[0-5]`.
2. Picks a GPU via `cudaSetDevice` (falls back to device 0). Environment variable `DEVICE` can override it.
3. Logs device properties with `CudaDeviceInfo()` from `src/util.cu`.
4. Creates a cuBLAS handle (`cublasCreate`) used whenever kernel 0 (the baseline) runs.
5. Allocates maximum-size host and device buffers so smaller runs can reuse them without reallocation.
6. Fills host matrices with pseudo-random numbers via `randomize_matrix`.
7. Copies data to the device and loops over matrix sizes `[128, 256, 512, 1024, 2048, 4096]`.
8. For non-cuBLAS kernels, executes both cuBLAS and the selected kernel once (line ~70) to validate correctness against `verify_matrix` (tolerance 0.01).
9. Times host-to-device copies and kernel execution separately using CUDA events, then prints GFLOPS, bandwidth, arithmetic intensity, and H2D transfer percentage.
10. Resets `dC` to the cuBLAS result (`cudaMemcpyDeviceToDevice`) so future correctness checks compare against the same baseline.

**Key idea:** The host pipeline isolates kernel execution time from transfer time and ensures correctness before collecting performance data.

## 3. Kernel Dispatch (`src/runner.cu` + `runner.cuh`)
- `run_kernel(...)` is the central switch. Given `kernel_num`, it calls one of:
  0. `run_cublas`
  1. `run_simple_gemm`
  2. `run_global_mem_gemm`
  3. `run_1D_blocktiling_gemm`
  4. `run_2D_blocktiling_gemm`
  5. `run_vectorized_mem`
- Each wrapper computes launch parameters (`dim3 gridDim`, `dim3 blockDim`) and instantiates the templated kernel with compile-time tile sizes.
- Helper macros/functions:
  - `DIV(M, N) (((M) + (N) - 1) / (N))` computes ceiling division to cover matrix edges when dimensions are not multiples of tile sizes.
  - `div_ceil` is similar but unused in the final dispatch path (kept for experimentation).

**Output tile ownership:** All kernels map each thread block to a rectangular tile of `C`. Differences arise in how each thread cooperatively loads `A` and `B` and how much work it accumulates in registers.

## 4. Utility Layer (`src/util.cuh/.cu`)
- `cudaCheck` ensures every CUDA runtime call short-circuits on failure with context.
- `CudaDeviceInfo` prints architectural limits (shared memory, registers, SM count) useful for reasoning about occupancy.
- Matrix helpers initialize, copy, printf-style dump, and compare results.
- `verify_matrix` scans element-wise difference and logs the first divergence.

## 5. Kernel Collection (`src/kernels/*.cuh`)
- `src/kernels.cuh` simply aggregates all kernel headers so `runner.cu` can include them in one line.
- Each kernel header defines one `__global__` template implementing a progressively optimized GEMM. Detailed walkthrough in Section 03.

## 6. Scripts & Tooling
- `run_kernels.sh`: batch-runs kernels 0–5, capturing stdout under `results/kernel_X.log`.
- `profile_kernels_csv.sh`: uses Nsight Compute to capture a curated set of metrics for kernels 0–4 and stores CSV reports in `profiler/`.
- `autotune_2d.py`: brute-force search over tile parameters for the 2D block-tiling kernel by editing `runner.cu` in-place, rebuilding, and timing kernel 4 (see Section 05).

## 7. Recommended Mental Model
1. **Host setup (`gemm.cu`)** prepares memory and timing.
2. **Kernel dispatch (`run_kernel`)** selects an implementation with specific tiling and memory strategies.
3. **Kernel execution (`src/kernels/...`)** loads tiles into shared memory, multiplies them into register fragments, and stores the result.
4. **Validation/metrics** ensure correctness and quantify performance.
5. **Autotuning/profiling scripts** iterate on tile sizes and collect Nsight metrics to guide optimization.

Being able to narrate this flow demonstrates end-to-end ownership even if your primary role focused on profiling.