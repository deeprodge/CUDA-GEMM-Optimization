# Kernel Walkthrough: From Naive to Vectorized GEMM

Each kernel variant in `src/kernels/` trades additional complexity for higher throughput. This walkthrough explains every implementation step-by-step, tied back to the dispatch logic in `src/runner.cu`.

## 0. cuBLAS Baseline (`run_cublas`)
File: `src/runner.cu`, lines ~27–35
- Calls `cublasGemmEx` with `CUBLAS_COMPUTE_32F` to run NVIDIA’s tuned SGEMM.
- Arguments `(N, M, K)` look transposed because cuBLAS assumes column-major inputs. Passing `B` and `A` with swapped dimensions effectively computes `(B^T × A^T)^T`, which equals `A × B`.
- Serves as both the correctness oracle and the performance roofline.

## 1. Kernel `simple` — Naive Global Memory GEMM
File: `src/kernels/simple_gemm.cuh`
Launch: `run_simple_gemm` (blockDim = (32, 32), gridDim = ceil(M/32, N/32))

### Thread responsibilities
- One thread computes one element `C[x, y]`.
- `x` indexes the row (uses `blockIdx.x` and `threadIdx.x` because the grid is transposed relative to the math — either orientation works as long as consistent).
- Checks `if (x < M && y < N)` to avoid writing outside matrix bounds when tiles extend beyond matrix edges.

### Inner loop
```cuda
for (int i = 0; i < K; ++i)
  tmp += A[x * K + i] * B[i * N + y];
```
- Each iteration loads one element from `A` and `B` straight from global memory (no caching).
- Memory access pattern: threads within a warp read `A` with a stride of `K` (not coalesced unless `K` is multiple of 32). Reads from `B` are coalesced because `y` varies contiguously across threads.

### Pros & Cons
- Simple, correct, but memory bandwidth limited because every multiply fetches the operands anew. No shared memory reuse.

## 2. Kernel `global_mem` — Coalesced Global Loads
File: `src/kernels/global_mem.cuh`
Launch: `run_global_mem_gemm` (blockDim = 1024 threads laid out logically as 32×32 tile)

### Indexing strategy
- A thread block still covers a `BLOCKSIZE × BLOCKSIZE` tile of `C`.
- Threads are linearly indexed (1D block). Each thread maps to a unique row/column via:
  - `cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);`
  - `cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);`
- This layout ensures threads assigned to adjacent columns issue coalesced loads from `B`.

### Key improvement
- Instead of using separate `threadIdx.x`/`.y`, the kernel packs threads to improve coalescing for both `A` and `B` reads. However, it still loads from global memory inside the `K` loop, so reuse is limited.

### Takeaway
- Introduces indexing tricks for coalesced access but doesn’t yet exploit shared memory, so arithmetic intensity remains low.

## 3. Kernel `blocktile_1D` — 1D Thread Block, Shared Memory Tiles
File: `src/kernels/1D_blocktiling.cuh`
Launch parameters: `BM = 64`, `BN = 64`, `BK = 8`, `TM = 8`
- Each block covers a 64×64 tile of `C`.
- Threads per block: `(BM * BN) / TM = (64*64)/8 = 512`.
- Each thread accumulates `TM = 8` rows for a single column.

### Shared memory staging
```cuda
__shared__ float smA[BM * BK];
__shared__ float smB[BK * BN];
```
- During each `BK`-wide iteration over K, the block pulls in a 64×8 slice of `A` and an 8×64 slice of `B`.
- Loading pattern uses `threadIdx.x` modulo arithmetic (`ira`, `ica`, `irb`, `icb`) to assign unique elements per thread.

### Register tiling
- Each thread keeps `float reg[TM]` containing partial sums for its `TM` rows.
- Inner loop over `k1` multiplies a row from `smA` with a column from `smB`, adding into `reg`.
- After finishing the `K` loop, each thread writes its `TM` results back to global memory, scaling by `alpha` and `beta`.

### Performance gains
- Shared memory drastically cuts down redundant global loads: each element fetched once from DRAM and reused `BM` or `BN` times.
- Still uses a 1D thread layout (`threadIdx.x` only), so register usage per thread remains moderate.

## 4. Kernel `blocktile_2D` — 2D Thread Block, Register Blocking in M & N
File: `src/kernels/2D_blocktiling.cuh`
Launch parameters: `BM = 128`, `BN = 128`, `BK = 8`, `TM = 8`, `TN = 8`
- Threads per block: `(BM * BN) / (TM * TN) = (128*128)/(8*8) = 256`.
- Each thread computes an 8×8 micro-tile (64 FMA) in registers.

### Thread coordinates inside the tile
- `tc = threadIdx.x % (BN / TN)` picks which 8-column group the thread owns.
- `tr = threadIdx.x / (BN / TN)` picks which 8-row group the thread owns.
- Compared to 1D tiling, this balances work across both M and N, improving register reuse.

### Cooperative loads
- Each thread loads multiple elements of `A` and `B` into shared memory using loop strides (`strideA`, `strideB`).
- For `A`, indexing `(ira + off) * BK + ica` with `off` increasing by `strideA` covers the full 128×8 tile without bank conflicts.
- For `B`, `smB[(irb + off) * BN + icb]` maps each thread to unique positions in the 8×128 tile.

### Register blocking
- `regM[TM]` holds the current column from `smA`; `regN[TN]` holds the current row from `smB`.
- Nested loops accumulate into `regTile[TM * TN]`, which is an 8×8 tile of C per thread.
- `__syncthreads()` ensures all threads finish consuming the tile before overwriting shared memory.

### Launch bounds attribute
- `__launch_bounds__((BM * BN) / (TM * TN), 1)` tells the compiler the maximum threads per block (256) so it can size registers/shared memory without over-reserving resources.

### Result write-back
- Each thread writes its 8×8 results back with `alpha`/`beta` scaling. Index `off` maps thread-local coordinates to the global matrix.

### Why it’s faster
- Higher arithmetic intensity: every fetched element participates in many FMAs.
- Short `BK = 8` stripes fit well in shared memory, minimizing latency.
- Balanced per-thread workload reduces instruction divergence.

## 5. Kernel `sgemmVectorize` — Vectorized Shared Memory GEMM
File: `src/kernels/vectorized_mem.cuh`
Launch parameters: adapt between 64×64 and 128×128 tiles at runtime (`run_vectorized_mem` chooses BM/BN based on matrix size)

### Goals
- Reuse the 2D tiling structure but further reduce memory bandwidth by loading four floats at a time (`float4`).
- Transpose `A` on the fly when storing into shared memory so later loads are coalesced.

### Vectorized loads
```cuda
float4 vA = reinterpret_cast<float4*>(&a_ptr[a_row4 * K + a_col4 * 4])[0];
shmA[(a_col4 * 4 + 0) * BM + a_row4] = vA.x;
...
float4 vB = reinterpret_cast<float4*>(&b_ptr[b_row4 * N + b_col4 * 4])[0];
reinterpret_cast<float4*>(&shmB[b_row4 * BN + b_col4 * 4])[0] = vB;
```
- The thread block is sized so that `BK` and `BN` are multiples of 4, guaranteeing alignment for `float4` operations.
- For `A`, we transpose while writing to shared memory (note indices `(a_col4 * 4 + i) * BM + a_row4`) to ensure later reads by rows are contiguous.
- For `B`, data already aligns with our target layout, so we copy the vector directly.

### Register accumulation
- Same pattern as the 2D kernel: per-thread arrays `acc_tile`, `regA`, `regB` hold the micro-tile and current row/column.
- The write-back loop updates `C` using `float4` to keep stores coalesced and leverage write-combine buffers.

### Conditional tile size
- For small matrices (`M < 128` or `N < 128`), we fall back to 64×64 tiles to avoid oversubscribing threads (`run_vectorized_mem`).
- Larger matrices use 128×128 tiles to maximize reuse.

### When to mention this kernel
- Highlights understanding of memory coalescing, shared memory transposition, and register blocking.
- Emphasize how `float4` reduces the number of memory instructions and aligns with 128-bit memory transactions.

## 6. Generic Kernels (Autotuning Targets)
Files: `src/kernels/2D_blocktiling_generic.cuh`, `src/kernels/vectorized_generic.cuh`
- These aren’t compiled into the default executable but exist to support runtime autotuning (`autotune_2d.py`).
- `blocktile2d_generic` and `vec_mem_generic` take tile sizes as parameters, using dynamic shared memory (`extern __shared__`).
- Useful talking point: you can swap the templated kernels with these generic ones to explore arbitrary tile shapes without recompiling templates.

## 7. Summary of Optimization Levers
| Kernel | Key Technique | Arithmetic Intensity | Memory Strategy | Expected Speedup |
| --- | --- | --- | --- | --- |
| `simple` | Direct global loads | Low | No reuse | Baseline |
| `global_mem` | Warp-friendly indexing | Low–Medium | Coalesced loads | 1–2× |
| `blocktile_1D` | Shared memory + row blocking | Medium | Tiles of A & B reused across 64 threads | ~10× |
| `blocktile_2D` | 2D register tiles + larger shared buffers | High | Balanced reuse of A and B | 30×+ |
| `sgemmVectorize` | Vectorized loads/stores + register blocking | High | 128-bit transactions, on-the-fly transpose | 60×+ |
| cuBLAS | Highly tuned (tensor cores) | Peak | Uses HMMA/Tensor Cores internally | 70×+ |

Being able to narrate the evolution—global memory → shared memory → register tiling → vectorization—shows mastery of GEMM optimization patterns.