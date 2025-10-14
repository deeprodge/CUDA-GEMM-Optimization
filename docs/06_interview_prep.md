# Interview Prep & Implementation Checklist

This section distills the project into explainable sound bites, anticipated questions, and a mental checklist for implementing a GEMM kernel from scratch.

## 1. Core Storyline (use this to frame your project)
1. **Problem:** Baseline SGEMM performance on our target GPU maxed out only with cuBLAS/tensor cores. We wanted to understand the optimization path from naive CUDA to near-cuBLAS throughput.
2. **Approach:** Implement a series of kernels, each adding one optimization (coalescing → shared memory → register tiling → vectorization). Validate every kernel against cuBLAS.
3. **Measurement:** Timed with CUDA events, collected GFLOPS/BW/AI, and profiled with Nsight Compute.
4. **Results:** Best kernel delivered ~19.5 TFLOPS, 65× faster than naive, reaching 73% of cuBLAS on 4096³ matrices.
5. **Your role:** Owned profiling, automation, and worked closely with the teammate who wrote the kernels to iterate on tiling choices using Nsight feedback.

## 2. Likely Technical Questions & Talking Points
- **“Explain how a thread block computes its tile in your best kernel.”**
  - Mention 128×128 tile, 256 threads, each thread owns an 8×8 micro-tile, shared memory staging of A (transposed) and B, `BK=8` loop with register outer products, `float4` loads/stores.
- **“Why vectorize loads?”**
  - Emphasize 128-bit transactions reduce the number of memory instructions and guarantee coalesced accesses when data is aligned; especially important when each thread pulls multiple contiguous floats.
- **“How did you choose tile sizes?”**
  - Start from hardware limits (`sharedMemPerBlock`, 1024 thread cap, register pressure). Autotuner enumerated feasible combinations; Nsight guided selection by checking SM occupancy and shared-mem usage.
- **“How do you ensure correctness?”**
  - cuBLAS reference computation on device, copy back to host, `verify_matrix` with 0.01 tolerance. For mismatches, dump matrices to `matrixValidationFailure.txt` for debugging.
- **“What does memory coalescing mean in your context?”**
  - Threads in the same warp access consecutive addresses so global memory can service them in one transaction. In `global_mem` we remapped thread IDs; in later kernels shared memory keeps accesses sequential even after transposing tiles.
- **“If K is not a multiple of BK, what happens?”**
  - Current kernels assume dimensions are multiples of tile sizes. For production, add bounds checks (`if (k0 + k1 < K)`) or pad matrices.
- **“How would you extend this to tensor cores?”**
  - Use WMMA API or CUTLASS templates to operate on 16×16 fragments in half precision, accumulate in FP32. Reuse the tiling infrastructure to feed tensor core fragments.

## 3. Implementation Checklist (mentally rehearse these steps)
1. **Decide tile sizes** within shared memory and register budgets.
2. **Map grid/block** so each block owns `BM×BN`; ensure `gridDim` covers M and N via ceiling division.
3. **Allocate shared memory** for `BM×BK` slice of A and `BK×BN` slice of B.
4. **Assign loads** so each thread copies unique elements into shared memory (use modulo/division on `threadIdx.x`).
5. **Loop over K** in `BK` steps: load to shared memory, `__syncthreads`, load per-thread registers, accumulate in register tile.
6. **Write back** the register tile to `C` with `alpha`/`beta` scaling; vectorize stores when possible.
7. **Validate** against cuBLAS and profile for SM utilization and memory throughput.

## 4. Flashcards (quick recall)
- **Global vs shared vs registers:** global (large, slow), shared (per-block, 20–228 KiB), registers (per-thread, fastest).
- **Warp size:** 32 threads; ensure per-thread work organizes into warp-aligned chunks.
- **Occupancy levers:** block size, registers per thread, shared memory per block.
- **Arithmetic intensity:** FLOPs / bytes; roofline model uses this to decide if kernel is memory- or compute-bound.
- **CUDA event timing:** GPU-side, accurate to microseconds, unaffected by host scheduling.

## 5. Behavioral / Collaboration Angle
Even if you didn’t write the kernel code, you can frame collaboration:
- “I interpreted Nsight Compute metrics (e.g., low SM utilization indicated memory bottleneck) and proposed trying larger register tiles; my teammate implemented the kernel changes, and we iterated until metrics aligned with the roofline target.”
- “I automated autotuning so we could try ~100 tile combinations overnight, which let us converge on the 128×128 tile size backed by data.”

## 6. Practice Explaining the Pipeline (60-second script)
> We allocate matrices once at the largest size, randomize their contents, and for each target size we first compute the reference result with cuBLAS. Then we launch our custom kernel, synchronize, and compare results. Once validated, we time host-to-device transfers separately from kernel execution via CUDA events and print GFLOPS, bandwidth, and arithmetic intensity. Scripts wrap Nsight Compute to capture SM occupancy and memory throughput, which guided us to increase tile sizes and adopt float4 vectorization. That evolution took us from a naive global-memory kernel to a shared-memory, register-blocked, vectorized implementation that hits ~19.5 TFLOPS—about 73% of cuBLAS on our GPU.

Rehearse this script until it feels natural; it ties together correctness, performance measurement, and optimization outcomes.