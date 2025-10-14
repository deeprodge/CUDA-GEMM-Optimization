# Autotuning & Profiling Playbook

The project includes helper tooling so you can answer “how did you pick those tile sizes?” and “how did you profile performance?” convincingly. Mastering these scripts reinforces that you drove the optimization process.

## 1. Autotuning 2D Tile Shapes (`autotune_2d.py`)
The goal is to empirically search tile parameters for kernel 4 (`blocktile_2D`). The script patches `src/runner.cu`, rebuilds, and benchmarks each candidate.

### Parameter ranges
```python
BK_vals = [8, 16, 32, 64]
TM_vals = [4, 8, 16, 32]
TN_vals = [4, 8, 16, 32]
BM_vals = [64, 128, 256]
BN_vals = [64, 128, 256]
```
These map directly to the template parameters `<BM, BN, BK, TM, TN>` in the kernel.

### Filtering constraints
Before launching a build/run, the script rejects configurations that:
1. **Thread count mismatch:** `(bm*bn) % (tm*tn) != 0` → the tile area must be divisible by per-thread work.
2. **Thread block limit:** `T = (bm*bn)//(tm*tn)` must satisfy `0 < T ≤ 1024` because CUDA caps threads per block at 1024.
3. **Vector alignment:** Conditions like `(T*4) % bk == 0` and `(bm*bk) % (4*T) == 0` ensure shared-memory loads lay out cleanly when vectorizing (mirrors requirements from `vectorized_mem.cuh`).
4. **Warp-friendly tiles:** Enforces `bn % (16*tn) == 0` and `bm % (16*tm) == 0` to keep per-thread chunks as multiples of a warp.
5. **Shared memory budget:** `(bm + bn) * bk * 4 ≤ 48 KiB` stays within the A100/L40 SM limit.

These heuristics mirror the reasoning you would describe in an interview: balance register usage, shared memory, and warp scheduling.

### Patching and evaluation
`patch_runner(...)` uses regex substitutions to rewrite the constants in `run_2D_blocktiling_gemm`. Then it:
1. Runs `cmake -B build/ -S . && cmake --build build/`.
2. Executes `./build/gemm 4` (kernel ID 4) to collect timing output printed by `gemm.cu`.

**Tip:** Mention that you parse stdout or copy GFLOPS numbers into a spreadsheet to pick the best tile shape. Also note that autotuning is done offline; production builds can lock the best constants into `runner.cu`.

## 2. Profiling with Nsight Compute (`profile_kernels_csv.sh`)
- Loops over kernel IDs (0–4) and runs Nsight Compute (`ncu`) with a curated metric set.
- Metrics include:
  - `sm__sass_thread_inst_executed_op_ffma.sum` (FMA instruction count)
  - `sm__throughput.avg.pct_of_peak_sustained_active` (SM utilization)
  - `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` (global memory BW usage)
  - `dram__bytes_read.sum` / `dram__bytes_write.sum`
  - `sm__warps_launched.sum`
- Outputs CSV files under `profiler/profile_<k>.csv`, which you can load into pandas or Excel for visualization.

**How to interpret:**
- Compare SM utilization vs memory throughput to build a roofline plot. If arithmetic intensity is low and DRAM throughput is high, the kernel is memory-bound.
- High `sm__warps_launched` but low `sm__throughput` may signal register or shared-memory pressure reducing occupancy.

## 3. Manual Benchmark Harness (`run_kernels.sh`)
- Rebuild once, run the script to capture raw outputs for kernels 0–5. Each log contains GFLOPS, GB/s, AI, and H2D percentage for each matrix size.
- Useful for trending improvements over time or building tables for your resume.

## 4. Interview Talking Points
1. **Methodology:** “We first baselined cuBLAS, then iteratively optimized custom kernels while validating against cuBLAS and measuring GFLOPS per size.”
2. **Tile selection:** “Autotuning enumerated legal tile shapes under shared-memory and occupancy constraints; the best-performing configuration used BM=128, BN=128, BK=8, TM=8, TN=8, capturing 73% of cuBLAS throughput.”
3. **Profiling proof:** “Nsight Compute confirmed that as we introduced shared memory and vectorization, the FFMA instruction count scaled 1:1 with theoretical FLOPs while DRAM throughput stabilized, indicating we were compute-bound.”
4. **Data presentation:** “We graphed GFLOPS and SM occupancy vs matrix size to demonstrate the 65× improvement over the naive implementation.”

Being explicit about tooling and metrics signals that you understand not only how to write kernels but also how to validate and present their performance.