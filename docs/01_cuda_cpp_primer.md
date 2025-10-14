# CUDA & Modern C++ Primer (Python-Friendly)

You normally reason about GPUs through Python and high-level libraries (NumPy, PyTorch, JAX). This project exposes the same ideas but in CUDA C++. Use the mappings below to translate every unfamiliar construct into the Python mental model you already have.

## 0. How CUDA C++ Relates to Python
- A `.cu` file is the C++ equivalent of a Python module that bundles host logic and GPU kernels. Think of it like a PyTorch custom operator implemented in C++/CUDA.
- Kernels marked `__global__` behave like Numba/Triton kernels: you launch them with explicit grid/block sizes instead of calling a high-level `C = A @ B`.
- Manual memory management replaces Python’s garbage-collected tensors. You call `cudaMalloc` (allocate), `cudaMemcpy` (copy), and `cudaFree` (release).
- Math stays the same—matrix multiply is still `C = A × B`—but you explicitly orchestrate how threads cooperate to compute it.

## 1. File Types and Structure
| File | Role | Python Analogy |
| --- | --- | --- |
| `gemm.cu` | Parses CLI args, allocates matrices, times kernels, validates outputs. | `main.py` driving experiments. |
| `src/runner.cu` | Switch statement that chooses which kernel to launch and configures grid/block sizes. | Dispatcher that calls the right PyTorch/Triton kernel. |
| `src/kernels/*.cuh` | Header-only CUDA kernels (templated) included by `runner.cu`. | Utility modules of GPU kernels imported into a driver script. |
| `src/util.cu/.cuh` | Host helpers for random init, matrix printing, correctness checks. | `utils.py`. |
| `CMakeLists.txt` | Build recipe for `nvcc`. | `setup.py` or `pyproject.toml` for compiling CUDA extensions. |

Headers (`.cuh`) are included by `.cu` files so template code is visible at compile time. There is no exact Python equivalent; mentally treat inclusion like copying the file content into the `.cu` translation unit.

## 2. CUDA Compilation Model
- `nvcc` splits each `.cu` file into host and device parts, compiles them, then links everything into the `gemm` executable.
- Function qualifiers specify where code runs:
  - `__global__` → GPU kernel callable from CPU code (`simple`, `blocktile_2D`, etc.).
  - `__device__` → GPU helper callable only by other GPU code (not used here).
  - `__host__` → plain C++ function (default).
- Launch syntax mirrors Numba:
```cuda
dim3 gridDim(DIV(N, 128), DIV(M, 128));
dim3 blockDim((128 * 128) / (8 * 8));
blocktile_2D<128, 128, 8, 8, 8><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```
Compare to `blocktile_2D[gridDim, blockDim](...)` in CUDA-Python.

## 3. Thread Hierarchy & Indexing (Python Mapping)
- CUDA exposes per-thread coordinates via built-ins:
  - `threadIdx` (thread index inside block)
  - `blockIdx` (which block inside grid)
  - `blockDim`, `gridDim` (dimensions of each block/grid)
- Treat these like Python loops that were flattened and distributed: every thread knows which row/column it owns.

```cuda
const uint row = blockIdx.y * blockDim.y + threadIdx.y;
const uint col = blockIdx.x * blockDim.x + threadIdx.x;
```

Equivalent Python pseudo-code:
```python
row = block_y * block_dim_y + thread_y
col = block_x * block_dim_x + thread_x
```

When blocks are 1D (all threads in `threadIdx.x`), use integer division like Python’s `divmod`:
```cuda
const int linear = threadIdx.x;
const int row = linear / BLOCKSIZE;
const int col = linear % BLOCKSIZE;
```

## 4. Memory Spaces Explained
| CUDA Space | Scope | Typical Syntax | Python Analogy |
| --- | --- | --- | --- |
| Global | Entire kernel launch | `float *A` | GPU tensor storage backing `torch.Tensor` |
| Shared | One thread block | `__shared__ float smA[BM * BK];` | Manually managed scratchpad (conceptually like `torch.cuda.shared_memory`) |
| Registers | One thread | `float reg[TM];` | Local scalar variables |
| Constant | GPU-wide read-only (unused) | `__constant__` | Torch constant buffers |

`__syncthreads()` is a block-wide barrier ensuring all threads have filled shared memory before any start consuming it—analogous to calling `torch.cuda.synchronize()` but limited to the block.

## 5. Essential C++ Syntax (Translated)
- `#include <cuda_runtime.h>` behaves like `import`, but at compile time.
- Namespaces: `std::vector<int>` reads “vector from the standard library”.
- Pointers: `float *A` works like `A`’s `.data_ptr()` in PyTorch; `A[i]` dereferences the ith element.
- Templates: `template <const int BM>` generates specialized versions of functions. Imagine writing a Python factory that returns a GEMM function hard-coded for a particular tile size.
- `const` qualifiers prevent accidental writes; treat them like read-only tensor views.
- Range-based for-loops—`for (int size : SIZE)`—map directly to `for size in SIZE:`.

## 6. Host Workflow vs Python
1. Allocate CPU buffers with `malloc` and GPU buffers with `cudaMalloc` (Python: `np.empty`, `torch.empty`).
2. Fill host matrices (`randomize_matrix`) and copy to device with `cudaMemcpy` (Python: `torch.from_numpy(arr).cuda()`).
3. Launch kernels via `run_kernel(...)` in `runner.cu`, which chooses tile sizes and instantiates templates.
4. Record timings using CUDA events (`cudaEvent_t`)—same objects PyTorch exposes in `torch.cuda.Event`.
5. Validate outputs by copying device buffers back and comparing with cuBLAS (Python: `torch.allclose`).
6. Free memory and destroy handles manually.

## 7. CUDA Theory You Already Know from Python
- **Memory coalescing:** contiguous access by threads equals `tensor.contiguous()` in PyTorch—vital for bandwidth.
- **Latency hiding:** launch many warps so the scheduler always has work while others wait on memory.
- **Shared memory tiling:** manually caching submatrices (like slicing `A[i:i+tile, :]` in NumPy) but placed in SRAM for reuse.
- **Arithmetic intensity & roofline:** same metrics you plotted in Nsight; here you manipulate them through tile sizes, register blocking, and vectorized loads.

## 8. Error Handling & Assertions
- `cudaCheck(...)` is a macro that aborts if any CUDA runtime call fails—treat it like wrapping every PyTorch CUDA API in a `try/except` that prints file and line number.
- `assert(...)` inside kernels (effective when compiled with `-G`) catches configuration mistakes such as oversized tile shapes.

## 9. Templates in Practice
GEMM kernels expose tiling as template parameters, for example:
```cuda
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void blocktile_2D(...)
```
`runner.cu` instantiates them with concrete values (e.g., `<128, 128, 8, 8, 8>`). The compiler unrolls loops, sizes shared memory, and emits optimized machine code—same goal as CUTLASS, but implemented manually.

## 10. Quick Translation Table
| Python Concept | CUDA Term | Where to Find It |
| --- | --- | --- |
| `torch.matmul(A, B)` | `cublasGemmEx` baseline | `run_cublas` in `src/runner.cu` |
| `torch.cuda.Event` | `cudaEvent_t` | Timing in `gemm.cu` |
| `for size in sizes:` | `for (int size : SIZE)` | Matrix-size sweep in `gemm.cu` |
| `tensor.data_ptr()` | `float *A` | Kernel parameters |
| `divmod(idx, tile)` | `row = idx / tile`, `col = idx % tile` | `global_mem` and tiling kernels |
| `torch.cuda.set_device` | `cudaSetDevice` | Device selection in `gemm.cu` |

Use this table as a Rosetta Stone while reading the rest of the docs. Once you can translate each CUDA construct to a familiar Python equivalent, the optimization strategies behind memory coalescing, block tiling, and vectorized loads become much easier to reason about and explain.
