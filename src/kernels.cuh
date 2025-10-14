#pragma once

#include "kernels/simple_gemm.cuh"        // naive baseline kernel
#include "kernels/global_mem.cuh"         // coalesced global-memory version
#include "kernels/1D_blocktiling.cuh"     // shared-memory tiling with 1D thread layout
#include "kernels/2D_blocktiling.cuh"     // 2D register blocking + shared memory
#include "kernels/vectorized_mem.cuh"     // float4 vectorized tile kernel
