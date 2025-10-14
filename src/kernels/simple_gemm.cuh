#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

__global__ void simple(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
  // Derive global row/column this thread is responsible for.
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  // Guard against partial tiles at matrix edges.
  if (x < M && y < N) {
    float tmp = 0.0;
    // Perform dot product of A row and B column directly from global memory.
    for (int i = 0; i < K; ++i) {
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}
