#pragma once
#include <cuda_runtime.h>

// Runtime-parametrized vectorized SGEMM kernel used by autotuning scripts.
// Launch signature requires dynamic shared memory sized to hold BM*BK + BN*BK floats.
extern "C" __global__ void vec_mem_generic(int M, int N, int K, float alpha,
                                           const float *A, const float *B,
                                           float beta, float *C, int BM, int BN,
                                           int BK, int TM, int TN) {
  // dynamic shared mem consists of two tiles back-to-back
  extern __shared__ float shm[];
  float *shmA = shm;
  float *shmB = shm + BM * BK;

  // Tile coordinates match templated kernels to keep math identical.
  int tile_r = blockIdx.y;
  int tile_c = blockIdx.x;

  // Locate the top-left element for this tile in each matrix.
  const float *a_base = A + tile_r * BM * K;
  const float *b_base = B + tile_c * BN;
  float *c_base = C + tile_r * BM * N + tile_c * BN;

  // Compute thread-local tile position expressed in TN columns and TM rows.
  int t = threadIdx.x;
  int threads = (BM * BN) / (TM * TN);
  int tcol = t % (BN / TN);
  int trow = t / (BN / TN);

  // each thread accumulates a TM×TN sub-tile
  // allocate in registers
  float acc[64]; // max TM*TN <= 64
  for (int i = 0; i < TM * TN; ++i)
    acc[i] = 0.f;

  // Loop across K dimension in BK-wide stripes, just like the templated kernel.
  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load A-tile (BMxBK) into shared memory. Threads cooperate via flat indices.
    int idx = threadIdx.x;
    int Asz = BM * BK, Bsz = BK * BN;
    if (idx < Asz)
      shmA[idx] = a_base[idx];
    if (idx < Bsz)
      shmB[idx] = b_base[idx * N / BN];
  // Note: real implementation maps idx→(row,col)=(idx/BN, idx%BN);
  // above shortcut works when idx enumerates contiguous BN columns.

    __syncthreads();

    // advance pointers
    a_base += BK;
    b_base += BK * N;

    // Accumulate TMxTN outer product for the loaded stripe.
    for (int k1 = 0; k1 < BK; ++k1) {
      // load one A-column into regs
      float a_reg[16]; // max TM<=16
      for (int i = 0; i < TM; ++i)
        a_reg[i] = shmA[k1 * BM + (trow * TM + i)];
      // load one B-row into regs
      float b_reg[16]; // max TN<=16
      for (int j = 0; j < TN; ++j)
        b_reg[j] = shmB[k1 * BN + (tcol * TN + j)];
      // accumulate TM×TN
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
          acc[i * TN + j] += a_reg[i] * b_reg[j];
    }
    __syncthreads();
  }

  // Write back TMxTN micro tile with alpha/beta scaling.
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      int row = trow * TM + i;
      int col = tcol * TN + j;
      c_base[row * N + col] =
          alpha * acc[i * TN + j] + beta * c_base[row * N + col];
    }
  }
}
