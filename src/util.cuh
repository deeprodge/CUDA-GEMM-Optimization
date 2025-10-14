#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <stdlib.h>
#include <sys/time.h>
#include <unistd.h>

void cudaCheck(cudaError_t error, const char *file,
               int line); // runtime error guard that prints file/line
void CudaDeviceInfo();     // dump active GPU capabilities to stdout

void range_init_matrix(float *mat, int N);               // fill buffer with 0..N-1
void randomize_matrix(float *mat, int N);                // random +/- values for stress testing
void zero_init_matrix(float *mat, int N);                // zero buffer
void copy_matrix(const float *src, float *dest, int N);  // host-side memcpy helper
void print_matrix(const float *A, int M, int N, std::ofstream &fs); // pretty-print small matrices
bool verify_matrix(float *mat1, float *mat2, int N);     // compare outputs with tolerance
