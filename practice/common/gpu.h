// gpu.h - one source file, three ways to build it.
//
//   NVIDIA GPU   nvcc -x cu       real CUDA
//   AMD GPU      hipcc            the same calls, renamed to HIP
//   no GPU       g++ or clang++   the kernels run on the CPU, one GPU thread after another
//
// The third way checks the logic of a kernel on any computer. It says nothing about GPU speed.
//
// CUDA starts a kernel with   kernel<<<grid, block>>>(arguments);
// These files write           LAUNCH(kernel, grid, block, arguments);
// which becomes exactly that line under nvcc and hipcc.
// Use LAUNCH_BARRIER when the kernel calls __syncthreads(). On a GPU both macros are the same.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) && !defined(__HIP__)
  #include <cuda_runtime.h>
  #define GPU_NAME "CUDA"
  #define GPU_IS_REAL 1
#elif defined(__HIP__) || defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define GPU_NAME "HIP"
  #define GPU_IS_REAL 1
  #define cudaSuccess             hipSuccess
  #define cudaError_t             hipError_t
  #define cudaGetErrorString      hipGetErrorString
  #define cudaMalloc              hipMalloc
  #define cudaMallocHost          hipMallocHost
  #define cudaFree                hipFree
  #define cudaFreeHost            hipFreeHost
  #define cudaMemcpy              hipMemcpy
  #define cudaMemset              hipMemset
  #define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
  #define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
  #define cudaDeviceSynchronize   hipDeviceSynchronize
  #define cudaGetDeviceCount      hipGetDeviceCount
  #define cudaSetDevice           hipSetDevice
#else
  #include "gpu_on_cpu.h"
  #define GPU_NAME "GPU code emulated on the CPU (checks the logic, not the speed)"
  #define GPU_IS_REAL 0
#endif

#if GPU_IS_REAL
  #define LAUNCH(kernel, grid, block, ...)         kernel<<<grid, block>>>(__VA_ARGS__)
  #define LAUNCH_BARRIER(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif

// Stop at the first failed GPU call instead of computing with garbage.
#define GPU_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// Precision of the whole program: build with -DPRECISION=float or -DPRECISION=double.
#ifndef PRECISION
#define PRECISION double
#endif
using real = PRECISION;

template <class T> T* gpu_alloc(size_t n) { T* p = nullptr; GPU_CHECK(cudaMalloc((void**)&p, n * sizeof(T))); return p; }
template <class T> void to_gpu(T* dst, const T* src, size_t n)   { GPU_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> void from_gpu(T* dst, const T* src, size_t n) { GPU_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost)); }
template <class T> void gpu_free(T* p) { GPU_CHECK(cudaFree((void*)p)); }

// Kernel launches return at once. Wait for the GPU before reading the clock.
inline double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
inline double gpu_now() { GPU_CHECK(cudaDeviceSynchronize()); return now(); }

inline int arg(int argc, char** argv, int i, int fallback) { return argc > i ? std::atoi(argv[i]) : fallback; }
inline unsigned blocks_for(size_t n, unsigned block) { return (unsigned)((n + block - 1) / block); }
