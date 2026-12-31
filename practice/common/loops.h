// loops.h - write the body of a loop once, run it on the CPU or on the GPU.
// This is the idea behind Kokkos, RAJA and mfem::forall in forty lines.
// A body is a small struct with   __host__ __device__ void operator()(int i, int j, int k) const
#pragma once
#include "gpu.h"

enum class Where { cpu, gpu };

template <class F> __global__ void each_kernel(F body, int nx, int ny, int nz) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y, k = blockIdx.z * blockDim.z + threadIdx.z;
  if (i < nx && j < ny && k < nz) body(i, j, k);
}
template <class F> void each(Where w, int nx, int ny, int nz, F body) {
  if (w == Where::gpu) {
    const dim3 block(nx > 64 ? 64 : 32, ny > 1 ? 4 : 1, 1), grid(blocks_for(nx, block.x), blocks_for(ny, block.y), nz);
    LAUNCH(each_kernel<F>, grid, block, body, nx, ny, nz);
  } else {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j)
      #pragma omp simd
      for (int i = 0; i < nx; ++i) body(i, j, k);
  }
}

// Dot product. The sum is always kept in double.
constexpr unsigned DOT_BLOCK = GPU_IS_REAL ? 256 : 32;           // small blocks keep the emulation quick
template <class T> __global__ void dot_kernel(const T* x, const T* y, size_t n, double* total) {
  __shared__ double part[DOT_BLOCK];
  const unsigned t = threadIdx.x;
  double mine = 0;
  for (size_t i = (size_t)blockIdx.x * DOT_BLOCK + t; i < n; i += (size_t)gridDim.x * DOT_BLOCK) mine += (double)x[i] * y[i];
  part[t] = mine;
  __syncthreads();
  for (unsigned half = DOT_BLOCK / 2; half > 0; half /= 2) { if (t < half) part[t] += part[t + half]; __syncthreads(); }
  if (t == 0) atomicAdd(total, part[0]);
}
template <class T> double dot(Where w, const T* x, const T* y, size_t n) {
  double sum = 0;
  if (w == Where::gpu) {
    static double* total = gpu_alloc<double>(1);
    GPU_CHECK(cudaMemset(total, 0, sizeof(double)));
    LAUNCH_BARRIER(dot_kernel<T>, n < 65536 || !GPU_IS_REAL ? 4 : 256, DOT_BLOCK, x, y, n, total);
    from_gpu(&sum, total, 1);                      // this copy also waits for the kernel
  } else {
    #pragma omp parallel for simd reduction(+ : sum) schedule(static)
    for (size_t i = 0; i < n; ++i) sum += (double)x[i] * y[i];
  }
  return sum;
}

// An array that lives on one side.
template <class T> struct Array {
  Where w = Where::cpu; size_t n = 0; T* p = nullptr;
  Array(Where w, size_t n) : w(w), n(n) {
    if (w == Where::gpu) { p = gpu_alloc<T>(n); GPU_CHECK(cudaMemset(p, 0, n * sizeof(T))); }
    else p = (T*)std::calloc(n, sizeof(T));
  }
  Array(Array&& o) noexcept : w(o.w), n(o.n), p(o.p) { o.p = nullptr; }
  Array(const Array&) = delete;
  ~Array() { if (p) { if (w == Where::gpu) gpu_free(p); else std::free(p); } }
  void put(const T* host) { if (w == Where::gpu) to_gpu(p, host, n); else std::memcpy(p, host, n * sizeof(T)); }
  void get(T* host) const { if (w == Where::gpu) from_gpu(host, p, n); else std::memcpy(host, p, n * sizeof(T)); }
};
inline double clock_of(Where w) { return w == Where::gpu ? gpu_now() : now(); }
