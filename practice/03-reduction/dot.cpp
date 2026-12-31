// dot.cpp - a dot product three ways: a race, atomics, and a proper reduction.
// Usage: ./dot_cpu [n = 1000000]
#include "gpu.h"
#include <cmath>
#include <vector>

constexpr unsigned BLOCK = 256;

// WRONG on purpose: two threads read the same old total, and one contribution is lost.
__global__ void dot_race(const real* x, const real* y, size_t n, double* total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) *total = *total + (double)x[i] * y[i];
}
// Correct but slow: every thread queues up for the same address.
__global__ void dot_atomic(const real* x, const real* y, size_t n, double* total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(total, (double)x[i] * y[i]);
}
// Correct and fast: a tree inside each block in shared memory, then one atomic per block.
__global__ void dot_tree(const real* x, const real* y, size_t n, double* total) {
  __shared__ double part[BLOCK];
  const unsigned t = threadIdx.x;
  double mine = 0;
  for (size_t i = (size_t)blockIdx.x * BLOCK + t; i < n; i += (size_t)gridDim.x * BLOCK) mine += (double)x[i] * y[i];
  part[t] = mine;
  __syncthreads();                                   // nobody reads before everybody has written
  for (unsigned half = BLOCK / 2; half > 0; half /= 2) {
    if (t < half) part[t] += part[t + half];
    __syncthreads();
  }
  if (t == 0) atomicAdd(total, part[0]);
}

int main(int argc, char** argv) {
  const size_t n = arg(argc, argv, 1, 1000000);
  std::vector<real> x(n), y(n);
  for (size_t i = 0; i < n; ++i) { x[i] = real(1.0 / (i + 1)); y[i] = 1; }     // the harmonic sum: easy to check, hard to add up
  // Reference: smallest terms first, with Kahan's correction.
  double ref = 0, lost = 0;
  for (size_t i = n; i-- > 0;) { double add = (double)x[i] * y[i] - lost, sum = ref + add; lost = (sum - ref) - add; ref = sum; }

  std::printf("n = %zu, %zu-byte numbers\nGPU path: %s\nreference %.15f\n", n, sizeof(real), GPU_NAME, ref);
  float naive = 0;
  for (size_t i = 0; i < n; ++i) naive += float(x[i]) * float(y[i]);
  std::printf("%-26s %.15f   error %8.1e\n", "CPU, plain float sum", (double)naive, naive - ref);
  double sum = 0, t0 = now();
  #pragma omp parallel for simd reduction(+ : sum) schedule(static)
  for (size_t i = 0; i < n; ++i) sum += (double)x[i] * y[i];
  std::printf("%-26s %.15f   error %8.1e   %8.3f ms\n", "CPU, OpenMP reduction", sum, sum - ref, 1e3 * (now() - t0));

  real *X = gpu_alloc<real>(n), *Y = gpu_alloc<real>(n);
  double* T = gpu_alloc<double>(1);
  to_gpu(X, x.data(), n); to_gpu(Y, y.data(), n);
  double answer = 0;
  auto measure = [&](const char* name, auto launch) {
    GPU_CHECK(cudaMemset(T, 0, sizeof(double)));
    const double t = gpu_now(); launch(); const double dt = gpu_now() - t;
    from_gpu(&answer, T, 1);
    std::printf("%-26s %.15f   error %8.1e", name, answer, answer - ref);
    if (GPU_IS_REAL) std::printf("   %8.3f ms", 1e3 * dt);
    std::printf("\n");
  };
  measure("GPU, race (wrong)", [&] { LAUNCH(dot_race, blocks_for(n, BLOCK), BLOCK, X, Y, n, T); });
  measure("GPU, one atomic each", [&] { LAUNCH(dot_atomic, blocks_for(n, BLOCK), BLOCK, X, Y, n, T); });
  measure("GPU, tree in shared memory", [&] { LAUNCH_BARRIER(dot_tree, 64, BLOCK, X, Y, n, T); });
  gpu_free(X); gpu_free(Y); gpu_free(T);
  return std::fabs(answer - ref) > 1e-10 * std::fabs(ref);
}
