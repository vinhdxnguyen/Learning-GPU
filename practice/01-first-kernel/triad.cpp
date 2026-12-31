// triad.cpp - your first kernel: a[i] = b[i] + s * c[i] on the CPU and on the GPU.
// Usage: ./triad_cpu [n = 20000000] [repeats = 20]
#include "gpu.h"
#include <cmath>
#include <vector>

// ---- GPU version. Every GPU thread runs this function once, with its own index. ----
__global__ void triad_kernel(real* a, const real* b, const real* c, real s, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // which element is mine?
  if (i < n) a[i] = b[i] + s * c[i];                          // the last block may stick out over the end
}

// ---- CPU version: all cores, and SIMD inside each core. ----
void triad_cpu(real* a, const real* b, const real* c, real s, size_t n) {
  #pragma omp parallel for simd schedule(static)
  for (size_t i = 0; i < n; ++i) a[i] = b[i] + s * c[i];
}

int main(int argc, char** argv) {
  const size_t n = arg(argc, argv, 1, 20000000);
  const int repeats = arg(argc, argv, 2, 20);
  const real s = 3;
  std::vector<real> a(n), b(n), c(n), from(n);
  #pragma omp parallel for simd schedule(static)
  for (size_t i = 0; i < n; ++i) { b[i] = real(i % 1000); c[i] = real(0.5) * real(i % 7); }
  const double gb = 3.0 * n * sizeof(real) / 1e9;             // two reads and one write per element

  triad_cpu(a.data(), b.data(), c.data(), s, n);              // warm-up, not timed
  double t0 = now();
  for (int r = 0; r < repeats; ++r) triad_cpu(a.data(), b.data(), c.data(), s, n);
  const double cpu = (now() - t0) / repeats;

  real *A = gpu_alloc<real>(n), *B = gpu_alloc<real>(n), *C = gpu_alloc<real>(n);
  t0 = gpu_now();
  to_gpu(B, b.data(), n); to_gpu(C, c.data(), n);
  const double in = gpu_now() - t0;

  const unsigned block = 256;
  LAUNCH(triad_kernel, blocks_for(n, block), block, A, B, C, s, n);   // warm-up
  t0 = gpu_now();
  for (int r = 0; r < repeats; ++r) LAUNCH(triad_kernel, blocks_for(n, block), block, A, B, C, s, n);
  const double gpu = (gpu_now() - t0) / repeats;

  t0 = gpu_now();
  from_gpu(from.data(), A, n);
  const double out = gpu_now() - t0;

  size_t wrong = 0;
  for (size_t i = 0; i < n; ++i) wrong += from[i] != a[i];

  std::printf("n = %zu, %zu-byte numbers\nGPU path: %s\n", n, sizeof(real), GPU_NAME);
  std::printf("CPU, all cores   %8.3f ms   %7.1f GB/s\n", 1e3 * cpu, gb / cpu);
  if (GPU_IS_REAL) {
    std::printf("GPU, kernel      %8.3f ms   %7.1f GB/s\n", 1e3 * gpu, gb / gpu);
    std::printf("copy in + out    %8.3f ms\n", 1e3 * (in + out));
    std::printf("one kernel with its copies: %.2fx the CPU speed; without copies: %.2fx\n", cpu / (in + gpu + out), cpu / gpu);
  }
  std::printf("elements that differ between CPU and GPU: %zu\n", wrong);
  gpu_free(A); gpu_free(B); gpu_free(C);
  return wrong != 0;
}
