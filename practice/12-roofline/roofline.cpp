// roofline.cpp - measure your own roofline: speed against operations per byte.
// Usage: ./roofline_cpu [n = 40000000]
//
// The loop reads one number, does K multiply-adds with it and writes it back. Small K: the memory is the
// limit. Large K: the arithmetic units are. The bend between the two is the machine balance.
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <vector>
#define HD __host__ __device__

template <int K> HD inline real work(real v) { 
  #pragma GCC unroll 128
  for (int k = 0; k < K; ++k) v = v * real(0.999) + real(0.001);
  return v; }
template <int K> __global__ void kernel(real* x, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = work<K>(x[i]); }
// The CPU version works on 64 numbers at a time. A single chain v = v * a + b makes every step wait for the
// one before; 64 chains side by side keep the vector units busy. A GPU gets the same effect from its many threads.
template <int K> void cpu_loop(real* x, size_t n) {
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n / 64; ++i) {
    real v[64]; real* p = x + 64 * i;
    for (int j = 0; j < 64; ++j) v[j] = p[j];
    for (int k = 0; k < K; ++k)
      #pragma omp simd
      for (int j = 0; j < 64; ++j) v[j] = v[j] * real(0.999) + real(0.001);
    for (int j = 0; j < 64; ++j) p[j] = v[j];
  }
}
template <int K> bool point(std::vector<real>& x, real* X) {
  const size_t n = x.size(); auto best = [](auto clock, auto f) { double t = 1e9; f(); for (int r = 0; r < 5; ++r) { const double t0 = clock(); f(); t = std::min(t, clock() - t0); } return t; };
  std::fill(x.begin(), x.end(), real(0.5)); to_gpu(X, x.data(), n);
  const double c = best(now, [&] { cpu_loop<K>(x.data(), n); }), flops = 2.0 * K * n, bytes = 2.0 * n * sizeof(real);
  std::printf("%6d %12.3f %12.1f %12.1f", K, flops / bytes, 1e-9 * flops / c, 1e-9 * bytes / c);
  const size_t m = GPU_IS_REAL ? n : n / 100;                    // the emulation only checks a small part
  const double g = best(gpu_now, [&] { LAUNCH(kernel<K>, blocks_for(m, 256), 256, X, m); });
  if (GPU_IS_REAL) std::printf(" %12.1f %12.1f", 1e-9 * flops / g, 1e-9 * bytes / g);
  std::printf("\n");
  std::vector<real> y(n); from_gpu(y.data(), X, n);              // both sides have now applied the loop six times
  return std::fabs(y[m / 2] - x[m / 2]) < 1e-5;
}
int main(int argc, char** argv) {
  const size_t n = arg(argc, argv, 1, 40000000) / 64 * 64; std::vector<real> x(n, real(0.5)); real* X = gpu_alloc<real>(n);
  std::printf("%zu numbers of %zu bytes\nGPU path: %s\n     K   flops/byte  CPU Gflop/s     CPU GB/s%s\n", n, sizeof(real), GPU_NAME, GPU_IS_REAL ? "  GPU Gflop/s     GPU GB/s" : "");
  bool ok = point<1>(x, X); ok &= point<2>(x, X); ok &= point<4>(x, X); ok &= point<8>(x, X); ok &= point<16>(x, X); ok &= point<32>(x, X); ok &= point<64>(x, X); ok &= point<128>(x, X);
  gpu_free(X); return !ok;
}
