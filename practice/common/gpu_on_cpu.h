// gpu_on_cpu.h - runs CUDA-style kernels on the CPU so that their logic can be checked without a GPU.
//
// Blocks are shared among the CPU cores. Inside a block the GPU threads run one after another.
// When a kernel calls __syncthreads(), every thread needs its own stack so that it can stop half-way:
// LAUNCH_BARRIER gives it one (a "fiber") and switches between them at each barrier.
#pragma once
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>
#include <ucontext.h>

#define __global__
#define __device__
#define __host__
#define __shared__ static thread_local

struct uint3 { unsigned x, y, z; };
struct dim3 { unsigned x, y, z; dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {} };

inline thread_local uint3 threadIdx, blockIdx;
inline thread_local dim3 blockDim, gridDim;

namespace emu {
constexpr size_t STACK = 64 * 1024;
struct Fibers { ucontext_t home; std::vector<ucontext_t> ctx; std::vector<char> stack; std::vector<char> done; std::function<void()> body; unsigned now = 0; };
inline thread_local Fibers* fibers = nullptr;

inline void place(unsigned t, dim3 b) { threadIdx = {t % b.x, (t / b.x) % b.y, t / (b.x * b.y)}; }
inline void entry() { fibers->body(); fibers->done[fibers->now] = 1; swapcontext(&fibers->ctx[fibers->now], &fibers->home); }

template <class F> void block_plain(dim3 b, F&& body) {
  for (unsigned t = 0; t < b.x * b.y * b.z; ++t) { place(t, b); body(); }
}
template <class F> void block_with_barriers(dim3 b, F&& body) {
  const unsigned n = b.x * b.y * b.z;
  static thread_local Fibers f;
  if (f.ctx.size() < n) { f.ctx.resize(n); f.stack.resize(n * STACK); }
  f.done.assign(n, 0); f.body = body; fibers = &f;
  for (unsigned t = 0; t < n; ++t) {
    getcontext(&f.ctx[t]);
    f.ctx[t].uc_stack.ss_sp = &f.stack[t * STACK]; f.ctx[t].uc_stack.ss_size = STACK; f.ctx[t].uc_link = nullptr;
    makecontext(&f.ctx[t], (void (*)())entry, 0);
  }
  for (bool busy = true; busy;) {           // one sweep = every thread runs to its next barrier
    busy = false;
    for (unsigned t = 0; t < n; ++t) if (!f.done[t]) { f.now = t; place(t, b); swapcontext(&f.home, &f.ctx[t]); busy |= !f.done[t]; }
  }
  fibers = nullptr;
}
template <class F> void run(dim3 g, dim3 b, bool barriers, F body) {
  #pragma omp parallel
  {
    gridDim = g; blockDim = b;
    #pragma omp for schedule(static)
    for (long i = 0; i < (long)g.x * g.y * g.z; ++i) {
      blockIdx = {unsigned(i % g.x), unsigned(i / g.x % g.y), unsigned(i / ((long)g.x * g.y))};
      if (barriers) block_with_barriers(b, body); else block_plain(b, body);
    }
  }
}
}  // namespace emu

inline void __syncthreads() {
  if (!emu::fibers) { std::fprintf(stderr, "This kernel uses __syncthreads(): start it with LAUNCH_BARRIER.\n"); std::exit(1); }
  swapcontext(&emu::fibers->ctx[emu::fibers->now], &emu::fibers->home);
}
template <class T> T atomicAdd(T* p, T v) {
  T old, wish; __atomic_load(p, &old, __ATOMIC_RELAXED);
  do { wish = old + v; } while (!__atomic_compare_exchange(p, &old, &wish, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  return old;
}

#define LAUNCH(kernel, grid, block, ...)         emu::run(grid, block, false, [=] { kernel(__VA_ARGS__); })
#define LAUNCH_BARRIER(kernel, grid, block, ...) emu::run(grid, block, true,  [=] { kernel(__VA_ARGS__); })

using cudaError_t = int;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
inline const char* cudaGetErrorString(int) { return "out of memory"; }
inline int cudaMalloc(void** p, size_t n) { *p = std::aligned_alloc(256, (n + 255) / 256 * 256); return *p ? 0 : 1; }
inline int cudaMallocHost(void** p, size_t n) { return cudaMalloc(p, n); }
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaFreeHost(void* p) { std::free(p); return 0; }
inline int cudaMemcpy(void* d, const void* s, size_t n, int) { std::memcpy(d, s, n); return 0; }
inline int cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return 0; }
inline int cudaDeviceSynchronize() { return 0; }
inline int cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline int cudaSetDevice(int) { return 0; }
