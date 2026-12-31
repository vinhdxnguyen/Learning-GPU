// heat.cpp - explicit heat equation u_t = alpha (u_xx + u_yy) on the unit square, u = 0 on the edge.
// Usage: ./heat_cpu [cells per side = 1024] [steps = 400]
//
// Start: u = sin(pi x) sin(pi y). For this start the scheme has an exact answer of its own: every step
// multiplies the whole field by G = 1 - 8 r sin^2(pi h / 2), r = alpha dt / h^2. So the code can be
// checked to rounding error, not only "it looks right".
#include "gpu.h"
#include <cmath>
#include <vector>

#define AT(i, j) ((size_t)(j) * nx + (i))

__global__ void heat_kernel(real* out, const real* in, int nx, int ny, real r) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;      // +1: skip the fixed edge
  const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
  if (i >= nx - 1 || j >= ny - 1) return;
  out[AT(i, j)] = (1 - 4 * r) * in[AT(i, j)] + r * (in[AT(i - 1, j)] + in[AT(i + 1, j)] + in[AT(i, j - 1)] + in[AT(i, j + 1)]);
}

void heat_one_core(real* __restrict out, const real* __restrict in, int nx, int ny, real r) {
  for (int j = 1; j < ny - 1; ++j)
    for (int i = 1; i < nx - 1; ++i)
      out[AT(i, j)] = (1 - 4 * r) * in[AT(i, j)] + r * (in[AT(i - 1, j)] + in[AT(i + 1, j)] + in[AT(i, j - 1)] + in[AT(i, j + 1)]);
}

void heat_all_cores(real* __restrict out, const real* __restrict in, int nx, int ny, real r) {
  #pragma omp parallel for schedule(static)
  for (int j = 1; j < ny - 1; ++j)
    #pragma omp simd
    for (int i = 1; i < nx - 1; ++i)
      out[AT(i, j)] = (1 - 4 * r) * in[AT(i, j)] + r * (in[AT(i - 1, j)] + in[AT(i + 1, j)] + in[AT(i, j - 1)] + in[AT(i, j + 1)]);
}

int main(int argc, char** argv) {
  const int cells = arg(argc, argv, 1, 1024), steps = arg(argc, argv, 2, 400);
  const int nx = cells + 1, ny = cells + 1;
  const size_t n = (size_t)nx * ny;
  const double pi = std::acos(-1.0), h = 1.0 / cells, r = 0.2;  // stable for r <= 1/4
  std::vector<real> start(n, 0), u, v;
  for (int j = 1; j < ny - 1; ++j) for (int i = 1; i < nx - 1; ++i) start[AT(i, j)] = real(std::sin(pi * i * h) * std::sin(pi * j * h));

  const double decay = std::pow(1 - 8 * r * std::pow(std::sin(pi * h / 2), 2), steps);
  auto worst = [&](const std::vector<real>& w) { double e = 0; for (size_t k = 0; k < n; ++k) e = std::fmax(e, std::fabs(w[k] - decay * start[k])); return e; };
  auto report = [&](const char* name, double t, double error) {
    std::printf("%-22s %8.1f ms  %8.1f million cells/s   largest error %.1e\n", name, 1e3 * t, 1e-6 * (nx - 2.0) * (ny - 2.0) * steps / t, error); };

  std::printf("%d x %d cells, %d steps, %zu-byte numbers\nGPU path: %s\n", cells, cells, steps, sizeof(real), GPU_NAME);
  auto run_cpu = [&](const char* name, auto step) {
    u = start; v = start;
    const double t0 = now();
    for (int s = 0; s < steps; ++s) { step(v.data(), u.data(), nx, ny, real(r)); std::swap(u, v); }
    report(name, now() - t0, worst(u));
  };
  run_cpu("CPU, one core", heat_one_core);
  run_cpu("CPU, all cores", heat_all_cores);

  real *U = gpu_alloc<real>(n), *V = gpu_alloc<real>(n);
  const dim3 block(32, 8), grid(blocks_for(nx - 2, block.x), blocks_for(ny - 2, block.y));
  const double t0 = gpu_now();
  to_gpu(U, start.data(), n); to_gpu(V, start.data(), n);
  const double t1 = gpu_now();
  for (int s = 0; s < steps; ++s) { LAUNCH(heat_kernel, grid, block, V, U, nx, ny, real(r)); std::swap(U, V); }
  const double t2 = gpu_now();
  from_gpu(u.data(), U, n);
  const double t3 = gpu_now();
  const double error = worst(u);
  if (GPU_IS_REAL) {
    report("GPU, kernels only", t2 - t1, error);
    report("GPU, copies included", t3 - t0, error);
  } else std::printf("%-22s largest error %.1e\n", "GPU logic check", error);
  gpu_free(U); gpu_free(V);
  return error > (sizeof(real) == 8 ? 1e-11 : 1e-3);
}
