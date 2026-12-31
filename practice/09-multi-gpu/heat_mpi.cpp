// heat_mpi.cpp - the heat solver of folder 02 on several GPUs, one MPI process per GPU.
// Usage: mpirun -np 4 ./heat_mpi_cpu [cells per side = 1024] [steps = 400] [gpu_aware = 0]
//
// The square is cut into horizontal strips. Each strip keeps one extra row per neighbour, the halo.
// Order of work in every step:
//   1. compute the first and the last row of the strip
//   2. start the kernel for all other rows; it does not need the halo
//   3. exchange the two rows while that kernel runs
// gpu_aware = 1 hands GPU addresses straight to MPI. Only an MPI library built for it can take them.
#include "gpu.h"
#include <cmath>
#include <mpi.h>
#include <vector>

__global__ void rows_kernel(real* out, const real* in, int nx, int first, int count, real r) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x + 1, j = blockIdx.y * blockDim.y + threadIdx.y + first;
  if (i >= nx - 1 || j >= first + count) return;
  const size_t c = (size_t)j * nx + i;
  out[c] = (1 - 4 * r) * in[c] + r * (in[c - 1] + in[c + 1] + in[c - nx] + in[c + nx]);
}
void rows(real* out, const real* in, int nx, int first, int count, real r) {
  if (count <= 0) return;
  const dim3 block(32, count < 8 ? 1 : 8);
  LAUNCH(rows_kernel, dim3(blocks_for(nx - 2, block.x), blocks_for(count, block.y)), block, out, in, nx, first, count, r);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int me, all; MPI_Comm_rank(MPI_COMM_WORLD, &me); MPI_Comm_size(MPI_COMM_WORLD, &all);
  int gpus = 0; GPU_CHECK(cudaGetDeviceCount(&gpus)); GPU_CHECK(cudaSetDevice(me % gpus));       // one GPU per process on a node
  const int cells = arg(argc, argv, 1, 1024), steps = arg(argc, argv, 2, 400), aware = arg(argc, argv, 3, 0), nx = cells + 1;
  const int inner = cells - 1, mine = inner / all + (me < inner % all), before = me * (inner / all) + std::min(me, inner % all);
  const int up = me + 1 < all ? me + 1 : MPI_PROC_NULL, down = me ? me - 1 : MPI_PROC_NULL;      // no partner at the ends
  const double pi = std::acos(-1.0), h = 1.0 / cells, r = 0.2;
  const size_t n = (size_t)(mine + 2) * nx;                                                      // rows 0 and mine + 1 are halo or wall
  std::vector<real> start(n, 0), end(n);
  for (int j = 0; j < mine + 2; ++j) for (int i = 1; i < nx - 1; ++i) start[(size_t)j * nx + i] = real(std::sin(pi * i * h) * std::sin(pi * (before + j) * h));
  real *u = gpu_alloc<real>(n), *v = gpu_alloc<real>(n); to_gpu(u, start.data(), n); to_gpu(v, start.data(), n);
  std::vector<real> stage(4 * (size_t)nx);                                                       // rows on their way through host memory
  const MPI_Datatype type = sizeof(real) == 8 ? MPI_DOUBLE : MPI_FLOAT;

  double wait = 0; MPI_Barrier(MPI_COMM_WORLD); const double t0 = gpu_now();
  for (int s = 0; s < steps; ++s) {
    rows(v, u, nx, 1, 1, real(r)); if (mine > 1) rows(v, u, nx, mine, 1, real(r));
    GPU_CHECK(cudaDeviceSynchronize());                                                          // the two rows must be finished before they leave
    real *low = v + nx, *high = v + (size_t)mine * nx, *below = v, *above = v + (size_t)(mine + 1) * nx;
    real *sl = low, *sh = high, *rl = below, *rh = above;
    if (!aware) { sl = &stage[0]; sh = &stage[nx]; rl = &stage[2 * (size_t)nx]; rh = &stage[3 * (size_t)nx]; from_gpu(sl, low, nx); from_gpu(sh, high, nx); }
    rows(v, u, nx, 2, mine - 2, real(r));                                                        // runs while the messages travel
    const double t = now();
    MPI_Request q[4];
    MPI_Irecv(rl, nx, type, down, 0, MPI_COMM_WORLD, q); MPI_Irecv(rh, nx, type, up, 1, MPI_COMM_WORLD, q + 1);
    MPI_Isend(sh, nx, type, up, 0, MPI_COMM_WORLD, q + 2); MPI_Isend(sl, nx, type, down, 1, MPI_COMM_WORLD, q + 3);
    MPI_Waitall(4, q, MPI_STATUSES_IGNORE);
    if (!aware) { if (down != MPI_PROC_NULL) to_gpu(below, rl, nx); if (up != MPI_PROC_NULL) to_gpu(above, rh, nx); }
    wait += now() - t; std::swap(u, v);
  }
  double time = gpu_now() - t0, slowest; MPI_Reduce(&time, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  from_gpu(end.data(), u, n);
  const double decay = std::pow(1 - 8 * r * std::pow(std::sin(pi * h / 2), 2), steps); double error = 0, worst;
  for (int j = 1; j <= mine; ++j) for (int i = 0; i < nx; ++i) error = std::fmax(error, std::fabs(end[(size_t)j * nx + i] - decay * start[(size_t)j * nx + i]));
  MPI_Allreduce(&error, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (!me) {
    std::printf("%d processes, %d x %d cells, %d steps, halo of %.1f kB per message\nGPU path: %s\n", all, cells, cells, steps, nx * sizeof(real) / 1e3, GPU_NAME);
    if (GPU_IS_REAL) std::printf("%.1f million cells/s, %.0f %% of the time in the exchange\n", 1e-6 * inner * inner * steps / slowest, 100 * wait / time);
    std::printf("largest error %.1e\n", worst);
  }
  gpu_free(u); gpu_free(v); MPI_Finalize();
  return worst > (sizeof(real) == 8 ? 1e-11 : 1e-3);
}
