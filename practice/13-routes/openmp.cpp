// Route: OpenMP offloading. Directives on ordinary C++.
// CPU only:  g++ -O3 -fopenmp openmp.cpp        GPU:  clang++ -O3 -fopenmp --offload-arch=native openmp.cpp   or   nvc++ -O3 -mp=gpu openmp.cpp
#include "check.h"
#include <omp.h>
int main(int argc, char** argv) {
  Heat H(argc, argv); const int nx = H.nx, steps = H.steps; const double r = H.r; const size_t n = H.start.size();
  std::vector<double> A = H.start, B = H.start; double *u = A.data(), *v = B.data(); int on_host = 1;
  #pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();
  const double t0 = now();
  #pragma omp target data map(tofrom : u[0 : n]) map(to : v[0 : n])       // one copy in, one copy out, none in between
  for (int s = 0; s < steps; ++s) {
    const double* in = s % 2 ? v : u; double* out = s % 2 ? u : v;
    #pragma omp target teams distribute parallel for collapse(2)
    for (int j = 1; j < nx - 1; ++j) for (int i = 1; i < nx - 1; ++i) {
      const size_t c = (size_t)j * nx + i;
      out[c] = (1 - 4 * r) * in[c] + r * (in[c - 1] + in[c + 1] + in[c - nx] + in[c + nx]);
    }
  }
  if (steps % 2) { std::printf("use an even number of steps\n"); return 1; }
  return H.report(on_host ? "OpenMP target, ran on the CPU" : "OpenMP target, ran on a GPU", u, now() - t0);
}
