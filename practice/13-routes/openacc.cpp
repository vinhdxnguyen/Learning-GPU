// Route: OpenACC. Directives again, with the compiler taking more of the decisions.
// CPU only:  g++ -O3 -fopenacc openacc.cpp       GPU:  nvc++ -O3 -acc=gpu openacc.cpp
#include "check.h"
int main(int argc, char** argv) {
  Heat H(argc, argv); const int nx = H.nx, steps = H.steps / 2 * 2; const double r = H.r; const size_t n = H.start.size();
  std::vector<double> A = H.start, B = H.start; double *u = A.data(), *v = B.data();
  const double t0 = now();
  #pragma acc data copy(u[0 : n]) copyin(v[0 : n])
  for (int s = 0; s < steps; ++s) {
    const double* in = s % 2 ? v : u; double* out = s % 2 ? u : v;
    #pragma acc parallel loop collapse(2) present(in[0 : n], out[0 : n])
    for (int j = 1; j < nx - 1; ++j) for (int i = 1; i < nx - 1; ++i) {
      const size_t c = (size_t)j * nx + i;
      out[c] = (1 - 4 * r) * in[c] + r * (in[c - 1] + in[c + 1] + in[c - nx] + in[c + nx]);
    }
  }
  return H.report("OpenACC", u, now() - t0);
}
