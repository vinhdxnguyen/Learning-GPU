// Route: standard C++17. No directive, no library: a parallel algorithm and a lambda. OpenFOAM v2612 went this way.
// CPU only:  g++ -std=c++17 -O3 stdpar.cpp -ltbb       GPU:  nvc++ -std=c++17 -O3 -stdpar=gpu stdpar.cpp
#include "check.h"
#include <algorithm>
#include <execution>
int main(int argc, char** argv) {
  Heat H(argc, argv); const int nx = H.nx; const double r = H.r;
  std::vector<double> A = H.start, B = H.start;
  std::vector<int> cell; for (int j = 1; j < nx - 1; ++j) for (int i = 1; i < nx - 1; ++i) cell.push_back(j * nx + i);
  double *u = A.data(), *v = B.data(); const double t0 = now();
  for (int s = 0; s < H.steps; ++s) {
    std::for_each(std::execution::par_unseq, cell.begin(), cell.end(), [=](int c) {   // capture by value: the GPU cannot see the CPU stack
      v[c] = (1 - 4 * r) * u[c] + r * (u[c - 1] + u[c + 1] + u[c - nx] + u[c + nx]); });
    std::swap(u, v);
  }
  return H.report("C++17 parallel algorithms", u, now() - t0);
}
