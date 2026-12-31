// Route: Kokkos. A C++ library; the same source builds for OpenMP, CUDA, HIP or SYCL. See CMakeLists.txt.
#include "check.h"
#include <Kokkos_Core.hpp>
int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv); Heat H(argc, argv); const int nx = H.nx; const double r = H.r;
  using Field = Kokkos::View<double**>;                       // the memory order is chosen for the machine: rows on a CPU, columns on a GPU
  Field u("u", nx, nx), v("v", nx, nx); auto host = Kokkos::create_mirror_view(u);
  for (int j = 0; j < nx; ++j) for (int i = 0; i < nx; ++i) host(j, i) = H.start[(size_t)j * nx + i];
  Kokkos::deep_copy(u, host); Kokkos::deep_copy(v, host); Kokkos::fence(); const double t0 = now();
  for (int s = 0; s < H.steps; ++s) {
    Kokkos::parallel_for("heat", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1, 1}, {nx - 1, nx - 1}), KOKKOS_LAMBDA(int j, int i) {
      v(j, i) = (1 - 4 * r) * u(j, i) + r * (u(j, i - 1) + u(j, i + 1) + u(j - 1, i) + u(j + 1, i)); });
    std::swap(u, v);
  }
  Kokkos::fence(); const double t = now() - t0;               // kernels start asynchronously here too
  Kokkos::deep_copy(host, u); std::vector<double> out(H.start.size());
  for (int j = 0; j < nx; ++j) for (int i = 0; i < nx; ++i) out[(size_t)j * nx + i] = host(j, i);
  char name[64]; std::snprintf(name, sizeof name, "Kokkos, %s", Kokkos::DefaultExecutionSpace::name()); return H.report(name, out.data(), t);
}
