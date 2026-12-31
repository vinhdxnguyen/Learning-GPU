// Route: SYCL 2020, the open standard from Khronos. Runs on Intel, NVIDIA and AMD GPUs and on CPUs.
// Intel oneAPI:  icpx -fsycl -O3 sycl.cpp        AdaptiveCpp:  acpp -O3 sycl.cpp
#include "check.h"
#include <sycl/sycl.hpp>
int main(int argc, char** argv) {
  Heat H(argc, argv); const int nx = H.nx; const double r = H.r; const size_t n = H.start.size();
  sycl::queue q{sycl::property::queue::in_order()};           // kernels run one after another, in the order they are submitted
  double *u = sycl::malloc_device<double>(n, q), *v = sycl::malloc_device<double>(n, q);
  q.copy(H.start.data(), u, n); q.copy(H.start.data(), v, n); q.wait(); const double t0 = now();
  for (int s = 0; s < H.steps; ++s) {
    q.parallel_for(sycl::range<2>(nx - 2, nx - 2), [=](sycl::id<2> id) {
      const size_t c = (id[0] + 1) * nx + id[1] + 1;
      v[c] = (1 - 4 * r) * u[c] + r * (u[c - 1] + u[c + 1] + u[c - nx] + u[c + nx]); });
    std::swap(u, v);
  }
  q.wait(); const double t = now() - t0; std::vector<double> out(n); q.copy(u, out.data(), n).wait();
  sycl::free(u, q); sycl::free(v, q);
  return H.report(("SYCL, " + q.get_device().get_info<sycl::info::device::name>()).c_str(), out.data(), t);
}
