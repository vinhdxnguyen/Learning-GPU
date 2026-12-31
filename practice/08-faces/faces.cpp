// faces.cpp - the finite volume loop over faces, as OpenFOAM stores it: owner and neighbour of every face.
// Usage: ./faces_cpu [cells per side = 100] [repeats = 20]
//
// y = sum over the faces of a cell of  coefficient * (x_neighbour - x_owner), seen from both sides.
// The face loop touches every face once but writes to two cells, so two faces can collide in one cell.
// The cell loop computes every face twice but writes only to its own cell: no collision, twice the arithmetic.
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Faces { int cells; std::vector<int> owner, neighbour; std::vector<real> coef; };
struct Cells { std::vector<int> start, other; std::vector<real> coef; };       // for every cell: its neighbours

Faces box(int g, bool shuffled) {                              // a box mesh that has forgotten it is a box
  Faces F; F.cells = g * g * g;
  std::vector<int> name(F.cells); std::iota(name.begin(), name.end(), 0);
  if (shuffled) { unsigned long long s = 12345; for (int i = F.cells - 1; i > 0; --i) { s = s * 6364136223846793005ull + 1442695040888963407ull; std::swap(name[i], name[(s >> 33) % (i + 1)]); } }
  std::vector<std::pair<int, int>> pairs;
  for (int k = 0; k < g; ++k) for (int j = 0; j < g; ++j) for (int i = 0; i < g; ++i) { const int c = (k * g + j) * g + i;
    if (i + 1 < g) pairs.emplace_back(name[c], name[c + 1]);
    if (j + 1 < g) pairs.emplace_back(name[c], name[c + g]);
    if (k + 1 < g) pairs.emplace_back(name[c], name[c + g * g]); }
  for (auto& p : pairs) if (p.first > p.second) std::swap(p.first, p.second);   // OpenFOAM: the owner has the lower number
  std::sort(pairs.begin(), pairs.end());
  for (auto& p : pairs) { F.owner.push_back(p.first); F.neighbour.push_back(p.second); F.coef.push_back(real(1 + 0.3 * std::sin(0.01 * F.coef.size()))); }
  return F;
}
Cells by_cell(const Faces& F) {
  Cells C; C.start.assign(F.cells + 1, 0); const int nf = (int)F.owner.size();
  for (int f = 0; f < nf; ++f) { ++C.start[F.owner[f] + 1]; ++C.start[F.neighbour[f] + 1]; }
  std::partial_sum(C.start.begin(), C.start.end(), C.start.begin());
  std::vector<int> at(C.start.begin(), C.start.end() - 1); C.other.resize(2 * (size_t)nf); C.coef.resize(2 * (size_t)nf);
  for (int f = 0; f < nf; ++f) { int a = at[F.owner[f]]++, b = at[F.neighbour[f]]++; C.other[a] = F.neighbour[f]; C.other[b] = F.owner[f]; C.coef[a] = C.coef[b] = F.coef[f]; }
  return C;
}

__global__ void face_atomic(int faces, const int* owner, const int* neighbour, const real* coef, const real* x, real* y) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x; if (f >= faces) return;
  const real flux = coef[f] * (x[neighbour[f]] - x[owner[f]]);
  atomicAdd(y + owner[f], flux); atomicAdd(y + neighbour[f], -flux);
}
__global__ void cell_kernel(int cells, const int* start, const int* other, const real* coef, const real* x, real* y) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= cells) return;
  real sum = 0; for (int e = start[c]; e < start[c + 1]; ++e) sum += coef[e] * (x[other[e]] - x[c]);
  y[c] = sum;
}
template <class T> T* upload(const std::vector<T>& v) { T* p = gpu_alloc<T>(v.size()); to_gpu(p, v.data(), v.size()); return p; }

int main(int argc, char** argv) {
  const int g = arg(argc, argv, 1, 100), repeats = arg(argc, argv, 2, 20); bool ok = true;
  std::printf("%d cells, %zu-byte numbers\nGPU path: %s\n", g * g * g, sizeof(real), GPU_NAME);
  for (bool shuffled : {false, true}) {
    const Faces F = box(g, shuffled); const Cells C = by_cell(F); const int nf = (int)F.owner.size(), n = F.cells;
    std::vector<real> x(n), y(n), ref(n); for (int i = 0; i < n; ++i) x[i] = real(std::sin(0.1 * i));
    std::printf("\ncell numbers %s\n", shuffled ? "shuffled (bad for every cache)" : "in order");
    auto line = [&](const char* name, double t) { double e = 0; for (int i = 0; i < n; ++i) e = std::max(e, (double)std::fabs(y[i] - ref[i])); ok &= e < 1e-4;
      if (t > 0) std::printf("%-32s %8.2f ms", name, 1e3 * t); else std::printf("%-32s %8s   ", name, "-"); std::printf("   largest difference %.0e\n", e); };
    auto timed = [&](auto f) { f(); const double t0 = now(); for (int r = 0; r < repeats; ++r) f(); return (now() - t0) / repeats; };
    double t = timed([&] { std::fill(ref.begin(), ref.end(), real(0)); for (int f = 0; f < nf; ++f) { const real q = F.coef[f] * (x[F.neighbour[f]] - x[F.owner[f]]); ref[F.owner[f]] += q; ref[F.neighbour[f]] -= q; } });
    y = ref; line("CPU, faces, one core", t);
    t = timed([&] {
      #pragma omp parallel
      {
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) y[i] = 0;
        #pragma omp for schedule(static)
        for (int f = 0; f < nf; ++f) { const real q = F.coef[f] * (x[F.neighbour[f]] - x[F.owner[f]]);
          #pragma omp atomic
          y[F.owner[f]] += q;
          #pragma omp atomic
          y[F.neighbour[f]] -= q; }
      } });
    line("CPU, faces, atomics, all cores", t);
    t = timed([&] {
      #pragma omp parallel for schedule(static)
      for (int c = 0; c < n; ++c) { real s = 0; for (int e = C.start[c]; e < C.start[c + 1]; ++e) s += C.coef[e] * (x[C.other[e]] - x[c]); y[c] = s; } });
    line("CPU, cells, all cores", t);

    int *ow = upload(F.owner), *ne = upload(F.neighbour), *st = upload(C.start), *ot = upload(C.other); real *cf = upload(F.coef), *cc = upload(C.coef), *X = upload(x), *Y = gpu_alloc<real>(n);
    auto gpu = [&](const char* name, auto f) { f(); const double t0 = gpu_now(); for (int r = 0; r < repeats; ++r) f(); const double dt = (gpu_now() - t0) / repeats; from_gpu(y.data(), Y, n); line(name, GPU_IS_REAL ? dt : 0); };
    gpu("GPU, faces, atomics", [&] { GPU_CHECK(cudaMemset(Y, 0, n * sizeof(real))); LAUNCH(face_atomic, blocks_for(nf, 256), 256, nf, ow, ne, cf, X, Y); });
    gpu("GPU, cells", [&] { LAUNCH(cell_kernel, blocks_for(n, 256), 256, n, st, ot, cc, X, Y); });
    for (int* p : {ow, ne, st, ot}) gpu_free(p); for (real* p : {cf, cc, X, Y}) gpu_free(p);
  }
  return !ok;
}
