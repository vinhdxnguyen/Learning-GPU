// assembly.cpp - assemble a plane-stress stiffness matrix from linear triangles without a race.
// Usage: ./assembly_cpu [cells per side = 200]
//
// Neighbouring elements add to the same matrix entries. Three safe ways are compared:
//   one core          no race, no speed
//   colouring         elements of one colour share no node, so one colour can run in parallel
//   atomic additions  everything at once, each addition protected by the hardware
// Checks: the three matrices agree, and a linear displacement gives zero force inside (patch test).
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <vector>
#define HD __host__ __device__

struct Mesh { int nodes, elements; std::vector<double> xy; std::vector<int> tri; };
struct Pattern { std::vector<int> start, col; };                  // node graph; every node pair carries a 2 x 2 block

Mesh make_mesh(int m) {                                           // unit square, inner nodes moved, so no two elements are alike
  Mesh M; M.nodes = (m + 1) * (m + 1); M.elements = 2 * m * m;
  for (int j = 0; j <= m; ++j) for (int i = 0; i <= m; ++i) { const bool in = i && j && i < m && j < m;
    M.xy.push_back((i + (in ? 0.2 * std::sin(1.7 * i + 2.3 * j) : 0)) / m); M.xy.push_back((j + (in ? 0.2 * std::cos(2.9 * i + 1.1 * j) : 0)) / m); }
  for (int j = 0; j < m; ++j) for (int i = 0; i < m; ++i) { const int a = j * (m + 1) + i, b = a + 1, c = a + m + 1, d = c + 1; for (int v : {a, b, d, a, d, c}) M.tri.push_back(v); }
  return M;
}
Pattern make_pattern(const Mesh& M) {
  std::vector<std::vector<int>> near(M.nodes);
  for (int e = 0; e < M.elements; ++e) for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) near[M.tri[3 * e + a]].push_back(M.tri[3 * e + b]);
  Pattern P; P.start.push_back(0);
  for (auto& v : near) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); P.col.insert(P.col.end(), v.begin(), v.end()); P.start.push_back((int)P.col.size()); }
  return P;
}
// Greedy colouring: the first colour that no element at the same nodes has taken.
std::vector<std::vector<int>> colour(const Mesh& M) {
  std::vector<unsigned long long> used(M.nodes, 0); std::vector<std::vector<int>> groups;
  for (int e = 0; e < M.elements; ++e) { unsigned long long u = 0; for (int a = 0; a < 3; ++a) u |= used[M.tri[3 * e + a]];
    int c = 0; while (u >> c & 1) ++c;
    if (c == (int)groups.size()) groups.emplace_back();
    groups[c].push_back(e); for (int a = 0; a < 3; ++a) used[M.tri[3 * e + a]] |= 1ull << c; }
  return groups;
}

struct Data { const double* xy; const int *tri, *slot; double E, nu, thickness; double* K; };   // slot: where each of the 9 node pairs of an element lives

// atomicAdd exists only on the GPU, so the atomic branch is compiled for the GPU alone.
template <bool ATOMIC> HD inline void add(double* p, double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || !GPU_IS_REAL
  if constexpr (ATOMIC) { atomicAdd(p, v); return; }
#endif
  *p += v;
}

// The element: K_e = t A B^T D B, written out for nodes a and b.
template <bool ATOMIC> HD inline void add_element(int e, const Data& d) {
  const int* v = d.tri + 3 * e;
  double x[3], y[3], gx[3], gy[3];
  for (int a = 0; a < 3; ++a) { x[a] = d.xy[2 * v[a]]; y[a] = d.xy[2 * v[a] + 1]; }
  const double twice = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
  for (int a = 0; a < 3; ++a) { const int b = (a + 1) % 3, c = (a + 2) % 3; gx[a] = (y[b] - y[c]) / twice; gy[a] = (x[c] - x[b]) / twice; }
  const double s = d.thickness * twice / 2 * d.E / (1 - d.nu * d.nu), shear = (1 - d.nu) / 2;
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
    const double k[4] = {s * (gx[a] * gx[b] + shear * gy[a] * gy[b]), s * (d.nu * gx[a] * gy[b] + shear * gy[a] * gx[b]),
                         s * (d.nu * gy[a] * gx[b] + shear * gx[a] * gy[b]), s * (gy[a] * gy[b] + shear * gx[a] * gx[b])};
    double* K = d.K + 4 * (size_t)d.slot[9 * e + 3 * a + b];
    for (int q = 0; q < 4; ++q) add<ATOMIC>(K + q, k[q]);
  }
}
__global__ void colour_kernel(Data d, const int* list, int count) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < count) add_element<false>(list[i], d); }
__global__ void atomic_kernel(Data d, int elements) { const int e = blockIdx.x * blockDim.x + threadIdx.x; if (e < elements) add_element<true>(e, d); }

template <class T> T* upload(const std::vector<T>& v) { T* p = gpu_alloc<T>(v.size()); to_gpu(p, v.data(), v.size()); return p; }

int main(int argc, char** argv) {
  const int m = arg(argc, argv, 1, 200);
  const Mesh M = make_mesh(m); const Pattern P = make_pattern(M); const auto groups = colour(M);
  std::vector<int> slot(9 * (size_t)M.elements);
  for (int e = 0; e < M.elements; ++e) for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { const int r = M.tri[3 * e + a], c = M.tri[3 * e + b];
    slot[9 * (size_t)e + 3 * a + b] = int(std::lower_bound(P.col.begin() + P.start[r], P.col.begin() + P.start[r + 1], c) - P.col.begin()); }
  const size_t nk = 4 * P.col.size();
  std::vector<double> K1(nk, 0), K2(nk, 0), K3(nk, 0);
  Data d{M.xy.data(), M.tri.data(), slot.data(), 210e9, 0.3, 0.01, K1.data()};
  std::printf("%d nodes, %d triangles, %zu matrix entries, %zu colours\nGPU path: %s\n", M.nodes, M.elements, nk, groups.size(), GPU_NAME);

  double t0 = now();
  for (int e = 0; e < M.elements; ++e) add_element<false>(e, d);
  std::printf("CPU, one core            %8.2f ms\n", 1e3 * (now() - t0));
  d.K = K2.data(); t0 = now();
  for (const auto& g : groups) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < g.size(); ++i) add_element<false>(g[i], d);
  }
  std::printf("CPU, colours, all cores  %8.2f ms\n", 1e3 * (now() - t0));

  auto difference = [&](const std::vector<double>& K) { double top = 0, e = 0; for (size_t i = 0; i < nk; ++i) { top = std::fmax(top, std::fabs(K1[i])); e = std::fmax(e, std::fabs(K[i] - K1[i])); } return e / top; };
  std::printf("                         relative difference from one core %.1e\n", difference(K2));
  double worst = difference(K2);

  Data g{upload(M.xy), upload(M.tri), upload(slot), d.E, d.nu, d.thickness, gpu_alloc<double>(nk)};
  std::vector<int*> lists; for (const auto& c : groups) lists.push_back(upload(c));
  auto run = [&](const char* name, auto launch) {
    GPU_CHECK(cudaMemset(g.K, 0, nk * sizeof(double)));
    const double t = gpu_now(); launch(); const double dt = gpu_now() - t;
    from_gpu(K3.data(), g.K, nk); worst = std::fmax(worst, difference(K3));
    if (GPU_IS_REAL) std::printf("%s  %8.2f ms", name, 1e3 * dt); else std::printf("%s             ", name);
    std::printf("  relative difference from one core %.1e\n", difference(K3));
  };
  run("GPU, colours           ", [&] { for (size_t c = 0; c < groups.size(); ++c) LAUNCH(colour_kernel, blocks_for(groups[c].size(), 128), 128, g, lists[c], (int)groups[c].size()); });
  run("GPU, atomic additions  ", [&] { LAUNCH(atomic_kernel, blocks_for(M.elements, 128), 128, g, M.elements); });

  double force = 0, size = 0;                                      // patch test: u = 1e-3 (2x + y), v = 1e-3 (x - 3y)
  for (int r = 0; r < M.nodes; ++r) { double fx = 0, fy = 0, ax = 0;
    for (int e = P.start[r]; e < P.start[r + 1]; ++e) { const double X = M.xy[2 * P.col[e]], Y = M.xy[2 * P.col[e] + 1], u = 1e-3 * (2 * X + Y), v = 1e-3 * (X - 3 * Y); const double* k = &K3[4 * (size_t)e];
      fx += k[0] * u + k[1] * v; fy += k[2] * u + k[3] * v; ax += std::fabs(k[0] * u); }
    const int i = r % (m + 1), j = r / (m + 1); size = std::fmax(size, ax);
    if (i && j && i < m && j < m) force = std::fmax(force, std::fmax(std::fabs(fx), std::fabs(fy))); }
  std::printf("patch test: largest inner force %.1e of the terms that cancel\n", force / size);
  gpu_free(g.K); gpu_free(g.xy); gpu_free(g.tri); gpu_free(g.slot); for (int* l : lists) gpu_free(l);
  return worst > 1e-12 || force / size > 1e-12;
}
