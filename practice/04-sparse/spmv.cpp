// spmv.cpp - y = A x with the same matrix in CSR, ELLPACK and SELL-C-sigma.
// Usage: ./spmv_cpu [grid = 512] [repeats = 50] [long rows per thousand = 5]
// Matrix: the 5-point Laplacian on a grid x grid mesh. A few rows get extra entries, as contact or
// constraint equations do in FEA, because one long row is what ruins ELLPACK.
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Csr  { int n; std::vector<int> start, col; std::vector<real> val; };
struct Sell { int n, C; std::vector<int> slice, width, col, row; std::vector<real> val; };   // C = n gives ELLPACK

Csr laplacian(int g, int per_thousand) {
  Csr A; A.n = g * g; A.start.push_back(0);
  for (int j = 0; j < g; ++j) for (int i = 0; i < g; ++i) {
    const int k = j * g + i;
    auto add = [&](int c, double v) { A.col.push_back(c); A.val.push_back(real(v)); };
    if (j > 0) add(k - g, -1);
    if (i > 0) add(k - 1, -1);
    add(k, 4);
    if (i < g - 1) add(k + 1, -1);
    if (j < g - 1) add(k + g, -1);
    if ((k * 7919LL) % 1000 < per_thousand) for (int e = 0; e < 60; ++e) add((k + 97LL * (e + 1)) % A.n, 0.01);
    A.start.push_back((int)A.col.size());
  }
  return A;
}

// Rows are sorted by length inside windows of sigma rows, cut into slices of C rows, and each slice is
// padded to its longest row and stored column by column: neighbours in a warp read neighbours in memory.
Sell to_sell(const Csr& A, int C, int sigma) {
  Sell S; S.n = A.n; S.C = C; S.row.resize(A.n); std::iota(S.row.begin(), S.row.end(), 0);
  auto len = [&](int r) { return A.start[r + 1] - A.start[r]; };
  for (int w = 0; w < A.n; w += sigma) std::stable_sort(S.row.begin() + w, S.row.begin() + std::min(A.n, w + sigma), [&](int p, int q) { return len(p) > len(q); });
  size_t at = 0;
  for (int s = 0; s < A.n; s += C) {
    int width = 0;
    for (int k = s; k < std::min(A.n, s + C); ++k) width = std::max(width, len(S.row[k]));
    S.slice.push_back((int)at); S.width.push_back(width);
    S.col.resize(at + (size_t)width * C, 0); S.val.resize(at + (size_t)width * C, 0);
    for (int k = s; k < std::min(A.n, s + C); ++k) for (int e = 0; e < len(S.row[k]); ++e) {
      S.col[at + (size_t)e * C + (k - s)] = A.col[A.start[S.row[k]] + e];
      S.val[at + (size_t)e * C + (k - s)] = A.val[A.start[S.row[k]] + e];
    }
    at += (size_t)width * C;
  }
  return S;
}

void csr_cpu(const Csr& A, const real* x, real* y) {
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < A.n; ++r) { real sum = 0; for (int e = A.start[r]; e < A.start[r + 1]; ++e) sum += A.val[e] * x[A.col[e]]; y[r] = sum; }
}

__global__ void csr_kernel(int n, const int* start, const int* col, const real* val, const real* x, real* y) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;         // one thread per row
  if (r >= n) return;
  real sum = 0;
  for (int e = start[r]; e < start[r + 1]; ++e) sum += val[e] * x[col[e]];
  y[r] = sum;
}
__global__ void sell_kernel(int n, int C, const int* slice, const int* width, const int* col, const int* row, const real* val, const real* x, real* y) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int s = k / C, at = slice[s] + k % C;
  real sum = 0;
  for (int e = 0; e < width[s]; ++e) sum += val[at + e * C] * x[col[at + e * C]];
  y[row[k]] = sum;
}

template <class T> T* upload(const std::vector<T>& v) { T* p = gpu_alloc<T>(v.size()); to_gpu(p, v.data(), v.size()); return p; }

int main(int argc, char** argv) {
  const int g = arg(argc, argv, 1, 512), repeats = arg(argc, argv, 2, 50), extra = arg(argc, argv, 3, 5);
  const Csr A = laplacian(g, extra);
  const size_t nnz = A.val.size();
  std::vector<real> x(A.n), y(A.n), z(A.n);
  for (int i = 0; i < A.n; ++i) x[i] = real(std::sin(0.01 * i));
  std::printf("%d rows, %zu nonzeros, %zu-byte numbers\nGPU path: %s\n", A.n, nnz, sizeof(real), GPU_NAME);

  csr_cpu(A, x.data(), y.data());
  double t0 = now();
  for (int r = 0; r < repeats; ++r) csr_cpu(A, x.data(), y.data());
  const double cpu = (now() - t0) / repeats;
  std::printf("%-18s filled 100.0 %%  %7.2f MB  %6.2f Gflop/s\n", "CPU CSR", (nnz * (sizeof(real) + 4) + 4.0 * A.n) / 1e6, 2e-9 * nnz / cpu);

  real *X = upload(x), *Y = gpu_alloc<real>(A.n);
  bool ok = true;
  auto finish = [&](const char* name, double t, size_t stored, double bytes) {
    from_gpu(z.data(), Y, A.n);
    double e = 0; for (int i = 0; i < A.n; ++i) e = std::max(e, (double)std::fabs(z[i] - y[i]));
    ok &= e < 1e-4;
    std::printf("%-18s filled %5.1f %%  %7.2f MB", name, 100.0 * nnz / stored, bytes / 1e6);
    if (GPU_IS_REAL) std::printf("  %6.2f Gflop/s", 2e-9 * nnz / t);
    std::printf("  largest difference from CPU %.1e\n", e);
  };
  const unsigned block = 256;
  {
    int *start = upload(A.start), *col = upload(A.col); real* val = upload(A.val);
    t0 = gpu_now();
    for (int r = 0; r < repeats; ++r) LAUNCH(csr_kernel, blocks_for(A.n, block), block, A.n, start, col, val, X, Y);
    finish("GPU CSR", (gpu_now() - t0) / repeats, nnz, nnz * (sizeof(real) + 4.0) + 4.0 * A.n);
    gpu_free(start); gpu_free(col); gpu_free(val);
  }
  auto sell = [&](const char* name, int C, int sigma) {
    const Sell S = to_sell(A, C, sigma);
    int *slice = upload(S.slice), *width = upload(S.width), *col = upload(S.col), *row = upload(S.row); real* val = upload(S.val);
    t0 = gpu_now();
    for (int r = 0; r < repeats; ++r) LAUNCH(sell_kernel, blocks_for(A.n, block), block, A.n, C, slice, width, col, row, val, X, Y);
    finish(name, (gpu_now() - t0) / repeats, S.val.size(), S.val.size() * (sizeof(real) + 4.0) + 8.0 * S.slice.size() + 4.0 * A.n);
    gpu_free(slice); gpu_free(width); gpu_free(col); gpu_free(row); gpu_free(val);
  };
  if (g <= 1024) sell("GPU ELLPACK", A.n, 1);                  // one slice, no sorting
  sell("GPU SELL-32-1", 32, 1);
  sell("GPU SELL-32-4096", 32, 4096);
  gpu_free(X); gpu_free(Y);
  return !ok;
}
