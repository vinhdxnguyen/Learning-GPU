// matrixfree.cpp - y = K x for the Laplacian on hexahedra of order p, with and without a matrix.
// Usage: ./matrixfree_cpu [unknowns per side, about = 48]
//
// Assembled:    K is stored as a sparse matrix. A row has up to (2p+1)^3 entries.
// Matrix-free:  only six numbers per quadrature point are stored (the metric D). Each element computes
//               B^T D B x with one-dimensional sweeps (sum factorisation): O(p^4) work instead of O(p^6).
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <vector>
#define HD __host__ __device__

double legendre(int n, double x, double* slope) {                 // P_n(x) and its derivative
  double a = 1, b = x; if (!n) { *slope = 0; return 1; }
  for (int k = 2; k <= n; ++k) { const double c = ((2 * k - 1) * x * b - (k - 1) * a) / k; a = b; b = c; }
  *slope = n * (x * b - a) / (x * x - 1); return b;
}
void gauss(int q, double* x, double* w) {
  for (int i = 0; i < q; ++i) { double z = std::cos(M_PI * (i + 0.75) / (q + 0.5)), d; for (int k = 0; k < 50; ++k) z -= legendre(q, z, &d) / d; legendre(q, z, &d); x[q - 1 - i] = z; w[q - 1 - i] = 2 / ((1 - z * z) * d * d); }
}
void lobatto(int p, double* x) {                                  // end points and the zeros of P_p'
  x[0] = -1; x[p] = 1;
  for (int i = 1; i < p; ++i) { double z = -std::cos(M_PI * i / p), d; for (int k = 0; k < 50; ++k) { const double v = legendre(p, z, &d); z -= (1 - z * z) * d / (2 * z * d - p * (p + 1) * v); } x[i] = z; }
}

__host__ __device__ constexpr int cube(int n) { return n * n * n; }
template <int P> struct Op { static constexpr int N = P + 1, Q = P + 1; double B[Q][N], G[Q][N]; int m, side; const double* D; const double* x; double* y; };

template <bool ATOMIC> HD inline void add(double* p, double v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || !GPU_IS_REAL
  if constexpr (ATOMIC) { atomicAdd(p, v); return; }
#endif
  *p += v;
}
// One sweep along the first index: out[b][c][a'] = sum_a M[a'][a] in[a][b][c]. Three sweeps bring the indices back in order.
template <int R, int A, int BC, bool T, class M> HD inline void sweep(const M& m, const double* in, double* out, bool plus = false) {
  for (int s = 0; s < BC; ++s) for (int r = 0; r < R; ++r) { double v = 0; for (int a = 0; a < A; ++a) v += (T ? m[a][r] : m[r][a]) * in[a * BC + s]; if (plus) out[s * R + r] += v; else out[s * R + r] = v; }
}
template <int P, bool ATOMIC> HD inline void element(const Op<P>& o, int ex, int ey, int ez) {
  constexpr int N = P + 1, Q = P + 1;
  const int e = (ez * o.m + ey) * o.m + ex;
  double u[cube(N)], a[cube(Q)], b[cube(Q)], g[3][cube(Q)], r[cube(N)] = {};
  auto node = [&](int i, int j, int k) { return ((size_t)(ez * P + k) * o.side + ey * P + j) * o.side + ex * P + i; };
  for (int k = 0; k < N; ++k) for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) u[(k * N + j) * N + i] = o.x[node(i, j, k)];
  for (int d = 0; d < 3; ++d) {                                    // gradient at the quadrature points; index order k, j, i
    if (d == 2) sweep<Q, N, N * N, false>(o.G, u, a); else sweep<Q, N, N * N, false>(o.B, u, a);
    if (d == 1) sweep<Q, N, N * Q, false>(o.G, a, b); else sweep<Q, N, N * Q, false>(o.B, a, b);
    if (d == 0) sweep<Q, N, Q * Q, false>(o.G, b, g[d]); else sweep<Q, N, Q * Q, false>(o.B, b, g[d]);
  }
  const double* D = o.D + 6 * (size_t)cube(Q) * e;
  for (int q = 0; q < cube(Q); ++q) { const double x = g[0][q], y = g[1][q], z = g[2][q]; const double* c = D + 6 * q;
    g[0][q] = c[0] * x + c[1] * y + c[2] * z; g[1][q] = c[1] * x + c[3] * y + c[4] * z; g[2][q] = c[2] * x + c[4] * y + c[5] * z; }
  for (int d = 0; d < 3; ++d) {                                    // the transpose of the three sweeps
    if (d == 2) sweep<N, Q, Q * Q, true>(o.G, g[d], a); else sweep<N, Q, Q * Q, true>(o.B, g[d], a);
    if (d == 1) sweep<N, Q, Q * N, true>(o.G, a, b); else sweep<N, Q, Q * N, true>(o.B, a, b);
    if (d == 0) sweep<N, Q, N * N, true>(o.G, b, r, true); else sweep<N, Q, N * N, true>(o.B, b, r, true);
  }
  for (int k = 0; k < N; ++k) for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) add<ATOMIC>(o.y + node(i, j, k), r[(k * N + j) * N + i]);
}
template <int P> __global__ void element_kernel(Op<P> o) {          // one thread per element: simple, fine for low order
  const int e = blockIdx.x * blockDim.x + threadIdx.x; if (e < o.m * o.m * o.m) element<P, true>(o, e % o.m, e / o.m % o.m, e / (o.m * o.m));
}
template <int P> void free_cpu(const Op<P>& o) {                    // eight colours of a box mesh: no race
  std::fill(o.y, o.y + (size_t)o.side * o.side * o.side, 0.0);
  for (int c = 0; c < 8; ++c) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = c >> 2; z < o.m; z += 2) for (int y = c >> 1 & 1; y < o.m; y += 2) for (int x = c & 1; x < o.m; x += 2) element<P, false>(o, x, y, z);
  }
}

template <int P> bool study(int target) {
  constexpr int N = P + 1, Q = P + 1;
  Op<P> o; o.m = std::max(1, target / P); o.side = o.m * P + 1;
  const int m = o.m, elements = m * m * m; const size_t n = (size_t)o.side * o.side * o.side;
  double xn[N], xq[Q], wq[Q]; lobatto(P, xn); gauss(Q, xq, wq);
  for (int q = 0; q < Q; ++q) for (int i = 0; i < N; ++i) {
    double v = 1, s = 0; for (int j = 0; j < N; ++j) if (j != i) { v *= (xq[q] - xn[j]) / (xn[i] - xn[j]); double t = 1 / (xn[i] - xn[j]); for (int k = 0; k < N; ++k) if (k != i && k != j) t *= (xq[q] - xn[k]) / (xn[i] - xn[k]); s += t; }
    o.B[q][i] = v; o.G[q][i] = s; }
  // Curved mesh: X = x + c sin(pi x) sin(pi y) sin(pi z) in every direction. D = w |J| J^-1 J^-T.
  std::vector<double> D(6 * (size_t)cube(Q) * elements);
  #pragma omp parallel for
  for (int e = 0; e < elements; ++e) for (int k = 0; k < Q; ++k) for (int j = 0; j < Q; ++j) for (int i = 0; i < Q; ++i) {
    const double h = 1.0 / m, c = 0.05, X[3] = {(e % m + (xq[i] + 1) / 2) * h, (e / m % m + (xq[j] + 1) / 2) * h, (e / (m * m) + (xq[k] + 1) / 2) * h};
    const double s[3] = {std::sin(M_PI * X[0]), std::sin(M_PI * X[1]), std::sin(M_PI * X[2])}, z[3] = {std::cos(M_PI * X[0]), std::cos(M_PI * X[1]), std::cos(M_PI * X[2])};
    const double g[3] = {c * M_PI * z[0] * s[1] * s[2], c * M_PI * s[0] * z[1] * s[2], c * M_PI * s[0] * s[1] * z[2]};
    double J[3][3], A[3][3]; for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) J[a][b] = ((a == b) + g[b]) * h / 2;
    double det = 0; for (int a = 0; a < 3; ++a) { for (int b = 0; b < 3; ++b) A[b][a] = J[(a + 1) % 3][(b + 1) % 3] * J[(a + 2) % 3][(b + 2) % 3] - J[(a + 1) % 3][(b + 2) % 3] * J[(a + 2) % 3][(b + 1) % 3]; det += J[0][a] * A[a][0]; }
    double* d = &D[6 * ((size_t)e * cube(Q) + (k * Q + j) * Q + i)]; int t = 0;
    for (int a = 0; a < 3; ++a) for (int b = a; b < 3; ++b) { double v = 0; for (int r = 0; r < 3; ++r) v += A[a][r] * A[b][r]; d[t++] = v * wq[i] * wq[j] * wq[k] / det; } }
  o.D = D.data();

  // Assembled matrix: element matrices from the operator itself, one unit vector at a time.
  std::vector<int> first(o.side), last(o.side);
  for (int i = 0; i < o.side; ++i) { const int lo = i % P ? i / P : std::max(0, i / P - 1), hi = std::min(m - 1, i / P); first[i] = lo * P; last[i] = (hi + 1) * P; }
  std::vector<size_t> start(n + 1, 0);
  auto split = [&](size_t r, int* v) { v[0] = r % o.side; v[1] = r / o.side % o.side; v[2] = r / ((size_t)o.side * o.side); };
  for (size_t r = 0; r < n; ++r) { int v[3]; split(r, v); size_t w = 1; for (int a = 0; a < 3; ++a) w *= last[v[a]] - first[v[a]] + 1; start[r + 1] = start[r] + w; }
  std::vector<int> col(start[n]); std::vector<double> val(start[n], 0), x(n), y1(n), y2(n), y3(n);
  #pragma omp parallel for
  for (size_t r = 0; r < n; ++r) { int v[3]; split(r, v); size_t t = start[r]; for (int k = first[v[2]]; k <= last[v[2]]; ++k) for (int j = first[v[1]]; j <= last[v[1]]; ++j) for (int i = first[v[0]]; i <= last[v[0]]; ++i) col[t++] = (k * o.side + j) * o.side + i; }
  for (int c = 0; c < 8; ++c) {
    #pragma omp parallel for
    for (int e = 0; e < elements; ++e) { const int at[3] = {e % m, e / m % m, e / (m * m)}; if ((at[0] & 1) + 2 * (at[1] & 1) + 4 * (at[2] & 1) != c) continue;
      Op<P> one = o; one.m = 1; one.side = N; one.D = o.D + 6 * (size_t)cube(Q) * e; double ue[cube(N)], ke[cube(N)]; one.x = ue; one.y = ke;
      for (int b = 0; b < cube(N); ++b) { std::fill(ue, ue + cube(N), 0.0); std::fill(ke, ke + cube(N), 0.0); ue[b] = 1; element<P, false>(one, 0, 0, 0);
        const int J[3] = {at[0] * P + b % N, at[1] * P + b / N % N, at[2] * P + b / (N * N)};
        for (int a = 0; a < cube(N); ++a) { const int I[3] = {at[0] * P + a % N, at[1] * P + a / N % N, at[2] * P + a / (N * N)};
          const size_t r = ((size_t)I[2] * o.side + I[1]) * o.side + I[0], w0 = last[I[0]] - first[I[0]] + 1, w1 = last[I[1]] - first[I[1]] + 1;
          val[start[r] + ((J[2] - first[I[2]]) * w1 + J[1] - first[I[1]]) * w0 + J[0] - first[I[0]]] += ke[a]; } } } }

  for (size_t i = 0; i < n; ++i) x[i] = std::sin(0.37 * i);
  auto best = [](auto f) { double t = 1e9; for (int r = 0; r < 7; ++r) { const double t0 = now(); f(); t = std::min(t, now() - t0); } return t; };
  const double sparse = best([&] {
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n; ++r) { double s = 0;
      #pragma omp simd reduction(+ : s)
      for (size_t e = start[r]; e < start[r + 1]; ++e) s += val[e] * x[col[e]];
      y1[r] = s; } });
  o.x = x.data(); o.y = y2.data();
  const double matfree = best([&] { free_cpu(o); });

  Op<P> g = o; double *GD = gpu_alloc<double>(D.size()), *GX = gpu_alloc<double>(n), *GY = gpu_alloc<double>(n);
  to_gpu(GD, D.data(), D.size()); to_gpu(GX, x.data(), n); g.D = GD; g.x = GX; g.y = GY;
  double t = 1e9;
  for (int r = 0; r < (GPU_IS_REAL ? 7 : 1); ++r) { GPU_CHECK(cudaMemset(GY, 0, n * sizeof(double))); const double t0 = gpu_now(); LAUNCH(element_kernel<P>, blocks_for(elements, 32), 32, g); t = std::min(t, gpu_now() - t0); }
  from_gpu(y3.data(), GY, n); gpu_free(GD); gpu_free(GX); gpu_free(GY);
  double top = 0, e2 = 0, e3 = 0; for (size_t i = 0; i < n; ++i) { top = std::fmax(top, std::fabs(y1[i])); e2 = std::fmax(e2, std::fabs(y1[i] - y2[i])); e3 = std::fmax(e3, std::fabs(y1[i] - y3[i])); }
  std::printf("%2d %9zu %9.1f %9.1f %11.1f %11.1f", P, n, (12.0 * val.size() + 8.0 * n) / n, 8.0 * D.size() / n, 1e-6 * n / sparse, 1e-6 * n / matfree);
  if (GPU_IS_REAL) std::printf(" %11.1f", 1e-6 * n / t); else std::printf(" %11s", "-");
  std::printf("   %.0e %.0e\n", e2 / top, e3 / top);
  return e2 / top < 1e-10 && e3 / top < 1e-10;
}

int main(int argc, char** argv) {
  const int target = arg(argc, argv, 1, 48);
  std::printf("GPU path: %s\n", GPU_NAME);
  std::printf("            bytes per unknown        million unknowns per second     difference\n p  unknowns    matrix      free  CPU matrix    CPU free    GPU free   CPU   GPU\n");
  bool ok = study<1>(target); ok &= study<2>(target); ok &= study<3>(target); ok &= study<4>(target); ok &= study<6>(target);
  return !ok;
}
