// refine.cpp - double-precision answers from single-precision work: iterative refinement around CG.
// Usage: ./refine_cpu [cells per side = 128] [1 = CPU and GPU, 0 = CPU only]
//
//   repeat   r = b - A x        in double
//            A d = r            in float, only to a few digits
//            x = x + d          in double
// Float numbers are half as long, so the memory delivers twice as many of them per second.
#include "loops.h"
#include <cmath>
#include <vector>
#define HD __host__ __device__

template <class T> struct Apply { const T* x; T* y; int n;       // 5-point Laplacian with zero values outside
  HD void operator()(int i, int j, int) const { const size_t c = (size_t)j * n + i;
    y[c] = 4 * x[c] - (i ? x[c - 1] : 0) - (i < n - 1 ? x[c + 1] : 0) - (j ? x[c - n] : 0) - (j < n - 1 ? x[c + n] : 0); } };
template <class T, class S> struct Update { T* y; const S* x; double a, b; int n;                     // y = a x + b y
  HD void operator()(int i, int j, int) const { const size_t c = (size_t)j * n + i; y[c] = T(a) * T(x[c]) + T(b) * y[c]; } };

struct Count { long iterations = 0; double bytes = 0; };
template <class T> double true_residual(Where w, const T* x, const double* b, int n) {               // always in double
  Array<double> X(w, (size_t)n * n), R(w, (size_t)n * n);
  each(w, n, n, 1, Update<double, T>{X.p, x, 1, 0, n}); each(w, n, n, 1, Apply<double>{X.p, R.p, n}); each(w, n, n, 1, Update<double, double>{R.p, b, 1, -1, n});
  return std::sqrt(dot(w, R.p, R.p, R.n) / dot(w, b, b, R.n));
}
// CG in precision T until its own residual has dropped by tol. Returns that residual.
template <class T> double cg(Where w, int n, const T* b, T* x, double tol, long most, Count& c) {
  const size_t N = (size_t)n * n; Array<T> R(w, N), P(w, N), Q(w, N);
  each(w, n, n, 1, Update<T, T>{x, b, 0, 0, n}); each(w, n, n, 1, Update<T, T>{R.p, b, 1, 0, n}); each(w, n, n, 1, Update<T, T>{P.p, b, 1, 0, n});
  double rr = dot(w, R.p, R.p, N); const double stop = tol * tol * rr;
  long it = 0;
  for (; it < most && rr > stop; ++it) {
    each(w, n, n, 1, Apply<T>{P.p, Q.p, n});
    const double a = rr / dot(w, P.p, Q.p, N);
    each(w, n, n, 1, Update<T, T>{x, P.p, a, 1, n}); each(w, n, n, 1, Update<T, T>{R.p, Q.p, -a, 1, n});
    const double next = dot(w, R.p, R.p, N); each(w, n, n, 1, Update<T, T>{P.p, R.p, 1, next / rr, n}); rr = next;
  }
  c.iterations += it; c.bytes += it * 14.0 * N * sizeof(T);        // numbers moved per unknown and iteration: 2 + 2 + 3 + 3 + 1 + 3
  return std::sqrt(rr / (stop / (tol * tol)));
}

int main(int argc, char** argv) {
  const int n = arg(argc, argv, 1, 128); const size_t N = (size_t)n * n; bool ok = true;
  std::vector<double> rhs(N); for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) rhs[(size_t)j * n + i] = std::sin(0.3 * i) + 0.2 * std::cos(1.1 * j + 0.05 * i);
  std::printf("%d x %d unknowns, target residual 1e-11\nGPU path: %s\n%-4s %-28s %10s %10s %10s %13s %14s\n", n, n, GPU_NAME, "", "", "iterations", "moved", "time", "CG believes", "true residual");
  for (Where w : {Where::cpu, Where::gpu}) {
    if (w == Where::gpu && !arg(argc, argv, 2, 1)) break;
    Array<double> B(w, N), X(w, N), R(w, N); Array<float> F(w, N), D(w, N), BF(w, N); B.put(rhs.data()); each(w, n, n, 1, Update<float, double>{BF.p, B.p, 1, 0, n});
    auto line = [&](const char* name, const Count& c, double t, double believes, double truth) {
      std::printf("%-4s %-28s %10ld %7.1f GB ", w == Where::gpu ? "GPU" : "CPU", name, c.iterations, c.bytes / 1e9);
      if (w == Where::cpu || GPU_IS_REAL) std::printf("%7.1f ms", 1e3 * t); else std::printf("%10s", "-");
      std::printf(" %13.1e %14.1e\n", believes, truth); };
    { Count c; cg<double>(w, n, B.p, X.p, 1e-3, 4 * n, c); }       // warm-up
    { Count c; const double t = clock_of(w), e = cg<double>(w, n, B.p, X.p, 1e-11, 4 * n, c), dt = clock_of(w) - t, r = true_residual(w, X.p, B.p, n); line("all double", c, dt, e, r); ok &= r < 1e-10; }
    { Count c; const double t = clock_of(w), e = cg<float>(w, n, BF.p, F.p, 1e-11, 4 * n, c), dt = clock_of(w) - t; line("all float", c, dt, e, true_residual(w, F.p, B.p, n)); }
    { Count c; double norm = std::sqrt(dot(w, B.p, B.p, N)), rel = 1; int outer = 0; const double t = clock_of(w);
      each(w, n, n, 1, Update<double, double>{X.p, B.p, 0, 0, n}); each(w, n, n, 1, Update<double, double>{R.p, B.p, 1, 0, n});
      while (rel > 1e-11 && outer < 20) { ++outer;
        each(w, n, n, 1, Update<float, double>{F.p, R.p, 1 / (rel * norm), 0, n});                 // scaled, so that small residuals fit well into float
        cg<float>(w, n, F.p, D.p, 1e-4, 4 * n, c);
        each(w, n, n, 1, Update<double, float>{X.p, D.p, rel * norm, 1, n});
        each(w, n, n, 1, Apply<double>{X.p, R.p, n}); each(w, n, n, 1, Update<double, double>{R.p, B.p, 1, -1, n});
        rel = std::sqrt(dot(w, R.p, R.p, N)) / norm; c.bytes += 13.0 * N * 8; }
      char name[64]; std::snprintf(name, sizeof name, "float inside double, %d rounds", outer);
      line(name, c, clock_of(w) - t, rel, true_residual(w, X.p, B.p, n)); ok &= rel < 1e-10; }
  }
  return !ok;
}
