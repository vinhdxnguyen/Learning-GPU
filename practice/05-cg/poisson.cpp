// poisson.cpp - conjugate gradients for -laplace(u) = 1 in a unit cube, u = 0 on the walls,
// with three preconditioners: none, a Chebyshev polynomial, and a geometric multigrid V-cycle.
// Usage: ./poisson_cpu [levels = 6 -> 2^levels - 1 unknowns per side] [Chebyshev degree = 6]
//
// Every operation is one of: a stencil, a vector update, a dot product. All three run well on a GPU.
// Gauss-Seidel and incomplete factorisations are missing on purpose: they work row after row.
#include "loops.h"
#include <cmath>
#include <vector>

#define HD __host__ __device__

struct Level { int n; size_t s, size; double h; };            // n unknowns per side, stored with a zero shell around them
HD inline size_t at(size_t s, int i, int j, int k) { return ((k + 1) * s + (j + 1)) * s + (i + 1); }

struct Apply { const real* x; real* y; size_t s; real w;       // y = A x
  HD void operator()(int i, int j, int k) const { const size_t c = at(s, i, j, k);
    y[c] = w * (6 * x[c] - x[c - 1] - x[c + 1] - x[c - s] - x[c + s] - x[c - s * s] - x[c + s * s]); } };
struct Residual { const real *b, *x; real* r; size_t s; real w; // r = b - A x
  HD void operator()(int i, int j, int k) const { const size_t c = at(s, i, j, k);
    r[c] = b[c] - w * (6 * x[c] - x[c - 1] - x[c + 1] - x[c - s] - x[c + s] - x[c - s * s] - x[c + s * s]); } };
struct Update { real* y; const real* x; size_t s; real a, b;   // y = a x + b y
  HD void operator()(int i, int j, int k) const { const size_t c = at(s, i, j, k); y[c] = a * x[c] + b * y[c]; } };
struct Restrict { const real* fine; real* coarse; size_t sf, sc; // full weighting, 27 points
  HD void operator()(int i, int j, int k) const {
    real sum = 0; const size_t c = at(sf, 2 * i + 1, 2 * j + 1, 2 * k + 1);
    for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di)
      sum += real((2 - di * di) * (2 - dj * dj) * (2 - dk * dk)) * fine[c + di + (dj + dk * (long)sf) * (long)sf];
    coarse[at(sc, i, j, k)] = sum / 64; } };
struct Prolong { const real* coarse; real* fine; size_t sf, sc;  // trilinear interpolation, added to the fine level
  HD void operator()(int i, int j, int k) const {
    const int i0 = (i + 1) / 2 - 1, j0 = (j + 1) / 2 - 1, k0 = (k + 1) / 2 - 1, oi = !(i & 1), oj = !(j & 1), ok = !(k & 1);
    real sum = 0;                                              // even index: between two coarse points, so take both
    for (int dk = 0; dk <= ok; ++dk) for (int dj = 0; dj <= oj; ++dj) for (int di = 0; di <= oi; ++di) sum += coarse[at(sc, i0 + di, j0 + dj, k0 + dk)];
    fine[at(sf, i, j, k)] += sum / real((1 + oi) * (1 + oj) * (1 + ok)); } };

struct Solver {
  Where w; int degree; std::vector<Level> lv; std::vector<Array<real>> x, b, r, d, q; long stencils = 0, dots = 0;
  Solver(Where w, int levels, int degree) : w(w), degree(degree) {
    for (int l = levels; l >= 1; --l) { Level v; v.n = (1 << l) - 1; v.s = v.n + 2; v.size = v.s * v.s * v.s; v.h = 1.0 / (v.n + 1); lv.push_back(v);
      for (auto* a : {&x, &b, &r, &d, &q}) a->emplace_back(w, v.size); }
  }
  real weight(int l) const { return real(1 / (lv[l].h * lv[l].h)); }
  void apply(int l, const real* x, real* y) { const int n = lv[l].n; each(w, n, n, n, Apply{x, y, lv[l].s, weight(l)}); if (!l) ++stencils; }
  void residual(int l, const real* b, const real* x, real* r) { const int n = lv[l].n; each(w, n, n, n, Residual{b, x, r, lv[l].s, weight(l)}); if (!l) ++stencils; }
  void update(int l, real* y, const real* x, double a, double b) { const int n = lv[l].n; each(w, n, n, n, Update{y, x, lv[l].s, real(a), real(b)}); }
  double inner(const real* a, const real* c) { ++dots; return dot(w, a, c, lv[0].size); }

  // x = p(A) b, starting from the x that is given (zero start if fresh). Damps every error whose
  // eigenvalue lies in [top / span, top]. The largest eigenvalue of this stencil is below 12 / h^2.
  void chebyshev(int l, real* x, const real* b, int steps, double span, bool fresh) {
    const double top = 12.0 * weight(l), low = top / span, theta = (top + low) / 2, delta = (top - low) / 2;
    double rho = delta / theta;
    if (fresh) { update(l, x, b, 1 / theta, 0); update(l, d[l].p, b, 1 / theta, 0); }
    else { residual(l, b, x, r[l].p); update(l, d[l].p, r[l].p, 1 / theta, 0); update(l, x, d[l].p, 1, 1); }
    for (int s = 1; s < steps; ++s) {
      const double next = 1 / (2 * theta / delta - rho);
      residual(l, b, x, r[l].p);
      update(l, d[l].p, r[l].p, 2 * next / delta, next * rho);
      update(l, x, d[l].p, 1, 1);
      rho = next;
    }
  }
  void vcycle(int l, real* x, const real* b) {
    if (l == (int)lv.size() - 1) { update(l, x, b, 1 / (6.0 * weight(l)), 0); return; }   // one unknown: solved exactly
    chebyshev(l, x, b, 2, 4, true);
    residual(l, b, x, r[l].p);
    const int nc = lv[l + 1].n, n = lv[l].n;
    each(w, nc, nc, nc, Restrict{r[l].p, this->b[l + 1].p, lv[l].s, lv[l + 1].s});
    vcycle(l + 1, this->x[l + 1].p, this->b[l + 1].p);
    each(w, n, n, n, Prolong{this->x[l + 1].p, x, lv[l].s, lv[l + 1].s});
    chebyshev(l, x, b, 2, 4, false);
  }

  struct Result { int iterations; double residual, seconds, centre; };
  Result solve(int preconditioner, double tol) {
    const Level& v = lv[0];
    Array<real> U(w, v.size), R(w, v.size), Z(w, v.size), P(w, v.size), Q(w, v.size);
    std::vector<real> host(v.size, 0);
    for (int k = 0; k < v.n; ++k) for (int j = 0; j < v.n; ++j) for (int i = 0; i < v.n; ++i) host[at(v.s, i, j, k)] = 1;
    R.put(host.data()); stencils = dots = 0;
    const double t0 = clock_of(w), start = std::sqrt(inner(R.p, R.p));
    double rz = 0, rr = start; int it = 0;
    for (; it < 5000 && rr > tol * start; ++it) {
      const real* z = R.p;
      if (preconditioner == 1) { chebyshev(0, Z.p, R.p, degree, 30, true); z = Z.p; }
      if (preconditioner == 2) { vcycle(0, Z.p, R.p); z = Z.p; }
      const double rz_new = inner(R.p, z);
      update(0, P.p, z, 1, it ? rz_new / rz : 0); rz = rz_new;
      apply(0, P.p, Q.p);
      const double alpha = rz / inner(P.p, Q.p);
      update(0, U.p, P.p, alpha, 1);
      update(0, R.p, Q.p, -alpha, 1);
      rr = std::sqrt(inner(R.p, R.p));
    }
    Result out{it, 0, clock_of(w) - t0, 0};
    // The residual that CG carries along drifts away from the true one, so compute the true one.
    Array<real> B(w, v.size); B.put(host.data()); residual(0, B.p, U.p, Q.p); out.residual = std::sqrt(dot(w, Q.p, Q.p, v.size)) / start;
    U.get(host.data()); out.centre = host[at(v.s, v.n / 2, v.n / 2, v.n / 2)];
    return out;
  }
};

int main(int argc, char** argv) {
  const int levels = arg(argc, argv, 1, 6), degree = arg(argc, argv, 2, 6), n = (1 << levels) - 1;
  const double tol = sizeof(real) == 8 ? 1e-8 : 1e-5, pi = std::acos(-1.0);
  double exact = 0;                                              // sine series of the solution at the centre of the cube
  for (int a = 1; a < 120; a += 2) for (int b = 1; b < 120; b += 2) for (int c = 1; c < 120; c += 2)
    exact += ((a + b + c) / 2 % 2 ? 1 : -1) * 64 / (std::pow(pi, 5) * a * b * c * (a * a + b * b + c * c));
  std::printf("%d^3 = %d unknowns, %zu-byte numbers, residual down to %.0e\nGPU path: %s\ncentre value of the exact solution %.6f\n", n, n * n * n, sizeof(real), tol, GPU_NAME, exact);
  std::printf("%-5s %-15s %10s %9s %6s %10s %12s %10s\n", "", "preconditioner", "iterations", "stencils", "dots", "time", "residual", "centre");
  const char* names[] = {"none", "Chebyshev", "multigrid"};
  bool ok = true;
  for (Where w : {Where::cpu, Where::gpu}) for (int p = 0; p < 3; ++p) {
    Solver s(w, levels, degree); s.solve(p, 0.1);               // warm-up
    const auto r = s.solve(p, tol);
    ok &= std::fabs(r.centre - exact) < 0.5 / ((n + 1.0) * (n + 1));
    std::printf("%-5s %-15s %10d %9ld %6ld ", w == Where::gpu ? "GPU" : "CPU", names[p], r.iterations, s.stencils, s.dots);
    if (w == Where::cpu || GPU_IS_REAL) std::printf("%7.1f ms", 1e3 * r.seconds); else std::printf("%10s", "-");
    std::printf(" %12.1e %10.6f\n", r.residual, r.centre);
  }
  return !ok;
}
