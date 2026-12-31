// cavity.cpp - lid-driven cavity at Re = 100 with the lattice Boltzmann method (D2Q9, BGK),
// checked against the table of Ghia, Ghia and Shin (1982).
// Usage: ./cavity_cpu [cells per side = 128] [steps = 40000]
//
// The only difference between the two memory layouts is one line, f_index. Try both on both machines.
#include "loops.h"
#include <cmath>
#include <vector>

#ifndef SOA
#define SOA 1        // 1: structure of arrays (all f0, then all f1, ...)   0: array of structures (f0..f8 of cell 0, ...)
#endif
#define HD __host__ __device__
HD inline size_t f_index(size_t cell, int q, size_t cells) { return SOA ? q * cells + cell : cell * 9 + q; }

//                          rest  E   N   W   S   NE  NW  SW  SE
HD inline int cx(int q) { return q == 1 || q == 5 || q == 8 ? 1 : q == 3 || q == 6 || q == 7 ? -1 : 0; }
HD inline int cy(int q) { return q == 2 || q == 5 || q == 6 ? 1 : q == 4 || q == 7 || q == 8 ? -1 : 0; }
HD inline int opposite(int q) { return q == 0 ? 0 : q < 5 ? (q + 1) % 4 + 1 : (q - 3) % 4 + 5; }
HD inline real weight(int q) { return q == 0 ? real(4) / 9 : q < 5 ? real(1) / 9 : real(1) / 36; }
HD inline real equilibrium(int q, real rho, real ux, real uy) {
  const real cu = 3 * (cx(q) * ux + cy(q) * uy);
  return weight(q) * rho * (1 + cu + cu * cu / 2 - real(1.5) * (ux * ux + uy * uy));
}

HD inline void collide(const real* in, real* g, size_t me, size_t cells, real omega) {
  real rho = 0, ux = 0, uy = 0;
  #pragma GCC unroll 9
  for (int q = 0; q < 9; ++q) { rho += in[q]; ux += cx(q) * in[q]; uy += cy(q) * in[q]; }
  ux /= rho; uy /= rho;
  #pragma GCC unroll 9
  for (int q = 0; q < 9; ++q) g[f_index(me, q, cells)] = in[q] + omega * (equilibrium(q, rho, ux, uy) - in[q]);
}
// Any cell, walls included.
struct Step { const real* f; real* g; int n; real omega, lid;
  HD void operator()(int i, int j, int) const {
    const size_t cells = (size_t)n * n, me = (size_t)j * n + i;
    real in[9];
    for (int q = 0; q < 9; ++q) {                                // streaming: pull what flows towards this cell
      const int a = i - cx(q), b = j - cy(q);
      if (a < 0 || a >= n || b < 0 || b >= n) {                   // from a wall: bounce back, the lid adds momentum
        in[q] = f[f_index(me, opposite(q), cells)];
        if (b >= n) in[q] += 6 * weight(q) * cx(q) * lid;
      } else in[q] = f[f_index((size_t)b * n + a, q, cells)];
    }
    collide(in, g, me, cells, omega);
  } };
// Cells away from the walls. Without the question "am I at a wall?" the CPU can use its vector units.
struct Inside { const real* f; real* g; int n; real omega;
  HD void operator()(int i, int j, int) const {
    const size_t cells = (size_t)n * n, me = (size_t)(j + 1) * n + i + 1;
    real in[9];
    #pragma GCC unroll 9
    for (int q = 0; q < 9; ++q) in[q] = f[f_index(me - cx(q) - (long)cy(q) * n, q, cells)];
    collide(in, g, me, cells, omega);
  } };

// One time step. A GPU does better with one launch for all cells. A CPU does better with the walls split off.
void step(Where w, const Step& s) {
  if (w == Where::gpu) return each(w, s.n, s.n, 1, s);
  each(w, s.n - 2, s.n - 2, 1, Inside{s.f, s.g, s.n, s.omega});
  for (int j : {0, s.n - 1}) for (int i = 0; i < s.n; ++i) s(i, j, 0);
  for (int j = 1; j < s.n - 1; ++j) { s(0, j, 0); s(s.n - 1, j, 0); }
}

int main(int argc, char** argv) {
  const int n = arg(argc, argv, 1, 128), steps = arg(argc, argv, 2, 40000);
  const double Re = 100, lid = 0.1, nu = lid * n / Re, omega = 1 / (3 * nu + 0.5);
  const size_t cells = (size_t)n * n;
  static const double gy[] = {.0547, .0625, .0703, .1016, .1719, .2813, .4531, .5, .6172, .7344, .8516, .9531, .9609, .9688, .9766};
  static const double gu[] = {-.03717, -.04192, -.04775, -.06434, -.10150, -.15662, -.21090, -.20581, -.13641, .00332, .23151, .68717, .73722, .78871, .84123};
  std::printf("%d x %d cells, Re = %.0f, tau = %.3f, %d steps, %zu-byte numbers, layout %s\nGPU path: %s\n", n, n, Re, 1 / omega, steps, sizeof(real), SOA ? "SoA" : "AoS", GPU_NAME);
  bool ok = true;
  for (Where w : {Where::cpu, Where::gpu}) {
    const int todo = w == Where::gpu && !GPU_IS_REAL ? steps / 20 : steps;    // the emulation is slow: check a shorter run
    std::vector<real> f(9 * cells);
    for (size_t c = 0; c < cells; ++c) for (int q = 0; q < 9; ++q) f[f_index(c, q, cells)] = weight(q);
    Array<real> A(w, 9 * cells), B(w, 9 * cells); A.put(f.data());
    real *a = A.p, *b = B.p;
    const double t0 = clock_of(w);
    for (int s = 0; s < todo; ++s) { step(w, Step{a, b, n, real(omega), real(lid)}); std::swap(a, b); }
    const double t = clock_of(w) - t0;
    (a == A.p ? A : B).get(f.data());
    double mass = 0; for (real v : f) mass += v;
    auto u_at = [&](int j) { double u = 0;                          // u on the centre line: mean of the two middle columns
      for (int i : {n / 2 - 1, n / 2}) { double r = 0, m = 0; for (int q = 0; q < 9; ++q) { const double v = f[f_index((size_t)j * n + i, q, cells)]; r += v; m += cx(q) * v; } u += m / r / 2; }
      return u / lid; };
    if (w == Where::cpu || GPU_IS_REAL) std::printf("%s  %8.1f million cell updates/s", w == Where::gpu ? "GPU" : "CPU", 1e-6 * cells * todo / t); else std::printf("GPU logic check");
    std::printf("   mass error %.1e\n", mass / cells - 1);
    if (todo < steps) { std::printf("     shorter run of %d steps in the emulation, no comparison with the table\n", todo); continue; }
    double worst = 0; std::printf("      y     this code   Ghia et al.\n");
    for (int k = 0; k < 15; ++k) { const double p = gy[k] * n - 0.5; const int j = (int)p; const double u = u_at(j) + (p - j) * (u_at(j + 1) - u_at(j)); worst = std::fmax(worst, std::fabs(u - gu[k]));
      if (k % 2 == 0) std::printf("   %.4f   %8.4f   %8.4f\n", gy[k], u, gu[k]); }
    std::printf("largest difference at the 15 points: %.4f of the lid speed\n", worst); ok &= worst < 0.01;
  }
  return !ok;
}
