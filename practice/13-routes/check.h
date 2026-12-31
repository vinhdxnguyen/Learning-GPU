// check.h - the problem of folder 02, shared by all routes: start field, exact answer, report.
#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Heat {
  int cells, steps, nx; double r = 0.2, decay; std::vector<double> start;
  Heat(int argc, char** argv) : cells(argc > 1 ? std::atoi(argv[1]) : 512), steps(argc > 2 ? std::atoi(argv[2]) : 200), nx(cells + 1), start((size_t)nx * nx, 0) {
    const double pi = std::acos(-1.0), h = 1.0 / cells;
    for (int j = 1; j < cells; ++j) for (int i = 1; i < cells; ++i) start[(size_t)j * nx + i] = std::sin(pi * i * h) * std::sin(pi * j * h);
    decay = std::pow(1 - 8 * r * std::pow(std::sin(pi * h / 2), 2), steps);
  }
  int report(const char* route, const double* u, double seconds) const {
    double e = 0; for (size_t k = 0; k < start.size(); ++k) e = std::fmax(e, std::fabs(u[k] - decay * start[k]));
    std::printf("%-34s %8.1f ms   largest error %.1e\n", route, 1e3 * seconds, e); return e > 1e-11;
  }
};
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
