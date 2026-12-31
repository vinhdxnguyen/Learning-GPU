// heat.c - the CPU side of the lab: explicit heat equation with 128-bit SIMD, compiled to WebAssembly.
// Build:  clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--export=run -Wl,--export=__heap_base \
//           -Wl,--import-memory -o ../assets/heat.wasm heat.c
#include <wasm_simd128.h>

// Advance `steps` steps on a strip of `rows` rows. A strip that borders a neighbour starts with extra
// rows from it. They go out of date one row per step, so the computed range shrinks by one row on that side.
// Returns 0 if the result is in u, 1 if it is in v.
int run(float* u, float* v, int nx, int rows, int steps, int open_low, int open_high, float r) {
  const v128_t a = wasm_f32x4_splat(1 - 4 * r), b = wasm_f32x4_splat(r);
  for (int s = 0; s < steps; ++s) {
    const int first = open_low ? s + 1 : 1, last = rows - (open_high ? s + 1 : 1);
    for (int j = first; j < last; ++j) {
      const float *c = u + (long)j * nx, *n = c + nx, *p = c - nx;
      float* o = v + (long)j * nx;
      int i = 1;
      for (; i + 4 <= nx - 1; i += 4) {
        const v128_t sum = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(c + i - 1), wasm_v128_load(c + i + 1)), wasm_f32x4_add(wasm_v128_load(p + i), wasm_v128_load(n + i)));
        wasm_v128_store(o + i, wasm_f32x4_add(wasm_f32x4_mul(a, wasm_v128_load(c + i)), wasm_f32x4_mul(b, sum)));
      }
      for (; i < nx - 1; ++i) o[i] = (1 - 4 * r) * c[i] + r * (c[i - 1] + c[i + 1] + p[i] + n[i]);
    }
    float* t = u; u = v; v = t;
  }
  return steps & 1;
}
