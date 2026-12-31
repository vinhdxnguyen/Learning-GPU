"""The same heat problem in Python, by every route that is installed on this computer.

    pip install numpy numba jax warp-lang          # runs on any computer
    pip install cupy-cuda13x numba-cuda            # NVIDIA GPU only
    python routes.py [cells per side] [steps]
"""
import importlib.util
import sys
import time

import numpy as np

cells = int(sys.argv[1]) if len(sys.argv) > 1 else 512
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
nx, r, h = cells + 1, 0.2, 1 / cells
x = np.arange(nx) * h
start = np.outer(np.sin(np.pi * x), np.sin(np.pi * x))
start[[0, -1], :] = start[:, [0, -1]] = 0
exact = start * (1 - 8 * r * np.sin(np.pi * h / 2) ** 2) ** steps


def report(route, u, seconds):
    print(f"{route:34s} {1e3 * seconds:8.1f} ms   largest error {np.abs(np.asarray(u) - exact).max():.1e}")


def with_numpy():
    """Whole-array arithmetic. Clear, but every operation makes a temporary array."""
    u, v = start.copy(), start.copy()
    t = time.perf_counter()
    for _ in range(steps):
        v[1:-1, 1:-1] = (1 - 4 * r) * u[1:-1, 1:-1] + r * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        u, v = v, u
    report("NumPy, CPU", u, time.perf_counter() - t)


def with_cupy():
    """NumPy code on an NVIDIA or AMD GPU. Only the first and the last line know about the GPU."""
    import cupy as cp
    u, v = cp.asarray(start), cp.asarray(start)
    v = v.copy()
    cp.cuda.Stream.null.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        v[1:-1, 1:-1] = (1 - 4 * r) * u[1:-1, 1:-1] + r * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        u, v = v, u
    cp.cuda.Stream.null.synchronize()          # wait for the GPU before reading the clock
    report("CuPy, GPU", cp.asnumpy(u), time.perf_counter() - t)


def with_numba():
    """Loops, compiled for all CPU cores."""
    import numba

    @numba.njit(parallel=True, fastmath=True)
    def step(v, u):
        for j in numba.prange(1, nx - 1):
            for i in range(1, nx - 1):
                v[j, i] = (1 - 4 * r) * u[j, i] + r * (u[j, i - 1] + u[j, i + 1] + u[j - 1, i] + u[j + 1, i])

    u, v = start.copy(), start.copy()
    step(v, u)                                 # the first call compiles, so it is not timed
    t = time.perf_counter()
    for _ in range(steps):
        step(v, u)
        u, v = v, u
    report("Numba, CPU", u, time.perf_counter() - t)


def with_numba_cuda():
    """CUDA kernels written in Python: the same threads and blocks as in C++."""
    from numba import cuda

    @cuda.jit
    def step(v, u):
        i, j = cuda.grid(2)
        i, j = i + 1, j + 1
        if i < nx - 1 and j < nx - 1:
            v[j, i] = (1 - 4 * r) * u[j, i] + r * (u[j, i - 1] + u[j, i + 1] + u[j - 1, i] + u[j + 1, i])

    u, v = cuda.to_device(start), cuda.to_device(start)
    block = (32, 8)
    grid = tuple(-(-(nx - 2) // b) for b in block)
    step[grid, block](v, u)
    cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        step[grid, block](v, u)
        u, v = v, u
    cuda.synchronize()
    report("Numba, GPU", u.copy_to_host(), time.perf_counter() - t)


def with_jax():
    """Array code compiled by XLA for whatever device JAX finds. Arrays never change, so a step returns a new one."""
    import jax
    jax.config.update("jax_enable_x64", True)  # JAX uses float32 unless told otherwise
    import jax.numpy as jnp

    @jax.jit
    def run(u):
        def step(u, _):
            inner = (1 - 4 * r) * u[1:-1, 1:-1] + r * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
            return u.at[1:-1, 1:-1].set(inner), None
        return jax.lax.scan(step, u, None, length=steps)[0]

    u = jnp.asarray(start)
    run(u).block_until_ready()
    t = time.perf_counter()
    u = run(u).block_until_ready()
    report(f"JAX, {jax.devices()[0].platform.upper()}", u, time.perf_counter() - t)


def with_warp():
    """Kernels in Python, compiled for the CPU or for CUDA. Warp can also differentiate them."""
    import warp as wp
    wp.config.quiet = True
    wp.init()

    @wp.kernel
    def step(v: wp.array2d(dtype=wp.float64), u: wp.array2d(dtype=wp.float64), r: wp.float64):
        j, i = wp.tid()
        j, i = j + 1, i + 1
        v[j, i] = (wp.float64(1.0) - wp.float64(4.0) * r) * u[j, i] + r * (u[j, i - 1] + u[j, i + 1] + u[j - 1, i] + u[j + 1, i])

    device = "cuda" if wp.is_cuda_available() else "cpu"
    u, v = wp.array(start, dtype=wp.float64, device=device), wp.array(start, dtype=wp.float64, device=device)
    wp.launch(step, dim=(nx - 2, nx - 2), inputs=[v, u, r], device=device)
    wp.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        wp.launch(step, dim=(nx - 2, nx - 2), inputs=[v, u, r], device=device)
        u, v = v, u
    wp.synchronize()
    report(f"Warp, {device.upper()}", u.numpy(), time.perf_counter() - t)


if __name__ == "__main__":
    print(f"{cells} x {cells} cells, {steps} steps, double precision")
    routes = [("numpy", with_numpy), ("numba", with_numba), ("jax", with_jax), ("warp", with_warp), ("cupy", with_cupy), ("numba_cuda", with_numba_cuda)]
    for package, route in routes:
        if importlib.util.find_spec(package) is None:
            print(f"{package:34s} not installed, skipped")
            continue
        try:
            route()
        except Exception as error:             # for example: the package is there but the GPU is not
            print(f"{package:34s} did not run: {type(error).__name__}: {str(error)[:70]}")
