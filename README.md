# Learning GPU

A phone-friendly course on GPU programming for faster CFD and FEA, from the first kernel to solvers on several GPUs.

## Open the app

**https://vinhdxnguyen.github.io/Learning-GPU/**

On an iPhone:

1. Open the link in Safari.
2. Tap **Share**, then **Add to Home Screen**, then **Add**.
3. Start the course from its icon, like any other app.

It also runs in the browser of a computer or an Android phone. The GPU part of the labs needs WebGPU, which Safari has from iOS 26 on. Everything else works without it.

## What is inside

- **28 lessons in three levels**, beginner, intermediate and advanced. Each one compares the CPU with the GPU.
- **Two labs** that compute on your own device with WebGPU, WebAssembly and all CPU cores: a fair race on the heat equation, and a flow solver in which you draw the walls.
- **13 practice folders** with short, complete programs. Most build from one source for the CPU, NVIDIA (CUDA) and AMD (HIP).
- **Open source codes explained:** OpenFOAM, MFEM, PhysicsNeMo and solver libraries such as AmgX and hypre.
- **Machine learning beside solvers:** a Fourier neural operator and a differentiable heat solver, both measured honestly.
- **A quick reference** with 136 searchable terms, a command table and formulas.
- **An open chapter** on what comes after CPU and GPU.
- **A list of sources** with a link for every entry.

## What was run and what was not

| Part | Status |
|---|---|
| CPU versions of all practice programs | run and measured on 4 virtual cores of an Intel Xeon |
| CUDA and HIP kernels | compiled for NVIDIA and AMD with Clang 18 and stand-in headers, logic run on a CPU emulation. **Not run on a GPU**, not built with nvcc or hipcc |
| OpenMP, OpenACC, C++17, Kokkos, OpenCL, NumPy, Numba, JAX, Warp | run on the CPU |
| SYCL, CuPy, Numba for CUDA, the Colab notebook | not run |
| Lab code in WebGPU | run on a software GPU, results compared with the CPU |
| Commands for OpenFOAM, MFEM, PhysicsNeMo and solver libraries | taken from their documentation, not run |

## Run the app locally

There is no build step. Serve the folder and open the address in a browser:

    python3 -m http.server 8000

## Run the practice code

On Ubuntu, or in WSL on Windows:

    sudo apt install g++ make
    cd practice/02-heat
    make && ./heat_cpu            # any computer
    make cuda && ./heat_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./heat_hip        # AMD GPU with ROCm

## Update the numbers in the app

    tools/run_practice.sh         # runs the C++ programs, writes data/runs
                                  # save the output of 11-ai and 13-routes there by hand
    python3 tools/collect.py      # reads data/runs, writes data/results.json
    node tools/readmes.mjs        # writes the README of every practice folder
    python3 tools/pack.py         # writes downloads/

## Copyright

© 2026 vinhdxnguyen. All rights reserved. If you copy or fork any part of this course, name this repository as the source and keep the references to the original sources of everything it uses. See [COPYRIGHT.md](COPYRIGHT.md).
