# One kernel, all routes

The heat kernel as a complete program in ten forms. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#routes

## Run

    g++ -O3 -march=native -fopenmp openmp.cpp -o openmp && ./openmp
    g++ -std=c++17 -O3 -march=native stdpar.cpp -ltbb -o stdpar && ./stdpar
    pip install numpy numba jax warp-lang && python routes.py
    # the first lines of every file show the command for a GPU

## Checked

OpenMP, OpenACC, C++17, Kokkos, OpenCL, NumPy, Numba, JAX and Warp run on the CPU. **SYCL, CuPy and Numba for CUDA were neither compiled nor run.**

## Change it

1. Build two of them for a GPU and compare with CUDA.
2. Which one would you give to a colleague who only knows Fortran?
