# Conjugate gradients and multigrid

One solver source for CPU and GPU, three preconditioners, checked against the series solution. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#cg

## Run

    make && ./poisson_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./poisson_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./poisson_hip        # AMD GPU with ROCm

## Checked

CPU measured. GPU path gives the same iterations and values in the emulation; kernels compiled for NVIDIA and AMD.

## Change it

1. Plot iterations against 1/h for the three methods.
2. Replace the Chebyshev smoother by damped Jacobi with ω = 0.8.
3. Stop the coarsening at 7³ and solve there with 20 Jacobi steps.
