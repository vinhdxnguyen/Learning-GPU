# Heat equation

A complete explicit solver with an exact check. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#stencil

## Run

    make && ./heat_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./heat_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./heat_hip        # AMD GPU with ROCm

## Checked

CPU versions measured. GPU kernel compiled for NVIDIA and AMD, logic run on the CPU.

## Change it

1. Set `r = 0.26` and watch the scheme explode.
2. Use one array instead of two. How large is the error?
3. Compare 1024² with 4096² cells on the CPU. Explain the difference with the cache.
4. Build with `make PRECISION=float`.
