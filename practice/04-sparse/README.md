# Sparse matrix formats

CSR, ELLPACK and SELL-C-σ with the same matrix. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#sparse

## Run

    make && ./spmv_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./spmv_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./spmv_hip        # AMD GPU with ROCm

## Checked

CPU CSR measured. GPU kernels compiled for NVIDIA and AMD, results equal to the CPU.

## Change it

1. Run `./spmv_cpu 512 50 0`: no long rows. Which format wins now?
2. Try SELL with C = 8 and C = 256.
3. Read a matrix of your own FEA model in Matrix Market format.
