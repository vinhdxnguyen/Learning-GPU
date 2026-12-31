# First kernel: the triad

Start a kernel, move data, measure bandwidth. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#kernel

## Run

    make && ./triad_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./triad_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./triad_hip        # AMD GPU with ROCm

## Checked

CPU version measured. GPU kernel compiled for NVIDIA and AMD, logic run on the CPU.

## Change it

1. Change the block size to 32, 256 and 1024. On a GPU: does the speed change?
2. Remove the test `if (i < n)` and choose n = 1000. What could go wrong?
3. Compute the bandwidth with and without the copies.
