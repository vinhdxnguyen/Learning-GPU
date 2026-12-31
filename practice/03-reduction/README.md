# Dot product and races

See a lost update, then repair it twice. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#races

## Run

    make && ./dot_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./dot_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./dot_hip        # AMD GPU with ROCm

## Checked

Run on the CPU, race included. Kernels compiled for NVIDIA and AMD.

## Change it

1. Run the program several times and compare the wrong line.
2. Remove one `__syncthreads()` from the tree. Does the emulation notice?
3. Change the tree so that it finds the maximum.
