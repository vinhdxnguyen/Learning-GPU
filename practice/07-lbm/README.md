# Lattice Boltzmann cavity

A flow solver in 60 lines, compared with published data. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#lbm

## Run

    make && ./cavity_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./cavity_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./cavity_hip        # AMD GPU with ROCm

## Checked

CPU measured and compared with Ghia et al. GPU kernel compiled for NVIDIA and AMD, short logic run.

## Change it

1. Run Re = 400 and 1000. The reference table has these columns too.
2. Halve the lid speed. What happens to the error and to the number of steps you need?
3. Store f − w instead of f and compare the mass error in float.
