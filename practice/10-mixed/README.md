# Mixed precision

Double accuracy from single-precision work. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#mixed

## Run

    make && ./refine_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./refine_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./refine_hip        # AMD GPU with ROCm

## Checked

CPU measured. GPU path gives the same iterations in the emulation; kernels compiled for NVIDIA and AMD.

## Change it

1. Change the inner tolerance from 10⁻⁴ to 10⁻² and 10⁻⁶. Which is fastest?
2. Print the true residual of the float run at every 100th iteration.
