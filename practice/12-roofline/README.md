# Your own roofline

Measure bandwidth, peak and the bend between them. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#roofline

## Run

    make && ./roofline_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./roofline_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./roofline_hip        # AMD GPU with ROCm

## Checked

CPU measured. GPU kernels compiled for NVIDIA and AMD.

## Change it

1. Draw the picture for your computer.
2. Set n so small that the array fits into the cache. What changes?
