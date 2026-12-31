# Finite volume loops

Owner and neighbour, as in OpenFOAM: face loop against cell loop. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#faces

## Run

    make && ./faces_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./faces_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./faces_hip        # AMD GPU with ROCm

## Checked

CPU measured. GPU kernels compiled for NVIDIA and AMD, results equal to the CPU.

## Change it

1. Load `owner` and `neighbour` of one of your OpenFOAM meshes.
2. Write a renumbering (Cuthill-McKee) for the shuffled mesh and measure again.
