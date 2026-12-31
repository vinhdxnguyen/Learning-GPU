# Finite elements: assembly and matrix-free

Elasticity with a patch test, and high-order hexahedra without a matrix. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#assembly

## Run

    make && ./assembly_cpu && ./matrixfree_cpu            # any computer, CPU and emulated GPU path
    make cuda && ./assembly_cuda && ./matrixfree_cuda      # NVIDIA GPU with the CUDA Toolkit
    make hip && ./assembly_hip && ./matrixfree_hip        # AMD GPU with ROCm

## Checked

CPU measured. GPU kernels compiled for NVIDIA and AMD; colouring, atomics and matrix-free agree with the serial result.

## Change it

1. Remove the colouring but keep plain additions in the GPU kernel. Does the patch test notice?
2. Change to plane strain: replace D.
3. Find the order at which matrix-free wins on your computer.
