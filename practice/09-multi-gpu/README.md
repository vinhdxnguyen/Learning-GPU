# Several GPUs with MPI

Halo exchange that overlaps with computing. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#multi

## Run

    sudo apt install libopenmpi-dev
    make
    OMP_NUM_THREADS=1 mpirun -np 4 ./heat_mpi_cpu 256 200

    make cuda && mpirun -np 2 ./heat_mpi_cuda 4096 200     # one process per NVIDIA GPU
    make hip  && mpirun -np 2 ./heat_mpi_hip 4096 200      # one process per AMD GPU

## Checked

Run with 1, 2 and 4 MPI processes on the CPU: exact answer each time. No multi-GPU run.

## Change it

1. Remove the overlap and compare on real GPUs.
2. Cut the square into blocks instead of strips. How many bytes travel now?
3. Exchange two rows every second step.
