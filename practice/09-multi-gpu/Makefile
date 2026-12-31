PROGRAMS = heat_mpi
include ../common/rules.mk

# MPI needs its own compiler wrapper. nvcc can use that wrapper as its host compiler.
heat_mpi_cpu: heat_mpi.cpp
	mpicxx $(FLAGS) $(MARCH) -fopenmp $< -o $@
heat_mpi_cuda: heat_mpi.cpp
	nvcc -x cu -ccbin=mpicxx $(FLAGS) -Xcompiler -fopenmp $< -o $@ -lgomp
heat_mpi_hip: heat_mpi.cpp
	hipcc -x hip $(FLAGS) $(shell mpicxx --showme:compile) -fopenmp $< -o $@ $(shell mpicxx --showme:link)
