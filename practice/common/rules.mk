# Shared build rules. In a practice folder:  make  (CPU only)   make cuda   make hip
CXX   ?= g++
PRECISION ?= double
MARCH ?= -march=native
FLAGS  = -std=c++17 -O3 -DPRECISION=$(PRECISION) -I../common

cpu: $(PROGRAMS:%=%_cpu)
cuda: $(PROGRAMS:%=%_cuda)
hip: $(PROGRAMS:%=%_hip)

%_cpu: %.cpp ../common/gpu.h ../common/gpu_on_cpu.h
	$(CXX) $(FLAGS) $(MARCH) -fopenmp $< -o $@
%_cuda: %.cpp ../common/gpu.h
	nvcc -x cu $(FLAGS) -Xcompiler "$(MARCH) -fopenmp" $< -o $@ -lgomp
%_hip: %.cpp ../common/gpu.h
	hipcc -x hip $(FLAGS) $(MARCH) -fopenmp $< -o $@

clean:
	rm -f $(PROGRAMS:%=%_cpu) $(PROGRAMS:%=%_cuda) $(PROGRAMS:%=%_hip)
.PHONY: cpu cuda hip clean
