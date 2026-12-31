#!/bin/bash
# Builds and runs every practice program and keeps what it prints in data/runs. Then run collect.py.
cd "$(dirname "$0")/../practice"; out=../data/runs; mkdir -p $out
export OMP_PROC_BIND=true OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
kind=${1:-cpu}                               # cpu, cuda or hip
for d in 01-first-kernel 02-heat 03-reduction 04-sparse 05-cg 06-fem 07-lbm 08-faces 09-multi-gpu 10-mixed 12-roofline; do make -s -C $d clean; make -s -C $d $kind; done
run() { local file=$out/$1; shift; ( cd "$1"; shift; "$@" ) > $file 2>&1 || echo "FAILED: $file"; }
run triad.txt          01-first-kernel ./triad_$kind
run heat.txt           02-heat ./heat_$kind
run heat-4096.txt      02-heat ./heat_$kind 4096 50
run dot.txt            03-reduction ./dot_$kind
run spmv.txt           04-sparse ./spmv_$kind
for l in 4 5 6 7; do run poisson-$l.txt 05-cg ./poisson_$kind $l; done
run assembly.txt       06-fem ./assembly_$kind
run matrixfree.txt     06-fem ./matrixfree_$kind
run cavity.txt         07-lbm ./cavity_$kind
run faces.txt          08-faces ./faces_$kind
run refine.txt         10-mixed ./refine_$kind
run refine-1024.txt    10-mixed ./refine_$kind 1024 0
run roofline.txt       12-roofline ./roofline_$kind
run multi-gpu.txt      09-multi-gpu bash -c "for p in 1 2 4; do OMP_NUM_THREADS=1 mpirun --oversubscribe -np \$p ./heat_mpi_$kind 256 200; done"
# single precision and the other memory layout
make -s -C 02-heat clean; make -s -C 02-heat $kind PRECISION=float; run heat-float.txt 02-heat ./heat_$kind; make -s -C 02-heat clean; make -s -C 02-heat $kind
g++ -std=c++17 -O3 -march=native -fopenmp -Icommon -DSOA=0 07-lbm/cavity.cpp -o /tmp/aos;  /tmp/aos 1024 200 > $out/cavity-aos-1024.txt
g++ -std=c++17 -O3 -march=native -fopenmp -Icommon -DSOA=1 07-lbm/cavity.cpp -o /tmp/soa;  /tmp/soa 1024 200 > $out/cavity-soa-1024.txt
g++ -std=c++17 -O3 -march=native -fopenmp -Icommon -DPRECISION=float 07-lbm/cavity.cpp -o /tmp/f32; /tmp/f32 > $out/cavity-float.txt
