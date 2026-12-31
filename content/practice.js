// The practice folders. lesson = where the theory is; files = what to read; run = files in data/runs with the output of the course computer.
const t = String.raw;
export const PRACTICE = [
{ id: '01-first-kernel', level: 0, title: 'First kernel: the triad', lesson: 'kernel', files: ['triad.cpp', 'Makefile'], runs: ['triad.txt'], checked: 'CPU version measured. GPU kernel compiled for NVIDIA and AMD, logic run on the CPU.',
  goal: t`<p>Start a kernel, move data, measure bandwidth.</p>`,
  tasks: ['Change the block size to 32, 256 and 1024. On a GPU: does the speed change?', 'Remove the test <code>if (i &lt; n)</code> and choose n = 1000. What could go wrong?', 'Compute the bandwidth with and without the copies.'] },
{ id: '02-heat', level: 0, title: 'Heat equation', lesson: 'stencil', files: ['heat.cpp', 'Makefile'], runs: ['heat.txt', 'heat-4096.txt', 'heat-float.txt'], checked: 'CPU versions measured. GPU kernel compiled for NVIDIA and AMD, logic run on the CPU.',
  goal: t`<p>A complete explicit solver with an exact check.</p>`,
  tasks: ['Set <code>r = 0.26</code> and watch the scheme explode.', 'Use one array instead of two. How large is the error?', 'Compare 1024² with 4096² cells on the CPU. Explain the difference with the cache.', 'Build with <code>make PRECISION=float</code>.'] },
{ id: '03-reduction', level: 0, title: 'Dot product and races', lesson: 'races', files: ['dot.cpp', 'Makefile'], runs: ['dot.txt'], checked: 'Run on the CPU, race included. Kernels compiled for NVIDIA and AMD.',
  goal: t`<p>See a lost update, then repair it twice.</p>`,
  tasks: ['Run the program several times and compare the wrong line.', 'Remove one <code>__syncthreads()</code> from the tree. Does the emulation notice?', 'Change the tree so that it finds the maximum.'] },
{ id: '04-sparse', level: 1, title: 'Sparse matrix formats', lesson: 'sparse', files: ['spmv.cpp', 'Makefile'], runs: ['spmv.txt'], checked: 'CPU CSR measured. GPU kernels compiled for NVIDIA and AMD, results equal to the CPU.',
  goal: t`<p>CSR, ELLPACK and SELL-C-σ with the same matrix.</p>`,
  tasks: ['Run <code>./spmv_cpu 512 50 0</code>: no long rows. Which format wins now?', 'Try SELL with C = 8 and C = 256.', 'Read a matrix of your own FEA model in Matrix Market format.'] },
{ id: '05-cg', level: 1, title: 'Conjugate gradients and multigrid', lesson: 'cg', files: ['poisson.cpp', '../common/loops.h', 'Makefile'], runs: ['poisson-4.txt', 'poisson-5.txt', 'poisson-6.txt', 'poisson-7.txt'], checked: 'CPU measured. GPU path gives the same iterations and values in the emulation; kernels compiled for NVIDIA and AMD.',
  goal: t`<p>One solver source for CPU and GPU, three preconditioners, checked against the series solution.</p>`,
  tasks: ['Plot iterations against 1/h for the three methods.', 'Replace the Chebyshev smoother by damped Jacobi with ω = 0.8.', 'Stop the coarsening at 7³ and solve there with 20 Jacobi steps.'] },
{ id: '06-fem', level: 1, title: 'Finite elements: assembly and matrix-free', lesson: 'assembly', files: ['assembly.cpp', 'matrixfree.cpp', 'Makefile'], runs: ['assembly.txt', 'matrixfree.txt'], checked: 'CPU measured. GPU kernels compiled for NVIDIA and AMD; colouring, atomics and matrix-free agree with the serial result.',
  goal: t`<p>Elasticity with a patch test, and high-order hexahedra without a matrix.</p>`,
  tasks: ['Remove the colouring but keep plain additions in the GPU kernel. Does the patch test notice?', 'Change to plane strain: replace D.', 'Find the order at which matrix-free wins on your computer.'] },
{ id: '07-lbm', level: 1, title: 'Lattice Boltzmann cavity', lesson: 'lbm', files: ['cavity.cpp', 'Makefile'], runs: ['cavity.txt', 'cavity-soa-1024.txt', 'cavity-aos-1024.txt', 'cavity-float.txt'], checked: 'CPU measured and compared with Ghia et al. GPU kernel compiled for NVIDIA and AMD, short logic run.',
  goal: t`<p>A flow solver in 60 lines, compared with published data.</p>`,
  tasks: ['Run Re = 400 and 1000. The reference table has these columns too.', 'Halve the lid speed. What happens to the error and to the number of steps you need?', 'Store f − w instead of f and compare the mass error in float.'] },
{ id: '08-faces', level: 1, title: 'Finite volume loops', lesson: 'faces', files: ['faces.cpp', 'Makefile'], runs: ['faces.txt'], checked: 'CPU measured. GPU kernels compiled for NVIDIA and AMD, results equal to the CPU.',
  goal: t`<p>Owner and neighbour, as in OpenFOAM: face loop against cell loop.</p>`,
  tasks: ['Load <code>owner</code> and <code>neighbour</code> of one of your OpenFOAM meshes.', 'Write a renumbering (Cuthill-McKee) for the shuffled mesh and measure again.'] },
{ id: '09-multi-gpu', level: 2, title: 'Several GPUs with MPI', lesson: 'multi', files: ['heat_mpi.cpp', 'Makefile'], runs: ['multi-gpu.txt'], checked: 'Run with 1, 2 and 4 MPI processes on the CPU: exact answer each time. No multi-GPU run.',
  goal: t`<p>Halo exchange that overlaps with computing.</p>`,
  tasks: ['Remove the overlap and compare on real GPUs.', 'Cut the square into blocks instead of strips. How many bytes travel now?', 'Exchange two rows every second step.'] },
{ id: '10-mixed', level: 2, title: 'Mixed precision', lesson: 'mixed', files: ['refine.cpp', '../common/loops.h', 'Makefile'], runs: ['refine.txt', 'refine-1024.txt'], checked: 'CPU measured. GPU path gives the same iterations in the emulation; kernels compiled for NVIDIA and AMD.',
  goal: t`<p>Double accuracy from single-precision work.</p>`,
  tasks: ['Change the inner tolerance from 10⁻⁴ to 10⁻² and 10⁻⁶. Which is fastest?', 'Print the true residual of the float run at every 100th iteration.'] },
{ id: '11-ai', level: 2, title: 'Learning and simulation', lesson: 'surrogates', files: ['learned_start.py', 'inverse_heat.py'], runs: ['learned-start.txt', 'inverse.txt'], checked: 'Both scripts run on the CPU with JAX. The same files use a GPU if JAX finds one.',
  goal: t`<p>A neural operator that guesses solutions, and a solver that finds a hidden source.</p>`,
  tasks: ['Train with 200 and with 5000 cases. How does the error fall?', 'Add the residual to the loss. Does CG now save more iterations?', 'Use only 16 sensors in <code>inverse_heat.py</code>.'] },
{ id: '12-roofline', level: 1, title: 'Your own roofline', lesson: 'roofline', files: ['roofline.cpp', 'Makefile'], runs: ['roofline.txt'], checked: 'CPU measured. GPU kernels compiled for NVIDIA and AMD.',
  goal: t`<p>Measure bandwidth, peak and the bend between them.</p>`,
  tasks: ['Draw the picture for your computer.', 'Set n so small that the array fits into the cache. What changes?'] },
{ id: '13-routes', level: 1, title: 'One kernel, all routes', lesson: 'routes', files: ['openmp.cpp', 'openacc.cpp', 'stdpar.cpp', 'kokkos.cpp', 'sycl.cpp', 'opencl.cpp', 'routes.py', 'check.h', 'CMakeLists.txt'], runs: ['routes-cpp.txt', 'routes-python.txt'], checked: 'OpenMP, OpenACC, C++17, Kokkos, OpenCL, NumPy, Numba, JAX and Warp run on the CPU. <b>SYCL, CuPy and Numba for CUDA were neither compiled nor run.</b>',
  goal: t`<p>The heat kernel as a complete program in ten forms.</p>`,
  tasks: ['Build two of them for a GPU and compare with CUDA.', 'Which one would you give to a colleague who only knows Fortran?'] },
];

/** The commands to build and run a folder, for any computer, NVIDIA and AMD. */
export const commands = p => {
  const cd = `cd Learning-GPU-practice/${p.id}\n`;
  if (p.id === '11-ai') return `${cd}python3 -m venv ~/gpu && . ~/gpu/bin/activate\npip install numpy scipy jax          # CPU. For an NVIDIA GPU: pip install "jax[cuda13]"\npython inverse_heat.py\npython learned_start.py`;
  if (p.id === '13-routes') return `${cd}g++ -O3 -march=native -fopenmp openmp.cpp -o openmp && ./openmp\ng++ -std=c++17 -O3 -march=native stdpar.cpp -ltbb -o stdpar && ./stdpar\npip install numpy numba jax warp-lang && python routes.py\n# the first lines of every file show the command for a GPU`;
  if (p.id === '09-multi-gpu') return `${cd}sudo apt install libopenmpi-dev\nmake\nOMP_NUM_THREADS=1 mpirun -np 4 ./heat_mpi_cpu 256 200\n\nmake cuda && mpirun -np 2 ./heat_mpi_cuda 4096 200     # one process per NVIDIA GPU\nmake hip  && mpirun -np 2 ./heat_mpi_hip 4096 200      # one process per AMD GPU`;
  const names = p.files.filter(f => /^[a-z_]+\.cpp$/.test(f)).map(f => f.slice(0, -4)), all = kind => names.map(n => `./${n}_${kind}`).join(' && ');
  return `${cd}make && ${all('cpu')}            # any computer, CPU and emulated GPU path\nmake cuda && ${all('cuda')}      # NVIDIA GPU with the CUDA Toolkit\nmake hip && ${all('hip')}        # AMD GPU with ROCm`;
};
