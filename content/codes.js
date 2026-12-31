// Open source codes, explained. Facts about GPU support were read in December 2026.
import { cmp, key, note, code, drawing, table } from './parts.js';
const t = String.raw;

export const CODES = [
{ id: 'openfoam', name: 'OpenFOAM', field: 'CFD, finite volumes', short: 'GPU offloading is in the main release since v2612 (December 2026).', status: 'Official in v2612',
  body: t`
<p class="lead">The most widely used open CFD toolbox reached the GPU in 2026. If you read elsewhere that OpenFOAM has no GPU support, the text is older than that.</p>
<h2>Which OpenFOAM?</h2>
${table(['Distribution', 'GPU support', 'Status'], [
  ['OpenCFD, openfoam.com, <b>v2606</b>', 'first release with GPU offloading, code on a development branch [[foam2606]]', 'official'],
  ['OpenCFD, openfoam.com, <b>v2612</b>', 'offloading code fully integrated into the main release [[foam2612]]', 'official'],
  ['OpenFOAM Foundation, openfoam.org, <b>version 14</b>, July 2026', 'the release notes do not mention GPUs [[foam14]]', 'none found'],
  ['<b>SPUMA</b>', 'full port for NVIDIA and AMD, based on OpenFOAM [[spuma]]', 'third party, not endorsed by OpenCFD'],
  ['<b>AmgX</b> through amgx4foam, and solvers from PETSc', 'only the linear solver runs on the GPU [[spuma]]', 'third party'] ])}
<h2>How the official version works</h2>
<ul>
<li><b>Language:</b> C++17 parallel algorithms with standard execution policies. No CUDA in the solvers. This is the route of <code>stdpar.cpp</code> in practice 13.</li>
<li><b>Loops over cells instead of faces</b>, so that two threads never write to one cell. See <a href="#faces">Finite volume faces</a>. Results can differ very slightly from the CPU because of rounding.</li>
<li><b>Expression templates</b> merge field operations into one kernel and avoid temporary fields.</li>
<li><b>Memory pool</b> on the Umpire library.</li>
<li><b>What is offloaded in v2612:</b> linear solvers including GAMG, all field algebra, and most of the finite volume discretisation.</li>
<li><b>Tested on</b> the AMD MI300A and NVIDIA GPUs. Better support for GPUs with separate memory is announced as future work.</li>
</ul>
<h2>Settings that matter</h2>
<p>The default solvers of many tutorials are serial at heart. The release notes say to avoid <code>DIC</code>, <code>DILU</code>, <code>GaussSeidel</code> and <code>symGaussSeidel</code> on a GPU. Version v2612 adds <code>aDIC</code> and <code>aDILU</code>, which use neighbour values one sweep late: weaker, but parallel. A <code>fvSolution</code> written from those notes:</p>
${code(`solvers
{
    p
    {
        solver          GAMG;
        smoother        twoStageGaussSeidel;   // instead of GaussSeidel
        tolerance       1e-6;
        relTol          0.01;
    }
    U
    {
        solver          PBiCGStab;
        preconditioner  aDILU;                 // v2612; instead of DILU
        tolerance       1e-6;
        relTol          0.1;
    }
}`)}
${note('These settings follow the release notes. They were not run for this course, since no GPU build was available. Test them on your case.')}
<h2>What to expect</h2>
<ul>
<li>The v2606 page compares with a 32-core Xeon Gold 6448Y and shows its speed-ups only as pictures. It warns that cases with <b>many patches</b>, such as the motorbike, do worse.</li>
<li>For SPUMA, one A100 matched about 200 to 300 Sapphire Rapids cores on a car model with more than 10 million cells per GPU, with up to 82 % less energy [[spuma]].</li>
<li>On an MI300A, an early AMD port of simpleFoam ran the 34-million-cell motorbike about 4 times faster than on a system with a separate H100, because no pages had to move [[foamapu]].</li>
</ul>
${cmp('Best for small and medium cases, for many patches, for features that are not offloaded, and as the reference.', 'Worth testing from several million cells per GPU, with GAMG or PCG and standard discretisation.')}
<h2>A plan for your first GPU run</h2>
<ol>
<li>Run your case on the CPU with the parallel smoothers above. Note iterations and time. This is your new baseline.</li>
<li>Build v2612 for the GPU. The build is chosen at compile time as a separate architecture, and <code>WM_BUILD_TAG</code> keeps builds apart. The steps are in the <a href="https://gitlab.com/openfoam/gpu/openfoam-ecse/-/wikis/home" target="_blank" rel="noopener">project wiki</a>.</li>
<li>Start with the 3D cavity, then your case with 10 million cells.</li>
<li>Compare forces and residuals, not single cell values.</li>
</ol>` },

{ id: 'mfem', name: 'MFEM', field: 'FEA, finite elements', short: 'A library from Lawrence Livermore with GPU support in its core.', status: 'Official',
  body: t`
<p class="lead">MFEM is a C++ finite element library from Lawrence Livermore National Laboratory, free under the BSD licence. It was chosen here because GPU support is part of the library itself, not an add-on, and because its ideas are the ones you learned: assembly levels, sum factorisation, one loop body for all machines.</p>
<h2>Try it: Poisson in ten minutes</h2>
${code(`git clone https://github.com/mfem/mfem && cd mfem
make serial -j 4            # CPU only.  With an NVIDIA GPU:  make cuda -j 4
cd examples && make ex1
./ex1 -o 3                  # order 3, assembled matrix
./ex1 -o 3 -pa -d cuda      # partial assembly on the GPU`)}
${note('The options -pa and -d are those of the official example 1 [[mfemex1]]. The commands were not run for this course.')}
<h2>The five assembly levels</h2>
${table(['Level', 'Stored', 'Where'], [
  ['<code>LEGACY</code>', 'global sparse matrix', 'always on the CPU'],
  ['<code>FULL</code>', 'global sparse matrix', 'assembled on the GPU'],
  ['<code>ELEMENT</code>', 'one dense matrix per element', 'GPU'],
  ['<code>PARTIAL</code>', 'only D at the quadrature points', 'GPU, usually the fastest for high order'],
  ['<code>NONE</code>', 'nothing, all recomputed', 'GPU, when the operator changes all the time'] ])}
<p>Source: [[mfemlevels]]. You choose with one line:</p>
${code(`mfem::Device device("cuda");                       // or "hip", "omp", "cpu", "ceed-cuda"
mfem::BilinearForm a(&space);
a.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
a.AddDomainIntegrator(new mfem::DiffusionIntegrator(one));
a.Assemble();`)}
<h2>Your own kernel</h2>
<p><code>mfem::forall</code> is the loop body idea of <code>loops.h</code>. Access functions tell the library which copy is valid [[mfemgpu]]:</p>
${code(`const double *X = x.Read();        // valid on the device now
double *Y = y.Write();             // old content not needed
mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { Y[i] = 2.0 * X[i]; });`)}
<p>Pitfall: <code>GetData()</code> always returns the host pointer and does not synchronise.</p>
<h2>The preconditioner decides again</h2>
<p>Example 1 uses hypre's algebraic multigrid with a full matrix, but only Jacobi smoothing with partial assembly, because there are no entries to coarsen [[mfemex1]]. For real problems look at the low-order-refined and p-multigrid miniapps.</p>
<h2>Elasticity</h2>
<p>The library has examples for linear elasticity (2, 17, 21) and nonlinear elasticity (10, 19) [[mfemfeat]]. Not every integrator has a fast GPU version, so check the list for the one you need. The paper of the project gives an example of what is possible: optimising a mesh was 30 to 47 times faster on a GPU than on its CPU reference [[mfempaper]].</p>
${cmp('Same source, <code>-d cpu</code> or <code>-d ceed-cpu</code> with vector instructions.', '<code>-d cuda</code> or <code>-d hip</code>. Best with hexahedra of order 2 and higher.')}
<h2>Other finite element codes</h2>
${table(['Code', 'GPU', 'Licence'], [
  ['deal.II', 'matrix-free operators for NVIDIA, AMD and Intel GPUs through Kokkos [[dealii]]', 'LGPL, moving to Apache 2.0'],
  ['JAX-FEM', 'runs where JAX runs, can be differentiated, has plasticity [[jaxfem]]', 'GPL 3'],
  ['Warp FEM', 'finite element module inside NVIDIA Warp [[warp]]', 'see the project'] ])}
${key('No drop-in Abaqus', 'None of these is a finished package with contact, pre- and post-processing like commercial FEA. They are libraries: you write the program.')}` },

{ id: 'physicsnemo', name: 'PhysicsNeMo', field: 'Physics and machine learning', short: 'NVIDIA’s open framework for surrogates, neural operators and physics-informed training.', status: 'Official NVIDIA project',
  body: t`
<p class="lead">PhysicsNeMo, earlier called Modulus, is a PyTorch framework for models that learn from simulations or from equations. It is open source under the Apache 2.0 licence. It is not a CFD or FEA solver: it needs data from one, or an equation to train on.</p>
<h2>What is inside</h2>
${table(['Part', 'Use'], [
  ['<code>physicsnemo.models</code>', 'ready architectures: FNO, MeshGraphNet, Transolver, DoMINO, diffusion models and more [[nemogit]]'],
  ['<code>physicsnemo.datapipes</code>', 'loading fields, point clouds and meshes'],
  ['<code>physicsnemo.distributed</code>', 'training on many GPUs'],
  ['<code>physicsnemo.sym</code>', 'write an equation as symbols and get its residual as a loss'],
  ['PhysicsNeMo-CFD', 'a separate package to test pretrained models on CFD cases'],
  ['PhysicsNeMo-Curator', 'prepares engineering data sets'] ])}
<p>Overview: [[nemo]]. Version 2.2 appeared in August 2026. The change log for 2.3 lists conformal prediction for error bands, a compressor blade example and the move to PyTorch 2.13 [[nemolog]].</p>
<h2>First run: Darcy flow with an FNO</h2>
${code(`pip install "nvidia-physicsnemo[cu13]"        # NVIDIA GPU with CUDA 13
git clone https://github.com/NVIDIA/physicsnemo
cd physicsnemo/examples/cfd/darcy_fno
pip install -r requirements.txt
python train_fno_darcy.py`)}
<p>The training data are generated on the fly, and one GPU is enough [[nemodarcy]]. This is the big brother of <code>learned_start.py</code> in practice 11: the same equation, the same kind of network. Read our small file first; every line of it has a counterpart there.</p>
${note('Not run for this course: it needs an NVIDIA GPU to be useful.')}
<h2>Which model for which data?</h2>
${table(['Your data', 'Start with'], [
  ['Regular grid, periodic or box-shaped', 'FNO'],
  ['Unstructured mesh, FEA results', 'MeshGraphNet'],
  ['Surface and volume of cars, wings', 'DoMINO, Transolver, GeoTransolver'],
  ['Only the equation and a few measurements', 'physics-informed training with <code>physicsnemo.sym</code>'] ])}
<h2>Before you believe a surrogate</h2>
<ul>
<li>Keep a test set of <em>geometries</em> it has never seen, not only other time steps.</li>
<li>Compare lift, drag or peak stress, not only the mean error of the field.</li>
<li>Compare its speed with a coarse solver run of equal error. See <a href="#surrogates">Networks beside the solver</a>.</li>
</ul>
${cmp('Generates the training data with OpenFOAM or an FEA code. Runs a trained small model without trouble.', 'Trains. For one query a trained surrogate is quick; the cost was paid before.')}` },

{ id: 'libraries', name: 'Solvers and other codes', field: 'What to use instead of writing it yourself', short: 'AmgX, PETSc, Warp, FluidX3D and the licences to check.', status: 'Mixed',
  body: t`
<p class="lead">Most of the kernels in this course exist in tested libraries. Write them once to understand them, then use these.</p>
<h2>Linear algebra</h2>
${table(['Library', 'For', 'GPUs'], [
  ['AmgX [[amgx]]', 'algebraic multigrid, CG, GMRES; matrix from any code through a C interface', 'NVIDIA'],
  ['PETSc [[petsc]]', 'Krylov solvers and preconditioners; back end chosen at run time', 'NVIDIA, AMD, Intel'],
  ['cuSPARSE, rocSPARSE, oneMKL', 'sparse products from the vendors', 'their own'],
  ['Kokkos Kernels', 'the same on all vendors', 'all'] ])}
<p>AmgX on its own example matrix, from the project page:</p>
${code(`git clone --recursive https://github.com/NVIDIA/AMGX && cd AMGX
mkdir build && cd build && cmake .. && make -j16 all
examples/amgx_capi -m ../examples/matrix.mtx \\
    -c ../src/configs/FGMRES_AGGREGATION.json`)}
<h2>Fluids beyond OpenFOAM</h2>
<ul>
<li><b>FluidX3D:</b> lattice Boltzmann in OpenCL on GPUs and CPUs of all vendors, about 55 bytes per cell in its compact mode. The source can be read, but the licence forbids commercial and military use [[fluidx3d]]. <b>Do not use it for company work.</b></li>
<li><b>NekRS:</b> spectral elements for turbulent flow, results on several GPUs in the CEED report [[ceed]].</li>
</ul>
<h2>Writing kernels in Python</h2>
<p><b>Warp</b> compiles Python functions to CPU and CUDA kernels, differentiates them, and contains a finite element module [[warp]]. A good place for a prototype that must stay fast.</p>
${key('Check the licence first', 'BSD, MIT and Apache 2.0: use it in a product, keep the notice. LGPL: link to it. GPL: your program that contains it must be GPL when you pass it on. "Source available": read the exact text.')}
${cmp('PETSc is a sensible default on CPUs, and you can switch the back end later.', 'If your code already builds a CSR matrix, a library solver is often a week of work and the best first step.')}` },
];
