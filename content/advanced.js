// Level 3. Solvers, scaling, existing codes, and machine learning.
import { cmp, key, note, code, chart, drawing, practice, table } from './parts.js';
const t = String.raw;

export default [
{ id: 'tuning', title: 'Inside the kernel', minutes: 11,
  body: t`
<p class="lead">The roofline says how fast a kernel could be. When yours is far below, the reason is usually one of four.</p>
<h2>1. Too few threads in flight</h2>
<p>A GPU core hides waiting by switching between warps, so it needs enough of them. How many are needed follows from Little's law: numbers in flight = rate × delay. How many fit is limited by registers and shared memory, which all resident warps share [[cudapg]]. A kernel with 100 live variables per thread leaves room for few warps, and the core idles while they wait.</p>
<p><b>Repair:</b> split a huge kernel, recompute instead of storing, keep loops over quadrature points inside.</p>
<h2>2. Divergence</h2>
<p>A warp executes one instruction at a time. If its threads disagree at a branch, both sides are executed one after the other, with the unconcerned threads switched off [[cudapg]].</p>
${code(`if (cell_is_fluid[c]) expensive(c);      // half the warp waits
else                  cheap(c);

// better: a list of fluid cells, one kernel for each kind
expensive_kernel<<<...>>>(fluid_cells, n_fluid);
cheap_kernel<<<...>>>(solid_cells, n_solid);`)}
<h2>3. Scattered memory</h2>
<p>Covered in <a href="#memory">Memory decides</a>. The profiler shows it as many bytes moved for few bytes used.</p>
<h2>4. Work that is not in the kernel</h2>
<p>Launch overhead, copies, allocation in the time loop, a host that computes while the GPU waits. SPUMA, a GPU port of OpenFOAM, cut the time of device copies in a test from 9455 to 388 ms by taking temporary fields from a memory pool instead of allocating them each time [[spuma]].</p>
<h2>Profile before you change</h2>
${table(['Tool', 'Answers'], [
  ['Nsight Systems, <code>nsys profile ./app</code>', 'Where does the time go? Gaps between kernels, copies, waiting'],
  ['Nsight Compute, <code>ncu ./app</code>', 'Why is this kernel slow? Roofline, memory use, stalls'],
  ['<code>rocprofv3</code>, ROCm Compute Profiler', 'The same two questions on AMD'],
  ['<code>-Xptxas -v</code>', 'Registers and spills per kernel, printed by the compiler'] ])}
<p>Order of work: first the timeline, then the kernel that takes most of the time, then measure again.</p>
${cmp('Branch prediction makes most branches free. A profiler points at cache misses and at loops that were not vectorised.', 'A branch is cheap when the whole warp agrees. The profiler points at stalls: waiting for memory, for a barrier, or for the launch.')}
${key('A useful habit', 'Write down the ceiling from the roofline before you tune. At 80 % of it, stop: the next gain needs another algorithm.')}`,
  quiz: [
    { q: 'A timeline shows the GPU busy for 40 % of the time. What do you look at first?', a: ['The arithmetic in the kernel', 'The gaps: copies, launches, host work', 'Single precision'], right: 1, why: 'A kernel twice as fast would save at most 20 % of the run.' },
    { q: 'When is an if statement harmless on a GPU?', a: ['Never', 'When all threads of a warp take the same side', 'When it is short'], right: 1, why: 'Then only one side is executed.' } ] },

{ id: 'multigrid', title: 'Preconditioners that fit a GPU', minutes: 12,
  body: t`
<p class="lead">The best serial preconditioners work row after row. The art is to find one that is nearly as strong and has nothing to wait for.</p>
<h2>What does not fit</h2>
<p>Gauss-Seidel and incomplete factorisations (DIC, DILU, IC(0)) use values computed a moment ago in the row before. The triangular solves have long chains of dependencies. On a GPU most threads would wait. That is why OpenFOAM's GPU notes say not to use <code>DIC</code>, <code>DILU</code> or <code>GaussSeidel</code> there [[foam2606]].</p>
<h2>What fits</h2>
<p><b>Damped Jacobi:</b> \(x\leftarrow x+\omega D^{-1}(b-Ax)\). Fully parallel, weak.</p>
<p><b>Chebyshev:</b> a polynomial in \(A\), chosen to damp the error on a chosen part of the spectrum \([\lambda_1,\lambda_2]\). Only matrix products and vector updates. With \(\theta=\tfrac{\lambda_2+\lambda_1}2\), \(\delta=\tfrac{\lambda_2-\lambda_1}2\), \(\rho_0=\delta/\theta\):</p>
$$\begin{aligned}d_0&=\tfrac1\theta r_0,&\rho_k&=\left(\tfrac{2\theta}{\delta}-\rho_{k-1}\right)^{-1}\\ x_{k}&=x_{k-1}+d_{k-1},& d_k&=\rho_k\rho_{k-1}\,d_{k-1}+\tfrac{2\rho_k}{\delta}\,r_k\end{aligned}$$
<p>Polynomial smoothers were proposed for parallel multigrid as rivals of Gauss-Seidel, and often did well even on one processor [[adams]].</p>
<p><b>Multigrid:</b> a smoother removes the short waves of the error in a few steps. What is left is smooth, so a coarser grid can carry it, where the same trick works again.</p>
${drawing('vcycle', 'A V-cycle: smooth, pass the residual down, solve the smallest grid, bring the correction up, smooth again.')}
<h2>What it buys</h2>
<p>Poisson equation in a cube, residual down to 10⁻⁸, from the practice program on four CPU cores:</p>
<table class="stack"><thead><tr><th>Unknowns</th><th>No preconditioner</th><th>Chebyshev, 6 steps</th><th>Multigrid</th></tr></thead><tbody data-rows="cg"></tbody></table>
<p>The first number is the iteration count, then the time. Multigrid needs the same few iterations on every grid. Chebyshev does not reduce the matrix products much, but it cuts the <b>dot products</b> to a fifth, which matters when each one stops a GPU or crosses a network.</p>
${cmp('Coarse grids are no trouble: they fit in the cache and one core can finish them.', 'Coarse grids are the weak point. A grid of 7³ cells cannot fill a GPU, and yet every level costs several launches. Remedies: stop coarsening early, or solve the last levels on the CPU.')}
<h2>Unstructured meshes</h2>
<p>There you need <b>algebraic</b> multigrid, which builds the coarse levels from the matrix. Do not write it. AmgX offers classical and aggregation multigrid with Jacobi, Chebyshev and other smoothers for NVIDIA GPUs [[amgx]]. PETSc runs its Krylov methods and vectors on NVIDIA, AMD and Intel GPUs, and a preconditioner as far as its parts can [[petsc]]. OpenFOAM's own GAMG runs on GPUs with the <code>twoStageGaussSeidel</code> smoother [[foam2612]].</p>
${practice('05-cg', 'Change the number of levels and the polynomial degree.')}`,
  quiz: [
    { q: 'Why is Gauss-Seidel hard to run on a GPU?', a: ['It needs too much memory', 'Each row uses values just computed in earlier rows', 'It works only for symmetric matrices'], right: 1, why: 'The dependency forces an order. Colouring the unknowns weakens it but also weakens the smoother.' },
    { q: 'What is the main gain of the Chebyshev preconditioner here?', a: ['Far fewer matrix products', 'Far fewer dot products', 'Less memory'], right: 1, why: 'The products moved into the preconditioner. The points where everybody has to wait became rare.' } ] },

{ id: 'matrixfree', title: 'High order without a matrix', minutes: 12,
  body: t`
<p class="lead">For high-order elements the assembled matrix is the problem. Without it the same product needs up to 80 times less memory here, and runs faster on a CPU as well.</p>
<h2>The matrix grows, the information does not</h2>
<p>A row of the assembled matrix for hexahedra of order \(p\) holds up to \((2p+1)^3\) entries. Yet all it contains is geometry and material at the quadrature points. Write the operator as a chain [[mfemlevels]]:</p>
$$A=P^T\,G^T\,B^T\,D\,B\,G\,P$$
${drawing('chain', 'From global values to elements (G), to derivatives at quadrature points (B), multiply by the stored geometry and material (D), and all the way back.')}
<p>Only \(D\) is stored: six numbers per quadrature point. This is called <b>partial assembly</b>.</p>
<h2>Sum factorisation</h2>
<p>On hexahedra the shape functions are products, \(\phi_{ijk}=\ell_i(x)\,\ell_j(y)\,\ell_k(z)\). So the triple sum can be done one direction at a time:</p>
$$u_{abc}=\sum_k\ell_k(z_c)\sum_j\ell_j(y_b)\sum_i\ell_i(x_a)\,u_{ijk}$$
<p>The work per element falls from \(O(p^6)\) to \(O(p^4)\), the storage from \(O(p^6)\) to \(O(p^3)\) [[ceed]].</p>
<h2>Measured</h2>
<p>One application of the Laplacian on a curved mesh with {{fem.unknowns|0}} unknowns at every order, four CPU cores. Both ways give the same vector to {{fem.difference|e}}.</p>
${chart('fem-order')}
<table class="stack"><thead><tr><th>Order</th><th>Bytes per unknown, matrix</th><th>Bytes per unknown, matrix-free</th><th>Speed ratio</th></tr></thead><tbody data-rows="fem"></tbody></table>
<p>For linear elements the matrix wins. From order 2 on it loses, and the gap widens.</p>
${cmp('Vectorise across elements or inside the sweeps. The program here leaves that to the compiler, so special libraries are faster still.', 'More arithmetic per byte moves the kernel to the right in the roofline, where a GPU has most to offer. One thread per element, as in the practice code, is fine for low order. Libraries use a block per element and keep the sweeps in shared memory.')}
<h2>The catch: preconditioning</h2>
<p>Without entries there is no incomplete factorisation and no algebraic multigrid. What remains: the diagonal, Chebyshev smoothers, multigrid in \(p\) or \(h\), or an algebraic method applied to a low-order version of the problem.</p>
<p>On a Pascal GPU a complete matrix-free multigrid solver was 1.5 to 2 times faster than an optimised multicore CPU version, with the best time per unknown at orders 3 to 5; running the V-cycle in single precision gave up to 83 % more [[kronbichler]].</p>
${key('For engineering FEA', 'Most structural codes use linear and quadratic elements, contact and direct solvers. There the gain is smaller, and assembly stays useful. High order pays off for smooth solutions: waves, turbulence, smooth elasticity.')}
${practice('06-fem', 'matrixfree.cpp prints this table on your computer.')}`,
  quiz: [
    { q: 'What is stored in partial assembly?', a: ['The element matrices', 'Geometry and material factors at the quadrature points', 'Nothing'], right: 1, why: 'The basis functions are known, so only D has to be kept.' },
    { q: 'Why does the assembled matrix win at p = 1?', a: ['It has few entries per row, and the sweeps have little to factorise', 'It uses less precision', 'It needs no memory'], right: 0, why: 'For linear elements both store about the same, and the matrix needs less arithmetic.' } ] },

{ id: 'mixed', title: 'Mixed precision', minutes: 9,
  body: t`
<p class="lead">Do most of the work with short numbers and correct the result with long ones. The answer is as accurate as if everything had been long.</p>
<h2>Iterative refinement</h2>
$$\begin{aligned}&r=b-Ax&&\text{in FP64}\\&\text{solve }A\,d\approx r&&\text{in FP32, to a few digits}\\&x\leftarrow x+d&&\text{in FP64}\end{aligned}$$
<p>The inner solver may be sloppy. Each round multiplies the error by a factor like \(10^{-4}\), as long as the inner solver makes progress at all.</p>
<h2>Why not simply use float?</h2>
<p>The practice program solves a Poisson problem with 1024² unknowns three ways:</p>
<table class="stack"><thead><tr><th>Method</th><th>Iterations</th><th>Time</th><th>CG believes</th><th>True residual</th></tr></thead><tbody data-rows="mixed"></tbody></table>
<p>Look at the second line. CG updates its residual by a recurrence and never looks back. In float it reports success while the true residual is stuck a million times higher. <b>Always compute the true residual at the end.</b></p>
<p>The mixed version needs more iterations, because every restart forgets the search directions, and is still faster, because each iteration moves half the bytes.</p>
${cmp('Gain up to 2, from memory traffic and from vectors that hold twice as many numbers. For small problems in the cache there may be none.', 'The same factor 2 for sparse work. Much more where FP64 is slow, or for dense factorisations.')}
<h2>Further down</h2>
<p>For dense systems, a factorisation with half-precision tensor cores corrected to double was 4 to 5 times faster than the double-precision solver on a Quadro GV100 and used about 80 % less energy. Plain refinement works when the condition number stays below about \(10^4\); wrapping GMRES around it extends the range [[tensorir]].</p>
<h2>Where to put which precision</h2>
${table(['Part', 'Precision'], [
  ['Residual, dot products, solution', 'FP64'],
  ['Preconditioner, multigrid cycle', 'FP32, sometimes FP16'],
  ['Stored matrix or metric terms for the preconditioner', 'FP32'],
  ['Time and coordinates', 'FP64, or offsets in FP32'] ])}
${practice('10-mixed', 'Try 128², 512² and 1024² and see when it starts to pay.')}`,
  quiz: [
    { q: 'What must be computed in high precision for refinement to work?', a: ['The preconditioner', 'The residual b − Ax', 'The search direction'], right: 1, why: 'It contains the small difference that the next correction is made from.' },
    { q: 'CG in float reports a residual of 10⁻¹¹. What do you conclude?', a: ['The solution is that accurate', 'Nothing until the true residual is computed', 'Float is enough'], right: 1, why: 'The recurrence drifts away from the true residual at about 10⁻⁵ to 10⁻⁷.' } ] },

{ id: 'multi', title: 'Many GPUs', minutes: 11,
  body: t`
<p class="lead">One GPU runs out of memory before it runs out of ideas. With several, the question is no longer how fast they compute but how well they hide their conversation.</p>
<h2>Cut the domain, keep a halo</h2>
<p>Each GPU owns a part of the mesh plus a copy of the neighbours' edge cells, the <b>halo</b>. After each step the halos are refreshed.</p>
${drawing('halo', 'Compute the edge cells first, start the inner cells, exchange the edges while the inner cells are being computed.')}
${code(`compute_edges();                    // small kernels
start_inner();                      // large kernel, does not need the halo
MPI_Irecv(halo...); MPI_Isend(edges...);
MPI_Waitall(...);                   // meanwhile the GPU works
wait_for_inner();`)}
<p>If the exchange is shorter than the inner kernel, it costs nothing.</p>
<h2>Surface against volume</h2>
<p>A cube of \(n^3\) cells sends \(6n^2\). Computing takes time \(\sim n^3\), talking \(\sim n^2\). The larger the part, the smaller the share.</p>
${chart('halo')}
<h2>Two ways to scale</h2>
<ul>
<li><b>Strong scaling:</b> same problem, more GPUs. Parts shrink, and at some point the GPUs are neither full nor quiet.</li>
<li><b>Weak scaling:</b> same part per GPU, larger problem. This can go on for long.</li>
</ul>
<p>Published numbers for OpenFOAM's SPUMA port: 65 % strong-scaling efficiency at about 8 million cells per GPU; weak scaling on 20 GPUs of 75 to 85 % with OpenFOAM's multigrid and at least 90 % with AmgX [[spuma]]. As a rule: give each GPU ten million cells or more.</p>
<h2>GPU-aware MPI</h2>
<p>An ordinary MPI library wants host addresses, so each message takes a detour through the host. A GPU-aware library accepts device addresses. In an early test with two nodes the direct way reached 4.18 GB/s and the detour 1.89 [[mpiblog]]. Check yours: <code>ompi_info --parsable --all | grep mpi_built_with_cuda_support:value</code> [[ompi]].</p>
${cmp('One MPI process per core: hundreds of small parts with much halo.', 'One MPI process per GPU: few large parts. Dot products become the bottleneck, since every one waits for all GPUs.')}
${practice('09-multi-gpu', 'The heat solver with MPI. It runs with several processes even without a GPU and gives the exact answer with 1, 2 and 4.')}`,
  quiz: [
    { q: 'Strong scaling stops at 16 GPUs. The kernels are well tuned. What is the likely limit?', a: ['The parts are too small: halo and launch overhead dominate', 'The precision', 'The compiler'], right: 0, why: 'Computing shrinks with the volume of a part, talking only with its surface.' },
    { q: 'Why are the edge cells computed before the inner cells?', a: ['They are more important', 'So that they can travel while the inner cells are computed', 'To avoid a race'], right: 1, why: 'Overlapping hides the communication time.' } ] },

{ id: 'port', title: 'Port an existing code', minutes: 10,
  body: t`
<p class="lead">You have a hundred thousand lines that work. Rewriting them is the wrong project. Moving them step by step is the right one.</p>
<h2>The cycle</h2>
<p>NVIDIA calls it assess, parallelise, optimise, deploy, and repeat [[bestpr]]. In practice:</p>
<ol>
<li><b>Fix the reference.</b> Two or three cases with stored results and tolerances. Without them you will not know when you broke something.</li>
<li><b>Profile on the CPU.</b> List the loops that make up 90 % of the time. Compute the Amdahl limit before you start.</li>
<li><b>Clean the loops</b> while still on the CPU: no writes to shared places, no virtual calls inside, no allocation. This usually speeds up the CPU version too.</li>
<li><b>Port one loop</b> with the least intrusive tool: a parallel algorithm, a directive, or a library solver.</li>
<li><b>Join the islands.</b> Each ported loop next to an unported one causes copies. The gain comes when the <em>whole time step</em> stays on the GPU.</li>
<li><b>Then tune.</b></li>
</ol>
${chart('islands')}
<h2>How OpenFOAM did it</h2>
<p>A good case study, because the code is large and old:</p>
<ul>
<li>Standard C++17 parallel algorithms, so one source builds for CPU and GPU [[foam2606]].</li>
<li>Expression templates merge a chain of field operations into one kernel without temporary fields.</li>
<li>Face loops became cell loops, to avoid races.</li>
<li>A memory pool replaced constant allocation.</li>
<li>Serial smoothers were replaced by parallel ones.</li>
</ul>
<p>Read the details in <a href="#code-openfoam">OpenFOAM</a>.</p>
<h2>Shared memory changes the plan</h2>
<p>On processors where CPU and GPU use one memory, islands cost nothing. AMD engineers offloaded an OpenFOAM solver on the MI300A with about a hundred changed lines [[foamapu]]:</p>
${code(`#pragma omp requires unified_shared_memory
#pragma omp target teams distribute parallel for if(target: n > CUTOFF)
for (label c = 0; c < n; ++c) sA[c] = rA[c] - alpha * AyA[c];`)}
<p>The <code>if</code> keeps short loops on the CPU, where they are faster.</p>
${cmp('Keep it alive: it is your reference, your debugger, and the best place for small cases.', 'Aim for one source for both. Two versions drift apart within months.')}
${key('Do not start with the hardest part', 'First call a GPU library for the linear solver. It proves the tool chain, gives a first number, and tells you how much the rest of the step costs.')}`,
  quiz: [
    { q: 'After porting three of five loops the code is slower than before. Why?', a: ['The GPU is broken', 'The fields travel between host and device around every unported loop', 'The loops are too long'], right: 1, why: 'Islands. It gets better when the neighbours are ported too.' },
    { q: 'What belongs before the first line of GPU code?', a: ['Stored reference results and a profile', 'A new GPU', 'A rewrite in CUDA'], right: 0, why: 'You need to know what is worth porting and whether it is still right.' } ] },

{ id: 'nets', title: 'Why neural networks run on the same chip', minutes: 10,
  body: t`
<p class="lead">Graphics cards became the engine of artificial intelligence by accident of arithmetic. Seen from a solver, a neural network is a pleasant workload.</p>
<h2>A layer is a matrix product</h2>
$$Y=\sigma(XW+b),\qquad X\in\mathbb R^{\text{batch}\times n},\;W\in\mathbb R^{n\times m}$$
<p>\(2\,\text{batch}\cdot n\cdot m\) operations on \(\text{batch}\cdot n+n\cdot m+\text{batch}\cdot m\) numbers. With batch, \(n\) and \(m\) all 1024 in single precision that is 170 operations per byte. A stencil has a quarter. In the roofline the network sits at the far right, under the flat part.</p>
${chart('roofline-nets')}
${table(['', 'Sparse solver', 'Neural network'], [
  ['Limited by', 'memory bandwidth', 'arithmetic'],
  ['Precision', 'FP64, some FP32', 'FP32, FP16, FP8 and less'],
  ['Access', 'irregular', 'dense blocks'],
  ['Special hardware', 'none', 'tensor cores: whole small matrix products per instruction'] ])}
<p>That is why new GPUs gain far more in low-precision matrix products than in bandwidth or FP64, and why your solver does not speed up by the factor on the box.</p>
<h2>Training is a time loop</h2>
<p>One training step is: predict, compare, run backwards for the gradient, update.</p>
$$\theta\leftarrow\theta-\eta\,\nabla_\theta L(\theta)$$
<p>It has the same hygiene rules as a solver: keep the data on the GPU, avoid copies in the loop, time only after waiting.</p>
<h2>What this means for simulation</h2>
<ul>
<li>Methods that look like dense products gain most: high-order elements, batched small blocks, spectral methods.</li>
<li>Machine learning libraries are free, well tuned array compilers. JAX and PyTorch can run a solver, and give you derivatives as a present.</li>
<li>Google researchers wrote a full flow solver in TensorFlow for TPUs, chips without fast FP64, and scaled it to 2048 cores [[tpu]].</li>
</ul>
${cmp('Fine for small networks and for running a trained one. Training on many cores is limited by arithmetic speed.', 'The usual place for training, because dense low-precision products are what the chip is built for.')}
<p>New to neural networks? The sister course <a href="https://vinhdxnguyen.github.io/Learning-PINNs/" target="_blank" rel="noopener">Learning PINNs</a> builds one from zero and trains it in your browser.</p>`,
  quiz: [
    { q: 'Why does a dense matrix product reach the peak of a GPU while a stencil does not?', a: ['It uses more memory', 'It does many operations per number loaded', 'It has no loops'], right: 1, why: 'High operational intensity puts it under the flat part of the roofline.' },
    { q: 'A new GPU is ten times faster in FP8. What does your FP64 stencil solver gain?', a: ['Ten times', 'About the ratio of memory bandwidths', 'Five times'], right: 1, why: 'The stencil waits for memory, not for arithmetic.' } ] },

{ id: 'surrogates', title: 'Networks beside the solver', minutes: 13,
  body: t`
<p class="lead">Three ways to combine learning with simulation, one experiment that puts the most tempting idea to the test, and how to read speed claims.</p>
<h2>Three roles</h2>
${table(['Role', 'What it learns', 'Good for', 'Watch out for'], [
  ['Physics-informed network', 'one solution, from the equation itself [[raissi]]', 'inverse problems, sparse measurements', 'slower than a solver for ordinary forward problems'],
  ['Surrogate or neural operator', 'the map from input fields to solutions, from many solved cases [[fno]]', 'thousands of similar queries, design studies', 'no error bound, weak outside the training range'],
  ['Network inside the solver', 'a correction, closure or preconditioner', 'coarse grids that behave like fine ones [[kochkov]]', 'must stay stable over many steps'] ])}
<h2>An experiment: let the network guess, let CG finish</h2>
<p>It sounds perfect. A network predicts the solution in milliseconds, and conjugate gradients remove the remaining error, so the result is as reliable as ever. We tried it.</p>
<ul>
<li><b>Problem:</b> \(-\nabla\cdot(k\nabla u)=1\) on 64² cells with random conductivity \(k\).</li>
<li><b>Data:</b> {{ai.train|0}} cases for training, {{ai.test|0}} new ones for the test, all from a direct solver.</li>
<li><b>Network:</b> Fourier neural operator. Input: \(\log k\) and the two coordinates. {{ai.layers|0}} Fourier layers of width {{ai.width|0}} with {{ai.modes|0}} modes per direction, GELU activation, then a layer of 64. Output: \(u\). {{ai.parameters|0}} real parameters.</li>
<li><b>Training:</b> mean relative L2 error, Adam from 2 × 10⁻³ with a cosine schedule, {{ai.steps|0}} steps of {{ai.batch|0}} cases, FP32, {{ai.training_seconds|m}} minutes on four CPU cores.</li>
</ul>
${chart('fno-history')}
<div class="facts"><div><b>{{ai.error_mean|%}}</b>mean error of the guess on new cases</div><div><b>{{ai.iterations_zero|0}}</b>CG iterations from zero</div><div><b>{{ai.iterations_guess|0}}</b>CG iterations from the guess</div></div>
<p><b>The guess looks excellent and saves almost nothing.</b> Two reasons:</p>
<ol>
<li>CG reduces the error by a constant factor per iteration. Going from 100 % to 4 % is a small part of the way to 10⁻⁸.</li>
<li>Solvers feel the <em>residual</em>. The guess is close in value but rough in its second derivatives: its residual is {{ai.guess_residual|1}} times the right-hand side, worse than starting from zero.</li>
</ol>
<p>And a sparse direct solver needs {{ai.ms_direct|1}} ms per case here, about as long as the network ({{ai.ms_network|1}} ms). The surrogate starts to pay when a few per cent of error are fine, when the solver is expensive, and when many queries share the cost of training.</p>
<h2>What works better</h2>
<p>Learn the <b>preconditioner</b> instead of the start. It acts in every iteration, and a wrong one costs time but never accuracy. A graph network that writes a sparse approximate inverse cut GPU solution times by 40 to 53 % in one study. Applying it takes two sparse products, with nothing to wait for [[neuralspai]].</p>
<h2>How to read "1000 times faster"</h2>
<p>A review of 76 papers that claimed to beat a standard solver found that 60 of them, 79 %, had compared with a weak one. Repeated with strong opponents, the solver won in 7 of 10 cases [[mcgreivy]]. Two rules from that review:</p>
<ul>
<li>Compare at equal accuracy or at equal time. Coarsen the solver until it is as inaccurate as the network.</li>
<li>Use a method that is good for that equation, on hardware that suits it.</li>
</ul>
<p>Add a third: count training data and training time.</p>
<h2>Do it at scale: PhysicsNeMo</h2>
<p>NVIDIA's open framework collects such models and training tools. See <a href="#code-physicsnemo">PhysicsNeMo</a>.</p>
${practice('11-ai', 'learned_start.py: the whole experiment in one file.')}`,
  quiz: [
    { q: 'Why did a guess with 4 % error save so few iterations?', a: ['The network was too small', 'CG needs many more digits, and the guess had a large residual', 'CG ignores the start'], right: 1, why: 'Each iteration gains a fixed factor, so one or two digits are a small head start.' },
    { q: 'A paper compares a network at 3 % error with a solver at 10⁻⁶. What is wrong?', a: ['Nothing', 'The accuracies differ; a much coarser solver run would also give 3 %', 'Networks have no error'], right: 1, why: 'Compare at equal accuracy.' } ] },

{ id: 'differentiable', title: 'Differentiate the solver', minutes: 10,
  body: t`
<p class="lead">If a program can tell you how its result changes with every input, you can optimise shapes, fit material data and find hidden sources. GPUs and machine learning tools made such programs easy to write.</p>
<h2>The adjoint in one paragraph</h2>
<p>A simulation is a chain \(u_{n+1}=f(u_n,\theta)\) with a final number \(J(u_N)\). For the gradient with respect to all parameters, run the chain rule backwards:</p>
$$\lambda_N=\frac{\partial J}{\partial u_N},\qquad \lambda_n=\left(\frac{\partial f}{\partial u}\right)^{\!T}\!\lambda_{n+1},\qquad \frac{dJ}{d\theta}=\sum_n\left(\frac{\partial f}{\partial\theta}\right)^{\!T}\!\lambda_{n+1}$$
<p>One backward run gives the derivative with respect to <em>all</em> parameters. This is the adjoint method of CFD and FEA, and it is the same thing as backpropagation.</p>
<h2>Try it: find a hidden heat source</h2>
<p>{{inv.unknowns|0}} unknown source values, 64 sensors, three moments in time, 0.2 % noise. The solver is the explicit scheme of lesson 6, written in JAX.</p>
${code(`def loss(source):
    return jnp.sum((simulate(source) - data)**2) + 1e-5 * roughness(source)

value, gradient = jax.value_and_grad(loss)(guess)`)}
<div class="facts"><div><b>{{inv.cost|1}}</b>simulations' worth of time for the full gradient</div><div><b>{{inv.fd|0}}</b>simulations with finite differences</div><div><b>{{inv.error|%}}</b>error of the recovered source</div></div>
<p>The automatic gradient agreed with a central difference in all digits shown. The strongest point was found at ({{inv.x|2}}, {{inv.y|2}}); the true place is (0.30, 0.60).</p>
<h2>The price: memory</h2>
<p>The backward run needs the states of the forward run. For \(N\) steps that is \(N\) fields, and GPU memory is short. <b>Checkpointing</b> stores a few states and recomputes the rest: more time, far less memory. For steady problems it is simpler: only the converged state is needed, plus one linear solve with \(A^T\).</p>
<h2>Learning through the solver</h2>
<p>If the solver can be differentiated, a network can sit <em>inside</em> it and be trained on the final result. Kochkov and co-authors trained a network that corrects the interpolation in a coarse finite volume code and matched the accuracy of grids 8 to 10 times finer in each direction, 40 to 80 times faster in their 2D tests on a TPU core [[kochkov]]. The later review counts work of this kind among the claims that need stronger opponents [[mcgreivy]].</p>
<h2>Tools</h2>
<p>Warp differentiates simulation kernels written in Python [[warp]]. JAX-FEM is a finite element code on JAX, with elasticity, hyperelasticity and plasticity [[jaxfem]].</p>
${cmp('Adjoint CFD on CPUs is decades old and mature. Hand-written adjoints use little memory.', 'Automatic derivatives of kernels cost one to a few extra runs. Memory, not speed, sets the limit.')}
${practice('11-ai', 'inverse_heat.py runs in seconds on any computer.')}`,
  quiz: [
    { q: 'A design has 5000 parameters and one objective. How many extra runs for the gradient with the adjoint?', a: ['5000', 'About one or a few', '2500'], right: 1, why: 'The backward run delivers all derivatives at once.' },
    { q: 'What is the main cost of differentiating a long time loop on a GPU?', a: ['Storing the forward states', 'The arithmetic', 'Double precision'], right: 0, why: 'Checkpointing trades some of that memory for recomputation.' } ] },

{ id: 'verify', title: 'Trust the result', minutes: 9,
  body: t`
<p class="lead">A fast wrong answer is worse than a slow right one. GPU codes fail in ways that CPU codes do not, so test them differently.</p>
<h2>Four levels of testing</h2>
<ol>
<li><b>Kernel against reference.</b> Same input through CPU and GPU, compare value by value. Allow a tolerance: GPUs merge a multiplication and an addition into one operation with one rounding, so the last bits differ even when both are right.</li>
<li><b>Exact discrete solution.</b> As in the heat lesson: a case where the <em>scheme</em> has a known answer, checked to rounding error.</li>
<li><b>Order of convergence.</b> Choose a smooth \(u\), compute the source term that makes it a solution, solve on three meshes. The error must fall like \(h^p\). One wrong coefficient changes \(p\).</li>
<li><b>Benchmark.</b> Compare with published values, as the cavity does with Ghia's table.</li>
</ol>
<h2>Same input, different output</h2>
<p>Parallel sums depend on the order of arrival. Differences between runs can exceed the tight tolerances of some test suites, while deterministic versions often cost little [[nonassoc]]. In a chaotic flow such small differences grow until two runs show different eddies with the same statistics; the authors of SPUMA report exactly that [[spuma]].</p>
${table(['Compare', 'Do not compare'], [
  ['Residuals, integrals, mean values, spectra', 'Single velocities in a turbulent field after a long time'],
  ['With a tolerance from the precision and the condition number', 'Bit by bit'],
  ['Conserved quantities: mass, energy', 'Only pictures'] ])}
<h2>Report so that others can repeat it</h2>
<ul>
<li>Both hardware names, number of CPU cores used, compiler and flags.</li>
<li>Precision, problem size, stopping criterion.</li>
<li>What the time includes: copies, setup, output.</li>
<li>Time to solution, not only the best kernel.</li>
</ul>
${key('What this course claims', 'All timings shown here come from CPUs with four virtual cores. The GPU kernels were compiled for NVIDIA and AMD and their logic was run on the CPU, but <b>no CUDA or HIP timing was measured</b>. GPU speeds are quoted from the sources beside them, or measured on your own device by the <a href="#lab">lab</a>. More in <a href="#about">How this was made</a>.')}
${cmp('Reproducible with one thread, or with a fixed number of threads and static scheduling.', 'Reproducible only if every sum has a fixed order. Libraries offer such modes; they cost some speed.')}`,
  quiz: [
    { q: 'GPU and CPU results differ by 10⁻¹⁶ relative. What do you do?', a: ['Search for the bug', 'Accept it: rounding and merged operations explain it', 'Switch to float'], right: 1, why: 'One merged multiply-add rounds once instead of twice.' },
    { q: 'What does a convergence study find that a benchmark may miss?', a: ['A slow kernel', 'A small error in a coefficient that lowers the order', 'A race'], right: 1, why: 'The result may look plausible on one mesh. The slope over three meshes does not lie.' } ] },
];
