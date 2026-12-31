// Level 2. You can write a kernel; now make it fast and use it for real methods.
import { cmp, key, note, code, chart, drawing, practice, table } from './parts.js';
const t = String.raw;

export default [
{ id: 'memory', title: 'Memory decides', minutes: 10,
  body: t`
<p class="lead">In most simulation kernels the arithmetic is almost free. The speed is set by how many useful bytes arrive per second.</p>
<h2>The memory of a GPU</h2>
${table(['Memory', 'Who sees it', 'Typical size', 'Use'], [
  ['Registers', 'one thread', 'a few dozen numbers', 'local variables'],
  ['Shared memory', 'one block', 'tens of kB', 'cooperation, small tables, your own cache'],
  ['L2 cache', 'the whole GPU', 'tens of MB', 'automatic'],
  ['Global memory', 'the whole GPU', 'GB', 'your fields'],
  ['Host memory', 'the CPU', 'more GB, far away', 'input and output'] ])}
<h2>Neighbours travel together</h2>
<p>Global memory is not delivered number by number but in pieces of 32 bytes: four doubles or eight floats. The 32 threads of a warp issue their reads together, and the hardware <b>coalesces</b> them into as few pieces as possible [[bestpr]]. If 32 threads read 32 neighbouring doubles, 8 pieces do. If each thread reads something far from the others, 32 pieces travel and three quarters of every piece is thrown away.</p>
${chart('stride')}
<h2>Layout: SoA or AoS</h2>
<p>Suppose every cell carries \(\rho,u,v,p\). Two layouts are natural:</p>
${drawing('layout', 'Array of structures keeps a cell together. Structure of arrays keeps a quantity together, so neighbouring threads read neighbouring numbers.')}
${cmp('One core walks through cells one after another, so AoS brings the whole cell with one cache line. But a vector unit wants neighbours of the <em>same</em> quantity, and then SoA wins here too.', 'Neighbouring threads work on neighbouring cells and read the same quantity at the same time. SoA is the default choice.')}
<p>The lattice Boltzmann program of this course can be built both ways by changing one line. Here on the <em>CPU</em>, with vector units in use, SoA ran at {{lbm.soa|0}} and AoS at {{lbm.aos|0}} million cell updates per second. Libraries such as Kokkos choose the layout for you: the last index runs fastest on a CPU, the first on a GPU [[kokkos]].</p>
<h2>Four habits</h2>
<ul>
<li>Let the index inside the block run along contiguous memory.</li>
<li>Do not load what you can compute cheaply. A 7-point Laplacian on a regular grid needs no stored matrix.</li>
<li>Merge kernels that read the same fields.</li>
<li>Renumber unstructured meshes so that neighbours in space are neighbours in memory. In <a href="#faces">Finite volume faces</a> you will see what a bad numbering costs.</li>
</ul>
${practice('07-lbm', 'Build with -DSOA=0 and -DSOA=1 and compare.')}`,
  quiz: [
    { q: '32 threads each read one double, 8 doubles apart. How much of the delivered data is used?', a: ['All', 'A quarter', 'One eighth'], right: 1, why: 'Each read needs its own 32-byte piece, and 8 of its 32 bytes are used.' },
    { q: 'Which layout do you choose for a GPU field with five quantities per cell?', a: ['Array of structures', 'Structure of arrays', 'It never matters'], right: 1, why: 'Threads of a warp then read contiguous memory.' } ] },

{ id: 'roofline', title: 'The roofline', minutes: 9,
  body: t`
<p class="lead">One picture tells you the best speed a kernel can reach on a machine, before you tune anything.</p>
<h2>Two limits</h2>
<p>A kernel does \(F\) floating-point operations and moves \(D\) bytes to and from memory. Its <b>operational intensity</b> is \(I=F/D\). A machine has a peak speed \(P\) and a memory bandwidth \(B\). Then [[roofline]]</p>
$$\text{speed}\;\le\;\min(P,\;B\,I)$$
<p>Left of the bend, memory is the limit; right of it, arithmetic. The bend sits at \(I=P/B\), the <b>machine balance</b>.</p>
${chart('roofline')}
<h2>Count your kernel</h2>
<p>Five-point heat stencil in double precision:</p>
<ul>
<li>6 operations per cell.</li>
<li>One new value read (8 bytes; the other neighbours are still in the cache) and one value written (8 bytes). A CPU usually reads the cache line before it writes it: 8 bytes more.</li>
<li>So \(I=6/24=0.25\) on the CPU and up to \(6/16=0.375\) on a GPU.</li>
</ul>
<p>On the course computer the memory delivers {{roof.bandwidth|0}} GB/s, so the ceiling is {{roof.bandwidth|0}}/24 = {{roof.heatlimit|1}} billion cells per second. Measured with 4096² cells: {{heat.bigG|1}}. That kernel has little left to gain from cleverer arithmetic; only less traffic helps.</p>
<h2>Measured, not promised</h2>
<p>Practice 12 finds your own roofline. It reads a number, does \(K\) multiply-adds with it and writes it back. This is what the course computer gave:</p>
${chart('roofline-measured')}
${cmp('Balance of the course computer: {{roof.balance|1}} operations per byte. The best of {{roof.peak|0}} Gflop/s needs kernels that compute a lot per number.', 'H200 in double precision: 34 000 / 4800 = 7 operations per byte. Sparse products and stencils live far to the left. High-order elements, dense blocks and neural networks live on the right.')}
<h2>Typical places</h2>
<p>The original paper gives 0.17 to 0.25 operations per byte for sparse matrix-vector products, 0.33 to 0.5 for its stencil and 0.7 to 1.07 for a lattice Boltzmann method [[roofline]].</p>
${key('Why benchmarks disagree', 'The TOP500 list measures dense algebra, on the right of the picture. The HPCG list measures a conjugate gradient solver, on the left. In November 2026 El Capitan reached 1809 Pflop/s in the first and 17.4 in the second: about 1 % [[top500]] [[hpcg]]. Your solver looks like the second.')}
${practice('12-roofline', 'Measure the roofline of your CPU and GPU.')}`,
  quiz: [
    { q: 'A kernel has I = 0.25 flop/byte. The GPU has 4800 GB/s and 34 000 Gflop/s. What is the ceiling?', a: ['34 000 Gflop/s', '1200 Gflop/s', '19 200 Gflop/s'], right: 1, why: '4800 × 0.25 = 1200, only 3.5 % of the peak.' },
    { q: 'Your kernel already runs at 90 % of the sloping part. What helps?', a: ['Fewer operations', 'Moving fewer bytes per result', 'A higher clock rate of the cores'], right: 1, why: 'On the slope only traffic counts: smaller numbers, less to load, merged loops.' } ] },

{ id: 'numbers', title: '32 or 64 bits', minutes: 8,
  body: t`
<p class="lead">Single precision doubles the number of values per second, and on many GPUs much more than that. Whether you may use it is a question of numerical analysis, not of taste.</p>
${table(['Format', 'Bytes', 'Relative rounding error', 'Digits'], [
  ['FP64, double', '8', '1.1 × 10⁻¹⁶', '16'], ['FP32, float', '4', '6.0 × 10⁻⁸', '7'], ['FP16, half', '2', '4.9 × 10⁻⁴', '3'] ])}
<h2>Where it breaks</h2>
<p><b>Adding little to much.</b> When a sum has grown to 14 and the next term is \(10^{-6}\), a float cannot hold the change. In the practice program a plain float sum of a million terms is wrong by {{dot.floaterror|e}} in {{dot.ref|1}}; the double sum by {{dot.double|e}}.</p>
<p><b>Subtracting equals.</b> Pressure differences on a background of 10⁵ Pa, or strains from two large displacements, lose their leading digits [[goldberg]]. Store the difference from a reference instead of the value itself.</p>
<p><b>Solving linear systems.</b> The error grows with the condition number \(\kappa\). As a rule of thumb you lose \(\log_{10}\kappa\) digits. A fine mesh with \(\kappa=10^6\) leaves one digit of a float.</p>
<h2>Where it works</h2>
<p>Explicit time steps whose discretisation error is far above \(10^{-7}\) are usually fine. For the lattice Boltzmann method, 32-bit numbers were nearly as accurate as 64-bit numbers in almost all tests, <em>if</em> the code stores \(f_i-w_i\) instead of \(f_i\) [[lehmann]]. The lab does that. The practice program does not, and its mass drifts by {{lbm.massfloat|e}} in float against {{lbm.mass|e}} in double.</p>
<h2>What the hardware gives</h2>
${chart('fp64')}
${cmp('FP64 runs at half the speed of FP32: twice the bytes, half as many per vector.', 'From half the speed down to one sixtieth. Check the FP64 line of the data sheet before you plan a double-precision solver.')}
<p>Some new GPUs reach high FP64 numbers for matrix products by running several passes on low-precision units. NVIDIA lists Rubin at 33 Tflop/s for ordinary FP64 and 200 for matrix products by this method [[rubin]]. Stencils and sparse products get the first number.</p>
${note('In C++, write <code>0.5f</code> in float code. A plain <code>0.5</code> is a double and silently pulls the whole expression up to 64 bits.')}
${practice('03-reduction', 'Build with <code>make PRECISION=float</code> and compare the errors.')}`,
  quiz: [
    { q: 'What is the safest first step towards single precision?', a: ['Switch everything and look at the plot', 'Keep sums and residuals in double, test the rest against a known answer', 'Use half precision'], right: 1, why: 'Sums and residuals are where the digits get lost, and they cost little.' },
    { q: 'A strain is computed from displacements near 1 m with differences near 1 µm, in float. Relative error?', a: ['About 10⁻⁷', 'About 10 %', 'Zero'], right: 1, why: 'Rounding of 1 m is about 6 × 10⁻⁸ m, some 6 % of a micrometre, and two values are involved.' } ] },

{ id: 'sparse', title: 'Sparse matrices', minutes: 10,
  body: t`
<p class="lead">Implicit CFD and FEA end in \(Ax=b\) with a matrix that is almost empty. The product \(y=Ax\) is the workhorse, and its speed depends on how you store the few entries.</p>
<h2>CSR: the standard</h2>
<p>Values and column numbers row after row, plus the start of each row.</p>
${code(`for (int e = start[r]; e < start[r+1]; ++e)
    sum += val[e] * x[col[e]];`)}
<p>Per entry: 12 bytes loaded in double precision, 2 operations. That is \(I\approx0.17\) at best, plus the reads of \(x\), which jump around.</p>
${cmp('CSR fits well: a core reads one row from left to right.', 'With one thread per row, neighbouring threads read entries that lie a whole row apart, and long rows keep a warp busy while short ones wait [[bell]].')}
<h2>ELL and SELL-C-σ</h2>
${drawing('formats', 'ELLPACK pads all rows to the longest and stores column by column. SELL-C-σ does it in slices of C rows, after sorting the rows by length inside windows of σ rows.')}
<p>ELLPACK gives perfect access for a warp, but one long row ruins it. SELL-C-σ pads only within a slice. With \(C=32\) it matches a warp, and the same data suit the vector units of a CPU [[sell]]. The share of useful entries is</p>
$$\beta=\frac{N_\text{nz}}{\sum_i C\,\ell_i},\qquad \ell_i=\text{longest row in slice }i$$
<h2>What one long row does</h2>
<p>The practice matrix is a 5-point Laplacian with {{spmv.rows|0}} rows, and 5 rows in a thousand get 60 extra entries, as contact or constraint equations do:</p>
<table class="stack"><thead><tr><th>Format</th><th>Useful entries</th><th>Memory</th></tr></thead><tbody data-rows="spmv"></tbody></table>
<p>Sorting inside windows of 4096 rows removed almost all padding. Sorting globally would do no better here and would scatter the reads of \(x\).</p>
<h2>Do not store it at all?</h2>
<p>On structured grids the entries are known, and a stencil needs no matrix. For high-order elements see <a href="#matrixfree">High order without a matrix</a>.</p>
${note('In production use a library: cuSPARSE, rocSPARSE, oneMKL or Kokkos Kernels. Write your own to understand it, or when your matrix has a structure that the library does not know, such as small dense blocks.')}
${practice('04-sparse', 'All three formats, checked against the CPU result.')}`,
  quiz: [
    { q: 'Why is ELLPACK stored column by column?', a: ['To save memory', 'So that the 32 threads of a warp read neighbouring entries', 'Because Fortran does it'], right: 1, why: 'Thread k reads entry e of row k; the entries of neighbouring rows lie side by side.' },
    { q: 'What does σ control in SELL-C-σ?', a: ['The slice height', 'The window in which rows are sorted by length', 'The precision'], right: 1, why: 'Larger σ means less padding but may scatter the accesses to x.' } ] },

{ id: 'cg', title: 'Conjugate gradients', minutes: 10,
  body: t`
<p class="lead">For symmetric positive definite systems, pressure equations and linear elasticity among them, this is the first solver to run on a GPU: it consists of operations you already know.</p>
<h2>The algorithm</h2>
<p>With a preconditioner \(M\approx A\) [[shewchuk]]:</p>
$$\begin{aligned}
&r=b-Ax,\quad z=M^{-1}r,\quad p=z\\
&\textbf{repeat}\\
&\quad q=Ap\\
&\quad \alpha=(r^Tz)/(p^Tq)\\
&\quad x\leftarrow x+\alpha p,\quad r\leftarrow r-\alpha q\\
&\quad z=M^{-1}r\\
&\quad \beta=(r^Tz)_\text{new}/(r^Tz)_\text{old}\\
&\quad p\leftarrow z+\beta p
\end{aligned}$$
<p>One matrix product, three vector updates, two or three dot products, and the preconditioner.</p>
${cmp('All steps are cheap to start. For small systems the vectors sit in the cache.', 'Each step is a kernel launch, and each dot product must return a number to the CPU, which waits for it. With few unknowns this waiting dominates. Below some ten thousand unknowns a GPU often loses.')}
<h2>How many iterations?</h2>
<p>The error in the energy norm falls at least as fast as</p>
$$\|e_k\|_A\le 2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k\|e_0\|_A$$
<p>For second-order problems \(\sqrt\kappa\sim1/h\). Halve the mesh size and the number of iterations doubles. The practice program solves \(-\nabla^2u=1\) in a cube; the count without preconditioner grows as predicted:</p>
${chart('cg-iterations')}
<p>So a faster machine alone does not save you. The <b>preconditioner</b> does, and the good ones are hard to run in parallel. That is the topic of <a href="#multigrid">Preconditioners that fit a GPU</a>.</p>
${note('Dividing by the diagonal (Jacobi) is perfectly parallel but does nothing at all when all diagonal entries are equal, as on a uniform grid. It helps when coefficients or cell sizes vary.')}
<h2>Fewer trips to the host</h2>
<ul>
<li>Leave α and β on the GPU and let the next kernel read them there.</li>
<li>Check the residual every tenth iteration, not every time.</li>
<li>Merge the vector updates of \(x\) and \(r\) with the dot product \(r^Tr\) into one kernel: the data are loaded only once.</li>
</ul>
${practice('05-cg', 'CG with three preconditioners on CPU and GPU, written once for both.')}`,
  quiz: [
    { q: 'The mesh size is halved in a 3D Poisson problem. How does the time of plain CG change?', a: ['8 times', '16 times', '64 times'], right: 1, why: '8 times the unknowns and about twice the iterations.' },
    { q: 'What limits CG on a GPU for small systems?', a: ['Memory bandwidth', 'Launching kernels and waiting for dot products', 'Double precision'], right: 1, why: 'The kernels finish in microseconds; the round trips do not shrink with the problem.' } ] },

{ id: 'assembly', title: 'Finite element assembly', minutes: 10,
  body: t`
<p class="lead">Computing element matrices is a gift to a GPU: thousands of equal, independent tasks. Adding them up is not, because neighbouring elements share nodes.</p>
<h2>The easy half</h2>
<p>For a linear triangle in plane stress, with thickness \(t\) and area \(A\):</p>
$$K_e=t\,A\;B^TDB,\qquad D=\frac{E}{1-\nu^2}\begin{bmatrix}1&\nu&0\\\nu&1&0\\0&0&\tfrac{1-\nu}{2}\end{bmatrix}$$
<p>One thread per element, only coordinates to load, no communication.</p>
<h2>The hard half</h2>
$$K=\sum_e P_e^T K_e P_e$$
<p>Two elements at one node add to the same entries: the race of <a href="#races">Races, barriers and lost updates</a>. The usual ways out:</p>
${drawing('colours', 'Elements of one colour share no node, so one colour can be assembled at once.')}
${table(['Way', 'Idea', 'Price'], [
  ['Colouring', 'one launch per colour', 'neighbours in memory get different colours, so caches help little'],
  ['Atomic additions', 'all at once, hardware protects every addition', 'none if collisions are rare'],
  ['Work by row or entry', 'each thread owns one entry and computes what it needs', 'element work is repeated'],
  ['No assembly', 'apply \\(K\\) element by element', 'needs a solver that never looks at entries'] ])}
<p>Which is best has changed over the years. On the GPUs of 2010 colouring lost clearly to schemes with shared memory [[cecka]]. On later hardware atomic additions handle the shared nodes well [[kronbichler]], and they are the simplest to write.</p>
<h2>Try all three</h2>
<p>The practice program assembles {{asm.elements|0}} triangles serially, by {{asm.colours|0}} colours and with atomics. The matrices agree to {{asm.difference|e}}. It then runs the <b>patch test</b>: a linear displacement field must give zero force at every inner node. A wrong sign or a lost update cannot pass it.</p>
${cmp('One core has no race at all and needs no colours. With many cores, giving each a compact part of the mesh beats colouring.', 'Compute the position of each element entry in the matrix <em>once</em> (the slot array) and keep it. Searching the row for every addition would cost more than the element itself.')}
${key('Nonlinear and moving problems', 'If the mesh topology stays, only the values change. The pattern, the colours and the slots are computed once on the CPU and reused in every Newton step.')}
${practice('06-fem', 'assembly.cpp: elasticity, three ways, with a patch test.')}`,
  quiz: [
    { q: 'What does the patch test check?', a: ['The speed of the assembly', 'That a constant strain state is reproduced exactly', 'That the mesh is fine enough'], right: 1, why: 'Linear elements must reproduce it on any mesh, so any deviation is a bug.' },
    { q: 'Why can all element matrices be computed at once?', a: ['Each needs only its own nodes and material', 'They are symmetric', 'They are small'], right: 0, why: 'No element needs a result of another.' } ] },

{ id: 'faces', title: 'Finite volume faces', minutes: 9,
  body: t`
<p class="lead">Codes such as OpenFOAM loop over faces, not cells. The loop is elegant, saves half the work, and is exactly wrong for a GPU.</p>
<h2>The face loop</h2>
<p>For each inner face the mesh stores an <b>owner</b> cell and a <b>neighbour</b> cell. The flux through the face leaves one and enters the other:</p>
${code(`for (int f = 0; f < faces; ++f) {
    double flux = coef[f] * (x[neighbour[f]] - x[owner[f]]);
    y[owner[f]]     += flux;
    y[neighbour[f]] -= flux;      // two faces of one cell can collide
}`)}
${drawing('faceloop', 'Left: faces write to cells, and several faces meet in one cell. Right: each cell reads its faces and writes only to itself.')}
<h2>The cell loop</h2>
${code(`for (int c = 0; c < cells; ++c) {
    double sum = 0;
    for (int e = start[c]; e < start[c+1]; ++e)
        sum += coef[e] * (x[other[e]] - x[c]);
    y[c] = sum;                   // mine alone
}`)}
<p>Every face is now computed twice, and nobody collides. More arithmetic, no waiting.</p>
<h2>Measured on a CPU</h2>
<p>One million cells, double precision, four cores:</p>
${chart('faces')}
<p>Even on the CPU the cell loop wins as soon as several cores work, and protecting the face loop with atomics costs more than it brings. Shuffling the cell numbers makes everything slower: that is the price of a bad mesh numbering.</p>
${cmp('Face loop on one core, domain decomposition with MPI between cores. That is how OpenFOAM has always worked.', 'OpenFOAM v2606 and v2612 replaced face loops by cell loops for this reason, with very small differences in rounding [[foam2606]] [[foam2612]]. The third-party port SPUMA relies on fast atomics where it keeps the face loops [[spuma]].')}
${practice('08-faces', 'Both loops, ordered and shuffled mesh.')}`,
  quiz: [
    { q: 'Why does the cell loop do twice the arithmetic?', a: ['It uses 64-bit numbers', 'Each inner face is computed from both of its cells', 'It loops over two arrays'], right: 1, why: 'The flux is found once for the owner and once for the neighbour.' },
    { q: 'What does good cell numbering improve?', a: ['The number of faces', 'How often neighbouring cells are already in the cache', 'The convergence of CG'], right: 1, why: 'Neighbours in space become neighbours in memory.' } ] },

{ id: 'lbm', title: 'Lattice Boltzmann', minutes: 10,
  body: t`
<p class="lead">If you were to design a flow solver for a GPU, you might arrive at this method: explicit, local, one regular grid, no linear system.</p>
<h2>The idea</h2>
<p>Each cell holds nine numbers \(f_i\): how much fluid moves in each of nine directions (D2Q9). A step has two parts:</p>
$$f_i(\mathbf x+\mathbf c_i,t+1)=f_i(\mathbf x,t)-\frac1\tau\left[f_i-f_i^\text{eq}\right]$$
$$f_i^\text{eq}=w_i\,\rho\left[1+3\,\mathbf c_i\!\cdot\!\mathbf u+\tfrac92(\mathbf c_i\!\cdot\!\mathbf u)^2-\tfrac32\mathbf u^2\right],\qquad \rho=\sum f_i,\quad\rho\mathbf u=\sum f_i\mathbf c_i$$
${drawing('d2q9', 'Streaming moves each number to the neighbour it points to. Collision mixes the nine numbers inside one cell. Weights: 4/9, 1/9, 1/36.')}
<p>For small Mach numbers this gives the Navier-Stokes equations with \(\nu=(2\tau-1)/6\) [[hou]]. The pressure comes from the density, so there is no Poisson equation to solve. The price: speeds must stay well below the lattice sound speed \(1/\sqrt3\), so time steps are small, and curved walls and strong refinement need extra care.</p>
<h2>On the machine</h2>
<p>Per cell and step: 9 numbers read, 9 written. In double precision that is 144 bytes on a GPU and 216 on a CPU that reads before it writes. So the ceiling is</p>
$$\text{updates per second}\le\frac{B}{144\ \text{to}\ 216\ \text{bytes}}$$
<p>The course computer: {{roof.bandwidth|0}} GB/s ÷ 216 = {{lbm.limit|0}} million updates per second. Measured: {{lbm.soa|0}} million. The memory is the limit, as the <a href="#roofline">roofline</a> says.</p>
<h2>Checked against a benchmark</h2>
<p>The practice program computes the lid-driven cavity at Re = 100. At 15 points on the centre line the largest difference from the table of Ghia and co-authors is {{lbm.ghia|4}} of the lid speed [[ghia]].</p>
${chart('cavity')}
<h2>Published speeds</h2>
<p>One code, FluidX3D, on many devices, 3D with 19 directions, 32-bit numbers, empty box [[fluidx3d]]:</p>
${chart('fluidx3d')}
${cmp('Two 96-core server CPUs together reach a quarter of one consumer GPU in this code. The author gives 23 % of the possible bandwidth on that CPU, so a code tuned for CPUs could come closer.', '77 to 85 % of the possible bandwidth. There is little left to gain.')}
${practice('07-lbm', 'The cavity, with both memory layouts.')}
<p>Or watch it live: the <a href="#lab-flow">flow lab</a> is this method in your browser.</p>`,
  quiz: [
    { q: 'Why is the method such a good fit for a GPU?', a: ['It needs no viscosity', 'Collision is local, streaming touches only neighbours, and there is no global system', 'It works only in 2D'], right: 1, why: 'Every cell can be updated independently, with regular memory access.' },
    { q: 'What happens to ν when τ approaches 1/2?', a: ['It goes to zero and the scheme becomes unstable', 'It grows without limit', 'Nothing'], right: 0, why: 'ν = (2τ − 1)/6. High Reynolds numbers push τ towards 1/2.' } ] },

{ id: 'routes', title: 'Nine ways to write one kernel', minutes: 11,
  body: t`
<p class="lead">CUDA is one language among many. The ideas are the same everywhere: which names, how portable, and how much control differ.</p>
<h2>One body, many launches</h2>
<div data-routes></div>
<h2>The words change, the ideas do not</h2>
<div class="scroll"><table><thead><tr><th>CUDA, HIP</th><th>SYCL, OpenCL</th><th>WebGPU</th><th>OpenMP, OpenACC</th></tr></thead><tbody>
<tr><td>thread</td><td>work-item</td><td>invocation</td><td>iteration</td></tr>
<tr><td>block</td><td>work-group</td><td>workgroup</td><td>team, gang</td></tr>
<tr><td>warp</td><td>sub-group</td><td>subgroup</td><td>simd, vector</td></tr>
<tr><td>shared memory</td><td>local memory</td><td>workgroup memory</td><td>private to the team</td></tr>
<tr><td>global memory</td><td>global, USM</td><td>storage buffer</td><td>mapped data</td></tr></tbody></table></div>
<h2>Who runs where</h2>
${table(['Route', 'NVIDIA', 'AMD', 'Intel', 'CPU', 'Kind'], [
  ['CUDA', 'yes', 'no', 'no', 'no', 'vendor language'],
  ['HIP [[hip]]', 'yes', 'yes', 'no', 'no', 'vendor language, almost the same as CUDA'],
  ['SYCL [[sycl]]', 'yes', 'yes', 'yes', 'yes', 'open standard in C++'],
  ['OpenCL', 'yes', 'yes', 'yes', 'yes', 'open standard, kernels as text'],
  ['OpenMP [[ompoff]]', 'yes', 'yes', 'yes', 'yes', 'directives'],
  ['OpenACC [[openacc]]', 'yes', 'with some compilers', 'no', 'yes', 'directives'],
  ['C++17 parallel algorithms [[stdpar]]', 'nvc++', 'with ROCm', 'with oneAPI', 'yes', 'the language itself'],
  ['Kokkos [[kokkos]]', 'yes', 'yes', 'yes', 'yes', 'C++ library'],
  ['WebGPU [[wgsl]]', 'yes', 'yes', 'yes', 'no', 'browsers and phones, 32-bit numbers'] ])}
<h2>The same work, one computer</h2>
<p>All routes below solved the heat problem with 512² cells and 200 steps. No GPU was present, so <b>these times show only that the routes work on a CPU</b>, not which is fastest on a GPU.</p>
${chart('routes-cpp')}
<h2>How to choose</h2>
<ul>
<li><b>You own a large C++ code:</b> parallel algorithms or OpenMP first, Kokkos for a longer life.</li>
<li><b>You want the last 20 % on NVIDIA:</b> CUDA. Keep the kernels thin so that HIP stays within reach.</li>
<li><b>You think in Python:</b> CuPy, Warp or JAX.</li>
<li><b>You must run on everything:</b> Kokkos or SYCL.</li>
</ul>
${cmp('Every route except CUDA, HIP and WebGPU can also produce a CPU version, usually a good one.', 'Portable code runs everywhere, but fast code still needs the right memory layout and block size for each GPU.')}
${practice('13-routes', 'All routes as complete programs, with the build line for each.')}`,
  quiz: [
    { q: 'What is a "work-group" in SYCL?', a: ['The same idea as a CUDA block', 'The same as a warp', 'A list of GPUs'], right: 0, why: 'Threads that run on one core, share local memory and can meet at a barrier.' },
    { q: 'What makes code portable in speed, not only in function?', a: ['Using directives', 'A layout and block size that adapt to the machine', 'Avoiding libraries'], right: 1, why: 'A data layout that is right for a CPU can be wrong for a GPU.' } ] },
];
