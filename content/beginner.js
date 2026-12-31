// Level 1. No GPU knowledge needed.
import { cmp, key, note, code, chart, drawing, practice, table } from './parts.js';
const t = String.raw;

export default [
{ id: 'why', title: 'Why simulations wait', minutes: 7,
  body: t`
<p class="lead">A CFD or FEA run rarely waits for clever mathematics. It waits because very simple arithmetic has to be repeated a very large number of times, and because the numbers have to be fetched from memory first.</p>
<h2>Count the work</h2>
<p>Take the heat equation \(\partial u/\partial t=\alpha\nabla^2u\) on a square grid. One explicit time step replaces every value by a mix of itself and its four neighbours:</p>
$$\begin{aligned}u^{n+1}_{i,j}=(1-4r)\,u^{n}_{i,j}+r\,\big(&u^{n}_{i-1,j}+u^{n}_{i+1,j}\\[-2pt]+\,&u^{n}_{i,j-1}+u^{n}_{i,j+1}\big),\end{aligned}\qquad r=\frac{\alpha\,\Delta t}{h^2}$$
<p>That is 6 operations per cell and step. The method is stable only for \(r\le\tfrac14\), so \(\Delta t\sim h^2\). Halve the mesh size and you have 4 times the cells and 4 times the steps: 16 times the work. In three dimensions it is 32 times.</p>
<h2>What can happen at the same time?</h2>
<p>Every new value depends only on <em>old</em> values. So all cells of a step can be computed in any order, or all at once. This is <b>data parallelism</b>: one instruction, many data. A GPU is a machine built for exactly this.</p>
<p>Not everything has this shape. In a sum, each addition waits for the one before. In forward substitution, row 5 needs row 4. Such steps decide how much a GPU can help, and much of this course is about reshaping them.</p>
${cmp('A few strong cores. Each one finishes a single task quickly. Good when the next step depends on the last.', 'Thousands of weak threads. Each one is slow, all together they finish a pile of equal tasks quickly.')}
<h2>What this course measures</h2>
<p>Claims like "100 times faster" are common. When Intel engineers tuned both sides for 14 kernels in 2010, the average advantage of the GPU was 2.5 times, and two kernels ran faster on the CPU [[lee]]. In 2019 a careful finite element comparison found 1.5 to 2 times against a multicore CPU of the same time [[kronbichler]]. Newer GPUs have pulled further ahead in memory bandwidth, but the lesson holds: ask what the opponent was.</p>
${key('Remember', 'A GPU does not make a simulation faster by itself. It makes many independent, equal pieces of work faster, if the data are already there.')}
<p>You can see it now: the <a href="#lab">lab</a> solves this equation on the CPU and on the GPU of the device in your hand.</p>`,
  quiz: [
    { q: 'You halve the mesh size of a 3D explicit heat solver. How much more work is it?', a: ['8 times', '16 times', '32 times'], right: 2, why: '8 times the cells, and 4 times the steps because the time step shrinks with h².' },
    { q: 'Why can all cells of an explicit step be computed at once?', a: ['Each new value uses only old values', 'The grid is square', 'Addition is fast'], right: 0, why: 'No new value waits for another new value, so the order does not matter.' } ] },

{ id: 'chips', title: 'CPU and GPU side by side', minutes: 9,
  body: t`
<p class="lead">Both chips are made of the same transistors. They spend them differently.</p>
${drawing('anatomy', 'A CPU gives much of its area to caches and control, so that one thread never has to wait. A GPU gives it to arithmetic, and hides waiting by switching to another thread.')}
<h2>Two answers to slow memory</h2>
<p>Fetching a number from main memory takes a few hundred clock cycles. The two designs deal with it in opposite ways.</p>
${cmp('<b class="s">Low latency.</b> Large caches keep recent data close. The core guesses which branch comes next and works ahead.', '<b class="s">High throughput.</b> While one group of threads waits for memory, the core runs another group. Switching costs nothing, because every group keeps its state on the chip [[cudapg]].')}
<p>That is why a GPU needs <em>far more threads than cores</em>. With too few, it has nothing to switch to and stands idle.</p>
<h2>Real numbers</h2>
${table(['', 'AMD EPYC 9965 (CPU) [[epyc]]', 'NVIDIA H200 (GPU) [[h200]]'], [
  ['Independent cores', '192', 'over a hundred, each with room for many hundreds of waiting threads'],
  ['Memory bandwidth', '614 GB/s', '4800 GB/s'],
  ['Memory', 'up to terabytes of DDR5', '141 GB on the package'],
  ['64-bit arithmetic', 'about 14 to 20 Tflop/s (estimate: cores × clock × 32)', '34 Tflop/s'],
  ['32-bit arithmetic', 'about twice that', '67 Tflop/s'],
  ['Power limit', '500 W', '700 W'] ])}
<p>Look at the ratios. In 64-bit arithmetic the GPU leads by about 2. In memory bandwidth it leads by about 8. Most CFD and FEA kernels are limited by bandwidth, so <b>the bandwidth ratio is the first estimate of what a GPU can give you</b>, not the number of cores.</p>
${note('The word "core" is not comparable. What a vendor counts as thousands of "GPU cores" are arithmetic lanes, closer to the lanes of a CPU vector unit. A fair comparison counts a CPU with all cores and vector units in use.')}
<h2>SIMD and SIMT</h2>
<p>A CPU core with AVX-512 adds 8 doubles with one instruction. You see this as a vector instruction: SIMD, single instruction multiple data. A GPU core lets 32 threads execute one instruction together. NVIDIA calls the group a <b>warp</b> and the style SIMT, single instruction multiple threads [[cudapg]]. AMD data centre GPUs use groups of 64 [[hip]]. You write code for one thread, and the hardware bundles them.</p>
${chart('latency')}`,
  quiz: [
    { q: 'What is the best first guess for the gain of a memory-bound solver on a GPU?', a: ['The ratio of core counts', 'The ratio of memory bandwidths', 'The ratio of clock rates'], right: 1, why: 'If fetching data is the limit, the speed follows the bandwidth.' },
    { q: 'How does a GPU core cope with slow memory?', a: ['It guesses the next branch', 'It has a larger cache than a CPU', 'It switches to other threads while some wait'], right: 2, why: 'With enough threads ready, there is always something to compute.' } ] },

{ id: 'setup', title: 'Get a GPU, or do without', minutes: 7,
  body: t`
<p class="lead">You can start today with what you have. Four ways, from nothing to install to your own workstation.</p>
<h2>1. This phone</h2>
<p>The <a href="#lab">lab</a> uses WebGPU, which Safari has supported since version 26 on iPhone, iPad and Mac [[webkit26]]. The kernels you see there are real GPU kernels. Limits: 32-bit numbers only, and short runs.</p>
<h2>2. A free GPU in the browser</h2>
<p>Google Colab runs notebooks on its own computers. The free version sometimes includes a GPU. Google does not promise one, does not publish the limits, and stops a free notebook after at most 12 hours [[colab]].</p>
<p>The practice files come with a notebook that builds and runs everything on such a GPU: <a href="https://colab.research.google.com/github/vinhdxnguyen/Learning-GPU/blob/main/practice/run_on_a_gpu.ipynb" target="_blank" rel="noopener">open it in Colab</a>, choose <b>Runtime → Change runtime type → GPU</b>, then <b>Run all</b>.</p>
<h2>3. A computer without a GPU</h2>
<p>All C++ files of this course also build with an ordinary compiler. A small header runs each GPU kernel on the CPU, one GPU thread after another. That checks whether a kernel is <em>correct</em>. It says nothing about how fast it would be.</p>
${code(`sudo apt install g++ make git            # Ubuntu, or WSL on Windows
git clone https://github.com/vinhdxnguyen/Learning-GPU
cd Learning-GPU/practice/01-first-kernel
make                                     # builds triad_cpu
./triad_cpu`)}
<h2>4. Your own GPU</h2>
${table(['Hardware', 'Install', 'Build', 'Check'], [
  ['NVIDIA', 'driver and CUDA Toolkit', '<code>make cuda</code>', '<code>nvidia-smi</code>'],
  ['AMD', 'ROCm', '<code>make hip</code>', '<code>rocminfo</code>'],
  ['Any, Python only', 'see <a href="#python">GPUs from Python</a>', 'nothing to build', '<code>python routes.py</code>'] ])}
${cmp('One compiler, one program.', 'One source file, two programs: the <b>host</b> part for the CPU and the <b>device</b> part for the GPU. nvcc and hipcc split the file for you. The device part is first translated to an intermediate language, then to the exact GPU by the driver or the compiler.')}
${key('Which GPU for simulation?', 'Check three numbers in the data sheet: memory size, memory bandwidth and FP64 speed. Models for artificial intelligence and for games can have very little FP64: an HGX system with eight B300 GPUs is listed at 10 Tflop/s in FP64, the same system with B200 at 296 [[hgx]].')}`,
  quiz: [
    { q: 'What does the CPU emulation in this course tell you?', a: ['How fast the kernel will be on a GPU', 'Whether the kernel computes the right values', 'Which GPU to buy'], right: 1, why: 'It runs the same kernel code thread by thread. The timing has nothing to do with a GPU.' },
    { q: 'Which number is missing from many GPU advertisements but matters for double-precision FEA?', a: ['FP64 speed', 'Number of fans', 'Clock rate'], right: 0, why: 'It differs by a factor of about 30 between two GPUs of the same generation.' } ] },

{ id: 'kernel', title: 'Your first kernel', minutes: 10,
  body: t`
<p class="lead">A kernel is a function that thousands of threads run at the same time. Each thread asks one question first: which piece of the work is mine?</p>
<p>The task: \(a_i=b_i+s\,c_i\) for 20 million elements. This is the "triad", the hydrogen atom of numerical computing.</p>
<h2>On the CPU</h2>
${code(`#pragma omp parallel for simd
for (size_t i = 0; i < n; ++i)
    a[i] = b[i] + s * c[i];`)}
<h2>On the GPU</h2>
${code(`__global__ void triad(double* a, const double* b, const double* c,
                      double s, size_t n)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;   // mine
    if (i < n) a[i] = b[i] + s * c[i];
}

// start it: 78125 blocks of 256 threads
triad<<<78125, 256>>>(a, b, c, s, n);`)}
<p><b>The loop is gone.</b> It became the launch. The body stayed. Line by line:</p>
<ul>
<li><code>__global__</code> marks a function that the CPU starts and the GPU runs.</li>
<li><code>threadIdx</code> is the number of the thread inside its block, <code>blockIdx</code> the number of the block, <code>blockDim</code> the block size.</li>
<li><code>if (i &lt; n)</code> is needed because the last block is usually not full.</li>
<li><code>&lt;&lt;&lt;blocks, threads per block&gt;&gt;&gt;</code> sets how many copies run.</li>
</ul>
${drawing('grid', 'A launch starts a grid of blocks. A block holds up to 1024 threads that can share fast memory and wait for each other. Blocks run in any order, and must not depend on each other.')}
<h2>Why blocks?</h2>
<p>The two levels are the reason one program runs on a laptop and on a supercomputer. A block is guaranteed to sit on one GPU core, so its threads can cooperate. Different blocks are guaranteed nothing, so the hardware may spread them over as many cores as it has [[cudacpp]]. Block sizes that are a multiple of 32 keep memory accesses aligned [[bestpr]].</p>
<h2>The whole program</h2>
${code(`double *A, *B, *C;
cudaMalloc((void**)&A, n * sizeof(double));      // memory on the GPU
cudaMalloc((void**)&B, n * sizeof(double));
cudaMalloc((void**)&C, n * sizeof(double));
cudaMemcpy(B, b, n * sizeof(double), cudaMemcpyHostToDevice);
cudaMemcpy(C, c, n * sizeof(double), cudaMemcpyHostToDevice);
triad<<<(n + 255) / 256, 256>>>(A, B, C, s, n);  // returns at once
cudaDeviceSynchronize();                         // wait
cudaMemcpy(a, A, n * sizeof(double), cudaMemcpyDeviceToHost);`)}
${cmp('The function call returns when the work is done.', 'The launch returns at once and the GPU works in the background. Ask it to finish before you read a clock or a result.')}
${practice('01-first-kernel', 'Build and run the triad. On four CPU cores it moved {{triad.gbs|0}} GB/s here.')}`,
  quiz: [
    { q: 'What replaced the for loop?', a: ['A faster loop inside the kernel', 'The launch: one thread per index', 'A library call'], right: 1, why: 'Each thread computes its own i and does the body once.' },
    { q: 'n = 1000 and the block size is 256. How many blocks do you launch?', a: ['3', '4', '1000'], right: 1, why: 'Round up: 4 × 256 = 1024. The last 24 threads find i ≥ n and do nothing.' } ] },

{ id: 'transfer', title: 'The price of moving data', minutes: 8,
  body: t`
<p class="lead">Most GPUs have their own memory. Getting data there and back is often slower than the computation itself. This is the most common reason why a first GPU port is slower than the old code.</p>
<h2>Two very different roads</h2>
${drawing('ladder', 'Example values for an EPYC 9965 with an H200. The connection between the two is the narrow place.')}
<p>For the triad with \(n\) doubles, one kernel reads and writes \(24n\) bytes at up to 4800 GB/s. The copies move \(24n\) bytes as well, but over PCIe, which carries about 64 GB/s in each direction on this GPU (128 GB/s for both [[h200]]). The copies take about 75 times as long as the kernel.</p>
<h2>The break-even</h2>
<p>Suppose you copy once and then run \(k\) kernels. With \(V\) bytes copied and \(M\) bytes touched by each kernel:</p>
$$T_\text{GPU}=\frac{V}{B_\text{link}}+k\,\frac{M}{B_\text{GPU}},\qquad T_\text{CPU}=k\,\frac{M}{B_\text{CPU}}$$
<p>The GPU wins when</p>
$$k>\frac{V/B_\text{link}}{M\left(1/B_\text{CPU}-1/B_\text{GPU}\right)}$$
${chart('breakeven')}
${key('The rule', 'Copy once at the start, compute for a long time, copy the result once at the end. NVIDIA’s guide goes further: keep data on the GPU even if that means running some kernels there that are no faster than on the CPU [[bestpr]].')}
<h2>Three ways to hold the data</h2>
${table(['Way', 'You write', 'Good for'], [
  ['Explicit copies', '<code>cudaMalloc</code>, <code>cudaMemcpy</code>', 'full control, best speed'],
  ['Pinned host memory', '<code>cudaMallocHost</code>', 'faster copies, and copies that overlap with kernels. It is a scarce resource [[bestpr]]'],
  ['Managed (unified) memory', '<code>cudaMallocManaged</code>', 'a first port: pages move by themselves when touched'] ])}
<p>Managed memory is convenient but not free. On GPUs with separate memory, AMD engineers saw more than 65 % of an OpenFOAM run spent on page migration. On the MI300A, where CPU and GPU cores use the <em>same</em> memory, that cost vanished [[foamapu]].</p>
${cmp('Data are where they are. Caches are filled without asking you.', 'Data have an address on the host and another one on the device. Forgetting which is which is the classic beginner’s crash.')}
${practice('02-heat', 'The heat solver prints its speed with and without the copies.')}`,
  quiz: [
    { q: 'A solver copies the field to the GPU and back in every time step. What do you do first?', a: ['Tune the kernel', 'Keep the field on the GPU and copy only for output', 'Buy a faster GPU'], right: 1, why: 'The copies dominate. A faster kernel would change almost nothing.' },
    { q: 'When does the question of copies disappear?', a: ['With managed memory on any GPU', 'When CPU and GPU share one physical memory', 'With 32-bit numbers'], right: 1, why: 'Managed memory hides the copies but on a discrete GPU they still happen.' } ] },

{ id: 'stencil', title: 'The heat equation on a GPU', minutes: 10,
  body: t`
<p class="lead">Now a real solver: from the equation to a kernel that you can check to the last digit.</p>
<h2>From equation to scheme</h2>
<p>We solve \(u_t=\alpha(u_{xx}+u_{yy})\) on the unit square with \(u=0\) on the edge. Central differences in space and one explicit Euler step in time give the update from the first lesson. The pattern "a cell and its fixed neighbours" is called a <b>stencil</b>.</p>
${drawing('stencil', 'Read from the old field, write to the new one, then swap the two pointers. The edge cells are never written.')}
<h2>The kernel</h2>
${code(`__global__ void heat(double* out, const double* in, int nx, int ny, double r)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;   // +1: skip the edge
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i >= nx - 1 || j >= ny - 1) return;
    size_t c = (size_t)j * nx + i;
    out[c] = (1 - 4*r) * in[c]
           + r * (in[c-1] + in[c+1] + in[c-nx] + in[c+nx]);
}

for (int s = 0; s < steps; ++s) {
    heat<<<grid, block>>>(v, u, nx, ny, r);
    std::swap(u, v);                      // swaps two pointers, copies nothing
}`)}
<p>Two details matter. The threads form a two-dimensional block, 32 wide and 8 high, so that a row of 32 threads reads 32 neighbours in memory. And there are <b>two arrays</b>. Updating in place would mix old and new values, and on a GPU nobody knows which thread comes first.</p>
<h2>Know the right answer</h2>
<p>For the start \(u=\sin\pi x\,\sin\pi y\) the <em>scheme itself</em> has an exact solution. Each step multiplies the whole field by</p>
$$G=1-8r\sin^2\!\left(\frac{\pi h}{2}\right)$$
<p>So after \(n\) steps every cell must hold \(G^n\sin\pi x\sin\pi y\). Not approximately: to rounding error. The practice program finds {{heat.error|e}} in double precision and {{heat.error32|e}} in single. A wrong index shows up at once.</p>
${cmp('Loop over rows on all cores, SIMD along the row. {{heat.big|0}} million cells per second here for 4096² cells, but {{heat.small|0}} for 1024², because the small field fits into the cache.', 'One thread per cell. No cache effect to speak of: the speed <em>rises</em> with the size until enough threads are busy, then stays.')}
${practice('02-heat', 'Run it, then break it: use one array instead of two and watch the error.')}`,
  quiz: [
    { q: 'Why are there two arrays?', a: ['To save memory', 'So that every thread reads old values only', 'Because the GPU has two memories'], right: 1, why: 'With one array, a thread might read a neighbour that is already updated.' },
    { q: 'What does the swap after each step cost?', a: ['One copy of the field', 'Almost nothing: two pointers change places', 'One kernel launch'], right: 1, why: 'The fields stay where they are.' } ] },

{ id: 'speed', title: 'Measure speed honestly', minutes: 9,
  body: t`
<p class="lead">A speed-up is a fraction. You can make it large by improving the top or by neglecting the bottom.</p>
<h2>Five rules</h2>
<ol>
<li><b>Wait before you read the clock.</b> Launches return at once. Without <code>cudaDeviceSynchronize()</code> just before each clock reading you time the launch, not the work [[bestpr]].</li>
<li><b>Warm up.</b> The first call may compile the kernel or create the GPU context, which can take seconds in Python [[cupy]].</li>
<li><b>Count the copies</b>, or say that you left them out.</li>
<li><b>Give the CPU a fair chance:</b> all cores, vector units, a good compiler and a layout that suits it.</li>
<li><b>State the case:</b> hardware, precision, problem size, and what was left out.</li>
</ol>
<p>The lab shows how much rule 4 is worth. On the course computer the CPU ran the same problem {{lab.gain|0}} times faster with SIMD on all cores than with plain JavaScript on one. Compared with the weaker opponent, any GPU would look {{lab.gain|0}} times better.</p>
<h2>Amdahl: the part you did not port</h2>
<p>If a share \(p\) of the run time is made \(s\) times faster, the whole run gains [[amdahl]]</p>
$$S=\frac{1}{(1-p)+p/s}\;\le\;\frac{1}{1-p}$$
<p>Port the linear solver, 80 % of the time, and make it infinitely fast. The run is 5 times faster. Not more.</p>
${chart('amdahl')}
<h2>Gustafson: the other way to look at it</h2>
<p>People rarely use a faster machine to run the same case sooner. They run a finer mesh. If the serial share \(s'\) of the time on the parallel machine stays constant while the problem grows with \(N\) processors, the gain is [[gustafson]]</p>
$$S=N+(1-N)\,s'$$
<p>Both laws are right. Amdahl answers "how much sooner is this case done?", Gustafson "how much more can I solve in the same time?".</p>
<h2>Which number to report</h2>
${table(['Number', 'For'], [
  ['Cells (or unknowns) updated per second', 'explicit solvers, stencils, lattice Boltzmann (MLUPS: million lattice updates per second)'],
  ['Time to a fixed accuracy', 'solvers: it includes the number of iterations'],
  ['Energy to solution', 'when the electricity bill or the battery decides'],
  ['Speed-up', 'only together with both hardware names'] ])}
${key('For linear solvers', 'Never compare time per iteration alone. A method that suits the GPU may need more iterations. Time to the same residual is what you wait for.')}`,
  quiz: [
    { q: '90 % of a code is ported and runs 20 times faster. What is the speed-up of the whole run?', a: ['About 6.9', '18', '20'], right: 0, why: '1 / (0.1 + 0.9/20) = 6.9. The untouched 10 % now takes most of the time.' },
    { q: 'Your GPU kernel reports 3 microseconds for 10 million cells. What is the likely reason?', a: ['A very fast GPU', 'The clock was read before the GPU had finished', 'Single precision'], right: 1, why: 'The launch returned after microseconds while the kernel was still running.' } ] },

{ id: 'python', title: 'GPUs from Python', minutes: 9,
  body: t`
<p class="lead">You do not have to start in C++. Four free libraries cover most needs, and all of them were used to solve the same heat problem in one file, <code>routes.py</code>.</p>
<h2>Arrays: CuPy</h2>
<p>CuPy copies the interface of NumPy. Change the import and the arrays live on the GPU.</p>
${code(`import cupy as cp
u = cp.asarray(start)                 # copy to the GPU
v = u.copy()
for _ in range(steps):
    v[1:-1, 1:-1] = (1 - 4*r) * u[1:-1, 1:-1] + r * (
        u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
    u, v = v, u
result = cp.asnumpy(u)                # copy back`)}
<p>Simple, but each <code>+</code> is a kernel of its own with a temporary array.</p>
<h2>Kernels: Numba and Warp</h2>
<p>Both compile Python functions. Numba offers the CUDA model of the last lessons [[numbacuda]]. Warp is made for simulation, runs on CPU and GPU, and can differentiate its kernels [[warp]].</p>
${code(`@wp.kernel
def step(v: wp.array2d(dtype=float), u: wp.array2d(dtype=float), r: float):
    j, i = wp.tid()                   # my indices
    j, i = j + 1, i + 1
    v[j, i] = (1.0 - 4.0*r) * u[j, i] + r * (
        u[j, i-1] + u[j, i+1] + u[j-1, i] + u[j+1, i])

wp.launch(step, dim=(nx-2, nx-2), inputs=[v, u, r])`)}
<h2>Whole programs: JAX</h2>
<p>JAX compiles array code for the CPU, GPU or TPU and can differentiate it. Its arrays cannot be changed in place, so an update returns a new array. Two traps: it uses 32-bit numbers unless you ask for 64, and it works asynchronously, so time with <code>block_until_ready()</code> [[jaxbench]].</p>
<h2>The same problem, on a CPU</h2>
<p>These are times for 512² cells and 200 steps in double precision on the course computer, which has no GPU. They show that the "slow Python" is the uncompiled one.</p>
${chart('routes-python')}
${cmp('Numba with <code>prange</code> gives compiled loops on all cores. Often that is enough, and it is the opponent a GPU version has to beat.', 'The same file runs CuPy and Numba kernels if an NVIDIA GPU is present. They were not run for this course.')}
${practice('13-routes', 'One file, six libraries. It skips what is not installed.')}`,
  quiz: [
    { q: 'What is the hidden cost of array code such as a = b + c + d?', a: ['Every operation may be a separate kernel with a temporary array', 'It cannot use the GPU', 'It is always single precision'], right: 0, why: 'Compilers such as JAX fuse such operations. Plain array libraries run them one by one.' },
    { q: 'Your JAX solver is less accurate than NumPy. First suspicion?', a: ['A bug in the GPU', 'JAX uses 32-bit numbers by default', 'The mesh'], right: 1, why: 'Switch on 64-bit numbers with jax_enable_x64.' } ] },

{ id: 'races', title: 'Races, barriers and lost updates', minutes: 10,
  body: t`
<p class="lead">When two threads write to one address, the result depends on luck. This bug does not exist in serial code, and it is the one you will meet most.</p>
<h2>A sum that forgets</h2>
<p>We want \(\sum_i x_iy_i\). The obvious kernel is wrong:</p>
${code(`__global__ void dot_wrong(const double* x, const double* y, double* total)
{
    size_t i = ...;
    *total = *total + x[i] * y[i];      // read, add, write: three steps
}`)}
${chart('race')}
<p>Even with only four threads, the program in the practice folder returned {{dot.race|2}} instead of {{dot.ref|2}}. Run it again and it returns something else.</p>
<h2>Repair 1: atomic</h2>
<p><code>atomicAdd(total, x[i]*y[i])</code> makes read, add and write one step that nobody can interrupt. Correct, but all threads now queue for one address.</p>
<h2>Repair 2: a tree</h2>
${drawing('tree', 'Pairs are added, then pairs of pairs. 256 numbers need 8 rounds. A barrier after each round makes sure that everything is written before anyone reads.')}
${code(`__shared__ double part[256];            // fast memory of this block
part[t] = my_sum;
__syncthreads();                        // barrier: wait for all 256
for (int half = 128; half > 0; half /= 2) {
    if (t < half) part[t] += part[t + half];
    __syncthreads();
}
if (t == 0) atomicAdd(total, part[0]);  // one atomic per block`)}
<p>Threads of one block can meet at a <b>barrier</b>, <code>__syncthreads()</code>. Threads of different blocks cannot. They meet only when the kernel ends.</p>
<h2>The result still wobbles</h2>
<p>Floating-point addition is not associative: \((a+b)+c\ne a+(b+c)\) in the last digits [[goldberg]]. A parallel sum adds in a different order each time, so two correct runs can differ in the last digits. That is normal. It becomes a problem only when a test demands equal bits [[nonassoc]].</p>
${cmp('<code>#pragma omp parallel for reduction(+:sum)</code>: each core sums its part, then a few parts are added.', 'The same idea with two levels: a tree inside each block, then one addition per block. Libraries do this for you; write it once to understand it.')}
<h2>First aid for wrong results</h2>
<ul>
<li>Run with one block, then with one thread per block. If the answer changes, you have a race.</li>
<li>Check indices at the edges. Reading outside an array often returns garbage without any message.</li>
<li>Test every return value. A failed allocation is silent until a kernel uses it.</li>
<li>Compare with the CPU version on a tiny case, value by value.</li>
</ul>
${practice('03-reduction', 'Three versions of the dot product, one of them wrong on purpose.')}`,
  quiz: [
    { q: 'What does an atomic operation guarantee?', a: ['The threads run in order', 'Read, change and write happen without interruption', 'The result is rounded correctly'], right: 1, why: 'The order stays unknown. Only the lost update is prevented.' },
    { q: 'Threads of block 3 must use a result of block 7. What do you do?', a: ['__syncthreads()', 'End the kernel and start a second one', 'Use shared memory'], right: 1, why: 'Barriers and shared memory work inside one block. Between blocks, the end of the kernel is the meeting point.' } ] },
];
