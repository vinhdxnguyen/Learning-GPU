// What comes after CPU and GPU. Three drawers: shipping, research, open question.
import { cmp, key, table, chart } from './parts.js';
const t = String.raw;
export const NEXT = t`
<h1>After CPU and GPU</h1>
<p class="lead">What simulation may run on next. To keep facts and hopes apart, everything here sits in one of three groups. State of December 2026.</p>
<div class="seg jump"><a href="#next-shipping">Shipping</a><a href="#next-research">Research</a><a href="#next-open">Open questions</a></div>

<h2 id="next-shipping"><span class="tag ship">Shipping</span> You can buy or rent it</h2>
<h3>CPU and GPU on one memory</h3>
<p>The AMD MI300A puts 24 CPU cores and 228 GPU compute units on one package with 128 GB of common memory at up to 5.3 TB/s [[mi300a]]. No copies, no halo between host and device, and old codes can be ported loop by loop. It is the processor of El Capitan, second in the TOP500 list of November 2026 [[top500]]. NVIDIA goes a different way: separate memories with a fast coherent link, 1.8 TB/s between the Vera CPU and Rubin GPUs [[rubin]].</p>
<h3>CPUs that borrow GPU ideas</h3>
<p>The leader of that list is <em>not</em> a GPU machine. China's LineShine reaches 2198 Pflop/s with CPUs only [[top500]]. Each chip has 304 Arm cores, vector and matrix units, and 32 GB of the fast stacked memory that GPUs use [[lineshine]]. It also leads the HPCG list with 22.0 Pflop/s [[hpcg]]. The two families are growing towards each other.</p>
<h3>GPUs built for artificial intelligence</h3>
<p>More bandwidth is good news for solvers: Rubin moves up to 22 TB/s. But the space goes to low precision. Its ordinary FP64 speed, 33 Tflop/s, is slightly below that of the generation before; NVIDIA offers 200 Tflop/s for FP64 <em>matrix products</em> by combining low-precision units [[rubin]]. Codes that use mixed precision will profit, others less.</p>
<h3>Tensor processors</h3>
<p>Google's TPUs multiply matrices and can be rented. A flow solver for them was validated on turbulent jets and scaled to 2048 cores in 32-bit arithmetic [[tpu]].</p>

<h2 id="next-research"><span class="tag lab">Research</span> It works in a laboratory or on test cases</h2>
<h3>One chip as large as a wafer</h3>
<p>Cerebras machines keep all data in memory beside the cores, so bandwidth stops being the limit. In 2020 a BiCGStab solver on 600 × 595 × 1536 points ran at 0.86 Pflop/s, a third of the peak, where ordinary machines reach a few per cent. The limits: 18 GB of memory in that generation, mostly 16-bit arithmetic, and a residual that stalled near 10⁻² in one test [[cerebras]]. The machine is a product; its use for CFD is still research.</p>
<h3>Neuromorphic chips</h3>
<p>Spiking neurons can solve \(Kx=f\): every mesh node becomes a few neurons, the matrix becomes their wiring. On Intel's Loihi 2, meshes up to about 1000 nodes were solved with deviations of about 4 % from the conventional solver. The energy advantage is an estimate so far [[neurofem]].</p>
<h3>Computing with currents</h3>
<p>In a small array of adjustable resistors, Ohm's and Kirchhoff's laws solve a linear system in one step, without iterations. Experiments used 3 × 3 matrices, with errors of a few per cent; simulated 100 × 100 systems reached about 10 % [[analog]]. As a preconditioner, where accuracy matters less, this could be interesting one day.</p>
<h3>Quantum computers</h3>
<p>The attraction: \(2^{45}\) grid values fit, in principle, into 45 perfect qubits [[qturb]]. The obstacles, from two reviews of 2026 [[qcfd]] [[qturb]]:</p>
<ul>
<li>Loading a general field takes about as many operations as it has values.</li>
<li>The result is a quantum state. Reading the whole field destroys the advantage; only a few averages can be read cheaply.</li>
<li>Quantum mechanics is linear, turbulence is not.</li>
<li>Finer meshes worsen the condition number, which costs quantum solvers as well.</li>
</ul>
<p>How far it is: a heat equation with <b>9 grid points</b> needed circuits about 258 000 two-qubit gates deep [[qcfd]]. The reviewers do not expect a near-term replacement for engineering simulations.</p>

<h2 id="next-open"><span class="tag open">Open questions</span> Nobody knows yet</h2>
<ul>
<li>Will fast FP64 survive in GPUs, or will all solvers have to become mixed-precision solvers?</li>
<li>Will learned models replace routine simulations, or mainly choose which simulations to run?</li>
<li>Will one programming model win? C++ itself is a candidate, as OpenFOAM shows.</li>
<li>Will electricity, not arithmetic, set the size of the largest simulation?</li>
</ul>
${key('What will last', 'Machines change every two years. Four ideas have outlived all of them: move less data, find independent work, choose algorithms that need few iterations, and check the result. A code written around these will move to the next machine.')}
<h2>What to do today</h2>
${table(['If you write', 'Then'], [
  ['new loops', 'separate the body from the launch, so that the machine can be exchanged'],
  ['new solvers', 'make the precision of each part a parameter'],
  ['new data structures', 'hide the layout behind an access function'],
  ['new tests', 'compare with tolerances, never bit by bit'] ])}
<h2>Watch these places</h2>
<ul class="plain"><li><a href="https://top500.org/lists/" target="_blank" rel="noopener">TOP500, HPCG and Green500 lists</a>, every June and November</li>
<li><a href="https://www.openfoam.com/news/main-news" target="_blank" rel="noopener">OpenFOAM release notes</a>, every June and December</li></ul>`;
