// Charts and small interactive pictures inside the lessons.
import { el, svg, LineChart, bars, pretty } from './charts.js';
const cap = (host, html) => { const f = el('figcaption'); f.innerHTML = html; host.append(f); };
const slider = (name, min, max, step, value, show, change) => { const out = el('output', {}, show(value)); return el('label', { class: 'slide' }, name, out, el('input', { type: 'range', min, max, step, value, oninput: e => { out.textContent = show(+e.target.value); change(+e.target.value); } })); };
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const logTicks = (a, b) => range(b - a + 1, i => [a + i, 10 ** (a + i) >= 1 ? String(10 ** (a + i)) : (10 ** (a + i)).toFixed(-(a + i))]);
const nf = v => v.toLocaleString('en', { maximumFractionDigits: 0 });

export const WIDGETS = R => ({
  latency(host) {
    const lanes = 24, tasks = 96, box = el('div', { class: 'tasks' }), out = el('p', { class: 'small', 'aria-live': 'polite' }, 'CPU: 4 cores, one task takes 1 beat. GPU: 24 lanes, one task takes 4 beats.');
    const row = (name, c) => { const d = el('div', { class: c }, el('b', {}, name)); const cells = range(tasks, () => el('i')); d.append(el('div', { class: 'cells' }, ...cells)); box.append(d); return cells; };
    const cpu = row('CPU', 'c'), gpu = row('GPU', 'g'); let timer = 0;
    const paint = beat => { cpu.forEach((c, i) => { c.className = i < beat * 4 ? 'on' : i < beat * 4 + 4 ? 'busy' : ''; }); gpu.forEach((c, i) => { const k = Math.floor(beat / 4); c.className = i < k * lanes ? 'on' : i < (k + 1) * lanes ? 'busy' : ''; }); };
    const go = el('button', { type: 'button', class: 'button', onclick: () => { clearInterval(timer); let b = 0, first = ''; timer = setInterval(() => { b++; paint(b); if (b === 1) first = 'After 1 beat only the CPU has results. '; if (b >= 24 || !host.isConnected) clearInterval(timer); out.textContent = `${b >= 16 ? 'The GPU finished all 96 tasks after 16 beats, the CPU after 24.' : `${first}Beat ${b}.`}`; }, 260); } }, 'Start 96 tasks');
    host.append(box, el('div', { class: 'row', style: 'margin-top:10px' }, go), out); paint(0);
    cap(host, 'A toy model of latency against throughput. The CPU delivers the first result, the GPU the last one. With only four tasks the CPU would win.');
  },
  breakeven(host) {
    const s = { link: 64, m: 3 }, plot = el('div'), cpu = 614, gpu = 4800, ks = [...range(40, i => i + 1), 50, 60, 80, 100];
    const c = new LineChart(plot, { title: 'Time for k kernels, in ms, on 1 GB of data', height: 240, x: 'Number of kernels k', series: [], label: 'Time against number of kernels' });
    const draw = () => { const M = s.m, g = k => 1e3 * (1 / s.link + k * M / gpu), h = k => 1e3 * k * M / cpu, k0 = (1 / s.link) / (M * (1 / cpu - 1 / gpu));
      const end = Math.max(12, Math.min(100, k0 * 3)), xs = ks.filter(k => k <= end); c.update([{ name: 'CPU', color: 'var(--cpu)', xs, ys: xs.map(h) }, { name: 'GPU with one copy', color: 'var(--gpu)', xs, ys: xs.map(g) }]);
      out.textContent = `Break-even at ${pretty(k0, 2)} kernels.`; };
    const out = el('p', { class: 'small' });
    host.append(plot, slider('Link', 16, 900, 4, s.link, v => `${v} GB/s`, v => { s.link = v; draw(); }), slider('Data touched per kernel', 0.5, 8, 0.5, s.m, v => `${v} GB`, v => { s.m = v; draw(); }), out);
    cap(host, 'Bandwidths 614 GB/s and 4800 GB/s as in the drawing above. At 900 GB/s the link is as fast as NVLink between CPU and GPU in one package.'); draw();
  },
  amdahl(host) {
    const s = { p: 0.8 }, plot = el('div'), xs = range(61, i => i / 20), c = new LineChart(plot, { height: 230, x: 'Speed-up of the ported part', xTicks: logTicks(0, 3), xRange: [0, 3], series: [], label: 'Total speed-up' });
    const S = (p, k) => 1 / ((1 - p) + p / k), out = el('p', { class: 'small' });
    const draw = () => { c.o.yRange = [0, Math.min(1 / (1 - s.p) * 1.08, 110)]; c.update([{ name: 'Whole run', color: 'var(--gpu)', xs, ys: xs.map(x => S(s.p, 10 ** x)) }, { name: 'Limit', color: 'var(--soft)', dash: true, xs: [0, 3], ys: [1 / (1 - s.p), 1 / (1 - s.p)] }]); out.textContent = `Ported part 10 times faster: the run gains ${S(s.p, 10).toFixed(1)}. Infinitely faster: ${(1 / (1 - s.p)).toFixed(1)}.`; };
    host.append(plot, slider('Ported share of the run time', 50, 99, 1, 80, v => `${v} %`, v => { s.p = v / 100; draw(); }), out); draw();
  },
  stride(host) {
    const out = el('p', { class: 'small' }), wrap = el('div', { class: 'mem' }); let k = 1;
    const draw = () => { const cells = 64, used = new Set(range(16, i => i * k)), pieces = new Set([...used].map(i => i >> 2));
      wrap.replaceChildren(...range(cells / 4, p => el('div', { class: pieces.has(p) ? 'piece hit' : 'piece' }, ...range(4, i => el('i', { class: used.has(p * 4 + i) ? 'use' : '' })))));
      const shown = [...pieces].length; out.textContent = `16 threads read 16 doubles in ${shown} pieces of 32 bytes: ${Math.round(100 * 16 * 8 / (shown * 32))} % of the delivered bytes are used.`; };
    host.append(wrap, slider('Distance between the reads of two threads', 1, 4, 1, 1, v => v === 1 ? 'neighbours' : `${v} doubles`, v => { k = v; draw(); }), out);
    cap(host, 'Each box is a piece of 32 bytes. Orange: a value that a thread asked for. Tinted: a piece that has to travel. Half a warp is shown.'); draw();
  },
  race(host) {
    const steps = [['Thread A reads total', 0, 'A', '', 5, null, null], ['Thread B reads total', 0, 'B', '', 5, 5, null], ['A adds 3 and writes 8', 1, 'A', '', 8, 5, null], ['B adds 4 to its old copy and writes 9', 1, 'B', '', 9, null, null]];
    let k = 0; const list = el('ol', { class: 'trace' }), total = el('b', { class: 'big' }), out = el('p', { class: 'small', 'aria-live': 'polite' });
    const draw = () => { list.replaceChildren(...steps.slice(0, k).map(s => el('li', { class: s[2] === 'A' ? 'c' : 'g' }, s[0]))); total.textContent = k ? steps[k - 1][4] : 5; out.textContent = k === 4 ? 'The total is 9. It should be 5 + 3 + 4 = 12. The 3 is lost.' : 'Total = 5. Thread A wants to add 3, thread B wants to add 4.'; next.textContent = k === 4 ? 'Start over' : 'Next step'; };
    const next = el('button', { type: 'button', class: 'button', onclick: () => { k = k === 4 ? 0 : k + 1; draw(); } });
    host.append(el('p', { class: 'total' }, 'total = ', total), list, next, out); draw();
  },
  roofline(host) {
    const M = { epyc: ['EPYC 9965 (estimate)', 14000, 614, 'var(--cpu)'], h200: ['H200', 34000, 4800, 'var(--gpu)'], mi: ['MI300A', 61300, 5300, 'var(--third)'] };
    const K = [['Sparse matrix (CSR)', 0.15], ['Heat stencil', 0.3], ['Lattice Boltzmann, D3Q19', 0.8], ['Matrix-free, order 4', 2.5], ['Dense matrix product', 40]];
    let kernel = 1; const plot = el('div'), out = el('p', { class: 'small' }), xs = range(61, i => -2 + i / 15), c = new LineChart(plot, { title: 'Best possible speed in Gflop/s, double precision', height: 270, x: 'Operations per byte', xTicks: logTicks(-2, 2), xRange: [-2, 2], logY: true, series: [], label: 'Roofline of three processors' });
    const draw = () => { const I = K[kernel][1], x = Math.log10(I); c.update([...Object.values(M).map(([name, P, B, color]) => ({ name, color, xs, ys: xs.map(v => Math.min(P, B * 10 ** v)) })), ...Object.values(M).map(([, P, B, color]) => ({ name: '', color, dots: true, r: 6, hide: true, xs: [x], ys: [Math.min(P, B * I)] }))]);
      out.textContent = `${K[kernel][0]}, about ${I} operations per byte: ${Object.values(M).map(([n, P, B]) => `${n} ${nf(Math.min(P, B * I))}`).join(', ')} Gflop/s at best.`; };
    const seg = el('div', { class: 'seg strip', role: 'group', 'aria-label': 'Kernel' }); K.forEach(([n], i) => seg.append(el('button', { type: 'button', 'aria-pressed': String(i === kernel), onclick: e => { kernel = i; for (const b of seg.children) b.setAttribute('aria-pressed', String(b === e.currentTarget)); draw(); } }, n)));
    host.append(plot, seg, out); cap(host, 'Limits from data sheets; the CPU peak is our estimate from cores × base clock × 32. The intensities are typical values, yours may differ by a factor of two.'); draw();
  },
  'roofline-measured'(host) {
    const r = R.roof.rows, plot = el('div'), xs = range(41, i => -1 + i / 17), B = R.roof.bandwidth, P = R.roof.peak; host.append(plot);
    new LineChart(plot, { title: 'Measured on four CPU cores, Gflop/s', height: 240, x: 'Operations per byte', xTicks: logTicks(-1, 1), logY: true, label: 'Measured roofline', series: [{ name: `min(${nf(P)}, ${nf(B)} · I)`, color: 'var(--soft)', dash: true, xs, ys: xs.map(x => Math.min(P, B * 10 ** x)) }, { name: 'Measured', color: 'var(--cpu)', dots: true, xs: r.map(p => Math.log10(p[1])), ys: r.map(p => p[2]) }] });
  },
  'roofline-nets'(host) {
    const plot = el('div'), rows = [['Sparse matrix', 0.15], ['Heat stencil', 0.3], ['Matrix-free, order 4', 2.5], ['Dense layer, 1024 × 1024', 170]]; host.append(el('p', { class: 'title' }, 'Operations per byte, logarithmic'), plot);
    bars(plot, rows.map(([name, v]) => ({ name, value: v, color: v > 100 ? 'var(--third)' : 'var(--gpu)', text: String(v) })), v => (Math.log10(v) + 1.2) / 3.5);
    cap(host, 'Solver kernels in FP64, the dense layer in FP32.');
  },
  fp64(host) {
    const plot = el('div'); host.append(el('p', { class: 'title' }, 'FP64 speed as a share of FP32 speed'), plot);
    bars(plot, [['CPU with vector units', 0.5], ['AMD MI300A', 61.3 / 122.6], ['NVIDIA H200', 34 / 67], ['NVIDIA HGX B200', 296 / 600], ['NVIDIA Rubin', 33 / 130], ['NVIDIA HGX B300', 10 / 600]].map(([name, v]) => ({ name, value: v, color: name.startsWith('CPU') ? 'var(--cpu)' : 'var(--gpu)', text: v > 0.1 ? `1/${Math.round(1 / v)}` : `1/${Math.round(1 / v)}` })), v => v / 0.5);
    const f = el('figcaption'); f.innerHTML = 'Computed from the data sheets [[h200]] [[hgx]] [[mi300a]]. B200 and B300 belong to the same generation.'; host.append(f); 
  },
  'cg-iterations'(host) {
    const plot = el('div'), r = R.cg; host.append(plot);
    new LineChart(plot, { title: 'Iterations to a residual of 10⁻⁸', height: 230, x: 'Unknowns per side', xTicks: r.map(q => [Math.log2(q.n), String(q.n)]), label: 'Iterations against grid size', series: [['none', 'No preconditioner', 'var(--gpu)'], ['Chebyshev', 'Chebyshev', 'var(--cpu)'], ['multigrid', 'Multigrid', 'var(--third)']].map(([k, name, color]) => ({ name, color, dots: true, line: true, xs: r.map(q => Math.log2(q.n)), ys: r.map(q => q[k].it) })) });
  },
  faces(host) {
    const plot = el('div'), a = R.faces.ordered, b = R.faces.shuffled, top = Math.max(...Object.values(a), ...Object.values(b)); host.append(el('p', { class: 'title' }, 'Time per sweep over one million cells'), plot);
    bars(plot, [['Faces, one core', 'one'], ['Faces with atomics, all cores', 'atomic'], ['Cells, all cores', 'cells']].flatMap(([n, k]) => [{ name: `${n}: cells in order`, value: a[k], color: 'var(--cpu)', text: `${a[k].toFixed(1)} ms` }, { name: `${n}: cells shuffled`, value: b[k], color: 'var(--cpu2)', text: `${b[k].toFixed(1)} ms` }]), v => v / top);
  },
  cavity(host) {
    const plot = el('div'), r = R.lbm.line; host.append(plot);
    new LineChart(plot, { title: 'Velocity u on the vertical centre line, Re = 100', height: 240, x: 'Height y', xRange: [0, 1], label: 'Cavity velocity', series: [{ name: 'This course', color: 'var(--gpu)', xs: r.map(p => p[0]), ys: r.map(p => p[1]) }, { name: 'Ghia et al. 1982', color: 'var(--ink)', dots: true, xs: r.map(p => p[0]), ys: r.map(p => p[2]) }] });
  },
  fluidx3d(host) {
    const plot = el('div'), rows = [['2 × EPYC 9654, CPU', 1381, 'var(--cpu)'], ['Apple M2 Max, GPU', 2405, 'var(--gpu)'], ['GeForce RTX 4090', 5624, 'var(--gpu)'], ['A100 SXM4 80 GB', 10228, 'var(--gpu)'], ['H100 PCIe 80 GB', 11128, 'var(--gpu)']]; host.append(el('p', { class: 'title' }, 'Million cell updates per second'), plot);
    bars(plot, rows.map(([name, value, color]) => ({ name, value, color, text: nf(value) })), v => v / 11128);
  },
  'fem-order'(host) {
    const plot = el('div'), r = R.fem.rows; host.append(plot);
    new LineChart(plot, { title: 'Million unknowns per second, on the CPU', height: 250, x: 'Polynomial order p', logY: true, xTicks: r.map(q => [q.p, String(q.p)]), label: 'Speed against order', series: [{ name: 'Assembled matrix', color: 'var(--cpu)', dots: true, line: true, xs: r.map(q => q.p), ys: r.map(q => q.matrix) }, { name: 'Matrix-free', color: 'var(--third)', dots: true, line: true, xs: r.map(q => q.p), ys: r.map(q => q.free) }] });
  },
  halo(host) {
    const plot = el('div'), xs = range(41, i => 1 + i / 16), out = el('p', { class: 'small' }), c = new LineChart(plot, { title: 'Share of cells that must be sent', height: 210, x: 'Cells per side of one part', xTicks: logTicks(1, 3), xRange: [1, 3.5], yRange: [0, 0.6], series: [], label: 'Halo share' });
    const draw = v => { const n = 10 ** v; c.update([{ name: '6/n', color: 'var(--gpu)', xs, ys: xs.map(x => 6 / 10 ** x) }, { name: 'Your part', color: 'var(--ink)', dots: true, r: 6, xs: [v], ys: [6 / n] }]); out.textContent = `${nf(n)}³ = ${nf(Math.round(n) ** 3)} cells per GPU: ${pretty(600 / n, 2)} % of them travel in every step.`; };
    host.append(plot, slider('Cells per side', 1, 3, 0.01, 2.33, v => nf(10 ** v), draw), out); draw(2.33);
  },
  islands(host) {
    const wrap = el('div', { class: 'islands' }), out = el('p', { class: 'small', 'aria-live': 'polite' }), names = ['Fluxes', 'Gradients', 'Assembly', 'Solver', 'Update'], on = [false, false, false, true, false], cpu = [10, 10, 15, 50, 15];
    const draw = () => { let copies = 0; for (let i = 0; i < 5; i++) if (on[i] !== on[(i + 1) % 5]) copies++; const t = cpu.reduce((s, c, i) => s + (on[i] ? c / 10 : c), 0) + copies * 8;
      wrap.replaceChildren(...names.map((n, i) => el('button', { type: 'button', class: on[i] ? 'g' : 'c', 'aria-pressed': String(on[i]), onclick: () => { on[i] = !on[i]; draw(); } }, n, el('small', {}, on[i] ? 'GPU' : 'CPU')))); out.textContent = `Step time ${Math.round(t)} instead of 100, with ${copies} copies. Speed-up ${(100 / t).toFixed(1)}.`; };
    host.append(wrap, out); cap(host, 'A toy time step. Tap a part to move it. Assumed: a ported part runs 10 times faster, and every change of side costs 8 units.'); draw();
  },
  'routes-python'(host) { routes(host, R.routes.python, R); },
  'routes-cpp'(host) { routes(host, R.routes.cpp, R); },
  'fno-history'(host) {
    const plot = el('div'), h = R.ai.history; host.append(plot);
    new LineChart(plot, { title: 'Training error (mean relative L2)', height: 200, x: 'Step', logY: true, series: [{ name: 'error', color: 'var(--third)', xs: h.map(p => p[0]), ys: h.map(p => p[1]) }] });
    cap(host, 'Error on the current batch, every 100 steps.');
  },
});
function routes(host, rows) { const plot = el('div'), top = Math.max(...rows.map(r => r[1])); host.append(plot); bars(plot, rows.map(([name, ms]) => ({ name, value: ms, color: 'var(--cpu)', text: `${ms.toFixed(0)} ms` })), v => v / top); }

const row = cells => `<tr>${cells.map(c => `<td>${c}</td>`).join('')}</tr>`;
export const ROWS = R => ({
  spmv: () => R.spmv.table.map(r => row([r[0], `${r[1]} %`, `${r[2]} MB`])).join(''),
  cg: () => R.cg.map(q => row([`${q.n}³ = ${nf(q.n ** 3)}`, ...['none', 'Chebyshev', 'multigrid'].map(k => `${q[k].it}, ${pretty(q[k].ms, 2)} ms`)])).join(''),
  fem: () => R.fem.rows.map(q => row([q.p, nf(q.bytesMatrix), nf(q.bytesFree), q.free > q.matrix ? `matrix-free ${pretty(q.free / q.matrix, 2)}× faster` : `matrix ${pretty(q.matrix / q.free, 2)}× faster`])).join(''),
  mixed: () => R.mixed.map(q => row([q.name, nf(q.it), `${(q.ms / 1000).toFixed(1)} s`, pretty(q.believes, 2), pretty(q.truth, 2)])).join(''),
});
