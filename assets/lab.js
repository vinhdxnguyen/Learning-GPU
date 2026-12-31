// The two labs: a fair CPU against GPU race, and a live flow.
import { el, bars, LineChart, pretty } from './charts.js';
import { openGpu, heatOnGpu } from './gpu.js';
import { heatOnCpu } from './heat-cpu.js';
import { CpuFlow, GpuFlow, cylinder, rate } from './flow.js';

let found;                                                  // ask for the GPU once
export const gpu = () => found ??= openGpu().then(g => { g.device?.lost.then(() => { found = null; }); return g; });

const segments = (items, value, pick, label) => {
  const box = el('div', { class: 'seg', role: 'group', 'aria-label': label });
  box.append(...items.map(([v, text]) => el('button', { type: 'button', 'aria-pressed': String(v === value), onclick: e => { for (const b of box.children) b.setAttribute('aria-pressed', String(b === e.currentTarget)); pick(v); } }, text)));
  return box;
};
const R = 0.2, KINDS = [
  ['js', 'CPU, one core, plain JavaScript', 'var(--cpu)'], ['simd', 'CPU, one core, SIMD', 'var(--cpu)'],
  ['cores', 'CPU, all cores, SIMD', 'var(--cpu)'], ['gpu', 'GPU, WebGPU', 'var(--gpu)'],
];
const stepsFor = (N, kind) => Math.max(20, Math.min(4000, Math.round({ js: 6e7, simd: 3e8, cores: 6e8, gpu: 1.2e9 }[kind] / (N * N) / 2) * 2));
async function measure(kind, N) {
  const steps = stepsFor(N, kind), cells = (N - 1) ** 2;
  let r;
  if (kind === 'gpu') { const g = await gpu(); if (!g.device) throw new Error(g.why); r = await heatOnGpu(g.device, N, steps, R); }
  else r = await heatOnCpu(N, steps, R, kind === 'js' ? 'js' : 'simd', kind === 'cores' ? navigator.hardwareConcurrency || 4 : 1);
  return { ...r, steps, speed: cells * steps / r.ms / 1e3 };        // million cells per second
}
const speedText = v => v >= 1000 ? `${(v / 1000).toFixed(v >= 1e4 ? 0 : 1)} billion cells/s` : `${pretty(v, 2)} million cells/s`;

/** Heat equation, four ways, on this device. */
export function raceLab(host) {
  let N = 1024, busy = false;
  const out = el('div', { 'aria-live': 'polite' }), chart = el('div'), note = el('p', { class: 'small' }), who = el('p', { class: 'small' }, 'Looking for a GPU…');
  gpu().then(g => { who.textContent = `This device: ${navigator.hardwareConcurrency || 'unknown number of'} CPU cores reported by the browser. ${g.device ? `GPU found${g.name === 'GPU' ? '' : `: ${g.name}`}.` : g.why}`; });
  const lock = v => { busy = v; go.disabled = sweep.disabled = v; };
  const go = el('button', { type: 'button', class: 'button main', onclick: async () => {
    if (busy) return; lock(true); note.textContent = ''; const rows = [];
    for (const [kind, name, color] of KINDS) {
      go.textContent = `Running: ${name}`;
      try { rows.push({ kind, name, color, ...await measure(kind, N) }); } catch (e) { note.textContent = `${name}: ${e.message}`; }
      if (rows.length) { const top = Math.max(...rows.map(r => r.speed)); bars(out, rows.map(r => ({ name: r.kind === 'cores' ? `CPU, ${r.cores} cores, SIMD` : r.name, value: r.speed, color: r.color, text: speedText(r.speed) })), v => v / top); }
    }
    const at = k => rows.find(r => r.kind === k), g = at('gpu'), best = [at('cores'), at('simd')].filter(Boolean).sort((a, b) => b.speed - a.speed)[0];
    if (g && best) {
      const step = g.ms / g.steps, copies = g.upload + g.download, ratio = g.speed / best.speed, slow = at('js') ? g.speed / at('js').speed : 0;
      note.textContent = `Against the best CPU run the GPU is ${ratio >= 1 ? `${pretty(ratio, 2)} times faster` : `${pretty(1 / ratio, 2)} times slower`}. Against one core of plain JavaScript it would read ${pretty(slow, 2)} times: same GPU, weaker opponent. `
        + `One copy in and one out take ${pretty(copies, 2)} ms, as long as ${Math.max(1, Math.round(copies / step)).toLocaleString('en')} time steps on the GPU. Largest error of any run: ${pretty(Math.max(...rows.map(r => r.error)), 2)} (32-bit numbers).`;
    } else if (best) note.textContent = `${note.textContent} The CPU runs still show what SIMD and several cores are worth.`;
    go.textContent = 'Run again'; lock(false);
  } }, 'Run on this device');
  const sweep = el('button', { type: 'button', class: 'button', onclick: async () => {
    if (busy) return; lock(true); const sizes = [32, 64, 128, 256, 512, 1024, 2048], lines = { cores: [], gpu: [] };
    for (const n of sizes) for (const kind of ['cores', 'gpu']) {
      sweep.textContent = `Grid ${n} × ${n}`;
      try { lines[kind].push([n, (await measure(kind, n)).speed]); } catch { /* too large or no GPU: leave the point out */ }
    }
    const series = [['cores', 'CPU, all cores, SIMD', 'var(--cpu)'], ['gpu', 'GPU', 'var(--gpu)']].filter(([k]) => lines[k].length).map(([k, name, color]) => ({ name, color, dots: true, line: true, xs: lines[k].map(p => Math.log2(p[0])), ys: lines[k].map(p => p[1]) }));
    new LineChart(chart, { title: 'Million cells per second against grid size', height: 260, x: 'Cells per side', xTicks: sizes.map(n => [Math.log2(n), String(n)]), logY: true, series, label: 'Speed against grid size' });
    sweep.textContent = 'Find the crossover'; lock(false);
  } }, 'Find the crossover');
  host.append(el('p', { class: 'label' }, 'Grid'), segments([[256, '256²'], [512, '512²'], [1024, '1024²'], [2048, '2048²']], N, v => { N = v; }, 'Grid size'), el('div', { class: 'row', style: 'margin:14px 0' }, go, sweep), who, out, note, chart);
}

/** Flow past an obstacle that you can draw. */
export function flowLab(host, { full = true } = {}) {
  const SIZES = full ? [[256, 'Small'], [512, 'Medium'], [1024, 'Large']] : [[384, '']];
  let nx = full ? 512 : 384, ny, where = 'gpu', view = 1, Re = 150, sim = null, solid, running = true, visible = true, drawing = false, per = 8, turn = 0, erase = false;
  const u0 = 0.1, stage = el('div', { class: 'stage' }), read = el('output', { class: 'read' }, 'Starting…'), D = () => Math.round(ny / 6);
  const canvas = () => { const c = el('canvas', { width: nx, height: ny, role: 'img', 'aria-label': 'Flow past a cylinder, computed live' }); stage.replaceChildren(c); if (full) c.addEventListener('pointerdown', down); return c; };
  const omega = () => rate(Re, D(), u0);
  async function start(keep = false) {
    const me = ++turn; sim?.destroy?.(); sim = null; ny = nx * 3 / 8; if (!keep || solid?.length !== nx * ny) solid = cylinder(nx, ny, D());
    let g = where === 'gpu' ? await gpu() : {};
    if (me !== turn) return;
    if (g.device) {
      try {
        const c = canvas(), context = c.getContext('webgpu'), format = g.api.getPreferredCanvasFormat(); context.configure({ device: g.device, format });
        const s = await GpuFlow.create(g.device, nx, ny, u0, format); if (me !== turn) return s.destroy(); s.setSolid(solid); sim = { gpu: s, context, device: g.device, destroy: () => s.destroy() };
      } catch { g = { why: 'The GPU version could not start.' }; }
    }
    if (!sim) {
      if (where === 'gpu') { why.textContent = `${g.why} Running on the CPU instead.`; where = 'cpu'; if (full) { nx = 256; ny = 96; solid = cylinder(nx, ny, D()); mark(places, 'cpu', PLACES); mark(sizes, nx, SIZES); } }
      const c = canvas(), pen = c.getContext('2d'), s = new CpuFlow(nx, ny, u0); s.setSolid(solid); sim = { cpu: s, pen, image: pen.createImageData(nx, ny) };
    }
    per = sim.gpu ? 10 : 2; loop(me);
  }
  async function loop(me) {
    let shown = 0, speed = 0;
    while (me === turn && host.isConnected) {
      if (!running || !visible || document.hidden) { await new Promise(ok => setTimeout(ok, 200)); continue; }
      const t0 = performance.now(), scale = D() / u0 / 6, count = per;
      if (sim.gpu) { sim.gpu.omega = omega(); sim.gpu.frame(count, sim.context.getCurrentTexture().createView(), view, scale); await sim.device.queue.onSubmittedWorkDone(); }
      else { sim.cpu.omega = omega(); sim.cpu.step(count); sim.cpu.paint(sim.image.data, view, scale); sim.pen.putImageData(sim.image, 0, 0); }
      const ms = performance.now() - t0, now = nx * ny * count / ms / 1e3; speed = speed ? 0.9 * speed + 0.1 * now : now;
      per = Math.max(1, Math.min(200, Math.round(count * Math.max(0.5, Math.min(1.5, 13 / Math.max(ms, 0.5))))));      // aim at 13 ms per picture
      if (t0 - shown > 400) { shown = t0; read.textContent = `${sim.gpu ? 'GPU' : 'CPU, one core'}: ${pretty(speed, 2)} million cell updates per second, ${nx} × ${ny} cells, ${count} steps per picture`; }
      await new Promise(ok => requestAnimationFrame(ok));
    }
  }
  const wall = e => {
    const c = stage.firstChild, b = c.getBoundingClientRect(), i = Math.floor((e.clientX - b.left) / b.width * nx), j = Math.floor((1 - (e.clientY - b.top) / b.height) * ny), rad = Math.max(2, Math.round(ny / 40));
    for (let dj = -rad; dj <= rad; dj++) for (let di = -rad; di <= rad; di++) { const a = i + di, q = j + dj; if (di * di + dj * dj <= rad * rad && a > 3 && a < nx - 3 && q > 0 && q < ny - 1) solid[q * nx + a] = erase ? 0 : 1; }
    (sim?.gpu ?? sim?.cpu)?.setSolid(solid);
  };
  const down = e => { drawing = true; e.target.setPointerCapture(e.pointerId); wall(e); e.target.onpointermove = m => drawing && wall(m); e.target.onpointerup = e.target.onpointercancel = () => { drawing = false; }; };
  const why = el('p', { class: 'small', 'aria-live': 'polite' });
  const mark = (box, value, list) => { [...(box?.children ?? [])].forEach((b, i) => b.setAttribute('aria-pressed', String(list[i][0] === value))); };
  const PLACES = [['gpu', 'GPU'], ['cpu', 'CPU, one core']]; let places, sizes;
  host.append(stage, read);
  if (full) {
    const reOut = el('output', {}, String(Re)), pause = el('button', { type: 'button', class: 'button', onclick: () => { running = !running; pause.textContent = running ? 'Pause' : 'Go on'; } }, 'Pause');
    host.append(why, el('div', { class: 'controls' },
      places = segments(PLACES, where, v => { where = v; why.textContent = ''; start(true); }, 'Where to compute'),
      sizes = segments(SIZES, nx, v => { nx = v; start(); }, 'Grid size'),
      segments([[1, 'Rotation'], [0, 'Speed']], view, v => { view = v; }, 'What to show'),
      segments([[false, 'Finger draws walls'], [true, 'Finger erases']], erase, v => { erase = v; }, 'What drawing does'),
      el('label', { class: 'slide' }, 'Reynolds number', reOut, el('input', { type: 'range', min: 20, max: 400, step: 10, value: Re, oninput: e => { Re = +e.target.value; reOut.textContent = Re; } }))),
      el('div', { class: 'row' }, pause, el('button', { type: 'button', class: 'button', onclick: () => { solid = cylinder(nx, ny, D()); start(true); } }, 'Start over')));
  }
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(stage);
  setTimeout(start);                                        // after the page is in place
}
