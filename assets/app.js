import { el, pretty } from './charts.js';
import { raceLab, flowLab } from './lab.js';
import { FIGURES } from './figures.js';
import { WIDGETS, ROWS } from './widgets.js';
import { HEAT } from './gpu.js';
import { FLOW } from './flow.js';
import beginner from '../content/beginner.js';
import intermediate from '../content/intermediate.js';
import advanced from '../content/advanced.js';
import { LEVELS } from '../content/levels.js';
import { CODES } from '../content/codes.js';
import { NEXT } from '../content/next.js';
import { PRACTICE, commands } from '../content/practice.js';
import { ROUTES } from '../content/routes.js';
import { TERMS, GROUPS, CHEATS, FORMULAS } from '../content/terms.js';
import { SOURCES } from '../content/sources.js';

const LESSONS = [beginner, intermediate, advanced].flatMap((list, level) => list.map(l => ({ ...l, level })));
const main = document.getElementById('main');
const byId = Object.fromEntries(LESSONS.map(l => [l.id, l]));
const cite = Object.fromEntries(SOURCES.map((s, i) => [s[0], i + 1]));
const COLAB = 'https://colab.research.google.com/github/vinhdxnguyen/Learning-GPU/blob/main/practice/run_on_a_gpu.ipynb';
let R = {}, F = {};             // data/results.json and data/files.json

// ---------- numbers from the runs ----------
const get = path => path.split('.').reduce((o, k) => o?.[k], R);
const FORMAT = { e: v => pretty(v, 2), '%': v => `${+(100 * v).toPrecision(2)} %`, 0: v => Math.round(v).toLocaleString('en'), m: v => (v / 60).toFixed(1) };
const number = (path, f) => {
  const v = get(path);
  if (v == null) { console.error('missing result', path); return '–'; }
  return !f ? String(v) : FORMAT[f] ? FORMAT[f](v) : v.toFixed(+f).replace('-', '−');
};
// On a phone, two equations side by side become two lines.
const even = s => (s.match(/\\begin/g)?.length ?? 0) === (s.match(/\\end/g)?.length ?? 0) && s.replace(/\\[{}]/g, '').split('{').length === s.replace(/\\[{}]/g, '').split('}').length;
const stackMath = html => innerWidth > 560 ? html : html.replace(/\$\$([^$]+)\$\$/g, (all, eq) => { const parts = eq.split('\\qquad'); return parts.length > 1 && parts.every(even) ? parts.map(q => '$$' + q.trim() + '$$').join('') : all; });
const fill = html => stackMath(html)
  .replace(/\{\{([\w.]+)(?:\|([^}]+))?\}\}/g, (_, p, f) => number(p, f))
  .replace(/\[\[(\w+)\]\]/g, (_, id) => {
    if (!cite[id]) console.error('unknown source', id);
    return `<sup><a href="#source-${id}" aria-label="Source ${cite[id]}">[${cite[id]}]</a></sup>`;
  });

// ---------- progress, kept on this device only ----------
const KEY = 'learning-gpu-done';
const store = { get: () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { return []; } }, set: v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* private mode */ } } };
let done = new Set(store.get().filter(id => byId[id]));
const finish = id => { if (!done.has(id)) { done.add(id); store.set([...done]); side(); } };

// ---------- shared pieces ----------
const make = html => { const d = document.createElement('div'); d.innerHTML = fill(html); return d; };
const math = node => window.renderMathInElement?.(node, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false, ignoredTags: ['script', 'style', 'pre', 'code', 'textarea'] });
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const colour = text => {
  const rule = /("""[\s\S]*?"""|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#(?!\s*(?:include|pragma|define|if|endif|else|undef))[^\n]*|\/\/[^\n]*)|(__\w+__|#pragma[^\n]*|@\w+(?:\.\w+)*|<<<|>>>)|\b(def|class|return|for|while|in|if|elif|else|import|from|as|with|lambda|const|int|double|float|real|void|bool|auto|struct|template|using|not|and|or|None|True|False|fn|let|var|kernel|global|size_t)\b/g;
  let out = '', at = 0, m;
  while ((m = rule.exec(text))) {
    out += esc(text.slice(at, m.index)) + `<span class="tok-${m[1] || m[3] ? 'c' : m[2] ? 's' : m[4] ? 'g' : 'k'}">${esc(m[0])}</span>`;
    at = m.index + m[0].length;
  }
  return out + esc(text.slice(at));
};
const copyButton = read => el('button', { type: 'button', class: 'button copy', onclick: async e => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText(read()); b.textContent = 'Copied'; } catch { b.textContent = 'Select and copy'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
} }, 'Copy');
const codeBlock = (text, long = false) => { const code = el('code'); code.innerHTML = long === 'plain' ? esc(text) : colour(text); return el('div', { class: long ? 'code long' : 'code' }, el('pre', { tabindex: 0 }, code), copyButton(() => text)); };

const routesBox = host => {
  const out = el('div'), seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Programming route' });
  const pick = i => { out.replaceChildren(codeBlock(ROUTES[i][1])); [...seg.children].forEach((b, k) => b.setAttribute('aria-pressed', String(k === i))); };
  ROUTES.forEach(([name], i) => seg.append(el('button', { type: 'button', onclick: () => pick(i) }, name)));
  host.replaceChildren(seg, out); pick(0);
};

/** Wake up the live parts of a piece of HTML. */
function enliven(node) {
  for (const c of node.querySelectorAll('.code')) if (!c.querySelector('.copy')) {
    const code = c.querySelector('code'), text = code.textContent;
    code.innerHTML = colour(text); c.querySelector('pre').tabIndex = 0; c.append(copyButton(() => text));
  }
  for (const f of node.querySelectorAll('[data-figure]')) f.innerHTML = FIGURES[f.dataset.figure];
  for (const b of node.querySelectorAll('[data-rows]')) b.innerHTML = ROWS(R)[b.dataset.rows]();
  for (const h of node.querySelectorAll('[data-routes]')) routesBox(h);
  for (const tb of node.querySelectorAll('table.stack')) {
    const heads = [...tb.querySelectorAll('thead th')].map(h => h.textContent);
    for (const tr of tb.querySelectorAll('tbody tr')) [...tr.children].forEach((td, i) => { td.dataset.l = heads[i]; if (i && !td.querySelector(':scope > span.v')) { const v = el('span', { class: 'v' }); v.append(...td.childNodes); td.append(v); } });
  }
  const widgets = WIDGETS(R);
  for (const c of node.querySelectorAll('[data-chart]')) {
    widgets[c.dataset.chart](c);
    for (const f of c.querySelectorAll('figcaption')) f.innerHTML = fill(f.innerHTML);
  }
  math(node);
}

// ---------- pages ----------
const meter = () => el('div', { class: 'meter', role: 'img', 'aria-label': `${done.size} of ${LESSONS.length} lessons finished` }, ...LESSONS.flatMap((l, i) => [...(i && LESSONS[i - 1].level !== l.level ? [el('i', { class: 'gap' })] : []), el('i', { class: done.has(l.id) ? 'on' : '' })]));
const codeLinks = () => `<ul class="links plain">${CODES.map(c => `<li><a href="#code-${c.id}"><span>${c.name}<small>${c.short}</small></span><span class="t">${c.status}</span></a></li>`).join('')}</ul>`;

function home() {
  const next = LESSONS.find(l => !done.has(l.id)) ?? LESSONS[0];
  const page = make(`
<section class="band wide">
  <h1>GPU programming for CFD and FEA</h1>
  <p class="lead">From your first kernel to solvers on many GPUs. Every step shows what the CPU does better and what the GPU does better.</p>
  <div id="hero"></div>
  <p class="small">A real flow solver, running now on the processor of your device. You can <a href="#lab-flow" style="color:inherit">change it in the lab</a>.</p>
  <div class="row"><a class="button main" href="#${next.id}">${done.size ? 'Continue' : 'Start'}: ${next.title}</a><a class="button" href="#lab">Race CPU against GPU</a></div>
</section>
<h2>Where do you start?</h2>
<ul class="links plain">
<li><a href="#why"><span>I have never programmed a GPU<small>Level 1, nine lessons</small></span></a></li>
<li><a href="#memory"><span>I know kernels, I want fast solvers<small>Level 2, from memory layout to multigrid’s building blocks</small></span></a></li>
<li><a href="#tuning"><span>I write simulation codes<small>Level 3, multigrid, matrix-free, several GPUs, neural operators</small></span></a></li>
<li><a href="#code-openfoam"><span>I use OpenFOAM<small>What its new GPU version does, and how to set it up</small></span></a></li>
<li><a href="#terms"><span>I only need to look something up<small>${TERMS.length} terms, a command table and formulas</small></span></a></li>
</ul>
<h2>Learn it, see it, run it</h2>
<div class="facts">
<div><b>${LESSONS.length}</b>lessons in three levels, each with questions and numbers</div>
<div><b>2</b>labs that use the CPU and GPU of your phone or computer</div>
<div><b>${PRACTICE.length}</b><a href="#practice">practice folders</a> that build for CPU, NVIDIA and AMD</div>
</div>
<h2>What we measured</h2>
<p>These results come from the practice code on four virtual cores of a cloud CPU. No GPU was involved:</p>
<div class="facts">
<div><b>{{lab.gain|0}}×</b>faster heat solver from SIMD and four cores, compared with plain JavaScript on one core</div>
<div><b>316 → 7</b>iterations from plain conjugate gradients to multigrid on two million unknowns</div>
<div><b>{{ai.error_mean|%}}</b>mean error of our neural operator. It saved the solver only a few iterations</div>
</div>
<p>A fair GPU comparison starts from the best CPU code. <a href="#verify">Why this matters</a></p>
<h2>Open source codes</h2>
${codeLinks()}
<h2>After CPU and GPU</h2>
<p>Common memory, wafer-size chips, neuromorphic and quantum computing: <a href="#next">what ships, what is research and what is still a question</a>.</p>
<p class="small foot"><a href="#sources">Sources</a> · <a href="#about">How the results were made, privacy, copyright</a></p>`);
  flowLab(page.querySelector('#hero'), { full: false });
  return page;
}

function learn() {
  const total = LESSONS.reduce((n, l) => n + l.minutes, 0);
  const page = make(`<h1>Lessons</h1><p class="lead">${LESSONS.length} lessons, about ${Math.round(total / 60)} hours of reading. ${done.size ? `You have finished ${done.size}.` : 'Start at the level that fits you.'}</p><div id="meter"></div><div class="levels">
${LEVELS.map((v, i) => `<section class="level"><h2>Level ${i + 1}: ${v.title}</h2><p>${v.text}</p><ul class="links">${LESSONS.filter(l => l.level === i).map(l => `<li class="${done.has(l.id) ? 'done' : ''}"><a href="#${l.id}"><span class="dot"></span>${l.title}<span class="t">${l.minutes} min</span></a></li>`).join('')}</ul></section>`).join('')}
<section class="level"><h2>Beyond</h2><p>Real codes, and what may come next.</p><ul class="links plain">${CODES.map(c => `<li><a href="#code-${c.id}">${c.name}<span class="t">${c.field}</span></a></li>`).join('')}<li><a href="#next">After CPU and GPU<span class="t">open chapter</span></a></li></ul></section></div>`);
  page.querySelector('#meter').replaceWith(meter());
  if (done.size) page.append(el('button', { type: 'button', class: 'button', onclick: () => { done = new Set(); store.set([]); side(); show(); } }, 'Clear my progress'));
  return page;
}

function lesson(l) {
  const i = LESSONS.indexOf(l), before = LESSONS[i - 1], after = LESSONS[i + 1];
  const page = make(`<p class="crumb"><a href="#learn">Lessons</a><span>Level ${l.level + 1}: ${LEVELS[l.level].title}</span><span>${l.minutes} min</span></p><h1>${l.title}</h1>${l.body}`);
  const quiz = el('section', { class: 'quiz' }, el('h2', {}, 'Check yourself'));
  let open = l.quiz.length;
  l.quiz.forEach(q => {
    const why = el('p', { class: 'why', 'aria-live': 'polite' }), set = el('fieldset', {}, el('legend', {}, q.q));
    q.a.forEach((text, k) => set.append(el('button', { type: 'button', onclick: e => {
      const right = k === q.right;
      e.currentTarget.className = right ? 'right' : 'wrong';
      why.textContent = right ? `Right. ${q.why}` : 'Not quite. Try another answer.';
      if (right) { for (const b of set.querySelectorAll('button')) b.disabled = true; if (--open === 0) finish(l.id); }
    } }, text)));
    set.append(why); quiz.append(set);
  });
  page.append(quiz, el('nav', { class: 'steps', 'aria-label': 'Next lesson' },
    before ? el('a', { class: 'button', href: `#${before.id}` }, `← ${before.title}`) : el('span'),
    after ? el('a', { class: 'button', href: `#${after.id}`, onclick: () => finish(l.id) }, `${after.title} →`) : el('a', { class: 'button', href: '#next', onclick: () => finish(l.id) }, 'After CPU and GPU →')));
  return page;
}

function lab() {
  const page = make(`<h1>Lab</h1><p class="lead">Your own device computes here, on its CPU and on its GPU. Nothing is sent anywhere.</p>
<h2 id="lab-race" style="margin-top:.6em">CPU against GPU, fairly</h2>
<p>The <a href="#stencil">heat equation</a>, four ways, with the same 32-bit numbers and the same exact answer to compare with. The CPU gets SIMD instructions and all its cores.</p>
<div id="race"></div>
<details><summary>Read the GPU kernel</summary><div id="heatcode"></div></details>
<h2 id="lab-flow">Flow past anything you draw</h2>
<p>A <a href="#lbm">lattice Boltzmann</a> solver. Draw walls with your finger, change the Reynolds number, and move the work from the GPU to one CPU core.</p>
<div id="flow"></div>
<p class="small">Small grids show the vortices, not accurate forces. With drawn walls the Reynolds number still refers to the diameter of the first cylinder.</p>
<details><summary>Read the flow kernel</summary><div id="flowcode"></div></details>
<h2>If no GPU is found</h2>
<p>The labs need WebGPU. On an iPhone it is part of Safari from iOS 26 on [[webkit26]]. Without it the CPU parts still run. Lockdown Mode and some private windows switch it off.</p>
<p>Browsers round their clocks and phones slow down when warm, so repeat a run before you trust it. Browser code is also slower than native code: treat the ratio as a hint and the numbers of the <a href="#practice">practice folders</a> as the measurement.</p>`);
  raceLab(page.querySelector('#race')); flowLab(page.querySelector('#flow'));
  page.querySelector('#heatcode').append(codeBlock(HEAT.trim(), true)); page.querySelector('#flowcode').append(codeBlock(FLOW.trim(), true));
  return page;
}

function codesPage() {
  return make(`<h1>Open source codes</h1><p class="lead">How real projects use the GPU, what is official and what comes from third parties.</p>${codeLinks()}
<h2>Which one is for you?</h2>
<table class="stack"><thead><tr><th>You want</th><th>Look at</th><th>Why</th></tr></thead><tbody>
<tr><td>Industrial CFD on unstructured meshes</td><td><a href="#code-openfoam">OpenFOAM</a></td><td>GPU offloading is part of the main release now</td></tr>
<tr><td>Your own finite element code</td><td><a href="#code-mfem">MFEM</a></td><td>High order, matrix-free, one source for CPU and GPU</td></tr>
<tr><td>Neural networks beside a solver</td><td><a href="#code-physicsnemo">PhysicsNeMo</a></td><td>Ready network types and training tools for physics</td></tr>
<tr><td>A faster linear solver only</td><td><a href="#code-libraries">Solver libraries</a></td><td>The smallest change to an existing code</td></tr>
</tbody></table>
<p>To see how they work inside, read <a href="#faces">finite volume loops</a>, <a href="#matrixfree">matrix-free elements</a> and <a href="#port">porting a real code</a>.</p>`);
}
const codePage = c => make(`<p class="crumb"><a href="#codes">Codes</a><span>${c.field}</span><span>${c.status}</span></p><h1>${c.name}</h1>${c.body}`);

function practicePage() {
  return make(`<h1>Practice</h1><p class="lead">${PRACTICE.length} folders of short, complete programs. Most build three ways from one source: CPU, NVIDIA and AMD.</p>
<div class="row"><a class="button main" href="downloads/all-practice.zip" download>Download all (${F.all?.zip ?? 'zip'})</a><a class="button" href="${COLAB}" target="_blank" rel="noopener">Open on a free GPU in Colab</a></div>
${LEVELS.map((v, i) => `<h2>Level ${i + 1}</h2><ul class="links plain">${PRACTICE.filter(p => p.level === i).map(p => `<li><a href="#practice-${p.id}"><span>${p.title}<small>${p.goal.replace(/<\/?p>/g, '')}</small></span><span class="t">${p.id.slice(0, 2)}</span></a></li>`).join('')}</ul>`).join('')}
<h2>What was checked</h2>
<p>The CPU versions were run and measured. The CUDA and HIP kernels were compiled for both vendors, and their logic was run on a CPU. <b>They have not been run on a real GPU</b>, so no GPU time from this code is quoted anywhere. If you run them, compare your output with the output shown on each page: the results should agree, the times will not.</p>
<h2>What you need</h2>
<ul><li><b>Any Linux computer, or WSL on Windows:</b> <code>sudo apt install g++ make</code>.</li><li><b>For an NVIDIA GPU:</b> the CUDA Toolkit. <b>For an AMD GPU:</b> ROCm.</li><li><b>Only a phone or a laptop?</b> Google Colab lends an NVIDIA GPU in the browser, with limits [[colab]]. It needs a Google account.</li></ul>`);
}

function practiceOne(p) {
  const f = F[p.id], l = byId[p.lesson];
  const page = make(`<p class="crumb"><a href="#practice">Practice</a><span>Level ${p.level + 1}</span><a href="#${l.id}">Lesson: ${l.title}</a></p><h1>${p.title}</h1>${p.goal.replace('<p>', '<p class="lead">')}
<div class="status"><b>What was checked</b>${p.checked}</div>
<h2>Run it</h2><div id="cmd"></div><div class="row"><a class="button main" href="downloads/${p.id}.zip" download>Download ${p.id}.zip${f ? ` (${f.zip})` : ''}</a><a class="button" href="${COLAB}" target="_blank" rel="noopener">Open in Colab</a></div>
<h2>Files</h2><ul class="files"></ul><div id="file"></div>
<h2>What it printed here</h2><p class="small">On ${R.machine ?? 'the computer of the course'}. Times of the emulated GPU path say nothing about a GPU.</p><div id="runs"></div>
<h2>Now change it</h2><ol>${p.tasks.map(q => `<li>${q}</li>`).join('')}</ol>`);
  page.querySelector('#cmd').append(codeBlock(commands(p)));
  const view = page.querySelector('#file'), list = page.querySelector('.files');
  const names = [...new Set([...p.files, ...(p.files.includes('Makefile') ? ['../common/gpu.h', '../common/rules.mk'] : [])])];
  for (const name of names) list.append(el('li', {}, el('button', { type: 'button', onclick: async () => {
    view.replaceChildren(el('p', { class: 'small' }, 'Loading…'));
    try {
      const r = await fetch(new URL(`practice/${p.id}/${name}`, document.baseURI)); if (!r.ok) throw 0;
      view.replaceChildren(el('h3', {}, name.replace('../', '')), codeBlock((await r.text()).trimEnd(), true)); view.scrollIntoView({ block: 'start' });
    } catch { view.replaceChildren(el('p', {}, 'This file could not be loaded. It is in the download.')); }
  } }, name.replace('../', ''), el('small', {}, F[name.startsWith('../') ? 'common' : p.id]?.sizes?.[name.replace('../common/', '')] ?? ''))));
  const runs = page.querySelector('#runs');
  p.runs.forEach((name, i) => { const d = el('details', i ? {} : { open: '' }, el('summary', {}, name.replace('.txt', '').replace(/-/g, ' '))); runs.append(d);
    fetch(`data/runs/${name}`).then(r => r.ok ? r.text() : Promise.reject()).then(t => d.append(codeBlock(t.trimEnd(), 'plain')), () => d.append(el('p', { class: 'small' }, 'Could not be loaded.'))); });
  return page;
}

const slug = s => s.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const chapter = id => byId[id] ? byId[id].title : id === 'next' ? 'After CPU and GPU' : CODES.find(c => `code-${c.id}` === id)?.name;
function terms() {
  const list = [...TERMS].sort((a, b) => a[0].localeCompare(b[0], 'en'));
  const page = make(`<h1>Quick reference</h1><p class="lead">${TERMS.length} terms, a command table and formulas. Type a word, an abbreviation or a command.</p>
<input id="filter" type="search" placeholder="for example warp, CSR, halo" aria-label="Filter the terms" autocomplete="off" autocapitalize="off">
<div class="seg strip" id="groups" role="group" aria-label="Subject" style="margin-top:12px"></div>
<p class="small" id="count" aria-live="polite"></p>
<dl class="terms">${list.map(([name, g, text, more, ch]) => `<div data-g="${g}" data-t="${esc(`${name} ${more}`.toLowerCase()).replace(/"/g, '')}"><dt id="term-${slug(name)}">${name}<small>${GROUPS[g]}</small></dt><dd>${text} <a href="#${ch}">${chapter(ch)}</a></dd></div>`).join('')}</dl>
<div id="tables"><h2 id="terms-commands">CUDA and HIP commands</h2><table class="stack"><thead><tr><th>To do</th><th>CUDA</th><th>HIP</th></tr></thead><tbody>${CHEATS.map(([a, b, c]) => `<tr><td>${a}</td><td><code>${esc(b)}</code></td><td>${c === 'the same' ? c : `<code>${esc(c)}</code>`}</td></tr>`).join('')}</tbody></table>
<h2 id="terms-formulas">Formulas</h2><div class="formulas">${FORMULAS.map(([n, f, ch]) => `<a href="#${ch}"><span>${n}</span><span>\\(${f}\\)</span></a>`).join('')}</div></div>
<p class="small foot"><a href="#sources">Sources</a> · <a href="#about">About this course</a></p>`);
  const input = page.querySelector('#filter'), groups = page.querySelector('#groups'), items = [...page.querySelectorAll('.terms > div')], count = page.querySelector('#count'), tables = page.querySelector('#tables');
  let g = '';
  const apply = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean); let n = 0;
    for (const d of items) { const text = `${d.dataset.t} ${d.textContent.toLowerCase()}`, ok = (!g || d.dataset.g === g) && words.every(w => text.includes(w)); d.hidden = !ok; n += ok; }
    // names and other words for the term first, then mere mentions
    const rank = d => words.length && words.every(w => d.dataset.t.includes(w)) ? 0 : 1;
    box.append(...[...items].sort((a, b) => rank(a) - rank(b)));
    count.textContent = words.length || g ? (n ? `${n} found` : 'Nothing found. Try a shorter word, or the search at the top.') : ''; tables.hidden = Boolean(words.length || g);
  };
  const box = page.querySelector('.terms');
  input.addEventListener('input', apply);
  for (const [k, name] of [['', 'All'], ...Object.entries(GROUPS)]) groups.append(el('button', { type: 'button', 'aria-pressed': String(k === g), onclick: e => { g = k; for (const b of groups.children) b.setAttribute('aria-pressed', String(b === e.currentTarget)); apply(); } }, name));
  return page;
}

const sources = () => make(`<h1>Sources</h1><p class="lead">${SOURCES.length} entries: standards, vendor documentation, peer-reviewed papers, preprints and release notes. Each link leads to the page that was read, in December 2026.</p><ol class="refs">${SOURCES.map((s, i) => `<li id="source-${s[0]}"><b>[${i + 1}]</b> ${s[1]}. <a href="${s[4]}" target="_blank" rel="noopener">${s[2]}</a> (${s[3]}).<br><span class="small">${s[5]}</span></li>`).join('')}</ol>`);

const about = () => make(`<h1>About this course</h1>
<h2>What to rely on, and what not</h2>
<ul>
<li><b>CPU times</b> were measured on ${R.machine ?? 'one computer'}. It is a shared cloud computer: repeated runs differed by up to a factor of two in memory-bound loops. Yours will differ too.</li>
<li><b>GPU code for NVIDIA and AMD</b> was compiled with Clang 18 against small stand-in headers, not with the vendors’ own compilers, and its logic was run on a CPU that plays the threads one after another. <b>It was not run on a real GPU.</b> Such an emulation finds wrong indices and missing barriers in many cases, but not every race.</li>
<li><b>The lab code</b> ran correctly on a software implementation of WebGPU, and its CPU part in a desktop browser at phone width. It has not been tested on an iPhone. Speeds in the lab are measured on your device.</li>
<li><b>GPU speeds in the text</b> come from the cited sources and belong to the hardware named there.</li>
<li><b>Never run here:</b> the SYCL program, the CuPy and Numba CUDA routes, and the commands shown for OpenFOAM, MFEM, PhysicsNeMo and the solver libraries. They follow the documentation of these projects.</li>
<li><b>Data sheets</b> state peaks. No solver reaches them.</li>
</ul>
<h2>The neural network</h2>
<p>One network was trained for this course, a Fourier neural operator in the lesson <a href="#surrogates">Surrogates</a>:</p>
<table class="stack"><thead><tr><th>Part</th><th>Choice</th></tr></thead><tbody>
<tr><td>Input</td><td>logarithm of the conductivity and two coordinates on 64 × 64 cells</td></tr>
<tr><td>Layers</td><td>${get('ai.layers')} Fourier layers, width ${get('ai.width')}, ${get('ai.modes')} modes per direction, GELU, then a layer of 64 units</td></tr>
<tr><td>Output</td><td>the temperature on the same cells, forced to zero at the edge</td></tr>
<tr><td>Size</td><td>{{ai.parameters|0}} parameters, 32-bit numbers</td></tr>
<tr><td>Data</td><td>${get('ai.train')} solved cases for training, ${get('ai.test')} new cases for the test</td></tr>
<tr><td>Loss</td><td>mean relative L2 error</td></tr>
<tr><td>Training</td><td>Adam, learning rate 0.002 with cosine decay, ${get('ai.steps')} steps of ${get('ai.batch')} cases, {{ai.training_seconds|m}} minutes on the CPU</td></tr>
</tbody></table>
<h2>Privacy</h2><p>The app sends nothing anywhere. Your progress is stored in this browser only. Links to other sites follow the rules of those sites.</p>
<h2>Copyright</h2>
<p>© 2026 vinhdxnguyen. All rights reserved for the texts, drawings and code of this course. If you copy or fork any part of it, name this course and its address as the source, and keep the references to the original sources of everything it uses.</p>
<h2>Third-party parts</h2>
<ul>
<li><a href="https://katex.org" target="_blank" rel="noopener">KaTeX</a> sets the formulas. MIT licence.</li>
<li><a href="https://github.com/RedHatOfficial/RedHatFont" target="_blank" rel="noopener">Red Hat typefaces</a>. SIL Open Font License 1.1.</li>
</ul>
<p>Both are included with their licence texts and keep their own terms. The reference values of the cavity flow are from Ghia, Ghia and Shin [[ghia]]. All drawings and charts were made for this course. Product and project names belong to their owners. This course is not connected with any of them.</p>
<p><a href="#sources">All sources</a></p>`);

// ---------- frame ----------
function side() {
  const here = location.hash.slice(1), link = (id, title, cls = '') => `<a href="#${id}" class="${cls}"${id === here ? ' aria-current="page"' : ''}>${title}</a>`;
  document.getElementById('side').innerHTML = LEVELS.map((v, i) => `<b>Level ${i + 1}: ${v.title}</b>${LESSONS.filter(l => l.level === i).map(l => link(l.id, l.title, done.has(l.id) ? 'done' : '')).join('')}`).join('')
    + `<b>Codes</b>${CODES.map(c => link(`code-${c.id}`, c.name)).join('')}<b>Beyond</b>${link('next', 'After CPU and GPU')}<b>More</b>${link('sources', 'Sources')}${link('about', 'About')}`;
}

/** Address after the # to [page name, tab, title, function that builds it, element to scroll to]. */
function route(hash) {
  const [kind, ...rest] = hash.split('-'), id = rest.join('-');
  const code = CODES.find(c => c.id === id), folder = PRACTICE.find(p => p.id === id);
  if (byId[hash]) return [hash, 'learn', byId[hash].title, () => lesson(byId[hash])];
  if (hash === 'learn') return [hash, 'learn', 'Lessons', learn];
  if (kind === 'lab') return ['lab', 'lab', 'Lab', lab, id && hash];
  if (kind === 'practice') return folder ? [hash, 'practice', folder.title, () => practiceOne(folder)] : ['practice', 'practice', 'Practice', practicePage];
  if (kind === 'code' && code) return [hash, 'codes', code.name, () => codePage(code)];
  if (hash === 'codes' || kind === 'code') return ['codes', 'codes', 'Codes', codesPage];
  if (kind === 'terms' || kind === 'term') return ['terms', 'terms', 'Quick reference', terms, id && hash];
  if (kind === 'next') return ['next', 'learn', 'After CPU and GPU', () => make(NEXT), id && hash];
  if (kind === 'sources' || kind === 'source') return ['sources', 'terms', 'Sources', sources, id && hash];
  if (hash === 'about') return ['about', '', 'About', about];
  return ['home', '', '', home];
}

let last = null;
function show() {
  const hash = decodeURIComponent(location.hash.slice(1)) || 'home';
  if (hash === 'main') return main.focus();
  const [name, tab, title, build, target] = route(hash);
  if (name !== last || !target) {
    main.replaceChildren(...build().childNodes);
    enliven(main);
    document.title = title ? `${title} · Learning GPU` : 'Learning GPU';
    for (const a of document.querySelectorAll('#tabs a')) a.getAttribute('href') === `#${tab}` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
    side();
    if (last !== null) { window.scrollTo(0, 0); main.focus({ preventScroll: true }); }
    last = name;
  }
  if (target) { const go = () => { const node = document.getElementById(target); if (node) node.scrollIntoView(); }; go(); document.fonts?.ready.then(go); }
}

const search = document.getElementById('search'), query = document.getElementById('query'), hits = document.getElementById('hits');
const plain = html => { const d = new DOMParser().parseFromString(html.replace(/\{\{[^}]*\}\}|\[\[\w+\]\]/g, ' '), 'text/html'); return d.body.textContent.replace(/\s+/g, ' ').toLowerCase(); };
let all;
const index = () => all ??= [
  ...TERMS.map(([n, , d, more, ch]) => ({ href: `term-${slug(n)}`, title: n, more: more.toLowerCase(), kind: `Term, see ${chapter(ch)}`, text: plain(d) })),
  ...LESSONS.map(l => ({ href: l.id, title: l.title, more: l.id, kind: `Lesson, level ${l.level + 1}`, text: plain(l.body) })),
  ...CODES.map(c => ({ href: `code-${c.id}`, title: c.name, more: c.field.toLowerCase(), kind: 'Open source code', text: plain(c.short + c.body) })),
  ...PRACTICE.map(p => ({ href: `practice-${p.id}`, title: p.title, more: p.files.join(' '), kind: 'Practice', text: plain(p.goal + p.tasks.join(' ')) })),
  ...CHEATS.map(([a, b, c]) => ({ href: 'terms-commands', title: a, more: `${b} ${c}`.toLowerCase(), kind: b, text: '' })),
  { href: 'next', title: 'After CPU and GPU', more: 'future quantum neuromorphic wafer analog', kind: 'Open chapter', text: plain(NEXT) },
  { href: 'lab', title: 'Lab: CPU against GPU', more: 'webgpu benchmark race', kind: 'Lab', text: '' }, { href: 'lab-flow', title: 'Lab: flow past anything you draw', more: 'cfd cylinder vortex street lbm', kind: 'Lab', text: '' },
];
const score = (i, w) => { const t = i.title.toLowerCase(); return t === w ? 40 : t.startsWith(w) ? 20 : new RegExp(`(^|[^a-z0-9])${w.replace(/[^\w]/g, '\\$&')}`).test(t) ? 14 : t.includes(w) ? 8 : i.more.includes(w) ? 10 : i.text.includes(w) ? 1 : -1; };
const look = () => {
  const words = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const found = words.length ? index().map(i => { const s = words.map(w => score(i, w)); return { ...i, score: s.includes(-1) ? 0 : s.reduce((a, b) => a + b, 0) }; }).filter(i => i.score > 0).sort((a, b) => b.score - a.score).slice(0, 20) : [];
  hits.replaceChildren(...found.map(i => el('a', { href: `#${i.href}`, onclick: () => search.close() }, i.title, el('small', {}, i.kind))), ...(words.length && !found.length ? [el('p', {}, 'Nothing found. Try a shorter word.')] : []));
};
document.getElementById('find').addEventListener('click', () => { search.showModal(); query.focus(); query.select(); });
query.addEventListener('keydown', e => { if (e.key !== 'Enter') return; e.preventDefault(); const first = hits.querySelector('a'); if (first) { search.close(); location.hash = first.getAttribute('href'); } });
query.addEventListener('input', look);
// The on-screen keyboard covers the lower part of the page: keep the list above it.
window.visualViewport?.addEventListener('resize', () => search.style.setProperty('--room', `${Math.round(visualViewport.height - 24)}px`));
addEventListener('hashchange', show);

const load = async name => { try { return await (await fetch(`data/${name}.json`)).json(); } catch { console.error(`${name}.json is missing`); return {}; } };
[R, F] = await Promise.all([load('results'), load('files')]);
show();
