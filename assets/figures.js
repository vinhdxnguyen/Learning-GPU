// Drawings, made in code. All are 340 units wide so that text stays readable on a phone.
const R = (x, y, w, h, c = 'box', r = 3) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" class="${c}"/>`;
const T = (x, y, s, c = '', a = 'middle') => `<text x="${x}" y="${y}" text-anchor="${a}" class="${c}">${s}</text>`;
const L = (x1, y1, x2, y2, c = 'line', m = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${c}"${m ? ` marker-end="url(#${m})"` : ''}/>`;
const S = (h, label, body) => `<svg viewBox="0 0 340 ${h}" role="img" aria-label="${label}"><defs><marker id="arr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0.8 7 4 0 7.2z" class="head"/></marker><marker id="arg" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0.8 7 4 0 7.2z" class="headg"/></marker></defs>${body}</svg>`;
const range = n => Array.from({ length: n }, (_, i) => i);

export const FIGURES = {
  anatomy: S(196, 'Areas of a CPU and a GPU', (() => {
    let s = T(80, 14, 'CPU', 'b') + T(260, 14, 'GPU', 'b') + R(4, 22, 152, 150, 'chip', 6) + R(184, 22, 152, 150, 'chip', 6);
    for (const i of range(4)) { const x = 12 + (i % 2) * 70, y = 30 + (i >> 1) * 46; s += R(x, y, 66, 42, 'c1') + R(x + 4, y + 4, 26, 34, 'c0') + T(x + 47, y + 26, 'core', 'inv s'); }
    s += R(12, 124, 136, 40, 'mem') + T(80, 148, 'cache', 's');
    for (const j of range(8)) { s += R(190, 28 + j * 14.5, 6, 11, 'mem', 1); for (const i of range(12)) s += R(199 + i * 11.1, 28 + j * 14.5, 8.8, 11, 'g1', 1); }
    s += R(190, 147, 140, 17, 'mem') + T(260, 160, 'cache', 's');
    return s + T(80, 190, 'few strong cores', 's') + T(260, 190, 'very many simple units', 's');
  })()),
  grid: S(178, 'A grid of blocks, one block of threads, one thread', (() => {
    let s = T(60, 14, 'grid', 'b') + T(180, 14, 'block', 'b') + T(292, 14, 'thread', 'b');
    for (const j of range(4)) for (const i of range(4)) s += R(6 + i * 28, 24 + j * 28, 24, 24, i === 2 && j === 1 ? 'g1' : 'g0');
    s += L(88, 64, 122, 40, 'thin') + L(88, 66, 122, 132, 'thin') + R(124, 24, 112, 112, 'chip');
    for (const j of range(8)) for (const i of range(8)) s += `<circle cx="${132 + i * 13.7}" cy="${32 + j * 13.7}" r="3.6" class="${i === 5 && j === 3 ? 'g1' : 'g2'}"/>`;
    s += L(205, 73, 254, 60, 'thin') + R(256, 40, 78, 66, 'chip') + T(295, 58, 'my index', 's') + T(295, 76, 'my registers', 's') + T(295, 94, 'one result', 's');
    return s + T(60, 152, 'blocks run in', 's') + T(60, 167, 'any order', 's') + T(180, 152, 'share fast memory,', 's') + T(180, 167, 'meet at barriers', 's');
  })()),
  ladder: S(204, 'Bandwidths between memories', R(6, 18, 130, 88, 'chip', 6) + T(71, 36, 'CPU', 'b') + R(18, 46, 106, 48, 'mem') + T(71, 66, 'host memory', 's') + T(71, 83, '614 GB/s', 'b s')
    + R(204, 18, 130, 88, 'chipg', 6) + T(269, 36, 'GPU', 'b') + R(216, 46, 106, 48, 'mem') + T(269, 66, 'GPU memory', 's') + T(269, 83, '4800 GB/s', 'b s')
    + L(138, 70, 201, 70, 'line', 'arr') + L(201, 78, 138, 78, 'line', 'arr') + T(170, 60, 'PCIe', 's') + T(170, 96, '64 GB/s', 'b s') + T(170, 110, 'each way', 's')
    + T(6, 136, 'GPU memory', 's', 'start') + R(100, 126, 234, 13, 'g1', 2) + T(6, 158, 'host memory', 's', 'start') + R(100, 148, 30, 13, 'c1', 2) + T(6, 180, 'the link', 's', 'start') + R(100, 170, 3, 13, 'warn', 1)
    + T(170, 200, 'length of bar = bytes per second', 's')),
  stencil: S(172, 'Five-point stencil from the old to the new field', (() => {
    let s = T(76, 14, 'old field u', 'b') + T(264, 14, 'new field v', 'b');
    for (const [ox, k] of [[8, 0], [196, 1]]) for (const j of range(6)) for (const i of range(6)) {
      const edge = i === 0 || j === 0 || i === 5 || j === 5, hit = (i === 3 && j === 2) || (!k && ((Math.abs(i - 3) + Math.abs(j - 2)) === 1));
      s += R(ox + i * 23, 22 + j * 23, 20, 20, edge ? 'mem' : hit ? (k ? 'g1' : 'c1') : 'g0', 2);
    }
    return s + L(150, 78, 190, 78, 'line', 'arr') + T(170, 70, '1 cell', 's');
  })()),
  tree: S(152, 'Pairwise sum in three rounds', (() => {
    let s = ''; const v = [3, 1, 4, 1, 5, 9, 2, 6], rows = [v, [4, 5, 14, 8], [9, 22], [31]], xs = [range(8).map(i => 28 + i * 40.5)];
    for (const k of [1, 2, 3]) xs.push(rows[k].map((_, i) => (xs[k - 1][2 * i] + xs[k - 1][2 * i + 1]) / 2));
    rows.forEach((r, k) => r.forEach((n, i) => { const x = xs[k][i], y = 18 + k * 40; if (k) s = L(xs[k - 1][2 * i], y - 28, x, y - 11, 'thin') + L(xs[k - 1][2 * i + 1], y - 28, x, y - 11, 'thin') + s; s += R(x - 14, y - 12, 28, 23, k ? 'g1' : 'g0') + T(x, y + 4, n, k ? 'inv' : ''); }));
    return s;
  })()),
  layout: S(150, 'Array of structures and structure of arrays', (() => {
    const names = ['ρ', 'u', 'v', 'p'], cls = ['c1', 'g1', 'm1', 'mem']; let s = T(6, 14, 'Array of structures', 'b', 'start') + T(6, 90, 'Structure of arrays', 'b', 'start');
    for (const i of range(16)) { const q = i % 4, x = 6 + i * 20.6; s += R(x, 22, 18.6, 24, cls[q], 2) + T(x + 9.3, 39, names[q], q < 3 ? 'inv' : ''); const k = i >> 2; s += R(x, 98, 18.6, 24, cls[k], 2) + T(x + 9.3, 115, names[k], k < 3 ? 'inv' : ''); }
    for (const i of range(4)) s += T(6 + i * 82.4 + 40, 61, `cell ${i}`, 's'); return s + T(47, 138, 'ρ of cells 0 to 3', 's');
  })()),
  formats: S(214, 'CSR, ELLPACK and SELL', (() => {
    const len = [2, 3, 1, 6, 2, 3, 2, 1]; let s = T(52, 14, 'rows', 'b') + T(168, 14, 'ELLPACK', 'b') + T(284, 14, 'SELL-4-8', 'b');
    len.forEach((n, j) => { for (const i of range(6)) { s += i < n ? R(6 + i * 15, 24 + j * 21, 13, 17, 'c1', 2) : ''; s += R(122 + i * 15, 24 + j * 21, 13, 17, i < n ? 'g1' : 'pad', 2); } });
    const sorted = [...len].sort((a, b) => b - a); sorted.forEach((n, j) => { const w = j < 4 ? 6 : 2; for (const i of range(w)) s += R(238 + i * 15, 24 + j * 21 + (j > 3 ? 8 : 0), 13, 17, i < n ? 'g1' : 'pad', 2); });
    return s + T(52, 208, '20 entries', 's') + T(168, 208, '48 stored', 's') + T(284, 208, '32 stored', 's');
  })()),
  colours: S(150, 'Triangles in six colours', (() => {
    let s = ''; const cls = ['c1', 'g1', 'm1', 'c0', 'g0', 'mem'], d = 50, at = (i, j) => [20 + i * d, 14 + j * 40];
    const col = (i, j, k) => ((i + j) % 3) * 2 + k;
    for (const j of range(3)) for (const i of range(6)) { const a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), e = at(i + 1, j + 1); s += `<path d="M${a} ${b} ${e}z" class="${cls[col(i, j, 0)]} edge"/><path d="M${a} ${e} ${c}z" class="${cls[col(i, j, 1)]} edge"/>`; }
    return s;
  })()),
  faceloop: S(172, 'Writes of a face loop and of a cell loop', (() => {
    let s = T(80, 14, 'loop over faces', 'b') + T(260, 14, 'loop over cells', 'b');
    for (const ox of [20, 200]) for (const [i, j] of [[1, 0], [0, 1], [1, 1], [2, 1], [1, 2]]) s += R(ox + i * 42, 24 + j * 42, 38, 38, i === 1 && j === 1 ? (ox < 100 ? 'warn' : 'g1') : 'g0');
    const face = ox => [[ox + 42 + 19, 64], [ox + 40, 85], [ox + 42 + 40, 85], [ox + 42 + 19, 106]];
    face(20).forEach(([x, y]) => { s += L(x + (x === 81 ? 0 : x < 81 ? -10 : 10), y + (y === 85 ? 0 : y < 85 ? -10 : 10), x + (x === 81 ? 0 : x < 81 ? 12 : -12), y + (y === 85 ? 0 : y < 85 ? 12 : -12), 'line', 'arr'); });
    face(200).forEach(([x, y]) => { s += `<circle cx="${x + (x === 261 ? 0 : x < 261 ? -9 : 9)}" cy="${y + (y === 85 ? 0 : y < 85 ? -9 : 9)}" r="3" class="c1"/>` + L(x + (x === 261 ? 0 : x < 261 ? -7 : 7), y + (y === 85 ? 0 : y < 85 ? -7 : 7), x + (x === 261 ? 0 : x < 261 ? 11 : -11), y + (y === 85 ? 0 : y < 85 ? 11 : -11), 'thin'); });
    return s + T(80, 166, '4 threads write here', 's') + T(260, 166, '1 thread reads 4, writes here', 's');
  })()),
  d2q9: S(172, 'The nine directions of D2Q9', (() => {
    let s = ''; const c = [[1, 0], [0, -1], [-1, 0], [0, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]];
    for (const j of range(3)) for (const i of range(3)) s += R(95 + i * 50, 11 + j * 50, 50, 50, i === 1 && j === 1 ? 'g0' : 'chip', 0);
    c.forEach(([x, y], k) => { s += L(170 + x * 8, 86 + y * 8, 170 + x * 46, 86 + y * 46, k < 4 ? 'line' : 'lineg', k < 4 ? 'arr' : 'arg') + T(170 + x * 60 - (x && y ? 0 : 0) + (x === 0 ? 10 : 0), 90 + y * 58 + (y === 0 ? -8 : 0), k + 1, 'b s'); });
    return s + '<circle cx="170" cy="86" r="5" class="c1"/>' + T(183, 99, '0', 'b s') + T(30, 80, '1 to 4: 1/9', 's', 'middle') + T(312, 80, '5 to 8:', 's') + T(312, 95, '1/36', 's');
  })()),
  vcycle: S(168, 'V-cycle on four grids', (() => {
    const p = [[30, 24], [80, 64], [130, 104], [170, 142], [210, 104], [260, 64], [310, 24]]; let s = '';
    for (const i of range(6)) s += L(p[i][0], p[i][1], p[i + 1][0] - (i < 3 ? 6 : 6), p[i + 1][1] - (i < 3 ? 7 : -7), i < 3 ? 'line' : 'lineg', i < 3 ? 'arr' : 'arg');
    p.forEach(([x, y], i) => { s += `<circle cx="${x}" cy="${y}" r="9" class="${i === 3 ? 'warn' : i < 3 ? 'c1' : 'g1'}"/>`; });
    ['127³', '63³', '31³'].forEach((n, i) => { s += T(170, 28 + i * 40, n, 's'); });
    return s + T(170, 166, 'solve', 's') + T(46, 112, 'pass the', 's') + T(46, 127, 'residual down', 's') + T(292, 112, 'bring the', 's') + T(292, 127, 'correction up', 's');
  })()),
  chain: S(122, 'The operator as a chain of small steps', (() => {
    const n = [['P, G', 'nodes to', 'elements'], ['B', 'to quadra-', 'ture points'], ['D', 'geometry,', 'material'], ['Bᵀ', 'back to', 'elements'], ['Gᵀ, Pᵀ', 'add at', 'nodes']]; let s = '';
    n.forEach(([a, b, c], i) => { const x = 4 + i * 67.5; s += R(x, 14, 58, 44, i === 2 ? 'g1' : 'chip') + T(x + 29, 41, a, i === 2 ? 'inv b' : 'b') + T(x + 29, 78, b, 's') + T(x + 29, 92, c, 's'); if (i < 4) s += L(x + 58, 36, x + 65, 36, 'line', 'arr'); });
    return s + T(170, 116, 'only D is stored', 'b s');
  })()),
  halo: S(186, 'Overlap of computing and communication', (() => {
    let s = ''; for (const [k, y] of [[0, 14], [1, 84]]) { for (const j of range(6)) s += R(8, y + j * 10, 92, 9, j === 0 && k === 1 || j === 5 && k === 0 ? 'pad' : j === 1 && k === 1 || j === 4 && k === 0 ? 'c1' : 'g0', 1); s += T(54, y + (k ? 73 : -3), k ? 'GPU 1' : 'GPU 0', 's'); }
    s += L(104, 58, 104, 88, 'line', 'arr') + L(112, 98, 112, 69, 'line', 'arr') + T(120, 82, 'halo', 's', 'start');
    s += T(236, 14, 'one time step', 'b') + R(160, 26, 30, 22, 'c1') + R(192, 26, 142, 22, 'g1') + T(262, 41, 'inner cells', 'inv s') + R(192, 54, 84, 22, 'mem') + T(234, 69, 'exchange', 's') + T(175, 90, 'edges', 's') + T(306, 69, 'free', 's');
    return s + T(246, 122, 'without overlap', 's') + R(160, 130, 100, 16, 'g1') + R(262, 130, 72, 16, 'mem') + T(247, 166, 'the exchange adds up', 's');
  })()),
};
