// One worker = one CPU core. It owns a strip of rows and swaps edge rows with its neighbours,
// exactly as an MPI process does. Halos are several rows deep, so messages are few.
let S = null;
const wait = port => port.box.length ? Promise.resolve(port.box.shift()) : new Promise(ok => { port.next = ok; });
const listen = port => { if (!port) return; port.box = []; port.onmessage = e => { if (port.next) { const ok = port.next; port.next = null; ok(e.data); } else port.box.push(e.data); }; };

function plain(u, v, nx, rows, steps, openLow, openHigh, r) {            // ordinary JavaScript, one number at a time
  const a = Math.fround(1 - 4 * r), b = Math.fround(r);
  for (let s = 0; s < steps; s++) {
    const last = rows - (openHigh ? s + 1 : 1);
    for (let j = openLow ? s + 1 : 1; j < last; j++) for (let c = j * nx + 1, end = c + nx - 2; c < end; c++) v[c] = a * u[c] + b * (u[c - 1] + u[c + 1] + u[c - nx] + u[c + nx]);
    [u, v] = [v, u];
  }
  return steps & 1;
}

onmessage = async ({ data: m }) => {
  if (m.do === 'init') {
    const { N, first, count, depth, r, module, low, high } = m, nx = N + 1;
    const lo = Math.max(0, first - depth), hi = Math.min(N, first + count - 1 + depth), rows = hi - lo + 1, bytes = nx * rows * 4;
    S = { ...m, nx, lo, hi, rows, side: 0 };
    listen(low); listen(high);
    if (module) {
      const memory = new WebAssembly.Memory({ initial: Math.ceil((2 * bytes + 70000 + 1024) / 65536) });
      const w = (await WebAssembly.instantiate(module, { env: { memory } })).exports;
      const at = (w.__heap_base.value + 63) & ~63;
      S.f = [new Float32Array(memory.buffer, at, nx * rows), new Float32Array(memory.buffer, at + bytes, nx * rows)];
      S.go = (k, a, b) => w.run(at + S.side * bytes, at + (1 - S.side) * bytes, nx, rows, k, a, b, r);
    } else {
      S.f = [new Float32Array(nx * rows), new Float32Array(nx * rows)];
      S.go = (k, a, b) => plain(S.f[S.side], S.f[1 - S.side], nx, rows, k, a, b, r);
    }
    for (let j = 0; j < rows; j++) { const y = Math.sin(Math.PI * (j + lo) / N) * (j + lo > 0 && j + lo < N); for (let i = 1; i < N; i++) S.f[0][j * nx + i] = S.f[1][j * nx + i] = y * Math.sin(Math.PI * i / N); }
    postMessage('ready');
  }
  if (m.do === 'run') {
    const { nx, lo, hi, first, count, depth, low, high, N } = S;
    for (let left = m.steps; left > 0;) {
      const k = Math.min(depth, left);
      if (S.go(k, +(lo > 0), +(hi < N))) S.side = 1 - S.side;
      left -= k;
      const f = S.f[S.side], cut = (row, n) => f.slice((row - lo) * nx, (row - lo + n) * nx);
      if (low) { const e = cut(first, depth); low.postMessage(e, [e.buffer]); }
      if (high) { const e = cut(first + count - depth, depth); high.postMessage(e, [e.buffer]); }
      if (low) f.set(await wait(low), 0);
      if (high) f.set(await wait(high), (first + count - lo) * nx);
    }
    postMessage('done');
  }
  if (m.do === 'check') {
    const { nx, lo, first, count, N } = S, f = S.f[S.side]; let e = 0;
    for (let j = first; j < first + count; j++) { const y = m.decay * Math.sin(Math.PI * j / N); for (let i = 1; i < N; i++) e = Math.max(e, Math.abs(f[(j - lo) * nx + i] - y * Math.sin(Math.PI * i / N))); }
    postMessage(e);
  }
};
