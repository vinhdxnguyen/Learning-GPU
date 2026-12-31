// Runs the heat problem on the CPU: plain JavaScript, SIMD on one core, or SIMD on several cores.
let compiled;
const wasm = () => compiled ??= fetch(new URL('heat.wasm', import.meta.url)).then(r => r.arrayBuffer()).then(b => WebAssembly.compile(b));

/** kind: 'js' or 'simd'. cores: number of workers, each with a strip of rows. */
export async function heatOnCpu(N, steps, r, kind, cores, makeWorker = () => new Worker(new URL('heat-worker.js', import.meta.url)), module) {
  const rows = N - 1; cores = Math.max(1, Math.min(cores, Math.floor(rows / 8)));
  const depth = cores > 1 ? 8 : 1 << 20, links = Array.from({ length: cores - 1 }, () => new MessageChannel());
  if (kind === 'simd') module ??= await wasm();
  const crew = Array.from({ length: cores }, makeWorker), all = (message, extra) => Promise.all(crew.map((w, k) => new Promise((ok, no) => {
    w.onmessage = e => ok(e.data); w.onerror = e => no(new Error(e.message || 'The browser could not start a worker.'));
    const [m, move] = extra?.(k) ?? [{}, []]; w.postMessage({ ...message, ...m }, move);
  })));
  try {
    await all({ do: 'init', N, r, depth, module: kind === 'simd' ? module : null }, k => {
      const first = 1 + Math.floor(rows * k / cores), count = 1 + Math.floor(rows * (k + 1) / cores) - first, low = links[k - 1]?.port2, high = links[k]?.port1;
      return [{ first, count, low, high }, [low, high].filter(Boolean)];
    });
    const warm = Math.max(2, Math.min(20, steps >> 3)); await all({ do: 'run', steps: warm });
    const t = performance.now(); await all({ do: 'run', steps }); const ms = performance.now() - t;
    const errors = await all({ do: 'check', decay: (1 - 8 * r * Math.sin(Math.PI / N / 2) ** 2) ** (steps + warm) });
    return { ms, error: Math.max(...errors), cores };
  } finally { for (const w of crew) w.terminate(); }
}
