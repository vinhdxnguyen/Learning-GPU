// The GPU side of the labs, written for WebGPU.

/** Ask for the GPU of this device. Returns { device, name } or { why }. */
export async function openGpu(api = globalThis.navigator?.gpu) {
  if (!api) return { why: 'This browser has no WebGPU. On an iPhone it needs iOS 26 or later.' };
  let adapter;
  try { adapter = await api.requestAdapter({ powerPreference: 'high-performance' }); } catch { /* same answer as no adapter */ }
  if (!adapter) return { why: 'The browser knows WebGPU but offers no GPU here.' };
  const l = adapter.limits, device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize } });
  const i = adapter.info ?? {};
  return { device, api, name: [i.vendor, i.architecture || i.description].filter(Boolean).join(' ') || 'GPU' };
}

export const HEAT = /* wgsl */`
struct Params { nx: u32, r: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(16, 16)                          // a block of 256 threads
fn heat(@builtin(global_invocation_id) id: vec3u) {       // which cell is mine?
  let i = id.x + 1;
  let j = id.y + 1;
  if (i >= p.nx - 1 || j >= p.nx - 1) { return; }
  let c = j * p.nx + i;
  v[c] = (1 - 4 * p.r) * u[c] + p.r * (u[c - 1] + u[c + 1] + u[c - p.nx] + u[c + p.nx]);
}`;

const USE = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };

/** Explicit heat equation on N x N cells. Times upload, kernels and download separately, in milliseconds. */
export async function heatOnGpu(device, N, steps, r) {
  const nx = N + 1, start = new Float32Array(nx * nx);
  for (let j = 1; j < N; j++) for (let i = 1; i < N; i++) start[j * nx + i] = Math.sin(Math.PI * i / N) * Math.sin(Math.PI * j / N);
  device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
  const buffer = (size, usage) => device.createBuffer({ size, usage });
  const f = [0, 1].map(() => buffer(start.byteLength, USE.STORAGE | USE.COPY_DST | USE.COPY_SRC)), params = buffer(16, USE.UNIFORM | USE.COPY_DST), back = buffer(start.byteLength, USE.MAP_READ | USE.COPY_DST);
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: HEAT }), entryPoint: 'heat' } });
  const bind = [0, 1].map(k => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [params, f[k], f[1 - k]].map((b, binding) => ({ binding, resource: { buffer: b } })) }));
  const bad = await device.popErrorScope() ?? await device.popErrorScope();
  if (bad) { for (const b of [...f, params, back]) b.destroy(); throw new Error(bad.message); }
  const u32 = new ArrayBuffer(16); new Uint32Array(u32)[0] = nx; new Float32Array(u32)[1] = r; device.queue.writeBuffer(params, 0, u32);
  const groups = Math.ceil((N - 1) / 16), chunk = Math.max(2, Math.min(100, Math.round(2e8 / (N * N)) * 2));     // short batches keep the screen alive
  const run = async count => {
    for (let left = count; left > 0;) {
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass(); pass.setPipeline(pipeline);
      const k = Math.min(chunk, left);
      for (let s = 0; s < k; s++) { pass.setBindGroup(0, bind[(count - left + s) & 1]); pass.dispatchWorkgroups(groups, groups); }
      pass.end(); device.queue.submit([encoder.finish()]); left -= k;
    }
    await device.queue.onSubmittedWorkDone();
  };
  await run(10);                                             // warm-up
  const t0 = performance.now();
  for (const b of f) device.queue.writeBuffer(b, 0, start);
  await device.queue.onSubmittedWorkDone();
  const t1 = performance.now();
  await run(steps);
  const t2 = performance.now(), encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(f[steps & 1], 0, back, 0, start.byteLength); device.queue.submit([encoder.finish()]);
  await back.mapAsync(1);
  const u = new Float32Array(back.getMappedRange().slice(0));
  const t3 = performance.now();
  back.unmap(); for (const b of [...f, params, back]) b.destroy();
  const decay = (1 - 8 * r * Math.sin(Math.PI / N / 2) ** 2) ** steps;
  let error = 0; for (let k = 0; k < u.length; k++) error = Math.max(error, Math.abs(u[k] - decay * start[k]));
  return { upload: (t1 - t0) / 2, ms: t2 - t1, download: t3 - t2, error };
}
