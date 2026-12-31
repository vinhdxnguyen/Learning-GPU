// Flow past obstacles with the lattice Boltzmann method (D2Q9, BGK), once in WGSL and once in JavaScript.
// The numbers stored are f - w, not f: that keeps the small differences that matter within 32 bits.

const COMMON = /* wgsl */`
struct Params { nx: u32, ny: u32, omega: f32, u0: f32, view: u32, scale: f32 }
const C = array<vec2i, 9>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(-1, 0), vec2i(0, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(-1, -1), vec2i(1, -1));
const W = array<f32, 9>(4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36);
const OPP = array<u32, 9>(0, 3, 4, 1, 2, 7, 8, 5, 6);`;

export const FLOW = COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> f: array<f32>;            // structure of arrays: all f0, then all f1, ...
@group(0) @binding(2) var<storage, read_write> g: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var<storage, read_write> speed: array<vec2f>;

fn feq(q: u32, rho: f32, u: vec2f) -> f32 {                         // equilibrium minus weight
  let cu = 3 * dot(vec2f(C[q]), u);
  return W[q] * (rho - 1 + rho * (cu + 0.5 * cu * cu - 1.5 * dot(u, u)));
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3u) {
  let cells = p.nx * p.ny;
  let me = id.x;
  if (me >= cells || solid[me] != 0) { return; }
  let at = vec2i(i32(me % p.nx), i32(me / p.nx));
  let size = vec2i(i32(p.nx), i32(p.ny));
  var h: array<f32, 9>;
  var rho = 1.0;
  var u = vec2f(0);
  for (var q = 0u; q < 9; q++) {
    var from_cell = at - C[q];
    from_cell.y = (from_cell.y + size.y) % size.y;                   // top and bottom are joined
    if (from_cell.x < 0) { h[q] = feq(q, 1, vec2f(p.u0, 0)); }       // inflow from the left
    else {
      from_cell.x = min(from_cell.x, size.x - 1);                    // outflow on the right: copy the last column
      let k = u32(from_cell.y) * p.nx + u32(from_cell.x);
      if (solid[k] != 0) { h[q] = f[OPP[q] * cells + me]; }          // a wall sends it back
      else { h[q] = f[q * cells + k]; }
    }
    rho += h[q];
    u += vec2f(C[q]) * h[q];
  }
  u /= rho;
  for (var q = 0u; q < 9; q++) { g[q * cells + me] = h[q] + p.omega * (feq(q, rho, u) - h[q]); }
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
  let cells = p.nx * p.ny;
  if (id.x >= cells) { return; }
  var rho = 1.0;
  var u = vec2f(0);
  for (var q = 0u; q < 9; q++) { let h = f[q * cells + id.x]; rho += h; u += vec2f(C[q]) * h; }
  speed[id.x] = select(u / rho, vec2f(0), solid[id.x] != 0);
}`;

export const PAINT = COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> speed: array<vec2f>;
@group(0) @binding(2) var<storage, read> solid: array<u32>;
struct Out { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn corner(@builtin(vertex_index) i: u32) -> Out {
  let c = vec2f(f32(i & 1) * 4 - 1, f32(i >> 1) * 4 - 1);
  return Out(vec4f(c, 0, 1), vec2f(c.x + 1, c.y + 1) / 2);
}
fn look(i: i32, j: i32) -> vec2f { return speed[u32(clamp(j, 0, i32(p.ny) - 1)) * p.nx + u32(clamp(i, 0, i32(p.nx) - 1))]; }
@fragment fn colour(o: Out) -> @location(0) vec4f {
  let i = i32(o.uv.x * f32(p.nx));
  let j = i32(o.uv.y * f32(p.ny));
  if (solid[u32(clamp(j, 0, i32(p.ny) - 1)) * p.nx + u32(clamp(i, 0, i32(p.nx) - 1))] != 0) { return vec4f(0.80, 0.84, 0.88, 1); }
  if (p.view == 0) {                                                 // speed
    let s = clamp(length(look(i, j)) / p.u0 / 1.8, 0, 1);
    return vec4f(mix(mix(vec3f(0.05, 0.07, 0.10), vec3f(0.80, 0.25, 0.04), min(1, 1.6 * s)), vec3f(1.0, 0.90, 0.62), max(0, 1.6 * s - 0.6) / 1.0), 1);
  }
  let w = (look(i + 1, j).y - look(i - 1, j).y - look(i, j + 1).x + look(i, j - 1).x) * p.scale;   // rotation
  let a = clamp(abs(w), 0, 1);
  return vec4f(mix(vec3f(0.07, 0.09, 0.12), select(vec3f(0.36, 0.62, 1.0), vec3f(1.0, 0.50, 0.24), w > 0), sqrt(a)), 1);
}`;

const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1], CY = [0, 0, 1, 0, -1, 1, 1, -1, -1], W = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/** Reynolds number -> collision rate, for an obstacle of `size` cells. */
export const rate = (Re, size, u0) => 1 / (3 * u0 * size / Re + 0.5);

export class CpuFlow {
  constructor(nx, ny, u0) {
    Object.assign(this, { nx, ny, u0, omega: 1.8, solid: new Uint32Array(nx * ny), speed: new Float32Array(2 * nx * ny) });
    this.f = new Float32Array(9 * nx * ny); this.g = new Float32Array(9 * nx * ny); this.setSolid(this.solid); this.reset();
  }
  feq(q, rho, ux, uy) { const cu = 3 * (CX[q] * ux + CY[q] * uy); return W[q] * (rho - 1 + rho * (cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy))); }
  /** Uniform flow with a slight sideways push near the cylinder, so that the wake does not have to wait for rounding errors to start swinging. */
  reset() {
    const { nx, ny, u0 } = this, n = nx * ny;
    for (let q = 0; q < 9; q++) for (let c = 0; c < n; c++) this.f[q * n + c] = this.feq(q, 1, u0, 0.05 * u0 * Math.exp(-(((c % nx) / nx - 0.27) ** 2) / 0.002));
    this.g.set(this.f);
  }
  /** Cells next to an edge or a wall need care; all others take the short way. */
  setSolid(solid) {
    const { nx, ny } = this; this.solid.set(solid); this.care = [];
    this.short = new Uint8Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = j * nx + i; if (solid[c]) continue;
      let ok = i > 0 && i < nx - 1 && j > 0 && j < ny - 1;
      for (let q = 1; ok && q < 9; q++) ok = !solid[c - CX[q] - CY[q] * nx];
      if (ok) this.short[c] = 1; else this.care.push(c);
    }
  }
  step(count) {
    const { nx, ny, u0, omega, solid, short, care } = this, n = nx * ny, h = new Float64Array(9), inflow = OPP.map((_, q) => this.feq(q, 1, u0, 0));
    const w0 = omega * 4 / 9, w1 = omega / 9, w2 = omega / 36, keep = 1 - omega, n2 = 2 * n, n3 = 3 * n, n4 = 4 * n, n5 = 5 * n, n6 = 6 * n, n7 = 7 * n, n8 = 8 * n;
    for (let s = 0; s < count; s++) {
      const { f, g } = this;
      for (let c = nx + 1; c < n - nx - 1; c++) {
        if (!short[c]) continue;
        const a = f[c], e = f[n + c - 1], o = f[n2 + c - nx], w = f[n3 + c + 1], z = f[n4 + c + nx], ne = f[n5 + c - 1 - nx], nw = f[n6 + c + 1 - nx], sw = f[n7 + c + 1 + nx], se = f[n8 + c - 1 + nx];
        const d = a + e + o + w + z + ne + nw + sw + se, rho = 1 + d, x = 3 * (e - w + ne - nw - sw + se) / rho, y = 3 * (o - z + ne + nw - sw - se) / rho;
        const m = d - rho * (x * x + y * y) / 6, p = x + y, q = y - x, h2 = 0.5 * rho;
        g[c] = keep * a + w0 * m;
        g[n + c] = keep * e + w1 * (m + rho * x + h2 * x * x); g[n3 + c] = keep * w + w1 * (m - rho * x + h2 * x * x);
        g[n2 + c] = keep * o + w1 * (m + rho * y + h2 * y * y); g[n4 + c] = keep * z + w1 * (m - rho * y + h2 * y * y);
        g[n5 + c] = keep * ne + w2 * (m + rho * p + h2 * p * p); g[n7 + c] = keep * sw + w2 * (m - rho * p + h2 * p * p);
        g[n6 + c] = keep * nw + w2 * (m + rho * q + h2 * q * q); g[n8 + c] = keep * se + w2 * (m - rho * q + h2 * q * q);
      }
      for (const me of care) {
        const i = me % nx, j = (me - i) / nx;
        let rho = 1, ux = 0, uy = 0;
        for (let q = 0; q < 9; q++) {
          let a = i - CX[q], b = j - CY[q]; if (b < 0) b += ny; else if (b >= ny) b -= ny;
          let v;
          if (a < 0) v = inflow[q]; else { if (a >= nx) a = nx - 1; const k = b * nx + a; v = solid[k] ? f[OPP[q] * n + me] : f[q * n + k]; }
          h[q] = v; rho += v; ux += CX[q] * v; uy += CY[q] * v;
        }
        ux /= rho; uy /= rho;
        for (let q = 0; q < 9; q++) g[q * n + me] = h[q] + omega * (this.feq(q, rho, ux, uy) - h[q]);
      }
      this.f = g; this.g = f;
    }
  }
  measure() {
    const { f, speed, solid } = this, n = this.nx * this.ny;
    for (let c = 0; c < n; c++) { let rho = 1, ux = 0, uy = 0; if (!solid[c]) for (let q = 0; q < 9; q++) { const h = f[q * n + c]; rho += h; ux += CX[q] * h; uy += CY[q] * h; } speed[2 * c] = ux / rho; speed[2 * c + 1] = uy / rho; }
    return speed;
  }
  /** Fill RGBA pixels, top row first. view 0 = speed, 1 = rotation. */
  paint(px, view, scale) {
    const { nx, ny, u0, solid } = this, v = this.measure();
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = j * nx + i, o = 4 * ((ny - 1 - j) * nx + i); let r, g, b;
      if (solid[c]) [r, g, b] = [0.8, 0.84, 0.88];
      else if (view === 0) { const s = Math.min(1, Math.hypot(v[2 * c], v[2 * c + 1]) / u0 / 1.8), a = Math.min(1, 1.6 * s), t = Math.max(0, 1.6 * s - 0.6); r = 0.05 + 0.75 * a; g = 0.07 + 0.18 * a; b = 0.10 - 0.06 * a; r += (1 - r) * t; g += (0.9 - g) * t; b += (0.62 - b) * t; }
      else {
        const e = j * nx + Math.min(nx - 1, i + 1), w = j * nx + Math.max(0, i - 1), n = Math.min(ny - 1, j + 1) * nx + i, s = Math.max(0, j - 1) * nx + i;
        const z = (v[2 * e + 1] - v[2 * w + 1] - v[2 * n] + v[2 * s]) * scale, a = Math.sqrt(Math.min(1, Math.abs(z))), to = z > 0 ? [1, 0.5, 0.24] : [0.36, 0.62, 1];
        r = 0.07 + (to[0] - 0.07) * a; g = 0.09 + (to[1] - 0.09) * a; b = 0.12 + (to[2] - 0.12) * a;
      }
      px[o] = 255 * r; px[o + 1] = 255 * g; px[o + 2] = 255 * b; px[o + 3] = 255;
    }
  }
}

export class GpuFlow {
  static async create(device, nx, ny, u0, format) {
    const me = new GpuFlow(), n = nx * ny, make = (size, usage) => device.createBuffer({ size, usage });
    Object.assign(me, { device, nx, ny, u0, omega: 1.8, now: 0, n, format });
    me.f = [0, 1].map(() => make(36 * n, 128 | 8 | 4)); me.solid = make(4 * n, 128 | 8); me.speed = make(8 * n, 128 | 4); me.params = make(32, 64 | 8);
    const module = device.createShaderModule({ code: FLOW }), stage = { visibility: 4 };
    const layout = device.createBindGroupLayout({ entries: ['uniform', 'read-only-storage', 'storage', 'read-only-storage', 'storage'].map((type, binding) => ({ binding, ...stage, buffer: { type } })) });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    [me.stepper, me.measurer] = await Promise.all(['step', 'measure'].map(entryPoint => device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint } })));
    me.bind = [0, 1].map(k => device.createBindGroup({ layout, entries: [me.params, me.f[k], me.f[1 - k], me.solid, me.speed].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    const pm = device.createShaderModule({ code: PAINT });
    me.painter = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: pm, entryPoint: 'corner' }, fragment: { module: pm, entryPoint: 'colour', targets: [{ format }] } });
    me.look = device.createBindGroup({ layout: me.painter.getBindGroupLayout(0), entries: [me.params, me.speed, me.solid].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    me.reset(); return me;
  }
  reset() { const c = new CpuFlow(this.nx, this.ny, this.u0); for (const b of this.f) this.device.queue.writeBuffer(b, 0, c.f); }
  setSolid(solid) { this.device.queue.writeBuffer(this.solid, 0, solid); }
  /** Encode `count` steps and, if a texture view is given, one picture. */
  frame(count, target, view = 1, scale = 1) {
    const p = new ArrayBuffer(32), u = new Uint32Array(p), x = new Float32Array(p), groups = Math.ceil(this.n / 64);
    u[0] = this.nx; u[1] = this.ny; x[2] = this.omega; x[3] = this.u0; u[4] = view; x[5] = scale; this.device.queue.writeBuffer(this.params, 0, p);
    const e = this.device.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(this.stepper);
    for (let s = 0; s < count; s++) { c.setBindGroup(0, this.bind[this.now]); this.go(c, groups); this.now ^= 1; }
    if (target) { c.setPipeline(this.measurer); c.setBindGroup(0, this.bind[this.now]); this.go(c, groups); }
    c.end();
    if (target) { const r = e.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] }); r.setPipeline(this.painter); r.setBindGroup(0, this.look); r.draw(3); r.end(); }
    this.device.queue.submit([e.finish()]);
  }
  go(pass, groups) { pass.dispatchWorkgroups(groups); }
  destroy() { for (const b of [...this.f, this.solid, this.speed, this.params]) b.destroy(); }
}

/** A cylinder of diameter `size` a quarter of the way in, slightly off centre so that the wake starts to swing. */
export function cylinder(nx, ny, size) {
  const s = new Uint32Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if ((i - nx * 0.22) ** 2 + (j - ny / 2 - 1.5) ** 2 < size * size / 4) s[j * nx + i] = 1;
  return s;
}
