// Tiny WebGPU page that implements the same window.__wing contract as the game, so that the tools can be tested alone.
// It ray-marches the real terrain with the aerial photo (?terrain=<url of terrain.json>, made by make-views.py) or,
// when that is missing, synthetic hills.
//   ?bug=validation|shader|exception|reject|404|console|hang|noready|lost|timeout   provokes one kind of error
//                                (timeout: only on the first try, like a GPU that was too busy)
//   ?without=step,capture,...    leaves parts of the contract out
//   ?noise=0.05                  adds temporal noise (for diff.mjs flicker)
//   ?canvas=p3|hdr               a display-p3 or an extended range float canvas
//   ?load=8                      makes every frame heavier (for perf.mjs)
import { SHADER } from './shader.js';
import { createGameState } from '/src/game/state.ts';

const q = new URLSearchParams(location.search);
const bug = q.get('bug'), noise = Number(q.get('noise') ?? 0), load = Number(q.get('load') ?? 1);
const canvas = document.querySelector('canvas'), hud = document.querySelector('#hud');
const deg = Math.PI / 180;
if (q.has('nohud')) hud.remove();

const state = {
  phase: 'title', time: 0, dt: 1 / 60, pos: [2087, 4190, 2880], vel: [0, 0, 0], airspeed: 0, sunAzimuth: createGameState().sunAzimuth, sunElevation: createGameState().sunElevation,
  camera: { mode: 'chase', pos: [2087, 4190, 2880], quat: [0, 0, 0, 1], fovY: 65 * deg, cut: true },
};
let free = null, frozen = false, auto = q.get('auto'), autoT = 0, frame = 0;

// Way points of the built-in autopilot: from the summit into the valley.
const PATH = [[2000, 4150, 2900], [900, 3500, 2300], [-300, 2900, 1500], [-1300, 2350, 700], [-2000, 1700, -200], [-2150, 1250, -1500], [-2050, 1000, -2600]];
function autopilot(t) {
  const u = Math.min(t / 60, 0.999) * (PATH.length - 1), i = Math.floor(u), f = u - i;
  const p = PATH[i].map((a, k) => a + (PATH[i + 1][k] - a) * f), d = PATH[i + 1].map((a, k) => a - PATH[i][k]);
  return { pos: p, yaw: Math.atan2(d[0], -d[2]) / deg, pitch: Math.atan2(d[1], Math.hypot(d[0], d[2])) / deg, fovY: 75 };
}

const gpu = {};
async function init() {
  if (bug === '404') await fetch('/world/does-not-exist.bin');
  if (bug === 'reject') throw new Error('test: init failed on purpose');
  if (bug === 'exception') setTimeout(() => { null.boom(); }, 0);
  if (bug === 'console') console.error('test: something went wrong', { tile: 3, why: 'on purpose' });
  if (bug === 'hang') { for (;;); }
  if (bug === 'timeout' && !q.has('try')) console.error('[webgpu] device lost: Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)');

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const ts = adapter.features.has('timestamp-query');
  const dev = gpu.dev = await adapter.requestDevice({ requiredFeatures: ['texture-formats-tier1', ...(ts ? ['timestamp-query'] : [])], requiredLimits: { maxTextureDimension2D: 8192 } });
  gpu.ctx = canvas.getContext('webgpu');
  const canvasKind = q.get('canvas'), canvasFormat = canvasKind === 'hdr' ? 'rgba16float' : navigator.gpu.getPreferredCanvasFormat();
  gpu.ctx.configure({ device: dev, format: canvasFormat, alphaMode: 'opaque', colorSpace: canvasKind === 'p3' ? 'display-p3' : 'srgb', ...(canvasKind === 'hdr' ? { toneMapping: { mode: 'extended' } } : {}) });
  const code = bug === 'shader' ? SHADER.replace('fn sky', 'fn broken() -> f32 { return vec2f(1.0); }\nfn sky') : SHADER;
  const mod = dev.createShaderModule({ label: 'mock terrain', code });
  // Blending keeps the tile renderer from dropping the hidden layers of ?load=n.
  const over = { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' };
  const pipe = (label, entryPoint, format, blend) => dev.createRenderPipelineAsync({ label, layout: 'auto', vertex: { module: mod, entryPoint: 'vs' }, fragment: { module: mod, entryPoint, targets: [{ format, blend }] } });
  [gpu.scene, gpu.post, gpu.blit] = await Promise.all([pipe('scene', 'fs_scene', 'rgba16float', { color: over, alpha: over }), pipe('post', 'fs_post', 'rgba8unorm'), pipe('blit', canvasKind === 'hdr' ? 'fs_blit_hdr' : 'fs_blit', canvasFormat)]);

  // Two nested levels of heights (r16unorm) and colour. Without real data: one synthetic level used twice.
  let head = { min: 0, max: 4200, levels: [] };
  const url = q.get('terrain');
  if (url) head = await (await fetch(url)).json();
  const upload = (label, size, format, bytes, data) => {
    const t = dev.createTexture({ label, size: [size, size], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: t }, data, { bytesPerRow: size * bytes }, [size, size]);
    return t.createView();
  };
  if (url) {
    const bin = async (f) => new Uint8Array(await (await fetch(new URL(f, new URL(url, location.href)))).arrayBuffer());
    gpu.levels = await Promise.all(head.levels.map(async (l, i) => ({
      ...l,
      hv: upload(`height ${i}`, l.size, 'r16unorm', 2, await bin(l.height)),
      cv: upload(`photo ${i}`, l.size, 'rgba8unorm-srgb', 4, await bin(l.color)),
    })));
  } else {
    const size = 1024, d = new Uint16Array(size * size);
    for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
      const x = i / 60, z = j / 60;
      d[j * size + i] = 65535 * Math.min(1, Math.max(0, 0.35 + 0.2 * Math.sin(x) * Math.cos(z * 0.8) + 0.08 * Math.sin(x * 3.1 + z) + 0.03 * Math.sin(x * 9 - z * 7)));
    }
    const l = { size, cell: 16, x0: -8192, z0: -8192, hv: upload('height', size, 'r16unorm', 2, d), cv: upload('photo', 1, 'rgba8unorm-srgb', 4, new Uint8Array(4)) };
    gpu.levels = [l, l];
  }
  gpu.head = head;
  gpu.photo = Boolean(url);
  gpu.ubo = dev.createBuffer({ label: 'uniforms', size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  gpu.smp = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  if (ts) {
    gpu.qs = dev.createQuerySet({ type: 'timestamp', count: 6 });
    gpu.qbuf = dev.createBuffer({ label: 'timestamps', size: 48, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  }
  resize();
  if (bug === 'noready') await new Promise(() => {});
}

function resize() {
  const s = Number(q.get('scale') ?? 1), w = Math.max(1, Math.round(innerWidth * devicePixelRatio * s)), h = Math.max(1, Math.round(innerHeight * devicePixelRatio * s));
  if (gpu.hdr && canvas.width === w && canvas.height === h) return;
  canvas.width = w; canvas.height = h;
  gpu.hdr?.destroy(); gpu.final?.destroy();
  gpu.hdr = gpu.dev.createTexture({ label: 'hdr', size: [w, h], format: 'rgba16float', usage: 0x10 | 0x4 });
  gpu.final = gpu.dev.createTexture({ label: 'final', size: [w, h], format: 'rgba8unorm', usage: 0x10 | 0x4 | 0x1 });
}

const passes = {}; let gpuMs = 0, cpuMs = 0, reading = 0;
function render(dt) {
  const t0 = performance.now(), { dev } = gpu;
  resize();
  if (!frozen || stepping) { state.time += dt; if (auto) autoT += dt; }
  const c = free ?? (auto ? autopilot(autoT) : { pos: state.pos, yaw: 315, pitch: -8, fovY: 65 });
  if (auto && !free) { state.phase = 'flight'; state.airspeed = 55; }
  Object.assign(state.camera, { pos: c.pos, fovY: c.fovY * deg });
  if (hud.isConnected) hud.innerHTML = `${Math.round(state.airspeed * 3.6)} <small>km/h</small>`;
  const y = c.yaw * deg, p = c.pitch * deg, F = [Math.sin(y) * Math.cos(p), Math.sin(p), -Math.cos(y) * Math.cos(p)], R = [Math.cos(y), 0, Math.sin(y)];
  const U = [R[1] * F[2] - R[2] * F[1], R[2] * F[0] - R[0] * F[2], R[0] * F[1] - R[1] * F[0]];
  const S = [Math.sin(state.sunAzimuth) * Math.cos(state.sunElevation), Math.sin(state.sunElevation), -Math.cos(state.sunAzimuth) * Math.cos(state.sunElevation)];
  const tan = Math.tan((c.fovY * deg) / 2), h = gpu.head, lv = gpu.levels.flatMap((l) => [l.x0, l.z0, l.size * l.cell, l.cell]);
  dev.queue.writeBuffer(gpu.ubo, 0, new Float32Array([...c.pos, tan, ...R, canvas.width / canvas.height, ...U, frame++, ...F, noise, ...S, load, ...lv, h.min, h.max - h.min, q.has('debug') ? 1 : 0, gpu.photo ? 1 : 0]));
  const enc = dev.createCommandEncoder({ label: 'frame' });
  const pass = (label, pl, view, i, entries) => {
    const r = enc.beginRenderPass({ label, colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }], ...(gpu.qs ? { timestampWrites: { querySet: gpu.qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } } : {}) });
    r.setPipeline(pl); r.setBindGroup(0, dev.createBindGroup({ layout: pl.getBindGroupLayout(0), entries })); r.draw(3, i === 0 ? load : 1); r.end();
  };
  const u = { binding: 0, resource: { buffer: gpu.ubo } }, [l0, l1] = gpu.levels;
  pass('scene', gpu.scene, gpu.hdr.createView(), 0, [u, { binding: 1, resource: gpu.smp }, ...[l0.hv, l1.hv, l0.cv, l1.cv].map((r, i) => ({ binding: 2 + i, resource: r }))]);
  pass('post', gpu.post, gpu.final.createView(), 1, [u, { binding: 6, resource: gpu.hdr.createView() }]);
  pass('blit', gpu.blit, gpu.ctx.getCurrentTexture().createView(), 2, [{ binding: 6, resource: gpu.final.createView() }]);
  if (bug === 'validation') { const b = dev.createBuffer({ label: 'bad copy', size: 16, usage: GPUBufferUsage.VERTEX }); enc.copyBufferToBuffer(b, 0, b, 0, 16); }
  let rb;
  if (gpu.qs && reading < 3) {
    rb = dev.createBuffer({ label: 'readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.resolveQuerySet(gpu.qs, 0, 6, gpu.qbuf, 0); enc.copyBufferToBuffer(gpu.qbuf, 0, rb, 0, 48);
  }
  dev.queue.submit([enc.finish()]);
  if (rb) {
    reading++;
    rb.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(rb.getMappedRange());
      ['scene', 'post', 'blit'].forEach((n, i) => { passes[n] = Number(t[i * 2 + 1] - t[i * 2]) / 1e6; });
      gpuMs = Number(t[5] - t[0]) / 1e6; rb.destroy(); reading--;
    }, () => {});
  }
  if (bug === 'lost' && frame === 5) dev.destroy();
  state.camera.cut = false;
  cpuMs = performance.now() - t0;
}

let stepping = false, last = performance.now();
const api = {
  state,
  setCamera(c) { free = c; state.camera.cut = true; },
  setTime(t) { state.sunAzimuth = t.sunAzimuth * deg; state.sunElevation = t.sunElevation * deg; },
  setPhase(p) { state.phase = p; },
  setWeather() {},
  async step(dt, frames) {
    stepping = true;
    for (let i = 0; i < frames; i++) { render(dt); if (i % 4 === 3) await gpu.dev.queue.onSubmittedWorkDone(); }
    await gpu.dev.queue.onSubmittedWorkDone();
    stepping = false;
  },
  freeze(f) { frozen = f; },
  stats: () => ({ fps: 1000 / Math.max(gpuMs, 1), cpuMs, gpuMs, passes: { ...passes }, memoryMB: (gpu.levels.reduce((n, l) => n + l.size ** 2 * 6, 0) + canvas.width * canvas.height * 12) / 1e6 }),
  playAutopilot(n) { auto = n; autoT = 0; free = null; },
  async capture() {
    const { dev, final } = gpu, w = final.width, h = final.height, row = Math.ceil((w * 4) / 256) * 256;
    const b = dev.createBuffer({ label: 'capture', size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = dev.createCommandEncoder(); e.copyTextureToBuffer({ texture: final }, { buffer: b, bytesPerRow: row }, [w, h]); dev.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(b.getMappedRange()), px = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) px.set(src.subarray(y * row, y * row + w * 4), y * w * 4);
    b.destroy();
    return createImageBitmap(new ImageData(px, w, h), { premultiplyAlpha: 'none' });
  },
};
for (const k of (q.get('without') ?? '').split(',').filter(Boolean)) delete api[k];
if (!(q.get('without') ?? '').includes('all')) {
  window.__wing = api;
  api.ready = init();
  api.ready.catch((e) => { api.error = e.message; });
} else await init();
await api.ready;
const loop = (t) => { const dt = Math.min(0.1, (t - last) / 1000); last = t; if (!frozen) render(dt); requestAnimationFrame(loop); };
requestAnimationFrame(loop);
