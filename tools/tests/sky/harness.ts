// Test bench for the sky module: the real engine and sky with frozen baseline terrain, lighting and tone mapping, so that
// work in progress elsewhere cannot change the pictures. ?live=terrain,lighting,post uses the real modules instead.
import { Engine, type Module } from '/src/engine/engine.ts';
import { createDevice } from '/src/engine/gpu.ts';
import { DEG, quat } from '/src/engine/math.ts';
import { World } from '/src/engine/world.ts';
import { AssetProgress } from '/src/engine/assets/index.ts';
import { createGameState, type Vec3 } from '/src/game/state.ts';
import { createWeather } from '/src/game/weather.ts';
import { start } from '../start.ts';

const live = import.meta.glob('/src/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const frozen = import.meta.glob('./baseline/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const liveModules = import.meta.glob('/src/render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;
const frozenModules = import.meta.glob('./baseline/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;

const params = new URLSearchParams(location.search);
const useLive = new Set((params.get('live') ?? '').split(',').filter(Boolean));

const sources = new Map<string, string>();
for (const [p, t] of Object.entries(live)) sources.set(p.replace(/^\/src\//, ''), t);
for (const [p, t] of Object.entries(frozen)) {
  const rel = p.replace(/^\.\/baseline\//, '');
  if (!useLive.has(rel.split('/')[0])) sources.set(`render/${rel}`, t);
}

/** The same rules as src/engine/wgsl.ts, with the frozen files swapped in. */
function compose(path: string, defines: Record<string, unknown>) {
  const seen = new Set<string>(), head = new Set<string>(), out: { text: string; file: string; line: number }[] = [];
  const visit = (file: string) => {
    if (seen.has(file)) return;
    seen.add(file);
    const text = sources.get(file);
    if (text === undefined) throw new Error(`WGSL include not found: ${file}`);
    const stack: boolean[] = [];
    text.split('\n').forEach((raw, i) => {
      const t = raw.trim();
      let m: RegExpMatchArray | null;
      if ((m = t.match(/^#if\s+(!?)\s*(\w+)/))) stack.push(m[1] ? !defines[m[2]] : Boolean(defines[m[2]]));
      else if (/^#else\b/.test(t)) stack.push(!stack.pop());
      else if (/^#endif\b/.test(t)) stack.pop();
      else if (!stack.every(Boolean)) return;
      else if ((m = t.match(/^#include\s+"([^"]+)"/))) visit(m[1]);
      else if (/^(enable|requires|diagnostic)\b/.test(t) && t.endsWith(';')) head.add(t);
      else out.push({ text: raw.replace(/@\{(\w+)\}/g, (_, k) => { if (!(k in defines)) throw new Error(`define ${k} not set in ${file}:${i + 1}`); return String(defines[k]); }), file, line: i + 1 });
    });
  };
  visit(path);
  return [...[...head].map((text) => ({ text, file: 'directive', line: 0 })), ...out];
}

async function boot() {
  const device = await createDevice();
  const canvas = document.getElementById('view') as HTMLCanvasElement;
  const eng = new Engine(device, canvas);
  (eng as any).shader = (path: string, extra: Record<string, unknown> = {}) => {
    const defines = { EXPOSURE: params.get('exposure') ?? 0.032, ...Object.fromEntries((params.get('def') ?? '').split(',').filter(Boolean).map((d) => [d, true])), ...extra };
    const lines = compose(path, defines);
    const module = device.createShaderModule({ label: path, code: lines.map((l) => l.text).join('\n') });
    void module.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === 'info') continue;
        const o = lines[m.lineNum - 1];
        console[m.type === 'error' ? 'error' : 'warn'](`[wgsl ${m.type}] ${o?.file}:${o?.line}: ${m.message}\n    ${o?.text.trim()}`);
      }
    });
    return module;
  };
  const only = params.get('only')?.split(',') ?? ['terrain', 'lighting', 'sky', 'post'];
  let sky: any;
  for (const name of only) {
    const load = name === 'sky' || useLive.has(name) ? liveModules[`/src/render/${name}/index.ts`] : frozenModules[`./baseline/${name}/index.ts`];
    if (!load) { console.error(`no module ${name}`); continue; }
    const m = (await load()).default();
    if (name === 'sky') sky = m;
    eng.add(m);
  }
  const world = new World(device);
  await (world as any).load(new AssetProgress());
  const state = createGameState();
  await start(eng, world);
  eng.resize(canvas.clientWidth * devicePixelRatio, canvas.clientHeight * devicePixelRatio, Number(params.get('scale') ?? 1));

  // ?weather=<preset> runs the real weather; any field of WeatherState can be pinned through set({ weather: {...} }).
  const weather = createWeather(params.get('weather') ?? 'broken');
  let pinned: Record<string, unknown> = {};
  let pinnedSun: [number, number] | null = null;
  const cam = { pos: [-2300, 1700, 3600] as Vec3, yaw: -8, pitch: -12, roll: 0, fovY: 62, vel: [0, 0, 0] as Vec3, quat: null as null | [number, number, number, number] };
  const tick = (dt: number) => {
    state.dt = dt;
    state.time += dt;
    weather.update(state, dt);
    Object.assign(state.weather, pinned);
    if (pinnedSun) [state.sunAzimuth, state.sunElevation] = [pinnedSun[0] * DEG, pinnedSun[1] * DEG];
    cam.pos = [cam.pos[0] + cam.vel[0] * dt, cam.pos[1] + cam.vel[1] * dt, cam.pos[2] + cam.vel[2] * dt];
    state.camera.pos = [...cam.pos];
    state.camera.quat = cam.quat ?? quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG, cam.roll * DEG);
    state.camera.fovY = cam.fovY * DEG;
    state.camera.vel = [...cam.vel];
    state.vel = [...cam.vel];
    // The pilot flies ahead of and a little below the camera, as in the chase view.
    const f = quat.rotate(state.camera.quat, [0, -0.8, -6]);
    state.pos = [cam.pos[0] + f[0], cam.pos[1] + f[1], cam.pos[2] + f[2]];
    eng.render(state);
    state.camera.cut = false;
  };

  /** Copies a texture region to the CPU as floats. Formats: rgba16float, rgba8unorm, r32float, rg32float, rgba32float, r8unorm, r16float, rg16float. */
  const read = async (tex: GPUTexture, o: { mip?: number; z?: number; x?: number; y?: number; w?: number; h?: number } = {}) => {
    const mip = o.mip ?? 0;
    const w = o.w ?? Math.max(1, tex.width >> mip), h = o.h ?? Math.max(1, tex.height >> mip);
    const [n, bytes] = ({ rgba16float: [4, 8], rgba8unorm: [4, 4], r32float: [1, 4], rg32float: [2, 8], rgba32float: [4, 16], r8unorm: [1, 1], r16float: [1, 2], rg16float: [2, 4], depth32float: [1, 4] } as Record<string, [number, number]>)[tex.format];
    const bpr = Math.ceil((w * bytes) / 256) * 256;
    const buf = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex, mipLevel: mip, origin: [o.x ?? 0, o.y ?? 0, o.z ?? 0] }, { buffer: buf, bytesPerRow: bpr }, [w, h, 1]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const raw = buf.getMappedRange();
    const out = new Float32Array(w * h * n);
    const half = tex.format.endsWith('16float'), un = tex.format.endsWith('8unorm');
    const src = half ? new (globalThis as any).Float16Array(raw) : un ? new Uint8Array(raw) : new Float32Array(raw);
    const stride = bpr / (bytes / n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w * n; x++) out[y * w * n + x] = src[y * stride + x] / (un ? 255 : 1);
    buf.destroy();
    return { w, h, n, data: out };
  };

  /** Brightness (0..255 after a simple tone curve) of the clouds alone over a grey ground, at half size. */
  const cloudLuma = async () => {
    const { data, w, h } = await read(sky.debug.hist[(eng as any).index % 2 === 1 ? 0 : 1].color);
    const W = w >> 1, H = h >> 1, out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let l = 0;
      for (let k = 0; k < 4; k++) { const i = ((y * 2 + (k >> 1)) * w + x * 2 + (k & 1)) * 4; l += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2] + 2.5 * data[i + 3]; }
      out[y * W + x] = 255 * Math.pow(1 - Math.exp(-l / 4 / 9), 1 / 2.2);
    }
    return { W, H, out };
  };

  return {
    engine: eng, state, sky, cam, read, device, cloudLuma,
    set(c: Partial<typeof cam> & { sun?: [number, number]; time?: number; weather?: object }) {
      const { sun, time, weather: pin, preset, ...rest } = c as typeof c & { preset?: string };
      if (preset) { weather.set(preset, true); pinned = {}; }
      if (pin) pinned = pin as Record<string, unknown>;
      cam.quat = null;
      Object.assign(cam, rest);
      if (sun !== undefined) pinnedSun = sun;
      if (time !== undefined) state.time = time;
      state.camera.cut = true;
    },
    async step(dt: number, frames: number) {
      for (let i = 0; i < frames; i++) {
        tick(dt);
        if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
      }
      await device.queue.onSubmittedWorkDone();
    },
    tick,
    stats: () => ({ cpuMs: eng.cpuMs, gpuMs: eng.profiler.gpuMs, passes: { ...eng.profiler.ms } }),
    /** Runs `fn f(v: vec4f) -> vec4f` (WGSL, with shaders/light.wgsl available) on the GPU for every input. */
    async wgsl(code: string, inputs: number[][]) {
      sources.set('test/eval.wgsl', `#include "shaders/light.wgsl"\n${code}
        @group(2) @binding(0) var<storage, read_write> io: array<vec4f>;
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) { io[id.x] = f(io[id.x]); }`);
      const n = inputs.length;
      const buf = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const out = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      device.queue.writeBuffer(buf, 0, new Float32Array(inputs.flat()));
      const layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
      const pipeline = await device.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout), compute: { module: eng.shader('test/eval.wgsl') } });
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, eng.bind.frame); pass.setBindGroup(1, eng.bind.light);
      pass.setBindGroup(2, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: buf } }] }));
      pass.dispatchWorkgroups(n);
      pass.end();
      enc.copyBufferToBuffer(buf, 0, out, 0, n * 16);
      device.queue.submit([enc.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const a = Array.from(new Float32Array(out.getMappedRange()));
      return Array.from({ length: n }, (_, i) => a.slice(i * 4, i * 4 + 4));
    },
    /** The same with render/sky/cloud_light.wgsl (cloud field and light volume) in reach. */
    async cloudWgsl(code: string, inputs: number[][]) {
      const cg = sky.debug.cloudGroup, layout3 = sky.debug.cloudLayout;
      sources.set('test/cloud.wgsl', `#include "render/sky/cloud_light.wgsl"\n${code}
        @group(2) @binding(1) var<storage, read_write> io: array<vec4f>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < arrayLength(&io)) { io[id.x] = f(io[id.x]); } }`);
      const n = inputs.length;
      const buf = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const out = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      device.queue.writeBuffer(buf, 0, new Float32Array(inputs.flat()));
      const layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: {} }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
      const pipeline = await device.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout, layout3), compute: { module: eng.shader('test/cloud.wgsl') } });
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, eng.bind.frame); pass.setBindGroup(1, eng.bind.light); pass.setBindGroup(3, cg);
      pass.setBindGroup(2, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: sky.debug.uniform } }, { binding: 1, resource: { buffer: buf } }] }));
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
      enc.copyBufferToBuffer(buf, 0, out, 0, n * 16);
      device.queue.submit([enc.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const a = Array.from(new Float32Array(out.getMappedRange()));
      return Array.from({ length: n }, (_, i) => a.slice(i * 4, i * 4 + 4));
    },
    /** Average HDR colour (kcd/m2) of a small box around points given in UV. */
    async hdr(points: [number, number][], r = 4) {
      const t = eng.targets.hdr, out: number[][] = [];
      for (const [u, v] of points) {
        const x = Math.max(0, Math.min(t.width - 2 * r, Math.round(u * t.width) - r)), y = Math.max(0, Math.min(t.height - 2 * r, Math.round(v * t.height) - r));
        const { data } = await read(t, { x, y, w: 2 * r, h: 2 * r });
        const s = [0, 0, 0];
        for (let i = 0; i < data.length; i += 4) for (let k = 0; k < 3; k++) s[k] += data[i + k] / (data.length / 4);
        out.push(s);
      }
      return out;
    },
  };
}

declare global { interface Window { __sky: any } }
window.__sky = { ready: boot().then((a) => Object.assign(window.__sky, a)).catch((e) => { window.__sky.error = String(e?.stack ?? e); console.error(e); }) };
