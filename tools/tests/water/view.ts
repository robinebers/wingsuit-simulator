// The real engine with only the modules water needs and a plain tone mapper, so that water can be judged while the other
// modules are being rebuilt. Same window.__wing API as the game.
//   node tools/shot/shot.mjs --page /tools/tests/water/view.html --view staubbach --query "mods=terrain,water,lighting,sky"
// Extra URL parameters: mods=a,b  fly=vx,vy,vz (m/s, moves the camera while stepping)  weather=<id>  wx=windSpeed:14,wetness:1
import { AssetProgress } from '../../../src/engine/assets';
import { Engine, type Module } from '../../../src/engine/engine';
import { createDevice } from '../../../src/engine/gpu';
import { clamp, DEG, quat, v3 } from '../../../src/engine/math';
import { World } from '../../../src/engine/world';
import { createWeather } from '../../../src/game/weather';
import { createGameState, type Vec3 } from '../../../src/game/state';
import { start } from '../start';

const params = new URLSearchParams(location.search);
const files = import.meta.glob('../../../src/render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;

/** Exposure for a sunny scene and the ACES curve, nothing else. Sampling the frame average keeps moving water honest. */
function plainPost(): Module {
  let pipe: GPURenderPipeline, layout: GPUBindGroupLayout, bind: GPUBindGroup;
  const code = `@group(0) @binding(0) var hdr: texture_2d<f32>;
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(u.x * 2.0 - 1.0, 1.0 - u.y * 2.0, 0.0, 1.0); }
    @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
      let x = textureLoad(hdr, vec2i(p.xy), 0).rgb * ${Number(params.get('ev') ?? 0.055)};
      return vec4f(pow(clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    }`;
  return {
    name: 'plain post',
    async init(eng) {
      layout = eng.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }] });
      const module = eng.device.createShaderModule({ code });
      pipe = await eng.device.createRenderPipelineAsync({ layout: eng.pipelineLayout(layout), vertex: { module }, fragment: { module, targets: [{ format: eng.canvasFormat }] } });
    },
    resize(eng) { bind = eng.device.createBindGroup({ layout, entries: [{ binding: 0, resource: eng.targets.hdr.createView() }] }); },
    post(eng, f) {
      const p = f.encoder.beginRenderPass({ colorAttachments: [{ view: eng.canvasView(), loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipe); p.setBindGroup(0, bind); p.draw(3); p.end();
    },
  };
}

async function boot() {
  const device = await createDevice();
  const canvas = document.getElementById('view') as HTMLCanvasElement;
  const eng = new Engine(device, canvas);
  for (const name of (params.get('mods') ?? 'terrain,water,lighting,sky').split(',')) eng.add((await files[`../../../src/render/${name}/index.ts`]()).default());
  eng.add(plainPost());
  const world = new World(device);
  await world.load(new AssetProgress());
  const state = createGameState();
  const weather = createWeather(params.get('weather') ?? undefined);
  await start(eng, world);
  eng.resize(canvas.clientWidth, canvas.clientHeight, Number(params.get('scale') ?? 1));
  const cam = { pos: [-1960, 798.5, -2820] as Vec3, yaw: 292.8, pitch: 39.6, fovY: 65 };
  const fly = (params.get('fly') ?? '0,0,0').split(',').map(Number) as Vec3;
  const wx = (params.get('wx') ?? '').split(',').filter(Boolean).map((s) => s.split(':') as [string, string]);
  const tick = (dt: number) => {
    state.dt = dt;
    weather.update(state, dt);
    for (const [k, v] of wx) (state.weather as unknown as Record<string, number>)[k] = Number(v);
    state.time += dt;
    cam.pos = v3.addScaled(cam.pos, fly, dt);
    state.camera.pos = [...cam.pos];
    state.pos = [...cam.pos];
    state.vel = [...fly];
    state.camera.quat = quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG);
    state.camera.fovY = cam.fovY * DEG;
    eng.render(state);
    state.camera.cut = false;
  };
  let frozen = false, last = performance.now();
  const loop = (now: number) => { const dt = clamp((now - last) / 1000, 0.001, 0.1); last = now; if (!frozen) tick(dt); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
  return {
    engine: eng, state,
    setCamera(c: { pos: Vec3; yaw: number; pitch: number; fovY?: number } | null) { if (c) Object.assign(cam, c); state.camera.cut = true; },
    setTime(t: { sunAzimuth?: number; sunElevation?: number }) {
      if (t.sunAzimuth !== undefined) state.sunAzimuth = t.sunAzimuth * DEG;
      if (t.sunElevation !== undefined) state.sunElevation = t.sunElevation * DEG;
    },
    setPhase() {}, setWeather: (id: string) => weather.set(id, true), freeze(v: boolean) { frozen = v; },
    async step(dt: number, frames: number) { frozen = true; for (let i = 0; i < frames; i++) { tick(dt); if (i % 4 === 3) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); },
    stats: () => ({ fps: 0, cpuMs: eng.cpuMs, gpuMs: eng.profiler.gpuMs, passes: { ...eng.profiler.ms }, memoryMB: 0 }),
    capture: () => createImageBitmap(canvas),
  };
}

let done!: () => void;
const w = window as unknown as { __wing: Record<string, unknown> };
w.__wing = { ready: new Promise<void>((r) => (done = r)) };
boot().then((api) => Object.assign(w.__wing, api)).catch((e) => { w.__wing.error = String(e?.stack ?? e); console.error(e); }).finally(done);
