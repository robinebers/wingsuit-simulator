// Test page for src/render/buildings: the real terrain and buildings with stand-in light, shadows and temporal AA, so that the
// module can be judged while others are changed. Same window.__wing contract as the game.
//   ?ride=tram|3s|gondola|cabin8&side=9   fly beside a cabin
//   ?with=water,trees      add game modules    ?light=game&post=game   use the game's own lighting and sky or post
import { Engine, type Module } from '../../../src/engine/engine';
import { createDevice } from '../../../src/engine/gpu';
import { clamp, DEG, quat, v3 } from '../../../src/engine/math';
import { AssetProgress } from '../../../src/engine/assets';
import { World } from '../../../src/engine/world';
import { createGameState, type Phase, type Vec3 } from '../../../src/game/state';
import { start } from '../start';
import { createTestLighting, createTestPost } from './testlight';

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('view') as HTMLCanvasElement;
const game = import.meta.glob('../../../src/render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;
interface Cam { pos: Vec3; yaw: number; pitch: number; roll?: number; fovY?: number }

async function boot() {
  const device = await createDevice();
  const eng = new Engine(device, canvas);
  const off = params.get('off')?.split(',') ?? [];
  const add = async (name: string, test?: () => Module) => {
    if (off.includes(name)) return;
    if (test) return eng.add(test());
    try { eng.add((await game[`../../../src/render/${name}/index.ts`]()).default()); } catch (e) { console.error(`[module ${name}] failed to load:`, e); }
  };
  await add('terrain');
  await add('buildings');
  for (const m of params.get('with')?.split(',') ?? []) await add(m);
  await add('lighting', params.get('light') === 'game' ? undefined : createTestLighting);
  if (params.get('light') === 'game') await add('sky');
  await add('post', params.get('post') === 'game' ? undefined : createTestPost);
  const world = new World(device);
  await world.load(new AssetProgress());
  await start(eng, world);
  eng.resize(canvas.clientWidth * Number(params.get('dpr') ?? 1), canvas.clientHeight * Number(params.get('dpr') ?? 1), Number(params.get('scale') ?? 1));
  const state = createGameState();
  state.phase = 'flight';
  let cam: Cam = { pos: [-2140, 900, -3080], yaw: 160, pitch: -15 };
  let last: Vec3 | null = null;
  const tick = (dt: number) => {
    state.dt = dt; state.time += dt;
    const ride = params.get('ride');
    const at = (globalThis as unknown as { __buildings?: { lines?: { sample: Record<string, number[]> } } }).__buildings?.lines?.sample[ride ?? ''];
    if (at) {
      const side = Number(params.get('side') ?? 9), a = at[3] + Number(params.get('around') ?? 60) * DEG;
      cam.pos = [at[0] + Math.sin(a) * side, at[1] - Number(params.get('below') ?? 4), at[2] - Math.cos(a) * side];
      cam.yaw = Math.atan2(at[0] - cam.pos[0], -(at[2] - cam.pos[2])) / DEG; cam.pitch = Math.atan2(at[1] - 4.5 - cam.pos[1], side) / DEG;
    }
    const c = state.camera;
    c.vel = last ? v3.scale(v3.sub(cam.pos, last), 1 / dt) : [0, 0, 0];
    last = [...cam.pos];
    c.pos = [...cam.pos]; c.quat = quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG, (cam.roll ?? 0) * DEG); c.fovY = (cam.fovY ?? 62) * DEG;
    state.pos = [...cam.pos];
    eng.render(state);
    state.camera.cut = false;
  };
  let frozen = false; let t0 = performance.now();
  const loop = (now: number) => { const dt = clamp((now - t0) / 1000, 0.001, 0.1); t0 = now; if (!frozen) tick(dt); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
  return {
    engine: eng, state,
    setCamera(c: Cam | null) { if (c) { cam = { ...cam, ...c }; last = null; state.camera.cut = true; } },
    setTime(t: { sunAzimuth?: number; sunElevation?: number }) {
      if (t.sunAzimuth !== undefined) state.sunAzimuth = t.sunAzimuth * DEG;
      if (t.sunElevation !== undefined) state.sunElevation = t.sunElevation * DEG;
    },
    setPhase(p: Phase) { state.phase = p; },
    freeze(v: boolean) { frozen = v; },
    async step(dt: number, frames: number) { frozen = true; for (let i = 0; i < frames; i++) { tick(dt); if (i % 4 === 3) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); },
    capture: () => createImageBitmap(canvas),
    stats: () => ({ passes: eng.profiler.ms, cpuMs: eng.cpuMs, buildings: (globalThis as Record<string, unknown>).__buildings }),
  };
}
let ready!: () => void;
const wing: Record<string, unknown> = { ready: new Promise<void>((r) => (ready = r)) };
(window as unknown as { __wing: unknown }).__wing = wing;
boot().then((api) => Object.assign(wing, api)).catch((e) => { console.error(e); wing.error = String(e); }).finally(() => ready());
