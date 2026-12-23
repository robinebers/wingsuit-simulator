/**
 * Terrain bench: the real engine, world and terrain module, with the plain lighting from light.ts.
 *   node tools/shot/shot.mjs --page /tools/tests/terrain/index.html --view rock-30m
 * Extra query flags: terrain=lod, detail=<factor>, exposure=<factor>, notaa.
 */
import { Engine } from '../../../src/engine/engine';
import { AssetProgress } from '../../../src/engine/assets';
import { createDevice } from '../../../src/engine/gpu';
import { DEG, quat, v3 } from '../../../src/engine/math';
import { World } from '../../../src/engine/world';
import { createGameState, type GameState, type Vec3 } from '../../../src/game/state';
import createTerrain from '../../../src/render/terrain/index';
import { start } from '../start';
import { createBenchLight } from './light';

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('view') as HTMLCanvasElement;

async function boot() {
  const device = await createDevice();
  const eng = new Engine(device, canvas);
  eng.add(createTerrain());
  eng.add(createBenchLight());
  const world = new World(device);
  const t0 = performance.now();
  await world.load(new AssetProgress());
  const t1 = performance.now();
  await start(eng, world);
  console.log(`world ${(t1 - t0).toFixed(0)} ms, init ${(performance.now() - t1).toFixed(0)} ms`);
  const state: GameState = createGameState();
  const dpr = Number(params.get('dpr') ?? devicePixelRatio);
  eng.resize(canvas.clientWidth * dpr, canvas.clientHeight * dpr, Number(params.get('scale') ?? 1));

  let cam = { pos: [-1900, 1150, 300] as Vec3, yaw: 285, pitch: 2, fovY: 62 };
  /** Metres per second along the view axis while stepping, for motion tests. */
  let glide = 0;
  let glideYaw: number | null = null;
  const tick = (dt: number) => {
    state.dt = dt;
    state.time += dt;
    const q = quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG);
    const fwd = quat.rotate(glideYaw === null ? q : quat.fromYawPitchRoll(glideYaw * DEG, 0), [0, 0, -1]);
    cam.pos = v3.addScaled(cam.pos, fwd, glide * dt);
    state.camera.pos = [...cam.pos];
    state.camera.vel = v3.scale(fwd, glide);
    state.camera.quat = q;
    state.camera.fovY = cam.fovY * DEG;
    eng.render(state);
    state.camera.cut = false;
  };
  let frozen = false;
  let last = performance.now();
  const loop = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!frozen) tick(dt);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  const terrain = () => (globalThis as unknown as { __terrain: { wanted: number; busy: number } }).__terrain;
  return {
    engine: eng,
    state,
    setCamera(c: Partial<typeof cam> & { fov?: number }) {
      cam = { ...cam, ...c };
      state.camera.cut = true;
    },
    setTime(t: { sunAzimuth?: number; sunElevation?: number }) {
      if (t.sunAzimuth !== undefined) state.sunAzimuth = t.sunAzimuth * DEG;
      if (t.sunElevation !== undefined) state.sunElevation = t.sunElevation * DEG;
    },
    setGlide(v: number, yaw: number | null = null) { glide = v; glideYaw = yaw; },
    /** Moves the camera without a cut. */
    nudge(pos: Vec3) { cam.pos = pos; },
    freeze(v: boolean) { frozen = v; },
    tick,
    async step(dt: number, frames: number) {
      frozen = true;
      for (let i = 0; i < frames; i++) {
        tick(dt);
        if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
      }
      await device.queue.onSubmittedWorkDone();
    },
    /** Everything for this camera is meshed. */
    async idle() {
      for (let i = 0; i < 600; i++) {
        tick(1 / 60);
        await device.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 0));
        if (i > 2 && terrain().wanted === 0 && terrain().busy === 0) return;
      }
      throw new Error('terrain did not settle');
    },
    stats: () => ({ fps: 0, cpuMs: eng.cpuMs, gpuMs: eng.profiler.gpuMs, passes: { ...eng.profiler.ms }, memoryMB: 0, terrain: { ...terrain() } }),
    capture: async () => {
      tick(0);
      return createImageBitmap(canvas);
    },
  };
}

let resolveReady!: () => void;
const w = window as unknown as { __wing: Record<string, unknown> };
w.__wing = { ready: new Promise<void>((r) => (resolveReady = r)) };
boot()
  .then((api) => Object.assign(w.__wing, api))
  .catch((e) => {
    w.__wing.error = String(e?.stack ?? e);
    console.error(e);
  })
  .finally(resolveReady);
