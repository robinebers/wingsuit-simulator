// Test page for src/render/ground: a 1 km crop of the survey data as level L0, simple shadows, foliage shading and
// temporal AA, so that the ground cover can be judged without the other modules. Same window.__wing contract as the game.
//   ?site=meadow&data=/@fs/<dir with site folders>   the crop to load (made by site.py, see docs/assets/ground.md)
//   ?world                                           load the whole world as well (default: only the crop)
//   ?light=game&post=game                            use the game's lighting or post module instead of the test ones
import { Engine, type Module } from '../../../src/engine/engine';
import { createDevice } from '../../../src/engine/gpu';
import { clamp, DEG, quat, v3 } from '../../../src/engine/math';
import { AssetProgress } from '../../../src/engine/assets';
import { packClasses } from '../../../src/engine/assets/decode';
import { LEVELS, World } from '../../../src/engine/world';
import { createGameState, type Phase, type Vec3 } from '../../../src/game/state';
import { start } from '../start';
import { createTestLighting, createTestPost } from './testlight';

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('view') as HTMLCanvasElement;
const game = import.meta.glob('../../../src/render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;

interface Cam { pos: Vec3; yaw: number; pitch: number; roll?: number; fovY?: number }

async function loadSite(world: World, device: GPUDevice) {
  const name = params.get('site');
  const base = params.get('data');
  if (!name || !base) return;
  const dir = `${base}/${name}`;
  const [meta, h, cls, img] = await Promise.all([
    fetch(`${dir}/site.json`).then((r) => r.json()),
    fetch(`${dir}/height.bin`).then((r) => r.arrayBuffer()),
    fetch(`${dir}/class.bin`).then((r) => r.arrayBuffer()),
    fetch(`${dir}/color.png`).then((r) => r.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: 'none' })),
  ]);
  const n = meta.size as number;
  Object.assign(LEVELS[0], { x0: meta.x0, z0: meta.z0, size: n, cell: 1, samples: n });
  const f = new Float32Array(h);
  const range = meta.max - meta.min;
  const u = new Uint16Array(n * n);
  for (let i = 0; i < f.length; i++) u[i] = Math.round(((f[i] - meta.min) / range) * 65535);
  const use = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const levels = Math.log2(n) + 1;
  const ht = device.createTexture({ label: 'height L0 site', size: [n, n], format: 'r16unorm', usage: use, mipLevelCount: levels });
  let src = u;
  for (let m = 0, k = n; m < levels; m++, k >>= 1) {
    device.queue.writeTexture({ texture: ht, mipLevel: m }, src, { bytesPerRow: k * 2 }, [k, k]);
    const q = k >> 1, next = new Uint16Array(q * q);
    for (let y = 0; y < q; y++) for (let x = 0; x < q; x++) next[y * q + x] = (src[2 * y * k + 2 * x] + src[2 * y * k + 2 * x + 1] + src[(2 * y + 1) * k + 2 * x] + src[(2 * y + 1) * k + 2 * x + 1]) / 4;
    src = next;
  }
  world.height[0] = ht;
  world.rasters[0] = { data: u, samples: n, min: meta.min, max: meta.max };
  const st = device.createTexture({ label: 'surf L0 site', size: [n / 2, n], format: 'r8uint', usage: use });
  device.queue.writeTexture({ texture: st }, packClasses(new Uint8Array(cls)), { bytesPerRow: n / 2 }, [n / 2, n]);
  world.surf[0] = st;
  const mips = Math.floor(Math.log2(img.width)) + 1;
  const ct = device.createTexture({ label: 'color L0 site', size: [img.width, img.height], format: 'rgba8unorm-srgb', mipLevelCount: mips, usage: use | GPUTextureUsage.RENDER_ATTACHMENT });
  let bmp: ImageBitmap = img;
  for (let m = 0; m < mips; m++) {
    device.queue.copyExternalImageToTexture({ source: bmp }, { texture: ct, mipLevel: m }, [bmp.width, bmp.height]);
    if (m + 1 < mips) bmp = await createImageBitmap(bmp, { resizeWidth: Math.max(1, bmp.width >> 1), resizeHeight: Math.max(1, bmp.height >> 1), resizeQuality: 'medium', colorSpaceConversion: 'none' });
  }
  world.color[0] = ct;
}

async function boot() {
  const device = await createDevice();
  const eng = new Engine(device, canvas);
  const off = params.get('off')?.split(',') ?? [];
  const add = async (name: string, test?: () => Module) => {
    if (off.includes(name)) return;
    if (test) eng.add(test());
    else {
      const load = game[`../../../src/render/${name}/index.ts`];
      if (load) try { eng.add((await load()).default()); } catch (e) { console.error(`[module ${name}] failed to load:`, e); }
    }
  };
  await add('terrain');
  await add('ground');
  for (const m of params.get('with')?.split(',') ?? []) await add(m);
  await add('lighting', params.get('light') === 'game' ? undefined : createTestLighting);
  if (params.get('light') === 'game') await add('sky');
  await add('post', params.get('post') === 'game' ? undefined : createTestPost);

  const world = new World(device);
  if (params.has('world') || !params.get('site')) await world.load(new AssetProgress());
  await loadSite(world, device);
  const state = createGameState();
  const fit = () => {
    const dpr = Number(params.get('dpr') ?? devicePixelRatio);
    eng.resize(canvas.clientWidth * dpr, canvas.clientHeight * dpr, Number(params.get('scale') ?? 1));
  };
  await start(eng, world);
  fit();
  window.addEventListener('resize', fit);
  Object.assign(state.weather, { windSpeed: Number(params.get('wind') ?? 6), windFrom: Number(params.get('from') ?? 200) * DEG, freshSnow: 0, fog: 0 });

  let cam: Cam = { pos: [-2531, 893.3, 1726], yaw: 8, pitch: -6 };
  /** Metres per second; the camera follows the ground at its starting height when `follow` is set. */
  let motion: { vel: Vec3; yawRate: number; follow?: number } | null = null;
  const tick = (dt: number) => {
    state.dt = dt;
    state.time += dt;
    if (motion) {
      cam.pos = v3.addScaled(cam.pos, motion.vel, dt);
      cam.yaw += motion.yawRate * dt;
      if (motion.follow !== undefined) {
        let y = -1e9;
        for (let i = -4; i <= 4; i++) y += 0, y = Math.max(y, world.heightAt(cam.pos[0] + motion.vel[0] * i * 0.05, cam.pos[2] + motion.vel[2] * i * 0.05));
        cam.pos[1] += (y + motion.follow - cam.pos[1]) * Math.min(1, dt * 6);
      }
    }
    state.camera.pos = [...cam.pos];
    state.camera.quat = quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG, (cam.roll ?? 0) * DEG);
    state.camera.fovY = (cam.fovY ?? 65) * DEG;
    state.camera.vel = motion ? [...motion.vel] : [0, 0, 0];
    eng.render(state);
    state.camera.cut = false;
  };
  let frozen = false;
  let last = performance.now();
  let fps = 0;
  const loop = (now: number) => {
    const dt = clamp((now - last) / 1000, 0.001, 0.1);
    last = now;
    fps = fps ? fps * 0.95 + (1 / dt) * 0.05 : 1 / dt;
    if (!frozen) tick(dt);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  return {
    engine: eng, state, world,
    /** pos y may be null: then `agl` metres above the ground. */
    setCamera(c: (Cam & { agl?: number }) | null) {
      if (!c) return;
      cam = { ...c, pos: [...c.pos] };
      if (c.agl !== undefined) cam.pos[1] = world.heightAt(cam.pos[0], cam.pos[2]) + c.agl;
      motion = null;
      state.camera.cut = true;
    },
    setMotion(m: typeof motion) { motion = m; },
    /** Lines up plants in front of a camera that looks north: names with a level, "daisy0", spacing and distance in metres. */
    showcase(names: string[], gap: number, dist: number, down: number, angle = 0.4) {
      const g = eng.modules.find((m) => m.name === 'ground') as unknown as { parts(): { plants: { showcase(i: unknown[]): void } } };
      g.parts().plants.showcase(names.map((n, i) => ({ name: n.slice(0, -1), lod: Number(n.at(-1)), rel: [(i - (names.length - 1) / 2) * gap, -down, -dist], scale: 1, angle })));
    },
    /** The same for stones: "3:0" is shape 3, level 0. */
    rocks(names: string[], gap: number, dist: number, down: number, angle = 0.4) {
      const g = eng.modules.find((m) => m.name === 'ground') as unknown as { parts(): { rocks: { showcase(i: unknown[]): void } } };
      g.parts().rocks.showcase(names.map((n, i) => ({ shape: Number(n.split(':')[0]), lod: Number(n.split(':')[1]), rel: [(i - (names.length - 1) / 2) * gap, -down + gap * 0.3, -dist], size: gap * 0.85, angle, tint: [0.33, 0.315, 0.285] })));
    },
    setTime(t: { sunAzimuth?: number; sunElevation?: number }) {
      if (t.sunAzimuth !== undefined) state.sunAzimuth = t.sunAzimuth * DEG;
      if (t.sunElevation !== undefined) state.sunElevation = t.sunElevation * DEG;
    },
    setPhase(p: Phase) { state.phase = p; state.phaseTime = 0; },
    setPilot(pos: Vec3, vel: Vec3) { state.pos = pos; state.vel = vel; },
    freeze(v: boolean) { frozen = v; },
    async step(dt: number, frames: number) {
      frozen = true;
      for (let i = 0; i < frames; i++) {
        tick(dt);
        if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
      }
      await device.queue.onSubmittedWorkDone();
    },
    stats: () => ({ fps, cpuMs: eng.cpuMs, gpuMs: eng.profiler.gpuMs, passes: { ...eng.profiler.ms }, memoryMB: 0 }),
    capture: async () => { tick(0); return createImageBitmap(canvas); },
  };
}

let ok!: () => void;
const w = window as unknown as { __wing: Record<string, unknown> };
w.__wing = { ready: new Promise<void>((r) => (ok = r)) };
boot().then((api) => Object.assign(w.__wing, api)).catch((e) => { w.__wing.error = String(e?.message ?? e); console.error(e); }).finally(() => ok());
