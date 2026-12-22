import { installDebug, type DebugCamera } from './app/debug';
import { AssetProgress, compileLoaders, warmUpWorkers } from './engine/assets';
import { Engine, type Module } from './engine/engine';
import { createDevice, UnsupportedError } from './engine/gpu';
import { clamp } from './engine/math';
import { World } from './engine/world';
import { createWeather } from './game/weather';
import { createGameState, type Phase } from './game/state';

/** Registration order is execution order inside every hook. A module exists as soon as its index.ts does. */
const MODULE_ORDER = ['terrain', 'ground', 'trees', 'buildings', 'pilot', 'life', 'water', 'weather', 'lighting', 'sky', 'post'];
const moduleFiles = import.meta.glob('./render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;

/** Internal resolution: 1728 x 1117, half of a 16-inch MacBook Pro in each direction. */
const RENDER_PIXELS = 1728 * 1117;
/** Part of the loading bar that belongs to the world data. The rest is module set-up. */
const WORLD_SHARE = 0.8;

/** Parts that may fail on their own without taking the game down. */
const parts = {
  ...import.meta.glob('./ui/index.ts'),
  ...import.meta.glob('./audio/index.ts'),
  ...import.meta.glob('./sim/index.ts'),
} as Record<string, () => Promise<unknown>>;

async function part<T>(path: string): Promise<T | null> {
  try {
    return parts[path] ? ((await parts[path]()) as T) : null;
  } catch (e) {
    console.error(`[${path}] failed to load:`, e);
    return null;
  }
}

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('view') as HTMLCanvasElement;

async function boot() {
  warmUpWorkers();
  const uiModule = params.has('nohud') ? null : await part<typeof import('./ui')>('./ui/index.ts');
  const ui = uiModule?.createUI(document.getElementById('ui')!) ?? null;
  ui?.setLoading(0, 'Starting');

  try {
    const device = await createDevice();
    compileLoaders(device);
    const eng = new Engine(device, canvas);

    const only = params.get('only')?.split(',');
    const off = params.get('off')?.split(',') ?? [];
    const wanted = MODULE_ORDER.filter((name) => moduleFiles[`./render/${name}/index.ts`] && !off.includes(name) && !(only && !only.includes(name)));
    const files = await Promise.allSettled(wanted.map((name) => moduleFiles[`./render/${name}/index.ts`]()));
    files.forEach((file, i) => {
      try {
        if (file.status === 'rejected') throw file.reason;
        eng.add(file.value.default());
      } catch (e) {
        console.error(`[module ${wanted[i]}] failed to load:`, e);
      }
    });
    eng.compile();

    // The bar shows real bytes for the world, then the share of modules that are ready.
    const world = new World(device);
    const progress = new AssetProgress();
    let modulesReady = 0;
    let loading = true;
    let shownAt = performance.now();
    const showProgress = (now: number) => {
      if (!loading) return;
      const p = progress.tick(Math.min((now - shownAt) / 1000, 0.1));
      shownAt = now;
      ui?.setLoading(WORLD_SHARE * p + (1 - WORLD_SHARE) * modulesReady, p < 1 ? 'Terrain' : 'Preparing');
      requestAnimationFrame(showProgress);
    };
    requestAnimationFrame(showProgress);
    await world.load(progress);
    if (world.photo) eng.modules.unshift(world.photo);
    await eng.init(world, (done, total) => (modulesReady = done / total));
    loading = false;

    const fit = () => {
      const dpr = Number(params.get('dpr') ?? devicePixelRatio);
      const [w, h] = [canvas.clientWidth * dpr, canvas.clientHeight * dpr];
      // Render about two megapixels whatever the display has. Temporal upscaling brings it to the full display resolution.
      eng.resize(w, h, Number(params.get('scale') ?? clamp(Math.sqrt(RENDER_PIXELS / (w * h)), 0.4, 1)));
    };
    fit();
    window.addEventListener('resize', fit);

    const simModule = off.includes('sim') ? null : await part<typeof import('./sim')>('./sim/index.ts');
    const sim = (await simModule?.createSimFromEngine(world, canvas).catch((e) => void console.error('[sim] failed to start:', e))) ?? null;
    const state = sim?.state ?? createGameState();
    const weather = createWeather(params.get('weather') ?? undefined);

    const audioModule = params.has('nosound') ? null : await part<typeof import('./audio')>('./audio/index.ts');
    const audio = audioModule?.createAudio() ?? null;
    const wake = () => void audio?.init().catch((e) => console.error('[audio]', e));
    window.addEventListener('keydown', wake, { once: true });
    window.addEventListener('pointerdown', wake, { once: true });

    if (sim) {
      // Title screen: left and right pick the exit (inside the sim), up and down the weather.
      const kinds = [{ id: 'auto', label: 'Auto' }, ...weather.presets.filter((w) => w.id !== 'auto')];
      let kind = Math.max(0, kinds.findIndex((w) => w.id === params.get('weather')));
      ui?.setExits(sim.exits, sim.exitIndex);
      if (world.photo) world.photo.homes = sim.exits.map((e) => [e.x, e.y, e.z]);
      ui?.setWeathers(kinds, kind);
      sim.onWeather = (step) => {
        kind = (kind + step + kinds.length) % kinds.length;
        weather.set(kinds[kind].id, true);
        ui?.setWeathers(kinds, kind);
      };
      audio?.setListenerWorld({ surfaceAt: (x, z) => sim.world.surface(x, z), groundAt: (x, z) => sim.world.ground(x, z) });
    }
    const debug = installDebug(state, canvas, sim ? null : { pos: [-2300, 1700, 3600], yaw: -8, pitch: -12 });

    const tick = (dt: number) => {
      weather.update(state, dt);
      if (sim) sim.update(dt);
      else {
        state.dt = dt;
        state.time += dt;
        state.phaseTime += dt;
      }
      debug.update(dt);
      eng.render(state);
      ui?.update(state);
      audio?.update(state);
      state.camera.cut = false;
      state.events.length = 0;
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
    if (params.has('auto')) sim?.playAutopilot(params.get('auto')!);

    return {
      engine: eng,
      state,
      setCamera: (c: DebugCamera | null) => debug.setCamera(c),
      setTime(t: { sunAzimuth?: number; sunElevation?: number }) {
        if (t.sunAzimuth !== undefined) state.sunAzimuth = (t.sunAzimuth * Math.PI) / 180;
        if (t.sunElevation !== undefined) state.sunElevation = (t.sunElevation * Math.PI) / 180;
      },
      setPhase(p: Phase) {
        state.phase = p;
        state.phaseTime = 0;
      },
      setWeather: (id: string, immediate = true) => weather.set(id, immediate),
      sim,
      playAutopilot: (name: string) => sim?.playAutopilot(name) ?? false,
      freeze(v: boolean) {
        frozen = v;
      },
      /** Advances and renders exactly `frames` frames of `dt` seconds. Leaves the page frozen. */
      async step(dt: number, frames: number) {
        frozen = true;
        for (let i = 0; i < frames; i++) {
          tick(dt);
          if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
      },
      stats: () => ({ fps, cpuMs: eng.cpuMs, gpuMs: eng.profiler.gpuMs, passes: { ...eng.profiler.ms }, memoryMB: 0 }),
      /** The last rendered frame, exactly as shown. */
      capture: () => createImageBitmap(canvas),
    };
  } catch (e) {
    if (e instanceof UnsupportedError) ui?.showError(uiModule!.NO_WEBGPU.title, uiModule!.NO_WEBGPU.detail);
    else ui?.showError('Could not start', String((e as Error)?.message ?? e));
    throw e;
  }
}

type Api = Awaited<ReturnType<typeof boot>>;
declare global {
  interface Window {
    /** Hooks for tests, captures and the console. */
    __wing: { ready: Promise<void>; error?: string } & Partial<Api>;
  }
}

let resolveReady!: () => void;
window.__wing = { ready: new Promise<void>((r) => (resolveReady = r)) };
boot()
  .then((api) => Object.assign(window.__wing, api))
  .catch((e) => {
    window.__wing.error = String(e?.message ?? e);
    console.error(e instanceof UnsupportedError ? `[unsupported] ${e.message}` : e);
  })
  .finally(resolveReady);
