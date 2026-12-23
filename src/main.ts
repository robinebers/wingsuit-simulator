import { installDebug, type DebugCamera } from './app/debug';
import { Pace, type PaceOptions } from './app/pace';
import { AssetProgress, compileLoaders, finer, firstAsked, forgetFiles, holdFiles, startLater, warmUpWorkers } from './engine/assets';
import { FIRST } from './engine/compile';
import { Engine, type Module } from './engine/engine';
import { createDevice, UnsupportedError } from './engine/gpu';
import { clamp } from './engine/math';
import { streaming } from './engine/streaming';
import { World } from './engine/world';
import { createWeather } from './game/weather';
import { createGameState, type Phase } from './game/state';

/** Registration order is execution order inside every hook. A module exists as soon as its index.ts does. */
const MODULE_ORDER = ['terrain', 'ground', 'trees', 'buildings', 'pilot', 'life', 'water', 'weather', 'lighting', 'sky', 'post'];
const moduleFiles = import.meta.glob('./render/*/index.ts') as Record<string, () => Promise<{ default: () => Module }>>;

/** Internal resolution: 1728 x 1117, half of a 16-inch MacBook Pro in each direction. A GPU that cannot keep up gets fewer pixels, see app/pace.ts. */
const RENDER_PIXELS = 1728 * 1117;
const LEAST_PIXELS = RENDER_PIXELS / 4;
/** Most pixels of the picture per CSS pixel on a phone. It has three, too small to be seen one by one, and all of them would cost time that it does not have. */
const PHONE_DPR = 2;
/** Parts of the loading bar: files of the world, pipelines, modules, ground around the first camera. */
const SHARES = [0.55, 0.25, 0.1, 0.1];
/** Longest time to build the ground around the first camera, ms. Whatever is missing then follows on the title screen. */
const WARM_UP = 5000;
/** Frames drawn before the loading screen goes: exposure settles, and the GPU time tells which resolution it can keep up with. */
const HIDDEN = 16;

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

/**
 * Resolves when the browser has drawn the page. For that it compiles shaders, too, in the same process that takes our uploads. Behind a hundred
 * of ours they took 4.5 s, and until then the page stood still and nothing could be uploaded.
 */
const drawn = () => new Promise<void>((go) => {
  requestAnimationFrame(() => requestAnimationFrame(() => go()));
  setTimeout(go, 300); // a page in the background is not drawn at all
});

/** Phones take the GPU away from pages in the background. Starting again helps, unless it has just been tried: then the memory is too small. */
function restart(giveUp: () => void) {
  const key = 'wing.gpu-lost';
  try {
    if (Date.now() - Number(sessionStorage.getItem(key)) < 120e3) return giveUp();
    sessionStorage.setItem(key, String(Date.now()));
  } catch {
    return giveUp(); // private window: we could not tell that we are going in circles
  }
  if (document.hidden) document.addEventListener('visibilitychange', () => location.reload(), { once: true });
  else location.reload();
}

async function boot() {
  // Everything that needs nothing else starts at once.
  const only = params.get('only')?.split(',');
  const off = params.get('off')?.split(',') ?? [];
  const wanted = MODULE_ORDER.filter((name) => moduleFiles[`./render/${name}/index.ts`] && !off.includes(name) && !(only && !only.includes(name)));
  const files = Promise.allSettled(wanted.map((name) => moduleFiles[`./render/${name}/index.ts`]()));
  const simFile = off.includes('sim') ? null : part<typeof import('./sim')>('./sim/index.ts');
  const audioReady = params.has('nosound') ? null : part<typeof import('./audio')>('./audio/index.ts').then((m) => m?.createAudio() ?? null).catch((e) => (console.error('[audio]', e), null));
  let compiled = 0;
  // The marks show in the browser's own profiler and in the reports of tools/shot/device.mjs.
  const gpu = createDevice((share) => { if ((compiled = share) === 1) performance.mark('pipelines'); });
  gpu.catch(() => {}); // reported below
  warmUpWorkers();
  holdFiles();
  const uiModule = params.has('nohud') ? null : await part<typeof import('./ui')>('./ui/index.ts');
  const ui = uiModule?.createUI(document.getElementById('ui')!) ?? null;
  ui?.setLoading(0, 'Starting');

  try {
    const device = await gpu;
    performance.mark('gpu');
    void device.lost.then(({ reason }) => reason !== 'destroyed' && restart(() => ui?.showError(uiModule!.GPU_LOST.title, uiModule!.GPU_LOST.detail)));
    await drawn();
    compileLoaders(device);
    const eng = new Engine(device, canvas);
    (await files).forEach((file, i) => {
      try {
        if (file.status === 'rejected') throw file.reason;
        eng.add(file.value.default());
      } catch (e) {
        console.error(`[module ${wanted[i]}] failed to load:`, e);
      }
    });
    eng.compile();
    performance.mark('code');

    const world = new World(device);
    const progress = new AssetProgress();
    let modulesReady = 0;
    let groundReady = 0;
    let loading = true;
    let shown = 0;
    let shownAt = performance.now();
    const showProgress = (now: number) => {
      if (!loading) return;
      const p = progress.tick(Math.min((now - shownAt) / 1000, 0.1));
      shownAt = now;
      shown = Math.max(shown, SHARES[0] * p + SHARES[1] * compiled + SHARES[2] * modulesReady + SHARES[3] * groundReady);
      ui?.setLoading(shown, p < 1 ? 'Terrain' : compiled < 1 ? 'Preparing, quicker next time' : 'Preparing');
      requestAnimationFrame(showProgress);
    };
    requestAnimationFrame(showProgress);
    eng.add(finer(device));
    eng.add(streaming(() => world.photo, finer(device), params.has('still')));
    const loaded = world.load(progress).then(() => {
      performance.mark('world');
      if (world.photo) eng.add(world.photo);
      firstAsked(); // the simulation asks for its own right behind this
    });
    // The files of the world are asked for first, those of the modules follow.
    await Promise.race([world.asked, loaded]);
    const started = eng.init(world, loaded);
    const all = Promise.all(started.values());
    // Nobody jumps before these can be seen, or have failed.
    const drawable = Promise.all(['trees', 'buildings', 'pilot'].map((name) => started.get(name)?.then(() => eng.module(name)?.flight)));
    const first = FIRST.filter((name) => started.has(name));
    let ready = 0;
    const [sim] = await Promise.all([
      loaded.then(() => simFile).then((m) => m?.createSimFromEngine(world, canvas, drawable)).catch((e) => void console.error('[sim] failed to start:', e)),
      loaded, ...first.map((name) => started.get(name)!.then(() => (modulesReady = ++ready / first.length))),
    ]);

    let pace: Pace | undefined;
    const paced = !params.has('scale') && params.get('pace') !== 'off';
    const phone = matchMedia('(pointer: coarse)').matches;
    const fit = () => {
      const dpr = Number(params.get('dpr') ?? (phone ? Math.min(devicePixelRatio, PHONE_DPR) : devicePixelRatio));
      const [w, h] = [canvas.clientWidth * dpr, canvas.clientHeight * dpr];
      // Render about two megapixels whatever the display has. Temporal upscaling brings it to the full display resolution.
      const sharp = Math.sqrt(RENDER_PIXELS / (w * h));
      const full = Number(params.get('scale') ?? clamp(sharp, 0.4, 1));
      const range: PaceOptions = { full, least: Math.min(full, Math.sqrt(LEAST_PIXELS / (w * h))), sharp: Math.max(full, sharp), keep: phone ? 0.9 : 0 };
      if (pace) pace.resize(range);
      else pace = new Pace(range);
      eng.resize(w, h, full);
      eng.setScale(pace.scale);
    };
    fit();
    window.addEventListener('resize', fit);

    const state = sim?.state ?? createGameState();
    const weather = createWeather(params.get('weather') ?? undefined);

    const audio = await audioReady;
    const wake = () => void audio?.init().catch((e) => console.error('[audio]', e));
    window.addEventListener('keydown', wake, { once: true });
    window.addEventListener('pointerdown', wake, { once: true });
    window.addEventListener('touchend', wake, { passive: true }); // iOS allows sound only on release, and again after a call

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

    const tick = (dt: number, hidden = false, warm = false) => {
      weather.update(state, dt);
      if (sim) sim.update(dt);
      else {
        state.dt = dt;
        state.time += dt;
        state.phaseTime += dt;
      }
      debug.update(dt);
      eng.render(state, warm);
      if (warm) return;
      if (!hidden) {
        ui?.update(state);
        audio?.update(state);
      }
      state.camera.cut = false;
      state.events.length = 0;
    };

    // Behind the loading screen nobody minds slow frames, so the ground around the first camera is built as fast as the GPU can.
    // The tools (?still) do without: every run has to start from the same state.
    const still = params.has('still');
    if (!still) {
      const warmUp = performance.now();
      let most = 1;
      do {
        tick(1e-4, true, true);
        await device.queue.onSubmittedWorkDone();
        most = Math.max(most, eng.pending);
        groundReady = 1 - eng.pending / most;
      } while (eng.pending && performance.now() - warmUp < WARM_UP);
      performance.mark('ground');
      for (let i = 0; i < HIDDEN; i++) {
        tick(1 / 60, true);
        if (i & 1) await device.queue.onSubmittedWorkDone();
      }
    }
    loading = false;
    void all.then(() => { forgetFiles(); startLater(); });
    if (!still) void audio?.prepare();

    let frozen = false;
    let last = performance.now();
    let fps = 0;
    const loop = (now: number) => {
      requestAnimationFrame(loop);
      for (const ms of eng.profiler.frames.splice(0)) pace!.gpu(ms);
      const dt = paced ? pace!.next(now) : clamp((now - last) / 1000, 0.001, 0.1);
      last = now;
      if (!dt) return;
      fps = fps ? fps * 0.95 + (1 / dt) * 0.05 : 1 / dt;
      if (frozen) return;
      if (paced) eng.setScale(pace!.scale);
      tick(dt);
    };
    requestAnimationFrame(loop);
    if (params.has('auto')) sim?.playAutopilot(params.get('auto')!);

    return {
      engine: eng,
      state,
      /** Resolves when the modules that are not in FIRST have joined, too, and the simulation has its trees and houses. */
      complete: Promise.all([all, sim?.obstacles]).then(() => {}),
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
    if (e instanceof UnsupportedError) ui?.showUnsupported(e.message);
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
