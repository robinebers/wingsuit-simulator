import { inTurn } from '../../engine/assets';
import type { Engine, FrameInfo, Module } from '../../engine/engine';
import { clamp, lerp, m4, quat, saturate, smoothstep, v3 } from '../../engine/math';
import { sunDirection, type GameState, type Quat, type Vec3 } from '../../game/state';
import { DROP_FLOATS, LensSurface, MAX_DROPS } from './droplets';
import { exposureTime, postInputs, setCurrentLens } from './inputs';
import { Lens } from './lens';
import { Compute, groupOf, groups, layoutOf, type Resource, type Slot } from './passes';
import { lookData, lookDefaults, type Look } from './look';
import { BURST_SIZE } from './starburst';
import { createTestScene, type TestScene } from './testscene';

/**
 * The action camera. Order of work:
 *
 *   shade  prep      motion, disocclusion and flicker statistics from the opaque picture
 *   post   upscale   temporal anti-aliasing + upscaling into lens space
 *          blur      motion blur over the exposure time
 *          bloom, exposure, sun, glass, glare
 *          final     composite, sharpening, lens colour, film curve, grain, canvas
 */
const UNIFORM_FLOATS = 244;
const EXPOSURE_BYTES = 80;
const LUT_SIZE = 48;
const BLOOM_LEVELS = 7;
const TILE = 16;
const FINE = 6;
const WIDE = 10;
const PASSING = 16;
/** Without storage use the GPU keeps a texture compressed. */
const TARGET = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;

/** Everything that shapes the picture. Tools may change values at run time through `__wing.engine.modules`. */
export const defaults = {
  // Lens
  distortion: -0.105,
  margin: 0.014,
  readout: 1 / 125,
  shiver: 0.00042,
  sharpen: 1.15,
  aberration: 1.5,
  vignette: 0.15,
  grain: 0.022,
  // Upscaler
  frames: 14,
  /** Kernel narrowness, width of the history box in motion, trust in flicker statistics, how fast wrong history is forgotten. */
  kernel: 1,
  box: 1.1,
  flicker: 1,
  forget: 1.5,
  // Exposure, see exposure.wgsl
  exposureMid: -4,
  exposureShare: 0.6,
  highlightWeight: 0.5,
  highlight: 0.92,
  highlightOver: 0.15,
  exposureMax: -0.7,
  exposureBias: 0,
  // Colour, see look.ts
  ...lookDefaults,
  // Light in the lens
  bloom: 0.055,
  veil: 1,
  star: 0.005,
  starSize: 0.62,
  ghosts: 0.03,
  // Switches for tests
  blur: 1,
  taa: 1,
  glass: 1,
  vibrate: 1,
};
export type PostParams = typeof defaults;

type Output = 'sdr' | 'p3' | 'hdr';

/** Textures, buffers and bind groups that depend on the picture size. mw x mh is the motion blur resolution. */
interface Sized {
  mw: number; mh: number;
  tx: number; ty: number;
  bw: number; bh: number;
  levels: number;
  motion: GPUTexture[]; nearDepth: GPUTexture[]; moments: GPUTexture[];
  encoded: GPUTexture; color: GPUTexture; streak: GPUTexture; fineTex: GPUTexture; wideTex: GPUTexture;
  glare: GPUTexture; glass: GPUTexture; downTex: GPUTexture; upTex: GPUTexture;
  tiles: GPUBuffer; reach: GPUBuffer; args: GPUBuffer; lists: GPUBuffer;
  destroy(): void;
}
/** Bind groups that change with even and odd frames, because history, moments and exposure swap roles. */
type Swapped = Record<'prep' | 'encode' | 'upscale' | 'setup' | 'histogram' | 'sun' | 'glare' | 'quads' | 'final', GPUBindGroup> & { debug: GPUBindGroup | null };
interface Groups {
  perFrame: Swapped[];
  tiles: GPUBindGroup; fine: GPUBindGroup; wide: GPUBindGroup; first: GPUBindGroup;
  down: GPUBindGroup[]; up: GPUBindGroup[];
  fog: GPUBindGroup; drops: GPUBindGroup;
}
const mip = (t: GPUTexture, i: number) => t.createView({ baseMipLevel: i, mipLevelCount: 1 });
const DEBUG = ['', 'motion', 'frames', 'tiles', 'streaks', 'glare', 'glass', 'flicker', 'histogram', 'sharp'];

/** For tools: the live parameters, what is on the lens, and the exposure state read back from the GPU. */
export interface PostModule extends Module {
  readonly params: PostParams;
  readonly surface: LensSurface;
  inspect(eng: Engine): Promise<Record<string, number | number[]>>;
  /** Replaces the upscaler by a plain average over all following frames. Returns the exposure time of the last frame. */
  startReference(eng: Engine): Promise<number>;
}

export default function createPost(): PostModule {
  const params = { ...defaults };
  const query = new URLSearchParams(location.search);
  // ?post=blur:0,grain:0 for tests
  for (const pair of (query.get('post') ?? '').split(',')) {
    const [k, v] = pair.split(':');
    if (k in params) params[k as keyof PostParams] = Number(v);
  }
  const debugMode = Math.max(0, DEBUG.indexOf(query.get('debug') ?? ''));
  const surface = new LensSurface();
  const lens = new Lens();
  let test: TestScene | null = null;
  let reference: { pass: Compute; sums: GPUBuffer } | null = null;

  const u = new Float32Array(UNIFORM_FLOATS);
  const u32 = new Uint32Array(u.buffer);
  let uniform: GPUBuffer, bins: GPUBuffer, dropBuf: GPUBuffer, lookBuf: GPUBuffer;
  let exposure: GPUBuffer[] = [];
  let table: GPUTexture, star: GPUTexture;
  let output: Output = 'sdr';
  let bakedFor = '';

  let prep: Compute, histogram: Compute, adapt: Compute, sun: Compute;
  let tileSteps: Record<'gather' | 'scatter' | 'reset' | 'classify', Compute>;
  let fine: Compute[], wide: Compute[];
  let first: Compute, down: Compute, up: Compute, bake: Compute;
  let empty: GPUBindGroupLayout;
  const raster: Record<string, { pipeline: GPURenderPipeline; layout: GPUBindGroupLayout }> = {};

  /** Everything that depends on the picture size. */
  let size: Sized | null = null;
  let bound: Groups | null = null;
  let displayKey = '';
  let history: GPUTexture[] = [];
  const makeHistory = (eng: Engine) => {
    for (const t of history) t.destroy();
    history = [0, 1].map((i) => eng.texture(`post history ${i}`, eng.displaySize, 'rgba16float', TARGET | (reference ? GPUTextureUsage.STORAGE_BINDING : 0)));
    prev.valid = false;
  };

  const prev = { size: [1, 1], pos: [0, 0, 0] as Vec3, quat: [0, 0, 0, 1] as Quat, fwd: [0, 0, -1] as Vec3, viewProj: m4.create(), valid: false };
  let tick = 0;
  let hold = false;
  let exposed = 1 / 60;
  let fadeIn = 1;
  let wasLoading = false;
  let crashTime = -1;
  let cloudMemory = 0;
  let sceneTime = 0;

  const rasterPass = async (eng: Engine, name: string, path: string, slots: Slot[], format: GPUTextureFormat, o: { vs?: string; fs?: string; blend?: GPUBlendState; strip?: boolean; targets?: GPUColorTargetState[] } = {}) => {
    const layout = layoutOf(eng.device, name, GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, slots);
    const module = eng.shader(path, { LUT: LUT_SIZE });
    const pipeline = await eng.device.createRenderPipelineAsync({
      label: name, layout: eng.pipelineLayout(eng.layouts.frame, empty, layout),
      vertex: { module, entryPoint: o.vs ?? 'vsFullscreen' }, fragment: { module, entryPoint: o.fs, targets: o.targets ?? [{ format, blend: o.blend }] },
      primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list' },
    });
    raster[name] = { pipeline, layout };
  };

  function pickOutput(): Output {
    const want = query.get('hdr');
    if (want === '1' || (want !== '0' && matchMedia('(dynamic-range: high)').matches)) return 'hdr';
    return matchMedia('(color-gamut: p3)').matches ? 'p3' : 'sdr';
  }
  /** Only for the present kind of display. */
  const finalPass = (eng: Engine, o: Output) =>
    rasterPass(eng, 'final', 'render/post/final.wgsl', ['uniform', 'read', 'tex', 'tex', 'tex', 'cube3', 'tex', 'tex'], o === 'hdr' ? 'rgba16float' : navigator.gpu.getPreferredCanvasFormat());
  function configure(eng: Engine) {
    if (output === 'hdr') {
      eng.configureCanvas({ format: 'rgba16float', colorSpace: 'display-p3', toneMapping: { mode: 'extended' } });
    } else {
      eng.configureCanvas({ format: navigator.gpu.getPreferredCanvasFormat(), colorSpace: output === 'p3' ? 'display-p3' : 'srgb', toneMapping: { mode: 'standard' } });
    }
  }

  function createSized(eng: Engine): Sized {
    const [dw, dh] = eng.displaySize;
    const { width: rw, height: rh } = eng.targets.hdr;
    // Motion blur, bloom and glare need no Retina resolution: work at about 2 megapixels.
    const half = dw * dh > 3.2e6 ? 2 : 1;
    const mw = Math.ceil(dw / half);
    const mh = Math.ceil(dh / half);
    const made: GPUTexture[] = [];
    const tex = (label: string, w: number, h: number, format: GPUTextureFormat = 'rgba16float', usage = 0, mips = 1) => {
      const t = eng.texture(label, [w, h], format, usage, { mipLevelCount: mips });
      made.push(t);
      return t;
    };
    const buffers: GPUBuffer[] = [];
    const buf = (label: string, bytes: number, usage: GPUBufferUsageFlags) => {
      const b = eng.buffer(label, bytes, usage);
      buffers.push(b);
      return b;
    };
    const tx = Math.ceil(mw / TILE);
    const ty = Math.ceil(mh / TILE);

    const motion = [tex('post motion 0', rw, rh), tex('post motion 1', rw, rh)];
    const nearDepth = [tex('post near depth 0', rw, rh, 'r16float'), tex('post near depth 1', rw, rh, 'r16float')];
    const moments = [tex('post moments 0', rw, rh), tex('post moments 1', rw, rh)];
    const encoded = tex('post encoded', rw, rh, 'rgba16float', TARGET);
    const color = tex('post blur colour', mw, mh, 'rgba16float', TARGET);
    const streak = tex('post blur streak', mw, mh, 'rgba16float', TARGET);
    const fineTex = tex('post blur fine', mw, mh);
    const wideTex = tex('post blur wide', mw, mh);
    const glare = tex('post glare', mw, mh, 'rgba16float', TARGET);
    const glass = tex('post glass', Math.ceil(dw / (2 * half)), Math.ceil(dh / (2 * half)), 'rgba16float', TARGET);
    const bw = Math.ceil(mw / 2);
    const bh = Math.ceil(mh / 2);
    const levels = Math.min(BLOOM_LEVELS, Math.floor(Math.log2(Math.min(bw, bh))));
    const downTex = tex('post bloom down', bw, bh, 'rgba16float', 0, levels);
    const upTex = tex('post bloom up', bw, bh, 'rgba16float', 0, levels);
    const tiles = buf('post tiles', tx * ty * 16, GPUBufferUsage.STORAGE);
    const reach = buf('post reach', tx * ty * 4, GPUBufferUsage.STORAGE);
    const args = buf('post args', 48, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
    const lists = buf('post lists', tx * ty * 12, GPUBufferUsage.STORAGE);
    return {
      mw, mh, tx, ty, bw, bh, levels, motion, nearDepth, moments, encoded, color, streak, fineTex, wideTex, glare, glass, downTex, upTex, tiles, reach, args, lists,
      destroy() {
        for (const t of made) t.destroy();
        for (const b of buffers) b.destroy();
      },
    };
  }

  function bindAll(eng: Engine, s: Sized): Groups {
    const t = eng.targets;
    const v = (x: GPUTexture) => x.createView();
    const group = (name: string, ...r: Resource[]) => groupOf(eng.device, raster[name].layout, name, r);
    const perFrame = [0, 1].map((i) => {
      const last = exposure[1 - i];
      const next = exposure[i];
      const image = history[i];
      return {
        prep: prep.bind(uniform, last, v(t.depth), v(t.velocity), v(t.hdr), v(s.moments[1 - i]), v(s.motion[i]), v(s.moments[i]), v(s.nearDepth[i]), v(s.nearDepth[1 - i]), v(s.motion[1 - i])),
        encode: group('encode', uniform, last, v(t.hdr), v(s.motion[i])),
        upscale: group('upscale', uniform, last, v(s.encoded), v(s.motion[i]), v(history[1 - i])),
        setup: group('blur setup', uniform, last, v(image), v(s.motion[i]), v(s.nearDepth[i])),
        histogram: histogram.bind(uniform, last, next, bins, mip(s.downTex, Math.min(2, s.levels - 1)), v(s.glare)),
        sun: sun.bind(uniform, last, next, v(t.depth)),
        glare: group('glare', uniform, next, mip(s.upTex, 0), v(star)),
        quads: group('quads', uniform, next, mip(s.upTex, 0), v(star)),
        final: group('final', uniform, next, v(image), v(s.wideTex), v(s.glare), v(table), v(s.glass), v(s.downTex)),
        debug: debugMode ? group('debug', uniform, next, v(image), v(s.motion[i]), v(s.streak), v(s.wideTex), v(s.glare), v(s.glass), s.reach, s.tiles, v(s.moments[i])) : null,
      };
    });
    return {
      perFrame,
      tiles: tileSteps.gather.bind(uniform, v(s.streak), s.tiles, s.reach, s.args, s.lists),
      fine: fine[0].bind(uniform, v(s.color), v(s.streak), s.reach, s.lists, v(s.fineTex)),
      wide: wide[0].bind(uniform, v(s.fineTex), v(s.streak), s.reach, s.lists, v(s.wideTex)),
      first: first.bind(uniform, v(s.color), v(s.wideTex), mip(s.downTex, 0)),
      down: Array.from({ length: s.levels - 1 }, (_, i) => down.bind(uniform, mip(s.downTex, i), mip(s.wideTex, 0), mip(s.downTex, i + 1))),
      up: Array.from({ length: s.levels - 1 }, (_, i) =>
        up.bind(uniform, i === s.levels - 2 ? mip(s.downTex, i + 1) : mip(s.upTex, i + 1), mip(s.downTex, i), mip(s.upTex, i))),
      fog: group('fog', uniform, dropBuf),
      drops: group('drops', uniform, dropBuf),
    };
  }

  /** Fade from black when the title appears, and a hard cut when the flight ends in the ground. */
  function fade(state: GameState, dt: number): number {
    if (state.phase === 'loading') wasLoading = true;
    else if (wasLoading) {
      wasLoading = false;
      if (state.phase === 'title') fadeIn = 0;
    }
    fadeIn = Math.min(1, fadeIn + dt / 1.8);
    for (const e of state.events) {
      if (e.type === 'impact') crashTime = 0;
      if (e.type === 'reset') crashTime = -1;
    }
    let k = smoothstep(0, 1, fadeIn) ** 1.6;
    if (state.phase !== 'crashed') crashTime = -1;
    if (crashTime >= 0) {
      crashTime += dt;
      // The recording stops: black at once, then the wreck comes up quietly.
      k *= crashTime < 0.05 ? 1 : crashTime < 0.95 ? 0 : 0.72 * smoothstep(0.95, 2.2, crashTime);
    }
    return k;
  }

  return {
    name: 'post',
    params,
    surface,

    async startReference(eng) {
      const pass = await Compute.create(eng, 'reference', 'render/post/reference.wgsl', ['uniform', 'read', 'raw', 'write', 'out:rgba16float']);
      reference = { pass, sums: eng.buffer('post reference', eng.displaySize[0] * eng.displaySize[1] * 16, GPUBufferUsage.STORAGE) };
      params.blur = 0;
      makeHistory(eng);
      if (size) bound = bindAll(eng, size);
      return exposed;
    },

    async inspect(eng) {
      const b = eng.device.createBuffer({ size: EXPOSURE_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = eng.device.createCommandEncoder();
      enc.copyBufferToBuffer(exposure[(tick - 1) & 1], 0, b, 0, EXPOSURE_BYTES);
      eng.queue.submit([enc.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const e = [...new Float32Array(b.getMappedRange())];
      b.destroy();
      return {
        exposure: e[0], velocity: e[2], metered: e[3], goal: e[4], highlight: e[5], gain: e[6], valid: e[7], sunVisible: e[8], sunColor: e.slice(12, 15),
        fade: u[47], shutter: u[40], ratio: u[34], outputMode: u32[50], fogOnGlass: surface.fog, drops: surface.count,
      };
    },

    async pipelines(eng) {
      empty = eng.device.createBindGroupLayout({ entries: [] });
      const out: Slot = 'out:rgba16float';
      const defs = { FINE, WIDE, PASSING };
      const add: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
      const over: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
      const sunSlots: Slot[] = ['uniform', 'read', 'write', 'depth'];
      const tileSlots: Slot[] = ['uniform', 'raw', 'write', 'write', 'write', 'write'];
      const blurSlots: Slot[] = ['uniform', 'tex', 'raw', 'read', 'read', out];
      const quadSlots: Slot[] = ['uniform', 'read', 'tex', 'tex'];
      const tile = (entry: string) => Compute.create(eng, 'blur tiles', 'render/post/blur_tiles.wgsl', tileSlots, { entry });
      const blur = (label: string, entry: string) => Compute.create(eng, label, 'render/post/blur.wgsl', blurSlots, { entry, defines: defs });
      const bloom = (entry: string) => Compute.create(eng, 'bloom', 'render/post/bloom.wgsl', ['uniform', 'tex', 'tex', out], { entry });
      const setupSlots: Slot[] = ['uniform', 'read', 'tex', 'raw', 'raw'];
      const setup = (writeMask: number) => ({ targets: [{ format: 'rgba16float' as const }, { format: 'rgba16float' as const, writeMask }] });
      const [gather, scatter, reset, classify] = await Promise.all([
        Promise.all([tile('gather'), tile('scatter'), tile('reset'), tile('classify')]),
        Compute.create(eng, 'prep', 'render/post/prep.wgsl', ['uniform', 'read', 'depth', 'raw', 'raw', 'raw', out, out, 'out:r16float', 'raw', 'raw']).then((x) => (prep = x)),
        rasterPass(eng, 'encode', 'render/post/encode.wgsl', ['uniform', 'read', 'raw', 'raw'], 'rgba16float'),
        rasterPass(eng, 'upscale', 'render/post/upscale.wgsl', ['uniform', 'read', 'raw', 'raw', 'tex'], 'rgba16float'),
        rasterPass(eng, 'blur setup', 'render/post/blur_setup.wgsl', setupSlots, 'rgba16float', setup(GPUColorWrite.ALL)),
        rasterPass(eng, 'blur setup hold', 'render/post/blur_setup.wgsl', setupSlots, 'rgba16float', setup(0)),
        Promise.all([blur('blur fine', 'fineCopy'), blur('blur fine', 'finePlain'), blur('blur fine', 'fineLayered')]).then((x) => (fine = x)),
        Promise.all([blur('blur wide', 'wideClear'), blur('blur wide', 'widePlain'), blur('blur wide', 'wideLayered')]).then((x) => (wide = x)),
        bloom('first').then((x) => (first = x)),
        bloom('down').then((x) => (down = x)),
        bloom('up').then((x) => (up = x)),
        Compute.create(eng, 'exposure', 'render/post/exposure.wgsl', ['uniform', 'read', 'write', 'write', 'raw', 'tex'], { entry: 'histogram' }).then((x) => (histogram = x)),
        Compute.create(eng, 'exposure', 'render/post/exposure.wgsl', ['uniform', 'read', 'write', 'write', 'raw', 'tex'], { entry: 'adapt' }).then((x) => (adapt = x)),
        // The sun needs the light functions of the sky and lighting modules. The picture must survive if they are broken.
        Compute.create(eng, 'sun', 'render/post/sun.wgsl', sunSlots, { defines: { LIT: true }, lit: true })
          .catch((e) => {
            console.warn('[post] sun light functions do not compile, using a constant sun:', e);
            return Compute.create(eng, 'sun', 'render/post/sun.wgsl', sunSlots, { defines: { LIT: false } });
          })
          .then((x) => (sun = x)),
        Compute.create(eng, 'grade', 'render/post/grade.wgsl', ['uniform', 'out3:rgba16float', 'read'], { defines: { LUT: LUT_SIZE } }).then((x) => (bake = x)),
        rasterPass(eng, 'glare', 'render/post/glare.wgsl', quadSlots, 'rgba16float', { fs: 'base' }),
        rasterPass(eng, 'quads', 'render/post/glare.wgsl', quadSlots, 'rgba16float', { vs: 'vsQuad', fs: 'fsQuad', blend: add, strip: true }),
        rasterPass(eng, 'fog', 'render/post/lens.wgsl', ['uniform', 'read'], 'rgba16float', { fs: 'fog' }),
        rasterPass(eng, 'drops', 'render/post/lens.wgsl', ['uniform', 'read'], 'rgba16float', { vs: 'vsDrop', fs: 'fsDrop', blend: over, strip: true }),
        finalPass(eng, (output = pickOutput())),
        debugMode ? rasterPass(eng, 'debug', 'render/post/debug.wgsl', ['uniform', 'read', 'tex', 'raw', 'raw', 'tex', 'tex', 'tex', 'read', 'read', 'raw'], navigator.gpu.getPreferredCanvasFormat()) : null,
      ]).then(([tiles]) => tiles);
      tileSteps = { gather, scatter, reset, classify };
    },

    async init(eng) {
      configure(eng);
      // The picture keeps its old format until the pipeline for another is ready. One change after the other: displays can flip back meanwhile.
      let done = Promise.resolve();
      const reconfigure = () => (done = done.catch(() => {}).then(async () => {
        const next = pickOutput();
        if (next === output) return;
        await finalPass(eng, next);
        output = next;
        configure(eng);
      }));
      matchMedia('(dynamic-range: high)').addEventListener('change', reconfigure);
      matchMedia('(color-gamut: p3)').addEventListener('change', reconfigure);
      void reconfigure();

      uniform = eng.buffer('post uniform', u.byteLength, GPUBufferUsage.UNIFORM);
      const start = new Float32Array(EXPOSURE_BYTES / 4);
      start[0] = start[1] = 0.05;
      exposure = [0, 1].map((i) => eng.buffer(`post exposure ${i}`, start, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
      bins = eng.buffer('post histogram', 512, GPUBufferUsage.STORAGE);
      lookBuf = eng.buffer('post look', lookData(params, false), GPUBufferUsage.STORAGE);
      dropBuf = eng.buffer('post drops', MAX_DROPS * DROP_FLOATS * 4, GPUBufferUsage.STORAGE);
      table = eng.texture('post grade', [LUT_SIZE, LUT_SIZE, LUT_SIZE], 'rgba16float', 0, { dimension: '3d' });

      star = eng.texture('post star', [BURST_SIZE, BURST_SIZE], 'rgba16float', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
      const worker = new Worker(new URL('./starburst.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = (e: MessageEvent<Uint16Array<ArrayBuffer>>) => {
        void inTurn(eng.device, () => eng.queue.writeTexture({ texture: star }, e.data, { bytesPerRow: BURST_SIZE * 8 }, [BURST_SIZE, BURST_SIZE]));
        worker.terminate();
      };
      const objects = query.get('posttest');
      if (objects) test = await createTestScene(eng, objects.split(','));
    },

    resize(eng) {
      size?.destroy();
      const key = eng.displaySize.join('x');
      if (key !== displayKey) {
        makeHistory(eng);
        displayKey = key;
      }
      size = createSized(eng);
      bound = bindAll(eng, size);
    },

    update(eng, f) {
      if (!size) return;
      const { state, view } = f;
      const cam = state.camera;
      const moved = v3.length(v3.sub(view.pos, prev.pos));
      // Nothing in the game covers 30 m in one frame: a jump that nobody announced is a cut, too.
      const cut = cam.cut || !prev.valid || moved > 30;
      const turned = 1 - Math.abs(view.quat.reduce((s, q, i) => s + q * prev.quat[i], 0));
      const frozen = f.dt < 1e-5 || state.paused;
      // A paused picture keeps the streaks of its last moment, as long as nobody moves the camera.
      hold = frozen && !cut && moved < 1e-4 && turned < 1e-9;
      exposed = exposureTime(state);
      // Only a camera that flies itself shivers in the wind. One that stands still is perfectly steady.
      const flying = smoothstep(4, 65, v3.length(cam.vel));
      const shake = flying * (0.55 + 0.45 * state.turbulence) + cam.shake * 1.6 * Math.min(1, flying * 6);
      // Slow motion is a high-speed recording: vibration, exposure changes and shutter all belong to the time of the scene.
      const pace = clamp(state.timeScale, 0.05, 1);
      if (!frozen) sceneTime += f.dt * pace;
      lens.update({
        fovY: view.fovY, aspect: view.aspect, lambda: params.distortion, margin: params.margin, quat: view.quat, dt: f.dt, time: sceneTime,
        readout: params.readout * params.vibrate, shiver: params.shiver * shake * params.vibrate, exposure: exposed, pace, cut,
      });
      setCurrentLens(lens.now);

      if (!params.glass) surface.clear();
      else if (!frozen || cut) {
        const args = [state, frozen ? 0 : f.dt, view.aspect, Math.tan(view.fovY / 2), view.right, view.up, view.fwd, exposed, postInputs.spray] as const;
        if (cut) surface.cut(...args);
        surface.update(...args);
      }

      // On a cut there is no last frame. The camera's own velocity gives a first streak instead of one suspiciously sharp frame.
      const rescaled = f.cut && !cut;
      if (cut) {
        prev.pos = v3.addScaled(view.pos, cam.vel, -f.dt * state.timeScale);
        prev.viewProj.set(view.viewProj);
        prev.fwd = [...view.fwd];
      }
      const [dw, dh] = eng.displaySize;
      const [rw, rh] = eng.renderSize;
      const s = size;
      u.set(prev.viewProj, 0);
      u.set([...v3.sub(view.pos, prev.pos), lens.now.lambda], 16);
      u.set([...prev.fwd, lens.prev.lambda], 20);
      u.set([...lens.now.srcT, ...lens.now.outS, ...lens.prev.srcT, ...lens.prev.outS], 24);
      const ratio = (dh / rh) * (lens.now.srcT[1] / lens.now.outS[1]);
      u.set([...prev.size, ratio, cut ? 0 : 1], 32);
      u.set([s.mw, s.mh, 1 / s.mw, 1 / s.mh], 36);
      const shutter = f.dt > 1e-5 ? (exposed * params.blur) / f.dt : 0;
      u.set([shutter, s.mw * 0.2, hold ? 1 : 0, rescaled || cut ? 1 : 0], 40);
      u.set([params.frames, frozen || reference ? 0 : f.dt * Math.max(pace, 0.25), state.time, fade(state, frozen ? 0 : f.dt)], 44);
      u32.set([params.taa ? 0 : 1, debugMode, output === 'sdr' ? 0 : output === 'p3' ? 1 : 2, tick], 48);
      u.set([params.exposureMid, params.exposureShare, params.highlightWeight, params.highlight], 52);
      // Bursting out of a cloud catches the camera out for a moment.
      if (cut) cloudMemory = state.inCloud;
      else if (!frozen) cloudMemory = Math.max(state.inCloud, cloudMemory - f.dt / 0.8);
      u.set([params.highlightOver, params.exposureMax, params.exposureBias, saturate((cloudMemory - state.inCloud) * 2)], 56);
      u.set([surface.fog, view.aspect, surface.active ? 1 : 0, 0], 68);
      u.set([params.sharpen, params.aberration * (dw / 3456), params.vignette, params.grain], 72);
      u.set([params.bloom, 0, 0, 0, params.kernel, params.box, params.flicker, params.forget], 76);
      const toSun = sunDirection(state.sunAzimuth, state.sunElevation);
      const local = quat.rotate(quat.conjugate(view.quat), toSun);
      u.set([...local, params.bloom, params.veil, params.star, params.ghosts, params.starSize], 84);
      u.set(lens.now.rows, 100);
      u.set(lens.prev.rows, 172);
      eng.queue.writeBuffer(uniform, 0, u);
      if (surface.count) eng.queue.writeBuffer(dropBuf, 0, surface.data, 0, surface.count * DROP_FLOATS);

      prev.size = eng.renderSize;
      prev.pos = [...view.pos];
      prev.quat = [...view.quat];
      prev.fwd = [...view.fwd];
      prev.viewProj.set(view.viewProj);
      prev.valid = true;
    },

    gbuffer(eng, f, pass) {
      test?.gbuffer(eng, f, pass);
    },

    shade(eng, f) {
      if (!bound) return;
      prep.run(f, bound.perFrame[tick & 1].prep, groups(eng.renderSize[0]), groups(eng.renderSize[1]));
    },

    post(eng, f) {
      if (!size || !bound) return;
      const s = size;
      const all = bound;
      const g = all.perFrame[tick & 1];
      const enc = f.encoder;

      const look = output + Object.keys(lookDefaults).map((k) => params[k as keyof Look]);
      if (look !== bakedFor) {
        bakedFor = look;
        eng.queue.writeBuffer(lookBuf, 0, lookData(params, output === 'hdr'));
        bake.run(f, bake.bind(uniform, table.createView(), lookBuf), groups(LUT_SIZE, 4), groups(LUT_SIZE, 4), groups(LUT_SIZE, 4));
      }

      const draw = (label: string, targets: (GPUTexture | GPUTextureView)[], body: (p: GPURenderPassEncoder) => void, loadOp: GPULoadOp = 'clear') => {
        const p = enc.beginRenderPass({
          label, timestampWrites: eng.profiler.pass(label),
          colorAttachments: targets.map((t) => ({ view: t instanceof GPUTexture ? t.createView() : t, loadOp, storeOp: 'store', clearValue: [0, 0, 0, 0] })),
        });
        p.setBindGroup(0, eng.bind.frame);
        body(p);
        p.end();
      };
      const quad = (p: GPURenderPassEncoder, name: string, group: GPUBindGroup, vertices = 3, instances = 1) => {
        p.setPipeline(raster[name].pipeline);
        p.setBindGroup(2, group);
        p.draw(vertices, instances);
      };
      if (reference) {
        const bind = reference.pass.bind(uniform, exposure[1 - (tick & 1)], eng.targets.hdr.createView(), reference.sums, history[tick & 1].createView());
        reference.pass.run(f, bind, groups(eng.displaySize[0]), groups(eng.displaySize[1]));
      } else {
        draw('encode', [s.encoded], (p) => {
          p.setViewport(0, 0, ...eng.renderSize, 0, 1);
          quad(p, 'encode', g.encode);
        });
        draw('upscale', [history[tick & 1]], (p) => quad(p, 'upscale', g.upscale));
      }
      // While time stands still last frame's streaks stay.
      draw('blur setup', [s.color, s.streak], (p) => quad(p, hold ? 'blur setup hold' : 'blur setup', g.setup), hold ? 'load' : 'clear');

      if (!hold) {
        const p = enc.beginComputePass({ label: 'blur tiles', timestampWrites: eng.profiler.pass('blur tiles') });
        tileSteps.gather.use(p, all.tiles);
        p.dispatchWorkgroups(s.tx, s.ty);
        tileSteps.scatter.use(p, all.tiles);
        p.dispatchWorkgroups(groups(s.tx), groups(s.ty));
        tileSteps.reset.use(p, all.tiles);
        p.dispatchWorkgroups(1);
        tileSteps.classify.use(p, all.tiles);
        p.dispatchWorkgroups(groups(s.tx), groups(s.ty));
        p.end();
      }
      for (const [stage, bind] of [[fine, all.fine], [wide, all.wide]] as const) {
        const p = enc.beginComputePass({ label: stage[0].name, timestampWrites: eng.profiler.pass(stage[0].name) });
        stage.forEach((c, i) => {
          c.use(p, bind);
          p.dispatchWorkgroupsIndirect(s.args, i * 16);
        });
        p.end();
      }

      {
        const p = enc.beginComputePass({ label: 'bloom', timestampWrites: eng.profiler.pass('bloom') });
        first.use(p, all.first);
        p.dispatchWorkgroups(groups(s.bw), groups(s.bh));
        for (let i = 1; i < s.levels; i++) {
          down.use(p, all.down[i - 1]);
          p.dispatchWorkgroups(groups(Math.max(1, s.bw >> i)), groups(Math.max(1, s.bh >> i)));
        }
        for (let i = s.levels - 2; i >= 0; i--) {
          up.use(p, all.up[i]);
          p.dispatchWorkgroups(groups(Math.max(1, s.bw >> i)), groups(Math.max(1, s.bh >> i)));
        }
        p.end();
      }
      {
        const p = enc.beginComputePass({ label: 'exposure', timestampWrites: eng.profiler.pass('exposure') });
        const m = Math.min(2, s.levels - 1);
        histogram.use(p, g.histogram);
        p.dispatchWorkgroups(groups(Math.max(1, s.bw >> m)), groups(Math.max(1, s.bh >> m)));
        adapt.use(p, g.histogram);
        p.dispatchWorkgroups(1);
        sun.use(p, g.sun);
        p.dispatchWorkgroups(1);
        p.end();
      }

      if (surface.active) {
        draw('glass', [s.glass], (p) => {
          if (surface.fog > 0.004) quad(p, 'fog', all.fog);
          if (surface.count) quad(p, 'drops', all.drops, 4, surface.count);
        });
      }
      draw('glare', [s.glare], (p) => {
        quad(p, 'glare', g.glare);
        quad(p, 'quads', g.quads, 4, 12);
      });
      draw('final', [eng.canvasView()], (p) => {
        if (g.debug && output !== 'hdr') quad(p, 'debug', g.debug);
        else quad(p, 'final', g.final);
      });
      tick++;
    },
  };
}
