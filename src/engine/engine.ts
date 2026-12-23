import type { GameState, Quat, Vec3 } from '../game/state';
import { sunDirection } from '../game/state';
import { inTurn } from './assets/gpu';
import { halton, m4, quat, v3, type Mat4 } from './math';
import { Profiler } from './profiler';
import { createShader, type Defines } from './wgsl';
import type { World } from './world';

/** Formats of the G-buffer, in attachment order. Keep in sync with shaders/gbuffer.wgsl. */
export const GBUFFER_FORMATS = ['rgba8unorm-srgb', 'rg16snorm', 'rgba8unorm', 'rg16float'] as const satisfies readonly GPUTextureFormat[];
export const DEPTH_FORMAT = 'depth32float' as const;
export const HDR_FORMAT = 'rgba16float' as const;
export const SHADOW_FORMAT = 'depth32float' as const;
export const SHADOW_SIZE = 2048;
export const CASCADES = 4;

/** Depth state for opaque geometry in the G-buffer pass and in shadow passes (reverse-Z). */
export const OPAQUE_DEPTH: GPUDepthStencilState = { format: DEPTH_FORMAT, depthCompare: 'greater', depthWriteEnabled: true };
/** Depth state for blended geometry in the transparent pass. */
export const TRANSPARENT_DEPTH: GPUDepthStencilState = { format: DEPTH_FORMAT, depthCompare: 'greater', depthWriteEnabled: false };

const PHASES = ['loading', 'title', 'countdown', 'exit', 'flight', 'deploy', 'canopy', 'landed', 'crashed'];

export interface ViewInfo {
  pos: Vec3;
  quat: Quat;
  right: Vec3;
  up: Vec3;
  fwd: Vec3;
  fovY: number;
  aspect: number;
  near: number;
  /** World to camera, rotation only. */
  view: Mat4;
  /** Camera-relative to clip, without jitter. */
  viewProj: Mat4;
  /** Left, right, bottom, top, near planes in camera-relative space: xyz normal pointing inside, w offset. */
  planes: Float32Array<ArrayBuffer>;
}

export interface FrameInfo {
  encoder: GPUCommandEncoder;
  state: GameState;
  /** Real seconds since the last frame, clamped. */
  dt: number;
  index: number;
  view: ViewInfo;
  /** True when history buffers must be dropped (camera cut, resize). */
  cut: boolean;
  /** Behind the loading screen, where only update and prepare run: do as much of the pending work as the GPU takes. */
  warm: boolean;
}

/**
 * One piece of the renderer. Hooks run in this order each frame, modules in registration order inside each hook:
 * update, prepare, shadow (per cascade), gbuffer, shade, transparent, post.
 */
export interface Module {
  readonly name: string;
  /** Pieces of work left until the ground around the current camera looks as it should. The loading screen waits for them. */
  readonly pending?: number;
  /**
   * Create the bind group layouts (before the first await) and all pipelines. Runs as soon as the device exists, long before the
   * world is loaded. Small manifests may be fetched for constants.
   */
  pipelines?(eng: Engine): Promise<void> | void;
  /**
   * Load files and create static resources. The world is still loading: await `eng.loaded` before you read `eng.world`, and `compiled`
   * before you use a pipeline of your own.
   */
  init?(eng: Engine, compiled: Promise<void>): Promise<void> | void;
  /** For a module that joins before it has everything a flight shows: resolves when the rest is there, or has failed. Set in init(). */
  flight?: Promise<void>;
  /** (Re)create resolution-dependent resources. Called once after init and on every size change. */
  resize?(eng: Engine): void;
  /** CPU work and buffer writes. */
  update?(eng: Engine, f: FrameInfo): void;
  /** Compute before rasterisation: culling, simulation, look-up tables. */
  prepare?(eng: Engine, f: FrameInfo): void;
  /** Draw depth into sun shadow cascade `cascade`. Group 0 (frame) and group 1 (shaders/shadowpass.wgsl) are bound. */
  shadow?(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder, cascade: number): void;
  /** Draw opaque geometry into the G-buffer. Group 0 is bound. */
  gbuffer?(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder): void;
  /** Screen-space work and lighting on eng.targets.hdr. Encode your own passes. */
  shade?(eng: Engine, f: FrameInfo): void;
  /** Blended geometry onto the lit image. Depth is attached read-only and may be sampled. Groups 0 and 1 are bound. */
  transparent?(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder): void;
  /** Turn eng.targets.hdr into the final image. Encode your own passes, the last one into eng.canvasView(). */
  post?(eng: Engine, f: FrameInfo): void;
}

export interface Targets {
  albedo: GPUTexture;
  normal: GPUTexture;
  material: GPUTexture;
  velocity: GPUTexture;
  depth: GPUTexture;
  hdr: GPUTexture;
  /** Distance of the farthest pixel in every block of 16 x 16 along the view axis, 1e6 for the sky, 0 where nobody has written it. */
  farthest: GPUTexture;
}

/** Textures and buffers of bind group 1. Owners replace them with eng.setShared(). */
export interface Shared {
  shadowCascades: GPUTextureView;
  terrainShadowL1: GPUTextureView;
  terrainShadowL2: GPUTextureView;
  transmittanceLut: GPUTextureView;
  multiScatterLut: GPUTextureView;
  skyViewLut: GPUTextureView;
  aerialLut: GPUTextureView;
  cloudShadow: GPUTextureView;
  skySH: GPUBuffer;
  horizon: GPUTextureView;
  bounce: GPUTextureView;
}

export interface Cascade {
  enabled: boolean;
  /** Camera-relative (this frame's camera) to reverse-Z shadow clip space. */
  viewProj: Mat4;
  /** View distance where the cascade ends, metres. */
  split: number;
  /** Metres per shadow texel. */
  texel: number;
  /** Frustum planes for CPU culling, same layout as ViewInfo.planes but with 6 planes. */
  planes: Float32Array<ArrayBuffer>;
}

const FRAME_BYTES = 928;
const LIGHT_BYTES = 496;
const V = GPUShaderStage.VERTEX;
const F = GPUShaderStage.FRAGMENT;
const C = GPUShaderStage.COMPUTE;

export class Engine {
  readonly queue: GPUQueue;
  readonly profiler: Profiler;
  /** Those that are ready, in the order in which they were added. */
  readonly modules: Module[] = [];
  readonly layouts: { frame: GPUBindGroupLayout; light: GPUBindGroupLayout; shadowPass: GPUBindGroupLayout };
  readonly bind = {} as { frame: GPUBindGroup; light: GPUBindGroup; shadowPass: GPUBindGroup[] };
  readonly shared = {} as Shared;
  readonly cascades: Cascade[];
  /** The depth array the engine renders cascades into. */
  readonly shadowMap: GPUTexture;
  /** Free slots of the light uniform for the lighting (4 floats) and sky (48 floats) owners. Uploaded every frame. */
  readonly shadowParams = new Float32Array(4);
  readonly skyParams = new Float32Array(48);
  /** klux at the top of the atmosphere. */
  readonly sunIlluminance: Vec3 = [128, 122, 114];

  targets!: Targets;
  world!: World;
  displaySize: [number, number] = [0, 0];
  renderSize: [number, number] = [0, 0];
  renderScale = 1;
  /** Render scale the targets were made for: the largest that setScale() can choose. */
  maxScale = 1;
  near = 0.1;
  canvasFormat: GPUTextureFormat = 'bgra8unorm';
  cpuMs = 0;

  private context: GPUCanvasContext;
  private frameBuf: GPUBuffer;
  private lightBuf: GPUBuffer;
  private shadowBuf: GPUBuffer;
  private samplers: GPUSampler[];
  private blueNoise: GPUTexture;
  /** Resolves when it is filled. */
  private noise: Promise<void>;
  private lightDirty = true;
  private resized = true;
  private index = 0;
  private currentView?: GPUTextureView;
  private view: ViewInfo = {
    pos: [0, 0, 0], quat: [0, 0, 0, 1], right: [1, 0, 0], up: [0, 1, 0], fwd: [0, 0, -1],
    fovY: 1, aspect: 1, near: 0.1, view: m4.create(), viewProj: m4.create(), planes: new Float32Array(20),
  };
  private prevPos: Vec3 = [0, 0, 0];
  private prevViewProj = m4.create();
  private prevJitter: [number, number] = [0, 0];
  private f32 = new Float32Array(FRAME_BYTES / 4);
  private u32 = new Uint32Array(this.f32.buffer);

  constructor(readonly device: GPUDevice, readonly canvas: HTMLCanvasElement) {
    this.queue = device.queue;
    this.profiler = new Profiler(device);
    this.blueNoise = this.texture('blue noise', [128, 128], 'rgba8unorm', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT);
    this.noise = this.loadBlueNoise();
    this.context = canvas.getContext('webgpu') as GPUCanvasContext;
    this.configureCanvas({ format: navigator.gpu.getPreferredCanvasFormat() });

    const uni = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.frameBuf = device.createBuffer({ label: 'frame', size: FRAME_BYTES, usage: uni });
    this.lightBuf = device.createBuffer({ label: 'light', size: LIGHT_BYTES, usage: uni });
    this.shadowBuf = device.createBuffer({ label: 'shadow passes', size: 256 * CASCADES, usage: uni });

    const lin: GPUSamplerDescriptor = { magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' };
    this.samplers = [
      device.createSampler({ ...lin }),
      device.createSampler({ ...lin, addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat', maxAnisotropy: 8 }),
      device.createSampler({ ...lin, maxAnisotropy: 8 }),
      device.createSampler({}),
      device.createSampler({ magFilter: 'linear', minFilter: 'linear', compare: 'greater-equal' }),
    ];

    const tex = (binding: number, sampleType: GPUTextureSampleType = 'float', viewDimension: GPUTextureViewDimension = '2d') =>
      ({ binding, visibility: V | F | C, texture: { sampleType, viewDimension } }) satisfies GPUBindGroupLayoutEntry;
    this.layouts = {
      frame: device.createBindGroupLayout({
        label: 'frame',
        entries: [
          { binding: 0, visibility: V | F | C, buffer: {} },
          ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: V | F | C, sampler: {} })),
          { binding: 5, visibility: V | F | C, sampler: { type: 'comparison' as const } },
          tex(6),
          ...[7, 8, 9, 10].map((b) => tex(b, 'unfilterable-float')), // r16unorm heights: textureLoad only
          ...[11, 12, 13, 14].map((b) => tex(b)),
          ...[15, 16, 17, 18].map((b) => tex(b, 'uint')),
        ],
      }),
      light: device.createBindGroupLayout({
        label: 'light',
        entries: [
          { binding: 0, visibility: V | F | C, buffer: {} },
          tex(1, 'depth', '2d-array'),
          tex(2, 'unfilterable-float'), tex(3, 'unfilterable-float'), tex(4), tex(5), tex(6),
          tex(7, 'float', '3d'),
          tex(8),
          { binding: 9, visibility: V | F | C, buffer: { type: 'read-only-storage' } },
          tex(11), tex(12),
        ],
      }),
      shadowPass: device.createBindGroupLayout({ label: 'shadowPass', entries: [{ binding: 0, visibility: V | F | C, buffer: {} }] }),
    };
    this.bind.shadowPass = Array.from({ length: CASCADES }, (_, i) =>
      device.createBindGroup({
        layout: this.layouts.shadowPass,
        entries: [{ binding: 0, resource: { buffer: this.shadowBuf, offset: 256 * i, size: 96 } }],
      }),
    );
    this.cascades = Array.from({ length: CASCADES }, () => ({
      enabled: false, viewProj: m4.create(), split: 0, texel: 1, planes: new Float32Array(24),
    }));
    this.shadowMap = device.createTexture({
      label: 'shadow cascades', size: [SHADOW_SIZE, SHADOW_SIZE, CASCADES], format: SHADOW_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.createSharedDefaults();
  }

  // Setup --------------------------------------------------------------------------------------------------------------

  configureCanvas(cfg: Omit<GPUCanvasConfiguration, 'device'>) {
    this.canvasFormat = cfg.format;
    this.context.configure({ device: this.device, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC, ...cfg });
  }

  shader(path: string, defines?: Defines) {
    return createShader(this.device, path, defines);
  }

  pipelineLayout(...groups: GPUBindGroupLayout[]) {
    return this.device.createPipelineLayout({ bindGroupLayouts: groups });
  }

  texture(label: string, size: [number, number, number?], format: GPUTextureFormat, usage = 0, extra: Partial<GPUTextureDescriptor> = {}) {
    return this.device.createTexture({
      label, size: size as number[], format,
      usage: usage || GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      ...extra,
    });
  }

  buffer(label: string, data: ArrayBufferView | number, usage: GPUBufferUsageFlags) {
    const size = typeof data === 'number' ? data : data.byteLength;
    const b = this.device.createBuffer({ label, size: Math.ceil(size / 4) * 4, usage: usage | GPUBufferUsage.COPY_DST });
    if (typeof data !== 'number') this.queue.writeBuffer(b, 0, data as ArrayBufferView<ArrayBuffer>);
    return b;
  }

  setShared<K extends keyof Shared>(key: K, value: Shared[K]) {
    this.shared[key] = value;
    this.lightDirty = true;
  }

  private added: Module[] = [];
  /** One that comes after init() starts at once. */
  add(m: Module) {
    this.added.push(m);
    if (!this.world) return;
    this.compile();
    void this.start(m);
  }

  /** A module by name, also while it is still starting. Undefined when it is switched off. */
  module(name: string): Module | undefined {
    return this.added.find((m) => m.name === name);
  }

  private compiling = new Map<Module, Promise<void>>();
  /** Starts the pipelines of all modules that have not been asked yet. init() does it, too. */
  compile() {
    for (const m of this.added) {
      if (this.compiling.has(m)) continue;
      const compiled = (async () => m.pipelines?.(this))();
      compiled.catch(() => {}); // reported by init()
      this.compiling.set(m, compiled);
    }
  }

  /** Resolves when the files of the world are there. The frame uniform then holds the levels, and nothing else before the first frame. */
  loaded!: Promise<void>;
  /**
   * Initialises the modules while the world is still loading. Each joins the frame as soon as both are ready, one that fails is dropped with
   * an error. Returns a promise per module, by name.
   */
  init(world: World, loaded: Promise<void> = Promise.resolve()): Map<string, Promise<void>> {
    this.world = world;
    this.buildFrameGroup(); // still without the rasters
    this.loaded = Promise.all([this.noise, loaded]).then(() => {
      this.buildFrameGroup();
      // For what modules compute from the rasters before the first frame.
      this.world.writeLevels(this.f32, 144);
      this.queue.writeBuffer(this.frameBuf, 144 * 4, this.f32, 144, 32);
    });
    this.compile();
    return new Map(this.added.map((m) => [m.name, this.start(m)]));
  }

  private async start(m: Module) {
    try {
      const compiled = this.compiling.get(m)!;
      await Promise.all([m.init?.(this, compiled), compiled, this.loaded]);
      if (this.targets) m.resize?.(this);
    } catch (e) {
      console.error(`[module ${m.name}] init failed:`, e);
      return;
    }
    const after = this.added.slice(this.added.indexOf(m) + 1);
    const at = this.modules.findIndex((x) => after.includes(x));
    this.modules.splice(at < 0 ? this.modules.length : at, 0, m);
    performance.mark(m.name);
  }

  /** See Module.pending. */
  get pending() {
    let n = 0;
    for (const m of this.modules) n += m.pending ?? 0;
    return n;
  }

  /** Rebuild after world textures were replaced (for example when a finer level finished loading). */
  buildFrameGroup() {
    const w = this.world;
    this.bind.frame = this.device.createBindGroup({
      label: 'frame', layout: this.layouts.frame,
      entries: [
        { binding: 0, resource: { buffer: this.frameBuf } },
        ...this.samplers.map((s, i) => ({ binding: 1 + i, resource: s })),
        { binding: 6, resource: this.blueNoise.createView() },
        ...w.height.map((t, i) => ({ binding: 7 + i, resource: t.createView() })),
        ...w.color.map((t, i) => ({ binding: 11 + i, resource: t.createView() })),
        ...w.surf.map((t, i) => ({ binding: 15 + i, resource: t.createView() })),
      ],
    });
  }

  /**
   * Changes the render scale between two frames. Free of charge: the picture then fills only the upper left part of the targets, and
   * every history survives. Shaders must take the size of the picture from frame.renderSize, never from textureDimensions().
   */
  setScale(scale: number) {
    this.renderScale = Math.min(scale, this.maxScale);
    this.renderSize = this.displaySize.map((n) => Math.max(16, Math.round(n * this.renderScale))) as [number, number];
  }

  /** New targets for this display size and for render scales up to `scale`. */
  resize(displayW: number, displayH: number, scale = this.maxScale) {
    const dw = Math.max(16, Math.round(displayW));
    const dh = Math.max(16, Math.round(displayH));
    const rw = Math.max(16, Math.round(dw * scale));
    const rh = Math.max(16, Math.round(dh * scale));
    if (this.targets && dw === this.displaySize[0] && dh === this.displaySize[1] && scale === this.maxScale) return;
    this.displaySize = [dw, dh];
    this.renderSize = [rw, rh];
    this.renderScale = this.maxScale = scale;
    this.canvas.width = dw;
    this.canvas.height = dh;
    if (this.targets) for (const t of Object.values(this.targets)) (t as GPUTexture).destroy();
    const rt = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    const mk = (label: string, format: GPUTextureFormat, usage = rt) => this.texture(label, [rw, rh], format, usage);
    this.targets = {
      albedo: mk('gAlbedo', GBUFFER_FORMATS[0]),
      normal: mk('gNormal', GBUFFER_FORMATS[1]),
      material: mk('gMaterial', GBUFFER_FORMATS[2]),
      velocity: mk('gVelocity', GBUFFER_FORMATS[3]),
      depth: mk('depth', DEPTH_FORMAT),
      hdr: mk('hdr', HDR_FORMAT, rt | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST),
      farthest: this.texture('farthest', [Math.ceil(rw / 16), Math.ceil(rh / 16)], 'r32float'),
    };
    this.resized = true;
    for (const m of this.modules) this.guard(m, 'resize', () => m.resize?.(this));
  }

  canvasView() {
    return (this.currentView ??= this.context.getCurrentTexture().createView());
  }

  // Frame --------------------------------------------------------------------------------------------------------------

  /** Draws a frame, or with `warm` only does the work that lies before the drawing. */
  render(state: GameState, warm = false) {
    const t0 = performance.now();
    this.currentView = undefined;
    const encoder = this.device.createCommandEncoder({ label: 'frame' });
    const cut = state.camera.cut || this.resized;
    this.resized = false;
    this.updateView(state, cut);
    const f: FrameInfo = { encoder, state, dt: Math.min(state.dt, 0.1), index: this.index, view: this.view, cut, warm };

    for (const m of this.modules) this.guard(m, 'update', () => m.update?.(this, f));
    this.writeLight();
    if (this.lightDirty) this.buildLightGroup();
    for (const m of this.modules) this.guard(m, 'prepare', () => m.prepare?.(this, f));
    if (!warm) this.draw(f);

    const after = this.profiler.resolve(encoder);
    this.queue.submit([encoder.finish()]);
    after();
    this.index++;
    this.cpuMs = this.cpuMs * 0.9 + (performance.now() - t0) * 0.1;
  }

  private draw(f: FrameInfo) {
    const { encoder } = f;
    this.cascades.forEach((c, i) => {
      if (!c.enabled) return;
      const pass = encoder.beginRenderPass({
        label: `shadow ${i}`, colorAttachments: [], timestampWrites: this.profiler.pass('shadows'),
        depthStencilAttachment: {
          view: this.shadowMap.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }),
          depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store',
        },
      });
      for (const m of this.modules)
        if (m.shadow) {
          pass.setBindGroup(0, this.bind.frame);
          pass.setBindGroup(1, this.bind.shadowPass[i]);
          this.guard(m, 'shadow', () => m.shadow!(this, f, pass, i));
        }
      pass.end();
    });

    const t = this.targets;
    const color = (tex: GPUTexture): GPURenderPassColorAttachment => ({ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] });
    const gp = encoder.beginRenderPass({
      label: 'gbuffer', timestampWrites: this.profiler.pass('gbuffer'),
      colorAttachments: [color(t.albedo), color(t.normal), color(t.material), color(t.velocity)],
      depthStencilAttachment: { view: t.depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    gp.setViewport(0, 0, ...this.renderSize, 0, 1);
    for (const m of this.modules)
      if (m.gbuffer) {
        gp.setBindGroup(0, this.bind.frame);
        this.guard(m, 'gbuffer', () => m.gbuffer!(this, f, gp));
      }
    gp.end();

    for (const m of this.modules) this.guard(m, 'shade', () => m.shade?.(this, f));

    if (this.modules.some((m) => m.transparent)) {
      const tp = encoder.beginRenderPass({
        label: 'transparent', timestampWrites: this.profiler.pass('transparent'),
        colorAttachments: [{ view: t.hdr.createView(), loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: t.depth.createView(), depthReadOnly: true },
      });
      tp.setViewport(0, 0, ...this.renderSize, 0, 1);
      for (const m of this.modules)
        if (m.transparent) {
          tp.setBindGroup(0, this.bind.frame);
          tp.setBindGroup(1, this.bind.light);
          this.guard(m, 'transparent', () => m.transparent!(this, f, tp));
        }
      tp.end();
    }

    for (const m of this.modules) this.guard(m, 'post', () => m.post?.(this, f));
  }

  // Internals ----------------------------------------------------------------------------------------------------------

  private failed = new Set<string>();
  /** A throwing hook is reported once and must not take the frame down. */
  private guard(m: Module, hook: string, fn: () => void) {
    try {
      fn();
    } catch (e) {
      const key = `${m.name}.${hook}`;
      if (!this.failed.has(key)) {
        this.failed.add(key);
        console.error(`[module ${key}]`, e);
      }
    }
  }

  private updateView(state: GameState, cut: boolean) {
    const cam = state.camera;
    const [rw, rh] = this.renderSize;
    const [dw, dh] = this.displaySize;
    const v = this.view;
    const prevPos = cut ? cam.pos : this.prevPos;
    v.pos = [...cam.pos];
    v.quat = [...cam.quat];
    v.right = quat.rotate(cam.quat, [1, 0, 0]);
    v.up = quat.rotate(cam.quat, [0, 1, 0]);
    v.fwd = quat.rotate(cam.quat, [0, 0, -1]);
    v.fovY = cam.fovY;
    v.aspect = dw / dh;
    v.near = this.near;

    // Enough jitter phases to cover a display pixel when upscaling.
    const phases = Math.max(8, Math.ceil(8 * (dw / rw) * (dh / rh)));
    const j = (this.index % phases) + 1;
    const jitter: [number, number] = [((halton(j, 2) - 0.5) * 2) / rw, ((halton(j, 3) - 0.5) * 2) / rh];

    m4.viewFromQuat(v.view, cam.quat);
    const proj = m4.create();
    m4.mul(v.viewProj, m4.perspective(proj, v.fovY, v.aspect, v.near), v.view);
    const jittered = m4.create();
    m4.mul(jittered, m4.perspective(proj, v.fovY, v.aspect, v.near, jitter[0], jitter[1]), v.view);
    const inv = m4.invert(m4.create(), jittered);
    extractPlanes(v.planes, v.viewProj, 5);

    const a = this.f32;
    const ty = Math.tan(v.fovY / 2);
    a.set(jittered, 0);
    a.set(v.viewProj, 16);
    a.set(cut ? v.viewProj : this.prevViewProj, 32);
    a.set(inv, 48);
    a.set(v.view, 64);
    a.set([...v.pos, state.time], 80);
    a.set([...v3.sub(v.pos, prevPos), state.dt], 84);
    a.set([...v.right, v.near], 88);
    a.set([...v.up, 0], 92);
    a.set(v.fwd, 96);
    this.u32[99] = this.index;
    a.set([rw, rh, 1 / rw, 1 / rh, dw, dh, 1 / dw, 1 / dh], 100);
    a.set([...jitter, ...(cut ? jitter : this.prevJitter)], 108);
    a.set([ty * v.aspect, ty, (2 * ty) / rh, Math.log2(rw / dw) - 0.5], 112);
    a.set([...sunDirection(state.sunAzimuth, state.sunElevation), 0.00465], 116);
    a.set([...this.sunIlluminance, cut ? 1 : 0], 120);
    a.set([...state.wind, state.timeScale], 124);
    a.set([...v3.sub(state.pos, v.pos), state.airspeed], 128);
    a.set([...state.vel, state.inCloud], 132);
    a.set(state.quat, 136);
    this.u32[140] = PHASES.indexOf(state.phase);
    a.set([cam.shake, state.canopy, state.pressure], 141);
    this.world.writeLevels(a, 144);
    const w = state.weather;
    a.set([w.cloudCover, w.storm, w.cloudBase, w.cloudTop, w.cirrus, w.haze, w.fog, w.precipitation], 176);
    a.set([w.freezingLevel, w.freshSnow, w.snowLine, w.wetness, -Math.sin(w.windFrom), Math.cos(w.windFrom), w.windSpeed, w.gust], 184);
    a.set([...w.lightningPos, w.lightning, ...w.drift, w.precipHere, 0], 192);
    this.world.photo?.write(this.u32, 200);
    this.queue.writeBuffer(this.frameBuf, 0, a);

    this.prevPos = [...v.pos];
    this.prevViewProj.set(v.viewProj);
    this.prevJitter = jitter;
  }

  private writeLight() {
    const a = new Float32Array(LIGHT_BYTES / 4);
    this.cascades.forEach((c, i) => {
      a.set(c.viewProj, i * 16);
      a[64 + i] = c.enabled ? c.split : 0;
      a[68 + i] = c.texel;
      extractPlanes(c.planes, c.viewProj, 6);
      const s = new Float32Array(24);
      s.set(c.viewProj);
      s.set(this.f32.subarray(116, 119), 16);
      s[19] = c.texel;
      s[20] = i;
      this.queue.writeBuffer(this.shadowBuf, 256 * i, s);
    });
    a.set(this.shadowParams, 72);
    a.set(this.skyParams, 76);
    this.queue.writeBuffer(this.lightBuf, 0, a);
  }

  private createSharedDefaults() {
    const one = (label: string, format: GPUTextureFormat, data: ArrayBufferView, bytes: number, dim: GPUTextureDimension = '2d') => {
      const t = this.device.createTexture({ label, size: [1, 1, 1], format, dimension: dim, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.queue.writeTexture({ texture: t }, data as ArrayBufferView<ArrayBuffer>, { bytesPerRow: bytes, rowsPerImage: 1 }, [1, 1, 1]);
      return t.createView();
    };
    const zero = (n: string, dim: GPUTextureDimension = '2d') => one(n, 'rgba16float', new Uint16Array(4), 8, dim);
    const s = this.shared;
    s.shadowCascades = this.shadowMap.createView({ dimension: '2d-array' });
    s.terrainShadowL1 = one('terrainShadowL1 default', 'rg16unorm', new Uint16Array(2), 4);
    s.terrainShadowL2 = one('terrainShadowL2 default', 'rg16unorm', new Uint16Array(2), 4);
    s.transmittanceLut = zero('transmittance default');
    s.multiScatterLut = zero('multiScatter default');
    s.skyViewLut = zero('skyView default');
    s.aerialLut = zero('aerial default', '3d');
    s.cloudShadow = one('cloudShadow default', 'rgba8unorm', new Uint8Array([255, 255, 255, 255]), 4);
    s.skySH = this.buffer('skySH default', new Float32Array(36), GPUBufferUsage.STORAGE);
    s.horizon = one('horizon default', 'rgba8unorm', new Uint8Array([128, 255, 128, 255]), 4);
    s.bounce = zero('bounce default');
  }

  private buildLightGroup() {
    const s = this.shared;
    this.bind.light = this.device.createBindGroup({
      label: 'light', layout: this.layouts.light,
      entries: [
        { binding: 0, resource: { buffer: this.lightBuf } },
        { binding: 1, resource: s.shadowCascades },
        { binding: 2, resource: s.terrainShadowL1 },
        { binding: 3, resource: s.terrainShadowL2 },
        { binding: 4, resource: s.transmittanceLut },
        { binding: 5, resource: s.multiScatterLut },
        { binding: 6, resource: s.skyViewLut },
        { binding: 7, resource: s.aerialLut },
        { binding: 8, resource: s.cloudShadow },
        { binding: 9, resource: { buffer: s.skySH } },
        { binding: 11, resource: s.horizon },
        { binding: 12, resource: s.bounce },
      ],
    });
    this.lightDirty = false;
  }

  /** public/noise/blue128.png when present, white noise until then. */
  private async loadBlueNoise() {
    try {
      const r = await fetch('/noise/blue128.png');
      if (!r.ok || !r.headers.get('content-type')?.startsWith('image')) throw new Error('missing');
      const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      await inTurn(this.device, () => this.queue.copyExternalImageToTexture({ source: bmp }, { texture: this.blueNoise }, [128, 128]));
    } catch {
      const d = new Uint8Array(128 * 128 * 4);
      let s = 12345;
      for (let i = 0; i < d.length; i++) d[i] = (s = (Math.imul(s, 1103515245) + 12345) >>> 0) >>> 24;
      this.queue.writeTexture({ texture: this.blueNoise }, d, { bytesPerRow: 512 }, [128, 128]);
    }
  }
}

/** Gribb-Hartmann planes from a column-major matrix with z in 0..1 (reverse or not). Normals point inside. */
function extractPlanes(out: Float32Array, m: Mat4, count: 5 | 6) {
  const row = (i: number) => [m[i], m[4 + i], m[8 + i], m[12 + i]];
  const [x, y, z, w] = [row(0), row(1), row(2), row(3)];
  const add = (a: number[], b: number[], s: number) => a.map((v, i) => v + s * b[i]);
  // For a reverse-Z infinite projection "near" is w - z >= 0.
  const planes = [add(w, x, 1), add(w, x, -1), add(w, y, 1), add(w, y, -1), add(w, z, -1), z].slice(0, count);
  planes.forEach((p, i) => {
    const l = Math.hypot(p[0], p[1], p[2]) || 1;
    out.set(p.map((v) => v / l), i * 4);
  });
}

/** True when a camera-relative axis-aligned box touches the frustum. */
export function boxVisible(planes: Float32Array, min: Vec3, max: Vec3): boolean {
  for (let i = 0; i < planes.length; i += 4) {
    const x = planes[i] > 0 ? max[0] : min[0];
    const y = planes[i + 1] > 0 ? max[1] : min[1];
    const z = planes[i + 2] > 0 ? max[2] : min[2];
    if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < 0) return false;
  }
  return true;
}
