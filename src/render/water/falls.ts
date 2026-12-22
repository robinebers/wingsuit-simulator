/** Waterfalls: a table of where the water is right now (compute), then body, clumps and mist in the transparent pass. */
import { later } from '../../engine/assets';
import { GBUFFER_FORMATS, HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { smoothstep } from '../../engine/math';
import { FALL_ROWS, FALL_VECS, loadBytes, type Fall, type Hydro } from './hydro';
import { off, type WaterClock } from './index';

/** Keep in sync with common.wgsl. */
const MAX_FALLS = 96;
/** Metres between which falls move from the transparent pass into the G-buffer, see farShare() in common.wgsl. */
const FAR: [number, number] = [300, 450];
/** Clump slots per fall. */
const COMETS = 96;
const COMET_BYTES = 64;
/** Small torn clumps in the fall next to the camera. */
const SHREDS = 48;
/** Drops in the nearest fall, and per impact of the two nearest. */
const DROPS = 9000;
const SPLASH = 260;
const COMET_LAYERS = 48;
const VOLUME: [number, number, number] = [96, 96, 256];

const V = GPUShaderStage.VERTEX;
const F = GPUShaderStage.FRAGMENT;
const C = GPUShaderStage.COMPUTE;

/** Colour and coverage are premultiplied. */
export const PREMULTIPLIED: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  alpha: { srcFactor: 'zero', dstFactor: 'one' },
};

export class Falls {
  /** Falls drawn this frame, far to near. */
  count = 0;
  /** Metres to the closest one. */
  nearest = Infinity;
  /** The first of them that needs the transparent pass, and how many are painted onto their wall. */
  private firstNear = 0;
  private painted = 0;
  list: Fall[] = [];
  private hydro!: Hydro;
  private visible = new ArrayBuffer(MAX_FALLS * 16);
  private u32 = new Uint32Array(this.visible);
  private f32 = new Float32Array(this.visible);
  private order: { fall: Fall; dist: number }[] = [];

  private tablePipe!: GPUComputePipeline;
  private movePipe!: GPUComputePipeline;
  private shredPipe!: GPUComputePipeline;
  private bodyPipe!: GPURenderPipeline;
  private farPipe!: GPURenderPipeline;
  private cometPipe!: GPURenderPipeline;
  private mistPipe!: GPURenderPipeline;
  private dropPipe!: GPURenderPipeline;
  private splashPipe!: GPURenderPipeline;
  private noisePipe!: GPUComputePipeline;
  private noiseMipPipe!: GPUComputePipeline;
  private tableLayout!: GPUBindGroupLayout;
  private moveLayout!: GPUBindGroupLayout;
  private tableGroup!: GPUBindGroup;
  private moveGroup!: GPUBindGroup;
  drawLayout!: GPUBindGroupLayout;
  drawGroup!: GPUBindGroup;

  tableBuf!: GPUBuffer;
  infoBuf!: GPUBuffer;
  visibleBuf!: GPUBuffer;
  private swayBuf!: GPUBuffer;
  private cometBuf!: GPUBuffer;
  rows!: GPUTexture;
  private phase!: GPUTexture;
  volume!: GPUTexture;
  private comets!: GPUTexture;

  constructor(private eng: Engine, private uniform: GPUBuffer) {}

  async init(hydro: Hydro, compiled: Promise<void>) {
    const { eng } = this;
    const d = eng.device;
    this.hydro = hydro;
    this.list = hydro.falls;
    const S = GPUBufferUsage.STORAGE;
    this.tableBuf = eng.buffer('fall table', hydro.fallTable, S);
    this.infoBuf = eng.buffer('fall info', packInfo(hydro.falls), S);
    this.visibleBuf = eng.buffer('falls visible', this.visible.byteLength, S);
    this.swayBuf = eng.buffer('fall sway', (MAX_FALLS * FALL_ROWS + MAX_FALLS) * 16, S | GPUBufferUsage.COPY_SRC);
    this.cometBuf = eng.buffer('fall clumps', (MAX_FALLS * COMETS + SHREDS) * COMET_BYTES, S);
    this.rows = eng.texture('fall rows', [FALL_ROWS, MAX_FALLS, 4], 'rgba32float', GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC);
    const b = (binding: number, buffer: GPUBuffer) => ({ binding, resource: { buffer } });
    this.tableGroup = d.createBindGroup({
      layout: this.tableLayout,
      entries: [b(0, this.uniform), b(1, this.tableBuf), b(2, this.infoBuf), b(3, this.visibleBuf), { binding: 4, resource: this.rows.createView({ dimension: '2d-array' }) }, b(5, this.swayBuf)],
    });
    this.moveGroup = d.createBindGroup({
      layout: this.moveLayout,
      entries: [b(0, this.uniform), b(1, this.tableBuf), b(2, this.infoBuf), b(3, this.visibleBuf), b(4, this.swayBuf), b(5, this.cometBuf)],
    });
    await Promise.all([this.loadTextures(), compiled]);
    this.makeVolume();
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const buf = (binding: number, visibility: number, type: GPUBufferBindingType) => ({ binding, visibility, buffer: { type } });
    this.tableLayout = d.createBindGroupLayout({
      label: 'fall table',
      entries: [
        buf(0, C, 'uniform'), buf(1, C, 'read-only-storage'), buf(2, C, 'read-only-storage'), buf(3, C, 'read-only-storage'),
        { binding: 4, visibility: C, storageTexture: { format: 'rgba32float', viewDimension: '2d-array' } }, buf(5, C, 'storage'),
      ],
    });
    this.moveLayout = d.createBindGroupLayout({
      label: 'fall clumps',
      entries: [buf(0, C, 'uniform'), buf(1, C, 'read-only-storage'), buf(2, C, 'read-only-storage'), buf(3, C, 'read-only-storage'), buf(4, C, 'read-only-storage'), buf(5, C, 'storage')],
    });
    this.drawLayout = d.createBindGroupLayout({
      label: 'water draw',
      entries: [
        buf(0, V | F, 'uniform'), buf(1, V | F, 'read-only-storage'), buf(2, V | F, 'read-only-storage'),
        { binding: 3, visibility: V | F, texture: { viewDimension: '2d-array' } },
        { binding: 4, visibility: V | F, texture: { viewDimension: '3d' } },
        { binding: 5, visibility: V | F, texture: {} },
        { binding: 6, visibility: F, texture: { viewDimension: '2d-array' } },
        { binding: 7, visibility: F, texture: { sampleType: 'depth' } },
        buf(8, V | F, 'read-only-storage'), buf(9, V | F, 'read-only-storage'),
      ],
    });
    const g = eng.layouts;
    const compute = (label: string, module: GPUShaderModule, entryPoint: string, layout: GPUBindGroupLayout) =>
      d.createComputePipelineAsync({ label, layout: eng.pipelineLayout(g.frame, g.light, layout), compute: { module, entryPoint } });
    const move = eng.shader('render/water/comet_move.wgsl', { SHREDS });
    const streaks = eng.shader('render/water/streaks.wgsl', { DROPS, SPLASH });
    const draw = (label: string, module: GPUShaderModule, vs: string, fs: string, primitive: GPUPrimitiveState) => {
      return d.createRenderPipelineAsync({
        label, layout: eng.pipelineLayout(g.frame, g.light, this.drawLayout),
        vertex: { module, entryPoint: vs },
        fragment: { module, entryPoint: fs, targets: [{ format: HDR_FORMAT, blend: PREMULTIPLIED, writeMask: GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE }] },
        primitive,
        // Volumes are clipped against the scene in their shader, so their back faces must not be depth-tested.
        depthStencil: { ...TRANSPARENT_DEPTH, depthCompare: primitive.cullMode === 'none' ? 'greater' : 'always' },
      });
    };
    const box: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'front' };
    /** The tube of the body turns the other way round than the boxes: this keeps its far side. */
    const tube: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back' };
    const card: GPUPrimitiveState = { topology: 'triangle-strip', cullMode: 'none' };
    const body = eng.shader('render/water/fall_body.wgsl');
    const rgb = GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE;
    const noise = (MIP: boolean) =>
      d.createComputePipelineAsync({ label: 'spray volume', layout: 'auto', compute: { module: eng.shader('render/water/volume_noise.wgsl', { MIP }) } });
    [
      this.tablePipe, this.movePipe, this.shredPipe, this.noisePipe, this.noiseMipPipe,
      this.bodyPipe, this.cometPipe, this.mistPipe, this.dropPipe, this.splashPipe, this.farPipe,
    ] = await Promise.all([
      compute('fall table', eng.shader('render/water/fall_table.wgsl'), 'main', this.tableLayout),
      compute('fall clumps', move, 'main', this.moveLayout),
      compute('fall shreds', move, 'shreds', this.moveLayout),
      noise(false), noise(true),
      draw('fall body', body, 'vsBody', 'fsBody', tube),
      draw('fall clumps', eng.shader('render/water/comet_draw.wgsl'), 'vsComet', 'fsComet', card),
      draw('fall mist', eng.shader('render/water/mist.wgsl'), 'vsMist', 'fsMist', box),
      draw('fall drops', streaks, 'vsDrop', 'fsStreak', card),
      draw('fall splashes', streaks, 'vsSplash', 'fsStreak', card),
      d.createRenderPipelineAsync({
        label: 'fall body far', layout: eng.pipelineLayout(g.frame, d.createBindGroupLayout({ entries: [] }), this.drawLayout),
        vertex: { module: body, entryPoint: 'vsBody' },
        fragment: {
          module: body, entryPoint: 'fsBodyFar',
          targets: [{ format: GBUFFER_FORMATS[0], blend: PREMULTIPLIED, writeMask: rgb }, { format: GBUFFER_FORMATS[1], writeMask: 0 }, { format: GBUFFER_FORMATS[2] }, { format: GBUFFER_FORMATS[3], writeMask: 0 }],
        },
        primitive: tube, depthStencil: { ...TRANSPARENT_DEPTH, depthCompare: 'always' },
      }),
    ]);
  }

  resize() {
    const b = (binding: number, buffer: GPUBuffer) => ({ binding, resource: { buffer } });
    this.drawGroup = this.eng.device.createBindGroup({
      label: 'water draw', layout: this.drawLayout,
      entries: [
        b(0, this.uniform), b(1, this.infoBuf), b(2, this.visibleBuf),
        { binding: 3, resource: this.rows.createView({ dimension: '2d-array' }) },
        { binding: 4, resource: this.volume.createView() },
        { binding: 5, resource: this.phase.createView() },
        { binding: 6, resource: this.comets.createView({ dimension: '2d-array' }) },
        { binding: 7, resource: this.eng.targets.depth.createView() },
        b(8, this.cometBuf), b(9, this.swayBuf),
      ],
    });
  }

  /** Picks the falls worth drawing and sorts them far to near. */
  update(f: FrameInfo, clock: WaterClock) {
    const { pos, planes } = f.view;
    const pixel = (2 * Math.tan(f.view.fovY / 2)) / this.eng.renderSize[1];
    const o = this.order;
    o.length = 0;
    for (const fall of this.list) {
      const x = fall.center[0] - pos[0], y = fall.center[1] - pos[1], z = fall.center[2] - pos[2];
      let seen = true;
      for (let i = 0; i < 20 && seen; i += 4) seen = planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] > -fall.radius;
      if (!seen) continue;
      const dist = Math.max(Math.hypot(x, y, z) - fall.radius * 0.8, 1);
      // A thread of water stays visible as long as it covers a third of a pixel.
      const px = (fall.widthFoot * Math.min(clock.swell, 1.6)) / (dist * pixel);
      if (px < 0.35 || fall.drop / (dist * pixel) < 3) continue;
      o.push({ fall, dist });
    }
    if (o.length > MAX_FALLS) {
      o.sort((a, b) => b.fall.widthFoot / b.dist - a.fall.widthFoot / a.dist);
      o.length = MAX_FALLS;
    }
    o.sort((a, b) => b.dist - a.dist);
    this.count = o.length;
    this.nearest = o.length ? o[o.length - 1].dist : Infinity;
    this.firstNear = o.findIndex((q) => q.dist < FAR[1]);
    if (this.firstNear < 0) this.firstNear = o.length;
    this.painted = o.findLastIndex((q) => q.dist + q.fall.radius * 2 > FAR[0]) + 1;
    o.forEach(({ fall, dist }, i) => {
      const rate = 1.4 + 9 * Math.pow(fall.flow, 0.55);
      this.u32[i * 4] = fall.id;
      this.u32[i * 4 + 1] = Math.min(Math.max(Math.round((rate * fall.time) / 1.12), 4), COMETS);
      this.f32[i * 4 + 2] = dist;
      this.f32[i * 4 + 3] = dist < 60 ? 4 : dist < 1000 ? 5 : 3;
    });
    if (this.count) this.eng.queue.writeBuffer(this.visibleBuf, 0, this.visible, 0, this.count * 16);
  }

  prepare(f: FrameInfo) {
    if (!this.count) return;
    const { eng } = this;
    const p = f.encoder.beginComputePass({ label: 'water move', timestampWrites: eng.profiler.pass('water move') });
    p.setBindGroup(0, eng.bind.frame);
    p.setBindGroup(1, eng.bind.light);
    p.setPipeline(this.tablePipe);
    p.setBindGroup(2, this.tableGroup);
    p.dispatchWorkgroups(this.count);
    p.setPipeline(this.movePipe);
    p.setBindGroup(2, this.moveGroup);
    p.dispatchWorkgroups(Math.ceil((this.count * COMETS) / 64));
    if (this.nearest < 140) {
      p.setPipeline(this.shredPipe);
      p.dispatchWorkgroups(Math.ceil(SHREDS / 64));
    }
    p.end();
  }

  /** Paints the falls in the distance into the G-buffer. */
  paint(pass: GPURenderPassEncoder) {
    if (!this.painted || off.has('body')) return;
    pass.setPipeline(this.farPipe);
    pass.setBindGroup(2, this.drawGroup);
    pass.draw(17 * 8 * 6, this.painted);
  }

  draw(pass: GPURenderPassEncoder) {
    if (!this.count) return;
    pass.setBindGroup(2, this.drawGroup);
    if (!off.has('body')) {
      pass.setPipeline(this.bodyPipe);
      pass.draw(17 * 8 * 6, this.count - this.firstNear, 0, this.firstNear);
    }
    if (!off.has('comets')) {
      pass.setPipeline(this.cometPipe);
      pass.draw(4, (this.count - this.firstNear) * COMETS, 0, this.firstNear * COMETS);
    }
    if (!off.has('mist')) {
      pass.setPipeline(this.mistPipe);
      pass.draw(36, this.count * 3);
    }
    if (off.has('drops')) return;
    if (this.nearest < 140) {
      pass.setPipeline(this.cometPipe);
      pass.draw(4, SHREDS, 0, MAX_FALLS * COMETS);
    }
    if (this.nearest < 95) {
      pass.setPipeline(this.dropPipe);
      pass.draw(4, DROPS);
    }
    if (this.nearest < 160) {
      pass.setPipeline(this.splashPipe);
      pass.draw(4, SPLASH * 3 * 2);
    }
  }

  static readonly COMETS = COMETS;

  /** How many falls are drawn when the list, which starts with the farthest, is far away as a whole. */
  near(metres: number) {
    return this.nearest < metres ? this.count : 0;
  }

  /** 0 .. 1 water in the air at a point from the falls next to it. Ignores how the wind leans them. */
  sprayAt(x: number, y: number, z: number): number {
    let most = 0;
    for (const { fall, dist } of this.order) {
      if (dist > 45) continue;
      const v = (fall.lip[1] - y) / fall.drop;
      if (v > 0 && v < 1) {
        const k = (fall.id * FALL_ROWS + Math.min(Math.round(v * (FALL_ROWS - 1)), FALL_ROWS - 1)) * FALL_VECS * 4;
        const t = this.hydro.fallTable;
        const off = Math.hypot(x - t[k], z - t[k + 1]) / (t[k + 2] * 1.3 + 0.8);
        most = Math.max(most, 1 - smoothstep(0.7, 1.7, off));
      }
      for (const b of fall.bursts) {
        const power = Math.min((Math.sqrt(fall.flow) * b.speed) / 15, 2.2);
        const r = b.width * 0.55 + 2 + 15 * power;
        const d = Math.hypot((x - b.pos[0]) / r, (y - b.pos[1] - r * 0.25) / (r * 0.62 + 1), (z - b.pos[2]) / r);
        most = Math.max(most, (1 - smoothstep(0.3, 1.1, d)) * Math.min(power, 1));
      }
    }
    return most;
  }

  private async loadTextures() {
    const { eng } = this;
    const phase = await loadBytes(new URL('./data/phase.bin', import.meta.url).href);
    const use = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    this.comets = eng.texture('comets', [128, 512, COMET_LAYERS], 'r8unorm', use, { mipLevelCount: 8 });
    // Nobody starts close enough to a fall to see its clumps.
    later('falling water', async () => {
      const comets = await loadBytes(new URL('./data/comets.bin.gz', import.meta.url).href);
      let at = 0;
      for (let m = 0; m < 8; m++) {
        const w = 128 >> m, h = 512 >> m, size = w * h * COMET_LAYERS;
        eng.queue.writeTexture({ texture: this.comets, mipLevel: m }, comets, { offset: at, bytesPerRow: w, rowsPerImage: h }, [w, h, COMET_LAYERS]);
        at += size;
      }
    });
    const rgb = new Float32Array(phase);
    const n = 1801;
    const rgba = new Float32Array(n * 2 * 4);
    for (let i = 0; i < n * 2; i++) rgba.set(rgb.subarray(i * 3, i * 3 + 3), i * 4);
    this.phase = eng.texture('spray phase', [n, 2], 'rgba32float', use);
    eng.queue.writeTexture({ texture: this.phase }, rgba, { bytesPerRow: n * 16 }, [n, 2]);
  }

  private makeVolume() {
    const { eng } = this;
    const d = eng.device;
    const levels = 7;
    this.volume = eng.texture('spray volume', VOLUME, 'rgba8unorm', GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC, { dimension: '3d', mipLevelCount: levels });
    const view = (baseMipLevel: number) => this.volume.createView({ baseMipLevel, mipLevelCount: 1 });
    const enc = d.createCommandEncoder();
    const p = enc.beginComputePass();
    for (let m = 0; m < levels; m++) {
      const pipe = m ? this.noiseMipPipe : this.noisePipe;
      const entries: GPUBindGroupEntry[] = [{ binding: 1, resource: view(m) }];
      if (m) entries.push({ binding: 0, resource: view(m - 1) });
      p.setPipeline(pipe);
      p.setBindGroup(0, d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
      const n = VOLUME.map((v) => Math.ceil(Math.max(v >> m, 1) / 4));
      p.dispatchWorkgroups(n[0], n[1], n[2]);
    }
    p.end();
    eng.queue.submit([enc.finish()]);
  }
}

function packInfo(falls: Fall[]): Float32Array<ArrayBuffer> {
  const a = new Float32Array(falls.length * 24);
  falls.forEach((f, i) => {
    a.set([...f.lip, f.drop, ...f.foot, f.flow, ((f.id * 0.754877666) % 1) + 0.01, f.cls, f.time, f.widthFoot], i * 24);
    f.bursts.forEach((b, k) => a.set([b.v, b.speed, b.width, b.pos[1]], i * 24 + 12 + k * 4));
  });
  return a;
}
