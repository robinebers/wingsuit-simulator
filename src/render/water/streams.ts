/** Rivers, streams, wet banks and wet rock: painted into the G-buffer before lighting. See layer.wgsl. */
import { DEPTH_FORMAT, GBUFFER_FORMATS, OPAQUE_DEPTH, boxVisible, type Engine, type FrameInfo } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import type { Falls } from './falls';
import type { Segments } from './hydro';
import { off, type WaterClock } from './index';

/** Boxes per fall, keep in sync with PIECES in layer.wgsl. */
const PIECES = 20;
/** Grid of real waves per piece of river, and how far they reach in metres. */
const ACROSS = 28;
const ALONG = 16;
const REACH = 75;
const RGB = GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE;

type Kind = 'bank' | 'stream' | 'rock';
/** Range of stream points, and whether the camera is inside one of its boxes. */
interface Run { first: number; count: number; inside: boolean; waves: boolean; bank: boolean }

export class Streams {
  private layout!: GPUBindGroupLayout;
  private group!: GPUBindGroup;
  /** Pipelines that draw the near side of the boxes, and the far side for boxes around the camera. */
  private pipes = new Map<string, GPURenderPipeline>();
  private nearPipe!: GPURenderPipeline;
  private nearLayout!: GPUBindGroupLayout;
  private nearGroup!: GPUBindGroup;
  private segments!: Segments;
  private points!: GPUBuffer;
  private runs: Run[] = [];
  /** Point ranges on the screen, for the profiler and tests. */
  drawn = 0;

  constructor(private eng: Engine, private falls: Falls, private uniform: GPUBuffer) {}

  init(segments: Segments) {
    this.segments = segments;
    this.points = this.eng.buffer('stream points', segments.points, GPUBufferUsage.STORAGE);
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const store = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: VF, buffer: { type: 'read-only-storage' } });
    this.layout = d.createBindGroupLayout({
      label: 'water layer',
      entries: [
        { binding: 0, visibility: VF, buffer: {} },
        { binding: 1, visibility: VF, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: VF, texture: { viewDimension: '3d' } },
        store(3), store(4), store(5), store(6),
      ],
    });
    const module = eng.shader('render/water/layer.wgsl');
    const layout = eng.pipelineLayout(eng.layouts.frame, this.layout);
    const over: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    const coat: (GPUColorTargetState | null)[] = [
      { format: GBUFFER_FORMATS[0], blend: over, writeMask: RGB }, { format: GBUFFER_FORMATS[1], writeMask: 0 },
      { format: GBUFFER_FORMATS[2], blend: over, writeMask: GPUColorWrite.RED }, { format: GBUFFER_FORMATS[3], writeMask: 0 },
    ];
    const full = GBUFFER_FORMATS.map((format) => ({ format }));
    const kinds: Record<Kind, [string, string, (GPUColorTargetState | null)[]]> = {
      bank: ['vsStream', 'fsStreamBank', coat], stream: ['vsStream', 'fsStream', full], rock: ['vsRock', 'fsRock', coat],
    };
    this.nearLayout = d.createBindGroupLayout({
      label: 'river waves',
      entries: [{ binding: 0, visibility: VF, buffer: {} }, { binding: 1, visibility: VF, texture: { viewDimension: '3d' } }, store(2)],
    });
    const near = eng.shader('render/water/river_near.wgsl', { ACROSS, ALONG, REACH });
    this.nearPipe = await d.createRenderPipelineAsync({
      label: 'river waves', layout: eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), this.nearLayout),
      vertex: { module: near }, fragment: { module: near, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
    });
    await Promise.all(
      (Object.keys(kinds) as Kind[]).flatMap((k) =>
        [false, true].map(async (inside) => {
          const [vs, fs, targets] = kinds[k];
          this.pipes.set(k + inside, await d.createRenderPipelineAsync({
            label: `water ${k}`, layout, vertex: { module, entryPoint: vs }, fragment: { module, entryPoint: fs, targets },
            // The strip of boxCorner() turns clockwise seen from outside.
            primitive: { topology: 'triangle-strip', cullMode: inside ? 'back' : 'front' },
            // Near sides hidden behind the landscape are skipped. From the inside the far side must lie behind the ground.
            depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: inside ? 'less' : 'greater' },
          }));
        }),
      ),
    );
  }

  resize(volume: GPUTexture) {
    const b = (binding: number, buffer: GPUBuffer) => ({ binding, resource: { buffer } });
    this.nearGroup = this.eng.device.createBindGroup({
      label: 'river waves', layout: this.nearLayout, entries: [b(0, this.uniform), { binding: 1, resource: volume.createView() }, b(2, this.points)],
    });
    this.group = this.eng.device.createBindGroup({
      label: 'water layer', layout: this.layout,
      entries: [
        b(0, this.uniform), { binding: 1, resource: this.eng.targets.depth.createView() }, { binding: 2, resource: volume.createView() },
        b(3, this.points), b(4, this.falls.tableBuf), b(5, this.falls.infoBuf), b(6, this.falls.visibleBuf),
      ],
    });
  }

  update(f: FrameInfo, clock: WaterClock) {
    const { pos, planes } = f.view;
    const pixel = (2 * Math.tan(f.view.fovY / 2)) / this.eng.renderSize[1];
    this.runs.length = 0;
    this.drawn = 0;
    const lo: Vec3 = [0, 0, 0], hi: Vec3 = [0, 0, 0];
    for (const c of this.segments.chunks) {
      let d2 = 0, inside = true;
      for (let k = 0; k < 3; k++) {
        lo[k] = c.min[k] - pos[k];
        hi[k] = c.max[k] - pos[k];
        const gap = Math.max(lo[k], -hi[k], 0);
        d2 += gap * gap;
        if (gap > 1.5) inside = false;
      }
      const dist = Math.sqrt(d2);
      const px = (c.width * clock.swell) / Math.max(dist * pixel, 1e-6);
      if (px < 0.55 || !boxVisible(planes, lo, hi)) continue;
      const { first, count } = px > 3.5 ? c.fine : c.coarse;
      this.runs.push({ first, count, inside, waves: c.width > 2.5 && dist < REACH, bank: px > 1.3 });
      this.drawn += count;
    }
  }

  /** Waves with real height for the river next to the camera. */
  gbuffer(pass: GPURenderPassEncoder) {
    const near = this.runs.filter((r) => r.waves);
    if (!near.length) return;
    pass.setPipeline(this.nearPipe);
    pass.setBindGroup(2, this.nearGroup);
    for (const r of near) pass.draw(ACROSS * ALONG * 6, r.count, 0, r.first);
  }

  /** Between the G-buffer and lighting. */
  shade(f: FrameInfo) {
    const falls = this.falls.near(6000);
    if ((!this.runs.length && !falls) || off.has('ground')) return;
    const { eng } = this;
    const t = eng.targets;
    const keep = (x: GPUTexture): GPURenderPassColorAttachment => ({ view: x.createView(), loadOp: 'load', storeOp: 'store' });
    const p = f.encoder.beginRenderPass({
      label: 'water on the ground', timestampWrites: eng.profiler.pass('water ground'),
      colorAttachments: [keep(t.albedo), keep(t.normal), keep(t.material), keep(t.velocity)], depthStencilAttachment: { view: t.depth.createView(), depthReadOnly: true },
    });
    p.setViewport(0, 0, ...eng.renderSize, 0, 1);
    p.setBindGroup(0, eng.bind.frame);
    p.setBindGroup(1, this.group);
    const draw = (kind: Kind, runs: Run[]) => {
      for (const inside of [false, true]) {
        const some = runs.filter((r) => r.inside === inside);
        if (!some.length) continue;
        p.setPipeline(this.pipes.get(kind + inside)!);
        for (const r of some) p.draw(14, r.count, 0, r.first);
      }
    };
    if (!off.has('bank')) draw('bank', this.runs.filter((r) => r.bank));
    if (falls && !off.has('rock')) {
      // The camera can be inside these big boxes at any time, so always draw their far side.
      p.setPipeline(this.pipes.get('rocktrue')!);
      p.draw(14, falls * PIECES);
    }
    if (!off.has('stream')) draw('stream', this.runs);
    this.falls.paint(p);
    p.end();
  }
}
