// Draws the paraglider canopies and their lines.
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import { ground, lifeClock, type Glider } from './actors';
import { seen } from './bodies';
import { loadLife, type LifeData } from './data';

const MAX = 24;
const WORDS = 36; // struct Wing in canopy.wgsl
const PASSES = 1 + CASCADES;
/** Sun-bleached and seen through a little haze, nylon is never as pure as on the roll. */
const worn = (c: Vec3): Vec3 => [c[0] * 0.9 + 0.03, c[1] * 0.9 + 0.03, c[2] * 0.9 + 0.03];
/** Metres up to which lines are drawn. They fade out before. */
const LINE_RANGE = 140;

/** Colours of nylon as it comes from the roll, linear. */
const C = {
  white: [0.72, 0.73, 0.73], black: [0.018, 0.018, 0.021], grey: [0.20, 0.21, 0.22], red: [0.55, 0.022, 0.025], orange: [0.78, 0.17, 0.012], yellow: [0.80, 0.52, 0.02],
  lime: [0.38, 0.62, 0.03], green: [0.02, 0.27, 0.09], petrol: [0.006, 0.19, 0.24], blue: [0.012, 0.075, 0.40], sky: [0.09, 0.36, 0.66], purple: [0.13, 0.025, 0.27], berry: [0.50, 0.03, 0.17],
} satisfies Record<string, Vec3>;
/** Panel design, main colour, second and third colour, light lower skin. */
type Look = [number, Vec3, Vec3, Vec3, boolean];
const LOOKS: Look[] = [
  [0, C.orange, C.red, C.white, false],
  [2, C.blue, C.sky, C.white, true],
  [4, C.yellow, C.white, C.red, true],
  [1, C.lime, C.petrol, C.white, false],
  [3, C.white, C.red, C.grey, false],
  [5, C.sky, C.blue, C.white, false],
  [0, C.white, C.blue, C.orange, false],
  [2, C.red, C.orange, C.yellow, false],
  [4, C.petrol, C.sky, C.lime, false],
  [1, C.yellow, C.orange, C.black, false],
  [3, C.purple, C.berry, C.white, true],
  [5, C.green, C.lime, C.white, false],
  [0, C.berry, C.purple, C.white, true],
  [2, C.white, C.lime, C.green, false],
];

export class Wings {
  readonly stats = { wings: 0, lines: 0 };
  private data = new Float32Array(MAX * WORDS);
  private dataU = new Uint32Array(this.data.buffer);
  private list = new Uint32Array(MAX * (PASSES + 1));
  private lod = new Uint8Array(MAX);
  private first = new Uint32Array(PASSES * 4);
  private count = new Uint32Array(PASSES * 4);
  private lineCount = 0;
  private buf!: GPUBuffer;
  private listBuf!: GPUBuffer;
  private bind!: GPUBindGroup;
  private main!: GPURenderPipeline;
  private lines!: GPURenderPipeline;
  private shadow!: GPURenderPipeline;
  private wasTime = 0;

  private canopy!: NonNullable<LifeData['json']['canopy']>;
  private bin!: GPUBuffer;
  private layout!: GPUBindGroupLayout;

  init(eng: Engine, life: LifeData, bin: GPUBuffer): void {
    const json = (this.canopy = life.json.canopy!);
    this.bin = bin;
    this.buf = eng.buffer('life wings', this.data.byteLength, GPUBufferUsage.STORAGE);
    this.listBuf = eng.buffer('life wing lists', this.list.byteLength, GPUBufferUsage.STORAGE);
    const lines = eng.buffer('life glider lines', life.f32(json.lines, json.lineCount * 16), GPUBufferUsage.STORAGE);
    this.bind = eng.device.createBindGroup({ layout: this.layout, entries: [this.buf, this.listBuf, lines].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const ro = (binding: number, visibility: number): GPUBindGroupLayoutEntry => ({ binding, visibility, buffer: { type: 'read-only-storage' } });
    this.layout = d.createBindGroupLayout({ label: 'life wings', entries: [ro(0, V | F), ro(1, V), ro(2, V)] });
    const json = (await loadLife()).json.canopy!;
    const buffers: GPUVertexBufferLayout[] = [{
      arrayStride: 24,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'snorm16x4' }, { shaderLocation: 1, offset: 8, format: 'snorm16x2' }, { shaderLocation: 2, offset: 12, format: 'float16x2' },
        { shaderLocation: 3, offset: 16, format: 'float32' }, { shaderLocation: 4, offset: 20, format: 'float32' },
      ],
    }];
    const def = { SCALE: json.scale.toFixed(4), LINES: json.lineCount };
    const module = eng.shader('render/life/canopy.wgsl', { ...def, SHADOW: false });
    const depth = eng.shader('render/life/canopy.wgsl', { ...def, SHADOW: true });
    const targets = GBUFFER_FORMATS.map((format) => ({ format }));
    const pl = eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), this.layout);
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    [this.main, this.lines, this.shadow] = await Promise.all([
      d.createRenderPipelineAsync({ label: 'life canopy', layout: pl, vertex: { module, entryPoint: 'vs', buffers }, fragment: { module, entryPoint: 'fs', targets }, primitive, depthStencil: OPAQUE_DEPTH }),
      d.createRenderPipelineAsync({ label: 'life lines', layout: pl, vertex: { module, entryPoint: 'vsLine' }, fragment: { module, entryPoint: 'fsLine', targets }, primitive, depthStencil: OPAQUE_DEPTH }),
      d.createRenderPipelineAsync({ label: 'life canopy shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, this.layout), vertex: { module: depth, entryPoint: 'vs', buffers }, primitive, depthStencil: OPAQUE_DEPTH }),
    ]);
  }

  update(eng: Engine, f: FrameInfo, prevCam: Vec3, gliders: Glider[], pixelAngle: number, jump: boolean): void {
    const a = this.data, u = this.dataU, cam = f.view.pos;
    const masks = new Uint8Array(MAX);
    let n = 0, near = 0;
    const lineList: number[] = [];
    const t = lifeClock.t % 3600;
    const wx = f.state.weather;
    const rough = Math.max(0.9 * wx.storm, 0.75 * wx.precipitation, (wx.windSpeed - 9) / 14);
    for (let i = 0; i < Math.min(gliders.length, MAX); i++) {
      const g = gliders[i];
      // Bad weather keeps gliders on the ground, the careful ones first. Nobody appears or vanishes while you look.
      const far = Math.hypot(g.pos[0] - cam[0], g.pos[1] - cam[1], g.pos[2] - cam[2]);
      const fit = rough < g.nerve && g.top < wx.cloudBase - 40;
      if (g.flying !== fit && (jump || far > 3500 || (far > 250 && !seen(f.view.planes, g.pos[0] - cam[0], g.pos[1] - cam[1], g.pos[2] - cam[2], 40)))) g.flying = !g.flying;
      if (!g.flying) { ground(g); continue; }
      const r = 5.4 * g.scale;
      // The canopy hangs about six metres above the origin.
      const up = g.wing.pos;
      const x = up[0] - cam[0], y = up[1] - cam[1], z = up[2] - cam[2];
      const dist = Math.hypot(x, y, z);
      const px = (2 * r) / (Math.max(dist - r, 0.5) * pixelAngle);
      if (px < 1.2) continue;
      let mask = seen(f.view.planes, x, y, z, r + 1) ? 1 : 0;
      for (let c = 0; c < CASCADES; c++) if (eng.cascades[c].enabled && r > 2 * eng.cascades[c].texel && seen(eng.cascades[c].planes, x, y, z, r + 1)) mask |= 2 << c;
      const lines = dist < LINE_RANGE && seen(f.view.planes, g.pos[0] - cam[0] + (x - (g.pos[0] - cam[0])) * 0.5, (g.pos[1] - cam[1] + y) * 0.5, g.pos[2] - cam[2] + (z - (g.pos[2] - cam[2])) * 0.5, r + 2);
      if (!mask && !lines) continue;
      const k = n++, o = k * WORDS;
      masks[k] = mask;
      this.lod[k] = px > 420 ? 0 : px > 110 ? 1 : px > 30 ? 2 : 3;
      if (lines) lineList.push(k);
      a.set(g.quat, o);
      for (let c = 0; c < 3; c++) { a[o + 4 + c] = g.pos[c] - cam[c]; a[o + 12 + c] = g.prevPos[c] - prevCam[c]; }
      a[o + 7] = g.scale;
      a.set(g.prevQuat, o + 8);
      const [design, c0, c1, c2, light] = LOOKS[i % LOOKS.length];
      u[o + 15] = design;
      a.set(g.brake, o + 16);
      a[o + 20] = t; a[o + 21] = this.wasTime; a[o + 22] = g.rough; a[o + 23] = g.seed;
      a.set([...worn(c0), light ? 1 : 0, ...worn(c1), 0, ...worn(c2), 0], o + 24);
    }
    this.wasTime = t;
    let at = 0;
    for (let p = 0; p < PASSES; p++)
      for (let l = 0; l < 4; l++) {
        const k = p * 4 + l;
        this.first[k] = at;
        for (let i = 0; i < n; i++) if (masks[i] & (1 << p) && (p ? Math.min(this.lod[i] + 1, 3) : this.lod[i]) === l) this.list[at++] = i;
        this.count[k] = at - this.first[k];
      }
    // Lines read their wing from the front of their own part of the list.
    this.lineCount = lineList.length;
    this.lineFirst = at;
    for (const i of lineList) this.list[at++] = i;
    near = lineList.length;
    this.stats.wings = n; this.stats.lines = near;
    if (!n) return;
    eng.queue.writeBuffer(this.buf, 0, a, 0, n * WORDS);
    eng.queue.writeBuffer(this.listBuf, 0, this.list, 0, at);
  }
  private lineFirst = 0;

  draw(pass: GPURenderPassEncoder, which: number): void {
    const c = this.canopy;
    let ready = false;
    for (let l = 0; l < 4; l++) {
      const n = this.count[which * 4 + l];
      if (!n) continue;
      if (!ready) {
        pass.setPipeline(which ? this.shadow : this.main);
        pass.setBindGroup(2, this.bind);
        pass.setIndexBuffer(this.bin, 'uint16');
        ready = true;
      }
      const m = c.lods[l];
      pass.setVertexBuffer(0, this.bin, m.vertices, m.vertexCount * 24);
      pass.drawIndexed(m.indexCount, n, m.indices / 2, 0, this.first[which * 4 + l]);
    }
    if (which === 0 && this.lineCount) {
      pass.setPipeline(this.lines);
      pass.setBindGroup(2, this.bind);
      pass.draw(6, this.lineCount * c.lineCount, 0, this.lineFirst * c.lineCount);
    }
  }
}
