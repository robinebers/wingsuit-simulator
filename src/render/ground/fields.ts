/**
 * What all ground passes share: the uniform, the turf clipmap (attributes of the ground around the camera, computed only for
 * cells that scroll into view), the wind field and the trample map. WGSL side: common.wgsl, turf.wgsl, wind.wgsl.
 */
import type { Engine, FrameInfo } from '../../engine/engine';
import { loadJSON } from '../../engine/assets';
import { damp, saturate, smoothstep } from '../../engine/math';

const N = 256;
const CELLS = [0.25, 1, 4];
const PRESS_CELL = 0.125;
const MAX_JOBS = 8;
const JOB_BYTES = 96;
const UNIFORM_BYTES = 160;

type Rect = [x: number, z: number, w: number, h: number];

/** Cells of the window at `to` that were not in the window at `from`. */
export function exposed(from: [number, number] | null, to: [number, number], n: number): Rect[] {
  const [x, z] = to;
  if (!from) return [[x, z, n, n]];
  const dx = x - from[0], dz = z - from[1];
  if (Math.abs(dx) >= n || Math.abs(dz) >= n) return [[x, z, n, n]];
  const out: Rect[] = [];
  if (dx) out.push([dx > 0 ? x + n - dx : x, z, Math.abs(dx), n]);
  if (dz) out.push([x, dz > 0 ? z + n - dz : z, n, Math.abs(dz)]);
  return out;
}

export class Fields {
  readonly uniform: GPUBuffer;
  readonly layout: GPUBindGroupLayout;
  /** Bind group 2 for compute passes that read the fields. Changes from frame to frame. */
  bind!: GPUBindGroup;
  /** 0.6 .. 1: how far things are drawn, smoothly lower at speed. */
  reach = 1;

  private f32 = new Float32Array(UNIFORM_BYTES / 4);
  private i32 = new Int32Array(this.f32.buffer);
  private turf: GPUTexture[];
  private wind: GPUTexture;
  private press: GPUTexture[];
  private jobs: GPUBuffer;
  private jobBind!: GPUBindGroup;
  private readBinds: GPUBindGroup[] = [];
  private writeBinds: { fields: GPUBindGroup[]; wind: GPUBindGroup; press: GPUBindGroup[] };
  private pipes!: { turf: GPUComputePipeline; wind: GPUComputePipeline; press: GPUComputePipeline };
  private jobLayout: GPUBindGroupLayout;
  private outLayout: GPUBindGroupLayout;

  private origins: ([number, number] | null)[] = CELLS.map(() => null);
  private seenFrameGroup?: GPUBindGroup;
  private seenPhoto = 0;
  private queue: { rect: Rect; layer: number }[] = [];
  private wash = 0;
  private pressIndex = 0;
  private pressOrigin: [number, number] | null = null;
  private pressLeft = 0;

  /** Up to four exits as x, z, 1, 0: debris lies around them. */
  private exits = new Float32Array(16);

  constructor(private eng: Engine) {
    const d = eng.device;
    const C = GPUShaderStage.COMPUTE;
    this.uniform = eng.buffer('ground uniform', UNIFORM_BYTES, GPUBufferUsage.UNIFORM);
    this.jobs = eng.buffer('ground turf jobs', 256 * MAX_JOBS, GPUBufferUsage.UNIFORM);
    const store = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.turf = (['r32float', 'rgba8unorm', 'rgba8unorm', 'rgba8unorm', 'rgba8unorm', 'rgba8unorm'] as const).map((f, i) => eng.texture(`ground turf ${i}`, [N, N, CELLS.length], f, store));
    this.wind = eng.texture('ground wind', [128, 128], 'rgba16float', store);
    this.press = [0, 1].map((i) => eng.texture(`ground press ${i}`, [128, 128], 'rgba16float', store));
    const none = eng.texture('ground none', [1, 1], 'rgba16float', store);

    const tex = (binding: number, viewDimension: GPUTextureViewDimension = '2d') => ({ binding, visibility: C, texture: { viewDimension } });
    this.layout = d.createBindGroupLayout({
      label: 'ground common',
      entries: [{ binding: 0, visibility: C, buffer: {} }, tex(1, '2d-array'), tex(2, '2d-array'), tex(3, '2d-array'), tex(4, '2d-array'), tex(5), tex(6), tex(7), tex(8, '2d-array'), tex(9, '2d-array')],
    });
    const out = (binding: number, format: GPUTextureFormat, viewDimension: GPUTextureViewDimension = '2d') => ({ binding, visibility: C, storageTexture: { format, viewDimension } });
    this.jobLayout = d.createBindGroupLayout({
      label: 'ground turf job',
      entries: [{ binding: 0, visibility: C, buffer: { hasDynamicOffset: true, minBindingSize: JOB_BYTES } }, out(1, 'r32float', '2d-array'), out(2, 'rgba8unorm', '2d-array'), out(3, 'rgba8unorm', '2d-array'), out(4, 'rgba8unorm', '2d-array'), out(5, 'rgba8unorm', '2d-array'), out(6, 'rgba8unorm', '2d-array')],
    });
    this.outLayout = d.createBindGroupLayout({ label: 'ground field out', entries: [out(0, 'rgba16float')] });

    const view = (t: GPUTexture) => t.createView();
    const arr = (t: GPUTexture) => t.createView({ dimension: '2d-array' });
    const group = (wind: GPUTexture, now: GPUTexture, old: GPUTexture) => d.createBindGroup({
      layout: this.layout,
      entries: [{ binding: 0, resource: { buffer: this.uniform } }, ...this.turf.map((t, i) => ({ binding: i < 4 ? 1 + i : 4 + i, resource: arr(t) })), { binding: 5, resource: view(wind) }, { binding: 6, resource: view(now) }, { binding: 7, resource: view(old) }],
    });
    // Readers: [now, old] for both ping-pong states, then the resting state where nothing moves.
    this.readBinds = [group(this.wind, this.press[0], this.press[1]), group(this.wind, this.press[1], this.press[0]), group(this.wind, this.press[0], this.press[0]), group(this.wind, this.press[1], this.press[1])];
    const store1 = (t: GPUTexture) => d.createBindGroup({ layout: this.outLayout, entries: [{ binding: 0, resource: view(t) }] });
    this.writeBinds = { fields: [group(none, none, this.press[1]), group(none, none, this.press[0])], wind: store1(this.wind), press: this.press.map(store1) };
    this.jobBind = d.createBindGroup({ layout: this.jobLayout, entries: [{ binding: 0, resource: { buffer: this.jobs, size: JOB_BYTES } }, ...this.turf.map((t, i) => ({ binding: 1 + i, resource: arr(t) }))] });
    this.bind = this.readBinds[2];
  }

  async init() {
    const { eng } = this;
    try {
      const file = await loadJSON<{ exits: { x: number; z: number }[] }>('exits.json');
      file.exits.slice(0, 4).forEach((e, i) => this.exits.set([e.x, e.z, 1, 0], i * 4));
    } catch {
      // No exits, no stage.
    }
  }

  async pipelines() {
    const { eng } = this;
    const empty = eng.device.createBindGroupLayout({ entries: [] });
    const make = (label: string, path: string, entryPoint: string, layout: GPUPipelineLayout) =>
      eng.device.createComputePipelineAsync({ label, layout, compute: { module: eng.shader(path), entryPoint } });
    const field = eng.pipelineLayout(eng.layouts.frame, empty, this.layout, this.outLayout);
    const [turf, wind, press] = await Promise.all([
      make('ground turf', 'render/ground/turf.wgsl', 'main', eng.pipelineLayout(eng.layouts.frame, this.jobLayout)),
      make('ground wind', 'render/ground/wind.wgsl', 'windMain', field),
      make('ground press', 'render/ground/wind.wgsl', 'pressMain', field),
    ]);
    this.pipes = { turf, wind, press };
  }

  update(f: FrameInfo) {
    const { eng } = this;
    const s = f.state;
    const cam = f.view.pos;
    const dt = f.cut ? 0 : f.dt;

    // Clipmap windows. New world textures (a level finished loading) invalidate everything.
    if (this.seenFrameGroup !== eng.bind.frame) {
      this.seenFrameGroup = eng.bind.frame;
      this.origins = CELLS.map(() => null);
    }
    // Sharper photo next to the camera. Cells of 4 m show none of it.
    const { photo } = eng.world;
    if (photo && photo.version !== this.seenPhoto) {
      this.seenPhoto = photo.version;
      this.origins[0] = this.origins[1] = null;
    }
    this.queue.length = 0;
    CELLS.forEach((cell, layer) => {
      // Move in steps of a whole workgroup: strips of 8 cells every few frames cost less than a sliver every frame.
      const snap = (v: number) => Math.round(v / cell / 8) * 8 - N / 2;
      const to: [number, number] = [snap(cam[0]), snap(cam[2])];
      for (const rect of exposed(this.origins[layer], to, N)) this.queue.push({ rect, layer });
      this.origins[layer] = to;
    });
    if (this.queue.length) {
      const j = new ArrayBuffer(256 * this.queue.length);
      this.queue.forEach(({ rect, layer }, i) => {
        new Int32Array(j, 256 * i, 5).set([...rect, layer]);
        new Float32Array(j, 256 * i + 20, 1)[0] = CELLS[layer];
        new Float32Array(j, 256 * i + 32, 16).set(this.exits);
      });
      eng.queue.writeBuffer(this.jobs, 0, j);
    }

    // View distance falls with speed: motion blur hides the difference and the frame stays cheap.
    const speed = Math.hypot(...s.camera.vel);
    const want = 1 - 0.36 * smoothstep(12, 55, speed);
    this.reach = f.cut ? want : this.reach + (want - this.reach) * damp(1.5, dt);

    // The pilot: pressing the ground when standing or lying, a pressure wave on low passes.
    const p = s.pos;
    const near = Math.hypot(p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]) < 60;
    const agl = near ? p[1] - eng.world.heightAt(p[0], p[2]) : 1e3;
    const push = near ? 1 - smoothstep(1.05, 1.6, agl) : 0;
    const v = Math.hypot(s.vel[0], s.vel[2]);
    const washOld = this.wash;
    const washWant = near ? (1 - smoothstep(2.5, 10, agl)) * smoothstep(12, 32, v) * 1.3 : 0;
    this.wash += (washWant - this.wash) * damp(9, dt);
    if (push > 0) this.pressLeft = 40;
    else this.pressLeft = Math.max(0, this.pressLeft - dt);
    const po: [number, number] = [Math.floor(p[0] / PRESS_CELL) - 64, Math.floor(p[2] / PRESS_CELL) - 64];
    const prevOrigin = this.pressOrigin ?? po;
    if (this.pressLeft > 0 || !this.pressOrigin) this.pressOrigin = po;

    const a = this.f32, b = this.i32;
    a.set(cam.map((c) => c - Math.fround(c)), 0);
    a[3] = this.reach;
    a.set(f.view.planes, 4);
    a.set([p[0] - cam[0], p[1] - cam[1], p[2] - cam[2], push], 24);
    a.set([v > 0.1 ? s.vel[0] / v : 0, v > 0.1 ? s.vel[2] / v : 1, this.wash, washOld], 28);
    b.set([...this.pressOrigin, ...prevOrigin], 32);
    a.set([eng.renderSize[1] / (2 * Math.tan(f.view.fovY / 2)), 1 - 0.45 * saturate((speed - 15) / 50), PRESS_CELL], 36);
    eng.queue.writeBuffer(this.uniform, 0, a);
  }

  /** Runs the updates. The pass has the frame group bound. */
  encode(pass: GPUComputePassEncoder) {
    if (this.queue.length) {
      pass.setPipeline(this.pipes.turf);
      this.queue.forEach(({ rect }, i) => {
        pass.setBindGroup(1, this.jobBind, [256 * i]);
        pass.dispatchWorkgroups(Math.ceil(rect[2] / 8), Math.ceil(rect[3] / 8));
      });
    }
    const pressing = this.pressLeft > 0;
    if (pressing) this.pressIndex ^= 1;
    pass.setBindGroup(2, this.writeBinds.fields[this.pressIndex]);
    pass.setPipeline(this.pipes.wind);
    pass.setBindGroup(3, this.writeBinds.wind);
    pass.dispatchWorkgroups(16, 16);
    if (pressing) {
      pass.setPipeline(this.pipes.press);
      pass.setBindGroup(3, this.writeBinds.press[this.pressIndex]);
      pass.dispatchWorkgroups(16, 16);
    }
    this.bind = this.readBinds[pressing ? this.pressIndex : 2 + this.pressIndex];
  }
}
