// Draws every solid body: people, animals, birds, trains, cars. Each frame the cast is offered body by body; what is big enough
// and visible to the camera or a shadow cascade gets a slot, a level of detail and, if it moves, a pose from the compute pass.
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import type { Pose } from './actors';
import type { LifeData, MeshDesc } from './data';

const MAX_BODIES = 640;
const MAX_JOBS = 420;
const MAX_BONES = MAX_JOBS * 2 * 28;
const THING = 24; // words, see struct Thing in solid.wgsl
const PASSES = 1 + CASCADES;
const NO_POSE = 0xffffffff;

export const FLAG_GROUND = 1;
export const FLAG_BROWN = 4;

export interface BodyMesh {
  name: string;
  index: number;
  desc: MeshDesc;
  /** Screen sizes in pixels below which the next level is used. */
  steps: [number, number, number];
}
/** Up to three layers of baked frames, blended one over the other. */
export interface Motion {
  /** Frame numbers in the mesh's table, may be fractional. */
  now: [number, number, number];
  was: [number, number, number];
  /** Shares of layers 1 and 2. */
  mixNow: [number, number];
  mixWas: [number, number];
}
export interface Body {
  mesh: BodyMesh;
  pose: Pose;
  scale: number;
  seed: number;
  flags: number;
  tint: Uint32Array;
  motion?: Motion;
  /** Metres between the points that touch the ground. */
  foot?: number;
}

const pack = (r: number, g: number, b: number) => ((Math.round(r * 255) | (Math.round(g * 255) << 8) | (Math.round(b * 255) << 16) | (255 << 24)) >>> 0);
/** Four linear colours. */
export const tints = (...c: Vec3[]): Uint32Array => Uint32Array.from({ length: 4 }, (_, i) => pack(...(c[i] ?? ([1, 1, 1] as Vec3))));

export class Bodies {
  readonly meshes = new Map<string, BodyMesh>();
  /** What the last frame drew, for tests. */
  readonly stats = { bodies: 0, poses: 0, draws: 0, triangles: 0 };
  private count = 0;
  private jobs = 0;
  private bonesUsed = 0;
  private things = new Float32Array(MAX_BODIES * THING);
  private thingsU = new Uint32Array(this.things.buffer);
  private jobF = new Float32Array(MAX_JOBS * 16);
  private jobU = new Uint32Array(this.jobF.buffer);
  private feet = new Float32Array(MAX_BODIES * 4);
  private key = new Uint16Array(MAX_BODIES);
  private mask = new Uint8Array(MAX_BODIES);
  private list = new Uint32Array(MAX_BODIES * PASSES);
  private keys = 0;
  private first!: Uint32Array;
  private number!: Uint32Array;
  private anyFeet = false;

  private buf!: Record<'things' | 'list' | 'bones' | 'jobs' | 'feet' | 'ground', GPUBuffer>;
  private main!: GPURenderPipeline;
  private shadow!: GPURenderPipeline;
  private poses!: GPUComputePipeline;
  private stand!: GPUComputePipeline;
  private bind!: GPUBindGroup;
  private computeBind!: GPUBindGroup;

  private bin!: GPUBuffer;
  private layouts!: { draw: GPUBindGroupLayout; compute: GPUBindGroupLayout };

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, C = GPUShaderStage.COMPUTE;
    const ro = (binding: number, visibility: number): GPUBindGroupLayoutEntry => ({ binding, visibility, buffer: { type: 'read-only-storage' } });
    const rw = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type: 'storage' } });
    const none = d.createBindGroupLayout({ label: 'empty', entries: [] });
    const layout = d.createBindGroupLayout({ label: 'life bodies', entries: [ro(0, V | F), ro(1, V), ro(2, V), ro(3, V)] });
    const compute = d.createBindGroupLayout({ label: 'life poses', entries: [ro(0, C), ro(1, C), rw(2), ro(3, C), rw(4)] });
    this.layouts = { draw: layout, compute };
    const buffers: GPUVertexBufferLayout[] = [{
      arrayStride: 28,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'snorm16x4' }, { shaderLocation: 1, offset: 8, format: 'snorm16x2' }, { shaderLocation: 2, offset: 12, format: 'unorm8x4' },
        { shaderLocation: 3, offset: 16, format: 'uint8x4' }, { shaderLocation: 4, offset: 20, format: 'uint8x4' }, { shaderLocation: 5, offset: 24, format: 'unorm8x4' },
      ],
    }];
    const module = eng.shader('render/life/solid.wgsl', { SHADOW: false });
    const depth = eng.shader('render/life/solid.wgsl', { SHADOW: true });
    const pal = eng.shader('render/life/palette.wgsl');
    const cl = eng.pipelineLayout(eng.layouts.frame, compute);
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    [this.main, this.shadow, this.poses, this.stand] = await Promise.all([
      d.createRenderPipelineAsync({
        label: 'life bodies', layout: eng.pipelineLayout(eng.layouts.frame, none, layout), vertex: { module, entryPoint: 'vs', buffers },
        fragment: { module, entryPoint: 'fs', targets: GBUFFER_FORMATS.map((format) => ({ format })) }, primitive, depthStencil: OPAQUE_DEPTH,
      }),
      d.createRenderPipelineAsync({
        label: 'life body shadows', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, layout), vertex: { module: depth, entryPoint: 'vs', buffers }, primitive, depthStencil: OPAQUE_DEPTH,
      }),
      d.createComputePipelineAsync({ label: 'life poses', layout: cl, compute: { module: pal, entryPoint: 'poses' } }),
      d.createComputePipelineAsync({ label: 'life feet', layout: cl, compute: { module: pal, entryPoint: 'stand' } }),
    ]);
  }

  init(eng: Engine, data: LifeData, bin: GPUBuffer): void {
    this.bin = bin;
    for (const [name, desc] of Object.entries(data.json.meshes)) this.meshes.set(name, { name, index: this.meshes.size, desc, steps: [240, 70, 16] });
    this.keys = this.meshes.size * 4;
    this.first = new Uint32Array(this.keys * PASSES);
    this.number = new Uint32Array(this.keys * PASSES);
    const d = eng.device;
    const st = GPUBufferUsage.STORAGE;
    this.buf = {
      things: eng.buffer('life bodies', this.things.byteLength, st),
      list: eng.buffer('life body lists', this.list.byteLength, st),
      bones: eng.buffer('life poses', MAX_BONES * 32, st),
      jobs: eng.buffer('life pose jobs', this.jobF.byteLength, st),
      feet: eng.buffer('life feet', this.feet.byteLength, st),
      ground: eng.buffer('life ground', MAX_BODIES * 16, st),
    };
    const b = this.buf;
    const group = (l: GPUBindGroupLayout, list: GPUBuffer[]) => d.createBindGroup({ layout: l, entries: list.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.bind = group(this.layouts.draw, [b.things, b.list, b.bones, b.ground]);
    this.computeBind = group(this.layouts.compute, [b.jobs, this.bin, b.bones, b.feet, b.ground]);
  }

  begin(): void {
    this.count = this.jobs = this.bonesUsed = 0;
    this.anyFeet = false;
  }

  /**
   * Offers one body. `y` is its elevation as the CPU knows it, for culling only.
   * `size` overrides the size used for the level of detail, `minPixels` is where it disappears.
   */
  offer(eng: Engine, f: FrameInfo, prevCam: Vec3, b: Body, pixelAngle: number, minPixels = 1.6): void {
    const animated = b.motion !== undefined && b.mesh.desc.bones !== undefined;
    if (this.count >= MAX_BODIES || (animated && (this.jobs >= MAX_JOBS || this.bonesUsed + 2 * b.mesh.desc.bones! > MAX_BONES))) return;
    const { pos, prevPos, quat, prevQuat } = b.pose;
    const cam = f.view.pos;
    const { desc, steps, index } = b.mesh;
    const r = desc.radius * b.scale;
    const x = pos[0] - cam[0], y = pos[1] - cam[1], z = pos[2] - cam[2];
    const dist = Math.sqrt(x * x + y * y + z * z);
    const px = (2 * r) / (Math.max(dist - r, 0.1) * pixelAngle);
    if (px < minPixels) return;
    const grow = r + Math.hypot(desc.center[0], desc.center[1], desc.center[2]) * b.scale;
    let mask = seen(f.view.planes, x, y, z, grow) ? 1 : 0;
    // A shadow is worth drawing while its caster covers a few texels.
    if (dist < 900)
      for (let c = 0; c < CASCADES; c++) {
        const k = eng.cascades[c];
        if (k.enabled && r > 0.8 * k.texel && seen(k.planes, x, y, z, grow)) mask |= 2 << c;
      }
    if (!mask) return;

    const lod = Math.min(px > steps[0] ? 0 : px > steps[1] ? 1 : px > steps[2] ? 2 : 3, desc.lods.length - 1);
    const i = this.count++;
    this.key[i] = index * 4 + lod;
    this.mask[i] = mask;
    const a = this.things, u = this.thingsU, o = i * THING;
    const ground = (b.flags & FLAG_GROUND) !== 0;
    a.set(quat, o);
    a[o + 4] = x; a[o + 5] = ground ? 0 : y; a[o + 6] = z; a[o + 7] = b.scale;
    a.set(prevQuat, o + 8);
    a[o + 12] = prevPos[0] - prevCam[0]; a[o + 13] = ground ? cam[1] - prevCam[1] : prevPos[1] - prevCam[1]; a[o + 14] = prevPos[2] - prevCam[2]; a[o + 15] = desc.scale;
    u[o + 16] = u[o + 17] = NO_POSE;
    a[o + 18] = b.seed; u[o + 19] = b.flags;
    u.set(b.tint, o + 20);
    const e = i * 4;
    this.feet[e] = pos[0]; this.feet[e + 1] = pos[2]; this.feet[e + 2] = cam[1]; this.feet[e + 3] = ground ? (b.foot ?? 0.5) : 0;
    this.anyFeet ||= ground;
    if (b.motion && desc.bones) {
      const j = this.jobs++ * 16, m = b.motion;
      this.jobU[j] = desc.bones; this.jobU[j + 1] = desc.frames! / 4; this.jobU[j + 2] = this.bonesUsed; this.jobF[j + 3] = desc.tscale!;
      this.jobF.set(m.now, j + 4); this.jobF.set(m.was, j + 8);
      this.jobF[j + 12] = m.mixNow[0]; this.jobF[j + 13] = m.mixNow[1]; this.jobF[j + 14] = m.mixWas[0]; this.jobF[j + 15] = m.mixWas[1];
      u[o + 16] = this.bonesUsed; u[o + 17] = this.bonesUsed + desc.bones;
      this.bonesUsed += 2 * desc.bones;
    }
  }

  /** Sorts what was offered into one draw per mesh, level and pass, and uploads it. */
  end(eng: Engine): void {
    const n = this.count, { first, number, list, key, mask } = this;
    number.fill(0);
    for (let i = 0; i < n; i++) for (let p = 0; p < PASSES; p++) if (mask[i] & (1 << p)) number[p * this.keys + key[i]]++;
    let at = 0;
    for (let k = 0; k < first.length; k++) { first[k] = at; at += number[k]; number[k] = 0; }
    for (let i = 0; i < n; i++) for (let p = 0; p < PASSES; p++) if (mask[i] & (1 << p)) { const k = p * this.keys + key[i]; list[first[k] + number[k]++] = i; }
    this.stats.bodies = n; this.stats.poses = this.jobs; this.stats.draws = this.stats.triangles = 0;
    if (!n) return;
    const q = eng.queue;
    q.writeBuffer(this.buf.things, 0, this.things, 0, n * THING);
    q.writeBuffer(this.buf.list, 0, list, 0, at);
    if (this.jobs) q.writeBuffer(this.buf.jobs, 0, this.jobF, 0, this.jobs * 16);
    // Always the whole array: slots behind the last body must not keep old feet.
    if (this.anyFeet) { this.feet.fill(0, n * 4); q.writeBuffer(this.buf.feet, 0, this.feet); }
  }

  prepare(eng: Engine, f: FrameInfo): void {
    if (!this.jobs && !this.anyFeet) return;
    const p = f.encoder.beginComputePass({ label: 'life poses', timestampWrites: eng.profiler.pass('life') });
    p.setBindGroup(0, eng.bind.frame);
    p.setBindGroup(1, this.computeBind);
    if (this.jobs) { p.setPipeline(this.poses); p.dispatchWorkgroups(1, this.jobs); }
    if (this.anyFeet) { p.setPipeline(this.stand); p.dispatchWorkgroups(Math.ceil(this.count / 16)); }
    p.end();
  }

  /** pass 0 is the camera, 1.. the shadow cascades. */
  draw(pass: GPURenderPassEncoder, which: number): void {
    let ready = false;
    for (const m of this.meshes.values())
      for (let lod = 0; lod < m.desc.lods.length; lod++) {
        const k = which * this.keys + m.index * 4 + lod;
        const n = this.number[k];
        if (!n) continue;
        if (!ready) {
          pass.setPipeline(which ? this.shadow : this.main);
          pass.setBindGroup(2, this.bind);
          pass.setIndexBuffer(this.bin, 'uint16');
          ready = true;
        }
        const l = m.desc.lods[lod];
        pass.setVertexBuffer(0, this.bin, l.vertices, l.vertexCount * 28);
        pass.drawIndexed(l.indexCount, n, l.indices / 2, 0, this.first[k]);
        this.stats.draws++;
        this.stats.triangles += (l.indexCount / 3) * n;
      }
  }
}

/** Sphere against camera-relative planes that point inside. */
export function seen(planes: Float32Array, x: number, y: number, z: number, r: number): boolean {
  for (let i = 0; i < planes.length; i += 4) if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < -r) return false;
  return true;
}
