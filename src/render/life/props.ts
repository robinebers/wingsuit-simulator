// Solid things of a flight by hand: inflated gates under drones, and the turbines on the pack. Small meshes built here, one draw each.
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Quat, RingKind, Vec3 } from '../../game/state';
import { ringAt } from '../../sim/course';
import { lerp, qmul, qrot } from '../../sim/math';
import { worn } from '../pilot/worn';
import { seen } from './bodies';

const KINDS: Record<RingKind, number> = { gate: 0, moving: 1, gold: 2, turbo: 3, finish: 4 };
/** Words of an instance, see In in props.wgsl. */
const WORDS = 20, MAX = 96, PASSES = 1 + CASCADES;
/** Radius of the hoop's tube, metres, and the lines from the hoop up to a drone. */
const TUBE = 0.62, LINE = 2.4;
/** Where on the hoop the drones pull, radians above the horizontal. */
const PULL = [0.55, 1.2, Math.PI - 1.2, Math.PI - 0.55];
/** The turbines on the back, in the neutral flying pose. */
export const TURBINES: readonly Vec3[] = [[-0.225, 0.19, -0.1], [0.225, 0.19, -0.1]];
export const NOZZLE = 0.27;

class Mesh {
  readonly v: number[] = [];
  readonly index: number[] = [];

  private put(p: Vec3, n: Vec3, u: number, w: number, part: number) {
    this.v.push(...p, ...n, u, w, part);
  }

  /** Grid of (rows + 1) x (columns + 1) points. */
  private grid(rows: number, columns: number, at: (r: number, c: number) => [Vec3, Vec3, number, number], part: number) {
    const base = this.v.length / 9, w = columns + 1;
    for (let r = 0; r <= rows; r++) for (let c = 0; c <= columns; c++) { const [p, n, u, v] = at(r / rows, c / columns); this.put(p, n, u, v, part); }
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { const a = base + r * w + c; this.index.push(a, a + 1, a + w, a + 1, a + w + 1, a + w); }
  }

  /** Unit circle in x and y; the shader adds radius and tube. */
  hoop(): this {
    this.grid(144, 14, (r, c) => {
      const a = r * 2 * Math.PI, b = c * 2 * Math.PI, x = Math.cos(a), y = Math.sin(a);
      return [[x, y, 0], [x * Math.cos(b), y * Math.cos(b), Math.sin(b)], r, c];
    }, 0);
    return this;
  }

  /** Turned around z (or y): radius at places along the axis. */
  lathe(profile: [number, number][], part: number, at: Vec3 = [0, 0, 0], axis: 'z' | 'y' = 'z', around = 20): this {
    const rows = profile.length - 1;
    this.grid(rows, around, (r, c) => {
      const i = Math.round(r * rows), [z, radius] = profile[i], [z0, r0] = profile[Math.max(i - 1, 0)], [z1, r1] = profile[Math.min(i + 1, rows)];
      const a = c * 2 * Math.PI, l = Math.hypot(z1 - z0, r1 - r0) || 1, out = (z1 - z0) / l, up = -(r1 - r0) / l, x = Math.cos(a), y = Math.sin(a);
      return axis === 'z'
        ? [[at[0] + x * radius, at[1] + y * radius, at[2] + z], [x * out, y * out, up], r, c]
        : [[at[0] + x * radius, at[1] + z, at[2] + y * radius], [x * out, up, y * out], r, c];
    }, part);
    return this;
  }

  /** Box with its long side along `to - from`. `uv` marks the hub of a rotor blade. */
  bar(from: Vec3, to: Vec3, wide: number, high: number, part: number, uv: [number, number] = [0, 0]): this {
    const d = to.map((v, i) => v - from[i]) as Vec3, l = Math.hypot(...d), z = d.map((v) => v / l) as Vec3;
    const up: Vec3 = Math.abs(z[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const x: Vec3 = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]], n = Math.hypot(...x);
    for (let i = 0; i < 3; i++) x[i] /= n;
    const y: Vec3 = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    const point = (a: number, b: number, c: number) => from.map((v, i) => v + x[i] * a * wide + y[i] * b * high + z[i] * c * l) as Vec3;
    for (const [nx, ny, nz, q] of [[1, 0, 0, [[1, -1, 0], [1, 1, 0], [1, 1, 1], [1, -1, 1]]], [-1, 0, 0, [[-1, -1, 0], [-1, 1, 0], [-1, 1, 1], [-1, -1, 1]]], [0, 1, 0, [[-1, 1, 0], [1, 1, 0], [1, 1, 1], [-1, 1, 1]]], [0, -1, 0, [[-1, -1, 0], [1, -1, 0], [1, -1, 1], [-1, -1, 1]]], [0, 0, 1, [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]], [0, 0, -1, [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]]] as [number, number, number, number[][]][]) {
      const base = this.v.length / 9, normal = [0, 1, 2].map((i) => x[i] * nx + y[i] * ny + z[i] * nz) as Vec3;
      for (const [a, b, c] of q) this.put(point(a, b, c), normal, uv[0], uv[1], part);
      this.index.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return this;
  }
}

function droneMesh(): Mesh {
  const m = new Mesh();
  m.lathe([[-0.17, 0.02], [-0.16, 0.24], [-0.06, 0.4], [0.06, 0.38], [0.15, 0.2], [0.17, 0.02]], 2, [0, 0, 0], 'y', 24);
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const hx = x * 0.92, hz = z * 0.92;
    m.bar([x * 0.2, 0, z * 0.2], [hx, 0.05, hz], 0.045, 0.035, 1);
    m.lathe([[-0.05, 0.02], [-0.04, 0.09], [0.12, 0.08], [0.13, 0.02]], 1, [hx, 0.05, hz], 'y', 12);
    m.lathe([[-0.05, 0.6], [0.05, 0.6], [0.05, 0.57], [-0.05, 0.57], [-0.05, 0.6]], 1, [hx, 0.16, hz], 'y', 28);
    m.bar([hx - 0.55, 0.2, hz], [hx + 0.55, 0.2, hz], 0.045, 0.006, 3, [hx, hz]);
  }
  m.lathe([[0, 0.01], [0.02, 0.05], [0.06, 0.04], [0.07, 0.005]], 4, [0.3, 0.05, 0.25], 'y', 10);
  m.lathe([[0, 0.01], [0.02, 0.05], [0.06, 0.04], [0.07, 0.005]], 4, [-0.3, 0.05, 0.25], 'y', 10);
  // The line down to the hoop.
  return m.bar([0, -LINE, 0], [0, -0.1, 0], 0.018, 0.018, 1);
}

/** A small jet engine, -z forward: bell mouth, cowl, open nozzle with its cone, and the arm to the pack. */
function turbineMesh(side: number): Mesh {
  const m = new Mesh();
  m.lathe([[-0.2, 0.052], [-0.232, 0.06], [-0.245, 0.072], [-0.235, 0.084], [-0.205, 0.088]], 5, [0, 0, 0], 'z', 28);
  m.lathe([[-0.195, 0.012], [-0.2, 0.054]], 1, [0, 0, 0], 'z', 28);
  m.lathe([[-0.235, 0.002], [-0.225, 0.016], [-0.18, 0.022]], 5, [0, 0, 0], 'z', 14);
  m.lathe([[-0.21, 0.087], [-0.12, 0.094], [0.06, 0.092], [0.13, 0.082]], 6, [0, 0, 0], 'z', 28);
  m.lathe([[0.125, 0.08], [0.19, 0.074], [NOZZLE, 0.056], [NOZZLE, 0.05], [0.2, 0.064]], 5, [0, 0, 0], 'z', 28);
  m.lathe([[0.2, 0.064], [0.17, 0.03], [0.2, 0.024], [0.25, 0.002]], 7, [0, 0, 0], 'z', 20);
  m.bar([-side * 0.05, -0.02, -0.06], [-side * 0.15, -0.075, -0.06], 0.035, 0.014, 1);
  return m.bar([-side * 0.05, -0.02, 0.06], [-side * 0.15, -0.075, 0.06], 0.035, 0.014, 1);
}

/** Rotation of three rows as a quaternion. */
export function rowsToQuat(m: ArrayLike<number>, out: Quat): Quat {
  const a = m[0], e = m[5], i = m[10], t = a + e + i;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; out[3] = s / 4; out[0] = (m[9] - m[6]) / s; out[1] = (m[2] - m[8]) / s; out[2] = (m[4] - m[1]) / s; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; out[3] = (m[9] - m[6]) / s; out[0] = s / 4; out[1] = (m[1] + m[4]) / s; out[2] = (m[2] + m[8]) / s; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; out[3] = (m[2] - m[8]) / s; out[0] = (m[1] + m[4]) / s; out[1] = s / 4; out[2] = (m[6] + m[9]) / s; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; out[3] = (m[4] - m[1]) / s; out[0] = (m[2] + m[8]) / s; out[1] = (m[6] + m[9]) / s; out[2] = s / 4; }
  return out;
}

/** A place on the pack, given in the neutral flying pose, relative to the pilot's root and turned with him. */
export function onPack(quat: Readonly<Quat>, p: Readonly<Vec3>, out: Vec3): Vec3 {
  const m = worn.pack;
  return qrot(out, quat, [0, 4, 8].map((r) => m[r] * p[0] + m[r + 1] * p[1] + m[r + 2] * p[2] + m[r + 3]) as Vec3);
}

interface Built { vertices: GPUBuffer; index: GPUBuffer; count: number; first: number[]; number: number[] }
interface Offer { mesh: string; key: string; pos: Vec3; quat: Quat; reach: number; size: number; thick: number; look: [number, number, number, number] }

export class Props {
  private readonly meshes = new Map<string, Built>();
  private readonly data = new Float32Array(MAX * PASSES * WORDS);
  private instances!: GPUBuffer;
  private main!: GPURenderPipeline;
  private shadow!: GPURenderPipeline;
  /** Where everything was in the last frame, by its name. */
  private before = new Map<string, { pos: Vec3; quat: Quat }>();

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device, none = d.createBindGroupLayout({ label: 'empty', entries: [] });
    const f = (shaderLocation: number, offset: number, format: GPUVertexFormat): GPUVertexAttribute => ({ shaderLocation, offset, format });
    const buffers: GPUVertexBufferLayout[] = [
      { arrayStride: 36, attributes: [f(0, 0, 'float32x3'), f(1, 12, 'float32x3'), f(2, 24, 'float32x2'), f(3, 32, 'uint32')] },
      { arrayStride: WORDS * 4, stepMode: 'instance', attributes: [f(4, 0, 'float32x4'), f(5, 16, 'float32x3'), f(6, 28, 'float32'), f(7, 32, 'float32x4'), f(8, 48, 'float32x3'), f(9, 60, 'float32'), f(10, 64, 'float32x4')] },
    ];
    const module = eng.shader('render/life/props.wgsl', { SHADOW: false }), depth = eng.shader('render/life/props.wgsl', { SHADOW: true });
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    [this.main, this.shadow] = await Promise.all([
      d.createRenderPipelineAsync({
        label: 'life props', layout: eng.pipelineLayout(eng.layouts.frame, none), vertex: { module, entryPoint: 'vs', buffers },
        fragment: { module, entryPoint: 'fs', targets: GBUFFER_FORMATS.map((format) => ({ format })) }, primitive, depthStencil: OPAQUE_DEPTH,
      }),
      d.createRenderPipelineAsync({
        label: 'life prop shadows', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass), vertex: { module: depth, entryPoint: 'vs', buffers }, primitive, depthStencil: OPAQUE_DEPTH,
      }),
    ]);
  }

  init(eng: Engine): void {
    for (const [name, m] of Object.entries({ hoop: new Mesh().hoop(), drone: droneMesh(), left: turbineMesh(-1), right: turbineMesh(1) })) {
      const bytes = new ArrayBuffer(m.v.length * 4), f = new Float32Array(bytes), u = new Uint32Array(bytes);
      m.v.forEach((v, i) => (i % 9 === 8 ? (u[i] = v) : (f[i] = v)));
      this.meshes.set(name, {
        vertices: eng.buffer(`life ${name}`, f, GPUBufferUsage.VERTEX), index: eng.buffer(`life ${name} index`, new Uint32Array(m.index), GPUBufferUsage.INDEX),
        count: m.index.length, first: [], number: [],
      });
    }
    this.instances = eng.buffer('life props', this.data.byteLength, GPUBufferUsage.VERTEX);
  }

  private gather(f: FrameInfo): Offer[] {
    const { state: s, view } = f, c = s.course, out: Offer[] = [];
    if (!c.rings.length || s.autopilot || s.phase === 'loading') return out;
    if (s.phase !== 'title')
      for (let i = Math.max(0, c.next - 3); i < Math.min(c.rings.length, c.next + 10); i++) {
        const r = c.rings[i], pos = ringAt(r, c.clock, [0, 0, 0]), far = Math.hypot(pos[0] - view.pos[0], pos[1] - view.pos[1], pos[2] - view.pos[2]);
        if (far > 2600) continue;
        pos[1] += 0.22 * Math.sin(c.clock * 1.1 + i * 2);
        // -z looks along the flight through it, x is level.
        const [a, b, d] = r.dir, quat: Quat = [0, 0, 0, 1], yaw = Math.atan2(-a, -d), pitch = Math.asin(b);
        qmul(quat, [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)], [Math.sin(pitch / 2), 0, 0, Math.cos(pitch / 2)]);
        const next = i === c.next, light = next ? 0.75 + 0.25 * Math.sin(c.clock * 9) : c.marks[i] === 3 ? 0.05 : 0.4;
        const kind = KINDS[r.kind];
        out.push({ mesh: 'hoop', key: `hoop ${i}`, pos, quat, reach: r.r + 1, size: r.r + TUBE, thick: TUBE, look: [kind, c.marks[i], light, i] });
        if (far > 700) continue;
        PULL.forEach((p, k) => {
          const on = qrot([0, 0, 0], quat, [Math.cos(p) * (r.r + TUBE), Math.sin(p) * (r.r + TUBE), 0]), sway = 0.05 * Math.sin(c.clock * 1.7 + k + i);
          out.push({
            mesh: 'drone', key: `drone ${i} ${k}`, pos: [pos[0] + on[0], pos[1] + on[1] + LINE + TUBE * 0.6, pos[2] + on[2]], quat: [sway, Math.sin(yaw / 2 + k), 0, Math.cos(yaw / 2 + k)],
            reach: LINE + 1.5, size: 1, thick: 0, look: [kind, 0, 0, (i * 4 + k) * 0.37],
          });
        });
      }
    if (worn.visible && s.phase !== 'canopy' && s.phase !== 'landed') {
      const own = rowsToQuat(worn.pack, [0, 0, 0, 1]);
      TURBINES.forEach((p, i) => {
        const at = onPack(s.quat, p, [0, 0, 0]);
        out.push({
          mesh: i ? 'right' : 'left', key: `turbine ${i}`, pos: [s.pos[0] + at[0], s.pos[1] + at[1], s.pos[2] + at[2]], quat: qmul([0, 0, 0, 1], s.quat, own),
          reach: 0.5, size: 1, thick: 0, look: [0, 0, lerp(0, 1, s.flow.burn), 0],
        });
      });
    }
    return out;
  }

  update(eng: Engine, f: FrameInfo, prevCam: Readonly<Vec3>, fresh: boolean): void {
    const offers = this.gather(f), cam = f.view.pos, now = new Map<string, { pos: Vec3; quat: Quat }>();
    for (const o of offers) now.set(o.key, { pos: o.pos, quat: o.quat });
    let at = 0;
    for (const [name, m] of this.meshes)
      for (let p = 0; p < PASSES; p++) {
        m.first[p] = at;
        const planes = p ? eng.cascades[p - 1] : null;
        if (!planes || planes.enabled)
          for (const o of offers) {
            if (o.mesh !== name || at >= MAX * PASSES) continue;
            const x = o.pos[0] - cam[0], y = o.pos[1] - cam[1], z = o.pos[2] - cam[2];
            if (planes ? o.reach < 0.8 * planes.texel || !seen(planes.planes, x, y, z, o.reach) : !seen(f.view.planes, x, y, z, o.reach)) continue;
            const was = fresh || f.cut ? o : (this.before.get(o.key) ?? o), k = at++ * WORDS;
            this.data.set(o.quat, k);
            this.data.set([x, y, z, o.size], k + 4);
            this.data.set(was.quat, k + 8);
            this.data.set([was.pos[0] - prevCam[0], was.pos[1] - prevCam[1], was.pos[2] - prevCam[2], o.thick, ...o.look], k + 12);
          }
        m.number[p] = at - m.first[p];
      }
    this.before = now;
    if (at) eng.queue.writeBuffer(this.instances, 0, this.data, 0, at * WORDS);
  }

  /** pass 0 is the camera, 1.. the shadow cascades. */
  draw(pass: GPURenderPassEncoder, which: number): void {
    let ready = false;
    for (const m of this.meshes.values()) {
      if (!m.number[which]) continue;
      if (!ready) pass.setPipeline(which ? this.shadow : this.main);
      ready = true;
      pass.setVertexBuffer(0, m.vertices);
      pass.setVertexBuffer(1, this.instances);
      pass.setIndexBuffer(m.index, 'uint32');
      pass.drawIndexed(m.count, m.number[which], 0, 0, m.first[which]);
    }
  }
}
