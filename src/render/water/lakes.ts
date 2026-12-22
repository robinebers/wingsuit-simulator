/** Small mountain lakes and reservoirs: flat sheets with wind ripples in the G-buffer. The big lakes belong to terrain. */
import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Lake } from './hydro';

type P2 = [number, number];
interface Sheet { first: number; count: number; x: number; y: number; z: number; r: number }

const area = (r: P2[]) => r.reduce((s, p, i) => s + (r[(i + r.length - 1) % r.length][0] * p[1] - p[0] * r[(i + r.length - 1) % r.length][1]), 0) / 2;

/** Cuts a simple polygon into triangles by clipping ears. The lakes have at most a few hundred corners. */
export function triangulate(ring: P2[]): P2[] {
  let r = ring.filter((p, i) => Math.hypot(p[0] - ring[(i + 1) % ring.length][0], p[1] - ring[(i + 1) % ring.length][1]) > 0.02);
  if (r.length < 3) return [];
  if (area(r) < 0) r = [...r].reverse();
  const cross = (a: P2, b: P2, c: P2) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const out: P2[] = [];
  const idx = r.map((_, i) => i);
  let guard = idx.length * idx.length;
  while (idx.length > 3 && guard-- > 0) {
    let cut = false;
    for (let i = 0; i < idx.length; i++) {
      const a = r[idx[(i + idx.length - 1) % idx.length]], b = r[idx[i]], c = r[idx[(i + 1) % idx.length]];
      if (cross(a, b, c) <= 1e-9) continue;
      if (idx.some((k) => { const p = r[k]; return p !== a && p !== b && p !== c && cross(a, b, p) >= 0 && cross(b, c, p) >= 0 && cross(c, a, p) >= 0; })) continue;
      out.push(a, b, c);
      idx.splice(i, 1);
      cut = true;
      break;
    }
    // Numerically flat rest: drop a corner instead of looping forever.
    if (!cut) idx.splice(0, 1);
  }
  if (idx.length === 3) out.push(r[idx[0]], r[idx[1]], r[idx[2]]);
  return out;
}

/** Replaces every corner by two points on its edges. */
const round = (r: P2[]) =>
  r.flatMap((p, i) => {
    const q = r[(i + 1) % r.length];
    return [[p[0] * 0.75 + q[0] * 0.25, p[1] * 0.75 + q[1] * 0.25], [p[0] * 0.25 + q[0] * 0.75, p[1] * 0.25 + q[1] * 0.75]] as P2[];
  });

export class Lakes {
  private pipe!: GPURenderPipeline;
  private vb!: GPUBuffer;
  private layout!: GPUBindGroupLayout;
  private group!: GPUBindGroup;
  readonly sheets: Sheet[] = [];
  private seen: Sheet[] = [];

  constructor(private eng: Engine, private uniform: GPUBuffer) {}

  init(lakes: Lake[]) {
    const { eng } = this;
    const v: number[] = [];
    for (const l of lakes) {
      // Map outlines are simplified, shores are not: cut the corners twice.
      const ring = round(round(l.rings[0].map((p) => [p[0], p[1]] as P2)));
      const tri = triangulate(ring);
      if (!tri.length) continue;
      const xs = ring.map((p) => p[0]), zs = ring.map((p) => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
      this.sheets.push({ first: v.length / 4, count: tri.length, x: (x0 + x1) / 2, y: l.y, z: (z0 + z1) / 2, r: Math.hypot(x1 - x0, z1 - z0) / 2 + 1 });
      for (const p of tri) v.push(p[0], l.y, p[1], Math.sqrt(l.area));
    }
    this.vb = eng.buffer('lakes', new Float32Array(v), GPUBufferUsage.VERTEX);
    this.group = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.uniform } }] });
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    this.layout = d.createBindGroupLayout({ label: 'lakes', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }] });
    const module = eng.shader('render/water/lake.wgsl');
    this.pipe = await d.createRenderPipelineAsync({
      label: 'lakes', layout: eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), this.layout),
      vertex: { module, buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
      fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
    });
  }

  update(f: FrameInfo) {
    const { pos, planes } = f.view;
    this.seen = this.sheets.filter((s) => {
      const x = s.x - pos[0], y = s.y - pos[1], z = s.z - pos[2];
      if (y > 0 || Math.hypot(x, y, z) > s.r * 900) return false;
      for (let i = 0; i < 20; i += 4) if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < -s.r) return false;
      return true;
    });
  }

  gbuffer(pass: GPURenderPassEncoder) {
    if (!this.seen.length) return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(2, this.group);
    pass.setVertexBuffer(0, this.vb);
    for (const s of this.seen) pass.draw(s.count, 1, s.first);
  }
}
