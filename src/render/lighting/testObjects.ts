// Test scene for the lighting: a sphere and a box of every shading model, chalet- and tree-sized blocks, a grey card and a
// flying body. `?lighttest=x,z,yaw` puts it in front of a camera at x, z that looks along yaw (degrees); default is the
// landing meadow. `?lighttest=pilot` draws only a stand-in body at the pilot's position. Loaded only with that flag.
import { GBUFFER_FORMATS, OPAQUE_DEPTH, SHADOW_FORMAT, type Module } from '../../engine/engine';
import { DEG } from '../../engine/math';
import type { Vec3 } from '../../game/state';

type Kind = 'sphere' | 'box' | 'cone';
interface Shape {
  kind: Kind;
  /** Right and forward of the anchor, height above the ground, metres. */
  at: [number, number, number];
  scale: Vec3;
  yaw?: number;
  albedo: Vec3;
  rough: number;
  shade: number;
  translucency?: number;
  custom?: number;
  bumps?: number;
  /** Metres per second to the right: the flying body. */
  fly?: number;
  /** Part of a wingsuit-sized body at the pilot's position, `at` is then the offset in the pilot's frame. */
  pilot?: boolean;
}

const MODELS: Omit<Shape, 'kind' | 'at' | 'scale'>[] = [
  { shade: 0, albedo: [0.3, 0.29, 0.27], rough: 0.9 },
  { shade: 0, albedo: [0.5, 0.08, 0.06], rough: 0.25 },
  { shade: 1, albedo: [0.86, 0.88, 0.91], rough: 0.7, translucency: 0.8, custom: 0.8, bumps: 0.12 },
  { shade: 2, albedo: [0.05, 0.09, 0.025], rough: 0.6, translucency: 0.7 },
  { shade: 3, albedo: [0.6, 0.1, 0.05], rough: 0.7, translucency: 0.6, custom: 0.6 },
  { shade: 4, albedo: [0.03, 0.08, 0.08], rough: 0.06 },
  { shade: 5, albedo: [0.55, 0.72, 0.8], rough: 0.25, translucency: 0.8, bumps: 0.1 },
  { shade: 6, albedo: [0.75, 0.74, 0.72], rough: 0.22 },
  { shade: 7, albedo: [0.02, 0.02, 0.025], rough: 0.04 },
  { shade: 8, albedo: [0.9, 0.35, 0.1], rough: 0.6, custom: 0.7 },
];

const WHITE = { shade: 0, albedo: [0.8, 0.8, 0.8] as Vec3, rough: 1, custom: 0 };

function scene(): Shape[] {
  const out: Shape[] = [];
  MODELS.forEach((m, i) => {
    out.push({ ...m, kind: 'sphere', at: [(i - 4.5) * 1.35, 8, 0.55], scale: [0.55, 0.55, 0.55] });
    out.push({ ...m, kind: 'box', at: [(i - 4.5) * 1.35, 11, 0.5], scale: [0.45, 0.5, 0.45], yaw: 0.5 });
  });
  out.push({ ...WHITE, kind: 'box', at: [-9, 9, 1], scale: [0.05, 1, 1], yaw: 0.4 });
  out.push({ ...WHITE, kind: 'box', at: [9, 10, 0.02], scale: [1.2, 0.03, 1.2] });
  // Chalets with a pole each, spruces of 18 to 27 m.
  for (const [x, z, yaw] of [[-16, 34, 0.3], [9, 46, -0.5], [34, 80, 0.9], [-50, 130, 0.1]]) {
    out.push({ kind: 'box', at: [x, z, 3.5], scale: [5, 3.5, 4], yaw, albedo: [0.2, 0.11, 0.06], rough: 0.85, shade: 0 });
    out.push({ kind: 'box', at: [x, z, 7.4], scale: [6, 0.4, 5], yaw, albedo: [0.25, 0.23, 0.22], rough: 0.9, shade: 0 });
    out.push({ kind: 'box', at: [x + 8, z - 4, 2.5], scale: [0.06, 2.5, 0.06], albedo: [0.4, 0.4, 0.4], rough: 0.6, shade: 0 });
  }
  let r = 7;
  const rnd = () => ((r = (r * 16807) % 2147483647), r / 2147483647);
  for (let i = 0; i < 90; i++) {
    const side = i % 2 ? 1 : -1;
    const z = 25 + rnd() * 420;
    const h = 9 + rnd() * 4.5;
    out.push({ kind: 'cone', at: [side * (18 + rnd() * 60 + z * 0.12), z, h], scale: [h * 0.3, h, h * 0.3], albedo: [0.035, 0.06, 0.022], rough: 0.7, shade: 2, translucency: 0.35, bumps: 0.5 });
  }
  out.push({ kind: 'box', at: [-14, 22, 9], scale: [0.9, 0.14, 0.85], albedo: [0.55, 0.08, 0.05], rough: 0.7, shade: 3, translucency: 0.1, custom: 0.4, fly: 6 });
  return out;
}

/** Torso, head, arm wings and tail wing of a pilot lying prone along -Z. */
function body(): Shape[] {
  const suit = { albedo: [0.5, 0.06, 0.04] as Vec3, rough: 0.65, shade: 3, translucency: 0.08, custom: 0.35, pilot: true };
  return [
    { ...suit, kind: 'sphere', at: [0, 0, 0], scale: [0.24, 0.15, 0.62] },
    { ...suit, kind: 'sphere', at: [0, 0.05, -0.78], scale: [0.13, 0.13, 0.16], albedo: [0.05, 0.05, 0.05], shade: 7, rough: 0.08 },
    { ...suit, kind: 'box', at: [0.52, 0, -0.1], scale: [0.36, 0.035, 0.42], albedo: [0.75, 0.72, 0.68] },
    { ...suit, kind: 'box', at: [-0.52, 0, -0.1], scale: [0.36, 0.035, 0.42], albedo: [0.75, 0.72, 0.68] },
    { ...suit, kind: 'box', at: [0, 0, 0.78], scale: [0.3, 0.03, 0.42] },
  ];
}

function mesh(kind: Kind): { v: number[]; i: number[] } {
  const v: number[] = [];
  const i: number[] = [];
  if (kind === 'box') {
    for (const [a, s] of [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]]) {
      const n = [0, 0, 0];
      n[a] = s;
      const base = v.length / 6;
      for (const [p, q] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const c = [0, 0, 0];
        c[a] = s;
        c[(a + 1) % 3] = p * s;
        c[(a + 2) % 3] = q;
        v.push(...c, ...n);
      }
      i.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { v, i };
  }
  const M = kind === 'sphere' ? 64 : 24;
  const N = kind === 'sphere' ? 32 : 1;
  for (let y = 0; y <= N; y++) {
    for (let x = 0; x <= M; x++) {
      const a = (x / M) * 2 * Math.PI;
      if (kind === 'sphere') {
        const b = (y / N) * Math.PI;
        const p = [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a)];
        v.push(...p, ...p);
      } else {
        const w = 1 - y;
        v.push(Math.cos(a) * w, y * 2 - 1, Math.sin(a) * w, Math.cos(a), 0.5, Math.sin(a));
      }
    }
  }
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < M; x++) {
      const k = y * (M + 1) + x;
      i.push(k, k + 1, k + M + 1, k + 1, k + M + 2, k + M + 1);
    }
  }
  return { v, i };
}

export default function createTestObjects(): Module {
  const flag = new URLSearchParams(location.search).get('lighttest');
  const shapes = flag === 'pilot' ? body() : scene();
  const kinds = (['sphere', 'box', 'cone'] as Kind[]).filter((k) => shapes.some((s) => s.kind === k));
  shapes.sort((a, b) => kinds.indexOf(a.kind) - kinds.indexOf(b.kind));
  const data = new Float32Array(shapes.length * 24);
  const [ax, az, yaw] = flag && flag !== 'pilot' ? flag.split(',').map(Number) : [-2531, 1726, 8];
  let gpipe: GPURenderPipeline, spipe: GPURenderPipeline, bind: GPUBindGroup, buf: GPUBuffer;
  let draws: { vb: GPUBuffer; ib: GPUBuffer; count: number; first: number; n: number }[] = [];
  let prevCam: Vec3 | null = null;
  let prevPilot: Vec3 | null = null;

  const draw = (pass: GPURenderPassEncoder) => {
    pass.setBindGroup(2, bind);
    for (const d of draws) {
      pass.setVertexBuffer(0, d.vb);
      pass.setIndexBuffer(d.ib, 'uint32');
      pass.drawIndexed(d.count, d.n, 0, 0, d.first);
    }
  };

  return {
    name: 'lighting test',
    async init(eng) {
      const d = eng.device;
      const layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }] });
      const buffers: GPUVertexBufferLayout[] = [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }];
      const gm = eng.shader('render/lighting/testObjects.wgsl');
      const sm = eng.shader('render/lighting/testObjects.wgsl', { SHADOW: true });
      [gpipe, spipe] = await Promise.all([
        d.createRenderPipelineAsync({
          label: 'lighting test', layout: eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), layout),
          vertex: { module: gm, buffers }, fragment: { module: gm, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
          primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
        }),
        d.createRenderPipelineAsync({
          label: 'lighting test shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, layout),
          vertex: { module: sm, buffers }, primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { ...OPAQUE_DEPTH, format: SHADOW_FORMAT },
        }),
      ]);
      buf = eng.buffer('lighting test', data.byteLength, GPUBufferUsage.STORAGE);
      bind = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: buf } }] });
      draws = kinds.map((k) => {
        const m = mesh(k);
        const first = shapes.findIndex((s) => s.kind === k);
        return {
          vb: eng.buffer(`test ${k}`, new Float32Array(m.v), GPUBufferUsage.VERTEX), ib: eng.buffer(`test ${k} index`, new Uint32Array(m.i), GPUBufferUsage.INDEX),
          count: m.i.length, first, n: shapes.filter((s) => s.kind === k).length,
        };
      });
    },
    update(eng, f) {
      const cam = f.view.pos;
      const prev = f.cut || !prevCam ? cam : prevCam;
      const c = Math.cos(yaw * DEG);
      const s = Math.sin(yaw * DEG);
      shapes.forEach((q, i) => {
        const place = (t: number): Vec3 => {
          const right = q.at[0] + (q.fly ? ((t * q.fly) % 28) : 0);
          const x = ax + right * c + q.at[1] * s;
          const z = az + right * s - q.at[1] * c;
          return [x, eng.world.heightAt(ax + q.at[0] * c + q.at[1] * s, az + q.at[0] * s - q.at[1] * c) + q.at[2], z];
        };
        const p = q.pilot ? f.state.pos : place(f.state.time);
        const o = f.cut ? p : q.pilot ? (prevPilot ?? p) : place(f.state.time - f.state.dt);
        data.set([
          p[0] - cam[0], p[1] - cam[1], p[2] - cam[2], (q.yaw ?? 0) - yaw * DEG,
          o[0] - prev[0], o[1] - prev[1], o[2] - prev[2], 1,
          ...q.scale, q.rough, ...q.albedo, q.shade,
          q.translucency ?? 0, q.custom ?? 0.5, q.bumps ?? 0, q.pilot ? 1 : 0, ...(q.pilot ? q.at : [0, 0, 0]), 0,
        ], i * 24);
      });
      eng.queue.writeBuffer(buf, 0, data);
      prevCam = [...cam];
      prevPilot = [...f.state.pos];
    },
    gbuffer(_eng, _f, pass) {
      pass.setPipeline(gpipe);
      draw(pass);
    },
    shadow(_eng, _f, pass) {
      pass.setPipeline(spipe);
      draw(pass);
    },
  };
}
