/** Ropes, wires and moving cabins from public/world/lines.bin.gz. */
import { loadPacked } from '../../engine/assets';
import { GBUFFER_FORMATS, HDR_FORMAT, OPAQUE_DEPTH, SHADOW_FORMAT, TRANSPARENT_DEPTH, boxVisible, type Engine, type FrameInfo } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import { CABINS, CABIN_TYPES, cabinMesh, type CabinType } from './cabins';

interface Cars { mode: 'shuttle' | 'loop'; type: string; capacity: number; count: number; speed: number; dwell?: number; spacing?: number }
/** A part of the list of points. */
interface Path { first: number; count: number }
interface Line { id: number; kind: string; name: string | null; ropes: number[]; lanes: (Path & { length: number })[]; cars?: Cars }
interface LinesFile { lines: Line[]; ropes: (Path & { role: string; r: number })[] }

const ROLES = ['track', 'haul', 'carry', 'phase', 'earth'];
const SEGMENT = 32;
/** Bytes per cabin instance: position and yaw now and last frame, look, swing. */
const CAR = 64;
const REACH = 6000;

/** Colours below the windows and of the stripe, sRGB 0xBBGGRR. */
const rgb = (hex: number) => ((hex & 0xff) << 16) | (hex & 0xff00) | (hex >> 16);
const LIVERY: [RegExp, number, number][] = [
  [/Schilthorn|Birg|Stechelberg|Gimmelwald/, 0x23262a, 0xe0a81c],
  [/Wengen/, 0x1c3a78, 0xc9a24a],
  [/Mürrenbahn/, 0xd9d7d0, 0x8a2a20],
  [/Eiger/, 0x15171a, 0x8f959b],
  [/Männlichen/, 0x22262b, 0x2f7f8c],
  [/Isenfluh/, 0xa32a22, 0xe6e2d8],
];

interface Lane { p: Float64Array; s: Float64Array; length: number }
interface Car { lane: Lane; type: number; look: [number, number]; speed: number; at: (t: number) => number; heading: number; phase: number; prev: [number, number, number, number]; door: number }

/** Shuttle position 0..length at time t: dwell, accelerate, cruise, brake, dwell, return. */
function shuttle(length: number, speed: number, dwell: number) {
  const a = 0.32;
  const ramp = speed / a;
  const reach = Math.min(speed * ramp, length);
  const v = Math.sqrt(reach * a);
  const tr = v / a;
  const cruise = (length - reach) / v;
  const trip = 2 * tr + cruise;
  const go = (t: number) => (t < tr ? 0.5 * a * t * t : t < tr + cruise ? reach / 2 + (t - tr) * v : length - 0.5 * a * Math.max(trip - t, 0) ** 2);
  const period = 2 * (trip + dwell);
  return (t: number) => {
    const u = ((t % period) + period) % period;
    if (u < trip) return go(u);
    if (u < trip + dwell) return length;
    return u < 2 * trip + dwell ? length - go(u - trip - dwell) : 0;
  };
}

function sample(l: Lane, s: number, out: Float64Array) {
  let lo = 0, hi = l.s.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (l.s[m] <= s) lo = m; else hi = m; }
  const t = Math.min(Math.max((s - l.s[lo]) / (l.s[hi] - l.s[lo] || 1), 0), 1);
  for (let k = 0; k < 3; k++) out[k] = l.p[lo * 3 + k] + (l.p[hi * 3 + k] - l.p[lo * 3 + k]) * t;
  out[3] = l.p[hi * 3] - l.p[lo * 3];
  out[4] = l.p[hi * 3 + 2] - l.p[lo * 3 + 2];
}

export class Lines {
  private origins!: Float32Array<ArrayBuffer>;
  private anchors: Vec3[] = [];
  private boxes: { min: Vec3; max: Vec3; first: number; count: number }[] = [];
  private originBuf!: GPUBuffer;
  private segments!: GPUBuffer;
  private layout!: GPUBindGroupLayout;
  private bind!: GPUBindGroup;
  private solid!: GPURenderPipeline;
  private thin!: GPURenderPipeline;
  private carPipe!: GPURenderPipeline;
  private carDepth!: GPURenderPipeline;
  private houses!: GPUBindGroup;
  private meshes: { v: GPUBuffer; i: GPUBuffer; count: number }[] = [];
  private cars: Car[] = [];
  private carBuf!: GPUBuffer;
  private carData!: ArrayBuffer;
  private carF32!: Float32Array;
  private carU32!: Uint32Array;
  private readonly carRange: [number, number][] = CABIN_TYPES.map(() => [0, 0]);
  private readonly point = new Float64Array(5);
  private clock = 0;
  private prevCam: Vec3 = [0, 0, 0];
  private started = false;
  /** `sample`: per cabin type the one farthest from its stations, x, y, z, yaw. For tests. */
  readonly stats = { ropes: 0, cars: 0, sample: {} as Record<string, number[]> };

  /** cars.wgsl shares data.wgsl, so the cabins are drawn with the bind group of the houses. */
  async pipelines(eng: Engine, houses: GPUBindGroupLayout) {
    const { device } = eng;
    this.layout = device.createBindGroupLayout({ label: 'ropes', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }] });
    const none = device.createBindGroupLayout({ entries: [] });
    const strip: GPUVertexBufferLayout = {
      arrayStride: SEGMENT, stepMode: 'instance',
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32' }, { shaderLocation: 2, offset: 16, format: 'float32x3' }, { shaderLocation: 3, offset: 28, format: 'uint32' }],
    };
    const mesh: GPUVertexBufferLayout = {
      arrayStride: 36,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 3, offset: 24, format: 'float32x2' }, { shaderLocation: 2, offset: 32, format: 'uint32' }],
    };
    const car: GPUVertexBufferLayout = {
      arrayStride: CAR, stepMode: 'instance',
      attributes: [{ shaderLocation: 4, offset: 0, format: 'float32x4' }, { shaderLocation: 5, offset: 16, format: 'float32x4' }, { shaderLocation: 6, offset: 32, format: 'uint32x4' }, { shaderLocation: 7, offset: 48, format: 'float32x2' }],
    };
    const targets = GBUFFER_FORMATS.map((format) => ({ format }));
    const solidModule = eng.shader('render/buildings/ropes.wgsl', { FORWARD: false });
    const thinModule = eng.shader('render/buildings/ropes.wgsl', { FORWARD: true });
    const carModule = eng.shader('render/buildings/cars.wgsl', { DEPTH: false });
    const depthModule = eng.shader('render/buildings/cars.wgsl', { DEPTH: true });
    const cull: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
    const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
    [this.solid, this.thin, this.carPipe, this.carDepth] = await Promise.all([
      device.createRenderPipelineAsync({
        label: 'ropes', layout: eng.pipelineLayout(eng.layouts.frame, none, this.layout), vertex: { module: solidModule, buffers: [strip] },
        fragment: { module: solidModule, targets }, primitive: { topology: 'triangle-strip' }, depthStencil: OPAQUE_DEPTH,
      }),
      device.createRenderPipelineAsync({
        label: 'thin ropes', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout), vertex: { module: thinModule, buffers: [strip] },
        fragment: { module: thinModule, targets: [{ format: HDR_FORMAT, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-strip' }, depthStencil: TRANSPARENT_DEPTH,
      }),
      device.createRenderPipelineAsync({
        label: 'cabins', layout: eng.pipelineLayout(eng.layouts.frame, none, houses), vertex: { module: carModule, buffers: [mesh, car] },
        fragment: { module: carModule, targets }, primitive: cull, depthStencil: OPAQUE_DEPTH,
      }),
      device.createRenderPipelineAsync({
        label: 'cabins shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass), vertex: { module: depthModule, buffers: [mesh, car] },
        primitive: cull, depthStencil: { ...OPAQUE_DEPTH, format: SHADOW_FORMAT, depthBias: -2, depthBiasSlopeScale: -2 },
      }),
    ]);
  }

  async init(eng: Engine, houses: GPUBindGroup) {
    const { device } = eng;
    const { data, about } = await loadPacked('records', 'lines.bin.gz', { shared: true }), file: LinesFile = about, points = new Float32Array(data.buffer, 0, about.at[1] / 4);
    const path = (p: Path) => points.subarray(p.first * 3, (p.first + p.count) * 3);
    const total = file.ropes.reduce((n, r) => n + r.count - 1, 0);
    const buf = new ArrayBuffer(total * SEGMENT);
    const f = new Float32Array(buf), u = new Uint32Array(buf);
    let n = 0;
    for (const l of file.lines) {
      const first = n;
      const o = Array.from(path(file.ropes[l.ropes[0]]).subarray(0, 3), Math.round) as Vec3;
      const min: Vec3 = [1e9, 1e9, 1e9], max: Vec3 = [-1e9, -1e9, -1e9];
      for (const ri of l.ropes) {
        const r = file.ropes[ri], p = path(r);
        for (let i = 0; i + 5 < p.length; i += 3, n++) {
          const k = (n * SEGMENT) / 4;
          for (let c = 0; c < 3; c++) {
            f[k + c] = p[i + c] - o[c];
            f[k + 4 + c] = p[i + 3 + c] - o[c];
            min[c] = Math.min(min[c], p[i + c], p[i + 3 + c]);
            max[c] = Math.max(max[c], p[i + c], p[i + 3 + c]);
          }
          f[k + 3] = r.r;
          u[k + 7] = this.anchors.length | (Math.max(ROLES.indexOf(r.role), 0) << 16);
        }
      }
      this.anchors.push(o);
      this.boxes.push({ min, max, first, count: n - first });
      if (l.cars) this.addCars(l, l.cars, path);
    }
    this.cars.sort((a, b) => a.type - b.type);
    this.segments = eng.buffer('ropes', new Uint8Array(buf), GPUBufferUsage.VERTEX);
    this.origins = new Float32Array(this.anchors.length * 4);
    this.originBuf = eng.buffer('rope origins', this.origins.byteLength, GPUBufferUsage.STORAGE);
    this.carData = new ArrayBuffer(Math.max(this.cars.length, 1) * CAR);
    this.carF32 = new Float32Array(this.carData);
    this.carU32 = new Uint32Array(this.carData);
    this.carBuf = eng.buffer('cabins', this.carData.byteLength, GPUBufferUsage.VERTEX);
    for (const t of CABIN_TYPES) {
      const m = cabinMesh(t);
      this.meshes.push({ v: eng.buffer(`cabin ${t}`, new Uint8Array(m.vertices), GPUBufferUsage.VERTEX), i: eng.buffer(`cabin ${t} index`, m.indices, GPUBufferUsage.INDEX), count: m.indices.length });
    }

    this.bind = device.createBindGroup({ label: 'ropes', layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.originBuf } }] });
    this.houses = houses;
  }

  private addCars(l: Line, c: Cars, path: (p: Path) => Float32Array) {
    const type = CABIN_TYPES.indexOf((c.type === 'tram' || c.type === 'cabin8' || c.type === '3s' || c.type === 'gondola' ? c.type : '') as CabinType);
    if (type < 0) return; // chairlifts and T-bars stand still in summer, their chairs are parked
    const lanes = l.lanes.map((q): Lane => {
      const p = Float64Array.from(path(q)), s = new Float64Array(p.length / 3);
      for (let i = 1; i < s.length; i++) s[i] = s[i - 1] + Math.hypot(p[i * 3] - p[i * 3 - 3], p[i * 3 + 1] - p[i * 3 - 2], p[i * 3 + 2] - p[i * 3 - 1]);
      return { p, s, length: s[s.length - 1] };
    });
    const paint = LIVERY.find(([re]) => re.test(l.name ?? ''));
    const look: [number, number] = [rgb(paint?.[1] ?? 0x8c2f28), rgb(paint?.[2] ?? 0xd8d4c8)];
    const add = (lane: Lane, at: (t: number) => number, heading: number, i: number) =>
      this.cars.push({ lane, type, look, speed: c.speed, at, heading, phase: (l.id * 7.3 + i * 2.1) % 6.28, prev: [0, 0, 0, 0], door: Math.round(CABINS[CABIN_TYPES[type]].half[2] * 10 + CABINS[CABIN_TYPES[type]].half[0] * 10) });
    if (c.mode === 'shuttle') {
      lanes.slice(0, c.count).forEach((lane, i) => {
        const go = shuttle(lane.length, c.speed, c.dwell ?? 60);
        const offset = l.id * 41;
        add(lane, i ? (t) => lane.length - go(t + offset) : (t) => go(t + offset), 0, i);
      });
    } else {
      const loop = lanes[0].length + lanes[1].length;
      for (let i = 0; i < c.count; i++) {
        const start = (i / c.count) * loop;
        // up on lane 0, down on lane 1: the car changes lane inside the station
        const pos = (t: number) => (start + t * c.speed) % loop;
        const half = lanes[0].length;
        add(lanes[0], (t) => { const s = pos(t); return s < half ? s : -1; }, 0, i);
        add(lanes[1], (t) => { const s = pos(t); return s < half ? -1 : loop - s; }, Math.PI, i);
      }
    }
  }

  update(eng: Engine, f: FrameInfo) {
    const [x, y, z] = f.view.pos;
    this.anchors.forEach((a, i) => { this.origins[i * 4] = a[0] - x; this.origins[i * 4 + 1] = a[1] - y; this.origins[i * 4 + 2] = a[2] - z; });
    eng.queue.writeBuffer(this.originBuf, 0, this.origins);

    if (!f.state.paused) this.clock += f.dt * f.state.timeScale;
    const { carF32: data, carU32: look, point: p } = this;
    for (const r of this.carRange) r[0] = r[1] = 0;
    let n = 0;
    let type = -1;
    let best = 0;
    for (const c of this.cars) {
      if (c.type !== type) { type = c.type; best = 0; this.carRange[type][0] = n; }
      const s = c.at(this.clock);
      if (s < 0) { c.prev[3] = NaN; continue; }
      sample(c.lane, s, p);
      const yaw = Math.atan2(p[3], -p[4]) + c.heading;
      const free = Math.min(s, c.lane.length - s);
      if (free > best) { best = free; this.stats.sample[CABIN_TYPES[type]] = [p[0], p[1], p[2], yaw]; }
      const known = this.started && !f.cut && Number.isFinite(c.prev[3]);
      const near = Math.hypot(p[0] - x, p[1] - y, p[2] - z) < REACH;
      if (near) {
        const o = (n * CAR) / 4;
        data.set([p[0] - x, p[1] - y, p[2] - z, yaw], o);
        if (known) data.set([c.prev[0] - this.prevCam[0], c.prev[1] - this.prevCam[1], c.prev[2] - this.prevCam[2], c.prev[3]], o + 4);
        else data.copyWithin(o + 4, o, o + 4);
        look.set([c.look[0], c.look[1], c.type, c.door], o + 8);
        const sway = Math.min(f.state.weather?.windSpeed ?? 3, 20) * 0.0022;
        data.set([Math.sin(this.clock * 0.9 + c.phase) * sway, Math.sin(this.clock * 0.7 + c.phase * 1.7) * sway * 0.6], o + 12);
        n++;
        this.carRange[type][1]++;
      }
      c.prev[0] = p[0]; c.prev[1] = p[1]; c.prev[2] = p[2]; c.prev[3] = yaw;
    }
    this.prevCam = [x, y, z];
    this.started = true;
    this.stats.cars = n;
    if (n) eng.queue.writeBuffer(this.carBuf, 0, this.carData, 0, n * CAR);
  }

  private drawCars(pass: GPURenderPassEncoder) {
    pass.setVertexBuffer(1, this.carBuf);
    this.carRange.forEach(([first, count], t) => {
      if (!count) return;
      pass.setVertexBuffer(0, this.meshes[t].v);
      pass.setIndexBuffer(this.meshes[t].i, 'uint32');
      pass.drawIndexed(this.meshes[t].count, count, 0, 0, first);
    });
  }

  private drawRopes(pass: GPURenderPassEncoder, f: FrameInfo) {
    const [x, y, z] = f.view.pos;
    pass.setBindGroup(2, this.bind);
    pass.setVertexBuffer(0, this.segments);
    this.stats.ropes = 0;
    for (const b of this.boxes) {
      const lo: Vec3 = [b.min[0] - x, b.min[1] - y - 8, b.min[2] - z];
      const hi: Vec3 = [b.max[0] - x, b.max[1] - y, b.max[2] - z];
      if (!boxVisible(f.view.planes, lo, hi)) continue;
      pass.draw(4, b.count, 0, b.first);
      this.stats.ropes += b.count;
    }
  }

  shadow(pass: GPURenderPassEncoder, texel: number) {
    if (texel > 0.8 || !this.stats.cars) return;
    pass.setPipeline(this.carDepth);
    this.drawCars(pass);
  }

  gbuffer(pass: GPURenderPassEncoder, f: FrameInfo) {
    pass.setPipeline(this.carPipe);
    pass.setBindGroup(2, this.houses);
    this.drawCars(pass);
    pass.setPipeline(this.solid);
    this.drawRopes(pass, f);
  }

  transparent(pass: GPURenderPassEncoder, f: FrameInfo) {
    pass.setPipeline(this.thin);
    this.drawRopes(pass, f);
  }
}
