/**
 * The parachute: canopy, slider, lines, risers, pilot chute and bridle.
 *
 * public/pilot/canopy.glb holds the open shape and twelve more shapes of a solved opening. The GPU blends two of them; the
 * CPU repeats the same maths for the few points where lines attach and writes all lines as segments in root space.
 */
import type { GLB } from '../../engine/assets';
import type { Engine } from '../../engine/engine';
import { clamp, lerp, quat, saturate, smoothstep, v3 } from '../../engine/math';
import type { GameState, Vec3 } from '../../game/state';

interface Extras {
  slider: number[];
  grommets: Vec3[][];
  links: Vec3[];
  lines: { v: number; riser: number; rib: number; row: string }[];
  brakes: { v: number; side: number; rib: number }[];
  riserBase: Vec3[];
  bridle: number;
  chute: number;
  sliderStart: number;
}

/** Seconds of the deployment: the hand lets go, the bridle is stretched, the pack opens, the lines are stretched. */
export const THROW = 0.62;
const BRIDLE = 1.0, OPEN = 1.02, STRETCH = 1.42;
export const SEGMENT_WORDS = 16;
export const MAX_SEGMENTS = 160;
const PACK: Vec3 = [0, 0.16, -0.12];
const BRIDLE_LENGTH = 2.5;

const rgb = (r: number, g: number, b: number) => ((Math.round(Math.sqrt(r) * 255) | (Math.round(Math.sqrt(g) * 255) << 8) | (Math.round(Math.sqrt(b) * 255) << 16)) >>> 0);
const LINE = rgb(0.46, 0.44, 0.4), CONTROL = rgb(0.75, 0.13, 0.02), WEBBING = rgb(0.025, 0.026, 0.028);

export class CanopyState {
  /** Uniform block of canopy.wgsl. */
  readonly params = new ArrayBuffer(192);
  private torn = 0;
  private limp = 0;
  /** Segments of lines.wgsl, this frame and the last one. */
  readonly segments = new Float32Array(MAX_SEGMENTS * SEGMENT_WORDS);
  count = 0;
  visible = false;
  /** 0 .. 1 how empty the pack is. */
  empty = 0;
  /** False while the pilot chute handle is in the hand or gone. */
  handleOnPack = true;

  private u32 = new Uint32Array(this.segments.buffer);
  private f = new Float32Array(this.params);
  private u = new Uint32Array(this.params);
  private x: Extras;
  private base: Float32Array;
  private shapes: Float32Array[];
  private clock = 0;
  private a = 0;
  private b = 0;
  private t = 0;
  private ext = 1;
  private align = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  private brake: [number, number] = [0, 0];
  private last = new Float32Array(MAX_SEGMENTS * 6);
  private lastCount = -1;
  private down: Vec3 = [0, 0.3, 1];
  private hand: Vec3 = [0.5, 0, 0.3];

  constructor(glb: GLB, readonly total: number) {
    const m = glb.meshes.find((q) => q.name === 'canopy')!;
    this.x = m.extras as Extras;
    this.base = m.primitives[0].positions;
    this.shapes = m.primitives[0].morphs.map((q) => q.positions!);
  }

  update(s: GameState, dt: number, hands: { left: Vec3; right: Vec3 }, riserBase: [Vec3, Vec3], brake: [number, number], fresh: boolean) {
    const phase = s.phase, t = s.phaseTime, x = this.x;
    this.clock = (this.clock + dt) % 3600;
    const deploying = phase === 'deploy', hanging = phase === 'canopy', down = phase === 'landed' && s.canopy > 0;
    this.visible = (deploying && t > THROW - 0.25) || hanging || down;
    this.empty = deploying ? smoothstep(OPEN, OPEN + 0.25, t) : hanging || phase === 'landed' ? 1 : 0;
    this.handleOnPack = !(deploying && t > 0.36) && !hanging && phase !== 'landed';
    this.count = 0;
    if (!this.visible) { this.lastCount = -1; return; }

    // Which way the air carries things, in the root frame.
    const back = quat.conjugate(s.quat), air = quat.rotate(back, v3.sub(s.wind, s.vel)), speed = v3.length(air);
    const want: Vec3 = speed > 2 ? v3.scale(air, 1 / speed) : [0, 0.2, 1];
    const k = fresh || this.lastCount < 0 ? 1 : 1 - Math.exp(-dt * 6);
    this.down = v3.normalize(v3.lerp(this.down, want, k));
    if (k === 1) this.hand = [...hands.right];

    // Opening: sim value to slider height to a pair of solved shapes.
    const c = down ? 1 : clamp(s.canopy, 0, 1), fall = down ? saturate(1 - s.canopy) : 0;
    this.ext = deploying ? smoothstep(OPEN, STRETCH, t) : 1;
    let u = c < 0.12 ? lerp(-0.15, 0.0, c / 0.12) : c < 0.6 ? lerp(0, 0.42, (c - 0.12) / 0.48) : lerp(0.42, 1, (c - 0.6) / 0.4);
    if (hanging && c > 0.97) u = 1;
    // On the ground the wing overflies the pilot, tips over in front to the left, and the air leaves the cells.
    if (fall > 0) u = lerp(1, 0.3, smoothstep(0.25, 0.9, fall));
    const list = x.slider;
    let i = 0;
    while (i < list.length - 2 && list[i + 1] > u) i++;
    this.a = i;
    this.b = i + 1;
    this.t = saturate((list[i] - u) / (list[i] - list[i + 1]));

    const up = v3.normalize(v3.lerp(v3.lerp(this.down, [0, 1, 0], smoothstep(0.02, 0.55, c)), [-0.5, 0.06, -0.86], smoothstep(0.02, 0.55, fall)));
    this.setAlign(up, fall);
    this.brake = [brake[0] * (1 - fall), brake[1] * (1 - fall)];

    const f = this.f, U = this.u;
    f.set(this.align, 0);
    this.chute(s, t, deploying, fall, hands);
    U.set([this.total, this.a, this.b, x.chute], 24);
    const rough = deploying ? 1 - 0.7 * smoothstep(0.7, 1, c) : 0.12 + 0.25 * s.turbulence;
    f.set([this.t, this.ext, this.clock % 60, rough * 0.22 * (1 - 0.8 * fall)], 28);
    f.set([this.brake[0], this.brake[1], down ? -0.965 : -1e4, fall], 32);
    f.set([...PACK, s.turbulence + 0.15], 36);
    this.torn = down ? 0 : s.canopyDamage * smoothstep(0.55, 1, c);
    this.limp = hanging ? s.stall : 0;
    f.set([this.torn, 1, this.limp, 0], 40);
    f.set([x.sliderStart, hanging ? smoothstep(0.6, 2.2, t) : down ? 1 : 0, 0, 0], 44);

    // Lines ----------------------------------------------------------------------------------------------------------
    const g = (r: number): Vec3 => this.place(v3.lerp(x.grommets[this.a][r], x.grommets[this.b][r], this.t));
    const link = x.links.map((l) => this.place(l)), grom = [0, 1, 2, 3].map(g);
    const slack = fall > 0.02;
    const pairs = new Map<string, Vec3[]>();
    for (const l of x.lines) {
      const key = `${l.riser}.${l.rib}`, list = pairs.get(key) ?? [];
      list.push(this.point(l.v));
      pairs.set(key, list);
    }
    for (const [key, p] of pairs) {
      const r = Number(key[0]), mid = v3.lerp(p[0], p[1], 0.5), knot = v3.lerp(mid, grom[r], 0.34);
      this.add(p[0], knot, 0.00125, LINE);
      this.add(p[1], knot, 0.00125, LINE);
      this.add(knot, grom[r], 0.0014, LINE, slack);
    }
    for (let r = 0; r < 4; r++) if (v3.length(v3.sub(grom[r], link[r])) > 0.05) this.add(grom[r], link[r], 0.0036, LINE, slack);
    // Risers from the three-rings to the links, a pair on each side.
    for (let r = 0; r < 4; r++) this.add(link[r], riserBase[r % 2], 0.019, WEBBING);
    // Brake lines fan out to the tail and end in the hands.
    for (const side of [0, 1]) {
      const at = x.brakes.filter((q) => q.side === side).map((q) => this.point(q.v));
      const mean = v3.scale(at.reduce((s2, q) => v3.add(s2, q), [0, 0, 0] as Vec3), 1 / at.length), ring = v3.lerp(link[2 + side], riserBase[side], 0.3), knot = v3.lerp(mean, ring, 0.42);
      for (const q of at) this.add(q, knot, 0.0011, CONTROL);
      this.add(knot, ring, 0.0013, CONTROL, slack);
      if ((hanging || (deploying && c > 0.75)) && this.ext === 1) this.add(ring, side ? hands.right : hands.left, 0.0015, CONTROL);
    }
    // Bridle.
    const from = this.ext > 0 && t > OPEN || !deploying ? this.point(x.bridle) : PACK;
    if (t > THROW || !deploying) { const m = v3.addScaled(v3.lerp(from, this.chuteAt, 0.5), [0, 1, 0], 0.03 * Math.sin(this.clock * 17)); this.add(from, m, 0.0125, WEBBING); this.add(m, this.chuteAt, 0.0125, CONTROL); }

    // Previous positions for motion vectors.
    const n = this.count, S = this.segments, P = this.last, same = n === this.lastCount && !fresh;
    for (let q = 0; q < n; q++) for (let c2 = 0; c2 < 3; c2++) {
      S[q * 16 + 8 + c2] = same ? P[q * 6 + c2] : S[q * 16 + c2];
      S[q * 16 + 12 + c2] = same ? P[q * 6 + 3 + c2] : S[q * 16 + 4 + c2];
      P[q * 6 + c2] = S[q * 16 + c2];
      P[q * 6 + 3 + c2] = S[q * 16 + 4 + c2];
    }
    this.lastCount = n;
  }

  private chuteAt: Vec3 = [0, 0, 2];
  private chute(s: GameState, t: number, deploying: boolean, fall: number, hands: { right: Vec3 }) {
    const wob = 0.10 * Math.sin(this.clock * 9.0) + 0.05 * Math.sin(this.clock * 23);
    let dir = v3.normalize([this.down[0] + wob, this.down[1] + 0.08, this.down[2] + wob * 0.4]), size = 1, tall = 1;
    if (deploying && t < BRIDLE + 0.05) {
      if (t < THROW) { this.hand = [...hands.right]; this.chuteAt = v3.addScaled(this.hand, dir, 0.05); size = 0.2; tall = 0.35; }
      else {
        const k = saturate((t - THROW) / (BRIDLE - THROW)), end = v3.addScaled(PACK, dir, BRIDLE_LENGTH);
        this.chuteAt = v3.addScaled(v3.lerp(this.hand, end, k * (0.4 + 0.6 * k)), [0.25, 0.1, 0], Math.sin(k * Math.PI) * 0.8);
        size = lerp(0.2, 1, smoothstep(0.25, 0.95, k)); tall = lerp(1.6, 1, k);
      }
    } else {
      // Once the canopy flies it tows the pilot chute behind its top skin, half collapsed.
      const c = clamp(s.canopy, 0, 1), from = this.point(this.x.bridle);
      const tow = v3.normalize([wob * 0.5, 0.32, 1]);
      dir = v3.normalize(v3.lerp(dir, tow, smoothstep(0.35, 0.9, c)));
      if (fall > 0) dir = v3.normalize(v3.lerp(dir, [-0.75, 0.02, -0.65], smoothstep(0.1, 0.6, fall)));
      this.chuteAt = v3.addScaled(from, dir, BRIDLE_LENGTH);
      size = lerp(1, 0.72, smoothstep(0.5, 1, c)) * (1 - 0.45 * fall);
      if (fall > 0) this.chuteAt[1] = Math.max(this.chuteAt[1], -0.95);
    }
    const y = dir, z = v3.normalize(v3.cross(y, [1, 0.1, 0])), xx = v3.cross(y, z), o = this.chuteAt, f = this.f;
    for (let k = 0; k < 3; k++) f.set([xx[k] * size, y[k] * size * tall, z[k] * size, o[k]], 12 + k * 4);
  }

  /** Rotation that takes the lines (+Y) to `up`, about the shoulders. */
  private setAlign(up: Vec3, fall: number) {
    const o: Vec3 = [0, 0.4 - 0.9 * smoothstep(0.1, 0.5, fall), 0], c = v3.cross([0, 1, 0], up), q = quat.normalize([c[0], c[1], c[2], 1 + up[1]]);
    const x = quat.rotate(q, [1, 0, 0]), y = quat.rotate(q, [0, 1, 0]), z = quat.rotate(q, [0, 0, 1]);
    for (let k = 0; k < 3; k++) this.align.splice(k * 4, 4, x[k], y[k], z[k], o[k] - y[k] * 0.4);
  }
  private place(p: Vec3): Vec3 {
    const m = this.align, q: Vec3 = [0, 0, 0];
    for (let k = 0; k < 3; k++) q[k] = lerp(PACK[k], m[k * 4] * p[0] + m[k * 4 + 1] * p[1] + m[k * 4 + 2] * p[2] + m[k * 4 + 3], this.ext);
    const floor = this.f[34], flat = this.f[35];
    if (flat > 0) q[1] = lerp(q[1], floor + 0.05 + Math.max(q[1] - floor, 0) * 0.07, smoothstep(0.35, 0.95, flat));
    q[1] = Math.max(q[1], floor);
    return q;
  }
  /** A canopy vertex in root space, the same steps as `shape` in canopy.wgsl without the ripples. */
  private point(v: number): Vec3 {
    const o = (k: number, c: number) => (k ? this.shapes[k - 1][v * 3 + c] : 0), B = this.base;
    const p: Vec3 = [0, 1, 2].map((c) => B[v * 3 + c] + lerp(o(this.a, c), o(this.b, c), this.t)) as Vec3;
    const x = B[v * 3], z = B[v * 3 + 2], torn = this.torn * smoothstep(0.9, 2.6, x), nose = smoothstep(0.6, -1.3, z);
    if (torn > 0.001) { const e = [x - 0.35 + o(8, 0), B[v * 3 + 1] - 0.25 + o(8, 1), z + 0.25 + o(8, 2)]; for (const c of [0, 1, 2]) p[c] = lerp(p[c], e[c], 0.62 * torn); }
    p[1] -= this.limp * (0.55 * (1 - smoothstep(0, 3.2, Math.abs(x))) + 0.35 * nose);
    p[2] += this.limp * 0.45 * nose;
    const b = lerp(this.brake[0], this.brake[1], smoothstep(-0.9, 0.9, B[v * 3])) * smoothstep(0.25, 1.9, B[v * 3 + 2]);
    p[1] -= 0.62 * b * b;
    p[2] -= 0.16 * b * b;
    return this.place(p);
  }

  /** Adds a segment; a slack one hangs through in two pieces. */
  private add(a: Vec3, b: Vec3, radius: number, color: number, slack = false) {
    if (slack) { const m = v3.lerp(a, b, 0.5); m[1] = Math.max(m[1] - 0.22, Math.min(a[1], b[1], -0.96) + 0.01); this.add(a, m, radius, color); this.add(m, b, radius, color); return; }
    if (this.count >= MAX_SEGMENTS) return;
    const o = this.count++ * SEGMENT_WORDS, S = this.segments;
    S[o] = a[0]; S[o + 1] = a[1]; S[o + 2] = a[2]; S[o + 3] = radius;
    S[o + 4] = b[0]; S[o + 5] = b[1]; S[o + 6] = b[2];
    this.u32[o + 7] = color;
  }

  /** Where each three-ring sits in the bind pose, left then right. */
  get riserBase(): Vec3[] { return this.x.riserBase; }
}

/** Offsets of all shapes as snorm16 triplets with a range of 8 m, for the GPU. */
export function packShapes(eng: Engine, glb: GLB): GPUBuffer {
  const p = glb.meshes.find((m) => m.name === 'canopy')!.primitives[0], n = p.positions.length / 3, out = new Uint32Array(p.morphs.length * n * 2);
  const q = (v: number) => Math.round(clamp(v / 8, -1, 1) * 32767) & 0xffff;
  p.morphs.forEach((m, k) => {
    const d = m.positions!;
    for (let i = 0; i < n; i++) {
      out[(k * n + i) * 2] = (q(d[i * 3]) | (q(d[i * 3 + 1]) << 16)) >>> 0;
      out[(k * n + i) * 2 + 1] = q(d[i * 3 + 2]);
    }
  });
  return eng.buffer('canopy shapes', out, GPUBufferUsage.STORAGE);
}
