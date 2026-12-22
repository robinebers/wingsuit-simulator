// Where everything alive is. Pure functions of the life clock over baked paths, so a flight replayed from its start meets the
// same gliders at the same places. The only thing with a memory is a flock that was startled.
//
// For the sim and the sound engine:
//   actors()   positions, velocities and radii right now (valid after the life module's update, empty while loading)
//   herds()    middle of every herd, for cowbells
//   lifeClock  t in seconds, starts again with every 'reset' event. Set it to the recorded value to replay a flight.
//              rate 0 holds everything still (tests).
import { clamp, quat, smoothstep, v3 } from '../../engine/math';
import type { GameState, Quat, Vec3 } from '../../game/state';
import type { FlockDesc, GliderDesc, LifeData } from './data';

export type ActorKind = 'canopy' | 'glider pilot' | 'chough' | 'swift' | 'train' | 'bus' | 'car' | 'cow' | 'person';

export interface Actor {
  kind: ActorKind;
  /** Stable while the game runs. */
  id: number;
  /** Middle of the body, world metres. */
  pos: Vec3;
  /** m/s */
  vel: Vec3;
  /** Metres. A canopy is 9 m wide and 3 m high, its sphere is a compromise. */
  radius: number;
  /** Direction it faces, for trains and cars the direction of travel. */
  forward: Vec3;
  /** Half length along `forward` for trains, buses and cars, 0 for everything round. */
  halfLength: number;
}

const list: Actor[] = [];
let herdCenters: Vec3[] = [];

export const actors = (): readonly Actor[] => list;
export const herds = (): readonly Vec3[] => herdCenters;
export const lifeClock = { t: 0, rate: 1 };

const G = 9.81;
const add = (kind: ActorKind, radius: number, halfLength = 0): Actor => {
  const a: Actor = { kind, id: list.length, pos: [0, 0, 0], vel: [0, 0, 0], radius, forward: [0, 0, -1], halfLength };
  list.push(a);
  return a;
};

// Baked paths ------------------------------------------------------------------------------------------------------------

/** Position, velocity and acceleration on a periodic cubic B-spline. Control point k of this curve starts at base + k * stride. */
const S = { p: [0, 0, 0] as Vec3, v: [0, 0, 0] as Vec3, a: [0, 0, 0] as Vec3 };
function spline(path: Float32Array, n: number, stride: number, base: number, t: number, rate: number): void {
  let s = (t * rate) % n;
  if (s < 0) s += n;
  const i = Math.floor(s);
  const f = s - i;
  const g = 1 - f;
  const k0 = base + ((i + n - 1) % n) * stride;
  const k1 = base + (i % n) * stride;
  const k2 = base + ((i + 1) % n) * stride;
  const k3 = base + ((i + 2) % n) * stride;
  const p0 = (g * g * g) / 6, p1 = (3 * f * f * f - 6 * f * f + 4) / 6, p2 = (-3 * f * f * f + 3 * f * f + 3 * f + 1) / 6, p3 = (f * f * f) / 6;
  const v0 = (-g * g * rate) / 2, v1 = ((3 * f * f - 4 * f) * rate) / 2, v2 = ((-3 * f * f + 2 * f + 1) * rate) / 2, v3_ = (f * f * rate) / 2;
  const r2 = rate * rate;
  for (let c = 0; c < 3; c++) {
    const a = path[k0 + c], b = path[k1 + c], d = path[k2 + c], e = path[k3 + c];
    S.p[c] = p0 * a + p1 * b + p2 * d + p3 * e;
    S.v[c] = v0 * a + v1 * b + v2 * d + v3_ * e;
    S.a[c] = (g * a + (3 * f - 2) * b + (1 - 3 * f) * d + f * e) * r2;
  }
}

/** Something with a place, an attitude and what they were one frame ago. */
export interface Pose {
  pos: Vec3;
  quat: Quat;
  prevPos: Vec3;
  prevQuat: Quat;
}
const pose = (): Pose => ({ pos: [0, 0, 0], quat: [0, 0, 0, 1], prevPos: [0, 0, 0], prevQuat: [0, 0, 0, 1] });
const remember = (p: Pose): void => {
  for (let i = 0; i < 3; i++) p.prevPos[i] = p.pos[i];
  for (let i = 0; i < 4; i++) p.prevQuat[i] = p.quat[i];
};

// Paragliders ------------------------------------------------------------------------------------------------------------

export interface Glider extends Pose {
  desc: GliderDesc;
  path: Float32Array;
  scale: number;
  /** Trailing edge pulled down in metres: left, right; and one frame ago. */
  brake: [number, number, number, number];
  /** Radians, positive to the right. */
  bank: number;
  /** 0 .. 1 how rough the air is for this wing. */
  rough: number;
  seed: number;
  /** False while bad weather keeps it on the ground. */
  flying: boolean;
  /** 0 .. 1 how much weather this pilot puts up with. */
  nerve: number;
  /** Highest point of its round: it stays below the clouds. */
  top: number;
  wing: Actor;
  pilot: Actor;
}

function updateGlider(g: Glider, t: number, dt: number, rate: number, gust: number): void {
  spline(g.path, g.desc.n, 3, 0, t + g.desc.phase, rate);
  const [vx, vy, vz] = S.v;
  const yaw = Math.atan2(vx, -vz);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const speed = Math.hypot(vx, vz);
  const bank = Math.atan((S.a[0] * c + S.a[2] * s) / G);
  // The wing swings a little over the pilot, more in rough air and when it climbs.
  const w = g.seed * 50;
  const rough = clamp(0.15 + 0.45 * gust + 0.18 * Math.max(vy, 0) + 0.2 * Math.sin(t * 0.11 + w), 0.1, 1);
  const roll = bank + rough * (0.035 * Math.sin(t * 1.31 + w) + 0.02 * Math.sin(t * 2.17 + w * 2));
  const pitch = 0.02 + 0.12 * Math.atan2(vy, speed) + rough * (0.035 * Math.sin(t * 1.73 + w * 3) + 0.02 * Math.sin(t * 0.77 + w));
  g.pos[0] = S.p[0]; g.pos[1] = S.p[1]; g.pos[2] = S.p[2];
  g.quat = quat.fromYawPitchRoll(yaw, pitch, roll);
  g.bank = bank;
  g.rough = rough;
  g.brake[2] = g.brake[0];
  g.brake[3] = g.brake[1];
  // Both hands hold a little brake, the inner one pulls.
  const idle = 0.05 + 0.025 * Math.sin(t * 0.9 + w);
  const work = 0.03 * rough * Math.sin(t * 2.3 + w * 5);
  g.brake[0] = clamp(idle + work + 0.62 * Math.max(-bank, 0), 0, 0.42);
  g.brake[1] = clamp(idle - work + 0.62 * Math.max(bank, 0), 0, 0.42);
  const up = quat.rotate(g.quat, [0, 1, 0]), was = quat.rotate(g.prevQuat, [0, 1, 0]);
  const swing = dt > 0.001 ? (6.2 * g.scale) / dt : 0;
  for (let i = 0; i < 3; i++) {
    g.wing.vel[i] = S.v[i] + (up[i] - was[i]) * swing;
    g.pilot.vel[i] = S.v[i];
    g.wing.pos[i] = S.p[i] + up[i] * 6.2 * g.scale;
    g.pilot.pos[i] = S.p[i];
  }
  g.wing.forward = g.pilot.forward = [s, 0, -c];
}

/** Takes a glider that is not flying out of the list of obstacles. */
export function ground(g: Glider): void {
  for (const a of [g.wing, g.pilot]) { a.pos[1] = -1e5; a.vel[0] = a.vel[1] = a.vel[2] = 0; }
}

// Birds ------------------------------------------------------------------------------------------------------------------

export interface Bird extends Pose {
  flock: Flock;
  index: number;
  seed: number;
  /** 0 gliding .. 1 beating hard, 0 .. 1 wings folded; now and one frame ago. */
  beat: number;
  fold: number;
  prevBeat: number;
  prevFold: number;
  /** Radians, positive to the right. */
  bank: number;
  /** Where it flees to when startled: metres in world axes. */
  flee: Vec3;
  actor: Actor;
}
export interface Flock {
  desc: FlockDesc;
  path: Float32Array;
  state: Uint8Array;
  birds: Bird[];
  center: Vec3;
  /** Clock time of the last fright. */
  startled: number;
}

const FLEE_OUT = 2.6; // s to get away
const FLEE_BACK = 9; // s until the flock starts to gather again
const FLEE_END = 20;

const fleeing = (x: number): number => smoothstep(0, FLEE_OUT, x) * (1 - smoothstep(FLEE_BACK, FLEE_END, x));

function startle(f: Flock, state: GameState, t: number, rate: number): void {
  f.startled = t;
  const p = state.pos, speed = Math.max(v3.length(state.vel), 1), dir = v3.scale(state.vel, 1 / speed);
  for (const b of f.birds) {
    // Where the bird would be when the pilot comes past, and how far from the line of flight that is.
    const soon = clamp(v3.dot(v3.sub(b.pos, p), dir) / speed, 0.3, 3);
    spline(f.path, f.desc.samples, f.desc.n * 3, b.index * 3, t + soon, rate);
    const to = v3.sub(S.p, p);
    let side = v3.addScaled(to, dir, -v3.dot(to, dir));
    const d = v3.length(side);
    const r = (k: number) => Math.sin(b.seed * 1000 + k * 37.7);
    side = d > 0.5 ? v3.scale(side, 1 / d) : v3.normalize([dir[2] + 0.3 * r(1), 0.4, -dir[0] + 0.3 * r(2)]);
    // Away from that line, a bit up, everyone in a slightly different direction.
    const go = v3.normalize([side[0] + 0.22 * r(3), side[1] + 0.18 + 0.15 * r(4), side[2] + 0.22 * r(5)]);
    const gain = Math.max(v3.dot(go, side), 0.5) * Math.max(fleeing(soon), 0.12);
    b.flee = v3.scale(go, Math.min(Math.max((13 + 6 * r(6)) * clamp(1.4 - d / 50, 0.3, 1.1), (9 - d) / gain), 30));
  }
}

function updateFlock(f: Flock, t: number, dt: number, rate: number, state: GameState): void {
  const n = f.desc.n;
  const count = f.desc.samples;
  const since = t - f.startled;
  // Displacement of a startled flock and its speed.
  let e = 0, de = 0;
  if (since >= 0 && since < FLEE_END) {
    e = fleeing(since);
    de = (fleeing(since + 0.05) - fleeing(since - 0.05)) / 0.1;
  }
  let s = (t * rate) % count;
  if (s < 0) s += count;
  const i0 = Math.floor(s), i1 = (i0 + 1) % count, u = s - i0;
  let cx = 0, cy = 0, cz = 0;
  for (const b of f.birds) {
    remember(b);
    b.prevBeat = b.beat;
    b.prevFold = b.fold;
    spline(f.path, count, n * 3, b.index * 3, t, rate);
    const k0 = (i0 * n + b.index) * 2, k1 = (i1 * n + b.index) * 2;
    b.beat = (f.state[k0] * (1 - u) + f.state[k1] * u) / 255;
    b.fold = (f.state[k0 + 1] * (1 - u) + f.state[k1 + 1] * u) / 255;
    if (since >= 0 && since < 5) {
      b.beat = Math.max(b.beat, 1 - smoothstep(3, 5, since));
      b.fold *= smoothstep(3, 5, since);
    }
    const p = b.pos, v = b.actor.vel;
    for (let c = 0; c < 3; c++) {
      p[c] = S.p[c] + b.flee[c] * e;
      v[c] = S.v[c] + b.flee[c] * de;
      b.actor.pos[c] = p[c];
    }
    cx += p[0]; cy += p[1]; cz += p[2];
    const speed = Math.max(v3.length(v), 0.1);
    const yaw = Math.atan2(v[0], -v[2]);
    const c = Math.cos(yaw), sn = Math.sin(yaw);
    // Lift stands across the flight and carries weight plus turn.
    const bank = Math.atan2(S.a[0] * c + S.a[2] * sn, Math.max(S.a[1] + G, 4));
    const climb = Math.asin(clamp(v[1] / speed, -0.95, 0.95));
    b.bank += (clamp(bank, -1.3, 1.3) - b.bank) * (dt > 0 ? Math.min(1, dt * 9) : 1);
    b.quat = quat.fromYawPitchRoll(yaw, climb * 0.85 + 0.07 * (1 - b.fold), b.bank);
    b.actor.forward[0] = v[0] / speed; b.actor.forward[1] = v[1] / speed; b.actor.forward[2] = v[2] / speed;
  }
  f.center[0] = cx / n; f.center[1] = cy / n; f.center[2] = cz / n;

  // Something big and fast on a line towards the flock: gone before it arrives.
  const speed = v3.length(state.vel);
  if (speed > 8 && (since < 0 || since > FLEE_END)) {
    const to = v3.sub(f.center, state.pos);
    const ahead = v3.dot(to, state.vel) / speed;
    const off = Math.sqrt(Math.max(v3.dot(to, to) - ahead * ahead, 0));
    if (ahead > -20 && ahead < 22 + speed * 1.25 && off < 45) startle(f, state, t, rate);
  }
}

// Tracks -----------------------------------------------------------------------------------------------------------------

/** A line with evenly spaced points. */
export interface Track {
  pts: Float32Array;
  step: number;
  count: number;
  length: number;
}
/** Point on a track, s in metres from its start, clamped to its ends. */
export function pointAt(tr: Track, s: number, out: Vec3): Vec3 {
  const q = clamp(s / tr.step, 0, tr.count - 1.001);
  const i = Math.floor(q), f = q - i, k = i * 3;
  for (let c = 0; c < 3; c++) out[c] = tr.pts[k + c] * (1 - f) + tr.pts[k + 3 + c] * f;
  return out;
}

export interface Vehicle extends Pose {
  mesh: 'railcar' | 'bus' | 'hatch' | 'estate';
  livery: string;
  seed: number;
  /** Metres driven, turns the wheels; now and one frame ago. */
  odo: number;
  prevOdo: number;
  /** False in tunnels and while waiting out of sight. */
  visible: boolean;
  /** True on a bridge, where the ground raster is far below. */
  bridge: boolean;
  actor: Actor;
}

/** Trains -----------------------------------------------------------------------------------------------------------------
 * Every train shuttles on its own section between two stations with a passing loop, so none ever meets another head-on. */
interface Train {
  track: Track;
  cars: Vehicle[];
  speed: number;
  dwell: number;
  phase: number;
  tunnels: [number, number][];
}
const CAR = 14.95; // m from car to car
const BOGIE = 9.2;
const ACCEL = 0.32;

/** Place and speed on a run of length L that starts and ends at rest, `t` seconds after departure. */
function run(t: number, L: number, v: number): [number, number] {
  const ta = v / ACCEL, da = 0.5 * v * ta, T = (L - 2 * da) / v + 2 * ta;
  if (t <= 0) return [0, 0];
  if (t >= T) return [L, 0];
  if (t < ta) return [0.5 * ACCEL * t * t, ACCEL * t];
  if (t > T - ta) return [L - 0.5 * ACCEL * (T - t) ** 2, ACCEL * (T - t)];
  return [da + v * (t - ta), v];
}

const P0: Vec3 = [0, 0, 0], P1: Vec3 = [0, 0, 0];
/** Puts a vehicle on two points of its track, `base` metres apart, `side` metres to the right of the line. */
function onTrack(v: Vehicle, tr: Track, s: number, base: number, side: number, dir: number, speed: number): void {
  pointAt(tr, s + (dir * base) / 2, P0);
  pointAt(tr, s - (dir * base) / 2, P1);
  const f = v3.sub(P0, P1);
  const l = Math.hypot(f[0], f[2]) || 1;
  v.pos[0] = (P0[0] + P1[0]) / 2 - (f[2] / l) * side;
  v.pos[1] = (P0[1] + P1[1]) / 2;
  v.pos[2] = (P0[2] + P1[2]) / 2 + (f[0] / l) * side;
  v.quat = quat.lookAlong(f);
  const n = v3.normalize(f);
  for (let c = 0; c < 3; c++) { v.actor.pos[c] = v.pos[c]; v.actor.forward[c] = n[c]; v.actor.vel[c] = n[c] * speed; }
  v.actor.pos[1] += 1.6;
}

function updateTrain(tr: Train, t: number): void {
  const train = tr.cars.length * CAR, L = tr.track.length - train - 8;
  const travel = (L - tr.speed ** 2 / ACCEL) / tr.speed + (2 * tr.speed) / ACCEL;
  const period = 2 * (travel + tr.dwell);
  let u = (t + tr.phase * period) % period;
  if (u < 0) u += period;
  const back = u > travel + tr.dwell;
  const [d, v] = run(back ? u - travel - tr.dwell : u, L, tr.speed);
  const s = 4 + train / 2 + (back ? L - d : d);
  tr.cars.forEach((c, i) => {
    remember(c);
    c.prevOdo = c.odo;
    const at = s + (i - (tr.cars.length - 1) / 2) * CAR;
    onTrack(c, tr.track, at, BOGIE, 0, 1, back ? -v : v);
    c.odo = at;
    c.visible = !tr.tunnels.some(([a, b]) => at > a - 4 && at < b + 4);
  });
}

// Road traffic: everybody drives the same speeds, only at other times, so nobody ever runs into the one in front. -----------

interface Drive {
  vehicle: Vehicle;
  start: number;
  dir: 1 | -1;
  base: number;
}

// Everything together ----------------------------------------------------------------------------------------------------

export class Actors {
  readonly gliders: Glider[] = [];
  readonly flocks: Flock[] = [];
  readonly vehicles: Vehicle[] = [];
  private readonly trains: Train[] = [];
  private readonly drives: Drive[] = [];
  private road?: Track;
  /** Metres along the road after n seconds of driving. */
  private roadAt: Float32Array = new Float32Array(2);
  private gliderRate = 1;
  private birdRate = 1;

  constructor(
    readonly data: LifeData,
    private readonly groundAt: (x: number, z: number) => number,
  ) {
    list.length = 0;
    const { gliders, birds, ground, lines } = data.json;
    if (gliders) {
      this.gliderRate = gliders.rate;
      gliders.list.forEach((desc, i) => {
        const tandem = desc.kind === 'tandem';
        const path = data.f32(desc.path, desc.n * 3);
        let top = 0;
        for (let k = 1; k < path.length; k += 3) top = Math.max(top, path[k]);
        this.gliders.push({
          ...pose(), desc, path, top, scale: tandem ? 1.2 : 1, brake: [0.05, 0.05, 0.05, 0.05], bank: 0, rough: 0.4,
          seed: (i * 0.618 + 0.13) % 1, flying: true, nerve: (tandem ? 0.36 : 0.40) + (tandem ? 0.12 : 0.32) * ((i * 0.618 + 0.4) % 1), wing: add('canopy', tandem ? 4.6 : 3.9), pilot: add('glider pilot', tandem ? 0.9 : 0.7),
        });
      });
    }
    if (birds) {
      this.birdRate = birds.rate;
      for (const desc of birds.list) {
        const f: Flock = {
          desc, path: data.f32(desc.path, desc.n * desc.samples * 3), state: data.u8(desc.state, desc.n * desc.samples * 2), birds: [], center: [...desc.center], startled: -1e9,
        };
        for (let i = 0; i < desc.n; i++)
          f.birds.push({
            ...pose(), flock: f, index: i, seed: (i * 0.754877 + this.flocks.length * 0.31 + 0.07) % 1, beat: 0, fold: 0, prevBeat: 0, prevFold: 0, bank: 0, flee: [0, 0, 0],
            actor: add(desc.kind, desc.kind === 'chough' ? 0.3 : 0.2),
          });
        this.flocks.push(f);
      }
    }
    if (lines) this.buildTraffic(lines);
    herdCenters = (ground?.herds ?? []).map((h) => h.center);
  }

  private vehicle(mesh: Vehicle['mesh'], livery: string, seed: number): Vehicle {
    const half = { railcar: 7.3, bus: 5.95, hatch: 2.14, estate: 2.33 }[mesh];
    const kind = mesh === 'railcar' ? 'train' : mesh === 'bus' ? 'bus' : 'car';
    const v: Vehicle = { ...pose(), mesh, livery, seed, odo: 0, prevOdo: 0, visible: true, bridge: false, actor: add(kind, mesh === 'railcar' || mesh === 'bus' ? 1.6 : 1, half) };
    this.vehicles.push(v);
    return v;
  }

  private buildTraffic(lines: NonNullable<LifeData['json']['lines']>): void {
    lines.list.forEach((l, i) => {
      const track: Track = { pts: this.data.f32(l.points, l.count * 3), step: l.step, count: l.count, length: (l.count - 1) * l.step };
      if (l.kind === 'rail') {
        const cars = Array.from({ length: l.cars ?? 1 }, (_, k) => this.vehicle('railcar', l.livery ?? 'wab', (i * 0.37 + k * 0.11) % 1));
        this.trains.push({ track, cars, speed: l.speed ?? 6, dwell: l.dwell ?? 45, phase: (0.12 + i * 0.29) % 1, tunnels: l.tunnels ?? [] });
      } else {
        this.road = track;
        const clock = this.data.f32(lines.roadClock, l.count);
        const seconds = Math.floor(clock[l.count - 1]);
        this.roadAt = new Float32Array(seconds + 1);
        for (let s = 0, k = 0; s <= seconds; s++) {
          while (k < l.count - 2 && clock[k + 1] < s) k++;
          this.roadAt[s] = (k + clamp((s - clock[k]) / (clock[k + 1] - clock[k]), 0, 1)) * l.step;
        }
        const plan: [Vehicle['mesh'], number, 1 | -1][] = [
          ['hatch', 20, 1], ['estate', 74, 1], ['bus', 215, 1], ['hatch', 238, 1], ['estate', 330, 1], ['estate', 45, -1], ['hatch', 130, -1], ['hatch', 141, -1], ['estate', 290, -1], ['hatch', 402, -1],
        ];
        const bases = { hatch: 2.7, estate: 2.93, bus: 6.1, railcar: BOGIE };
        plan.forEach(([mesh, start, dir], k) => this.drives.push({ vehicle: this.vehicle(mesh, mesh, (k * 0.618 + 0.21) % 1), start, dir, base: bases[mesh] }));
      }
    });
  }

  /** Metres along the road and speed after `u` seconds of driving: a smooth curve through one value per second. */
  private along(u: number): [number, number] {
    const a = this.roadAt, n = a.length - 1, i = Math.min(Math.floor(u), n - 1), f = u - i, g = 1 - f;
    const p1 = a[i], p2 = a[i + 1], p0 = i > 0 ? a[i - 1] : 2 * p1 - p2, p3 = i < n - 1 ? a[i + 2] : 2 * p2 - p1;
    return [
      (g * g * g * p0 + (3 * f * f * f - 6 * f * f + 4) * p1 + (-3 * f * f * f + 3 * f * f + 3 * f + 1) * p2 + f * f * f * p3) / 6,
      (-g * g * p0 + (3 * f * f - 4 * f) * p1 + (-3 * f * f + 2 * f + 1) * p2 + f * f * p3) / 2,
    ];
  }

  private updateDrive(d: Drive, t: number): void {
    const v = d.vehicle, road = this.road!, n = this.roadAt.length - 1;
    const total = n + 34;
    let u = (t + d.start) % total;
    if (u < 0) u += total;
    remember(v);
    v.prevOdo = v.odo;
    v.visible = u < n;
    const [s, speed] = this.along(d.dir > 0 ? Math.min(u, n) : n - Math.min(u, n));
    onTrack(v, road, s, d.base, 1.35, d.dir, v.visible ? speed : 0);
    v.actor.pos[1] -= 0.8;
    v.odo = d.dir * s;
    v.bridge = v.pos[1] - this.groundAt(v.pos[0], v.pos[2]) > 0.5;
  }

  /** Moves everything to the clock's time. `jump` drops the memory of the last frame. */
  update(state: GameState, dt: number, jump: boolean): void {
    const t = lifeClock.t;
    if (jump) for (const f of this.flocks) f.startled = -1e9;
    for (const g of this.gliders) {
      remember(g);
      updateGlider(g, t, jump ? 0 : dt, this.gliderRate, state.weather.gust);
      if (jump) remember(g), ((g.brake[2] = g.brake[0]), (g.brake[3] = g.brake[1]));
    }
    for (const f of this.flocks) {
      updateFlock(f, t, jump ? 0 : dt, this.birdRate, state);
      if (jump) for (const b of f.birds) remember(b), ((b.prevBeat = b.beat), (b.prevFold = b.fold));
    }
    for (const tr of this.trains) updateTrain(tr, t);
    for (const d of this.drives) this.updateDrive(d, t);
    if (jump) for (const v of this.vehicles) remember(v), (v.prevOdo = v.odo);
  }
}

/** Registers something that stands or walks on the ground. */
export const addGroundActor = (kind: 'cow' | 'person', x: number, y: number, z: number): Actor => {
  const a = add(kind, kind === 'cow' ? 0.9 : 0.5);
  a.pos = [x, y + (kind === 'cow' ? 1 : 0.9), z];
  return a;
};
