// Who is on stage: turns the actors into bodies with a mesh, colours and a motion, and offers them for drawing.
import type { Engine, FrameInfo } from '../../engine/engine';
import { clamp, damp, quat, smoothstep } from '../../engine/math';
import type { World } from '../../engine/world';
import type { GameState, Vec3 } from '../../game/state';
import { addGroundActor, lifeClock, pointAt, type Actor, type Actors, type Bird, type Glider, type Track, type Vehicle } from './actors';
import { FLAG_BROWN, FLAG_GROUND, tints, type Bodies, type Body, type BodyMesh, type Motion } from './bodies';
import type { ClipDesc, LifeData } from './data';

const still = (): Motion => ({ now: [0, 0, 0], was: [0, 0, 0], mixNow: [0, 0], mixWas: [0, 0] });
/** Frame of a looping clip `s` seconds in. */
const loop = (c: ClipDesc, s: number): number => {
  const n = c.frames - 1;
  const f = (s * c.fps) % n;
  return c.start + (f < 0 ? f + n : f);
};
const frac = (x: number): number => x - Math.floor(x);

// Colours, linear -------------------------------------------------------------------------------------------------------

const JACKETS: Vec3[] = [[0.42, 0.03, 0.025], [0.02, 0.09, 0.30], [0.55, 0.22, 0.02], [0.03, 0.03, 0.035], [0.04, 0.22, 0.20], [0.22, 0.24, 0.25], [0.30, 0.40, 0.05], [0.10, 0.05, 0.20]];
const SHIRTS: Vec3[] = [[0.60, 0.59, 0.56], [0.45, 0.05, 0.05], [0.05, 0.16, 0.32], [0.10, 0.11, 0.12], [0.22, 0.34, 0.30], [0.55, 0.38, 0.10], [0.42, 0.14, 0.18]];
const TROUSERS: Vec3[] = [[0.13, 0.11, 0.075], [0.045, 0.05, 0.055], [0.07, 0.085, 0.13], [0.20, 0.17, 0.12], [0.06, 0.065, 0.045]];
const SKINS: Vec3[] = [[0.50, 0.295, 0.21], [0.42, 0.235, 0.155], [0.56, 0.35, 0.26], [0.24, 0.125, 0.075]];
const HELMETS: Vec3[] = [[0.72, 0.72, 0.70], [0.03, 0.03, 0.035], [0.55, 0.05, 0.03], [0.70, 0.45, 0.03], [0.10, 0.25, 0.45], [0.25, 0.26, 0.27]];
const PODS: Vec3[] = [[0.035, 0.036, 0.04], [0.05, 0.055, 0.065], [0.02, 0.05, 0.11], [0.07, 0.07, 0.07]];
const ACCENTS: Vec3[] = [[0.55, 0.05, 0.03], [0.60, 0.30, 0.02], [0.30, 0.45, 0.04], [0.05, 0.25, 0.50], [0.45, 0.45, 0.44]];
const PAINTS: Vec3[] = [[0.42, 0.43, 0.44], [0.62, 0.62, 0.60], [0.022, 0.023, 0.025], [0.10, 0.105, 0.11], [0.025, 0.06, 0.14], [0.30, 0.025, 0.02], [0.16, 0.17, 0.17]];
/** Lower body, upper body, line, roof. */
const LIVERIES: Record<string, [Vec3, Vec3, Vec3, Vec3]> = {
  wab: [[0.018, 0.105, 0.050], [0.60, 0.40, 0.075], [0.60, 0.40, 0.075], [0.13, 0.135, 0.14]],
  blm: [[0.25, 0.062, 0.032], [0.55, 0.46, 0.26], [0.55, 0.46, 0.26], [0.16, 0.165, 0.17]],
  jb: [[0.36, 0.022, 0.020], [0.40, 0.030, 0.026], [0.62, 0.60, 0.55], [0.20, 0.205, 0.21]],
  bus: [[0.78, 0.47, 0.008], [0.42, 0.015, 0.015], [1, 1, 1], [1, 1, 1]],
};
const pick = <T>(list: readonly T[], seed: number, k: number): T => list[Math.floor(frac(seed * 97.31 + k * 0.61803) * list.length)];

// Roles ------------------------------------------------------------------------------------------------------------------

interface Flyer { body: Body; bird: Bird; beat: ClipDesc; glide: ClipDesc; fold: ClipDesc; rate: number }
interface Cow { body: Body; idle: ClipDesc; alert: ClipDesc; offset: number; rate: number; herd: Herd }
interface Herd { center: Vec3; /** 0 .. 1 how much something overhead has their attention, now and one frame ago. */ look: number; was: number }
interface Walker { body: Body; clip: ClipDesc; stride: number; track: Track; closed: boolean; start: number; speed: number; dir: 1 | -1; side: number; actor: Actor; phase: number }
interface Watcher { body: Body; idle: ClipDesc; watch: ClipDesc; offset: number; home: number; yaw: number; look: number; was: number; up: number; wasUp: number; range: number }
interface Driver { body: Body; vehicle: Vehicle; roll?: ClipDesc; round: number }

export class Cast {
  private readonly birds: Flyer[] = [];
  private readonly pilots: { body: Body; glider: Glider; clip: ClipDesc }[] = [];
  private readonly cows: Cow[] = [];
  private readonly herds: Herd[] = [];
  private readonly walkers: Walker[] = [];
  private readonly watchers: Watcher[] = [];
  private readonly drivers: Driver[] = [];
  private wasTime = 0;
  /** Share of the people who are out today. Decided when a flight starts, so that nobody vanishes from the path. */
  private crowd = 1;

  constructor(
    private readonly actors: Actors,
    private readonly bodies: Bodies,
    private readonly world: World,
  ) {
    this.fly();
    this.graze(actors.data);
    this.hike(actors.data);
    this.drive();
  }

  private mesh(name: string, steps?: BodyMesh['steps']): BodyMesh | undefined {
    const m = this.bodies.meshes.get(name);
    if (m && steps) m.steps = steps;
    return m;
  }

  private body(mesh: BodyMesh, seed: number, more: Partial<Body>): Body {
    return { mesh, pose: { pos: [0, 0, 0], quat: [0, 0, 0, 1], prevPos: [0, 0, 0], prevQuat: [0, 0, 0, 1] }, scale: 1, seed, flags: 0, tint: tints(), motion: still(), ...more };
  }

  private fly(): void {
    for (const f of this.actors.flocks) {
      const m = this.mesh(f.desc.kind, [110, 34, 10]);
      const c = m?.desc.clips;
      if (!m || !c) continue;
      for (const b of f.birds) {
        const rate = (f.desc.kind === 'chough' ? 3.5 : 7.6) * (0.92 + 0.16 * frac(b.seed * 7.7));
        this.birds.push({ bird: b, beat: c.beat, glide: c.glide, fold: c.fold, rate, body: this.body(m, b.seed, { pose: b, scale: 0.94 + 0.12 * b.seed }) });
      }
    }
    for (const g of this.actors.gliders) {
      const two = g.desc.kind === 'tandem';
      const m = this.mesh(two ? 'tandem' : 'pilot', [230, 75, 18]);
      if (!m?.desc.clips) continue;
      const s = g.seed;
      const tint = two ? tints(pick(JACKETS, s, 1), pick(JACKETS, s, 2), pick(HELMETS, s, 3), pick(ACCENTS, s, 4)) : tints(pick(JACKETS, s, 1), pick(HELMETS, s, 2), pick(PODS, s, 3), pick(ACCENTS, s, 4));
      this.pilots.push({ glider: g, clip: m.desc.clips.fly, body: this.body(m, s, { pose: g, tint }) });
    }
  }

  private graze({ json, f32 }: LifeData): void {
    const m = this.mesh('cow', [380, 105, 28]);
    const c = m?.desc.clips;
    if (!m || !c || !json.ground) return;
    for (const h of json.ground.herds) {
      const herd: Herd = { center: h.center, look: 0, was: 0 };
      this.herds.push(herd);
      for (const [x, z, yaw, offset, seed, brown] of h.cows) {
        const y = this.world.heightAt(x, z);
        const q = quat.fromYawPitchRoll(yaw, 0);
        addGroundActor('cow', x, y, z);
        this.cows.push({
          herd, idle: seed < 0.78 ? c.graze : c.alert, alert: c.alert, offset: offset * 97, rate: 0.86 + 0.26 * frac(seed * 13.7),
          body: this.body(m, seed, { pose: { pos: [x, y, z], quat: q, prevPos: [x, y, z], prevQuat: q }, scale: 0.93 + 0.11 * frac(seed * 31.3), flags: FLAG_GROUND | (brown ? FLAG_BROWN : 0), foot: 0.6 }),
        });
      }
    }
    const stride = (m.desc.extra?.stride?.[0] ?? 1.12);
    for (const p of json.ground.paths) {
      if (p.kind !== 'cows') continue;
      const track: Track = { pts: f32.call(this.actors.data, p.points, p.count * 3), step: p.step, count: p.count, length: p.count * p.step };
      for (let i = 0; i < (p.n ?? 3); i++) {
        const seed = frac(i * 0.618 + p.length * 0.013);
        this.walkers.push({
          track, clip: c.walk, stride, closed: true, start: -i * (4.1 + 1.3 * seed), speed: 0.72, dir: 1, side: 0.5 * (seed - 0.5), phase: seed, actor: addGroundActor('cow', 0, 0, 0),
          body: this.body(m, seed, { scale: 0.97 + 0.06 * seed, flags: FLAG_GROUND, foot: 0.6 }),
        });
      }
    }
  }

  private dressed(name: string, seed: number): Uint32Array {
    const skin = pick(SKINS, seed, 5);
    return tints(pick(name === 'hiker_m' ? JACKETS : SHIRTS, seed, 1), skin, pick(TROUSERS, seed, 3), skin);
  }

  private hike({ json, f32 }: LifeData): void {
    if (!json.ground) return;
    const names = ['hiker_m', 'hiker_f', 'walker_m'];
    for (const n of names) this.mesh(n, [230, 75, 18]);
    let k = 0;
    for (const p of json.ground.paths) {
      if (p.kind !== 'hikers') continue;
      const track: Track = { pts: f32.call(this.actors.data, p.points, p.count * 3), step: p.step, count: p.count, length: (p.count - 1) * p.step };
      for (let g = 0; g < (p.groups ?? 2); g++) {
        const s = frac(0.37 + ++k * 0.618);
        const dir = s < 0.5 ? 1 : -1;
        const speed = 1.1 + 0.28 * frac(s * 9.1);
        const start = ((g + 0.2 + 0.6 * frac(s * 5.3)) / (p.groups ?? 2)) * track.length;
        const size = [2, 1, 2, 3, 2][k % 5];
        for (let i = 0; i < size; i++) {
          const seed = frac(s * 7.13 + i * 0.37);
          const m = this.mesh(names[(k + i) % 2]);
          if (!m?.desc.clips) continue;
          this.walkers.push({
            track, clip: m.desc.clips.walk, stride: m.desc.extra?.stride?.[0] ?? 1.3, closed: false, start: start - dir * i * (1.5 + 0.9 * seed), speed, dir, side: 0.35 * (i % 2 ? 1 : -1) * seed, phase: seed, actor: addGroundActor('person', 0, 0, 0),
            body: this.body(m, seed, { scale: 0.96 + 0.08 * seed, flags: FLAG_GROUND, foot: 0.25, tint: this.dressed(m.name, seed) }),
          });
        }
      }
    }
    for (const place of json.ground.people)
      for (const [x, z, yaw, offset, seed, kind] of place.list) {
        const m = this.mesh(kind === 0 ? 'hiker_f' : 'walker_m');
        const c = m?.desc.clips;
        if (!m || !c) continue;
        const y = this.world.heightAt(x, z);
        addGroundActor('person', x, y, z);
        this.watchers.push({
          idle: c.stand, watch: seed < 0.45 ? c.shade : c.watch, offset: offset * 40, home: yaw, yaw, look: 0, was: 0, up: 0, wasUp: 0, range: 900 + 900 * frac(seed * 5.7),
          body: this.body(m, seed, { pose: { pos: [x, y, z], quat: quat.fromYawPitchRoll(yaw, 0), prevPos: [x, y, z], prevQuat: quat.fromYawPitchRoll(yaw, 0) }, scale: 0.95 + 0.09 * seed, flags: FLAG_GROUND, foot: 0.25, tint: this.dressed(m.name, seed) }),
        });
      }
  }

  private drive(): void {
    for (const v of this.actors.vehicles) {
      const m = this.mesh(v.mesh, v.mesh === 'railcar' || v.mesh === 'bus' ? [260, 70, 14] : [200, 60, 12]);
      if (!m) continue;
      const tint = LIVERIES[v.livery] ? tints(...LIVERIES[v.livery]) : tints(pick(PAINTS, v.seed, 1));
      const roll = m.desc.clips?.roll;
      this.drivers.push({ vehicle: v, roll, round: 2 * Math.PI * (m.desc.extra?.wheel?.[0] ?? 0.33), body: this.body(m, v.seed, { pose: v, tint, motion: roll ? still() : undefined, foot: 1.3 }) });
    }
  }

  // Every frame ----------------------------------------------------------------------------------------------------------

  offer(eng: Engine, f: FrameInfo, prevCam: Vec3, pixelAngle: number, dt: number, jump: boolean): void {
    const t = lifeClock.t, w = jump ? t : this.wasTime, s = f.state;
    this.wasTime = t;
    if (jump) this.crowd = 1 - 0.75 * smoothstep(0.35, 0.8, Math.max(s.weather.storm, s.weather.precipitation));
    const show = (b: Body, min?: number) => this.bodies.offer(eng, f, prevCam, b, pixelAngle, min);
    for (const p of this.pilots) {
      if (!p.glider.flying) continue;
      const m = p.body.motion!, o = p.glider.seed * 40;
      m.now[0] = loop(p.clip, t + o);
      m.was[0] = loop(p.clip, w + o);
      show(p.body);
    }
    for (const b of this.birds) {
      const m = b.body.motion!, { bird } = b, o = bird.seed * 10;
      m.now[0] = loop(b.glide, t + o); m.was[0] = loop(b.glide, w + o);
      const n = b.beat.frames - 1;
      m.now[1] = b.beat.start + frac(t * b.rate + o) * n; m.was[1] = b.beat.start + frac(w * b.rate + o) * n;
      m.now[2] = m.was[2] = b.fold.start;
      m.mixNow[0] = bird.beat; m.mixWas[0] = bird.prevBeat;
      m.mixNow[1] = bird.fold; m.mixWas[1] = bird.prevFold;
      show(b.body, 1.0);
    }
    this.offerCows(s, t, w, dt, jump, show);
    this.offerWalkers(f, t, w, show);
    this.offerWatchers(s, t, w, dt, jump, show);
    for (const d of this.drivers) {
      const v = d.vehicle;
      if (!v.visible) continue;
      d.body.flags = v.mesh === 'railcar' || v.bridge ? 0 : FLAG_GROUND;
      if (d.roll) {
        const m = d.body.motion!, n = d.roll.frames - 1;
        m.now[0] = d.roll.start + frac(v.odo / d.round) * n;
        m.was[0] = d.roll.start + frac(v.prevOdo / d.round) * n;
      }
      show(d.body, 1.8);
    }
  }

  private offerCows(s: GameState, t: number, w: number, dt: number, jump: boolean, show: (b: Body, min?: number) => void): void {
    const low = Math.hypot(...s.vel) > 6;
    for (const h of this.herds) {
      // Whatever sweeps low over the herd makes them look up for a while.
      const d = Math.hypot(s.pos[0] - h.center[0], s.pos[1] - h.center[1], s.pos[2] - h.center[2]);
      const want = low ? 1 - smoothstep(70, 150, d) : 0;
      h.was = h.look;
      h.look += (want - h.look) * damp(want > h.look ? 1.6 : 0.25, dt);
      if (jump) h.look = h.was = 0;
    }
    for (const c of this.cows) {
      const m = c.body.motion!;
      m.now[0] = loop(c.idle, t * c.rate + c.offset); m.was[0] = loop(c.idle, w * c.rate + c.offset);
      const k = clamp(c.herd.look * 1.6 - c.body.seed * 0.6, 0, 1), k0 = clamp(c.herd.was * 1.6 - c.body.seed * 0.6, 0, 1);
      m.now[1] = loop(c.alert, t + c.offset); m.was[1] = loop(c.alert, w + c.offset);
      m.mixNow[0] = k * k * (3 - 2 * k); m.mixWas[0] = k0 * k0 * (3 - 2 * k0);
      show(c.body, 1.8);
    }
  }

  private readonly a: Vec3 = [0, 0, 0];
  private readonly b: Vec3 = [0, 0, 0];
  private place(k: Walker, s: number, pos: Vec3): number {
    const L = k.track.length;
    s = ((s % L) + L) % L;
    const at = (q: number, o: Vec3) => {
      if (!k.closed) return pointAt(k.track, q, o);
      q = ((q % L) + L) % L;
      if (q < L - k.track.step) return pointAt(k.track, q, o);
      const f = (q - (L - k.track.step)) / k.track.step, e = (k.track.count - 1) * 3;
      for (let c = 0; c < 3; c++) o[c] = k.track.pts[e + c] * (1 - f) + k.track.pts[c] * f;
      return o;
    };
    const a = at(s + k.dir * 0.7, this.a), b = at(s - k.dir * 0.7, this.b);
    const dx = a[0] - b[0], dz = a[2] - b[2], l = Math.hypot(dx, dz) || 1;
    pos[0] = (a[0] + b[0]) / 2 - (dz / l) * k.side;
    pos[1] = (a[1] + b[1]) / 2;
    pos[2] = (a[2] + b[2]) / 2 + (dx / l) * k.side;
    return Math.atan2(dx, -dz);
  }

  private offerWalkers(f: FrameInfo, t: number, w: number, show: (b: Body, min?: number) => void): void {
    for (const k of this.walkers) {
      if (!k.closed && k.phase > this.crowd) continue;
      const p = k.body.pose, cam = f.view.pos;
      const s = k.start + k.dir * k.speed * t;
      const yaw = this.place(k, s, p.pos);
      for (let c = 0; c < 3; c++) k.actor.pos[c] = p.pos[c];
      k.actor.pos[1] += 1;
      // The rest only matters close by.
      if (Math.abs(p.pos[0] - cam[0]) + Math.abs(p.pos[2] - cam[2]) > 2600) continue;
      const v = k.actor.vel;
      v[0] = Math.sin(yaw) * k.speed; v[2] = -Math.cos(yaw) * k.speed;
      p.quat = quat.fromYawPitchRoll(yaw, 0);
      p.prevQuat = quat.fromYawPitchRoll(this.place(k, k.start + k.dir * k.speed * w, p.prevPos), 0);
      const m = k.body.motion!, n = k.clip.frames - 1, L = k.stride * k.body.scale;
      m.now[0] = k.clip.start + frac((k.speed * t) / L + k.phase) * n;
      m.was[0] = k.clip.start + frac((k.speed * w) / L + k.phase) * n;
      show(k.body, 1.8);
    }
  }

  private offerWatchers(s: GameState, t: number, w: number, dt: number, jump: boolean, show: (b: Body, min?: number) => void): void {
    const inAir = s.phase === 'exit' || s.phase === 'flight' || s.phase === 'deploy' || s.phase === 'canopy' || s.phase === 'landed';
    for (const k of this.watchers) {
      if (k.body.seed > this.crowd) continue;
      const p = k.body.pose;
      const dx = s.pos[0] - p.pos[0], dy = s.pos[1] - p.pos[1] - 1.6, dz = s.pos[2] - p.pos[2];
      const flat = Math.hypot(dx, dz), d = Math.hypot(flat, dy);
      const see = inAir && d < k.range ? 1 : 0;
      k.was = k.look; k.wasUp = k.up;
      const step = jump ? 1 : damp(1.8, dt);
      k.look += (see - k.look) * step;
      k.up += ((see ? clamp((Math.atan2(dy, flat) * 180) / Math.PI, 0, 88) / 10 : 0) - k.up) * (jump ? 1 : damp(4, dt));
      const want = see && flat > 1 ? Math.atan2(dx, -dz) : k.home;
      let turn = (want - k.yaw) % (2 * Math.PI);
      if (turn > Math.PI) turn -= 2 * Math.PI; else if (turn < -Math.PI) turn += 2 * Math.PI;
      k.yaw += clamp(turn * (jump ? 1 : damp(2.2, dt)), -2.4 * Math.max(dt, jump ? 9 : 0), 2.4 * Math.max(dt, jump ? 9 : 0));
      p.prevQuat = p.quat;
      p.quat = quat.fromYawPitchRoll(k.yaw, 0);
      if (jump) { k.was = k.look; k.wasUp = k.up; p.prevQuat = p.quat; }
      const m = k.body.motion!;
      m.now[0] = loop(k.idle, t + k.offset); m.was[0] = loop(k.idle, w + k.offset);
      m.now[1] = k.watch.start + Math.min(k.up, 8.8); m.was[1] = k.watch.start + Math.min(k.wasUp, 8.8);
      m.mixNow[0] = k.look; m.mixWas[0] = k.was;
      show(k.body, 1.8);
    }
  }
}
