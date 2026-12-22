import type { Vec3 } from '../game/state';
import type { CanopyState } from './canopy';
import type { LandingZone } from '../game/exits';
import { clamp, damp, DEG, lerp, saturate, smoothstep, vlen, vset, wrap } from './math';
import { idleInput, pullCommand, type InputFrame } from './pilot';
import { SUIT, trimAlpha, type Command, type Stick, type SuitState } from './wingsuit';
import { createHit, type SimWorld } from './world';

/** A scripted flight: a path through the air that the autopilot follows with the same body, limits and air as a player. */
export interface FlightLine {
  name: string;
  /** Other names that select the same flight. */
  alias?: string[];
  title: string;
  /** Id of the exit it starts from. */
  exit: string;
  /** Path as x, y, z triples, roughly every 25 m, starting a few seconds after the exit. */
  path: number[];
  /** Throw the parachute at this distance (in metres) along the path. */
  deploy: number;
  /** Where to land. */
  land: { x: number; z: number };
}

/** Heights above ground at which the final approach is planned and checked again, metres. */
const LOOKS = [58, 40, 27, 17];
/** Height above a meadow at which the parachute has to be thrown to be open in time, metres. */
const OPEN = 230;

/** Follows a line by steering at a point on the path some way ahead (three-dimensional pure pursuit). */
export class Autopilot {
  readonly line: FlightLine;
  private world: SimWorld;
  private landings: readonly LandingZone[];
  private n: number;
  /** Distance along the path at every point. */
  private s: Float64Array;
  /** Progress along the path in metres. */
  along = 0;
  /** Distance from the path, metres. */
  off = 0;
  private tuck = 0;
  /** 0 .. 1 how far the line has slipped out of reach above. */
  private short = 0;
  private floor = -Infinity;
  private wait = 0;
  /** Meadow to fly to instead, once the line is lost for good. */
  private divert: LandingZone | null = null;
  private look = 0;
  /** Seconds in the air. */
  private time = 0;
  /** Glide over the ground, averaged over some seconds. */
  private glide = 1;
  private cmd: Command = { alpha: 0, bank: 0, tuck: 0 };
  private aim: Vec3 = [0, 0, 0];
  private meadow: { x: number; z: number } | null = null;
  private hit = createHit();
  private stick: InputFrame = { ...idleInput(), rate: 9 };

  constructor(line: FlightLine, world: SimWorld, landings: readonly LandingZone[] = []) {
    this.line = line;
    this.world = world;
    this.landings = landings;
    const p = line.path;
    this.n = p.length / 3;
    this.s = new Float64Array(this.n);
    for (let i = 1; i < this.n; i++)
      this.s[i] = this.s[i - 1] + Math.hypot(p[i * 3] - p[i * 3 - 3], p[i * 3 + 1] - p[i * 3 - 2], p[i * 3 + 2] - p[i * 3 - 1]);
  }

  get length(): number {
    return this.s[this.n - 1];
  }

  /** Point at a distance along the path, extended straight at the end. */
  at(d: number, out: Vec3): Vec3 {
    const p = this.line.path, s = this.s;
    let lo = 0, hi = this.n - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (s[m] <= d) lo = m;
      else hi = m;
    }
    const t = (d - s[lo]) / (s[hi] - s[lo] || 1), a = lo * 3, b = hi * 3;
    return vset(out, p[a] + (p[b] - p[a]) * t, p[a + 1] + (p[b + 1] - p[a + 1]) * t, p[a + 2] + (p[b + 2] - p[a + 2]) * t);
  }

  private track(s: Readonly<SuitState>): void {
    // Slide the progress mark to the nearest point, only forwards and never far.
    const q = this.aim;
    let best = Infinity, at = this.along;
    for (let d = this.along; d < this.along + 30; d += 1.5) {
      this.at(d, q);
      const e = (q[0] - s.pos[0]) ** 2 + (q[1] - s.pos[1]) ** 2 + (q[2] - s.pos[2]) ** 2;
      if (e < best) {
        best = e;
        at = d;
      }
    }
    this.along = at;
    this.off = Math.sqrt(best);
  }

  /** Attitude for this step. `hands` is what hands-off flight would do, used while the suit is still filling. */
  fly(s: Readonly<SuitState>, hands: Command, stick: Stick, exitTime: number, _clock: number, dt: number): Command {
    this.track(s);
    this.glide += (clamp(Math.hypot(s.vel[0], s.vel[2]) / Math.max(4, -s.vel[1]), 0.3, 4) - this.glide) * damp(0.25, dt);
    if (!this.divert && this.short > 0.6 && (this.look -= dt) < 0) {
      this.look = 0.5;
      this.divert = this.alternative(s);
    }
    const v = Math.max(vlen(s.vel), 15), ahead = clamp(v * 1.35, 38, 110);
    const q = this.divert ? this.towards(s, this.divert, ahead) : this.at(this.along + ahead, this.aim);
    const dx = q[0] - s.pos[0], dz = q[2] - s.pos[2], flat = Math.hypot(dx, dz);
    let dy = q[1] - s.pos[1];
    // Below the line by more than a steady glide can win back: do not reach for it, just keep clear of the ground.
    // The same when the line can only be held by getting slow: against the wind, speed is what covers ground.
    const low = dy + flat * 0.36, tired = (this.time += dt) > 32 && low > -flat * 0.12 ? smoothstep(1180, 900, s.q) : 0;
    this.short += (Math.max(saturate((low - 6) / 25), tired) - this.short) * damp(1.5, dt);
    const floor = this.clearance(s, v);
    dy = lerp(dy, Math.max(-flat * 0.36, floor), this.short);
    if (dy < floor) dy = lerp(dy, floor, 0.8);
    const L2 = Math.max(400, flat * flat + dy * dy);
    const d = (dx * s.vel[0] + dy * s.vel[1] + dz * s.vel[2]) / (v * v), k = (2 * v * v) / L2;
    // Tuck when the path wants more height than the open suit loses.
    const steep = Math.atan2(-dy, flat), high = -dy - Math.tan(-s.gamma) * flat;
    const wish = saturate((steep - 32 * DEG) / (16 * DEG)) * saturate(0.4 + high / 25);
    this.tuck += (wish - this.tuck) * damp(1.6, dt);
    const c = pullCommand(s, k * (dx - d * s.vel[0]), k * (dy - d * s.vel[1]), k * (dz - d * s.vel[2]), this.tuck, this.cmd);
    // Slow means best glide, never a stall. Spare speed may be pulled into height, and so may the last reserve near rock.
    const spare = smoothstep(1050, 1900, s.q), need = saturate((floor - dy + 12) / 30);
    const most = SUIT.alpha0 + (lerp(lerp(11, 20, need), 33, spare) * DEG - SUIT.alpha0) / Math.max(0.5, Math.cos(s.bank));
    c.alpha = clamp(c.alpha, lerp(SUIT.alphaMin, SUIT.alphaMinTuck, this.tuck), most);
    const w = exitTime < 0 ? 1 : smoothstep(4.5, 9, exitTime);
    hands.alpha = lerp(hands.alpha, c.alpha, w);
    hands.bank = lerp(hands.bank, c.bank, Math.min(1, w * 1.6));
    hands.tuck = lerp(hands.tuck, c.tuck, w);
    // Report the equivalent stick so that the body moves like a flying pilot.
    const trim = trimAlpha(s, this.tuck), m = w * damp(9, dt);
    const p = c.alpha > trim ? -(c.alpha - trim) / (SUIT.alphaMax - trim) : (trim - c.alpha) / (trim - SUIT.alphaMinTuck);
    stick.pitch = lerp(stick.pitch, clamp(p, -1, 1), m);
    stick.roll = lerp(stick.roll, clamp(c.bank / SUIT.bankMax, -1, 1), m);
    stick.tuck = lerp(stick.tuck, this.tuck, m);
    return hands;
  }

  /** The line cannot be reached any more: the meadow that needs the least glide, with free air on the way there. */
  private alternative(s: Readonly<SuitState>): LandingZone | null {
    const end = this.at(this.line.deploy, this.aim), left = this.line.deploy - this.along, have = s.pos[1] - end[1];
    if (left < 250 || left / Math.max(1, have) < this.glide * 1.02) return null;
    let best: LandingZone | null = null, least = this.glide * 0.97;
    for (const m of this.landings) {
      const dx = m.x - s.pos[0], dz = m.z - s.pos[2], d = Math.hypot(dx, dz), h = s.pos[1] - m.y - OPEN;
      if (h <= 0 || d / h >= least) continue;
      let free = true;
      for (let k = 1; k < 16 && free; k++) {
        const t = k / 16;
        free = s.pos[1] - h * t > this.world.ground(s.pos[0] + dx * t, s.pos[2] + dz * t) + 70 * Math.min(1, k / 4);
      }
      if (!free) continue;
      least = d / h;
      best = m;
    }
    return best;
  }

  /** Steering point on the straight way to a meadow, arriving high enough to open the parachute. */
  private towards(s: Readonly<SuitState>, m: Readonly<LandingZone>, ahead: number): Vec3 {
    const dx = m.x - s.pos[0], dz = m.z - s.pos[2], d = Math.max(1, Math.hypot(dx, dz)), t = Math.min(1, ahead / d);
    return vset(this.aim, s.pos[0] + dx * t, s.pos[1] - Math.max(0.34 * d, s.pos[1] - m.y - OPEN) * t, s.pos[2] + dz * t);
  }

  /** Lowest height, relative to the pilot, for the point ahead so that the coming seconds stay clear of ground and trees. */
  private clearance(s: Readonly<SuitState>, v: number): number {
    if (this.wait-- > 0) return this.floor;
    this.wait = 12;
    const ahead = clamp(v * 1.35, 38, 110), p = this.aim;
    let need = -Infinity;
    for (let t = 0.6; t < 4.2; t += 0.4) {
      const d = v * t;
      if (this.divert) this.towards(s, this.divert, d);
      else this.at(this.along + d, p);
      const top = this.world.tops(p[0], p[2], p[1] + 8) + 5;
      // Straight line from here over the obstacle, extended to the point that is steered at.
      need = Math.max(need, ((top - s.pos[1]) / d) * ahead);
    }
    if (this.divert) this.towards(s, this.divert, ahead);
    else this.at(this.along + ahead, p);
    this.floor = need;
    return need;
  }

  wantsCanopy(s: Readonly<SuitState>, agl: number): boolean {
    if (this.divert) return Math.hypot(this.divert.x - s.pos[0], this.divert.z - s.pos[2]) < 90 || (agl < 190 && s.pos[1] < this.divert.y + 260);
    if (this.along >= this.line.deploy) return true;
    if (this.short < 0.6 || agl > 260 || agl < 60 || s.pos[1] > 2150) return false;
    // The line is lost and the ground is close. Throw while it is still easy, unless the ground is about to drop away.
    const p = this.at(this.along + vlen(s.vel) * 5, this.aim);
    return s.pos[1] - 70 - this.world.ground(p[0], p[2]) < 185;
  }

  /** Parachute: fly to a meadow in reach, lose spare height in turns, come in against the wind, flare. */
  steer(s: Readonly<SuitState>, c: Readonly<CanopyState>, agl: number, wind: Readonly<Vec3>): InputFrame {
    const f = this.stick;
    f.pitch = f.roll = 0;
    if (c.open < 0.9) return f;
    if (!this.meadow) this.meadow = this.choose(s, agl, wind);
    const dx = this.meadow.x - s.pos[0], dz = this.meadow.z - s.pos[2], d = Math.hypot(dx, dz);
    let want = Math.atan2(dx, -dz);
    // Too high for a straight glide: circle beside the meadow.
    const spare = agl - d / 2.3 - 30;
    if (spare > 0 && d < 160) want += 105 * DEG * saturate(spare / 45) * this.side;
    // Final: find a free lane, preferably against the wind, and look again lower down.
    if (this.scan >= 0 || (this.finals < 4 && agl < LOOKS[this.finals])) this.search(s, c.heading, agl, wind);
    if (this.finals > 0) want = this.lane;
    f.roll = clamp(wrap(want - c.heading) * 1.4 - c.turn * 0.5, -0.75, 0.75) * saturate((agl - 5) / 9);
    if (agl < 5.2) f.pitch = -1;
    return f;
  }

  private finals = 0;
  private lane = 0;
  private scan = -1;
  private base = 0;
  private best = 0;
  private cost = Infinity;
  /** Heading for the last metres: clear of trees, roofs and ropes, flat ground, slow over the ground. One lane per step. */
  private search(s: Readonly<SuitState>, heading: number, agl: number, wind: Readonly<Vec3>): void {
    if (this.scan < 0) {
      this.scan = 0;
      this.base = this.best = heading;
      this.cost = Infinity;
    }
    const w = this.world, hit = this.hit, k = this.scan - 7, h = this.base + k * 22 * DEG;
    const gx = Math.sin(h) * 10.5 + wind[0] * 0.8, gz = -Math.cos(h) * 10.5 + wind[2] * 0.8, turn = Math.abs(k) * 0.35, T = agl / 4.2;
    let cost = Math.abs(k) * 0.35 + Math.hypot(gx, gz) * 0.12;
    for (let t = 1; t <= T + 1; t += 1) {
      // The first seconds go into the turn.
      const u = Math.max(0, t - turn), x = s.pos[0] + s.vel[0] * Math.min(t, turn) * 0.7 + gx * u, z = s.pos[2] + s.vel[2] * Math.min(t, turn) * 0.7 + gz * u;
      const y = Math.max(s.pos[1] - 4.2 * t, w.ground(x, z, s.pos[1]) + 1);
      w.nearest(x, y, z, 14, hit);
      if (hit.kind !== 'terrain' && hit.kind !== 'none') cost += (14 - hit.dist) * 1.1;
      if (t > T - 1.5) cost += (1 - w.normal(x, z, 6, this.aim)[1]) * 40;
    }
    if (cost < this.cost) {
      this.cost = cost;
      this.best = h;
    }
    if (++this.scan > 14) {
      this.scan = -1;
      this.lane = this.best;
      this.finals++;
    }
  }

  private side: 1 | -1 = 1;
  private choose(s: Readonly<SuitState>, agl: number, wind: Readonly<Vec3>): { x: number; z: number } {
    const reach = agl * 2.3;
    let best = this.line.land, score = Infinity;
    for (const m of [{ ...this.line.land, y: 0, radius: 60 }, ...this.landings]) {
      // Distance through the air: with the wind it shrinks, against it it grows.
      const t = agl / 4.5, d = Math.hypot(m.x - s.pos[0] - wind[0] * t * 0.7, m.z - s.pos[2] - wind[2] * t * 0.7);
      const v = d / reach - m.radius / 230;
      if (v < score) {
        score = v;
        best = m;
      }
    }
    // Circle on the side away from the closest wall.
    const h = s.heading, a = this.world.ground(s.pos[0] + Math.cos(h) * 150, s.pos[2] + Math.sin(h) * 150), b = this.world.ground(s.pos[0] - Math.cos(h) * 150, s.pos[2] - Math.sin(h) * 150);
    this.side = a > b ? -1 : 1;
    return best;
  }

  /** Path prediction for the cameras. */
  ahead(s: Readonly<SuitState>, t: number, out: Vec3): boolean {
    if (this.along < 30 || this.along >= this.line.deploy) return false;
    this.at(this.along + vlen(s.vel) * t, out);
    return true;
  }
}
