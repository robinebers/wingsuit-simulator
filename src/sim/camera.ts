import type { ExitView } from '../game/exits';
import type { CameraMode, Phase, Quat, Vec3 } from '../game/state';
import { clamp, damp, DEG, lerp, qcopy, qeuler, qlook, qmul, qrot, qslerp, saturate, smoothstep, vcopy, vcross, vdist, vdot, vlen, vlerp, vmad, vnorm, vset, wrap } from './math';
import { noise1 } from './noise';
import { createHit, type SimWorld } from './world';

/** What the cameras know about the pilot in this fixed step. */
export interface Subject {
  phase: Phase;
  phaseTime: number;
  pos: Vec3;
  vel: Vec3;
  quat: Quat;
  /** Acceleration including gravity, m/s2. */
  acc: Vec3;
  heading: number;
  gamma: number;
  bank: number;
  /** Turn rate of the path, rad/s, right positive. */
  turn: number;
  airspeed: number;
  q: number;
  stall: number;
  turbulence: number;
  near: number;
  canopy: number;
  /** 0 standing .. 1 lying in the air: where the head is. */
  prone: number;
  /** 0 .. 1, see Flow.rush. */
  rush: number;
  lookYaw: number;
  lookPitch: number;
  /** Where the exit faces, radians clockwise from north, and its title cameras. */
  exitHeading: number;
  views: readonly ExitView[];
  /** Predicts the path: writes the position `t` seconds ahead. */
  ahead: (t: number, out: Vec3) => void;
}

interface Pose {
  /** Position relative to the pilot, or absolute when `fixed`. */
  p: Vec3;
  q: Quat;
  fov: number;
  fixed: boolean;
}
const pose = (): Pose => ({ p: [0, 2, 4], q: [0, 0, 0, 1], fov: 62 * DEG, fixed: false });
const copyPose = (o: Pose, a: Pose) => {
  vcopy(o.p, a.p);
  qcopy(o.q, a.q);
  o.fov = a.fov;
  o.fixed = a.fixed;
};

/** Second-order follower without overshoot. */
class Spring {
  x = 0;
  v = 0;
  step(target: number, w: number, dt: number, angle = false): number {
    const e = angle ? wrap(target - this.x) : target - this.x;
    this.v += (w * w * e - 2 * w * this.v) * dt;
    this.x += this.v * dt;
    return this.x;
  }
  set(x: number): void {
    this.x = x;
    this.v = 0;
  }
}

type ShotKind = 'mount' | 'drone' | 'front' | 'wing' | 'top' | 'long' | 'boot';
interface Shot {
  kind: ShotKind;
  time: number;
  length: number;
  side: number;
  pos: Vec3;
  blocked: number;
}

const WORLD_UP: Vec3 = [0, 1, 0];
const f: Vec3 = [0, 0, 0], r: Vec3 = [0, 0, 0], u: Vec3 = [0, 0, 0], t0: Vec3 = [0, 0, 0], t1: Vec3 = [0, 0, 0], t2: Vec3 = [0, 0, 0];
const qa: Quat = [0, 0, 0, 1], qb: Quat = [0, 0, 0, 1];

/** Forward, right and up of a frame given by heading, path angle and roll. */
function frame(heading: number, gamma: number, roll: number, fo: Vec3, ro: Vec3, uo: Vec3): void {
  const sh = Math.sin(heading), ch = Math.cos(heading), sg = Math.sin(gamma), cg = Math.cos(gamma);
  vset(fo, sh * cg, sg, -ch * cg);
  const rx = ch, rz = sh, ux = -sg * sh, uy = cg, uz = sg * ch, c = Math.cos(roll), s = Math.sin(roll);
  vset(ro, rx * c - ux * s, -uy * s, rz * c - uz * s);
  vset(uo, ux * c + rx * s, uy * c, uz * c + rz * s);
}

/**
 * All cameras. The rig moves in the same fixed step as the pilot, positions are kept relative to the pilot, and
 * view() blends the last two steps, so a frame never shows a jitter between body and camera.
 */
export class CameraRig {
  mode: CameraMode = 'chase';
  /** 0 .. 1 */
  shake = 0;
  /** Chase distance the player chose: 0.5 close .. 1 normal .. 3 far. Survives restarts. */
  zoom = 1;
  private near = 1;
  private world: SimWorld;
  private hit = createHit();
  private now = pose();
  private last = pose();
  private cutNow = true;
  private cutSeen = false;
  /** Counts cuts, so that every hard change starts with fresh springs. */
  private fresh = true;
  private time = 0;
  // Chase.
  private head = new Spring();
  private path = new Spring();
  private roll = new Spring();
  private dist = new Spring();
  private wide = new Spring();
  /** While the parachute comes out the camera steps aside: the fabric streams back exactly along the usual arm. */
  private aside = new Spring();
  private asideSign = 0;
  private lag: Vec3 = [0, 0, 0];
  private lagV: Vec3 = [0, 0, 0];
  private arm = 1;
  private lift = 0;
  // Helmet.
  private hq: Quat = [0, 0, 0, 1];
  // Physical jolts: a damped oscillator that near misses, openings and impacts kick.
  private jolt = 0;
  private joltDir: Vec3 = [0, 0, 0];
  private rough = 0;
  // Director.
  private shot: Shot = { kind: 'drone', time: 1e9, length: 0, side: 1, pos: [0, 0, 0], blocked: 0 };
  private shotCount = 0;
  private stage = -1;
  private stageAt = 0;

  constructor(world: SimWorld) {
    this.world = world;
  }

  /** Marks a hard cut: temporal history is dropped and springs start settled. */
  cut(): void {
    this.fresh = true;
    this.shot.time = 1e9;
    this.stage = -1;
  }

  /** Zooms by a factor, given as its natural logarithm. Positive is further away. */
  zoomBy(log: number): void {
    this.zoom = clamp(this.zoom * Math.exp(log), 0.5, 3);
  }

  /** Kicks the camera. `size` 1 is a crash, 0.3 a close wall. `dir` points towards what caused it. */
  kick(size: number, dir: Readonly<Vec3> = WORLD_UP): void {
    this.jolt = Math.min(1, Math.max(this.jolt, size));
    vcopy(this.joltDir, dir);
  }

  /** True once after a cut. Call once per frame. */
  takeCut(): boolean {
    const c = this.cutSeen;
    this.cutSeen = false;
    return c;
  }

  step(s: Readonly<Subject>, dt: number): void {
    this.time += dt;
    this.near *= Math.pow(this.zoom / this.near, damp(7, dt));
    copyPose(this.last, this.now);
    const n = this.now;
    if (s.phase === 'title') this.title(s, dt, n);
    else if (s.phase === 'countdown') this.countdown(s, dt, n);
    else if (s.phase === 'crashed') this.ended(s, dt, n);
    else if (s.phase === 'landed') this.after(s, dt, n);
    else if (this.mode === 'helmet') this.helmet(s, dt, n);
    else if (this.mode === 'cinematic') this.direct(s, dt, n);
    else this.chase(s, dt, n);

    // Whatever a camera wants: it stays out of the ground.
    const px = n.p[0] + (n.fixed ? 0 : s.pos[0]), pz = n.p[2] + (n.fixed ? 0 : s.pos[2]), floor = this.world.ground(px, pz, n.p[1] + (n.fixed ? 0 : s.pos[1]) + 1.5) + 0.4;
    if (n.fixed) n.p[1] = Math.max(n.p[1], floor);
    else if (n.p[1] + s.pos[1] < floor && s.near < 40) n.p[1] = floor - s.pos[1];

    // Shake -----------------------------------------------------------------------------------------------------------
    this.jolt *= Math.exp(-dt * 3.4);
    if (s.phase === 'crashed') this.jolt = this.rough = 0;
    const inside = this.mode === 'helmet' && !n.fixed;
    const air = s.phase === 'exit' || s.phase === 'flight' || s.phase === 'deploy';
    const wind = air ? 0.1 * smoothstep(300, 4200, s.q) : 0;
    const want = wind + (air ? 0.5 * s.turbulence * smoothstep(100, 1200, s.q) + 0.45 * s.stall * smoothstep(60, 500, s.q) : 0.08 * s.turbulence);
    this.rough += (want * (n.fixed ? 0.25 : inside ? 1.15 : 0.8) - this.rough) * damp(5, dt);
    this.shake = saturate(this.rough + this.jolt);

    if (this.fresh) {
      copyPose(this.last, this.now);
      this.fresh = false;
      this.cutSeen = true;
    }
  }

  /** Final camera for a frame, `a` between the last two steps, `pilot` is the blended pilot position. */
  view(a: number, pilot: Readonly<Vec3>, simTime: number, pos: Vec3, q: Quat): number {
    const l = this.last, n = this.now;
    vlerp(pos, l.p, n.p, a);
    if (!n.fixed) vset(pos, pos[0] + pilot[0], pos[1] + pilot[1], pos[2] + pilot[2]);
    qslerp(q, l.q, n.q, a);
    // Three layers: slow sway, body shake, fast buffet. Small angles, mostly rotation, so the stomach stays calm.
    const e = this.rough, j = this.jolt, t = simTime;
    const slow = 0.55 * e + 0.5 * j, mid = 0.55 * e * e + 0.25 * e + 1.5 * j, fast = 0.16 * e + 0.55 * j;
    const layer = (lane: number) => slow * noise1(t * 1.4, lane) + mid * noise1(t * 6.5, lane + 7) + fast * noise1(t * 17, lane + 13);
    qeuler(qa, layer(1) * 0.9 * DEG, layer(2) * DEG, layer(3) * 1.3 * DEG);
    qmul(q, qcopy(qb, q), qa);
    if (j > 0.01) vmad(pos, pos, this.joltDir, -0.06 * j * noise1(t * 11, 40));
    return lerp(l.fov, n.fov, a);
  }

  // Chase ---------------------------------------------------------------------------------------------------------------
  // A second wingsuiter with a camera on the helmet: follows the path, not the body, reacts late, banks along.
  private chase(s: Readonly<Subject>, dt: number, o: Pose): void {
    const V = s.airspeed, falling = s.phase === 'exit' ? 1 - smoothstep(2.2, 5.5, s.phaseTime) : 0, hang = smoothstep(0.15, 0.9, s.canopy);
    const wideWish = lerp(lerp(61, 80, smoothstep(24, 88, V)) + 9 * falling + 15 * s.rush, 66, hang) * DEG;
    const distWish = lerp(lerp(3.2, 4.6, smoothstep(24, 88, V)) + 0.6 * falling, 9.5, hang);
    const g = clamp(lerp(s.gamma, -0.12, hang), -86 * DEG, 40 * DEG);
    if (this.fresh) {
      this.head.set(s.heading);
      this.path.set(g);
      this.roll.set(0);
      this.dist.set(distWish);
      this.wide.set(wideWish);
      vset(this.lag, 0, 0, 0);
      vset(this.lagV, 0, 0, 0);
      this.arm = 1;
    }
    const quick = lerp(5.2, 2.4, Math.max(falling, hang));
    const h = this.head.step(s.heading, quick, dt, true), pa = this.path.step(g, lerp(quick, 3.2, falling), dt);
    const roll = this.roll.step(clamp(s.bank * lerp(0.42, 0.1, hang), -34 * DEG, 34 * DEG), 3.4, dt);
    // The zoom acts on the arm as a whole, so the pilot stays in the same place of the frame.
    const far = this.near, D = this.dist.step(distWish, 1.6, dt) * far, fov = this.wide.step(wideWish, 2.2, dt);
    frame(h, pa, roll * 0.75, f, r, u);

    // 1 from the throw until the wing is overhead. Fast out, slow back.
    const out = s.phase === 'deploy' ? 1 - smoothstep(0.7, 1, s.canopy) : 0;
    if (this.fresh) { this.aside.set(0); this.asideSign = 0; }
    if (out > 0 && !this.asideSign) {
      // The side with more room.
      const p = s.pos, room = (m: number) => this.world.sweep(p[0], p[1], p[2], p[0] - f[0] * 1.8 + r[0] * 8.2 * m, p[1] - f[1] * 1.8 + r[1] * 8.2 * m, p[2] - f[2] * 1.8 + r[2] * 8.2 * m, 0.5, this.hit);
      this.asideSign = room(-1) > room(1) ? -1 : 1;
    }
    const step = saturate(this.aside.step(out, out > 0.5 ? 5 : 1.7, dt));
    if (out === 0 && step < 0.01) this.asideSign = 0;

    // Inertia of the one who films: accelerations of the pilot arrive late.
    const w = 3.6, soft = 0.55 * (1 - 0.7 * hang);
    for (let i = 0; i < 3; i++) {
      this.lagV[i] += (-w * w * this.lag[i] - 1.7 * w * this.lagV[i] - soft * s.acc[i]) * dt;
      this.lag[i] += this.lagV[i] * dt;
    }
    const ll = vlen(this.lag), cap = 1.5;
    if (ll > cap) for (let i = 0; i < 3; i++) this.lag[i] *= cap / ll;

    const U = lerp(0.82 + 0.1 * smoothstep(40, 85, V), 1.4, hang) * far, S = -0.55 * Math.sin(s.bank) * (1 - hang) + 8.2 * step * this.asideSign;
    for (let i = 0; i < 3; i++) t0[i] = -f[i] * lerp(D, 1.8, step) + u[i] * U + r[i] * S + this.lag[i];
    this.clear(s, t0, dt, 0.65);
    vcopy(o.p, t0);

    // Look along the path, a little into the turn, and keep the pilot in the lower middle of the frame.
    const lead = clamp(s.turn * 0.55, -16 * DEG, 16 * DEG);
    frame(h + lead, pa - 4 * DEG, 0, f, r, u);
    vnorm(t1, vset(t1, -t0[0], -t0[1] + lerp(0.62, 2.6, hang) * lerp(1, far, 0.6), -t0[2]));
    vnorm(f, vlerp(f, f, t1, lerp(lerp(0.45, 0.8, Math.max(hang, falling * 0.6)), 0.92, step)));
    this.free(s, f);
    frame(h, pa, roll, t1, r, u);
    qlook(qa, f, u);
    if (this.fresh) qcopy(o.q, qa);
    else qslerp(o.q, qcopy(qb, o.q), qa, damp(11, dt));
    o.fov = fov;
    o.fixed = false;
  }

  /** Keeps the camera and its line to the pilot out of ground, trees and houses: first over the ground, then closer. */
  private clear(s: Readonly<Subject>, arm: Vec3, dt: number, radius: number): void {
    const p = s.pos, w = this.world;
    const need = w.ground(p[0] + arm[0], p[2] + arm[2], p[1] + arm[1] + 2) + radius - p[1] - arm[1];
    // Up at once, down slowly.
    this.lift = this.fresh ? Math.max(0, need) : this.lift + (Math.max(0, need) - this.lift) * damp(need > this.lift ? 16 : 1.8, dt);
    arm[1] += Math.max(this.lift, need - radius * 0.5, 0);
    const L = vlen(arm);
    let free = 1;
    if (s.near < L + radius + 1) {
      const rad = Math.min(radius * 0.7, s.near * 0.5);
      free = w.sweep(p[0], p[1], p[2], p[0] + arm[0], p[1] + arm[1], p[2] + arm[2], rad, this.hit);
      free = Math.max(free, Math.min(1, 1.2 / L));
    }
    this.arm = free < this.arm || this.fresh ? free : Math.min(free, this.arm + dt * 0.8);
    for (let i = 0; i < 3; i++) arm[i] *= this.arm;
  }

  /** Free look turns the view around the vertical and up or down. */
  private free(s: Readonly<Subject>, v: Vec3): void {
    if (!s.lookYaw && !s.lookPitch) return;
    const y = Math.atan2(v[0], -v[2]) + s.lookYaw, e = clamp(Math.asin(clamp(v[1], -1, 1)) + s.lookPitch, -88 * DEG, 88 * DEG);
    vset(v, Math.sin(y) * Math.cos(e), Math.sin(e), -Math.cos(y) * Math.cos(e));
  }

  // Helmet --------------------------------------------------------------------------------------------------------------
  private helmet(s: Readonly<Subject>, dt: number, o: Pose): void {
    // On top of the helmet: along the spine when lying, above the hips when upright.
    const k = s.prone;
    qrot(t0, s.quat, vset(t0, 0, lerp(0.84, 0.21, k), lerp(-0.12, -0.8, k)));
    vcopy(o.p, t0);
    // The head looks where the body flies, a bit into the turn, and holds the horizon better than the shoulders do.
    const hang = smoothstep(0.15, 0.9, s.canopy), slow = 1 - smoothstep(6, 20, s.airspeed);
    const g = lerp(s.gamma, -0.2, Math.max(hang, slow));
    frame(s.heading + clamp(s.turn * 0.5, -18 * DEG, 18 * DEG), clamp(g + 3 * DEG, -80 * DEG, 30 * DEG), s.bank * lerp(0.82, 0.6, hang), f, r, u);
    qrot(t1, s.quat, vset(t1, 0, 0, -1));
    vnorm(f, vlerp(f, f, t1, 0.25 * (1 - hang)));
    this.free(s, f);
    qlook(qa, f, u);
    if (this.fresh) qcopy(this.hq, qa);
    // Head inertia: quick for small movements, limited for large ones.
    qslerp(this.hq, qcopy(qb, this.hq), qa, damp(9, dt));
    qcopy(o.q, this.hq);
    // The same zoom opens or narrows the lens a little.
    const lens = Math.pow(this.near, 0.2), wish = clamp(lerp(lerp(74, 90, smoothstep(24, 88, s.airspeed)), 78, hang) * lens, 58, 100) * DEG;
    if (this.fresh) this.wide.set(wish);
    o.fov = this.wide.step(wish, 2.2, dt);
    o.fixed = false;
  }

  // Title and countdown -------------------------------------------------------------------------------------------------
  /**
   * Puts a camera around the standing pilot. Azimuth 0 is in front of the pilot, 90 degrees to the pilot's right. `x`
   * places the pilot in the frame, `ahead` aims past the pilot into the view.
   */
  private around(s: Readonly<Subject>, azimuth: number, radius: number, height: number, fov: number, aimUp: number, x: number, ahead: number, o: Pose): void {
    const a = s.exitHeading + azimuth, p = s.pos, w = this.world;
    vset(t0, Math.sin(a) * radius, height, -Math.cos(a) * radius);
    const floor = w.stand(p[0] + t0[0], p[2] + t0[2]) + 0.45 - p[1];
    if (t0[1] < floor) t0[1] = floor;
    const t = w.sweep(p[0], p[1] + 0.4, p[2], p[0] + t0[0], p[1] + t0[1], p[2] + t0[2], 0.25, this.hit);
    if (t < 1) for (let i = 0; i < 3; i++) t0[i] *= Math.max(0.35, t * 0.97);
    vcopy(o.p, t0);
    vset(t1, Math.sin(s.exitHeading) * ahead - t0[0], aimUp - t0[1], -Math.cos(s.exitHeading) * ahead - t0[2]);
    qlook(o.q, t1, WORLD_UP);
    // Turn away from the pilot so that the pilot stands off centre.
    if (x) qmul(o.q, qcopy(qb, o.q), qeuler(qa, -Math.atan(x * Math.tan(fov / 2) * 1.6), 0, 0));
    o.fov = fov;
    o.fixed = false;
  }

  private title(s: Readonly<Subject>, dt: number, o: Pose): void {
    const views = s.views;
    this.stageAt += dt;
    if (this.fresh || this.stage < 0) {
      this.stage = 0;
      this.stageAt = 0;
    } else if (this.stageAt > views[this.stage % views.length].seconds) {
      this.stage++;
      this.stageAt = 0;
      this.fresh = true;
    }
    const v = views[this.stage % views.length], k = this.stageAt / v.seconds, breathe = 0.04 * Math.sin(this.time * 0.6) * Math.min(1, v.radius[0] / 5);
    const turned = lerp(v.azimuth[0], v.azimuth[1], k), behind = smoothstep(45, 10, Math.abs(wrap((turned - 180) * DEG)) / DEG);
    this.around(s, turned * DEG, lerp(v.radius[0], v.radius[1], k), lerp(v.height[0], v.height[1], k) + breathe, lerp(v.fov[0], v.fov[1], k) * DEG, 0.25, v.x, 5 * behind, o);
  }

  /** One cut per second: profile, shoulder, abyss. */
  private countdown(s: Readonly<Subject>, dt: number, o: Pose): void {
    const n = Math.min(2, Math.floor(s.phaseTime)), k = s.phaseTime - n;
    if (n !== this.stage) {
      this.stage = n;
      this.fresh = true;
    }
    const side = s.views[0].azimuth[1];
    if (n === 0) this.around(s, (side + 4 * k) * DEG, lerp(2.7, 2.5, k), 0.5, 42 * DEG, 0.42, s.views[0].x * 0.8, 0, o);
    else if (n === 1) this.around(s, lerp(152, 156, k) * DEG, lerp(2.3, 2.1, k), 0.95, 60 * DEG, 0.3, 0.15, 6, o);
    else if (this.mode === 'helmet') this.helmet(s, dt, o);
    else this.around(s, 178 * DEG, lerp(1.9, 1.6, k), lerp(1.9, 2.15, k), 76 * DEG, -1.4, 0, 1.6, o);
  }

  // Landed --------------------------------------------------------------------------------------------------------------
  private after(s: Readonly<Subject>, dt: number, o: Pose): void {
    const t = s.phaseTime, chute = s.canopy > 0;
    // Under the parachute: watch the touchdown from behind, then cut to the front, the fabric settles behind the pilot.
    const front = chute || this.stage === 11;
    const want = front && t > 0.9 ? 11 : 9;
    if (this.stage !== want) {
      if (this.stage < 9) {
        // Start from where the camera is, relative to the body.
        if (o.fixed) {
          for (let i = 0; i < 3; i++) o.p[i] -= s.pos[i];
          copyPose(this.last, o);
        }
        if (this.mode === 'helmet' || vlen(o.p) < 1.6) {
          this.fresh = true;
          vset(o.p, -Math.sin(s.heading) * 4, 2.2, Math.cos(s.heading) * 4);
        }
        this.head.set(Math.atan2(o.p[0], -o.p[2]));
        this.dist.set(Math.hypot(o.p[0], o.p[2]));
        this.path.set(o.p[1]);
      }
      if (want === 11) {
        this.fresh = true;
        this.head.set(s.heading + 28 * DEG);
        this.dist.set(3.6);
        this.path.set(0.55);
        o.fov = 46 * DEG;
      }
      this.stage = want;
      this.arm = 1;
      this.lift = 0;
    }
    // A slow walk around the pilot.
    const a = (this.head.x += 0.085 * Math.min(t, 1) * dt);
    const D = this.dist.step(want === 11 ? 4.4 : 5.2, 0.5, dt), H = this.path.step(want === 11 ? 0.9 : 1.3, 0.5, dt);
    vset(t0, Math.sin(a) * D, H, -Math.cos(a) * D);
    this.clear(s, t0, dt, 0.5);
    vcopy(o.p, t0);
    vset(t1, -t0[0], 0.35 - t0[1], -t0[2]);
    qlook(qa, t1, WORLD_UP);
    if (this.fresh) qcopy(o.q, qa);
    else qslerp(o.q, qcopy(qb, o.q), qa, damp(3.5, dt));
    o.fov += ((want === 11 ? 44 : 52) * DEG - o.fov) * damp(1.2, dt);
    o.fixed = false;
  }

  // Crashed -------------------------------------------------------------------------------------------------------------
  /** A locked-off wide view of the place, with the land behind it. It hardly moves. */
  private ended(s: Readonly<Subject>, dt: number, o: Pose): void {
    if (this.stage !== 21) {
      this.stage = 21;
      this.stageAt = 0;
      this.fresh = true;
      this.outlook(s.pos);
    }
    this.stageAt += dt;
    const k = Math.sin(Math.min(this.stageAt / 24, 1) * Math.PI * 0.5);
    // One metre sideways and two degrees of pan in 24 seconds.
    frame(this.head.x, 0, 0, f, r, u);
    vset(o.p, this.shot.pos[0] + r[0] * k, this.shot.pos[1], this.shot.pos[2] + r[2] * k);
    qeuler(o.q, this.head.x - 2 * DEG * k, this.path.x, 0);
    o.fov = 54 * DEG;
    o.fixed = true;
  }

  /** Picks the camera position around `at` that sees the spot and the most land behind it, well clear of everything. */
  private outlook(at: Readonly<Vec3>): void {
    const w = this.world, spot: Vec3 = [at[0], Math.max(at[1], w.ground(at[0], at[2], at[1] + 2)) + 1.5, at[2]];
    let best = -1;
    for (const d of [24, 40, 64]) for (const h of [3.5, 8, 16, 28]) for (let a = 0; a < 12; a++) {
      const az = (a / 12) * Math.PI * 2, x = spot[0] - Math.sin(az) * d, z = spot[2] + Math.cos(az) * d;
      const y = Math.max(spot[1] + h, w.ground(x, z, spot[1] + h) + 4);
      // The horizon belongs into the picture, so the spot may not lie too far below.
      const down = Math.atan2(y - spot[1], d);
      if (down > 27 * DEG || w.nearest(x, y, z, 5, this.hit).dist < 3.5) continue;
      const seen = this.sight(vset(t0, x, y, z), spot) ? 1 : 0;
      // How far the eye gets past the spot, in three directions.
      let open = 0;
      for (const turn of [-0.35, 0, 0.35]) {
        const e = -0.1, c = Math.cos(e), far = w.raycast(x, y, z, Math.sin(az + turn) * c, Math.sin(e), -Math.cos(az + turn) * c, 5000);
        open += Math.log2(Math.min(far, 5000) / 20) / 8;
      }
      const score = 1.7 * open + 1.4 * seen - (d * 0.004 + h * 0.006);
      if (score > best) {
        best = score;
        vcopy(this.shot.pos, t0);
        this.head.set(az);
        // The spot sits in the lower part of the frame, the horizon in the upper.
        this.path.set(clamp(13 * DEG - down, -11 * DEG, 5 * DEG));
      }
    }
    if (best < 0) {
      // Nothing qualifies, for example deep in a chimney: go straight up until there is air.
      let y = spot[1] + 12;
      while (w.nearest(at[0], y, at[2], 6, this.hit).dist < 5 && y < spot[1] + 400) y += 6;
      vset(this.shot.pos, at[0], y, at[2]);
      this.path.set(-11 * DEG);
    }
  }

  // Cinematic -----------------------------------------------------------------------------------------------------------
  private direct(s: Readonly<Subject>, dt: number, o: Pose): void {
    const c = this.shot;
    c.time += dt;
    const p = s.pos;
    if (o.fixed) {
      // A fixed camera is done when the pilot is far away or behind something.
      const seen = this.sight(c.pos, p);
      c.blocked = seen ? 0 : c.blocked + dt;
      if (c.blocked > 0.25 || (c.kind === 'mount' && c.time > 1.2 && vdist(c.pos, p) > 150)) c.time = 1e9;
    }
    if (this.fresh || c.time > c.length) {
      this.pick(s);
      this.fresh = true;
    }
    const k = c.time / c.length, bank = s.bank;
    frame(s.heading, clamp(s.gamma, -70 * DEG, 25 * DEG), 0, f, r, u);
    if (c.kind === 'mount' || c.kind === 'long') {
      vcopy(o.p, c.pos);
      o.fixed = true;
      // A person pans the camera: a bit late, never perfectly centred, zooming to keep the pilot readable.
      const d = vdist(c.pos, p), lead = 0.1;
      for (let i = 0; i < 3; i++) t1[i] = p[i] + s.vel[i] * lead - c.pos[i];
      qlook(qa, t1, WORLD_UP);
      // Half the frame height in metres at the pilot: a wingsuit fills a quarter to a third of the picture.
      const wish = clamp(2 * Math.atan((c.kind === 'long' ? 3.2 : 3.6) / d), (c.kind === 'long' ? 2.6 : 5) * DEG, 72 * DEG);
      if (this.fresh) {
        qcopy(o.q, qa);
        o.fov = wish;
      } else {
        qslerp(o.q, qcopy(qb, o.q), qa, damp(c.kind === 'long' ? 7 : 13, dt));
        o.fov += (wish - o.fov) * damp(2.6, dt);
      }
      return;
    }
    o.fixed = false;
    const sd = c.side;
    let aimUp = 0, aimF = 0, tilt = 0.25, fov = 50;
    if (c.kind === 'drone') {
      const a = lerp(35, 95, k) * DEG;
      for (let i = 0; i < 3; i++) t0[i] = -f[i] * Math.cos(a) * 9 + r[i] * sd * Math.sin(a) * 9 + u[i] * lerp(2.6, 0.6, k);
      aimF = 1.5;
      fov = 46;
    } else if (c.kind === 'front') {
      for (let i = 0; i < 3; i++) t0[i] = f[i] * lerp(5.2, 4.1, k) + r[i] * sd * lerp(1.9, 0.7, k) + u[i] * lerp(-0.4, 0.5, k);
      aimUp = 0.15;
      tilt = -0.35;
      fov = 52;
    } else if (c.kind === 'wing') {
      for (let i = 0; i < 3; i++) t0[i] = f[i] * lerp(-0.6, 1.1, k) + r[i] * sd * 3 + u[i] * lerp(0.7, 0.35, k);
      aimF = 0.35;
      tilt = 0.45;
      fov = 58;
    } else if (c.kind === 'top') {
      for (let i = 0; i < 3; i++) t0[i] = -f[i] * lerp(3.5, 1.2, k) + u[i] * lerp(7.5, 9, k) + r[i] * sd * 0.6;
      aimF = 1.8;
      fov = 58;
    } else {
      qrot(t0, s.quat, vset(t0, 0.18 * sd, 0.42, 1.75));
      aimF = 9;
      tilt = 0.85;
      fov = 88;
    }
    if (this.fresh) {
      this.arm = 1;
      vset(this.lag, 0, 0, 0);
      vset(this.lagV, 0, 0, 0);
    }
    const w = 4.5;
    for (let i = 0; i < 3; i++) {
      this.lagV[i] += (-w * w * this.lag[i] - 1.7 * w * this.lagV[i] - (c.kind === 'boot' ? 0.05 : 0.4) * s.acc[i]) * dt;
      this.lag[i] += this.lagV[i] * dt;
      t0[i] += this.lag[i];
    }
    this.clear(s, t0, dt, 0.6);
    if (!this.fresh && c.kind !== 'boot') vlerp(o.p, o.p, t0, damp(9, dt));
    else vcopy(o.p, t0);
    for (let i = 0; i < 3; i++) t1[i] = f[i] * aimF + u[i] * aimUp - o.p[i];
    frame(s.heading, 0, bank * tilt, t2, r, u);
    qlook(qa, t1, c.kind === 'top' ? vset(t2, Math.sin(s.heading), 0.2, -Math.cos(s.heading)) : u);
    if (this.fresh) qcopy(o.q, qa);
    else qslerp(o.q, qcopy(qb, o.q), qa, damp(9, dt));
    o.fov = fov * DEG;
  }

  private sight(a: Readonly<Vec3>, b: Readonly<Vec3>): boolean {
    const d = vdist(a, b);
    if (d < 0.5) return true;
    return this.world.raycast(a[0], a[1], a[2], (b[0] - a[0]) / d, (b[1] - a[1]) / d, (b[2] - a[2]) / d, d - 0.4) >= d - 0.4;
  }

  /** Chooses the next shot. Close ground asks for cameras that stand on it. */
  private pick(s: Readonly<Subject>): void {
    const c = this.shot, n = this.shotCount++, flight = s.phase === 'flight';
    c.time = 0;
    c.blocked = 0;
    c.side = n % 2 ? 1 : -1;
    if (s.phase !== 'flight' && s.phase !== 'exit') {
      c.kind = n % 2 ? 'drone' : 'front';
      c.length = 6;
      return;
    }
    const far: ShotKind[] = ['drone', 'long', 'front', 'boot', 'wing', 'mount', 'top'];
    const close: ShotKind[] = ['mount', 'boot', 'mount', 'front', 'mount', 'wing', 'long'];
    let kind = (s.near < 70 ? close : far)[n % 7];
    if ((kind === 'mount' || kind === 'long') && !(flight && this.place(s, kind))) kind = n % 3 ? 'drone' : 'wing';
    c.kind = kind;
    c.length = kind === 'mount' ? 5.5 : kind === 'long' ? 5 : kind === 'boot' ? 3.2 : 4;
  }

  /** Finds a spot for a fixed camera near the coming path with a free view of it. */
  private place(s: Readonly<Subject>, kind: 'mount' | 'long'): boolean {
    const w = this.world, best: Vec3 = [0, 0, 0];
    let top = -1;
    s.ahead(kind === 'mount' ? 1.9 : 2.2, t0);
    s.ahead(kind === 'mount' ? 0.7 : 0.5, t1);
    s.ahead(3.4, t2);
    const h = Math.atan2(t2[0] - t1[0], -(t2[2] - t1[2])), rx = Math.cos(h), rz = Math.sin(h);
    // Far enough that a person could still pan along: about 250 degrees per second at the closest moment.
    const least = Math.max(8, vlen(s.vel) * 0.21), reach = kind === 'mount' ? [least, least * 1.4, least * 2, least * 3] : [70, 110, 160];
    for (const d of reach) for (const sd of [1, -1]) {
      const x = t0[0] + rx * d * sd, z = t0[2] + rz * d * sd, g = w.ground(x, z, t0[1] + 20);
      // On the ground or the wall when it is within reach, else hanging in the air like a drone.
      const y = Math.max(g + 1.6, t0[1] + (kind === 'mount' ? -3 : 25));
      if (kind === 'mount' && y > t0[1] + 14) continue;
      vset(f, x, y, z);
      if (w.nearest(x, y, z, 3, this.hit).dist < 0.9) continue;
      if (!this.sight(f, t0) || !this.sight(f, t1) || !this.sight(f, t2)) continue;
      const stands = y - g < 3 ? 1 : 0, wall = this.hit.dist < 3 ? 0.6 : 0;
      const score = kind === 'mount' ? 1.2 * stands + wall + 0.7 / (1 + d / 14) + 0.1 : 0.5 + 0.3 * stands + d / 500;
      if (score > top) {
        top = score;
        vcopy(best, f);
      }
    }
    if (top < 0) return false;
    vcopy(this.shot.pos, best);
    return true;
  }
}
