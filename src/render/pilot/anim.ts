/**
 * Pose of the pilot from the game state: clip sampling, layered blending, small procedural motion, forward kinematics.
 *
 * Bone frames: every bone's global rotation maps the axes of the standing rest pose (+Y crown, -Z face, +X right) into the
 * root frame. Turning a bone about its own axes is therefore `local * rotation` in those easy axes.
 */
import type { GLB } from '../../engine/assets';
import { clamp, damp, lerp, quat, saturate, smoothstep, v3 } from '../../engine/math';
import type { GameState, Phase, Vec3 } from '../../game/state';

type Q = Float32Array;

interface Clip {
  frames: number;
  duration: number;
  /** frames * bones * 4 */
  rot: Float32Array;
  /** frames * 3, position of the hips */
  hips: Float32Array;
  /** frames * morph targets */
  morph: Float32Array;
}

/** One pose: local rotations, hips position, morph weights. */
class PoseData {
  q: Float32Array;
  hips = new Float32Array(3);
  morph: Float32Array;
  constructor(bones: number, morphs: number) {
    this.q = new Float32Array(bones * 4);
    this.morph = new Float32Array(morphs);
  }
  copy(o: PoseData) {
    this.q.set(o.q);
    this.hips.set(o.hips);
    this.morph.set(o.morph);
  }
}

/** a = normalised blend of a and b, both quaternion arrays. `mask` scales the weight per bone. */
function mixInto(a: PoseData, b: PoseData, t: number, mask?: Float32Array) {
  const n = a.q.length / 4;
  for (let i = 0; i < n; i++) {
    const w = mask ? t * mask[i] : t;
    if (w <= 0) continue;
    nlerp(a.q, i * 4, a.q, i * 4, b.q, i * 4, w);
  }
  const wb = t;
  for (let k = 0; k < 3; k++) a.hips[k] += (b.hips[k] - a.hips[k]) * (mask ? 0 : wb);
  if (!mask) for (let k = 0; k < a.morph.length; k++) a.morph[k] += (b.morph[k] - a.morph[k]) * wb;
}

function nlerp(o: Q, oi: number, a: Q, ai: number, b: Q, bi: number, t: number) {
  const d = a[ai] * b[bi] + a[ai + 1] * b[bi + 1] + a[ai + 2] * b[bi + 2] + a[ai + 3] * b[bi + 3];
  const s = d < 0 ? -t : t, u = 1 - t;
  const x = a[ai] * u + b[bi] * s, y = a[ai + 1] * u + b[bi + 1] * s, z = a[ai + 2] * u + b[bi + 2] * s, w = a[ai + 3] * u + b[bi + 3] * s;
  const l = 1 / Math.hypot(x, y, z, w);
  o[oi] = x * l; o[oi + 1] = y * l; o[oi + 2] = z * l; o[oi + 3] = w * l;
}

/** out = out * slerp(identity, conj(ref) * p, w): adds what a pose does beyond the reference pose. */
function addDelta(out: PoseData, ref: PoseData, p: PoseData, w: number) {
  if (Math.abs(w) < 1e-4) return;
  const n = out.q.length / 4, a = ref.q, b = p.q, o = out.q;
  for (let i = 0; i < n * 4; i += 4) {
    const ax = -a[i], ay = -a[i + 1], az = -a[i + 2], aw = a[i + 3], bx = b[i], by = b[i + 1], bz = b[i + 2], bw = b[i + 3];
    let x = aw * bx + ax * bw + ay * bz - az * by, y = aw * by - ax * bz + ay * bw + az * bx, z = aw * bz + ax * by - ay * bx + az * bw, c = aw * bw - ax * bx - ay * by - az * bz;
    if (c < 0) { x = -x; y = -y; z = -z; c = -c; }
    x *= w; y *= w; z *= w; c = 1 + (c - 1) * w;
    const l = 1 / Math.hypot(x, y, z, c);
    mulInto(o, i, x * l, y * l, z * l, c * l);
  }
  for (let k = 0; k < 3; k++) out.hips[k] += (p.hips[k] - ref.hips[k]) * w;
  for (let k = 0; k < out.morph.length; k++) out.morph[k] += (p.morph[k] - ref.morph[k]) * w;
}

/** o[i] = o[i] * q */
function mulInto(o: Q, i: number, x: number, y: number, z: number, w: number) {
  const a = o[i], b = o[i + 1], c = o[i + 2], d = o[i + 3];
  o[i] = d * x + a * w + b * z - c * y;
  o[i + 1] = d * y - a * z + b * w + c * x;
  o[i + 2] = d * z + a * y - b * x + c * w;
  o[i + 3] = d * w - a * x - b * y - c * z;
}

/** Smooth 1D noise, -1..1. */
function noise(t: number, seed: number): number {
  const i = Math.floor(t), f = t - i, u = f * f * (3 - 2 * f);
  const h = (n: number) => { const s = Math.sin(n * 127.1 + seed * 311.7) * 43758.5453; return (s - Math.floor(s)) * 2 - 1; };
  return h(i) * (1 - u) + h(i + 1) * u;
}

/** Shoe sole relative to the ankle in the axes of the foot bone: heel and ball, right foot. The left foot mirrors x. */
const HEEL: Vec3 = [-0.002, -0.119, 0.058], BALL: Vec3 = [0.034, -0.119, -0.125];
/** Height of the soles in every standing clip. */
const SOLES = -0.98;
/** Second of the countdown in which the crouch begins. The clip's push starts half a second after that. */
const CROUCH = 2.5;
const THIGH = 0.4227, SHIN = 0.424;
/** Directions of thigh and shin in their bones' axes, right leg. */
const THIGH_DIR: Vec3 = [0.1112, -0.9935, 0.0237], SHIN_DIR: Vec3 = [0.1085, -0.9907, 0.0826];
/** Dorsal axis of the left hand, the altimeter needle turns around it. One turn is 12 000 feet. */
const DIAL: Vec3 = [-0.9133, 0.4032, 0.0576];

/** Bones that shiver in the wind: name, degrees at 60 m/s, frequency factor. */
const BUFFET: [string, number, number][] = [
  ['upperarm_L', 0.55, 1], ['upperarm_R', 0.55, 1.07], ['forearm_L', 0.8, 1.3], ['forearm_R', 0.8, 1.24], ['hand_L', 1.5, 1.7], ['hand_R', 1.5, 1.62],
  ['thigh_L', 0.35, 0.9], ['thigh_R', 0.35, 0.94], ['shin_L', 0.6, 1.2], ['shin_R', 0.6, 1.28], ['foot_L', 1.6, 1.8], ['foot_R', 1.6, 1.72], ['neck', 0.3, 0.8], ['head', 0.5, 1.1],
];

/** Shortest rotation from one unit vector to another. */
function between(a: Vec3, b: Vec3): [number, number, number, number] {
  const c = v3.cross(a, b), w = 1 + v3.dot(a, b);
  return w < 1e-5 ? [1, 0, 0, 0] : quat.normalize([c[0], c[1], c[2], w]);
}

export class Animator {
  readonly bones: string[];
  readonly targets: string[];
  /** Skinning matrices, 3 rows of 4 per bone. */
  readonly skin: Float32Array<ArrayBuffer>;
  /** Global bone transforms in the root frame, 3 rows of 4 per bone. */
  readonly global: Float32Array;
  readonly morph: Float32Array;

  private parent: Int16Array;
  private offset: Float32Array;
  private inverseBind: Float32Array;
  private clips = new Map<string, Clip>();
  private index = new Map<string, number>();
  private pose: PoseData;
  private from: PoseData;
  private a: PoseData;
  private b: PoseData;
  private ref: PoseData;
  private maskL: Float32Array;
  private maskR: Float32Array;
  private phase: Phase = 'loading';
  private fade = 1;
  private fadeTime = 0.3;
  private clock = 0;
  // Smoothed inputs.
  private roll = 0;
  private dive = 0;
  private flare = 0;
  private brakeL = 0;
  private brakeR = 0;
  private lookY = 0;
  private lookP = 0;
  private touch = 0;

  constructor(glb: GLB) {
    const skin = glb.skins[0];
    const nodes = skin.joints.map((j) => glb.nodes[j]);
    const n = nodes.length;
    this.bones = nodes.map((x) => x.name);
    this.bones.forEach((b, i) => this.index.set(b, i));
    this.parent = Int16Array.from(nodes.map((x) => skin.joints.indexOf(x.parent)));
    this.offset = Float32Array.from(nodes.flatMap((x) => x.translation));
    this.inverseBind = skin.inverseBind;
    this.targets = glb.meshes.find((m) => m.name === 'suit')!.targets;
    const suitNode = glb.nodes.findIndex((x) => x.name === 'suit');
    for (const a of glb.animations) {
      const frames = a.channels[0].times.length;
      const c: Clip = { frames, duration: a.duration, rot: new Float32Array(frames * n * 4), hips: new Float32Array(frames * 3), morph: new Float32Array(frames * this.targets.length) };
      for (const ch of a.channels) {
        const j = skin.joints.indexOf(ch.node);
        if (ch.path === 'rotation') for (let f = 0; f < frames; f++) for (let k = 0; k < 4; k++) c.rot[(f * n + j) * 4 + k] = ch.values[f * 4 + k];
        else if (ch.path === 'translation' && j === 0) c.hips.set(ch.values);
        else if (ch.path === 'weights' && ch.node === suitNode) c.morph.set(ch.values);
      }
      this.clips.set(a.name, c);
    }
    const mk = () => new PoseData(n, this.targets.length);
    this.pose = mk(); this.from = mk(); this.a = mk(); this.b = mk(); this.ref = mk();
    this.skin = new Float32Array(n * 12);
    this.global = new Float32Array(n * 12);
    this.morph = new Float32Array(this.targets.length);
    const side = (s: string) => Float32Array.from(this.bones.map((b) => (/^(clavicle|upperarm|forearm|sleeve|hand|grip|thumb|index|middle|ring|pinky)/.test(b) && b.endsWith(s) ? 1 : 0)));
    this.maskL = side('_L');
    this.maskR = side('_R');
    this.sample('stand_idle', 0, this.pose);
  }

  bone(name: string): number { return this.index.get(name)!; }

  /** True while the camera is on the helmet: the arms reach a little further forward, into the picture. */
  pov = false;
  private reachFwd = 0;
  private surface: Float32Array | null = null;
  private rootY = 0;
  private step = new Float32Array(2);
  private grounded = 0;
  private lean: [number, number] = [0, 0];
  /** Contact points of the shoes in the root frame: right heel, right ball, left heel, left ball. */
  readonly soles: Vec3[] = [[0.2, SOLES, 0], [0.2, SOLES, -0.2], [-0.2, SOLES, 0], [-0.2, SOLES, -0.2]];
  /** Elevations of the visible ground below `soles`, or null in the air. */
  ground(h: Float32Array | null, rootY: number) { this.surface = h; this.rootY = rootY; }

  /** Both brakes, 0 hands up .. 1 pulled to the hips. */
  get brakes(): [number, number] { return [Math.max(this.brakeL, this.touch), Math.max(this.brakeR, this.touch)]; }

  /** A point of the bind pose as the bone carries it now, root frame. */
  carry(bone: string, p: Vec3): Vec3 {
    const o = this.index.get(bone)! * 12, S = this.skin;
    return [0, 1, 2].map((k) => S[o + k * 4] * p[0] + S[o + k * 4 + 1] * p[1] + S[o + k * 4 + 2] * p[2] + S[o + k * 4 + 3]) as Vec3;
  }
  /** Middle of the closed hand, root frame. */
  palm(side: 'L' | 'R'): Vec3 {
    const G = this.global, a = this.index.get(`middle1_${side}`)! * 12, b = this.index.get(`hand_${side}`)! * 12, c = this.index.get(`middle2_${side}`)! * 12;
    return [0, 1, 2].map((k) => 0.5 * G[a + k * 4 + 3] + 0.15 * G[b + k * 4 + 3] + 0.35 * G[c + k * 4 + 3]) as Vec3;
  }

  private emptyPack = 0;
  private handle = true;
  /** How flat the emptied pack is, and whether the pilot chute handle is still on it. */
  pack(empty: number, handle: boolean) { this.emptyPack = empty; this.handle = handle; }

  private sample(name: string, t: number, out: PoseData, loop = true) {
    const c = this.clips.get(name)!, n = this.bones.length, m = this.targets.length;
    const x = loop ? ((t % c.duration) + c.duration) % c.duration : clamp(t, 0, c.duration);
    const f = Math.min((x / c.duration) * (c.frames - 1), c.frames - 1), i = Math.min(Math.floor(f), c.frames - 2), u = f - i;
    for (let b = 0; b < n; b++) nlerp(out.q, b * 4, c.rot, (i * n + b) * 4, c.rot, ((i + 1) * n + b) * 4, u);
    for (let k = 0; k < 3; k++) out.hips[k] = lerp(c.hips[i * 3 + k], c.hips[i * 3 + 3 + k], u);
    for (let k = 0; k < m; k++) out.morph[k] = lerp(c.morph[i * m + k], c.morph[(i + 1) * m + k], u);
  }

  /** Flight pose: neutral plus what each manoeuvre adds. */
  private flight(t: number, out: PoseData) {
    this.sample('fly_neutral', t, out);
    this.ref.copy(out);
    const add = (clip: string, w: number) => { if (w > 1e-3) { this.sample(clip, t, this.b); addDelta(out, this.ref, this.b, w); } };
    add('fly_right', saturate(this.roll) * (1 - 0.35 * this.dive));
    add('fly_left', saturate(-this.roll) * (1 - 0.35 * this.dive));
    add('fly_dive', this.dive);
    add('fly_flare', this.flare);
    add('fly_pov', this.reachFwd);
  }

  private hanging(t: number, out: PoseData) {
    this.sample('canopy_sit', t, out);
    this.sample('canopy_brake', t, this.b);
    mixInto(out, this.b, this.brakeL, this.maskL);
    mixInto(out, this.b, this.brakeR, this.maskR);
    if (this.touch > 0.001) { this.sample('land_flare', 1.2, this.b, false); mixInto(out, this.b, this.touch); }
  }

  /** `jump`: time did not continue since the last frame (film cut). Every smoothed value starts at its target. */
  update(s: GameState, dt: number, jump = false) {
    const c = s.controls, sdt = jump ? 1e3 : dt * (s.timeScale || 1);
    if (!jump) this.clock += sdt;
    if (jump) { this.phase = s.phase; this.fade = 1; this.grounded = 0; }
    if (s.phase !== this.phase) {
      const instant = this.phase === 'loading' || s.phase === 'title' || s.phase === 'loading' || (s.phase === 'countdown' && this.phase !== 'title');
      this.from.copy(this.pose);
      this.fade = instant || (s.phase === 'countdown') ? 1 : 0;
      this.fadeTime = s.phase === 'exit' ? 0.02 : s.phase === 'flight' ? 0.5 : s.phase === 'landed' ? 0.7 : s.phase === 'deploy' ? 0.18 : s.phase === 'canopy' ? 0.5 : 0.3;
      this.phase = s.phase;
    }
    const k = damp(7, sdt);
    this.roll += (clamp(c.roll, -1, 1) - this.roll) * k;
    this.dive += (saturate(Math.max(c.tuck, c.pitch * 0.75)) - this.dive) * k;
    this.flare += (saturate(-c.pitch) - this.flare) * k;
    this.reachFwd += ((this.pov ? 1 - 0.8 * this.dive : 0) - this.reachFwd) * (this.pov ? damp(4, sdt) : 1);
    const under = s.phase === 'canopy' || s.phase === 'deploy';
    this.brakeL += ((under ? saturate(-c.roll * 0.9 - c.pitch * 0.9) : 0) - this.brakeL) * k;
    this.brakeR += ((under ? saturate(c.roll * 0.9 - c.pitch * 0.9) : 0) - this.brakeR) * k;
    this.touch += ((s.phase === 'canopy' ? smoothstep(5, 1.4, s.agl) * saturate(0.35 - c.pitch) : 0) - this.touch) * damp(5, sdt);

    const p = this.pose, t = this.clock;
    switch (s.phase) {
      case 'loading': case 'title': this.sample('stand_idle', t, p); break;
      case 'countdown': {
        // The last half second belongs to the crouch: at zero the legs push.
        this.sample('stand_idle', t, p);
        const w = smoothstep(CROUCH, CROUCH + 0.16, s.phaseTime);
        if (w > 0) { this.sample('exit_push', s.phaseTime - CROUCH, this.a, false); mixInto(p, this.a, w); }
        break;
      }
      case 'exit': {
        this.sample('exit_push', 3 - CROUCH + s.phaseTime, p, false);
        const w = smoothstep(1.1, 2.1, s.phaseTime);
        if (w > 0) { this.flight(t, this.a); mixInto(p, this.a, w); }
        break;
      }
      case 'flight': this.flight(t, p); break;
      case 'deploy': {
        this.sample('deploy', s.phaseTime, p, false);
        const w = Math.max(smoothstep(2.2, 3.1, s.phaseTime), smoothstep(0.5, 0.95, s.canopy));
        if (w > 0) { this.hanging(t, this.a); mixInto(p, this.a, w); }
        break;
      }
      case 'canopy': this.hanging(t, p); break;
      // Without a parachute the pilot has slid to a stop on the belly.
      case 'landed': this.sample(s.canopy > 0 ? 'stand_land' : 'fly_neutral', t, p); break;
      case 'crashed': this.sample('fly_neutral', 0.7, p); break;
    }
    if (this.fade < 1) {
      this.fade = Math.min(1, this.fade + sdt / this.fadeTime);
      const e = this.fade * this.fade * (3 - 2 * this.fade);
      this.a.copy(p); p.copy(this.from); mixInto(p, this.a, e);
      if (this.fade < 1) { /* keep blending from the pose at the moment of the change */ }
    }
    this.procedural(s, sdt, p);
    this.solve(p);
    this.plant(s, p, sdt);
    this.flattenPack();
    // The suit is only as full as its pressure. Standing and hanging shapes were solved slack already.
    this.morph.set(p.morph);
    const air = s.phase === 'exit' || s.phase === 'flight' || s.phase === 'deploy';
    if (air) this.morph[0] *= lerp(smoothstep(1.2, 0, s.phase === 'exit' ? s.phaseTime : 9), 1, saturate(s.pressure));
    if (s.phase === 'crashed' || (s.phase === 'landed' && s.canopy <= 0)) this.morph[0] = 0;
  }

  /** The pack loses its volume once the canopy is out: scale along the bind pose's vertical above the back panel. */
  private flattenPack() {
    const S = this.skin, squash = (bone: string, k: number, y0: number) => {
      const o = this.index.get(bone)! * 12;
      for (let r = 0; r < 3; r++) { S[o + r * 4 + 3] += S[o + r * 4 + 1] * y0 * (1 - k); S[o + r * 4 + 1] *= k; }
    };
    if (this.emptyPack > 0) squash('pack', 1 - 0.68 * this.emptyPack, 0.118);
    if (!this.handle) { const o = this.index.get('pc')! * 12; S.fill(0, o, o + 12); for (let r = 0; r < 3; r++) S[o + r * 4 + 3] = this.global[this.index.get('hips')! * 12 + r * 4 + 3]; }
  }

  private at(bone: string, q: Vec3): Vec3 {
    const o = this.index.get(bone)! * 12, G = this.global;
    return [0, 1, 2].map((k) => G[o + k * 4] * q[0] + G[o + k * 4 + 1] * q[1] + G[o + k * 4 + 2] * q[2] + G[o + k * 4 + 3]) as Vec3;
  }
  private dir(bone: string, q: Vec3): Vec3 { return v3.sub(this.at(bone, q), this.at(bone, [0, 0, 0])); }

  /** Turns a bone (and everything below it) by a rotation given in the root frame. */
  private turnGlobal(p: PoseData, bone: string, q: [number, number, number, number]) {
    const i = this.index.get(bone)!, chain: number[] = [];
    for (let b = this.parent[i]; b >= 0; b = this.parent[b]) chain.unshift(b);
    let P: [number, number, number, number] = [0, 0, 0, 1];
    for (const b of chain) P = quat.mul(P, [p.q[b * 4], p.q[b * 4 + 1], p.q[b * 4 + 2], p.q[b * 4 + 3]]);
    const L = quat.mul(quat.mul(quat.conjugate(P), q), quat.mul(P, [p.q[i * 4], p.q[i * 4 + 1], p.q[i * 4 + 2], p.q[i * 4 + 3]]));
    p.q.set(quat.normalize(L), i * 4);
  }

  /** Height the hips moved to stand on the visible ground, kept for the first moments of the jump. */
  private drop = 0;
  private rise = [0, 0];
  /** Ankles in the world from the crouch until the legs are stretched. */
  private hold: [Vec3, Vec3] | null = null;
  private loose = [0, 0];

  /**
   * Puts both shoes on the visible ground: the hips follow the lower foot, the knees take the rest, the soles follow the slope.
   * From the crouch on the feet stay where they are in the world while the body leaves, until the legs are straight.
   */
  private plant(s: GameState, p: PoseData, dt: number) {
    const names = ['R', 'L'] as const, sign = [1, -1];
    const contact = () => names.forEach((n, i) => { const m = sign[i]; this.soles[i * 2] = this.at(`foot_${n}`, [HEEL[0] * m, HEEL[1], HEEL[2]]); this.soles[i * 2 + 1] = this.at(`foot_${n}`, [BALL[0] * m, BALL[1], BALL[2]]); });
    contact();
    const h = this.surface, leaving = s.phase === 'exit' && s.phaseTime < 0.9 && this.hold !== null, crouching = s.phase === 'countdown' && s.phaseTime > CROUCH;
    if (h) {
      const first = this.grounded === 0, k = first ? 1 : damp(10, dt);
      this.grounded = 1;
      // The visible rock may lie metres behind the survey surface the simulation stands on.
      const want = [0, 1].map((i) => clamp(0.5 * (h[i * 2] + h[i * 2 + 1]) - this.rootY - SOLES, -4, 0.9)), base = Math.min(want[0], want[1]);
      for (const i of [0, 1]) {
        this.step[i] += (Math.min(want[i], base + 0.5) - this.step[i]) * k;
        this.rise[i] += (clamp(h[i * 2 + 1] - h[i * 2], -0.12, 0.12) - this.rise[i]) * k;
      }
      const low = Math.min(this.step[0], this.step[1]), high = Math.max(this.step[0], this.step[1]);
      // Bend the upper leg rather than stretch the lower one; a steep ledge also drops the hips a little further.
      this.drop = low - 0.10 * smoothstep(0.12, 0.45, high - low);
    } else if (!leaving) {
      this.grounded = 0;
      this.hold = null;
      this.loose = [0, 0];
      return;
    }
    p.hips[1] += this.drop * (leaving ? 1 - smoothstep(0.1, 0.9, s.phaseTime) : 1);
    this.solve(p);
    const back = quat.conjugate(s.quat);
    if (!crouching && !leaving) { this.hold = null; this.loose = [0, 0]; }
    if (crouching && !this.hold) this.hold = [0, 1].map((i) => { const A = this.at(`foot_${names[i]}`, [0, 0, 0]); return v3.add(quat.rotate(s.quat, [A[0], A[1] + this.step[i] - this.drop, A[2]]), s.pos); }) as [Vec3, Vec3];
    names.forEach((n, i) => {
      const m = sign[i], H = this.at(`thigh_${n}`, [0, 0, 0]), K = this.at(`shin_${n}`, [0, 0, 0]), A = this.at(`foot_${n}`, [0, 0, 0]), full = (THIGH + SHIN) * 0.998;
      let T: Vec3 = this.hold ? quat.rotate(back, v3.sub(this.hold[i], s.pos)) : [A[0], A[1] + this.step[i] - this.drop, A[2]], w = 1;
      if (leaving) {
        // Straight leg: the shoe leaves the rock and swings into the pose of the clip.
        if (this.loose[i] > 0 || v3.length(v3.sub(T, H)) > full) this.loose[i] += dt;
        w = 1 - smoothstep(0, 0.22, this.loose[i]);
        if (w <= 0) return;
        const r = v3.sub(T, H), l = v3.length(r);
        T = v3.lerp(A, v3.addScaled(H, r, Math.min(l, full) / l), w);
      }
      const d = v3.sub(T, H), L = Math.min(v3.length(d), full), u = v3.normalize(d);
      const bend = v3.sub(K, H), pole = v3.normalize(v3.addScaled(bend, u, -v3.dot(bend, u)));
      const a = Math.acos(clamp((THIGH * THIGH + L * L - SHIN * SHIN) / (2 * THIGH * L), -1, 1));
      const knee = v3.add(v3.scale(u, Math.cos(a) * THIGH), v3.scale(pole, Math.sin(a) * THIGH));
      this.turnGlobal(p, `thigh_${n}`, between(v3.normalize(this.dir(`thigh_${n}`, [THIGH_DIR[0] * m, THIGH_DIR[1], THIGH_DIR[2]])), v3.normalize(knee)));
      this.solve(p);
      const shin = v3.sub(v3.addScaled(H, u, L), this.at(`shin_${n}`, [0, 0, 0]));
      this.turnGlobal(p, `shin_${n}`, between(v3.normalize(this.dir(`shin_${n}`, [SHIN_DIR[0] * m, SHIN_DIR[1], SHIN_DIR[2]])), v3.normalize(shin)));
      this.solve(p);
      // Sole along the slope between heel and ball; when the leg is almost straight the heel comes up first.
      const heel = this.at(`foot_${n}`, [HEEL[0] * m, HEEL[1], HEEL[2]]), ball = this.at(`foot_${n}`, [BALL[0] * m, BALL[1], BALL[2]]), now = v3.sub(ball, heel);
      const off = leaving ? 0.13 * smoothstep(0.8, 1, L / full) : 0, flat = Math.hypot(now[0], now[2]) || 1, to: Vec3 = [now[0], ((this.rise[i] - off) * flat) / 0.187, now[2]];
      const q = between(v3.normalize(now), v3.normalize(to));
      this.turnGlobal(p, `foot_${n}`, quat.normalize([q[0] * w, q[1] * w, q[2] * w, 1 + (q[3] - 1) * w]));
      this.solve(p);
    });
    contact();
  }

  private turnBone(p: PoseData, name: string, ax: number, ay: number, az: number) {
    const a = Math.hypot(ax, ay, az);
    if (a < 1e-6) return;
    const h = Math.sin(a / 2) / a;
    mulInto(p.q, this.index.get(name)! * 4, ax * h, ay * h, az * h, Math.cos(a / 2));
  }

  private look: PoseData | null = null;
  private procedural(s: GameState, dt: number, p: PoseData) {
    this.look ??= new PoseData(this.bones.length, this.targets.length);
    const flying = s.phase === 'exit' || s.phase === 'flight' || s.phase === 'deploy', hanging = s.phase === 'canopy' || s.phase === 'landed';
    // Head: free look, a glance into the turn, and the horizon.
    const wantY = clamp(-s.controls.lookYaw * 0.7 - (flying || hanging ? s.controls.roll * 0.38 : 0), -1.1, 1.1);
    const wantP = clamp(s.controls.lookPitch * 0.6 + (flying ? 0.18 * this.dive - 0.15 * this.flare : 0), -0.6, 0.6);
    const k = damp(5, dt);
    this.lookY += (wantY - this.lookY) * k;
    this.lookP += (wantP - this.lookP) * k;
    this.turnBone(p, 'neck', this.lookP * 0.35, this.lookY * 0.35, 0);
    this.turnBone(p, 'head', this.lookP * 0.65, this.lookY * 0.65, -this.lookY * 0.1);
    // On the ground the pilot leans into the wind and gives way to its gusts.
    const back = quat.conjugate(s.quat), wind = quat.rotate(back, s.wind), stands = s.phase === 'title' || s.phase === 'countdown' || (s.phase === 'landed' && s.canopy > 0);
    const slow = damp(1.6, dt), deg = Math.PI / 180;
    this.lean[0] += ((stands ? clamp(-wind[2] * 0.5, -5, 11) * deg : 0) - this.lean[0]) * slow;
    this.lean[1] += ((stands ? clamp(wind[0] * 0.5, -8, 8) * deg : 0) - this.lean[1]) * slow;
    const [lx, lz] = this.lean;
    if (Math.abs(lx) + Math.abs(lz) > 1e-4) for (const [b, w] of [['hips', 0.35], ['spine1', 0.35], ['spine2', 0.3], ['neck', -0.4]] as const) this.turnBone(p, b, lx * w, 0, lz * w);
    // Altimeter: height above the valley floor.
    this.turnBone(p, 'needle', ...(DIAL.map((q) => -q * ((((s.pos[1] - 800) * 3.2808) / 12000) % 1) * 2 * Math.PI) as Vec3));
    // Buffeting grows with dynamic pressure, rough air and an empty suit.
    const v = s.airspeed / 60, q = v * v;
    const rough = flying ? 0.55 * q + 1.6 * s.turbulence * Math.min(1, v * 1.6) + 1.2 * (1 - s.pressure) * Math.min(1, q * 3) + 2.2 * s.stall * Math.min(1, v * 2) : 0.12 * s.turbulence + 0.5 * s.stall;
    if (rough > 0.003) {
      const t = this.clock, A = Math.min(rough, 2.5) * (Math.PI / 180);
      BUFFET.forEach(([b, amp, f], i) => {
        const w = t * 7.5 * f, a = A * amp;
        this.turnBone(p, b, a * (noise(w, i * 3) + 0.5 * noise(w * 2.3, i * 3 + 50)), a * 0.7 * noise(w * 0.9, i * 3 + 1), a * (noise(w * 1.1, i * 3 + 2) + 0.5 * noise(w * 2.1, i * 3 + 51)));
      });
    }
  }

  /** Forward kinematics and skinning matrices. */
  private solve(p: PoseData) {
    const n = this.bones.length, G = this.global, S = this.skin, I = this.inverseBind, q = p.q;
    for (let b = 0; b < n; b++) {
      const i = b * 4, x = q[i], y = q[i + 1], z = q[i + 2], w = q[i + 3];
      const r = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
      const t = b === 0 ? p.hips : this.offset.subarray(b * 3, b * 3 + 3), o = b * 12, P = this.parent[b];
      if (P < 0) {
        for (let k = 0; k < 3; k++) { G[o + k * 4] = r[k * 3]; G[o + k * 4 + 1] = r[k * 3 + 1]; G[o + k * 4 + 2] = r[k * 3 + 2]; G[o + k * 4 + 3] = t[k]; }
      } else {
        const g = P * 12;
        for (let k = 0; k < 3; k++) {
          const a = G[g + k * 4], c = G[g + k * 4 + 1], d = G[g + k * 4 + 2];
          G[o + k * 4] = a * r[0] + c * r[3] + d * r[6];
          G[o + k * 4 + 1] = a * r[1] + c * r[4] + d * r[7];
          G[o + k * 4 + 2] = a * r[2] + c * r[5] + d * r[8];
          G[o + k * 4 + 3] = a * t[0] + c * t[1] + d * t[2] + G[g + k * 4 + 3];
        }
      }
      // inverseBind is column-major 4x4
      const m = b * 16;
      for (let k = 0; k < 3; k++) {
        const a = G[o + k * 4], c = G[o + k * 4 + 1], d = G[o + k * 4 + 2];
        S[o + k * 4] = a * I[m] + c * I[m + 1] + d * I[m + 2];
        S[o + k * 4 + 1] = a * I[m + 4] + c * I[m + 5] + d * I[m + 6];
        S[o + k * 4 + 2] = a * I[m + 8] + c * I[m + 9] + d * I[m + 10];
        S[o + k * 4 + 3] = a * I[m + 12] + c * I[m + 13] + d * I[m + 14] + G[o + k * 4 + 3];
      }
    }
  }
}
