import type { Quat, Vec3 } from '../game/state';

// Small allocation-free helpers for the 240 Hz loop. `out` may alias an input unless noted.

export const DEG = Math.PI / 180;
export const TAU = Math.PI * 2;
export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const saturate = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, x: number) => {
  const t = saturate((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
/** Smoothing factor that gives the same result for any step size. */
export const damp = (rate: number, dt: number) => 1 - Math.exp(-rate * dt);
/** Wraps an angle to -PI .. PI. */
export const wrap = (a: number) => {
  a = (a + Math.PI) % TAU;
  return a < 0 ? a + Math.PI : a - Math.PI;
};

export const vset = (o: Vec3, x: number, y: number, z: number): Vec3 => {
  o[0] = x;
  o[1] = y;
  o[2] = z;
  return o;
};
export const vcopy = (o: Vec3, a: Readonly<Vec3>): Vec3 => vset(o, a[0], a[1], a[2]);
export const vdot = (a: Readonly<Vec3>, b: Readonly<Vec3>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const vlen = (a: Readonly<Vec3>) => Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
export const vdist = (a: Readonly<Vec3>, b: Readonly<Vec3>) => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2);
export const vcross = (o: Vec3, a: Readonly<Vec3>, b: Readonly<Vec3>): Vec3 =>
  vset(o, a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
export const vnorm = (o: Vec3, a: Readonly<Vec3>): Vec3 => {
  const l = vlen(a) || 1;
  return vset(o, a[0] / l, a[1] / l, a[2] / l);
};
export const vlerp = (o: Vec3, a: Readonly<Vec3>, b: Readonly<Vec3>, t: number): Vec3 =>
  vset(o, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
/** o = a + b * s */
export const vmad = (o: Vec3, a: Readonly<Vec3>, b: Readonly<Vec3>, s: number): Vec3 =>
  vset(o, a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s);

/** Rotates v by q. */
export const qrot = (o: Vec3, q: Readonly<Quat>, v: Readonly<Vec3>): Vec3 => {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return vset(o, v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx);
};
/** Rotates v by the inverse of q (world to body). */
export const qrotInv = (o: Vec3, q: Readonly<Quat>, v: Readonly<Vec3>): Vec3 => {
  const x = -q[0], y = -q[1], z = -q[2], w = q[3];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return vset(o, v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx);
};
export const qset = (o: Quat, x: number, y: number, z: number, w: number): Quat => {
  o[0] = x;
  o[1] = y;
  o[2] = z;
  o[3] = w;
  return o;
};
export const qcopy = (o: Quat, a: Readonly<Quat>): Quat => qset(o, a[0], a[1], a[2], a[3]);
export const qnorm = (o: Quat): Quat => {
  const l = Math.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]) || 1;
  return qset(o, o[0] / l, o[1] / l, o[2] / l, o[3] / l);
};
export const qmul = (o: Quat, a: Readonly<Quat>, b: Readonly<Quat>): Quat =>
  qset(
    o,
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  );
export const qaxis = (o: Quat, x: number, y: number, z: number, angle: number): Quat => {
  const s = Math.sin(angle / 2);
  return qset(o, x * s, y * s, z * s, Math.cos(angle / 2));
};
/** Advances an orientation by body rates (rad/s) over dt. Exact for constant rates. */
export const qintegrate = (q: Quat, wx: number, wy: number, wz: number, dt: number): Quat => {
  const w = Math.sqrt(wx * wx + wy * wy + wz * wz);
  if (w < 1e-9) return q;
  const h = (w * dt) / 2;
  const s = Math.sin(h) / w;
  const x = wx * s, y = wy * s, z = wz * s, c = Math.cos(h);
  const ax = q[0], ay = q[1], az = q[2], aw = q[3];
  qset(
    q,
    aw * x + ax * c + ay * z - az * y,
    aw * y - ax * z + ay * c + az * x,
    aw * z + ax * y - ay * x + az * c,
    aw * c - ax * x - ay * y - az * z,
  );
  return qnorm(q);
};
export const qslerp = (o: Quat, a: Readonly<Quat>, b: Readonly<Quat>, t: number): Quat => {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const s = d < 0 ? -1 : 1;
  d *= s;
  let ka = 1 - t, kb = t;
  if (d < 0.9995) {
    const th = Math.acos(d), inv = 1 / Math.sin(th);
    ka = Math.sin((1 - t) * th) * inv;
    kb = Math.sin(t * th) * inv;
  }
  kb *= s;
  return qnorm(qset(o, a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb, a[3] * ka + b[3] * kb));
};
/** Orientation whose columns are right (x), up (y) and back (z). The three must be orthonormal. */
export const qbasis = (o: Quat, r: Readonly<Vec3>, u: Readonly<Vec3>, b: Readonly<Vec3>): Quat => {
  const m00 = r[0], m10 = r[1], m20 = r[2];
  const m01 = u[0], m11 = u[1], m21 = u[2];
  const m02 = b[0], m12 = b[1], m22 = b[2];
  const tr = m00 + m11 + m22;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    return qset(o, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4);
  }
  if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    return qset(o, s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
  }
  if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    return qset(o, (m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s);
  }
  const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
  return qset(o, (m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s);
};

const _f: Vec3 = [0, 0, 0], _r: Vec3 = [0, 0, 0], _u: Vec3 = [0, 0, 0];
/** Orientation with -Z along `fwd` and +Y as close to `up` as possible. */
export const qlook = (o: Quat, fwd: Readonly<Vec3>, up: Readonly<Vec3>): Quat => {
  vnorm(_f, fwd);
  vcross(_r, _f, up);
  if (vlen(_r) < 1e-5) vcross(_r, _f, Math.abs(_f[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]);
  vnorm(_r, _r);
  vcross(_u, _r, _f);
  return qbasis(o, _r, _u, vset(_f, -_f[0], -_f[1], -_f[2]));
};
/** Heading clockwise from north, pitch up, bank right. */
export const qeuler = (o: Quat, yaw: number, pitch: number, roll: number): Quat => {
  const q1: Quat = [0, 0, 0, 1], q2: Quat = [0, 0, 0, 1];
  qmul(o, qaxis(q1, 0, 1, 0, -yaw), qaxis(q2, 1, 0, 0, pitch));
  return qmul(o, qcopy(q1, o), qaxis(q2, 0, 0, 1, -roll));
};

/** Small deterministic random generator. */
export const rng = (seed: number) => {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
