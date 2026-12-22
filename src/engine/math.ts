import type { Quat, Vec3 } from '../game/state';

/** Column-major 4x4, the layout WGSL expects. */
export type Mat4 = Float32Array<ArrayBuffer>;

export const DEG = Math.PI / 180;
export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const saturate = (x: number) => clamp(x, 0, 1);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, x: number) => {
  const t = saturate((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
/** Frame-rate independent smoothing factor: value += (target - value) * damp(rate, dt). */
export const damp = (rate: number, dt: number) => 1 - Math.exp(-rate * dt);

// Vec3 -----------------------------------------------------------------------------------------------------------------
export const v3 = {
  add: (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s],
  addScaled: (a: Vec3, b: Vec3, s: number): Vec3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s],
  dot: (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  length: (a: Vec3) => Math.hypot(a[0], a[1], a[2]),
  normalize: (a: Vec3): Vec3 => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
  lerp: (a: Vec3, b: Vec3, t: number): Vec3 => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)],
};

// Quaternions (x, y, z, w) ---------------------------------------------------------------------------------------------
export const quat = {
  identity: (): Quat => [0, 0, 0, 1],
  fromAxisAngle: (axis: Vec3, angle: number): Quat => {
    const s = Math.sin(angle / 2);
    return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
  },
  mul: (a: Quat, b: Quat): Quat => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ],
  conjugate: (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]],
  normalize: (q: Quat): Quat => {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  },
  rotate: (q: Quat, v: Vec3): Vec3 => {
    const [x, y, z, w] = q;
    const tx = 2 * (y * v[2] - z * v[1]);
    const ty = 2 * (z * v[0] - x * v[2]);
    const tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  },
  slerp: (a: Quat, b: Quat, t: number): Quat => {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const s = d < 0 ? -1 : 1;
    d = Math.abs(d);
    let ka = 1 - t;
    let kb = t;
    if (d < 0.9995) {
      const th = Math.acos(d);
      const inv = 1 / Math.sin(th);
      ka = Math.sin((1 - t) * th) * inv;
      kb = Math.sin(t * th) * inv;
    }
    kb *= s;
    return quat.normalize([a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb, a[3] * ka + b[3] * kb]);
  },
  /** Rotation whose -Z points along `forward` and whose +Y is as close to `up` as possible. */
  lookAlong: (forward: Vec3, up: Vec3 = [0, 1, 0]): Quat => {
    const f = v3.normalize(forward);
    let r = v3.cross(f, up);
    if (v3.length(r) < 1e-5) r = v3.cross(f, [0, 0, -1]);
    r = v3.normalize(r);
    const u = v3.cross(r, f);
    // Rotation matrix columns are r, u, -f.
    const m00 = r[0], m10 = r[1], m20 = r[2];
    const m01 = u[0], m11 = u[1], m21 = u[2];
    const m02 = -f[0], m12 = -f[1], m22 = -f[2];
    const tr = m00 + m11 + m22;
    if (tr > 0) {
      const s = Math.sqrt(tr + 1) * 2;
      return [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4];
    }
    if (m00 > m11 && m00 > m22) {
      const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
      return [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
    }
    if (m11 > m22) {
      const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
      return [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s];
    }
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    return [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s];
  },
  /** Yaw clockwise from north, pitch up, roll right, all in radians. */
  fromYawPitchRoll: (yaw: number, pitch: number, roll = 0): Quat =>
    quat.mul(
      quat.mul(quat.fromAxisAngle([0, 1, 0], -yaw), quat.fromAxisAngle([1, 0, 0], pitch)),
      quat.fromAxisAngle([0, 0, 1], -roll),
    ),
};

// Mat4 -----------------------------------------------------------------------------------------------------------------
export const m4 = {
  create: (): Mat4 => {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  },
  /** out = a * b */
  mul: (out: Mat4, a: Mat4, b: Mat4): Mat4 => {
    const r = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let i = 0; i < 4; i++)
        r[c * 4 + i] = a[i] * b[c * 4] + a[4 + i] * b[c * 4 + 1] + a[8 + i] * b[c * 4 + 2] + a[12 + i] * b[c * 4 + 3];
    out.set(r);
    return out;
  },
  /** World-to-camera rotation for a camera orientation. The camera sits at the origin (camera-relative rendering). */
  viewFromQuat: (out: Mat4, q: Quat): Mat4 => {
    const [x, y, z, w] = q;
    const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - z * w), r02 = 2 * (x * z + y * w);
    const r10 = 2 * (x * y + z * w), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - x * w);
    const r20 = 2 * (x * z - y * w), r21 = 2 * (y * z + x * w), r22 = 1 - 2 * (x * x + y * y);
    out.set([r00, r01, r02, 0, r10, r11, r12, 0, r20, r21, r22, 0, 0, 0, 0, 1]);
    return out;
  },
  /** Camera/object-to-world rotation plus translation. */
  fromQuatPos: (out: Mat4, q: Quat, p: Vec3, s = 1): Mat4 => {
    const [x, y, z, w] = q;
    out.set([
      s * (1 - 2 * (y * y + z * z)), s * 2 * (x * y + z * w), s * 2 * (x * z - y * w), 0,
      s * 2 * (x * y - z * w), s * (1 - 2 * (x * x + z * z)), s * 2 * (y * z + x * w), 0,
      s * 2 * (x * z + y * w), s * 2 * (y * z - x * w), s * (1 - 2 * (x * x + y * y)), 0,
      p[0], p[1], p[2], 1,
    ]);
    return out;
  },
  /** Reverse-Z with the far plane at infinity: depth = near / distance. Jitter is in NDC. */
  perspective: (out: Mat4, fovY: number, aspect: number, near: number, jx = 0, jy = 0): Mat4 => {
    const f = 1 / Math.tan(fovY / 2);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[8] = -jx;
    out[9] = -jy;
    out[11] = -1;
    out[14] = near;
    return out;
  },
  /** Orthographic projection onto a box given in view space, z mapped to 0..1 with 1 nearest to the light. */
  ortho: (out: Mat4, l: number, r: number, b: number, t: number, zNear: number, zFar: number): Mat4 => {
    out.fill(0);
    out[0] = 2 / (r - l);
    out[5] = 2 / (t - b);
    out[10] = 1 / (zFar - zNear);
    out[12] = -(r + l) / (r - l);
    out[13] = -(t + b) / (t - b);
    out[14] = zFar / (zFar - zNear);
    out[15] = 1;
    return out;
  },
  invert: (out: Mat4, m: Mat4): Mat4 => {
    const a = Array.from(m);
    const inv = new Array(16).fill(0);
    for (let i = 0; i < 4; i++) inv[i * 5] = 1;
    for (let c = 0; c < 4; c++) {
      let p = c;
      for (let r = c + 1; r < 4; r++) if (Math.abs(a[c * 4 + r]) > Math.abs(a[c * 4 + p])) p = r;
      if (p !== c)
        for (let k = 0; k < 4; k++) {
          [a[k * 4 + c], a[k * 4 + p]] = [a[k * 4 + p], a[k * 4 + c]];
          [inv[k * 4 + c], inv[k * 4 + p]] = [inv[k * 4 + p], inv[k * 4 + c]];
        }
      const d = 1 / a[c * 4 + c];
      for (let k = 0; k < 4; k++) {
        a[k * 4 + c] *= d;
        inv[k * 4 + c] *= d;
      }
      for (let r = 0; r < 4; r++) {
        if (r === c) continue;
        const f = a[c * 4 + r];
        if (f === 0) continue;
        for (let k = 0; k < 4; k++) {
          a[k * 4 + r] -= f * a[k * 4 + c];
          inv[k * 4 + r] -= f * inv[k * 4 + c];
        }
      }
    }
    out.set(inv);
    return out;
  },
};

/** Low-discrepancy sequence used for sub-pixel jitter. */
export function halton(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}
