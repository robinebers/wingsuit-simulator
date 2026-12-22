import type { Quat, Vec3 } from '../../game/state';
import { clamp, quat, v3 } from '../../engine/math';

/**
 * The action camera in front of the renderer: a wide lens with barrel distortion, a sensor that is read out row by row, and
 * a mount that shivers in the wind.
 *
 * Distortion is the division model, source = d / (1 + lambda * |d|^2) with d and source in units of tan(angle). lambda = 0 is
 * rectilinear, -1/4 is a stereographic fisheye. It has an exact inverse, so the picture is resampled only once.
 */
export const ROWS = 17;

/** Free-running vibration of the mount: frequency in Hz, relative amplitude for pitch, yaw and roll. */
const SHIVER = [
  [7.3, 1.0, 0.8, 0.9],
  [12.9, 0.8, 0.9, 0.7],
  [19.7, 0.55, 0.45, 0.6],
  [31.1, 0.34, 0.3, 0.4],
  [47.3, 0.24, 0.2, 0.22],
  [83.9, 0.16, 0.16, 0.1],
] as const;

export class LensState {
  lambda = -0.11;
  /** Half size of the rectilinear source in tan units. */
  srcT: [number, number] = [1, 1];
  /** Half size of the output in lens units. */
  outS: [number, number] = [1, 1];
  /** xyz = small camera rotation (camera space, radians) while row i is read. Row 0 is the top of the picture. */
  rows = new Float32Array((ROWS + 1) * 4);

  copy(o: LensState) {
    this.lambda = o.lambda;
    this.srcT = [...o.srcT];
    this.outS = [...o.outS];
    this.rows.set(o.rows);
  }

  /** Fits the output rectangle into the source image: the corners touch, minus a margin for shutter skew and vibration. */
  fit(fovY: number, aspect: number, lambda: number, margin: number) {
    const ty = Math.tan(fovY / 2);
    const tx = ty * aspect;
    const s = (2 / (1 + Math.sqrt(1 - 4 * lambda * (tx * tx + ty * ty)))) * (1 - margin);
    this.lambda = lambda;
    this.srcT = [tx, ty];
    this.outS = [tx * s, ty * s];
  }

  /** Camera-space direction (x right, y up, -z forward) to output NDC (x right, y up). Null behind the camera. */
  project(dir: Vec3): [number, number] | null {
    if (dir[2] > -1e-3) return null;
    const x = dir[0] / -dir[2];
    const y = dir[1] / -dir[2];
    const k = 2 / (1 + Math.sqrt(1 - 4 * this.lambda * (x * x + y * y)));
    return [(x * k) / this.outS[0], (y * k) / this.outS[1]];
  }
}

export class Lens {
  now = new LensState();
  prev = new LensState();
  private lastQuat: Quat | null = null;
  private omega: Vec3 = [0, 0, 0];

  /**
   * @param readout seconds from the first to the last row
   * @param shiver  amplitude of the vibration in radians
   * @param pace    speed of the scene, below 1 in slow motion: the sensor is then read out that much faster in scene time
   */
  update(o: {
    fovY: number; aspect: number; lambda: number; margin: number; quat: Quat; dt: number; time: number;
    readout: number; shiver: number; exposure: number; pace: number; cut: boolean;
  }) {
    this.prev.copy(this.now);
    this.now.fit(o.fovY, o.aspect, o.lambda, o.margin);

    // Angular velocity of the camera in camera space, lightly smoothed so that uneven frame times do not shake the skew.
    if (this.lastQuat && !o.cut && o.dt > 1e-5) {
      let d = quat.mul(quat.conjugate(this.lastQuat), o.quat);
      if (d[3] < 0) d = [-d[0], -d[1], -d[2], -d[3]];
      const s = Math.hypot(d[0], d[1], d[2]);
      const k = s > 1e-9 ? (2 * Math.atan2(s, d[3])) / s / o.dt : 2 / o.dt;
      this.omega = v3.lerp(this.omega, [d[0] * k, d[1] * k, d[2] * k], 0.5);
    } else if (o.cut) this.omega = [0, 0, 0];
    if (o.dt > 1e-5 || !this.lastQuat) this.lastQuat = [...o.quat];

    const limit = 0.013;
    for (let i = 0; i <= ROWS; i++) {
      const t = (Math.min(i, ROWS - 1) / (ROWS - 1) - 0.5) * o.readout;
      const r = [this.omega[0] * t, this.omega[1] * t, this.omega[2] * t];
      if (o.shiver > 0)
        for (const [hz, ...amp] of SHIVER) {
          // What moves faster than the shutter smears out instead of shaking the picture.
          const x = Math.PI * hz * o.exposure * o.pace + 1e-6;
          const soft = Math.abs(Math.sin(x) / x);
          for (let a = 0; a < 3; a++) r[a] += o.shiver * amp[a] * soft * Math.sin(2 * Math.PI * hz * (1 + a * 0.071) * (o.time + t * o.pace) + a * 2.1 + hz);
        }
      for (let a = 0; a < 3; a++) this.now.rows[i * 4 + a] = clamp(r[a], -limit, limit);
    }
    if (o.cut) this.prev.copy(this.now);
  }
}
