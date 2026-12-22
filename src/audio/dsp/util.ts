import { clamp } from '../../engine/math';

export { clamp, lerp, smoothstep } from '../../engine/math';

/** Small building blocks for the audio thread. Nothing here allocates after construction. */

/** One control step is 32 samples: 1500 Hz at 48 kHz. Fast enough to modulate flutter, slow enough to be cheap. */
export const STEP = 32;
export const TAU = 2 * Math.PI;
export const SPEED_OF_SOUND = 335;

/** Decibels to linear gain. */
export const db = (x: number): number => Math.exp(x * 0.11512925464970229);
/** Feedback factor of a decay that falls by 1/e in `seconds`. */
export const decay = (seconds: number, rate: number): number => Math.exp(-1 / (seconds * rate));

/** Amplitude of the airflow noise relative to 70 m/s. U^5.5 in power, gentler below 24 m/s where ears adapt. */
export function windLevel(speed: number): number {
  const u = Math.max(speed, 0.1);
  return (u / 70) ** 2.75 * Math.sqrt(1 + (24 / u) ** 2);
}

/** Soft clipper: transparent for quiet signals, never exceeds 1. */
export const soft = (x: number): number => {
  if (x > 3) return 1;
  if (x < -3) return -1;
  const s = x * x;
  return (x * (27 + s)) / (27 + 9 * s);
};

/** White noise from a full-period linear congruential generator. */
export class Noise {
  private s: number;
  constructor(seed: number) {
    this.s = (Math.imul(seed, 2654435761) ^ 0x5bd1e995) | 1;
    for (let i = 0; i < 8; i++) this.next();
  }
  /** Uniform in -1 .. 1, variance 1/3. */
  next(): number {
    this.s = (Math.imul(this.s, 1664525) + 1013904223) | 0;
    return this.s * 4.656612873077393e-10;
  }
  /** Uniform in 0 .. 1. */
  uni(): number {
    return this.next() * 0.5 + 0.5;
  }
  /** Roughly Gaussian, unit variance. */
  gauss(): number {
    return this.next() + this.next() + this.next();
  }
  fill(out: Float64Array, n: number): void {
    let s = this.s;
    for (let i = 0; i < n; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) | 0;
      out[i] = s * 4.656612873077393e-10;
    }
    this.s = s;
  }
}

/**
 * A bank of smooth random signals with unit variance, each with its own speed. They are the eddies: slow ones are
 * gusts, fast ones are the grain inside the roar. Two poles, so the value has no corners.
 */
export class Drifts {
  readonly value: Float64Array;
  private readonly inner: Float64Array;
  private readonly a: Float64Array;
  private readonly norm: Float64Array;
  constructor(
    private readonly noise: Noise,
    count: number,
    private readonly stepRate: number,
  ) {
    this.value = new Float64Array(count);
    this.inner = new Float64Array(count);
    this.a = new Float64Array(count);
    this.norm = new Float64Array(count);
  }
  setRate(i: number, hz: number): void {
    const a = 1 - Math.exp((-TAU * Math.min(hz, this.stepRate * 0.3)) / this.stepRate);
    const r2 = (1 - a) * (1 - a);
    this.a[i] = a;
    // Variance of white noise after two equal one-pole filters, inverted.
    this.norm[i] = Math.sqrt((3 * (1 - r2) ** 3) / (1 + r2)) / (a * a);
  }
  step(): void {
    const { value, inner, a, norm, noise } = this;
    for (let i = 0; i < value.length; i++) {
      const k = a[i];
      const y = inner[i] + k * (noise.next() * norm[i] - inner[i]);
      inner[i] = y;
      value[i] = value[i] + k * (y - value[i]);
    }
  }
}

/** Zero-delay state variable filter. Stays stable while its frequency moves. */
export class Svf {
  private a1 = 0;
  private a2 = 0;
  private a3 = 0;
  private z1 = 0;
  private z2 = 0;
  private k = 1;
  constructor(private readonly rate: number) {}
  set(freq: number, q: number): void {
    const g = Math.tan((Math.PI * clamp(freq, 5, this.rate * 0.45)) / this.rate);
    this.k = 1 / q;
    this.a1 = 1 / (1 + g * (g + this.k));
    this.a2 = g * this.a1;
    this.a3 = g * this.a2;
  }
  /** Band-pass with unity gain at the centre. */
  band(x: number): number {
    const v3 = x - this.z2;
    const v1 = this.a1 * this.z1 + this.a2 * v3;
    const v2 = this.z2 + this.a2 * this.z1 + this.a3 * v3;
    this.z1 = 2 * v1 - this.z1;
    this.z2 = 2 * v2 - this.z2;
    return v1 * this.k;
  }
  low(x: number): number {
    const v3 = x - this.z2;
    const v1 = this.a1 * this.z1 + this.a2 * v3;
    const v2 = this.z2 + this.a2 * this.z1 + this.a3 * v3;
    this.z1 = 2 * v1 - this.z1;
    this.z2 = 2 * v2 - this.z2;
    return v2;
  }
  high(x: number): number {
    const v3 = x - this.z2;
    const v1 = this.a1 * this.z1 + this.a2 * v3;
    const v2 = this.z2 + this.a2 * this.z1 + this.a3 * v3;
    this.z1 = 2 * v1 - this.z1;
    this.z2 = 2 * v2 - this.z2;
    return x - this.k * v1 - v2;
  }
  clear(): void {
    this.z1 = 0;
    this.z2 = 0;
  }
}

/** First-order low-pass. */
export class OnePole {
  private a = 1;
  private z = 0;
  constructor(private readonly rate: number) {}
  set(freq: number): void {
    this.a = 1 - Math.exp((-TAU * Math.min(freq, this.rate * 0.45)) / this.rate);
  }
  low(x: number): number {
    this.z += this.a * (x - this.z);
    return this.z;
  }
  clear(): void {
    this.z = 0;
  }
}

/**
 * Places a mono sound around the head: arrival time and head shadow per ear (Brown and Duda's spherical head), darker
 * from behind. Used for things that rush past in a tenth of a second, where the native HRTF panner would still be
 * fading between two directions.
 */
export class Binaural {
  private readonly buf = new Float64Array(64);
  private pos = 0;
  private delayL = 0;
  private delayR = 0;
  private toL = 0;
  private toR = 0;
  private b0L = 1;
  private b1L = 0;
  private b0R = 1;
  private b1R = 0;
  private readonly pole: number;
  private readonly c: number;
  private xL = 0;
  private yL = 0;
  private xR = 0;
  private yR = 0;
  private fresh = true;
  constructor(private readonly rate: number) {
    this.c = rate / (SPEED_OF_SOUND / 0.0875);
    this.pole = (1 - this.c) / (1 + this.c);
  }
  /** Next direction, reached at the end of the next run(). */
  aim(x: number, y: number, f: number): void {
    const lateral = Math.asin(clamp(x, -1, 1));
    const itd = (0.0875 / SPEED_OF_SOUND) * (Math.abs(lateral) + Math.abs(x)) * this.rate;
    this.toL = x > 0 ? itd : 0;
    this.toR = x > 0 ? 0 : itd;
    // Behind and below, shoulders and the back of the helmet take the edge off.
    const rear = 1 - 0.4 * clamp(-f, 0, 1) - 0.15 * clamp(-y, 0, 1);
    const shade = (toEar: number): number => (1.05 + 0.95 * Math.cos(Math.acos(clamp(toEar, -1, 1)) * 1.2)) * rear;
    const aL = shade(-x) * this.c;
    const aR = shade(x) * this.c;
    const n = 1 / (1 + this.c);
    this.b0L = (1 + aL) * n;
    this.b1L = (1 - aL) * n;
    this.b0R = (1 + aR) * n;
    this.b1R = (1 - aR) * n;
    if (this.fresh) {
      this.delayL = this.toL;
      this.delayR = this.toR;
      this.fresh = false;
    }
  }
  /** Adds one step of `input` to both ears, with the gain moving from g0 to g1. */
  run(input: Float64Array, g0: number, g1: number, outL: Float64Array, outR: Float64Array): void {
    const { buf, b0L, b1L, b0R, b1R, pole } = this;
    const dg = (g1 - g0) / STEP;
    const dL = (this.toL - this.delayL) / STEP;
    const dR = (this.toR - this.delayR) / STEP;
    let { pos, delayL, delayR, xL, yL, xR, yR } = this;
    let g = g0;
    for (let i = 0; i < STEP; i++) {
      g += dg;
      delayL += dL;
      delayR += dR;
      buf[pos] = input[i] * g;
      const iL = delayL | 0;
      const iR = delayR | 0;
      const a = buf[(pos - iL) & 63];
      const b = buf[(pos - iR) & 63];
      const l = a + (buf[(pos - iL - 1) & 63] - a) * (delayL - iL);
      const r = b + (buf[(pos - iR - 1) & 63] - b) * (delayR - iR);
      yL = b0L * l + b1L * xL - pole * yL;
      yR = b0R * r + b1R * xR - pole * yR;
      xL = l;
      xR = r;
      outL[i] = outL[i] + yL;
      outR[i] = outR[i] + yR;
      pos = (pos + 1) & 63;
    }
    this.pos = pos;
    this.delayL = delayL;
    this.delayR = delayR;
    this.xL = xL;
    this.yL = yL;
    this.xR = xR;
    this.yR = yR;
  }
  clear(): void {
    this.buf.fill(0);
    this.xL = this.yL = this.xR = this.yR = 0;
    this.fresh = true;
  }
}
