import { P, WATER_FIELDS } from '../params';
import { Drifts, Noise, OnePole, STEP, Svf, TAU, clamp, smoothstep, soft } from './util';

/**
 * Falling or running water at one place. Mono: the native HRTF panner behind it gives it its direction. The main
 * thread sets the balance of the three parts and the low-pass from distance, drop and flow.
 */
export class Water {
  readonly out = new Float64Array(STEP);
  private readonly noise: Noise;
  private readonly drift: Drifts;
  private readonly rumble: Svf;
  private readonly body: Svf;
  private readonly spray: Svf;
  private readonly airA: OnePole;
  private readonly airB: OnePole;
  private readonly gain = new Float64Array(3);
  private cutoff = 0;

  constructor(
    seed: number,
    private readonly index: number,
    rate: number,
  ) {
    this.noise = new Noise(seed);
    this.drift = new Drifts(new Noise(seed + 1), 5, rate / STEP);
    // The veil of a tall fall sways and lands in clumps, the spray sizzles on top.
    [0.22 + 0.05 * index, 1.1, 3.4 + 0.7 * index, 11, 46].forEach((hz, i) => this.drift.setRate(i, hz));
    this.rumble = new Svf(rate);
    this.rumble.set(78 + 9 * index, 0.8);
    this.body = new Svf(rate);
    this.body.set(430 + 55 * index, 0.5);
    this.spray = new Svf(rate);
    this.spray.set(3900 + 350 * index, 0.42);
    this.airA = new OnePole(rate);
    this.airB = new OnePole(rate);
  }

  run(p: Float64Array): void {
    const { out, noise, drift, gain, rumble, body, spray, airA, airB } = this;
    const at = P.water + this.index * WATER_FIELDS;
    const a = p[at];
    const b = p[at + 1];
    const c = p[at + 2];
    if (a + b + c + gain[0] + gain[1] + gain[2] < 1e-6) {
      out.fill(0);
      return;
    }
    drift.step();
    const v = drift.value;
    const sway = 0.2 * v[0];
    const ga = a * 5.2 * Math.exp(sway + 0.2 * v[1] + 0.22 * v[2]);
    const gb = b * 1.7 * Math.exp(sway + 0.16 * v[1] + 0.16 * v[2] + 0.12 * v[3]);
    const gc = c * 0.95 * Math.exp(1.4 * sway + 0.18 * v[1] + 0.2 * v[3] + 0.18 * v[4]);
    const cutoff = clamp(p[at + 3], 200, 18000);
    if (Math.abs(cutoff - this.cutoff) > 0.01 * cutoff) {
      this.cutoff = cutoff;
      airA.set(cutoff);
      airB.set(cutoff * 1.6);
    }
    let g0 = gain[0];
    let g1 = gain[1];
    let g2 = gain[2];
    const d0 = (ga - g0) / STEP;
    const d1 = (gb - g1) / STEP;
    const d2 = (gc - g2) / STEP;
    for (let i = 0; i < STEP; i++) {
      g0 += d0;
      g1 += d1;
      g2 += d2;
      const n = noise.next();
      out[i] = airB.low(airA.low(rumble.low(n) * g0 + body.band(n) * g1 + spray.band(noise.next()) * g2));
    }
    gain[0] = ga;
    gain[1] = gb;
    gain[2] = gc;
  }
}

/**
 * Wind pouring over a rock edge near the exit point. It breathes with the real gusts: a sigh in light air, a moan
 * that climbs with every squall, a howl with an overtone in a storm. Never a steady pitch.
 */
export class Ridge {
  readonly out = new Float64Array(STEP);
  private readonly noise: Noise;
  private readonly drift: Drifts;
  private readonly moan: Svf;
  private readonly howl: Svf;
  private readonly wash: Svf;
  private gain = 0;

  constructor(
    seed: number,
    private readonly index: number,
    rate: number,
  ) {
    this.noise = new Noise(seed);
    this.drift = new Drifts(new Noise(seed + 1), 4, rate / STEP);
    [0.21 + 0.06 * index, 0.7, 3.2, 0.33].forEach((hz, i) => this.drift.setRate(i, hz));
    this.moan = new Svf(rate);
    this.howl = new Svf(rate);
    this.wash = new Svf(rate);
  }

  run(p: Float64Array): void {
    const { out, noise, drift, moan, howl, wash } = this;
    const near = p[P.ridge + this.index];
    if (near + this.gain < 1e-6) {
      out.fill(0);
      return;
    }
    drift.step();
    const v = drift.value;
    const speed = Math.max(p[P.gale] * (1 + (0.14 + 0.16 * p[P.gusty]) * v[0] + 0.1 * v[1]), 0.3);
    // An edge tone climbs with the speed of the air, and sharpens when the edge starts to sing.
    const pitch = (this.index ? 79 : 62) * speed ** 0.7 * (1 + 0.025 * v[2]);
    const song = smoothstep(6, 19, speed);
    moan.set(pitch, 2.6 + 6 * song);
    howl.set(pitch * 2.03, 7 + 5 * song);
    wash.set(330 + 42 * speed, 0.5);
    const to = near * 0.0195 * (speed / 6) ** 1.35;
    const dg = (to - this.gain) / STEP;
    const sing = clamp(0.75 + 0.4 * v[3], 0.15, 1.7) * (1.2 + 1.5 * song);
    let g = this.gain;
    for (let i = 0; i < STEP; i++) {
      g += dg;
      const n = noise.next();
      out[i] = soft(g * ((moan.band(n) + 0.45 * song * howl.band(n)) * sing + wash.band(n) * 0.75));
    }
    this.gain = to;
  }
}

/** A body skidding over snow or a meadow: a rush of crushed grains, rougher and darker on grass and gravel. */
export class Slide {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly noise = new Noise(907);
  private readonly drift: Drifts;
  private readonly skid: Svf[];
  private readonly drag: Svf[];
  private gain = 0;

  constructor(rate: number) {
    this.drift = new Drifts(new Noise(911), 4, rate / STEP);
    [5, 23, 70, 85].forEach((hz, i) => this.drift.setRate(i, hz));
    this.skid = [new Svf(rate), new Svf(rate)];
    this.drag = [new Svf(rate), new Svf(rate)];
  }

  run(p: Float64Array): void {
    const { left, right, noise, drift } = this;
    const speed = p[P.slide];
    if (speed + this.gain < 1e-4) {
      left.fill(0);
      right.fill(0);
      return;
    }
    drift.step();
    const v = drift.value;
    const grit = p[P.slideGrit];
    const f = (1500 + 1900 * speed) * (1 - 0.35 * grit);
    this.skid[0].set(f, 0.55);
    this.skid[1].set(f * 1.1, 0.55);
    this.drag[0].set(170 + 90 * speed, 0.8);
    this.drag[1].set(185 + 90 * speed, 0.8);
    const to = 0.16 * speed * Math.exp(0.3 * v[0] + 0.2 * v[1]);
    const dg = (to - this.gain) / STEP;
    const l = Math.exp((0.25 + 0.4 * grit) * v[2]);
    const r = Math.exp((0.25 + 0.4 * grit) * v[3]);
    for (let i = 0; i < STEP; i++) {
      this.gain += dg;
      const a = noise.next();
      const b = noise.next();
      left[i] = this.gain * (this.skid[0].band(a) * l + 1.8 * this.drag[0].band(b));
      right[i] = this.gain * (this.skid[1].band(b) * r + 1.8 * this.drag[1].band(a));
    }
  }
}

/** Slow motion drops the floor out: a sub tone that follows the change of time, down going in and up coming out. */
export class TimeDrop {
  readonly out = new Float64Array(STEP);
  private last = 1;
  private pull = 0;
  private phase = 0;
  constructor(private readonly rate: number) {}
  run(p: Float64Array): void {
    const { out } = this;
    const ts = p[P.timeScale];
    const change = (Math.abs(ts - this.last) * this.rate) / STEP;
    this.last = ts;
    const aim = clamp(change * 0.5, 0, 1);
    this.pull += (aim - this.pull) * (aim > this.pull ? 0.02 : 0.0025);
    if (this.pull < 1e-4) {
      out.fill(0);
      return;
    }
    const step = (TAU * (33 + 30 * ts)) / this.rate;
    for (let i = 0; i < STEP; i++) {
      this.phase += step;
      const s = Math.sin(this.phase);
      out[i] = this.pull * 0.17 * (s + 0.3 * s * s * s);
    }
    if (this.phase > 1000) this.phase %= TAU;
  }

  reset(): void {
    this.last = 1;
    this.pull = 0;
  }
}
