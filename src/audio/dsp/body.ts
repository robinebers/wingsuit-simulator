import { P } from '../params';
import { Drifts, Noise, OnePole, STEP, Svf, TAU, clamp, decay, lerp } from './util';

type Stage = 'in' | 'top' | 'out' | 'rest';

/** Vocal tract resonances of an open mouth: breathing in is higher and sharper than breathing out. */
const INHALE = [
  { f: 740, q: 1.7, g: 0.55 },
  { f: 1820, q: 2.1, g: 0.75 },
  { f: 3050, q: 2, g: 0.36 },
];
const EXHALE = [
  { f: 510, q: 1.9, g: 1.0 },
  { f: 1390, q: 2.3, g: 0.46 },
  { f: 2480, q: 2.4, g: 0.17 },
];

/**
 * The pilot's breath and heart. Breath is turbulence in the throat, shaped by the mouth and thrown back by the chin
 * bar of the helmet a millisecond later. The heart is two valve thumps that travel through the body.
 */
export class Body {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly noise = new Noise(601);
  private readonly drift: Drifts;
  private readonly rate: number;
  private readonly formants: Svf[];
  private readonly weights = new Float64Array(3);
  private readonly air: Svf;
  private readonly bar: OnePole;
  private readonly delay = new Float64Array(128);
  private delayPos = 0;

  private stage: Stage = 'rest';
  private stageTime = 0;
  private stageLength = 1;
  private depth = 1;
  private envelope = 0;
  private breath = 0;
  /** A gasp or a forced exhale overrides the rhythm once. */
  private forced: 'gasp' | 'exhale' | null = null;
  private force = 0;
  private shaky = 0;

  private beat = 0.4;
  private lub = 0;
  private dub = 0;
  private lubPhase = 0;
  private dubPhase = 0;
  private dubWait = -1;
  private readonly lubDecay: number;
  private readonly dubDecay: number;

  constructor(rate: number) {
    this.rate = rate;
    this.drift = new Drifts(new Noise(607), 4, rate / STEP);
    [7, 13, 0.4, 3].forEach((hz, i) => this.drift.setRate(i, hz));
    this.formants = [0, 1, 2].map(() => new Svf(rate));
    this.air = new Svf(rate);
    this.air.set(4300, 0.6);
    this.bar = new OnePole(rate);
    this.bar.set(2600);
    this.lubDecay = decay(0.062, rate);
    this.dubDecay = decay(0.042, rate);
    this.shape(EXHALE, 0);
  }

  gasp(): void {
    this.forced = 'gasp';
    this.shaky = 1;
    this.next();
  }

  exhale(strength: number): void {
    this.forced = 'exhale';
    this.force = strength;
    this.next();
  }

  private shape(set: { f: number; q: number; g: number }[], effort: number): void {
    for (let i = 0; i < 3; i++) {
      const s = set[i];
      this.formants[i].set(s.f * (1 + 0.06 * effort + 0.03 * this.noise.next()), s.q);
      this.weights[i] = s.g;
    }
  }

  private params = { rate: 14, effort: 0.2 };

  /** Moves on to the next part of the breath. */
  private next(): void {
    const { noise } = this;
    const { rate, effort } = this.params;
    const cycle = 60 / clamp(rate, 6, 48);
    const vary = 1 + 0.13 * noise.next();
    this.stageTime = 0;
    if (this.forced === 'gasp') {
      this.stage = 'in';
      this.stageLength = 0.34;
      this.depth = 1.7;
      this.force = 0;
      this.forced = null;
      this.shape(INHALE, 1);
      return;
    }
    if (this.forced === 'exhale') {
      this.stage = 'out';
      this.stageLength = 0.62;
      this.depth = this.force;
      this.forced = null;
      this.shape(EXHALE, 1);
      return;
    }
    if (this.stage === 'rest') {
      this.stage = 'in';
      this.stageLength = cycle * lerp(0.36, 0.42, effort) * vary;
      this.depth = (0.6 + 0.5 * noise.uni()) * lerp(0.75, 1.1, effort);
      this.shape(INHALE, effort);
    } else if (this.stage === 'in') {
      this.stage = 'top';
      this.stageLength = cycle * 0.05 * vary + (this.depth > 1.5 ? 0.42 : 0);
    } else if (this.stage === 'top') {
      this.stage = 'out';
      this.stageLength = cycle * lerp(0.4, 0.45, effort) * vary * (this.depth > 1.5 ? 1.5 : 1);
      this.shape(EXHALE, effort);
    } else {
      this.stage = 'rest';
      this.stageLength = cycle * lerp(0.19, 0.08, effort) * vary;
      this.shaky *= 0.55;
    }
  }

  run(p: Float64Array): void {
    const { left, right, noise, drift, formants, weights, delay, rate } = this;
    drift.step();
    const v = drift.value;
    const effort = clamp(p[P.breathEffort], 0, 1);
    this.params.rate = p[P.breathRate];
    this.params.effort = effort;
    this.stageTime += STEP / rate;
    if (this.stageTime >= this.stageLength) this.next();

    const t = clamp(this.stageTime / this.stageLength, 0, 1);
    let aim = 0;
    if (this.stage === 'in') aim = Math.sin(Math.PI * t ** 0.8) ** 0.8 * 0.8;
    else if (this.stage === 'out') aim = Math.min(t * 9, 1) * (1 - t) ** 1.25 * 1.15;
    aim *= this.depth;
    // Nerves: the flow trembles.
    aim *= 1 + (0.1 + 0.3 * effort * this.shaky) * v[0] + 0.09 * v[1];
    this.envelope += (Math.max(aim, 0) - this.envelope) * 0.09;
    const to = this.envelope * p[P.breathLevel] * 0.025 * (0.55 + 0.75 * effort);
    const dg = (to - this.breath) / STEP;

    // In slow motion the pilot hears little else than their own heart, heavy and late.
    const slow = 1 - p[P.timeScale];
    const hr = clamp(p[P.heartRate], 40, 200);
    this.beat -= (STEP / rate) * (1 - 0.55 * slow);
    if (this.beat <= 0) {
      this.beat += (60 / hr) * (1 + 0.03 * v[2]);
      this.lub += 1;
      this.lubPhase = 0;
      this.dubWait = 0.33 * Math.sqrt(60 / hr) * 0.95;
    }
    if (this.dubWait > 0) {
      this.dubWait -= STEP / rate;
      if (this.dubWait <= 0) {
        this.dub += 0.62;
        this.dubPhase = 0;
      }
    }
    const heart = p[P.heartLevel] * 0.066 * (1 + 2.6 * slow);
    const inhale = this.stage === 'in' || this.stage === 'top';
    const [f0, f1, f2] = formants as [Svf, Svf, Svf];
    const w0 = weights[0];
    const w1 = weights[1];
    const w2 = weights[2];
    const airy = inhale ? 0.3 : 0.12;
    let { delayPos, lub, dub, lubPhase, dubPhase, breath } = this;
    const stepLub = (TAU * 47) / rate;
    const stepDub = (TAU * 61) / rate;
    for (let i = 0; i < STEP; i++) {
      breath += dg;
      const n = noise.next();
      const b = (f0.band(n) * w0 + f1.band(n) * w1 + f2.band(n) * w2 + this.air.band(n) * airy) * breath * 2.6;
      delay[delayPos] = this.bar.low(b);
      const eL = delay[(delayPos - 37) & 127];
      const eR = delay[(delayPos - 52) & 127];
      delayPos = (delayPos + 1) & 127;
      lub *= this.lubDecay;
      dub *= this.dubDecay;
      // The pitch sinks while the thump dies, and the overtone keeps it audible on small speakers.
      lubPhase += stepLub * (0.75 + 0.6 * lub);
      dubPhase += stepDub * (0.8 + 0.5 * dub);
      const a = Math.sin(lubPhase) * lub * Math.min(1, lubPhase * 0.9);
      const c = Math.sin(dubPhase) * dub * Math.min(1, dubPhase * 0.9);
      const h = (a + c + 0.22 * a * Math.abs(a) * 2) * heart;
      left[i] = b * 0.8 + eL * 0.55 + h;
      right[i] = b * 0.8 + eR * 0.55 + h;
    }
    this.delayPos = delayPos;
    this.lub = lub;
    this.dub = dub;
    this.lubPhase = lubPhase;
    this.dubPhase = dubPhase;
    this.breath = to;
  }

  reset(): void {
    this.breath = 0;
    this.envelope = 0;
    this.lub = 0;
    this.dub = 0;
    this.dubWait = -1;
    this.shaky = 0;
    this.forced = null;
    this.stage = 'rest';
    this.stageTime = 0;
    this.stageLength = 0.8;
  }
}
