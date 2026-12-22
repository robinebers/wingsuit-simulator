import { P } from '../params';
import { Drifts, Noise, OnePole, STEP, Svf, clamp, decay, lerp, smoothstep } from './util';
import type { Wind } from './wind';

/**
 * Cloth in fast air. A free edge flutters at about 0.2 * speed / length. Each beat ends in a snap: a millisecond of
 * crackle from the stiff nylon and a soft thud from the air it slaps. Taut cloth only buzzes at its hems, slack cloth
 * flogs slowly, hard and irregularly.
 */
class Panel {
  readonly out = new Float64Array(STEP);
  private readonly noise: Noise;
  private readonly crackle: Svf;
  private readonly thud: Svf;
  private phase = 0;
  private stretch = 1;
  private snap = 0;
  private tail = 0.99;
  private kick = 0;
  private ripplePhase = 0;
  private rippleSize = 1;
  private gain = 0;
  private ripple = 0;
  constructor(
    seed: number,
    private readonly length: number,
    private readonly hem: number,
    private readonly rate: number,
  ) {
    this.noise = new Noise(seed);
    this.phase = this.noise.uni();
    this.crackle = new Svf(rate);
    this.crackle.set(2200, 0.8);
    this.thud = new Svf(rate);
    this.thud.set(120, 1.1);
  }

  /**
   * @param speed air speed at the panel, m/s
   * @param slack 0 taut .. 1 flogging
   * @param level overall linear gain
   * @param buzz level of the fine ripple along the hem, relative to the snaps
   */
  run(speed: number, slack: number, level: number, buzz: number): void {
    const { noise, out, crackle, thud } = this;
    if (level < 1e-6 && this.gain < 1e-6) {
      out.fill(0);
      return;
    }
    const beat = ((lerp(0.24, 0.13, slack) * speed) / this.length / this.rate) * this.stretch;
    const ripplePace = (0.19 * speed) / this.hem / this.rate;
    let fine = ripplePace * (0.6 + 0.4 * this.rippleSize);
    const dg = (level - this.gain) / STEP;
    const dr = (buzz - this.ripple) / STEP;
    let { phase, snap, kick, ripplePhase, gain, ripple } = this;
    for (let i = 0; i < STEP; i++) {
      phase += beat;
      if (phase >= 1) {
        phase -= 1;
        const strength = Math.exp((0.3 + 0.35 * slack) * noise.gauss());
        const hit = noise.uni() < 0.16 ? 0.12 : Math.min(strength, 3.2);
        snap += hit;
        kick = hit;
        this.stretch = 1 + (0.28 + 0.34 * slack) * noise.next();
        this.tail = decay(lerp(0.0021, 0.0075, slack) * (0.7 + 0.6 * noise.uni()), this.rate);
        crackle.set(lerp(2500, 1050, slack) * 2 ** (0.75 * noise.next()), lerp(0.9, 0.7, slack));
        thud.set(lerp(150, 88, slack) * (1 + 0.25 * noise.next()), 1.1);
      }
      ripplePhase += fine;
      if (ripplePhase >= 1) {
        ripplePhase -= 1;
        fine = ripplePace * (1 + 0.5 * noise.next());
        this.rippleSize = noise.uni() ** 1.5 * 1.8;
      }
      gain += dg;
      ripple += dr;
      snap *= this.tail;
      const open = 1 - ripplePhase;
      const hiss = noise.next() * (snap + ripple * this.rippleSize * open * open * open);
      out[i] = gain * (crackle.band(hiss) * 1.5 + thud.band(kick * 34) * (0.25 + 0.9 * slack));
      kick = 0;
    }
    this.phase = phase;
    this.snap = snap;
    this.kick = kick;
    this.ripplePhase = ripplePhase;
    this.gain = level;
    this.ripple = buzz;
  }

  clear(): void {
    this.snap = 0;
    this.gain = 0;
    this.crackle.clear();
    this.thud.clear();
  }
}

/** The wingsuit: a panel for each arm, one for the tail, and the buzz of the tail hem. */
export class Suit {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly armL: Panel;
  private readonly armR: Panel;
  private readonly tail: Panel;
  private readonly drift: Drifts;
  private readonly noise = new Noise(57);
  private readonly buzz: Svf;
  private readonly buzzTone: OnePole;
  private buzzPhase = 0;
  private buzzSize = 1;
  private buzzGain = 0;
  private inflating = 0;

  constructor(private readonly rate: number) {
    this.armL = new Panel(101, 0.62, 0.11, rate);
    this.armR = new Panel(103, 0.58, 0.12, rate);
    this.tail = new Panel(107, 0.46, 0.085, rate);
    this.drift = new Drifts(new Noise(59), 5, rate / STEP);
    [2.2, 2.7, 3.1, 24, 1.1].forEach((hz, i) => this.drift.setRate(i, hz));
    this.buzz = new Svf(rate);
    this.buzz.set(520, 0.7);
    this.buzzTone = new OnePole(rate);
    this.buzzTone.set(1500);
  }

  /** The cloth slams taut. The thump itself is a one-shot, this ends the flogging. */
  inflate(): void {
    this.inflating = 1;
  }

  run(p: Float64Array, wind: Wind): void {
    const { left, right, drift, armL, armR, tail, noise } = this;
    drift.step();
    const v = drift.value;
    const ts = p[P.timeScale];
    const speed = p[P.speed] * (0.25 + 0.75 * ts);
    const worn = p[P.suit] * (1 - p[P.canopy]);
    this.inflating *= 0.9985;
    // Loose while it fills, flogging again when the flow lets go.
    const loose = clamp(1 - p[P.pressure] - 0.5 * this.inflating, 0, 1);
    const stall = p[P.separation] * smoothstep(9, 24, p[P.speed]);
    const slack = clamp(Math.max(loose, 0.92 * stall) + 0.12 * p[P.turbulence] * v[4], 0, 1);
    const q = Math.max(p[P.speed], 0) / 55;
    const taut = 0.052 * q ** 2.6;
    const flog = 0.72 * Math.min(q * 2.1, 1.35) ** 1.5;
    const level = worn * lerp(taut, flog, slack ** 1.15) * Math.exp(0.05 * wind.boost);
    const bank = clamp(p[P.bank] + 0.5 * p[P.rollRate], -1.4, 1.4);
    const hem = lerp(0.55, 0.12, slack);
    // The outer wing meets faster air and flutters more.
    const l = Math.exp(0.34 * v[0] + 0.3 * bank + 0.18 * wind.gust);
    const r = Math.exp(0.34 * v[1] - 0.3 * bank + 0.18 * wind.gust);
    const t = Math.exp(0.34 * v[2] + 0.25 * p[P.tuck]);
    armL.run(speed * (1 + 0.05 * bank), slack, level * l, hem);
    armR.run(speed * (1 - 0.05 * bank), slack, level * r, hem);
    tail.run(speed, slack * 0.9, level * 0.95 * t, hem * 1.3);

    // Tail buzz: the hem vibrates like a reed, far too unsteady to have a pitch.
    const pitch = (((0.2 * speed) / 0.074) * (1 + 0.09 * v[3] + 0.04 * v[4])) / this.rate;
    const buzzLevel =
      worn * 0.05 * smoothstep(38, 78, speed) * (0.45 + 0.55 * p[P.tuck]) * (1 - slack) * Math.exp(0.4 * v[4]);
    const db = (buzzLevel - this.buzzGain) / STEP;
    let phase = this.buzzPhase;
    for (let i = 0; i < STEP; i++) {
      this.buzzGain += db;
      phase += pitch * (1 + 0.5 * noise.next());
      if (phase >= 1) {
        phase -= 1;
        this.buzzSize = 0.35 + 1.1 * noise.uni();
      }
      const reed = (1 - phase) ** 2 * this.buzzSize;
      const b = this.buzzTone.low(this.buzz.band(reed * (1 + 1.4 * noise.next()) - 0.34)) * this.buzzGain;
      const a = armL.out[i];
      const c = armR.out[i];
      const d = tail.out[i] + b;
      left[i] = a + 0.24 * c + 0.68 * d;
      right[i] = c + 0.24 * a + 0.68 * d;
    }
    this.buzzPhase = phase;
  }

  reset(): void {
    this.armL.clear();
    this.armR.clear();
    this.tail.clear();
    this.buzzGain = 0;
    this.inflating = 0;
  }
}

/** Everything made of cloth and line above the pilot: the violent snivel while it opens, then lazy flapping. */
export class Canopy {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly cells: Panel[];
  private readonly slider: Panel;
  private readonly lines: Svf[];
  private readonly rush: Svf[];
  private readonly noise = new Noise(71);
  private readonly drift: Drifts;
  private lineL = 0;
  private lineR = 0;
  private rushGain = 0;

  constructor(rate: number) {
    this.cells = [new Panel(131, 0.85, 0.2, rate), new Panel(137, 0.7, 0.23, rate)];
    this.slider = new Panel(139, 0.21, 0.06, rate);
    this.lines = [new Svf(rate), new Svf(rate)];
    this.rush = [new Svf(rate), new Svf(rate)];
    this.drift = new Drifts(new Noise(73), 7, rate / STEP);
    [0.5, 0.6, 0.35, 0.8, 5, 6, 0.25].forEach((hz, i) => this.drift.setRate(i, hz));
  }

  run(p: Float64Array): void {
    const { left, right, drift, noise } = this;
    drift.step();
    const v = drift.value;
    const open = p[P.canopy];
    if (open < 0.01) {
      left.fill(0);
      right.fill(0);
      this.lineL = this.lineR = this.rushGain = 0;
      return;
    }
    const speed = p[P.speed] * (0.25 + 0.75 * p[P.timeScale]);
    // Half-open cloth in full airspeed is the loudest cloth there is. Later the slider creeps down the lines while the
    // last cells beat for air, faster and harder until they all fill at once.
    const snivel = smoothstep(0.02, 0.2, open) * (1 - smoothstep(0.985, 1, open));
    const fight = smoothstep(0.32, 0.92, open) * snivel;
    const settled = smoothstep(0.85, 1, open);
    const work = p[P.toggles];
    const fly = Math.min(speed / 12, 1.8) ** 1.8;
    const lazy = 0.0115 * settled * fly;
    const wild = 0.13 * (snivel * Math.min(speed / 32, 1.4) ** 1.3 + 0.7 * fight);
    const flow = speed + 13 * fight;
    const torn = p[P.damage];
    const slack = clamp(0.38 + 0.62 * snivel + 0.25 * work + 0.6 * torn, 0, 1);
    const [a, b] = this.cells as [Panel, Panel];
    const rough = 1 + 1.6 * p[P.turbulence] + 5 * torn;
    a.run(flow, slack, wild + lazy * rough * Math.exp(0.55 * v[0]) * (1 + 1.6 * work), 0.3);
    b.run(flow * 1.07, slack, wild + lazy * rough * Math.exp(0.55 * v[1]) * (1 + 1.6 * work), 0.3);
    this.slider.run(speed, 0.45, 0.7 * wild + 0.0052 * settled * fly * Math.exp(0.7 * v[2]), 0.5);

    // Hundreds of metres of thin line whisper around 0.2 * speed / 1.6 mm.
    const pitch = (0.2 * speed) / 0.0016;
    this.lines[0].set(pitch * (1 + 0.06 * v[4]), 3.2);
    this.lines[1].set(pitch * 1.12 * (1 + 0.06 * v[5]), 3.2);
    const whisper = 0.0062 * settled * fly * (1 + 0.8 * work);
    const toL = whisper * clamp(0.8 + 0.45 * v[3], 0.1, 2);
    const toR = whisper * clamp(0.8 - 0.45 * v[3], 0.1, 2);
    // Soft air past the open helmet.
    this.rush[0].set(360 * (1 + 0.16 * v[0] + 0.3 * work), 0.55);
    this.rush[1].set(390 * (1 + 0.16 * v[1] + 0.3 * work), 0.55);
    const toRush = 0.125 * settled * fly * clamp(1 + 0.3 * v[6] + 0.6 * work, 0.3, 2.4);
    const dl = (toL - this.lineL) / STEP;
    const dr = (toR - this.lineR) / STEP;
    const du = (toRush - this.rushGain) / STEP;
    const [l0, l1] = this.lines as [Svf, Svf];
    const [r0, r1] = this.rush as [Svf, Svf];
    for (let i = 0; i < STEP; i++) {
      this.lineL += dl;
      this.lineR += dr;
      this.rushGain += du;
      const n = noise.next();
      const m = noise.next();
      const s = this.slider.out[i];
      const x = a.out[i];
      const y = b.out[i];
      left[i] = 0.85 * x + 0.45 * y + 0.7 * s + l0.band(n) * this.lineL + r0.band(n) * this.rushGain;
      right[i] = 0.45 * x + 0.85 * y + 0.7 * s + l1.band(m) * this.lineR + r1.band(m) * this.rushGain;
    }
  }

  reset(): void {
    for (const c of this.cells) c.clear();
    this.slider.clear();
    this.lineL = this.lineR = this.rushGain = 0;
  }
}
