import { Noise, Svf, TAU, clamp, soft } from '../dsp/util';

export const RATE = 48000;

interface Place {
  /** Seconds into the clip. */
  at?: number;
  gain?: number;
  /** -1 left .. 1 right. */
  pan?: number;
}
export interface Burst extends Place {
  kind?: 'band' | 'low' | 'high';
  /** Filter frequency at the start and, when it moves, at the end of `glide` seconds. */
  f: number;
  to?: number;
  glide?: number;
  q?: number;
  attack?: number;
  /** Seconds to fall by 1/e. */
  decay: number;
  hold?: number;
  /** Independent noise in both ears. */
  wide?: boolean;
}
export interface Tone extends Place {
  f: number;
  to?: number;
  /** Time constant of the pitch glide. */
  glide?: number;
  attack?: number;
  decay: number;
  /** 0 a pure sine .. 4 a fist: overtones while it is loud, so a deep hit is heard on small speakers too. */
  punch?: number;
}
/** Frequency in Hz, seconds to fall by 60 dB, amplitude. */
export type Mode = [freq: number, t60: number, amp: number];

/** A short piece of audio being painted. Offline code: clarity before speed. */
export class Clip {
  readonly ch: Float32Array[];
  readonly length: number;
  readonly noise: Noise;
  constructor(seconds: number, channels: 1 | 2, seed: number) {
    this.length = Math.round(seconds * RATE);
    this.ch = Array.from({ length: channels }, () => new Float32Array(this.length));
    this.noise = new Noise(seed);
  }

  /** Uniform between lo and hi. */
  pick(lo: number, hi: number): number {
    return lo + (hi - lo) * this.noise.uni();
  }

  private gains(pan: number, gain: number): number[] {
    if (this.ch.length === 1) return [gain];
    const a = (clamp(pan, -1, 1) + 1) * 0.25 * Math.PI;
    return [Math.cos(a) * gain * Math.SQRT2, Math.sin(a) * gain * Math.SQRT2];
  }

  burst(b: Burst): this {
    const { at = 0, gain = 1, pan = 0, kind = 'band', q = 1, attack = 0.001, hold = 0, decay, wide = false } = b;
    const start = Math.round(at * RATE);
    const n = Math.min(this.length - start, Math.round((attack + hold + decay * 8) * RATE));
    const g = this.gains(pan, gain);
    const shared = wide ? null : new Float32Array(Math.max(n, 0));
    this.ch.forEach((out, c) => {
      if (shared && c > 0) {
        for (let i = 0; i < n; i++) out[start + i] += shared[i] * g[c];
        return;
      }
      const svf = new Svf(RATE);
      svf.set(b.f, q);
      for (let i = 0; i < n; i++) {
        const t = i / RATE;
        if (b.to !== undefined && i % 16 === 0) svf.set(b.f * (b.to / b.f) ** Math.min(t / (b.glide ?? decay), 1), q);
        const x = this.noise.next() * 1.7;
        const y = kind === 'band' ? svf.band(x) : kind === 'low' ? svf.low(x) : svf.high(x);
        const e =
          t < attack ? 0.5 - 0.5 * Math.cos((Math.PI * t) / attack) : t < attack + hold ? 1 : Math.exp(-(t - attack - hold) / decay);
        const s = y * e;
        if (shared) shared[i] = s;
        if (start + i >= 0) out[start + i] += s * g[c];
      }
    });
    return this;
  }

  tone(o: Tone): this {
    const { at = 0, gain = 1, pan = 0, attack = 0.001, decay, punch = 0 } = o;
    const start = Math.round(at * RATE);
    const n = Math.min(this.length - start, Math.round((attack + decay * 9) * RATE));
    const g = this.gains(pan, gain);
    let phase = 0;
    for (let i = 0; i < n; i++) {
      const t = i / RATE;
      const to = o.to ?? o.f;
      phase += (TAU * (to + (o.f - to) * Math.exp(-t / (o.glide ?? decay)))) / RATE;
      const e = (t < attack ? 0.5 - 0.5 * Math.cos((Math.PI * t) / attack) : 1) * Math.exp(-t / decay);
      // Leaning the wave to one side adds even overtones, bending it over adds odd ones.
      const wave = Math.sin(phase);
      const s = punch ? soft((wave + 0.35 * wave * wave - 0.175) * (1 + punch * e)) * e : wave * e;
      for (let c = 0; c < this.ch.length; c++) this.ch[c][start + i] += s * g[c];
    }
    return this;
  }

  /** A struck body: a sum of decaying partials. */
  strike(list: Mode[], { at = 0, gain = 1, pan = 0 }: Place = {}): this {
    const start = Math.round(at * RATE);
    const g = this.gains(pan, gain);
    for (const [f, t60, amp] of list) {
      if (f > RATE * 0.45) continue;
      const n = Math.min(this.length - start, Math.round(t60 * 1.25 * RATE));
      const w = (TAU * f) / RATE;
      const r = Math.exp(-6.9078 / (t60 * RATE));
      const k = 2 * r * Math.cos(w);
      const r2 = r * r;
      // Starts at a zero crossing, so a strike never clicks more than its own spectrum says.
      let y1 = 0;
      let y2 = -Math.sin(w) / r;
      for (let i = 0; i < n; i++) {
        const y = i === 0 ? 0 : k * y1 - r2 * y2;
        y2 = i === 0 ? y2 : y1;
        y1 = y;
        const s = y * amp;
        for (let c = 0; c < this.ch.length; c++) this.ch[c][start + i] += s * g[c];
      }
    }
    return this;
  }

  /** Paints from a function of time. */
  paint(from: number, to: number, f: (t: number, i: number) => number, gain = 1, pan = 0): this {
    const a = Math.round(from * RATE);
    const b = Math.min(Math.round(to * RATE), this.length);
    const g = this.gains(pan, gain);
    for (let i = Math.max(a, 0); i < b; i++) {
      const s = f((i - a) / RATE, i - a);
      for (let c = 0; c < this.ch.length; c++) this.ch[c][i] += s * g[c];
    }
    return this;
  }

  /** Crumbling: many tiny impacts whose density and strength follow `shape` over 0 .. 1. */
  grains(o: {
    from: number;
    to: number;
    count: number;
    lo: number;
    hi: number;
    gain: number;
    ring?: [number, number];
    pan?: number;
    spread?: number;
    shape?: (x: number) => number;
  }): this {
    const { from, to, count, lo, hi, gain, ring = [0.0003, 0.0022], pan = 0, spread = 0.4, shape = () => 1 } = o;
    for (let i = 0; i < count; i++) {
      const x = this.noise.uni();
      const level = shape(x) * Math.exp(0.75 * this.noise.gauss()) * gain;
      if (level < gain * 0.02) continue;
      const f = lo * (hi / lo) ** this.noise.uni();
      const decay = this.pick(ring[0], ring[1]);
      this.tone({
        at: from + (to - from) * x,
        gain: Math.min(level, gain * 5),
        f,
        to: f * 0.8,
        decay,
        attack: 0.00015,
        pan: pan + spread * this.noise.next(),
      });
    }
    return this;
  }

  filter(kind: 'low' | 'high' | 'band', f: number | ((t: number) => number), q = 0.7): this {
    for (const x of this.ch) {
      const svf = new Svf(RATE);
      for (let i = 0; i < x.length; i++) {
        if (i % 32 === 0) svf.set(typeof f === 'number' ? f : f(i / RATE), q);
        x[i] = kind === 'low' ? svf.low(x[i]) : kind === 'high' ? svf.high(x[i]) : svf.band(x[i]);
      }
    }
    return this;
  }

  shape(f: (t: number) => number): this {
    for (const x of this.ch) for (let i = 0; i < x.length; i++) x[i] = x[i] * f(i / RATE);
    return this;
  }

  saturate(drive: number): this {
    for (const x of this.ch) for (let i = 0; i < x.length; i++) x[i] = soft(x[i] * drive);
    return this;
  }

  /** Scales to a peak of 0.9 and rounds off both ends. */
  done(fadeOut = 0.02): Float32Array[] {
    let peak = 1e-9;
    for (const x of this.ch) for (const v of x) peak = Math.max(peak, Math.abs(v));
    const n = Math.round(fadeOut * RATE);
    for (const x of this.ch) {
      for (let i = 0; i < x.length; i++) {
        const end = x.length - 1 - i;
        x[i] = (x[i] * 0.9 * (end < n ? end / n : 1)) / peak;
      }
    }
    return this.ch;
  }
}
