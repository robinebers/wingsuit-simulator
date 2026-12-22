import { P } from '../params';
import {
  Binaural,
  Drifts,
  Noise,
  OnePole,
  SPEED_OF_SOUND,
  STEP,
  Svf,
  clamp,
  lerp,
  smoothstep,
  soft,
  windLevel,
} from './util';
import type { Wind } from './wind';

/** The surface becomes audible below this distance, metres. */
const REACH = 40;
const FEATURES = 6;
const ECHO_SIZE = 1 << 14;

/** Something that rushes past: a ledge, a treetop, the wall itself at its closest point. */
class Pass {
  alive = false;
  /** Metres ahead of the head (negative once behind) and sideways distance at the closest point. */
  ahead = 0;
  aside = 1;
  strength = 1;
  private x = 0;
  private y = 0;
  private f = 0;
  private body = 0;
  private bright = 0;
  private gain = 0;
  /** Fade-in, 0 .. 1. Things that start right beside the head must swell, not pop. */
  private open = 1;
  private readonly noise: Noise;
  private readonly low: Svf;
  private readonly mid: Svf;
  private readonly air: Svf;
  private readonly place: Binaural;
  private readonly mono = new Float64Array(STEP);
  private tone = 500;

  /** Sharpness of the moving pitch: the higher, the clearer its fall. */
  constructor(
    seed: number,
    private readonly rate: number,
    private readonly focus: number,
  ) {
    this.noise = new Noise(seed);
    this.low = new Svf(rate);
    this.mid = new Svf(rate);
    this.air = new Svf(rate);
    this.place = new Binaural(rate);
  }

  /** x, y, f: unit vector from the head to the closest point. A body or brightness of 0 costs nothing. */
  start(ahead: number, aside: number, x: number, y: number, f: number, tone: number, body: number, bright: number, swell = false): void {
    this.alive = true;
    this.open = swell ? 0 : 1;
    this.ahead = ahead;
    this.aside = aside;
    this.x = x;
    this.y = y;
    this.f = f;
    this.tone = tone;
    this.body = body;
    this.bright = bright;
    this.gain = 0;
    this.low.clear();
    this.mid.clear();
    this.air.clear();
    this.place.clear();
  }

  /**
   * @param speed m/s along the flow direction
   * @param dt seconds of world time in this step
   */
  run(speed: number, dt: number, level: number, fx: number, fy: number, ff: number, l: Float64Array, r: Float64Array): void {
    this.ahead -= speed * dt;
    const range = Math.hypot(this.ahead, this.aside);
    const along = this.ahead / range;
    const across = this.aside / range;
    // Doppler: up to a third higher coming, a third lower going.
    const shift = 1 / (1 - clamp((speed * along) / SPEED_OF_SOUND, -0.6, 0.6));
    this.mid.set(this.tone * shift, this.focus);
    if (this.body > 0) this.low.set(this.tone * 0.27 * shift, 1);
    if (this.bright > 0) this.air.set(this.tone * 4.2 * shift, 0.7);
    const near = this.aside / range;
    this.open = Math.min(1, this.open + STEP / (0.038 * this.rate));
    const to = level * this.strength * near ** 1.7 * Math.sin((this.open * Math.PI) / 2) ** 2;
    const { noise, mono, low, mid, air, body, bright } = this;
    for (let i = 0; i < STEP; i++) mono[i] = mid.band(noise.next());
    if (body > 0) for (let i = 0; i < STEP; i++) mono[i] += low.band(noise.next()) * body;
    if (bright > 0) for (let i = 0; i < STEP; i++) mono[i] += air.band(noise.next()) * bright;
    this.place.aim(fx * along + this.x * across, fy * along + this.y * across, ff * along + this.f * across);
    this.place.run(mono, this.gain, to, l, r);
    this.gain = to;
    if (this.ahead < 0 && near < 0.12) this.alive = false;
  }
}

/**
 * The world rushing past. Three things happen close to a surface: the air sheared between body and wall roars from
 * that side, the pilot's own noise comes back as reflections whose delay is the distance (a comb that sweeps as the
 * gap changes), and every ledge or treetop whooshes by with its own Doppler drop.
 */
export class Near {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  /** What goes to the reverb. */
  readonly send = new Float64Array(STEP);
  private readonly noise = new Noise(211);
  private readonly drift: Drifts;
  private readonly mono = new Float64Array(STEP);
  private readonly shear: Svf[];
  private readonly place: Binaural;
  private roar = 0;
  private readonly features: Pass[] = [];
  private readonly misses: Pass[] = [];
  private nextFeature = 0;
  private readonly echoL = new Float64Array(ECHO_SIZE);
  private readonly echoR = new Float64Array(ECHO_SIZE);
  private echoPos = 0;
  private readonly taps = [
    { cos: 0.2, gain: 0.62, delay: 0, damp: 7000 },
    { cos: 0.47, gain: 0.5, delay: 0, damp: 5200 },
    { cos: 1, gain: 0.42, delay: 0, damp: 3600 },
  ];
  private readonly tapTone: OnePole[] = [];
  private readonly tapCut: OnePole[] = [];
  private echoL0 = 0;
  private echoR0 = 0;
  private pulse = 0;
  private pulsePhase = 1;
  private readonly flybyPlace: Binaural;
  private readonly flybyTone: Svf[];
  private flybyGain = 0;
  private readonly drops: Svf[];
  private dropsL = 0;
  private dropsR = 0;

  constructor(private readonly rate: number) {
    const stepRate = rate / STEP;
    this.drift = new Drifts(new Noise(223), 6, stepRate);
    [1.4, 9, 38, 3.2, 26, 0.6].forEach((hz, i) => this.drift.setRate(i, hz));
    this.shear = [0, 1, 2].map(() => new Svf(rate));
    this.place = new Binaural(rate);
    for (let i = 0; i < FEATURES; i++) this.features.push(new Pass(301 + i * 2, rate, 0.85));
    for (let i = 0; i < 2; i++) this.misses.push(new Pass(401 + i * 2, rate, 1.9));
    for (let i = 0; i < 6; i++) {
      const t = new OnePole(rate);
      t.set(this.taps[i >> 1].damp);
      this.tapTone.push(t);
      const c = new OnePole(rate);
      c.set(130);
      this.tapCut.push(c);
    }
    this.flybyPlace = new Binaural(rate);
    this.flybyTone = [0, 1, 2].map(() => new Svf(rate));
    this.drops = [5200, 6100].map((f) => {
      const s = new Svf(rate);
      s.set(f, 2.6);
      return s;
    });
  }

  /** The closest point has just gone by. */
  miss(distance: number, x: number, y: number, f: number, speed: number): void {
    const v = this.misses[0].alive && !this.misses[1].alive ? this.misses[1] : this.misses[0];
    const aside = clamp(distance, 0.8, 30);
    // The game reports a miss once the gap opens again, so the peak comes at once and the tail drops away behind.
    // Anything closer than a few metres would be over before an ear could follow it.
    v.start(speed * 0.045, Math.max(aside, 7.5), x, y, f, 760, 1.4, 0.26, true);
    v.strength = clamp(6 / (aside + 2.2), 0.18, 1.7);
    this.pulse = v.strength * clamp(speed / 50, 0.3, 1.4);
    this.pulsePhase = 0;
  }

  run(p: Float64Array, wind: Wind): void {
    const { left, right, send, drift, noise, mono } = this;
    drift.step();
    const v = drift.value;
    left.fill(0);
    right.fill(0);
    send.fill(0);
    const ts = p[P.timeScale];
    const dt = (STEP / this.rate) * ts;
    const flight = 1 - 0.85 * p[P.canopy];
    const ground = p[P.groundSpeed];
    const speed = Math.max(p[P.speed], 0);
    const d = Math.max(p[P.proxDist], 0.6);
    const close = clamp(1 - d / REACH, 0, 1);
    const softness = p[P.proxSoft];
    // The shear depends on both speeds: no roar while standing next to a rock.
    const push = windLevel(Math.min(speed, ground * 1.2 + 4)) * flight * Math.exp(0.07 * wind.boost);
    const x = p[P.proxX];
    const y = p[P.proxY];
    const f = p[P.proxF];

    // Directional roar.
    const rush = Math.exp(0.2 * v[0] + 0.2 * v[1] + 0.16 * v[2] + 0.2 * wind.gust - 0.08);
    const roar = push * 0.42 * close ** 1.7 * rush;
    if (roar > 1e-6 || this.roar > 1e-6) {
      const rise = close ** 1.5;
      const pace = (0.45 + 0.55 * clamp(speed / 60, 0, 1.4)) * (0.4 + 0.6 * ts);
      const [s0, s1, s2] = this.shear as [Svf, Svf, Svf];
      s0.set(lerp(150, 230, rise) * pace, 0.8);
      s1.set(lerp(420, 980, rise) * pace * (1 + 0.1 * v[3]), 0.7);
      s2.set(lerp(1700, 3700, rise) * pace * (1 + 0.12 * v[4]), 0.6);
      const hiss = 0.15 + 0.2 * softness;
      for (let i = 0; i < STEP; i++) {
        const n = noise.next();
        mono[i] = 1.9 * s0.band(n) + 1.25 * s1.band(n) + hiss * s2.band(n);
      }
      this.place.aim(x * 0.92, y, f);
      this.place.run(mono, this.roar, roar, left, right);
      this.roar = roar;
    }

    // Ledges and treetops, denser the closer we are.
    const spacing = clamp(0.85 * d, 2.6, 26) * lerp(1, 0.6, softness);
    this.nextFeature -= ground * dt;
    if (this.nextFeature <= 0) {
      this.nextFeature = spacing * (0.35 + 1.3 * noise.uni());
      if (close > 0.02 && ground > 9) this.spawn(d, x, y, f, p, softness);
    }
    const flowX = p[P.flowX];
    const flowY = p[P.flowY];
    const flowF = p[P.flowF];
    const each = push * 0.9 * close ** 1.35;
    for (const s of this.features) if (s.alive) s.run(ground, dt, each, flowX, flowY, flowF, left, right);
    const hit = windLevel(Math.max(speed, 24)) * 4.4 * (1 - 0.6 * p[P.canopy]);
    for (const s of this.misses) {
      if (!s.alive) continue;
      s.run(Math.max(speed, 12), dt, hit, flowX, flowY, flowF, left, right);
    }
    if (this.pulsePhase < 1) {
      // The pressure wave between body and rock: one slow push you feel more than hear.
      const step = 1 / (0.12 * this.rate);
      for (let i = 0; i < STEP && this.pulsePhase < 1; i++) {
        this.pulsePhase += step;
        const t = Math.min(this.pulsePhase, 1);
        const w = 0.3 * this.pulse * Math.sin(Math.PI * 2 * (t * 1.6 - 0.35 * t * t)) * (1 - t) ** 2 * Math.min(t * 12, 1);
        left[i] = left[i] + w;
        right[i] = right[i] + w;
      }
    }

    this.reflect(p, wind, d, close * flight, x);
    this.passBy(p, v);
    this.patter(p, v[5]);
    for (let i = 0; i < STEP; i++) send[i] = 0.07 * (left[i] + right[i]);
  }

  private spawn(d: number, x: number, y: number, f: number, p: Float64Array, softness: number): void {
    let free = 0;
    while (free < FEATURES && this.features[free].alive) free++;
    if (free === FEATURES) return;
    const slot = this.features[free];
    const { noise } = this;
    const fx = p[P.flowX];
    const fy = p[P.flowY];
    const ff = p[P.flowF];
    // Sideways direction to the surface, square to the flight direction, scattered around it.
    const along = x * fx + y * fy + f * ff;
    let sx = x - along * fx;
    let sy = y - along * fy;
    let sf = f - along * ff;
    const n = Math.hypot(sx, sy, sf);
    if (n < 0.05) return;
    const swing = 0.65 * noise.next();
    const c = Math.cos(swing) / n;
    const s = Math.sin(swing) / n;
    const cx = fy * sf - ff * sy;
    const cy = ff * sx - fx * sf;
    const cf = fx * sy - fy * sx;
    sx = sx * c + cx * s;
    sy = sy * c + cy * s;
    sf = sf * c + cf * s;
    const aside = d * (0.85 + 0.95 * noise.uni() ** 1.6);
    const tone = lerp(520, 1150, softness) * 2 ** (0.8 * noise.next()) * clamp(1.5 - d / 45, 0.6, 1.4);
    // The roar carries the low end already. Ledges add their own colour, leaves also their sizzle.
    slot.start(3.2 * aside + 4, aside, sx, sy, sf, tone, 0, softness > 0.3 ? 0.2 + 0.25 * softness : 0);
    slot.strength = (0.45 + 0.85 * noise.uni() ** 2) * clamp(d / aside, 0.4, 1.2);
  }

  /** Copies of the wind noise that travelled to the surface and back. */
  private reflect(p: Float64Array, wind: Wind, d: number, close: number, x: number): void {
    const { echoL, echoR, taps, tapTone, tapCut, left, right } = this;
    const mask = ECHO_SIZE - 1;
    let pos = this.echoPos;
    const inL = wind.left;
    const inR = wind.right;
    for (let i = 0; i < STEP; i++) {
      echoL[(pos + i) & mask] = inL[i];
      echoR[(pos + i) & mask] = inR[i];
    }
    // The far ear hears the wall through the head.
    const amount = close ** 1.2 * (1 - 0.35 * p[P.proxSoft]);
    const toL = amount * (x < 0 ? 1 : 1 - 0.5 * x);
    const toR = amount * (x > 0 ? 1 : 1 + 0.5 * x);
    if (amount < 0.002 && this.echoL0 + this.echoR0 < 0.004) {
      this.echoPos = (pos + STEP) & mask;
      return;
    }
    const dl = (toL - this.echoL0) / STEP;
    const dr = (toR - this.echoR0) / STEP;
    for (let t = 0; t < taps.length; t++) {
      const tap = taps[t];
      const aim = clamp(((2 * d * tap.cos) / SPEED_OF_SOUND) * this.rate, 4, ECHO_SIZE - STEP - 4);
      const from = tap.delay === 0 ? aim : tap.delay;
      // The gap may change by a quarter of the speed of sound at most, or the pitch would squeal.
      const to = from + clamp(aim - from, -0.25 * STEP, 0.25 * STEP);
      const step = (to - from) / STEP;
      tap.delay = to;
      const toneL = tapTone[t * 2];
      const toneR = tapTone[t * 2 + 1];
      const cutL = tapCut[t * 2];
      const cutR = tapCut[t * 2 + 1];
      let delay = from;
      let gl = this.echoL0;
      let gr = this.echoR0;
      for (let i = 0; i < STEP; i++) {
        delay += step;
        gl += dl;
        gr += dr;
        const whole = delay | 0;
        const part = delay - whole;
        const at = pos + i - whole;
        const a = echoL[at & mask];
        const b = echoR[at & mask];
        const l = toneL.low(a + (echoL[(at - 1) & mask] - a) * part);
        const r = toneR.low(b + (echoR[(at - 1) & mask] - b) * part);
        left[i] = left[i] + (l - cutL.low(l)) * tap.gain * gl;
        right[i] = right[i] + (r - cutR.low(r)) * tap.gain * gr;
      }
    }
    this.echoL0 = toL;
    this.echoR0 = toR;
    this.echoPos = (pos + STEP) & mask;
  }

  /** The pilot from outside, for a camera that stands still: the sky tearing open. */
  private passBy(p: Float64Array, v: Float64Array): void {
    const level = p[P.flybyLevel];
    if (level < 1e-4 && this.flybyGain < 1e-5) return;
    const { flybyTone, mono, noise } = this;
    const range = Math.max(p[P.flybyDist], 2);
    const shift = 1 / (1 - clamp(p[P.flybyClosing] / SPEED_OF_SOUND, -0.6, 0.6));
    const far = clamp(1 - range / 900, 0.15, 1);
    const [a, b, c] = flybyTone as [Svf, Svf, Svf];
    a.set(170 * shift, 0.8);
    b.set(620 * shift * (1 + 0.08 * v[3]), 0.7);
    c.set(2700 * shift * far, 0.7);
    const flap = Math.exp(0.35 * v[2] + 0.3 * v[1] + 0.25 * v[0]);
    const to = level * 1.3 * (14 / (range + 8)) * flap;
    for (let i = 0; i < STEP; i++) {
      const n = noise.next();
      mono[i] = 1.6 * a.band(n) + 1.3 * b.band(n) + 0.7 * far * c.band(n);
    }
    this.flybyPlace.aim(p[P.flybyX], p[P.flybyY], p[P.flybyF]);
    this.flybyPlace.run(mono, this.flybyGain, to, this.left, this.right);
    this.flybyGain = to;
  }

  /** Droplets and ice needles ticking on the visor inside a cloud. */
  private patter(p: Float64Array, v: number): void {
    const wet = p[P.cloud];
    if (wet < 0.01) return;
    const { noise, left, right, drops } = this;
    const speed = p[P.speed];
    const chance = (420 * wet * clamp(speed / 45, 0.05, 1.6) * Math.exp(0.5 * v)) / this.rate;
    const size = 0.42 * clamp(speed / 45, 0.1, 1.5) * wet;
    const [a, b] = drops as [Svf, Svf];
    for (let i = 0; i < STEP; i++) {
      this.dropsL = noise.uni() < chance ? size * noise.uni() ** 3 * 4 : 0;
      this.dropsR = noise.uni() < chance ? size * noise.uni() ** 3 * 4 : 0;
      left[i] = left[i] + soft(a.band(this.dropsL));
      right[i] = right[i] + soft(b.band(this.dropsR));
    }
  }

  reset(): void {
    for (const s of this.features) s.alive = false;
    for (const s of this.misses) s.alive = false;
    this.roar = 0;
    this.pulsePhase = 1;
    this.echoL.fill(0);
    this.echoR.fill(0);
    this.echoL0 = this.echoR0 = 0;
    this.flybyGain = 0;
    for (const t of this.taps) t.delay = 0;
    this.place.clear();
    this.flybyPlace.clear();
  }
}
