import { P } from '../params';
import { Drifts, Noise, STEP, Svf, clamp, db, smoothstep, soft, windLevel } from './util';

/**
 * Wind as the pilot's own ears hear it.
 *
 * Each ear has its own noise, because the pressure fluctuations of turbulence are local: what the left ear hears is
 * not what the right ear hears. The noise runs through eleven bands. Every band's level comes from a wall-pressure
 * spectrum (Goody's form) summed over three eddy sizes, so the whole spectrum slides up as the air gets faster. On top
 * sits a multiplicative cascade: gusts modulate buffets, buffets modulate the grain. That intermittency is what tells
 * a storm from a hissing radio.
 */

const BANDS = [34, 62, 112, 200, 360, 640, 1150, 2050, 3700, 6600, 11500];
const NB = BANDS.length;
const BAND_Q = 1.3;
/** Sets the whole layer: about -21 LUFS at 185 km/h before the desk. */
const LOUDNESS = 0.031;

/** Eddy sizes in metres: wake of helmet and shoulders (rumble), gap at the collar (roar), skin of the shell (hiss). */
const EDDIES = [
  { size: 0.22, rolloff: 0.45, weight: 1.0 },
  { size: 0.09, rolloff: 0.3, weight: 0.85 },
  { size: 0.018, rolloff: 0.14, weight: 0.11 },
];
/** What reaches the ear per band in dB: through the shell and liner, and at an open microphone. */
const INSIDE = [-5, -1.5, 0, 2.5, 2, -2, -6, -9.5, -15, -22, -31];
const OUTSIDE = [-6, -3, 0, 0.5, 0, -1, -3.5, -6.5, -10.5, -16, -23];
/** How slow motion dulls the bands, dB at a standstill. */
const SLOW = [3, 3, 2, 0, -3, -7, -12, -17, -22, -27, -32];

/** Cascade: rates in Hz at 55 m/s, and how strongly each scale moves each band. */
const RATES = [0.18, 0.9, 4.2, 17, 62];
const SCALES = RATES.length;
const COUPLING = BANDS.map((f) => [
  0.7 + 0.3 * smoothstep(60, 1000, f),
  0.7 + 0.3 * smoothstep(60, 1000, f),
  0.55 + 0.45 * smoothstep(60, 600, f),
  smoothstep(90, 700, f),
  smoothstep(600, 3000, f),
]);
/** Share of each scale that both ears have in common. Big gusts wrap the whole head, small eddies do not. */
const COMMON = [0.9, 0.6, 0.3, 0, 0];

/** Band power of a turbulent boundary layer at x = angular frequency * size / speed. */
const eddyPower = (x: number, rolloff: number): number => x ** 3 / ((x ** 0.75 + 0.5) ** 3.7 + (rolloff * x) ** 7);

export class Wind {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  /** Extra level in dB while the ears are not yet used to the noise or the speed is rising. Read by the other layers. */
  boost = 0;
  /** Slow gust signal, about -2 .. 2, shared with the suit and the canopy. */
  gust = 0;

  private readonly noise = new Noise(11);
  private readonly shared = new Float64Array(STEP);
  private readonly lowL = new Float64Array(STEP);
  private readonly lowR = new Float64Array(STEP);
  private readonly rawL = new Float64Array(STEP);
  private readonly rawR = new Float64Array(STEP);
  private readonly drift: Drifts;
  private readonly edgeDrift: Drifts;
  private ratedSpeed = -99;

  // Filter bank: shared coefficients, state per ear and band.
  private readonly a1 = new Float64Array(NB);
  private readonly a2 = new Float64Array(NB);
  private readonly a3 = new Float64Array(NB);
  private readonly z1 = new Float64Array(2 * NB);
  private readonly z2 = new Float64Array(2 * NB);
  private readonly unit = new Float64Array(NB);
  private readonly target = new Float64Array(2 * NB);
  private readonly gain = new Float64Array(2 * NB);
  private readonly sigma = new Float64Array(SCALES + 1);
  private readonly spread = new Float64Array(NB);

  private readonly slam = new Float64Array(2);
  private readonly slamAim = new Float64Array(2);
  private readonly slamWait = new Int32Array(2);

  private readonly buffet: Svf;
  private buffetGain = 0;
  private readonly shell: Svf[];
  private readonly liner: Svf[];
  private readonly edges: Svf[];
  private readonly edgeGain = new Float64Array(3);
  private drive = 1;
  private accustomed = -36;
  private surge = 0;
  private lastSpeed = 0;
  private level = 0;
  private quiet = true;

  constructor(private readonly rate: number) {
    const stepRate = rate / STEP;
    this.drift = new Drifts(new Noise(23), 3 + 2 * (SCALES + NB), stepRate);
    this.edgeDrift = new Drifts(new Noise(31), 6, stepRate);
    [1.1, 1.4, 1.2, 7, 9, 8].forEach((hz, i) => this.edgeDrift.setRate(i, hz));
    for (let k = 0; k < NB; k++) {
      const g = Math.tan((Math.PI * BANDS[k]) / rate);
      const damp = 1 / BAND_Q;
      this.a1[k] = 1 / (1 + g * (g + damp));
      this.a2[k] = g * this.a1[k];
      this.a3[k] = g * this.a2[k];
      // White noise of variance 1/3 comes out of this band with unit power times this factor.
      this.unit[k] = damp * Math.sqrt((3 * BAND_Q * rate) / (Math.PI * BANDS[k]));
    }
    const pair = (f: number, q: number): Svf[] =>
      [f, f * 1.06].map((fc) => {
        const s = new Svf(rate);
        s.set(fc, q);
        return s;
      });
    this.buffet = new Svf(rate);
    this.shell = pair(238, 1.3);
    this.liner = pair(790, 1.5);
    this.edges = [new Svf(rate), new Svf(rate), new Svf(rate)];
  }

  /** Once per render quantum: works out where the spectrum and the turbulence should be. */
  control(p: Float64Array, dt: number): void {
    const ts = p[P.timeScale];
    const speed = p[P.speed] * (0.35 + 0.65 * ts);
    const turb = p[P.turbulence];
    const sep = p[P.separation];
    const helmet = p[P.helmet];

    if (Math.abs(speed - this.ratedSpeed) > 1.5) {
      this.ratedSpeed = speed;
      const r = (clamp(speed, 6, 95) / 55) ** 0.8 * (0.3 + 0.7 * ts);
      for (let j = 0; j < 3; j++) this.drift.setRate(j, RATES[j] * r);
      for (let e = 0; e < 2; e++) {
        const at = 3 + e * (SCALES + NB);
        for (let j = 0; j < SCALES; j++) this.drift.setRate(at + j, RATES[j] * r);
        for (let k = 0; k < NB; k++) this.drift.setRate(at + SCALES + k, clamp(BANDS[k] / 14, 2, 140) * r);
      }
    }
    const restless = clamp(turb + 0.4 * sep + 0.22 * smoothstep(56, 80, speed), 0, 1.2);
    const s = this.sigma;
    s[0] = 0.19 + 0.3 * restless;
    s[1] = 0.21 + 0.34 * restless;
    s[2] = 0.24 + 0.32 * restless;
    s[3] = 0.28 + 0.2 * restless;
    s[4] = 0.28;
    s[5] = 0.3;
    for (let k = 0; k < NB; k++) {
      let v = s[5] * s[5];
      for (let j = 0; j < SCALES; j++) v += (s[j] * COUPLING[k][j]) ** 2;
      this.spread[k] = v;
    }

    // Ears that come from quiet hear the roar louder and get used to it over the next quarter minute.
    // Slow motion lowers the pitch of everything, but the storm stays a storm.
    this.level = windLevel(p[P.speed]) * db(-7 * (1 - ts));
    const loud = Math.max(20 * Math.log10(this.level + 1e-6), -36);
    this.accustomed += (loud - this.accustomed) * (1 - Math.exp(-dt / (loud > this.accustomed ? 9 : 5)));
    // Air that gets faster by the second feels louder than its speed: free fall adds 9 dB, entering a dive 4.
    const pull = clamp((speed - this.lastSpeed) / dt, 0, 14);
    this.lastSpeed = speed;
    this.surge += (pull - this.surge) * (1 - Math.exp(-dt / (pull > this.surge ? 0.35 : 0.9)));
    this.boost = clamp(0.55 * (loud - this.accustomed), 0, 9) + 0.9 * this.surge;
    const base = this.level * db(this.boost) * LOUDNESS;
    this.quiet = base < 2e-5;

    for (let e = 0; e < 2; e++) {
      const side = e === 0 ? -1 : 1;
      // Positive when the wind blows into this ear. The ear in the lee sits in the wake and rumbles louder.
      const into = Math.tanh(2.2 * side * p[P.flowX]);
      const size = 2 ** (-0.7 * into);
      const outer = -side * (2.2 * Math.sin(p[P.bank]) + clamp(1.3 * p[P.rollRate], -3.5, 3.5));
      for (let k = 0; k < NB; k++) {
        const x0 = (2 * Math.PI * BANDS[k]) / Math.max(speed, 2);
        let power = 0;
        for (const eddy of EDDIES) power += eddy.weight * eddyPower(x0 * eddy.size * size, eddy.rolloff);
        const bright = smoothstep(300, 2500, BANDS[k]);
        const tone =
          INSIDE[k] * helmet +
          OUTSIDE[k] * (1 - helmet) +
          into * (5.5 * bright - 2.8 * (1 - bright)) +
          outer +
          SLOW[k] * (1 - ts) +
          sep * (1.5 - 3 * bright) -
          p[P.cloud] * 2.5 * bright;
        this.target[e * NB + k] = base * Math.sqrt(power) * db(tone) * this.unit[k];
      }
    }

    this.buffet.set(clamp((0.2 * speed) / 0.26, 16, 72) * (1 + 0.1 * this.drift.value[2]), 1.9);
    this.drive = 1.6 + 3.2 * smoothstep(30, 80, speed);

    const slip = Math.abs(p[P.flowX]);
    const size = [0.0031, 0.0047, 0.0076];
    for (let i = 0; i < 3; i++) {
      const v = speed * (1 + 0.05 * this.edgeDrift.value[i + 3] + 0.03 * this.gust);
      this.edges[i].set((0.2 * v) / size[i], 9);
      const open = smoothstep(0.1, 1.7, this.edgeDrift.value[i] + 0.8 * slip);
      this.edgeGain[i] = base * 1.3 * open * smoothstep(44, 82, speed) * (1 - 0.5 * helmet) * ts;
    }

  }

  /** One control step of audio into left and right. */
  run(p: Float64Array): void {
    const { drift, noise, shared, left, right, lowL, lowR, rawL, rawR } = this;
    drift.step();
    this.edgeDrift.step();
    noise.fill(shared, STEP);
    noise.fill(rawL, STEP);
    noise.fill(rawR, STEP);
    left.fill(0);
    right.fill(0);
    const v = drift.value;
    this.gust = 0.5 * (v[0] + v[1]);

    if (!this.quiet) {
      // The four lowest bands are partly the same in both ears.
      for (let i = 0; i < STEP; i++) {
        const c = 0.8 * shared[i];
        lowL[i] = c + 0.6 * rawL[i];
        lowR[i] = c + 0.6 * rawR[i];
      }
      this.slams(p);
      this.bank(0, lowL, rawL, left);
      this.bank(1, lowR, rawR, right);

      // Vortices shed by helmet and shoulders: the punch of the buffeting, the same in both ears.
      const shake = clamp(0.18 + 0.75 * p[P.turbulence] + 0.7 * p[P.shake] + 0.35 * p[P.separation], 0, 1.6);
      const hit = Math.exp(clamp(0.55 * v[2] + 0.4 * v[1], -1.6, 1.3) - 0.25);
      const to = this.level * db(0.6 * this.boost) * 0.5 * shake * hit;
      const dg = (to - this.buffetGain) / STEP;
      const [e0, e1, e2] = this.edges as [Svf, Svf, Svf];
      const g0 = this.edgeGain[0];
      const g1 = this.edgeGain[1];
      const g2 = this.edgeGain[2];
      for (let i = 0; i < STEP; i++) {
        this.buffetGain += dg;
        const b = 0.2 * soft(this.buffet.band(shared[i]) * this.buffetGain * 5);
        const both = e2.band(shared[i]) * g2;
        left[i] = left[i] + b + e0.band(rawL[i]) * g0 + both;
        right[i] = right[i] + b + e1.band(rawR[i]) * g1 + both;
      }
      const resonance = 0.32 * p[P.helmet];
      const { drive } = this;
      const out = 1 / drive ** 0.8;
      const [shellL, shellR] = this.shell as [Svf, Svf];
      const [linerL, linerR] = this.liner as [Svf, Svf];
      for (let i = 0; i < STEP; i++) {
        let l = left[i];
        let r = right[i];
        l += resonance * shellL.band(l) + 0.4 * resonance * linerL.band(l);
        r += resonance * shellR.band(r) + 0.4 * resonance * linerR.band(r);
        left[i] = soft(l * drive) * out;
        right[i] = soft(r * drive) * out;
      }
    }

  }

  /** Now and then a big eddy hits one ear first and the other a few milliseconds later. */
  private slams(p: Float64Array): void {
    const { slam, slamAim, slamWait, noise } = this;
    const perSecond = (0.35 + 2.4 * p[P.turbulence] + 1.5 * p[P.separation]) * (p[P.speed] / 55) * p[P.timeScale];
    if (noise.uni() < (perSecond * STEP) / this.rate) {
      const size = 0.35 + 0.65 * noise.uni() ** 2;
      const first = noise.next() > 0 ? 1 : 0;
      const lag = 2 + Math.floor((0.5 * this.rate) / STEP / Math.max(p[P.speed], 10));
      slamWait[first] = 1;
      slamWait[1 - first] = 1 + Math.floor(lag * noise.uni());
      slamAim[first] = 0;
      slamAim[1 - first] = 0;
      this.slamSize = size * (0.55 + 0.6 * p[P.turbulence]);
    }
    for (let e = 0; e < 2; e++) {
      if (slamWait[e] > 0 && --slamWait[e] === 0) slamAim[e] = this.slamSize;
      slam[e] = slam[e] + (slamAim[e] - slam[e]) * 0.055;
      slamAim[e] = slamAim[e] * 0.9925;
    }
  }
  private slamSize = 0;

  private bank(e: number, low: Float64Array, high: Float64Array, out: Float64Array): void {
    const { a1, a2, a3, z1, z2, gain, target, sigma, spread } = this;
    const v = this.drift.value;
    const at = 3 + e * (SCALES + NB);
    const x0 = sigma[0] * (COMMON[0] * v[0] + 0.44 * v[at]);
    const x1 = sigma[1] * (COMMON[1] * v[1] + 0.8 * v[at + 1]);
    const x2 = sigma[2] * (COMMON[2] * v[2] + 0.95 * v[at + 2]);
    const x3 = sigma[3] * v[at + 3];
    const x4 = sigma[4] * v[at + 4];
    const hit = this.slam[e];
    for (let k = 0; k < NB; k++) {
      const c = COUPLING[k];
      const m =
        c[0] * x0 + c[1] * x1 + c[2] * x2 + c[3] * x3 + c[4] * x4 + sigma[5] * v[at + SCALES + k] - spread[k] + hit;
      const i0 = e * NB + k;
      const to = target[i0] * Math.exp(m > 1.5 ? 1.5 : m);
      let g = gain[i0];
      const dg = (to - g) / STEP;
      gain[i0] = to;
      const input = k < 4 ? low : high;
      const c1 = a1[k];
      const c2 = a2[k];
      const c3 = a3[k];
      let s1 = z1[i0];
      let s2 = z2[i0];
      for (let i = 0; i < STEP; i++) {
        const v3 = input[i] - s2;
        const v1 = c1 * s1 + c2 * v3;
        const v2 = s2 + c2 * s1 + c3 * v3;
        s1 = 2 * v1 - s1;
        s2 = 2 * v2 - s2;
        g += dg;
        out[i] = out[i] + v1 * g;
      }
      z1[i0] = s1;
      z2[i0] = s2;
    }
  }

  reset(): void {
    this.gain.fill(0);
    this.edgeGain.fill(0);
    this.buffetGain = 0;
    this.slam.fill(0);
    this.slamAim.fill(0);
    this.slamWait.fill(0);
    this.accustomed = -36;
    this.boost = 0;
    this.surge = 0;
    this.lastSpeed = 0;
  }
}
