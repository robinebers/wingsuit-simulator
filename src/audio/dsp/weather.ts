import { P } from '../params';
import { Drifts, Noise, OnePole, STEP, Svf, clamp, lerp, smoothstep, soft } from './util';

/**
 * Wind on someone who stands on a ledge or hangs under a parachute. Its speed is the real gust at that place, so
 * lulls are lulls and a squall is a squall. Faster air is louder, higher, and starts to whistle on straps and seams.
 */
export class Breeze {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly noise = new Noise(1001);
  private readonly drift: Drifts;
  private readonly wash: Svf[];
  private readonly puff: Svf[];
  private readonly edge: Svf[];
  private readonly gain = new Float64Array(6);
  private readonly aim = new Float64Array(6);

  constructor(rate: number) {
    this.drift = new Drifts(new Noise(1009), 10, rate / STEP);
    // Wash left and right, puffs left and right, two whistles and their unsteadiness.
    [0.7, 0.9, 1.7, 2.1, 0.55, 0.42, 6, 7.5, 3.1, 11].forEach((hz, i) => this.drift.setRate(i, hz));
    this.wash = [new Svf(rate), new Svf(rate)];
    this.puff = [new Svf(rate), new Svf(rate)];
    this.edge = [new Svf(rate), new Svf(rate)];
  }

  run(p: Float64Array): void {
    const { left, right, drift, noise, gain, aim, wash, puff, edge } = this;
    left.fill(0);
    right.fill(0);
    const mean = p[P.gale];
    if (mean < 0.05 && gain[0] + gain[1] < 1e-6) return;
    drift.step();
    const v = drift.value;
    const rough = 0.12 + 0.3 * p[P.gusty];
    const into = Math.tanh(1.6 * p[P.flowX]);
    for (let e = 0; e < 2; e++) {
      const side = e ? into : -into;
      const speed = Math.max(mean * (1 + rough * v[e] + 0.4 * rough * v[8]), 0);
      // The ear in the wind hears the hiss, the ear in the lee the thumping.
      wash[e].set((250 + 34 * speed) * (1 + 0.25 * side) * (1 + 0.1 * v[e]), 0.62);
      puff[e].set(48 + 2.6 * speed, 0.8);
      aim[e] = 0.033 * (speed / 6) ** 1.2 * (1 + 0.3 * side);
      aim[2 + e] = 0.0095 * (speed / 6) ** 1.6 * clamp(0.25 + 0.7 * v[2 + e], 0, 2.4) * (1 - 0.35 * side);
      // A strap two millimetres wide sings at 0.2 * speed / width, only while the gust lasts.
      const blow = Math.max(mean * (1 + rough * v[4 + e] + 0.05 * v[6 + e]), 0.5);
      edge[e].set((0.2 * blow) / (e ? 0.0019 : 0.0024), 11);
      aim[4 + e] = 0.0042 * (blow / 8) ** 1.8 * smoothstep(4.5, 11, blow) * clamp(0.3 + 0.8 * v[4 + e], 0, 2) * (1 + 0.16 * v[9]);
    }
    for (let e = 0; e < 2; e++) {
      const out = e ? right : left;
      const w = wash[e];
      const b = puff[e];
      const s = edge[e];
      let g0 = gain[e];
      let g1 = gain[2 + e];
      let g2 = gain[4 + e];
      const d0 = (aim[e] - g0) / STEP;
      const d1 = (aim[2 + e] - g1) / STEP;
      const d2 = (aim[4 + e] - g2) / STEP;
      const other = e ? left : right;
      for (let i = 0; i < STEP; i++) {
        g0 += d0;
        g1 += d1;
        const n = noise.next();
        out[i] = out[i] + w.band(n) * g0 + b.low(n) * g1 * 7;
      }
      if (g2 + aim[4 + e] < 1e-6) continue;
      g2 = gain[4 + e];
      for (let i = 0; i < STEP; i++) {
        g2 += d2;
        const whistle = s.band(noise.next()) * g2 * 4;
        out[i] = out[i] + whistle;
        other[i] = other[i] + 0.3 * whistle;
      }
    }
    gain.set(aim);
  }

  reset(): void {
    this.gain.fill(0);
  }
}

/** One surface that drops and crystals land on: random impacts into two resonances and a bright edge. */
class Drum {
  private readonly noise: Noise;
  private readonly body: Svf;
  private readonly skin: Svf;
  private readonly edge: Svf;
  constructor(
    seed: number,
    private readonly rate: number,
  ) {
    this.noise = new Noise(seed);
    this.body = new Svf(rate);
    this.skin = new Svf(rate);
    this.edge = new Svf(rate);
  }

  /** Frequencies and sharpness of the two resonances and of the contact edge. */
  tune(body: number, skin: number, edge: number, q: number): void {
    this.body.set(body, q);
    this.skin.set(skin, q * 1.2);
    this.edge.set(edge, 1);
  }

  /**
   * Adds a step of impacts. A few per second are single taps, thousands melt into a hiss by themselves.
   * @param perSecond mean number of impacts
   */
  run(perSecond: number, a: number, b: number, c: number, left: Float64Array, right: Float64Array, toL: number, toR: number): void {
    const { noise, body, skin, edge } = this;
    const chance = Math.min(perSecond / this.rate, 0.5);
    for (let i = 0; i < STEP; i++) {
      let hit = 0;
      if (noise.uni() < chance) {
        const u = noise.uni();
        // Many small drops, few big ones, either side of zero so that a downpour has no offset.
        hit = (0.22 + 2.3 * u * u * u * u) * (noise.next() > 0 ? 1 : -1);
      }
      const y = body.band(hit) * a + skin.band(hit) * b + edge.band(hit) * c;
      left[i] = left[i] + y * toL;
      right[i] = right[i] + y * toR;
    }
  }
}

/**
 * Rain, sleet and snow on the pilot. The number of impacts grows with how fast we fly into them, their hardness with
 * the speed they hit at: separate taps on the ledge, a hard hiss at 200 km/h. Snow crystals barely tick, ice pellets
 * rattle, and under the parachute the rain drums on thirty square metres of nylon overhead.
 */
export class Shower {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly shell: Drum[];
  private readonly cloth: Drum[];
  private readonly roof: Drum[];
  private readonly mist: Svf[];
  private readonly noise = new Noise(1101);
  private readonly drift: Drifts;
  private mistGain = 0;
  private age = 0;

  constructor(rate: number) {
    this.shell = [new Drum(1103, rate), new Drum(1105, rate), new Drum(1107, rate)];
    this.cloth = [new Drum(1109, rate), new Drum(1111, rate)];
    this.roof = [new Drum(1113, rate), new Drum(1115, rate)];
    this.mist = [new Svf(rate), new Svf(rate)];
    this.drift = new Drifts(new Noise(1117), 5, rate / STEP);
    [0.35, 1.3, 5, 6, 22].forEach((hz, i) => this.drift.setRate(i, hz));
  }

  run(p: Float64Array): void {
    const { left, right, drift, shell, cloth, roof, mist, noise } = this;
    left.fill(0);
    right.fill(0);
    const amount = p[P.shower];
    if (amount < 0.004) {
      this.mistGain = 0;
      return;
    }
    drift.step();
    const v = drift.value;
    // Showers come in sheets.
    const sheet = amount * Math.exp(0.22 * v[0] + 0.2 * v[1]);
    const ice = p[P.ice];
    const snow = smoothstep(0.55, 1, ice);
    const pellets = 4 * ice * (1 - ice);
    const speed = p[P.impact];
    const slow = 0.35 + 0.65 * p[P.timeScale];
    const fast = clamp(speed / 55, 0, 1.6);
    // Snowflakes are a hundred times lighter than drops, but at 200 km/h even they are needles.
    const heavy = lerp(lerp(1, 0.85, pellets), 0.12 + 0.12 * fast, snow);
    const hard = clamp(0.25 + 0.75 * fast + 0.25 * pellets, 0, 1.6);
    const count = sheet * (speed / 7) * lerp(120, 260, snow) * slow;
    const punch = heavy * (0.35 + speed / 40) * 0.036;

    // Tuned a few hundred times a second is plenty.
    if (this.age++ % 8 === 0) {
      const lift = (1 + 0.55 * hard) * (1 + 0.55 * snow + 0.25 * pellets) * (0.6 + 0.4 * slow);
      // Single taps ring in the shell. A thousand a second leave no room for ringing.
      const ring = lerp(2.4, 0.8, clamp(fast, 0, 1));
      shell[0].tune(820 * lift, 2150 * lift, 5200 * (0.8 + 0.3 * hard), ring);
      shell[1].tune(890 * lift, 2320 * lift, 5600 * (0.8 + 0.3 * hard), ring);
      shell[2].tune(640 * lift, 1730 * lift, 4600 * (0.8 + 0.3 * hard), ring);
      cloth[0].tune(330 * lift, 1150 * lift, 2900 * (0.8 + 0.3 * hard), 0.9);
      cloth[1].tune(360 * lift, 1240 * lift, 3100 * (0.8 + 0.3 * hard), 0.9);
      roof[0].tune(205, 560, 1700, 1);
      roof[1].tune(235, 640, 1900, 1);
      mist[0].set(5200 + 1800 * fast, 0.5);
      mist[1].set(5500 + 1800 * fast, 0.5);
    }
    const helmet = 0.65 + 0.35 * p[P.helmet];
    const a = punch * helmet * lerp(26, 8, clamp(hard, 0, 1)) * (1 - 0.85 * snow);
    const b = punch * helmet * lerp(8, 7, clamp(hard, 0, 1));
    const c = punch * helmet * lerp(1.1, 3.6, clamp(hard, 0, 1)) * (1 + 0.35 * pellets);
    // The side that flies into the shower catches more of it.
    const lean = clamp(p[P.flowX], -0.6, 0.6);
    shell[0].run(count * (1 - lean), a, b, c, left, right, 1, 0.16);
    shell[1].run(count * (1 + lean), a, b, c, left, right, 0.16, 1);
    shell[2].run(count * 1.2, a, b, c, left, right, 0.72, 0.72);
    const damp = 1 - 0.75 * snow;
    cloth[0].run(count * 2.2, a * 0.7 * damp, b * 0.6 * damp, c * 0.3, left, right, 0.9, 0.3);
    cloth[1].run(count * 2.2, a * 0.7 * damp, b * 0.6 * damp, c * 0.3, left, right, 0.3, 0.9);
    const above = smoothstep(0.7, 1, p[P.canopy]) * (1 - 0.8 * snow);
    if (above > 0) {
      const drum = 0.36 * above * heavy;
      roof[0].run(sheet * 520, drum, drum * 0.5, drum * 0.07, left, right, 0.75, 0.4);
      roof[1].run(sheet * 520, drum, drum * 0.5, drum * 0.07, left, right, 0.4, 0.75);
    }
    // The spray every impact leaves behind.
    const to = 0.034 * sheet * (0.35 + 0.65 * (1 - snow)) * fast ** 1.7 * Math.exp(0.16 * v[4]);
    const dg = (to - this.mistGain) / STEP;
    const l = Math.exp(0.22 * v[2]);
    const r = Math.exp(0.22 * v[3]);
    for (let i = 0; i < STEP; i++) {
      this.mistGain += dg;
      left[i] = soft(left[i] + mist[0].band(noise.next()) * this.mistGain * l);
      right[i] = soft(right[i] + mist[1].band(noise.next()) * this.mistGain * r);
    }
  }
}

/** Rain on the land around: a wide soft rush, brighter in leaves than in grass, with single drops close by. */
export class Downpour {
  readonly left = new Float64Array(STEP);
  readonly right = new Float64Array(STEP);
  private readonly noise = new Noise(1201);
  private readonly drift: Drifts;
  private readonly bed: Svf[];
  private readonly deep: Svf[];
  private readonly far: OnePole[];
  private readonly drops: Drum[];
  private gain = 0;
  private age = 0;

  constructor(rate: number) {
    this.drift = new Drifts(new Noise(1207), 5, rate / STEP);
    [0.25, 0.8, 1, 9, 10].forEach((hz, i) => this.drift.setRate(i, hz));
    this.bed = [new Svf(rate), new Svf(rate)];
    this.deep = [new Svf(rate), new Svf(rate)];
    this.far = [new OnePole(rate), new OnePole(rate)];
    this.drops = [new Drum(1211, rate), new Drum(1213, rate)];
    this.drops[0].tune(780, 1900, 4300, 2);
    this.drops[1].tune(860, 2150, 4700, 2);
  }

  run(p: Float64Array): void {
    const { left, right, noise, drift, bed, deep, far, drops } = this;
    left.fill(0);
    right.fill(0);
    const level = p[P.downpour];
    if (level + this.gain < 1e-5) return;
    drift.step();
    const v = drift.value;
    const leaves = p[P.leaves];
    const near = p[P.downpourNear];
    if (this.age++ % 16 === 0) {
      bed[0].set(lerp(2100, 3600, leaves) * (1 + 0.06 * v[1]), 0.36);
      bed[1].set(lerp(2250, 3850, leaves) * (1 + 0.06 * v[2]), 0.36);
      deep[0].set(520, 0.5);
      deep[1].set(560, 0.5);
      // From high above only the dull part of it arrives.
      far[0].set(lerp(1500, 15000, near));
      far[1].set(lerp(1500, 15000, near));
    }
    const to = 0.05 * level * lerp(0.75, 1.15, leaves) * Math.exp(0.2 * v[0]);
    const dg = (to - this.gain) / STEP;
    const l = Math.exp(0.13 * v[1] + 0.07 * v[3]);
    const r = Math.exp(0.13 * v[2] + 0.07 * v[4]);
    for (let i = 0; i < STEP; i++) {
      this.gain += dg;
      const a = noise.next();
      const b = noise.next();
      left[i] = far[0].low(bed[0].band(a) + 0.5 * deep[0].band(b)) * this.gain * l;
      right[i] = far[1].low(bed[1].band(b) + 0.5 * deep[1].band(a)) * this.gain * r;
    }
    const close = 0.2 * near * near * level;
    if (close > 0.004) {
      drops[0].run(70 * level, close, close * 0.55, close * 0.12, left, right, 1, 0.3);
      drops[1].run(70 * level, close, close * 0.55, close * 0.12, left, right, 0.3, 1);
    }
  }
}
