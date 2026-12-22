import { BUS, BUS_COUNT, type BusName, type MeterReading } from '../params';
import { OnePole, STEP, Svf, clamp, db, decay, smoothstep } from './util';

/** The mixing desk: level of each bus in dB. */
const FADERS: Record<BusName, number> = {
  music: -7.5,
  wind: 0,
  suit: 0,
  near: 0,
  body: 1.5,
  world: 4.5,
  events: 0,
  space: 0,
  weather: 0,
};
/** Never louder than this, also between samples. */
const CEILING = db(-1.5);
/** Above this short-term loudness the governor slowly turns everything down. */
const COMFORT = -13.5;

const LOOKAHEAD_STEPS = 6;
const LOOKAHEAD = LOOKAHEAD_STEPS * STEP;

/** Two cascaded filters of ITU-R BS.1770 at 48 kHz, for one channel. */
class KWeight {
  private a = 0;
  private b = 0;
  private c = 0;
  private d = 0;
  tick(x: number): number {
    const y = 1.53512485958697 * x + this.a;
    this.a = -2.69169618940638 * x + 1.69065929318241 * y + this.b;
    this.b = 1.19839281085285 * x - 0.73248077421585 * y;
    const z = y + this.c;
    this.c = -2 * y + 1.99004745483398 * z + this.d;
    this.d = y - 0.99007225036621 * z;
    return z;
  }
}

const toLufs = (power: number): number => -0.691 + 10 * Math.log10(power + 1e-12);

/**
 * Buses in, headphones-safe stereo out.
 *
 * Who makes room for whom: hits push down music and wind, a roar on one side pushes the music down a little, and the
 * kick of the music takes the bottom out of the wind so both stay readable.
 */
export class Master {
  /** 0 paused .. 1 running, for everything but the music. */
  awake = 0;
  muted = false;

  private readonly rate: number;
  private readonly gains = new Float64Array(BUS_COUNT).fill(1);
  private readonly aims = new Float64Array(BUS_COUNT).fill(1);
  private readonly power = new Float64Array(BUS_COUNT);
  private readonly faders = Object.keys(BUS).map((name) => db(FADERS[name as BusName]));
  private readonly airL = new Float64Array(STEP);
  private readonly airR = new Float64Array(STEP);
  private readonly sumL = new Float64Array(STEP);
  private readonly sumR = new Float64Array(STEP);
  private readonly hitL = new Float64Array(STEP);
  private readonly hitR = new Float64Array(STEP);

  /** One bit per bus that currently delivers broken numbers. */
  private deaf = 0;
  private hit = 0;
  private nearFast = 0;
  private airSlow = 0;
  private kickFast = 0;
  private kickSlow = 0;
  private readonly kickTone: OnePole;
  private readonly crossL: OnePole;
  private readonly crossR: OnePole;
  private lowGain = 1;
  private glue = 0;
  private glueGain = 1;
  private readonly harshL: Svf;
  private readonly harshR: Svf;
  private harsh = 0;
  private harshCut = 0;

  private duckDepth = 0;
  private duckHold = 0;
  private duckRelease = 0.995;

  private blackHold = 0;
  private blackRecover = 1;
  private blackGain = 1;
  private muffle = 1;
  private readonly muffleFilters: OnePole[];

  private readonly sideCut: OnePole;
  private readonly rumbleL: OnePole;
  private readonly rumbleR: OnePole;

  private readonly delayL = new Float64Array(LOOKAHEAD);
  private readonly delayR = new Float64Array(LOOKAHEAD);
  private delayPos = 0;
  private readonly needs = new Float64Array(LOOKAHEAD_STEPS + 1).fill(1);
  private readonly smooth = new Float64Array(LOOKAHEAD_STEPS).fill(1);
  private stepIndex = 0;
  private limit = 1;
  private limitGain = 1;
  /** The last five samples of the step before, then this step: what the inter-sample peak detector looks at. */
  private readonly peekL = new Float64Array(STEP + 5);
  private readonly peekR = new Float64Array(STEP + 5);
  private muteGain = 0;

  private readonly kL = new KWeight();
  private readonly kR = new KWeight();
  private kPower = 0;
  private kCount = 0;
  private readonly kBlocks = new Float64Array(30);
  private kIndex = 0;
  private governor = 0;
  private governorGain = 1;
  momentary = -70;
  shortTerm = -70;

  constructor(rate: number) {
    this.rate = rate;
    const pole = (f: number): OnePole => {
      const p = new OnePole(rate);
      p.set(f);
      return p;
    };
    this.kickTone = pole(110);
    this.crossL = pole(150);
    this.crossR = pole(150);
    this.sideCut = pole(95);
    this.rumbleL = pole(18);
    this.rumbleR = pole(18);
    this.muffleFilters = [pole(18000), pole(18000), pole(18000), pole(18000)];
    this.harshL = new Svf(rate);
    this.harshR = new Svf(rate);
    this.harshL.set(3300, 0.75);
    this.harshR.set(3300, 0.75);
  }

  duck(depth: number, hold: number, release: number): void {
    this.duckDepth = Math.max(this.duckDepth, depth);
    this.duckHold = Math.max(this.duckHold, (hold * this.rate) / STEP);
    this.duckRelease = decay(release / 3, this.rate / STEP);
  }

  blackout(hold: number, recover: number): void {
    this.blackHold = Math.round((hold * this.rate) / STEP);
    this.blackRecover = 1 / ((recover * this.rate) / STEP);
    this.blackGain = 0;
    this.muffle = 0;
  }

  reset(): void {
    this.blackHold = 0;
    this.blackGain = 1;
    this.muffle = 1;
    this.duckDepth = 0;
    this.duckHold = 0;
    this.governor = 0;
  }

  read(): MeterReading {
    return {
      buses: Float32Array.from(this.power, Math.sqrt),
      momentary: this.momentary,
      shortTerm: this.shortTerm,
      limiter: 20 * Math.log10(this.limitGain),
      governor: this.governor,
    };
  }

  process(inputs: Float32Array[][], outL: Float32Array, outR: Float32Array): void {
    for (let at = 0; at < 128; at += STEP) this.step(inputs, outL, outR, at);
  }

  private step(inputs: Float32Array[][], outL: Float32Array, outR: Float32Array, at: number): void {
    const { rate, gains, aims, power, airL, airR, sumL, sumR, hitL, hitR } = this;
    const sps = rate / STEP;

    // Listen first: how loud is each bus in this step?
    let nearPeak = 0;
    let hitPeak = 0;
    let kick = 0;
    for (let b = 0; b < BUS_COUNT; b++) {
      const input = inputs[b];
      let e = 0;
      if (input.length > 0) {
        const l = input[0];
        const r = input[input.length > 1 ? 1 : 0];
        for (let i = at; i < at + STEP; i++) e += l[i] * l[i] + r[i] * r[i];
        if (b === BUS.music) {
          let k = 0;
          for (let i = at; i < at + STEP; i++) k = Math.max(k, Math.abs(this.kickTone.low(l[i] + r[i])));
          kick = k;
        }
      }
      // A bus that delivers garbage is not there.
      if (e < 1e6) this.deaf &= ~(1 << b);
      else {
        e = 0;
        this.deaf |= 1 << b;
      }
      e /= 2 * STEP;
      power[b] = power[b] + (e - power[b]) * 0.012;
      if (b === BUS.near) nearPeak = Math.sqrt(e);
      if (b === BUS.events) hitPeak = Math.sqrt(e);
    }
    const follow = (env: number, x: number, up: number, down: number): number => env + (x - env) * (x > env ? up : down);
    this.hit = follow(this.hit, hitPeak, 0.35, 0.0035);
    this.nearFast = follow(this.nearFast, nearPeak, 0.08, 0.004);
    this.airSlow = follow(this.airSlow, Math.sqrt(power[BUS.wind] + power[BUS.suit] + power[BUS.near]), 0.004, 0.002);
    this.kickFast = follow(this.kickFast, kick, 0.5, 0.009);
    this.kickSlow = follow(this.kickSlow, kick, 0.003, 0.003);

    if (this.duckHold > 0) this.duckHold--;
    else this.duckDepth *= this.duckRelease;
    const push = Math.min(this.hit * 16 + this.duckDepth, 14);
    const thump = clamp((this.kickFast - 1.25 * this.kickSlow) * 3.4, 0, 1);
    aims[BUS.music] = db(-(0.75 * push + clamp((this.nearFast - 0.05) * 26, 0, 3.5) + clamp((this.airSlow - 0.14) * 14, 0, 2)));
    const air = db(-(0.85 * push));
    // A wall that rushes past takes the place of the wind instead of piling up on it.
    const pass = db(-clamp((this.nearFast - 0.05) * 24, 0, 5.5));
    aims[BUS.wind] = air * pass;
    aims[BUS.suit] = air * pass;
    aims[BUS.near] = air;
    aims[BUS.weather] = db(-0.6 * push);
    aims[BUS.body] = db(-0.3 * push);
    aims[BUS.events] = 1;
    aims[BUS.space] = db(-0.15 * push);
    aims[BUS.world] = db(-(0.6 * push + clamp((this.airSlow - 0.03) * 60, 0, 9)));

    if (this.blackHold > 0) this.blackHold--;
    else if (this.muffle < 1) {
      this.muffle = Math.min(1, this.muffle + this.blackRecover);
      this.blackGain = smoothstep(0, 0.55, this.muffle);
    }
    if (this.muffle < 1) {
      const cut = 260 * 2 ** (6.2 * this.muffle ** 1.6);
      for (const f of this.muffleFilters) f.set(cut);
      for (let b = 0; b < BUS_COUNT; b++) if (b !== BUS.events) aims[b] = aims[b] * this.blackGain;
    }
    for (let b = 0; b < BUS_COUNT; b++) {
      aims[b] = aims[b] * this.faders[b] * (b === BUS.music ? 1 : this.awake);
    }

    airL.fill(0);
    airR.fill(0);
    sumL.fill(0);
    sumR.fill(0);
    hitL.fill(0);
    hitR.fill(0);
    for (let b = 0; b < BUS_COUNT; b++) {
      const input = inputs[b];
      const fast = b === BUS.events ? 1 : 0.12;
      const next = gains[b] + (aims[b] - gains[b]) * (this.blackHold > 0 ? 0.3 : fast);
      if (input.length > 0 && !(this.deaf & (1 << b))) {
        const l = input[0];
        const r = input[input.length > 1 ? 1 : 0];
        const isAir = b === BUS.wind || b === BUS.suit || b === BUS.near;
        const tl = isAir ? airL : b === BUS.events ? hitL : sumL;
        const tr = isAir ? airR : b === BUS.events ? hitR : sumR;
        let g = gains[b];
        const dg = (next - g) / STEP;
        for (let i = 0; i < STEP; i++) {
          g += dg;
          tl[i] = tl[i] + l[at + i] * g;
          tr[i] = tr[i] + r[at + i] * g;
        }
      }
      gains[b] = next;
    }

    // The rushing air as one instrument: glue that lets a short whoosh through before it holds on, no build-up in the
    // painful band, bottom ducked by the kick.
    let e = 0;
    let h = 0;
    const lowAim = 1 - 0.55 * thump;
    const lowStep = (lowAim - this.lowGain) * 0.25;
    const over = 20 * Math.log10(Math.sqrt(this.glue) + 1e-6) + 17;
    const glueAim = db(-0.45 * (over > 3 ? over : over > -3 ? ((over + 3) * (over + 3)) / 12 : 0));
    const glueStep = (glueAim - this.glueGain) / STEP;
    const cutAim = clamp((Math.sqrt(this.harsh) - 0.02) * 9, 0, 0.55);
    const cutStep = (cutAim - this.harshCut) * 0.02;
    for (let i = 0; i < STEP; i++) {
      this.lowGain += lowStep / STEP;
      this.glueGain += glueStep;
      this.harshCut += cutStep / STEP;
      let l = airL[i];
      let r = airR[i];
      const ll = this.crossL.low(l);
      const lr = this.crossR.low(r);
      l += (this.lowGain - 1) * ll;
      r += (this.lowGain - 1) * lr;
      const hl = this.harshL.band(l);
      const hr = this.harshR.band(r);
      h += hl * hl + hr * hr;
      l -= this.harshCut * hl;
      r -= this.harshCut * hr;
      e += l * l + r * r;
      sumL[i] = sumL[i] + l * this.glueGain;
      sumR[i] = sumR[i] + r * this.glueGain;
    }
    e /= 2 * STEP;
    h /= 2 * STEP;
    this.glue += (e - this.glue) * (e > this.glue ? 1 - Math.exp(-1 / (0.16 * sps)) : 1 - Math.exp(-1 / (0.4 * sps)));
    this.harsh += (h - this.harsh) * 0.01;

    if (this.muffle < 1) {
      const [a, b, c, d] = this.muffleFilters as [OnePole, OnePole, OnePole, OnePole];
      for (let i = 0; i < STEP; i++) {
        sumL[i] = b.low(a.low(sumL[i]));
        sumR[i] = d.low(c.low(sumR[i]));
      }
    }

    this.govern(sps);
    this.limiter(outL, outR, at);
  }

  /** Sum, bottom in the middle, then a limiter that looks four milliseconds ahead. */
  private limiter(outL: Float32Array, outR: Float32Array, at: number): void {
    const { sumL, sumR, hitL, hitR, delayL, delayR, needs, smooth } = this;
    const g = db(this.governor);
    const dg = (g - this.governorGain) / STEP;
    let peak = 0;
    for (let i = 0; i < STEP; i++) {
      this.governorGain += dg;
      let l = sumL[i] + hitL[i];
      let r = sumR[i] + hitR[i];
      l -= this.rumbleL.low(l);
      r -= this.rumbleR.low(r);
      const mid = 0.5 * (l + r);
      let side = 0.5 * (l - r);
      side -= this.sideCut.low(side);
      l = (mid + side) * this.governorGain;
      r = (mid - side) * this.governorGain;
      if (!(l > -40 && l < 40)) l = 0;
      if (!(r > -40 && r < 40)) r = 0;
      sumL[i] = l;
      sumR[i] = r;
    }
    // Peaks hide between samples. Interpolating the halfway points finds them before the converter does.
    for (const [x, peek] of [
      [sumL, this.peekL],
      [sumR, this.peekR],
    ]) {
      peek.copyWithin(0, STEP);
      peek.set(x, 5);
      for (let i = 5; i < STEP + 5; i++) {
        const between = 0.6112 * (peek[i - 3] + peek[i - 2]) - 0.1464 * (peek[i - 4] + peek[i - 1]) + 0.0352 * (peek[i - 5] + peek[i]);
        const p = Math.max(Math.abs(peek[i]), Math.abs(between));
        if (p > peak) peak = p;
      }
    }
    const slot = this.stepIndex % needs.length;
    needs[slot] = peak > CEILING ? CEILING / peak : 1;
    let need = 1;
    for (let i = 0; i < needs.length; i++) if (needs[i] < need) need = needs[i];
    // Fast back for single peaks, slower when it works hard, so it never pumps.
    const back = this.limit < 0.7 ? 0.006 : 0.012;
    this.limit = need < this.limit ? need : this.limit + (need - this.limit) * back;
    smooth[this.stepIndex % smooth.length] = this.limit;
    let mean = 0;
    for (let i = 0; i < smooth.length; i++) mean += smooth[i];
    mean /= smooth.length;
    this.stepIndex++;
    const from = this.limitGain;
    const dl = (mean - from) / STEP;
    const mute = this.muted ? 0 : 1;
    let k = 0;
    let pos = this.delayPos;
    for (let i = 0; i < STEP; i++) {
      const gain = (from + dl * (i + 1)) * this.muteGain;
      this.muteGain += (mute - this.muteGain) * 0.0009;
      const l = delayL[pos] * gain;
      const r = delayR[pos] * gain;
      delayL[pos] = sumL[i];
      delayR[pos] = sumR[i];
      pos = pos + 1 === LOOKAHEAD ? 0 : pos + 1;
      outL[at + i] = l;
      outR[at + i] = r;
      const wl = this.kL.tick(l);
      const wr = this.kR.tick(r);
      k += wl * wl + wr * wr;
    }
    this.delayPos = pos;
    this.limitGain = mean;
    this.kPower += k;
  }

  /** Measures loudness and leans on the fader when it stays high for seconds. */
  private govern(sps: number): void {
    this.kCount++;
    if (this.kCount < Math.round(sps / 10)) return;
    this.kBlocks[this.kIndex] = this.kPower / (this.kCount * STEP);
    this.kIndex = (this.kIndex + 1) % this.kBlocks.length;
    this.kPower = 0;
    this.kCount = 0;
    let short = 0;
    let moment = 0;
    for (let i = 0; i < this.kBlocks.length; i++) {
      const v = this.kBlocks[(this.kIndex - 1 - i + 2 * this.kBlocks.length) % this.kBlocks.length];
      short += v;
      if (i < 4) moment += v;
    }
    this.shortTerm = toLufs(short / this.kBlocks.length);
    this.momentary = toLufs(moment / 4);
    const open = this.shortTerm - this.governor;
    const aim = clamp(COMFORT - open, -7, 0);
    this.governor += (aim - this.governor) * (aim < this.governor ? 0.07 : 0.025);
  }
}
