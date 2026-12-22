import type { SpaceKernel } from '../params';
import { Fft } from './fft';

/**
 * Convolution with the long echoes of the summit and the valley.
 *
 * A native ConvolverNode costs about one percent of a core per second of stereo response. Air swallows everything
 * above 8 kHz on the way to a cliff and back anyway, so this runs at a third of the sample rate, shares one transform
 * between two sends and two ears, spreads the multiplications over the block, and skips bins that hold nothing.
 */
export const SPACE_DIVIDER = 3;
export const SPACE_BLOCK = 1024;
export const SPACE_BINS = SPACE_BLOCK + 1;
/** Samples at the low rate between sound in and echo out. The kernels start this much later than the sound. */
export const SPACE_LATENCY = 2 * SPACE_BLOCK;

const TAPS = 30;
const QUANTA = (SPACE_BLOCK * SPACE_DIVIDER) / 128;

function lowPass(): Float64Array {
  const h = new Float64Array(TAPS);
  let sum = 0;
  for (let i = 0; i < TAPS; i++) {
    const t = i - (TAPS - 1) / 2;
    const cut = 0.142;
    const w = 0.42 + 0.5 * Math.cos((2 * Math.PI * t) / TAPS) + 0.08 * Math.cos((4 * Math.PI * t) / TAPS);
    h[i] = (Math.sin(2 * Math.PI * cut * t) / (Math.PI * t)) * w;
    sum += h[i];
  }
  for (let i = 0; i < TAPS; i++) h[i] = h[i] / sum;
  return h;
}

/** Cuts a response at the low rate into transformed partitions. */
export function makeKernel(left: Float32Array, right: Float32Array): SpaceKernel {
  const partitions = Math.ceil(left.length / SPACE_BLOCK);
  const fft = new Fft(2 * SPACE_BLOCK);
  const re = new Float32Array(partitions * 2 * SPACE_BINS);
  const im = new Float32Array(partitions * 2 * SPACE_BINS);
  const a = new Float64Array(2 * SPACE_BLOCK);
  const b = new Float64Array(2 * SPACE_BLOCK);
  for (let p = 0; p < partitions; p++) {
    [left, right].forEach((ir, ch) => {
      a.fill(0);
      b.fill(0);
      a.set(ir.subarray(p * SPACE_BLOCK, (p + 1) * SPACE_BLOCK));
      fft.forward(a, b);
      const at = (p * 2 + ch) * SPACE_BINS;
      for (let k = 0; k < SPACE_BINS; k++) {
        re[at + k] = a[k];
        im[at + k] = b[k];
      }
    });
  }
  return { partitions, re, im };
}

const silent = (x: Float32Array | undefined): boolean => {
  if (x) for (let i = 0; i < 128; i++) if (Math.abs(x[i]) > 1e-7) return false;
  return true;
};

/** One place: its kernel and the recent past of what was sent into it. */
class Room {
  readonly slots: number;
  readonly xr: Float32Array;
  readonly xi: Float32Array;
  readonly live: Uint8Array;
  /** Bins worth multiplying per partition: late echoes are dark. */
  readonly bins: Uint16Array;
  constructor(readonly kernel: SpaceKernel) {
    this.slots = kernel.partitions;
    this.xr = new Float32Array(this.slots * SPACE_BINS);
    this.xi = new Float32Array(this.slots * SPACE_BINS);
    this.live = new Uint8Array(this.slots);
    this.bins = new Uint16Array(this.slots);
    let peak = 0;
    for (let i = 0; i < kernel.re.length; i++) peak = Math.max(peak, kernel.re[i] ** 2 + kernel.im[i] ** 2);
    for (let p = 0; p < this.slots; p++) {
      let last = 0;
      for (let ch = 0; ch < 2; ch++) {
        const at = (p * 2 + ch) * SPACE_BINS;
        for (let k = last; k < SPACE_BINS; k++) if (kernel.re[at + k] ** 2 + kernel.im[at + k] ** 2 > peak * 2e-6) last = k;
      }
      this.bins[p] = Math.min(last + 1, SPACE_BINS);
    }
  }
}

export class Space {
  private readonly fft = new Fft(2 * SPACE_BLOCK);
  private readonly filter = lowPass();
  private rooms: Room[] = [];
  private readonly history = [new Float64Array(2 * TAPS), new Float64Array(2 * TAPS)];
  private historyPos = 0;
  private phase = 0;
  private readonly fresh = [new Float64Array(SPACE_BLOCK), new Float64Array(SPACE_BLOCK)];
  private readonly past = [new Float64Array(SPACE_BLOCK), new Float64Array(SPACE_BLOCK)];
  private fill = 0;
  private quantum = 0;
  private newest = 0;
  /** Quanta since the last sound, and how many of them the longest room remembers. */
  private silence = 0;
  private memory = 0;
  private readonly sum = [0, 1, 2, 3].map(() => new Float64Array(SPACE_BINS));
  private readonly re = new Float64Array(2 * SPACE_BLOCK);
  private readonly im = new Float64Array(2 * SPACE_BLOCK);
  private readonly ready = [new Float64Array(SPACE_BLOCK), new Float64Array(SPACE_BLOCK)];
  private readonly play = [new Float64Array(SPACE_BLOCK), new Float64Array(SPACE_BLOCK)];
  private read = 0;
  private readonly tail = [new Float64Array(2 * TAPS), new Float64Array(2 * TAPS)];
  private tailPos = 0;

  load(summit: SpaceKernel, valley: SpaceKernel): void {
    this.rooms = [new Room(summit), new Room(valley)];
    this.newest = 0;
    this.memory = (Math.max(summit.partitions, valley.partitions) + 4) * QUANTA;
    this.silence = this.memory;
  }

  /** n is one render quantum of 128 samples. */
  process(summit: Float32Array | undefined, valley: Float32Array | undefined, outL: Float32Array, outR: Float32Array): void {
    if (this.rooms.length === 0) return;
    // Long after the last sound went in there is nothing left to compute.
    this.silence = silent(summit) && silent(valley) ? this.silence + 1 : 0;
    if (this.silence > this.memory) return;
    this.takeIn(summit, valley);
    // Spread the block's work: transform, multiply in even shares, transform back.
    const q = this.quantum;
    if (q === 0) this.analyse();
    else if (q <= QUANTA - 3) this.multiply(q - 1, QUANTA - 3);
    else if (q === QUANTA - 2) this.synthesise();
    this.quantum = (q + 1) % QUANTA;
    this.giveOut(outL, outR);
  }

  private takeIn(summit: Float32Array | undefined, valley: Float32Array | undefined): void {
    const { filter, history, fresh } = this;
    const [ha, hb] = history as [Float64Array, Float64Array];
    let { historyPos: pos, phase, fill } = this;
    for (let i = 0; i < 128; i++) {
      const a = summit ? summit[i] : 0;
      const b = valley ? valley[i] : 0;
      ha[pos] = ha[pos + TAPS] = a;
      hb[pos] = hb[pos + TAPS] = b;
      pos = pos + 1 === TAPS ? 0 : pos + 1;
      if (++phase === SPACE_DIVIDER) {
        phase = 0;
        let x = 0;
        let y = 0;
        for (let t = 0; t < TAPS; t++) {
          const h = filter[t];
          x += h * ha[pos + t];
          y += h * hb[pos + t];
        }
        // The block boundary and the quantum counter line up, so this never runs past the end.
        fresh[0][fill] = x;
        fresh[1][fill] = y;
        fill = fill + 1 === SPACE_BLOCK ? 0 : fill + 1;
        if (fill === 0) this.flip();
      }
    }
    this.historyPos = pos;
    this.phase = phase;
    this.fill = fill;
  }

  private readonly block = [new Float64Array(SPACE_BLOCK), new Float64Array(SPACE_BLOCK)];
  /** A block is complete: freeze the input, start playing the finished output. */
  private flip(): void {
    for (let ch = 0; ch < 2; ch++) {
      this.past[ch].set(this.block[ch]);
      this.block[ch].set(this.fresh[ch]);
      this.play[ch].set(this.ready[ch]);
    }
    this.read = 0;
  }

  private analyse(): void {
    const { re, im, past, block, rooms, fft } = this;
    re.set(past[0], 0);
    re.set(block[0], SPACE_BLOCK);
    im.set(past[1], 0);
    im.set(block[1], SPACE_BLOCK);
    let energyA = 0;
    let energyB = 0;
    for (let i = 0; i < re.length; i++) {
      energyA += re[i] * re[i];
      energyB += im[i] * im[i];
    }
    fft.forward(re, im);
    // Two real signals went in as one complex signal: pull their spectra apart.
    const [a, b] = rooms as [Room, Room];
    const size = 2 * SPACE_BLOCK;
    this.newest++;
    const atA = (this.newest % a.slots) * SPACE_BINS;
    const atB = (this.newest % b.slots) * SPACE_BINS;
    a.live[this.newest % a.slots] = energyA > 1e-11 ? 1 : 0;
    b.live[this.newest % b.slots] = energyB > 1e-11 ? 1 : 0;
    for (let k = 0; k < SPACE_BINS; k++) {
      const j = (size - k) & (size - 1);
      a.xr[atA + k] = 0.5 * (re[k] + re[j]);
      a.xi[atA + k] = 0.5 * (im[k] - im[j]);
      b.xr[atB + k] = 0.5 * (im[k] + im[j]);
      b.xi[atB + k] = 0.5 * (re[j] - re[k]);
    }
    for (const s of this.sum) s.fill(0);
  }

  private multiply(part: number, parts: number): void {
    const [lr, li, rr, ri] = this.sum as [Float64Array, Float64Array, Float64Array, Float64Array];
    for (const room of this.rooms) {
      const { slots, kernel, xr, xi, live, bins } = room;
      const from = Math.floor((slots * part) / parts);
      const to = Math.floor((slots * (part + 1)) / parts);
      for (let p = from; p < to; p++) {
        const slot = (((this.newest - p) % slots) + slots) % slots;
        if (!live[slot]) continue;
        const x = slot * SPACE_BINS;
        const hl = p * 2 * SPACE_BINS;
        const hr = hl + SPACE_BINS;
        const { re, im } = kernel;
        const n = bins[p];
        for (let k = 0; k < n; k++) {
          const a = xr[x + k];
          const b = xi[x + k];
          const c = re[hl + k];
          const d = im[hl + k];
          const e = re[hr + k];
          const f = im[hr + k];
          lr[k] = lr[k] + a * c - b * d;
          li[k] = li[k] + a * d + b * c;
          rr[k] = rr[k] + a * e - b * f;
          ri[k] = ri[k] + a * f + b * e;
        }
      }
    }
  }

  private synthesise(): void {
    const { re, im, fft, ready } = this;
    const [lr, li, rr, ri] = this.sum as [Float64Array, Float64Array, Float64Array, Float64Array];
    const size = 2 * SPACE_BLOCK;
    // Left and right ride back together as the real and imaginary part.
    for (let k = 0; k < SPACE_BINS; k++) {
      re[k] = lr[k] - ri[k];
      im[k] = li[k] + rr[k];
      if (k > 0 && k < SPACE_BLOCK) {
        re[size - k] = lr[k] + ri[k];
        im[size - k] = rr[k] - li[k];
      }
    }
    fft.inverse(re, im);
    const n = 1 / size;
    for (let i = 0; i < SPACE_BLOCK; i++) {
      ready[0][i] = re[SPACE_BLOCK + i] * n;
      ready[1][i] = im[SPACE_BLOCK + i] * n;
    }
  }

  private step = 0;
  private giveOut(outL: Float32Array, outR: Float32Array): void {
    const { filter, tail, play } = this;
    const [ta, tb] = tail as [Float64Array, Float64Array];
    const legs = TAPS / SPACE_DIVIDER;
    let { tailPos: pos, read, step } = this;
    for (let i = 0; i < 128; i++) {
      if (step === 0) {
        ta[pos] = ta[pos + legs] = play[0][read];
        tb[pos] = tb[pos + legs] = play[1][read];
        read = read + 1 < SPACE_BLOCK ? read + 1 : read;
        pos = pos + 1 === legs ? 0 : pos + 1;
      }
      let l = 0;
      let r = 0;
      for (let t = 0; t < legs; t++) {
        const h = filter[(legs - 1 - t) * SPACE_DIVIDER + step];
        l += h * ta[pos + t];
        r += h * tb[pos + t];
      }
      outL[i] = l * SPACE_DIVIDER;
      outR[i] = r * SPACE_DIVIDER;
      step = step + 1 === SPACE_DIVIDER ? 0 : step + 1;
    }
    this.tailPos = pos;
    this.read = read;
    this.step = step;
  }

  reset(): void {
    for (const r of this.rooms) r.live.fill(0);
    for (const a of [...this.ready, ...this.play, ...this.sum, ...this.fresh, ...this.past, ...this.block]) a.fill(0);
  }
}
