import { SPACE_DIVIDER, SPACE_LATENCY, makeKernel } from '../dsp/space';
import { Noise, Svf, smoothstep } from '../dsp/util';
import type { SpaceKernel } from '../params';
import { RATE } from './clip';

/** A surface that sends the sound back. */
interface Echo {
  /** Seconds until it arrives, level in dB, seconds it is smeared over. */
  at: number;
  level: number;
  smear: number;
  /** -1 left .. 1 right. */
  pan: number;
}
interface RoomShape {
  seconds: number;
  echoes: Echo[];
  /** Diffuse tail: level in dB, seconds to build up, and seconds to fall by 60 dB per band. */
  tail: { level: number; rise: number; t60: number[] };
  /** Extra loss per second of travel in dB for each band: air, grass and snow eat the treble first. */
  loss: number[];
  bands: number[];
}

/**
 * Paints an impulse response from the geometry of a place. Each echo is a sharp glint off the flat parts of a cliff
 * followed by a burst of scattered sound from its ledges. Everything is painted per octave band, so each band can lose
 * energy at its own pace on the way.
 */
function paintRoom(shape: RoomShape, rate: number, seed: number): [Float32Array, Float32Array] {
  const n = Math.round(shape.seconds * rate);
  const noise = new Noise(seed);
  const out: [Float32Array, Float32Array] = [new Float32Array(n), new Float32Array(n)];
  for (const [ear, sign] of [
    [0, -1],
    [1, 1],
  ]) {
    // One excitation for all bands keeps the glints in phase, so a crack comes back as a crack.
    const spray = new Float32Array(n);
    const glint = new Float32Array(n);
    for (const e of shape.echoes) {
      const g = 10 ** (e.level / 20) * (1 + 0.45 * sign * e.pan);
      const start = Math.round((e.at + 0.00025 * sign * -e.pan) * rate);
      const density = 24 / Math.sqrt(e.smear * rate);
      for (let i = Math.max(start, 0); i < Math.min(n, start + e.smear * 6 * rate); i++) {
        const t = (i - start) / rate;
        const env = Math.min(t / 0.004, 1) * Math.exp(-t / e.smear);
        spray[i] += noise.next() * env * g * density * 0.2;
      }
      for (let k = 0; k < 5; k++) {
        const i = start + Math.round(noise.uni() ** 2 * 0.028 * rate);
        if (i >= 0 && i < n) glint[i] += g * (k === 0 ? 1 : 0.55 * noise.next());
      }
    }
    shape.bands.forEach((f, b) => {
      const svf = new Svf(rate);
      svf.set(f, 0.95);
      const far = shape.loss[b];
      const k = Math.exp(-6.9078 / (shape.tail.t60[b] * rate));
      const level = 10 ** (shape.tail.level / 20);
      let tail = level;
      for (let i = 0; i < n; i++) {
        const t = i / rate;
        tail *= k;
        const x = (spray[i] + glint[i]) * 10 ** ((-far * t) / 20) + noise.next() * tail * smoothstep(0, shape.tail.rise, t);
        out[ear][i] += svf.band(x);
      }
    });
    for (let i = 0; i < n; i++) out[ear][i] *= 1 - smoothstep(shape.seconds * 0.85, shape.seconds, i / rate);
  }
  // Same energy for every place: how much of it we hear is decided by the sends.
  let energy = 0;
  for (const ch of out) for (const v of ch) energy += v * v;
  const g = Math.SQRT2 / Math.sqrt(energy);
  for (const ch of out) for (let i = 0; i < n; i++) ch[i] *= g;
  return out;
}

const LOW_BANDS = [90, 180, 360, 720, 1440, 2880, 5400];

/**
 * The U of the Lauterbrunnen valley: walls 300 m high and barely a kilometre apart. The near wall answers first, the
 * far wall a second later, then they pass the sound back and forth while the air takes its treble.
 */
const VALLEY: RoomShape = {
  seconds: 5.6,
  echoes: [
    { at: 0.24, level: -14, smear: 0.03, pan: 0.5 },
    { at: 0.58, level: -5, smear: 0.055, pan: 0.85 },
    { at: 0.93, level: -12, smear: 0.07, pan: 0.3 },
    { at: 1.46, level: -6.5, smear: 0.085, pan: -0.85 },
    { at: 2.05, level: -11, smear: 0.13, pan: 0.6 },
    { at: 2.52, level: -14, smear: 0.15, pan: -0.5 },
    { at: 2.94, level: -13.5, smear: 0.17, pan: 0.7 },
    { at: 3.52, level: -17, smear: 0.2, pan: -0.7 },
    { at: 4.4, level: -20, smear: 0.26, pan: 0.4 },
  ],
  tail: { level: -37, rise: 0.8, t60: [5.6, 6, 5.4, 4.4, 3.2, 2, 1.1] },
  loss: [0.6, 0.8, 1.4, 2.6, 5, 10, 21],
  bands: LOW_BANDS,
};

/** Four thousand metres up there is almost nothing to answer: a few faint, blurred returns from other mountains. */
const SUMMIT: RoomShape = {
  seconds: 4.2,
  echoes: [
    { at: 0.36, level: -11, smear: 0.06, pan: -0.5 },
    { at: 1.18, level: -9, smear: 0.2, pan: 0.7 },
    { at: 2.02, level: -12, smear: 0.3, pan: -0.8 },
    { at: 3.05, level: -16, smear: 0.4, pan: 0.3 },
  ],
  tail: { level: -46, rise: 1, t60: [4, 4.2, 3.6, 2.8, 2, 1.2, 0.7] },
  loss: [0.8, 1.2, 2.4, 5, 9, 16, 28],
  bands: LOW_BANDS,
};

/** Rock at arm's length: a dense flurry within fifty milliseconds, gone after a quarter of a second. */
const ROCK: RoomShape = {
  seconds: 0.36,
  echoes: [
    { at: 0.0065, level: -3, smear: 0.004, pan: 0.2 },
    { at: 0.0118, level: -4.5, smear: 0.006, pan: -0.5 },
    { at: 0.0193, level: -5, smear: 0.009, pan: 0.7 },
    { at: 0.031, level: -7, smear: 0.014, pan: -0.7 },
    { at: 0.052, level: -10, smear: 0.022, pan: 0.4 },
    { at: 0.088, level: -14, smear: 0.034, pan: -0.3 },
    { at: 0.136, level: -18, smear: 0.045, pan: 0.5 },
  ],
  tail: { level: -44, rise: 0.05, t60: [0.42, 0.44, 0.42, 0.38, 0.33, 0.27, 0.2, 0.13] },
  loss: [2, 2, 4, 8, 12, 18, 30, 60],
  bands: [100, 200, 400, 800, 1600, 3200, 6400, 12000],
};

export interface Rooms {
  summit: SpaceKernel;
  valley: SpaceKernel;
  /** Full rate stereo response for a native ConvolverNode. */
  rock: Float32Array[];
}

export function paintRooms(): Rooms {
  const low = RATE / SPACE_DIVIDER;
  // The convolver itself is late by SPACE_LATENCY, so that much of the silence before the first echo is cut off.
  const kernel = (shape: RoomShape, seed: number): SpaceKernel => {
    const [l, r] = paintRoom(shape, low, seed);
    return makeKernel(l.subarray(SPACE_LATENCY), r.subarray(SPACE_LATENCY));
  };
  return { summit: kernel(SUMMIT, 901), valley: kernel(VALLEY, 907), rock: paintRoom(ROCK, RATE, 911) };
}
