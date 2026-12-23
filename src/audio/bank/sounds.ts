import { TAU, clamp, smoothstep } from '../dsp/util';
import { Clip, RATE, type Mode } from './clip';

/**
 * Every one-shot of the game, painted from noise, sines and struck modes. They are rendered once at start-up in a
 * worker (see worker.ts), so they can afford hundreds of partials and grains.
 */
export const SOUNDS = {
  // ---- Action camera -------------------------------------------------------------------------------------------
  /** A piezo buzzer in a plastic housing. */
  beep: () => buzzer(0.085),
  beepGo: () => buzzer(0.4),
  click: () => {
    const c = new Clip(0.09, 1, 12);
    for (const [at, g, f] of [
      [0.002, 1, 2300],
      [0.016, 0.55, 3100],
    ]) {
      c.burst({ at, gain: g, f, q: 1.4, attack: 0.0004, decay: 0.0022 });
      c.tone({ at, gain: 0.35 * g, f: f * 0.55, decay: 0.004 });
    }
    return c.done();
  },

  // ---- Rings and jet ----------------------------------------------------------------------------------------------
  /** A glass bell with a bright edge. The game plays it higher with every ring in a row. */
  chime: () => {
    const c = new Clip(1.3, 2, 91);
    c.strike([[660, 0.95, 0.5], [1320, 0.6, 0.34], [1983, 0.2, 0.2], [3310, 0.1, 0.12]], { gain: 0.8 });
    c.strike([[990, 0.45, 0.4], [1980, 0.25, 0.2]], { at: 0.06, gain: 0.7, pan: 0.2 });
    c.burst({ gain: 0.25, f: 5200, to: 2600, glide: 0.08, q: 0.9, attack: 0.001, decay: 0.03, wide: true });
    return c.done(0.3);
  },
  /** Compressed air throws paper out of a gate. */
  popper: () => {
    const c = new Clip(0.7, 2, 93);
    c.tone({ gain: 0.9, f: 150, to: 58, glide: 0.04, attack: 0.002, decay: 0.07, punch: 2 });
    c.burst({ gain: 1.2, f: 1500, to: 500, glide: 0.08, q: 0.6, attack: 0.001, decay: 0.05, wide: true });
    c.grains({ from: 0.05, to: 0.55, count: 160, lo: 2500, hi: 7500, gain: 0.2, shape: (x) => Math.exp(-3 * x) });
    return c.done(0.2);
  },
  /** Fuel meets the igniter: a thump, then the flame catches and the shaft runs up. */
  ignite: () => {
    const c = new Clip(1.4, 2, 94);
    c.tone({ gain: 1.1, f: 120, to: 42, glide: 0.07, attack: 0.004, decay: 0.14, punch: 3 });
    c.burst({ kind: 'low', gain: 2.4, f: 380, to: 900, glide: 0.25, q: 0.7, attack: 0.02, hold: 0.12, decay: 0.2, wide: true });
    c.tone({ gain: 0.16, f: 900, to: 2900, glide: 0.4, attack: 0.1, decay: 0.45 });
    c.tone({ gain: 0.09, f: 1350, to: 4350, glide: 0.4, attack: 0.1, decay: 0.4, pan: 0.3 });
    return c.done(0.3);
  },
  /** The tank is dry: the flame coughs and the shaft runs down. */
  flameout: () => {
    const c = new Clip(1.6, 2, 95);
    for (const [at, gain] of [[0, 1], [0.13, 0.75], [0.31, 0.5]]) {
      c.tone({ at, gain: 0.9 * gain, f: 95, to: 50, glide: 0.05, attack: 0.003, decay: 0.05, punch: 3 });
      c.burst({ at, gain: 1.1 * gain, f: 700, to: 300, glide: 0.06, q: 0.7, attack: 0.002, decay: 0.05, wide: true });
    }
    c.tone({ gain: 0.14, f: 2700, to: 500, glide: 0.6, attack: 0.02, decay: 0.5 });
    return c.done(0.3);
  },
  /** One breath of the jet, long enough to melt into the next. */
  jet: () => {
    const c = new Clip(1.5, 2, 92);
    c.burst({ kind: 'low', gain: 2.2, f: 620, to: 480, glide: 0.8, q: 0.7, attack: 0.16, hold: 0.45, decay: 0.28, wide: true });
    c.burst({ gain: 0.7, f: 1700, to: 1300, glide: 0.8, q: 0.5, attack: 0.18, hold: 0.42, decay: 0.24, wide: true });
    c.tone({ gain: 0.5, f: 72, to: 61, glide: 0.7, attack: 0.12, decay: 0.5 });
    c.tone({ gain: 0.05, f: 2900, to: 2860, glide: 0.7, attack: 0.2, decay: 0.4 });
    return c.done(0.3);
  },

  // ---- Exit point ----------------------------------------------------------------------------------------------
  step0: () => crunch(0.42, 21, 1),
  step1: () => crunch(0.4, 22, 0.85),
  step2: () => crunch(0.45, 23, 0.95),
  /** Both boots drive off the edge: grit tears loose under the soles, then stones tumble after. */
  push: () => {
    const c = new Clip(2.4, 2, 31);
    c.tone({ gain: 1.1, f: 96, to: 52, glide: 0.05, attack: 0.004, decay: 0.055 });
    c.tone({ at: 0.03, gain: 0.8, f: 170, to: 120, decay: 0.022 });
    c.burst({ gain: 1.1, f: 420, q: 0.7, attack: 0.004, decay: 0.045, wide: true });
    c.grains({ from: 0, to: 0.2, count: 420, lo: 650, hi: 5200, gain: 0.55, shape: (x) => Math.exp(-3 * x) * Math.min(x * 14, 1) });
    // The scrape: grains that come in stick-slip bunches.
    for (let i = 0; i < 9; i++) {
      const at = 0.045 + i * 0.013 + c.pick(0, 0.007);
      c.burst({ at, gain: 0.7 * Math.exp(-i * 0.24), pan: c.pick(-0.3, 0.3), f: c.pick(900, 2600), q: 1.2, attack: 0.001, decay: 0.006 });
    }
    // Cloth cracks open as the arms spread.
    c.burst({ at: 0.13, gain: 0.35, f: 900, to: 2100, glide: 0.12, q: 0.8, attack: 0.05, decay: 0.07, wide: true });
    let at = 0.33;
    let strength = 0.42;
    while (at < 2.1) {
      const pan = c.pick(-0.6, 0.6);
      const f = c.pick(900, 3200);
      c.strike([[f, 0.03, 1], [f * 1.7, 0.02, 0.6], [f * 2.63, 0.014, 0.4]], { at, gain: strength * c.pick(0.4, 1), pan });
      c.burst({ at, gain: strength * 0.4, pan, f: f * 0.8, q: 0.8, decay: 0.004 });
      at += c.pick(0.03, 0.16) * (1 + at * 0.5);
      strength *= 0.88;
    }
    return c.done(0.2);
  },

  // ---- Suit and parachute --------------------------------------------------------------------------------------
  /** Air rams into the cells and the suit goes stiff: a push in the chest, then three seams snapping tight. */
  inflate: () => {
    const c = new Clip(1.1, 2, 41);
    c.tone({ gain: 0.8, f: 104, to: 46, glide: 0.07, attack: 0.007, decay: 0.12, punch: 3.5 });
    c.tone({ gain: 0.6, f: 210, to: 118, glide: 0.04, attack: 0.004, decay: 0.055, punch: 2 });
    c.burst({ kind: 'low', gain: 2.6, f: 1500, to: 260, glide: 0.16, q: 0.8, attack: 0.009, decay: 0.075, wide: true });
    for (const [at, pan] of [
      [0.016, -0.6],
      [0.027, 0.65],
      [0.043, 0.05],
    ]) {
      c.burst({ at, pan, gain: 1.7, f: c.pick(1300, 2300), q: 0.6, attack: 0.0003, decay: 0.007 });
      c.burst({ at, pan, gain: 1.4, f: c.pick(420, 640), q: 0.8, attack: 0.0006, decay: 0.017 });
    }
    c.strike([[138, 0.32, 0.4], [187, 0.26, 0.3], [262, 0.2, 0.2], [391, 0.14, 0.12]], { at: 0.02 });
    // The stiff cloth settles.
    c.burst({ at: 0.09, gain: 0.16, f: 1900, q: 0.6, attack: 0.03, decay: 0.12, wide: true });
    return c.done(0.2);
  },
  /** A hand pulls the pilot chute out of its pocket and throws it into the wind. */
  pilotChute: () => {
    const c = new Clip(0.8, 2, 51);
    c.burst({ gain: 0.5, pan: 0.45, f: 700, to: 2400, glide: 0.1, q: 0.8, attack: 0.03, hold: 0.03, decay: 0.03 });
    c.burst({ at: 0.11, gain: 0.8, pan: 0.6, f: 2100, to: 620, glide: 0.13, q: 0.9, attack: 0.02, decay: 0.055 });
    let at = 0.17;
    for (let i = 0; i < 9; i++) {
      c.burst({ at, gain: 0.32 + 0.05 * i, pan: 0.3 - 0.03 * i, f: c.pick(800, 1900), q: 0.8, attack: 0.001, decay: 0.006 });
      at += c.pick(0.014, 0.026);
    }
    c.burst({ at: 0.37, gain: 1.3, f: 620, q: 0.7, attack: 0.001, decay: 0.013, wide: true });
    c.tone({ at: 0.37, gain: 0.8, f: 165, to: 105, decay: 0.03 });
    c.burst({ at: 0.39, gain: 0.3, f: 1500, q: 0.6, attack: 0.01, decay: 0.09, wide: true });
    return c.done(0.05);
  },
  /** Lines rip out of their rubber bands, left, right, left, faster and faster. */
  lines: () => {
    const c = new Clip(0.75, 2, 53);
    let at = 0.004;
    for (let i = 0; i < 19; i++) {
      const pan = (i % 2 ? 0.55 : -0.55) + c.pick(-0.1, 0.1);
      const g = 0.5 + 0.5 * (i / 19);
      c.burst({ at, gain: g, pan, f: c.pick(1500, 3300), q: 1, attack: 0.0004, decay: 0.0028 });
      c.tone({ at, gain: 0.55 * g, pan, f: c.pick(210, 290), to: 150, decay: 0.011 });
      at += 0.043 * 0.945 ** i * c.pick(0.8, 1.2);
    }
    c.burst({ gain: 0.32, f: 1500, to: 4200, glide: 0.55, q: 1.1, attack: 0.3, hold: 0.16, decay: 0.04, wide: true });
    return c.done(0.05);
  },
  /** Line stretch: the harness bites. */
  stretch: () => {
    const c = new Clip(0.9, 2, 57);
    c.tone({ gain: 0.62, f: 98, to: 55, glide: 0.04, attack: 0.002, decay: 0.075, punch: 3.5 });
    c.burst({ gain: 2.6, f: 560, q: 0.7, attack: 0.0005, decay: 0.016, wide: true });
    c.burst({ at: 0.006, gain: 1.7, f: 2300, q: 0.6, attack: 0.0003, decay: 0.006 });
    c.strike([[2140, 0.11, 0.16], [3480, 0.08, 0.13], [5230, 0.06, 0.09]], { at: 0.004, pan: -0.4 });
    c.strike([[2390, 0.1, 0.09], [3910, 0.07, 0.07]], { at: 0.013, pan: 0.45 });
    rub(c, 0.05, 0.3, 190, 90, 0.26, 0);
    return c.done(0.1);
  },
  crack0: () => canopyCrack(61),
  crack1: () => canopyCrack(62),

  // ---- Ground --------------------------------------------------------------------------------------------------
  /** Two boots into deep grass. */
  land: () => {
    const c = new Clip(1, 2, 71);
    for (const [at, pan, g] of [
      [0, -0.25, 1],
      [0.062, 0.25, 0.8],
    ]) {
      c.tone({ at, pan, gain: 0.75 * g, f: 122, to: 62, glide: 0.03, attack: 0.003, decay: 0.045, punch: 3 });
      c.burst({ kind: 'low', at, pan, gain: 2 * g, f: 620, q: 0.7, attack: 0.002, decay: 0.024 });
      c.grains({ from: at, to: at + 0.16, count: 150, lo: 1700, hi: 6800, gain: 0.17 * g, pan, ring: [0.0004, 0.0016], shape: (x) => Math.exp(-3.4 * x) });
      c.burst({ at, pan, gain: 0.55 * g, f: 3000, q: 0.5, attack: 0.004, decay: 0.05 });
    }
    return c.done(0.1);
  },
  /** The meadow is soaked. */
  splash: () => {
    const c = new Clip(0.7, 2, 72);
    for (const [at, pan] of [
      [0, -0.3],
      [0.06, 0.3],
    ]) {
      c.burst({ at, pan, gain: 1, f: 900, to: 2300, glide: 0.09, q: 0.8, attack: 0.005, decay: 0.035 });
      c.grains({ from: at + 0.02, to: at + 0.42, count: 90, lo: 700, hi: 3400, gain: 0.34, pan, spread: 0.7, ring: [0.0015, 0.007], shape: (x) => Math.exp(-3 * x) });
    }
    return c.done(0.1);
  },
  swish0: () => grassStep(73),
  swish1: () => grassStep(74),
  swish2: () => grassStep(75),
  /** Buckles and carabiners. */
  jingle: () => {
    const c = new Clip(0.8, 2, 77);
    for (let i = 0; i < 11; i++) {
      const f = c.pick(2700, 6900);
      c.strike([[f, 0.09, 1], [f * 1.62, 0.06, 0.6], [f * 2.41, 0.04, 0.3]], { at: 0.42 * c.noise.uni() ** 1.5, gain: c.pick(0.15, 0.6), pan: c.pick(-0.7, 0.7) });
    }
    return c.filter('low', 7500, 0.6).done(0.1);
  },
  /** Thirty square metres of nylon sink into the meadow behind you. */
  collapse: () => {
    const c = new Clip(3.8, 2, 79);
    c.burst({ gain: 0.7, f: 1500, to: 700, glide: 2.4, q: 0.45, attack: 0.35, hold: 0.7, decay: 0.55, wide: true });
    let at = 0.02;
    while (at < 2.9) {
      const g = Math.exp(-((at - 0.9) ** 2) / 1.1);
      c.burst({ at, gain: 0.75 * g * c.pick(0.3, 1), pan: c.pick(-0.8, 0.8), f: c.pick(600, 2300), q: 0.8, attack: 0.003, decay: c.pick(0.008, 0.03) });
      at += c.pick(0.015, 0.075) * (1 + 0.5 * at);
    }
    c.burst({ kind: 'low', at: 1.05, gain: 0.9, f: 260, q: 0.7, attack: 0.07, decay: 0.13, wide: true });
    return c.shape((t) => 1 - smoothstep(2.5, 3.8, t)).done(0.3);
  },
  /** The end of the flight, heard from inside the helmet: no treble, all body. */
  crash: () => {
    const c = new Clip(2.2, 2, 81);
    for (const [at, g, pan] of [
      [0, 1, 0],
      [0.17, 0.5, 0.35],
      [0.43, 0.27, -0.3],
      [0.71, 0.12, 0.1],
    ]) {
      c.tone({ at, pan: pan * 0.4, gain: 1.05 * g, f: 132, to: 40, glide: 0.035, attack: 0.001, decay: 0.12, punch: 4 });
      c.burst({ kind: 'low', at, pan, gain: 3.4 * g, f: 760, to: 190, glide: 0.09, q: 0.8, attack: 0.0008, decay: 0.05, wide: true });
      c.strike([[214, 0.11, 0.9], [337, 0.09, 0.85], [521, 0.07, 0.7], [786, 0.05, 0.5], [1170, 0.035, 0.35]], { at: at + 0.002, gain: g, pan });
      c.burst({ at, pan, gain: 0.8 * g, f: 1500, q: 0.6, attack: 0.0004, decay: 0.008 });
    }
    c.grains({ from: 0.02, to: 1.5, count: 520, lo: 260, hi: 1900, gain: 0.16, ring: [0.0006, 0.005], shape: (x) => Math.exp(-4.2 * x) });
    return c.saturate(1.5).filter('low', (t) => 3200 * Math.exp(-t * 2.6) + 420, 0.7).done(0.4);
  },
  /** Ears after a blow: a few beating high tones over a dull pressure. */
  ringing: () => {
    const c = new Clip(9, 2, 83);
    const part = (f: number, g: number, tau: number, pan: number): void => {
      c.paint(0, 9, (t) => Math.sin(TAU * f * t + 0.3 * Math.sin(TAU * 0.7 * t)) * smoothstep(0, 0.5, t) * Math.exp(-t / tau) * g, 1, pan);
    };
    part(3870, 1, 2.6, -0.45);
    part(3873.4, 0.8, 2.3, 0.4);
    part(5310, 0.38, 1.8, 0.55);
    part(5305.2, 0.34, 1.9, -0.6);
    part(2650, 0.24, 1.4, 0);
    c.burst({ kind: 'low', gain: 1.1, f: 95, q: 0.8, attack: 0.5, hold: 1.2, decay: 1.4, wide: true });
    return c.shape((t) => 1 - smoothstep(6.5, 9, t)).done(0.5);
  },

  // ---- Body ----------------------------------------------------------------------------------------------------
  creak0: () => creak(91, 0.34, 150, 75),
  creak1: () => creak(92, 0.52, 95, 170),
  creak2: () => creak(93, 0.24, 210, 130),
  creak3: () => creak(94, 0.62, 120, 60),
  /** Webbing and nylon shifting while someone moves. */
  rustle0: () => rustle(97, 0.5),
  rustle1: () => rustle(98, 0.8),
  /** A wall of fog: the world loses its edges. */
  cloud: () => {
    const c = new Clip(1.4, 2, 99);
    c.burst({ kind: 'low', gain: 1, f: 170, to: 620, glide: 0.35, q: 0.7, attack: 0.22, hold: 0.05, decay: 0.24, wide: true });
    c.burst({ gain: 0.2, f: 2600, to: 900, glide: 0.5, q: 0.5, attack: 0.12, decay: 0.2, wide: true });
    return c.done(0.3);
  },

  // ---- World ---------------------------------------------------------------------------------------------------
  cow0: () => cowbell(101, 402, 1.15),
  cow1: () => cowbell(102, 478, 1),
  cow2: () => cowbell(103, 553, 1.1),
  cow3: () => cowbell(104, 611, 0.85),
  cow4: () => cowbell(105, 734, 0.8),
  cow5: () => cowbell(106, 866, 1.25),
  // E, A and B: every partial of a minor-third bell on these notes belongs to the G major of the landing music.
  church0: () => churchBell(111, 329.63, 11),
  church1: () => churchBell(112, 440, 9.5),
  church2: () => churchBell(113, 493.88, 8.5),
  chough0: () => chough(121, 'roll'),
  chough1: () => chough(122, 'fall'),
  chough2: () => chough(123, 'roll'),
  chough3: () => chough(124, 'fall'),
  song0: () => tit(131),
  song1: () => finch(132),
  song2: () => blackbird(133),
  ice0: () => iceCrack(141),
  ice1: () => iceCrack(142),
  avalanche: () => avalanche(145),
  cabin: () => cabin(149),
} satisfies Record<string, () => Float32Array[]>;

export type SoundName = keyof typeof SOUNDS;

function buzzer(length: number): Float32Array[] {
  const c = new Clip(length + 0.05, 1, 11);
  // An E, the note the title music hangs on.
  const f = 2637.02;
  c.paint(0, length + 0.05, (t) => {
    const e = smoothstep(0, 0.0025, t) * (1 - smoothstep(length, length + 0.012, t));
    // The disc needs a few cycles to lock to its driver.
    const w = TAU * f * (t - 0.00012 * (1 - Math.exp(-t / 0.004)));
    return e * (Math.sin(w) + 0.2 * Math.sin(3 * w + 0.4) + 0.05 * Math.sin(5 * w)) * (0.88 + 0.12 * Math.exp(-t / 0.015));
  });
  return c.done(0.005);
}

/** A boot on wind-packed snow over rock. */
function crunch(length: number, seed: number, weight: number): Float32Array[] {
  const c = new Clip(length, 1, seed);
  c.tone({ gain: 0.8 * weight, f: 118, to: 66, attack: 0.004, decay: 0.026 });
  c.tone({ at: 0.09, gain: 0.35 * weight, f: 150, to: 95, attack: 0.004, decay: 0.02 });
  const roll = (x: number): number => Math.exp(-(((x - 0.12) / 0.09) ** 2)) + 0.75 * Math.exp(-(((x - 0.52) / 0.16) ** 2));
  c.grains({ from: 0, to: 0.27, count: 430, lo: 900, hi: 5600, gain: 0.3, ring: [0.0003, 0.0014], shape: roll });
  c.grains({ from: 0, to: 0.24, count: 90, lo: 300, hi: 900, gain: 0.32, ring: [0.001, 0.004], shape: roll });
  return c.filter('low', 6500, 0.6).done(0.05);
}

function grassStep(seed: number): Float32Array[] {
  const c = new Clip(0.42, 1, seed);
  c.tone({ at: 0.03, gain: 0.75, f: 98, to: 62, attack: 0.005, decay: 0.03 });
  c.burst({ gain: 0.42, f: c.pick(2600, 3600), to: 1900, glide: 0.2, q: 0.5, attack: 0.035, hold: 0.02, decay: 0.05 });
  c.grains({ from: 0, to: 0.24, count: 150, lo: 1500, hi: 6500, gain: 0.14, ring: [0.0004, 0.0018], shape: (x) => Math.sin(Math.PI * Math.min(x * 1.2, 1)) });
  return c.done(0.08);
}

/** Stick and slip: dry friction plucks the resonances of whatever it holds. */
function rub(c: Clip, at: number, length: number, from: number, to: number, gain: number, pan: number): void {
  let t = 0;
  while (t < length) {
    const x = t / length;
    const pace = from * (to / from) ** x * c.pick(0.8, 1.2);
    const g = gain * Math.sin(Math.PI * Math.min(x * 1.08, 1)) ** 0.7 * c.pick(0.5, 1);
    c.strike([[430, 0.028, 1], [1080, 0.018, 0.75], [1960, 0.012, 0.5], [3150, 0.008, 0.25]], { at: at + t, gain: g, pan });
    t += 1 / pace;
  }
}

function creak(seed: number, length: number, from: number, to: number): Float32Array[] {
  const c = new Clip(length + 0.1, 1, seed);
  rub(c, 0, length, from, to, 1, 0);
  c.burst({ gain: 0.12, f: 1300, q: 0.6, attack: length * 0.4, decay: length * 0.2 });
  return c.done(0.05);
}

function rustle(seed: number, length: number): Float32Array[] {
  const c = new Clip(length + 0.2, 2, seed);
  let at = 0;
  while (at < length) {
    c.burst({ at, gain: c.pick(0.2, 1) * Math.sin((Math.PI * at) / length + 0.15), pan: c.pick(-0.6, 0.6), f: c.pick(900, 3400), q: 0.7, attack: 0.006, decay: c.pick(0.008, 0.035) });
    at += c.pick(0.01, 0.06);
  }
  return c.done(0.1);
}

/** The canopy bangs open: cells fire one after another, then the whole wing booms and rings out. */
function canopyCrack(seed: number): Float32Array[] {
  const c = new Clip(2.2, 2, seed);
  let at = 0;
  for (let i = 0; i < 6; i++) {
    const g = [1, 0.75, 0.9, 0.55, 0.45, 0.3][i];
    const pan = (i % 2 ? 0.55 : -0.55) * c.pick(0.4, 1);
    // A whip crack is a shock: almost no rise, all frequencies, gone in three milliseconds.
    c.burst({ kind: 'high', at, pan, gain: 1.9 * g, f: 900, q: 0.7, attack: 0.00015, decay: 0.0042 });
    c.burst({ at, pan, gain: 3.2 * g, f: c.pick(700, 1400), q: 0.6, attack: 0.0003, decay: 0.016 });
    at += c.pick(0.007, 0.019);
  }
  c.tone({ at: 0.012, gain: 0.95, f: 118, to: 42, glide: 0.06, attack: 0.004, decay: 0.16, punch: 4 });
  c.tone({ at: 0.012, gain: 0.75, f: 236, to: 104, glide: 0.05, attack: 0.003, decay: 0.075, punch: 2.5 });
  c.burst({ kind: 'low', at: 0.01, gain: 3.6, f: 2600, to: 300, glide: 0.2, q: 0.7, attack: 0.005, decay: 0.11, wide: true });
  let flap = 0.11;
  for (let i = 0; i < 13; i++) {
    const g = 1.1 * Math.exp(-i * 0.24);
    c.burst({ at: flap, gain: g, pan: c.pick(-0.7, 0.7), f: c.pick(500, 1500), q: 0.8, attack: 0.001, decay: 0.011 });
    c.tone({ at: flap, gain: 0.28 * g, f: c.pick(110, 160), to: 85, decay: 0.02, punch: 1.5 });
    flap += c.pick(0.034, 0.075) * (1 + i * 0.07);
  }
  return c.saturate(1.1).done(0.4);
}

/** Forged sheet steel, half bell and half can. The clapper usually hits twice. */
function cowbell(seed: number, f: number, ring: number): Float32Array[] {
  const c = new Clip(1.5, 1, seed);
  const parts: [number, number, number][] = [
    [1, 0.78, 0.8],
    [1.506, 0.62, 1],
    [2.13, 0.45, 0.75],
    [2.81, 0.34, 0.6],
    [3.47, 0.28, 0.5],
    [4.32, 0.2, 0.36],
    [5.27, 0.15, 0.3],
    [6.61, 0.1, 0.2],
    [8.2, 0.07, 0.14],
  ];
  const list: Mode[] = parts.flatMap(([r, t, a]) => {
    const g = a * c.pick(0.6, 1.3);
    const own = f * r * c.pick(0.975, 1.025);
    // Bells are never quite round, so every partial is a slowly beating pair.
    return [
      [own, t * ring, g],
      [own * c.pick(1.002, 1.007), t * ring * 0.9, g * 0.5],
    ] as Mode[];
  });
  c.strike(list, { gain: 1 });
  c.burst({ gain: 0.5, f: 3300, q: 0.7, attack: 0.0002, decay: 0.0016 });
  if (c.noise.uni() < 0.7) c.strike(list, { at: c.pick(0.055, 0.12), gain: c.pick(0.2, 0.45) });
  return c.done(0.1);
}

/** A cast minor-third bell as founders tune them: hum, prime, tierce, quint, nominal and the rest. */
function churchBell(seed: number, strikeNote: number, seconds: number): Float32Array[] {
  const c = new Clip(seconds, 1, seed);
  const parts: [number, number, number][] = [
    [0.5, 0.8, 0.22],
    [1, 0.72, 0.8],
    [1.19, 0.78, 0.95],
    [1.5, 0.42, 0.35],
    [2, 0.6, 1],
    [2.51, 0.3, 0.42],
    [2.66, 0.28, 0.35],
    [3.01, 0.3, 0.6],
    [4.17, 0.2, 0.42],
    [5.43, 0.14, 0.3],
    [6.8, 0.1, 0.2],
    [8.21, 0.07, 0.13],
  ];
  c.strike(
    parts.flatMap(([r, t, a]) => {
      const f = strikeNote * r * c.pick(0.998, 1.002);
      const split = c.pick(0.25, 0.9);
      return [
        [f, t * seconds, a],
        [f + split, t * seconds * 0.92, a * 0.45],
      ] as Mode[];
    }),
  );
  c.burst({ gain: 0.3, f: strikeNote * 4.6, q: 0.7, attack: 0.0004, decay: 0.006 });
  return c.shape((t) => 1 - smoothstep(seconds * 0.7, seconds, t)).done(0.5);
}

/** Paints a whistled note whose pitch follows `hz`. */
function whistle(c: Clip, at: number, length: number, hz: (x: number, t: number) => number, gain: number, overtones: number[]): void {
  let phase = 0;
  c.paint(at, at + length, (t) => {
    const x = t / length;
    phase += (TAU * hz(x, t)) / RATE;
    const e = Math.sin(Math.PI * clamp(x, 0, 1)) ** 0.6 * (1 - 0.25 * x);
    let s = Math.sin(phase);
    overtones.forEach((g, i) => (s += g * Math.sin(phase * (i + 2))));
    return s * e * gain;
  });
}

/** Alpine chough, the black acrobat of every Swiss summit: a rolled "preeep" or a falling "sweeoo". */
function chough(seed: number, kind: 'roll' | 'fall'): Float32Array[] {
  const c = new Clip(0.7, 1, seed);
  const base = c.pick(2700, 3250);
  if (kind === 'roll') {
    const trill = c.pick(46, 60);
    whistle(c, 0, c.pick(0.24, 0.36), (x, t) => base * (1.12 - 0.2 * x) + 330 * Math.sin(TAU * trill * t), 1, [0.22, 0.1, 0.04]);
  } else {
    whistle(c, 0, c.pick(0.3, 0.42), (x, t) => base * (1.28 - 0.62 * x ** 1.4) + 60 * Math.sin(TAU * 31 * t), 1, [0.16, 0.07]);
  }
  return c.done();
}

/** Great tit: "tea-cher, tea-cher". */
function tit(seed: number): Float32Array[] {
  const c = new Clip(2.1, 1, seed);
  const hi = c.pick(5300, 5900);
  const lo = c.pick(3700, 4200);
  for (let i = 0; i < 5; i++) {
    const at = i * 0.36;
    whistle(c, at, 0.09, (x) => hi * (1.02 - 0.04 * x), 0.8, [0.05]);
    whistle(c, at + 0.14, 0.13, (x) => lo * (0.98 + 0.05 * x), 1, [0.08]);
  }
  return c.done();
}

/** Chaffinch: a rattle that tumbles down and ends in a flourish. */
function finch(seed: number): Float32Array[] {
  const c = new Clip(2.3, 1, seed);
  let at = 0;
  let f = c.pick(5600, 6100);
  for (let i = 0; i < 13; i++) {
    const top = f;
    whistle(c, at, 0.055, (x) => top * (1.12 - 0.34 * x), 0.5 + 0.035 * i, [0.06]);
    at += 0.118 * 0.965 ** i;
    f *= i % 4 === 3 ? 0.84 : 0.985;
  }
  whistle(c, at + 0.02, 0.1, (x) => 2700 + 1900 * x, 1, [0.08]);
  whistle(c, at + 0.13, 0.17, (x) => 4900 - 2300 * x, 1, [0.08]);
  return c.done();
}

/** Blackbird: slow, fluted, a little melancholic. */
function blackbird(seed: number): Float32Array[] {
  const c = new Clip(2.6, 1, seed);
  const notes = [1980, 2350, 2090, 2640, 1760, 2210];
  let at = 0;
  for (const n of notes) {
    const length = c.pick(0.13, 0.32);
    const bend = c.pick(-0.09, 0.09);
    whistle(c, at, length, (x, t) => n * (1 + bend * x) + 22 * Math.sin(TAU * 11 * t), c.pick(0.6, 1), [0.1, 0.03]);
    at += length + c.pick(0.03, 0.12);
  }
  whistle(c, at + 0.03, 0.16, (x, t) => 5200 + 900 * Math.sin(TAU * 38 * t) - 900 * x, 0.35, []);
  return c.done();
}

/** A crevasse opens somewhere below: a shot, splinters, and the groan of the ice carrying it on. */
function iceCrack(seed: number): Float32Array[] {
  const c = new Clip(3.2, 1, seed);
  c.burst({ gain: 2.6, f: 1300, q: 0.45, attack: 0.0004, decay: 0.016 });
  // Thick ice is dispersive: high notes arrive first, so the crack smears into a falling "pyeww".
  c.tone({ gain: 0.7, f: 2600, to: 240, glide: 0.028, attack: 0.001, decay: 0.08 });
  let at = 0.03;
  for (let i = 0; i < 8; i++) {
    c.burst({ at, gain: 1.7 * Math.exp(-i * 0.26) * c.pick(0.4, 1), f: c.pick(500, 1900), q: 0.7, attack: 0.0005, decay: c.pick(0.004, 0.014) });
    at += c.pick(0.015, 0.13);
  }
  c.tone({ at: 0.004, gain: 0.42, f: 96, to: 52, glide: 0.12, attack: 0.006, decay: 0.22, punch: 2.5 });
  c.burst({ kind: 'low', at: 0.02, gain: 1.5, f: 480, to: 170, glide: 0.8, q: 0.8, attack: 0.04, decay: 0.5 });
  return c.done(0.5);
}

/** A slope lets go kilometres away. */
function avalanche(seed: number): Float32Array[] {
  const c = new Clip(13, 1, seed);
  const swell = (t: number): number => smoothstep(0, 2.6, t) * Math.exp(-Math.max(t - 3.2, 0) / 3.1);
  c.burst({ kind: 'low', gain: 0.8, f: 380, q: 0.7, attack: 0.002, decay: 0.05 });
  c.burst({ kind: 'low', gain: 1.7, f: 135, q: 0.8, attack: 0.6, hold: 11, decay: 0.5 });
  c.burst({ gain: 1.1, f: 360, q: 0.5, attack: 0.6, hold: 11, decay: 0.5 });
  // Slow surges, as blocks the size of houses overtake each other.
  let level = 1;
  let aim = 1;
  c.shape((t) => {
    if (c.noise.uni() < 5 / RATE) aim = c.pick(0.5, 1.6);
    level += (aim - level) * 0.00018;
    return (t < 0.3 ? Math.exp(-t * 12) * 0.5 : 0) + swell(t) * level;
  });
  for (let i = 0; i < 46; i++) {
    const at = 0.8 + 9 * c.noise.uni() ** 1.4;
    const g = swell(at) * c.pick(0.1, 0.6);
    c.tone({ at, gain: g, f: c.pick(70, 130), to: c.pick(38, 60), attack: 0.006, decay: c.pick(0.05, 0.16) });
    c.burst({ at, gain: g * 0.5, f: c.pick(240, 700), q: 0.7, attack: 0.002, decay: c.pick(0.012, 0.05) });
  }
  return c.filter('low', 900, 0.6).done(1.5);
}

/** Six seconds inside the hum of a cable car, made to loop: every tone fits a whole number of times. */
function cabin(seed: number): Float32Array[] {
  const seconds = 6;
  const c = new Clip(seconds + 0.5, 1, seed);
  c.paint(0, seconds + 0.5, (t) => {
    const sway = 1 + 0.12 * Math.sin((TAU * 2 * t) / seconds);
    const hum = 0.4 * Math.sin(TAU * 49 * t) + 0.7 * Math.sin(TAU * 98 * t) + 0.6 * Math.sin(TAU * 147 * t + 0.6) + 0.4 * Math.sin(TAU * 294 * t);
    return hum * 0.22 * sway + 0.035 * Math.sin(TAU * 612 * t + 2.2 * Math.sin((TAU * 3 * t) / seconds));
  });
  c.burst({ gain: 0.16, f: 780, q: 0.5, attack: 0.001, hold: seconds + 0.5, decay: 0.1 });
  // Rollers over the joints of the carriage.
  for (let at = 0.2; at < seconds; at += seconds / 11) {
    c.strike([[340, 0.05, 1], [910, 0.03, 0.6], [1720, 0.02, 0.35]], { at, gain: c.pick(0.1, 0.22) });
    c.strike([[355, 0.05, 1], [960, 0.03, 0.6]], { at: at + 0.085, gain: c.pick(0.06, 0.16) });
  }
  // Fold the last half second over the first so the loop has no seam.
  const x = c.ch[0];
  const n = seconds * RATE;
  const fold = x.length - n;
  const loop = x.slice(0, n);
  for (let i = 0; i < fold; i++) {
    const k = i / fold;
    loop[i] = x[i] * Math.sqrt(k) + x[n + i] * Math.sqrt(1 - k);
  }
  c.ch[0] = loop;
  return c.done(0);
}
