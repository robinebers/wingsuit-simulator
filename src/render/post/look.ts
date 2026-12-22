/**
 * The look of the camera: response curve and colour. Developed on HDR dumps of the game against the measured numbers in
 * docs/LOOK.md (tools/tests/post/dump.mjs saves such dumps).
 *
 * Exposed light is relative to the clipping point of the sensor: 1 is where a real camera clips, 0.10 is mid grey.
 */
export const LUT_LOW = -9;
export const LUT_HIGH = 7.5;
const SAMPLES = 256;

/** Stops around mid grey to display code value (sRGB encoded). A camera base curve: open shadows, short soft shoulder. */
const SDR: [number, number][] = [
  [-9, 0], [-7, 0.006], [-5.5, 0.02], [-4.5, 0.04], [-3.5, 0.074], [-2.5, 0.13], [-1.5, 0.214], [-0.75, 0.303], [0, 0.418],
  [0.75, 0.565], [1.38, 0.708], [2, 0.836], [2.5, 0.918], [3, 0.976], [3.4, 0.998], [3.7, 1], [7.5, 1],
];
/** The same up to bright midtones, then highlights keep climbing: sunlit snow just above paper white, glints far beyond. */
const HDR: [number, number][] = [
  ...SDR.slice(0, 11), [2, 0.85], [2.5, 0.95], [2.8, 1.0], [3.32, 1.08], [4, 1.2], [5, 1.38], [6, 1.56], [7.5, 1.8],
];

export const lookDefaults = {
  /** White balance: gain of red and blue. The sun at 36 degrees gives neutral snow, evening light stays warm. */
  red: 0.935,
  blue: 1.04,
  /** Share of the strongest channel in what drives the curve. Keeps deep colours from blowing up. */
  peak: 0.32,
  /** Share of a curve per channel in mid and bright tones, for richer colour. Never in the shadows: there it turns shade indigo. */
  channel: 0.45,
  saturation: 1.05,
  vibrance: 0.14,
  /** How much the brightest tones lose their colour. */
  bleach: 0.8,
  /** Hue in degrees and strength for blue shade, deep sky and green. */
  shadeTurn: -9,
  shade: 0.04,
  skyTurn: -2,
  sky: 0.3,
  skyDeep: 0.04,
  greenTurn: -3,
  green: 0.2,
  /** Extra saturation of signal colours (suit, roofs). They also keep their colour up to clipping. */
  signal: 0.08,
};
export type Look = typeof lookDefaults;

/** Monotone cubic interpolation (Fritsch and Carlson): smooth, and never overshoots its control points. */
function pchip(k: [number, number][]) {
  const n = k.length;
  const h = Array.from({ length: n - 1 }, (_, i) => k[i + 1][0] - k[i][0]);
  const d = h.map((w, i) => (k[i + 1][1] - k[i][1]) / w);
  const m = k.map((_, i) => {
    if (i === 0) return d[0];
    if (i === n - 1) return d[n - 2];
    if (d[i - 1] * d[i] <= 0) return 0;
    const a = 2 * h[i] + h[i - 1];
    const b = h[i] + 2 * h[i - 1];
    return (a + b) / (a / d[i - 1] + b / d[i]);
  });
  return (x: number) => {
    let i = 0;
    while (i < n - 2 && x > k[i + 1][0]) i++;
    const t = Math.min(1, Math.max(0, (x - k[i][0]) / h[i]));
    const u = 1 - t;
    return k[i][1] * (1 + 2 * t) * u * u + m[i] * h[i] * t * u * u + k[i + 1][1] * t * t * (3 - 2 * t) - m[i + 1] * h[i] * t * t * u;
  };
}

/** Everything grade.wgsl needs, in the order of its Look struct. */
export function lookData(l: Look, hdr: boolean): Float32Array<ArrayBuffer> {
  const f = pchip(hdr ? HDR : SDR);
  const out = new Float32Array(16 + SAMPLES);
  out.set([l.red, l.blue, l.peak, l.channel, l.saturation, l.vibrance, l.bleach, l.shadeTurn, l.shade, l.skyTurn, l.sky, l.skyDeep, l.greenTurn, l.green, f(LUT_HIGH), l.signal]);
  for (let i = 0; i < SAMPLES; i++) out[16 + i] = f(LUT_LOW + ((LUT_HIGH - LUT_LOW) * i) / (SAMPLES - 1));
  return out;
}
