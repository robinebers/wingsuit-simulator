/**
 * Diffraction star of the camera's own aperture, computed instead of painted.
 *
 * A small round iris that is not quite round, a few hairline scratches on the cover glass, dust and a wiped smudge form the
 * aperture. The far field of that opening is its Fourier transform; the picture of the sun is |F|^2, scaled by the wavelength
 * and summed over the visible spectrum. That gives fine irregular rays that turn from blue to red outwards.
 */
export const BURST_SIZE = 512;

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** In-place radix-2 FFT over `n` complex values with a stride. */
function fft(re: Float32Array, im: Float32Array, n: number, start: number, stride: number, cos: Float32Array, sin: Float32Array) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const a = start + i * stride;
      const b = start + j * stride;
      [re[a], re[b]] = [re[b], re[a]];
      [im[a], im[b]] = [im[b], im[a]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const step = n / len;
    for (let i = 0; i < n; i += len)
      for (let k = 0; k < half; k++) {
        const a = start + (i + k) * stride;
        const b = a + half * stride;
        const c = cos[k * step];
        const s = sin[k * step];
        const xr = re[b] * c + im[b] * s;
        const xi = im[b] * c - re[b] * s;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
  }
}

function aperture(n: number): Float32Array {
  const rand = rng(77);
  const a = new Float32Array(n * n);
  const radius = n * 0.17;
  const waves = Array.from({ length: 9 }, (_, i) => [i + 3, (rand() * 0.012) / (1 + i * 0.12), rand() * Math.PI * 2]);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const dx = x - n / 2;
      const dy = y - n / 2;
      const phi = Math.atan2(dy, dx);
      // Moulded plastic iris: round with seven faint flats and some waviness.
      let r = radius * (1 - 0.03 * Math.abs(Math.sin(phi * 3.5 + 0.3)));
      for (const [k, amp, ph] of waves) r *= 1 + amp * Math.cos(k * phi + ph);
      a[y * n + x] = Math.min(1, Math.max(0, r - Math.hypot(dx, dy) + 0.5));
    }
  const darken = (x: number, y: number, v: number) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    for (const [ox, oy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const w = (ox ? x - xi : 1 - x + xi) * (oy ? y - yi : 1 - y + yi);
      const i = (yi + oy) * n + xi + ox;
      if (i >= 0 && i < a.length) a[i] *= 1 - v * w;
    }
  };
  // Scratches: each throws a thin ray at right angles.
  for (let s = 0; s < 15; s++) {
    const phi = rand() * Math.PI;
    const off = (rand() - 0.5) * radius * 1.5;
    const len = radius * (0.35 + rand() * 1.1);
    const bend = (rand() - 0.5) * 0.12;
    const depth = 0.25 + rand() * 0.55;
    const mid = (rand() - 0.5) * radius * 0.8;
    for (let t = -len; t < len; t += 0.5) {
      const b = off + (bend * t * t) / radius;
      darken(n / 2 + Math.cos(phi) * (t + mid) - Math.sin(phi) * b, n / 2 + Math.sin(phi) * (t + mid) + Math.cos(phi) * b, depth * 0.5);
    }
  }
  // Dust.
  for (let s = 0; s < 70; s++) {
    const phi = rand() * Math.PI * 2;
    const d = Math.sqrt(rand()) * radius;
    const size = 0.6 + rand() * rand() * 4;
    for (let y = -size; y <= size; y++)
      for (let x = -size; x <= size; x++) if (Math.hypot(x, y) < size) darken(n / 2 + Math.cos(phi) * d + x, n / 2 + Math.sin(phi) * d + y, 0.5);
  }
  // Somebody wiped the lens with a glove: faint parallel arcs.
  for (let s = 0; s < 46; s++) {
    const r0 = radius * (0.7 + s * 0.042 + rand() * 0.02);
    const v = 0.03 + rand() * 0.07;
    for (let phi = 0.5; phi < 1.5; phi += 0.4 / r0) {
      const x = -radius * 1.2 + Math.cos(phi) * r0 * 1.2;
      const y = -radius * 1.3 + Math.sin(phi) * r0 * 1.2;
      if (Math.hypot(x, y) < radius) darken(n / 2 + x, n / 2 + y, v);
    }
  }
  return a;
}

/** Rough RGB response for a wavelength in nm, energy-normalised later. */
function spectral(nm: number): [number, number, number] {
  const g = (c: number, w: number) => Math.exp(-(((nm - c) / w) ** 2));
  return [g(605, 45) + 0.12 * g(440, 25), g(545, 42), g(455, 32)];
}

/** RGBA float texels, BURST_SIZE squared. The light of the sun disc itself is taken out; the mean of all texels is 1 per channel. */
export function starburst(): Float32Array {
  const n = BURST_SIZE;
  const re = aperture(n);
  const im = new Float32Array(n * n);
  const cos = new Float32Array(n / 2);
  const sin = new Float32Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = Math.sin((2 * Math.PI * i) / n);
  }
  for (let y = 0; y < n; y++) fft(re, im, n, y * n, 1, cos, sin);
  for (let x = 0; x < n; x++) fft(re, im, n, x, n, cos, sin);
  // Power, centred, and widened a little because the sun is a disc and not a point.
  const p = new Float32Array(n * n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const i = ((y + n / 2) % n) * n + ((x + n / 2) % n);
      p[y * n + x] = re[i] * re[i] + im[i] * im[i];
    }
  const soft = new Float32Array(n * n);
  for (let y = 1; y < n - 1; y++)
    for (let x = 1; x < n - 1; x++) {
      const i = y * n + x;
      soft[i] = (p[i] * 4 + (p[i - 1] + p[i + 1] + p[i - n] + p[i + n]) * 2 + p[i - n - 1] + p[i - n + 1] + p[i + n - 1] + p[i + n + 1]) / 16;
    }

  const out = new Float32Array(n * n * 4);
  const bands = 14;
  const sum = [0, 0, 0];
  const at = (x: number, y: number) => {
    if (x < 0 || y < 0 || x >= n - 1 || y >= n - 1) return 0;
    const xi = x | 0;
    const yi = y | 0;
    const fx = x - xi;
    const fy = y - yi;
    const i = yi * n + xi;
    return (soft[i] * (1 - fx) + soft[i + 1] * fx) * (1 - fy) + (soft[i + n] * (1 - fx) + soft[i + n + 1] * fx) * fy;
  };
  for (let b = 0; b < bands; b++) {
    const nm = 405 + (b * 285) / (bands - 1);
    const s = 520 / nm; // longer waves spread further
    const c = spectral(nm);
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const v = at((x - n / 2) * s + n / 2, (y - n / 2) * s + n / 2) * s * s;
        const i = (y * n + x) * 4;
        out[i] += v * c[0];
        out[i + 1] += v * c[1];
        out[i + 2] += v * c[2];
      }
  }
  // Rays only: fade out the blinding core (it is drawn by the veil) and the border of the texture.
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const i = (y * n + x) * 4;
      const r = Math.hypot(x - n / 2, y - n / 2) / (n / 2);
      const w = Math.min(1, (r / 0.045) ** 2) * Math.max(0, 1 - Math.max(0, (r - 0.6) / 0.38)) ** 1.5;
      for (let k = 0; k < 3; k++) sum[k] += out[i + k] *= r < 0.98 ? w : 0;
      out[i + 3] = 1;
    }
  for (let i = 0; i < out.length; i += 4) for (let k = 0; k < 3; k++) out[i + k] *= (n * n) / sum[k];
  return out;
}
