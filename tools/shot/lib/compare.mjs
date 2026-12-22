// Numbers and pictures for image differences and temporal instability. Used by diff.mjs.
import { drawText, newImage, textWidth } from './img.mjs';

/** Dark blue, cyan, yellow, red, white for 0..1. */
const STOPS = [[8, 10, 40], [30, 90, 190], [40, 190, 190], [240, 210, 60], [235, 70, 40], [255, 255, 255]];
export function heat(v) {
  const x = Math.min(0.9999, Math.max(0, v)) * (STOPS.length - 1), i = Math.floor(x), f = x - i;
  return STOPS[i].map((c, k) => c + (STOPS[i + 1][k] - c) * f);
}

/** field: Float32Array of w*h values. `full` is the value that becomes white. */
export function heatImage(field, w, h, full) {
  const img = newImage(w, h), lut = Array.from({ length: 256 }, (_, i) => heat(i / 255));
  for (let i = 0; i < w * h; i++) { const c = lut[Math.min(255, (field[i] / full) * 255) | 0]; img.data[i * 4] = c[0]; img.data[i * 4 + 1] = c[1]; img.data[i * 4 + 2] = c[2]; }
  return img;
}

/** Mean of a field per cell of a grid, highest first. Columns are letters, rows are numbers: A1 is top left. */
export function regions(field, w, h, cols = 12, rows = 8) {
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const x0 = Math.floor((c * w) / cols), x1 = Math.floor(((c + 1) * w) / cols), y0 = Math.floor((r * h) / rows), y1 = Math.floor(((r + 1) * h) / rows);
    let s = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) s += field[y * w + x];
    out.push({ name: `${String.fromCharCode(65 + c)}${r + 1}`, value: s / ((x1 - x0) * (y1 - y0)), x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
  }
  return out.sort((a, b) => b.value - a.value);
}

/** Draws the grid names of regions() faintly over an image so that "C4" can be found. */
export function drawGrid(img, cols = 12, rows = 8) {
  for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
    const x = Math.floor((c * img.w) / cols), y = Math.floor((r * img.h) / rows);
    for (let k = 0; k < Math.floor(img.w / cols); k += 6) set(img, x + k, y);
    for (let k = 0; k < Math.floor(img.h / rows); k += 6) set(img, x, y + k);
    drawText(img, x + 4, y + 4, `${String.fromCharCode(65 + c)}${r + 1}`, { k: 1, color: [255, 255, 255], back: [0, 0, 0] });
  }
  return img;
}
const set = (img, x, y) => { const i = (y * img.w + x) * 4; img.data[i] = img.data[i + 1] = img.data[i + 2] = 190; };

/** Difference of two images of the same size, values in 0..255 steps of sRGB. */
export function compare(a, b) {
  const n = a.w * a.h, field = new Float32Array(n), A = a.data, B = b.data;
  let sum = 0, sq = 0, max = 0, over2 = 0, over8 = 0, over32 = 0;
  const bias = [0, 0, 0];
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const r = B[j] - A[j], g = B[j + 1] - A[j + 1], bl = B[j + 2] - A[j + 2], d = Math.max(Math.abs(r), Math.abs(g), Math.abs(bl));
    field[i] = d; sum += (Math.abs(r) + Math.abs(g) + Math.abs(bl)) / 3; sq += (r * r + g * g + bl * bl) / 3;
    bias[0] += r; bias[1] += g; bias[2] += bl;
    if (d > max) max = d;
    if (d > 2) { over2++; if (d > 8) { over8++; if (d > 32) over32++; } }
  }
  const mse = sq / n;
  return { mean: sum / n, rmse: Math.sqrt(mse), psnr: mse ? 10 * Math.log10((255 * 255) / mse) : Infinity, max, over2: over2 / n, over8: over8 / n, over32: over32 / n, bias: bias.map((v) => v / n), field };
}

/**
 * Collects a sequence of frames of a camera that stands still. Three numbers per pixel, in 0..255 steps of luma:
 *   change   mean step from frame to frame, everything that moves
 *   flicker  only what goes back and forth: a step whose next step goes the other way. Clouds, water and shadows that drift
 *            on count little, shimmering edges and noise count fully. This is what the eye notices.
 *   grain    the flicker of the calmer half of the picture: film grain and dither lie evenly over everything
 *   shimmer  what is left of the flicker above three times the grain: edges, leaves, distant detail
 *   pops     single jumps by more than 24 steps (level of detail switches, missing tiles)
 */
export class Flicker {
  constructor(w, h) {
    const n = w * h;
    Object.assign(this, { w, h, n, frames: 0, prev: null, step: null, change: new Float32Array(n), flick: new Float32Array(n), pops: new Uint16Array(n), perFrame: [] });
  }
  add(img) {
    const { n } = this, y = new Float32Array(n), d = img.data;
    for (let i = 0, j = 0; i < n; i++, j += 4) y[i] = 0.2126 * d[j] + 0.7152 * d[j + 1] + 0.0722 * d[j + 2];
    if (this.prev) {
      const s = new Float32Array(n), p = this.prev, q = this.step;
      let total = 0;
      for (let i = 0; i < n; i++) {
        const v = y[i] - p[i], a = v < 0 ? -v : v;
        s[i] = v; this.change[i] += a; total += a;
        if (a > 24) this.pops[i]++;
        if (q) { const u = q[i]; if (u * v < 0) { const b = u < 0 ? -u : u; this.flick[i] += a < b ? a : b; } }
      }
      this.perFrame.push(total / n);
      this.step = s;
    }
    this.prev = y;
    this.frames++;
  }
  result() {
    const { n, w, h, frames } = this, change = this.change.map((v) => v / Math.max(1, frames - 1)), flicker = this.flick.map((v) => v / Math.max(1, frames - 2));
    const mean = (f) => { let s = 0; for (let i = 0; i < n; i++) s += f[i]; return s / n; };
    let visible = 0, pops = 0;
    for (let i = 0; i < n; i++) { if (flicker[i] > 2) visible++; if (this.pops[i]) pops++; }
    const sorted = Float32Array.from({ length: Math.ceil(n / 16) }, (_, i) => flicker[i * 16]).sort(), grain = sorted[Math.floor(sorted.length * 0.3)], shimmer = flicker.map((v) => Math.max(0, v - 3 * grain - 0.05));
    return { w, h, frames, change, flicker, shimmer, grain, meanShimmer: mean(shimmer), meanChange: mean(change), meanFlicker: mean(flicker), p99: sorted[Math.floor(sorted.length * 0.99)], visible: visible / n, pops: pops / n, perFrame: this.perFrame };
  }
}

/** Puts images of the same height next to each other with labels on top. */
export function sideBySide(items, gap = 6) {
  const h = Math.max(...items.map((i) => i.img.h)), w = items.reduce((s, i) => s + i.img.w + gap, gap), out = newImage(w, h + 28, [24, 26, 30]);
  let x = gap;
  for (const { img, label } of items) {
    for (let y = 0; y < img.h; y++) img.data.copy(out.data, ((y + 26) * w + x) * 4, y * img.w * 4, (y + 1) * img.w * 4);
    drawText(out, x + 2, 6, textWidth(label, 2) > img.w ? label.slice(0, Math.floor(img.w / 12)) : label, { k: 2 });
    x += img.w + gap;
  }
  return out;
}

export function crop(img, x, y, w, h, zoom = 1) {
  const out = newImage(w * zoom, h * zoom);
  for (let j = 0; j < h * zoom; j++) for (let i = 0; i < w * zoom; i++) {
    const sx = Math.min(img.w - 1, Math.max(0, x + Math.floor(i / zoom))), sy = Math.min(img.h - 1, Math.max(0, y + Math.floor(j / zoom)));
    img.data.copy(out.data, (j * w * zoom + i) * 4, (sy * img.w + sx) * 4, (sy * img.w + sx) * 4 + 4);
  }
  return out;
}
