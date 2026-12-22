// Small image library without dependencies: PNG in and out, resize, text labels, contact sheets.
// An image is { w, h, data } with data = 8 bit RGBA in sRGB, row 0 on top.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { UserError } from './common.mjs';

export const newImage = (w, h, rgb = [0, 0, 0]) => {
  const data = Buffer.alloc(w * h * 4);
  new Uint32Array(data.buffer, data.byteOffset, w * h).fill((255 << 24) | (rgb[2] << 16) | (rgb[1] << 8) | rgb[0]);
  return { w, h, data };
};

// -------------------------------------------------------------------------------------------------- PNG

const SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

export function decodePng(buf) {
  if (!buf.subarray(0, 8).equals(SIG)) throw new UserError('not a PNG file');
  let w = 0, h = 0, depth = 8, type = 6, inter = 0, plte = null, trns = null;
  const idat = [];
  for (let p = 8; p < buf.length;) {
    const len = buf.readUInt32BE(p), id = buf.toString('latin1', p + 4, p + 8), d = buf.subarray(p + 8, p + 8 + len);
    if (id === 'IHDR') { w = d.readUInt32BE(0); h = d.readUInt32BE(4); depth = d[8]; type = d[9]; inter = d[12]; }
    else if (id === 'PLTE') plte = d;
    else if (id === 'tRNS') trns = d;
    else if (id === 'IDAT') idat.push(d);
    else if (id === 'IEND') break;
    p += 12 + len;
  }
  if (inter || depth < 8) throw new UserError('interlaced or low bit depth PNG is not supported here');
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[type], bps = depth / 8, bpp = ch * bps, stride = w * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const px = Buffer.allocUnsafe(stride * h);
  for (let y = 0, s = 0; y < h; y++) {
    const f = raw[s++], o = y * stride, up = o - stride;
    if (f === 0) raw.copy(px, o, s, s + stride);
    else for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? px[o + i - bpp] : 0, b = y ? px[up + i] : 0, c = y && i >= bpp ? px[up + i - bpp] : 0;
      let pr;
      if (f === 1) pr = a; else if (f === 2) pr = b; else if (f === 3) pr = (a + b) >> 1;
      else { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      px[o + i] = raw[s + i] + pr;
    }
    s += stride;
  }
  const data = Buffer.allocUnsafe(w * h * 4);
  for (let i = 0, j = 0; j < data.length; i += bpp, j += 4) {
    if (type === 6) { data[j] = px[i]; data[j + 1] = px[i + bps]; data[j + 2] = px[i + 2 * bps]; data[j + 3] = px[i + 3 * bps]; }
    else if (type === 2) { data[j] = px[i]; data[j + 1] = px[i + bps]; data[j + 2] = px[i + 2 * bps]; data[j + 3] = 255; }
    else if (type === 3) { const k = px[i] * 3; data[j] = plte[k]; data[j + 1] = plte[k + 1]; data[j + 2] = plte[k + 2]; data[j + 3] = trns?.[px[i]] ?? 255; }
    else { data[j] = data[j + 1] = data[j + 2] = px[i]; data[j + 3] = type === 4 ? px[i + bps] : 255; }
  }
  return { w, h, data };
}

const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function chunk(id, d) {
  const out = Buffer.allocUnsafe(12 + d.length);
  out.writeUInt32BE(d.length, 0); out.write(id, 4, 'latin1'); d.copy(out, 8);
  const c = zlib.crc32 ? zlib.crc32(out.subarray(4, 8 + d.length)) : out.subarray(4, 8 + d.length).reduce((a, b) => CRC[(a ^ b) & 255] ^ (a >>> 8), 0xffffffff) ^ 0xffffffff;
  out.writeUInt32BE(c >>> 0, 8 + d.length);
  return out;
}

/** Opaque RGB PNG. Alpha is dropped on purpose: a frame of the game is always opaque. */
export function encodePng(img, level = 4) { return packPng(img, zlib.deflateSync(filterRows(img), { level })); }

/** Same, but compresses on another core, so several images can be written at once. */
export async function writePngAsync(file, img, level = 4) {
  const raw = filterRows(img), z = await new Promise((ok, no) => zlib.deflate(raw, { level }, (e, r) => (e ? no(e) : ok(r))));
  await fs.promises.mkdir(path.dirname(file), { recursive: true });
  await fs.promises.writeFile(file, packPng(img, z));
  return file;
}

function filterRows({ w, h, data }) {
  const stride = w * 3, raw = Buffer.allocUnsafe((stride + 1) * h);
  let prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  const sub = new Uint8Array(stride), up = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w * 4, o = 0; x < w; x++, i += 4, o += 3) { cur[o] = data[i]; cur[o + 1] = data[i + 1]; cur[o + 2] = data[i + 2]; }
    let ss = 0, su = 0;
    for (let i = 0; i < stride; i++) {
      const a = cur[i] - (i >= 3 ? cur[i - 3] : 0), b = cur[i] - prev[i];
      sub[i] = a; up[i] = b;
      ss += sub[i] < 128 ? sub[i] : 256 - sub[i]; su += up[i] < 128 ? up[i] : 256 - up[i];
    }
    const o = y * (stride + 1);
    raw[o] = ss <= su ? 1 : 2;
    raw.set(ss <= su ? sub : up, o + 1);
    [prev, cur] = [cur, prev];
  }
  return raw;
}

function packPng({ w, h }, z) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([SIG, chunk('IHDR', ihdr), chunk('sRGB', Buffer.from([0])), chunk('IDAT', z), chunk('IEND', Buffer.alloc(0))]);
}

/** Reads any image. PNG is decoded here, everything else goes through ffmpeg. */
export function readImage(file) {
  if (!fs.existsSync(file)) throw new UserError(`no such file: ${file}`);
  const buf = fs.readFileSync(file);
  if (buf.subarray(0, 8).equals(SIG)) { try { return decodePng(buf); } catch (e) { if (!(e instanceof UserError)) throw e; } }
  const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'json', file], { encoding: 'utf8' })).streams[0];
  const data = execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1 << 30 });
  return { w: probe.width, h: probe.height, data };
}

export function writePng(file, img, level) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, encodePng(img, level));
  return file;
}

// ---------------------------------------------------------------------------------------------- resizing

/** sRGB byte to linear light 0..1. */
export const LIN = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const ENC = new Uint8Array(4097).map((_, i) => { const l = i / 4096; return Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * l ** (1 / 2.4) - 0.055)); });
/** Linear light 0..1 to an sRGB byte. */
export const enc = (l) => ENC[l <= 0 ? 0 : l >= 1 ? 4096 : (l * 4096 + 0.5) | 0];

/** Area-averaging resize in linear light, so that snow and sparkles keep their true brightness in thumbnails. */
export function resize(img, W, H) {
  const { w, h, data } = img;
  if (W === w && H === h) return { w, h, data: Buffer.from(data) };
  const tmp = new Float32Array(W * h * 3), sx = w / W, sy = h / H;
  for (let X = 0; X < W; X++) {
    const x0 = X * sx, x1 = Math.max((X + 1) * sx, x0 + 1e-6);
    const i0 = Math.floor(x0), i1 = Math.min(w, Math.ceil(x1));
    for (let y = 0; y < h; y++) {
      let r = 0, g = 0, b = 0, s = 0;
      for (let x = i0; x < i1; x++) {
        const k = Math.min(x + 1, x1) - Math.max(x, x0), i = (y * w + x) * 4;
        r += LIN[data[i]] * k; g += LIN[data[i + 1]] * k; b += LIN[data[i + 2]] * k; s += k;
      }
      const o = (y * W + X) * 3; tmp[o] = r / s; tmp[o + 1] = g / s; tmp[o + 2] = b / s;
    }
  }
  const out = Buffer.allocUnsafe(W * H * 4);
  for (let Y = 0; Y < H; Y++) {
    const y0 = Y * sy, y1 = Math.max((Y + 1) * sy, y0 + 1e-6), j0 = Math.floor(y0), j1 = Math.min(h, Math.ceil(y1));
    for (let X = 0; X < W; X++) {
      let r = 0, g = 0, b = 0, s = 0;
      for (let y = j0; y < j1; y++) { const k = Math.min(y + 1, y1) - Math.max(y, y0), i = (y * W + X) * 3; r += tmp[i] * k; g += tmp[i + 1] * k; b += tmp[i + 2] * k; s += k; }
      const o = (Y * W + X) * 4; out[o] = enc(r / s); out[o + 1] = enc(g / s); out[o + 2] = enc(b / s); out[o + 3] = 255;
    }
  }
  return { w: W, h: H, data: out };
}

export function blit(dst, src, x0, y0) {
  for (let y = Math.max(0, -y0); y < src.h && y + y0 < dst.h; y++) {
    const n = Math.min(src.w, dst.w - x0);
    if (n > 0) src.data.copy(dst.data, ((y + y0) * dst.w + x0) * 4, y * src.w * 4, (y * src.w + n) * 4);
  }
}

export function fillRect(img, x0, y0, w, h, [r, g, b], a = 1) {
  for (let y = Math.max(0, y0); y < Math.min(img.h, y0 + h); y++) for (let x = Math.max(0, x0); x < Math.min(img.w, x0 + w); x++) {
    const i = (y * img.w + x) * 4;
    img.data[i] += (r - img.data[i]) * a; img.data[i + 1] += (g - img.data[i + 1]) * a; img.data[i + 2] += (b - img.data[i + 2]) * a;
  }
}

// -------------------------------------------------------------------------------------------------- text

// 5x7 pixel font, one byte per column with the top row in bit 0, for ASCII 32..126.
const FONT = Buffer.from(
  '0000000000' + '00005f0000' + '0007000700' + '147f147f14' + '242a7f2a12' + '2313086462' + '3649562050' + '0008070300' +
  '001c224100' + '0041221c00' + '2a1c7f1c2a' + '08083e0808' + '0080703000' + '0808080808' + '0000606000' + '2010080402' +
  '3e5149453e' + '00427f4000' + '7249494946' + '2141494d33' + '1814127f10' + '2745454539' + '3c4a494931' + '4121110907' +
  '3649494936' + '464949291e' + '0000140000' + '0040340000' + '0008142241' + '1414141414' + '0041221408' + '0201590906' +
  '3e415d594e' + '7c1211127c' + '7f49494936' + '3e41414122' + '7f4141413e' + '7f49494941' + '7f09090901' + '3e41415173' +
  '7f0808087f' + '00417f4100' + '2040413f01' + '7f08142241' + '7f40404040' + '7f021c027f' + '7f0408107f' + '3e4141413e' +
  '7f09090906' + '3e4151215e' + '7f09192946' + '2649494932' + '03017f0103' + '3f4040403f' + '1f2040201f' + '3f4038403f' +
  '6314081463' + '0304780403' + '6159494d43' + '007f414141' + '0204081020' + '004141417f' + '0402010204' + '4040404040' +
  '0003070800' + '2054547840' + '7f28444438' + '3844444428' + '384444287f' + '3854545418' + '00087e0902' + '18a4a49c78' +
  '7f08040478' + '00447d4000' + '2040403d00' + '7f10284400' + '00417f4000' + '7c04780478' + '7c08040478' + '3844444438' +
  'fc18242418' + '18242418fc' + '7c08040408' + '4854545424' + '04043f4424' + '3c4040207c' + '1c2040201c' + '3c4030403c' +
  '4428102844' + '4c9090907c' + '4464544c44' + '0008364100' + '0000770000' + '0041360800' + '0201020402', 'hex');

export const textWidth = (s, k = 2) => String(s).length * 6 * k;
/** Draws text with its top left corner at x, y; each font pixel is k x k pixels. */
export function drawText(img, x, y, s, { k = 2, color = [255, 255, 255], back } = {}) {
  s = String(s);
  if (back) fillRect(img, x - k * 2, y - k * 2, textWidth(s, k) + k * 3, 8 * k + k * 3, back, 0.72);
  for (const c of s) {
    const g = c.charCodeAt(0) - 32;
    if (g >= 0 && g < 95) for (let i = 0; i < 5; i++) {
      const bits = FONT[g * 5 + i];
      for (let j = 0; j < 8; j++) if (bits & (1 << j)) fillRect(img, x + i * k, y + j * k, k, k, color);
    }
    x += 6 * k;
  }
}

/** items: [{ img, label, sub?, bad? }]. Returns one labelled overview that stays readable when it is viewed as a whole. */
export function contactSheet(items, { maxWidth = 1960, cols, title } = {}) {
  const n = items.length;
  const aspect = items[0].img.w / items[0].img.h;
  cols ??= n <= 1 ? 1 : n <= 4 ? 2 : n <= 9 ? 3 : aspect < 0.8 ? 6 : 4;
  cols = Math.min(cols, n);
  const gap = 8, cw = Math.min(Math.floor((maxWidth - gap * (cols + 1)) / cols), items[0].img.w), bar = 22, top = title ? 30 : 0;
  const rows = Math.ceil(n / cols), ch = Math.round(cw / aspect);
  const sheet = newImage(gap + cols * (cw + gap), top + gap + rows * (ch + bar + gap), [24, 26, 30]);
  if (title) drawText(sheet, gap + 2, 9, title, { k: 2, color: [230, 232, 236] });
  items.forEach((it, i) => {
    const x = gap + (i % cols) * (cw + gap), y = top + gap + Math.floor(i / cols) * (ch + bar + gap);
    const s = Math.min(cw / it.img.w, ch / it.img.h);
    blit(sheet, resize(it.img, Math.max(1, Math.round(it.img.w * s)), Math.max(1, Math.round(it.img.h * s))), x, y + bar);
    const max = Math.floor((cw - 4) / 12);
    drawText(sheet, x + 2, y + 3, it.label.slice(0, max), { k: 2, color: it.bad ? [255, 120, 110] : [240, 242, 246] });
    if (it.sub && textWidth(it.label, 2) + textWidth(it.sub, 1) + 16 < cw) drawText(sheet, x + cw - textWidth(it.sub, 1) - 2, y + 7, it.sub, { k: 1, color: [165, 170, 178] });
  });
  return sheet;
}

// ------------------------------------------------------------------------------------------------ canvas formats

const HALF = (() => {
  // Half float bits to an 8 bit value, for canvas values where 1 is SDR white.
  const f = new Float32Array(65536), b = new Uint8Array(65536);
  for (let i = 0; i < 65536; i++) {
    const s = i & 0x8000 ? -1 : 1, e = (i >> 10) & 31, m = i & 1023;
    f[i] = e === 31 ? (m ? NaN : s * Infinity) : s * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024));
    b[i] = f[i] >= 1 ? 255 : f[i] > 0 ? Math.round(f[i] * 255) : 0;
  }
  return { f, b };
})();

/** Raw canvas bytes to an sRGB image. HDR values above SDR white clip, and `hdr` says how much was above. */
export function fromCanvas({ w, h, data, format, space }) {
  const n = w * h;
  let img, hdr;
  if (format === 'rgba16float') {
    const s = new Uint16Array(data.buffer, data.byteOffset, n * 4), out = Buffer.allocUnsafe(n * 4);
    let peak = 0, over = 0, bad = 0;
    for (let i = 0; i < n * 4; i += 4) {
      const r = HALF.f[s[i]], g = HALF.f[s[i + 1]], b = HALF.f[s[i + 2]], m = Math.max(r, g, b);
      if (m > 1) over++;
      if (m > peak && m < Infinity) peak = m;
      if (!(r + g + b < Infinity)) bad++;
      out[i] = HALF.b[s[i]]; out[i + 1] = HALF.b[s[i + 1]]; out[i + 2] = HALF.b[s[i + 2]]; out[i + 3] = 255;
    }
    img = { w, h, data: out };
    hdr = { peak, above: over / n, notFinite: bad / n };
  } else {
    const p = new Uint32Array(data.buffer, data.byteOffset, n);
    if (format?.startsWith('bgra')) for (let i = 0; i < n; i++) { const v = p[i]; p[i] = (v & 0xff00ff00) | ((v >>> 16) & 0xff) | ((v & 0xff) << 16); }
    img = { w, h, data };
  }
  if (space === 'display-p3') {
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const r = LIN[d[i]], g = LIN[d[i + 1]], b = LIN[d[i + 2]];
      d[i] = enc(1.2249 * r - 0.2247 * g); d[i + 1] = enc(-0.042 * r + 1.0419 * g); d[i + 2] = enc(-0.0197 * r - 0.0786 * g + 1.0979 * b);
    }
  }
  if (hdr) img.hdr = hdr;
  return img;
}

// ------------------------------------------------------------------------------------------------- numbers

/** Quick exposure figures of an image: mean and median luminance in linear light, shares of clipped and black pixels. */
export function quickStats({ w, h, data }) {
  const hist = new Uint32Array(256);
  let sum = 0, white = 0, black = 0, mr = 0, mg = 0, mb = 0, alpha = 0;
  const n = w * h;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    const y = 0.2126 * LIN[r] + 0.7152 * LIN[g] + 0.0722 * LIN[b];
    sum += y; mr += LIN[r]; mg += LIN[g]; mb += LIN[b];
    hist[(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5) | 0]++;
    if (r >= 254 && g >= 254 && b >= 254) white++;
    if (r <= 1 && g <= 1 && b <= 1) black++;
    if (data[i + 3] !== 255) alpha++;
  }
  const pct = (p) => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c >= p * n) return v; } return 255; };
  return { mean: sum / n, p1: pct(0.01), p50: pct(0.5), p99: pct(0.99), white: white / n, black: black / n, rgb: [mr / n, mg / n, mb / n], alpha: alpha / n, hist, flat: pct(0.999) - pct(0.001) <= 2 };
}
