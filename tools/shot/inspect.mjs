// Exposure, histogram, clipping, contrast and colour of an image. See docs/TOOLS.md.
import path from 'node:path';
import { UserError, dim, outDir, parseArgs, run, table } from './lib/common.mjs';
import { LIN, drawText, fillRect, newImage, readImage, writePng } from './lib/img.mjs';

const USAGE = `
node tools/shot/inspect.mjs image.png [more.png ...]

Prints exposure, histogram, clipped areas and colour balance. Several images give one table to compare, for example your shot
and a real photo. --map writes a picture that marks clipped highlights red, blocked shadows blue and too strong colours green.
`;
const o = parseArgs(USAGE, {
  rect: { type: 'vec', len: 4, arg: 'x,y,w,h', help: 'only this part of the image, in pixels' },
  at: { type: 'vec', len: 2, arg: 'x,y', help: 'colour of one spot (mean of 5x5 pixels) in sRGB and linear light' },
  map: { type: 'bool', def: false, help: 'write the marked picture with histogram' },
  out: { type: 'str', arg: 'dir', help: 'output directory, default $S/inspect/<time>' },
  json: { type: 'bool', def: false, help: 'print JSON' },
});

/** Correlated colour temperature (McCamy) and distance from the daylight line (+ green, - magenta) of linear sRGB. */
function temperature([r, g, b]) {
  const X = 0.4124 * r + 0.3576 * g + 0.1805 * b, Y = 0.2126 * r + 0.7152 * g + 0.0722 * b, Z = 0.0193 * r + 0.1192 * g + 0.9505 * b, s = X + Y + Z || 1;
  const x = X / s, y = Y / s, n = (x - 0.332) / (0.1858 - y);
  return { K: 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33, tint: (y - (-3 * x * x + 2.87 * x - 0.275)) * 1000 };
}

function analyse(img, rect) {
  const [x0, y0, w, h] = rect ?? [0, 0, img.w, img.h], n = w * h, d = img.data;
  if (x0 < 0 || y0 < 0 || x0 + w > img.w || y0 + h > img.h) throw new UserError(`--rect is outside of the ${img.w}x${img.h} image`);
  const luma = new Uint32Array(256), ch = [0, 1, 2].map(() => new Uint32Array(256)), G = [8, 6], cells = Array.from({ length: G[0] * G[1] }, () => ({ n: 0, hi: 0, lo: 0 }));
  let sumY = 0, sumLog = 0, sat = 0, strong = 0, lap = 0, hi = 0, lo = 0, m = [0, 0, 0], nm = [0, 0, 0], nn = 0, sm = [0, 0, 0], sn = 0, hm = [0, 0, 0], hn = 0;
  const one = [0, 0, 0], satHist = new Uint32Array(101);
  const midtone = (max) => max > 60 && max < 240;
  for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) { const i = (y * img.w + x) * 4, max = Math.max(d[i], d[i + 1], d[i + 2]); if (midtone(max)) satHist[Math.floor((100 * (max - Math.min(d[i], d[i + 1], d[i + 2]))) / max)]++; }
  let greyLimit = 0, seen = 0; // take the greyest 3 % of the picture as "grey"
  while (greyLimit < 40 && (seen += satHist[greyLimit]) < 0.03 * n) greyLimit++;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = ((y + y0) * img.w + x + x0) * 4, r = d[i], g = d[i + 1], b = d[i + 2], max = Math.max(r, g, b), min = Math.min(r, g, b);
    const R = LIN[r], Gn = LIN[g], B = LIN[b], Y = 0.2126 * R + 0.7152 * Gn + 0.0722 * B, L = (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5) | 0;
    luma[L]++; ch[0][r]++; ch[1][g]++; ch[2][b]++;
    sumY += Y; sumLog += Math.log(Y + 1e-4); m[0] += R; m[1] += Gn; m[2] += B;
    const s = max ? (max - min) / max : 0; sat += s; if (s > 0.75 && max > 90) strong++;
    if (midtone(max) && s * 100 < greyLimit + 1) { nm[0] += R; nm[1] += Gn; nm[2] += B; nn++; }
    if (L > 25 && L < 70) { sm[0] += R; sm[1] += Gn; sm[2] += B; sn++; }
    if (L > 190 && max < 254) { hm[0] += R; hm[1] += Gn; hm[2] += B; hn++; }
    const c = cells[Math.min(G[1] - 1, Math.floor((y / h) * G[1])) * G[0] + Math.min(G[0] - 1, Math.floor((x / w) * G[0]))]; c.n++;
    if (min >= 253) { hi++; c.hi++; } else { if (r >= 254) one[0]++; if (g >= 254) one[1]++; if (b >= 254) one[2]++; }
    if (max <= 3) { lo++; c.lo++; }
    if (x > 0 && y > 0 && x < w - 1 && y < h - 1) { const W4 = img.w * 4, q = 4 * g - d[i - 3] - d[i + 5] - d[i - W4 + 1] - d[i + W4 + 1]; lap += q < 0 ? -q : q; }
  }
  const pct = (p) => { let c = 0; for (let v = 0; v < 256; v++) { c += luma[v]; if (c >= p * n) return v; } return 255; };
  const zone = (key) => cells.map((c, i) => [`${'ABCDEFGH'[i % G[0]]}${Math.floor(i / G[0]) + 1}`, c[key] / c.n]).filter((c) => c[1] > 0.02).sort((a, b) => b[1] - a[1]).slice(0, 5);
  const mean = sumY / n, P = { p1: pct(0.01), p5: pct(0.05), p50: pct(0.5), p95: pct(0.95), p99: pct(0.99) }, avg = (v, k) => v.map((c) => c / Math.max(1, k));
  return {
    size: [w, h], mean, ev: Math.log2(Math.exp(sumLog / n) / 0.18), ...P, contrast: Math.log2((LIN[P.p99] + 1e-4) / (LIN[P.p1] + 1e-4)), white: hi / n, black: lo / n, oneChannel: one.map((v) => v / n), whiteAt: zone('hi'), blackAt: zone('lo'),
    meanRgb: avg(m, n), neutral: nn / n > 0.002 ? { share: nn / n, rgb: avg(nm, nn), ...temperature(avg(nm, nn)) } : null, shadows: sn / n > 0.002 ? avg(sm, sn) : null, highlights: hn / n > 0.002 ? avg(hm, hn) : null,
    saturation: sat / n, strong: strong / n, sharpness: lap / n, luma, ch,
  };
}

const cast = (rgb) => { if (!rgb) return '-'; const g = rgb[1] || 1e-6; return `R ${(rgb[0] / g).toFixed(2)}  G 1  B ${(rgb[2] / g).toFixed(2)}`; };
const pc = (v) => `${(v * 100).toFixed(v < 0.1 ? 2 : 1)}%`;

/** What stands out, in words. The limits fit a sunny outdoor action-camera frame. */
function remarks(a) {
  const r = [];
  if (a.white > 0.03) r.push(`${pc(a.white)} is burnt out, mostly in ${a.whiteAt.map((z) => z[0]).join(' ')}: lower the exposure or roll off the highlights`);
  if (a.black > 0.02) r.push(`${pc(a.black)} is solid black, mostly in ${a.blackAt.map((z) => z[0]).join(' ')}: too little sky or bounce light in the shadows`);
  if (Math.max(...a.oneChannel) > 0.03) r.push(`one channel clips on ${pc(Math.max(...a.oneChannel))} of the picture: hue shifts, use a tone curve that desaturates highlights`);
  if (a.p99 < 200) r.push(`the brightest 1% only reaches ${a.p99} of 255: flat or underexposed`);
  if (a.p1 > 45) r.push(`the darkest 1% is still ${a.p1} of 255: milky, too much haze or raised blacks`);
  if (a.p50 < 60) r.push(`median ${a.p50}: a dark picture`); else if (a.p50 > 190) r.push(`median ${a.p50}: a very bright picture`);
  if (a.contrast < 4) r.push(`contrast is ${a.contrast.toFixed(1)} stops, sunny footage has 6 to 9`);
  if (a.strong > 0.08) r.push(`${pc(a.strong)} has very strong colours: looks like a game, not like a camera`);
  if (a.neutral && Math.abs(a.neutral.tint) > 14) r.push(`greys lean to ${a.neutral.tint > 0 ? 'green' : 'magenta'}`);
  return r;
}

function bars(l, rows = 8, width = 64) {
  const b = Array.from({ length: width }, (_, i) => { let s = 0; for (let v = i * (256 / width); v < (i + 1) * (256 / width); v++) s += l[v]; return s; });
  const top = [...b].sort((x, y) => y - x)[1] || 1, T = ' ▁▂▃▄▅▆▇█'; // one dominating bin must not flatten the rest
  return Array.from({ length: rows }, (_, r) => '  ' + b.map((v) => T[Math.max(0, Math.min(8, Math.round((Math.min(1, v / top) * rows - (rows - 1 - r)) * 8)))]).join('')).join('\n') + '\n  0' + ' '.repeat(width / 2 - 4) + '128' + ' '.repeat(width / 2 - 4) + '255';
}

function markedMap(img, a) {
  const H = 150, out = newImage(img.w, img.h + H, [24, 26, 30]);
  for (let i = 0; i < img.w * img.h; i++) {
    const j = i * 4, r = img.data[j], g = img.data[j + 1], b = img.data[j + 2], max = Math.max(r, g, b), min = Math.min(r, g, b), L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const c = min >= 253 ? [255, 40, 40] : max <= 3 ? [40, 90, 255] : max && (max - min) / max > 0.75 && max > 90 ? [40, 230, 90] : [L * 0.8, L * 0.8, L * 0.8];
    out.data[j] = c[0]; out.data[j + 1] = c[1]; out.data[j + 2] = c[2];
  }
  const top = Math.max(...[...a.luma].sort((x, y) => y - x).slice(3, 4), 1), w = Math.floor((img.w - 40) / 256);
  for (let v = 0; v < 256; v++) {
    [[a.ch[0], [230, 80, 80]], [a.ch[1], [90, 210, 100]], [a.ch[2], [90, 130, 255]]].forEach(([l, c]) => { const h = Math.min(H - 34, Math.round((l[v] / top) * (H - 34))); fillRect(out, 20 + v * w, img.h + H - 8 - h, w, h, c, 0.45); });
  }
  drawText(out, 20, img.h + 6, `red: burnt out ${pc(a.white)}   blue: black ${pc(a.black)}   green: very strong colour ${pc(a.strong)}`, { k: 2 });
  return out;
}

await run(async () => {
  if (!o._.length) throw new UserError('give at least one image. See --help');
  const list = o._.map((f) => ({ file: f, img: readImage(f) })).map((x) => ({ ...x, a: analyse(x.img, o.rect) }));
  if (o.at) {
    for (const { file, img } of list) {
      const m = [0, 0, 0]; let n = 0;
      for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) { const X = o.at[0] + x, Y = o.at[1] + y; if (X >= 0 && Y >= 0 && X < img.w && Y < img.h) { const i = (Y * img.w + X) * 4; for (let c = 0; c < 3; c++) m[c] += LIN[img.data[i + c]]; n++; } }
      const lin = m.map((v) => v / n), s = lin.map((l) => Math.round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * l ** (1 / 2.4) - 0.055)));
      console.log(`${path.basename(file)} at ${o.at.join(',')}: sRGB ${s.join(' ')}  #${s.map((v) => v.toString(16).padStart(2, '0')).join('')}  linear ${lin.map((v) => v.toFixed(3)).join(' ')}  luminance ${(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]).toFixed(3)}`);
    }
    return 0;
  }
  if (o.json) { console.log(JSON.stringify(list.map(({ file, a: { luma, ch, ...a } }) => ({ file, ...a, remarks: remarks(a) })), null, 1)); return 0; }

  const R = (name, fn) => [name, ...list.map(({ a }) => fn(a))];
  console.log(table([
    ['', ...list.map((x) => path.basename(x.file).slice(0, 26))],
    R('size', (a) => a.size.join('x')),
    R('mean luminance (linear)', (a) => a.mean.toFixed(3)),
    R('exposure against 18% grey', (a) => `${a.ev >= 0 ? '+' : ''}${a.ev.toFixed(2)} EV`),
    R('luma 1 / 50 / 99 %', (a) => `${a.p1} / ${a.p50} / ${a.p99}`),
    R('contrast', (a) => `${a.contrast.toFixed(1)} stops`),
    R('burnt out', (a) => pc(a.white)),
    R('  where', (a) => a.whiteAt.map((z) => `${z[0]} ${pc(z[1])}`).slice(0, 2).join(', ') || '-'),
    R('solid black', (a) => pc(a.black)),
    R('  where', (a) => a.blackAt.map((z) => `${z[0]} ${pc(z[1])}`).slice(0, 2).join(', ') || '-'),
    R('one channel clips R G B', (a) => a.oneChannel.map(pc).join(' ')),
    R('greys', (a) => (a.neutral ? `${Math.round(a.neutral.K / 50) * 50} K, tint ${a.neutral.tint >= 0 ? '+' : ''}${a.neutral.tint.toFixed(0)}` : 'none found')),
    R('shadows', (a) => cast(a.shadows)),
    R('highlights', (a) => cast(a.highlights)),
    R('saturation mean', (a) => a.saturation.toFixed(2)),
    R('very strong colours', (a) => pc(a.strong)),
    R('fine detail', (a) => a.sharpness.toFixed(1)),
  ]));
  console.log(dim('\nRegions are an 8 x 6 grid, A1 is top left. Shadows and highlights are relative to green. Fine detail is the mean Laplacian.'));
  for (const { file, a } of list) {
    console.log(`\n${path.basename(file)}\n${bars(a.luma)}`);
    const r = remarks(a);
    console.log(r.length ? r.map((t) => `  - ${t}`).join('\n') : '  nothing unusual');
  }
  if (o.map) { const dir = outDir(o.out, 'inspect'); console.log(); for (const { file, img, a } of list) console.log(writePng(path.join(dir, `${path.basename(file).replace(/\.\w+$/, '')}-map.png`), markedMap(img, a))); }
  return 0;
});
