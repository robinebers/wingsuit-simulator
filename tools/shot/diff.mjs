// Compares images or folders, and measures flicker. See docs/TOOLS.md.
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, gpuSession } from './lib/app.mjs';
import { UserError, green, note, outDir, overallTimeout, parseArgs, red, run, table, warn, yellow } from './lib/common.mjs';
import { Flicker, compare, crop, drawGrid, heatImage, regions, sideBySide } from './lib/compare.mjs';
import { contactSheet, fromCanvas, quickStats, readImage, resize, writePng } from './lib/img.mjs';
import { record } from './lib/record.mjs';
import { viewsByName } from './lib/views.mjs';

const USAGE = `
node tools/shot/diff.mjs A B            two images, or two folders with the same file names (before and after a change)
node tools/shot/diff.mjs frames DIR     flicker between consecutive frames of a folder (clip.mjs --png 1)
node tools/shot/diff.mjs flicker        opens the game, holds the camera still for 60 frames and reports what shimmers

  node tools/shot/diff.mjs $S/shots/before $S/shots/after
  node tools/shot/diff.mjs flicker --view treetops-10m,west-wall-15m
  node tools/shot/diff.mjs flicker --view valley-flight --dt 0.00001      time stands still: only noise and aliasing remain

Exit code 1 when images differ by more than --fail, or shimmer is above --fail.
`;
const o = parseArgs(USAGE, {
  fail: { type: 'num', arg: 'n', help: 'limit for the exit code: mean difference or mean shimmer in steps of 0..255' },
  full: { type: 'num', arg: 'n', help: 'value that is white in the heat map (default 48 for images, 8 for flicker)' },
  view: { type: 'str', def: 'valley-flight', arg: 'a,b', help: 'flicker: views' },
  pos: { type: 'vec', len: 3, arg: 'x,y,z', help: 'flicker: camera position instead of a view' },
  yaw: { type: 'num', def: 0, arg: 'deg', help: '' }, pitch: { type: 'num', def: 0, arg: 'deg', help: '' }, fov: { type: 'num', def: 65, arg: 'deg', help: '' },
  frames: { type: 'num', def: 60, arg: 'n', help: 'flicker: frames to look at' },
  warm: { type: 'num', def: 60, arg: 'n', help: 'flicker: frames before that' },
  dt: { type: 'num', def: 1 / 60, arg: 's', help: 'flicker: time step' },
  out: { type: 'str', arg: 'dir', help: 'output directory, default $S/diff/<time>' },
  ...APP_OPTIONS,
});
const f2 = (v) => (v === Infinity ? 'same' : v.toFixed(2)), pct = (v) => `${(v * 100).toFixed(v < 0.1 ? 2 : 1)}%`;

function pairs(a, b) {
  const da = fs.statSync(a, { throwIfNoEntry: false }), db = fs.statSync(b, { throwIfNoEntry: false });
  if (!da || !db) throw new UserError(`no such file or folder: ${da ? b : a}`);
  if (!da.isDirectory()) return [[path.basename(a), a, db.isDirectory() ? path.join(b, path.basename(a)) : b]];
  const list = (d) => fs.readdirSync(d).filter((f) => /\.(png|jpe?g|webp)$/i.test(f) && f !== 'sheet.png');
  const B = new Set(list(b)), both = list(a).filter((f) => B.has(f)), only = [...list(a).filter((f) => !B.has(f)), ...[...B].filter((f) => !list(a).includes(f))];
  if (only.length) warn(`only in one folder: ${only.join(', ')}`);
  if (!both.length) throw new UserError('the folders have no image name in common');
  return both.sort().map((f) => [f, path.join(a, f), path.join(b, f)]);
}

function images(a, b) {
  const dir = outDir(o.out, 'diff'), rows = [], sheets = [];
  let worst = 0;
  for (const [name, fa, fb] of pairs(a, b)) {
    const A = readImage(fa), B = readImage(fb);
    if (A.w !== B.w || A.h !== B.h) { warn(`${name}: different sizes, ${A.w}x${A.h} and ${B.w}x${B.h}`); worst = Infinity; continue; }
    const c = compare(A, B), r = regions(c.field, A.w, A.h).slice(0, 3).filter((x) => x.value > 1);
    worst = Math.max(worst, c.mean);
    rows.push([name.replace(/\.\w+$/, ''), f2(c.mean), f2(c.psnr), c.max, pct(c.over2), pct(c.over8), c.bias.map((v) => (v >= 0 ? '+' : '') + v.toFixed(1)).join(' '), r.map((x) => `${x.name} ${x.value.toFixed(0)}`).join(', ') || '-']);
    const map = drawGrid(heatImage(c.field, A.w, A.h, o.full ?? 48)), W = Math.min(A.w, 900), H = Math.round((A.h * W) / A.w);
    const pic = sideBySide([{ img: resize(A, W, H), label: `A ${name}` }, { img: resize(B, W, H), label: 'B' }, { img: resize(map, W, H), label: `difference, white = ${o.full ?? 48}` }]);
    const f = writePng(path.join(dir, `diff-${name.replace(/\.\w+$/, '')}.png`), pic);
    sheets.push({ f, img: pic, mean: c.mean });
  }
  console.log(table([['image', 'mean', 'PSNR dB', 'max', '>2', '>8', 'shift R G B', 'most different regions'], ...rows]));
  console.log('\n' + sheets.sort((x, y) => y.mean - x.mean).slice(0, 12).map((s) => s.f).join('\n'));
  return o.fail !== undefined && worst > o.fail ? 1 : 0;
}

/** Prints one flicker result, writes its picture: last frame, heat map, worst region magnified over 5 frames. */
function report(name, r, last, crops, dir) {
  const list = regions(r.shimmer, r.w, r.h).filter((x) => x.value > 0.01), W = Math.min(r.w, 900), H = Math.round((r.h * W) / r.w);
  const pic = sideBySide([{ img: resize(drawGrid({ ...last, data: Buffer.from(last.data) }), W, H), label: name }, { img: resize(drawGrid(heatImage(r.flicker, r.w, r.h, o.full ?? 8)), W, H), label: `flicker, white = ${o.full ?? 8}` }]);
  const files = [writePng(path.join(dir, `flicker-${name}.png`), pic)];
  if (crops?.length) files.push(writePng(path.join(dir, `flicker-${name}-${crops[0].region}.png`), contactSheet(crops, { cols: 5, title: `${name}: region ${crops[0].region} in ${crops.length} frames, magnified` })));
  return { row: [name, f2(r.meanShimmer), f2(r.grain), f2(r.meanFlicker), f2(r.p99), pct(r.visible), f2(r.meanChange), pct(r.pops), list.slice(0, 4).map((x) => `${x.name} ${x.value.toFixed(2)}`).join(', ') || 'none'], files, value: r.meanShimmer };
}
const HEAD = ['view', 'shimmer', 'grain', 'flicker', 'p99', 'visible', 'change', 'pops', 'worst regions (mean shimmer)'];
const LEGEND = `
shimmer  back-and-forth steps that stand out from the grain, mean over the picture, 0..255. The number to bring down: below 0.05
         looks calm, above 0.2 is visible.      grain    even noise over the whole picture (film grain, dither).
flicker  both together. p99 is the worst 1% of pixels, visible the share that flickers by more than 2 steps.
change   everything that moves, also clouds and water.     pops  pixels that jumped by more than 24 steps at least once.
Regions: A1 is top left, see the picture.`;

/** The busiest 5 crops of the worst region: consecutive frames, magnified. */
function cropsOf(frames, r) {
  const reg = regions(r.shimmer, r.w, r.h)[0], S = 96;
  // Look at the liveliest spot of that region.
  let best = -1, bx = reg.x, by = reg.y;
  for (let y = reg.y; y + 24 < reg.y + reg.h; y += 12) for (let x = reg.x; x + 24 < reg.x + reg.w; x += 12) { let s = 0; for (let j = 0; j < 24; j += 2) for (let i = 0; i < 24; i += 2) s += r.flicker[(y + j) * r.w + x + i]; if (s > best) { best = s; bx = x; by = y; } }
  const x = Math.max(0, Math.min(r.w - S, bx - S / 2 + 12)), y = Math.max(0, Math.min(r.h - S, by - S / 2 + 12));
  return frames.map((f, i) => ({ img: crop(f, x, y, S, S, 4), label: `+${i}`, region: reg.name, sub: `${x},${y}` }));
}

function folder(dir) {
  const files = fs.readdirSync(dir).filter((f) => /\.png$/i.test(f)).sort();
  if (files.length < 3) throw new UserError('needs a folder with at least 3 PNG frames, for example from clip.mjs --png 1');
  let fl, last;
  const keep = [];
  for (const f of files) { const img = readImage(path.join(dir, f)); fl ??= new Flicker(img.w, img.h); fl.add(img); last = img; keep.push(img); if (keep.length > 5) keep.shift(); }
  const r = fl.result(), out = outDir(o.out, 'diff'), x = report(path.basename(path.resolve(dir)), r, last, cropsOf(keep, r), out);
  console.log(table([HEAD, x.row]) + '\n' + LEGEND + `\nmean change frame by frame: ${r.perFrame.map((v) => v.toFixed(1)).join(' ')}\n\n` + x.files.join('\n'));
  return o.fail !== undefined && x.value > o.fail ? 1 : 0;
}

async function flicker() {
  const views = o.pos ? [{ name: 'pos', pos: o.pos, yaw: o.yaw, pitch: o.pitch, fov: o.fov }] : viewsByName(o.view);
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'diff'), rows = [], files = [];
  let worst = 0, taken = [];
  /** The numbers of one view, from its raw frames. */
  const look = () => {
    for (const { name, frames } of taken.splice(0)) {
      let fl;
      const imgs = frames.map((raw) => { const img = fromCanvas(raw); fl ??= new Flicker(img.w, img.h); fl.add(img); return img; }), last = imgs.at(-1);
      if (quickStats(last).flat) console.error(red(`${name}: one single colour, something is broken`));
      const r = fl.result(), x = report(name, r, last, r.meanShimmer > 0.01 ? cropsOf(imgs.slice(-5), r) : null, dir);
      rows.push(x.row); files.push(...x.files); worst = Math.max(worst, x.value);
    }
  };
  const { app, error } = await gpuSession(o, { still: true }, async (app) => {
    taken = [];
    note(`ready after ${(app.readyMs / 1000).toFixed(1)} s, ${app.url}`);
    for (const v of views) {
      app.log.where = v.name;
      await app.apply({ ...v, ...(o.sun ? { sun: o.sun } : {}), ...(o.weather ? { weather: o.weather } : {}), phase: o.phase });
      if ((await app.settle()) < 0) warn(`${v.name}: still loading`);
      await app.step(o.warm, 1 / 60);
      const frames = [];
      await record(app, { frames: o.frames, dt: o.dt }, (_, raw) => { frames.push(raw); });
      taken.push({ name: v.name, frames });
      if (taken.reduce((s, t) => s + t.frames.length * t.frames[0].data.length, 0) > 5e9) look(); // rather that than running out of memory
    }
  });
  look();
  const code = app.report();
  if (error) throw error;
  console.log(table([HEAD, ...rows]) + '\n' + LEGEND + '\n\n' + files.join('\n'));
  if (o.fail !== undefined) console.error(worst > o.fail ? red(`shimmer ${f2(worst)} is above ${o.fail}`) : green(`shimmer is below ${o.fail}`));
  if (code) console.error(yellow('the page had errors, see above'));
  return code || (o.fail !== undefined && worst > o.fail ? 1 : 0);
}

await run(async () => {
  const [a, b] = o._;
  if (a === 'flicker') return flicker();
  if (a === 'frames' && b) return folder(b);
  if (a && b) return images(a, b);
  throw new UserError('give two images, two folders, "frames DIR" or "flicker". See --help');
});
