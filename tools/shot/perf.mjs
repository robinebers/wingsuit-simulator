// Measures frame time, GPU time per pass and memory at full speed, alone on the machine. See docs/TOOLS.md.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { APP_OPTIONS, gpuSession } from './lib/app.mjs';
import { S, TOOLS, UserError, dim, fmtBytes, green, note, overallTimeout, parseArgs, red, run, sleep, stamp, table, warn, yellow } from './lib/common.mjs';
import { drawText, fillRect, newImage, writePng } from './lib/img.mjs';
import { describeUsers, sumShare, watchGpu } from './lib/gpu-users.mjs';
import { flightPoses } from './lib/record.mjs';
import { loadViews, viewsByName } from './lib/views.mjs';

const USAGE = `
node tools/shot/perf.mjs [options]

Runs the app's own loop at full speed with two frames in flight and reads every pass from GPU timestamps.
Waits until no other tool uses the GPU. Resolution as in the budget: 1728x1117 at dpr 2 with render scale 0.5.
  node tools/shot/perf.mjs                               the views of @perf, about 20 s, compared with baseline "main"
  node tools/shot/perf.mjs --auto base                   the game's scripted flight, with a chart over time
  node tools/shot/perf.mjs --fly wall --seconds 10       a camera path from views.json, works without the simulation
  node tools/shot/perf.mjs --view west-wall-15m --save before    ... change something ...    --against before
  node tools/shot/perf.mjs --cost trees,sky              what these modules cost: measured with and without them
`;
const o = parseArgs(USAGE, {
  view: { type: 'str', arg: 'a,b', help: 'views to measure (default @perf unless --auto or --fly is given)' },
  fly: { type: 'str', arg: 'name', help: 'measure along a camera path' },
  seconds: { type: 'num', def: 16, arg: 's', help: 'measuring time for everything together' },
  save: { type: 'str', arg: 'name', help: 'store this run as baseline $S/perf/baselines/<name>.json' },
  against: { type: 'str', def: 'main', arg: 'name', help: 'compare with this baseline if it exists' },
  cost: { type: 'str', arg: 'a,b|all', help: 'cost of modules: each one is switched off once' },
  json: { type: 'bool', def: false, help: 'print the full result as JSON on stdout' },
  ...APP_OPTIONS,
  dpr: { ...APP_OPTIONS.dpr, def: 2 },
  scale: { ...APP_OPTIONS.scale, def: 0.5 },
  weather: { ...APP_OPTIONS.weather, def: 'broken' }, // always the same one: clouds are a large part of the cost
});

// Shared by all private copies of the project. Baselines that come with the project are in tools/shot/baselines.
const BASE = path.join(S, 'perf/baselines');
const baselineFile = (name) => [BASE, path.join(TOOLS, 'baselines')].map((d) => path.join(d, `${name}.json`)).find((f) => fs.existsSync(f));
const quant = (l, p) => { const s = [...l].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const median = (l) => quant(l, 0.5);
const f2 = (n) => (n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2));

function digest(m) {
  const d = m.ends.slice(1).map((t, i) => t - m.ends[i]);
  const n = m.busy.length;
  // The mean, not the median: many passes run every other frame or only in some places. The top 1 % is left out, those are hiccups.
  const mean = (v) => { const s = [...v].sort((a, b) => a - b).slice(0, Math.max(1, Math.ceil(v.length * 0.99))); return s.reduce((a, b) => a + b, 0) / n; };
  const passes = Object.fromEntries(Object.entries(m.passes).map(([k, v]) => [k, mean(v)]).sort((a, b) => b[1] - a[1])), high = Object.fromEntries(Object.entries(m.passes).map(([k, v]) => [k, quant([...v, ...Array(Math.max(0, n - v.length)).fill(0)], 0.95)]));
  return {
    frames: d.length, frame: median(d), p95: quant(d, 0.95), p99: quant(d, 0.99), max: Math.max(0, ...d), gpu: median(m.busy), gpuP95: quant(m.busy, 0.95), cpu: median(m.cpu), cpuP95: quant(m.cpu, 0.95),
    over8: d.filter((x) => x > 1000 / 120).length / (d.length || 1), over16: d.filter((x) => x > 1000 / 60).length / (d.length || 1), passes, high, exact: m.exact,
  };
}

let sessions = 0;
const meanwhile = []; // who else used the GPU during our measurements

/** Opens the page and measures. Returns { rows: { name: digest }, memory, timeline? }. */
async function session(seconds, extra = {}) {
  const { app, result, error } = await gpuSession({ ...o, ...extra }, { tap: false, pace: true }, (app) => app.alone('perf.mjs', async () => {
    const done = watchGpu();
    const r = await measureAll(app, seconds);
    meanwhile.push(...done()); sessions++;
    return r;
  }));
  const code = app.report();
  if (error) throw error;
  return { ...result, code };
}

async function measureAll(app, seconds) {
  const views = o.view || !(o.auto || o.fly) ? viewsByName(o.view ?? '@perf') : [];
  const rows = {};
  let timeline;
  if (o.sun || o.phase) await app.apply({ sun: o.sun, phase: o.phase, freeze: false });
  if (o.auto) {
    await app.auto(o.auto);
    await app.call('freeze', false);
    const m = await app.ev('measuring the flight', (seconds + 60) * 1000, (s) => window.__wingTools.measure(s, 1), seconds);
    rows[`flight ${o.auto}`] = digest(m);
    timeline = m;
  }
  if (o.fly) {
    const f = loadViews().flights[o.fly];
    if (!f) throw new UserError(`no camera path "${o.fly}". Known: ${Object.keys(loadViews().flights).join(', ')}`);
    const s = Math.min(seconds, flightPoses(f, 1, 60).duration), { poses } = flightPoses(f, Math.ceil(s * 60), 60);
    await app.apply({ ...poses[0], sun: o.sun });
    if ((await app.settle()) < 0) warn('still loading at the start');
    await app.call('freeze', false);
    const m = await app.ev('measuring the flight', (s + 60) * 1000, (sec, p) => window.__wingTools.measure(sec, 0.7, p), s, poses);
    rows[`fly ${o.fly}`] = digest(m);
    timeline = m;
  }
  const each = Math.max(0.6, seconds / Math.max(1, views.length) - 0.7);
  for (const v of views) {
    app.log.where = v.name;
    await app.apply({ ...v, ...(o.sun ? { sun: o.sun } : {}) });
    if ((await app.settle()) < 0) warn(`${v.name}: still loading`);
    await app.call('freeze', false);
    // The GPU needs a moment under load until it runs at full clock.
    rows[v.name] = digest(await app.ev(`measuring ${v.name}`, (each + 60) * 1000, (s) => window.__wingTools.measure(s, 0.7), each));
  }
  const memory = await app.memory();
  memory.heapMB = await app.ev('heap', 5e3, () => (performance.memory?.usedJSHeapSize ?? 0) / 1e6);
  const canvas = await app.ev('canvas size', 5e3, () => [...document.querySelectorAll('canvas')].map((c) => [c.width, c.height]).sort((a, b) => b[0] * b[1] - a[0] * a[1])[0]);
  return { rows, memory, timeline, canvas };
}

/** Mean and worst value of every pass over all views. */
function passTable(rows) {
  const names = [...new Set(Object.values(rows).flatMap((r) => Object.keys(r.passes)))], n = Object.keys(rows).length;
  return names.map((p) => {
    const v = Object.entries(rows).map(([k, r]) => [k, r.passes[p] ?? 0]), worst = v.reduce((a, b) => (b[1] > a[1] ? b : a));
    return { pass: p, mean: v.reduce((s, x) => s + x[1], 0) / n, p95: Math.max(...Object.values(rows).map((r) => r.high[p] ?? 0)), worst: worst[1], at: worst[0] };
  }).sort((a, b) => b.mean - a.mean);
}

const COLORS = [[86, 156, 214], [220, 130, 70], [110, 180, 100], [200, 90, 110], [150, 120, 200], [180, 160, 80], [90, 180, 180], [200, 130, 170], [140, 140, 140], [110, 110, 170]];
/** Stacked GPU time per pass over the flight, the frame interval as a line, and the 120 and 60 fps limits. */
function chart(m, file) {
  const W = 1600, H = 520, L = 60, B = 40, R = 260, w = W - L - R, h = H - B - 20;
  const img = newImage(W, H, [24, 26, 30]), end = m.ends.at(-1), buckets = 400;
  const d = m.ends.slice(1).map((t, i) => t - m.ends[i]);
  const top = Math.max(4, quant(d, 0.995) * 1.15);
  const y = (ms) => Math.round(20 + h - (Math.min(ms, top) / top) * h);
  const names = Object.entries(m.passes).map(([k, v]) => [k, median(v)]).sort((a, b) => b[1] - a[1]).slice(0, COLORS.length).map((x) => x[0]);
  for (let b = 0; b < buckets; b++) {
    const idx = d.map((_, i) => i).filter((i) => Math.floor((m.ends[i + 1] / end) * (buckets - 1)) === b);
    if (!idx.length) continue;
    const x = L + Math.round((b / buckets) * w), cw = Math.ceil(w / buckets);
    let sum = 0;
    names.forEach((n, k) => { const v = median(idx.map((i) => m.passes[n][i + 1] ?? 0)); fillRect(img, x, y(sum + v), cw, Math.max(0, y(sum) - y(sum + v)), COLORS[k]); sum += v; });
    const lo = y(quant(idx.map((i) => d[i]), 0.1)), hi = y(Math.max(...idx.map((i) => d[i])));
    fillRect(img, x, hi, cw, Math.max(1, lo - hi), [255, 255, 255], 0.45);
  }
  for (const [ms, t] of [[1000 / 120, '120 fps'], [1000 / 60, '60 fps']]) if (ms < top) { fillRect(img, L, y(ms), w, 1, [255, 210, 90]); drawText(img, L + 4, y(ms) - 18, t, { color: [255, 210, 90] }); }
  for (let ms = 0; ms <= top; ms += top > 20 ? 5 : top > 8 ? 2 : 1) drawText(img, 8, y(ms) - 6, `${ms}`, { color: [170, 175, 180] });
  for (let s = 0; s <= end / 1000; s += 2) drawText(img, L + Math.round(((s * 1000) / end) * w) - 6, H - 28, `${s}s`, { color: [170, 175, 180] });
  names.forEach((n, k) => { fillRect(img, W - R + 16, 24 + k * 24, 14, 14, COLORS[k]); drawText(img, W - R + 38, 24 + k * 24, `${n.slice(0, 17)}`, {}); });
  drawText(img, W - R + 16, 24 + names.length * 24 + 8, 'white: frame ms', { color: [220, 220, 220] });
  writePng(file, img);
}

await run(async () => {
  overallTimeout(Math.max(o.timeout, o.seconds * 3 + 120));
  /** Were we really alone? Programs without a slot spoil the numbers. */
  const checkAlone = () => {
    const l = Object.values(meanwhile.reduce((m, o) => { (m[o.pid] ??= { ...o, share: 0 }).share += o.share / sessions; return m; }, {})).sort((p, q) => q.share - p.share), cpu = os.loadavg()[0] / os.cpus().length, share = sumShare(l), bad = share > 0.15; // the window system alone takes a few percent
    if (share > 0.08) warn(`others used ${(share * 100).toFixed(0)}% of the GPU meanwhile: ${describeUsers(l)}.${bad ? ' The numbers are too high, measure again later' : ''}`);
    if (cpu > 0.9) warn(`the CPU is overloaded (load ${(cpu * 100).toFixed(0)}% of all cores), CPU times and p99 are too high`);
    return { disturbed: bad, others: l.slice(0, 6), cpuLoad: cpu };
  };

  if (o.cost) {
    const all = fs.readdirSync(path.join(path.dirname(path.dirname(TOOLS)), 'src/render'), { withFileTypes: true }).filter((d) => d.isDirectory() && fs.existsSync(path.join(d.parentPath, d.name, 'index.ts'))).map((d) => d.name);
    const mods = o.cost === 'all' ? all : o.cost.split(','), wrong = mods.filter((m) => !all.includes(m));
    if (wrong.length) throw new UserError(`no module "${wrong.join(', ')}". Known: ${all.join(', ')}. The table of a normal run shows single passes`);
    const secs = Math.min(o.seconds, 9), offs = (o.off ?? '').split(',').filter(Boolean);
    const full = (await session(secs)).rows, views = Object.keys(full), rows = [];
    for (const m of mods) {
      const without = (await session(secs, { off: [...offs, m].join(',') })).rows;
      const dg = views.map((v) => full[v].gpu - without[v].gpu), dc = views.map((v) => full[v].cpu - without[v].cpu), k = dg.indexOf(Math.max(...dg));
      rows.push([m, dg.reduce((a, b) => a + b, 0) / dg.length, dg[k], views[k], dc.reduce((a, b) => a + b, 0) / dc.length]);
      note(`${m}: ${f2(rows.at(-1)[1])} ms GPU`);
    }
    const again = (await session(secs)).rows; // the same thing measured twice shows how much is noise
    const noise = views.reduce((s, v) => s + Math.abs(again[v].gpu - full[v].gpu), 0) / views.length;
    console.log(table([['module', 'GPU ms', 'worst', 'at', 'CPU ms'], ...rows.sort((a, b) => b[1] - a[1]).map((r) => [r[0], f2(r[1]), f2(r[2]), r[3], f2(r[4])])]));
    console.log(`\neverything: ${f2(views.reduce((s, v) => s + full[v].gpu, 0) / views.length)} ms GPU. Measured twice it differs by ${f2(noise)} ms, smaller costs are noise.`);
    checkAlone();
    return 0;
  }

  const r = await session(o.seconds);
  const alone = checkAlone();
  const conf = { size: o.size, dpr: o.dpr, scale: o.scale, sun: o.sun ?? null, weather: o.weather ?? null, off: o.off ?? null, only: o.only ?? null, query: o.query ?? null, page: o.mock ? 'mock' : (o.page ?? '/') };
  const result = { when: new Date().toISOString(), machine: os.cpus()[0].model, conf, canvas: r.canvas, ...alone, rows: r.rows, passes: passTable(r.rows), memory: r.memory };

  const cmpFile = baselineFile(o.against);
  const base = cmpFile ? JSON.parse(fs.readFileSync(cmpFile, 'utf8')) : null;
  const same = base && JSON.stringify(base.conf) === JSON.stringify(conf);
  const change = (now, was) => {
    if (was === undefined) return 'new';
    const d = now - was, p = was ? (d / was) * 100 : 0;
    const t = `${d >= 0 ? '+' : ''}${f2(d)} (${p >= 0 ? '+' : ''}${p.toFixed(0)}%)`;
    return Math.abs(d) < 0.05 || Math.abs(p) < 4 ? t : t + (d > 0 ? ' WORSE' : ' better');
  };

  const rows = Object.entries(r.rows);
  console.log(`${r.canvas?.join('x')} canvas, render scale ${o.scale}, ${rows.reduce((s, [, x]) => s + x.frames, 0)} frames${rows.every(([, x]) => x.exact) ? '' : yellow('  no GPU timestamps, times are from JavaScript')}\n`);
  console.log(table([
    ['view', 'frame ms', 'p95', 'p99', 'GPU ms', 'CPU ms', 'fps', '>8.3 ms', 'M3 Max est.', ...(same ? [`GPU vs ${o.against}`] : [])],
    ...rows.map(([k, x]) => [k, f2(x.frame), f2(x.p95), f2(x.p99), f2(x.gpu), f2(x.cpu), Math.round(1000 / Math.max(x.frame, 1e-3)), `${(x.over8 * 100).toFixed(1)}%`, f2(x.gpu / 0.6), ...(same ? [change(x.gpu, base.rows[k]?.gpu)] : [])]),
  ]));
  const old = new Map((same ? base.passes : []).map((p) => [p.pass, p.mean]));
  console.log('\n' + table([['GPU pass', 'mean ms', 'p95', 'worst', 'at', ...(same ? ['vs baseline'] : [])], ...result.passes.filter((p) => p.mean >= 0.005 || p.p95 >= 0.05).map((p) => [p.pass, f2(p.mean), f2(p.p95), f2(p.worst), p.at, ...(same ? [change(p.mean, old.get(p.pass))] : [])])]));
  for (const [k] of old) if (!result.passes.some((p) => p.pass === k)) console.log(dim(`gone since the baseline: ${k}`));
  const mem = r.memory;
  console.log(`\nGPU memory ${fmtBytes(mem.textures + mem.buffers)} (textures ${fmtBytes(mem.textures)}, buffers ${fmtBytes(mem.buffers)}, peak ${fmtBytes(mem.peak)}), JS heap ${mem.heapMB.toFixed(0)} MB${same ? `, was ${fmtBytes(base.memory.textures + base.memory.buffers)}` : ''}`);
  console.log(table([['largest', 'size', 'count', ''], ...mem.top.slice(0, 8).map((t) => [t.label, fmtBytes(t.bytes), t.count, t.what])]));

  const dir = path.join(S, 'perf'), id = `${stamp()}-${process.pid}`;
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${id}.json`), JSON.stringify(result, null, 1));
  if (r.timeline?.exact) { chart(r.timeline, path.join(dir, `${id}.png`)); console.log(`\n${path.join(dir, `${id}.png`)}`); }
  console.log(`${r.timeline?.exact ? '' : '\n'}${path.join(dir, `${id}.json`)}`);
  if (base && !same) warn(`baseline "${o.against}" was measured with other settings, not compared: ${JSON.stringify(base.conf)}`);
  if (!base && o.against !== 'main') throw new UserError(`no baseline "${o.against}" in ${BASE}`);
  if (o.save) {
    if (alone.disturbed) throw new UserError('not saved as baseline: the GPU was not free. Run it again');
    fs.mkdirSync(BASE, { recursive: true });
    fs.writeFileSync(path.join(BASE, `${o.save}.json`), JSON.stringify(result, null, 1));
    console.log(green(`saved as baseline "${o.save}"`));
  }
  if (o.json) console.log(JSON.stringify(result));
  if (r.code) console.error(red('the page had errors, see above'));
  return r.code;
});
