// Where does the time between opening the page and the first picture go?
//
// usage: node tools/tests/assets/startup.mjs [--runs=3] [--built] [--query=off=trees] [--time] [--all]
//
//   --runs    fresh browser profiles to try, the table shows the median run. Shader caches are cold in every one
//   --warm    open the page a second time in the same profile and report that instead (shader and code caches filled)
//   --built   measure the production bundle instead of the dev server
//   --query   passed on to the app
//   --time    take the machine-wide GPU lock alone, for numbers that can be compared
//   --all     list every pipeline and file, not only the slowest
//
// Nothing in the app is changed. The page is watched from outside: requests (in the server, so workers count too), device
// and pipeline creation, a CPU profile of the main thread, and window.__wing for the end.
import { createReadStream, mkdtempSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { build, createServer, preview } from 'vite';
import { lockExclusive, lockShared } from '../../shot/lib/lock.mjs';

const root = path.resolve(import.meta.dirname, '../../..');
const args = process.argv.slice(2);
const flag = (n) => args.includes(`--${n}`);
const value = (n, d) => args.find((a) => a.startsWith(`--${n}=`))?.slice(n.length + 3) ?? d;
const tmp = mkdtempSync(path.join(tmpdir(), 'wing-startup-'));

/** Runs in the page before any of its scripts. */
function watch() {
  const log = (window.__startup = { spans: [], marks: [] });
  const now = () => performance.now();
  const mark = (name) => log.marks.push({ name, at: now() });
  const span = (kind, name) => { const s = { kind, name, from: now(), to: 0 }; log.spans.push(s); return () => { s.to = now(); }; };
  const wrap = (proto, method, kind, name, asynchronous) => {
    const f = proto?.[method];
    if (!f) return;
    proto[method] = function (...a) {
      const end = span(kind, name(a));
      const r = f.apply(this, a);
      if (asynchronous) r.then(end, end); else end();
      return r;
    };
  };
  const label = (a) => a[0]?.label || a[0]?.compute?.entryPoint || a[0]?.vertex?.module?.label || '?';
  wrap(globalThis.GPU?.prototype, 'requestAdapter', 'device', () => 'requestAdapter', true);
  wrap(globalThis.GPUAdapter?.prototype, 'requestDevice', 'device', () => 'requestDevice', true);
  const d = globalThis.GPUDevice?.prototype;
  wrap(d, 'createRenderPipelineAsync', 'pipeline', label, true);
  wrap(d, 'createComputePipelineAsync', 'pipeline', label, true);
  wrap(d, 'createRenderPipeline', 'pipeline (sync)', label, false);
  wrap(d, 'createComputePipeline', 'pipeline (sync)', label, false);
  const raf = window.requestAnimationFrame;
  let frames = 0;
  window.requestAnimationFrame = (f) => raf((t) => { if (window.__wing?.ready === true || window.__wing?.engine) { if (!frames++) mark('first frame after ready'); } f(t); });
  new PerformanceObserver((l) => { for (const e of l.getEntries()) log.spans.push({ kind: 'long task', name: '', from: e.startTime, to: e.startTime + e.duration }); }).observe({ type: 'longtask', buffered: true });
  performance.setResourceTimingBufferSize(5000);
}

async function measure(url, dir, again) {
  const browser = await puppeteer.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, userDataDir: dir,
    args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=WebGPU', '--enable-dawn-features=allow_unsafe_apis', '--window-size=1280,800'],
  });
  try {
    let result;
    for (let k = 0; k < (again ? 2 : 1); k++) {
      const page = await browser.newPage();
      const errors = [];
      page.on('pageerror', (e) => errors.push(String(e).slice(0, 200)));
      await page.evaluateOnNewDocument(watch);
      const cdp = await page.createCDPSession();
      await cdp.send('Profiler.enable');
      await cdp.send('Profiler.setSamplingInterval', { interval: 250 });
      await cdp.send('Profiler.start');
      requests.length = 0;
      await page.goto(url, { waitUntil: 'commit' }).catch(() => page.goto(url));
      await page.waitForFunction('!!window.__wing && (window.__wing.ready === true || !!window.__wing.engine || !!window.__wing.error)', { timeout: 90000, polling: 10 });
      const ready = await page.evaluate('performance.now()');
      const { profile } = await cdp.send('Profiler.stop');
      await new Promise((r) => setTimeout(r, 400));
      result = await page.evaluate(() => ({
        ...window.__startup,
        origin: performance.timeOrigin,
        error: window.__wing?.error ? String(window.__wing.error) : null,
      }));
      // The profile counts in the monotonic clock, the page from its own origin: line them up at the moment of `ready`.
      const files = requests.filter((q) => q.to).map((q) => ({ ...q, from: q.from - result.origin, to: q.to - result.origin })).filter((q) => q.from < ready);
      Object.assign(result, { ready, errors, files, profile, offset: profile.endTime / 1000 - ready });
      await page.close();
    }
    return result;
  } finally { await browser.close(); }
}

/** Every request with start and end in Unix time. Also serves public/ for the production bundle, which has no copy of it. */
const requests = [];
const logger = {
  name: 'request-log',
  configureServer: (s) => { s.middlewares.use(record); },
  configurePreviewServer: (s) => { s.middlewares.use(record); s.middlewares.use(publicFiles); },
};
function record(req, res, next) {
  const r = { name: req.url, from: performance.timeOrigin + performance.now(), to: 0, bytes: 0 };
  requests.push(r);
  res.on('close', () => { r.to = performance.timeOrigin + performance.now(); r.bytes = Number(res.getHeader('content-length') ?? 0); });
  next();
}
function publicFiles(req, res, next) {
  const f = path.join(root, 'public', decodeURIComponent(req.url.split('?')[0]));
  let st; try { st = statSync(f); } catch { /* not a public file */ }
  if (!st?.isFile()) return next();
  res.setHeader('content-length', st.size);
  createReadStream(f, { highWaterMark: 1 << 20 }).pipe(res);
}

/** Time per function on the main thread, split by whether it ran inside one of the long tasks. */
function summarise(profile, offset, from, to) {
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const parent = new Map();
  for (const n of profile.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
  const self = new Map(), total = new Map();
  let t = profile.startTime;
  profile.samples.forEach((id, i) => {
    t += profile.timeDeltas[i];
    const at = t / 1000 - offset, dt = (profile.timeDeltas[i + 1] ?? 0) / 1000;
    if (at < from || at > to) return;
    const seen = new Set();
    for (let n = id, first = true; n !== undefined; n = parent.get(n), first = false) {
      const f = byId.get(n).callFrame;
      if (/^\((root|program|idle)\)$/.test(f.functionName) && !(first && f.functionName === '(program)')) continue;
      const key = `${f.functionName || '(anonymous)'} ${f.url.replace(/^.*?\/(src|node_modules|assets)\//, '$1/').replace(/\?.*/, '')}${f.lineNumber >= 0 ? `:${f.lineNumber + 1}` : ''}`;
      if (first) self.set(key, (self.get(key) ?? 0) + dt);
      if (!seen.has(key)) total.set(key, (total.get(key) ?? 0) + dt);
      seen.add(key);
    }
  });
  const top = (m, n) => [...m].sort((a, b) => b[1] - a[1]).slice(0, n);
  return { self: top(self, 14), total: top(total, 16) };
}

/** Length of the union of intervals: time during which at least one of them was running. */
function busy(list) {
  let sum = 0, end = -1;
  for (const s of [...list].sort((a, b) => a.from - b.from)) { if (s.to <= end) continue; sum += s.to - Math.max(s.from, end); end = s.to; }
  return sum;
}
const ms = (x) => String(Math.round(x)).padStart(6);

const unlock = await (flag('time') ? lockExclusive : lockShared)('start-up profile');
let server;
try {
  const common = { root, configFile: path.join(root, 'vite.config.ts'), logLevel: 'error', cacheDir: path.join(tmp, 'vite') };
  if (flag('built')) {
    const outDir = path.join(tmp, 'dist');
    await build({ ...common, publicDir: false, build: { outDir, emptyOutDir: true } });
    server = await preview({ ...common, publicDir: false, build: { outDir }, plugins: [logger], preview: { host: '127.0.0.1', port: 0 } });
  } else {
    server = await createServer({ ...common, plugins: [logger], server: { host: '127.0.0.1', port: 0, hmr: false, watch: null, fs: { strict: false } } });
    await server.listen();
  }
  const url = `${server.resolvedUrls.local[0]}?${value('query', '')}`;
  const runs = [];
  for (let i = 0; i < Number(value('runs', '3')); i++) runs.push(await measure(url, path.join(tmp, `profile${i}`), flag('warm')));
  runs.sort((a, b) => a.ready - b.ready);
  const r = runs[runs.length >> 1];
  console.log(`ready after ${runs.map((x) => Math.round(x.ready)).join(', ')} ms${r.error ? `   ERROR ${r.error}` : ''}`);
  if (r.errors.length) console.log('page errors:', r.errors.slice(0, 5));

  const kinds = {
    'page code (js, wgsl, css)': r.files.filter((f) => !/\.(hz|gz|webp|glb|bin|json|jpg|png|ogg|mp3|m4a|wav|ktx2?|woff2?)(\?|$)/.test(f.name)),
    'world data': r.files.filter((f) => f.name.includes('/world/')),
    'other data': r.files.filter((f) => /\.(gz|webp|glb|bin|json|jpg|png|ogg|mp3|m4a|wav|ktx2?|woff2?)(\?|$)/.test(f.name) && !f.name.includes('/world/')),
    'adapter and device': r.spans.filter((s) => s.kind === 'device'),
    pipelines: r.spans.filter((s) => s.kind.startsWith('pipeline')),
    'main thread tasks over 50 ms': r.spans.filter((s) => s.kind === 'long task'),
  };
  console.log('\n  start    end   busy  count      MB  what');
  for (const [name, list] of Object.entries(kinds)) {
    if (!list.length) continue;
    const mb = list.reduce((s, f) => s + (f.bytes ?? 0), 0) / 1e6;
    console.log(`${ms(Math.min(...list.map((s) => s.from)))} ${ms(Math.max(...list.map((s) => s.to)))} ${ms(busy(list))} ${ms(list.length)} ${mb ? mb.toFixed(1).padStart(7) : '       '}  ${name}`);
  }
  for (const m of r.marks) console.log(`${ms(m.at)}                              ${m.name}`);

  const slowest = (title, list, n) => {
    console.log(`\n${title}`);
    for (const s of [...list].sort((a, b) => b.to - b.from - (a.to - a.from)).slice(0, flag('all') ? 999 : n)) console.log(`${ms(s.from)} ${ms(s.to)} ${ms(s.to - s.from)}  ${s.kind ? `${s.kind}: ` : ''}${s.name}`);
  };
  slowest('slowest pipelines (start, end, ms)', kinds.pipelines, 14);
  slowest('main thread tasks over 50 ms', kinds['main thread tasks over 50 ms'], 10);
  slowest('slowest files', r.files, 8);
  const cpu = summarise(r.profile, r.offset, 0, r.ready);
  console.log('\nmain thread by function, ms with everything it calls');
  for (const [k, v] of cpu.total) console.log(`${ms(v)}  ${k}`);
  console.log('\nmain thread by function, ms of its own');
  for (const [k, v] of cpu.self) console.log(`${ms(v)}  ${k}`);
  for (const t of [...kinds['main thread tasks over 50 ms']].sort((a, b) => b.to - b.from - a.to + a.from).slice(0, 3)) {
    console.log(`\ninside the task from ${Math.round(t.from)} to ${Math.round(t.to)} ms`);
    for (const [k, v] of summarise(r.profile, r.offset, t.from, t.to).total.filter(([, v]) => v > 4).slice(0, 12)) console.log(`${ms(v)}  ${k}`);
  }
} finally {
  await server?.close?.();
  await unlock();
  rmSync(tmp, { recursive: true, force: true });
}
process.exit(0);
