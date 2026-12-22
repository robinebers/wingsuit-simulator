// Opens the game (or the mock page) in headless Chrome and gives tools a safe handle on it.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { SourceMap } from 'node:module';
import puppeteer from 'puppeteer-core';
import { P, PageError, S, UserError, dim, note, onEnd, onFatal, red, sleep, warn, withTimeout, yellow } from './common.mjs';
import { decodePng, fromCanvas } from './img.mjs';
import { inpage } from './inpage.js';
import { freeSlot, lockExclusive, lockShared, slotKind } from './lock.mjs';

const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const FLAGS = [
  '--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=WebGPU', '--enable-dawn-features=allow_unsafe_apis',
  '--enable-webgpu-developer-features', // GPU timestamps with full resolution
  '--force-color-profile=srgb', '--hide-scrollbars', '--mute-audio', '--autoplay-policy=no-user-gesture-required',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  '--no-first-run', '--no-default-browser-check', '--js-flags=--expose-gc',
];
const UNCAPPED = ['--disable-frame-rate-limit', '--disable-gpu-vsync'];

/** Options every tool that opens the app understands. */
export const APP_OPTIONS = {
  size: { type: 'size', def: [1728, 1117], arg: 'WxH', help: 'viewport in CSS pixels' },
  dpr: { type: 'num', def: 1, arg: 'n', help: 'device pixel ratio' },
  query: { type: 'str', arg: '"a=1&b=2"', help: 'extra URL parameters' },
  auto: { type: 'str', arg: 'name', help: 'autopilot (?auto=)' },
  debug: { type: 'str', arg: 'buffer', help: 'show a debug buffer (?debug=)' },
  off: { type: 'str', arg: 'a,b', help: 'switch modules off (?off=)' },
  only: { type: 'str', arg: 'a,b', help: 'run only these modules (?only=)' },
  scale: { type: 'num', arg: 'n', help: 'render scale (?scale=)' },
  weather: { type: 'str', arg: 'id', help: 'weather preset (?weather=): sunny, broken, flurries, snow, storm, clearing, golden' },
  sun: { type: 'vec', len: 2, arg: 'az,el', help: 'sun azimuth and elevation in degrees' },
  phase: { type: 'str', arg: 'name', help: 'setPhase() before the first frame' },
  url: { type: 'str', arg: 'http://..', help: 'use this running server instead of starting one' },
  page: { type: 'str', arg: '/path.html', help: 'open another page of the project, for example your own test page' },
  mock: { type: 'bool', def: false, help: 'open the built-in test page instead of the game' },
  timeout: { type: 'num', def: 240, arg: 's', help: 'give up after this many seconds (waiting for a GPU slot not included)' },
  'ready-timeout': { type: 'num', def: 90, arg: 's', help: 'how long the app may take until window.__wing.ready' },
  'no-lock': { type: 'bool', def: false, help: 'do not wait for a GPU slot (only for a page that hardly uses the GPU)' },
  warnings: { type: 'bool', def: false, help: 'print console warnings too' },
};

// ---------------------------------------------------------------------------------------------- dev server

async function startVite(log) {
  const { createServer, createLogger } = await import('vite');
  const base = createLogger('warn', { allowClearScreen: false });
  const cacheDir = path.join(S, 'tmp', `vite-${process.pid}`);
  const listeners = () => [[process, 'SIGTERM'], [process.stdin, 'end']].map(([t, e]) => [t, e, t.listeners(e)]);
  const before = listeners();
  const server = await createServer({
    root: P,
    appType: 'mpa', // a missing file must be a 404 and not index.html with status 200
    clearScreen: false,
    cacheDir,
    customLogger: { ...base, info() {}, warn: (m) => log.add('server', 'warning', m), warnOnce: (m) => log.add('server', 'warning', m), error: (m) => log.add('server', 'error', m) },
    // Other agents edit files while we work: no watching and no hot reload in the middle of a screenshot.
    server: { host: '127.0.0.1', port: 20000 + (process.pid % 30000), strictPort: false, hmr: false, watch: null, open: false, forwardConsole: false, fs: { allow: [P, S] } },
    optimizeDeps: { noDiscovery: true, include: [] },
    // mergeConfig ignores null, so switch the watcher of the project's own config off here.
    plugins: [{ name: 'tool-no-watch', configResolved(c) { c.server.watch = null; } }],
  });
  // Vite wants to exit by itself on SIGTERM, which would cut our own clean-up short.
  listeners().forEach(([t, e, now], i) => now.filter((l) => !before[i][2].includes(l)).forEach((l) => t.removeListener(e, l)));
  const net = { inflight: 0, last: Date.now(), count: 0 };
  server.httpServer.prependListener('request', (_, res) => {
    net.inflight++; net.count++; net.last = Date.now();
    res.once('close', () => { net.inflight--; net.last = Date.now(); });
  });
  const close = onEnd(async () => { server.httpServer.closeAllConnections?.(); await server.close(); fs.rmSync(cacheDir, { recursive: true, force: true }); });
  await server.listen();
  return { url: `http://127.0.0.1:${server.httpServer.address().port}`, net, server, close };
}

/** Receives raw frames from the page. Much faster than passing pixels through the DevTools connection. */
async function startIngest() {
  const waiting = new Map(), self = { onStream: null };
  const srv = http.createServer({ keepAliveTimeout: 0, requestTimeout: 0 }, (q, r) => {
    r.setHeader('access-control-allow-origin', '*'); r.setHeader('access-control-allow-headers', '*'); r.setHeader('cross-origin-resource-policy', 'cross-origin');
    if (q.method !== 'POST') { r.end(); return; }
    const u = new URL(q.url, 'http://x'), id = u.searchParams.get('id'), n = Number(q.headers['content-length']);
    const buf = n ? Buffer.allocUnsafe(n) : null, parts = [];
    let at = 0;
    q.on('data', (c) => { if (buf) at += c.copy(buf, at); else parts.push(c); });
    q.on('end', () => {
      const p = u.searchParams, frame = { w: Number(p.get('w')), h: Number(p.get('h')), format: p.get('format'), space: p.get('space'), data: buf ?? Buffer.concat(parts) };
      // A streamed frame is answered only when it has been used, which slows the page down to our speed.
      if (u.pathname === '/stream') { if (self.onStream) self.onStream(Number(p.get('i')), frame).then(() => r.end('ok')); else { r.statusCode = 410; r.end(); } return; }
      r.end('ok');
      const w = waiting.get(id); waiting.delete(id);
      w?.(frame);
    });
  });
  await new Promise((ok) => srv.listen(0, '127.0.0.1', ok));
  const close = onEnd(() => { srv.closeAllConnections?.(); srv.close(); });
  return Object.assign(self, { url: `http://127.0.0.1:${srv.address().port}`, close, expect: (id) => new Promise((ok) => waiting.set(id, ok)) });
}

// ------------------------------------------------------------------------------------------------- problems

/** Collects errors and warnings, merges repeats and prints them once. */
class Log {
  constructor() { this.items = new Map(); this.where = ''; }
  add(kind, level, text) {
    text = String(text).replace(/\x1b\[[0-9;]*m/g, '').trim();
    if (!text) return;
    const key = level + text.replace(/^GPU\w*Error: /, '').replace(/\d+/g, '#').slice(0, 400); // the app may log the same error itself
    const it = this.items.get(key);
    if (it) it.count++; else this.items.set(key, { kind, level, text, count: 1, where: this.where });
  }
  list(level) { return [...this.items.values()].filter((i) => i.level === level); }
  get errors() { return this.list('error'); }
  /** Prints everything and returns the number of distinct errors. */
  print({ warnings = false } = {}) {
    const w = this.list('warning');
    for (const i of warnings ? w : []) console.error(yellow(`warning ${i.kind}${i.count > 1 ? ` x${i.count}` : ''}: `) + i.text);
    if (!warnings && w.length) note(dim(`${w.length} console warnings, show them with --warnings`));
    const e = this.errors;
    for (const i of e.slice(0, 25)) console.error(red(`ERROR ${i.kind}${i.count > 1 ? ` x${i.count}` : ''}${i.where ? ` (first at ${i.where})` : ''}: `) + (i.text.length > 3000 ? i.text.slice(0, 3000) + ' ...' : i.text));
    if (e.length > 25) console.error(red(`... and ${e.length - 25} more distinct errors`));
    return e.length;
  }
}

/** Turns http://127.0.0.1:1234/src/a.ts?x:10:5 into src/a.ts:<original line>:<column> with Vite's source maps. */
async function mapStack(text, base, server) {
  const re = /(https?:\/\/[^\s)]+?)(\?[^\s):]*)?:(\d+):(\d+)/g;
  const maps = new Map();
  for (const m of text.matchAll(re)) {
    if (!m[1].startsWith(base) || maps.has(m[1])) continue;
    const mod = await server?.moduleGraph.getModuleByUrl(m[1].slice(base.length)).catch(() => null);
    const map = mod?.transformResult?.map;
    try { maps.set(m[1], map?.mappings ? new SourceMap(map) : null); } catch { maps.set(m[1], null); }
  }
  return text.replace(re, (all, url, q, l, c) => {
    if (!url.startsWith(base)) return all;
    const e = maps.get(url)?.findEntry(Number(l) - 1, Number(c) - 1);
    return url.slice(base.length + 1) + (e?.originalLine !== undefined ? `:${e.originalLine + 1}:${e.originalColumn + 1}` : `:${l}:${c}`);
  });
}

/** Who touched the file named in a server error, so that an agent sees whether it is somebody else's work in progress. */
function ageOfFiles(text) {
  const out = [];
  for (const m of new Set(text.match(new RegExp(`${P}/(?!node_modules)[^\\s:'"?)]+`, 'g')) ?? [])) {
    const st = fs.statSync(m, { throwIfNoEntry: false });
    if (st?.isFile()) out.push(`${path.relative(P, m)} was saved ${Math.round((Date.now() - st.mtimeMs) / 1000)} s ago`);
  }
  return out.length ? `\n  (${out.join(', ')})` : '';
}

// ------------------------------------------------------------------------------------------------------ app

/** Files under src that were saved in the last minutes, newest first: errors often come from somebody's work in progress. */
function recentChanges(minutes = 5) {
  const out = [], now = Date.now();
  const walk = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const f = path.join(d, e.name); if (e.isDirectory()) walk(f); else { const s = (now - fs.statSync(f).mtimeMs) / 1000; if (s < minutes * 60) out.push([s, path.relative(P, f)]); } } };
  try { walk(path.join(P, 'src')); } catch { /* a file vanished meanwhile */ }
  return out.sort((a, b) => a[0] - b[0]);
}

let frameId = 0, openPages = 0;

/** The GPU was so busy that macOS gave up on one of our command buffers. Not the fault of the page. */
const GPU_TIMEOUT = /device lost[\s\S]*time(d )?out/i;

/**
 * The way to use a page: waits for a GPU slot, opens the page, runs body(app), prints nothing, closes the page and gives the
 * slot back. Do image maths, encoding and sheets afterwards. If the GPU timed out, everything is done once more, so body
 * must start from scratch each time. Returns { app, result, error }; then call app.report() for the messages and exit code.
 */
export async function gpuSession(o, opts, body) {
  for (let n = 1; ; n++) {
    const app = await openApp(o, n > 1 ? { ...opts, extraQuery: { ...opts.extraQuery, try: n } } : opts);
    let result, error;
    try { result = await body(app); } catch (e) { error = e; }
    await app.end();
    if (n > 1 || !app.log.errors.some((i) => GPU_TIMEOUT.test(i.text))) return { app, result, error };
    warn('the GPU timed out and the page lost its device (too much work at once on this machine). Trying the whole run once more');
  }
}

/**
 * Starts server and browser in a GPU slot, opens the page and waits for window.__wing.ready.
 * Returns { page, browser, log, apply, step, settle, grab, screenshot, call, stats, finish }.
 * finish() (or close()) closes the page and gives the slot back.
 * still: true freezes the app the moment it is ready and before it drew anything, so that every run starts from exactly the same state.
 */
export async function openApp(o, { uncapped = false, hud = false, tap = true, pace = false, still = false, extraQuery = {}, flags = [] } = {}) {
  const log = new Log();
  let t0 = Date.now();
  const vite = o.url ? null : await startVite(log);
  const base = (o.url ?? vite.url).replace(/\/$/, '');
  const ingest = await startIngest();

  const where = o.mock ? '/tools/shot/mock/index.html' : o.page ? '/' + o.page.replace(/^\//, '').replace(/^public\//, '') : '/';
  if (!o.url && where === '/' && !fs.existsSync(path.join(P, 'index.html'))) throw new UserError('the game has no index.html yet. Use --mock to try the tools or --page /path/to/your-test-page.html');
  const url = new URL(base + where);
  const set = (k, v) => { if (v !== undefined && v !== null && v !== false) url.searchParams.set(k, v === true ? '' : v); };
  if (!hud) set('nohud', true);
  set('still', still); set('pace', 'off'); // the same state and the same number of pixels in every run
  set('auto', o.auto); set('debug', o.debug); set('off', o.off); set('only', o.only);
  if (o.weather && !/,|^all$/.test(o.weather)) set('weather', o.weather); set('scale', o.scale);
  if (o.mock && fs.existsSync(path.join(S, 'raw/shot/terrain.json'))) set('terrain', `/@fs${S}/raw/shot/terrain.json`);
  for (const [k, v] of Object.entries(extraQuery)) set(k, v);
  for (const [k, v] of new URLSearchParams(o.query ?? '')) url.searchParams.set(k, v);

  // The slot is taken as late as possible and held only while the page is open.
  if (!o['no-lock'] && !slotKind()) await lockShared(path.basename(process.argv[1] ?? 'script'));
  t0 = Date.now();
  openPages++;
  const browser = await puppeteer.launch({
    executablePath: CHROME, headless: true,
    pipe: true, // Chrome quits by itself when this process dies, even after kill -9
    handleSIGINT: false, handleSIGTERM: false, handleSIGHUP: false,
    protocolTimeout: 3600e3,
    defaultViewport: { width: o.size[0], height: o.size[1], deviceScaleFactor: o.dpr },
    args: [...FLAGS, ...(uncapped ? UNCAPPED : []), ...flags, `--window-size=${o.size[0]},${o.size[1]}`],
  });
  let closing = false;
  const pid = browser.process()?.pid;
  const closeBrowser = onEnd(async () => {
    closing = true;
    await Promise.race([browser.close().catch(() => {}), sleep(2500)]);
    try { process.kill(-pid, 'SIGKILL'); } catch { /* already gone, as it should be */ }
  });

  const page = (await browser.pages())[0] ?? (await browser.newPage());
  let crash;
  const crashed = new Promise((_, rej) => { crash = rej; });
  crashed.catch(() => {});
  browser.on('disconnected', () => { if (!closing) crash(new UserError('Chrome closed unexpectedly')); });
  page.on('error', (e) => crash(new UserError(`the page crashed: ${e.message}`)));

  const pending = new Set();
  const later = (p) => { pending.add(p); p.catch(() => {}).finally(() => pending.delete(p)); };
  const isIcon = (s) => /favicon\.ico/.test(s ?? '');
  page.on('console', (m) => {
    const type = m.type() === 'warn' ? 'warning' : m.type();
    if (type !== 'error' && type !== 'warning') { if (o.verbose) note(dim(`console.${type}: ${m.text()}`)); return; }
    const loc = m.location();
    if (isIcon(loc?.url)) return;
    later((async () => {
      const parts = m.args().length ? m.args().map((a) => { const r = a.remoteObject(); return r.type === 'string' ? r.value : r.subtype === 'error' || r.type === 'function' ? r.description : r.value !== undefined ? String(r.value) : r.preview ? JSON.stringify(Object.fromEntries(r.preview.properties.map((p) => [p.name, p.value]))) : (r.description ?? r.type); }) : [m.text()];
      let text = parts.join(' '), kind = 'console';
      const tag = /^\[(webgpu|wgsl|tools)\] /.exec(text);
      if (tag) { kind = tag[1]; text = text.slice(tag[0].length); }
      else if (/^Failed to load resource/.test(text)) { kind = 'network'; text += ` ${loc?.url ?? ''}`; }
      else if (loc?.url && !/\n\s+at /.test(text)) text += `\n    at ${loc.url}:${(loc.lineNumber ?? 0) + 1}:${(loc.columnNumber ?? 0) + 1}`;
      log.add(kind, type, await mapStack(text, base, vite?.server));
    })());
  });
  page.on('pageerror', (e) => later((async () => log.add('exception', 'error', await mapStack(e?.stack ?? String(e?.message ?? e), base, vite?.server)))()));
  let outside = 0;
  if (!vite) { page.on('request', () => outside++); page.on('requestfinished', () => outside--); page.on('requestfailed', () => outside--); }
  page.on('requestfailed', (r) => { if (!closing && !isIcon(r.url()) && r.failure()?.errorText !== 'net::ERR_ABORTED') log.add('network', 'error', `${r.failure()?.errorText} ${r.url().replace(base, '')}`); });

  await page.evaluateOnNewDocument(`(${inpage})(${JSON.stringify({ ingest: ingest.url, tap, pace, seed: 12345 })})`);
  /** Runs a function in the page. Gives up when the page hangs or crashes; an exception keeps its stack from the page. */
  const ev = async (what, ms, fn, ...a) => {
    const code = `(async () => { try { return { v: await (${fn})(...${JSON.stringify(a)}) }; } catch (e) { return { e: String(e?.stack || e?.message || e) }; } })()`;
    const r = await withTimeout(Promise.race([page.evaluate(code), crashed]), ms, what);
    if (r.e !== undefined) throw new PageError(`${what} failed in the page: ${await mapStack(r.e.replace(/^\s+at .*__puppeteer_evaluation_script.*$/gm, '').trimEnd(), base, vite?.server)}`);
    return r.v;
  };

  const res = await withTimeout(Promise.race([page.goto(url.href, { waitUntil: 'domcontentloaded', timeout: 0 }), crashed]), Math.max(10, o['ready-timeout']) * 1000, `opening ${url.pathname} (a script may be stuck in an endless loop)`);
  if (res && res.status() >= 400) throw new UserError(`${url.pathname} answered with status ${res.status()}`);

  // Wait until the app is ready. Say what is missing instead of hanging.
  const readyMs = o['ready-timeout'] * 1000;
  const state = await ev('window.__wing.ready', readyMs + 5000, async (ms, still) => {
    const t = performance.now(), left = () => ms - (performance.now() - t);
    while (!window.__wing) { if (left() < 0 || (left() < ms - 15000 && document.readyState === 'complete')) return { missing: true }; await new Promise((r) => setTimeout(r, 30)); }
    try {
      const r = await Promise.race([Promise.resolve(window.__wing.ready).then(() => { if (still) window.__wing.freeze?.(true); return 'ok'; }), new Promise((ok) => setTimeout(() => ok('slow'), Math.max(0, left())))]);
      if (r === 'slow') return { slow: true, error: window.__wing.error };
      await Promise.race([window.__wing.complete, new Promise((ok) => setTimeout(ok, Math.max(0, left())))]); // modules that joined after the first picture
    } catch (e) { return { error: e?.stack ?? String(e) }; }
    return { error: window.__wing.error };
  }, readyMs, still);
  if (state.missing) log.add('app', 'error', 'window.__wing does not exist (see docs/TOOLS.md, "What the page must provide")');
  if (state.slow) log.add('app', 'error', `window.__wing.ready did not resolve within ${o['ready-timeout']} s`);
  if (state.error) log.add('app', 'error', `window.__wing.error: ${await mapStack(state.error, base, vite?.server)}`);
  const app = {
    page, browser, log, ingest, base, url: url.href, readyMs: Date.now() - t0, ok: !state.missing && !state.slow && !state.error, server: vite?.server,
    ev,
    call: (name, ...a) => ev(`__wing.${name}()`, 60e3, (n, args) => window.__wingTools.call(n, ...args), name, a),
    apply: (view) => ev('setting up the view', 60e3, (v) => window.__wingTools.applyView(v), view),
    step: (frames, dt = 1 / 60) => ev(`__wing.step(${dt.toFixed(4)}, ${frames})`, 30e3 + frames * 1000, (d, n) => window.__wingTools.step(d, n), dt, frames),
    /** Starts a scripted flight or explains why that is not possible. */
    async auto(name) {
      const r = await ev('__wing.playAutopilot()', 60e3, (n) => window.__wingTools.auto(n), name);
      if (r === 'missing') throw new UserError('the app has no playAutopilot(). Use a camera path instead: --fly (clip.mjs --list)');
      if (r === 'unknown') throw new UserError(`the app does not know the flight "${name}" (see src/sim/lines.ts). Use a camera path instead: --fly (clip.mjs --list)`);
    },
    stats: () => ev('__wing.stats()', 10e3, () => window.__wingTools.stats()),
    memory: () => ev('GPU memory', 10e3, () => window.__wingTools.memory()),
    /** The final frame as { w, h, data: RGBA }, with { hdr } when the canvas is HDR. raw: true leaves the canvas format. */
    async grab(raw = false) {
      const id = String(++frameId), got = ingest.expect(id);
      await ev('__wing.capture()', 60e3, (i) => window.__wingTools.grab(i), id);
      const f = await withTimeout(got, 10e3, 'receiving the frame');
      return raw ? f : fromCanvas(f);
    },
    /** The whole page with HUD, as the player sees it. raw: true gives { png } to decode later. */
    async screenshot(raw = false) {
      const png = await withTimeout(Promise.race([page.screenshot({ type: 'png', optimizeForSpeed: true, captureBeyondViewport: false }), crashed]), 60e3, 'page screenshot');
      return raw ? { png: Buffer.from(png) } : decodePng(Buffer.from(png));
    },
    /**
     * Steps until everything for the current camera is there: nothing pending in the modules, no request running for a moment, and
     * __wing.idle() if the app has it. Returns how many seconds it took, or -1 when it gave up.
     */
    async settle(maxS = 20) {
      const t = Date.now(), left = () => maxS * 1000 - (Date.now() - t);
      if (await ev('__wing.idle', 5e3, () => window.__wingTools.has('idle'))) await withTimeout(app.call('idle'), maxS * 1000, '__wing.idle()').catch(() => {});
      const busy = () => (vite ? vite.net.inflight > 0 || Date.now() - vite.net.last < 150 : outside > 0);
      for (;;) {
        const r = await ev('settling', maxS * 1000 + 30e3, (ms) => window.__wingTools.settle(ms), Math.max(100, left()));
        if (!r.pending && !busy()) return (Date.now() - t) / 1000;
        if (left() <= 0) {
          warn(`not ready: ${[...r.waitingFor.map((w) => w.join(' ')), ...(busy() ? ['requests'] : [])].join(', ')}`);
          return -1;
        }
        await sleep(20);
      }
    },
    /**
     * For measuring: gives the normal slot back, waits until nobody else uses the GPU, runs fn and lets the others go on. The page
     * is loaded before that and stands still while it waits, so the machine is blocked for the measurement only.
     */
    async alone(name, fn) {
      await app.call('freeze', true);
      if (slotKind() === 'shared') await freeSlot();
      const free = await lockExclusive(name);
      try { return await fn(); } finally { await free(); }
    },
    /** Collects what the page still has to say, closes it and gives the GPU slot back. */
    async end() {
      if (app.closed) return;
      await sleep(50); // errors of the last frame arrive a little later
      await Promise.race([Promise.allSettled([...pending]), sleep(5000)]);
      app.info = await ev('page info', 5e3, () => ({ missing: Object.keys(window.__wingTools.missing), notes: window.__wingTools.notes })).catch(() => null);
      await app.close();
    },
    /** Prints all problems once. Returns the exit code: 0 clean, 1 with errors. */
    report() {
      if (app.reported === undefined) {
        if (app.info?.missing.length) warn(`the page does not implement __wing.${app.info.missing.join(', __wing.')} - worked around it as well as possible`);
        for (const n of app.info?.notes ?? []) note(n);
        for (const i of log.errors) if (i.kind === 'server') i.text += ageOfFiles(i.text);
        app.reported = log.print({ warnings: o.warnings }) ? 1 : 0;
        const recent = app.reported && !o.mock ? recentChanges() : [];
        if (recent.length) note(`changed in the last 5 minutes: ${recent.slice(0, 8).map(([s, f]) => `${f} (${Math.round(s)} s ago)`).join(', ')}${recent.length > 8 ? ` and ${recent.length - 8} more` : ''}. If the error is not yours, go on with --off <module>`);
      }
      return log.errors.length ? 1 : 0;
    },
    /** end() and report() in one. */
    async finish() { await app.end(); return app.report(); },
    async close() {
      if (app.closed) return;
      app.closed = true;
      await closeBrowser();
      if (--openPages === 0 && slotKind() === 'shared') await freeSlot(); // an exclusive lock is given back by the one who took it
      await vite?.close(); await ingest.close();
    },
  };
  onFatal(() => app.finish());
  return app;
}
