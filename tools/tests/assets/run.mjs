// Runs asset pipeline tests in real headless Chrome and prints the results as JSON lines.
//
// usage: node tools/tests/assets/run.mjs <test>[:key=value,...] ... [--built] [--plain] [--memory] [--trace] [--time] [--shots=dir] [--data=dir]
//        node tools/tests/assets/run.mjs list
//
//   --built    bundle with `vite build` first and serve the bundle, to prove that workers and WGSL survive production
//   --plain    launch Chrome without any WebGPU flags, the way a visitor has it
//   --memory   sample the footprint of Chrome's GPU process and renderers while the tests run
//   --trace    record a trace and list the longest tasks of the main thread
//   --shots    directory for the images a test hands back
//
//   --data     folder that make_test_data.py wrote, default is raw/assets/world in the scratch directory
//   --time     take the machine-wide GPU lock for this run alone. Use it whenever a number of milliseconds matters
//
// The project's own files are served from public/ under /world/ as in the real app. Everything started here is closed again.
import { execFile } from 'node:child_process';
import { createReadStream, createWriteStream, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import puppeteer from 'puppeteer-core';
import { build, createServer, preview } from 'vite';
import { S } from '../../shot/lib/common.mjs';
import { lockExclusive, lockShared } from '../../shot/lib/lock.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const project = path.resolve(here, '../../..');
const args = process.argv.slice(2);
const flag = (n) => args.some((a) => a === `--${n}`);
const value = (n) => args.find((a) => a.startsWith(`--${n}=`))?.slice(n.length + 3);
const tests = args.filter((a) => !a.startsWith('--'));
const data = value('data') ?? process.env.WING_TEST_DATA ?? path.join(S, 'raw/assets/world');
const cache = path.join(tmpdir(), `wingsuit-assets-${process.pid}`);

/** Serves the test data, plus /flaky/ and /missing/ routes for the error handling tests. */
const dataPlugin = () => {
  const seen = new Map();
  const handler = (req, res, next) => {
    const url = new URL(req.url, 'http://x');
    if (req.method === 'POST' && /^\/dump\/[\w.-]+$/.test(url.pathname)) { // results for checks outside the browser
      const dir = path.join(data, '..', 'dump');
      mkdirSync(dir, { recursive: true });
      return req.pipe(createWriteStream(path.join(dir, path.basename(url.pathname)))).on('finish', () => res.end('ok'));
    }
    if (!url.pathname.startsWith('/testdata/')) return next();
    let rel = decodeURIComponent(url.pathname.slice('/testdata/'.length));
    if (rel.startsWith('flaky/')) { // fails twice, then works
      rel = rel.slice(6);
      const n = (seen.get(req.url) ?? 0) + 1;
      seen.set(req.url, n);
      if (n <= 2) { res.statusCode = 503; return res.end('try later'); }
    }
    const file = path.join(data, rel);
    if (!file.startsWith(data) || !existsSync(file)) { res.statusCode = 404; return res.end('not found'); }
    let size = statSync(file).size;
    res.setHeader('content-type', 'application/octet-stream');
    res.setHeader('cache-control', 'no-store');
    if (url.searchParams.has('cut')) { // announces the full length, then drops the connection half way
      res.setHeader('content-length', size);
      return createReadStream(file, { end: size >> 1 }).on('end', () => res.destroy()).pipe(res, { end: false });
    }
    res.setHeader('content-length', size);
    createReadStream(file, { highWaterMark: 1 << 20 }).pipe(res);
  };
  return {
    name: 'test-data',
    configureServer: (s) => { s.middlewares.use(handler); },
    configurePreviewServer: (s) => { s.middlewares.use(handler); },
  };
};

const common = {
  configFile: false,
  root: here,
  logLevel: 'warn',
  publicDir: path.join(project, 'public'),
  cacheDir: path.join(cache, 'vite'),
  plugins: [dataPlugin()],
  worker: { format: 'es' },
};

const unlock = await (flag('time') ? lockExclusive : lockShared)('asset tests');
let server, browser, sampler;
try {
  let base;
  if (flag('built')) {
    const outDir = path.join(cache, 'dist');
    await build({ ...common, publicDir: false, build: { outDir, emptyOutDir: true, target: 'esnext' } });
    server = await preview({ ...common, build: { outDir }, preview: { host: '127.0.0.1', port: 0 } });
    base = server.resolvedUrls.local[0];
  } else {
    server = await createServer({
      ...common,
      server: { host: '127.0.0.1', port: 0, hmr: false, watch: null, fs: { allow: [project] } },
    });
    await server.listen();
    base = server.resolvedUrls.local[0];
  }
  browser = await puppeteer.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true,
    protocolTimeout: 600000,
    args: flag('plain') ? [] : [
      '--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=WebGPU',
      '--enable-dawn-features=allow_unsafe_apis', '--enable-precise-memory-info',
    ],
  });
  if (flag('memory')) sampler = startSampler(browser.process().pid);

  for (const spec of tests.length ? tests : ['list']) {
    const [name, params = ''] = spec.split(':');
    const page = await browser.newPage();
    const log = [];
    page.on('console', (m) => { if (m.type() !== 'debug') log.push(`${m.type()}: ${m.text()}`); });
    page.on('pageerror', (e) => log.push(`pageerror: ${e.stack ?? e}`));
    const q = new URLSearchParams({ t: name, ...Object.fromEntries(params.split(',').filter(Boolean).map((p) => p.split('='))) });
    if (flag('trace')) await page.tracing.start({ categories: ['toplevel', 'devtools.timeline', 'v8', 'v8.execute', 'disabled-by-default-v8.gc', 'blink', 'gpu', '__metadata'] });
    if (sampler) await new Promise((r) => setTimeout(r, 300));
    await page.goto(`${base}?${q}`);
    sampler?.reset();
    await page.waitForFunction('window.__result !== undefined', { timeout: 600000, polling: 100 });
    const result = await page.evaluate('window.__result');
    if (flag('trace')) result.longTasks = longTasks(Buffer.from(await page.tracing.stop()).toString());
    for (const s of result.images ?? []) {
      const dir = value('shots') ?? path.join(cache, 'shots');
      mkdirSync(dir, { recursive: true });
      const f = path.join(dir, `${s.name}.png`);
      writeFileSync(f, Buffer.from(s.data.split(',')[1], 'base64'));
      s.data = f;
    }
    if (sampler) result.memory = sampler.read();
    console.log(JSON.stringify({ test: spec, ...result }, null, 1));
    // Resources that fail on purpose in the error tests also show up here, so only print the log when it can matter.
    if (log.length && !(result.ok && result.expectErrors)) console.log(log.slice(0, 40).join('\n'));
    if (!result.ok) process.exitCode = 1;
    await page.close();
  }
} finally {
  sampler?.stop();
  await browser?.close();
  await (server?.close?.() ?? server?.httpServer?.close());
  await unlock();
}
process.exit(process.exitCode ?? 0);

/**
 * Physical footprint of the GPU process and the renderers from the kernel, sampled as fast as `footprint` can. Reports the
 * level before the test and the highest one during it, split by what the memory is.
 */
function startSampler(pid) {
  const run = promisify(execFile);
  let samples = [], live = true, t0 = Date.now();
  const read = async () => {
    const { stdout } = await run('ps', ['-axo', 'pid=,ppid=,command=']).catch(() => ({ stdout: '' }));
    const kids = stdout.split('\n').map((l) => l.trim().match(/^(\d+)\s+(\d+)\s+(.*)$/)).filter((m) => m && +m[2] === pid);
    const sum = {};
    await Promise.all(kids.map(async ([, p, , cmd]) => {
      const kind = { 'gpu-process': 'gpu', renderer: 'renderer' }[cmd.match(/--type=([\w-]+)/)?.[1]];
      if (!kind) return;
      const { stdout: f } = await run('footprint', ['-p', p]).catch(() => ({ stdout: '' }));
      const mb = (n, u) => +n * ({ KB: 1 / 1024, MB: 1, GB: 1024 }[u] ?? 0);
      const total = f.match(/Footprint:\s+([\d.]+)\s+(\w+)/i);
      if (total) sum[kind] = (sum[kind] ?? 0) + mb(total[1], total[2]);
      for (const l of f.matchAll(/^\s*([\d.]+)\s+(KB|MB|GB)\s+[\d.]+\s+\w+\s+[\d.]+\s+\w+\s+\d+\s+(.+)$/gm)) {
        const v = mb(l[1], l[2]);
        if (v > 20 && !/total/i.test(l[3])) sum[`${kind}: ${l[3].trim()}`] = (sum[`${kind}: ${l[3].trim()}`] ?? 0) + v;
      }
    }));
    return sum;
  };
  (async () => { while (live) { const at = Date.now() - t0; samples.push({ at, ...await read() }); } })();
  const round = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Math.round(v)]));
  return {
    reset: () => { samples = []; t0 = Date.now(); },
    read: () => {
      const all = samples.filter((x) => x.gpu && x.renderer);
      if (!all.length) return {};
      const top = all.reduce((a, b) => (b.gpu + b.renderer > a.gpu + a.renderer ? b : a));
      return { before: round(all[0]), peak: round(top), timeline: all.map((x) => `${x.at} ms: gpu ${Math.round(x.gpu)}, renderer ${Math.round(x.renderer)}`) };
    },
    stop: () => { live = false; },
  };
}

/** The longest tasks of the page's main thread with what ran inside them. */
function longTasks(json) {
  const { traceEvents: e } = JSON.parse(json);
  const main = e.find((x) => x.name === 'thread_name' && x.args?.name === 'CrRendererMain' && e.some((y) => y.pid === x.pid && y.name === 'V8.StackGuard' || y.pid === x.pid && y.name === 'FunctionCall'));
  const own = e.filter((x) => x.ph === 'X' && x.pid === main?.pid && x.tid === main?.tid);
  const tasks = own.filter((x) => /RunTask$/.test(x.name)).sort((a, b) => b.dur - a.dur).slice(0, 6);
  return tasks.map((t) => ({
    ms: +(t.dur / 1000).toFixed(1),
    inside: own.filter((x) => x !== t && x.ts >= t.ts && x.ts + x.dur <= t.ts + t.dur && x.dur > t.dur * 0.15).sort((a, b) => b.dur - a.dur).slice(0, 7)
      .map((x) => `${x.name} ${(x.dur / 1000).toFixed(1)}${x.args?.data?.functionName ? ` ${x.args.data.functionName}` : ''}${x.args?.data?.url ? ` ${x.args.data.url.split('/').pop()}:${x.args.data.lineNumber}` : ''}`),
  }));
}
