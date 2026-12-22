// Measures and films the built game on a device that offers nothing but a browser, such as a phone. See docs/TOOLS.md.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { pipeline } from 'node:stream';
import { P, S, UserError, dim, fmtBytes, note, parseArgs, run, sleep, stamp, table, warn } from './lib/common.mjs';
import { devicePage } from './lib/device-page.js';

const USAGE = `
node tools/shot/device.mjs [options]

Serves the built game (pnpm build). Whoever opens the printed address with ?device sees the game load and fly by itself, and the device
sends back load times, every frame time, all errors and a film. Without ?device it is the normal game.
WebGPU needs https on other devices: put a tunnel in front of the port.
`;
const o = parseArgs(USAGE, {
  port: { type: 'num', def: 8099, arg: 'n', help: 'port to listen on' },
  dist: { type: 'str', def: 'dist', arg: 'dir', help: 'the built game' },
  line: { type: 'str', def: 'expert', arg: 'name', help: 'scripted flight to measure' },
  seconds: { type: 'num', def: 60, arg: 's', help: 'how long to measure it' },
  film: { type: 'num', def: 20, arg: 's', help: 'how long to film it afterwards, 0 for no film' },
  mbit: { type: 'num', arg: 'n', help: 'send no faster than this many megabits per second, all files together, to see how it loads on a slow network' },
  once: { type: 'bool', def: false, help: 'stop after the first device is done' },
  out: { type: 'str', arg: 'dir', help: 'where reports go (default $S/device)' },
});

const TYPES = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json', webmanifest: 'application/manifest+json', png: 'image/png', webp: 'image/webp', avif: 'image/avif', jpg: 'image/jpeg', woff2: 'font/woff2', wasm: 'application/wasm', ogg: 'audio/ogg', mp3: 'audio/mpeg', m4a: 'audio/mp4' };
const quant = (l, p) => { const s = [...l].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const ms = (x) => x.toFixed(1);

/** Everything sent since a page was last opened. The page itself does not see what its workers download. */
const sent = { files: 0, bytes: 0 };
/** When the line is free again, for --mbit. */
let free = 0;
async function* slowly(file) {
  for await (const part of file) {
    const at = Math.max(free, Date.now());
    free = at + part.length / (o.mbit * 125);
    if (at > Date.now()) await sleep(at - Date.now());
    yield part;
  }
}

/** One device: collects its parts and prints what they mean. */
function createReport(id, dir) {
  const r = { frames: [], problems: [], last: Date.now(), timer: null };
  const file = (name) => path.join(dir, name);
  const tables = () => {
    const names = [...new Set(r.frames.map((f) => f.name))];
    return table([['stage', 'seconds', 'drawn/s', 'median', 'p95', 'p99', 'longest', 'late', 'cpu p95', 'scale'], ...names.map((name) => {
      const l = r.frames.filter((f) => f.name === name && f.drawn), d = l.map((f, i) => (i ? f.t - l[i - 1].t : 0)).slice(1).filter((x) => x < 2000), m = quant(d, 0.5), sum = d.reduce((a, b) => a + b, 0);
      return [name, (sum / 1000).toFixed(0), ms((1000 * d.length) / (sum || 1)), ms(m), ms(quant(d, 0.95)), ms(quant(d, 0.99)), ms(Math.max(0, ...d)), `${((100 * d.filter((x) => x > 1.6 * m).length) / (d.length || 1)).toFixed(1)}%`, ms(quant(l.map((f) => f.cpu), 0.95)), `${Math.min(...l.map((f) => f.scale)).toFixed(2)}..${Math.max(...l.map((f) => f.scale)).toFixed(2)}`];
    })]);
  };
  const finish = (how) => {
    clearTimeout(r.timer);
    console.log(`\n${id}: ${how}, ${sent.files} files, ${fmtBytes(sent.bytes)}\n${tables()}`);
    if (r.problems.length) console.log(`problems:\n  ${[...new Set(r.problems)].slice(0, 20).join('\n  ')}`);
    console.log(`files: ${dir}`);
  };
  return {
    take(kind, query, body) {
      clearTimeout(r.timer);
      if (kind === 'film') { const type = query.get('type') ?? ''; fs.writeFileSync(file(`film.${type.includes('mp4') ? 'mp4' : 'webm'}`), body); note(`${id}: film ${fmtBytes(body.length)}`); }
      else {
        const v = JSON.parse(body.toString());
        fs.appendFileSync(file('report.jsonl'), JSON.stringify({ kind, time: new Date().toISOString(), ...v }) + '\n');
        if (kind === 'start') console.log(`${id}: ${v.agent}\n  ${v.view.join('x')} at ${v.dpr}x${v.hdr ? ', HDR' : ''}, ${v.cores} cores, GPU ${v.gpu ? `${v.gpu.vendor} ${v.gpu.architecture}` : 'missing'}`);
        if (kind === 'ready') console.log(`${id}: first picture after ${(v.ready / 1000).toFixed(1)} s, ${sent.files} files, ${fmtBytes(sent.bytes)}${v.error ? `, FAILED: ${v.error}` : ''}\n  ${dim(Object.entries(v.marks ?? {}).map(([k, t]) => `${k} ${(t / 1000).toFixed(1)}`).join(', '))}`);
        if (kind === 'complete') console.log(`${id}: everything there after ${(v.complete / 1000).toFixed(1)} s, ${sent.files} files, ${fmtBytes(sent.bytes)}`);
        if (kind === 'stats') console.log(`${id}: ${v.stage}, ${v.render?.join('x')} of ${v.size?.join('x')} pixels, GPU ${ms(v.gpuMs ?? 0)} ms, CPU ${ms(v.cpuMs ?? 0)} ms\n  ${dim(Object.entries(v.passes ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 14).map(([k, x]) => `${k} ${x.toFixed(2)}`).join(', '))}`);
        if (kind === 'part') {
          for (const [t, cpu, drawn, scale, wanted] of v.frames) r.frames.push({ name: v.stage === 'start' ? `start, ${v.phase}` : v.stage, t, cpu, drawn, scale, wanted });
          r.problems.push(...v.problems);
          r.at = `${v.stage}, ${v.phase ?? 'no picture yet'}, ${(v.at / 1000).toFixed(0)} s after the start, ${fmtBytes(sent.bytes)} sent`;
        }
        if (kind === 'done') { finish('done'); return true; }
      }
      r.timer = setTimeout(() => finish(`NOT HEARD OF FOR 40 s, last seen: ${r.at ?? 'start'}. The page was closed, or the system closed it`), 40e3);
      return false;
    },
  };
}

await run(() => new Promise((_, fail) => {
  const root = path.resolve(P, o.dist), out = path.resolve(o.out ?? path.join(S, 'device')), reports = new Map();
  if (!fs.existsSync(path.join(root, 'index.html'))) throw new UserError(`${root} has no index.html. Run pnpm build first`);
  const script = `<script>(${devicePage})(${JSON.stringify({ line: o.line, seconds: o.seconds, film: o.film })})</script>`;
  const server = http.createServer((q, r) => {
    const url = new URL(q.url, 'http://device');
    if (url.pathname === '/__device' && q.method === 'GET') { r.end(JSON.stringify(sent)); return; }
    if (url.pathname === '/__device' && q.method === 'POST') {
      const id = (url.searchParams.get('id') ?? '').replace(/\W/g, '').slice(0, 12), parts = [];
      let size = 0;
      q.on('data', (c) => { size += c.length; if (size > 400e6) q.destroy(); else parts.push(c); });
      q.on('end', () => {
        r.end('ok');
        if (!reports.has(id)) { const dir = path.join(out, `${stamp()}-${id}`); fs.mkdirSync(dir, { recursive: true }); reports.set(id, createReport(id, dir)); }
        try { if (reports.get(id).take(url.searchParams.get('kind'), url.searchParams, Buffer.concat(parts)) && o.once) process.exit(0); } catch (e) { warn(`${id}: ${e.message}`); }
      });
      return;
    }
    const name = path.join(root, path.normalize(decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname)));
    const stat = name.startsWith(root + path.sep) ? fs.statSync(name, { throwIfNoEntry: false }) : undefined;
    if (!stat?.isFile()) { r.statusCode = 404; r.end('not found'); return; }
    const tag = `"${stat.size}-${Math.round(stat.mtimeMs)}"`, page = name.endsWith('index.html');
    r.setHeader('content-type', TYPES[path.extname(name).slice(1)] ?? 'application/octet-stream');
    r.setHeader('cache-control', 'no-cache');
    if (page) Object.assign(sent, { files: 0, bytes: 0 });
    if (page && url.searchParams.has('device')) { r.end(fs.readFileSync(name, 'utf8').replace('<head>', () => `<head>${script}`)); return; }
    r.setHeader('etag', tag);
    if (q.headers['if-none-match'] === tag) { r.statusCode = 304; r.end(); return; }
    r.setHeader('content-length', stat.size);
    pipeline(fs.createReadStream(name, { highWaterMark: 32768 }), o.mbit ? slowly : (file) => file, r, () => { sent.files++; sent.bytes += stat.size; });
  });
  server.on('error', fail);
  server.listen(o.port, '0.0.0.0', () => note(`open http://localhost:${o.port}/?device, reports go to ${out}`));
}));
