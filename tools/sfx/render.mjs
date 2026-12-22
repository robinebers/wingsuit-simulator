// Renders the scripted flights of tools/sfx/scenarios.ts in headless Chrome to WAV files with one stem per bus, then
// draws spectrograms and loudness curves and prints measurements.
//   node tools/sfx/render.mjs [names | all | bank] [--out dir] [--no-plots]
//   node tools/sfx/render.mjs --flight file.json      a flight from tools/tests/audio/record.mjs
//   node tools/sfx/render.mjs wall canopy --cost      processor time of whole flights
//   node tools/sfx/render.mjs --bench                 processor time of every layer on its own
//   node tools/sfx/render.mjs --eval file.js          runs a script in the page and prints what it returns
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { createServer } from 'vite';

const root = path.resolve(import.meta.dirname, '../..');
const args = process.argv.slice(2);
const flag = (name) => args.includes(`--${name}`);
const option = (name, fallback) => (args.includes(`--${name}`) ? args[args.indexOf(`--${name}`) + 1] : fallback);
const { S } = await import('../shot/lib/common.mjs').catch(() => ({ S: path.join(os.tmpdir(), 'wing-scratch') }));
const out = path.resolve(option('out', path.join(S, 'raw/sfx/out')));
fs.mkdirSync(out, { recursive: true });
const wanted = args.filter((a, i) => !a.startsWith('--') && !['--out', '--eval', '--flight'].includes(args[i - 1]));

/** 32-bit float WAV with interleaved channels. */
function wav(planar, channels, rate) {
  const n = planar.length / channels;
  const data = new Float32Array(planar.length);
  for (let c = 0; c < channels; c++) for (let i = 0; i < n; i++) data[i * channels + c] = planar[c * n + i];
  const head = Buffer.alloc(44);
  head.write('RIFF', 0);
  head.writeUInt32LE(36 + data.byteLength, 4);
  head.write('WAVEfmt ', 8);
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(3, 20);
  head.writeUInt16LE(channels, 22);
  head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate * channels * 4, 28);
  head.writeUInt16LE(channels * 4, 32);
  head.writeUInt16LE(32, 34);
  head.write('data', 36);
  head.writeUInt32LE(data.byteLength, 40);
  return Buffer.concat([head, Buffer.from(data.buffer)]);
}

/** Receives finished audio from the page. */
const receiver = {
  name: 'sfx-receiver',
  configureServer(server) {
    const flight = option('flight');
    if (flight) server.middlewares.use('/__sfx/recordings/', (_, res) => fs.createReadStream(path.resolve(flight)).pipe(res));
    server.middlewares.use('/__sfx/', (req, res) => {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const name = path.basename(new URL(req.url, 'http://x').pathname);
        const body = Buffer.concat(chunks);
        const line = body.indexOf('\n');
        const meta = JSON.parse(body.toString('utf8', 0, line));
        const planar = new Float32Array(new Uint8Array(body.subarray(line + 1)).buffer);
        const each = meta.mono ? 1 : 2;
        meta.channels.forEach((stem, i) => {
          const part = planar.subarray(i * each * meta.samples, (i + 1) * each * meta.samples);
          fs.writeFileSync(path.join(out, meta.track ? `${name}.${stem}.wav` : `${name}.wav`), wav(part, each, meta.rate));
        });
        fs.writeFileSync(path.join(out, `${name}.json`), JSON.stringify(meta));
        res.end('ok');
      });
    });
  },
};

const server = await createServer({
  root,
  configFile: false,
  logLevel: 'error',
  cacheDir: path.join(os.tmpdir(), `sfx-vite-${process.pid}`),
  server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
  worker: { format: 'es' },
  plugins: [receiver],
});
let browser;
const close = async () => {
  await browser?.close().catch(() => {});
  await server.close();
  fs.rmSync(path.join(os.tmpdir(), `sfx-vite-${process.pid}`), { recursive: true, force: true });
};
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => close().then(() => process.exit(130)));

let failed = false;
const plots = [];
/** Pictures and numbers, while the next flight is already rendering. */
function analyse(...names) {
  if (flag('no-plots')) return;
  const python = path.join(S, 'env/sfx/bin/python');
  const run = spawn(python, ['-I', path.join(import.meta.dirname, 'analyze.py'), out, ...names], { stdio: 'inherit' });
  plots.push(new Promise((r) => run.on('exit', r).on('error', () => r(1))));
}
try {
  await server.listen();
  const url = `http://127.0.0.1:${server.httpServer.address().port}/tools/sfx/offline.html`;
  browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, protocolTimeout: 100000 });
  const open = async () => {
    const page = await browser.newPage();
    page.on('console', (m) => ['error', 'warn'].includes(m.type()) && !/404/.test(m.text()) && console.error('page:', m.text()));
    page.on('pageerror', (e) => console.error('page:', e.message));
    await page.goto(url);
    await page.waitForFunction('window.sfx', { timeout: 20000 });
    return page;
  };
  const first = await open();
  const all = await first.evaluate('sfx.names');
  const names = wanted.length === 0 || wanted.includes('all') ? all : wanted;
  if (names.includes('bank')) analyse(...(await first.evaluate('sfx.bank()')).map((n) => `bank-${n}`));
  const flights = names.filter((n) => n !== 'bank');
  const unknown = flights.filter((n) => !all.includes(n));
  if (unknown.length) throw new Error(`unknown: ${unknown.join(', ')}. There are: ${all.join(', ')}, bank`);
  if (flag('flight')) {
    const name = path.basename(option('flight'), '.json');
    await first.evaluate(`sfx.replay(${JSON.stringify(name)})`);
    analyse(name);
  } else if (flag('eval')) {
    console.log(JSON.stringify(await first.evaluate(fs.readFileSync(option('eval'), 'utf8')), null, 1));
  } else if (flag('bench')) {
    for (const [part, percent] of Object.entries(await first.evaluate('sfx.bench()'))) console.log(`${part.padEnd(22)} ${percent.toFixed(2)} % of one core`);
  } else if (flag('cost')) {
    // Alone and three times, because other programs share this machine. The fastest run is the honest one.
    for (const n of flights) {
      const runs = [];
      for (let i = 0; i < 3; i++) runs.push(await first.evaluate(`sfx.cost(${JSON.stringify(n)})`));
      console.log(`cpu ${n.padEnd(8)} ${Math.min(...runs).toFixed(2)} % of one core`);
    }
  } else {
    const queue = [...flights];
    await Promise.all(
      Array.from({ length: Math.min(4, queue.length) }, async (_, i) => {
        const page = i ? await open() : first;
        for (let n = queue.shift(); n; n = queue.shift()) {
          await page.evaluate(`sfx.render(${JSON.stringify(n)})`);
          analyse(n);
        }
      }),
    );
  }
} catch (e) {
  console.error(e.message);
  failed = true;
}
await close();

failed = (await Promise.all(plots)).some((code) => code !== 0) || failed;
console.log(`everything is in ${out}`);
process.exit(failed ? 1 : 0);
