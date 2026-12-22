// Opens the sky test bench in headless Chrome. Used by the scripts next to this file.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { createServer, createLogger } from 'vite';
import { lockExclusive, lockShared } from '../../shot/lib/lock.mjs';
import { S } from '../../shot/lib/common.mjs';

export const P = path.resolve(import.meta.dirname, '../../..');
export const OUT = path.join(S, 'sky');
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

/** Named cameras: pos, yaw (clockwise from north), pitch, vertical fov, all in metres and degrees. */
export const VIEWS = {
  glory: { pos: [0, 3420, 1250], yaw: 308, pitch: -36, fovY: 40 },
  gloryNear: { pos: [-200, 3130, 1100], yaw: 308, pitch: -36, fovY: 62 },
  bow: { pos: [900, 3500, 1700], yaw: 308, pitch: -30, fovY: 96 },
  bowValley: { pos: [-2300, 1500, 1200], yaw: 330, pitch: 2, fovY: 84 },
  bowSide: { pos: [-3300, 1900, -400], yaw: 100, pitch: 4, fovY: 84 },
  intoSun: { pos: [-1700, 2300, -300], yaw: 'sun', pitch: 'sun', pitchOffset: -8, fovY: 70 },
  inside: { pos: [-660, 2620, 1600], yaw: 300, pitch: -12, fovY: 72 },
  exit: { pos: [2150, 4046, 2575], yaw: 318, pitch: -26, fovY: 75 },
  exitTrench: { pos: [2150, 4046, 2575], yaw: 300, pitch: -28, fovY: 62 },
  map: { pos: [-900, 15000, 300], yaw: 0, pitch: -89.9, fovY: 58 },
  summit: { pos: [2060, 4205, 2850], yaw: 315, pitch: -12, fovY: 62 },
  summitDown: { pos: [2060, 4205, 2850], yaw: 310, pitch: -34, fovY: 62 },
  summitWest: { pos: [2060, 4205, 2850], yaw: 262, pitch: -8, fovY: 62 },
  summitNorth: { pos: [2060, 4205, 2850], yaw: 5, pitch: -9, fovY: 62 },
  above: { pos: [600, 3750, 1700], yaw: 312, pitch: -28, fovY: 62 },
  aboveSun: { pos: [-1500, 3700, 400], yaw: 128, pitch: -8, fovY: 62 },
  cloudTops: { pos: [900, 3380, 1900], yaw: 300, pitch: -12, fovY: 62 },
  cloudSide: { pos: [-1500, 2950, 1500], yaw: 60, pitch: 2, fovY: 62 },
  under: { pos: [-1500, 2350, 300], yaw: 120, pitch: 14, fovY: 62 },
  valley: { pos: [-2300, 1700, 3600], yaw: 352, pitch: -12, fovY: 62 },
  valleyUp: { pos: [-2350, 860, 900], yaw: 120, pitch: 32, fovY: 70 },
  floor: { pos: [-2400, 840, 1500], yaw: 0, pitch: 6, fovY: 66 },
  wall: { pos: [-2450, 1150, 200], yaw: 262, pitch: 4, fovY: 62 },
  sun: { pos: [-900, 2300, 700], yaw: 128, pitch: 30, fovY: 66 },
};

export async function openBench({ query = '', size = [1728, 1117], exclusive = false, verbose = false, scale } = {}) {
  await (exclusive ? lockExclusive : lockShared)(`sky ${path.basename(process.argv[1] ?? '')}`);
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sky-vite-'));
  const errors = [];
  const base = createLogger('warn', { allowClearScreen: false });
  const server = await createServer({
    root: P, configFile: false, appType: 'mpa', cacheDir, clearScreen: false,
    customLogger: { ...base, info() {}, error: (m) => { errors.push(m); console.error(m); } },
    server: { host: '127.0.0.1', port: 20000 + (process.pid % 30000), hmr: false, watch: null, fs: { allow: [P, S] } },
    optimizeDeps: { noDiscovery: true, include: [] },
  });
  await server.listen();
  const browser = await puppeteer.launch({
    executablePath: CHROME, headless: true, pipe: true, protocolTimeout: 600e3,
    defaultViewport: { width: size[0], height: size[1], deviceScaleFactor: 1 },
    args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-dawn-features=allow_unsafe_apis', '--enable-webgpu-developer-features', '--force-color-profile=srgb', '--hide-scrollbars', '--mute-audio', '--disable-frame-rate-limit', '--disable-gpu-vsync', `--window-size=${size[0]},${size[1]}`],
  });
  const close = async () => {
    await Promise.race([browser.close().catch(() => {}), new Promise((r) => setTimeout(r, 3000))]);
    await server.close().catch(() => {});
    fs.rmSync(cacheDir, { recursive: true, force: true });
  };
  for (const s of ['SIGINT', 'SIGTERM']) process.on(s, () => close().then(() => process.exit(1)));
  const page = (await browser.pages())[0] ?? (await browser.newPage());
  page.on('console', (m) => {
    const t = m.type(), text = m.text();
    if (/favicon/.test(m.location()?.url ?? '')) return;
    if (t === 'error') { errors.push(text); console.error('ERR', text.slice(0, 1500)); } else if (t === 'warn' || verbose) console.error(t, text.slice(0, 600));
  });
  page.on('pageerror', (e) => { errors.push(e.message); console.error('EXC', e.stack ?? e.message); });
  const q = new URLSearchParams(query);
  if (scale) q.set('scale', scale);
  await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/tools/tests/sky/index.html?${q}`);
  await page.evaluate(async () => { while (!window.__sky) await new Promise((r) => setTimeout(r, 20)); await window.__sky.ready; });
  const fatal = await page.evaluate(() => window.__sky.error);
  if (fatal) { await close(); throw new Error(fatal); }
  const api = {
    page, errors, close,
    ev: (fn, ...a) => page.evaluate(fn, ...a),
    /** Sets a camera (name or object) and renders until temporal effects settle. */
    async view(v, { frames = 40, dt = 1 / 60, ...extra } = {}) {
      const c = { roll: 0, vel: [0, 0, 0], ...(typeof v === 'string' ? VIEWS[v] : v), ...extra };
      await page.evaluate(async (c, dt, frames) => { window.__sky.set(c); await window.__sky.step(dt, frames); }, c, dt, frames);
    },
    step: (dt, frames) => page.evaluate((dt, n) => window.__sky.step(dt, n), dt, frames),
    async shot(name, dir = OUT) {
      fs.mkdirSync(dir, { recursive: true });
      const file = path.join(dir, `${name}.png`);
      // Render once more right before the screenshot so that the canvas holds a fresh frame.
      await page.evaluate(async () => { window.__sky.tick(1e-6); await window.__sky.device.queue.onSubmittedWorkDone(); });
      await page.screenshot({ path: file, optimizeForSpeed: true });
      return file;
    },
    hdr: (points, r = 4) => page.evaluate((p, r) => window.__sky.hdr(p, r), points, r),
    stats: () => page.evaluate(() => window.__sky.stats()),
  };
  return api;
}

/** Ends the process after everything printed has really left the pipe. */
export function done(code = 0) {
  process.stdout.write('', () => process.stderr.write('', () => process.exit(code)));
}
