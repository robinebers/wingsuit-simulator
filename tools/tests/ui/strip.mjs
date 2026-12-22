// Film strip of the scripted flight in real time, to judge changes of state and timing.
// usage: node tools/tests/ui/strip.mjs --bg <pictures dir> --out <dir> --from 3.4 --to 8 --every 0.2 [--crash] [--size 960x600]
import path from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';
import { arg, flag, sizeOf, withPage } from './lib.mjs';

const out = path.resolve(arg('out', 'ui-strip')), [width, height] = sizeOf(arg('size', '960x600'));
const from = Number(arg('from', 0)), to = Number(arg('to', 60)), every = Number(arg('every', 0.5));
await mkdir(out, { recursive: true });
await withPage(async ({ url, launch }) => {
  const page = await launch({ width, height });
  await page.goto(url({ play: '', skip: String(Math.max(0, from - 0.6)), ...(flag('crash') ? { crash: '' } : {}) }));
  // The screencast delivers every painted frame; keep the ones closest to the wanted moments.
  const cdp = await page.createCDPSession(), frames = [];
  cdp.on('Page.screencastFrame', async (f) => {
    frames.push({ t: await page.evaluate(() => window.demo.time()), data: f.data });
    await cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
  });
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 85, everyNthFrame: 1 });
  await page.waitForFunction((t) => window.demo.time() > t, { timeout: 80000 }, to + 0.1);
  await cdp.send('Page.stopScreencast');
  let n = 0;
  for (let t = from; t <= to + 1e-6; t += every) {
    const f = frames.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
    await writeFile(path.join(out, `s${String(n++).padStart(3, '0')}_${t.toFixed(2)}.jpg`), Buffer.from(f.data, 'base64'));
  }
  console.log(`${n} frames from ${frames.length} painted`);
});
