// Screenshots of every interface state over the test pictures.
// usage: node tools/tests/ui/shoot.mjs --bg <pictures dir> --out <dir> [--size 1440x900,2560x1440] [--dpr 1] [--only title,flight-snow] [--pic name] [--reduced] [--lang de-CH]
import path from 'node:path';
import { mkdir } from 'node:fs/promises';
import { arg, flag, sizeOf, withPage } from './lib.mjs';

const out = path.resolve(arg('out', 'ui-shots'));
const only = arg('only')?.split(','), pic = arg('pic'), dpr = Number(arg('dpr', 1));
await mkdir(out, { recursive: true });
await withPage(async ({ url, launch }) => {
  const first = await launch();
  await first.goto(url({ bare: '' }));
  const moments = (await first.evaluate(() => window.demo.moments)).filter((m) => !only || only.includes(m));
  const sizes = arg('size', '1440x900,2560x1440').split(',').map(sizeOf);
  const jobs = sizes.flatMap(([width, height]) => moments.map((m) => ({ width, height, m })));
  await Promise.all(
    Array.from({ length: Math.min(6, jobs.length) }, async (_, k) => {
      const page = k ? await launch() : first;
      if (flag('reduced')) await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }]);
      for (let j; (j = jobs.shift()); ) {
        await page.setViewport({ width: j.width, height: j.height, deviceScaleFactor: dpr });
        await page.goto(url({ at: j.m, ...(pic ? { pic } : {}) }));
        await page.evaluate(() => window.demo.ready);
        // Long enough for the fades, short enough for the closest pass to still be on screen.
        await new Promise((r) => setTimeout(r, j.m.startsWith('title') || j.m.startsWith('loading') ? 2600 : 1000));
        await page.screenshot({ path: path.join(out, `${j.m}_${j.width}.png`) });
      }
    }),
  );
  console.log(`${moments.length} states x ${sizes.length} sizes -> ${out}`);
});
