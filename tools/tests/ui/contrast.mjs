// Pictures for contrast.py: every case with the interface, without it, and the bare glyph mask, plus the text boxes.
// usage: node tools/tests/ui/contrast.mjs --bg <pictures dir> --out <dir>
import path from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';
import { arg, withPage } from './lib.mjs';

const out = path.resolve(arg('out'));
// Some states also over a second, harder picture: state or state@picture.
const jobs = ['title-white', 'title-snow', 'title', 'flight-snow', 'flight-flurries', 'flight-cloud', 'flight-cloud-snow', 'flight-forest', 'flight-village', 'landed', 'landed@glacier-snow', 'hint@cloud-snow'];
await mkdir(out, { recursive: true });
await withPage(async ({ url, launch }) => {
  const boxes = {};
  await Promise.all(Array.from({ length: 6 }, async () => {
    const page = await launch({ width: 1440, height: 900, deviceScaleFactor: 2 });
    for (let c; (c = jobs.shift()); ) {
      const [at, pic] = c.split('@');
      await page.goto(url({ at, ...(pic ? { pic } : {}) }));
      await page.evaluate(() => window.demo.ready);
      await new Promise((r) => setTimeout(r, c.startsWith('title') ? 2600 : 1100));
      boxes[c] = await page.evaluate(() => {
        const visible = (e) => { for (let n = e; n && n.id !== 'ui'; n = n.parentElement) { const s = getComputedStyle(n); if (s.visibility === 'hidden' || +s.opacity < 0.5) return false; } return true; };
        const list = [...document.querySelectorAll('.name,.prompt,.speed .run,.speed .unit,.height .run,.height .unit,.exits,.weather,.controls,.credits,.stat,.label')];
        return list.filter(visible).map((e) => { const r = e.getBoundingClientRect(); return { name: e.className.trim() + (e.closest('.speed') ? ' speed' : e.closest('.height') ? ' height' : ''), box: [r.x - 6, r.y - 8, r.right + 6, r.bottom + 10] }; });
      });
      await page.screenshot({ path: path.join(out, `${c}_ui.png`) });
      await page.addStyleTag({ content: '#ui{display:none}' });
      await page.screenshot({ path: path.join(out, `${c}_bg.png`) });
      await page.addStyleTag({ content: '#ui{display:block!important}#view{visibility:hidden}.wsui *{text-shadow:none!important;color:#fff!important;transition:none!important}' });
      await page.screenshot({ path: path.join(out, `${c}_mask.png`) });
    }
  }));
  await writeFile(path.join(out, 'boxes.json'), JSON.stringify(boxes));
});
