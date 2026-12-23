// Phones keep the heights around the valley at half the resolution (src/engine/lean.ts). The ground and what it is made of must stay the same.
import { SimWorld, loadHeights } from './load.mjs';
import { rng } from '../../../src/sim/math.ts';

const full = loadHeights();
const rasters = (list) => list.map((r) => ({ data: r.data, samples: r.width, min: r.min, max: r.max }));
const halved = (r) => {
  const n = r.width, m = n / 2, data = new Uint16Array(m * m);
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
    const k = 2 * j * n + 2 * i;
    data[j * m + i] = (r.data[k] + r.data[k + 1] + r.data[k + n] + r.data[k + n + 1] + 2) >> 2;
  }
  return { ...r, data, width: m, height: m };
};
const surfaces = full.map((r) => r.surface);
const desktop = SimWorld.fromRasters(rasters(full), { surfaces });
const phone = SimWorld.fromRasters(rasters([full[0], halved(full[1])]), { surfaces });
const guess = SimWorld.fromRasters(rasters(full));

const r = rng(11), n = 200000;
let inside = 0, wrong = 0, guessed = 0, off = [];
for (let i = 0; i < n; i++) {
  const x = -8100 + r() * 16200, z = -8100 + r() * 16200;
  if (x > -4608 && x < 3584 && z > -4096 && z < 4096) inside++;
  else off.push(Math.abs(desktop.ground(x, z) - phone.ground(x, z)));
  const s = desktop.surface(x, z);
  if (s !== phone.surface(x, z)) wrong++;
  if (s !== guess.surface(x, z)) guessed++;
}
off.sort((a, b) => a - b);
const at = (p) => off[Math.floor(p * (off.length - 1))].toFixed(2);
console.log(`${n} places, ${n - inside} outside L0: other surface at ${wrong} (without classes it would be ${guessed}); ground off by ${at(0.5)} m in the middle, ${at(0.99)} m at 99 %`);
const ok = wrong === 0 && guessed > 0 && Number(at(0.5)) < 0.5;
console.log(ok ? 'all checks passed' : 'FAILED');
if (!ok) process.exitCode = 1;
