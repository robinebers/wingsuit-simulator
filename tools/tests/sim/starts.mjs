// First seconds of a hands-off exit in still air from every exit: where the scripted lines have to pick the pilot up.
// usage: node starts.mjs out.json
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight, loadWorld } from './fly.mjs';
import { ROOT } from './load.mjs';

const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8')), w = loadWorld(), out = {};
for (const e of exits.exits) {
  const p = [];
  let next = 3;
  flight(w, { exits, exit: e.id, max: 14, fps: 240, strength: 0, onFrame: (s) => { if (s.stats.airtime >= next - 1e-6 && next <= 6) { p.push([...s.pos]); next += 0.25; } } });
  out[e.id] = p;
}
writeFileSync(process.argv[2], JSON.stringify(out));
