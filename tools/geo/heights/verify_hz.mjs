// Decodes every .hz tile the way the browser does and compares it with the checksums in heights.json.
// usage: node verify_hz.mjs <public_world_dir>
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join } from 'node:path';

function decodeHz(raw, n) {
  const count = n * n;
  const out = new Uint16Array(count);
  let k = 0;
  for (let y = 0; y < n; y++) {
    let row = 0; // running sum of residuals along this row
    for (let x = 0; x < n; x++, k++) {
      const z = raw[k] | (raw[k + count] << 8);
      row = (row + ((z >>> 1) ^ -(z & 1))) & 0xffff;
      out[k] = y ? out[k - n] + row : row; // Uint16Array wraps modulo 65536 by itself
    }
  }
  return out;
}

const dir = process.argv[2];
const man = JSON.parse(readFileSync(join(dir, 'heights.json'), 'utf8'));
let bad = 0, tiles = 0, ms = 0;
for (const [name, lv] of Object.entries(man.levels)) {
  for (const t of lv.tiles) {
    const raw = gunzipSync(readFileSync(join(dir, t.file)));
    const t0 = performance.now();
    const v = decodeHz(raw, lv.tile);
    ms += performance.now() - t0;
    let s = 0, w = 0;
    for (let i = 0; i < v.length; i++) {
      s = (s + v[i]) >>> 0;
      w = (w + Math.imul(v[i], (i % 65521) + 1)) >>> 0;
    }
    tiles++;
    if (s !== t.sum || w !== t.wsum) { bad++; console.log('MISMATCH', name, t.file); }
  }
}
console.log(`${tiles} tiles decoded in JavaScript, ${bad} mismatches, ${(ms / tiles).toFixed(1)} ms per tile after gunzip`);
process.exit(bad ? 1 : 0);
