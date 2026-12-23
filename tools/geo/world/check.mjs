// Unpacks every height and class tile the way the browser does and compares it with the checksums of the packer.
// usage: node tools/geo/world/check.mjs [public/world]
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import '../../tests/sim/ts.mjs';
const { decodeHeights, decodeClasses } = await import('../../../src/engine/assets/decode.ts');

const dir = process.argv[2] ?? 'public/world';
const json = (f) => JSON.parse(readFileSync(join(dir, f), 'utf8')).levels;
const heights = json('heights.json'), imagery = json('imagery.json'), far = json('far.json');
let bad = 0;
for (const name of ['L0', 'L1', 'L2', 'L3'])
  for (const [kind, level, decode] of [['heights', heights[name] ?? far[name].height, decodeHeights], ['classes', (imagery[name] ?? far[name]).surf, decodeClasses]]) {
    const times = level.tiles.map((t) => {
      const b = readFileSync(join(dir, t.file)), file = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), t0 = performance.now();
      const v = decode(file, level.tile), ms = performance.now() - t0;
      let sum = 0, wsum = 0;
      for (let i = 0; i < v.length; i++) {
        sum = (sum + v[i]) >>> 0;
        wsum = (wsum + Math.imul(v[i], (i % 65521) + 1)) >>> 0;
      }
      if (sum !== t.sum || wsum !== t.wsum || b.length !== t.bytes) { bad++; console.log('MISMATCH', t.file); }
      return ms;
    });
    const all = times.reduce((a, b) => a + b, 0);
    console.log(`${name} ${kind}: ${times.length} files, ${(level.bytes / 1e6).toFixed(2)} MB, ${all.toFixed(0)} ms, longest ${Math.max(...times).toFixed(0)} ms`);
  }
console.log(bad ? `${bad} tiles are wrong` : 'every tile is right');
process.exit(bad ? 1 : 0);
