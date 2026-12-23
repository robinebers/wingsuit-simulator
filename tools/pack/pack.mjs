// Packs what the builders write into the files the game loads, and checks that the game's own code gets everything back.
// usage: node tools/pack/pack.mjs <folder with the plain files, laid out like public/> [trees mesh ...]
import '../tests/sim/ts.mjs';
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { gunzipSync } from 'node:zlib';

const PUBLIC = join(import.meta.dirname, '../../public');
const [from, ...only] = process.argv.slice(2);
if (!from) { console.error('usage: node tools/pack/pack.mjs <folder with the plain files, laid out like public/> [name ...]'); process.exit(1); }

const { unpack } = await import('../../src/engine/assets/packed/index.ts');
const { checkRecords } = await import('./records.mjs');
const own = (b) => new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const plain = (f) => { const b = readFileSync(join(from, f)); return own(f.endsWith('.gz') ? gunzipSync(b) : b); };
const json = (f) => JSON.parse(readFileSync(join(from, f), 'utf8'));
const lap = (label, run) => { const t = performance.now(), r = run(); console.log(`  unpacks in ${(performance.now() - t).toFixed(0)} ms`); return r; };

function save(file, { file: bytes, report }) {
  const path = join(PUBLIC, file);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(`${path}.part`, bytes);
  renameSync(`${path}.part`, path);
  if (process.env.VERBOSE) for (const [name, n, b, how] of report) console.log(`    ${name.padEnd(14)} ${String(n).padStart(9)} ${String(b).padStart(9)} B  ${((b * 8) / n).toFixed(2)} bits  ${how}`);
  console.log(`  ${file}: ${(bytes.length / 1e6).toFixed(2)} MB`);
}
const back = (shape, bytes, base) => lap(shape, () => unpack(shape, own(gunzipSync(bytes)), base).result);
/** Compares two typed arrays and names the first difference. */
function same(what, a, b, near = 0) {
  if (a.length !== b.length) throw new Error(`${what}: ${b.length} numbers instead of ${a.length}`);
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i] && !(Math.abs(a[i] - b[i]) <= near) && !(a[i] !== a[i] && b[i] !== b[i])) throw new Error(`${what}[${i}] is ${b[i]} instead of ${a[i]}`);
}

const jobs = {
  async trees() {
    const { packTrees } = await import('./trees.mjs');
    const { SimWorld, CliffField } = await import('../tests/sim/load.mjs');
    const { levels } = json('world/heights.json');
    const ground = new SimWorld({ heights: ['L0', 'L1'].map((name) => measured(levels[name])) });
    const p = packTrees(plain('world/trees.bin.gz'), plain('world/trees_cells.bin.gz'), (x, z) => ground.ground(x, z), new CliffField(plain('world/cliffs_sdf.bin.gz'), json('world/cliffs.json').sdf));
    const t = back('trees', p.file);
    same('places', new Float32Array(p.plain.buffer), new Float32Array(t.records.buffer));
    same('what they are', p.plain.filter((_, i) => i % 12 > 7), t.records.filter((_, i) => i % 12 > 7));
    same('feet', p.feet, t.feet, 0.001);
    save('world/trees.bin.gz', p);
  },
  async crowns() {
    const { packCrowns, checkCrowns } = await import('./crowns.mjs');
    const manifest = json('trees/trees.json'), mesh = plain('trees/mesh.bin.gz'), corners = new Uint32Array(mesh.buffer);
    for (const level of manifest.vertex.trianglesPerLevel.keys()) {
      const p = packCrowns(corners, manifest, level);
      console.log(' ', JSON.stringify(checkCrowns(p, back('crowns', p.file), level)));
      save(`trees/mesh_${level}.bin.gz`, p);
    }
  },
  async life() {
    const { packLife } = await import('./life.mjs');
    records('life/life.bin.gz', packLife(plain('life/life-2.bin'), json('life/life-2.json')));
  },
  async buildings() {
    const { openHouses, packHouses, checkHouses } = await import('./houses.mjs');
    const plainHouses = openHouses(plain('world/buildings.bin.gz'), json('world/buildings.json')), { main, detail } = packHouses(plainHouses);
    const got = back('houses', main.file);
    console.log(' ', JSON.stringify(checkHouses(plainHouses, got, back('boxes', detail.file, got.houses))));
    save('world/buildings.bin.gz', main);
    save('world/buildings_detail.bin.gz', detail);
  },
  async pilot() {
    const { packPilot, packCanopy, checkFigure } = await import('./figure.mjs'), { parseGLB } = await import('../../src/engine/assets/glb.ts');
    for (const [name, pack, names, range] of [['pilot', packPilot, ['suit', 'harness', 'gear', 'head', 'visor'], 1], ['canopy', packCanopy, ['canopy'], 8]]) {
      const glb = parseGLB(plain(`pilot/${name}.glb`).buffer), p = pack(glb);
      console.log(' ', JSON.stringify(checkFigure(glb, names, range, back('figure', p.file))));
      save(`pilot/${name}.bin.gz`, p);
    }
  },
  async water() {
    const { buildHydro } = await import('./hydro.ts'), { packHydro } = await import('./tables.mjs');
    records('world/hydro.bin.gz', packHydro(buildHydro(new Float32Array(plain('world/hydro.bin.gz').buffer), json('world/hydro.json'))));
    const falls = json('world/hydro.json').falls.map(({ name, lip, foot, flow, drop }) => ({ name, lip, foot, flow, drop }));
    writeFileSync(join(PUBLIC, 'world/falls.json'), JSON.stringify({ falls }));
  },
  async lines() {
    const { packLines } = await import('./tables.mjs');
    records('world/lines.bin.gz', packLines(json('world/lines.json')));
  },
  async ground() {
    const { packPlants, packRocks } = await import('./ground.mjs');
    records('ground/plants.bin.gz', packPlants(plain('ground/plants.bin'), json('ground/plants.json')));
    records('ground/rocks.bin.gz', packRocks(plain('ground/rocks.bin'), json('ground/rocks.json')));
  },
  async cliffs() {
    const { packFine, packCoarse } = await import('./bricks.mjs');
    const { files, sdf } = json('world/cliffs.json');
    for (const f of [...files, sdf]) {
      const data = plain(`world/${f.file}`), p = f === sdf ? packCoarse(data, sdf) : packFine(data, f.count);
      same(f.file, data, back('bricks', p.file));
      save(`world/${f.file}`, p);
    }
  },
};

/** A raster of the reference heights. What trees stand on steep ground is decided by them: in the ones the game loads 0.4 % would come out differently. */
function measured({ size, tile, tiles, cell, x0, z0, min, max }) {
  const data = new Uint16Array(size * size);
  for (const { file, tx, ty } of tiles) {
    const b = gunzipSync(readFileSync(join(from, 'world', file)));
    for (let j = 0; j < tile; j++) for (let i = 0; i < tile; i++) {
      const k = j * tile + i, at = (ty * tile + j) * size + tx * tile + i, z = b[k] | (b[k + tile * tile] << 8);
      data[at] = ((z >>> 1) ^ -(z & 1)) + (i ? data[at - 1] : 0) + (j ? data[at - size] : 0) - (i && j ? data[at - size - 1] : 0);
    }
  }
  return { data, width: size, height: size, cell, x0, z0, min, max };
}

/** Files that come back as a plain binary with its manifest. */
function records(file, p) {
  const got = back('records', p.file);
  checkRecords(p.plain, p.tables, got.data);
  save(file, p);
}

for (const name of only.length ? only : Object.keys(jobs)) {
  if (!jobs[name]) { console.error(`${name}? There are ${Object.keys(jobs).join(', ')}.`); process.exit(1); }
  console.log(name);
  await jobs[name]();
}
