// trees.bin.gz: the survey as tools/geo/heights/build_trees.py writes it, corrected for steep ground and stood on the walls. docs/assets/heights.md.
import { Writer } from './columns.mjs';
import { cleanSurvey } from './survey.ts';
import { standOnCliffs } from './ledges.ts';
import { treeSeed } from '../../src/engine/assets/packed/trees.ts';

/** `heightAt` is the ground as the game has it, `field` the CliffField of the walls. */
export function packTrees(survey, startBytes, heightAt, field) {
  const raw = survey.slice(), count = raw.length / 12;
  const f = new Float32Array(raw.buffer), old = f.slice();
  const starts = new Uint32Array(startBytes.buffer, startBytes.byteOffset, startBytes.length / 4), cells = starts.length - 1;
  const clean = cleanSurvey(raw, count, heightAt), wall = standOnCliffs(raw, count, field, heightAt);
  console.log(`  ${count} trees, ${clean.capped} shortened, ${wall.moved} moved to ledges, ${clean.dropped + wall.dropped} dropped`);

  const perCell = new Int32Array(cells), tall = [], kin = new Uint16Array(count);
  const xl = new Uint8Array(count), zl = new Uint8Array(count), high = new Uint8Array(count), species = new Uint8Array(count), height = new Uint8Array(count), radius = new Uint8Array(count);
  for (let c = 0; c < cells; c++) {
    const a = starts[c], b = starts[c + 1];
    perCell[c] = b - a;
    if (a === b) continue;
    let sum = 0;
    for (let i = a; i < b; i++) sum += raw[i * 12 + 8];
    const mean = Math.round(sum / (b - a) / 5);
    tall.push(mean);
    kin.fill(mean, a, b);
    const x0 = ((c % 256) * 64 - 8192) * 16, z0 = (Math.floor(c / 256) * 64 - 8192) * 16;
    for (let i = a; i < b; i++) {
      const x = old[i * 3] * 16, z = old[i * 3 + 1] * 16, u = x - x0, v = z - z0;
      if (u !== (u & 1023) || v !== (v & 1023)) throw new Error(`tree ${i} stands at ${old[i * 3]}, ${old[i * 3 + 1]}: outside of its cell or between the steps of 1/16 m`);
      if (treeSeed(x, z) !== raw[i * 12 + 11]) throw new Error(`the seed of tree ${i} does not follow from its place`);
      xl[i] = u & 255; zl[i] = v & 255; high[i] = (u >> 8) | ((v >> 8) << 2);
      [height[i], radius[i], species[i]] = raw.subarray(i * 12 + 8, i * 12 + 11);
    }
  }
  const byKin = kin.slice(), byMates = kin.map((k, i) => k * 4 + species[i]), byHeight = kin.map((_, i) => height[i] * 4 + species[i]);
  const moved = [...wall.feet.keys()].filter((i) => !Number.isNaN(wall.feet[i]));
  const w = new Writer()
    .ints('perCell', perCell).bytes('tall', tall).bytes('xLow', xl).bytes('zLow', zl).bytes('high', high)
    .bytes('species', species, byKin).bytes('height', height, byMates).bytes('radius', radius, byHeight)
    .ints('wall', moved).bytes('wallPlace', moved.map((i) => wall.places[i])).ints('wallFoot', moved.map((i) => Math.round(wall.feet[i] * 1000)));
  return { file: w.finish({ shape: 'trees' }), report: w.report, plain: raw, feet: wall.feet };
}
