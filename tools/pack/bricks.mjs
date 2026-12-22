// cliffs_<n>.bin.gz and cliffs_sdf.bin.gz: distance fields from tools/geo/heights/cliff_pack.py. docs/assets/cliffs.md.
import { Writer } from './columns.mjs';
import { CONTEXTS, coarseCorners, walkBricks } from '../../src/engine/assets/packed/bricks.ts';

function pack(w, samples, side, corners, head) {
  const rest = Array.from({ length: CONTEXTS }, () => []);
  walkBricks(new Int8Array(samples.length), side, (b, axis) => corners[b * 3 + axis], (guess, rough, at) => {
    const e = ((samples[at] - guess) << 24) >> 24;
    rest[rough].push(((e << 1) ^ (e >> 31)) & 255);
    return samples[at];
  });
  w.bytes('rest', rest.flat());
  return { file: w.finish({ shape: 'bricks', side, count: samples.length / side ** 3, ...head, contexts: rest.map((r) => r.length) }), report: w.report };
}

export function packFine(data, count) {
  const corners = Int32Array.from(new Int16Array(data.buffer, 0, count * 3));
  return pack(new Writer().ints('corners', corners, { lag: 3 }).bytes('seen', data.subarray(count * 6, count * 7)), new Int8Array(data.buffer, count * 7), 5, corners);
}

export function packCoarse(data, { nx, nz, slots, count, samples }) {
  const tables = new Int32Array(data.buffer, 0, 2 * nx * nz + 1 + slots);
  return pack(new Writer().ints('tables', tables), new Int8Array(data.buffer, tables.length * 4), samples, coarseCorners(tables, nx, nz, count), { coarse: [nx, nz] });
}
