// hydro.bin.gz and lines.bin.gz: tables of numbers. docs/assets/vectors.md.
import { packRecords } from './records.mjs';

const f32 = (columns) => columns.map(([name, steps], i) => [name, i * 4, 'f32', steps]);
const short = (v) => JSON.parse(JSON.stringify(v, (_, x) => (typeof x === 'number' ? Math.round(x * 1000) / 1000 : x)));

/** `data` and `about` from buildHydro(). */
export function packHydro({ data, about }) {
  const table = (k, columns) => ({ stride: columns.length * 4, runs: [[about.at[k], (about.at[k + 1] - about.at[k]) / columns.length / 4]], fields: f32(columns) });
  const tables = [
    table(0, [['fallX', 512], ['fallZ', 512], ['radius', 1024], ['time', 1024], ['fell', 256], ['freeTime', 1024], ['standoff', 256], ['fallSpeed', 256], ['wallX', 4096], ['wallZ', 4096], ['free', 256], ['height', 1024]]),
    table(1, [['x', 128], ['y', 256], ['z', 128], ['width', 256], ['speed', 256], ['slope', 2048], ['distance', 64], ['kind', 1], ['flowX', 512], ['flowZ', 512], ['wave', 256], ['foam', 256]]),
    table(2, [['lakeX', 128], ['lakeY', 512], ['lakeZ', 128], ['lakeSize', 64]]),
  ];
  return { ...packRecords(data, tables, short(about)), tables, plain: data };
}

/** Ropes and lanes as points, collision as 7 numbers per capsule. */
export function packLines({ lines, ropes, collision }) {
  const points = [], add = (p) => { const first = points.length / 3; points.push(...p); return { first, count: p.length / 3 }; };
  const about = {
    lines: lines.map(({ id, kind, name, ropes: r, lanes, cars }) => ({ id, kind, name, ropes: r, lanes: lanes.map((l) => ({ length: l.length, ...add(l.p) })), cars })),
    ropes: ropes.map(({ role, r, p }) => ({ role, r, ...add(p) })),
  };
  const data = new Uint8Array(Float32Array.from([...points, ...collision.data]).buffer), at = points.length * 4;
  about.at = [0, at, data.length];
  const tables = [
    { stride: 12, runs: [[0, points.length / 3]], fields: f32([['x', 100], ['y', 100], ['z', 100]]) },
    { stride: 28, runs: [[at, collision.data.length / 7]], fields: f32([['ax', 100], ['ay', 100], ['az', 100], ['bx', 100], ['by', 100], ['bz', 100], ['radius', 1000]]) },
  ];
  return { ...packRecords(data, tables, about), tables, plain: data };
}
