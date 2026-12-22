// mesh_<level>.bin.gz: the triangle corners of tools/blender/trees/pack.py, one file per level of detail. docs/assets/trees.md.
import { Writer } from './columns.mjs';
import { FIELDS, likeOpen } from '../../src/engine/assets/packed/crowns.ts';

/** Largest step of a position in millimetres, step of the open direction and of the other bytes, per level. */
const FINE = [[1.7, 2, 2], [3, 2, 2], [6, 2, 2], [6, 1, 1], [0.9, 2, 2]];

export function packCrowns(corners, manifest, level) {
  const { trianglesPerLevel, firstVertex } = manifest.vertex, triangles = trianglesPerLevel[level];
  const members = manifest.variants.filter((v) => v.levels.includes(level));
  const [mm, sn, sa] = FINE[level], F = FIELDS.length;
  const shapes = members.map((v) => {
    const size = [v.scale[0] / 32767, v.scale[2] / 65535], leaf = v.species === 2 || v.species === 3;
    const cards = level === 0 || level === 4 || level === 3 || (level === 1 && v.species === 3);
    return { size, steps: size.map((m) => Math.max(1, Math.floor(mm / 1000 / m))), uv: cards ? 'none' : leaf ? 'kite' : level === 1 ? 'blade' : 'ridge' };
  });
  const n = members.length * triangles * 3, all = new Int32Array(n * F), kind = [], phase = [], stem = [], plain = new Uint32Array(n * 4);
  members.forEach((v, m) => {
    // Shapes without a level have no room in it: their corners would lie behind the ones of the shapes before them.
    const first = firstVertex[level] + manifest.variants.indexOf(v) * triangles * 3, s = shapes[m];
    const part = corners.subarray(first * 4, (first + triangles * 3) * 4), base = m * triangles * 3;
    plain.set(part, base * 4);
    for (let i = 0; i < triangles * 3; i++) {
      const [a, b, c, d] = part.subarray(i * 4, i * 4 + 4), k = (d >>> 16) & 255;
      const q = (x, step) => Math.round(x / step);
      all.set([q((a << 16) >> 16, s.steps[0]), q(b & 0xffff, s.steps[1]), q(a >> 16, s.steps[0]), q((c << 24) >> 24, sn), q((c << 16) >> 24, sn), q((c >>> 16) & 255, sa), q(c >>> 24, sa), q(d >>> 24, sa), q(b >>> 24, sa)], (base + i) * F);
      if (i % 3 === 0) { kind.push(k); phase.push((b >>> 16) & 255); } else if (kind.at(-1) !== k || phase.at(-1) !== ((b >>> 16) & 255)) throw new Error('kind or phase changes inside a triangle');
      if (k === 1) stem.push(d & 0xffff);
    }
  });
  const back = new Uint8Array(n), seen = new Map(), lists = [0, 1, 2].map(() => FIELDS.map(() => []));
  let known = 0;
  for (let i = 0; i < n; i++) {
    const role = i % 3, me = all.subarray(i * F, i * F + F), key = me.join();
    const before = seen.get(key);
    if (before !== undefined && known - before < 256) { back[i] = known - before; continue; }
    const from = (role ? i - role : i - 3) * F;
    for (let f = 0; f < F; f++) lists[role][f].push(me[f] - (from < 0 ? 0 : all[from + f]));
    seen.set(key, known++);
  }
  const w = new Writer().bytes('kind', kind).ints('phase', phase).bytes('back', back).ints('stem', stem, { orders: [0, 1] });
  lists.forEach((l, role) => l.forEach((v, f) => w.ints(`${FIELDS[f]}${role}`, v, { orders: [0], context: FIELDS[f] === 'sky' ? likeOpen(l[FIELDS.indexOf('open')]) : undefined })));
  return { file: w.finish({ shape: 'crowns', triangles, fine: [sn, sa], shapes }), report: w.report, plain, shapes };
}

/** Nothing may lie further from the original than half a step, texture coordinates that are used not more than a centimetre. */
export function checkCrowns({ plain, shapes }, got, level) {
  const [, sn, sa] = FINE[level], corners = plain.length / 4 / shapes.length;
  const worst = {};
  const near = (what, a, b, limit, i) => { const d = Math.abs(a - b); worst[what] = Math.max(worst[what] ?? 0, d); if (d > limit) throw new Error(`${what} of corner ${i} is ${b} instead of ${a}`); };
  for (let i = 0; i < plain.length / 4; i++) {
    const a = plain.subarray(i * 4, i * 4 + 4), b = got.subarray(i * 4, i * 4 + 4), s = shapes[Math.floor(i / corners)], k = (a[3] >>> 16) & 255;
    near('x', (a[0] << 16) >> 16, (b[0] << 16) >> 16, s.steps[0] / 2, i); near('z', a[0] >> 16, b[0] >> 16, s.steps[0] / 2, i); near('y', a[1] & 0xffff, b[1] & 0xffff, s.steps[1] / 2, i);
    near('phase', (a[1] >>> 16) & 255, (b[1] >>> 16) & 255, 0, i); near('flex', a[1] >>> 24, b[1] >>> 24, sa / 2, i);
    for (const sh of [24, 16]) near('direction', (a[2] << sh) >> 24, (b[2] << sh) >> 24, sn / 2, i);
    near('open', (a[2] >>> 16) & 255, (b[2] >>> 16) & 255, sa / 2, i); near('ramp', a[2] >>> 24, b[2] >>> 24, sa / 2, i); near('sky', a[3] >>> 24, b[3] >>> 24, sa / 2, i);
    near('kind', k, (b[3] >>> 16) & 255, 0, i);
    if (k === 1 || (k === 0 && s.uv !== 'none')) for (const sh of [0, 8]) near('texture', (a[3] >>> sh) & 255, (b[3] >>> sh) & 255, k ? 0 : 3, i);
  }
  return worst;
}
