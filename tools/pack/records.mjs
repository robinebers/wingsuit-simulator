// Writer for plain binaries that come back byte for byte, except for f32 columns that are stored in steps. See src/engine/assets/packed/records.ts.
import { Writer } from './columns.mjs';
import { reorder } from './order.mjs';

/** `tables` as in Table, fields with a fifth entry { lag, signed } for the writer. Every byte that no field covers has to be 0. */
export function packRecords(data, tables, about) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength), w = new Writer(), covered = new Uint8Array(data.length);
  const width = { u8: 1, u16: 2, u32: 4, f32: 4, corner: 2 };
  for (const { stride, runs, fields } of tables) for (const [name, first, type, steps = 1, o = {}] of fields) {
    const v = [];
    for (const [at, count] of runs) {
      let unused = 0;
      for (let i = 0; i < count; i++) {
        const p = at + first + i * stride;
        covered.fill(1, p, p + width[type]);
        if (type === 'u8') v.push(o.signed ? view.getInt8(p) : view.getUint8(p));
        else if (type === 'u16') v.push(o.signed ? view.getInt16(p, true) : view.getUint16(p, true));
        else if (type === 'u32') v.push(view.getInt32(p, true));
        else if (type === 'f32') v.push(Math.round(view.getFloat32(p, true) * steps));
        else {
          const x = view.getUint16(p, true);
          if (x > unused) throw new Error(`${name}: corner ${i} skips a vertex`);
          v.push(unused - x);
          if (x === unused) unused++;
        }
      }
    }
    w.ints(name, v, { lag: o.lag ?? 1, orders: type === 'corner' ? [0] : [0, 1, 2] });
  }
  covered.forEach((c, i) => { if (!c && data[i]) throw new Error(`byte ${i} belongs to no field`); });
  const head = { shape: 'records', size: data.length, tables: tables.map((t) => ({ ...t, fields: t.fields.map((f) => f.slice(0, 4)) })), about };
  return { file: w.finish(head), report: w.report };
}

/** Whole numbers must be the same, f32 within half a step. */
export function checkRecords(data, tables, got) {
  const a = new DataView(data.buffer, data.byteOffset, data.byteLength), b = new DataView(got.buffer, got.byteOffset, got.byteLength), loose = new Uint8Array(data.length);
  if (a.byteLength !== b.byteLength) throw new Error(`${b.byteLength} bytes instead of ${a.byteLength}`);
  for (const { stride, runs, fields } of tables) for (const [name, first, type, steps = 1] of fields) if (type === 'f32') for (const [at, count] of runs) for (let i = 0; i < count; i++) {
    const p = at + first + i * stride, x = a.getFloat32(p, true), y = b.getFloat32(p, true);
    loose.fill(1, p, p + 4);
    if (!(Math.abs(x - y) <= 0.5 / steps + Math.abs(x) * 1.2e-7)) throw new Error(`${name} at byte ${p} is ${y} instead of ${x}`);
  }
  for (let i = 0; i < data.length; i++) if (!loose[i] && data[i] !== got[i]) throw new Error(`byte ${i} is ${got[i]} instead of ${data[i]}`);
}

/** Puts the triangles of a mesh next to each other and its vertices into the order of their use. Changes both arrays in place. */
export function tidyMesh(vertices, stride, corners) {
  corners.set(reorder(corners));
  const place = new Map(), old = vertices.slice();
  corners.forEach((v, i) => { if (!place.has(v)) place.set(v, place.size); corners[i] = place.get(v); });
  const n = vertices.length / stride;
  for (let v = 0; v < n; v++) if (!place.has(v)) place.set(v, place.size);
  for (const [from, to] of place) vertices.set(old.subarray(from * stride, from * stride + stride), to * stride);
}
