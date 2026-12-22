// Writer for the packed files that src/engine/assets/packed/columns.ts reads.
import { gzipSync, deflateRawSync } from 'node:zlib';

const cost = (b) => deflateRawSync(b, { level: 6 }).length;

/** Stable sort of values by a small whole number. */
function sortBy(values, key) {
  let most = 0;
  for (let i = 0; i < key.length; i++) if (key[i] > most) most = key[i];
  const next = new Uint32Array(most + 2), out = new values.constructor(values.length);
  for (let i = 0; i < key.length; i++) next[key[i] + 1]++;
  for (let k = 0; k <= most; k++) next[k + 1] += next[k];
  for (let i = 0; i < key.length; i++) out[next[key[i]]++] = values[i];
  return out;
}

/** Byte planes of the zigzagged numbers, lowest first, and whether sorting the low bytes by the high ones pays. */
function planes(v) {
  const n = v.length, list = [];
  const z = Uint32Array.from(v, (x) => (x << 1) ^ (x >> 31));
  let top = 0;
  for (let i = 0; i < n; i++) if (z[i] > top) top = z[i];
  for (let p = 0; p === 0 || top >= 2 ** (8 * p); p++) list.push(Uint8Array.from(z, (x) => (x >>> (8 * p)) & 255));
  let bytes = list.reduce((s, b) => s + cost(b), 0), sorted = 0;
  if (list.length === 2) {
    const b = sortBy(list[0], list[1]), c = cost(b) + cost(list[1]);
    if (c < bytes * 0.995) { list[0] = b; bytes = c; sorted = 1; }
  }
  return { list, bytes, sorted };
}

export class Writer {
  columns = [];
  data = [];
  report = [];

  /** Whole numbers. Tries the given orders of difference and keeps the smallest. `lag`: numbers per record. `context`: see Columns.ints. */
  ints(name, values, { orders = [0, 1, 2], lag = 1, context } = {}) {
    let best;
    for (const order of orders) {
      let v = Int32Array.from(values);
      for (let i = 0; i < v.length; i++) if (v[i] !== values[i]) throw new Error(`${name}: ${values[i]} is no whole number of 32 bits`);
      for (let k = 0; k < order; k++) for (let i = v.length - 1; i >= lag; i--) v[i] -= v[i - lag];
      if (context) v = sortBy(v, context);
      const p = planes(v);
      if (!best || p.bytes < best.bytes) best = { ...p, order };
    }
    this.columns.push([name, values.length, best.list.length, best.order, lag, best.sorted]);
    this.data.push(...best.list);
    this.report.push([name, values.length, best.bytes, `order ${best.order}${best.sorted ? ' sorted' : ''}`]);
    return this;
  }

  bytes(name, values, context) {
    const b = context ? sortBy(Uint8Array.from(values), context) : Uint8Array.from(values);
    this.columns.push([name, b.length, 1, -1, 1, 0]);
    this.data.push(b);
    this.report.push([name, b.length, cost(b), 'bytes']);
    return this;
  }

  /** The gzip file. `head` holds `shape` and whatever the shape needs. */
  finish(head) {
    const text = Buffer.from(JSON.stringify({ ...head, columns: this.columns })), size = Buffer.alloc(4);
    size.writeUInt32LE(text.length);
    return gzipSync(Buffer.concat([size, text, ...this.data]), { level: 9 });
  }
}
