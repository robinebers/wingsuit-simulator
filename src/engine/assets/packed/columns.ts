/**
 * Packed files: whole numbers in named columns, stored as differences and cut into byte planes, because gzip finds little in
 * mixed records and a lot in columns. Written by tools/pack/columns.mjs. Format: docs/assets/assets.md.
 */

/** Name, numbers, bytes per number, order of the difference (-1 plain bytes), numbers per record, and 1 when the low bytes are sorted by the high ones. */
export type ColumnInfo = [name: string, count: number, planes: number, order: number, lag: number, sorted: number];
/** What a file says about itself. Every shape adds what it needs. */
export interface Head { shape: string; columns: ColumnInfo[]; [more: string]: any }

export class Columns {
  readonly head: Head;
  private file: Uint8Array<ArrayBuffer>;
  private at = new Map<string, { info: ColumnInfo; offset: number }>();

  constructor(file: Uint8Array<ArrayBuffer>) {
    this.file = file;
    const size = new DataView(file.buffer, file.byteOffset).getUint32(0, true);
    this.head = JSON.parse(new TextDecoder().decode(file.subarray(4, 4 + size)));
    let offset = 4 + size;
    for (const info of this.head.columns) {
      this.at.set(info[0], { info, offset });
      offset += info[1] * info[2];
    }
    if (offset !== file.length) throw new Error(`is ${file.length} bytes long instead of ${offset}`);
  }

  has(name: string) { return this.at.has(name); }

  private find(name: string) {
    const c = this.at.get(name);
    if (!c) throw new Error(`has no column ${name}`);
    return c;
  }

  /** A column of plain bytes, as a view into the file. `context` as in ints(). */
  bytes(name: string, context?: ArrayLike<number>): Uint8Array<ArrayBuffer> {
    const { info: [, count], offset } = this.find(name);
    const b = this.file.subarray(offset, offset + count);
    return context ? unsort(b, context, count) : b;
  }

  /**
   * The numbers of a column. With `context` they lie sorted by it in the file: numbers that are alike, because something that is
   * known already is alike, get a code of their own from gzip.
   */
  ints(name: string, context?: ArrayLike<number>): Int32Array<ArrayBuffer> {
    const { info: [, count, planes, order, lag, sorted], offset } = this.find(name);
    const out = new Int32Array(count);
    for (let p = planes - 1; p >= 0; p--) {
      let b = this.file.subarray(offset + p * count, offset + (p + 1) * count);
      if (sorted && p === 0) b = unsort(b, out, count);
      for (let i = 0; i < count; i++) out[i] = (out[i] << 8) | b[i];
    }
    for (let i = 0; i < count; i++) { const z = out[i]; out[i] = (z >>> 1) ^ -(z & 1); }
    if (context) out.set(unsort(out, context, count));
    // Order 2 continues the straight line through the last two numbers: the difference of the differences is stored.
    for (let k = 0; k < order; k++) for (let i = lag; i < count; i++) out[i] += out[i - lag];
    return out;
  }
}

/** Puts values that were sorted by `key` (stable, 0 .. 65535) back into place. */
function unsort<T extends Uint8Array<ArrayBuffer> | Int32Array<ArrayBuffer>>(sorted: T, key: ArrayLike<number>, count: number): T {
  let most = 0;
  for (let i = 0; i < count; i++) if (key[i] > most) most = key[i];
  const next = new Uint32Array(most + 2);
  for (let i = 0; i < count; i++) next[key[i] + 1]++;
  for (let k = 0; k <= most; k++) next[k + 1] += next[k];
  const out = new (sorted.constructor as new (n: number) => T)(count);
  for (let i = 0; i < count; i++) out[i] = sorted[next[key[i]]++];
  return out;
}
