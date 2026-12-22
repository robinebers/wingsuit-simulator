/** The plain shape: columns go back to their places in a binary that code or the GPU reads as it is. */
import type { Columns } from './columns';

/**
 * Column, first byte inside a record and kind of number. `f32` is stored as whole steps, `steps` of them make 1. `corner` are the
 * u16 corners of triangles: 0 the next vertex that nobody has used yet, else how far back from there.
 */
export type Field = [column: string, at: number, type: 'u8' | 'u16' | 'u32' | 'f32' | 'corner', steps?: number];
/** Records of `stride` bytes in one or more places, each with its first byte and its number of records. All places share the columns. */
export interface Table { stride: number; runs: [at: number, count: number][]; fields: Field[] }

export interface Records {
  data: Uint8Array<ArrayBuffer>;
  /** What the file says about its content: the manifest. */
  about: any;
}

export function unpackRecords(c: Columns): { result: Records; transfer: ArrayBuffer[] } {
  const { size, tables, about } = c.head as unknown as { size: number; tables: Table[]; about: unknown };
  const data = new Uint8Array(size), view = new DataView(data.buffer);
  for (const { stride, runs, fields } of tables) for (const [name, first, type, steps = 1] of fields) {
    const v = c.ints(name);
    let i = 0;
    for (const [at, count] of runs) {
      let o = at + first, unused = 0;
      const end = i + count;
      if (type === 'u8') for (; i < end; i++, o += stride) data[o] = v[i];
      else if (type === 'u16') for (; i < end; i++, o += stride) view.setUint16(o, v[i], true);
      else if (type === 'u32') for (; i < end; i++, o += stride) view.setUint32(o, v[i], true);
      else if (type === 'f32') for (; i < end; i++, o += stride) view.setFloat32(o, v[i] / steps, true);
      else for (; i < end; i++, o += stride) view.setUint16(o, v[i] ? unused - v[i] : unused++, true);
    }
  }
  return { result: { data, about }, transfer: [data.buffer] };
}
