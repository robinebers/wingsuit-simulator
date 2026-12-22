/** Every kind of packed file and what it unpacks to. Pure functions on numbers: they run in the workers, in tests and in tools/pack. */
import { Columns } from './columns';
import { unpackBricks } from './bricks';
import { unpackCrowns } from './crowns';
import { unpackFigure, type Figure } from './figure';
import { unpackBoxes, unpackHouses, type Houses } from './houses';
import { unpackRecords, type Records } from './records';
import { unpackTrees, type Trees } from './trees';

export interface Shapes { records: Records; trees: Trees; crowns: Uint32Array<ArrayBuffer>; bricks: Uint8Array<ArrayBuffer>; houses: Houses; figure: Figure; boxes: Uint32Array<ArrayBuffer> }
export type Shape = keyof Shapes;

const UNPACK: { [K in Shape]: (c: Columns, base: any) => { result: Shapes[K]; transfer: ArrayBuffer[] } } = {
  records: unpackRecords, trees: unpackTrees, crowns: unpackCrowns, bricks: unpackBricks, houses: unpackHouses, boxes: unpackBoxes, figure: unpackFigure,
};

/** `file` is the content after gunzip, `base` what the shape needs from another file (boxes: the houses). */
export function unpack<K extends Shape>(shape: K, file: Uint8Array<ArrayBuffer>, base?: unknown) {
  const c = new Columns(file);
  if (c.head.shape !== shape) throw new Error(`holds ${c.head.shape} instead of ${shape}`);
  return UNPACK[shape](c, base);
}
