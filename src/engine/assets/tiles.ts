import type { ProgressFn } from './fetch';

/** One file of a tiled raster. `tx` counts east, `ty` counts south. */
export interface TileRef {
  tx: number;
  ty: number;
  /** File name relative to `base`, or an absolute address. */
  file: string;
  /** Size of the file, for progress. */
  bytes: number;
  /** Photos only: the tile at half the resolution. It is loaded instead, and the tile itself follows while the game runs (finer.ts). */
  small?: { file: string; bytes: number };
}

/** A square raster cut into square tiles, as the manifests in public/world describe it. Extra fields are fine. */
export interface TileLevel {
  /** Samples or pixels per side of the whole raster and of one tile. */
  size: number;
  tile: number;
  tiles: TileRef[];
  /** This square, in samples, is made from the next finer level, which reaches `margin` further. Tiles wholly inside are not in the list. */
  inner?: { x: number; y: number; size: number; margin: number };
}

export interface LoadOptions {
  /** Where relative file names start. Default is `world/` under the site's base address. */
  base?: string;
  signal?: AbortSignal;
  onProgress?: ProgressFn;
  /** See RunOptions in pool.ts: 1 for the ground, 2 for trees and houses, 3 for the rest. Without it the first picture waits for the file. */
  rank?: number;
  /** Name for GPU debugging tools. */
  label?: string;
}

const defaultBase = `${import.meta.env?.BASE_URL ?? '/'}world/`;

export function fileUrl(file: string, base = defaultBase): string {
  return /^([a-z]+:|\/)/i.test(file) ? file : base.replace(/\/?$/, '/') + file;
}

/** Fails early and clearly when a manifest does not describe a complete grid. */
export function checkTiles(level: TileLevel, what: string) {
  const { size, tile, inner, tiles } = level;
  const n = size / tile;
  if (!Number.isInteger(n) || n < 1) throw new Error(`${what}: ${size} is not a multiple of the tile size ${tile}.`);
  const seen = new Set(tiles.map((t) => t.ty * n + t.tx));
  const wrong = tiles.find((t) => !(t.tx >= 0 && t.ty >= 0 && t.tx < n && t.ty < n));
  if (wrong) throw new Error(`${what}: tile ${wrong.tx}, ${wrong.ty} (${wrong.file}) lies outside of the ${n} x ${n} grid.`);
  const across = (from: number) => Math.max(0, Math.floor((from + inner!.size) / tile) - Math.ceil(from / tile));
  const needed = n * n - (inner ? across(inner.x) * across(inner.y) : 0);
  if (seen.size !== needed || tiles.length !== needed) throw new Error(`${what}: the manifest lists ${tiles.length} tiles, a complete ${n} x ${n} grid has ${needed}.`);
}

/** Share of a file's progress that belongs to the download. The rest comes when its data is on the GPU. */
const DOWNLOAD = 0.9;

/** Adds up the progress of many files. */
export class FileProgress {
  private sizes: number[];
  private got: number[];
  private total: number;
  constructor(sizes: number[], private report?: ProgressFn) {
    this.sizes = sizes.map((s) => s || 1); // a manifest without sizes still gives a bar, file by file
    this.got = sizes.map(() => 0);
    this.total = this.sizes.reduce((a, b) => a + b, 0);
  }
  received(i: number, bytes: number) { this.set(i, Math.min(1, bytes / this.sizes[i]) * DOWNLOAD); }
  finished(i: number) { this.set(i, 1); }
  private set(i: number, share: number) {
    this.got[i] = Math.max(this.got[i], share * this.sizes[i]);
    this.report?.(this.got.reduce((a, b) => a + b, 0), this.total);
  }
}

/** Aborts when the caller's signal does, or when stop() is called because a sibling failed. */
export function linkedAbort(signal?: AbortSignal) {
  const c = new AbortController();
  const all = signal ? AbortSignal.any([signal, c.signal]) : c.signal;
  return { signal: all, stop: () => c.abort(new DOMException('Another file of the same asset failed.', 'AbortError')) };
}
