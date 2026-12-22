import type { ProgressFn } from './fetch';

/** One file of a tiled raster. `tx` counts east, `ty` counts south. */
export interface TileRef {
  tx: number;
  ty: number;
  /** File name relative to `base`, or an absolute address. */
  file: string;
  /** Size of the file, for progress. */
  bytes: number;
}

/** A square raster cut into square tiles, as the manifests in public/world describe it. Extra fields are fine. */
export interface TileLevel {
  /** Samples or pixels per side of the whole raster and of one tile. */
  size: number;
  tile: number;
  tiles: TileRef[];
}

export interface LoadOptions {
  /** Where relative file names start. Default is `world/` under the site's base address. */
  base?: string;
  signal?: AbortSignal;
  onProgress?: ProgressFn;
  /** Name for GPU debugging tools. */
  label?: string;
}

const defaultBase = `${import.meta.env?.BASE_URL ?? '/'}world/`;

export function fileUrl(file: string, base = defaultBase): string {
  return /^([a-z]+:|\/)/i.test(file) ? file : base.replace(/\/?$/, '/') + file;
}

/** Fails early and clearly when a manifest does not describe a complete grid. */
export function checkTiles(level: TileLevel, what: string) {
  const n = level.size / level.tile;
  if (!Number.isInteger(n) || n < 1) throw new Error(`${what}: ${level.size} is not a multiple of the tile size ${level.tile}.`);
  const seen = new Set(level.tiles.map((t) => t.ty * n + t.tx));
  const wrong = level.tiles.find((t) => !(t.tx >= 0 && t.ty >= 0 && t.tx < n && t.ty < n));
  if (wrong) throw new Error(`${what}: tile ${wrong.tx}, ${wrong.ty} (${wrong.file}) lies outside of the ${n} x ${n} grid.`);
  if (seen.size !== n * n || level.tiles.length !== n * n) throw new Error(`${what}: the manifest lists ${level.tiles.length} tiles, a complete ${n} x ${n} grid has ${n * n}.`);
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
