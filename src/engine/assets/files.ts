import { type GLB } from './glb';
import { AssetError } from './fetch';
import type { Shape, Shapes } from './packed';
import { pool } from './pool';
import { fileUrl, type LoadOptions } from './tiles';

const report = (o: LoadOptions) => ({ signal: o.signal, rank: o.rank, onBytes: (n: number, total: number) => { if (total) o.onProgress?.(n, total); } });
const done = <T>(o: LoadOptions, r: T): T => { o.onProgress?.(1, 1); return r; };

/** Downloads a file as it is. */
export const loadBytes = async (file: string, o: LoadOptions = {}): Promise<ArrayBuffer> =>
  done(o, await pool.run<'bytes'>({ kind: 'bytes', url: fileUrl(file, o.base) }, report(o)));

/** Downloads and unpacks a gzip file. `size` is the unpacked size if you know it, that saves a copy and checks the file. */
export const loadGzip = async (file: string, o: LoadOptions & { size?: number } = {}): Promise<Uint8Array<ArrayBuffer>> =>
  done(o, await pool.run<'gzip'>({ kind: 'gzip', url: fileUrl(file, o.base), size: o.size }, report(o)));

const shared = new Map<string, Promise<unknown>>();
/** One download for all who ask for the same file, until forgetFiles(). A failed one is not kept. */
function once<T>(url: string, load: () => Promise<T>): Promise<T> {
  let p = shared.get(url) as Promise<T> | undefined;
  if (!p) {
    shared.set(url, (p = load()));
    p.catch(() => shared.delete(url));
  }
  return p;
}
/** Gives the memory of shared files back, once every module has asked for its own. */
export const forgetFiles = () => shared.clear();

/**
 * Downloads and unpacks a file made by tools/pack. `shared`: others load it too, so do not change what you get. `on` is what a
 * shape needs from another file.
 */
export function loadPacked<K extends Shape>(shape: K, file: string, o: LoadOptions & { shared?: boolean; on?: unknown } = {}): Promise<Shapes[K]> {
  const url = fileUrl(file, o.base), load = () => pool.run<'packed'>({ kind: 'packed', url, shape, base: o.on }, report(o)) as Promise<Shapes[K]>;
  return (o.shared ? once(url, load) : load()).then((r) => done(o, r));
}

/** Downloads and parses JSON, for example a manifest. */
export async function loadJSON<T = unknown>(file: string, o: LoadOptions = {}): Promise<T> {
  const text = new TextDecoder().decode(await once(fileUrl(file, o.base), () => loadBytes(file, o)));
  try { return JSON.parse(text) as T; } catch (e) { throw new AssetError(fileUrl(file, o.base), `Not valid JSON: ${(e as Error).message}`); }
}

/** Downloads and parses a .glb file. */
export const loadGLB = async (file: string, o: LoadOptions = {}): Promise<GLB> =>
  done(o, await pool.run<'glb'>({ kind: 'glb', url: fileUrl(file, o.base) }, report(o)));
