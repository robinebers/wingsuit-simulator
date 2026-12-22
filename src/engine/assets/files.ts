import { type GLB } from './glb';
import { AssetError } from './fetch';
import { pool } from './pool';
import { fileUrl, type LoadOptions } from './tiles';

const report = (o: LoadOptions) => ({ signal: o.signal, onBytes: (n: number, total: number) => { if (total) o.onProgress?.(n, total); } });
const done = <T>(o: LoadOptions, r: T): T => { o.onProgress?.(1, 1); return r; };

/** Downloads a file as it is. */
export const loadBytes = async (file: string, o: LoadOptions = {}): Promise<ArrayBuffer> =>
  done(o, await pool.run<'bytes'>({ kind: 'bytes', url: fileUrl(file, o.base) }, report(o)));

/** Downloads and unpacks a gzip file. `size` is the unpacked size if you know it, that saves a copy and checks the file. */
export const loadGzip = async (file: string, o: LoadOptions & { size?: number } = {}): Promise<Uint8Array<ArrayBuffer>> =>
  done(o, await pool.run<'gzip'>({ kind: 'gzip', url: fileUrl(file, o.base), size: o.size }, report(o)));

/** Downloads and parses JSON, for example a manifest. */
export async function loadJSON<T = unknown>(file: string, o: LoadOptions = {}): Promise<T> {
  const text = new TextDecoder().decode(await loadBytes(file, o));
  try { return JSON.parse(text) as T; } catch (e) { throw new AssetError(fileUrl(file, o.base), `Not valid JSON: ${(e as Error).message}`); }
}

/** Downloads and parses a .glb file. */
export const loadGLB = async (file: string, o: LoadOptions = {}): Promise<GLB> =>
  done(o, await pool.run<'glb'>({ kind: 'glb', url: fileUrl(file, o.base) }, report(o)));
