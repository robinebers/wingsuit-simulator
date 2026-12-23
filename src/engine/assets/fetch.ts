/** Downloading with retries, progress and errors that name the file. Runs in workers and on the main thread. */

/** Something went wrong with one file. `url` says which. */
export class AssetError extends Error {
  readonly url: string;
  readonly status?: number;
  constructor(url: string, reason: string, status?: number, cause?: unknown) {
    super(`${reason} (${url})`, { cause });
    this.name = 'AssetError';
    this.url = url;
    this.status = status;
  }
}

/** Bytes loaded so far and in total. */
export type ProgressFn = (loaded: number, total: number) => void;

export interface FetchOptions {
  signal?: AbortSignal;
  /** Further attempts after a failed one. Default 3, and 60 in five minutes for `low` ones: nobody waits for them, and networks come back. */
  retries?: number;
  /** Downloads that others may overtake. */
  low?: boolean;
  /** Called with the bytes received so far. Can go back to 0 when an attempt is repeated. */
  onBytes?: (received: number, total: number) => void;
}

const wait = (ms: number, signal?: AbortSignal) => new Promise<void>((ok, no) => {
  const stop = () => { clearTimeout(t); no(signal!.reason); };
  const t = setTimeout(() => { signal?.removeEventListener('abort', stop); ok(); }, ms);
  signal?.addEventListener('abort', stop, { once: true });
});

/** Downloads a file. Network failures, cut-off bodies and 408, 429 and 5xx answers are tried again, other errors are final. */
export async function fetchBytes(url: string, o: FetchOptions = {}): Promise<ArrayBuffer> {
  const attempts = 1 + (o.retries ?? (o.low ? 60 : 3));
  for (let n = 1; ; n++) {
    try {
      return await attempt(url, o);
    } catch (e) {
      if (o.signal?.aborted) throw o.signal.reason;
      const final = e instanceof AssetError && e.status !== undefined && ![408, 429].includes(e.status) && e.status < 500;
      if (final) throw e;
      if (n >= attempts) {
        const why = e instanceof AssetError ? e.message.slice(0, e.message.lastIndexOf(' (')) : `Network error: ${(e as Error)?.message ?? e}`;
        throw new AssetError(url, `${why}, gave up after ${n} attempt${n > 1 ? 's' : ''}`, (e as AssetError).status, e);
      }
      o.onBytes?.(0, 0);
      await wait(Math.min(5000, 200 * 4 ** (n - 1)) * (0.75 + Math.random() / 2), o.signal);
    }
  }
}

async function attempt(url: string, o: FetchOptions): Promise<ArrayBuffer> {
  const res = await fetch(url, { signal: o.signal, priority: o.low ? 'low' : 'auto' });
  if (!res.ok) throw new AssetError(url, `HTTP ${res.status} ${res.statusText}`.trim(), res.status);
  // Dev servers and many hosts answer a missing file with their start page and status 200.
  if (res.headers.get('content-type')?.includes('text/html') && !/\.html?$/i.test(new URL(url, 'http://x').pathname)) {
    throw new AssetError(url, 'The server sent a web page instead of the file, it probably does not exist', 404);
  }
  const total = res.headers.has('content-encoding') ? 0 : Number(res.headers.get('content-length') ?? 0);
  if (!res.body || !total) {
    const data = await res.arrayBuffer();
    o.onBytes?.(data.byteLength, data.byteLength);
    return data;
  }
  // Reads straight into the final buffer. Collecting chunks would leave twice the file as garbage in every worker.
  const reader = bytesReader(res.body);
  let buffer = new ArrayBuffer(total);
  let size = 0;
  while (size < total) {
    const { done, value } = reader ? await reader.read(new Uint8Array(buffer, size, total - size)) : await chunk(res.body);
    if (done || !value) throw new Error(`body ended after ${size} of ${total} bytes`);
    if (reader) buffer = value.buffer as ArrayBuffer;
    else new Uint8Array(buffer).set(value, size);
    size += value.length;
    o.onBytes?.(size, total);
  }
  await reader?.cancel();
  return buffer;
}

/** Undefined in Safari before 26.4, which hands out chunks of its own. */
function bytesReader(body: ReadableStream<Uint8Array>) {
  try { return body.getReader({ mode: 'byob' }); } catch { return undefined; }
}
async function chunk(body: ReadableStream<Uint8Array>) {
  const reader = body.getReader();
  try { return await reader.read(); } finally { reader.releaseLock(); }
}

/** Gives the memory of a buffer back now instead of at some later garbage collection. */
export const free = (b: ArrayBuffer) => { (b as ArrayBuffer & { transfer(size: number): ArrayBuffer }).transfer(0); };
