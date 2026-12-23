/** Worker side of pool.ts: downloads and decodes one file per job. */
import { decodeClasses, decodeHeights, gunzip, halveClasses, halveHeights, packClasses } from './decode';
import { AssetError, fetchBytes, free, type FetchOptions } from './fetch';
import { parseGLB, transferables } from './glb';
import { unpack } from './packed';
import type { Job, Reply } from './pool';

/**
 * Texels per strip. Chrome's GPU process needs 4 ms for a whole picture of 2048² and less than 1 ms for this much. Safari copies the whole
 * bitmap for every part of it that is uploaded (6 to 11 ms on the main thread), so the cutting has to happen here.
 */
const STRIP = 1 << 19;
/** These two options keep every channel exactly as stored, also under alpha 0. WebCodecs' ImageDecoder does not. */
const AS_STORED: ImageBitmapOptions = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const running = new Map<number, AbortController>();

async function run(job: Job, o: FetchOptions): Promise<{ result: unknown; transfer: Transferable[] }> {
  const data = await fetchBytes(job.url, o);
  switch (job.kind) {
    case 'bytes':
      return { result: data, transfer: [data] };
    case 'gzip': {
      const b = await gunzip(data, job.size);
      if (b.buffer !== data) free(data);
      return { result: b, transfer: [b.buffer] };
    }
    case 'height': {
      const v = decodeHeights(data, job.samples);
      free(data);
      const half = job.half && halveHeights(v, job.samples, job.half.from, job.half.to);
      return { result: { data: v, half }, transfer: half ? [v.buffer, half.buffer] : [v.buffer] };
    }
    case 'classes': {
      const v = decodeClasses(data, job.samples);
      free(data);
      const packed = packClasses(v);
      const half = job.half && packClasses(halveClasses(v, job.samples));
      return { result: { data: packed, half }, transfer: half ? [packed.buffer, half.buffer] : [packed.buffer] };
    }
    case 'image':
    case 'strips': {
      const file = new Blob([data]);
      free(data);
      const side = job.kind === 'image' ? job.side : undefined;
      const image = await createImageBitmap(file, side ? { ...AS_STORED, resizeWidth: side, resizeHeight: side, resizeQuality: 'medium' } : AS_STORED);
      if (job.kind === 'image') return { result: image, transfer: [image] };
      const { width, height } = image;
      const rows = Math.max(4, Math.floor(STRIP / width));
      const strips: ImageBitmap[] = [];
      for (let y = 0; y < height; y += rows) strips.push(await createImageBitmap(image, 0, y, width, Math.min(rows, height - y), AS_STORED));
      image.close();
      return { result: { width, height, strips }, transfer: strips };
    }
    case 'packed': {
      const b = await gunzip(data);
      if (b.buffer !== data) free(data);
      return unpack(job.shape, b, job.base);
    }
    case 'glb': {
      const g = parseGLB(data);
      return { result: g, transfer: transferables(g) };
    }
  }
}

ctx.onmessage = async (e: MessageEvent<{ id: number; job?: Job; low?: boolean; retries?: number }>) => {
  const { id, job, low, retries } = e.data;
  if (!job) { running.get(id)?.abort(); return; }
  const abort = new AbortController();
  running.set(id, abort);
  const reply = (r: Reply, transfer: Transferable[] = []) => ctx.postMessage(r, transfer);
  let told = 0;
  try {
    const onBytes = (n: number, total: number) => {
      if (n - told > 131072 || n < told) { told = n; reply({ id, received: n, total }); }
    };
    const { result, transfer } = await run(job, { signal: abort.signal, onBytes, low, retries });
    reply({ id, result }, transfer);
  } catch (err) {
    // What fails after the download is the content.
    const a = err instanceof AssetError ? err : new AssetError(job.url, `Cannot decode this ${job.kind} file: ${(err as Error)?.message ?? err}`);
    reply({ id, error: { url: a.url, message: a.message, status: a.status } });
  } finally {
    running.delete(id);
  }
};
