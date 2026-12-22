/** Worker side of pool.ts: downloads and decodes one file per job. */
import { decodeClasses, decodeHeights, gunzip, halveClasses, halveHeights } from './decode';
import { AssetError, fetchBytes, free } from './fetch';
import { parseGLB, transferables } from './glb';
import type { Job, Reply } from './pool';

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const running = new Map<number, AbortController>();

async function run(job: Job, onBytes: (n: number, total: number) => void, signal: AbortSignal): Promise<{ result: unknown; transfer: Transferable[] }> {
  const data = await fetchBytes(job.url, { signal, onBytes });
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
      const half = job.half && halveClasses(v, job.samples);
      return { result: { data: v, half }, transfer: half ? [v.buffer, half.buffer] : [v.buffer] };
    }
    case 'image': {
      // These two options keep every channel exactly as stored, also under alpha 0. WebCodecs' ImageDecoder does not.
      const file = new Blob([data]);
      free(data);
      const image = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      return { result: image, transfer: [image] };
    }
    case 'glb': {
      const g = parseGLB(data);
      return { result: g, transfer: transferables(g) };
    }
  }
}

ctx.onmessage = async (e: MessageEvent<{ id: number; job?: Job }>) => {
  const { id, job } = e.data;
  if (!job) { running.get(id)?.abort(); return; }
  const abort = new AbortController();
  running.set(id, abort);
  const reply = (r: Reply, transfer: Transferable[] = []) => ctx.postMessage(r, transfer);
  let told = 0;
  try {
    const { result, transfer } = await run(job, (n, total) => {
      if (n - told > 131072 || n < told) { told = n; reply({ id, received: n, total }); }
    }, abort.signal);
    reply({ id, result }, transfer);
  } catch (err) {
    // What fails after the download is the content.
    const a = err instanceof AssetError ? err : new AssetError(job.url, `Cannot decode this ${job.kind} file: ${(err as Error)?.message ?? err}`);
    reply({ id, error: { url: a.url, message: a.message, status: a.status } });
  } finally {
    running.delete(id);
  }
};
