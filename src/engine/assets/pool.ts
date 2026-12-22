/** Main thread side of the decoding workers. */
import { AssetError } from './fetch';
import { yieldToMain } from './gpu';
import type { Range } from './decode';
import type { GLB } from './glb';
import type { Shape } from './packed';

/** What a worker can do. Every job downloads `url` first. */
export type Job =
  | { kind: 'bytes'; url: string }
  | { kind: 'gzip'; url: string; size?: number }
  | { kind: 'height'; url: string; samples: number; half?: { from: Range; to: Range } }
  | { kind: 'classes'; url: string; samples: number; half?: true }
  | { kind: 'image'; url: string }
  | { kind: 'strips'; url: string; low?: boolean }
  | { kind: 'packed'; url: string; shape: Shape; /** What the file builds on, see unpack(). */ base?: unknown }
  | { kind: 'glb'; url: string };

/** A picture cut into horizontal strips that are small enough to upload one per frame, see STRIP in worker.ts. */
export interface Strips { width: number; height: number; strips: ImageBitmap[] }

/** A decoded raster tile and, when asked for, the same ground at half the resolution. */
export interface Tile<A> { data: A; half?: A }

interface Results {
  bytes: ArrayBuffer;
  gzip: Uint8Array<ArrayBuffer>;
  height: Tile<Uint16Array<ArrayBuffer>>;
  classes: Tile<Uint8Array<ArrayBuffer>>;
  image: ImageBitmap;
  strips: Strips;
  packed: any;
  glb: GLB;
}

export interface Reply {
  id: number;
  received?: number;
  total?: number;
  result?: unknown;
  error?: { url: string; message: string; status?: number };
}

export interface RunOptions {
  signal?: AbortSignal;
  /** Bytes received so far and in total (0 if unknown). */
  onBytes?: (received: number, total: number) => void;
}

interface Pending { id: number; job: Job; o: RunOptions; done: (r: any) => void; fail: (e: unknown) => void; worker?: Slot }
interface Slot { worker: Worker; active: Set<Pending> }

/** Enough to decode faster than the GPU can take it, while the page, the audio and the GPU process keep their cores. */
const WORKERS = Math.max(2, Math.min(6, (globalThis.navigator?.hardwareConcurrency ?? 4) - 2));
/** One job can download while the other one decodes. */
const PER_WORKER = 2;
const IDLE_MS = 15000;

class Pool {
  private slots: Slot[] = [];
  private queue: Pending[] = [];
  private ids = 0;
  private idle?: ReturnType<typeof setTimeout>;

  run<K extends Job['kind']>(job: Extract<Job, { kind: K }>, o: RunOptions = {}): Promise<Results[K]> {
    // Workers resolve relative addresses against their own script, so make it absolute here.
    job = { ...job, url: new URL(job.url, globalThis.document?.baseURI ?? location.href).href };
    const { signal } = o;
    let stop = () => {};
    return new Promise<Results[K]>((done, fail) => {
      if (signal?.aborted) return fail(signal.reason);
      const p: Pending = { id: this.ids++, job, o, done, fail };
      stop = () => this.cancel(p);
      signal?.addEventListener('abort', stop);
      this.queue.push(p);
      this.pump();
    }).finally(() => signal?.removeEventListener('abort', stop));
  }

  /** Starts all workers ahead of the first job, one per task because each costs the main thread a few milliseconds. */
  async warmUp() {
    while (this.slots.length < WORKERS) {
      this.slots.push(this.spawn());
      await yieldToMain();
    }
    this.pump();
  }

  /** Ends all workers. The next job starts new ones. */
  dispose() {
    clearTimeout(this.idle);
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
  }

  private spawn(): Slot {
    const s: Slot = { worker: new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: 'assets' }), active: new Set() };
    s.worker.onmessage = (e: MessageEvent<Reply>) => {
      const m = e.data;
      const p = [...s.active].find((x) => x.id === m.id);
      if (!p) { // cancelled meanwhile
        const r = m.result as Partial<ImageBitmap & Strips> | undefined;
        for (const b of r?.strips ?? [r]) b?.close?.();
        return;
      }
      if (m.received !== undefined) return p.o.onBytes?.(m.received, m.total ?? 0);
      s.active.delete(p);
      if (m.error) p.fail(Object.assign(new AssetError(m.error.url, '', m.error.status), { message: m.error.message }));
      else p.done(m.result);
      this.pump();
    };
    // The script itself failed. Its jobs cannot finish any more.
    s.worker.onerror = (e) => {
      this.slots = this.slots.filter((x) => x !== s);
      s.worker.terminate();
      for (const p of s.active) p.fail(new AssetError(p.job.url, `A decoding worker crashed: ${e.message || 'could not start'}`));
      this.pump();
    };
    return s;
  }

  private pump() {
    clearTimeout(this.idle);
    let grown = false;
    while (this.queue.length) {
      let s = this.slots.reduce<Slot | undefined>((a, b) => (!a || b.active.size < a.active.size ? b : a), undefined);
      if ((!s || s.active.size) && this.slots.length < WORKERS) {
        // One new worker per task, see warmUp(). The rest of the queue waits for the next one.
        if (grown) return void yieldToMain().then(() => this.pump());
        this.slots.push((s = this.spawn()));
        grown = true;
      }
      if (!s || s.active.size >= PER_WORKER) return;
      const p = this.queue.shift()!;
      p.worker = s;
      s.active.add(p);
      s.worker.postMessage({ id: p.id, job: p.job });
    }
    if (this.slots.every((s) => !s.active.size)) this.idle = setTimeout(() => this.dispose(), IDLE_MS);
  }

  private cancel(p: Pending) {
    this.queue = this.queue.filter((x) => x !== p);
    if (p.worker?.active.delete(p)) { p.worker.worker.postMessage({ id: p.id }); this.pump(); }
    p.fail(p.o.signal!.reason);
  }
}

export const pool = new Pool();
