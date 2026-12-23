/** Small GPU helpers shared by the asset loaders: feature checks, shader variants, pipeline cache, memory budget. */

/** Optional WebGPU features the loaders use. All of them exist on Apple Silicon in Chrome. */
export const ASSET_FEATURES = ['texture-compression-bc', 'texture-formats-tier1', 'shader-f16'] as GPUFeatureName[];

export function requireFeatures(device: GPUDevice, names: readonly GPUFeatureName[], what: string) {
  const missing = names.filter((f) => !device.features.has(f));
  if (missing.length) throw new Error(`${what} needs a GPUDevice with the feature${missing.length > 1 ? 's' : ''} ${missing.join(', ')}.`);
}

export type Defines = Record<string, number | string | boolean>;

/**
 * The lines of a shader with their numbers. What stands between `#repeat j 4` and `#end` is there four times, with 0 to 3 for `@{j}`. May be
 * nested.
 */
export function shaderLines(code: string): [text: string, line: number][] {
  const lines = code.split('\n').map((text, i): [string, number] => [text, i + 1]);
  for (let end; (end = lines.findIndex(([text]) => /^\s*#end\b/.test(text))) >= 0;) {
    const start = lines.slice(0, end).findLastIndex(([text]) => /^\s*#repeat\b/.test(text));
    const [, name, times] = lines[start]?.[0].match(/#repeat\s+(\w+)\s+(\d+)/) ?? [];
    if (!name) throw new Error(`#end without #repeat in line ${lines[end][1]}`);
    const body = lines.slice(start + 1, end);
    const copies = Array.from({ length: Number(times) }, (_, k) => body.map(([text, line]): [string, number] => [text.replaceAll(`@{${name}}`, String(k)), line]));
    lines.splice(start, end - start + 1, ...copies.flat());
  }
  return lines;
}

/** Resolves `#repeat`, `#if NAME` / `#else` / `#endif` and puts in the values of names that are numbers or strings. Keeps line numbers up to the first `#repeat`. */
export function preprocess(code: string, defines: Defines): string {
  const open: boolean[] = [];
  let out = shaderLines(code).map(([line]) => {
    const m = line.match(/^\s*#(if|else|endif)\b\s*(\w*)/);
    if (!m) return open.every(Boolean) ? line : '';
    if (m[1] === 'if') open.push(!!defines[m[2]]);
    else if (m[1] === 'else') open.push(!open.pop());
    else open.pop();
    return '';
  }).join('\n');
  for (const [k, v] of Object.entries(defines)) if (typeof v !== 'boolean') out = out.replace(new RegExp(`\\b${k}\\b`, 'g'), String(v));
  return out;
}

const caches = new WeakMap<GPUDevice, Map<string, Promise<unknown>>>();

/** Makes something once per device. A failed attempt is forgotten, so the next call tries again. */
export function perDevice<T>(device: GPUDevice, key: string, make: () => Promise<T>): Promise<T> {
  let m = caches.get(device);
  if (!m) caches.set(device, (m = new Map()));
  let p = m.get(key) as Promise<T> | undefined;
  if (!p) {
    m.set(key, (p = make()));
    p.catch(() => m.delete(key));
  }
  return p;
}

async function shaderModule(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  const module = device.createShaderModule({ label, code });
  if (!import.meta.env.DEV) return module;
  const bad = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (bad.length) throw new Error(`${label}: ${bad.map((m) => `line ${m.lineNum}: ${m.message}`).join('; ')}`);
  return module;
}

export function computePipeline(device: GPUDevice, label: string, code: string, defines: Defines = {}): Promise<GPUComputePipeline> {
  return perDevice(device, `${label} ${JSON.stringify(defines)}`, async () => {
    const module = await shaderModule(device, label, preprocess(code, defines));
    return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module } });
  });
}

/** A pipeline that fills its targets with one triangle: vertex stage `vs`, fragment stage `entry`. */
export function fillPipeline(device: GPUDevice, label: string, code: string, entry: string, formats: GPUTextureFormat[], defines: Defines = {}): Promise<GPURenderPipeline> {
  return perDevice(device, `${label} ${entry} ${formats} ${JSON.stringify(defines)}`, async () => {
    const module = await shaderModule(device, label, preprocess(code, defines));
    return device.createRenderPipelineAsync({
      label: `${label} ${entry}`, layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: entry, targets: formats.map((format) => ({ format })) },
    });
  });
}

/** A uniform buffer with its content. Not mapped at creation: in Safari that asks the GPU process and stops the page until it answers. */
export function uniformBuffer(device: GPUDevice, label: string, words: ArrayLike<number>): GPUBuffer {
  const b = device.createBuffer({ label, size: Math.ceil(words.length / 4) * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(b, 0, new Int32Array(words));
  return b;
}

export const mipCount = (w: number, h: number) => 1 + Math.floor(Math.log2(Math.max(w, h)));
export const mipSize = (size: number, mip: number) => Math.max(1, size >> mip);

/**
 * Keeps the temporary memory of all loaders together below a limit. A loader reserves its whole peak in one go and gives
 * it back at the end, so loaders can wait for each other but never deadlock. A request above the limit runs alone.
 */
class MemoryBudget {
  used = 0;
  peak = 0;
  private waiting: { bytes: number; go: () => void }[] = [];
  constructor(readonly limit: number) {}

  async reserve(bytes: number): Promise<() => void> {
    if (this.waiting.length || !this.fits(bytes)) await new Promise<void>((go) => this.waiting.push({ bytes, go }));
    else this.take(bytes);
    let open = true;
    return () => {
      if (!open) return;
      open = false;
      this.used -= bytes;
      while (this.waiting.length && this.fits(this.waiting[0].bytes)) {
        const w = this.waiting.shift()!;
        this.take(w.bytes);
        w.go();
      }
    };
  }
  private fits(bytes: number) { return this.used === 0 || this.used + bytes <= this.limit; }
  private take(bytes: number) { this.used += bytes; this.peak = Math.max(this.peak, this.used); }
}

/** Shared by every loader on the page. */
export const temporaryMemory = new MemoryBudget(600e6);

/**
 * Runs `job` for every item, at most `limit` at a time. After a failure it starts no more jobs and calls `stop`. It then
 * waits for the running ones before it rejects with the first error, so the caller can safely free what they were using.
 */
export async function forEachLimit<T>(items: readonly T[], limit: number, job: (item: T, index: number) => Promise<void>, stop?: () => void): Promise<void> {
  let next = 0;
  let failure: { error: unknown } | undefined;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length && !failure) {
      const i = next++;
      try { await job(items[i], i); } catch (error) {
        if (!failure) { failure = { error }; stop?.(); }
      }
    }
  }));
  if (failure) throw failure.error;
}

/** A fixed set of reusable things. */
export class Slots<T> {
  private free: T[];
  private waiting: ((t: T) => void)[] = [];
  constructor(readonly all: T[]) { this.free = [...all]; }
  take(): Promise<T> {
    const t = this.free.pop();
    return t !== undefined ? Promise.resolve(t) : new Promise((go) => this.waiting.push(go));
  }
  give(t: T) {
    const go = this.waiting.shift();
    if (go) go(t);
    else this.free.push(t);
  }
}

/** Lets the event loop run once: input, rendering, other tasks. */
export const yieldToMain = () => new Promise<void>((go) => {
  const c = new MessageChannel();
  c.port1.onmessage = () => { c.port1.close(); go(); };
  c.port2.postMessage(0);
});

/** Resolves when the browser has taken over all that the queue was given so far. The GPU need not have done it yet. */
export async function taken(device: GPUDevice): Promise<void> {
  device.pushErrorScope('validation');
  await device.popErrorScope();
}

const lines = new WeakMap<GPUDevice, Promise<void>>();
/**
 * Writes megabytes to the queue, one caller after another. What the browser has not taken over yet fills a small memory, and when there is
 * no room left, the next write stops the page: in Chrome for up to 4.5 s while it is busy with shaders.
 */
export function inTurn(device: GPUDevice, write: () => void): Promise<void> {
  const turn = (lines.get(device) ?? taken(device)).then(() => { write(); return taken(device); });
  lines.set(device, turn.catch(() => {}));
  return turn;
}
