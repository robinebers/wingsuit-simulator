/** GPU time per named pass through timestamp queries, read back a few frames late and smoothed. */
const MAX = 128;

export class Profiler {
  readonly enabled: boolean;
  /** Smoothed milliseconds per pass name. */
  readonly ms: Record<string, number> = {};
  /** Smoothed time from the first to the last pass of a frame. */
  gpuMs = 0;
  /** The same for single frames, oldest first. Whoever reads them empties the list. */
  readonly frames: number[] = [];
  private set?: GPUQuerySet;
  private resolveBuf?: GPUBuffer;
  private free: GPUBuffer[] = [];
  private names: { name: string; done?: (ms: number) => void }[] = [];

  constructor(private device: GPUDevice) {
    this.enabled = device.features.has('timestamp-query');
    if (!this.enabled) return;
    this.set = device.createQuerySet({ type: 'timestamp', count: MAX * 2 });
    this.resolveBuf = device.createBuffer({
      size: MAX * 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    for (let i = 0; i < 4; i++)
      this.free.push(device.createBuffer({ size: MAX * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
  }

  /**
   * Pass this as `timestampWrites` of a render or compute pass. Several passes may share a name; times add up. `done` gets the time of
   * this one pass, a few frames later and not for every frame.
   */
  pass(name: string, done?: (ms: number) => void): GPURenderPassTimestampWrites & GPUComputePassTimestampWrites | undefined {
    if (!this.set || this.names.length >= MAX) return undefined;
    const i = this.names.push({ name, done }) - 1;
    return { querySet: this.set, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 };
  }

  /** Call once per frame before finishing the encoder. Returns a function to call right after submit. */
  resolve(encoder: GPUCommandEncoder): () => void {
    const names = this.names;
    this.names = [];
    const buf = names.length ? this.free.pop() : undefined;
    if (!this.set || !this.resolveBuf || !buf) return () => {};
    encoder.resolveQuerySet(this.set, 0, names.length * 2, this.resolveBuf, 0);
    encoder.copyBufferToBuffer(this.resolveBuf, 0, buf, 0, names.length * 16);
    return () => {
      buf
        .mapAsync(GPUMapMode.READ, 0, names.length * 16)
        .then(() => {
          const t = new BigUint64Array(buf.getMappedRange(0, names.length * 16));
          const sum: Record<string, number> = {};
          const spans = names
            .map((p, i) => ({ ...p, begin: Number(t[i * 2]), end: Number(t[i * 2 + 1]) }))
            .filter((p) => p.end > p.begin)
            .sort((p, q) => p.end - q.end);
          // Passes overlap on Apple GPUs: the vertex stage of the next one starts while earlier ones still shade. Each pass
          // only counts the time after the previous one ended, so the parts add up to the whole.
          const lo = Math.min(...spans.map((p) => p.begin));
          let hi = lo;
          for (const p of spans) {
            const ms = (p.end - Math.max(p.begin, hi)) / 1e6;
            sum[p.name] = (sum[p.name] ?? 0) + ms;
            p.done?.(ms);
            hi = p.end;
          }
          buf.unmap();
          this.free.push(buf);
          for (const n in sum) this.ms[n] = this.ms[n] === undefined ? sum[n] : this.ms[n] * 0.9 + sum[n] * 0.1;
          for (const n in this.ms) if (!(n in sum)) this.ms[n] *= 0.9;
          if (hi <= lo) return;
          const ms = (hi - lo) / 1e6;
          this.gpuMs = this.gpuMs === 0 ? ms : this.gpuMs * 0.9 + ms * 0.1;
          if (this.frames.push(ms) > 60) this.frames.shift();
        })
        .catch(() => {});
    };
  }
}
