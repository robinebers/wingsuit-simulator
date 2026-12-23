import type { AssetError, ProgressFn } from './fetch';

interface Task { name: string; loaded: number; total: number }

/**
 * One progress number for everything that loads. Register every job with its size from the manifests before starting, so
 * the total is right from the first byte and the bar never jumps back.
 *
 *   const progress = new AssetProgress();
 *   loadHeightLevel(device, l0, progress.task('heights L0', l0.bytes));
 *   bar.value = progress.tick(dt); // once per frame
 */
export class AssetProgress {
  private tasks: Task[] = [];
  private shown = 0;
  private highest = 0;
  /** Failures reported through fail(). Every one names its file. */
  readonly errors: AssetError[] = [];

  /** Adds a job of `bytes` and returns the callback that a loader takes as onProgress. */
  task(name: string, bytes: number): ProgressFn {
    const t: Task = { name, loaded: 0, total: Math.max(1, bytes) };
    this.tasks.push(t);
    // The loader's own idea of its total may differ a little from the manifest, only its fraction counts.
    return (loaded, total) => { if (total > 0) t.loaded = Math.max(t.loaded, Math.min(1, loaded / total) * t.total); };
  }

  /** Wraps a loader's promise: completes its task on success, with a mark in the browser's profiler, and records the error on failure. */
  async watch<T>(name: string, bytes: number, start: (onProgress: ProgressFn) => Promise<T>): Promise<T> {
    const report = this.task(name, bytes);
    try {
      const r = await start(report);
      report(1, 1);
      performance.mark(name);
      return r;
    } catch (e) {
      this.errors.push(e as AssetError);
      throw e;
    }
  }

  get totalBytes() { return this.tasks.reduce((s, t) => s + t.total, 0); }
  get loadedBytes() { return this.tasks.reduce((s, t) => s + t.loaded, 0); }

  /** Exact share of the known bytes, 0..1. Does not fall when a job is added late. */
  get fraction(): number {
    const total = this.totalBytes;
    this.highest = Math.max(this.highest, total ? this.loadedBytes / total : 0);
    return this.highest;
  }

  /** Jobs that are not finished, the largest rest first. For a status line. */
  get pending(): readonly Readonly<Task>[] {
    return this.tasks.filter((t) => t.loaded < t.total).sort((a, b) => b.total - b.loaded - (a.total - a.loaded));
  }

  /** Moves the displayed value towards the real one. Call once per frame. Reaches exactly 1 only when everything is done. */
  tick(dt: number): number {
    const target = this.fraction;
    this.shown += (target - this.shown) * (1 - Math.exp(-7 * dt));
    if (target >= 1 && this.shown > 0.998) this.shown = 1;
    return this.shown;
  }
}
