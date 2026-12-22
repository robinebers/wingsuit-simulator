/**
 * Proposes the render scale (0.5 to 1.0 of the display size) from measured GPU time.
 *
 *   const quality = new QualityController();
 *   // once per frame, after eng.render():
 *   const scale = quality.update({ dt, gpuMs: eng.profiler.gpuMs, cut: state.camera.cut });
 *   if (scale !== eng.renderScale) eng.setScale(scale);
 *
 * Every history survives such a change and nothing is created again, so it costs nothing and is not visible as a pop. `max` must not
 * be above eng.maxScale, the size the targets were made for. Still down quickly when frames are being missed, up rarely, preferably at
 * camera cuts, and never back and forth: a steady picture is worth more than the last bit of resolution.
 *
 * Two goals. 120 frames per second when the display can show them and the GPU can deliver them at the lowest scale, otherwise
 * 60, and then the spare time goes into resolution.
 */
export interface QualityInput {
  /** Real seconds since the last frame. */
  dt: number;
  /** Measured GPU milliseconds per frame. 0 when the browser has no timestamps: then only frame times are used. */
  gpuMs: number;
  /** True on a camera cut: the best moment for a change. */
  cut?: boolean;
}
export interface QualityOptions {
  min?: number;
  max?: number;
  start?: number;
  /** Fixed goal in frames per second instead of 120 or 60. */
  fps?: number;
}

const STEP = 0.05;
const snap = (s: number) => Math.round(s / STEP) * STEP;

export class QualityController {
  scale: number;
  /** Frames per second it is aiming for. */
  goal = 60;
  /** Share of the GPU time that grows with the number of rendered pixels. Learned from every change. */
  share = 0.72;

  private readonly o: QualityOptions;
  private readonly min: number;
  private readonly max: number;
  private samples: number[] = [];
  private frames: number[] = [];
  private refresh = 60;
  private decided = false;
  private wait = 1.5;
  private over = 0;
  private under = 0;
  private slow = 0;
  private quick = 0;
  /** Scales that turned out to be too expensive, and until when they are avoided. */
  private ceiling = Infinity;
  private ceilingFor = 0;
  private before: { scale: number; ms: number } | null = null;

  constructor(o: QualityOptions = {}) {
    this.o = o;
    this.min = o.min ?? 0.5;
    this.max = o.max ?? 1;
    this.scale = snap(o.start ?? this.min);
  }

  /** GPU milliseconds to expect at another scale. */
  predict(ms: number, scale: number): number {
    return ms * (1 - this.share + this.share * (scale / this.scale) ** 2);
  }

  update({ dt, gpuMs, cut = false }: QualityInput): number {
    if (dt <= 0 || dt > 0.25) return this.scale; // paused, or the tab was in the background
    this.frames.push(dt * 1000);
    if (this.frames.length > 90) this.frames.shift();
    if (gpuMs > 0) {
      this.samples.push(gpuMs);
      if (this.samples.length > 60) this.samples.shift();
    }
    this.ceilingFor -= dt;
    if (this.ceilingFor < 0) this.ceiling = Infinity;
    this.wait -= dt;
    if (this.wait > 0 || this.frames.length < 30) return this.scale;

    // The quickest frames show what the display can do.
    const quickest = quantile(this.frames, 0.1);
    this.refresh = quickest < 10.5 ? 120 : 60;
    const measured = this.samples.length >= 20;
    const ms = measured ? quantile(this.samples, 0.8) : quantile(this.frames, 0.6);
    if (this.before && measured) this.learn(ms);

    // Which frame rate? Switching is slow on purpose, a steady 60 beats a restless 90.
    if (this.o.fps) this.goal = this.o.fps;
    else if (measured) {
      const lowest = this.predict(ms, this.min);
      if (!this.decided) {
        // Start with what the display can show and give up only when it cannot be held.
        this.decided = true;
        this.goal = this.refresh === 120 && lowest < 8.1 ? 120 : 60;
      }
      this.slow = this.goal === 120 && lowest > 8.1 ? this.slow + dt : 0;
      this.quick = this.goal === 60 && this.refresh === 120 && lowest < 6.7 ? this.quick + dt : 0;
      if (this.slow > 1.5) this.goal = 60;
      if (this.quick > 2) this.goal = 120;
    }
    const budget = (1000 / this.goal) * 0.9;

    if (!measured) {
      // Without timestamps only missed frames tell anything: step down, never up.
      this.over = ms > (1000 / this.goal) * 1.25 ? this.over + dt : 0;
      return this.over > 1.2 && this.scale > this.min ? this.change(this.scale - STEP * 2, ms, 3) : this.scale;
    }

    this.over = ms > budget * 1.04 ? this.over + dt : 0;
    if (this.over > 0.3 && this.scale > this.min) {
      this.ceiling = this.scale;
      this.ceilingFor = 45;
      let s = this.scale;
      while (s > this.min + 1e-6 && this.predict(ms, s) > budget * 0.93) s -= STEP;
      return this.change(s, ms, 1.2);
    }
    const next = snap(this.scale + STEP);
    const fits = next <= this.max + 1e-6 && next < this.ceiling - 1e-6 && this.predict(ms, next) < budget * 0.88;
    this.under = fits ? this.under + dt : 0;
    if (this.under > (cut ? 0.4 : 5)) {
      // As far as it fits, but at most 0.15 at once: the model may be wrong.
      let s = next;
      while (s + STEP <= Math.min(this.max, this.scale + 0.15) + 1e-6 && s + STEP < this.ceiling - 1e-6 && this.predict(ms, s + STEP) < budget * 0.88) s += STEP;
      return this.change(s, ms, 1.5);
    }
    return this.scale;
  }

  private change(scale: number, ms: number, wait: number): number {
    const s = snap(Math.min(this.max, Math.max(this.min, scale)));
    if (s === this.scale) return s;
    this.before = { scale: this.scale, ms };
    this.scale = s;
    this.samples.length = 0; // old measurements say nothing about the new size
    this.over = this.under = 0;
    this.wait = wait;
    return s;
  }

  /** Compares the last prediction with what came out. */
  private learn(ms: number) {
    const b = this.before!;
    this.before = null;
    const q = (this.scale / b.scale) ** 2;
    const seen = (ms / b.ms - 1) / (q - 1);
    if (Math.abs(q - 1) > 0.15 && Number.isFinite(seen)) this.share += (Math.min(0.95, Math.max(0.35, seen)) - this.share) * 0.5;
  }
}

function quantile(list: number[], p: number): number {
  const s = [...list].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
