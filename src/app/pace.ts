/**
 * Decides on which beats of the display a frame is drawn, and with how many pixels. A frame that misses its beat stays on screen twice as
 * long, and the eye sees that at once, so an even rhythm comes first: when the GPU cannot fill every beat, the picture gets fewer pixels,
 * and when that would show, only every second beat gets a frame.
 *
 *   const dt = pace.next(now);            // in every animation frame
 *   if (dt) { draw(dt, pace.scale); }     // 0: this beat is skipped
 *   pace.gpu(ms);                         // GPU time of frames as they become known
 */
export interface PaceOptions {
  /** Render scale that shows everything. Nothing is gained above it. */
  full: number;
  /** Lowest render scale, for displays or GPUs where nothing else keeps the rhythm. */
  least: number;
}

/** A frame may take this share of its time, the rest is for whatever else the machine does. */
const FILL = 0.86;
/** More frames are worth this much of the resolution, but not more: [frames up to this many ms, share that has to stay]. */
const SHARP = [[12, 0.75], [20, 0.6]];
/** Share of the GPU time that does not depend on the number of pixels. */
const FIXED = 0.3;
/** Share of a beat by which a callback may come before we expect the beat. */
const EARLY = 0.35;
/** Milliseconds by which time stamps are wrong where they are rounded. */
const ROUNDED = 1.1;
/** GPU times are known a few frames late: this many still belong to the scale before. */
const LATE = 5;

export class Pace {
  scale: number;
  /** Milliseconds between two beats of the display. */
  beat = 1000 / 60;
  /** Beats per frame. */
  every = 1;

  /** Time stamp of the last callback, and of the last beat as far as we know. */
  private last = 0;
  private at = 0;
  /** The same two for the last frame, and the beats since then. */
  private drawn = 0;
  private drawnAt = 0;
  private passed = 0;
  /** Steps between the last callbacks, and how many beats they were. */
  private beats: number[] = [];
  private counted = 0;
  /** How often in a row the beats seemed to be slower than `beat`, negative for faster. */
  private other = 0;
  private times: number[] = [];
  private skip = 0;
  private missed = 0;
  private calm = 0;
  /** Seconds without a missed beat before more pixels are tried. Doubles whenever a try fails. */
  private patience = 2;
  private tried = Infinity;

  private o: PaceOptions;

  constructor(o: PaceOptions) {
    this.o = o;
    this.scale = o.full;
  }

  /** The display changed its size. */
  resize(o: PaceOptions) {
    this.scale = Math.min(o.full, Math.max(o.least, (this.scale / this.o.full) * o.full));
    this.o = o;
  }

  /** Seconds since the last frame, from beat to beat, or 0 when nothing is to be drawn on this one. */
  next(now: number): number {
    const step = now - this.last;
    this.last = now;
    // Callbacks are late, never early. So the beats are steadier than the time stamps, which in Safari are rounded, too.
    const n = Math.max(0, Math.floor((now - this.at) / this.beat + EARLY));
    const late = now - this.at - n * this.beat;
    this.at += n * this.beat + late * (late < 0 ? 0.5 : 0.05);
    this.passed += n;
    if (step > 0 && step < 100) this.listen(step, n);
    if (this.passed < this.every) return 0;
    const since = now - this.drawn;
    if (since < 250 && this.passed > this.every) this.missed++;
    this.judge(since);
    if (since > 100) this.at = now;
    const time = since > 100 ? 100 : this.at - this.drawnAt;
    this.drawn = now;
    this.drawnAt = this.at;
    this.passed = 0;
    return Math.max(0.001, time / 1000);
  }

  /** GPU milliseconds of a frame. */
  gpu(ms: number) {
    if (this.skip > 0) this.skip--;
    else if (ms > 0) this.times.push(ms);
  }

  /**
   * How far apart the beats are. In Chrome a time stamp says when the beat was: every step is one beat or several, and the short ones count.
   * In Safari it says when the callback came, up to half a beat late. No single step tells anything then, but all together are never shorter
   * than the beat.
   */
  private listen(step: number, n: number) {
    this.beats.push(step);
    this.counted += n;
    if (this.beats.length < 24) return;
    const low = quantile(this.beats, 0.25), one = mean(this.beats.filter((b) => Math.abs(b - low) < ROUNDED));
    const exact = this.beats.filter((b) => Math.abs(b - Math.round(b / one) * one) < ROUNDED).length > 0.8 * this.beats.length;
    const all = mean(this.beats), m = exact ? one : Math.min(this.beat, all);
    if (Math.abs(m / this.beat - 1) < 0.05) {
      // The same beat, a little more exactly.
      const better = (all * this.beats.length) / this.counted;
      if (Math.abs(better / this.beat - 1) < 0.05) this.beat += (better - this.beat) * 0.1;
      this.other = 0;
    } else {
      // Another one is only believed after a while, a slower one after a long while: the page may just have been busy.
      this.other = m > this.beat ? Math.max(0, this.other) + 1 : Math.min(0, this.other) - 1;
      if (this.other < -1 || this.other > 8) {
        this.beat = m;
        this.other = 0;
        this.times.length = 0;
      }
    }
    this.beats.length = this.counted = 0;
  }

  private judge(since: number) {
    this.calm += Math.min(since, 100) / 1000;
    if (this.times.length < 12 || (this.times.length < 30 && !this.missed)) return;
    const ms = quantile(this.times, 0.8);
    const missed = this.missed / this.times.length;
    this.times.length = this.missed = 0;
    if (missed > 0.04) this.calm = 0;
    const { full, least } = this.o;

    // Resolution at which a frame every `n` beats fits.
    const fits = (n: number) => this.scale * Math.sqrt(Math.max(0, (FILL * n * this.beat) / ms - FIXED) / (1 - FIXED));
    const floor = (n: number) => Math.max(least, full * (SHARP.find(([ms]) => n * this.beat < ms)?.[1] ?? 0));
    const over = ms > 0.95 * this.every * this.beat || (missed > 0.04 && ms > 0.6 * this.every * this.beat);
    if (over) {
      if (this.scale > this.tried) this.patience = Math.min(60, this.patience * 2);
      this.tried = Infinity;
      const fit = fits(this.every), low = floor(this.every);
      if (fit >= low * 0.97) return this.change(Math.min(this.scale * 0.95, fit));
      if (fit > low * 0.9 && this.scale > low) return this.change(low);
      if (this.every < 4) {
        this.every++;
        return this.change(fits(this.every));
      }
      return;
    }
    if (this.calm < this.patience) return;
    this.calm = 0;
    if (this.every > 1 && fits(this.every - 1) >= floor(this.every - 1) * 1.08) {
      this.every--;
      return this.change(fits(this.every));
    }
    if (this.scale < full) {
      // The GPU slows down when it has time, so the measured times say little about how much would still fit. Trying does.
      this.tried = this.scale;
      this.change(Math.max(this.scale * 1.06, Math.min(fits(this.every), this.scale * 1.15)));
    }
  }

  private change(scale: number) {
    const { full, least } = this.o;
    const s = Math.min(full, Math.max(least, scale));
    this.scale = s > full * 0.985 ? full : s;
    this.skip = LATE;
    this.times.length = this.missed = 0;
    this.calm = 0;
  }
}

const mean = (list: number[]) => list.reduce((a, b) => a + b, 0) / list.length;
function quantile(list: number[], p: number): number {
  const s = [...list].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
