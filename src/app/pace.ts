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
/** Drawing every beat of a fast display is worth this much of the resolution, but not more. */
const SHARP = 0.75;
/** Share of the GPU time that does not depend on the number of pixels. */
const FIXED = 0.3;
/** GPU times are known a few frames late: this many still belong to the scale before. */
const LATE = 5;

export class Pace {
  scale: number;
  /** Milliseconds between two beats of the display. */
  beat = 1000 / 60;
  /** Beats per frame. */
  every = 1;

  private last = 0;
  private drawn = 0;
  private behind = 0;
  private beats: number[] = [];
  private slower = 0;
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

  /** Seconds since the last frame in whole beats, or 0 when nothing is to be drawn on this one. */
  next(now: number): number {
    const step = now - this.last;
    this.last = now;
    if (step > 0 && step < 100) this.listen(step);
    const since = now - this.drawn;
    if (since < (this.every - 0.5) * this.beat) return 0;
    this.drawn = now;
    const beats = Math.max(1, Math.round(since / this.beat));
    if (since < 250 && beats > this.every) this.missed++;
    this.judge(since);
    if (since > 100) return 0.1;
    const even = beats * this.beat;
    const time = Math.abs(since - even) < 0.3 * this.beat ? even : since;
    // Time stamps are rounded, in Safari to whole milliseconds. What the game's clock is behind by then flows back unnoticed.
    this.behind += since - time;
    const back = this.behind * 0.05;
    this.behind -= back;
    return Math.max(0.001, (time + back) / 1000);
  }

  /** GPU milliseconds of a frame. */
  gpu(ms: number) {
    if (this.skip > 0) this.skip--;
    else if (ms > 0) this.times.push(ms);
  }

  /** How far apart the beats are. Late callbacks only make them look slower, so the quick ones count. */
  private listen(step: number) {
    this.beats.push(step);
    if (this.beats.length < 24) return;
    const quick = 1.3 * quantile(this.beats, 0.25);
    const near = this.beats.filter((b) => b < quick);
    const m = near.reduce((a, b) => a + b, 0) / near.length;
    this.beats.length = 0;
    // A slower beat is only believed after a while: the page may just have been busy.
    this.slower = m > this.beat * 1.15 ? this.slower + 1 : 0;
    if (Math.abs(m / this.beat - 1) < 0.05) this.beat += (m - this.beat) * 0.1;
    else if (m < this.beat || this.slower > 8) {
      this.beat = m;
      this.slower = 0;
      this.times.length = 0;
    }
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
    const floor = (n: number) => (n === 1 && this.beat < 12 ? Math.max(least, full * SHARP) : least);
    const over = ms > 0.95 * this.every * this.beat || (missed > 0.04 && ms > 0.6 * this.every * this.beat);
    if (over) {
      if (this.scale > this.tried) this.patience = Math.min(60, this.patience * 2);
      this.tried = Infinity;
      if (fits(this.every) >= floor(this.every) * 0.97) return this.change(Math.min(this.scale * 0.95, fits(this.every)));
      if (this.scale > floor(this.every)) return this.change(floor(this.every));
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

function quantile(list: number[], p: number): number {
  const s = [...list].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
