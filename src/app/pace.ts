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
  /** What SHARP is a share of, if not `full`. A display with few pixels cannot spare as many of them. */
  sharp?: number;
  /** Least share of the resolution for more than 30 frames per second, if SHARP asks for less. A phone that has to work hard for them gets hot and slow. */
  keep?: number;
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
/** After so many frames without a GPU time none will come. Then only the beats tell whether a frame fits. */
const SILENT = 60;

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
  /** GPU times of the last frames. */
  private times: number[] = [];
  private skip = 0;
  private silent = 0;
  /** Seconds of play. */
  private clock = 0;
  /** When it was last checked how many frames missed their beat, how many there were since then, and how many did. */
  private looked = 0;
  private frames = 0;
  private missed = 0;
  /** What there was before the scale went down because of missed beats. */
  private blamed?: { late: number; scale: number };
  /** Until when missed beats are nobody's fault, and how many seconds that lasts the next time. */
  private deaf = 0;
  private trust = 30;
  private calm = 0;
  /** Seconds without a missed beat before more pixels are tried. Doubles whenever a try fails. */
  private patience = 2;
  private tried = Infinity;
  /** The same for more frames, and when they were tried last. */
  private hope = 2;
  private raised = -Infinity;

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
    const since = now - this.drawn, behind = this.passed > this.every;
    if (since < 250 && behind) this.missed++;
    if (++this.silent > SILENT && since < 250) this.took(this.beat * (behind ? this.passed : this.every / 2));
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
    this.silent = 0;
    this.took(ms);
  }

  private took(ms: number) {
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
    this.clock += Math.min(since, 100) / 1000;
    this.calm += Math.min(since, 100) / 1000;
    this.frames++;
    if (this.times.length < 12) return;
    const { full, least, sharp = full, keep = 0 } = this.o, frame = this.every * this.beat, ms = quantile(this.times, 0.8);
    if (this.times.length > 30) this.times.shift();

    // Resolution at which a frame every `n` beats fits, and the least for that.
    const fits = (n: number) => this.scale * Math.sqrt(Math.max(0, (FILL * n * this.beat) / ms - FIXED) / (1 - FIXED));
    const floor = (n: number) => { const share = SHARP.find(([ms]) => n * this.beat < ms)?.[1]; return Math.max(least, Math.min(full, share ? sharp * Math.max(share, keep) : 0)); };
    const fit = fits(this.every), low = floor(this.every);
    if (ms > 0.95 * frame) {
      if (this.scale > this.tried) this.patience = Math.min(60, this.patience * 2);
      this.tried = Infinity;
      if (fit >= low * 0.97) return this.change(Math.min(this.scale * 0.95, fit));
      if (fit > low * 0.9 && this.scale > low) return this.change(low);
      if (this.every < 4) {
        this.hope = this.clock - this.raised < (frame > 20 ? 4 : 20) ? Math.min(60, this.hope * 2) : 2;
        this.every++;
        return this.change(fits(this.every));
      }
    }

    if (this.clock - this.looked < 2) return;
    const late = this.missed / this.frames;
    this.looked = this.clock;
    this.frames = this.missed = 0;
    const { blamed } = this;
    this.blamed = undefined;
    if (late > 0.04 && ms > 0.6 * frame && this.clock > this.deaf) {
      this.calm = 0;
      // A beat can be missed for other reasons than the pixels. When fewer of them do not help, they come back.
      if (blamed && late > 0.6 * blamed.late) {
        this.deaf = this.clock + this.trust;
        this.trust *= 2;
        return this.change(blamed.scale);
      }
      if (this.scale > low) {
        this.blamed = { late, scale: this.scale };
        return this.change(Math.max(low, this.scale * 0.85));
      }
    }
    // The GPU slows down when it has time, so the measured times say little about how much would still fit. Trying does, and when only
    // every third beat gets a frame there is nothing to lose, except on a phone that would go for 60 frames per second.
    const free = this.every > 2 && !(keep && frame - this.beat < 20);
    const more = free || (this.every > 1 && fits(this.every - 1) >= floor(this.every - 1) * 1.08);
    if (this.calm < (more ? this.hope : this.patience)) return;
    this.calm = 0;
    if (more) {
      this.every--;
      this.raised = this.clock;
      this.tried = 0;
      return this.change(Math.max(floor(this.every), fits(this.every)));
    }
    if (this.scale < full) {
      this.tried = this.scale;
      this.change(Math.max(this.scale * 1.06, Math.min(fit, this.scale * 1.15)));
    }
  }

  private change(scale: number) {
    const { full, least } = this.o;
    const s = Math.min(full, Math.max(least, scale));
    this.scale = s > full * 0.985 ? full : s;
    this.skip = LATE;
    this.times.length = this.frames = this.missed = 0;
    this.looked = this.clock;
    this.calm = 0;
  }
}

const mean = (list: number[]) => list.reduce((a, b) => a + b, 0) / list.length;
function quantile(list: number[], p: number): number {
  const s = [...list].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}
