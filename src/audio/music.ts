/**
 * The soundtrack "Exit Point": plays the rendered sections in time and mixes the flight stems by what the pilot does.
 * Files, arrangement and renderer are described in docs/assets/music.md.
 *
 * Everything sits on one grid of 180 BPM: a second is three beats, a bar is 4/3 s. The flight is cut into chunks of
 * sixteen bars. All six stems of a chunk live in one twelve-channel buffer, so one start() call starts them together
 * and they can never drift apart.
 */
import type { GameState, Phase } from '../game/state';

const BPM = 180;
const BEAT = 60 / BPM;
const BAR = 4 * BEAT;
/** Neighbouring chunks carry the same audio around a cut. The splice hides the codec, not the music. */
const SPLICE = 0.008;
/** Earliest moment something new can start in time with something that already plays. */
const LEAD = 0.05;
/** Seconds before a chunk is due that it gets decoded and queued. */
const AHEAD = 12;
const OPEN = 24000;

type Stem = 'drums' | 'bass' | 'harmony' | 'lead' | 'atmos' | 'intensity';
type Cue = 'title' | 'countdown' | 'bloom' | 'canopy' | 'landed' | 'crash';

interface Manifest {
  stems: Stem[];
  /** Seconds of extra audio at both ends of a chunk. */
  pad: number;
  chunks: { bar: number; bars: number; files: string[] }[];
  /** After the last chunk the flight continues in `chunk`, `bar` bars after its start. */
  loop: { chunk: number; bar: number };
  cues: Record<Cue, { file: string; seconds: number; loop?: [number, number] }>;
}

export interface Music {
  /** Once per frame, before the events are cleared. */
  update(state: GameState): void;
  dispose(): void;
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
/** 0 at a, 1 at b, smooth in between. b may be smaller than a. */
const ramp = (a: number, b: number, x: number): number => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

/**
 * The music on both sides of a loop point is the same, the noise of the codec is not, and in a quiet loop that step can
 * tick. So the last 10 ms before the end turn into the 10 ms before the start, which run into the start by nature.
 */
function closeLoop(buffer: AudioBuffer, [start, end]: [number, number]): void {
  const a = Math.round(start * buffer.sampleRate);
  const b = Math.round(end * buffer.sampleRate);
  const n = Math.round(0.01 * buffer.sampleRate);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const x = buffer.getChannelData(c);
    for (let i = 1; i <= n; i++) x[b - i] += (x[a - i] - x[b - i]) * (1 - i / (n + 1));
  }
}

/** Keeps the compressed files in memory and decodes what is needed soon. */
class Library {
  private readonly packed = new Map<string, Promise<ArrayBuffer>>();
  private readonly loading = new Map<string, Promise<AudioBuffer>>();
  private readonly loaded = new Map<string, AudioBuffer>();
  /** Decoding goes one file at a time: every finished file costs a copy on the main thread. */
  private line: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly ctx: BaseAudioContext,
    private readonly base: string,
    readonly manifest: Manifest,
  ) {}

  fetch(file: string): Promise<ArrayBuffer> {
    let p = this.packed.get(file);
    if (!p) {
      p = fetch(this.base + file).then((r) => {
        if (!r.ok) throw new Error(`${file}: ${r.status}`);
        return r.arrayBuffer();
      });
      // A failed download may be tried again, but not sixty times a second.
      p.catch(() => setTimeout(() => this.packed.delete(file), 3000));
      this.packed.set(file, p);
    }
    return p;
  }

  private async decode(file: string): Promise<AudioBuffer> {
    const packed = await this.fetch(file);
    const job = this.line.then(() => this.ctx.decodeAudioData(packed.slice(0)));
    this.line = job.catch(() => undefined);
    return job;
  }

  private once(key: string, make: () => Promise<AudioBuffer>): Promise<AudioBuffer> {
    let p = this.loading.get(key);
    if (!p) {
      p = make();
      this.loading.set(key, p);
      p.then(
        (b) => this.loading.get(key) === p && this.loaded.set(key, b),
        (e) => {
          console.warn('[music]', e);
          setTimeout(() => this.loading.delete(key), 3000);
        },
      );
    }
    return p;
  }

  cue(name: Cue): Promise<AudioBuffer> {
    return this.once(name, async () => {
      const { file, loop } = this.manifest.cues[name];
      const buffer = await this.decode(file);
      if (loop) closeLoop(buffer, loop);
      return buffer;
    });
  }

  /** All stems of a chunk side by side: channels 2i and 2i + 1 belong to stem i. */
  chunk(k: number): Promise<AudioBuffer> {
    return this.once(`#${k}`, async () => {
      const { files, bars } = this.manifest.chunks[k];
      const { sampleRate } = this.ctx;
      const length = Math.round((bars * BAR + 2 * this.manifest.pad) * sampleRate);
      const all = new AudioBuffer({ numberOfChannels: 2 * files.length, length, sampleRate });
      for (const [i, file] of files.entries()) {
        const stem = await this.decode(file);
        for (const c of [0, 1]) all.copyToChannel(stem.getChannelData(Math.min(c, stem.numberOfChannels - 1)), 2 * i + c);
      }
      return all;
    });
  }

  ready(key: Cue | number): AudioBuffer | undefined {
    return this.loaded.get(typeof key === 'number' ? `#${key}` : key);
  }

  /** Starts loading without waiting. Failures are reported once and tried again on the next request. */
  want(...keys: (Cue | number)[]): void {
    for (const k of keys) (typeof k === 'number' ? this.chunk(k) : this.cue(k)).catch(() => undefined);
  }

  /** Forgets decoded audio that is not listed. Playing sources hold on to their own buffer. */
  keep(keys: (Cue | number)[]): void {
    const names = new Set(keys.map((k) => (typeof k === 'number' ? `#${k}` : k)));
    for (const k of [...this.loaded.keys()]) {
      if (names.has(k)) continue;
      this.loaded.delete(k);
      this.loading.delete(k);
    }
  }
}

/**
 * Safety net at the very end. Straight below -3.2 dBFS, above it bends into -2 dBFS. The mix is mastered to stay out of
 * the bend; only codec ripple and two cues overlapping reach it. No oversampling, so it adds no latency to the jump.
 */
function makeGuard(ctx: BaseAudioContext): { input: AudioNode; output: AudioNode } {
  const range = 4; // the curve covers -4 .. 4, inputs beyond it would be cut off hard
  const from = 0.69;
  const room = 0.79 - from;
  const n = 8193;
  const curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = ((2 * i) / (n - 1) - 1) * range;
    const a = Math.abs(x);
    curve[i] = a <= from ? x : Math.sign(x) * (from + room * Math.tanh((a - from) / room));
  }
  const input = new GainNode(ctx, { gain: 1 / range });
  const output = new WaveShaperNode(ctx, { curve });
  input.connect(output);
  return { input, output };
}

/** One running source with its own fader. */
class Voice {
  private readonly fader: GainNode;
  private readonly source: AudioBufferSourceNode;
  private readonly fadeIn: number;
  private out: { from: number; seconds: number } | null = null;
  private over = false;

  constructor(
    private readonly ctx: BaseAudioContext,
    buffer: AudioBuffer,
    out: AudioNode,
    /** Context time at which `offset` seconds into the buffer sound. */
    readonly at: number,
    offset: number,
    { fadeIn = 0, loop }: { fadeIn?: number; loop?: [number, number] } = {},
  ) {
    this.fadeIn = fadeIn;
    this.fader = new GainNode(ctx, { channelInterpretation: 'discrete' });
    this.source = new AudioBufferSourceNode(ctx, { buffer });
    if (loop) Object.assign(this.source, { loop: true, loopStart: loop[0], loopEnd: loop[1] });
    this.source.connect(this.fader).connect(out);
    if (fadeIn > 0) {
      this.fader.gain.setValueAtTime(0, at);
      this.fader.gain.linearRampToValueAtTime(1, at + fadeIn);
    }
    this.source.onended = () => {
      this.over = true;
      this.fader.disconnect();
    };
    this.source.start(at, Math.max(0, offset));
  }

  get ended(): boolean {
    return this.over;
  }

  private gainAt(t: number): number {
    const rise = this.fadeIn > 0 ? clamp01((t - this.at) / this.fadeIn) : 1;
    return this.out ? Math.min(rise, 1 - clamp01((t - this.out.from) / this.out.seconds)) : rise;
  }

  /** Fades to silence from a context time on and stops. A later call replaces an earlier one. */
  fadeOut(from: number, seconds: number): void {
    if (this.over) return;
    const { gain } = this.fader;
    const t = Math.max(from, this.ctx.currentTime);
    const level = this.gainAt(t);
    gain.cancelScheduledValues(t);
    // A ramp starts at the event before it, so the starting point has to be an event of its own.
    gain.setValueAtTime(level, t);
    gain.linearRampToValueAtTime(0, t + seconds);
    this.out = { from: t, seconds };
    this.source.stop(t + seconds + 0.02);
  }

  /** A turntable that loses its power. */
  tapeStop(at: number, seconds: number): void {
    if (this.over) return;
    const { playbackRate } = this.source;
    const { gain } = this.fader;
    const level = this.gainAt(at);
    gain.cancelScheduledValues(at);
    gain.setValueAtTime(level, at);
    gain.linearRampToValueAtTime(level * 0.8, at + 0.02);
    gain.setValueAtTime(level * 0.8, at + seconds * 0.6);
    gain.linearRampToValueAtTime(0, at + seconds);
    this.out = { from: at, seconds: 0.02 };
    this.source.stop(at + seconds + 0.02);
    playbackRate.cancelScheduledValues(at);
    playbackRate.setValueAtTime(1, at);
    playbackRate.linearRampToValueAtTime(0.45, at + seconds * 0.4);
    playbackRate.linearRampToValueAtTime(0.02, at + seconds);
  }
}

/** An AudioParam that follows a target without flooding it with events. */
class Follower {
  private target = NaN;
  constructor(
    private readonly ctx: BaseAudioContext,
    private readonly param: AudioParam,
    private readonly step = 0.004,
  ) {}
  set(value: number, seconds: number): void {
    if (Math.abs(value - this.target) <= this.step * Math.max(1, Math.abs(value))) return;
    this.target = value;
    this.param.setTargetAtTime(value, this.ctx.currentTime, seconds);
  }
}

type Mode = 'idle' | 'title' | 'countdown' | 'flight' | 'deploy' | 'canopy' | 'landed' | 'crashed';
const MODE: Record<Phase, Mode> = {
  loading: 'idle',
  title: 'title',
  countdown: 'countdown',
  exit: 'flight',
  flight: 'flight',
  deploy: 'deploy',
  canopy: 'canopy',
  landed: 'landed',
  crashed: 'crashed',
};

class Player implements Music {
  private mode: Mode = 'idle';
  private disposed = false;
  /** Context time of the first beat of what plays now. */
  private origin: number;

  // Everything that sounds
  private cues: Voice[] = [];
  private deck: Voice[] = [];
  private count: Voice | null = null;
  /** The chunk that comes next and when. Null while no flight music runs. */
  private next: { chunk: number; bar: number; at: number } | null = null;

  // Graph: deck (12 channels) -> stems -> tone (clouds) -> hush (pause) <- cues; hush -> level -> guard -> out
  private readonly deckIn: GainNode;
  private readonly cueIn: GainNode;
  private readonly stems: Record<Stem, Follower>;
  private readonly tone: Follower;
  private readonly hush: Follower;
  private readonly level: Follower;
  private readonly nodes: AudioNode[];

  private intensity = 0;
  private scare = 0;
  /** True between a reset and the title or countdown that follows it. */
  private cleared = false;
  private held = false;

  constructor(
    private readonly ctx: BaseAudioContext,
    out: AudioNode,
    private readonly lib: Library,
  ) {
    const names = lib.manifest.stems;
    this.origin = ctx.currentTime;
    this.deckIn = new GainNode(ctx, { channelCount: 2 * names.length, channelCountMode: 'explicit', channelInterpretation: 'discrete' });
    this.cueIn = new GainNode(ctx);
    const split = new ChannelSplitterNode(ctx, { numberOfOutputs: 2 * names.length });
    const tone = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: OPEN, Q: -3 });
    const hush = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: OPEN, Q: -3 });
    const level = new GainNode(ctx);
    this.deckIn.connect(split);
    const faders = names.map((_, i) => {
      const pair = new ChannelMergerNode(ctx, { numberOfInputs: 2 });
      const fader = new GainNode(ctx, { gain: names[i] === 'intensity' ? 0 : 1 });
      split.connect(pair, 2 * i, 0);
      split.connect(pair, 2 * i + 1, 1);
      pair.connect(fader).connect(tone);
      return fader;
    });
    tone.connect(hush);
    this.cueIn.connect(hush);
    const guard = makeGuard(ctx);
    hush.connect(level).connect(guard.input);
    guard.output.connect(out);
    this.stems = Object.fromEntries(names.map((n, i) => [n, new Follower(ctx, faders[i].gain)])) as Record<Stem, Follower>;
    this.tone = new Follower(ctx, tone.frequency, 0.02);
    this.hush = new Follower(ctx, hush.frequency, 0.02);
    this.level = new Follower(ctx, level.gain);
    this.nodes = [this.deckIn, this.cueIn, split, tone, hush, level, guard.input, guard.output, ...faders];
  }

  /** The next line of the running grid that can still be reached. */
  private boundary(unit: number): number {
    const t = this.ctx.currentTime + LEAD;
    return this.origin + Math.ceil((t - this.origin) / unit - 1e-6) * unit;
  }

  // ------------------------------------------------------------------------------------------------ playing

  private play(name: Cue, at: number, opts: { offset?: number; fadeIn?: number } = {}): Voice | null {
    const buffer = this.lib.ready(name);
    if (!buffer) return null;
    const { loop } = this.lib.manifest.cues[name];
    const voice = new Voice(this.ctx, buffer, this.cueIn, at, opts.offset ?? loop?.[0] ?? 0, { fadeIn: opts.fadeIn, loop });
    this.cues.push(voice);
    return voice;
  }

  /** Plays as soon as the file is there, as long as the mode has not changed in the meantime. */
  private playWhenReady(name: Cue, mode: Mode, fadeIn: number): void {
    if (this.lib.ready(name)) {
      this.play(name, this.ctx.currentTime, { fadeIn });
      return;
    }
    void this.lib.cue(name).then(
      () => {
        if (this.disposed || this.mode !== mode) return;
        this.origin = this.ctx.currentTime;
        this.play(name, this.origin, { fadeIn });
      },
      () => undefined,
    );
  }

  private stopCues(from: number, seconds: number): void {
    for (const v of this.cues) v.fadeOut(from, seconds);
    this.cues = [];
    this.count = null;
  }

  private stopDeck(from: number, seconds: number): void {
    for (const v of this.deck) v.fadeOut(from, seconds);
    this.deck = [];
    this.next = null;
  }

  /** Puts the next chunk in line some seconds before the current one ends. */
  private feedDeck(): void {
    const { next, lib, ctx } = this;
    if (!next || next.at - ctx.currentTime > AHEAD) return;
    const { chunks, loop, pad } = lib.manifest;
    const buffer = lib.ready(next.chunk);
    if (!buffer) {
      lib.want(next.chunk);
      return;
    }
    const { bars } = chunks[next.chunk];
    const inside = pad + next.bar * BAR;
    const end = next.at + (bars - next.bar) * BAR;
    const late = ctx.currentTime - (next.at - SPLICE);
    const before = this.deck.at(-1);
    if (end > ctx.currentTime + SPLICE) {
      if (late <= 0) {
        this.deck.push(new Voice(ctx, buffer, this.deckIn, next.at - SPLICE, inside - SPLICE, { fadeIn: before ? SPLICE : 0 }));
        before?.fadeOut(next.at - SPLICE, SPLICE);
      } else {
        // The file came late. Join the music where it would be by now.
        this.deck.push(new Voice(ctx, buffer, this.deckIn, ctx.currentTime, inside - SPLICE + late, { fadeIn: 0.03 }));
      }
    }
    const last = next.chunk === chunks.length - 1;
    this.next = last ? { chunk: loop.chunk, bar: loop.bar, at: end } : { chunk: next.chunk + 1, bar: 0, at: end };
    this.deck = this.deck.filter((v) => !v.ended);
    // The drop stays, a restart is never more than a countdown away.
    lib.keep([0, next.chunk, 'crash', 'bloom', 'canopy', 'landed']);
  }

  // ------------------------------------------------------------------------------------------------ sections

  private toTitle(): void {
    this.stopDeck(0, 0.4);
    this.stopCues(0, 0.6);
    this.mode = 'title';
    this.origin = this.ctx.currentTime;
    this.playWhenReady('title', 'title', 1.6);
    this.prepareFlight();
  }

  private prepareFlight(): void {
    this.lib.keep(['title', 'countdown', 'crash', 0, 'bloom', 'canopy', 'landed']);
    this.lib.want('countdown', 'crash', 0);
  }

  /** The riser lives on the time of the countdown phase, so a late or paused countdown stays in step. */
  private toCountdown(elapsed: number): void {
    const now = this.ctx.currentTime;
    if (this.mode !== 'countdown') {
      this.stopDeck(0, 0.25);
      this.stopCues(0, 0.7);
      this.mode = 'countdown';
      this.prepareFlight();
    } else if (this.count && !this.count.ended && Math.abs(now - this.origin - elapsed) < 0.02) {
      return;
    }
    this.count?.fadeOut(0, 0.012);
    this.origin = now - elapsed;
    this.count = this.play('countdown', now, { offset: elapsed, fadeIn: elapsed > 0.02 ? 0.012 : 0 });
  }

  private toFlight(): void {
    this.cleared = false;
    // One atomic start in the very next block of audio. Nothing is quantised here: this is the jump.
    const now = this.ctx.currentTime;
    this.stopDeck(0, 0.02);
    const { chunks, pad } = this.lib.manifest;
    const buffer = this.lib.ready(0);
    this.mode = 'flight';
    this.origin = now;
    this.intensity = 0;
    if (buffer) {
      this.deck.push(new Voice(this.ctx, buffer, this.deckIn, now, pad));
      this.next = { chunk: 1, bar: 0, at: now + chunks[0].bars * BAR };
    } else {
      this.next = { chunk: 0, bar: 0, at: now };
    }
    // What is left of the countdown is the last bit of its own silence. A title that still plays has to go.
    for (const v of this.cues) v.fadeOut(0, v === this.count ? 0.15 : 0.03);
    this.cues = [];
    this.count = null;
    this.lib.want('crash', 'bloom', 'canopy', 'landed');
    this.feedDeck();
  }

  private toCanopy(): void {
    const quiet = this.deck.length === 0;
    const at = quiet ? this.ctx.currentTime + LEAD : this.boundary(BEAT);
    this.stopCues(at - 0.02, 0.3);
    this.stopDeck(at - 0.15, 0.45);
    this.mode = 'canopy';
    this.origin = at;
    this.play('bloom', at);
    if (!this.play('canopy', at, { fadeIn: 0.05 })) this.playWhenReady('canopy', 'canopy', 1);
  }

  private toLanded(): void {
    const at = this.boundary(BEAT);
    this.stopCues(at - 0.05, 0.8);
    this.stopDeck(at - 0.05, 0.5);
    this.mode = 'landed';
    this.origin = at;
    if (!this.play('landed', at)) this.playWhenReady('landed', 'landed', 0);
  }

  private toCrash(): void {
    const now = this.ctx.currentTime;
    for (const v of [...this.deck, ...this.cues]) v.tapeStop(now, 0.95);
    this.deck = [];
    this.cues = [];
    this.count = null;
    this.next = null;
    this.mode = 'crashed';
    this.origin = now;
    this.play('crash', now);
  }

  // ------------------------------------------------------------------------------------------------ every frame

  update(state: GameState): void {
    if (this.disposed) return;
    for (const e of state.events) {
      switch (e.type) {
        case 'reset':
          this.stopDeck(0, 0.25);
          this.stopCues(0, 0.25);
          this.mode = 'idle';
          this.cleared = true;
          break;
        case 'countdown': {
          const nominal = 3 - e.value;
          const exact = state.phase === 'countdown' && Math.abs(state.phaseTime - nominal) < 0.1;
          this.toCountdown(exact ? state.phaseTime : nominal);
          break;
        }
        case 'jump':
          this.toFlight();
          break;
        case 'deploy':
          if (this.mode === 'flight') this.mode = 'deploy';
          break;
        case 'canopyOpen':
          if (this.mode !== 'canopy') this.toCanopy();
          break;
        case 'land':
          if (this.mode !== 'landed') this.toLanded();
          break;
        case 'impact':
          if (this.mode !== 'crashed') this.toCrash();
          break;
        case 'nearMiss':
          this.scare = 1;
          break;
      }
    }
    this.follow(state);
    if (this.mode === 'countdown' && state.paused !== this.held) {
      if (state.paused) this.count?.fadeOut(0, 0.1);
      else this.toCountdown(state.phaseTime);
    }
    this.held = state.paused;
    if (this.mode === 'flight' || this.mode === 'deploy') this.feedDeck();
    this.mix(state);
  }

  /** Catches up with a phase that arrived without its event: a late start, a skipped scene, a test. */
  private follow(state: GameState): void {
    const want = MODE[state.phase];
    const { mode } = this;
    if (mode === want || want === 'idle') return;
    if (want === 'title' || want === 'countdown') this.cleared = false;
    // A reset may be a frame ahead of the phase it leads to.
    if (this.cleared) return;
    switch (want) {
      case 'title':
        this.toTitle();
        break;
      case 'countdown':
        this.toCountdown(state.phaseTime);
        break;
      case 'flight':
        this.toFlight();
        break;
      case 'deploy':
        if (mode === 'idle') this.toFlight();
        this.mode = 'deploy';
        break;
      case 'canopy':
        this.toCanopy();
        break;
      case 'landed':
        this.toLanded();
        break;
      case 'crashed':
        this.toCrash();
        break;
    }
  }

  private mix(state: GameState): void {
    const { stems } = this;
    const dt = Math.min(state.dt, 0.1);
    const flying = this.mode === 'flight';
    const out = this.mode === 'deploy';
    this.scare = Math.max(0, this.scare - dt / 3);

    // Rock closer than about 25 m or real speed bring in the percussion. In fast, out slowly.
    const near = ramp(27, 9, state.proximity);
    const fast = ramp(46, 68, state.airspeed);
    const want = flying ? clamp01(Math.max(near * (0.55 + 0.45 * fast), 0.8 * fast) + 0.35 * this.scare) : 0;
    this.intensity += (want - this.intensity) * (1 - Math.exp(-dt / (want > this.intensity ? 0.22 : 1.5)));
    const energy = ramp(18, 45, state.airspeed);
    stems.intensity.set(this.intensity, 0.04);
    stems.drums.set(out ? 0 : flying ? 0.8 + 0.2 * Math.max(energy, this.intensity) : 1, out ? 0.12 : 0.3);
    stems.bass.set(out ? 0.15 : 1, out ? 0.2 : 0.05);
    stems.harmony.set(1, 0.05);
    stems.lead.set(out ? 0.5 : 1, out ? 0.4 : 0.05);
    stems.atmos.set(out ? 1 : 0.9 + 0.5 * state.weather.storm, 0.5);

    // Inside a cloud the top end goes, under the opening parachute even more. Slow motion sits behind glass.
    const cloud = clamp01(state.inCloud);
    const slow = flying ? clamp01((1 - state.timeScale) * 1.2) : 0;
    const shade = Math.max(0.72 * cloud, 0.6 * slow, out ? 0.92 : 0);
    this.tone.set(shade < 0.01 ? OPEN : 17000 * Math.pow(0.05, shade), out ? 0.55 : 0.2);

    this.hush.set(state.paused ? 650 : OPEN, 0.09);
    this.level.set(state.paused ? 0.3 : 1, 0.09);
  }

  dispose(): void {
    this.disposed = true;
    const now = this.ctx.currentTime;
    this.stopDeck(now, 0.03);
    this.stopCues(now, 0.03);
    this.level.set(0, 0.01);
    setTimeout(() => this.nodes.forEach((n) => n.disconnect()), 120);
  }
}

/** Resolves when title, countdown and drop are ready to play. The rest loads behind it, in the order it is needed. */
export async function createMusic(ctx: BaseAudioContext, out: AudioNode): Promise<Music> {
  const base = `${import.meta.env.BASE_URL}music/`;
  const response = await fetch(`${base}music.json`);
  if (!response.ok) throw new Error(`music.json: ${response.status}`);
  const lib = new Library(ctx, base, (await response.json()) as Manifest);
  const { chunks, cues } = lib.manifest;
  const player = new Player(ctx, out, lib);
  await Promise.all([lib.cue('title'), lib.cue('countdown'), lib.chunk(0)]);
  void (async () => {
    for (const c of ['crash', 'bloom', 'canopy', 'landed'] as const) await lib.fetch(cues[c].file);
    for (const c of chunks) await Promise.all(c.files.map((f) => lib.fetch(f)));
  })().catch((e) => console.warn('[music]', e));
  return player;
}
