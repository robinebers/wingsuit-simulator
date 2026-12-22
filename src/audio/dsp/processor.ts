import {
  MASTER_NODE,
  OUT,
  OUT_CHANNELS,
  P,
  PARAM_COUNT,
  RIDGE_VOICES,
  SOURCE_NODE,
  SPACE_NODE,
  WATER_VOICES,
  type MasterMessage,
  type SourceMessage,
  type SpaceMessage,
} from '../params';
import { Body } from './body';
import { Canopy, Suit } from './fabric';
import { Master } from './master';
import { Near } from './near';
import { Space } from './space';
import { STEP, clamp } from './util';
import { Breeze, Downpour, Shower } from './weather';
import { Wind } from './wind';
import { Ridge, Slide, TimeDrop, Water } from './world';

/** The audio thread. Three processors share this scope: sound sources, the long reverb, and the master. */

declare const sampleRate: number;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}
declare function registerProcessor(name: string, processor: new () => AudioWorkletProcessor): void;

/** Written by the source processor, read by the master: how awake the game is, 0 .. 1. */
const session = { awake: 0 };

/** Seconds a parameter needs to follow the game. Everything not listed takes 30 ms. */
const GLIDE: [index: number, seconds: number][] = [
  [P.speed, 0.05],
  [P.proxDist, 0.04],
  [P.separation, 0.08],
  [P.pressure, 0.05],
  [P.helmet, 0.12],
  [P.gale, 0.12],
  [P.shower, 0.3],
  [P.ice, 0.3],
  [P.downpour, 0.3],
  [P.downpourNear, 0.3],
  [P.leaves, 0.5],
  [P.toggles, 0.08],
  [P.breathRate, 0.4],
  [P.breathEffort, 0.3],
  [P.breathLevel, 0.25],
  [P.heartRate, 0.5],
  [P.heartLevel, 0.4],
  [P.cloud, 0.1],
  [P.suit, 0.05],
  [P.awake, 0.07],
];

/** Everything that makes sound on this thread. */
const createLayers = () => ({
  wind: new Wind(sampleRate),
  suit: new Suit(sampleRate),
  canopy: new Canopy(sampleRate),
  near: new Near(sampleRate),
  body: new Body(sampleRate),
  drop: new TimeDrop(sampleRate),
  slide: new Slide(sampleRate),
  breeze: new Breeze(sampleRate),
  shower: new Shower(sampleRate),
  downpour: new Downpour(sampleRate),
  water: Array.from({ length: WATER_VOICES }, (_, i) => new Water(701 + 10 * i, i, sampleRate)),
  ridge: Array.from({ length: RIDGE_VOICES }, (_, i) => new Ridge(801 + 10 * i, i, sampleRate)),
});

class SourceProcessor extends AudioWorkletProcessor {
  private readonly aim = new Float64Array(PARAM_COUNT);
  private readonly p = new Float64Array(PARAM_COUNT);
  private readonly glide = new Float64Array(PARAM_COUNT);
  private layers = createLayers();
  private idle = 0;
  private started = false;
  /** Fading out before everything starts fresh. */
  private resetting = false;

  constructor() {
    super();
    const slow = (seconds: number): number => 1 - Math.exp(-128 / sampleRate / seconds);
    this.glide.fill(slow(0.03));
    for (const [i, seconds] of GLIDE) this.glide[i] = slow(seconds);
    for (let i = P.ridge; i < PARAM_COUNT; i++) this.glide[i] = slow(0.15);
    this.warmUp();
    this.port.onmessage = (e: MessageEvent<SourceMessage>) => this.receive(e.data);
  }

  /** Runs every layer for a moment before anything is audible, so the compiler is done when it matters. */
  private warmUp(): void {
    const { p } = this;
    const sink = OUT_CHANNELS.map((n) => Array.from({ length: n }, () => new Float32Array(128)));
    for (let i = 0; i < 260; i++) {
      const t = i / 260;
      p.fill(0.5);
      p[P.speed] = 5 + 75 * t;
      p[P.flowX] = 0.1;
      p[P.flowF] = 1;
      p[P.proxDist] = 45 - 43 * t;
      p[P.groundSpeed] = 60 * t;
      p[P.timeScale] = 1 - 0.2 * t;
      p[P.canopy] = t;
      p[P.breathRate] = 20;
      p[P.heartRate] = 90;
      p[P.flybyDist] = 40;
      p[P.gale] = 20 * t;
      p[P.impact] = 60 * t;
      p[P.ice] = t;
      for (let v = 0; v < WATER_VOICES; v++) p[P.water + 4 * v + 3] = 4000 + i * 40;
      if (i % 90 === 10) this.layers.near.miss(5, 1, 0, 0, 50);
      this.render(sink);
    }
    p.fill(0);
    this.quieten();
  }

  private quieten(): void {
    const { wind, suit, canopy, near, body, breeze, drop } = this.layers;
    for (const layer of [wind, suit, canopy, near, body, breeze, drop]) layer.reset();
  }

  private receive(m: SourceMessage): void {
    switch (m.type) {
      case 'params':
        // A broken number from the game must not live on in a filter.
        for (let i = 0; i < PARAM_COUNT; i++) {
          const v = m.values[i];
          if (v - v === 0) this.aim[i] = v;
        }
        if (!this.started) {
          this.started = true;
          this.p.set(this.aim);
          this.p[P.awake] = 0;
        }
        this.idle = 0;
        break;
      case 'nearMiss':
        this.layers.near.miss(m.distance, m.x, m.y, m.f, m.speed);
        break;
      case 'gasp':
        this.layers.body.gasp();
        break;
      case 'exhale':
        this.layers.body.exhale(m.strength);
        break;
      case 'inflate':
        this.layers.suit.inflate();
        break;
      case 'reset':
        this.resetting = true;
        break;
      case 'ping':
        this.port.postMessage(m.id);
        break;
    }
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const { p, aim, glide } = this;
    this.idle += 128 / sampleRate;
    // The game loop stopped (hidden tab, breakpoint): fall silent instead of howling on.
    const awake = this.idle > 0.7 || this.resetting ? 0 : aim[P.awake];
    for (let i = 0; i < PARAM_COUNT; i++) {
      const k = i === P.awake && this.resetting ? 0.25 : glide[i];
      p[i] = p[i] + ((i === P.awake ? awake : aim[i]) - p[i]) * k;
    }
    session.awake = clamp(p[P.awake], 0, 1);
    if (session.awake < 1e-3) {
      session.awake = 0;
      if (this.resetting) {
        this.resetting = false;
        this.quieten();
        p.set(aim);
        p[P.awake] = 0;
      }
      return true;
    }
    this.render(outputs);
    this.heal(outputs);
    return true;
  }

  /** A broken number that got into a filter never leaves it again. Then fresh layers are cheaper than silence. */
  private heal(outputs: Float32Array[][]): void {
    let sum = 0;
    for (const output of outputs) for (const channel of output) sum += channel[127];
    if (Number.isFinite(sum)) return;
    for (const output of outputs) for (const channel of output) channel.fill(0);
    this.layers = createLayers();
  }

  private render(outputs: Float32Array[][]): void {
    const { p } = this;
    const { wind, suit, canopy, near, body, water, ridge, drop, slide, breeze, shower, downpour } = this.layers;
    wind.control(p, 128 / sampleRate);
    for (let at = 0; at < 128; at += STEP) {
      wind.run(p);
      suit.run(p, wind);
      canopy.run(p);
      near.run(p, wind);
      body.run(p);
      drop.run(p);
      slide.run(p);
      breeze.run(p);
      shower.run(p);
      downpour.run(p);
      this.put(outputs[OUT.wind], at, wind.left, wind.right);
      this.add(outputs[OUT.wind], at, breeze.left, breeze.right);
      this.put(outputs[OUT.suit], at, suit.left, suit.right);
      this.add(outputs[OUT.suit], at, canopy.left, canopy.right);
      this.add(outputs[OUT.suit], at, slide.left, slide.right);
      this.put(outputs[OUT.near], at, near.left, near.right);
      this.put(outputs[OUT.body], at, body.left, body.right);
      this.add(outputs[OUT.body], at, drop.out, drop.out);
      this.put(outputs[OUT.weather], at, shower.left, shower.right);
      this.add(outputs[OUT.weather], at, downpour.left, downpour.right);
      for (let i = 0; i < WATER_VOICES; i++) {
        water[i].run(p);
        outputs[OUT.water + i][0].set(water[i].out, at);
      }
      for (let i = 0; i < RIDGE_VOICES; i++) {
        ridge[i].run(p);
        outputs[OUT.ridge + i][0].set(ridge[i].out, at);
      }
      const send = outputs[OUT.send][0];
      for (let i = 0; i < STEP; i++) send[at + i] = near.send[i] + 0.12 * (canopy.left[i] + canopy.right[i]);
    }
  }

  private put(to: Float32Array[], at: number, l: Float64Array, r: Float64Array): void {
    to[0].set(l, at);
    to[1].set(r, at);
  }

  private add(to: Float32Array[], at: number, l: Float64Array, r: Float64Array): void {
    const a = to[0];
    const b = to[1];
    for (let i = 0; i < STEP; i++) {
      a[at + i] = a[at + i] + l[i];
      b[at + i] = b[at + i] + r[i];
    }
  }
}

class SpaceProcessor extends AudioWorkletProcessor {
  private readonly space = new Space();
  constructor() {
    super();
    this.port.onmessage = (e: MessageEvent<SpaceMessage>) => this.space.load(e.data.summit, e.data.valley);
  }
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    this.space.process(inputs[0][0], inputs[1][0], out[0], out[1]);
    return true;
  }
}

class MasterProcessor extends AudioWorkletProcessor {
  private readonly master = new Master(sampleRate);
  private metering = false;
  private sinceMeter = 0;
  constructor() {
    super();
    this.port.onmessage = (e: MessageEvent<MasterMessage>) => {
      const m = e.data;
      if (m.type === 'muted') this.master.muted = m.value;
      else if (m.type === 'blackout') this.master.blackout(m.hold, m.recover);
      else if (m.type === 'duck') this.master.duck(m.depth, m.hold, m.release);
      else if (m.type === 'meter') this.metering = m.on;
      else this.master.reset();
    };
  }
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    this.master.awake = session.awake;
    const out = outputs[0];
    this.master.process(inputs, out[0], out[1]);
    if (this.metering && ++this.sinceMeter >= 12) {
      this.sinceMeter = 0;
      this.port.postMessage(this.master.read());
    }
    return true;
  }
}

registerProcessor(SOURCE_NODE, SourceProcessor);
registerProcessor(SPACE_NODE, SpaceProcessor);
registerProcessor(MASTER_NODE, MasterProcessor);
