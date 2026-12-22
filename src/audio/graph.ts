import type { Painter } from './bank';
import type { SoundName } from './bank/sounds';
import type { Strike } from './bank/thunder';
import type { Bank } from './bank/worker';
import processorUrl from './dsp/processor.ts?worker&url';
import {
  BUS,
  BUS_COUNT,
  MASTER_NODE,
  OUT,
  OUT_CHANNELS,
  RIDGE_VOICES,
  SOURCE_NODE,
  SPACE_NODE,
  WATER_VOICES,
  type BusName,
  type MasterMessage,
  type MeterReading,
  type SourceMessage,
  type SpaceMessage,
} from './params';
import type { Vec3 } from '../game/state';
import type { HeadDir, Spaces } from './sense';

export interface PlayOptions {
  gain?: number;
  /** Playback speed, which also shifts the pitch. */
  rate?: number;
  /** Seconds from now. */
  delay?: number;
  /** Direction in the head frame. Without it the sound plays as painted, in stereo. */
  dir?: HeadDir;
  /** Low-pass in Hz for things far away or behind something. */
  cut?: number;
  /** How much goes to the rooms, relative to the dry sound. */
  room?: number;
  bus?: 'events' | 'world' | 'body';
  /** Belongs to the camera or the interface, so slow motion does not stretch it. */
  steady?: boolean;
}

/** A running one-shot. */
export interface Playing {
  stop(): void;
}

/** A place that keeps sounding: anything connected to `input` comes from there. */
export interface Spot {
  readonly input: GainNode;
  aim(dir: HeadDir, gain: number, cut: number, room: number): void;
  /** Takes the spot out of the graph while nothing can be heard from it. */
  active(on: boolean): void;
}

/**
 * Moves an AudioParam smoothly and really arrives. A target of zero ends as an exact zero, so the nodes behind a closed
 * gain fall asleep, and a target that hardly moved costs nothing.
 */
class Glide {
  private target = NaN;
  constructor(
    private readonly ctx: BaseAudioContext,
    private readonly param: AudioParam,
    private readonly seconds: number,
    /** Relative change worth a new ramp. */
    private readonly step = 0.004,
  ) {}
  to(value: number): void {
    // A broken number keeps the last good one.
    if (!Number.isFinite(value)) return;
    if (Math.abs(value - this.target) <= this.step * Math.abs(this.target) && (value === 0) === (this.target === 0)) return;
    this.target = value;
    const now = this.ctx.currentTime;
    this.param.cancelAndHoldAtTime(now);
    this.param.linearRampToValueAtTime(value, now + this.seconds);
  }
}

/** All audio nodes of the game and nothing else: what is connected to what. */
export class Graph {
  readonly buses: Record<BusName, GainNode>;
  readonly source: AudioWorkletNode;
  readonly master: AudioWorkletNode;
  readonly water: Spot[] = [];
  readonly ridge: Spot[] = [];
  private readonly buffers = new Map<SoundName, AudioBuffer>();
  /** Everything that should echo goes in here. */
  readonly room: GainNode;
  private readonly rooms: Record<keyof Spaces, Glide>;
  private readonly playing = new Set<Playing>();
  /** One-shots that slow motion drags down with it, with their own playback rate. */
  private readonly elastic = new Map<AudioScheduledSourceNode, { rate: AudioParam; own: number }>();
  private warp = 1;
  /** Sound fields that stay put in the world while the head turns, and thunder still being painted. */
  private readonly fields = new Set<{ left: GainNode[]; right: GainNode[] }>();
  private readonly orders = new Set<Promise<void>>();

  static async create(ctx: BaseAudioContext, painter: Painter): Promise<Graph> {
    const [bank] = await Promise.all([painter.bank, ctx.audioWorklet.addModule(processorUrl)]);
    return new Graph(ctx, bank, painter);
  }

  private constructor(
    readonly ctx: BaseAudioContext,
    bank: Bank,
    private readonly painter: Painter,
  ) {
    this.source = new AudioWorkletNode(ctx, SOURCE_NODE, {
      numberOfInputs: 0,
      numberOfOutputs: OUT_CHANNELS.length,
      outputChannelCount: OUT_CHANNELS,
    });
    this.master = new AudioWorkletNode(ctx, MASTER_NODE, { numberOfInputs: BUS_COUNT, outputChannelCount: [2] });
    this.master.connect(ctx.destination);
    this.buses = Object.fromEntries(
      Object.entries(BUS).map(([name, input]) => {
        const bus = new GainNode(ctx);
        bus.connect(this.master, 0, input);
        return [name, bus];
      }),
    ) as Record<BusName, GainNode>;
    for (const name of ['wind', 'suit', 'near', 'body', 'weather'] as const) this.source.connect(this.buses[name], OUT[name]);

    this.room = new GainNode(ctx);
    // Echoes of the sub-bass would only be mud.
    const clean = new BiquadFilterNode(ctx, { type: 'highpass', frequency: 95, Q: -3 });
    this.room.connect(clean);
    const into = (gain: number): GainNode => {
      const g = new GainNode(ctx, { gain, channelCount: 1, channelCountMode: 'explicit' });
      clean.connect(g);
      return g;
    };
    const summitIn = into(1);
    const valleyIn = into(0);
    const rockIn = into(0);
    const slow = (g: GainNode): Glide => new Glide(ctx, g.gain, 0.3);
    this.rooms = { summit: slow(summitIn), valley: slow(valleyIn), rock: slow(rockIn) };
    const space = new AudioWorkletNode(ctx, SPACE_NODE, {
      numberOfInputs: 2,
      outputChannelCount: [2],
      channelCount: 1,
      channelCountMode: 'explicit',
    });
    summitIn.connect(space, 0, 0);
    valleyIn.connect(space, 0, 1);
    space.connect(this.buses.space);
    const { summit, valley, rock } = bank.rooms;
    space.port.postMessage({ type: 'kernels', summit, valley } satisfies SpaceMessage);
    const wall = new ConvolverNode(ctx, { buffer: this.toBuffer(rock), disableNormalization: true });
    rockIn.connect(wall);
    wall.connect(this.buses.space);
    this.source.connect(this.room, OUT.send);

    for (const [name, channels] of Object.entries(bank.sounds)) this.buffers.set(name as SoundName, this.toBuffer(channels));
    for (let i = 0; i < WATER_VOICES; i++) this.water.push(this.spot(OUT.water + i));
    for (let i = 0; i < RIDGE_VOICES; i++) this.ridge.push(this.spot(OUT.ridge + i));
  }

  private toBuffer(channels: Float32Array[]): AudioBuffer {
    const buffer = new AudioBuffer({ numberOfChannels: channels.length, length: channels[0].length, sampleRate: 48000 });
    channels.forEach((c, i) => buffer.copyToChannel(c as Float32Array<ArrayBuffer>, i));
    return buffer;
  }

  send(m: SourceMessage): void {
    this.source.port.postMessage(m);
  }

  toMaster(m: MasterMessage): void {
    this.master.port.postMessage(m);
  }

  onMeter(listener: (m: MeterReading) => void): void {
    this.master.port.onmessage = (e: MessageEvent<MeterReading>) => listener(e.data);
    this.toMaster({ type: 'meter', on: true });
  }

  /** Resolves when all ordered thunder is in place and the audio thread has seen everything sent so far. */
  async flush(): Promise<void> {
    await Promise.all(this.orders);
    return new Promise((resolve) => {
      this.source.port.onmessage = () => resolve();
      this.send({ type: 'ping', id: 0 });
    });
  }

  setSpaces(s: Spaces): void {
    // Too faint to hear counts as closed.
    for (const k of ['summit', 'valley', 'rock'] as const) this.rooms[k].to(s[k] < 0.03 ? 0 : s[k]);
  }

  play(name: SoundName, o: PlayOptions = {}): Playing {
    const { ctx } = this;
    const { gain = 1, rate = 1, delay = 0, dir, cut, room = 0, bus = 'events', steady = false } = o;
    const source = new AudioBufferSourceNode(ctx, { buffer: this.buffers.get(name), playbackRate: steady ? rate : rate * this.warp });
    if (!steady) this.elastic.set(source, { rate: source.playbackRate, own: rate });
    const level = new GainNode(ctx, { gain });
    const chain: AudioNode[] = [source];
    if (cut !== undefined) chain.push(new BiquadFilterNode(ctx, { type: 'lowpass', frequency: cut, Q: -3 }));
    chain.push(level);
    if (dir) chain.push(this.panner(dir));
    for (let i = 1; i < chain.length; i++) chain[i - 1].connect(chain[i]);
    chain[chain.length - 1].connect(this.buses[bus]);
    if (room > 0) level.connect(new GainNode(ctx, { gain: room })).connect(this.room);
    const handle: Playing = {
      stop: () => {
        const now = ctx.currentTime;
        level.gain.setTargetAtTime(0, now, 0.005);
        source.stop(now + 0.04);
      },
    };
    this.playing.add(handle);
    source.onended = () => {
      this.playing.delete(handle);
      this.elastic.delete(source);
      level.disconnect();
      chain[chain.length - 1].disconnect();
    };
    source.start(ctx.currentTime + delay);
    return handle;
  }

  /** Slow motion stretches everything that is sounding and deepens it, though less than time itself slows down. */
  setTimeScale(scale: number): void {
    const warp = 0.3 + 0.7 * Math.min(Math.max(scale, 0), 1);
    if (!(Math.abs(warp - this.warp) >= 0.002)) return;
    this.warp = warp;
    for (const { rate, own } of this.elastic.values()) rate.setTargetAtTime(own * warp, this.ctx.currentTime, 0.015);
  }

  /** One hit of a bell that hangs at a spot. */
  strike(spot: Spot, name: SoundName, gain: number, rate: number): void {
    const source = new AudioBufferSourceNode(this.ctx, { buffer: this.buffers.get(name), playbackRate: rate });
    const level = new GainNode(this.ctx, { gain });
    source.connect(level).connect(spot.input);
    source.onended = () => level.disconnect();
    source.start();
  }

  loop(spot: Spot, name: SoundName): AudioBufferSourceNode {
    const source = new AudioBufferSourceNode(this.ctx, { buffer: this.buffers.get(name), loop: true });
    source.connect(spot.input);
    source.start();
    return source;
  }

  /** Thunder for a flash that happens now. `arrived` runs when its first sound reaches the ears. */
  thunder(strike: Strike, hush: number, arrived: (nearest: number) => void): void {
    const { ctx } = this;
    const flash = ctx.currentTime;
    const order = this.painter
      .thunder(strike)
      .then(({ channels, rate, delay, nearest }) => {
        const buffer = new AudioBuffer({ numberOfChannels: 3, length: channels[0].length, sampleRate: rate });
        channels.forEach((c, i) => buffer.copyToChannel(c as Float32Array<ArrayBuffer>, i));
        const source = new AudioBufferSourceNode(ctx, { buffer });
        const split = new ChannelSplitterNode(ctx, { numberOfOutputs: 3 });
        const merge = new ChannelMergerNode(ctx, { numberOfInputs: 2 });
        // Close thunder is as loud as anything gets, thunder from the next valley a murmur.
        const gain = 0.98 * (900 / (900 + nearest)) ** 0.85 * Math.min(0.55 + 0.45 * strike.energy, 1.1) * (1 - 0.35 * hush);
        const level = new GainNode(ctx, { gain });
        const ear = (input: number): GainNode[] =>
          [0.55, 0, 0].map((g, i) => {
            const node = new GainNode(ctx, { gain: g });
            split.connect(node, i);
            node.connect(merge, 0, input);
            return node;
          });
        const field = { left: ear(0), right: ear(1) };
        source.connect(split);
        merge.connect(level).connect(this.buses.events);
        level.connect(new GainNode(ctx, { gain: 0.3 })).connect(this.room);
        this.fields.add(field);
        const handle: Playing = {
          stop: () => {
            level.gain.setTargetAtTime(0, ctx.currentTime, 0.02);
            source.stop(ctx.currentTime + 0.15);
          },
        };
        this.playing.add(handle);
        source.onended = () => {
          this.playing.delete(handle);
          this.fields.delete(field);
          level.disconnect();
        };
        const at = Math.max(flash + delay, ctx.currentTime);
        source.start(at);
        // A silent constant marks the moment of arrival on the audio clock.
        const bell = new ConstantSourceNode(ctx, { offset: 0 });
        bell.onended = () => arrived(nearest);
        bell.connect(this.buses.events);
        bell.start(at);
        bell.stop(at + 0.02);
      })
      .catch((e) => console.error('[audio] thunder:', e))
      .finally(() => this.orders.delete(order));
    this.orders.add(order);
  }

  /** Turns the sound fields against the head, so thunder keeps its place in the sky. */
  turn(toHead: (v: Vec3) => HeadDir): void {
    if (this.fields.size === 0) return;
    const now = this.ctx.currentTime;
    const east = toHead([1, 0, 0]);
    const south = toHead([0, 0, 1]);
    for (const { left, right } of this.fields) {
      // Each ear listens like a cardioid that looks outwards and a little ahead.
      for (const [nodes, side] of [
        [left, -1],
        [right, 1],
      ] as const) {
        [east, south].forEach((axis, i) => nodes[i + 1].gain.setTargetAtTime(0.5 * (0.88 * side * axis[0] + 0.47 * axis[2]), now, 0.04));
      }
    }
  }

  /** Cuts every one-shot that is still running or scheduled. */
  stopAll(): void {
    for (const p of this.playing) p.stop();
  }

  private panner(dir: HeadDir): PannerNode {
    // Distance is handled by our own gains, so the panner only ever sees a unit sphere.
    return new PannerNode(this.ctx, {
      panningModel: 'HRTF',
      distanceModel: 'linear',
      rolloffFactor: 0,
      positionX: dir[0],
      positionY: dir[1],
      positionZ: -dir[2],
    });
  }

  /** A fixed chain for something that keeps sounding, fed by a worklet output or by one-shots. */
  spot(output?: number): Spot {
    const { ctx } = this;
    const input = new GainNode(ctx, { gain: 0, channelCount: 1, channelCountMode: 'explicit' });
    const air = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 12000, Q: -3 });
    const panner = this.panner([0, 0, 1]);
    const echo = new GainNode(ctx, { gain: 0 });
    input.connect(air).connect(panner).connect(this.buses.world);
    air.connect(echo).connect(this.room);
    let on = output === undefined;
    const level = new Glide(ctx, input.gain, 0.09);
    const treble = new Glide(ctx, air.frequency, 0.12, 0.03);
    const wet = new Glide(ctx, echo.gain, 0.2);
    return {
      input,
      aim: (dir, gain, cut, room) => {
        level.to(gain);
        treble.to(cut);
        wet.to(room);
        if (!dir.every(Number.isFinite)) return;
        panner.positionX.value = dir[0];
        panner.positionY.value = dir[1];
        panner.positionZ.value = -dir[2];
      },
      active: (want) => {
        if (want === on || output === undefined) return;
        on = want;
        if (want) this.source.connect(input, output);
        else this.source.disconnect(input, output);
      },
    };
  }

  dispose(): void {
    this.stopAll();
    this.source.disconnect();
    this.master.disconnect();
  }
}
