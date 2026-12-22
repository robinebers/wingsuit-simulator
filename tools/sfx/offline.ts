import { createAudio } from '../../src/audio';
import { BUS, P, PARAM_COUNT, type BusName } from '../../src/audio/params';
import { SCENARIOS, addRecording, advance, begin } from './scenarios';

/**
 * Renders a scripted flight faster than real time in an OfflineAudioContext. The context is stopped at every game
 * frame, the state goes in, the audio thread confirms it, and rendering continues: sample-exact and repeatable.
 */
const RATE = 48000;
/** 6 render quanta, 62.5 game frames per second. */
const GAME_FRAME = 768;
export const STEMS = (Object.keys(BUS) as BusName[]).filter((b) => b !== 'music');

/** Everything on the main thread that rolls dice does so the same way in every run. */
function seedRandom(seed: number): void {
  let a = seed;
  Math.random = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Hands finished audio to render.mjs: one line of JSON, then the samples of all channels one after another. */
async function save(file: string, meta: object, planar: Float32Array<ArrayBuffer>): Promise<void> {
  const answer = await fetch(`/__sfx/${file}`, { method: 'POST', body: new Blob([JSON.stringify(meta), '\n', planar]) });
  if (!answer.ok) throw new Error(`could not save ${file}: ${answer.status}`);
}

interface Track {
  time: number[];
  speed: number[];
  proximity: number[];
  /** Level of every bus behind the desk's input, 31 values a second, in the order of BUS. */
  buses: number[][];
}
interface Result {
  name: string;
  channels: string[];
  rate: number;
  samples: number;
  track: Track;
  /** Seconds of processor time per second of sound, in percent of one core. */
  cpu: number;
}

interface Options {
  /** One stereo stem per bus besides the mix. */
  stems?: boolean;
  /** Write the result to disk. */
  keep?: boolean;
  seed?: number;
  /** Samples between two game frames. */
  FRAME?: number;
}

export async function render(name: string, { stems = true, keep = stems, seed = 7, FRAME = GAME_FRAME }: Options = {}): Promise<Result> {
  seedRandom(seed);
  const { seconds } = SCENARIOS[name];
  const frames = Math.ceil((seconds * RATE) / FRAME);
  const ctx = new OfflineAudioContext(stems ? 2 + 2 * STEMS.length : 2, frames * FRAME, RATE);
  const audio = createAudio({ context: ctx, music: false });
  const world = await (await fetch('/world/falls.json')).json().catch(() => ({}));
  audio.setListenerWorld({ falls: world.falls });
  await audio.init();
  const graph = audio.graph;
  if (!graph) throw new Error('the sound engine did not start');
  if (stems) {
    const merger = new ChannelMergerNode(ctx, { numberOfInputs: 2 + 2 * STEMS.length });
    merger.connect(ctx.destination);
    STEMS.forEach((bus, i) => {
      const split = new ChannelSplitterNode(ctx, { numberOfOutputs: 2 });
      // Up-mixes mono buses, so both channels of a stem always carry sound.
      const stereo = new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit' });
      graph.buses[bus].connect(stereo).connect(split);
      split.connect(merger, 0, 2 + 2 * i);
      split.connect(merger, 1, 3 + 2 * i);
    });
  }

  const state = begin(name);
  const track: Track = { time: [], speed: [], proximity: [], buses: [] };
  if (!stems) graph.onMeter((m) => track.buses.push(Array.from(m.buses, (v) => +v.toPrecision(3))));
  const dt = FRAME / RATE;
  let waiting = 0;
  /** The first seconds also load the HRTF data and compile the worklet, which real play does only once. */
  let settled = { at: 0, clock: performance.now(), waiting: 0 };
  let failed: unknown = null;
  for (let k = 0; k < frames; k++) {
    void ctx.suspend((k * FRAME) / RATE).then(async () => {
      const from = performance.now();
      try {
        advance(name, state, k * dt, dt);
        audio.update(state);
        if (k % 4 === 0) {
          track.time.push(k * dt);
          track.speed.push(state.airspeed);
          track.proximity.push(state.proximity);
        }
        await graph.flush();
      } catch (e) {
        failed ??= e;
      }
      waiting += performance.now() - from;
      if (settled.at === 0 && k * dt >= 3) settled = { at: k * dt, clock: performance.now(), waiting };
      void ctx.resume();
    });
  }
  const buffer = await ctx.startRendering();
  const busy = performance.now() - settled.clock - (waiting - settled.waiting);
  if (failed) throw failed;

  const planar = new Float32Array(buffer.length * buffer.numberOfChannels);
  for (let c = 0; c < buffer.numberOfChannels; c++) planar.set(buffer.getChannelData(c), c * buffer.length);
  const channels = ['master', ...(stems ? STEMS : [])];
  const result: Result = { name, channels, rate: RATE, samples: buffer.length, track, cpu: busy / 10 / (buffer.length / RATE - settled.at) };
  if (keep) await save(name, result, planar);
  audio.dispose();
  return result;
}

/**
 * Processor time of a plain render without stems, in percent of one core. Stopping the context for every game frame
 * costs more than some layers do, so this run stops ten times less often.
 */
export async function cost(name: string): Promise<number> {
  return (await render(name, { stems: false, FRAME: GAME_FRAME * 10 })).cpu;
}

/** Processor time of each part of the audio thread on its own, in percent of one core, in a busy moment. */
export async function bench(): Promise<Record<string, number>> {
  const { Wind } = await import('../../src/audio/dsp/wind');
  const { Suit, Canopy } = await import('../../src/audio/dsp/fabric');
  const { Near } = await import('../../src/audio/dsp/near');
  const { Body } = await import('../../src/audio/dsp/body');
  const { Water, Ridge } = await import('../../src/audio/dsp/world');
  const { Breeze, Shower, Downpour } = await import('../../src/audio/dsp/weather');
  const { Master } = await import('../../src/audio/dsp/master');
  const { Space } = await import('../../src/audio/dsp/space');
  const { paintRooms } = await import('../../src/audio/bank/rooms');
  const p = new Float64Array(PARAM_COUNT).fill(0.5);
  Object.entries({ speed: 58, flowX: 0.1, flowF: 1, proxDist: 6, proxX: -1, groundSpeed: 58, timeScale: 1, breathRate: 24, heartRate: 140, canopy: 0, flybyLevel: 0, gale: 12, impact: 58, shower: 0.8, slide: 0 }).forEach(([k, v]) => (p[P[k as keyof typeof P]] = v));
  p.fill(0.05, P.water);
  for (let i = 0; i < 4; i++) p[P.water + 4 * i + 3] = 6000;
  const wind = new Wind(RATE);
  const suit = new Suit(RATE);
  const canopy = new Canopy(RATE);
  const near = new Near(RATE);
  const body = new Body(RATE);
  const water = new Water(1, 0, RATE);
  const ridge = new Ridge(1, 0, RATE);
  const breeze = new Breeze(RATE);
  const shower = new Shower(RATE);
  const downpour = new Downpour(RATE);
  const master = new Master(RATE);
  master.awake = 1;
  const noise = Array.from({ length: 9 }, () => [0, 1].map(() => Float32Array.from({ length: 128 }, () => 0.2 * Math.random() - 0.1)));
  const out = [new Float32Array(128), new Float32Array(128)];
  const space = new Space();
  const { summit, valley } = paintRooms();
  space.load(summit, valley);
  const four = (f: () => void) => () => {
    for (let i = 0; i < 4; i++) f();
  };
  const parts: Record<string, () => void> = {
    wind: () => {
      wind.control(p, 128 / RATE);
      for (let i = 0; i < 4; i++) wind.run(p);
    },
    suit: four(() => suit.run(p, wind)),
    near: four(() => near.run(p, wind)),
    body: four(() => body.run(p)),
    'canopy (other phase)': () => {
      p[P.canopy] = 1;
      for (let i = 0; i < 4; i++) canopy.run(p);
      p[P.canopy] = 0;
    },
    'one water voice': four(() => water.run(p)),
    'one ridge voice': four(() => ridge.run(p)),
    breeze: four(() => breeze.run(p)),
    shower: four(() => shower.run(p)),
    downpour: four(() => downpour.run(p)),
    space: () => space.process(noise[0][0], noise[1][0], out[0], out[1]),
    master: () => master.process(noise, out[0], out[1]),
  };
  const result: Record<string, number> = {};
  for (const [name, run] of Object.entries(parts)) {
    let best = Infinity;
    for (let round = 0; round < 12; round++) {
      const from = performance.now();
      for (let i = 0; i < 1500; i++) run();
      best = Math.min(best, performance.now() - from);
    }
    result[name] = +((best / 1000 / ((1500 * 128) / RATE)) * 100).toFixed(3);
  }
  return result;
}

/** A flight recorded from the real sim. Minutes long, so without stems. */
export async function replay(name: string): Promise<void> {
  addRecording(name, await (await fetch(`/__sfx/recordings/${name}.json`)).json());
  await render(name, { stems: false, keep: true });
}

/** Every baked one-shot and room as it comes out of the painter. */
export async function bank(): Promise<string[]> {
  const { paintBank } = await import('../../src/audio/bank/worker');
  const from = performance.now();
  const { sounds, rooms } = paintBank();
  const ms = performance.now() - from;
  const all: Record<string, Float32Array[]> = { ...sounds, 'room-rock': rooms.rock };
  for (const [name, ch] of Object.entries(all)) {
    const planar = new Float32Array(ch.length * ch[0].length);
    ch.forEach((c, i) => planar.set(c, i * c.length));
    const meta = { name, channels: ['sound'], mono: ch.length === 1, rate: RATE, samples: ch[0].length, track: null, cpu: ms };
    await save(`bank-${name}`, meta, planar);
  }
  return Object.keys(all);
}

declare global {
  interface Window {
    sfx: { render: typeof render; replay: typeof replay; cost: typeof cost; bench: typeof bench; bank: typeof bank; names: string[] };
  }
}
window.sfx = { render, replay, cost, bench, bank, names: Object.keys(SCENARIOS) };
