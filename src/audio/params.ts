/**
 * The control block the main thread sends to the audio thread once per frame, and the one-shot messages beside it.
 * Both sides import this file, so an index can never drift apart.
 *
 * Directions are in the listener's head frame: x right, y up, f forward. Unit vectors point from the head to the thing.
 */
const NAMES = [
  /** Speed of the air at the listener's head, m/s. */
  'speed',
  /** Where the wind comes from. */
  'flowX',
  'flowY',
  'flowF',
  /** Bank in radians (right positive) and roll rate in rad/s. */
  'bank',
  'rollRate',
  /** 0 attached flow .. 1 fully separated: stall, or falling flat after the exit. */
  'separation',
  /** 0 slack fabric .. 1 fully pressurised suit. */
  'pressure',
  'turbulence',
  'shake',
  'tuck',
  /** 1 ears inside the helmet .. 0 a microphone in the open. */
  'helmet',
  /** Nearest surface: distance in metres, direction, 0 bare rock .. 1 trees. */
  'proxDist',
  'proxX',
  'proxY',
  'proxF',
  'proxSoft',
  /** Speed over the ground, m/s. Sets how fast nearby features rush past. */
  'groundSpeed',
  /** 0 packed .. 1 open parachute, how hard the pilot works the toggles, 0 .. 1 torn cells. */
  'canopy',
  'toggles',
  'damage',
  /** 1 real time, smaller is slow motion. */
  'timeScale',
  /** Breaths per minute, how laboured they are, and how close we hear them. */
  'breathRate',
  'breathEffort',
  'breathLevel',
  'heartRate',
  'heartLevel',
  /** 0 clear air .. 1 inside cloud. */
  'cloud',
  /** 1 while the pilot wears an inflated or inflating suit in the air. */
  'suit',
  /** The pilot heard from outside by a camera that does not fly along: level, then direction and distance. */
  'flybyLevel',
  'flybyX',
  'flybyY',
  'flybyF',
  'flybyDist',
  /** Closing speed of that pilot towards the camera, m/s. */
  'flybyClosing',
  /** Everything but the music: 1 playing, 0 paused or loading. */
  'awake',
  /** Body sliding over the ground: 0 .. 1 by speed, and 0 powder snow .. 1 grass and gravel. */
  'slide',
  'slideGrit',
  /** Wind on someone who stands or hangs, m/s with every gust in it, and 0 .. 1 how rough it is. */
  'gale',
  'gusty',
  /** What falls on the pilot: 0 .. 1 strength, 0 rain .. 1 snow, and the speed it hits with in m/s. */
  'shower',
  'ice',
  'impact',
  /** Rain on the land around: level, 0 far below .. 1 standing in it, 0 meadow .. 1 forest. */
  'downpour',
  'downpourNear',
  'leaves',
] as const;

type Name = (typeof NAMES)[number];
/** Index of every value in the control block. */
export const P = Object.fromEntries([
  ...NAMES.map((name, i) => [name, i]),
  /** First of RIDGE_VOICES gains for the wind over the edges around the exit point. */
  ['ridge', NAMES.length],
  /** First of WATER_VOICES blocks of WATER_FIELDS values: rumble, body, spray (linear gains) and low-pass in Hz. */
  ['water', NAMES.length + 2],
]) as Readonly<Record<Name | 'ridge' | 'water', number>>;

export const WATER_VOICES = 4;
export const WATER_FIELDS = 4;
export const RIDGE_VOICES = 2;
export const PARAM_COUNT = P.water + WATER_VOICES * WATER_FIELDS;

/** Output numbers of the source processor. The first five are stereo, the rest mono. */
export const OUT = { wind: 0, suit: 1, near: 2, body: 3, weather: 4, water: 5, ridge: 9, send: 11 } as const;
export const OUT_CHANNELS = [2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1];

/** Input numbers of the master processor. All stereo. */
export const BUS = { music: 0, wind: 1, suit: 2, near: 3, body: 4, world: 5, events: 6, space: 7, weather: 8 } as const;
export const BUS_COUNT = 9;
export type BusName = keyof typeof BUS;

export const SOURCE_NODE = 'wingsuit-source';
export const SPACE_NODE = 'wingsuit-space';
export const MASTER_NODE = 'wingsuit-master';

/** One-shots that have to be synthesised live because they depend on speed, distance and direction. */
export type SourceMessage =
  | { type: 'params'; values: Float32Array }
  | { type: 'nearMiss'; distance: number; x: number; y: number; f: number; speed: number }
  | { type: 'gasp' }
  | { type: 'exhale'; strength: number }
  | { type: 'inflate' }
  /** Drops every running sound at once. */
  | { type: 'reset' }
  | { type: 'ping'; id: number };

export type MasterMessage =
  | { type: 'muted'; value: boolean }
  /** The blackout after a crash: seconds of near silence, then a muffled recovery. */
  | { type: 'blackout'; hold: number; recover: number }
  | { type: 'reset' }
  /** Ducks music and wind under a heavy hit. */
  | { type: 'duck'; depth: number; hold: number; release: number }
  | { type: 'meter'; on: boolean };

/** Impulse responses cut into partitions and transformed, see dsp/space.ts. */
export interface SpaceKernel {
  partitions: number;
  /** partitions x 2 channels x bins, real and imaginary parts. */
  re: Float32Array;
  im: Float32Array;
}
export type SpaceMessage = { type: 'kernels'; summit: SpaceKernel; valley: SpaceKernel };

export interface MeterReading {
  /** Root mean square per bus in the order of BUS, linear. */
  buses: Float32Array;
  momentary: number;
  shortTerm: number;
  /** Gain reduction of the limiter and of the loudness governor in dB. */
  limiter: number;
  governor: number;
}
