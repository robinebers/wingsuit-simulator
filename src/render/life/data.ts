// The packed models, paths and placements of public/life, made by tools/blender/life. Format: docs/assets/life.md.
import type { Vec3 } from '../../game/state';

export interface LodDesc {
  /** Byte offsets into life.bin. */
  vertices: number;
  vertexCount: number;
  indices: number;
  indexCount: number;
}
export interface ClipDesc {
  /** First frame in the mesh's frame table, number of frames (the last repeats the first in a loop) and frames per second. */
  start: number;
  frames: number;
  fps: number;
}
export interface MeshDesc {
  scale: number;
  lods: LodDesc[];
  center: Vec3;
  radius: number;
  bones?: number;
  /** Byte offset of the frame table: frames x bones x (rotation snorm16x4, translation snorm16x4 times tscale). */
  frames?: number;
  tscale?: number;
  clips?: Record<string, ClipDesc>;
  extra?: Record<string, number[]>;
}
export interface GliderDesc {
  name: string;
  kind: 'solo' | 'tandem';
  /** Seconds after which the path repeats, number of control points and head start in seconds. */
  period: number;
  n: number;
  phase: number;
  path: number;
}
export interface FlockDesc {
  name: string;
  kind: 'chough' | 'swift';
  n: number;
  period: number;
  samples: number;
  path: number;
  state: number;
  center: Vec3;
  radius: number;
}
/** x, z, heading in radians clockwise from north, time offset 0..1, seed 0..1, and breed (cows, 1 brown) or figure (people). */
export type Place = [number, number, number, number, number, number];
export interface PathDesc {
  name: string;
  kind: 'cows' | 'hikers';
  points: number;
  count: number;
  step: number;
  length: number;
  /** Cows walking in file. */
  n?: number;
  closed?: boolean;
  /** Groups of hikers. */
  groups?: number;
}
export interface GroundDesc {
  herds: { name: string; center: Vec3; cows: Place[] }[];
  people: { name: string; center: Vec3; meadow: [number, number, number, number]; list: Place[] }[];
  paths: PathDesc[];
}
export interface LineDesc {
  name: string;
  kind: 'rail' | 'road';
  points: number;
  count: number;
  step: number;
  /** Metres from the start: first and last. */
  tunnels?: [number, number][];
  livery?: string;
  cars?: number;
  speed?: number;
  dwell?: number;
}
export interface LifeJson {
  version: number;
  canopy?: { scale: number; lods: LodDesc[]; lines: number; lineCount: number };
  meshes: Record<string, MeshDesc>;
  gliders?: { rate: number; list: GliderDesc[] };
  birds?: { rate: number; list: FlockDesc[] };
  ground?: GroundDesc;
  lines?: { list: LineDesc[]; roadClock: number };
}

export class LifeData {
  constructor(
    readonly json: LifeJson,
    readonly bin: ArrayBuffer,
  ) {}
  f32(offset: number, count: number): Float32Array<ArrayBuffer> {
    return new Float32Array(this.bin, offset, count);
  }
  u8(offset: number, count: number): Uint8Array<ArrayBuffer> {
    return new Uint8Array(this.bin, offset, count);
  }
}

/** The number goes up with every change of the format, so that running code never meets data it does not understand. */
const FILE = 'life-2';
let loading: Promise<LifeData> | undefined;
/** Loads once, however many modules ask. ?life=<name> opens another build of the data. */
export function loadLife(name = new URLSearchParams(location.search).get('life') || FILE): Promise<LifeData> {
  return (loading ??= (async () => {
    const get = async (ext: string) => {
      const r = await fetch(`/life/${name}.${ext}`);
      if (!r.ok || r.headers.get('content-type')?.includes('html')) throw new Error(`/life/${name}.${ext} is missing (${r.status})`);
      return r;
    };
    const [json, bin] = await Promise.all([get('json').then((r) => r.json() as Promise<LifeJson>), get('bin').then((r) => r.arrayBuffer())]);
    return new LifeData(json, bin);
  })());
}
