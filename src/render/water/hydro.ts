/** Where water falls, runs and stands: public/world/hydro.bin.gz, made by tools/pack/hydro.ts. docs/assets/vectors.md. */
import type { Records } from '../../engine/assets/packed/records';
import type { Vec3 } from '../../game/state';

/** Rows per fall in the table over height. Keep in sync with FALL_ROWS in common.wgsl. */
export const FALL_ROWS = 128;
/** vec4f per row of the static table. */
export const FALL_VECS = 3;

export interface Burst { pos: Vec3; v: number; speed: number; width: number }
export interface Fall {
  id: number;
  name: string | null;
  flow: number;
  cls: number;
  lip: Vec3;
  foot: Vec3;
  drop: number;
  /** Bounding sphere for culling. */
  center: Vec3;
  radius: number;
  widthFoot: number;
  /** Seconds a parcel needs from the lip to the foot. */
  time: number;
  /** Where falling water hits rock, strongest first. The foot is always in it. */
  bursts: Burst[];
}

export interface Hydro {
  falls: Fall[];
  /** falls x FALL_ROWS x FALL_VECS vec4f: (x, z, radius, time) (fell, freeTime, standoff, speed) (nx, nz, free, y) */
  fallTable: Float32Array<ArrayBuffer>;
  segments: Segments;
  lakes: { sheets: Sheet[]; vertices: Float32Array<ArrayBuffer> };
}

/** A lake: first vertex and count, middle and radius. */
export interface Sheet { first: number; count: number; x: number; y: number; z: number; r: number }
export interface Range { first: number; count: number }

/** Stream pieces, three vec4f per point so that a piece is point i and i + 1. */
export interface Segments {
  /** x, y, z, width | speed, slope, distance, flow class + 8 * river + 16 * end of line | flow direction x, z, wave phase, foam phase */
  points: Float32Array<ArrayBuffer>;
  /** Runs of points that are close together, for culling. */
  chunks: { fine: Range; coarse: Range; min: Vec3; max: Vec3; width: number; river: boolean }[];
}

/** The part of the file that is not numbers for the GPU. `at` holds the first byte of the tables of falls, streams and lakes, and the end. */
export interface HydroAbout { falls: Fall[]; chunks: Segments['chunks']; sheets: Sheet[]; at: number[] }

export function readHydro({ data, about }: Records): Hydro {
  const { falls, chunks, sheets, at } = about as HydroAbout;
  const part = (k: number) => new Float32Array(data.buffer, at[k], (at[k + 1] - at[k]) / 4);
  return { falls, fallTable: part(0), segments: { points: part(1), chunks }, lakes: { sheets, vertices: part(2) } };
}

export async function loadBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok || r.headers.get('content-type')?.includes('text/html')) throw new Error(`${url} is missing (HTTP ${r.status})`);
  const b = await r.arrayBuffer();
  const h = new Uint8Array(b, 0, 2);
  // Some servers unpack .gz on the way, some do not.
  if (h[0] !== 0x1f || h[1] !== 0x8b) return b;
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
