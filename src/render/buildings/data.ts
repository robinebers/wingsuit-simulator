import { type FinerSet, loadGzip, loadJSON, loadTexture } from '../../engine/assets';
import type { Engine } from '../../engine/engine';

/** public/world/buildings.json, see docs/assets/vectors.md. */
interface Section { offset: number; bytes: number; stride: number; count: number }
interface Manifest { bin: string; rawBytes: number; sections: Record<string, Section> }

/** Box groups: three tiers (structure, balconies, fine detail), each split into boxes and cylinders. */
export const GROUPS = 6;

export interface Cell {
  origin: [number, number, number];
  min: [number, number, number];
  max: [number, number, number];
  /** First index and index count of the full mesh and of the distance mesh. */
  near: [number, number];
  far: [number, number];
  /** First instance and count per box group. */
  boxes: [number, number][];
}

export interface BuildingData {
  cells: Cell[];
  positions: GPUBuffer;
  normals: GPUBuffer;
  uvs: GPUBuffer;
  ids: GPUBuffer;
  /** Full mesh followed by the distance mesh. */
  indices: GPUBuffer;
  faces: GPUBuffer;
  houses: GPUBuffer;
  boxes: GPUBuffer;
  /** Aerial photo of the roofs relative to their mean colour. */
  photo: GPUTexture;
  finer: FinerSet;
}

export async function loadBuildings(eng: Engine): Promise<BuildingData> {
  const m = await loadJSON<Manifest>('buildings.json');
  const finer: FinerSet = { order: 30, mip: 3 };
  const [raw, photo] = await Promise.all([loadGzip(m.bin, { size: m.rawBytes }), loadTexture(eng.device, 'buildings_roofs.avif', { srgb: false, compress: 'bc7-opaque', label: 'roof photos', size: [4096, 8192], finer })]);
  const part = (name: string) => raw.subarray(m.sections[name].offset, m.sections[name].offset + m.sections[name].bytes);
  const upload = (name: string, usage: number) => eng.buffer(`buildings ${name}`, part(name), usage);
  const V = GPUBufferUsage.VERTEX;
  const ST = GPUBufferUsage.STORAGE;

  const c = m.sections.cells;
  const bytes = raw.slice(c.offset, c.offset + c.bytes).buffer;
  const f = new Float32Array(bytes);
  const u = new Uint32Array(bytes);
  const farBase = m.sections.indices.count;
  const cells: Cell[] = [];
  for (let i = 0; i < c.count; i++) {
    const o = (i * c.stride) / 4;
    const vec = (k: number): [number, number, number] => [f[o + k], f[o + k + 1], f[o + k + 2]];
    cells.push({
      origin: vec(0), min: vec(4), max: vec(8),
      near: [u[o + 12], u[o + 13]], far: [farBase + u[o + 14], u[o + 15]],
      boxes: Array.from({ length: GROUPS }, (_, g) => [u[o + 16 + g * 2], u[o + 17 + g * 2]]),
    });
  }

  const near = m.sections.indices;
  const far = m.sections.indicesFar;
  const indices = eng.buffer('buildings indices', near.bytes + far.bytes, GPUBufferUsage.INDEX);
  eng.queue.writeBuffer(indices, 0, part('indices'));
  eng.queue.writeBuffer(indices, near.bytes, part('indicesFar'));
  return {
    cells, indices, photo, finer,
    positions: upload('positions', V), normals: upload('normals', V), uvs: upload('uvs', V), ids: upload('faceIds', V),
    faces: upload('faces', ST), houses: upload('buildings', ST), boxes: upload('boxes', V),
  };
}
