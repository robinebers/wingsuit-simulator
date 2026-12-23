import { type FinerSet, later, loadPacked, loadTexture, uploadSlowly } from '../../engine/assets';
import { GROUPS, type HouseCell } from '../../engine/assets/packed/houses';
import type { Engine } from '../../engine/engine';

export { GROUPS };

export interface BuildingData {
  cells: HouseCell[];
  positions: GPUBuffer;
  normals: GPUBuffer;
  uvs: GPUBuffer;
  ids: GPUBuffer;
  /** Full mesh followed by the distance mesh. */
  indices: GPUBuffer;
  faces: GPUBuffer;
  houses: GPUBuffer;
  boxes: GPUBuffer;
  /** Box groups that are there. The balconies and the fine detail come after the first picture. */
  groups: number;
  /** Aerial photo of the roofs relative to their mean colour. */
  photo: GPUTexture;
  finer: FinerSet;
}

/** public/world/buildings.bin.gz and buildings_detail.bin.gz, see docs/assets/vectors.md. */
export async function loadBuildings(eng: Engine): Promise<BuildingData> {
  const finer: FinerSet = { order: 30, mip: 3 };
  const [h, photo] = await Promise.all([
    loadPacked('houses', 'buildings.bin.gz', { shared: true, rank: 2 }),
    loadTexture(eng.device, 'buildings_roofs.avif', { rank: 2, srgb: false, compress: 'bc7-opaque', label: 'roof photos', size: [4096, 8192], finer }),
  ]);
  const V = GPUBufferUsage.VERTEX, S = GPUBufferUsage.STORAGE;
  const boxes = eng.buffer('buildings boxes', h.allBoxes * 32, V);
  eng.queue.writeBuffer(boxes, 0, h.boxes);
  const data: BuildingData = {
    cells: h.cells, photo, finer, boxes, groups: 2,
    positions: eng.buffer('buildings positions', h.positions, V), normals: eng.buffer('buildings normals', h.normals, V),
    uvs: eng.buffer('buildings uvs', h.uvs, V), ids: eng.buffer('buildings ids', h.ids, V),
    indices: eng.buffer('buildings indices', h.indices, GPUBufferUsage.INDEX), faces: eng.buffer('buildings faces', h.faces, S), houses: eng.buffer('buildings houses', h.houses, S),
  };
  const first = h.boxes.byteLength, on = h.houses.slice();
  later('balconies', async () => {
    await uploadSlowly(eng, boxes, first, await loadPacked('boxes', 'buildings_detail.bin.gz', { on, rank: 2 }));
    data.groups = GROUPS;
  });
  return data;
}
