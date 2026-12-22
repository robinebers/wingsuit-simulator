/** Files, static GPU buffers and textures of the trees. Formats: docs/assets/trees.md. */
import { type FinerSet, loadGzip, loadJSON, loadStacks, type Stack } from '../../engine/assets';
import type { Engine } from '../../engine/engine';

export interface ShapeInfo {
  name: string; species: number; height: number; radius: number; reach: number;
  scale: [number, number, number]; levels: number[]; gains: number[][];
  low: number[]; high: number[]; bark: number[];
  foliageLayer: number; foliageTile: number; barkLayer: number; barkTile: number;
  sprigLayer: number; sprigCover: number; sprigKite: number; fineLayer: number; fineCover: number;
  impostor: { half: [number, number][]; centre: number; depth: number };
}
export interface Manifest {
  vertex: { file: string; bytes: number; stride: number; trianglesPerLevel: number[]; firstVertex: number[] };
  impostor: { width: number; height: number; layers: number; color: Stack[]; light: Stack[] };
  detail: { size: number; layers: number; pictures: Stack[] };
  variants: ShapeInfo[];
}
interface WorldTrees { count: number; file: string; bytes?: number; cells: { file: string; nx: number; nz: number; size: number } }

const VARIANT_WORDS = 72;
/** Switch distances relative to a conifer of the same height: 0-1, 1-2, 2-impostor. Broad crowns are blunt shapes that show facets early. */
const REACH: Record<number, number[]> = { 0: [1, 1, 1], 1: [1, 1, 1], 2: [1.5, 1.6, 0.6], 3: [1.4, 1.4, 0.9] };

export interface TreeData {
  manifest: Manifest;
  count: number;
  cellCount: number;
  /** Raw survey records, 12 bytes each, kept for placing the trees again when finer heights arrive. */
  raw: Uint8Array<ArrayBuffer>;
  starts: Uint32Array<ArrayBuffer>;
  variants: GPUBuffer;
  verts: GPUBuffer;
  trees: GPUBuffer;
  cells: GPUBuffer;
  color: GPUTexture;
  light: GPUTexture;
  detail: GPUTexture;
  finer: FinerSet;
  bytes: number;
}

let manifest: Promise<Manifest> | undefined;
/** Loads once, however often it is asked for. */
export const loadManifest = () => (manifest ??= loadJSON<Manifest>('/trees/trees.json'));

export async function loadTrees(eng: Engine): Promise<TreeData> {
  const [m, w] = await Promise.all([loadManifest(), loadJSON<WorldTrees>('/world/trees.json')]);
  const { impostor: im, detail: tiles } = m;
  const finer: FinerSet = { order: 14.5, mip: 2 };
  const stacks = (label: string, list: Stack[], layers: number, size: [number, number], srgb: boolean) =>
    loadStacks(eng.device, list, { base: '/trees/', label, format: 'bc7', srgb, size, layers, finer });
  const [mesh, color, light, detail, raw, cellBytes] = await Promise.all([
    loadGzip(`/trees/${m.vertex.file}`, { size: m.vertex.bytes }),
    stacks('tree pictures', im.color, im.layers, [im.width, im.height], true),
    stacks('tree light', im.light, im.layers, [im.width, im.height], false),
    stacks('needles and bark', tiles.pictures, tiles.layers, [tiles.size, tiles.size], false),
    loadGzip(`/world/${w.file}`, { size: w.count * 12 }),
    loadGzip(`/world/${w.cells.file}`),
  ]);
  const S = GPUBufferUsage.STORAGE;
  const starts = new Uint32Array(cellBytes.buffer, cellBytes.byteOffset, w.cells.nx * w.cells.nz + 1);

  const used: number[] = [];
  for (let i = 0; i < starts.length - 1; i++) if (starts[i + 1] > starts[i]) used.push(i);
  const cu = new Uint32Array(used.length * 8);
  used.forEach((c, i) => cu.set([(c % w.cells.nx) | (Math.floor(c / w.cells.nx) << 16), starts[c], starts[c + 1] - starts[c]], i * 8));

  const vf = new Float32Array(m.variants.length * VARIANT_WORDS);
  m.variants.forEach((v, i) => {
    const o = i * VARIANT_WORDS;
    vf.set([v.scale[0], v.scale[1], v.scale[2], v.height], o);
    vf.set([v.radius, v.reach, 1 / v.foliageTile, 1 / v.barkTile], o + 4);
    vf.set([...v.low, v.foliageLayer], o + 8);
    vf.set([...v.high, v.barkLayer], o + 12);
    vf.set([...v.bark, v.impostor.centre], o + 16);
    v.gains.slice(0, 4).forEach((g, l) => vf.set(g, o + 20 + l * 4));
    v.impostor.half.forEach((h, r) => vf.set(h, o + 36 + r * 4));
    vf.set([v.sprigLayer, v.sprigCover, v.sprigKite, 0, ...REACH[v.species], v.gains.length > 4 ? 1 : 0], o + 56);
    vf.set([...(v.gains[4] ?? [1, 1, 1]), 0, v.fineLayer, v.fineCover, 0, 0], o + 64);
  });

  const trees = eng.buffer('trees', w.count * 16, S);
  const cells = eng.buffer('tree cells', cu, S);
  return {
    manifest: m, count: w.count, cellCount: used.length, raw, starts,
    variants: eng.buffer('tree shapes', vf, S), verts: eng.buffer('tree meshes', mesh, S), trees, cells,
    color, light, detail, finer,
    bytes: mesh.byteLength + trees.size + cells.size,
  };
}
