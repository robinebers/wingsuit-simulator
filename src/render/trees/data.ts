/** Files, static GPU buffers and textures of the trees. Formats: docs/assets/trees.md. */
import { type FinerSet, later, loadGzip, loadJSON, loadPacked, loadStacks, type Stack, uploadSlowly } from '../../engine/assets';
import type { Trees } from '../../engine/assets/packed/trees';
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
  vertex: { files: string[]; stride: number; trianglesPerLevel: number[]; firstVertex: number[] };
  impostor: { width: number; height: number; layers: number; color: Stack[]; light: Stack[] };
  detail: { size: number; layers: number; pictures: Stack[] };
  variants: ShapeInfo[];
}

const VARIANT_WORDS = 72;
/** Switch distances relative to a conifer of the same height: 0-1, 1-2, 2-impostor. Broad crowns are blunt shapes that show facets early. */
const REACH: Record<number, number[]> = { 0: [1, 1, 1], 1: [1, 1, 1], 2: [1.5, 1.6, 0.6], 3: [1.4, 1.4, 0.9] };

/** Levels that the first picture needs: the coarsest mesh and the one for shadows. Then what the eye misses first. */
const FIRST = [2, 3], LATER = [1, 0, 4];

export interface TreeData {
  manifest: Manifest;
  count: number;
  cellCount: number;
  /** What the file says about every tree, until they are placed. */
  survey: Trees | null;
  /** Which levels of the meshes are there. */
  levels: boolean[];
  variants: GPUBuffer;
  verts: GPUBuffer;
  trees: GPUBuffer;
  cells: GPUBuffer;
  color: GPUTexture;
  light: GPUTexture;
  detail: GPUTexture;
  finer: FinerSet;
}

let manifest: Promise<Manifest> | undefined;
/** Loads once, however often it is asked for. */
export const loadManifest = () => (manifest ??= loadJSON<Manifest>('/trees/trees.json'));

export async function loadTrees(eng: Engine): Promise<TreeData> {
  const m = await loadManifest(), { files, firstVertex, trianglesPerLevel, stride } = m.vertex, { impostor: im, detail: tiles } = m;
  const level = (l: number) => loadPacked('crowns', `/trees/${files[l]}`, { rank: 2 });
  const finer: FinerSet = { order: 14.5, mip: 2 };
  const stacks = (label: string, list: Stack[], layers: number, size: [number, number], srgb: boolean) =>
    loadStacks(eng.device, list, { base: '/trees/', rank: 2, label, format: 'bc7', srgb, size, layers, finer });
  const [color, light, detail, survey, ...meshes] = await Promise.all([
    stacks('tree pictures', im.color, im.layers, [im.width, im.height], true),
    stacks('tree light', im.light, im.layers, [im.width, im.height], false),
    stacks('needles and bark', tiles.pictures, tiles.layers, [tiles.size, tiles.size], false),
    loadPacked('trees', 'trees.bin.gz', { shared: true, rank: 2 }),
    ...FIRST.map(level),
  ]);
  const S = GPUBufferUsage.STORAGE, levels = files.map(() => false);
  const last = files.length - 1, near = m.variants.filter((v) => v.levels.includes(last)).length;
  const verts = eng.buffer('tree meshes', (firstVertex[last] + near * trianglesPerLevel[last] * 3) * stride, S);
  FIRST.forEach((l, i) => { eng.queue.writeBuffer(verts, firstVertex[l] * stride, meshes[i]); levels[l] = true; });
  for (const l of LATER) later(`tree meshes ${l}`, async () => { await uploadSlowly(eng, verts, firstVertex[l] * stride, await level(l)); levels[l] = true; });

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

  return {
    manifest: m, count: survey.count, cellCount: survey.cells.length / 8, survey, levels, verts,
    variants: eng.buffer('tree shapes', vf, S), trees: eng.buffer('trees', survey.count * 16, S), cells: eng.buffer('tree cells', survey.cells, S),
    color, light, detail, finer,
  };
}
