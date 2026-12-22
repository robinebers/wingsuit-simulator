/** Files, static GPU buffers and textures of the trees. Formats: docs/assets/trees.md. */
import { later, loadGzip, loadJSON, loadPacked, uploadSlowly } from '../../engine/assets';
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
  impostor: { file: string; bytes: number; width: number; height: number; layers: number; mips: number; formats: GPUTextureFormat[] };
  detail: { file: string; size: number; layers: number; mips: number; format: GPUTextureFormat };
  variants: ShapeInfo[];
}

const VARIANT_WORDS = 72;
/** Switch distances relative to a conifer of the same height: 0-1, 1-2, 2-impostor. Broad crowns are blunt shapes that show facets early. */
const REACH: Record<number, number[]> = { 0: [1, 1, 1], 1: [1, 1, 1], 2: [1.5, 1.6, 0.6], 3: [1.4, 1.4, 0.9] };

/** Uploads block compressed mips that lie one after the other: all layers of mip 0, then all of mip 1 and so on. */
function blockTexture(eng: Engine, label: string, format: GPUTextureFormat, w: number, h: number, layers: number, mips: number, data: Uint8Array<ArrayBuffer>, offset: number) {
  const t = eng.device.createTexture({ label, format, size: [w, h, layers], mipLevelCount: mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  for (let m = 0; m < mips; m++) {
    const bw = Math.ceil((w >> m) / 4);
    const bh = Math.ceil((h >> m) / 4);
    const bytes = bw * bh * 16 * layers;
    eng.queue.writeTexture({ texture: t, mipLevel: m }, data.subarray(offset, offset + bytes), { bytesPerRow: bw * 16, rowsPerImage: bh }, [bw * 4, bh * 4, layers]);
    offset += bytes;
  }
  return { texture: t, offset };
}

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
}

let manifest: Promise<Manifest> | undefined;
/** Loads once, however often it is asked for. */
export const loadManifest = () => (manifest ??= loadJSON<Manifest>('/trees/trees.json'));

export async function loadTrees(eng: Engine): Promise<TreeData> {
  const m = await loadManifest(), { files, firstVertex, trianglesPerLevel, stride } = m.vertex;
  const level = (l: number) => loadPacked('crowns', `/trees/${files[l]}`);
  const [imp, det, survey, ...meshes] = await Promise.all([
    loadGzip(`/trees/${m.impostor.file}`, { size: m.impostor.bytes }),
    loadGzip(`/trees/${m.detail.file}`),
    loadPacked('trees', 'trees.bin.gz', { shared: true }),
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

  const im = m.impostor;
  const color = blockTexture(eng, 'tree pictures', im.formats[0], im.width, im.height, im.layers, im.mips, imp, 0);
  const light = blockTexture(eng, 'tree light', im.formats[1], im.width, im.height, im.layers, im.mips, imp, color.offset);
  const detail = blockTexture(eng, 'needles and bark', m.detail.format, m.detail.size, m.detail.size, m.detail.layers, m.detail.mips, det, 0);
  return {
    manifest: m, count: survey.count, cellCount: survey.cells.length / 8, survey, levels, verts,
    variants: eng.buffer('tree shapes', vf, S), trees: eng.buffer('trees', survey.count * 16, S), cells: eng.buffer('tree cells', survey.cells, S),
    color: color.texture, light: light.texture, detail: detail.texture,
  };
}
