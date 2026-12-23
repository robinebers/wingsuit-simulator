/** The detail materials of public/materials (see docs/assets/materials.md): two texture arrays, the wall relief and a table. */
import { type FinerSet, generateMips, loadJSON, loadLayerArray, loadTexture } from '../../engine/assets';
import { inTurn, mipCount } from '../../engine/assets/gpu';
import { reducer } from '../../engine/assets/mips';
import { pool } from '../../engine/assets/pool';
import { fileUrl } from '../../engine/assets/tiles';
import type { Engine } from '../../engine/engine';

interface Layer { detailHeight: string; normalRoughAo: string; size_m: number; meanAlbedo: number[]; heightRange_m: number; heightMid: number }
interface Manifest {
  layers: Layer[];
  macro: { height: string; normalAo: string; size_m: number; heightRange_m: number; heightMid: number };
}

export interface Materials {
  detail: GPUTexture;
  surface: GPUTexture;
  macroHeight: GPUTexture;
  macroSurface: GPUTexture;
  /** The full image of macroSurface, which may still be on its way. */
  relief: FinerSet;
  /** MaterialTable in resources.wgsl. */
  table: GPUBuffer;
}

/** Layers in the order in which a flight meets them: snow, gneiss and limestone at the exits, then the ledges, scree and ice below, then the valley. */
const NEAR = [4, 2, 0, 1, 11, 3, 5, 6, 7, 8, 9, 10];

export async function loadMaterials(eng: Engine): Promise<Materials> {
  const base = '/materials/';
  const { layers, macro } = await loadJSON<Manifest>('materials.json', { base });
  // The mesh reads heights of the scans from mip 3 on and normals of the relief from mip 1 on (rock.wgsl), and it is made only once.
  const scans = layers.map((_, i): FinerSet => ({ order: 10 + NEAR.indexOf(i), mip: 3 }));
  const relief: FinerSet = { order: 1, mip: 1 };
  const [detail, surface, macroSurface, macroHeight] = await Promise.all([
    loadLayerArray(eng.device, layers.map((l) => l.detailHeight), { kind: 'detail-height', base, label: 'terrain detail', finer: scans }),
    loadLayerArray(eng.device, layers.map((l) => l.normalRoughAo), { kind: 'normal-rough-ao', base, label: 'terrain surface', finer: scans }),
    loadTexture(eng.device, macro.normalAo, { base, srgb: false, compress: 'bc7', wrap: true, label: 'terrain wall normal', size: [2048, 2048], finer: relief }),
    loadMacroHeight(eng, macro.height, base),
  ]);
  const table = new Float32Array(13 * 8);
  const finest = (mip: number) => (mip ? mip + 0.1 : 0); // hardware rounds
  layers.forEach((l, i) => {
    table.set([l.size_m, l.heightRange_m, l.heightMid, finest(scans[i].mip)], i * 4);
    table.set(l.meanAlbedo, 52 + i * 4);
  });
  table.set([macro.size_m, macro.heightRange_m / HEIGHT_STEPS, macro.heightMid * HEIGHT_STEPS, 0], 12 * 4);
  const buffer = eng.buffer('terrain materials', table, GPUBufferUsage.UNIFORM);
  scans.forEach((s, i) => { s.onFiner = (mip) => eng.queue.writeBuffer(buffer, i * 16 + 12, new Float32Array([finest(mip)])); });
  return { detail, surface, macroHeight, macroSurface, relief, table: buffer };
}

/** Made once per device, however often they are asked for. */
export const materialPipelines = (device: GPUDevice) => reducer(device, 'average', 'r16float');

/** Whole numbers up to 2047, which half floats hold exactly. */
const HEIGHT_STEPS = 2047;
async function loadMacroHeight({ device }: Engine, file: string, base: string): Promise<GPUTexture> {
  const size = 2048;
  const { data } = await pool.run<'height'>({ kind: 'height', url: fileUrl(file, base), samples: size });
  const texture = device.createTexture({
    label: 'terrain wall height', size: [size, size], format: 'r16float', mipLevelCount: mipCount(size, size),
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
  });
  toHalves(data);
  await inTurn(device, () => device.queue.writeTexture({ texture }, data, { bytesPerRow: size * 2 }, [size, size]));
  await generateMips(device, texture, { filter: 'average', wrap: true });
  return texture;
}

/** Turns whole numbers into half floats. */
function toHalves(data: Uint16Array<ArrayBuffer>) {
  const table = new Uint16Array(HEIGHT_STEPS + 1);
  for (let i = 1; i <= HEIGHT_STEPS; i++) {
    const e = 31 - Math.clz32(i);
    table[i] = ((e + 15) << 10) | ((i << (10 - e)) & 1023);
  }
  for (let i = 0; i < data.length; i++) data[i] = table[data[i]];
}
