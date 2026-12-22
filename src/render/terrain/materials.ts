/** The detail materials of public/materials (see docs/assets/materials.md): two texture arrays, the wall relief and a table. */
import { generateMips, loadJSON, loadLayerArray, loadTexture } from '../../engine/assets';
import { fillPipeline } from '../../engine/assets/gpu';
import { reducer } from '../../engine/assets/mips';
import type { Engine } from '../../engine/engine';

interface Layer { detailHeight: string; normalRoughAo: string; bytes: number[]; size_m: number; meanAlbedo: number[]; heightRange_m: number; heightMid: number }
interface Manifest {
  layers: Layer[];
  macro: { height: string; normalAo: string; size_m: number; heightRange_m: number; heightMid: number };
}

export interface Materials {
  detail: GPUTexture;
  surface: GPUTexture;
  macroHeight: GPUTexture;
  macroSurface: GPUTexture;
  /** MaterialTable in resources.wgsl. */
  table: GPUBuffer;
}

export async function loadMaterials(eng: Engine): Promise<Materials> {
  const base = '/materials/';
  const { layers, macro } = await loadJSON<Manifest>('materials.json', { base });
  const [detail, surface, macroSurface, macroHeight] = await Promise.all([
    loadLayerArray(eng.device, layers.map((l) => l.detailHeight), { kind: 'detail-height', base, label: 'terrain detail', bytes: layers.map((l) => l.bytes[0]) }),
    loadLayerArray(eng.device, layers.map((l) => l.normalRoughAo), { kind: 'normal-rough-ao', base, label: 'terrain surface', bytes: layers.map((l) => l.bytes[1]) }),
    loadTexture(eng.device, macro.normalAo, { base, srgb: false, compress: 'bc7', wrap: true, label: 'terrain wall normal' }),
    loadMacroHeight(eng, macro.height, base),
  ]);
  const table = new Float32Array(13 * 8);
  layers.forEach((l, i) => {
    table.set([l.size_m, l.heightRange_m, l.heightMid, 0], i * 4);
    table.set(l.meanAlbedo, 52 + i * 4);
  });
  table.set([macro.size_m, macro.heightRange_m, macro.heightMid, 0], 12 * 4);
  return { detail, surface, macroHeight, macroSurface, table: eng.buffer('terrain materials', table, GPUBufferUsage.UNIFORM) };
}

const JOIN = /* wgsl */ `
  @group(0) @binding(0) var src: texture_2d<f32>;
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0); }
  @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let t = textureLoad(src, vec2u(p.xy), 0);
    return vec4f((t.r * 256.0 + t.g) * 255.0 / 65535.0);
  }`;
/** Made once per device, however often they are asked for. */
export const materialPipelines = (device: GPUDevice) =>
  Promise.all([fillPipeline(device, 'terrain wall height', JOIN, 'fs', ['r16float']), reducer(device, 'average', 'r16float')]);

/** The height arrives as two 8-bit channels. Filtering needs them joined first. */
async function loadMacroHeight(eng: Engine, file: string, base: string): Promise<GPUTexture> {
  const { device } = eng;
  const packed = await loadTexture(device, file, { base, srgb: false, mips: false, label: 'terrain wall height packed' });
  const n = packed.width;
  const out = device.createTexture({
    label: 'terrain wall height', size: [n, n], format: 'r16float', mipLevelCount: Math.log2(n) + 1,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const [pipeline] = await materialPipelines(device);
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: out.createView({ baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: packed.createView() }] }));
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  await generateMips(device, out, { filter: 'average', wrap: true });
  packed.destroy();
  return out;
}
