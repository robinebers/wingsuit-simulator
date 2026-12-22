import { fillPipeline, mipSize, uniformBuffer } from './gpu';
import code from './mips.wgsl?raw';

/** `sharp` is a Lanczos kernel over 8 x 8 texels, `average` the plain mean (heights, data that must not overshoot). */
export type MipFilter = 'sharp' | 'average';

export interface Reduction {
  source: GPUTextureView;
  target: GPUTextureView;
  /** Source region in texels: x, y, width, height. The kernel never reads outside of it. */
  from: [number, number, number, number];
  /** Output region in texels. */
  to: [number, number, number, number];
  /** Source texel (fractional) that the corner of the output region lies on. Default is the corner of `from`. */
  offset?: [number, number];
  /** Source texels per output texel. Default is the ratio of the two regions. */
  scale?: [number, number];
  wrap?: boolean;
  /**
   * For colour that is stored sRGB encoded in a format without hardware conversion, so that it is averaged in linear light: what the
   * source view gives, linear light or the encoded values.
   */
  colour?: 'linear' | 'encoded';
  /** Only this part of the output region: first row and number of rows. */
  rows?: [number, number];
}

/** Made once per target format. */
export const reducer = (device: GPUDevice, filter: MipFilter, format: GPUTextureFormat) =>
  fillPipeline(device, 'mips', code, filter, [format]);

/** Records one reduction. Returned buffers can be destroyed after the submit. */
export function reduce(device: GPUDevice, encoder: GPUCommandEncoder, pipeline: GPURenderPipeline, r: Reduction, keep = false): GPUBuffer {
  const f32 = new Float32Array([
    ...(r.offset ?? [r.from[0], r.from[1]]), ...(r.scale ?? [r.from[2] / r.to[2], r.from[3] / r.to[3]]),
    r.to[0], r.to[1], r.wrap ? 1 : 0, r.colour ? (r.colour === 'linear' ? 1 : 2) : 0,
    r.from[0], r.from[1], r.from[0] + r.from[2] - 1, r.from[1] + r.from[3] - 1,
  ]);
  const uniform = uniformBuffer(device, 'mips', new Int32Array(f32.buffer));
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: r.target, loadOp: keep ? 'load' : 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: r.source }, { binding: 1, resource: { buffer: uniform } }],
  }));
  const [x, y, w, h] = r.to;
  const [first, rows] = r.rows ?? [0, h];
  pass.setScissorRect(x, y + first, w, rows);
  pass.draw(3);
  pass.end();
  return uniform;
}

/**
 * Fills mips 1.. of every layer from mip 0. Works for every renderable float or normalised format, filterable or not:
 * r8unorm, rgba8unorm(-srgb), bgra8unorm, rgb10a2unorm, r16unorm, rgba16float, r32float and so on. -srgb formats are
 * averaged in linear light by the hardware. The texture needs TEXTURE_BINDING and RENDER_ATTACHMENT usage.
 */
export async function generateMips(device: GPUDevice, texture: GPUTexture, o: { filter?: MipFilter; wrap?: boolean } = {}): Promise<void> {
  if (/uint|sint|depth|stencil|^bc|^astc|^etc|^eac/.test(texture.format)) throw new Error(`Cannot average the mips of a ${texture.format} texture.`);
  if (texture.dimension !== '2d') throw new Error('generateMips works on 2d textures and arrays of them.');
  if (texture.mipLevelCount < 2) return;
  const pipeline = await reducer(device, o.filter ?? 'sharp', texture.format);
  const encoder = device.createCommandEncoder({ label: 'mips' });
  const used: GPUBuffer[] = [];
  const view = (mip: number, layer: number) => texture.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
  for (let layer = 0; layer < texture.depthOrArrayLayers; layer++) {
    for (let mip = 1; mip < texture.mipLevelCount; mip++) {
      used.push(reduce(device, encoder, pipeline, {
        source: view(mip - 1, layer), target: view(mip, layer), wrap: o.wrap,
        from: [0, 0, mipSize(texture.width, mip - 1), mipSize(texture.height, mip - 1)],
        to: [0, 0, mipSize(texture.width, mip), mipSize(texture.height, mip)],
      }));
    }
  }
  device.queue.submit([encoder.finish()]);
  for (const b of used) b.destroy();
}
