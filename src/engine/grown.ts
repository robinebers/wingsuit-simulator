import type { Engine } from './engine';

/**
 * Textures that a shader makes once at start, with all their mips. The shader includes shaders/grown.wgsl and writes to a buffer, which is
 * then copied: storage textures would cost Safari a third of a second of compile time per pipeline.
 */
export interface Grower { grow: GPUComputePipeline; shrink: GPUComputePipeline }

export async function growerPipelines(eng: Engine, path: string): Promise<Grower> {
  const d = eng.device, C = GPUShaderStage.COMPUTE;
  const layout = eng.pipelineLayout(d.createBindGroupLayout({
    entries: [{ binding: 0, visibility: C, buffer: { type: 'storage' } }, { binding: 1, visibility: C, buffer: { hasDynamicOffset: true } }],
  }));
  const make = (file: string, entryPoint: string) =>
    d.createComputePipelineAsync({ label: `${path} ${entryPoint}`, layout, compute: { module: eng.shader(file), entryPoint } });
  const [grow, shrink] = await Promise.all([make(path, 'grow'), make('shaders/grown.wgsl', 'shrink')]);
  return { grow, shrink };
}

/** `group` is the workgroup size of `grow`. Solid textures come in slices of one group, because all at once would hold up the frames for up to a second. */
export async function growTexture(eng: Engine, label: string, size: [number, number, number?], levels: number, group: [number, number, number], { grow, shrink }: Grower): Promise<GPUTexture> {
  const d = eng.device, solid = size.length === 3;
  const texture = eng.texture(label, size, 'rgba8unorm', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST, {
    mipLevelCount: levels, dimension: solid ? '3d' : '2d',
  });
  let end = 0;
  const list = Array.from({ length: levels }, (_, l) => {
    const s = [size[0], size[1], size[2] ?? 1].map((v) => Math.max(v >> l, 1));
    const row = Math.ceil(s[0] / 64) * 64, at = end;
    end += row * s[1] * s[2];
    return { s, row, at };
  });
  const texels = d.createBuffer({ label, size: end * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const info = new Uint32Array(levels * 64);
  list.forEach((to, l) => {
    const from = list[Math.max(l - 1, 0)];
    info.set([...to.s, to.row, ...from.s, from.row, to.at, from.at], l * 64);
  });
  const uniform = eng.buffer(label, info, GPUBufferUsage.UNIFORM);
  const bind = d.createBindGroup({ layout: grow.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: texels } }, { binding: 1, resource: { buffer: uniform, size: 48 } }] });
  const slices = Math.ceil(list[0].s[2] / group[2]);
  for (let z = 0; z < slices; z++) {
    d.queue.writeBuffer(uniform, 40, new Uint32Array([z * group[2]]));
    const e = d.createCommandEncoder({ label });
    const p = e.beginComputePass({ label });
    p.setPipeline(grow);
    p.setBindGroup(0, bind, [0]);
    p.dispatchWorkgroups(Math.ceil(size[0] / group[0]), Math.ceil(size[1] / group[1]));
    p.end();
    d.queue.submit([e.finish()]);
    if (solid) await d.queue.onSubmittedWorkDone();
  }
  const e = d.createCommandEncoder({ label });
  const p = e.beginComputePass({ label });
  p.setPipeline(shrink);
  list.forEach(({ s }, l) => {
    if (!l) return;
    p.setBindGroup(0, bind, [l * 256]);
    p.dispatchWorkgroups(...(s.map((n) => Math.ceil(n / 4)) as [number, number, number]));
  });
  p.end();
  list.forEach(({ s, row, at }, mipLevel) => e.copyBufferToTexture({ buffer: texels, offset: at * 4, bytesPerRow: row * 4, rowsPerImage: s[1] }, { texture, mipLevel }, s));
  d.queue.submit([e.finish()]);
  texels.destroy();
  uniform.destroy();
  return texture;
}
