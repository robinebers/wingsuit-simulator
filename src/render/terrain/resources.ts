/** Everything the terrain derives from the world rasters once at load: normal maps and bounds for culling. */
import type { Engine } from '../../engine/engine';
import { finerSampler, generateMips } from '../../engine/assets';
import { reducer } from '../../engine/assets/mips';
import { LEVELS } from '../../engine/world';
import { loadCliffs, type Cliffs } from './cliffs';
import { loadMaterials, materialPipelines } from './materials';

/** Lowest and highest elevation per 8x8 samples and all coarser powers of two, in metres. */
export interface Bounds {
  /** Metres per entry of the finest map. */
  cell: number;
  /** Per map: entries per side and interleaved lo, hi. */
  maps: { n: number; v: Float32Array }[];
}

export interface Resources {
  layout: GPUBindGroupLayout;
  bind: GPUBindGroup;
  bounds: (Bounds | null)[];
  cliffs: Cliffs;
}

const COMPUTE = GPUShaderStage.COMPUTE;
const mipCount = (n: number) => Math.floor(Math.log2(n)) + 1;

/** Everything createResources() computes with. */
export async function resourcePipelines(eng: Engine) {
  const { device } = eng;
  const pipe = (file: string, flag: string, entryPoint: string) =>
    device.createComputePipelineAsync({ label: `terrain ${entryPoint}`, layout: 'auto', compute: { module: eng.shader(`render/terrain/${file}.wgsl`, { [flag]: true }), entryPoint } });
  const [bounds, normals, guide, tint, cover] = await Promise.all([
    pipe('derive', 'BOUNDS', 'boundsMain'), pipe('derive', 'NORMALS', 'normalsMain'), pipe('guide', 'GUIDE', 'guideMain'), pipe('guide', 'TINT', 'tintMain'), pipe('cover', 'COVER', 'coverMain'),
    materialPipelines(device), ...(['rgba8unorm', 'rgba16float'] as const).map((format) => reducer(device, 'average', format)),
  ]);
  return { bounds, normals, guide, tint, cover };
}
type Pipelines = Awaited<ReturnType<typeof resourcePipelines>>;

/** The bindings of resources.wgsl, in its order. */
export function resourceLayout(device: GPUDevice): GPUBindGroupLayout {
  const texture = (o: GPUTextureBindingLayout = {}): Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'> => ({ texture: o });
  const flat = (n: number) => Array.from({ length: n }, () => texture());
  const entries = [
    ...flat(8), texture({ viewDimension: '3d' }), texture({ viewDimension: '2d-array' }), texture({ viewDimension: '2d-array' }), ...flat(2), { buffer: {} }, { sampler: {} },
    ...flat(4), texture({ sampleType: 'unfilterable-float' }), texture({ viewDimension: '3d' }), texture(), { sampler: {} },
  ];
  const visibility = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | COMPUTE;
  return device.createBindGroupLayout({ label: 'terrain textures', entries: entries.map((e, binding) => ({ binding, visibility, ...e })) });
}

export async function createResources(eng: Engine, layout: GPUBindGroupLayout, compiled: Promise<Pipelines>): Promise<Resources> {
  const { device } = eng;
  const derived = eng.loaded.then(() => Promise.all([createNormals(eng, compiled), createGuides(eng, compiled), createCovers(eng, compiled)]));
  const [materials, cliffs, [{ normals, bounds }, guides, covers]] = await Promise.all([loadMaterials(eng), loadCliffs(eng), derived]);

  const { relief } = materials;
  const repeat = (mip: number) => finerSampler(device, mip, { addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 4 });
  const flat = (list: GPUTexture[]) => list.map((t) => t.createView());
  const views: GPUBindingResource[] = [
    ...flat([...normals, ...guides.map((g) => g.guide), ...guides.map((g) => g.tint), createNoise(eng)]),
    materials.detail.createView({ dimension: '2d-array' }), materials.surface.createView({ dimension: '2d-array' }), ...flat([materials.macroHeight, materials.macroSurface]),
    { buffer: materials.table }, repeat(0),
    ...flat([...covers, cliffs.table, cliffs.bricks, cliffs.mask]),
  ];
  const group = (mip: number) => device.createBindGroup({ label: 'terrain textures', layout, entries: [...views, repeat(mip)].map((resource, binding) => ({ binding, resource })) });
  const resources = { layout, bind: group(relief.mip), bounds, cliffs };
  relief.onFiner = (mip) => { resources.bind = group(mip); };
  return resources;
}

/** Runs derive.wgsl for all levels: their normal maps, and how high they are where. */
async function createNormals(eng: Engine, compiled: Promise<Pipelines>): Promise<{ normals: GPUTexture[]; bounds: (Bounds | null)[] }> {
  const { device } = eng;
  const pipes = await compiled;
  const enc = device.createCommandEncoder({ label: 'terrain derive' });
  const pass = (p: GPUComputePipeline, params: number[], src: GPUTextureView, out: GPUBuffer, x: number, y: number) => {
    const u = new ArrayBuffer(24);
    new Uint32Array(u).set(params.slice(0, 4));
    new Float32Array(u).set(params.slice(4), 4);
    const cp = enc.beginComputePass();
    cp.setPipeline(p);
    cp.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: eng.buffer('terrain derive', new Uint32Array(u), GPUBufferUsage.UNIFORM) } },
      { binding: 1, resource: src }, { binding: 2, resource: { buffer: out } },
    ] }));
    cp.dispatchWorkgroups(x, y);
    cp.end();
  };
  const mipView = (t: GPUTexture, baseMipLevel: number) => t.createView({ baseMipLevel, mipLevelCount: 1 });

  const temporary: GPUBuffer[] = [];
  const readbacks: Promise<Bounds>[] = [];
  const afterSubmit: (() => void)[] = [];
  const normalMaps: GPUTexture[] = [];
  const bounds: (Bounds | null)[] = [null, null, null, null];

  LEVELS.forEach((level, l) => {
    const h = eng.world.height[l];
    const raster = eng.world.rasters[l];
    const n = h.width;
    if (!raster) {
      const flat = device.createTexture({ label: `terrain normals ${level.name} none`, size: [4, 4], format: 'bc5-rg-snorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      device.queue.writeTexture({ texture: flat }, new Uint8Array(16), { bytesPerRow: 16 }, [4, 4]);
      normalMaps.push(flat);
      return;
    }

    const cells = n / 8;
    const out = device.createBuffer({ label: 'terrain bounds', size: cells * cells * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ label: 'terrain bounds read', size: out.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    pass(pipes.bounds, [cells, cells, cells, 0, 0, 0], mipView(h, 0), out, Math.ceil(cells / 8), Math.ceil(cells / 8));
    enc.copyBufferToBuffer(out, 0, read, 0, out.size);
    temporary.push(out);
    afterSubmit.push(() => {
      readbacks.push(read.mapAsync(GPUMapMode.READ).then(() => {
        const b = buildBounds(new Uint32Array(read.getMappedRange()), cells, (level.size / n) * 8, raster.min, (raster.max - raster.min) / 65535);
        read.destroy();
        bounds[l] = b;
        return b;
      }));
    });

    // Normal maps are block compressed: 1 byte per sample instead of 2 or 4, and finer than 8 bits on smooth snow.
    const count = Math.min(h.mipLevelCount, mipCount(n) - 2);
    const map = device.createTexture({ label: `terrain normals ${level.name}`, size: [n, n], format: 'bc5-rg-snorm', mipLevelCount: count, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    for (let m = 0; m < count; m++) {
      const blocks = (n >> m) / 4;
      const stride = Math.ceil(blocks / 16) * 16;
      const buf = device.createBuffer({ label: 'terrain normal blocks', size: stride * blocks * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      pass(pipes.normals, [blocks, blocks, stride, 0, raster.max - raster.min, level.size / (n >> m)], mipView(h, m), buf, Math.ceil(blocks / 8), Math.ceil(blocks / 8));
      enc.copyBufferToTexture({ buffer: buf, bytesPerRow: stride * 16 }, { texture: map, mipLevel: m }, [n >> m, n >> m]);
      temporary.push(buf);
    }
    normalMaps.push(map);
  });
  device.queue.submit([enc.finish()]);
  for (const f of afterSubmit) f();
  await Promise.all(readbacks);
  for (const b of temporary) b.destroy();
  return { normals: normalMaps, bounds };
}

function buildBounds(packed: Uint32Array, n: number, cell: number, min: number, scale: number): Bounds {
  let v = new Float32Array(n * n * 2);
  for (let i = 0; i < packed.length; i++) {
    v[i * 2] = min + (packed[i] & 0xffff) * scale;
    v[i * 2 + 1] = min + (packed[i] >>> 16) * scale;
  }
  const maps = [{ n, v }];
  while (n > 1) {
    const h = n >> 1;
    const w = new Float32Array(h * h * 2);
    for (let j = 0; j < h; j++)
      for (let i = 0; i < h; i++) {
        const a = (j * 2 * n + i * 2) * 2;
        const b = a + n * 2;
        const o = (j * h + i) * 2;
        w[o] = Math.min(v[a], v[a + 2], v[b], v[b + 2]);
        w[o + 1] = Math.max(v[a + 1], v[a + 3], v[b + 1], v[b + 3]);
      }
    maps.push({ n: h, v: w });
    n = h;
    v = w;
  }
  return { cell, maps };
}

/** Runs guide.wgsl for the two inner levels. */
async function createGuides(eng: Engine, compiled: Promise<Pipelines>): Promise<{ guide: GPUTexture; tint: GPUTexture }[]> {
  const { device, world } = eng;
  const { guide: guidePipe, tint: tintPipe } = await compiled;
  const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
  const make = (label: string, n: number, format: GPUTextureFormat) => device.createTexture({ label: `terrain ${label}`, size: [n, n], format, mipLevelCount: mipCount(n), usage });
  const linear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
  const top = (t: GPUTexture) => t.createView({ baseMipLevel: 0, mipLevelCount: 1 });
  const enc = device.createCommandEncoder({ label: 'terrain guides' });
  const run = (p: GPUComputePipeline, resources: Record<number, GPUBindingResource>, n: number) => {
    const cp = enc.beginComputePass();
    cp.setPipeline(p);
    cp.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })) }));
    cp.dispatchWorkgroups(Math.ceil(n / 8), Math.ceil(n / 8));
    cp.end();
  };
  const temporary: GPUTexture[] = [];
  const maps = [0, 1].map((l) => {
    const raster = world.rasters[l];
    const n = raster ? 2048 : 8;
    const guide = make(`guide ${l}`, n, 'rgba8unorm');
    const tint = make(`tint ${l}`, n / 2, 'rgba16float');
    if (raster) {
      const weighted = eng.texture('terrain rock colour', [n, n], 'rgba16float', usage);
      temporary.push(weighted);
      const params = eng.buffer('terrain guide', new Float32Array([LEVELS[l].x0, LEVELS[l].z0, LEVELS[l].size, raster.max - raster.min, LEVELS[1].x0, LEVELS[1].z0, LEVELS[1].size, 0]), GPUBufferUsage.UNIFORM);
      run(guidePipe, { 0: { buffer: params }, 1: world.height[l].createView(), 2: world.color[1].createView(), 3: world.surf[l].createView(), 4: linear, 5: top(guide), 6: weighted.createView() }, n);
      run(tintPipe, { 5: weighted.createView(), 6: top(tint) }, n / 2);
    }
    return { guide, tint };
  });
  device.queue.submit([enc.finish()]);
  for (const t of temporary) t.destroy();
  await Promise.all(maps.flatMap((m) => [m.guide, m.tint]).map((t) => generateMips(device, t, { filter: 'average' })));
  return maps;
}

/** Runs cover.wgsl for all levels. */
async function createCovers(eng: Engine, compiled: Promise<Pipelines>): Promise<GPUTexture[]> {
  const { device, world } = eng;
  const { cover: pipeline } = await compiled;
  const enc = device.createCommandEncoder({ label: 'terrain cover' });
  const covers = LEVELS.map((level, l) => {
    const classes = world.surf[l];
    const n = classes.width > 1 ? 2048 : 4;
    const t = device.createTexture({ label: `terrain cover ${level.name}`, size: [n, n], format: 'rgba8unorm', mipLevelCount: mipCount(n), usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    if (classes.width > 1) {
      const cp = enc.beginComputePass();
      cp.setPipeline(pipeline);
      cp.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 1, resource: classes.createView() }, { binding: 2, resource: t.createView({ baseMipLevel: 0, mipLevelCount: 1 }) }] }));
      cp.dispatchWorkgroups(n / 8, n / 8);
      cp.end();
    }
    return t;
  });
  device.queue.submit([enc.finish()]);
  await Promise.all(covers.map((t) => generateMips(device, t, { filter: 'average' })));
  return covers;
}

/**
 * 64³ smooth noise in four channels, 8 lattice cells per side. The curve between the lattice points is in the texels: the filter
 * hardware only has 256 steps between two of them, which would show as fine cuts in everything that is shifted by noise.
 */
function createNoise(eng: Engine): GPUTexture {
  const n = 64;
  const cells = 8;
  const lattice = new Float32Array(cells ** 3 * 4);
  let s = 9176;
  for (let i = 0; i < lattice.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    lattice[i] = ((s ^ (s >>> 15)) >>> 8 & 0xffff) / 65535;
  }
  const at = (x: number, y: number, z: number, c: number) => lattice[(((z % cells) * cells + (y % cells)) * cells + (x % cells)) * 4 + c];
  const curve = Array.from({ length: n / cells }, (_, i) => { const t = (i * cells) / n; return t * t * t * (t * (t * 6 - 15) + 10); });
  const data = new Uint8Array(n ** 3 * 4);
  const step = n / cells;
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const [X, Y, Z] = [Math.floor(x / step), Math.floor(y / step), Math.floor(z / step)];
    const [u, v, w] = [curve[x % step], curve[y % step], curve[z % step]];
    for (let c = 0; c < 4; c++) {
      const row = (j: number, k: number) => at(X, Y + j, Z + k, c) * (1 - u) + at(X + 1, Y + j, Z + k, c) * u;
      const value = (row(0, 0) * (1 - v) + row(1, 0) * v) * (1 - w) + (row(0, 1) * (1 - v) + row(1, 1) * v) * w;
      data[((z * n + y) * n + x) * 4 + c] = Math.round(value * 255);
    }
  }
  const t = eng.device.createTexture({ label: 'terrain noise', size: [n, n, n], dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  eng.queue.writeTexture({ texture: t }, data, { bytesPerRow: n * 4, rowsPerImage: n }, [n, n, n]);
  return t;
}
