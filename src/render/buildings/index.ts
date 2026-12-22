/**
 * Buildings, bridges, pylons, ropes and cable cars. One mesh in 256 m cells with a full and a distance index list, plus instanced boxes and
 * cylinders for balconies, beams, flowers and steelwork. Formats: docs/assets/vectors.md.
 */
import { finerSampler } from '../../engine/assets';
import { GBUFFER_FORMATS, OPAQUE_DEPTH, SHADOW_FORMAT, boxVisible, type Engine, type FrameInfo, type Module } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import { GROUPS, loadBuildings, type BuildingData } from './data';
import { Lines } from './lines';

const CURVE = 6.8306e-8;
/** Metres up to which the full mesh is drawn, and the reach of the three detail tiers. */
const NEAR = 750;
const REACH = [7500, 520, 190];
const CUBE = 36;
const CYLINDER = 108;

const params = new URLSearchParams(location.search);

/** Joins neighbouring ranges so that a village costs a handful of draws. */
class Runs {
  readonly first: number[] = [];
  readonly count: number[] = [];
  clear() { this.first.length = this.count.length = 0; }
  add(first: number, count: number) {
    if (!count) return;
    const k = this.first.length - 1;
    if (k >= 0 && this.first[k] + this.count[k] === first) this.count[k] += count;
    else { this.first.push(first); this.count.push(count); }
  }
}

export default function createBuildings(): Module {
  let data: BuildingData;
  let origins: Float32Array<ArrayBuffer>;
  let originBuf: GPUBuffer;
  let layout: GPUBindGroupLayout, depthLayout: GPUBindGroupLayout;
  let bind: GPUBindGroup;
  let shadowBind: GPUBindGroup;
  let house: GPURenderPipeline, box: GPURenderPipeline, cylinder: GPURenderPipeline;
  let houseDepth: GPURenderPipeline, boxDepth: GPURenderPipeline, cylinderDepth: GPURenderPipeline;
  const detail = Number(params.get('bdetail') ?? 1);
  const mesh = new Runs();
  const lines = new Lines();
  const groups = Array.from({ length: GROUPS }, () => new Runs());
  const lo: Vec3 = [0, 0, 0];
  const hi: Vec3 = [0, 0, 0];

  /** Fills the run lists with everything inside the frustum. `reach` scales the detail distances. */
  const cull = (planes: Float32Array, pos: Vec3, curved: boolean, reach: number, near: number) => {
    mesh.clear();
    for (const g of groups) g.clear();
    for (const c of data.cells) {
      for (let k = 0; k < 3; k++) { lo[k] = c.min[k] - pos[k]; hi[k] = c.max[k] - pos[k]; }
      const dx = Math.max(lo[0], 0, -hi[0]), dy = Math.max(lo[1], 0, -hi[1]), dz = Math.max(lo[2], 0, -hi[2]);
      if (curved) lo[1] -= (Math.max(-lo[0], hi[0]) ** 2 + Math.max(-lo[2], hi[2]) ** 2) * CURVE;
      if (!boxVisible(planes, lo, hi)) continue;
      const d = Math.hypot(dx, dy, dz);
      const r = d < near ? c.near : c.far;
      mesh.add(r[0], r[1]);
      for (let g = 0; g < data.groups; g++) if (c.boxes[g][1] && d < REACH[g >> 1] * reach) groups[g].add(c.boxes[g][0], c.boxes[g][1]);
    }
  };

  const drawMesh = (pass: GPURenderPassEncoder) => {
    pass.setIndexBuffer(data.indices, 'uint32');
    for (let i = 0; i < mesh.first.length; i++) pass.drawIndexed(mesh.count[i], 1, mesh.first[i]);
  };
  const drawBoxes = (pass: GPURenderPassEncoder, shape: 0 | 1, pipeline: GPURenderPipeline) => {
    pass.setPipeline(pipeline);
    pass.setVertexBuffer(0, data.boxes);
    for (let g = shape; g < GROUPS; g += 2) {
      const r = groups[g];
      for (let i = 0; i < r.first.length; i++) pass.draw(shape ? CYLINDER : CUBE, r.count[i], 0, r.first[i]);
    }
  };

  return {
    name: 'buildings',

    async pipelines(eng) {
      const { device } = eng;
      const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
      const read = { type: 'read-only-storage' } as const;
      layout = device.createBindGroupLayout({
        label: 'buildings', entries: [...[0, 1, 2].map((binding) => ({ binding, visibility: VF, buffer: read })), { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: {} }],
      });
      depthLayout = device.createBindGroupLayout({ label: 'buildings depth', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: read }] });
      const ropes = lines.pipelines(eng, layout);
      const none = device.createBindGroupLayout({ entries: [] });
      const color = eng.pipelineLayout(eng.layouts.frame, none, layout);
      const depth = eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, depthLayout);
      const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
      const targets = GBUFFER_FORMATS.map((format) => ({ format }));
      const one = (shaderLocation: number, format: GPUVertexFormat, arrayStride: number): GPUVertexBufferLayout => ({ arrayStride, attributes: [{ shaderLocation, offset: 0, format }] });
      const instance: GPUVertexBufferLayout = {
        arrayStride: 32, stepMode: 'instance',
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'uint16x4' },
          { shaderLocation: 2, offset: 20, format: 'snorm16x4' }, { shaderLocation: 3, offset: 28, format: 'uint16x2' },
        ],
      };
      const shadowDepth: GPUDepthStencilState = { ...OPAQUE_DEPTH, format: SHADOW_FORMAT, depthBias: -2, depthBiasSlopeScale: -2 };
      const houseModule = eng.shader('render/buildings/houses.wgsl');
      const boxModule = eng.shader('render/buildings/boxes.wgsl', { CYLINDER: false });
      const cylinderModule = eng.shader('render/buildings/boxes.wgsl', { CYLINDER: true });
      const depthModule = eng.shader('render/buildings/depth.wgsl');
      const forward = (label: string, module: GPUShaderModule, buffers: GPUVertexBufferLayout[]) => device.createRenderPipelineAsync({
        label, layout: color, vertex: { module, buffers }, fragment: { module, targets }, primitive, depthStencil: OPAQUE_DEPTH,
      });
      const shadow = (entryPoint: string, buffers: GPUVertexBufferLayout[]) => device.createRenderPipelineAsync({
        label: `buildings shadow ${entryPoint}`, layout: depth, vertex: { module: depthModule, entryPoint, buffers }, primitive, depthStencil: shadowDepth,
      });
      [house, box, cylinder, houseDepth, boxDepth, cylinderDepth] = await Promise.all([
        forward('buildings', houseModule, [one(0, 'float32x3', 12), one(1, 'snorm16x2', 4), one(2, 'sint16x2', 4), one(3, 'uint32', 4)]),
        forward('buildings boxes', boxModule, [instance]),
        forward('buildings cylinders', cylinderModule, [instance]),
        shadow('house', [one(0, 'float32x3', 12), one(1, 'uint32', 4)]),
        shadow('box', [instance]),
        shadow('cylinder', [instance]),
      ]);
      await ropes;
    },

    async init(eng) {
      const { device } = eng;
      data = await loadBuildings(eng);
      origins = new Float32Array(data.cells.length * 4);
      originBuf = eng.buffer('buildings origins', origins.byteLength, GPUBufferUsage.STORAGE);
      const group = (mip: number) => device.createBindGroup({
        label: 'buildings', layout,
        entries: [...[originBuf, data.faces, data.houses].map((buffer) => ({ buffer })), data.photo.createView(), finerSampler(device, mip, { maxAnisotropy: 8 })].map((resource, binding) => ({ binding, resource })),
      });
      bind = group(data.finer.mip);
      data.finer.onFiner = (mip) => { bind = group(mip); };
      shadowBind = device.createBindGroup({ label: 'buildings depth', layout: depthLayout, entries: [{ binding: 0, resource: { buffer: originBuf } }] });
      await lines.init(eng, bind);
    },

    update(eng: Engine, f: FrameInfo) {
      const [x, y, z] = f.view.pos;
      data.cells.forEach((c, i) => {
        origins[i * 4] = c.origin[0] - x;
        origins[i * 4 + 1] = c.origin[1] - y;
        origins[i * 4 + 2] = c.origin[2] - z;
      });
      eng.queue.writeBuffer(originBuf, 0, origins);
      lines.update(eng, f);
    },

    shadow(eng, f, pass, cascade) {
      const c = eng.cascades[cascade];
      // Balconies matter while a texel is finer than their rails, fine detail only in the closest cascade.
      const reach = c.texel < 0.12 ? 1 : c.texel < 0.4 ? 0.6 : 0.05;
      cull(c.planes, f.view.pos, false, reach * detail, c.texel < 0.4 ? NEAR : 0);
      pass.setBindGroup(2, shadowBind);
      pass.setPipeline(houseDepth);
      pass.setVertexBuffer(0, data.positions);
      pass.setVertexBuffer(1, data.ids);
      drawMesh(pass);
      drawBoxes(pass, 0, boxDepth);
      drawBoxes(pass, 1, cylinderDepth);
      lines.shadow(pass, c.texel);
    },

    gbuffer(_eng, f, pass) {
      cull(f.view.planes, f.view.pos, true, detail, NEAR * detail);
      pass.setBindGroup(2, bind);
      pass.setPipeline(house);
      pass.setVertexBuffer(0, data.positions);
      pass.setVertexBuffer(1, data.normals);
      pass.setVertexBuffer(2, data.uvs);
      pass.setVertexBuffer(3, data.ids);
      drawMesh(pass);
      drawBoxes(pass, 0, box);
      drawBoxes(pass, 1, cylinder);
      lines.gbuffer(pass, f);
      stats.meshDraws = mesh.first.length;
      stats.triangles = mesh.count.reduce((a, b) => a + b, 0) / 3;
      stats.boxes = groups.map((g) => g.count.reduce((a, b) => a + b, 0));
      stats.boxDraws = groups.reduce((a, g) => a + g.first.length, 0);
      stats.lines = lines.stats;
    },

    transparent(_eng, f, pass) {
      lines.transparent(pass, f);
    },
  };
}

/** Read by tools/tests/buildings. */
const stats: Record<string, unknown> = {};
(globalThis as Record<string, unknown>).__buildings = stats;
