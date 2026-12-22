// BASELINE terrain so other modules have ground to look at. The terrain owner replaces this file.
import { GBUFFER_FORMATS, OPAQUE_DEPTH, boxVisible, type Engine, type FrameInfo, type Module } from '/src/engine/engine.ts';

const GRID = 32;
const MAX_NODES = 8192;

export default function createTerrain(): Module {
  let pipeline: GPURenderPipeline;
  let vb: GPUBuffer, ib: GPUBuffer, nodeBuf: GPUBuffer, bind: GPUBindGroup;
  let indexCount = 0;
  let count = 0;
  const nodes = new Float32Array(MAX_NODES * 4);

  const visit = (eng: Engine, f: FrameInfo, x: number, z: number, size: number) => {
    const cx = x + size / 2 - f.view.pos[0];
    const cz = z + size / 2 - f.view.pos[2];
    const y0 = 500 - f.view.pos[1];
    const y1 = 4300 - f.view.pos[1];
    if (!boxVisible(f.view.planes, [cx - size / 2, y0, cz - size / 2], [cx + size / 2, y1, cz + size / 2])) return;
    const agl = f.view.pos[1] - eng.world.heightAt(x + size / 2, z + size / 2);
    const d = Math.hypot(Math.max(Math.abs(cx) - size / 2, 0), Math.max(Math.abs(cz) - size / 2, 0), size > 256 ? 0 : agl);
    if (size > 16 && d < size * 2.2) {
      const h = size / 2;
      visit(eng, f, x, z, h); visit(eng, f, x + h, z, h); visit(eng, f, x, z + h, h); visit(eng, f, x + h, z + h, h);
    } else if (count < MAX_NODES) {
      nodes.set([x - f.view.pos[0], z - f.view.pos[2], size, 0], count++ * 4);
    }
  };

  return {
    name: 'terrain',
    async init(eng) {
      const layout = eng.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }] });
      const module = eng.shader('render/terrain/terrain.wgsl', { GRID });
      pipeline = await eng.device.createRenderPipelineAsync({
        label: 'terrain', layout: eng.pipelineLayout(eng.layouts.frame, eng.device.createBindGroupLayout({ entries: [] }), layout),
        vertex: { module, buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }] },
        fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
      });
      const n = GRID + 3;
      const verts = new Float32Array(n * n * 2);
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) verts.set([i - 1, j - 1], (j * n + i) * 2);
      const idx: number[] = [];
      for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) { const a = j * n + i; idx.push(a, a + n, a + 1, a + 1, a + n, a + n + 1); }
      vb = eng.buffer('terrain grid', verts, GPUBufferUsage.VERTEX);
      ib = eng.buffer('terrain index', new Uint32Array(idx), GPUBufferUsage.INDEX);
      indexCount = idx.length;
      nodeBuf = eng.buffer('terrain nodes', nodes.byteLength, GPUBufferUsage.STORAGE);
      bind = eng.device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: nodeBuf } }] });
    },
    update(eng, f) {
      count = 0;
      for (let z = -8192; z < 8192; z += 2048) for (let x = -8192; x < 8192; x += 2048) visit(eng, f, x, z, 2048);
      eng.queue.writeBuffer(nodeBuf, 0, nodes, 0, count * 4);
    },
    gbuffer(eng, f, pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(2, bind);
      pass.setVertexBuffer(0, vb);
      pass.setIndexBuffer(ib, 'uint32');
      pass.drawIndexed(indexCount, count);
    },
  };
}
