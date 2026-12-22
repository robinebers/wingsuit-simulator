/** The ground: chunk selection, meshing and drawing. How it all fits together is described in docs/assets/terrain.md. */
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, SHADOW_FORMAT, type Engine, type FrameInfo, type Module } from '../../engine/engine';
import { LEVELS } from '../../engine/world';
import type { Vec3 } from '../../game/state';
import { clamp, quat } from '../../engine/math';
import { ALL_OCTANTS, ChunkTree, LEVEL_COUNT, State, inView, voxelSize, type Chunk, type Focus } from './lod';
import { Mesher, mesherPipelines, SLOTS, VERTEX_BYTES, type MesherPipelines } from './mesher';
import { createResources, resourceLayout, resourcePipelines, type Resources } from './resources';

const MAX_DRAWN = 8192;
/** Largest distance at which a voxel is drawn, in voxels. A voxel then covers 5 pixels at 1117 lines and 62 degrees. */
const DETAIL = 190;

const params = new URLSearchParams(location.search);
/** ?jobs=<n> meshes at most that many chunks per frame, to see what happens when it cannot keep up. */
const JOBS = Number(params.get('jobs') ?? Infinity);

/** The displaced ground for other shaders: include render/terrain/field.wgsl, bind this at group 3 and call fieldAt(). */
export interface TerrainModule extends Module {
  readonly ground: { bind: GPUBindGroup } | undefined;
  /** Set as soon as the pipelines are being made, long before `ground`. */
  readonly layout: GPUBindGroupLayout | undefined;
}

export default function createTerrain(): TerrainModule {
  let layout: GPUBindGroupLayout;
  let drawLayout: GPUBindGroupLayout;
  let derive: ReturnType<typeof resourcePipelines>;
  let meshing: Promise<MesherPipelines>;
  let res: Resources;
  let mesher: Mesher;
  let tree: ChunkTree;
  let pipeline: GPURenderPipeline;
  let shadowPipeline: GPURenderPipeline;
  let viewBuf: GPUBuffer;
  let instanceBuf: GPUBuffer;
  let bind: GPUBindGroup;
  /** Entries [first, end) of drawn and masks: the view, then one coarser cut of the ground per shadow cascade. */
  interface Cut { first: number; end: number }
  const main: Cut = { first: 0, end: 0 };
  const shadowCuts: Cut[] = Array.from({ length: CASCADES }, () => ({ first: 0, end: 0 }));
  let count = 0;
  const range = new Float64Array(LEVEL_COUNT).map((_, k) => voxelSize(k) * DETAIL * Number(params.get('detail') ?? 1));
  /** One entry per drawn chunk, then one per job slot for chunks that are drawn straight from the mesher. */
  const instances = new Int32Array((MAX_DRAWN + SLOTS) * 4);
  const drawn: Chunk[] = [];
  const coarse: Chunk[] = [];
  const coarseMasks: number[] = [];
  const masks = new Uint8Array(MAX_DRAWN);
  const view = new Float32Array(4 + 16 * 4);
  let camera: Vec3 = [0, 0, 0];
  let last: Vec3 = [0, 0, 0];
  let velocity: Vec3 = [0, 0, 0];
  /** Share of the full detail that fits into memory. */
  let thrift = 1;

  const draw = (pass: GPURenderPassEncoder, cut: Cut, planes: Float32Array, curved: boolean) => {
    pass.setBindGroup(2, bind);
    let triangles = 0;
    let calls = 0;
    // Stored chunks first, then the few that were meshed in the last frames and still sit in their slots.
    for (const fresh of [false, true]) {
      pass.setVertexBuffer(0, fresh ? mesher.slotVertices : mesher.vertexBuffer);
      pass.setIndexBuffer(fresh ? mesher.slotIndices : mesher.indexBuffer, 'uint16');
      for (let i = cut.first; i < cut.end; i++) {
        const c = drawn[i];
        if ((c.state === State.Fresh) !== fresh || !inView(c, camera, planes, curved)) continue;
        const mask = masks[i];
        if (fresh) {
          if (mask === ALL_OCTANTS) pass.drawIndexedIndirect(mesher.slotArguments, mesher.argumentOffset(c, 8));
          else for (let o = 0; o < 8; o++) if ((mask >> o) & 1) pass.drawIndexedIndirect(mesher.slotArguments, mesher.argumentOffset(c, o));
          calls++;
          continue;
        }
        // Runs of neighbouring octants become one call.
        for (let a = 0; a < 8; ) {
          if (!((mask >> a) & 1)) { a++; continue; }
          let b = a + 1;
          while (b < 8 && (mask >> b) & 1) b++;
          const n = c.octants[b] - c.octants[a];
          if (n) {
            pass.drawIndexed(n * 6, 1, (c.quad + c.octants[a]) * 6, c.vertex, i);
            triangles += n * 2;
            calls++;
          }
          a = b;
        }
      }
    }
    return { triangles, calls };
  };

  return {
    name: 'terrain',
    get ground() {
      return res && { bind: res.bind };
    },
    get layout() {
      return layout;
    },
    get pending() {
      return tree.wanted.filter((w) => w.chunk.state === State.New).length + mesher.busy;
    },
    async pipelines(eng) {
      const { device } = eng;
      layout = resourceLayout(device);
      drawLayout = device.createBindGroupLayout({
        label: 'terrain draw',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} },
          { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        ],
      });
      derive = resourcePipelines(eng);
      meshing = mesherPipelines(eng, layout, MAX_DRAWN);
      const buffers: GPUVertexBufferLayout[] = [{ arrayStride: VERTEX_BYTES, attributes: [{ shaderLocation: 0, offset: 0, format: 'uint16x2' }, { shaderLocation: 1, offset: 4, format: 'uint16x4' }, { shaderLocation: 2, offset: 12, format: 'snorm8x4' }, { shaderLocation: 3, offset: 16, format: 'unorm8x4' }] }];
      const module = eng.shader('render/terrain/terrain.wgsl', { DEBUG_LOD: params.get('terrain') === 'lod' });
      const shadowModule = eng.shader('render/terrain/shadow.wgsl');
      const none = device.createBindGroupLayout({ entries: [] });
      const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
      [pipeline, shadowPipeline] = await Promise.all([
        device.createRenderPipelineAsync({
          label: 'terrain', layout: eng.pipelineLayout(eng.layouts.frame, none, drawLayout, layout),
          vertex: { module, buffers }, fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) }, primitive, depthStencil: OPAQUE_DEPTH,
        }),
        device.createRenderPipelineAsync({
          label: 'terrain shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, drawLayout),
          vertex: { module: shadowModule, buffers }, primitive, depthStencil: { ...OPAQUE_DEPTH, format: SHADOW_FORMAT, depthBias: -2, depthBiasSlopeScale: -2 },
        }),
      ]);
      await Promise.all([derive, meshing]);
    },

    async init(eng) {
      const { device } = eng;
      res = await createResources(eng, layout, derive);
      mesher = new Mesher(eng, res, await meshing);
      tree = new ChunkTree(res.bounds, eng.world.rasters, range, res.cliffs.bounds);
      stats.extent = LEVELS[eng.world.rasters[3] ? 3 : eng.world.rasters[2] ? 2 : 1].size / 2;
      viewBuf = eng.buffer('terrain view', view.byteLength, GPUBufferUsage.UNIFORM);
      instanceBuf = eng.buffer('terrain instances', instances.byteLength, GPUBufferUsage.STORAGE);
      bind = device.createBindGroup({ label: 'terrain draw', layout: drawLayout, entries: [{ binding: 0, resource: { buffer: viewBuf } }, { binding: 1, resource: { buffer: instanceBuf } }] });
    },

    update(eng: Engine, f: FrameInfo) {
      const pos = f.view.pos;
      camera = pos;
      const moved = Math.hypot(pos[0] - last[0], pos[1] - last[1], pos[2] - last[2]);
      const jump = f.cut || moved > 25;
      if (jump) velocity = [0, 0, 0];
      else if (f.dt > 1e-3) {
        const k = 1 - Math.exp(-f.dt * 8);
        velocity = velocity.map((v, i) => v + ((pos[i] - last[i]) / f.dt - v) * k) as Vec3;
      }
      last = [...pos];

      // Where detail is needed now, and where it will be needed next.
      const focus: Focus[] = [{ at: pos, finest: 0 }, { at: pos.map((v, i) => v + velocity[i] * 0.4) as Vec3, finest: 0 }];
      const pilot = f.state.pos;
      if ((f.state.phase === 'title' || f.state.phase === 'countdown') && Math.hypot(pilot[0] - pos[0], pilot[2] - pos[2]) < 4000) {
        // The flight begins with a cut to the pilot and a fall along their view.
        const ahead = quat.rotate(f.state.quat, [0, -0.5, -0.85]);
        focus.push({ at: pilot, finest: 0 }, { at: pilot.map((v, i) => v + ahead[i] * 90) as Vec3, finest: 2 });
      }
      // What speeds past is blurred anyway: no 6 cm triangles in fast flight.
      const speed = Math.hypot(...velocity);
      for (let k = 0; k < LEVEL_COUNT; k++) tree.detail[k] = thrift * (k === 0 ? clamp(1.5 - speed / 40, 0, 1) : k === 1 ? clamp(2 - speed / 60, 0, 1) : 1);

      mesher.adopt(tree.frame);
      tree.update(focus, f.view.planes, jump);
      // Flying needs a handful of chunks per frame. After a jump the whole neighbourhood is missing.
      const budget = jump || f.warm ? 384 : tree.settled ? 24 : 160;
      stats.started = mesher.start(tree.wanted, Math.min(budget, JOBS));
      tree.pick(f.dt);

      // Memory: forget what was not used for a while, sooner when it gets tight. If even the chunks in use need too much, all levels
      // give way a little and evenly.
      const pressure = mesher.pressure;
      if (f.index % (pressure > 0.7 ? 8 : 60) === 0) {
        tree.evict(pressure > 0.85 ? 2 : pressure > 0.7 ? 40 : 600, (c) => mesher.free(c));
        if (mesher.pressure > 0.88) thrift = Math.max(0.25, thrift * 0.97);
        else if (mesher.pressure < 0.7 && thrift < 1) thrift = Math.min(1, thrift * 1.01);
      }

      const anchor = pos.map(Math.round);
      view.set([pos[0] - anchor[0], pos[1] - anchor[1], pos[2] - anchor[2], 0]);
      for (let k = 0; k < LEVEL_COUNT; k++) {
        const [start, end] = tree.morphRange(k);
        // The coarsest level has no parent to slide to.
        view.set(k === LEVEL_COUNT - 1 ? [0, 0] : [start, 1 / (end - start)], 4 + k * 4);
      }
      eng.queue.writeBuffer(viewBuf, 0, view);

      const add = (cut: Cut, chunks: Chunk[], octants: number[]) => {
        cut.first = count;
        for (let i = 0; i < chunks.length && count < MAX_DRAWN; i++) {
          const c = chunks[i];
          const unit = 1024 / voxelSize(c.level);
          const at = (c.state === State.Fresh ? MAX_DRAWN + c.slot : count) * 4;
          instances[at] = (c.x - anchor[0]) * unit;
          instances[at + 1] = (c.y - anchor[1]) * unit;
          instances[at + 2] = (c.z - anchor[2]) * unit;
          instances[at + 3] = c.level;
          masks[count] = octants[i];
          drawn[count++] = c;
        }
        cut.end = count;
      };
      count = 0;
      add(main, tree.visible, tree.masks);
      // Shadow maps need no detail below about two of their texels. Sizes are those of the last frame, they rarely change.
      eng.cascades.forEach((cascade, i) => {
        const finest = Math.max(0, Math.min(8, Math.floor(Math.log2(Math.max(cascade.texel, 1e-3) * 2.2)) + 4));
        coarse.length = coarseMasks.length = 0;
        if (cascade.enabled) tree.collect(finest, coarse, coarseMasks);
        add(shadowCuts[i], coarse, coarseMasks);
      });
      eng.queue.writeBuffer(instanceBuf, 0, instances, 0, count * 4);
      if (mesher.busy) eng.queue.writeBuffer(instanceBuf, MAX_DRAWN * 16, instances, MAX_DRAWN * 4, SLOTS * 4);
    },

    prepare(_eng, f) {
      mesher.encode(f.encoder);
    },

    shadow(eng, _f, pass, cascade) {
      pass.setPipeline(shadowPipeline);
      const d = draw(pass, shadowCuts[cascade], eng.cascades[cascade].planes, false);
      (stats.shadow as number[])[cascade] = d.triangles;
    },

    gbuffer(_eng, f, pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(3, res.bind);
      Object.assign(stats, draw(pass, main, f.view.planes, true));
      stats.chunks = main.end;
      stats.wanted = tree.wanted.filter((w) => w.chunk.state === State.New).length;
      stats.missing = tree.missing;
      stats.range = Array.from(range);
      stats.busy = mesher.busy;
      stats.largest = mesher.largest;
      // 1 = every level reaches as far as it should. Dips mean that detail is late.
      stats.reach = Math.min(...Array.from(tree.radius, (r, k) => (tree.detail[k] ? Math.min(1, r / (range[k] * tree.detail[k])) : 1)));
      stats.settled = tree.settled;
      stats.thrift = thrift;
      stats.pressure = mesher.pressure;
      stats.vertexMB = (mesher.vertices.used * VERTEX_BYTES) / 1e6;
      stats.indexMB = (mesher.quads.used * 12) / 1e6;
      stats.radius = Array.from(tree.radius);
      stats.test = () => ({
        drawn: drawn.slice(0, main.end).map((c, i) => ({ ...c, mask: masks[i] })), vertexBuffer: mesher.vertexBuffer, indexBuffer: mesher.indexBuffer, slotVertices: mesher.slotVertices, slotIndices: mesher.slotIndices, slotArguments: mesher.slotArguments, camera: [...f.view.pos], anchor: f.view.pos.map(Math.round),
        morph: Array.from({ length: LEVEL_COUNT }, (_, k) => [view[4 + k * 4], view[5 + k * 4]]),
      });
    },
  };
}

/** Read by tools/tests/terrain. */
const stats: Record<string, unknown> = { shadow: [0, 0, 0, 0] };
(globalThis as Record<string, unknown>).__terrain = stats;
