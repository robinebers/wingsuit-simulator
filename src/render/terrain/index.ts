/** The ground: chunk selection, meshing and drawing. How it all fits together is described in docs/assets/terrain.md. */
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, SHADOW_FORMAT, type Engine, type FrameInfo, type Module } from '../../engine/engine';
import { LEVELS } from '../../engine/world';
import type { Vec3 } from '../../game/state';
import { clamp, quat } from '../../engine/math';
import { ALL_OCTANTS, ChunkTree, LEVEL_COUNT, State, createCut, voxelSize, type Cut, type Focus } from './lod';
import { Mesher, mesherPipelines, SLOTS, VERTEX_BYTES, type MesherPipelines } from './mesher';
import { GroundProbe } from './probe';
import { createResources, resourceLayout, resourcePipelines, type Resources } from './resources';

const MAX_DRAWN = 8192;
/** Largest distance at which a voxel is drawn, in voxels. A voxel then covers 5 pixels at 1117 lines and 62 degrees. */
const DETAIL = 190;

const params = new URLSearchParams(location.search);
/** ?jobs=<n> meshes at most that many chunks per frame, to see what happens when it cannot keep up. */
const JOBS = Number(params.get('jobs') ?? Infinity);
/** tools/tests/terrain/seams.mjs needs everything that surrounds the camera, not only what is in view. */
const TEST = params.get('terrain') === 'test';
/** The tools take pictures when everything is there, and nobody minds slow frames until then. */
const STILL = params.has('still');

/**
 * GPU time for new chunks: this share of a frame, and at least these milliseconds. A slow GPU draws fewer frames in the same time, so
 * the share stays, however long they get. After a cut, while chunks are missing in view, more.
 */
const CALM = { share: 0.15, least: 1.5 };
const HURRY = { share: 0.3, least: 8 };
/** Behind the loading screen. Browsers take the GPU away from pages that keep it busy for too long. */
const WARM = 40;

/** The levels reach as far as they should in a picture of this many pixels. In a smaller one the same triangles would only be smaller. */
const FULL_PIXELS = 1728 * 1117;

export interface TerrainModule extends Module {
  /** Elevations of the drawn ground below a few points somebody stands on. Null until they are known, some frames after the first call. */
  heights(points: readonly Vec3[]): number[] | null;
}

export default function createTerrain(): TerrainModule {
  let layout: GPUBindGroupLayout;
  let drawLayout: GPUBindGroupLayout;
  let derive: ReturnType<typeof resourcePipelines>;
  let meshing: Promise<MesherPipelines>;
  let res: Resources;
  let mesher: Mesher;
  let tree: ChunkTree;
  let probe: GroundProbe | undefined;
  let pipeline: GPURenderPipeline;
  let materialPipeline: GPURenderPipeline;
  let materialLayout: GPUBindGroupLayout;
  let materialBind: GPUBindGroup;
  /** Copies of what the mesh wrote into the G-buffer: normal and material. */
  let drawn: GPUTexture[] = [];
  let shadowPipeline: GPURenderPipeline;
  let viewBuf: GPUBuffer;
  let instanceBuf: GPUBuffer;
  let bind: GPUBindGroup;
  /** The view, then one coarser cut of the ground per shadow cascade. */
  const main = createCut();
  const shadowCuts = Array.from({ length: CASCADES }, createCut);
  /** Instances used so far in this frame. */
  let count = 0;
  const range = new Float64Array(LEVEL_COUNT).map((_, k) => voxelSize(k) * DETAIL * Number(params.get('detail') ?? 1));
  /** One entry per drawn chunk, then one per job slot for chunks that are drawn straight from the mesher. */
  const instances = new Int32Array((MAX_DRAWN + SLOTS) * 4);
  const view = new Float32Array(4 + 16 * 4);
  let anchor: Vec3 = [0, 0, 0];
  let last: Vec3 = [0, 0, 0];
  let velocity: Vec3 = [0, 0, 0];
  /** Share of the full detail that the picture can show. */
  let sharp = 1;
  /** Share of the full detail that fits into memory. */
  let thrift = 1;
  let warm = false;
  /** How many times in a row the memory was full of chunks that are all in use. */
  let tight = 0;
  /** Milliseconds between frames, smoothed. */
  let interval = 16;

  const draw = (eng: Engine, pass: GPURenderPassEncoder, cut: Cut) => {
    const first = count;
    const n = Math.min(cut.count, MAX_DRAWN - first);
    let fresh = 0;
    for (let i = 0; i < n; i++) {
      const c = cut.chunks[i];
      if (c.state === State.Fresh) fresh++;
      const unit = 1024 / voxelSize(c.level);
      const at = (c.state === State.Fresh ? MAX_DRAWN + c.slot : first + i) * 4;
      instances[at] = (c.x - anchor[0]) * unit;
      instances[at + 1] = (c.y - anchor[1]) * unit;
      instances[at + 2] = (c.z - anchor[2]) * unit;
      instances[at + 3] = c.level;
    }
    count += n;
    eng.queue.writeBuffer(instanceBuf, first * 16, instances, first * 4, n * 4);
    if (fresh) eng.queue.writeBuffer(instanceBuf, MAX_DRAWN * 16, instances, MAX_DRAWN * 4, SLOTS * 4);

    pass.setBindGroup(2, bind);
    let triangles = 0;
    let calls = 0;
    // Stored chunks first, then the few that were meshed in the last frames and still sit in their slots.
    for (const slots of fresh ? [false, true] : [false]) {
      pass.setVertexBuffer(0, slots ? mesher.slotVertices : mesher.vertexBuffer);
      pass.setIndexBuffer(slots ? mesher.slotIndices : mesher.indexBuffer, 'uint16');
      for (let i = 0; i < n; i++) {
        const c = cut.chunks[i];
        if ((c.state === State.Fresh) !== slots) continue;
        const mask = cut.masks[i];
        if (slots) {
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
          const quads = c.octants[b] - c.octants[a];
          if (quads) {
            pass.drawIndexed(quads * 6, 1, (c.quad + c.octants[a]) * 6, c.vertex, first + i);
            triangles += quads * 2;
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
    heights(points) {
      return probe?.heights(points) ?? null;
    },
    get pending() {
      // The loading screen waits only for what is in view. That can be drawn as soon as it is meshed.
      return warm ? tree.missing : tree.wanted.length + mesher.busy;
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
      materialLayout = device.createBindGroupLayout({
        label: 'terrain material',
        entries: [0, 1, 2].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } })),
      });
      const module = eng.shader('render/terrain/draw.wgsl', { DEBUG_LOD: params.get('terrain') === 'lod' });
      const material = eng.shader('render/terrain/terrain.wgsl');
      const shadowModule = eng.shader('render/terrain/shadow.wgsl');
      const none = device.createBindGroupLayout({ entries: [] });
      const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' };
      [pipeline, materialPipeline, shadowPipeline] = await Promise.all([
        device.createRenderPipelineAsync({
          label: 'terrain', layout: eng.pipelineLayout(eng.layouts.frame, none, drawLayout),
          vertex: { module, buffers }, fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) }, primitive, depthStencil: OPAQUE_DEPTH,
        }),
        device.createRenderPipelineAsync({
          label: 'terrain material', layout: eng.pipelineLayout(eng.layouts.frame, none, materialLayout, layout),
          vertex: { module: material }, fragment: { module: material, targets: GBUFFER_FORMATS.slice(0, 3).map((format) => ({ format })) },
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
      probe = new GroundProbe(eng, tree, mesher);
      stats.extent = LEVELS[eng.world.rasters[3] ? 3 : eng.world.rasters[2] ? 2 : 1].size / 2;
      viewBuf = eng.buffer('terrain view', view.byteLength, GPUBufferUsage.UNIFORM);
      instanceBuf = eng.buffer('terrain instances', instances.byteLength, GPUBufferUsage.STORAGE);
      bind = device.createBindGroup({ label: 'terrain draw', layout: drawLayout, entries: [{ binding: 0, resource: { buffer: viewBuf } }, { binding: 1, resource: { buffer: instanceBuf } }] });
    },

    resize(eng) {
      for (const t of drawn) t.destroy();
      const { normal, material, depth } = eng.targets;
      drawn = [normal, material].map((t) => eng.texture('terrain drawn', [t.width, t.height], t.format, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST));
      materialBind = eng.device.createBindGroup({ label: 'terrain material', layout: materialLayout, entries: [...drawn, depth].map((t, binding) => ({ binding, resource: t.createView() })) });
    },

    update(eng: Engine, f: FrameInfo) {
      const pos = f.view.pos;
      const moved = Math.hypot(pos[0] - last[0], pos[1] - last[1], pos[2] - last[2]);
      const jump = f.cut || moved > 25;
      if (jump) {
        velocity = [0, 0, 0];
        thrift = 1;
        tight = 0;
      }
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
        focus.push({ at: pilot, finest: 0, stand: true }, { at: pilot.map((v, i) => v + ahead[i] * 90) as Vec3, finest: 2 });
      }
      // What speeds past is blurred anyway: no 6 cm triangles in fast flight.
      const speed = Math.hypot(...velocity);
      // The render scale may change at any time, the ground follows slowly.
      const [w, h] = eng.renderSize;
      const wish = params.has('detail') ? 1 : Math.min(1, Math.sqrt((w * h) / FULL_PIXELS));
      sharp = jump ? wish : sharp + clamp(wish - sharp, -0.1 * f.dt, 0.1 * f.dt);
      for (let k = 0; k < LEVEL_COUNT; k++) tree.detail[k] = sharp * thrift * (k === 0 ? clamp(1.5 - speed / 40, 0, 1) : k === 1 ? clamp(2 - speed / 60, 0, 1) : 1);

      mesher.adopt(tree.search);
      tree.update(focus, f.view.planes, jump);
      interval += (f.dt * 1000 - interval) * 0.1;
      const { share, least } = !tree.settled && tree.missing ? HURRY : CALM;
      warm = f.warm;
      const time = warm || STILL ? WARM : Math.max(least, interval * share);
      stats.started = mesher.start(tree.wanted, Math.min(mesher.affords(time, f.dt * 1000), JOBS));
      tree.pick(f.dt);

      // Memory: forget what was not used for a while, sooner when it gets tight. If even the chunks in use need too much, all levels
      // give way a little and evenly.
      if (f.index % 8 === 0) {
        const { pressure } = mesher;
        const freed = tree.evict(pressure > 0.85 ? 0 : pressure > 0.7 ? 10 : 200, pressure > 0.85 ? 400 : 100, (c) => mesher.free(c));
        tight = pressure > 0.92 && !freed ? tight + 1 : 0;
        if (tight > 2) thrift = Math.max(0.25, thrift * 0.97);
        else if (pressure < 0.7 && thrift < 1 && f.index % 64 === 0) thrift = Math.min(1, thrift * 1.01);
      }

      anchor = pos.map(Math.round) as Vec3;
      view.set([pos[0] - anchor[0], pos[1] - anchor[1], pos[2] - anchor[2], 0]);
      for (let k = 0; k < LEVEL_COUNT; k++) {
        const [start, end] = tree.morphRange(k);
        // The coarsest level has no parent to slide to.
        view.set(k === LEVEL_COUNT - 1 ? [0, 0] : [start, 1 / (end - start)], 4 + k * 4);
      }
      eng.queue.writeBuffer(viewBuf, 0, view);

      count = 0;
    },

    prepare(_eng, f) {
      mesher.encode(f.encoder);
    },

    shadow(eng, _f, pass, cascade) {
      const { texel, planes } = eng.cascades[cascade];
      // Shadow maps need no detail below about two of their texels.
      const finest = clamp(Math.floor(Math.log2(Math.max(texel, 1e-3) * 2.2)) + 4, 0, 8);
      tree.collect(shadowCuts[cascade], finest, planes, false);
      pass.setPipeline(shadowPipeline);
      (stats.shadow as number[])[cascade] = draw(eng, pass, shadowCuts[cascade]).triangles;
    },

    gbuffer(eng, f, pass) {
      tree.collect(main, 0, TEST ? null : f.view.planes, true);
      pass.setPipeline(pipeline);
      Object.assign(stats, draw(eng, pass, main));
      stats.chunks = main.count;
      stats.wanted = tree.wanted.length;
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
        drawn: main.chunks.slice(0, main.count).map((c, i) => ({ ...c, mask: main.masks[i] })), vertexBuffer: mesher.vertexBuffer, indexBuffer: mesher.indexBuffer, slotVertices: mesher.slotVertices, slotIndices: mesher.slotIndices, slotArguments: mesher.slotArguments, camera: [...f.view.pos], anchor: f.view.pos.map(Math.round),
        morph: Array.from({ length: LEVEL_COUNT }, (_, k) => [view[4 + k * 4], view[5 + k * 4]]),
      });
    },

    /** Gives the ground that is still visible its material. */
    shade(eng, f) {
      const { albedo, normal, material } = eng.targets;
      [normal, material].forEach((texture, i) => f.encoder.copyTextureToTexture({ texture }, { texture: drawn[i] }, eng.renderSize));
      const pass = f.encoder.beginRenderPass({
        label: 'terrain material', timestampWrites: eng.profiler.pass('terrain material'),
        colorAttachments: [albedo, normal, material].map((t) => ({ view: t.createView(), loadOp: 'load', storeOp: 'store' })),
      });
      pass.setViewport(0, 0, ...eng.renderSize, 0, 1);
      pass.setPipeline(materialPipeline);
      pass.setBindGroup(0, eng.bind.frame);
      pass.setBindGroup(2, materialBind);
      pass.setBindGroup(3, res.bind);
      pass.draw(3);
      pass.end();
    },
  };
}

/** Read by tools/tests/terrain. */
const stats: Record<string, unknown> = { shadow: [0, 0, 0, 0] };
(globalThis as Record<string, unknown>).__terrain = stats;
