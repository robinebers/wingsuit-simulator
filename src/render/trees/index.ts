/** Trees: real positions from laser data, culled and sorted into levels of detail on the GPU. See docs/assets/trees.md. */
import { CASCADES, GBUFFER_FORMATS, OPAQUE_DEPTH, SHADOW_FORMAT, type Engine, type FrameInfo, type Module } from '../../engine/engine';
import { loadCliffField, standOnCliffs, TERRAIN_DRAWS_CLIFFS, type CliffField } from './cliffs';
import { loadManifest, loadTrees, type TreeData } from './data';
import { finerSampler } from '../../engine/assets';
import { yieldToMain } from '../../engine/assets/gpu';
import { cleanSurvey } from './survey';

/** Switch distances for a 25 m tree with the game's lens, metres; the last one is where trees end. */
const LOD = [28, 66, 155, 11500];
/** Beyond the first distance only a share of (distance ratio)^-exponent of the trees is drawn, never less than the third. The last
 *  number is how close the crown of a spruce has to be for its finest level, metres. */
const THIN = [1000, 1.15, 0.05, 10];
/** Instances per draw list: levels 0, 1, 2 solid, the same with holes, six impostor rings, four cascades, near level. */
const CAPS = [192, 1200, 6000, 160, 2000, 3500, 14000, 24000, 40000, 60000, 110000, 200000, 40000, 60000, 90000, 160000, 64];
const LISTS = CAPS.length;
const SHADOW_LIST = 12;
const NEAR_LIST = 16;
const CHUNKS = 40000;
const INSTANCE = 32;
/** Mesh level that throws the shadow, by metres per shadow texel. Coarser than all of them: flat outlines. */
/** Maps with a finer texel than this show how a crown shades itself, metres. */
const OWN_SHADOW_TEXEL = 0.065;
const SHADOW_LEVELS: [number, number][] = [[0.06, 2], [0.45, 3]];

interface Prepared { survey: Uint8Array<ArrayBuffer>; feet: Float32Array<ArrayBuffer>; on: GPUTexture[] }

export default function createTrees(): Module {
  let data: TreeData;
  let view: GPUBuffer, chunks: GPUBuffer, dispatch: GPUBuffer, dispatchArgs: GPUBuffer, args: GPUBuffer, instances: GPUBuffer;
  let cullGroup: GPUBindGroup, drawGroup: GPUBindGroup, empty: GPUBindGroup;
  let place: GPUComputePipeline;
  let placeLayout: GPUBindGroupLayout, cullLayout: GPUBindGroupLayout, drawLayout: GPUBindGroupLayout;
  let cull: Record<'cellMain' | 'clampChunks' | 'treeMain' | 'finish', GPUComputePipeline>;
  let mesh: GPURenderPipeline[] = [];
  let impostor: GPURenderPipeline;
  let casters: GPURenderPipeline[] = [];
  let placedOn: GPUTexture[] = [];
  let walls: CliffField | null = null;
  let prepared: Prepared | null = null;
  let preparing: Promise<void> | null = null;
  /** Changed by tools/tests/trees/bench.mjs only. */
  const tune = { lod: [...LOD], thin: [...THIN], skip: [] as number[] };
  const firsts = CAPS.map((_, i) => CAPS.slice(0, i).reduce((a, b) => a + b, 0));
  const caster = new Array<number>(CASCADES).fill(3);
  const soft = new Float32Array(CASCADES).fill(1);
  const vb = new ArrayBuffer(768);
  const vf = new Float32Array(vb);
  const vi = new Int32Array(vb);
  const vu = new Uint32Array(vb);
  const template = new Uint32Array(LISTS * 4);

  const rasters = (eng: Engine) => [...eng.world.height, eng.world.color[0], eng.world.color[1]];
  const same = (a: GPUTexture[], b: GPUTexture[]) => a.length === b.length && a.every((t, i) => t === b[i]);

  /** CPU part of placing the trees: corrects the survey and finds ledges on the walls. In slices, so that the page stays alive. */
  async function prepareSurvey(eng: Engine): Promise<Prepared> {
    const on = rasters(eng);
    const survey = data.raw.slice();
    const feet = new Float32Array(data.count).fill(NaN);
    const ground = (x: number, z: number) => eng.world.heightAt(x, z);
    for (let i = 0; i < data.count; i += 60000) {
      const n = Math.min(60000, data.count - i);
      const part = survey.subarray(i * 12, (i + n) * 12);
      cleanSurvey(part, n, ground);
      if (walls) feet.set(standOnCliffs(part, n, walls, ground).feet, i);
      await yieldToMain();
    }
    return { survey, feet, on };
  }

  /** GPU part, in several submits so that no single one blocks the GPU for long. */
  function placeAll(eng: Engine, p: Prepared) {
    const S = GPUBufferUsage.STORAGE;
    const raw = eng.buffer('tree survey', p.survey, S);
    const lift = eng.buffer('tree feet on walls', p.feet, S);
    const starts = eng.buffer('tree cell starts', data.starts, S);
    const jobs: GPUBuffer[] = [];
    const slice = 4096;
    for (let first = 0; first < data.cellCount; first += slice) {
      const count = Math.min(slice, data.cellCount - first);
      const job = eng.buffer('tree job', new Uint32Array([first, count, 0, 0]), GPUBufferUsage.UNIFORM);
      jobs.push(job);
      const enc = eng.device.createCommandEncoder({ label: 'place trees' });
      const p = enc.beginComputePass({ label: 'place trees' });
      p.setPipeline(place);
      p.setBindGroup(0, eng.bind.frame);
      p.setBindGroup(2, eng.device.createBindGroup({
        layout: placeLayout,
        entries: [raw, starts, data.trees, data.cells, job, lift].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
      p.dispatchWorkgroups(256, Math.ceil(count / 256));
      p.end();
      eng.queue.submit([enc.finish()]);
    }
    void eng.queue.onSubmittedWorkDone().then(() => [raw, lift, starts, ...jobs].forEach((b) => b.destroy()));
    placedOn = p.on;
  }

  return {
    name: 'trees',

    async pipelines(eng) {
      const { device } = eng;
      const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
      const ro = (binding: number, visibility: number) => ({ binding, visibility, buffer: { type: 'read-only-storage' as const } });
      const rw = (binding: number) => ({ binding, visibility: C, buffer: { type: 'storage' as const } });
      const uni = (binding: number, visibility: number) => ({ binding, visibility, buffer: {} });
      const none = device.createBindGroupLayout({ label: 'empty', entries: [] });
      empty = device.createBindGroup({ layout: none, entries: [] });

      placeLayout = device.createBindGroupLayout({ label: 'place trees', entries: [ro(0, C), ro(1, C), rw(2), rw(3), uni(4, C), ro(5, C)] });
      cullLayout = device.createBindGroupLayout({ label: 'cull trees', entries: [uni(0, C), ro(1, C), ro(2, C), ro(3, C), rw(4), rw(5), rw(6), rw(7)] });
      const tex = (binding: number) => ({ binding, visibility: F, texture: { viewDimension: '2d-array' as const } });
      drawLayout = device.createBindGroupLayout({ label: 'draw trees', entries: [uni(0, V | F), ro(1, V | F), ro(2, V), ro(3, V), tex(4), tex(5), tex(6), ...[7, 8].map((binding) => ({ binding, visibility: F, sampler: {} }))] });

      const compute = (path: string, entryPoint: string, layout: GPUBindGroupLayout) =>
        device.createComputePipelineAsync({ label: `${path} ${entryPoint}`, layout: eng.pipelineLayout(eng.layouts.frame, none, layout), compute: { module: eng.shader(`render/trees/${path}`), entryPoint } });
      const targets = GBUFFER_FORMATS.map((format) => ({ format }));
      const camera = eng.pipelineLayout(eng.layouts.frame, none, drawLayout);
      const sun = eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, drawLayout);
      const { trianglesPerLevel: tris, firstVertex } = (await loadManifest()).vertex;
      const defines = (level: number) => ({
        LEVEL: level, FIRST: firstVertex[level], COUNT: tris[level] * 3, NEAR: level === 4,
        CARD: level === 4 ? 'shape.fine.x' : 'shape.sprig.x', COVER: level === 4 ? 'shape.fine.y' : 'shape.sprig.y',
      });
      const shadowDepth: GPUDepthStencilState = { ...OPAQUE_DEPTH, format: SHADOW_FORMAT };

      const [placePipe, cells, clamp, trees, finish, meshes, imp, shadows, board] = await Promise.all([
        compute('place.wgsl', 'main', placeLayout),
        compute('cull.wgsl', 'cellMain', cullLayout),
        compute('cull.wgsl', 'clampChunks', cullLayout),
        compute('cull.wgsl', 'treeMain', cullLayout),
        compute('cull.wgsl', 'finish', cullLayout),
        Promise.all([[0, false], [1, false], [2, false], [0, true], [1, true], [2, true], [4, true]].map(([l, HOLES]) => {
          const level = l as number;
          const module = eng.shader('render/trees/mesh.wgsl', { ...defines(level), HOLES, CARDS: level !== 2, SHADOW: false });
          return device.createRenderPipelineAsync({ label: `trees level ${level}${HOLES ? ' with holes' : ''}`, layout: camera, vertex: { module }, fragment: { module, targets }, primitive: { topology: 'triangle-list' }, depthStencil: OPAQUE_DEPTH });
        })),
        (() => {
          const module = eng.shader('render/trees/impostor.wgsl');
          return device.createRenderPipelineAsync({ label: 'tree impostors', layout: camera, vertex: { module }, fragment: { module, targets }, primitive: { topology: 'triangle-strip' }, depthStencil: OPAQUE_DEPTH });
        })(),
        Promise.all([1, 2, 3].map((level) => {
          const module = eng.shader('render/trees/mesh.wgsl', { ...defines(level), HOLES: false, CARDS: false, SHADOW: true });
          return device.createRenderPipelineAsync({ label: `tree shadows ${level}`, layout: sun, vertex: { module }, primitive: { topology: 'triangle-list' }, depthStencil: shadowDepth });
        })),
        device.createRenderPipelineAsync({ label: 'tree shadow outlines', layout: sun, vertex: { module: eng.shader('render/trees/board.wgsl') }, primitive: { topology: 'triangle-list' }, depthStencil: shadowDepth }),
      ]);
      place = placePipe;
      cull = { cellMain: cells, clampChunks: clamp, treeMain: trees, finish };
      mesh = meshes;
      impostor = imp;
      casters = [...shadows, board];
    },

    async init(eng) {
      const { device } = eng;
      const cliffs = new URLSearchParams(location.search).get('treecliffs');   // 1 or 0 overrides, for tests
      [data, walls] = await Promise.all([loadTrees(eng), (cliffs ? cliffs === '1' : TERRAIN_DRAWS_CLIFFS) ? loadCliffField() : null]);
      prepared = await prepareSurvey(eng);
      const { trianglesPerLevel: tris } = data.manifest.vertex;
      const S = GPUBufferUsage.STORAGE;
      view = eng.buffer('trees view', 768, GPUBufferUsage.UNIFORM);
      chunks = eng.buffer('tree chunks', CHUNKS * 8, S);
      dispatch = eng.buffer('tree dispatch', 16, S | GPUBufferUsage.COPY_SRC);
      dispatchArgs = eng.buffer('tree dispatch args', 16, GPUBufferUsage.INDIRECT);
      args = eng.buffer('tree draws', LISTS * 16, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);
      instances = eng.buffer('tree instances', (firsts[LISTS - 1] + CAPS[LISTS - 1]) * INSTANCE, S);
      const buf = (binding: number, buffer: GPUBuffer) => ({ binding, resource: { buffer } });
      cullGroup = device.createBindGroup({ label: 'cull trees', layout: cullLayout, entries: [buf(0, view), buf(1, data.variants), buf(2, data.cells), buf(3, data.trees), buf(4, chunks), buf(5, dispatch), buf(6, args), buf(7, instances)] });
      const all = (t: GPUTexture) => t.createView({ dimension: '2d-array' });
      const draw = (mip: number) => device.createBindGroup({
        label: 'draw trees', layout: drawLayout,
        entries: [buf(0, view), buf(1, data.variants), buf(2, data.verts), buf(3, instances), { binding: 4, resource: all(data.detail) }, { binding: 5, resource: all(data.color) }, { binding: 6, resource: all(data.light) },
          { binding: 7, resource: finerSampler(device, mip, { addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 }) }, { binding: 8, resource: finerSampler(device, mip) }],
      });
      drawGroup = draw(data.finer.mip);
      data.finer.onFiner = (mip) => { drawGroup = draw(mip); };
      for (let l = 0; l < LISTS; l++) template.set([4, 0, 0, firsts[l]], l * 4);
      for (let l = 0; l < 6; l++) template[l * 4] = tris[l % 3] * 3;
      template[NEAR_LIST * 4] = tris[4] * 3;
      vu.set(CAPS, 608 / 4);
      vu.set(firsts, 688 / 4);
      (globalThis as { __trees?: unknown }).__trees = { args, data, eng, caps: CAPS, tune };
    },

    prepare(eng, f: FrameInfo) {
      if (prepared) {
        placeAll(eng, prepared);
        prepared = null;
      } else if (!preparing && !same(rasters(eng), placedOn)) {
        // Finer heights have arrived. The trees stay where they are until the new positions are ready.
        preparing = prepareSurvey(eng).then((p) => { prepared = p; }, (e) => console.error('[trees] placing failed:', e)).finally(() => { preparing = null; });
      }
      const { view: cam } = f;
      const cx = Math.floor(cam.pos[0] / 64);
      const cz = Math.floor(cam.pos[2] / 64);
      vf.set(cam.planes, 0);
      vi.set([cx, cz], 464 / 4);
      vu.set([data.cellCount, CHUNKS], 472 / 4);
      vf.set([cam.pos[0] - cx * 64, cam.pos[1], cam.pos[2] - cz * 64, (2 * Math.tan(cam.fovY / 2)) / eng.renderSize[1] / 0.0011], 480 / 4);
      vf.set(tune.lod, 496 / 4);
      vf.set(tune.thin, 512 / 4);
      const tris = data.manifest.vertex.trianglesPerLevel;
      eng.cascades.forEach((c, i) => {
        vf.set(c.planes, (80 + i * 96) / 4);
        // A map narrower than this follows the pilot alone, no tree gets its shadow from it.
        const wide = c.texel * 2048 > 22;
        vu[528 / 4 + i] = c.enabled && wide ? 1 : 0;
        vf[544 / 4 + i] = wide ? c.texel : 0;
        vf[560 / 4 + i] = wide ? c.split : 0;
        // A cascade changes its texel size in steps while the camera climbs or sinks. The light on the crowns must not jump with it.
        const goal = c.texel > OWN_SHADOW_TEXEL ? 1 : 0;
        soft[i] = f.cut || !wide ? goal : soft[i] + (goal - soft[i]) * (1 - Math.exp(-f.dt / 0.35));
        vf[576 / 4 + i] = soft[i];
        vf[592 / 4 + i] = Math.min(1, Math.max(0.45, 1.1 / Math.max(c.texel, 0.01)));
        const level = SHADOW_LEVELS.find(([t]) => c.texel <= t)?.[1] ?? 4;
        caster[i] = level - 1;
        template[(SHADOW_LIST + i) * 4] = level === 4 ? 6 : tris[level] * 3;
      });
      eng.queue.writeBuffer(view, 0, vb);
      eng.queue.writeBuffer(args, 0, template);
      eng.queue.writeBuffer(dispatch, 0, new Uint32Array([0, 1, 1, 0]));

      const pass = (label: string) => {
        const p = f.encoder.beginComputePass({ label, timestampWrites: eng.profiler.pass('trees cull') });
        p.setBindGroup(0, eng.bind.frame);
        p.setBindGroup(1, empty);
        p.setBindGroup(2, cullGroup);
        return p;
      };
      const a = pass('tree cells');
      a.setPipeline(cull.cellMain);
      a.dispatchWorkgroups(Math.ceil(data.cellCount / 64));
      a.setPipeline(cull.clampChunks);
      a.dispatchWorkgroups(1);
      a.end();
      f.encoder.copyBufferToBuffer(dispatch, 0, dispatchArgs, 0, 12);
      const b = pass('trees');
      b.setPipeline(cull.treeMain);
      b.dispatchWorkgroupsIndirect(dispatchArgs, 0);
      b.setPipeline(cull.finish);
      b.dispatchWorkgroups(1);
      b.end();
    },

    shadow(_eng, _f, pass, cascade) {
      if (!vu[528 / 4 + cascade] || tune.skip.includes(SHADOW_LIST + cascade)) return;
      pass.setBindGroup(2, drawGroup);
      pass.setPipeline(casters[caster[cascade]]);
      pass.drawIndirect(args, (SHADOW_LIST + cascade) * 16);
    },

    gbuffer(_eng, _f, pass) {
      pass.setBindGroup(1, empty);
      pass.setBindGroup(2, drawGroup);
      // Everything solid first: a pixel with holes makes the GPU shade what is hidden behind it so far.
      const draw = (list: number, pipeline: GPURenderPipeline) => {
        if (tune.skip.includes(list)) return;
        pass.setPipeline(pipeline);
        pass.drawIndirect(args, list * 16);
      };
      for (let i = 0; i < 3; i++) draw(i, mesh[i]);
      draw(NEAR_LIST, mesh[6]);
      for (let i = 3; i < SHADOW_LIST; i++) draw(i, i < 6 ? mesh[i] : impostor);
    },
  };
}
