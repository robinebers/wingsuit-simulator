import type { Engine, FrameInfo, Module } from '../../engine/engine';
import { sunDirection } from '../../game/state';
import { CascadeFit } from './cascades';
import { CliffFloor } from './cliffFloor';
import { GroundLight } from './groundLight';
import { tex, store } from './slots';
import { TerrainShadows } from './terrainShadow';

/** `?debug=` names understood by the resolve, see debugView() in resolve.wgsl. */
const DEBUG_VIEWS = ['', 'ao', 'sun', 'ambient', 'normal', 'face', 'albedo', 'cascades', 'bounce', 'openness', 'terrainshadow', 'cascadeshadow', 'ground', 'environment', 'clay', 'model'];

/**
 * Switches for tools/tests/lighting/cost.mjs. Passes overlap on the GPU, so only the difference between encoding a pass once
 * and several times tells what it costs.
 */
const tune = ((globalThis as { __lighting?: Tune }).__lighting ??= { ao: 1, resolve: 1, bounce: 1, cascades: 'auto' });
export interface Tune {
  ao: number;
  resolve: number;
  bounce: number;
  /** 'all' draws every cascade in every frame, 'off' draws none. */
  cascades: 'auto' | 'all' | 'off';
  /** With ?debug= in the URL: name of the view to show, may change at any time. */
  debug?: string;
}

export default function createLighting(): Module {
  const params = new URLSearchParams(location.search);
  let shadows: TerrainShadows;
  let ground: GroundLight;
  let fit: CascadeFit;
  let testObjects: Module | null = null;

  let prep: GPUComputePipeline, gtao: GPUComputePipeline, resolve: GPUComputePipeline;
  let prepLayout: GPUBindGroupLayout, gtaoLayout: GPUBindGroupLayout, resolveLayout: GPUBindGroupLayout;
  let own: GPUTexture[] = [];
  let prepBind: GPUBindGroup;
  let gtaoBind: GPUBindGroup[];
  let resolveBind: GPUBindGroup[];
  let half: [number, number] = [1, 1];
  /** Size of the last frame's ambient occlusion: the render scale may change at any time. */
  let before: GPUBuffer;

  /** Height rasters the maps were built from. */
  let seen: GPUTexture[] = [];
  let seenColor: GPUTexture[] = [];

  const follow = (eng: Engine) => {
    const w = eng.world;
    if (w.height.some((t, i) => t !== seen[i])) {
      seen = [...w.height];
      fit.rebuild();
      ground.rebuild();
      shadows.invalidate();
    }
    if (w.color.some((t, i) => t !== seenColor[i])) {
      seenColor = [...w.color];
      ground.refresh();
    }
  };

  return {
    name: 'lighting',
    get pending() {
      return shadows.pending + ground.pending;
    },
    async pipelines(eng) {
      const d = eng.device;
      const { frame, light } = eng.layouts;
      const L = (...entries: GPUBindGroupLayoutEntry[]) => d.createBindGroupLayout({ entries });
      prepLayout = L(tex(0, 'depth'), tex(1, 'unfilterable-float'), tex(2, 'unfilterable-float'), store(3, 'r32float'), store(4, 'rgba16float'), store(5, 'r32float'));
      gtaoLayout = L(tex(0, 'unfilterable-float'), tex(1, 'unfilterable-float'), tex(2, 'unfilterable-float'), store(3, 'rgba16float'), { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: {} });
      before = eng.buffer('ao size before', 16, GPUBufferUsage.UNIFORM);
      resolveLayout = L(tex(0, 'unfilterable-float'), tex(1, 'unfilterable-float'), tex(2, 'unfilterable-float'), tex(3, 'depth'), tex(4, 'unfilterable-float'), store(5, 'rgba16float'));
      const pipe = (label: string, file: string, defines: Record<string, string | number | boolean>, ...groups: GPUBindGroupLayout[]) =>
        d.createComputePipelineAsync({ label, layout: eng.pipelineLayout(...groups), compute: { module: eng.shader(`render/lighting/${file}.wgsl`, defines) } });

      shadows = new TerrainShadows(eng);
      ground = new GroundLight(eng);
      [prep, gtao, resolve] = await Promise.all([
        pipe('ao prep', 'ao', { PREP: true }, frame, prepLayout),
        pipe('gtao', 'ao', { GTAO: true }, frame, gtaoLayout),
        pipe('resolve', 'resolve', { DEBUG: params.has('debug') }, frame, light, resolveLayout),
        shadows.pipelines(),
        ground.pipelines(),
      ]);
    },

    async init(eng, compiled) {
      fit = new CascadeFit(eng, tune);
      const floor = (fit.floor = await CliffFloor.load(eng));
      tune.debug = params.get('debug') ?? '';
      shadows.init(floor);
      ground.init(floor);
      // The horizon map takes half a second on an M1: start before the first frame.
      void Promise.all([eng.loaded, compiled]).then(() => follow(eng), () => {});
      if (params.has('lighttest')) {
        testObjects = (await import('./testObjects')).default();
        await testObjects.init?.(eng, compiled);
      }
    },

    resize(eng) {
      const d = eng.device;
      // Room for the largest render scale, whatever the present one is.
      const { width: w, height: h } = eng.targets.hdr;
      own.forEach((t) => t.destroy());
      const mk = (label: string, format: GPUTextureFormat) => eng.texture(label, [Math.ceil(w / 2), Math.ceil(h / 2)], format);
      const [z, nv, a, b] = (own = [mk('ao depth', 'r32float'), mk('ao normal', 'rgba16float'), mk('ao 0', 'rgba16float'), mk('ao 1', 'rgba16float')]);
      const group = (layout: GPUBindGroupLayout, ...list: (GPUTexture | GPUBuffer)[]) =>
        d.createBindGroup({ layout, entries: list.map((t, binding) => ({ binding, resource: t instanceof GPUBuffer ? { buffer: t } : t.createView() })) });
      const t = eng.targets;
      prepBind = group(prepLayout, t.depth, t.normal, t.velocity, z, nv, t.farthest);
      gtaoBind = [group(gtaoLayout, z, nv, b, a, before), group(gtaoLayout, z, nv, a, b, before)];
      resolveBind = [a, b].map((ao) => group(resolveLayout, t.albedo, t.normal, t.material, t.depth, ao, t.hdr));
    },

    update(eng, f) {
      eng.queue.writeBuffer(before, 0, new Float32Array(half));
      half = [Math.ceil(eng.renderSize[0] / 2), Math.ceil(eng.renderSize[1] / 2)];
      fit.update(f, sunDirection(f.state.sunAzimuth, Math.max(f.state.sunElevation, 0.004)));
      eng.shadowParams[2] = Math.max(0, DEBUG_VIEWS.indexOf(tune.debug ?? ''));
      testObjects?.update?.(eng, f);
    },

    prepare(eng, f) {
      follow(eng);
      const before = shadows.sun;
      shadows.encode(f, sunDirection(f.state.sunAzimuth, f.state.sunElevation));
      if (before !== shadows.sun && (!before || Math.hypot(...before.map((v, i) => v - shadows.sun![i])) > 0.02)) ground.refresh();
      ground.encode(f, tune.bounce, f.warm);
    },

    shadow: (eng, f, pass, cascade) => testObjects?.shadow?.(eng, f, pass, cascade),
    gbuffer: (eng, f, pass) => testObjects?.gbuffer?.(eng, f, pass),

    shade(eng: Engine, f: FrameInfo) {
      const flip = f.index & 1;
      // The first pass after the G-buffer also waits for rasterisation to finish, so its time says little about its work.
      const run = (name: string, pipeline: GPUComputePipeline, size: readonly number[], ...binds: GPUBindGroup[]) => {
        const p = f.encoder.beginComputePass({ label: name, timestampWrites: eng.profiler.pass(name) });
        p.setPipeline(pipeline);
        [eng.bind.frame, ...binds].forEach((b, i) => p.setBindGroup(i, b));
        p.dispatchWorkgroups(Math.ceil(size[0] / 8), Math.ceil(size[1] / 8));
        p.end();
      };
      for (let i = 0; i < tune.ao; i++) {
        run('ao prep', prep, half, prepBind);
        run('ao', gtao, half, gtaoBind[flip]);
      }
      for (let i = 0; i < tune.resolve; i++) run('resolve', resolve, eng.renderSize, eng.bind.light, resolveBind[flip]);
    },
  };
}
