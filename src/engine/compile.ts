/**
 * Creates pipelines in the order in which they are needed. Safari's engine compiles the pipelines of one device strictly one after
 * another, but those of the devices of different workers side by side, and what a worker has compiled is in the system's shader cache
 * for everybody. So there every pipeline is first built in a worker, from a plain description, and then takes this device a moment.
 * The others compile in parallel by themselves and never start a worker.
 */
import type { Job, Recipe } from './compile.worker';
import { Slim, stagesOf, type Needs, type Sources } from './slim';
import { unroll } from './unroll';

type Descriptor = GPUComputePipelineDescriptor | GPURenderPipelineDescriptor;
interface Request { desc: Descriptor; full: Descriptor; needs?: Needs; rank: number; cost: number; give: (p: GPUPipelineBase) => void; fail: (e: unknown) => void }

const WORKERS = Math.min(6, navigator.hardwareConcurrency || 4);
/** Longest wait for one pipeline of a worker, ms. The slowest took 3.9 s on a busy M1. */
const PATIENCE = 15e3;
/** Workers without work stay this long, ms. The next module often asks a moment later, and each worker has to open a device first. */
const IDLE = 1500;
/** Pipelines that a browser without workers gets at once: one per core. Whatever else it has to compile, for example to draw the page, waits behind them. */
const AT_ONCE = navigator.hardwareConcurrency || 4;
/** The first picture waits for these modules. The others join it when they are ready, which takes longer only when the browser compiles them for the first time. */
export const FIRST = ['terrain', 'pilot', 'lighting', 'sky', 'post'];
/** 0 loaders, the world data waits for them, 1 the first picture, 2 everything else. */
const rankOf = ({ module: { label } }: GPUProgrammableStage) => (!label.startsWith('render/') ? 0 : FIRST.includes(label.split('/')[1]) ? 1 : 2);

/** Shaders that Safari runs measurably faster with their loops written out. The others would only take longer to compile. */
const UNROLLED = /^(bc7|render\/(lighting\/ao|post\/(blur_tiles|prep|upscale)|terrain\/terrain|sky\/(volume|trace|tiles|air|cloud_shadow|probe|luts))\.wgsl)$/;

/** Replaces the pipeline methods of a device by ones that wait for their turn. */
export class Compiler {
  /** Pipelines that were asked for and are not there yet, per rank. */
  private open = [0, 0, 0];
  /** How many of rank 0 and 1 were ever asked for. */
  private asked = 0;
  private queue: Request[] = [];
  private running = 0;
  private lanes: Lane[] = [];
  private idle = 0;
  private sources: Sources = { entries: new WeakMap(), groups: new WeakMap(), code: new WeakMap() };
  private slim?: Slim;
  private compute: GPUDevice['createComputePipelineAsync'];
  private render: GPUDevice['createRenderPipelineAsync'];
  private module: GPUDevice['createShaderModule'];
  private modules = new WeakMap<GPUShaderModule, GPUShaderModule>();

  /**
   * `wanted` is what the device was requested with, `safari` whether the browser needs workers and small layouts. `onShare` hears which share
   * of the pipelines for the first picture is there.
   */
  constructor(device: GPUDevice, private wanted: GPUDeviceDescriptor, private safari: boolean, private onShare: (share: number) => void, private workers = WORKERS) {
    this.compute = device.createComputePipelineAsync.bind(device);
    this.render = device.createRenderPipelineAsync.bind(device);
    const layout = device.createBindGroupLayout.bind(device), group = device.createPipelineLayout.bind(device);
    this.module = device.createShaderModule.bind(device);
    const computeNow = device.createComputePipeline.bind(device), renderNow = device.createRenderPipeline.bind(device);
    const keep = <K extends object, V>(map: WeakMap<K, V>, key: K, value: V) => (map.set(key, value), key);
    Object.assign(device, {
      createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => keep(this.sources.entries, layout(d), [...d.entries]),
      createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => keep(this.sources.groups, group(d), [...d.bindGroupLayouts] as GPUBindGroupLayout[]),
      // Only a stand-in. All shaders at once would keep the browser's GPU process from everything else for seconds, so each waits for its pipeline.
      createShaderModule: (d: GPUShaderModuleDescriptor) => {
        const m = { label: d.label ?? '', getCompilationInfo: () => this.shared(m).getCompilationInfo() } as GPUShaderModule;
        return keep(this.sources.code, m, safari && UNROLLED.test(m.label) ? unroll(d.code) : d.code);
      },
      createComputePipelineAsync: (d: GPUComputePipelineDescriptor) => this.ask(d),
      createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) => this.ask(d),
      // Nobody in the game waits for these two, but tools use them.
      createComputePipeline: (d: GPUComputePipelineDescriptor) => computeNow(this.filled(d)),
      createRenderPipeline: (d: GPURenderPipelineDescriptor) => renderNow(this.filled(d)),
    });
    if (safari) this.slim = new Slim(device, this.sources);
  }

  private ask(full: Descriptor) {
    return new Promise((give, fail) => {
      const small = this.slim?.shrink(full);
      const stages = stagesOf(full);
      const r: Request = {
        full, desc: small?.desc ?? full, needs: small?.needs, give, fail,
        rank: Math.min(...stages.map(([, s]) => rankOf(s))),
        cost: (small?.kinds ?? 0) + stages.length,
      };
      this.open[r.rank]++;
      if (r.rank < 2) this.asked++;
      // The long ones first, so that no worker is left with one at the end.
      const at = this.queue.findIndex((q) => q.rank > r.rank || (q.rank === r.rank && q.cost < r.cost));
      this.queue.splice(at < 0 ? this.queue.length : at, 0, r);
      queueMicrotask(() => this.next());
    });
  }

  private next() {
    if (!this.safari || !(this.workers || this.lanes.length)) {
      // What is needed later must not compete with what is needed now.
      while (this.queue.length && this.running < AT_ONCE && !(this.queue[0].rank === 2 && (this.open[0] || this.open[1]))) void this.create(this.queue.shift()!);
    } else {
      while (this.queue.length) {
        let lane = this.lanes.find((l) => !l.busy);
        if (!lane && this.lanes.length < this.workers) this.lanes.push((lane = new Lane(this.wanted, (l) => this.lost(l))));
        if (!lane) break;
        void this.ahead(lane, this.queue.shift()!);
      }
      clearTimeout(this.idle);
      if (!this.queue.length && this.lanes.every((l) => !l.busy)) this.idle = setTimeout(() => { for (const l of this.lanes.splice(0)) l.end(); }, IDLE);
    }
  }

  private async create(r: Request) {
    const make = (d: Descriptor): Promise<GPUPipelineBase> => ('compute' in d ? this.compute(this.filled(d)) : this.render(this.filled(d)));
    this.running++;
    try {
      const p = await make(r.desc).catch((e) => {
        if (!r.needs) throw e;
        console.warn(`[compile] ${r.full.label ?? 'a pipeline'} needs its whole layout:`, e);
        r.needs = undefined;
        return make(r.full);
      });
      this.slim?.register(p, r.needs);
      r.give(p);
    } catch (e) {
      r.fail(e);
    } finally {
      this.running--;
      this.open[r.rank]--;
      if (r.rank < 2) this.onShare(1 - (this.open[0] + this.open[1]) / this.asked);
      this.next();
    }
  }

  /** Nobody takes the place of a worker that failed. After one that never answered no other is started at all. */
  private lost(lane: Lane) {
    this.lanes = this.lanes.filter((l) => l !== lane);
    this.workers = lane.answered ? Math.max(this.workers - 1, 0) : 0;
  }

  /** Builds it in a worker, then here. If the worker cannot, it is simply built here. */
  private async ahead(lane: Lane, r: Request) {
    await lane.build(this.recipe(r.desc));
    void this.create(r);
    this.next();
  }

  /** The shader itself, for all pipelines that use it. */
  private shared(m: GPUShaderModule): GPUShaderModule {
    let real = this.modules.get(m);
    if (!real) this.modules.set(m, (real = this.fresh(m)));
    return real;
  }
  private fresh(m: GPUShaderModule) {
    const code = this.sources.code.get(m);
    return code === undefined ? m : this.module({ label: m.label, code });
  }

  /**
   * The same description with real shaders. After a worker they have to be new ones, as the worker had them: the engine writes the second
   * entry point that it takes from a module a little differently from the first, and the shader cache would not know it.
   */
  private filled<D extends Descriptor>(desc: D): D {
    const own = new Map<GPUShaderModule, GPUShaderModule>();
    const pipeline: Record<string, unknown> = { ...desc };
    for (const [name, s] of stagesOf(desc)) {
      if (!own.has(s.module)) own.set(s.module, this.safari ? this.fresh(s.module) : this.shared(s.module));
      pipeline[name] = { ...s, module: own.get(s.module) };
    }
    return pipeline as unknown as D;
  }

  private recipe(desc: Descriptor): Recipe {
    const { layout, ...rest } = desc, pipeline: Record<string, unknown> = rest;
    const modules: GPUShaderModule[] = [];
    for (const [name, s] of stagesOf(desc)) {
      if (!modules.includes(s.module)) modules.push(s.module);
      pipeline[name] = { ...s, module: modules.indexOf(s.module) };
    }
    return {
      pipeline,
      groups: layout === 'auto' ? null : this.sources.groups.get(layout)!.map((g) => this.sources.entries.get(g)!),
      modules: modules.map((m) => ({ code: this.sources.code.get(m)! })),
    };
  }
}

/** A worker with its own device. */
class Lane {
  busy = false;
  answered = false;
  private worker = new Worker(new URL('./compile.worker.ts', import.meta.url), { type: 'module', name: 'compile' });
  private answer: () => void = () => {};
  constructor(wanted: GPUDeviceDescriptor, private lost: (lane: Lane) => void) {
    this.worker.onmessage = () => { this.answered = true; this.answer(); };
    this.worker.onerror = this.worker.onmessageerror = () => this.fail();
    this.worker.postMessage({ wanted } satisfies Job);
  }
  async build(recipe: Recipe) {
    this.busy = true;
    const late = setTimeout(() => this.fail(), PATIENCE);
    await new Promise<void>((go) => {
      this.answer = go;
      this.worker.postMessage(recipe satisfies Job);
    });
    clearTimeout(late);
    this.busy = false;
  }
  private fail() {
    this.worker.terminate();
    this.lost(this);
    this.answer();
  }
  end() {
    this.worker.postMessage({ end: true } satisfies Job);
  }
}
