/**
 * Creates pipelines in the order in which they are needed. Safari's engine compiles the pipelines of one device strictly one after
 * another, but those of the devices of different workers side by side, and what a worker has compiled is in the system's shader cache
 * for everybody. So there every pipeline is first built in a worker, from a plain description, and then takes this device a moment.
 * Browsers that compile in parallel by themselves never start a worker: the first pipelines show which kind it is.
 */
import type { Job, Recipe, Reply } from './compile.worker';
import { Slim, stagesOf, type Sources } from './slim';

type Descriptor = GPUComputePipelineDescriptor | GPURenderPipelineDescriptor;
interface Request { desc: Descriptor; full: Descriptor; needs?: (GPUBindGroupLayout | undefined)[]; rank: number; cost: number; give: (p: GPUPipelineBase) => void; fail: (e: unknown) => void }

/** Longer than this for one pipeline means that it was not in the cache, milliseconds. */
const SLOW = 40;
const WORKERS = 6;
/** The first picture needs these and the loaders in engine/, everything else can come later. */
const FIRST = /^(?!render\/)|^render\/(terrain|pilot|lighting|sky|post)\//;

/** Replaces the pipeline methods of a device by ones that wait for their turn. */
export class Compiler {
  /** Pipelines that were asked for and are not there yet, first those for the first picture, then the others. */
  readonly open = [0, 0];
  private queue: Request[] = [];
  private probing = false;
  /** Unknown until the first slow pipeline. */
  private parallel: boolean | undefined;
  private lanes: Lane[] = [];
  private sources: Sources = { entries: new WeakMap(), groups: new WeakMap(), code: new WeakMap() };
  private slim?: Slim;
  private compute: GPUDevice['createComputePipelineAsync'];
  private render: GPUDevice['createRenderPipelineAsync'];

  /** `wanted` is what the device was requested with, `slim` whether the browser needs small layouts. */
  constructor(private device: GPUDevice, private wanted: GPUDeviceDescriptor, slim: boolean, private workers = WORKERS) {
    this.compute = device.createComputePipelineAsync.bind(device);
    this.render = device.createRenderPipelineAsync.bind(device);
    const layout = device.createBindGroupLayout.bind(device), group = device.createPipelineLayout.bind(device), module = device.createShaderModule.bind(device);
    const keep = <K extends object, V>(map: WeakMap<K, V>, key: K, value: V) => (map.set(key, value), key);
    Object.assign(device, {
      createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => keep(this.sources.entries, layout(d), [...d.entries]),
      createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => keep(this.sources.groups, group(d), [...d.bindGroupLayouts] as GPUBindGroupLayout[]),
      createShaderModule: (d: GPUShaderModuleDescriptor) => keep(this.sources.code, module(d), d.code),
      createComputePipelineAsync: (d: GPUComputePipelineDescriptor) => this.ask(d),
      createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) => this.ask(d),
    });
    if (slim) this.slim = new Slim(device, this.sources);
  }

  private ask(full: Descriptor) {
    return new Promise((give, fail) => {
      const small = this.slim?.shrink(full);
      const stages = stagesOf(full);
      const r: Request = {
        full, desc: small?.desc ?? full, needs: small?.needs, give, fail,
        rank: stages.some(([, s]) => FIRST.test(s.module.label)) ? 0 : 1,
        cost: (small?.kinds ?? 0) + stages.length,
      };
      this.open[r.rank]++;
      // The long ones first, so that no worker is left with one at the end.
      const at = this.queue.findIndex((q) => q.rank > r.rank || (q.rank === r.rank && q.cost < r.cost));
      this.queue.splice(at < 0 ? this.queue.length : at, 0, r);
      queueMicrotask(() => this.next());
    });
  }

  private next() {
    if (this.parallel === undefined) {
      if (!this.probing && this.queue.length) void this.probe(this.queue.shift()!);
    } else if (this.parallel) {
      // The browser takes them in order. What is needed later must not compete with what is needed now.
      while (this.queue.length && !(this.queue[0].rank && this.open[0])) void this.create(this.queue.shift()!);
    } else {
      const most = Math.min(this.workers, navigator.hardwareConcurrency || 4);
      while (this.queue.length) {
        let lane = this.lanes.find((l) => !l.busy);
        if (!lane && this.lanes.length < most) this.lanes.push((lane = new Lane(this.wanted)));
        if (!lane) break;
        void this.ahead(lane, this.queue.shift()!);
      }
      if (!this.queue.length && this.lanes.every((l) => !l.busy)) for (const l of this.lanes.splice(0)) l.end();
    }
  }

  /** One pipeline alone, and a question that a browser answers at once unless the pipeline holds up everything else. */
  private async probe(r: Request) {
    this.probing = true;
    const done = this.create(r).then(() => 'pipeline');
    this.device.pushErrorScope('internal');
    const answer = this.device.popErrorScope().then(() => 'answer', () => 'answer');
    const first = await Promise.race([done, answer, new Promise<string>((go) => setTimeout(go, SLOW, 'nothing'))]);
    this.probing = false;
    if (first !== 'pipeline') this.parallel = first === 'answer';
    this.next();
  }

  private async create(r: Request) {
    const make = (d: Descriptor): Promise<GPUPipelineBase> => ('compute' in d ? this.compute(d) : this.render(d));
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
      this.open[r.rank]--;
      this.next();
    }
  }

  /** Builds it in a worker, then here. If the worker cannot, it is simply built here. */
  private async ahead(lane: Lane, r: Request) {
    await lane.build(this.recipe(r.desc));
    void this.create(r);
    this.next();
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
  private worker = new Worker(new URL('./compile.worker.ts', import.meta.url), { type: 'module', name: 'compile' });
  private answer: () => void = () => {};
  constructor(wanted: GPUDeviceDescriptor) {
    this.worker.onmessage = (_: MessageEvent<Reply>) => this.answer();
    this.worker.onerror = () => this.answer();
    this.worker.postMessage({ wanted } satisfies Job);
  }
  async build(recipe: Recipe) {
    this.busy = true;
    await new Promise<void>((go) => {
      this.answer = go;
      this.worker.postMessage(recipe satisfies Job);
    });
    this.busy = false;
  }
  end() {
    this.worker.postMessage({ end: true } satisfies Job);
  }
}
