/**
 * Creates pipelines in the order in which they are needed. Safari's engine compiles the pipelines of one device strictly one after
 * another, but those of the devices of different workers side by side, and what a worker has compiled is in the system's shader cache
 * for everybody. So there every pipeline is first built in a worker, from a plain description, and then takes this device a moment.
 * Browsers that compile in parallel by themselves never start a worker: the first pipelines show which kind it is.
 */
import type { Job, Module, Recipe, Reply } from './compile.worker';

type Kind = 'compute' | 'render';
interface Request { kind: Kind; desc: GPUComputePipelineDescriptor | GPURenderPipelineDescriptor; rank: number; give: (p: GPUPipelineBase) => void; fail: (e: unknown) => void }

/** Longer than this for one pipeline means that it was not in the cache, milliseconds. */
const SLOW = 40;
const WORKERS = 6;

/** 0 the title picture, 1 the flight, 2 rare things. A pass checks for its pipeline when it is not of the first kind. */
export const rank = (label = '') => (RARE.has(label) ? 2 : FLIGHT.has(label) ? 1 : 0);
const FLIGHT = new Set<string>([]);
const RARE = new Set<string>([]);

/** Replaces the pipeline methods of a device by ones that wait for their turn. */
export class Compiler {
  /** Pipelines that were asked for and are not there yet, per rank. */
  readonly open = [0, 0, 0];
  private queue: Request[] = [];
  private running = 0;
  /** Unknown until the first slow pipeline. */
  private parallel: boolean | undefined;
  private lanes: Lane[] = [];
  readonly stats = { ahead: 0, main: 0 };
  private layouts = new WeakMap<GPUBindGroupLayout, GPUBindGroupLayoutEntry[]>();
  private groups = new WeakMap<GPUPipelineLayout, GPUBindGroupLayout[]>();
  private code = new WeakMap<GPUShaderModule, string>();
  private make: { compute: GPUDevice['createComputePipelineAsync']; render: GPUDevice['createRenderPipelineAsync'] };

  constructor(private device: GPUDevice, private wanted: GPUDeviceDescriptor, private workers = WORKERS) {
    this.make = { compute: device.createComputePipelineAsync.bind(device), render: device.createRenderPipelineAsync.bind(device) };
    const layout = device.createBindGroupLayout.bind(device), group = device.createPipelineLayout.bind(device), module = device.createShaderModule.bind(device);
    const keep = <K extends object, V>(map: WeakMap<K, V>, key: K, value: V) => (map.set(key, value), key);
    Object.assign(device, {
      createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => keep(this.layouts, layout(d), [...d.entries]),
      createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => keep(this.groups, group(d), [...d.bindGroupLayouts] as GPUBindGroupLayout[]),
      createShaderModule: (d: GPUShaderModuleDescriptor) => keep(this.code, module(d), d.code),
      createComputePipelineAsync: (d: GPUComputePipelineDescriptor) => this.ask('compute', d),
      createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) => this.ask('render', d),
    });
  }

  private ask(kind: Kind, desc: Request['desc']) {
    return new Promise((give, fail) => {
      const r: Request = { kind, desc, rank: rank(desc.label), give, fail };
      this.open[r.rank]++;
      const at = this.queue.findIndex((q) => q.rank > r.rank);
      this.queue.splice(at < 0 ? this.queue.length : at, 0, r);
      queueMicrotask(() => this.next());
    });
  }

  private next() {
    if (this.parallel === undefined) {
      if (!this.running && this.queue.length) void this.probe(this.queue.shift()!);
      return;
    }
    if (this.parallel) {
      // The browser takes them in order. What is needed later must not compete with what is needed now.
      while (this.queue.length && !this.open.slice(0, this.queue[0].rank).some(Boolean)) void this.create(this.queue.shift()!);
      return;
    }
    if (!this.lanes.length && this.queue.length) this.lanes = Array.from({ length: Math.min(this.workers, navigator.hardwareConcurrency || 4, this.queue.length) }, () => new Lane(this.wanted));
    for (const lane of this.lanes) if (!lane.busy && this.queue.length) void this.ahead(lane, this.queue.shift()!);
    if (!this.queue.length && this.lanes.every((l) => !l.busy)) for (const l of this.lanes.splice(0)) l.end();
  }

  /** One pipeline alone, and a question that a browser answers at once unless the pipeline holds up everything else. */
  private async probe(r: Request) {
    this.running++;
    const done = this.create(r);
    this.device.pushErrorScope('internal');
    const answer = this.device.popErrorScope().then(() => 'answer', () => 'answer');
    const first = await Promise.race([done.then(() => 'pipeline'), answer, new Promise<string>((go) => setTimeout(go, SLOW, 'nothing'))]);
    this.running--;
    if (first === 'answer') this.parallel = true;
    if (first === 'nothing') this.parallel = false;
    this.next();
  }

  private async create(r: Request) {
    try {
      r.give(await (this.make[r.kind] as (d: Request['desc']) => Promise<GPUPipelineBase>)(r.desc));
    } catch (e) {
      r.fail(e);
    } finally {
      this.open[r.rank]--;
      this.next();
    }
  }

  /** Builds it in a worker, then here. If the worker cannot, it is simply built here. */
  private async ahead(lane: Lane, r: Request) {
    let t = performance.now();
    await lane.build(this.recipe(r));
    this.stats.ahead += performance.now() - t;
    t = performance.now();
    void this.create(r).then(() => { this.stats.main += performance.now() - t; });
    this.next();
  }

  private recipe({ kind, desc }: Request): Recipe {
    const modules = new Map<GPUShaderModule, Module>();
    const stage = <T extends GPUProgrammableStage>(s: T) => {
      if (!modules.has(s.module)) modules.set(s.module, { code: this.code.get(s.module)! });
      return { ...s, module: [...modules.keys()].indexOf(s.module) };
    };
    const { layout } = desc;
    const plain = kind === 'compute'
      ? { compute: stage((desc as GPUComputePipelineDescriptor).compute) }
      : { ...desc, vertex: stage((desc as GPURenderPipelineDescriptor).vertex), ...((desc as GPURenderPipelineDescriptor).fragment && { fragment: stage((desc as GPURenderPipelineDescriptor).fragment!) }) };
    return {
      pipeline: { ...plain, layout: undefined } as Recipe['pipeline'],
      groups: layout === 'auto' ? null : this.groups.get(layout)!.map((g) => this.layouts.get(g)!),
      modules: [...modules.values()],
    };
  }
}

/** A worker with its own device. */
class Lane {
  busy = false;
  private worker = new Worker(new URL('./compile.worker.ts', import.meta.url), { type: 'module' });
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
