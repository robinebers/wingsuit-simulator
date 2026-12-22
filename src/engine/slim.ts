/**
 * Pipeline layouts that name only the textures a shader uses. For every kind of texture in a layout, used or not, Safari's engine makes
 * Metal's compiler build a C++ class, which takes 0.2 s per kind and shader stage. The large groups that all passes share would add that
 * to nearly every pipeline. So each pipeline gets its own smaller layouts, and when a pass sets a pipeline, the groups it has bound are
 * exchanged for smaller ones with the same resources. Nobody else has to know.
 */
import { Reach, textureKind } from './reach';

const STAGE = { vertex: 1, fragment: 2, compute: 4 } as const;
type StageName = keyof typeof STAGE;
type PipelineDescriptor = GPUComputePipelineDescriptor | GPURenderPipelineDescriptor;
/** For every group its smaller layout and the content of the one it replaces, undefined where the group fits as it is. */
export type Needs = ({ whole: string; small: GPUBindGroupLayout } | undefined)[];

/** What the objects of a device were made from. */
export interface Sources {
  entries: WeakMap<GPUBindGroupLayout, GPUBindGroupLayoutEntry[]>;
  groups: WeakMap<GPUPipelineLayout, GPUBindGroupLayout[]>;
  code: WeakMap<GPUShaderModule, string>;
}

export const stagesOf = (d: PipelineDescriptor) =>
  Object.entries({ compute: (d as GPUComputePipelineDescriptor).compute, vertex: (d as GPURenderPipelineDescriptor).vertex, fragment: (d as GPURenderPipelineDescriptor).fragment })
    .filter(([, s]) => s) as [StageName, GPUProgrammableStage][];

export class Slim {
  private reach = new WeakMap<GPUShaderModule, Reach>();
  private layouts = new Map<string, GPUBindGroupLayout>();
  private needs = new WeakMap<GPUPipelineBase, Needs>();
  private made = new WeakMap<GPUBindGroup, { from: GPUBindGroupDescriptor; small: Map<GPUBindGroupLayout, GPUBindGroup> }>();
  private keys = new WeakMap<GPUBindGroupLayout, string>();
  private createGroup: GPUDevice['createBindGroup'];

  constructor(private device: GPUDevice, private sources: Sources) {
    this.createGroup = device.createBindGroup.bind(device);
    device.createBindGroup = (from) => {
      const g = this.createGroup(from);
      this.made.set(g, { from: { ...from, entries: [...from.entries] }, small: new Map() });
      return g;
    };
    this.watch(GPURenderPassEncoder.prototype);
    this.watch(GPUComputePassEncoder.prototype);
  }

  /** The same pipeline with smaller layouts, and how many kinds of textures its stages use altogether. */
  shrink<D extends PipelineDescriptor>(desc: D): { desc: D; needs?: Needs; kinds: number } {
    const groups = desc.layout === 'auto' ? undefined : this.sources.groups.get(desc.layout);
    if (!groups) return { desc, kinds: 0 };
    const entries = groups.map((g) => this.sources.entries.get(g)!);
    const visible = new Map<string, number>();
    let kinds = 0;
    for (const [name, { module, entryPoint }] of stagesOf(desc)) {
      let reach = this.reach.get(module);
      if (!reach) this.reach.set(module, (reach = new Reach(this.sources.code.get(module)!)));
      const used = reach.bindings(entryPoint, name);
      const mine = new Set(entries.flatMap((list, i) => list.filter((e) => used.has(`${i}.${e.binding}`)).map(textureKind)));
      mine.delete(undefined);
      kinds += mine.size;
      for (const k of mine) visible.set(k!, (visible.get(k!) ?? 0) | STAGE[name]);
    }
    const needs = entries.map((list, i) => {
      const small = list.map((e) => { const k = textureKind(e); return k ? { ...e, visibility: e.visibility & (visible.get(k) ?? 0) } : e; }).filter((e) => e.visibility);
      if (small.length === list.length && small.every((e, n) => e.visibility === list[n].visibility)) return undefined;
      const key = JSON.stringify(small);
      let layout = this.layouts.get(key);
      if (!layout) this.layouts.set(key, (layout = this.device.createBindGroupLayout({ label: `${groups[i].label}, slim`, entries: small })));
      return { whole: this.key(groups[i]), small: layout };
    });
    if (!needs.some(Boolean)) return { desc, kinds };
    return { desc: { ...desc, layout: this.device.createPipelineLayout({ bindGroupLayouts: groups.map((g, i) => needs[i]?.small ?? g) }) }, needs, kinds };
  }

  /** The pipeline made from what shrink() returned. */
  register(pipeline: GPUPipelineBase, needs: Needs | undefined) {
    if (needs) this.needs.set(pipeline, needs);
  }

  /** Two layouts with the same content are the same to WebGPU. */
  private key(layout: GPUBindGroupLayout) {
    let k = this.keys.get(layout);
    if (k === undefined) this.keys.set(layout, (k = JSON.stringify(this.sources.entries.get(layout) ?? null)));
    return k;
  }

  /** The group to bind for a pipeline. One that some earlier pipeline left behind does not fit and stays. */
  private fit(group: GPUBindGroup | null, need: Needs[number]) {
    const m = group && need && this.made.get(group);
    if (!m || this.key(m.from.layout) !== need.whole) return group;
    const layout = need.small;
    let g = m.small.get(layout);
    if (!g) {
      const has = new Set(this.sources.entries.get(layout)!.map((e) => e.binding));
      m.small.set(layout, (g = this.createGroup({ label: m.from.label, layout, entries: [...m.from.entries].filter((e) => has.has(e.binding)) })));
    }
    return g;
  }

  private watch(pass: GPURenderPassEncoder | GPUComputePassEncoder) {
    const fit = this.fit.bind(this), needs = this.needs;
    type Rest = [Iterable<number>?];
    interface Bound { group: GPUBindGroup | null; rest: Rest; set: GPUBindGroup | null }
    interface State { needs?: Needs; bound: Bound[] }
    const states = new WeakMap<object, State>();
    const state = (p: object) => { let s = states.get(p); if (!s) states.set(p, (s = { bound: [] })); return s; };
    const setGroup = pass.setBindGroup as (this: object, i: number, g: GPUBindGroup | null, ...rest: Rest) => undefined;
    const setPipeline = pass.setPipeline as (this: object, p: GPUPipelineBase) => undefined;
    Object.assign(pass, {
      setBindGroup(this: object, i: number, group: GPUBindGroup | null, ...rest: Rest) {
        const s = state(this), set = fit(group, s.needs?.[i]);
        s.bound[i] = { group, rest, set };
        return setGroup.call(this, i, set, ...rest);
      },
      setPipeline(this: object, p: GPUPipelineBase) {
        const s = state(this);
        s.needs = needs.get(p);
        s.bound.forEach((b, i) => {
          const g = fit(b.group, s.needs?.[i]);
          if (g === b.set) return;
          b.set = g;
          setGroup.call(this, i, g, ...b.rest);
        });
        return setPipeline.call(this, p);
      },
    });
  }
}
