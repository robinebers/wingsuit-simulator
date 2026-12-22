/** Builds pipelines on a device of its own, only so that the system's shader cache knows them. See compile.ts. */
export interface Module { code: string }
/** A pipeline as plain data: modules are numbers in `modules`, the layout is a list of bind group layouts, null for 'auto'. */
export interface Recipe { pipeline: Record<string, unknown>; groups: GPUBindGroupLayoutEntry[][] | null; modules: Module[] }
export type Job = { wanted: GPUDeviceDescriptor } | Recipe | { end: true };
export type Reply = { ok: boolean };

let device: Promise<GPUDevice | undefined> | undefined;

async function open(wanted: GPUDeviceDescriptor) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  return adapter?.requestDevice(wanted);
}

async function build({ pipeline, groups, modules }: Recipe) {
  const d = await device;
  if (!d) return false;
  const made = modules.map(({ code }) => d.createShaderModule({ code }));
  const layout = groups ? d.createPipelineLayout({ bindGroupLayouts: groups.map((entries) => d.createBindGroupLayout({ entries })) }) : 'auto';
  const stage = (s: unknown) => { const p = s as { module: number }; return { ...p, module: made[p.module] }; };
  const { compute, vertex, fragment, ...rest } = pipeline;
  if (compute) await d.createComputePipelineAsync({ layout, compute: stage(compute) });
  else await d.createRenderPipelineAsync({ ...rest, layout, vertex: stage(vertex), ...(fragment ? { fragment: stage(fragment) } : {}) } as GPURenderPipelineDescriptor);
  return true;
}

onmessage = async ({ data }: MessageEvent<Job>) => {
  if ('wanted' in data) {
    device = open(data.wanted).catch(() => undefined);
  } else if ('end' in data) {
    (await device)?.destroy();
    close();
  } else {
    postMessage({ ok: await build(data).catch(() => false) } satisfies Reply);
  }
};
