import { Compiler } from './compile';

/** Device creation. The targets are Chrome and Safari on Apple Silicon, desktop and phone, so we ask for everything they offer and require the core. */

const REQUIRED: GPUFeatureName[] = ['texture-compression-bc', 'float32-filterable', 'shader-f16'];
const OPTIONAL = [
  'timestamp-query',
  'subgroups',
  'rg11b10ufloat-renderable',
  'bgra8unorm-storage',
  'indirect-first-instance',
  'depth-clip-control',
  'dual-source-blending',
  'float32-blendable',
  'clip-distances',
  'primitive-index',
  'texture-formats-tier1',
  'texture-formats-tier2',
  'subgroup-size-control',
] as GPUFeatureName[];

const LIMITS = [
  'maxTextureDimension2D',
  'maxTextureDimension3D',
  'maxTextureArrayLayers',
  'maxSampledTexturesPerShaderStage',
  'maxStorageBuffersPerShaderStage',
  'maxStorageTexturesPerShaderStage',
  'maxStorageBufferBindingSize',
  'maxBufferSize',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupSizeY',
  'maxColorAttachmentBytesPerSample',
  'maxInterStageShaderVariables',
  'maxVertexAttributes',
] as const;

export class UnsupportedError extends Error {}

/**
 * Says the viewport again before every draw. On chips of the M1 and A14 Safari splits a render pass after 512 index buffer checks, one or
 * two per draw with new meshes, and forgets the viewport then: below full render scale all that follows lands in the wrong place.
 */
function keepViewports() {
  const pass = GPURenderPassEncoder.prototype, { setViewport } = pass;
  const last = new WeakMap<GPURenderPassEncoder, Parameters<typeof setViewport>>();
  pass.setViewport = function (...to) { last.set(this, to); return setViewport.apply(this, to); };
  for (const name of ['draw', 'drawIndexed', 'drawIndirect', 'drawIndexedIndirect'] as const) {
    const draw = pass[name] as (...args: unknown[]) => undefined;
    pass[name] = function (this: GPURenderPassEncoder, ...args: unknown[]) {
      const to = last.get(this);
      if (to) setViewport.apply(this, to);
      return draw.apply(this, args);
    };
  }
}

/** `onCompiled` hears which share of the pipelines for the first picture is there. */
export async function createDevice(onCompiled: (share: number) => void = () => {}): Promise<GPUDevice> {
  if (!navigator.gpu) throw new UnsupportedError('This browser has no WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new UnsupportedError('No WebGPU adapter was found.');
  const missing = REQUIRED.filter((f) => !adapter.features.has(f));
  if (missing.length) throw new UnsupportedError(`This GPU or browser lacks: ${missing.join(', ')}.`);
  const requiredFeatures = [...REQUIRED, ...OPTIONAL.filter((f) => adapter.features.has(f))];
  const requiredLimits: Record<string, number> = {};
  for (const k of LIMITS) {
    const v = (adapter.limits as unknown as Record<string, number>)[k];
    if (v !== undefined) requiredLimits[k] = v;
  }
  const device = await adapter.requestDevice({ label: 'main', requiredFeatures, requiredLimits });
  // Safari's engine, which all browsers on iPhones use. ?compile=safari treats any browser like it.
  const safari = navigator.vendor.startsWith('Apple') || new URLSearchParams(location.search).get('compile') === 'safari';
  if (safari) keepViewports();
  new Compiler(device, { requiredFeatures, requiredLimits }, safari, onCompiled);
  device.addEventListener('uncapturederror', (e) => console.error(`[webgpu] ${(e as GPUUncapturedErrorEvent).error.message}`));
  void device.lost.then((info) => {
    if (info.reason !== 'destroyed') console.error(`[webgpu] device lost: ${info.message}`);
  });
  return device;
}
