/** Shared helpers of the asset tests: device creation, a main thread stall meter, GPU memory accounting, readback. */
export interface TestResult {
  ok: boolean;
  images?: { name: string; data: string }[];
  [k: string]: unknown;
}

export async function makeDevice(extra: Partial<GPUDeviceDescriptor> = {}): Promise<GPUDevice> {
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!a) throw new Error('no adapter');
  const want: GPUFeatureName[] = ['texture-compression-bc', 'texture-formats-tier1', 'texture-formats-tier2', 'shader-f16', 'subgroups', 'timestamp-query', 'float32-filterable'] as GPUFeatureName[];
  const lim: Record<string, number> = {};
  for (const k of ['maxTextureDimension2D', 'maxBufferSize', 'maxStorageBufferBindingSize', 'maxStorageTexturesPerShaderStage', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxTextureArrayLayers'] as const) lim[k] = a.limits[k];
  const d = await a.requestDevice({ requiredFeatures: want.filter((f) => a.features.has(f)), requiredLimits: lim, ...extra });
  d.addEventListener('uncapturederror', (e) => { errors.push((e as GPUUncapturedErrorEvent).error.message); console.error((e as GPUUncapturedErrorEvent).error.message); });
  return d;
}
export const errors: string[] = [];

/**
 * Longest time the main thread was busy without returning to its event loop, measured with a message ping that runs all
 * the time. A gap can contain several short tasks, so the number is an upper bound for one task.
 */
export class StallMeter {
  private ch = new MessageChannel();
  private last = 0;
  private on = false;
  max = 0; over4 = 0; over8 = 0; total = 0;
  worst: { at: number; ms: number }[] = [];
  private t0 = 0;
  start() {
    this.on = true; this.last = this.t0 = performance.now();
    this.ch.port1.onmessage = () => {
      const n = performance.now(), g = n - this.last;
      if (g > this.max) this.max = g;
      if (g > 1) this.total += g;
      if (g > 4) { this.over4++; this.worst.push({ at: Math.round(this.last - this.t0), ms: +g.toFixed(1) }); }
      if (g > 8) this.over8++;
      this.last = n;
      if (this.on) this.ch.port2.postMessage(0);
    };
    this.ch.port2.postMessage(0);
    return this;
  }
  stop() {
    this.on = false;
    this.worst.sort((a, b) => b.ms - a.ms);
    return { maxStallMs: +this.max.toFixed(1), over4ms: this.over4, over8ms: this.over8, busyMs: Math.round(this.total), worst: this.worst.slice(0, 6) };
  }
}

export const stats = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y);
  return { n: s.length, min: +s[0].toFixed(2), med: +s[s.length >> 1].toFixed(2), max: +s[s.length - 1].toFixed(2), sum: +s.reduce((x, y) => x + y, 0).toFixed(1) };
};

export const nextTask = () => new Promise<void>((r) => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });

/** Copies one mip of one layer back to the CPU. `bytesPerBlock` for 1x1 blocks unless `block` is 4. */
export async function readTexture(device: GPUDevice, texture: GPUTexture, bytesPerBlock: number, o: { mip?: number; layer?: number; x?: number; y?: number; w?: number; h?: number; block?: number } = {}): Promise<Uint8Array> {
  const mip = o.mip ?? 0, block = o.block ?? 1;
  const w = o.w ?? Math.max(1, texture.width >> mip), h = o.h ?? Math.max(1, texture.height >> mip);
  const bw = Math.ceil(w / block), bh = Math.ceil(h / block);
  const row = Math.ceil((bw * bytesPerBlock) / 256) * 256;
  const buf = device.createBuffer({ size: row * bh, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device.createCommandEncoder();
  e.copyTextureToBuffer({ texture, mipLevel: mip, origin: [o.x ?? 0, o.y ?? 0, o.layer ?? 0] }, { buffer: buf, bytesPerRow: row, rowsPerImage: bh }, [bw * block, bh * block]);
  device.queue.submit([e.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange()), out = new Uint8Array(bw * bytesPerBlock * bh);
  for (let y = 0; y < bh; y++) out.set(src.subarray(y * row, y * row + bw * bytesPerBlock), y * bw * bytesPerBlock);
  buf.destroy();
  return out;
}

const TEXEL: Record<string, number> = { r8uint: 1, r8unorm: 1, r16unorm: 2, rg16unorm: 4, rgba8unorm: 4, 'rgba8unorm-srgb': 4, rgb10a2unorm: 4, r32float: 4, rgba16float: 8, rgba32float: 16, 'bc7-rgba-unorm': 1, 'bc7-rgba-unorm-srgb': 1, 'bc5-rg-unorm': 1, 'bc4-r-unorm': 0.5 };

/** Counts the bytes of all live textures and buffers that are created on this device from now on. */
export function trackMemory(device: GPUDevice) {
  const m = { live: 0, peak: 0, left: () => [...alive.values()], reset() { m.peak = m.live; } };
  const alive = new Map<object, string>();
  const track = <T extends { destroy(): undefined }>(r: T, bytes: number, name: string): T => {
    m.live += bytes; m.peak = Math.max(m.peak, m.live); alive.set(r, `${name} ${(bytes / 1e6).toFixed(1)} MB`);
    const destroy = r.destroy.bind(r);
    r.destroy = () => { if (alive.delete(r)) m.live -= bytes; return destroy(); };
    return r;
  };
  const ct = device.createTexture.bind(device), cb = device.createBuffer.bind(device);
  device.createTexture = (d) => {
    const t = ct(d);
    let n = 0;
    for (let i = 0; i < t.mipLevelCount; i++) n += Math.max(1, t.width >> i) * Math.max(1, t.height >> i) * t.depthOrArrayLayers;
    if (!(t.format in TEXEL)) throw new Error(`size of ${t.format}?`);
    return track(t, n * TEXEL[t.format], t.label);
  };
  device.createBuffer = (d) => track(cb(d), d.size, d.label ?? 'buffer');
  return m;
}
