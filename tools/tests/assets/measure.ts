/** GPU side measurements: squared error between two textures and timestamp queries. */
export interface ErrorStats { psnr: number; psnrA: number; worstBlockPsnr: number; /** PSNR of r, g, b and a. */ channels: number[]; maxDiff: number; pixels: number; mse: number; }

const code = /* wgsl */ `
struct P { a: vec2u, b: vec2u, size: vec2u, srgbA: u32, srgbB: u32 }
fn enc(c: vec4f) -> vec4f { return vec4f(select(1.055 * pow(c.rgb, vec3f(1.0 / 2.4)) - 0.055, c.rgb * 12.92, c.rgb <= vec3f(0.0031308)), c.a); }
@group(0) @binding(0) var ta: texture_2d<f32>;
@group(0) @binding(1) var tb: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>;
@group(0) @binding(3) var<uniform> U: P;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = (U.size + 15u) / 16u;
  if (any(id.xy >= n)) { return; }
  var s = vec4f(0); var worst = 0.0; var m = 0.0;
  for (var by = 0u; by < 4u; by++) { for (var bx = 0u; bx < 4u; bx++) {
    var e = vec4f(0);
    for (var y = 0u; y < 4u; y++) { for (var x = 0u; x < 4u; x++) {
      let q = id.xy * 16u + vec2u(bx, by) * 4u + vec2u(x, y);
      if (any(q >= U.size)) { continue; }
      var ca = textureLoad(ta, U.a + q, 0); var cb = textureLoad(tb, U.b + q, 0);
      if (U.srgbA == 1u) { ca = enc(ca); }
      if (U.srgbB == 1u) { cb = enc(cb); }
      let d = (ca - cb) * 255.0; e += d * d; m = max(m, max(max(abs(d.x), abs(d.y)), abs(d.z)));
    } }
    s += e; worst = max(worst, e.x + e.y + e.z);
  } }
  o[(id.y * n.x + id.x) * 2u] = s;
  o[(id.y * n.x + id.x) * 2u + 1u] = vec4f(worst, m, 0.0, 0.0);
}`;
const cache = new WeakMap<GPUDevice, GPUComputePipeline>();

/** Compares two views in 8 bit units. Both must be readable as float without filtering. `srgb` marks views that return linear values. */
export async function compare(device: GPUDevice, a: GPUTextureView, b: GPUTextureView, size: [number, number], ao: [number, number] = [0, 0], bo: [number, number] = [0, 0], srgb: [boolean, boolean] = [false, false]): Promise<ErrorStats> {
  let pipe = cache.get(device);
  if (!pipe) {
    const l = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'unfilterable-float' } }, { binding: 1, visibility: 4, texture: { sampleType: 'unfilterable-float' } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } }, { binding: 3, visibility: 4, buffer: {} } ] });
    pipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [l] }), compute: { module: device.createShaderModule({ code }) } });
    cache.set(device, pipe);
  }
  const nx = Math.ceil(size[0] / 16), ny = Math.ceil(size[1] / 16);
  const buf = device.createBuffer({ size: nx * ny * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: nx * ny * 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const u = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const d = new DataView(new ArrayBuffer(32));
  [ao[0], ao[1], bo[0], bo[1], size[0], size[1]].forEach((v, i) => d.setUint32(i * 4, v, true));
  d.setUint32(24, +srgb[0], true); d.setUint32(28, +srgb[1], true);
  device.queue.writeBuffer(u, 0, d.buffer as ArrayBuffer);
  const e = device.createCommandEncoder(), p = e.beginComputePass();
  p.setPipeline(pipe);
  p.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: a }, { binding: 1, resource: b }, { binding: 2, resource: { buffer: buf } }, { binding: 3, resource: { buffer: u } }] }));
  p.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8));
  p.end();
  e.copyBufferToBuffer(buf, 0, read, 0, nx * ny * 32);
  device.queue.submit([e.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const f = new Float32Array(read.getMappedRange());
  const sum = [0, 0, 0, 0];
  let worst = 0, m = 0;
  for (let i = 0; i < f.length; i += 8) { for (let k = 0; k < 4; k++) sum[k] += f[i + k]; if (f[i + 4] > worst) worst = f[i + 4]; if (f[i + 5] > m) m = f[i + 5]; }
  const rgb = sum[0] + sum[1] + sum[2];
  read.destroy(); buf.destroy(); u.destroy();
  const n = size[0] * size[1], db = (x: number) => +(10 * Math.log10(65025 / Math.max(x, 1e-9))).toFixed(3);
  return { psnr: db(rgb / n / 3), psnrA: db(sum[3] / n), channels: sum.map((v) => +db(v / n).toFixed(1)), worstBlockPsnr: db(worst / 48), maxDiff: m, pixels: n, mse: rgb / n / 3 };
}

export const psnrOf = (mse: number) => +(10 * Math.log10(65025 / mse)).toFixed(3);

/** Runs one compute pass and returns its GPU time in ms. */
export async function timedPass(device: GPUDevice, record: (p: GPUComputePassEncoder) => void): Promise<number> {
  const qs = device.createQuerySet({ type: 'timestamp', count: 2 });
  const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const r = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device.createCommandEncoder();
  const p = e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
  record(p); p.end();
  e.resolveQuerySet(qs, 0, 2, b, 0); e.copyBufferToBuffer(b, 0, r, 0, 16);
  device.queue.submit([e.finish()]);
  await r.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(r.getMappedRange());
  const ms = Number(t[1] - t[0]) / 1e6;
  r.destroy(); b.destroy(); qs.destroy();
  return ms;
}
