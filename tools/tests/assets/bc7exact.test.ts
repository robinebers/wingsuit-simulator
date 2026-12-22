/**
 * The encoder writes down the squared error it believes every block has. This test decodes the blocks with the GPU's
 * BC7 hardware and requires the same number for every single block. A wrong partition, anchor, bit offset, rotation or
 * rounding rule cannot pass. The inputs are built so that every mode, partition and rotation gets used.
 */
import shader from '../../../src/engine/assets/bc7.wgsl?raw';
import { type Defines, preprocess } from '../../../src/engine/assets/gpu';
import { errors, makeDevice, readTexture, type TestResult } from './harness';

const N = 1024, B = N / 4;
const PATTERN = [...shader.match(/const PATTERN = array<u32, 64>\(([^)]*)\)/)![1].matchAll(/0x[0-9a-f]+/g)].map((m) => +m[0]);

function rng(seed: number) { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 12), 0x297a2d39); return ((t ^ (t >>> 15)) >>> 0) / 4294967296; }; }
const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));

/** Fills a block-structured image. f returns the 4 channels of texel (x, y) in block b. */
function image(seed: number, f: (r: () => number, b: number) => (x: number, y: number) => number[]) {
  const d = new Uint8Array(N * N * 4), r = rng(seed);
  for (let b = 0; b < B * B; b++) {
    const bx = (b % B) * 4, by = ((b / B) | 0) * 4, g = f(r, b);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) g(x, y).forEach((v, c) => { d[((by + y) * N + bx + x) * 4 + c] = clamp(v); });
  }
  return d;
}
const v4 = (r: () => number, s: number) => [r() * s, r() * s, r() * s, r() * s];

const inputs: Record<string, () => Uint8Array> = {
  noise: () => image(1, (r) => () => v4(r, 255)),
  softNoise: () => image(2, (r) => { const m = v4(r, 255); return () => m.map((v) => v + (r() - 0.5) * 24); }),
  solid: () => image(3, (r) => { const m = v4(r, 256); return () => m; }),
  gradients: () => image(4, (r) => { const m = v4(r, 255), gx = v4(r, 60).map((v) => v - 30), gy = v4(r, 60).map((v) => v - 30); return (x, y) => m.map((v, c) => v + gx[c] * (x - 1.5) + gy[c] * (y - 1.5)); }),
  opaqueNoise: () => image(7, (r) => { const m = v4(r, 255); return () => [...m.map((v) => v + (r() - 0.5) * 60).slice(0, 3), 255]; }),
  // Two different lines, split by partition b % 64.
  partitions: () => image(5, (r, b) => { const p = PATTERN[b % 64], a = v4(r, 255), c = v4(r, 255), da = v4(r, 80).map((v) => v - 40), dc = v4(r, 80).map((v) => v - 40); return (x, y) => { const t = r() * 2 - 1; return ((p >> (y * 4 + x)) & 1 ? a.map((v, k) => v + da[k] * t) : c.map((v, k) => v + dc[k] * t)); }; }),
  // One line plus one channel that does its own thing. The channel changes from block to block.
  rotations: () => image(6, (r, b) => { const m = v4(r, 255), d = v4(r, 120).map((v) => v - 60), k = b & 3; return () => { const t = r() * 2 - 1, u = r() * 2 - 1; return m.map((v, c) => v + (c === k ? u * 90 : d[c] * t)); }; }),
};

export const tests = {
  async bc7exact(q: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const out: Record<string, unknown> = {};
    let ok = true;
    const seen: Record<string, Set<string>> = { opaque: new Set(), alpha: new Set() };
    const src = device.createTexture({ format: 'rgba8unorm', size: [N, N], usage: 0x1f & ~8 });
    const bc = device.createTexture({ format: 'bc7-rgba-unorm', size: [N, N], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC });
    const dec = device.createTexture({ format: 'rgba8unorm', size: [N, N], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    const mk = (extra = 0) => device.createBuffer({ size: B * B * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | extra });
    const blocks = mk(), check = mk(), read = device.createBuffer({ size: B * B * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const u = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(u, 0, new Uint32Array([0, 0, B, B, N - 1, N - 1, 0, B]));
    const decode = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: `
      @group(0) @binding(0) var s: texture_2d<f32>; @group(0) @binding(1) var d: texture_storage_2d<rgba8unorm, write>;
      @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) i: vec3u) { textureStore(d, i.xy, textureLoad(s, i.xy, 0)); }` }) } });
    const dump = q.get('dump');
    const images: { name: string; data: string }[] = [];
    for (const [variant, defs] of Object.entries<Defines>({ opaque: { FREE_P: true, TOP: 8, CHECK: true }, exactAlpha: { TOP: 4, CHECK: true }, alpha: { ALPHA: true, WEIGHTS: 'vec4f(1)', TOP: 8, CHECK: true }, weighted: { ALPHA: true, WEIGHTS: 'vec4f(1, 1, 0.25, 0.25)', TOP: 4, CHECK: true } })) {
      const module = device.createShaderModule({ code: preprocess(shader, defs) });
      const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
      for (const [name, make] of Object.entries(inputs)) {
        const px = make();
        device.queue.writeTexture({ texture: src }, px as Uint8Array<ArrayBuffer>, { bytesPerRow: N * 4 }, [N, N]);
        const e = device.createCommandEncoder();
        const p = e.beginComputePass();
        p.setPipeline(pipe);
        p.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: src.createView() }, { binding: 1, resource: { buffer: blocks } }, { binding: 2, resource: { buffer: u } }, { binding: 3, resource: { buffer: check } }] }));
        p.dispatchWorkgroups(B / 8, B / 8);
        p.end();
        e.copyBufferToTexture({ buffer: blocks, bytesPerRow: B * 16 }, { texture: bc }, [N, N]);
        const p2 = e.beginComputePass();
        p2.setPipeline(decode);
        p2.setBindGroup(0, device.createBindGroup({ layout: decode.getBindGroupLayout(0), entries: [{ binding: 0, resource: bc.createView() }, { binding: 1, resource: dec.createView() }] }));
        p2.dispatchWorkgroups(N / 8, N / 8);
        p2.end();
        e.copyBufferToBuffer(check, 0, read, 0, B * B * 16);
        device.queue.submit([e.finish()]);
        const got = await readTexture(device, dec, 4);
        await read.mapAsync(GPUMapMode.READ);
        const c = new Float32Array(read.getMappedRange().slice(0));
        read.unmap();
        let bad = 0, sum = 0, badAlpha = 0; const badModes: Record<string, number> = {}, modes: Record<string, number> = {};
        for (let b = 0; b < B * B; b++) {
          let err = 0;
          for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
            const o = ((((b / B) | 0) * 4 + y) * N + (b % B) * 4 + x) * 4;
            for (let k = 0; k < (/alpha|weighted/.test(variant) ? 4 : 3); k++) { const d = got[o + k] - px[o + k]; err += d * d * (variant === 'weighted' && k > 1 ? 0.25 : 1); }
            if (variant === 'exactAlpha' && got[o + 3] !== 255) badAlpha++;
            if (variant === 'opaque' && got[o + 3] < 254) badAlpha++;
            if (variant === 'alpha' && name === 'opaqueNoise' && got[o + 3] !== 255) badAlpha++;
          }
          sum += err;
          const mode = `m${c[b * 4 + 1]}`;
          modes[mode] = (modes[mode] ?? 0) + 1;
          seen[/alpha|weighted/.test(variant) ? 'alpha' : 'opaque'].add(`${mode}:${c[b * 4 + 2]}`);
          if (Math.abs(err - c[b * 4]) > 0.5) { bad++; badModes[`${mode}:${c[b * 4 + 2]}`] = (badModes[`${mode}:${c[b * 4 + 2]}`] ?? 0) + 1; }
        }
        out[`${variant} ${name}`] = { blocks: B * B, mismatches: bad, badAlpha, psnr: +(10 * Math.log10(65025 / (sum / (B * B * 16 * (/alpha|weighted/.test(variant) ? 4 : 3))))).toFixed(2), modes, ...(bad ? { badModes } : {}) };
        if (bad || badAlpha) ok = false;
        if (dump) { // hand the raw blocks and the hardware's decode to an independent decoder
          const raw = await readBuffer(device, blocks);
          await fetch(`/dump/${variant}_${name}.blocks`, { method: 'POST', body: raw as Uint8Array<ArrayBuffer> });
          await fetch(`/dump/${variant}_${name}.rgba`, { method: 'POST', body: got as Uint8Array<ArrayBuffer> });
        }
      }
    }
    const cover = (v: string, m: number, n: number) => Array.from({ length: n }, (_, i) => i).filter((i) => !seen[v].has(`m${m}:${i}`));
    const missing = { mode1: cover('opaque', 1, 64), mode3: cover('opaque', 3, 64), mode7: cover('alpha', 7, 64), mode1InAlpha: cover('alpha', 1, 64), mode5: cover('alpha', 5, 4), mode4: cover('alpha', 4, 8) };
    if (Object.values(missing).some((m) => m.length)) ok = false;
    return { ok: ok && !errors.length, errors, unusedPartitionsOrRotations: missing, out, images };
  },
};

async function readBuffer(device: GPUDevice, b: GPUBuffer) {
  const r = device.createBuffer({ size: b.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device.createCommandEncoder(); e.copyBufferToBuffer(b, 0, r, 0, b.size); device.queue.submit([e.finish()]);
  await r.mapAsync(GPUMapMode.READ);
  const d = new Uint8Array(r.getMappedRange().slice(0)); r.destroy(); return d;
}
