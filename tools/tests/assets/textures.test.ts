/** Layer arrays, single textures, mip filters and the BC4/BC5 encoders. */
import * as assets from '../../../src/engine/assets';
import { loadStrips } from '../../../src/engine/assets/finer';
import { errors, makeDevice, readTexture, StallMeter, type TestResult, trackMemory } from './harness';

const D = '/testdata/';
const db = (mse: number) => +(10 * Math.log10(65025 / Math.max(mse, 1e-9))).toFixed(2);
const srgb = (v: number) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);
const linear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);

/** Decodes one mip of a compressed texture through the GPU into 8 bit rgba, or floats with `raw`. */
async function decode(device: GPUDevice, t: GPUTexture, mip = 0, layer = 0): Promise<Float32Array> {
  const w = Math.max(1, t.width >> mip), h = Math.max(1, t.height >> mip);
  const out = device.createTexture({ format: 'rgba32float', size: [w, h], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const pipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: `
    @group(0) @binding(0) var s: texture_2d<f32>; @group(0) @binding(1) var d: texture_storage_2d<rgba32float, write>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) i: vec3u) { textureStore(d, i.xy, textureLoad(s, i.xy, 0)); }` }) } });
  const e = device.createCommandEncoder(), p = e.beginComputePass();
  p.setPipeline(pipe);
  p.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 }) }, { binding: 1, resource: out.createView() }] }));
  p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
  p.end();
  device.queue.submit([e.finish()]);
  const r = new Float32Array((await readTexture(device, out, 16)).buffer as ArrayBuffer);
  out.destroy();
  return r;
}

/** The image's bytes, straight from the browser's decoder through an uncompressed texture. */
async function original(device: GPUDevice, file: string): Promise<Uint8Array> {
  const b = await createImageBitmap(await (await fetch(D + file)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const t = device.createTexture({ format: 'rgba8unorm', size: [b.width, b.height], usage: 0x1f & ~8 });
  device.queue.copyExternalImageToTexture({ source: b }, { texture: t }, [b.width, b.height]);
  const r = await readTexture(device, t, 4);
  t.destroy();
  return r;
}

const psnr = (a: ArrayLike<number>, b: ArrayLike<number>, scaleA: number, scaleB: number, channels: number[]) => {
  let s = 0, n = 0;
  for (let i = 0; i < a.length; i += 4) for (const c of channels) { const d = a[i + c] * scaleA - b[i + c] * scaleB; s += d * d; n++; }
  return db(s / n);
};

export const tests = {
  /** Material layers: quality of mip 0, and every mip of the normal maps against a double precision reference. */
  async layers(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const memory = trackMemory(device);
    const set = p.get('set') ?? 'real'; // real scans, or `mat` for synthetic noise with four unrelated channels
    const files = (k: string) => [0, 1, 2, 3].map((i) => `${set}_${k}_${i}.png`);
    const meter = new StallMeter(), t0 = performance.now();
    if (!p.has('quiet')) meter.start();
    const [nra, dh] = await Promise.all([
      assets.loadLayerArray(device, files('nra'), { kind: 'normal-rough-ao', base: D }),
      assets.loadLayerArray(device, files('dh'), { kind: 'detail-height', base: D }),
    ]);
    const ms = Math.round(performance.now() - t0), stall = meter.stop(), resident = memory.live;
    const head = { ms, stall, residentMB: Math.round(resident / 1e6), peakTemporaryMB: Math.round((memory.peak - resident) / 1e6), left: memory.left() };
    if (p.has('fast')) return { ok: !errors.length, errors, ...head };
    const problems: string[] = [], q: Record<string, unknown> = {};
    for (let i = 0; i < 4; i++) {
      const [a, b] = [await original(device, `${set}_nra_${i}.png`), await original(device, `${set}_dh_${i}.png`)];
      const [da, dc] = [await decode(device, nra, 0, i), await decode(device, dh, 0, i)];
      q[`layer ${i}`] = { normal: psnr(da, a, 255, 1, [0, 1]), rough: psnr(da, a, 255, 1, [2]), ao: psnr(da, a, 255, 1, [3]), detail: psnr(dc, b, 255, 1, [0, 1, 2]), height: psnr(dc, b, 255, 1, [3]) };
      if (i) continue;
      // Reference for the normal mips: box means of unit normals, alpha² and occlusion from mip 0, in doubles.
      let w = 2048, n = new Float64Array(w * w * 5);
      for (let k = 0; k < w * w; k++) {
        const x = a[k * 4] / 127.5 - 1, y = a[k * 4 + 1] / 127.5 - 1;
        n.set([x, y, Math.sqrt(Math.max(0, 1 - x * x - y * y)), (a[k * 4 + 2] / 255) ** 4, a[k * 4 + 3] / 255], k * 5);
      }
      const mips: Record<string, unknown> = {};
      for (let mip = 1; mip < nra.mipLevelCount; mip++) {
        const v = w >> 1, m = new Float64Array(v * v * 5), want = new Float64Array(v * v * 4);
        for (let y = 0; y < v; y++) for (let x = 0; x < v; x++) {
          for (let c = 0; c < 5; c++) m[(y * v + x) * 5 + c] = (n[(2 * y * w + 2 * x) * 5 + c] + n[(2 * y * w + 2 * x + 1) * 5 + c] + n[((2 * y + 1) * w + 2 * x) * 5 + c] + n[((2 * y + 1) * w + 2 * x + 1) * 5 + c]) / 4;
          const o = (y * v + x) * 5, r = Math.hypot(m[o], m[o + 1], m[o + 2]);
          want.set([(m[o] / r) * 0.5 + 0.5, (m[o + 1] / r) * 0.5 + 0.5, Math.min(1, m[o + 3] + (2 * (1 - r)) / r) ** 0.25, m[o + 4]], (y * v + x) * 4);
        }
        const got = await decode(device, nra, mip, 0);
        const s = { normal: psnr(got, want, 255, 255, [0, 1]), rough: psnr(got, want, 255, 255, [2]), ao: psnr(got, want, 255, 255, [3]) };
        if (mip < 6) mips[mip] = s;
        if (set === 'real' && Math.min(s.normal, s.rough, s.ao) < 25) problems.push(`mip ${mip} ${JSON.stringify(s)}`);
        n = m; w = v;
      }
      q.normalMips = mips;
    }
    return { ok: !errors.length && !problems.length, problems, errors, ...head, q };
  },

  /** Several pictures in one queue, with enough time for all of them in every call, against each of them alone. */
  async queue(): Promise<TestResult> {
    const device = await makeDevice();
    const problems: string[] = [];
    for (const [format, kind] of [['bc7-normals', 'nra'], ['bc7', 'dh'], ['bc7-opaque', 'dh']] as const) {
      const o = { format, srgb: false, size: 2048, mips: 12, wrap: true };
      const make = (layers: number) => device.createTexture({ format: assets.blockTextureFormat(format, false), size: [2048, 2048, layers], mipLevelCount: 12, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC });
      const load = (i: number) => loadStrips(`${D}real_${kind}_${i}.png`, [2048, 2048]);
      const fill = async (texture: GPUTexture, files: number[]) => {
        const encoder = await assets.GradualEncoder.create(device, o);
        const strips = await Promise.all(files.map(load));
        const done = Promise.all(strips.map((s, layer) => encoder.add(s, texture, { layer })));
        while (encoder.pending) {
          const e = device.createCommandEncoder();
          encoder.encode(e, 1000);
          device.queue.submit([e.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        await done;
        encoder.destroy();
      };
      const all = make(4);
      await fill(all, [0, 1, 2, 3]);
      for (let layer = 0; layer < 4; layer++) {
        const alone = make(1);
        await fill(alone, [layer]);
        for (let mip = 0; mip < 12; mip++) {
          const [a, b] = await Promise.all([readTexture(device, all, 16, { mip, layer, block: 4 }), readTexture(device, alone, 16, { mip, block: 4 })]);
          if (a.some((v, i) => v !== b[i])) problems.push(`${format}: layer ${layer} differs in mip ${mip}`);
        }
        alone.destroy();
      }
      all.destroy();
    }
    return { ok: !problems.length && !errors.length, problems, errors };
  },

  /** loadTexture in every variant, checked by exact bytes, known answers and PSNR. */
  async textures(): Promise<TestResult> {
    const device = await makeDevice();
    const bad: string[] = [], out: Record<string, unknown> = {};
    const usage = GPUTextureUsage.COPY_SRC;
    const want = new Uint8Array(await (await fetch(`${D}exact_rgba.bin`)).arrayBuffer());
    // Uncompressed data must arrive bit for bit, also where alpha is 0.
    for (const f of ['exact_rgba.png', 'exact_rgba.webp']) {
      const t = await assets.loadTexture(device, f, { base: D, srgb: false, usage });
      const got = await readTexture(device, t, 4);
      const wrong = got.reduce((s, v, i) => s + +(v !== want[i]), 0);
      out[`${f} wrong bytes`] = wrong;
      if (wrong || t.mipLevelCount !== 9 || t.format !== 'rgba8unorm') bad.push(f);
    }
    // One texel wide stripes of black and white: half the light, which is 188 in sRGB and 128 in linear data.
    const c = new OffscreenCanvas(256, 256), x = c.getContext('2d')!;
    for (let i = 0; i < 256; i++) { x.fillStyle = i & 1 ? '#fff' : '#000'; x.fillRect(i, 0, 1, 256); }
    const stripes = URL.createObjectURL(await c.convertToBlob({ type: 'image/png' }));
    for (const [name, o, value] of [
      ['srgb', { srgb: true }, 188], ['linear', { srgb: false }, 128], ['srgb bc7', { srgb: true, compress: 'bc7' }, 188], ['srgb bc7-opaque', { srgb: true, compress: 'bc7-opaque' }, 188],
      ['linear bc7', { srgb: false, compress: 'bc7' }, 128], ['linear bc4', { srgb: false, compress: 'bc4' }, 128], ['linear r8', { srgb: false, format: 'r8unorm' }, 128],
    ] as [string, assets.TextureOptions, number][]) {
      const t = await assets.loadTexture(device, stripes, { ...o, wrap: true });
      const v = await decode(device, t, 2), r = t.format.endsWith('srgb') ? srgb(v[0]) * 255 : v[0] * 255;
      out[`stripes ${name}`] = +r.toFixed(1);
      if (Math.abs(r - value) > 1.6) bad.push(`stripes ${name}`);
    }
    // Odd sizes work without compression and are refused with it.
    const odd = new OffscreenCanvas(301, 77); odd.getContext('2d')!.fillRect(0, 0, 301, 77);
    const oddUrl = URL.createObjectURL(await odd.convertToBlob());
    const o = await assets.loadTexture(device, oddUrl, {});
    if (o.width !== 301 || o.mipLevelCount !== 9) bad.push('odd size');
    await assets.loadTexture(device, oddUrl, { compress: 'bc7' }).then(() => bad.push('odd size accepted'), (e) => { out.oddMessage = e.message.replace(/blob:.*/, 'blob)'); });
    // BC5 and BC4 on real channels, BC7 on real colour.
    const nra = await original(device, 'real_nra_0.png');
    const t5 = await assets.loadTexture(device, 'real_nra_0.png', { base: D, srgb: false, compress: 'bc5' });
    out['bc5 normal xy'] = psnr(await decode(device, t5), nra, 255, 1, [0, 1]);
    const t4 = await assets.loadTexture(device, 'real_nra_0.png', { base: D, srgb: false, compress: 'bc4' });
    out['bc4 normal x'] = psnr(await decode(device, t4), nra, 255, 1, [0]);
    const photo = await original(device, 'color_L0_3_3.webp');
    for (const compress of ['bc7', 'bc7-opaque'] as const) {
      const t7 = await assets.loadTexture(device, 'color_L0_3_3.webp', { base: D, compress });
      const v = (await decode(device, t7)).map((q, i) => ((i & 3) === 3 ? q : srgb(q)));
      out[`${compress} photo`] = psnr(v, photo, 255, 1, [0, 1, 2]);
      let low = 1; for (let i = 3; i < v.length; i += 4) low = Math.min(low, v[i]);
      out[`${compress} lowest alpha`] = +(low * 255).toFixed(2);
      if (compress === 'bc7' && low !== 1) bad.push('alpha');
    }
    if ((out['bc5 normal xy'] as number) < 41 || (out['bc4 normal x'] as number) < 41 || (out['bc7 photo'] as number) < 45) bad.push('quality');
    return { ok: !bad.length && !errors.length, bad, errors, out };
  },

  /** Reduction quality on a zone plate: what is above the new resolution limit must vanish and the rest must stay. */
  async filter(): Promise<TestResult> {
    const device = await makeDevice();
    const n = 512, src = new Float32Array(n * n * 4), out: Record<string, unknown> = {};
    // Frequency grows with the radius up to 0.5 cycles per texel at the middle of the edges.
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const r2 = (x - n / 2) ** 2 + (y - n / 2) ** 2; src.fill(0.5 + 0.5 * Math.cos((Math.PI * r2) / n), (y * n + x) * 4, (y * n + x) * 4 + 4); }
    for (const filter of ['sharp', 'average'] as const) {
      const t = device.createTexture({ format: 'rgba32float', size: [n, n], mipLevelCount: 2, usage: 0x17 });
      device.queue.writeTexture({ texture: t }, src, { bytesPerRow: n * 16 }, [n, n]);
      await assets.generateMips(device, t, { filter });
      const m = new Float32Array((await readTexture(device, t, 16, { mip: 1 })).buffer as ArrayBuffer), w = n / 2;
      let keep = 0, kn = 0, alias = 0, an = 0;
      for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) {
        const dx = 2 * x + 0.5 - n / 2, dy = 2 * y + 0.5 - n / 2, r2 = dx * dx + dy * dy, f = Math.sqrt(r2) / n; // cycles per source texel
        const v = m[(y * w + x) * 4];
        if (f < 0.17) { keep += (v - (0.5 + 0.5 * Math.cos((Math.PI * r2) / n))) ** 2; kn++; }
        if (f > 0.33 && f < 0.5) { alias += (v - 0.5) ** 2; an++; }
      }
      out[filter] = { errorInPassband: +Math.sqrt(keep / kn).toFixed(4), aliasLeft: +Math.sqrt(alias / an).toFixed(4) };
    }
    const a = out as Record<string, { errorInPassband: number; aliasLeft: number }>;
    return { ok: !errors.length && a.sharp.errorInPassband < a.average.errorInPassband && a.sharp.aliasLeft < a.average.aliasLeft, errors, out };
  },

  /** The BC4 encoder against the best possible encoding: all 65536 pairs of ends, tried one by one on the CPU. */
  async bc4best(): Promise<TestResult> {
    const device = await makeDevice();
    const n = 128, px = new Uint8Array(n * n);
    let s = 1;
    const r = () => { s = (Math.imul(s, 48271) >>> 0) % 2147483647; return s / 2147483647; };
    // In turn: noise, gradients, two values with noise, values that touch 0 and 255, one value, almost one value.
    for (let b = 0; b < (n / 4) ** 2; b++) {
      const kind = b % 6, base = r() * 255, gx = r() * 40 - 20, gy = r() * 40 - 20, other = r() * 255, amp = r() * 120;
      for (let i = 0; i < 16; i++) {
        const v = [base + (r() - 0.5) * amp, base + gx * (i & 3) + gy * (i >> 2) + r() * 4, (r() < 0.5 ? base : other) + r() * 6, r() < 0.3 ? 0 : r() < 0.4 ? 255 : base + r() * 30, b % 256, (b % 256) + r() * 3][kind];
        px[((b / (n / 4) | 0) * 4 + (i >> 2)) * n + (b % (n / 4)) * 4 + (i & 3)] = Math.max(0, Math.min(255, Math.round(v)));
      }
    }
    const src = device.createTexture({ format: 'r8unorm', size: [n, n], usage: 0x7 });
    device.queue.writeTexture({ texture: src }, px, { bytesPerRow: n }, [n, n]);
    const enc = await assets.BlockEncoder.create(device, 'bc4');
    const t = assets.createBlockTexture(device, 'bc4', 'bc4-r-unorm', n, n, 1, 1), blocks = enc.createBuffer(n, n);
    const e = device.createCommandEncoder();
    enc.encode(e, src.createView(), { w: n, h: n }, blocks, { texture: t });
    device.queue.submit([e.finish()]);
    const got = await decode(device, t);
    const kinds = ['noise', 'gradient', 'two values', 'touches 0 and 255', 'one value', 'almost one value'], ours = kinds.map(() => 0), best = kinds.map(() => 0);
    let worst = 1; const bad: { ratio: number; [k: string]: unknown }[] = [];
    for (let b = 0; b < (n / 4) ** 2; b += 1 + (b % 24 === 23 ? 40 : 0)) { // a sample of the blocks
      const x = Array.from({ length: 16 }, (_, i) => ((b / (n / 4) | 0) * 4 + (i >> 2)) * n + (b % (n / 4)) * 4 + (i & 3));
      const mine = x.reduce((a, k) => a + (got[k * 4] * 255 - px[k]) ** 2, 0);
      let least = Infinity, ends: number[] = [];
      const p = new Float64Array(8);
      for (let a = 0; a < 256; a++) for (let c = 0; c < 256; c++) {
        p[0] = a; p[1] = c;
        if (a > c) for (let i = 1; i < 7; i++) p[i + 1] = ((7 - i) * a + i * c) / 7;
        else { for (let i = 1; i < 5; i++) p[i + 1] = ((5 - i) * a + i * c) / 5; p[6] = 0; p[7] = 255; }
        let err = 0;
        for (let i = 0; i < 16 && err < least; i++) { let m = Infinity; for (let k = 0; k < 8; k++) { const d = (p[k] - px[x[i]]) ** 2; if (d < m) m = d; } err += m; }
        if (err < least) { least = err; ends = [a, c]; }
      }
      ours[b % 6] += mine; best[b % 6] += least;
      if (least > 8) worst = Math.max(worst, mine / least);
      if (mine > least + 4) bad.push({ ratio: mine / Math.max(least, 0.01), kind: b % 6, mine: +mine.toFixed(1), least: +least.toFixed(1), ends, px: x.map((k) => px[k]).join(' ') });
    }
    // One value in the whole block has to come back exactly, for all 256 values.
    const flat = new Uint8Array(64 * 64 * 4).map((_, i) => { const p = i >> 2; return ((p >> 8) << 4) | ((p & 63) >> 2); });
    const st = device.createTexture({ format: 'rg8unorm', size: [64, 64], usage: 0x7 });
    device.queue.writeTexture({ texture: st }, flat.filter((_, i) => (i & 3) < 2), { bytesPerRow: 128 }, [64, 64]);
    const enc5 = await assets.BlockEncoder.create(device, 'bc5'), t5 = assets.createBlockTexture(device, 'bc5', 'bc5-rg-unorm', 64, 64, 1, 1), b5 = enc5.createBuffer(64, 64), e5 = device.createCommandEncoder();
    enc5.encode(e5, st.createView(), { w: 64, h: 64 }, b5, { texture: t5 });
    device.queue.submit([e5.finish()]);
    const d5 = await decode(device, t5);
    let wrongFlat = 0;
    for (let i = 0; i < 64 * 64; i++) for (const c of [0, 1]) if (Math.abs(d5[i * 4 + c] * 255 - flat[i * 4]) > 0.01) wrongFlat++;
    const loss = Object.fromEntries(kinds.map((k, i) => [k, { ours: +ours[i].toFixed(1), best: +best[i].toFixed(1), dB: +(10 * Math.log10((ours[i] + 0.1) / (best[i] + 0.1))).toFixed(3) }]));
    return { ok: !errors.length && !wrongFlat && Object.values(loss).every((l) => l.dB < 0.3 || l.ours - l.best < 2), errors, wrongFlat, loss, worstBlock: +worst.toFixed(2), worstBlocks: bad.sort((a, b) => b.ratio - a.ratio).slice(0, 6) };
  },

  /** What more memory would buy for packed normal maps: BC5 (8 bits per texel for two channels) next to BC7 (for four). */
  async bc5real(): Promise<TestResult> {
    const device = await makeDevice(), out: Record<string, unknown> = {};
    for (let i = 0; i < 4; i++) {
      const f = `real_nra_${i}.png`, px = await original(device, f), row: Record<string, unknown> = {};
      for (const compress of ['bc5', 'bc7'] as const) {
        const t = await assets.loadTexture(device, f, { base: D, srgb: false, compress, mips: false }), v = await decode(device, t);
        row[compress] = { normal: psnr(v, px, 255, 1, [0, 1]), ...(compress === 'bc7' ? { rough: psnr(v, px, 255, 1, [2]), ao: psnr(v, px, 255, 1, [3]) } : {}) };
        // Angle between the original and the compressed normal, what shading sees.
        let sum = 0, worst = 0;
        for (let k = 0; k < px.length; k += 4) {
          const n = (x: number, y: number) => { const z = Math.sqrt(Math.max(0, 1 - x * x - y * y)), l = Math.hypot(x, y, z); return [x / l, y / l, z / l]; };
          const a = n(px[k] / 127.5 - 1, px[k + 1] / 127.5 - 1), b = n(v[k] * 2 - 1, v[k + 1] * 2 - 1);
          const e = Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])) * 57.2958;
          sum += e; worst = Math.max(worst, e);
        }
        Object.assign(row[compress] as object, { meanDegrees: +(sum / (px.length / 4)).toFixed(2), worstDegrees: +worst.toFixed(1) });
        if (compress === 'bc5') { // the block that is off the most, next to what the encoder was given
          let top = 0, at = 0, c = 0, total = 0; const W = 2048, errs: number[] = [];
          for (let b = 0; b < (W / 4) ** 2; b++) for (const k of [0, 1]) {
            let e = 0;
            for (let j = 0; j < 16; j++) { const o = ((((b / (W / 4)) | 0) * 4 + (j >> 2)) * W + (b % (W / 4)) * 4 + (j & 3)) * 4 + k; e += (v[o] * 255 - px[o]) ** 2; }
            total += e; errs.push(e);
            if (e > top) { top = e; at = b; c = k; }
          }
          errs.sort((x, y) => y - x);
          const list = (a: ArrayLike<number>, f: number) => Array.from({ length: 16 }, (_, j) => Math.round(a[((((at / (W / 4)) | 0) * 4 + (j >> 2)) * W + (at % (W / 4)) * 4 + (j & 3)) * 4 + c] * f)).join(' ');
          Object.assign(row[compress] as object, { worstBlock: { error: Math.round(top), source: list(px, 1), decoded: list(v, 255) }, shareOfWorst100: +(errs.slice(0, 100).reduce((x, y) => x + y, 0) / total).toFixed(3) });
        }
        t.destroy();
      }
      out[f] = row;
    }
    return { ok: !errors.length, errors, out };
  },
};
