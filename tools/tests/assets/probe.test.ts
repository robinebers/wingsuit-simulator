/** Experiments that decided the design. Kept because they document what Chrome does on this hardware. */
import { StallMeter, errors, makeDevice, nextTask, readTexture, stats, type TestResult } from './harness';

const D = '/testdata/';
const workerSrc = `
onmessage = async (e) => {
  const { url, how } = e.data, t0 = performance.now();
  const buf = await (await fetch(url)).arrayBuffer(), t1 = performance.now();
  let out, tr;
  if (how === 'bitmap') {
    out = await createImageBitmap(new Blob([buf]), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); tr = [out];
  } else {
    const d = new ImageDecoder({ data: buf, type: e.data.type, colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const { image } = await d.decode();
    const f = image.format, w = image.displayWidth, h = image.displayHeight;
    if (how === 'frame') { out = image; tr = [image]; }
    else { const a = new ArrayBuffer(w * h * 4); await image.copyTo(a, { format: 'RGBA' , colorSpace: 'srgb' }); image.close(); out = { data: a, w, h, f }; tr = [a]; }
    d.close();
  }
  postMessage({ out, fetch: t1 - t0, decode: performance.now() - t1 }, tr);
};`;

export const tests = {
  /** Is r16unorm filterable and storable in this Chrome? The spec lists it as unfilterable-float. */
  async formats(): Promise<TestResult> {
    const device = await makeDevice();
    const out: Record<string, unknown> = {};
    for (const format of ['r16unorm', 'rg16unorm', 'rgb10a2unorm', 'r16float', 'r32float'] as GPUTextureFormat[]) {
      for (const sampleType of ['float', 'unfilterable-float'] as const) {
        device.pushErrorScope('validation');
        const t = device.createTexture({ format, size: [4, 4], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const l = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType } }] });
        device.createBindGroup({ layout: l, entries: [{ binding: 0, resource: t.createView() }] });
        out[`${format} ${sampleType}`] = (await device.popErrorScope())?.message.slice(0, 200) ?? 'ok';
      }
      for (const access of ['write-only', 'read-only', 'read-write'] as const) {
        device.pushErrorScope('validation');
        device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { format, access } }] });
        out[`${format} storage ${access}`] = (await device.popErrorScope())?.message.slice(0, 160) ?? 'ok';
      }
    }
    return { ok: true, out, features: [...device.features].sort() };
  },

  /** Decode and upload cost of one 2048² WebP tile for every way of getting it onto the GPU. */
  async upload(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const url = URL.createObjectURL(new Blob([workerSrc], { type: 'text/javascript' }));
    const n = +(p.get('n') ?? 10);
    const tex = device.createTexture({ format: 'rgba8unorm', size: [2048, 2048], usage: 0x1f & ~8 });
    const res: Record<string, unknown> = {};
    for (const how of ['bitmap', 'frame', 'raw']) {
      const w = new Worker(url);
      const main: number[] = [], main2: number[] = [], dec: number[] = [], fet: number[] = [], gpu: number[] = [];
      let fmt = '';
      for (let i = 0; i < n; i++) {
        const m: any = await new Promise((r) => { w.onmessage = (e) => r(e.data); w.postMessage({ url: `${location.origin}${D}color_L0_${1 + (i % 6)}_${1 + ((i / 6) | 0)}.webp`, how, type: 'image/webp' }); });
        dec.push(m.decode); fet.push(m.fetch);
        await nextTask();
        const t0 = performance.now();
        if (how !== 'raw') {
          fmt = m.out.format ?? 'ImageBitmap';
          device.queue.copyExternalImageToTexture({ source: m.out }, { texture: tex, premultipliedAlpha: false }, [2048, 2048]);
          m.out.close();
        } else {
          fmt = m.out.f;
          device.queue.writeTexture({ texture: tex }, m.out.data, { bytesPerRow: 8192 }, [2048, 2048]);
        }
        main.push(performance.now() - t0);
        const t1 = performance.now();
        await device.queue.onSubmittedWorkDone();
        gpu.push(performance.now() - t1);
        if (how === 'raw') {
          await nextTask();
          const t2 = performance.now();
          const b = device.createBuffer({ size: m.out.data.byteLength, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
          new Uint8Array(b.getMappedRange()).set(new Uint8Array(m.out.data));
          b.unmap();
          const e = device.createCommandEncoder();
          e.copyBufferToTexture({ buffer: b, bytesPerRow: 8192 }, { texture: tex }, [2048, 2048]);
          device.queue.submit([e.finish()]);
          main2.push(performance.now() - t2);
          await device.queue.onSubmittedWorkDone();
          b.destroy();
        }
      }
      res[how] = { fmt, fetch: stats(fet), decode: stats(dec), mainThread: stats(main), untilGpuDone: stats(gpu), ...(main2.length ? { mainThreadMappedBuffer: stats(main2) } : {}) };
      w.terminate();
    }
    return { ok: !errors.length, errors, res };
  },

  /** Do RGBA data channels survive decoding bit for bit, also under alpha 0? */
  async exact(): Promise<TestResult> {
    const device = await makeDevice();
    const url = URL.createObjectURL(new Blob([workerSrc], { type: 'text/javascript' }));
    const want = new Uint8Array(await (await fetch(`${D}exact_rgba.bin`)).arrayBuffer());
    const out: Record<string, unknown> = {};
    for (const file of ['exact_rgba.png', 'exact_rgba.webp', 'exact_rgb.webp']) for (const how of ['bitmap', 'frame', 'raw']) {
      const w = new Worker(url);
      const m: any = await new Promise((r) => { w.onmessage = (e) => r(e.data); w.onerror = (e) => r({ err: e.message }); w.postMessage({ url: `${location.origin}${D}${file}`, how, type: file.endsWith('png') ? 'image/png' : 'image/webp' }); });
      w.terminate();
      if (m.err) { out[`${file} ${how}`] = m.err; continue; }
      const tex = device.createTexture({ format: 'rgba8unorm', size: [256, 256], usage: 0x1f & ~8 });
      if (how !== 'raw') device.queue.copyExternalImageToTexture({ source: m.out }, { texture: tex, premultipliedAlpha: false }, [256, 256]);
      else device.queue.writeTexture({ texture: tex }, m.out.data, { bytesPerRow: 1024 }, [256, 256]);
      const got = await readTexture(device, tex, 4);
      let bad = 0, worst = 0;
      const ch = file.includes('rgba') ? 4 : 3;
      for (let i = 0; i < got.length; i++) if ((i & 3) < ch) { const d = Math.abs(got[i] - want[i]); if (d) { bad++; worst = Math.max(worst, d); } }
      out[`${file} ${how}`] = { wrongBytes: bad, worst };
    }
    return { ok: !errors.length, errors, out };
  },

  /** Throughput of the browser's gzip and of WebP decoding with several workers at once. */
  async throughput(p: URLSearchParams): Promise<TestResult> {
    const url = URL.createObjectURL(new Blob([`
      onmessage = async (e) => {
        const { files, mode } = e.data; let ms = 0, bytes = 0;
        for (const f of files) {
          const b = await (await fetch(f)).arrayBuffer(); const t = performance.now();
          if (mode === 'gzip') bytes += (await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()).byteLength;
          else if (mode === 'gzip2') { const d = new DecompressionStream('gzip'); const w = d.writable.getWriter(); w.write(b); w.close(); const r = d.readable.getReader(); const out = new Uint8Array(1 << 23); let o = 0; for (;;) { const { done, value } = await r.read(); if (done) break; out.set(value, o); o += value.length; } bytes += o; }
          else { const i = await createImageBitmap(new Blob([b]), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); bytes += i.width * i.height * 4; i.close(); }
          ms += performance.now() - t;
        }
        postMessage({ ms, bytes });
      };`], { type: 'text/javascript' }));
    const res: Record<string, unknown> = {};
    for (const [mode, files] of [
      ['gzip', Array.from({ length: 16 }, (_, i) => `${location.origin}${D}height_L0_${i % 4}_${i >> 2}.bin`)],
      ['gzip2', Array.from({ length: 16 }, (_, i) => `${location.origin}${D}height_L0_${i % 4}_${i >> 2}.bin`)],
      ['webp', Array.from({ length: 24 }, (_, i) => `${location.origin}${D}color_L0_${1 + (i % 6)}_${2 + ((i / 6) | 0)}.webp`)],
    ] as [string, string[]][]) for (const k of [1, 3, 6]) {
      const ws = Array.from({ length: k }, () => new Worker(url));
      const t0 = performance.now();
      const r: any[] = await Promise.all(ws.map((w, i) => new Promise((ok) => { w.onmessage = (e) => ok(e.data); w.postMessage({ mode, files: files.filter((_, j) => j % k === i) }); })));
      const wall = performance.now() - t0;
      ws.forEach((w) => w.terminate());
      res[`${mode} x${k}`] = { wallMs: Math.round(wall), msPerFile: +(r.reduce((s, x) => s + x.ms, 0) / files.length).toFixed(1), MBps: Math.round(r.reduce((s, x) => s + x.bytes, 0) / wall / 1000) };
    }
    return { ok: true, res, p: p.toString() };
  },

  /** Which step of decoding many tiles keeps memory? Two at a time, so more than 34 MB of growth is something that piles up. */
  async bitmapmem(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const how = p.get('how') ?? 'worker', tiles = Array.from({ length: 48 }, (_, i) => `${location.origin}${D}color_L0_${1 + (i % 7)}_${1 + ((i / 7) | 0)}.webp`);
    const src = `onmessage = async (e) => {
      const { url, how } = e.data;
      const file = how === 'blob' ? await (await fetch(url)).blob() : new Blob([await (await fetch(url)).arrayBuffer()]);
      if (how === 'fetch') return postMessage(0);
      const b = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      if (how === 'worker') { b.close(); return postMessage(0); }
      postMessage(b, [b]);
    };`;
    const tex = device.createTexture({ format: 'rgba8unorm', size: [2048, 2048], usage: 0x1f & ~8 });
    await new Promise((r) => setTimeout(r, 400));
    let next = 0;
    const meter = p.has('meter') ? new StallMeter().start() : null;
    await Promise.all([0, 1].map(async () => {
      const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
      while (next < tiles.length) {
        const url = tiles[next++];
        const b: any = await new Promise((r) => { w.onmessage = (e) => r(e.data); w.postMessage({ url, how }); });
        if (how === 'upload' || how === 'blob') { device.queue.copyExternalImageToTexture({ source: b }, { texture: tex }, [2048, 2048]); b.close(); await device.queue.onSubmittedWorkDone(); }
        else if (b) b.close();
      }
    }));
    meter?.stop();
    await new Promise((r) => setTimeout(r, 300));
    return { ok: true, how };
  },
};
