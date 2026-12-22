// Proves that the shipped images reach a WebGPU texture bit for bit, decoded exactly like src/engine/assets/worker.ts does it.
//
// usage: node verify_gpu.mjs <project dir> <hashes.json>
// hashes.json: { "/abs/path/file.webp": "sha256 of the RGBA bytes decoded independently", ... } (made by verify.py)
import { createReadStream, readFileSync, statSync } from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [project, hashFile] = process.argv.slice(2);
const puppeteer = createRequire(path.join(project, 'package.json'))('puppeteer-core');
const { withGpuSlot } = await import(pathToFileURL(path.join(project, 'tools/shot/lib/lock.mjs')));
const want = JSON.parse(readFileSync(hashFile, 'utf8'));
const files = Object.keys(want);

const page_ = `<!doctype html><meta charset="utf-8"><title>check</title>`;
const server = http.createServer((req, res) => {
  const m = /^\/f\/(\d+)$/.exec(req.url);
  if (!m) { res.setHeader('content-type', 'text/html'); return res.end(page_); }
  res.setHeader('content-length', statSync(files[+m[1]]).size);
  createReadStream(files[+m[1]]).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

/** Runs in the page. */
async function check(count) {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const out = [];
  for (let i = 0; i < count; i++) {
    const blob = await (await fetch('/f/' + i)).blob();
    const t0 = performance.now();
    const img = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const ms = performance.now() - t0;
    const { width: w, height: h } = img;
    const tex = device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: img }, { texture: tex }, [w, h]);
    const row = Math.ceil((w * 4) / 256) * 256;
    const buf = device.createBuffer({ size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: row }, [w, h]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const tight = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) tight.set(src.subarray(y * row, y * row + w * 4), y * w * 4);
    const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', tight))].map((v) => v.toString(16).padStart(2, '0')).join('');
    buf.unmap(); buf.destroy(); tex.destroy(); img.close();
    out.push({ w, h, ms, sha });
  }
  return { out, errors };
}

let failed = 0;
try {
  const r = await withGpuSlot('materials decode check', async () => {
    const browser = await puppeteer.launch({
      executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true,
      args: ['--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check'],
    });
    try {
      const page = await browser.newPage();
      await page.goto(`http://127.0.0.1:${server.address().port}/`);
      return await page.evaluate(check, files.length);
    } finally { await browser.close(); }
  });
  r.out.forEach((o, i) => {
    const ok = o.sha === want[files[i]];
    if (!ok) failed++;
    console.log(`${ok ? 'identical' : 'DIFFERENT'}  ${path.basename(files[i]).padEnd(28)} ${o.w}x${o.h}  decode ${o.ms.toFixed(0)} ms`);
  });
  for (const e of r.errors) { failed++; console.log('GPU error:', e); }
  console.log(failed ? `${failed} FAILED` : `all ${files.length} files identical`);
} finally { server.close(); }
process.exit(failed ? 1 : 0);
