// Prints the WebGPU adapter features and limits that headless Chrome exposes on this machine.
import puppeteer from 'puppeteer-core';
import http from 'node:http';
const srv = http.createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end('<!doctype html><title>probe</title>'); });
await new Promise((r) => srv.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=WebGPU', '--enable-dawn-features=allow_unsafe_apis'],
});
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${srv.address().port}/`);
  const out = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!a) return 'no adapter';
    const lim = {}; for (const k in a.limits) lim[k] = a.limits[k];
    return { info: { vendor: a.info.vendor, arch: a.info.architecture, desc: a.info.description, smin: a.info.subgroupMinSize, smax: a.info.subgroupMaxSize }, features: [...a.features].sort(), limits: lim, wgsl: [...navigator.gpu.wgslLanguageFeatures].sort(), format: navigator.gpu.getPreferredCanvasFormat() };
  });
  console.log(JSON.stringify(out, null, 1));
} finally { await browser.close(); srv.close(); }
