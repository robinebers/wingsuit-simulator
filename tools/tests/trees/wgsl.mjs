// Compiles the tree shaders in headless Chrome without starting the game. Takes about two seconds.
// usage: node tools/tests/trees/wgsl.mjs
import puppeteer from 'puppeteer-core';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const SRC = join(dirname(fileURLToPath(import.meta.url)), '../../../src');
const tris = [32768, 9216, 2048, 96, 98304];
const mesh = (l, HOLES, SHADOW) => ['render/trees/mesh.wgsl', { LEVEL: l, FIRST: 0, COUNT: tris[l] * 3, HOLES, CARDS: !SHADOW && l !== 2, SHADOW, NEAR: l === 4, CARD: l === 4 ? 'shape.fine.x' : 'shape.sprig.x', COVER: l === 4 ? 'shape.fine.y' : 'shape.sprig.y' }];
const JOBS = [['render/trees/place.wgsl', {}], ['render/trees/cull.wgsl', {}], mesh(0, false, false), mesh(0, true, false), mesh(1, false, false), mesh(1, true, false), mesh(4, true, false), mesh(2, false, true), ['render/trees/impostor.wgsl', {}], ['render/trees/board.wgsl', {}]];

/** The same rules as src/engine/wgsl.ts. */
function compose(path, defines) {
  const seen = new Set(), heads = new Set(), out = [];
  const visit = (file) => {
    if (seen.has(file)) return;
    seen.add(file);
    const stack = [];
    readFileSync(join(SRC, file), 'utf8').split('\n').forEach((raw, i) => {
      const t = raw.trim();
      let m;
      if ((m = t.match(/^#if\s+(!?)\s*(\w+)/))) stack.push(m[1] ? !defines[m[2]] : !!defines[m[2]]);
      else if (/^#else\b/.test(t)) stack.push(!stack.pop());
      else if (/^#endif\b/.test(t)) stack.pop();
      else if (!stack.every(Boolean)) return;
      else if ((m = t.match(/^#include\s+"([^"]+)"/))) visit(m[1]);
      else if (/^(enable|requires|diagnostic)\b/.test(t) && t.endsWith(';')) heads.add(t);
      else out.push([raw.replace(/@\{(\w+)\}/g, (_, k) => defines[k]), `${file}:${i + 1}`]);
    });
  };
  visit(path);
  return { code: [...heads, ...out.map((o) => o[0])].join('\n'), origin: [...[...heads].map(() => 'directive'), ...out.map((o) => o[1])] };
}
const srv = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end('<!doctype html>'); });
await new Promise((r) => srv.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal'] });
let bad = 0;
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${srv.address().port}/`);
  for (const [path, defines] of JOBS) {
    const c = compose(path, defines);
    const msgs = await page.evaluate(async (code) => {
      globalThis.dev ??= await (await navigator.gpu.requestAdapter()).requestDevice({ requiredFeatures: ['shader-f16', 'texture-compression-bc', 'float32-filterable'], requiredLimits: { maxStorageBuffersPerShaderStage: 10 } });
      dev.pushErrorScope('validation');
      const m = dev.createShaderModule({ code });
      const info = await m.getCompilationInfo();
      await dev.popErrorScope();
      return info.messages.map((x) => [x.type, x.lineNum, x.message]);
    }, c.code);
    for (const [type, line, text] of msgs) { if (type === 'error') bad++; console.log(`${type} ${c.origin[line - 1]}: ${text}\n    ${c.code.split('\n')[line - 1]?.trim()}`); }
    if (!msgs.length) console.log('ok', path, JSON.stringify(defines));
  }
} finally { await browser.close(); srv.close(); }
process.exit(bad ? 1 : 0);
