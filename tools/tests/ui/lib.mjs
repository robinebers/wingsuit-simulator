// Shared by the interface tests: a dev server for the test page and headless Chrome.
import os from 'node:os';
import path from 'node:path';
import { realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { createServer } from 'vite';

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
export const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? fallback : process.argv[i + 1];
};
export const flag = (name) => process.argv.includes(`--${name}`);
export const sizeOf = (text) => text.split('x').map(Number);
/** Folder with the pictures from backdrops.py. Without it the test page paints a stand-in. */
export const pictures = arg('bg') && path.resolve(arg('bg'));

/** Sets navigator.language. It decides between km/h and mph; without it headless Chrome is en-US. */
export async function speak(page, language) {
  const cdp = await page.createCDPSession();
  await cdp.send('Emulation.setUserAgentOverride', { userAgent: await page.browser().userAgent(), acceptLanguage: language });
}

/** Runs `job({ url, launch })` and closes the server and every browser afterwards, whatever happens. */
export async function withPage(job) {
  const browsers = [];
  const server = await createServer({
    root,
    configFile: false,
    logLevel: 'error',
    cacheDir: path.join(os.tmpdir(), `wsui-vite-${process.pid}`),
    server: { host: '127.0.0.1', port: 0, hmr: false, watch: null, fs: { allow: [root, realpathSync(path.join(root, 'node_modules')), ...(pictures ? [pictures] : [])] } },
  });
  try {
    await server.listen();
    const base = `http://127.0.0.1:${server.httpServer.address().port}/tools/tests/ui/index.html`;
    await job({
      url: (query = {}) => `${base}?${new URLSearchParams({ ...(pictures ? { bg: `/@fs${pictures}` } : {}), ...query })}`,
      /** One browser per page: a hidden tab gets no animation frames. */
      async launch(viewport) {
        const b = await puppeteer.launch({
          executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
          headless: true,
          protocolTimeout: 90000,
          args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=WebGPU', '--hide-scrollbars'],
        });
        browsers.push(b);
        const page = (await b.pages())[0] ?? (await b.newPage());
        if (viewport) await page.setViewport(viewport);
        if (arg('lang')) await speak(page, arg('lang'));
        page.on('pageerror', (e) => ((process.exitCode = 1), console.error('page error:', e.message)));
        page.on('console', (m) => m.type() === 'error' && ((process.exitCode = 1), console.error('console:', m.text())));
        return page;
      },
    });
  } finally {
    await Promise.all(browsers.map((b) => b.close()));
    await server.close();
  }
  if (process.exitCode) process.exit();
}
