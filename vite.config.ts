import { readFileSync } from 'node:fs';
import { defineConfig, type Plugin } from 'vite';

/** Comments and indentation make up a third of the page's code. */
const shortShaders: Plugin = {
  name: 'short-shaders',
  apply: 'build',
  enforce: 'pre',
  load(id) {
    if (!id.endsWith('.wgsl?raw')) return;
    const code = readFileSync(id.slice(0, -4), 'utf8').replace(/\/\*[\s\S]*?\*\//g, ' ');
    return `export default ${JSON.stringify(code.split('\n').map((l) => l.replace(/\/\/.*/, '').trim()).filter(Boolean).join('\n'))}`;
  },
};

// HMR is off on purpose: a flight must never be interrupted by a file change.
export default defineConfig({
  plugins: [shortShaders],
  server: { hmr: false, watch: { ignored: ['**/tools/**', '**/public/**', '**/docs/**'] } },
  // One file: every part is needed at the start, and asking for them one after another costs a round trip each.
  build: { target: 'esnext', chunkSizeWarningLimit: 4000, rolldownOptions: { output: { codeSplitting: false } } },
  worker: { format: 'es' },
});
