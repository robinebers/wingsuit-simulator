import { defineConfig } from 'vite';

// HMR is off on purpose: a flight must never be interrupted by a file change.
export default defineConfig({
  server: { hmr: false, watch: { ignored: ['**/tools/**', '**/public/**', '**/docs/**'] } },
  build: { target: 'esnext', chunkSizeWarningLimit: 4000 },
  worker: { format: 'es' },
});
