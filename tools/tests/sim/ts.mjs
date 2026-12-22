// Lets node run the TypeScript sources directly: adds the .ts that the bundler would add.
import { registerHooks } from 'node:module';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

registerHooks({
  resolve(spec, ctx, next) {
    if (spec.startsWith('.') && ctx.parentURL && !/\.[a-z]+$/.test(spec)) {
      const base = new URL(spec, ctx.parentURL);
      for (const end of ['.ts', '/index.ts']) if (existsSync(fileURLToPath(base.href + end))) return next(base.href + end, ctx);
    }
    return next(spec, ctx);
  },
});
