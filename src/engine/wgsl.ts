/**
 * WGSL composition. Every .wgsl file under src/ is available by its path relative to src/.
 *
 *   #include "shaders/frame.wgsl"     pasted once per module, however often it is included
 *   #if NAME / #if !NAME / #else / #endif   resolved from the defines passed to compose()
 *   #repeat j 4 / #end                the lines between them four times, with 0 to 3 for @{j}
 *   @{NAME}                           replaced by the define's value
 *
 * `enable`, `requires` and `diagnostic` directives are collected and hoisted to the top.
 */
import { shaderLines } from './assets/gpu';

const files = import.meta.glob('../**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const sources = new Map<string, string>();
for (const [path, text] of Object.entries(files)) {
  // Vite keys are relative to this file: '../shaders/frame.wgsl' or './assets/x.wgsl'.
  const abs = path.startsWith('./') ? `engine/${path.slice(2)}` : path.replace(/^\.\.\//, '');
  sources.set(abs, text);
}

export type Defines = Record<string, string | number | boolean>;

/**
 * While an owner is still building, render/<area>/index.ts starts with "// BASELINE" and nobody fills the textures that the new
 * api.wgsl reads. SKY_BASELINE and LIGHTING_BASELINE then select the stand-ins in shaders/baseline/, so everyone keeps a picture.
 */
const owners = import.meta.glob('../render/{sky,lighting}/index.ts', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const GLOBAL_DEFINES: Defines = {};
for (const [path, text] of Object.entries(owners)) {
  const area = path.split('/').at(-2)!.toUpperCase();
  GLOBAL_DEFINES[`${area}_BASELINE`] = text.trimStart().startsWith('// BASELINE');
}

interface Line {
  text: string;
  file: string;
  line: number;
}

export interface Composed {
  code: string;
  /** Where each output line came from, for readable compiler errors. */
  origin: { file: string; line: number }[];
}

export function compose(path: string, own: Defines = {}): Composed {
  const defines = { ...GLOBAL_DEFINES, ...own };
  const seen = new Set<string>();
  const directives = new Set<string>();
  const out: Line[] = [];

  const visit = (file: string, from: string) => {
    if (seen.has(file)) return;
    seen.add(file);
    const text = sources.get(file);
    if (text === undefined) throw new Error(`WGSL include not found: "${file}" (from ${from})`);
    const stack: boolean[] = [];
    const active = () => stack.every(Boolean);
    shaderLines(text).forEach(([raw, line]) => {
      const t = raw.trim();
      let m: RegExpMatchArray | null;
      if ((m = t.match(/^#if\s+(!?)\s*(\w+)/))) {
        const v = Boolean(defines[m[2]]);
        stack.push(m[1] ? !v : v);
      } else if (/^#else\b/.test(t)) {
        stack.push(!stack.pop());
      } else if (/^#endif\b/.test(t)) {
        stack.pop();
      } else if (!active()) {
        return;
      } else if ((m = t.match(/^#include\s+"([^"]+)"/))) {
        visit(m[1], `${file}:${line}`);
      } else if (/^(enable|requires|diagnostic)\b/.test(t) && t.endsWith(';')) {
        directives.add(t);
      } else {
        const replaced = raw.replace(/@\{(\w+)\}/g, (_, k: string) => {
          if (!(k in defines)) throw new Error(`WGSL define @{${k}} is not set (${file}:${line})`);
          return String(defines[k]);
        });
        out.push({ text: replaced, file, line });
      }
    });
    if (stack.length) throw new Error(`Unclosed #if in ${file}`);
  };
  visit(path, 'root');

  const head = [...directives].map((text) => ({ text, file: 'directive', line: 0 }));
  const all = [...head, ...out];
  return { code: all.map((l) => l.text).join('\n'), origin: all.map(({ file, line }) => ({ file, line })) };
}

/** Compiles a module and turns compiler messages into file:line errors. */
export function createShader(device: GPUDevice, path: string, defines: Defines = {}): GPUShaderModule {
  const { code, origin } = compose(path, defines);
  const module = device.createShaderModule({ label: path, code });
  if (import.meta.env.DEV) void module.getCompilationInfo().then((info) => {
    for (const m of info.messages) {
      if (m.type === 'info') continue;
      const o = origin[m.lineNum - 1];
      const src = code.split('\n')[m.lineNum - 1]?.trim();
      const text = `[wgsl ${m.type}] ${o ? `${o.file}:${o.line}` : path}: ${m.message}\n    ${src}`;
      if (m.type === 'error') console.error(text);
      else console.warn(text);
    }
  });
  return module;
}
