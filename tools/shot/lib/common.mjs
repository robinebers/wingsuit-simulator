// Paths, option parsing, logging and guaranteed clean-up shared by all tools in tools/shot.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/** Project root and scratch directory ($P and $S in docs/BRIEF.md). */
export const P = path.resolve(import.meta.dirname, '../../..');
export const TOOLS = path.resolve(import.meta.dirname, '..');
export const S = (() => {
  if (process.env.WING_SCRATCH) return process.env.WING_SCRATCH;
  let brief = '';
  try { brief = fs.readFileSync(path.join(P, 'docs/BRIEF.md'), 'utf8'); } catch { /* a copy of the project without docs */ }
  const dir = /^- Scratch: `([^`]+)`/m.exec(brief)?.[1];
  return dir && fs.existsSync(dir) ? dir : path.join(os.tmpdir(), 'wing-scratch');
})();

const tty = process.stderr.isTTY;
const col = (c) => (s) => (tty ? `\x1b[${c}m${s}\x1b[0m` : String(s));
export const red = col(31), yellow = col(33), green = col(32), dim = col(2), bold = col(1);

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const note = (...a) => console.error(dim('·'), ...a);
export const warn = (...a) => console.error(yellow('! ' + a.join(' ')));

/** A mistake in how the tool was called or an expected failure: printed without a stack trace. */
export class UserError extends Error {}
/** The page threw while we used it. The message holds the stack from inside the page. */
export class PageError extends UserError {}

export function withTimeout(promise, ms, what) {
  let t;
  return Promise.race([
    promise,
    new Promise((_, rej) => { t = setTimeout(() => rej(new UserError(`timed out after ${(ms / 1000).toFixed(0)} s: ${what}`)), ms); }),
  ]).finally(() => clearTimeout(t));
}

// ---------------------------------------------------------------------------------------------- options

/**
 * spec: { name: { type: 'bool'|'num'|'str'|'size'|'vec', def, help, arg } }. Accepts --name value and --name=value.
 * Everything that is not an option ends up in `_`.
 */
export function parseArgs(usage, spec, argv = process.argv.slice(2)) {
  try { return parse(usage, spec, argv); } catch (e) {
    if (!(e instanceof UserError)) throw e;
    console.error(red('error: ') + e.message);
    process.exit(2);
  }
}

/** Edit distance, for "did you mean". */
function distance(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    row = next;
  }
  return row[b.length];
}

function parse(usage, spec, argv) {
  const out = { _: [] };
  for (const [k, s] of Object.entries(spec)) out[k] = s.def;
  const names = Object.keys(spec);
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') { printHelp(usage, spec); process.exit(0); }
    if (!a.startsWith('--')) { out._.push(a); continue; }
    const eq = a.indexOf('=');
    const k = eq > 0 ? a.slice(2, eq) : a.slice(2);
    const s = spec[k];
    if (!s) {
      const near = names.filter((n) => n.startsWith(k) || distance(n, k) <= 2);
      throw new UserError(`unknown option --${k}${near.length ? ` (did you mean ${near.map((n) => '--' + n).join(', ')}?)` : ''}. Use --help.`);
    }
    if (s.type === 'bool') { out[k] = eq > 0 ? !/^(0|false|no)$/.test(a.slice(eq + 1)) : true; continue; }
    const v = eq > 0 ? a.slice(eq + 1) : argv[++i];
    if (v === undefined) throw new UserError(`--${k} needs a value`);
    if (s.type === 'num') {
      out[k] = Number(v);
      if (!Number.isFinite(out[k])) throw new UserError(`--${k} needs a number, got "${v}"`);
    } else if (s.type === 'size') {
      const m = /^(\d+)[x,](\d+)$/.exec(v);
      if (!m) throw new UserError(`--${k} needs WIDTHxHEIGHT, got "${v}"`);
      out[k] = [Number(m[1]), Number(m[2])];
    } else if (s.type === 'vec') {
      out[k] = v.split(',').map(Number);
      if (out[k].some((n) => !Number.isFinite(n)) || (s.len && out[k].length !== s.len)) throw new UserError(`--${k} needs ${s.len ?? 'some'} comma-separated numbers, got "${v}"`);
    } else out[k] = v;
  }
  return out;
}

function printHelp(usage, spec) {
  console.log(usage.trim() + '\n');
  const w = Math.max(...Object.entries(spec).map(([k, s]) => k.length + (s.arg?.length ?? 0))) + 5;
  for (const [k, s] of Object.entries(spec)) {
    const d = s.def === undefined || s.def === false || s.def === null ? '' : dim(` [${Array.isArray(s.def) ? s.def.join(s.type === 'size' ? 'x' : ',') : s.def}]`);
    console.log(`  --${(k + (s.arg ? ' ' + s.arg : '')).padEnd(w)}${s.help}${d}`);
  }
}

// --------------------------------------------------------------------------------------------- clean-up

const cleanups = [];
let ending = false;
/** Register something to undo when the process ends in any way. Runs in reverse order. Returns a function that runs it now. */
export function onEnd(fn) {
  let done = false;
  const once = async () => { if (!done) { done = true; await fn(); } };
  cleanups.push(once);
  return once;
}

export async function end(code) {
  if (ending) return;
  ending = true;
  // Whatever hangs during clean-up must never keep the process (and with it Chrome and the lock) alive.
  setTimeout(() => process.exit(code || 1), 8000);
  for (const fn of cleanups.reverse()) {
    try { await Promise.race([fn(), sleep(4000)]); } catch { /* nothing useful to do while ending */ }
  }
  process.exit(code);
}

let explain = null;
/** What to print before a fatal error ends the tool, usually the log of the page: it often holds the real reason. */
export const onFatal = (fn) => { explain = fn; };

/** Runs a tool's main function: handles signals, the overall timeout, errors and the exit code. */
export async function run(main) {
  for (const [sig, code] of [['SIGINT', 130], ['SIGTERM', 143], ['SIGHUP', 129]]) {
    process.on(sig, () => { console.error(`\n${sig}: closing browser and server`); end(code); });
  }
  let dying = false;
  const fatal = async (e) => {
    if (ending || dying) return;
    dying = true;
    try { await Promise.race([explain?.(), sleep(6000)]); } catch { /* the page may be gone */ }
    console.error(red('error: ') + (e instanceof UserError ? e.message : (e?.stack ?? String(e))));
    end(2);
  };
  process.on('uncaughtException', fatal);
  process.on('unhandledRejection', fatal);
  try { await end((await main()) ?? 0); } catch (e) { await fatal(e); }
}

let limit = null; // { seconds, left, since, timer }
/** Ends the whole tool with exit code 124 if it runs longer than `seconds`. Waiting for a GPU slot does not count. */
export function overallTimeout(seconds) {
  clearTimeout(limit?.timer);
  limit = { seconds, left: seconds * 1000, paused: 0 };
  arm();
}
function arm() {
  limit.since = Date.now();
  limit.timer = setTimeout(() => { console.error(red(`error: gave up after ${limit.seconds} s (--timeout)`)); end(124); }, limit.left);
}
/** Stops the clock of overallTimeout(). Returns the function that starts it again. */
export function pauseTimeout() {
  const l = limit;
  if (!l) return () => {};
  if (!l.paused++) { clearTimeout(l.timer); l.left -= Date.now() - l.since; }
  return () => { if (!--l.paused && l === limit) arm(); };
}
onEnd(() => clearTimeout(limit?.timer));

// ------------------------------------------------------------------------------------------------- misc

export function stamp(d = new Date()) {
  const z = (n, w = 2) => String(n).padStart(w, '0');
  return `${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`;
}

export function outDir(opt, kind) {
  const dir = opt ? path.resolve(opt) : path.join(S, kind, `${stamp()}-${process.pid}`);
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export const fmtBytes = (b) => (b > 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b > 1e6 ? (b / 1e6).toFixed(1) + ' MB' : (b / 1e3).toFixed(0) + ' kB');

/** Prints rows of cells as an aligned text table. Numbers go right, text goes left. */
export function table(rows, { header = true } = {}) {
  const w = [];
  for (const r of rows) r.forEach((c, i) => { w[i] = Math.max(w[i] ?? 0, String(c ?? '').length); });
  const line = (r) => r.map((c, i) => (i === 0 ? String(c ?? '').padEnd(w[i]) : String(c ?? '').padStart(w[i]))).join('  ').trimEnd();
  const out = rows.map(line);
  if (header) out.splice(1, 0, w.map((n) => '-'.repeat(n)).join('  '));
  return out.join('\n');
}
