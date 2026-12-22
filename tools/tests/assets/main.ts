/** Test page. `?t=<name>` picks a test, every other query parameter is passed to it. The result lands in window.__result. */
import type { TestResult } from './harness';

const suites = import.meta.glob<Record<string, unknown>>('./*.test.ts');

async function main(): Promise<TestResult> {
  const params = new URLSearchParams(location.search);
  const name = params.get('t') ?? 'list';
  const all: Record<string, (p: URLSearchParams) => Promise<TestResult>> = {};
  for (const load of Object.values(suites)) {
    const m = (await load()) as { tests: typeof all };
    Object.assign(all, m.tests);
  }
  if (!all[name]) return { ok: name === 'list', tests: Object.keys(all) };
  return all[name](params);
}

main().then(
  (r) => { (window as any).__result = r; },
  (e) => { (window as any).__result = { ok: false, error: String(e?.stack ?? e) }; },
);
