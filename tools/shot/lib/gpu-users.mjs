// Who uses the GPU: macOS keeps the accumulated GPU time of every process in the driver's registry entries.
import { execFileSync } from 'node:child_process';

function read() {
  const out = new Map();
  let text = '';
  try { text = execFileSync('/usr/sbin/ioreg', ['-r', '-c', 'AGXDeviceUserClient', '-l', '-w', '0'], { encoding: 'utf8', maxBuffer: 1 << 28 }); } catch { return out; }
  let ns = 0;
  for (const line of text.split('\n')) {
    if (line.includes('"AppUsage"')) { ns = 0; for (const m of line.matchAll(/"accumulatedGPUTime"=(\d+)/g)) ns += Number(m[1]); }
    const c = /"IOUserClientCreator" = "pid (\d+), ([^"]*)"/.exec(line);
    if (c) { const o = out.get(c[1]) ?? { name: c[2], ns: 0 }; o.ns += ns; out.set(c[1], o); ns = 0; }
  }
  return out;
}

/** Process ids of this process and everything below it. */
function family() {
  const kids = new Map(), mine = new Set([String(process.pid)]);
  for (const l of execFileSync('/bin/ps', ['-axo', 'pid=,ppid='], { encoding: 'utf8' }).trim().split('\n')) { const [p, q] = l.trim().split(/\s+/); if (!kids.has(q)) kids.set(q, []); kids.get(q).push(p); }
  for (const p of mine) for (const k of kids.get(p) ?? []) mine.add(k);
  return mine;
}

/** Starts watching. The returned function gives [{ name, pid, share }] of all others since then, busiest first. */
export function watchGpu() {
  const a = read(), t = performance.now();
  return () => {
    const b = read(), ms = performance.now() - t, mine = family();
    return [...b].filter(([pid]) => !mine.has(pid)).map(([pid, o]) => ({ pid, name: o.name, share: (o.ns - (a.get(pid)?.ns ?? 0)) / 1e6 / ms })).filter((o) => o.share > 0.005).sort((p, q) => q.share - p.share);
  };
}
export const sumShare = (l) => l.reduce((s, o) => s + o.share, 0);
export const describeUsers = (l) => l.slice(0, 4).map((o) => `${o.name} (pid ${o.pid}) ${(o.share * 100).toFixed(0)}%`).join(', ');
