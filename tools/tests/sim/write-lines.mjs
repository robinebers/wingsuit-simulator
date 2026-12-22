// Turns the planner's output into src/sim/lines.ts. usage: node write-lines.mjs plan.json
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '../../..');
const lines = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = lines.map((l) => {
  const n = l.path.length / 3, rows = [];
  // Whole metres sideways, decimetres in height: the autopilot looks at a point 60 m ahead anyway.
  for (let i = 0; i < n; i += 5) rows.push('      ' + l.path.slice(i * 3, i * 3 + 15).map((v, k) => (k % 3 === 1 ? Math.round(v * 10) / 10 : Math.round(v))).join(', ') + ',');
  let s = 0;
  for (let i = 1; i < n; i++) s += Math.hypot(...[0, 1, 2].map((k) => l.path[i * 3 + k] - l.path[i * 3 - 3 + k]));
  return `  {
    name: '${l.name}', alias: ${JSON.stringify(l.alias).replaceAll('"', "'")}, title: '${l.title}', exit: '${l.exit}',
    deploy: ${Math.round(s - (l.early ?? 60))}, land: { x: ${l.land.x}, z: ${l.land.z} },
    // prettier-ignore
    path: [
${rows.join('\n')}
    ],
  },`;
});
writeFileSync(join(root, 'src/sim/lines.ts'), `import type { FlightLine } from './autopilot';

/** Scripted flights, planned by tools/tests/sim/plan-lines.py over the survey terrain and its trees. Do not edit by hand. */
export const LINES: readonly FlightLine[] = [
${out.join('\n')}
];
`);
console.log(lines.map((l) => l.name).join(', '));
