// Named cameras from views.json.
import fs from 'node:fs';
import path from 'node:path';
import { TOOLS, UserError } from './common.mjs';

export const loadViews = () => JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8'));

/** "a,b", "all", "summit*" or "@quick" to a list of views without duplicates. */
export function viewsByName(text) {
  const { views, sets } = loadViews(), names = Object.keys(views), out = [];
  const list = text.split(',').filter(Boolean).flatMap((n) => {
    if (n[0] !== '@') return [n];
    if (!sets[n.slice(1)]) throw new UserError(`no set "${n}". Known: ${Object.keys(sets).map((k) => '@' + k).join(', ')}`);
    return sets[n.slice(1)];
  });
  for (const n of list) {
    const re = new RegExp(`^${n === 'all' ? '.*' : n.replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`);
    const hit = names.filter((k) => re.test(k));
    if (!hit.length) throw new UserError(`no view "${n}". Known: ${names.join(', ')}`);
    for (const k of hit) if (!out.some((v) => v.name === k)) out.push({ fov: 65, name: k, ...views[k] });
  }
  return out;
}
