// node tools/tests/sky/shots.mjs view1,view2 [--sun az,el] [--tag name] [--frames n] [--query "a=b"] [--pos x,y,z --yaw d --pitch d --fov d] [--perf]
import { done, openBench, VIEWS } from './bench.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : (a[i + 1] ?? true); };
const num = (s) => s.split(',').map(Number);
const names = (a[0] && !a[0].startsWith('--') ? a[0] : '').split(',').filter(Boolean).flatMap((n) => (n === 'all' ? Object.keys(VIEWS) : [n]));
const sun = opt('sun') ? num(opt('sun')) : [128, 36];
const tag = opt('tag', '');
const b = await openBench({ query: opt('query', ''), scale: opt('scale') });
try {
  const list = names.map((n) => [n, VIEWS[n]]);
  if (opt('pos')) list.push([opt('name', 'pos'), { pos: num(opt('pos')), yaw: Number(opt('yaw', 0)), pitch: Number(opt('pitch', 0)), fovY: Number(opt('fov', 62)) }]);
  for (const [n, v] of list) {
    if (!v) throw new Error(`no view ${n}`);
    await b.view(v, { frames: Number(opt('frames', 40)), sun, ...(opt('time') ? { time: Number(opt('time')) } : {}) });
    console.log(await b.shot(tag ? `${tag}_${n}` : n));
  }
  if (a.includes('--perf')) console.log(JSON.stringify(await b.stats(), null, 1));
} finally { await b.close(); }
done(b.errors.length ? 1 : 0);
