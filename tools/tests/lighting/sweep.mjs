// Is the terrain shadow map right? Compares it with a plain ray march through the height rasters on the CPU at random points,
// for several sun positions, then lets the sun creep and checks that the incremental update ends at the same map.
// The two halves do not depend on each other, run them at the same time:
//   node tools/tests/lighting/sweep.mjs --part march & node tools/tests/lighting/sweep.mjs --part creep & wait
// --part cliffs takes points on the laser-scanned walls, overhangs included, and marches the sun rays through the real rock.
// --part ground asks the same for points right on the surface, where the map must not shadow the ground with itself.
import { APP_OPTIONS, evaluate, open } from './lib.mjs';
import { parseArgs, run, table } from '../../shot/lib/common.mjs';

const o = parseArgs('node tools/tests/lighting/sweep.mjs', { ...APP_OPTIONS, points: { type: 'num', def: 800, arg: 'n', help: 'random points per sun position' }, part: { type: 'str', def: 'all', arg: 'march|creep|ground|cliffs|all', help: 'which half to run' } });
const EXPR = 'let s = ltShadowHeights(a.xz); return array<vec4f, 2>(vec4f(s.x, s.x + s.y, terrainSunVisibility(a.xyz), 0.0), vec4f(0.0));';
const q = (l, p) => [...l].sort((a, b) => a - b)[Math.floor(p * (l.length - 1))];

await run(async () => {
  const app = await open({ ...o, name: 'shadow sweep', size: [320, 200], query: 'only=terrain,lighting,sky,post&off=sim&nosound' });
  await app.settle(20);
  const rows = [['sun', 'median', '95 %', 'in/out agrees', 'shadow side']];
  let ok = true;
  const points = (n) => app.ev('points', 10e3, (n) => {
    let r = 77; const rnd = () => ((r = (r * 16807) % 2147483647), r / 2147483647);
    return Array.from({ length: n }, () => { const x = -6500 + rnd() * 13000, z = -6500 + rnd() * 13000; return [x, window.__wing.engine.world.heightAt(x, z) + 2 + rnd() * 60, z, 0, 0, 0, 0, 0]; });
  }, n);
  const pts = await points(o.points);
  const setSun = (az, el, frames) => app.ev('sun', 60e3, async (az, el, n) => { const s = window.__wing.state; s.sunAzimuth = az * Math.PI / 180; s.sunElevation = el * Math.PI / 180; await window.__wing.step(1 / 60, n); }, az, el, frames);

  const march = ['march', 'all'].includes(o.part), creep = ['creep', 'all'].includes(o.part), ground = ['ground', 'all'].includes(o.part), cliffs = ['cliffs', 'all'].includes(o.part);
  for (const [az, el] of march ? [[128, 36], [90, 20], [250, 12], [181, 50], [310, 8]] : []) {
    await setSun(az, el, 3);
    const gpu = await evaluate(app, EXPR, pts);
    const cpu = await app.ev('ray march on the CPU', 60e3, (pts, az, el) => {
      const w = window.__wing.engine.world, D = Math.PI / 180, C = 6.8306e-8, dx = Math.sin(az * D), dz = -Math.cos(az * D), T = Math.tan(el * D);
      return pts.map(([x, , z]) => { let s = -1e4; for (let t = 4; t < 22000; t += t < 200 ? 2 : t < 2000 ? 8 : 40) { const h = w.heightAt(x + dx * t, z + dz * t); if (!h) break; s = Math.max(s, h - t * T - C * t * t); } return s; });
    }, pts, az, el);
    const mid = gpu.map((g) => (g[0] + g[1]) / 2), y = pts.map((p) => p[1]);
    const err = mid.map((m, i) => Math.abs(m - cpu[i])).filter((_, i) => cpu[i] > y[i] - 150);   // only edges near the point matter
    const same = mid.filter((m, i) => (m > y[i]) === (cpu[i] > y[i])).length / pts.length;
    ok &&= same > 0.97;
    rows.push([`${az} / ${el}`, `${q(err, 0.5).toFixed(2)} m`, `${q(err, 0.95).toFixed(1)} m`, `${(same * 100).toFixed(1)} %`, `${((cpu.filter((c, i) => c > y[i]).length / pts.length) * 100).toFixed(0)} %`]);
  }
  if (march) { console.log('shadow edge height, GPU map against a CPU ray march'); console.log(table(rows)); }

  if (ground) {
    const g = [['sun', 'agrees', 'false shadow', 'false light', 'shadow side']];
    for (const [az, el] of [[128, 36], [250, 12], [181, 60]]) {
      await setSun(az, el, 3);
      const c = await app.ev('surface points', 40e3, (pts, az, el) => {
        const w = window.__wing.engine.world, h = (x, z) => w.heightAt(x, z), D = Math.PI / 180, dx = Math.sin(az * D), dz = -Math.cos(az * D), T = Math.tan(el * D);
        return pts.map(([x, , z]) => {
          const y = h(x, z), n = [h(x - 2, z) - h(x + 2, z), 4, h(x, z - 2) - h(x, z + 2)], l = Math.hypot(...n);
          let gap = 1e9; for (let t = 1; t < 14000; t += t < 60 ? 1 : t < 600 ? 4 : 30) { const q = h(x + dx * t, z + dz * t); if (!q) break; gap = Math.min(gap, y + 0.4 + t * T + 6.8e-8 * t * t - q); }
          return [x, y, z, 0, ...n.map((v) => v / l), gap];
        });
      }, pts, az, el);
      const v = await evaluate(app, 'return array<vec4f, 2>(vec4f(ltGroundSunVisibility(a.xyz, b.xyz)), vec4f(0.0));', c.map((p) => [...p.slice(0, 7), 0]));
      const lit = v.map((r) => r[0] > 0.5), real = c.map((p) => p[7] > 0), n = pts.length, pc = (k) => `${((k / n) * 100).toFixed(1)} %`;
      g.push([`${az} / ${el}`, pc(lit.filter((x, i) => x === real[i]).length), pc(lit.filter((x, i) => !x && real[i]).length), pc(lit.filter((x, i) => x && !real[i]).length), pc(real.filter((x) => !x).length)]);
    }
    console.log('points on the ground, map against an exact ray march'); console.log(table(g));
  }

  if (cliffs) {
    const g = [['sun', 'points', 'behind the raster', 'agrees', 'false shadow', 'false light', 'really dark']];
    for (const [az, el] of [[128, 36], [100, 20], [150, 55]]) {
      await setSun(az, el, 3);
      const c = await app.ev('points on the walls', 60e3, async (count, az, el) => {
        const w = window.__wing.engine.world, m = (await (await fetch('/world/cliffs.json')).json()).sdf, b = await (await fetch('/world/' + m.file)).arrayBuffer();
        const raw = new Uint8Array(b, 0, 1)[0] === 0x1f ? await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : b;
        const n = m.nx * m.nz, col = new Uint32Array(raw, 0, n + 1), low = new Int32Array(raw, 4 * (n + 1), n), slot = new Int32Array(raw, 4 * (2 * n + 1), m.slots), d8 = new Int8Array(raw, 4 * (2 * n + 1 + m.slots));
        const dist = (x, y, z) => { // docs/assets/cliffs.md
          const i = Math.floor(x / 14), j = Math.floor(y / 14), k = Math.floor(z / 14); if (i < m.i0 || k < m.k0 || i >= m.i0 + m.nx || k >= m.k0 + m.nz) return NaN;
          const q0 = (k - m.k0) * m.nx + i - m.i0, f = col[q0], len = col[q0 + 1] - f; if (!len) return NaN; const q = j - low[q0]; if (q < 0) return -12; if (q >= len) return 12;
          const s = slot[f + q]; if (s < 0) return s === -1 ? 12 : -12; const u = (x - i * 14) / 2, v = (y - j * 14) / 2, t = (z - k * 14) / 2, a = Math.min(u | 0, 6), e = Math.min(v | 0, 6), g = Math.min(t | 0, 6), o = s * 512 + a + 8 * (e + 8 * g), L = (p, r, h) => p + (r - p) * h, P = (h) => L(L(d8[h], d8[h + 1], u - a), L(d8[h + 8], d8[h + 9], u - a), v - e);
          return L(P(o), P(o + 64), t - g) * 12 / 127;
        };
        const solid = (x, y, z) => { const d = dist(x, y, z); return Number.isNaN(d) ? y < w.heightAt(x, z) : d < 0; };
        let r = 99; const rnd = () => ((r = (r * 16807) % 2147483647), r / 2147483647), D = Math.PI / 180, s = [Math.sin(az * D) * Math.cos(el * D), Math.sin(el * D), -Math.cos(az * D) * Math.cos(el * D)], out = [];
        for (let tries = 0; out.length < count && tries < 4e6; tries++) {
          const p = [(m.i0 + rnd() * m.nx) * 14, 830 + rnd() * 470, (m.k0 + rnd() * m.nz) * 14], d = dist(...p); if (!(Math.abs(d) < 0.25)) continue;
          const g = [0, 1, 2].map((a) => { const q = [...p], h = [...p]; q[a] += 1; h[a] -= 1; return dist(...q) - dist(...h); }), l = Math.hypot(...g) || 1, nn = g.map((v) => v / l);
          if (nn[0] * s[0] + nn[1] * s[1] + nn[2] * s[2] < 0.15) continue;   // turned away: shaded without any shadow map
          let lit = true; for (let t = 2; t < 4000 && lit; t += t < 300 ? 1 : 8) lit = !solid(p[0] + nn[0] * 1.5 + s[0] * t, p[1] + nn[1] * 1.5 + s[1] * t, p[2] + nn[2] * 1.5 + s[2] * t);
          out.push([...p, lit ? 1 : 0, ...nn, w.heightAt(p[0], p[2]) - p[1] > 8 ? 1 : 0]);
        }
        return out;
      }, o.points, az, el);
      const v = await evaluate(app, 'return array<vec4f, 2>(vec4f(ltGroundSunVisibility(a.xyz, b.xyz)), vec4f(0.0));', c);
      const lit = v.map((r) => r[0] > 0.5), real = c.map((p) => p[3] > 0), pc = (k) => `${((k / c.length) * 100).toFixed(1)} %`;
      g.push([`${az} / ${el}`, c.length, pc(c.filter((p) => p[7]).length), pc(lit.filter((x, i) => x === real[i]).length), pc(lit.filter((x, i) => !x && real[i]).length), pc(lit.filter((x, i) => x && !real[i]).length), pc(real.filter((x) => !x).length)]);
    }
    console.log('points on the scanned walls, far shadow against sun rays through the real rock'); console.log(table(g));
  }

  // A creeping sun: 60 small steps, then time to finish. Compare with a one-shot computation of the same position.
  if (creep) {
    await setSun(128, 36, 2);
    await app.ev('creeping sun', 60e3, async () => { const w = window.__wing; for (let i = 1; i <= 60; i++) { w.state.sunElevation = (36 + i * 0.01) * Math.PI / 180; await w.step(1 / 60, 1); } await w.step(1 / 60, 60); });
    const slow = await evaluate(app, EXPR, pts);
    await setSun(128, 50, 2); await setSun(128, 36.6, 2);
    const once = await evaluate(app, EXPR, pts);
    const d = slow.map((s, i) => Math.max(Math.abs(s[0] - once[i][0]), Math.abs(s[1] - once[i][1])));
    console.log(`\nincremental against one-shot: largest difference ${Math.max(...d).toFixed(3)} m`);
    ok &&= Math.max(...d) < 1.5;
  }
  console.log(ok ? 'ok' : 'NOT OK');
  return (await app.finish()) || (ok ? 0 : 1);
});
