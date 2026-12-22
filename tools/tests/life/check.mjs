// Checks of the life module in the running game: repeatable, collision-free, speeds that match the movement, birds that get out
// of the way, and motion vectors in the G-buffer that match what the actors really did.
//   node tools/tests/life/check.mjs --query "life=dev"
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { green, overallTimeout, parseArgs, red, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/life/check.mjs [options]', { ...APP_OPTIONS });

await run(async () => {
  if (!o['no-lock']) await lockShared('life check.mjs');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, size: [960, 620] });
  await app.call('freeze', true);
  let bad = 0;
  const check = (name, ok, text) => { console.log(`${ok ? green('ok  ') : red('FAIL')} ${name.padEnd(34)} ${text}`); if (!ok) bad++; };

  // Motion vectors: the pixel in the middle of the picture lies on the actor ---------------------------------------------
  for (const [kind, index, d, t] of [['canopy', 1, 16, 40], ['glider pilot', 3, 6, 40], ['train', 6, 14, 40], ['bus', 0, 12, 100], ['car', 0, 7, 60], ['cow', 163, 5, 30], ['person', 2, 5, 33]]) {
    const v = await app.ev('motion', 30e3, async (kind, index, d, t) => {
      const A = await import('/src/render/life/actors.ts'), w = window.__wing, eng = w.engine;
      A.lifeClock.t = t; A.lifeClock.rate = 1; await w.step(1 / 60, 3);
      const a = A.actors().filter((x) => x.kind === kind)[index], deg = Math.PI / 180;
      const up = kind === 'canopy' ? 0.55 : kind === 'cow' ? 0.05 : kind === 'person' ? 0.15 : kind === 'glider pilot' ? 0.12 : 0;
      const yaw = Math.atan2(a.forward[0], -a.forward[2]) / deg + (kind === 'cow' || kind === 'person' ? 90 : 118), pitch = kind === 'canopy' ? -14 : -9, c = Math.cos(pitch * deg);
      const dir = [Math.sin(yaw * deg) * c, Math.sin(pitch * deg), -Math.cos(yaw * deg) * c], pos = a.pos.map((x, i) => x - dir[i] * d);
      pos[1] += up;
      w.setCamera({ pos, yaw, pitch, fovY: 40 });
      await w.step(1 / 60, 2);
      const before = [...a.pos]; await w.step(1 / 60, 1); const after = [...a.pos];
      const [W, H] = eng.renderSize, bytes = 256;
      const buf = eng.device.createBuffer({ size: bytes * 9, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), z = eng.device.createBuffer({ size: bytes * 9, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = eng.device.createCommandEncoder(), o = { x: (W >> 1) - 4, y: (H >> 1) - 4 };
      enc.copyTextureToBuffer({ texture: eng.targets.velocity, origin: o }, { buffer: buf, bytesPerRow: bytes }, [9, 9]);
      eng.queue.submit([enc.finish()]); await buf.mapAsync(GPUMapMode.READ); z.destroy();
      const raw = new DataView(buf.getMappedRange()), half = (u) => { const s = u >> 15 ? -1 : 1, e = (u >> 10) & 31, m = u & 1023; return s * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024)); };
      const px = []; for (let j = 0; j < 9; j++) for (let i = 0; i < 9; i++) px.push([half(raw.getUint16(j * bytes + i * 4, true)) * W, half(raw.getUint16(j * bytes + i * 4 + 2, true)) * H]);
      buf.unmap(); buf.destroy();
      const med = (k) => px.map((p) => p[k]).sort((a, b) => a - b)[40];
      // What it should be: the camera stands still, the actor moves.
      const right = [Math.cos(yaw * deg), 0, Math.sin(yaw * deg)], upv = [-Math.sin(yaw * deg) * Math.sin(pitch * deg), c, Math.cos(yaw * deg) * Math.sin(pitch * deg)];
      const proj = (p) => { const r = p.map((x, i) => x - pos[i]), dot = (q) => r[0] * q[0] + r[1] * q[1] + r[2] * q[2], zz = dot(dir), f = H / 2 / Math.tan(20 * deg); return [(dot(right) / zz) * f, (-dot(upv) / zz) * f]; };
      const p0 = proj(before), p1 = proj(after);
      return { got: [med(0), med(1)], want: [p1[0] - p0[0], p1[1] - p0[1]] };
    }, kind, index, d, t);
    const e = Math.hypot(v.got[0] - v.want[0], v.got[1] - v.want[1]), size = Math.hypot(...v.want), f = (a) => a.map((x) => x.toFixed(2)).join(', ');
    // Bodies also turn, sway and swing their limbs, so allow for some difference.
    check(`motion vector of ${kind}`, e < 0.35 + 0.22 * size, `${f(v.got)} px, expected about ${f(v.want)}`);
  }

  // Pure logic, stepped without rendering ------------------------------------------------------------------------------
  const r = await app.ev('logic', 60e3, async () => {
    const A = await import('/src/render/life/actors.ts'), D = await import('/src/render/life/data.ts'), S = await import('/src/game/state.ts');
    const world = window.__wing.engine.world, h = (x, z) => world.heightAt(x, z);
    const keep = A.lifeClock.t, act = new A.Actors(await D.loadLife(), h), state = S.createGameState(), all = A.actors();
    const at = (t, dt = 0, jump = true) => { A.lifeClock.t = t; act.update(state, dt, jump); };
    const snap = () => all.map((a) => [...a.pos]);
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const out = { kinds: {}, repeat: 0, speed: {}, clear: {}, pair: 1e9, traffic: 1e9, trains: 1e9 };
    for (const a of all) out.kinds[a.kind] = (out.kinds[a.kind] ?? 0) + 1;
    // Same time, same place, whatever happened in between.
    at(321.7); const one = snap(); at(1500); at(12); at(321.7); const two = snap();
    out.repeat = Math.max(...one.map((p, i) => dist(p, two[i])));
    const gl = act.gliders, wings = gl.map((g) => g.wing), pilots = gl.map((g) => g.pilot);
    const cars = act.vehicles.filter((v) => v.mesh !== 'railcar'), rail = act.vehicles.filter((v) => v.mesh === 'railcar');
    // Velocities against differences.
    for (let k = 0; k < 40; k++) {
      const t = 7 + k * 41.3, e = 0.02;
      at(t - e); const p0 = snap(); at(t + e); const p1 = snap(); at(t - 1 / 120); at(t + 1 / 120, 1 / 60, false); const swing = wings.map((a) => [...a.vel]); at(t); wings.forEach((a, i) => { a.vel = swing[i]; });
      all.forEach((a, i) => {
        const v = p1[i].map((x, c) => (x - p0[i][c]) / (2 * e)), err = dist(v, a.vel), s = Math.hypot(...a.vel);
        const q = (out.speed[a.kind] ??= { min: 1e9, max: 0, err: 0 });
        if (a.kind === 'cow' || a.kind === 'person' || s === 0) return;
        q.min = Math.min(q.min, s); q.max = Math.max(q.max, s); if (dist(p0[i], p1[i]) < 5) q.err = Math.max(q.err, err);
      });
    }
    // Half an hour: the whole pattern of the gliders.
    for (let t = 0; t < 1800; t += 0.5) {
      at(t);
      for (let i = 0; i < gl.length; i++) {
        const p = pilots[i].pos, w = wings[i].pos;
        for (const [x, y, z] of [p, [w[0] - 6, w[1] - 3, w[2]], [w[0] + 6, w[1] - 3, w[2]], [w[0], w[1] - 3, w[2] - 6], [w[0], w[1] - 3, w[2] + 6]]) out.clear.glider = Math.min(out.clear.glider ?? 1e9, y - h(x, z));
        for (let j = 0; j < i; j++) out.pair = Math.min(out.pair, dist(pilots[j].pos, p));
      }
      for (const f of act.flocks) for (const b of f.birds) out.clear[f.desc.kind] = Math.min(out.clear[f.desc.kind] ?? 1e9, b.pos[1] - h(b.pos[0], b.pos[2]));
      for (let i = 0; i < cars.length; i++) for (let j = 0; j < i; j++) if (cars[i].visible && cars[j].visible) {
        // Side by side on two lanes is fine: measure along the direction of travel only for the same lane.
        const same = cars[i].actor.forward[0] * cars[j].actor.forward[0] + cars[i].actor.forward[2] * cars[j].actor.forward[2] > 0;
        const d = dist(cars[i].pos, cars[j].pos) - (same ? cars[i].actor.halfLength + cars[j].actor.halfLength : 1.9); out.traffic = Math.min(out.traffic, d);
      }
      for (let i = 0; i < rail.length; i++) for (let j = 0; j < i; j++) if (rail[i].livery === rail[j].livery) out.trains = Math.min(out.trains, dist(rail[i].pos, rail[j].pos));
    }
    // A pilot flies straight through every flock at 55 m/s.
    out.fright = [];
    for (const f of act.flocks) {
      const run = (scare) => {
        at(100); const c = [...f.center]; let near = 1e9, fastest = 0; const n = 7 * 60;
        for (let k = 0; k < n; k++) {
          const u = (k / 60 - 3) * 55; state.pos = [c[0] + u * 0.6, c[1] - u * 0.5, c[2] + u * 0.62]; state.vel = scare ? [33, -27.5, 34] : [0, 0, 0];
          at(100 + k / 60, 1 / 60, false);
          for (const b of f.birds) { near = Math.min(near, dist(b.pos, state.pos)); fastest = Math.max(fastest, Math.hypot(...b.actor.vel)); }
        }
        return [near, fastest];
      };
      const calm = run(false), scared = run(true); out.fright.push([f.desc.name, calm[0], scared[0], scared[1]]);
    }
    A.lifeClock.t = keep;
    return out;
  });
  check('cast', r.kinds.canopy >= 8 && r.kinds.canopy <= 14, JSON.stringify(r.kinds));
  check('same time, same place', r.repeat < 1e-9, `${r.repeat} m apart`);
  // Cars keep to their lane: in a hairpin the outer one really is faster than the middle of the road says.
  for (const [k, s] of Object.entries(r.speed)) if (s.max > 0) check(`speed of ${k}`, s.err < (k === 'car' || k === 'bus' ? 2.5 : 0.4), `${s.min.toFixed(1)} to ${s.max.toFixed(1)} m/s, differs from the movement by at most ${s.err.toFixed(2)}`);
  check('gliders clear the ground', r.clear.glider > 12, `${r.clear.glider.toFixed(1)} m at the closest`);
  check('birds clear the ground', r.clear.chough > 3 && r.clear.swift > 3, `choughs ${r.clear.chough.toFixed(1)} m, swifts ${r.clear.swift.toFixed(1)} m`);
  check('gliders keep apart', r.pair > 40, `${r.pair.toFixed(1)} m between the closest two in half an hour`);
  check('traffic', r.traffic > 0.2, `${r.traffic.toFixed(1)} m between bumpers or mirrors`);
  check('trains', r.trains > 14.5, `${r.trains.toFixed(1)} m between the middles of the closest two cars`);
  for (const [n, calm, scared, v] of r.fright) check(`${n} gets out of the way`, scared > Math.min(calm, 5) && v < 45, `closest ${calm.toFixed(1)} m without, ${scared.toFixed(1)} m with fright, fastest bird ${v.toFixed(0)} m/s`);

  const code = await app.finish();
  console.log(bad ? red(`${bad} checks failed`) : green('all checks passed'));
  return bad || code ? 1 : 0;
});
