// Hard facts: same flight at every frame rate, nothing is flown through, the state contract, camera behaviour, frame cost.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight, idleInput, loadWorld, Sim } from './fly.mjs';
import { ROOT } from './load.mjs';
const { LINES } = await import('../../../src/sim/lines.ts');
const { rng } = await import('../../../src/sim/math.ts');
const { createHit } = await import('../../../src/sim/world.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8')), w = loadWorld(true);
let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
const part = process.argv[2] ?? 'all', on = (n) => part === 'all' || part.split(',').includes(n);

if (on('fps')) {
  console.log('Same flight at every frame rate (in a storm):');
  const weather = { windFrom: 4.57, windSpeed: 18, gust: 1, storm: 1 };
  for (const name of ['by hand', 'autopilot']) {
    const at = {};
    for (const fps of [30, 60, 120, 144, 240]) {
      const r = rng(5), cmd = Array.from({ length: 900 }, () => ({ roll: Math.max(-1, Math.min(1, (r() - 0.5) * 2.4)), pitch: (r() - 0.55) * 0.8, tuck: r() > 0.8 ? 1 : 0, rate: 16 }));
      let sim = null; const input = { poll: () => ({ ...idleInput(), ...(name === 'by hand' && sim ? cmd[Math.floor(frame / fps * 5 + 1e-6)] : {}) }) }; let frame = 0;
      sim = new Sim(w, input, { exits, lines: LINES }); Object.assign(sim.state.weather, weather);
      if (name === 'by hand') sim.spawn({ x: 0, y: 3800, z: 0, heading: 200, speed: 55 }); else sim.playAutopilot('slabs');
      // Thirty-odd seconds of real time, then compare the blended position of that very moment.
      for (; frame < 32 * fps; frame++) { sim.update(1 / fps); sim.state.events.length = 0; }
      at[fps] = { p: [...sim.state.pos], q: [...sim.state.quat], c: [...sim.state.camera.pos], phase: sim.state.phase };
    }
    // By hand the stick changes on fifths of a second, which only these rates hit exactly.
    for (const fps of name === 'by hand' ? [30, 60, 120] : [30, 60, 120, 144]) {
      const e = (k) => Math.hypot(...at[fps][k].map((v, i) => v - at[240][k][i])) * 100;
      check(e('p') < 5 && e('c') < 8, `${name}, ${fps} against 240 fps after 32 s (${at[fps].phase}): pilot ${e('p').toFixed(3)} cm, camera ${e('c').toFixed(3)} cm apart`);
    }
  }
}

if (on('hit')) {
  console.log('Nothing is flown through (straight at it, no reflex, 30 fps):');
  const r = rng(11), hit = createHit();
  for (const [kind, speed, n] of [['terrain', 90, 160], ['tree', 80, 90], ['building', 75, 90], ['cable', 90, 90]]) {
    let shots = 0, stopped = 0, deep = 0, missed = [];
    for (let i = 0; shots < n && i < n * 30; i++) {
      // Aim at a real piece of the world.
      let tx, ty, tz;
      if (kind === 'terrain') { tx = -2600 + r() * 5000; tz = -3200 + r() * 6000; ty = w.ground(tx, tz); }
      if (kind === 'tree') { const t = w.trees, k = Math.floor(r() * t.x.length); if (t.height[k] < 14 || Math.abs(t.x[k]) > 4000 || Math.abs(t.z[k]) > 3500) continue; tx = t.x[k]; tz = t.z[k]; ty = t.y[k] + t.height[k] * 0.5; }
      if (kind === 'building') { const h = w.houses, k = Math.floor(r() * h.base.length), a = h.start[k] * 2; tx = (h.points[a] + h.points[a + 4]) / 2; tz = (h.points[a + 1] + h.points[a + 5]) / 2; if (Math.abs(tx) > 4000 || Math.abs(tz) > 3600) continue; ty = (h.base[k] + 2 + h.top[k]) / 2; }
      if (kind === 'cable') { const c = w.cables, k = Math.floor((r() * c.length) / 7) * 7, f = r(); tx = c[k] + (c[k + 3] - c[k]) * f; ty = c[k + 1] + (c[k + 4] - c[k + 1]) * f; tz = c[k + 2] + (c[k + 5] - c[k + 2]) * f; }
      const a = r() * 6.283, dive = 5 + r() * 40, d = 45, g = dive / 57.3, x = tx - Math.sin(a) * Math.cos(g) * d, y = ty + Math.sin(g) * d, z = tz + Math.cos(a) * Math.cos(g) * d;
      if (w.nearest(x, y, z, 60, hit).dist < 2 || y < w.ground(x, z) + 2) continue;
      if (w.sweep(x, y, z, tx, ty, tz, 0.15, hit) >= 1 && kind !== 'cable') continue;
      shots++;
      const sim = new Sim(w, { poll: () => ({ ...idleInput(), pitch: 0.3, rate: 30 }) }, { exits }); sim.air.strength = 0;
      Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0 });
      sim.spawn({ x, y, z, heading: a * 57.2958, speed, dive });
      // Hold the exact line of the shot.
      const v = [Math.sin(a) * Math.cos(g) * speed, -Math.sin(g) * speed, -Math.cos(a) * Math.cos(g) * speed];
      let met = false;
      for (let f = 0; f < 24 && !met; f++) {
        for (let k = 0; k < 3; k++) sim.suit.vel[k] = v[k];
        sim.update(1 / 30);
        const p = sim.state.pos; if (sim.state.phase === 'flight') deep = Math.max(deep, w.ground(p[0], p[2]) - p[1]);
        met = sim.state.phase !== 'flight' || sim.state.sliding;
      }
      if (met) stopped++; else missed.push([tx, ty, tz].map(Math.round) + ` d ${w.nearest(...sim.state.pos, 50, hit).dist.toFixed(1)}`);
    }
    check(stopped === shots && deep < 0.3, `${kind} at ${(speed * 3.6).toFixed(0)} km/h: ${stopped} of ${shots} stopped, deepest point under ground while flying ${deep.toFixed(2)} m${missed.length ? ' missed ' + missed.slice(0, 3).join(' | ') : ''}`);
  }
}

if (on('state')) {
  console.log('State contract, events and cameras on real flights:');
  for (const [line, mode] of [['expert', 'chase'], ['wall', 'helmet'], ['slabs', 'cinematic'], ['trees', 'chase']]) {
    let bad = '', under = -99, jump = 0, cuts = 0, quats = 0, prev = null, slow = 1, inTree = 0, turnMax = 0, frames = 0, misses = [], close = 99, last = -9;
    const r = flight(w, { exits, lines: LINES, auto: line, mode, onFrame: (s) => {
      frames++;
      const nums = [...s.pos, ...s.quat, ...s.vel, ...s.angVel, s.airspeed, s.aoa, s.sideslip, s.bank, s.gLoad, s.pressure, s.canopy, s.agl, s.proximity, ...s.proximityDir, s.turbulence, ...s.wind, ...s.camera.pos, ...s.camera.quat, s.camera.fovY, s.camera.shake, ...s.camera.vel, ...Object.values(s.controls), ...Object.values(s.stats), s.timeScale, s.stall];
      if (nums.some((v) => !Number.isFinite(v))) bad = `not finite at ${s.stats.airtime.toFixed(2)} s`;
      for (const v of [s.pressure, s.canopy, s.turbulence, s.camera.shake, s.stall, s.controls.tuck]) if (v < 0 || v > 1) bad = `out of 0..1 at ${s.stats.airtime.toFixed(2)} s`;
      quats = Math.max(quats, Math.abs(Math.hypot(...s.quat) - 1), Math.abs(Math.hypot(...s.camera.quat) - 1));
      const c = s.camera, g = w.ground(c.pos[0], c.pos[2]) - c.pos[1]; under = Math.max(under, g);
      if (s.phase === 'flight' && w.crown(...c.pos) > 0) inTree++;
      slow = Math.min(slow, s.timeScale);
      if (c.cut) cuts++;
      else if (prev) {
        const d = Math.hypot(...c.pos.map((v, i) => v - prev.pos[i])) * 60, dot = Math.min(1, Math.abs(c.quat.reduce((a, v, i) => a + v * prev.quat[i], 0)));
        if (s.phase === 'flight' || s.phase === 'canopy') { jump = Math.max(jump, d - prev.v); turnMax = Math.max(turnMax, 2 * Math.acos(dot) * 57.3 * 60); }
      }
      prev = { pos: [...c.pos], quat: [...c.quat], v: Math.hypot(...s.vel) };
      for (const e of s.events) if (e.type === 'nearMiss') { misses.push(e.value); if (last > 0) close = Math.min(close, s.stats.airtime - last); last = s.stats.airtime; }
    } });
    const types = r.events.map((e) => e.type), order = types.filter((t) => ['countdown', 'jump', 'pressurized', 'deploy', 'canopyOpen', 'land'].includes(t)).join(' ');
    check(!bad && quats < 1e-6, `${line} ${mode}: ${frames} frames, all values finite and in range${bad ? ': ' + bad : ''}`);
    check(order === 'countdown countdown countdown jump pressurized deploy canopyOpen land', `events in order: ${order}`);
    check(under < -0.25, `camera stays ${(-under).toFixed(2)} m or more above ground, frames inside a crown ${inTree}, cuts ${cuts}`);
    check(jump < 45, `no camera jumps: at most ${jump.toFixed(0)} m/s faster than the pilot, fastest view turn ${turnMax.toFixed(0)} deg/s, slowest time ${slow.toFixed(2)}`);
    console.log(`        near misses ${misses.length}, closest ${misses.length ? Math.min(...misses).toFixed(1) : '-'} m, never closer than ${close.toFixed(2)} s to each other`);
  }
}

if (on('cost')) {
  console.log('Cost per frame on one thread (fastest of five identical flights, so that other programs do not count):');
  for (const [name, fps] of [['trees', 60], ['valley', 60], ['wall', 120], ['expert', 30]]) {
    const input = { poll: () => idleInput() }; let best = null;
    for (let k = 0; k < 6; k++) {
      const sim = new Sim(w, input, { exits, lines: LINES }), times = []; sim.seed = 1; sim.playAutopilot(name);
      while (!['landed', 'crashed'].includes(sim.state.phase)) { const a = performance.now(); sim.update(1 / fps); times.push(performance.now() - a); sim.state.events.length = 0; }
      if (k === 0) continue; // warm-up
      if (!best) best = times; else for (let i = 0; i < Math.min(best.length, times.length); i++) best[i] = Math.min(best[i], times[i]);
    }
    const t = best.slice().sort((a, b) => a - b), q = (p) => (t[Math.floor(t.length * p)] * 1000).toFixed(0);
    check(t.at(-1) < 1, `${name} at ${fps} fps: median ${q(0.5)} us, 99% ${q(0.99)} us, worst ${t.at(-1).toFixed(2)} ms over ${t.length} frames`);
  }
}
console.log(failed ? `${failed} checks failed` : 'all checks passed'); process.exitCode = failed ? 1 : 0;
