// Flight model in still air without ground: steady polar, dives, flare, turns, stall, exit arc.
import './ts.mjs';
const { createSuit, stepSuit: step, stickCommand, suitForces, SUIT } = await import('../../../src/sim/wingsuit.ts');
const cmd = { alpha: 0, bank: 0, tuck: 0 };
/** Stick in, one step out: the way a player flies. */
const stepSuit = (s, stick, wind, roll, agl, exit, dt) => step(s, stickCommand(s, stick, exit, cmd), wind, roll, agl, exit, dt);
const { airDensity } = await import('../../../src/sim/air.ts');
const DEG = Math.PI / 180, H = 1 / 240, calm = [0, 0, 0];
const f1 = (v, n = 1) => v.toFixed(n).padStart(6);
let fail = 0;
const check = (ok, text) => { if (!ok) fail++; console.log(ok ? '  ok  ' : '  FAIL', text); };

function start(y, V, gamma) {
  const s = createSuit();
  s.pos = [0, y, 0]; s.vel = [0, V * Math.sin(gamma), -V * Math.cos(gamma)]; s.pressure = 1; s.gammaSlow = gamma;
  s.quat = [Math.sin((gamma + 6 * DEG) / 2), 0, 0, Math.cos((gamma + 6 * DEG) / 2)];
  return s;
}
/** Flies with constant stick, holding altitude (density) constant by moving the pilot back up. */
function steady(stick, y = 2000, T = 70) {
  const s = start(y, 50, -0.33);
  let sum = [0, 0, 0, 0, 0], n = 0;
  for (let t = 0; t < T; t += H) {
    stepSuit(s, stick, calm, 0, 1000, { time: -1 }, H); s.pos[1] = y;
    if (t > T - 12) { sum[0] += Math.hypot(s.vel[0], s.vel[2]); sum[1] += -s.vel[1]; sum[2] += s.alpha; sum[3] += s.load; sum[4] += s.airspeed; n++; }
  }
  const [vh, vs, a, g, v] = sum.map((x) => x / n);
  return { vh, vs, v, ld: vh / vs, a: a / DEG, g, s };
}
console.log('Steady flight at 2000 m, hands level\n  stick tuck  km/h   sink  glide  alpha');
const table = [];
for (const [p, k] of [[-1, 0], [-0.75, 0], [-0.5, 0], [-0.35, 0], [-0.2, 0], [-0.1, 0], [0, 0], [0.25, 0], [0.5, 0], [0.75, 0], [1, 0], [0, 0.5], [0, 1], [0.5, 1], [1, 1], [-0.5, 1]]) {
  const r = steady({ pitch: p, roll: 0, tuck: k });
  table.push({ p, k, ...r });
  console.log(' ', f1(p, 2), f1(k, 1), f1(r.v * 3.6, 0), f1(r.vs), f1(r.ld, 2), f1(r.a));
}
const best = table.reduce((a, b) => (b.ld > a.ld ? b : a)), cruise = table.find((r) => r.p === 0 && r.k === 0);
check(best.ld > 2.85 && best.ld < 3.3 && best.v > 44 && best.v < 52, `best glide ${best.ld.toFixed(2)} at ${(best.v).toFixed(1)} m/s`);
check(cruise.v * 3.6 > 170 && cruise.v * 3.6 < 200, `hands-off cruise ${(cruise.v * 3.6).toFixed(0)} km/h, glide ${cruise.ld.toFixed(2)}`);
const slow = table[0];
check(slow.v > 22 && slow.v < 36 && slow.vs > 9, `full pull does not hover: ${(slow.v * 3.6).toFixed(0)} km/h, sinking ${slow.vs.toFixed(1)} m/s`);

// Coefficients against angle of attack, to see the stall.
const co = { lift: 0, drag: 0, stall: 0 };
let cl = 0, ca = 0;
console.log('\nalpha   CL     CD    L/D   (spread)     CL     CD   (tuck)');
for (let a = -6; a <= 90; a += a < 48 ? 3 : 14) {
  suitForces(a * DEG, 0, 1, 1, co); const l = co.lift / SUIT.area, d = co.drag / SUIT.area;
  if (l > cl) { cl = l; ca = a; }
  suitForces(a * DEG, 1, 1, 1, co);
  console.log(f1(a, 0), f1(l, 3), f1(d, 3), f1(l / d, 2), '        ', f1(co.lift / SUIT.areaTuck, 3), f1(co.drag / SUIT.areaTuck, 3));
}
check(ca >= 30 && ca <= 39, `lift peaks at ${ca} degrees with CL ${cl.toFixed(2)}`);

// Dives from 4000 m, density changing with height.
console.log('\nDives from 4000 m starting at cruise:');
for (const [name, p, k] of [['stick forward', 1, 0], ['tuck', 0, 1], ['tuck + forward', 1, 1]]) {
  const s = start(4000, 53, -0.33); let max = 0, t = 0, t280 = 0, y280 = 0, at = 0;
  for (; s.pos[1] > 1200; t += H) { stepSuit(s, { pitch: p * Math.min(1, t / 0.3), roll: 0, tuck: k * Math.min(1, t / 0.3) }, calm, 0, 1000, { time: -1 }, H); if (s.airspeed > max) { max = s.airspeed; at = s.pos[1]; } if (!t280 && s.airspeed * 3.6 > 280) { t280 = t; y280 = 4000 - s.pos[1]; } }
  console.log(`  ${name.padEnd(15)} top ${(max * 3.6).toFixed(0)} km/h at ${at.toFixed(0)} m, path ${(s.gamma / DEG).toFixed(0)} deg, 280 km/h after ${t280.toFixed(1)} s and ${y280.toFixed(0)} m`);
  if (k) check(max * 3.6 > 285 && max < 98, `${name}: beyond 280 km/h and finite`);
}

// Flare: dive, then pull with several strengths. Height gained above the lowest point.
console.log('\nFlare after 9 s of dive (height gained above the lowest point):');
let bestGain = 0;
for (const [dive, tuck] of [[0, 0], [0.6, 0], [1, 0], [0.5, 1]]) {
  let row = [], v0 = 0;
  for (const pull of [0.25, 0.35, 0.5, 0.7, 1]) {
    const s = start(3000, 52, -0.33); let low = 1e9, high = -1e9, vmin = 99, gmax = 0;
    for (let t = 0; t < 24; t += H) {
      const d = t < 9 ? Math.min(1, t / 0.3) : 0, u = t < 9 ? 0 : Math.min(1, (t - 9) / 0.35);
      stepSuit(s, { pitch: t < 9 ? dive * d : -pull * u, roll: 0, tuck: tuck * d }, calm, 0, 1000, { time: -1 }, H);
      if (t < 9) v0 = s.airspeed; else { low = Math.min(low, s.pos[1]); if (s.pos[1] - low > high) high = s.pos[1] - low; vmin = Math.min(vmin, s.airspeed); gmax = Math.max(gmax, s.load); }
    }
    bestGain = Math.max(bestGain, high); row.push(`${pull}: ${high.toFixed(0)} m (${gmax.toFixed(1)} g, min ${(vmin * 3.6).toFixed(0)})`);
  }
  console.log(`  from ${(v0 * 3.6).toFixed(0)} km/h  ${row.join('  ')}`);
}
check(bestGain > 30 && bestGain < 160, `best flare gains ${bestGain.toFixed(0)} m`);

// Turns: hold the roll stick for 12 s.
console.log('\nTurns at 2000 m, hands otherwise off, after 12 s:');
for (const [roll, pitch] of [[0.25, 0], [0.5, 0], [0.75, 0], [1, 0], [1, -0.4]]) {
  const s = start(2000, 52, -0.33); let head = 0, last = 0, t45 = 0, y0 = 2000, h1 = 0;
  for (let t = 0; t < 12; t += H) {
    stepSuit(s, { pitch: pitch * Math.min(1, t / 0.3), roll: roll * Math.min(1, t / 0.2), tuck: 0 }, calm, 0, 1000, { time: -1 }, H);
    if (!t45 && s.bank > roll * SUIT.bankMax * 0.9) t45 = t;
    if (t > 9 && !h1) h1 = s.heading; last = s.heading;
  }
  let rate = (last - h1); if (rate < 0) rate += 2 * Math.PI; rate /= 3;
  const vh = Math.hypot(s.vel[0], s.vel[2]);
  console.log(`  roll ${roll} pull ${pitch}: bank ${(s.bank / DEG).toFixed(0)}, ${(rate / DEG).toFixed(1)} deg/s, radius ${(vh / rate).toFixed(0)} m, ${s.load.toFixed(2)} g, ${(s.airspeed * 3.6).toFixed(0)} km/h, sink ${(-s.vel[1]).toFixed(1)}, slip ${(s.beta / DEG).toFixed(1)}, 90% bank after ${t45.toFixed(2)} s`);
}

// Exit: standing start with a push of 3 m/s, hands off.
{
  const s = createSuit(); s.pos = [0, 4000, 0]; s.vel = [0, 0.9, -3]; let out = [], next = 0;
  let level = 0;
  for (let t = 0; t < 30; t += H) {
    if (t >= next) { next += t < 12 ? 1 : 4; out.push(`  ${t.toFixed(0).padStart(3)} s  drop ${(4000 - s.pos[1]).toFixed(0).padStart(4)}  out ${(-s.pos[2]).toFixed(0).padStart(4)}  ${(s.airspeed * 3.6).toFixed(0).padStart(4)} km/h  path ${(s.gamma / DEG).toFixed(0).padStart(4)}  alpha ${(s.alpha / DEG).toFixed(0).padStart(4)}  bank ${(s.bank/DEG).toFixed(0).padStart(3)}  suit ${(s.pressure * 100).toFixed(0).padStart(4)}%  ${s.load.toFixed(2)} g`); }
    stepSuit(s, { pitch: 0, roll: 0, tuck: 0 }, calm, 0, 1000, { time: t < 15 ? t : -1 }, H);
    if (!level && t > 2 && s.gamma > -40 * DEG) level = 4000 - s.pos[1];
  }
  console.log('\nExit, hands off:\n' + out.join('\n'));
  check(level > 60 && level < 230, `gliding better than 1.2:1 after ${level.toFixed(0)} m of drop`);
}
console.log(fail ? `${fail} checks failed` : 'all checks passed');
process.exitCode = fail ? 1 : 0;
