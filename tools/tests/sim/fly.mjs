// Headless flights for the tests: runs the real Sim frame by frame with any input and records the trajectory.
import { loadWorld } from './load.mjs';
const { Sim } = await import('../../../src/sim/sim.ts');
const { idleInput } = await import('../../../src/sim/pilot.ts');
export { idleInput, loadWorld, Sim };

/**
 * `control(t, sim)` returns a partial InputFrame for this frame (t = seconds of airtime). Stops after landing, crash or `max` seconds.
 */
export function flight(world, { exit, exits, lines, auto, control = () => ({}), fps = 60, max = 420, weather, strength, onFrame, mode, seed, arcade } = {}) {
  let sim;
  const input = { poll: () => ({ ...idleInput(), ...(sim && !auto ? control(sim.state.stats.airtime, sim) : {}) }) };
  sim = new Sim(world, input, { exits, lines, arcade });
  if (seed) sim.seed = seed;
  if (weather) Object.assign(sim.state.weather, weather);
  if (mode) sim.rig.mode = mode;
  if (auto) sim.playAutopilot(auto); else { sim.reset(exit); sim.start(); }
  const st = sim.state, events = [], path = [];
  if (strength !== undefined) Object.defineProperty(sim.air, 'strength', { get: () => strength, set() {} });
  let t = 0, n = 0, worst = 0, cpu = 0;
  while (t < max) {
    const a = performance.now();
    sim.update(1 / fps);
    const c = performance.now() - a; cpu += c; if (n > 200) worst = Math.max(worst, c);
    t += 1 / fps; n++;
    for (const e of st.events) events.push({ t: st.stats.airtime, ...e });
    onFrame?.(st, sim, t);
    st.events.length = 0; st.camera.cut = false;
    if (n % Math.round(fps / 10) === 0 && st.stats.airtime > 0) path.push([st.stats.airtime, ...st.pos, st.airspeed, st.agl, st.proximity, st.gLoad, st.bank, st.controls.pitch, Math.hypot(...st.vel)]);
    if (st.phase === 'landed' || st.phase === 'crashed') { if (st.phaseTime > 0.2) break; }
  }
  return { sim, state: st, events, path, end: st.phase, time: st.stats.airtime, cpu: cpu / n, worst };
}
