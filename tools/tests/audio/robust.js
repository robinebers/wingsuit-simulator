// Feeds the sound engine everything that can go wrong and checks that it neither throws nor breaks its output.
//   node tools/sfx/render.mjs --eval tools/tests/audio/robust.js
(async () => {
  const { createAudio } = await import('/src/audio/index.ts');
  const { begin, advance } = await import('/tools/sfx/scenarios.ts');
  const RATE = 48000;
  const FRAME = 768;
  const errors = [];
  const complain = console.error;
  console.error = (...a) => errors.push(a.map(String).join(' '));

  /** Runs `seconds` of a flight and lets `meddle` change state or engine in every frame. */
  async function run(flight, seconds, meddle) {
    const frames = Math.ceil((seconds * RATE) / FRAME);
    const ctx = new OfflineAudioContext(2, frames * FRAME, RATE);
    const audio = createAudio({ context: ctx, music: false });
    let threw = null;
    audio.update(begin(flight)); // before init: must be ignored
    await Promise.all([audio.init(), audio.init()]);
    const state = begin(flight);
    for (let k = 0; k < frames; k++) {
      ctx.suspend((k * FRAME) / RATE).then(async () => {
        advance(flight, state, (k * FRAME) / RATE, FRAME / RATE);
        // Parts that meddle() takes away come back after the engine has seen the state without them.
        const whole = { ...state };
        try {
          await meddle((k * FRAME) / RATE, state, audio);
          audio.update(state);
        } catch (e) {
          threw ??= String(e);
        }
        for (const part of ['weather', 'camera', 'controls']) state[part] ??= whole[part];
        await audio.graph?.flush();
        ctx.resume();
      });
    }
    const out = await ctx.startRendering();
    const x = out.getChannelData(0);
    /** Root mean square between two moments, dB. */
    const level = (a, b) => {
      let e = 0;
      for (let i = Math.floor(a * RATE); i < b * RATE; i++) e += x[i] * x[i];
      return 10 * Math.log10(e / ((b - a) * RATE) + 1e-12);
    };
    /** Largest jump between neighbouring samples in a window, relative to full scale. */
    const jump = (a, b) => {
      let j = 0;
      for (let i = Math.floor(a * RATE) + 1; i < b * RATE; i++) j = Math.max(j, Math.abs(x[i] - x[i - 1]));
      return j;
    };
    return { finite: x.every(Number.isFinite), threw, level, jump, audio };
  }

  const results = [];
  const check = (name, ok, detail) => results.push(`${ok ? 'pass' : 'FAIL'} ${name}${detail === undefined ? '' : `: ${detail}`}`);

  const paused = await run('dive', 6, (t, s) => { s.paused = t > 2 && t < 4; });
  check('pause is silence, then the roar is back', paused.level(3, 3.9) < -70 && paused.level(5, 6) > -30, `${paused.level(1, 2).toFixed(0)}, ${paused.level(3, 3.9).toFixed(0)}, ${paused.level(5, 6).toFixed(0)} dB`);
  check('pausing does not click', paused.jump(1.9, 2.4) < 0.25, paused.jump(1.9, 2.4).toFixed(3));

  const muted = await run('dive', 5, (t, s, a) => { s.muted = t > 1 && t < 2; if (t > 3 && t < 3.02) a.setMuted(true); });
  check('state.muted and setMuted', muted.level(1.5, 1.9) < -70 && muted.level(2.5, 2.9) > -30 && muted.level(4, 5) < -70, `${muted.level(1.5, 1.9).toFixed(0)}, ${muted.level(2.5, 2.9).toFixed(0)}, ${muted.level(4, 5).toFixed(0)} dB`);

  const reset = await run('dive', 5, (t, s) => { if (t >= 2 && t < 2.016) s.events.push({ type: 'reset' }); });
  check('reset in full flight does not click', reset.jump(1.95, 2.3) < 0.25, reset.jump(1.95, 2.3).toFixed(3));

  const poison = [NaN, Infinity, -Infinity, undefined, null];
  let good = null;
  const bad = await run('wall', 6, (t, s) => {
    if (t < 1) good = structuredClone(s);
    if (t > 4 && good) Object.assign(s, good, { time: s.time, events: s.events }), (good = null);
    if (t < 1 || t > 4) return;
    const v = poison[Math.floor(t * 20) % poison.length];
    const target = ['airspeed', 'aoa', 'bank', 'gLoad', 'pressure', 'proximity', 'turbulence', 'timeScale', 'agl', 'stall'][Math.floor(t * 7) % 10];
    s[target] = v;
    s.vel = [v, 0, 0];
    s.proximityDir = [v, v, v];
    s.camera.quat = [v, 0, 0, 1];
    s.weather.precipHere = v;
    s.weather.cloudBase = v;
    s.events.push({ type: 'nearMiss', value: v, dir: [v, 0, 0] }, { type: 'land', value: v }, { type: 'lightning', pos: [v, 0, 0], energy: v });
  });
  check('broken numbers', bad.finite && !bad.threw && bad.level(5, 6) > -40, `finite ${bad.finite}, threw ${bad.threw}, afterwards ${bad.level(5, 6).toFixed(0)} dB`);

  const hollow = await run('dive', 4, (t, s) => { if (t > 1 && t < 2) delete s[['weather', 'camera', 'controls'][Math.floor(t * 30) % 3]]; });
  check('missing parts of the state', hollow.finite && !hollow.threw && hollow.level(3, 4) > -40, `threw ${hollow.threw}, afterwards ${hollow.level(3, 4).toFixed(0)} dB`);

  const late = await run('dive', 3, (t, s, a) => { if (t > 1) a.dispose(); });
  check('dispose while flying', !late.threw, late.threw ?? 'quiet');

  // The game loop dies: the wind must not howl on for ever.
  const ctx = new OfflineAudioContext(2, 4 * RATE, RATE);
  const audio = createAudio({ context: ctx, music: false });
  await audio.init();
  const s = begin('dive');
  for (let k = 0; k < 90; k++) ctx.suspend((k * FRAME) / RATE).then(async () => { advance('dive', s, (k * FRAME) / RATE, FRAME / RATE); audio.update(s); await audio.graph.flush(); ctx.resume(); });
  const y = (await ctx.startRendering()).getChannelData(0);
  const tail = Math.max(...y.subarray(3.4 * RATE).map(Math.abs));
  check('a frozen game falls silent', tail < 1e-3, tail.toExponential(1));

  console.error = complain;
  check('errors are reported but not in a flood', errors.length > 0 && errors.length < 40, `${errors.length} lines, first: ${errors[0]?.slice(0, 90)}`);
  return results;
})();
