// CPU cost of the interface on the main thread, from a Chrome trace of a wild flight: speed and height never stand still. Every frame also does 3 ms of other work, as the game does; without it the processor
// clocks down and everything looks slower than it is. The same loop without the interface is subtracted.
// usage: node tools/tests/ui/perf.mjs [--size 3008x1692] [--dpr 2] [--seconds 4] [--detail]
import { arg, flag, sizeOf, withPage } from './lib.mjs';

const [width, height] = sizeOf(arg('size', '1728x1117')), dpr = Number(arg('dpr', 2)), seconds = Number(arg('seconds', 4));
const STEPS = ['FunctionCall', 'UpdateLayoutTree', 'Layout', 'PrePaint', 'Paint', 'Layerize', 'Commit'];
/** How often style and layout ran and how much each pass touched. */
function detail(events) {
  const table = (name, key) => {
    const groups = {};
    for (const e of events) if (e.name === name) (groups[key(e)] ??= []).push(e.dur / 1000);
    console.log(name);
    for (const [k, v] of Object.entries(groups).sort((a, b) => b[1].length - a[1].length).slice(0, 8)) console.log(`    ${String(v.length).padStart(4)} times ${(v.reduce((a, b) => a + b) / v.length).toFixed(3)} ms  ${k}`);
  };
  table('UpdateLayoutTree', (e) => `${e.args.elementCount} elements`);
  table('Layout', (e) => `${e.args.beginData?.dirtyObjects} of ${e.args.beginData?.totalObjects} objects, ${e.args.endData?.layoutRoots?.length} roots`);
}

await withPage(async ({ url, launch }) => {
  const page = await launch({ width, height, deviceScaleFactor: dpr });
  await page.goto(url({ bare: '' }));
  await page.evaluate(() => window.demo.ready);
  const run = (idle) => page.evaluate(async ({ idle, seconds }) => {
    const { ui, state } = window.demo, js = [];
    state.phase = 'countdown'; ui.update(state);
    state.phase = 'flight'; state.phaseTime = 0; state.pos = [0, 1500, 0];
    let last = performance.now(); const end = last + seconds * 1000;
    await new Promise((done) => {
      const frame = (now) => {
        const dt = Math.min(0.05, (now - last) / 1000); last = now;
        while (performance.now() - now < 3); // the rest of the game
        state.dt = dt; state.time += dt; state.phaseTime += dt;
        const t = state.time;
        state.airspeed = (200 + 45 * Math.sin(t * 0.9) + 8 * Math.sin(t * 3.1)) / 3.6;
        state.agl = 420 + 380 * Math.sin(t * 0.7);
        const a = performance.now();
        if (!idle) ui.update(state);
        js.push(performance.now() - a);
        if (now < end) requestAnimationFrame(frame); else done();
      };
      requestAnimationFrame(frame);
    });
    js.sort((x, y) => x - y);
    return { frames: js.length, mean: js.reduce((x, y) => x + y, 0) / js.length, p99: js[Math.floor(js.length * 0.99)] };
  }, { idle, seconds });
  const trace = async (idle) => {
    await page.tracing.start({ categories: ['devtools.timeline'] });
    const js = await run(idle);
    const { traceEvents } = JSON.parse(new TextDecoder().decode(await page.tracing.stop()));
    // The thread that runs our frames.
    const count = new Map();
    for (const e of traceEvents) if (e.name === 'FireAnimationFrame') { const k = `${e.pid} ${e.tid}`; count.set(k, (count.get(k) ?? 0) + 1); }
    const main = [...count].sort((a, b) => b[1] - a[1])[0][0];
    const sum = Object.fromEntries(STEPS.map((n) => [n, 0]));
    for (const e of traceEvents) if (e.ph === 'X' && e.name in sum && `${e.pid} ${e.tid}` === main) sum[e.name] += e.dur / 1000;
    // What every single frame costs, from one animation frame to the next.
    const mine = traceEvents.filter((e) => e.ph === 'X' && `${e.pid} ${e.tid}` === main).sort((a, b) => a.ts - b.ts), frames = [];
    for (const e of mine) {
      if (e.name === 'FireAnimationFrame') frames.push(0);
      else if (STEPS.includes(e.name) && e.name !== 'FunctionCall' && frames.length) frames[frames.length - 1] += e.dur / 1000;
    }
    frames.sort((a, b) => a - b);
    if (flag('detail') && !idle) detail(traceEvents.filter((e) => e.ph === 'X' && `${e.pid} ${e.tid}` === main));
    return { js, frames, per: Object.fromEntries(STEPS.map((n) => [n, sum[n] / js.frames])) };
  };
  await run(false);
  const idle = await trace(true), base = idle.frames.reduce((a, b) => a + b, 0) / idle.frames.length, busy = await trace(false);
  const at = (q) => Math.max(0, busy.frames[Math.floor((busy.frames.length - 1) * q)] - base).toFixed(3);
  const steps = STEPS.slice(1).map((n) => [n, busy.per[n] - idle.per[n]]), total = steps.reduce((a, [, v]) => a + v, busy.js.mean);
  console.log(`${width}x${height} @${dpr}x: ${total.toFixed(3)} ms per frame on average, median ${at(0.5)}, 95 % below ${at(0.95)}`);
  console.log(`   update() ${busy.js.mean.toFixed(3)}, ${steps.map(([n, v]) => `${n} ${v.toFixed(3)}`).join(', ')}`);
});
