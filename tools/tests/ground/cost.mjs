// GPU cost of the ground module, measured with it on and off in one page load, plus the number of instances drawn.
//   node tools/tests/ground/cost.mjs --query "site=meadow&data=/@fs/<sites>" --at "stand:-2531,1726,1.7,8,-8;fly:-2531,1726,3,8,-10,60"
// --at: name:x,z,height above ground,yaw,pitch[,speed in m/s along the view]
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockExclusive } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ground/cost.mjs --query ... --at ...', {
  at: { type: 'str', arg: 'list', help: 'cameras' }, rounds: { type: 'num', def: 3, arg: 'n', help: 'on/off rounds' },
  frames: { type: 'num', def: 90, arg: 'n', help: 'frames per measurement' }, ...APP_OPTIONS,
});

await run(async () => {
  await lockExclusive('ground cost');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, page: o.page ?? '/tools/tests/ground/index.html' }, { uncapped: true });
  const rows = [['camera', 'frame', 'compute', 'gbuffer', 'shadows', 'lighting', 'cpu ms', 'grass by LOD', 'other instances']];
  for (const item of o.at.split(';')) {
    const [name, list] = item.split(':');
    const [x, z, agl, yaw, pitch, speed = 0] = list.split(',').map(Number);
    const r = await app.ev(`cost ${name}`, 60e3, async (x, z, agl, yaw, pitch, speed, rounds, frames) => {
      const w = window.__wing, eng = w.engine, mods = eng.modules, g = mods.find((m) => m.name === 'ground');
      const all = [...mods], a = (yaw * Math.PI) / 180;
      const set = (on) => { mods.length = 0; mods.push(...(on ? all : all.filter((m) => m !== g))); };
      const sum = { on: {}, off: {}, cpuOn: 0, cpuOff: 0, gpuOn: [], gpuOff: [] };
      for (let k = 0; k < rounds * 2; k++) {
        const on = k % 2 === 0;
        set(on);
        w.setCamera({ pos: [x, 0, z], agl, yaw, pitch, fovY: 65 });
        if (speed) w.setMotion({ vel: [Math.sin(a) * speed, 0, -Math.cos(a) * speed], yawRate: 0, follow: agl });
        for (const p in eng.profiler.ms) delete eng.profiler.ms[p];
        eng.profiler.gpuMs = 0;
        await w.step(1 / 60, frames);
        await new Promise((ok) => setTimeout(ok, 30));
        const s = w.stats();
        const t = on ? sum.on : sum.off;
        for (const p in s.passes) t[p] = (t[p] ?? 0) + s.passes[p] / rounds;
        sum[on ? 'cpuOn' : 'cpuOff'] += s.cpuMs / rounds;
        sum[on ? 'gpuOn' : 'gpuOff'].push(s.gpuMs);
      }
      set(true);
      await w.step(1 / 60, 2);
      sum.counts = (await g.count?.(eng)) ?? null;
      return sum;
    }, x, z, agl, yaw, pitch, speed, o.rounds, o.frames);
    const d = (p) => (r.on[p] ?? 0) - (r.off[p] ?? 0);
    const compute = r.on.ground ?? 0;
    // First to last pass of a frame, with minus without the module. Passes overlap on this GPU, so this is the honest number.
    const mid = (a) => [...a].sort((p, q) => p - q)[a.length >> 1];
    const total = mid(r.gpuOn) - mid(r.gpuOff);
    rows.push([name, total.toFixed(2), compute.toFixed(3), d('gbuffer').toFixed(3), d('shadows').toFixed(3), d('lighting').toFixed(3), (r.cpuOn - r.cpuOff).toFixed(2), r.counts?.grass?.join(' ') ?? '', r.counts ? Object.entries(r.counts).filter(([k]) => k !== 'grass').map(([k, v]) => `${k} ${v}`).join(', ') : '']);
  }
  console.log(table(rows));
  return app.finish();
});
