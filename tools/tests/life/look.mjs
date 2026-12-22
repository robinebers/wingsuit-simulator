// Pictures of the life module's actors from a given distance, still or as a filmstrip, all on one contact sheet.
//
//   node tools/tests/life/look.mjs --shots "canopy#3,d=12,yaw=sun+30,pitch=10,t=40; chough#5,d=5"
//   node tools/tests/life/look.mjs --shots "chough#0,d=9,strip=8,dt=0.05"
//   node tools/tests/life/look.mjs --shots "canopy#3,d=40,fly=60,side=7,strip=8,dt=0.1"
//
// Per shot: kind#index (index counts within its kind), d distance, yaw view direction ("h+90" relative to the heading,
// "sun+20" relative to the sun), pitch, fov, t life clock, strip = frames, dt = seconds between them, follow=0 keeps the
// camera still, up = metres above the actor's middle to aim at, name. fly = speed in m/s of a camera that starts d metres before
// the actor, looks straight ahead and passes it `side` metres to its left.
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/life/look.mjs --shots "canopy#0,d=20; chough#1,d=6"', {
  shots: { type: 'str', arg: 'list', help: 'what to look at, see the top of the file' },
  frames: { type: 'num', def: 40, arg: 'n', help: 'frames before each picture' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  pilot: { type: 'vec', len: 3, arg: 'x,y,z', help: 'put the flying pilot here, relative to the actor, to see who looks up or flies off' },
  cols: { type: 'num', arg: 'n', help: 'columns of the sheet' },
  each: { type: 'bool', def: false, help: 'also write every picture in full size' },
  ...APP_OPTIONS,
});

const parse = (s) => {
  const [who, ...rest] = s.trim().split(',');
  const [kind, index] = who.split('#');
  const a = { kind, index: Number(index ?? 0), d: 15, yaw: 'h+140', pitch: -5, fov: 40, t: 20, strip: 1, dt: 0.1, follow: 1, up: 0, fly: 0, side: 6 };
  for (const r of rest) { const [k, v] = r.split('=').map((x) => x.trim()); a[k] = k === 'yaw' || k === 'name' ? v : Number(v); }
  return a;
};

await run(async () => {
  if (!o['no-lock']) await lockShared('life look.mjs');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots');
  const app = await openApp(o);
  await app.call('freeze', true);
  if (o.sun || o.phase) await app.apply({ sun: o.sun, phase: o.phase });
  // The lens fogs up when a camera jumps from cold into warm air. Not what we want to look at here.
  await app.ev('dry lens', 5e3, () => { const p = window.__wing.engine?.modules.find((m) => m.name === 'post'); if (p?.surface?.force) Object.assign(p.surface.force, { fog: 0, mist: 0, rain: 0, snow: 0 }); });
  const items = [];
  for (const s of o.shots.split(';').map(parse)) {
    /** Puts the camera in front of the actor at the clock's time and returns the angles used. */
    const aim = (move, gone = 0) => app.ev('aim', 20e3, async (s, move, pilot, gone) => {
      const m = await import('/src/render/life/actors.ts');
      const w = window.__wing;
      if (move) { m.lifeClock.t = s.t; m.lifeClock.rate = 0; await w.step(1 / 60, 2); }
      const all = m.actors().filter((a) => a.kind === s.kind);
      const a = all[s.index % all.length];
      if (!a) throw new Error(`no actor of kind ${s.kind}`);
      const deg = Math.PI / 180, heading = Math.atan2(a.forward[0], -a.forward[2]) / deg, sun = w.state.sunAzimuth / deg;
      const y = String(s.yaw), yaw = y.startsWith('h') ? heading + Number(y.slice(1) || 0) : y.startsWith('sun') ? sun + Number(y.slice(3) || 0) : Number(y);
      const c = Math.cos(s.pitch * deg);
      const dir = [Math.sin(yaw * deg) * c, Math.sin(s.pitch * deg), -Math.cos(yaw * deg) * c];
      const at = [a.pos[0], a.pos[1] + s.up, a.pos[2]];
      if (pilot) {
        // The sim writes its own pilot every frame, so ours is slipped in just for the life module.
        const life = w.engine.modules.find((x) => x.name === 'life');
        life.__update ??= life.update;
        const pos = at.map((v, i) => v + pilot[i]);
        life.update = function (e, f) {
          const s = f.state, keep = [s.phase, s.pos, s.vel];
          [s.phase, s.pos, s.vel] = ['flight', pos, [30, -12, 30]];
          try { life.__update.call(this, e, f); } finally { [s.phase, s.pos, s.vel] = keep; }
        };
      }
      if (s.fly) {
        // The way is fixed when the shot starts, the actor moves on.
        const right = [Math.cos(yaw * deg), 0, Math.sin(yaw * deg)];
        const p = (window.__path = move ? { from: at.map((v, i) => v - dir[i] * s.d - right[i] * s.side), dir, yaw } : window.__path);
        w.setCamera({ pos: p.from.map((v, i) => v + p.dir[i] * s.fly * gone), yaw: p.yaw, pitch: s.pitch, fovY: s.fov });
      } else w.setCamera({ pos: at.map((v, i) => v - dir[i] * s.d), yaw, pitch: s.pitch, fovY: s.fov });
      if (!move) w.state.camera.cut = false;                       // the camera glides on: history and motion blur stay
      return { at, speed: Math.hypot(...a.vel), n: all.length };
    }, s, move, o.pilot, gone);
    const label = s.name ?? `${s.kind}#${s.index} ${s.d} m`;
    app.log.where = label;
    let info = await aim(true);
    if (s.strip > 1) {
      await app.step(12);
      await app.ev('run', 5e3, async () => { (await import('/src/render/life/actors.ts')).lifeClock.rate = 1; });
      let gone = 0;
      for (let i = 0; i < s.strip; i++) {
        // Real steps of a sixtieth so that motion blur and temporal AA see what the player would see.
        const n = Math.max(1, Math.round(s.dt * 60));
        for (let k = 0; k < n; k++) { gone += 1 / 60; if (s.follow) info = await aim(false, gone); await app.step(1); }
        const img = await app.grab();
        items.push({ img, label: i ? '' : label, sub: `${((i + 1) * n / 60).toFixed(2)} s` });
        if (o.each) writePng(path.join(dir, `${label.replace(/[^\w.-]+/g, '_')}_${i}.png`), img);
      }
    } else {
      await app.settle(15);
      await app.step(o.frames);
      const img = await app.grab();
      items.push({ img, label, sub: `${info.at.map(Math.round).join(',')}  ${info.speed.toFixed(1)} m/s` });
      if (o.each) writePng(path.join(dir, `${label.replace(/[^\w.-]+/g, '_')}.png`), img);
    }
  }
  const stats = await app.stats();
  const file = path.join(dir, 'sheet.png');
  writePng(file, contactSheet(items, { cols: o.cols }));
  console.log(file);
  console.error('gpu passes', JSON.stringify(stats?.passes));
  return app.finish();
});
