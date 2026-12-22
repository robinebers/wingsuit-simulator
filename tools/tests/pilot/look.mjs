// Pictures of the pilot in the real renderer, without the simulation: every pose and camera on demand.
//   node tools/tests/pilot/look.mjs --shots neutral,turn,helmet --size 1280x800 --sheet
//   node tools/tests/pilot/look.mjs --list
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, P, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

/** cam: right, up, back of the pilot in metres; look: the same for the target. at: seconds into the phase. */
const fly = { phase: 'flight', V: 48, gamma: -22, bank: 0, pressure: 1, cam: [0, 1.0, 3.4], look: [0, 0.1, -0.6], fov: 62, run: 0.8 };
const SHOTS = {
  neutral: { ...fly },
  back: { ...fly, cam: [0.5, 1.1, 1.6], look: [0.05, 0, -0.2], fov: 52 },
  turn: { ...fly, roll: 1, bank: 48 }, left: { ...fly, roll: -1, bank: -48 },
  dive: { ...fly, tuck: 1, pitch: 0.8, V: 74, gamma: -48 }, flare: { ...fly, pitch: -1, V: 34, gamma: -4 },
  side: { ...fly, cam: [2.6, 0.3, -0.7], look: [0, 0, 0.1], fov: 46 }, front: { ...fly, cam: [0.9, -0.25, -2.6], look: [0, 0, 0], fov: 46 },
  under: { ...fly, cam: [0.8, -1.9, 0.8], look: [0, 0, 0.1], fov: 60 }, sunlit: { ...fly, heading: 300, cam: [0.9, 0.9, 2.6], look: [0, 0, 0], fov: 50 },
  wing: { ...fly, cam: [1.25, 0.55, 0.75], look: [0.5, -0.02, -0.2], fov: 42 }, feet: { ...fly, cam: [0.75, 0.35, 1.7], look: [0.4, 0, 0.85], fov: 40 },
  helmet: { ...fly, mode: 'helmet', cam: [0, 0.21, -0.8], look: [0, -0.1, -4], fov: 80 }, helmetdown: { ...fly, mode: 'helmet', cam: [0, 0.21, -0.8], look: [1.2, -0.9, -1.6], fov: 80 },
  head: { ...fly, cam: [0.75, 0.55, 0.1], look: [0, 0.12, -0.65], fov: 34 },
  stand: { phase: 'title', ground: true, cam: [-1.9, 0.5, 2.6], look: [0, 0, 0], fov: 44, run: 1.2 }, face: { phase: 'title', ground: true, cam: [1.35, 0.25, -2.1], look: [0, 0.3, 0], fov: 46, run: 1.2 },
  shoulder: { phase: 'title', ground: true, cam: [-0.85, 0.95, 1.75], look: [0, 0.3, -1], fov: 60, run: 1.2 }, bust: { phase: 'title', ground: true, cam: [0.55, 0.62, -1.05], look: [0, 0.55, 0], fov: 40, run: 1.2 },
  exit1: { phase: 'exit', at: 0.5, V: 5, gamma: -30, pressure: 0, upright: 1, cam: [1.6, 0.7, 3.2], look: [0, 0, 0], fov: 56 }, exit2: { phase: 'exit', at: 1.3, V: 14, gamma: -62, pressure: 0.12, cam: [0.6, 1.2, 3.4], look: [0, 0, 0], fov: 60 },
  exit3: { phase: 'exit', at: 2.4, V: 26, gamma: -66, pressure: 0.5, cam: [0.6, 1.2, 3.4], look: [0, 0, 0], fov: 60 },
  reach: { phase: 'deploy', at: 0.55, V: 44, gamma: -25, pressure: 0.8, canopy: 0.02, cam: [1.0, 1.0, 3.2], look: [0, 0.1, -0.3], fov: 56 }, throw: { phase: 'deploy', at: 1.1, V: 42, gamma: -25, pressure: 0.7, canopy: 0.12, cam: [1.4, 1.2, 4.4], look: [0, 0.6, 0.6], fov: 62 },
  open1: { phase: 'deploy', at: 1.7, V: 30, gamma: -40, pressure: 0.4, canopy: 0.35, cam: [3.5, 1.5, 9], look: [0, 3, 1], fov: 62 }, open2: { phase: 'deploy', at: 2.4, V: 16, gamma: -50, pressure: 0.2, canopy: 0.7, upright: 1, cam: [3.5, 1.5, 9], look: [0, 2.4, 0], fov: 62 },
  canopy: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, upright: 1, cam: [2.6, 1.4, 9.2], look: [0, 2.2, 0], fov: 62 }, canopyfront: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, upright: 1, cam: [2.5, 0.6, -5], look: [0, 1.6, 0], fov: 66 },
  hang: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, upright: 1, roll: 0.8, cam: [1.2, 0.5, 2.4], look: [0, 0.2, 0], fov: 50 }, brake: { phase: 'canopy', at: 3, V: 8, gamma: -18, pressure: 0, canopy: 1, upright: 1, pitch: -1, agl: 2, cam: [1.8, 0.5, -2.2], look: [0, 0.2, 0], fov: 50 },
  sitfront: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, upright: 1, cam: [0.9, 0.35, -2.3], look: [0, 0.2, 0], fov: 52 }, throwclose: { phase: 'deploy', at: 0.9, V: 42, gamma: -25, pressure: 0.7, canopy: 0, cam: [1.1, 0.9, 2.2], look: [0, 0, 0], fov: 52 },
  boots: { phase: 'title', ground: true, cam: [-1.1, -0.25, 1.3], look: [0, -0.8, 0], fov: 46, run: 1.2 }, collapse: { phase: 'landed', at: 2.4, ground: true, land: true, canopy: 0.45, cam: [4.5, 1.6, 6.5], look: [0, 0.4, 1.5], fov: 56 },
  fall1: { phase: 'landed', at: 1.0, ground: true, land: true, canopy: 0.75, cam: [1.8, 1.3, 5.2], look: [0, 0.6, -1], fov: 60 }, fall2: { phase: 'landed', at: 2.2, ground: true, land: true, canopy: 0.5, cam: [1.8, 1.3, 5.2], look: [0, 0.6, -1], fov: 60 }, fall3: { phase: 'landed', at: 5, ground: true, land: true, canopy: 0.001, cam: [1.8, 1.3, 5.2], look: [0, 0.2, -1], fov: 60 },
  tail: { phase: 'title', ground: true, cam: [-0.5, -0.1, 1.5], look: [0, -0.35, 0], fov: 42, run: 1.2 },
  crashed: { ...fly, phase: 'crashed', cam: [0, 1.0, 3.4] },
  side1: { phase: 'title', ground: true, cam: [-3.0, 0.1, 0.5], look: [0, -0.15, 0], fov: 46, run: 1.2 }, crouch: { phase: 'countdown', at: 2.96, ground: true, cam: [-3.0, 0.1, 0.5], look: [0, -0.15, 0], fov: 46, run: 1.2 }, other: { phase: 'title', ground: true, cam: [3.0, 0.3, 0.3], look: [0, -0.15, 0], fov: 46, run: 1.2 },
  torn: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, damage: 0.9, upright: 1, cam: [2.6, 1.4, 9.2], look: [0, 2.2, 0], fov: 62 }, limp: { phase: 'canopy', at: 3, V: 5, gamma: -60, pressure: 0, canopy: 1, stall: 1, pitch: -1, upright: 1, cam: [2.6, 1.4, 9.2], look: [0, 2.2, 0], fov: 62 }, stall: { ...fly, V: 26, gamma: 4, pitch: -1, stall: 1, pressure: 0.75, turbulence: 0.4 }, wind: { phase: 'title', ground: true, wind: [-4, 0, 14], cam: [-1.9, 0.5, 2.6], look: [0, 0, 0], fov: 44, run: 2.5 },
  helmetcanopy: { phase: 'canopy', at: 3, V: 12, gamma: -18, pressure: 0, canopy: 1, upright: 1, mode: 'helmet', cam: [0, 0.84, -0.12], look: [0, 0.7, -4], fov: 78 },
  landed: { phase: 'landed', at: 2, ground: true, land: true, canopy: 0, cam: [1.8, 0.5, 2.6], look: [0, 0, 0], fov: 46 },
};
const o = parseArgs('\nnode tools/tests/pilot/look.mjs [options]\n', {
  shots: { type: 'str', def: 'neutral,back,side,helmet', arg: 'a,b', help: 'names, see --list; "all" for everything' },
  out: { type: 'str', arg: 'dir', help: 'output directory' }, sheet: { type: 'bool', def: false, help: 'also write sheet.png' }, cols: { type: 'num', arg: 'n', help: 'columns of the sheet' },
  cut: { type: 'bool', def: false, help: 'every shot is a film cut: time jumps and the very first frame is captured' }, stats: { type: 'bool', def: false, help: 'print GPU milliseconds of the passes the pilot draws in' }, list: { type: 'bool', def: false, help: 'list all shots' }, seq: { type: 'num', def: 1, arg: 'n', help: 'pictures per shot, 1/30 s apart' }, ...APP_OPTIONS,
});
await run(async () => {
  if (o.list) { console.log(Object.keys(SHOTS).join(' ')); return 0; }
  const names = o.shots === 'all' ? Object.keys(SHOTS) : o.shots.split(',');
  if (!o['no-lock']) await lockShared('pilot look');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots');
  o.off = [o.off, 'sim'].filter(Boolean).join(',');
  const app = await openApp(o, {});
  note(`ready after ${(app.readyMs / 1000).toFixed(1)} s`);
  const exits = JSON.parse(fs.readFileSync(path.join(P, 'public/world/exits.json'), 'utf8'));
  const e = exits.exits.find((x) => x.id === exits.start) ?? exits.exits[0], l = exits.landings?.[0] ?? { x: -2300, y: 800, z: -1500, heading: 0 };
  const pics = [];
  await app.settle(20);
  for (const n of names) {
    const s = SHOTS[n];
    if (!s) throw new Error(`no shot "${n}"`);
    app.log.where = n;
    for (let i = 0; i < o.seq; i++) {
      await app.ev(n, 120e3, async (s, first, e, l, cut) => {
        const w = window.__wing, st = w.state, D = Math.PI / 180, h = (s.ground ? (s.land ? l.heading ?? 0 : e.heading) : s.heading ?? 8) * D;
        const mulq = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
        const ax = (x, y, z, a) => [x * Math.sin(a / 2), y * Math.sin(a / 2), z * Math.sin(a / 2), Math.cos(a / 2)];
        const rot = (q, v) => { const [x, y, z, w] = q, t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]; return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]]; };
        const g = (s.gamma ?? 0) * D, yaw = ax(0, 1, 0, -h), path = mulq(yaw, ax(1, 0, 0, s.upright ? 0 : g)), body = mulq(path, ax(0, 0, 1, -(s.bank ?? 0) * D));
        const V = s.V ?? 0, vel = rot(mulq(yaw, ax(1, 0, 0, g)), [0, 0, -V]);
        if (first) window.__pp = s.ground ? (s.land ? [l.x, l.y + 0.98, l.z] : [e.x, e.y + 0.98, e.z]) : [-2280, 1750, 1900];
        if (first && cut) st.time += 7; const p = window.__pp, dt = 1 / 60, frames = cut ? 1 : first ? Math.max(30, Math.round((s.run ?? 0.7) * 60)) : 2, t1 = s.at ?? 5;
        for (let f = 0; f < frames; f++) {
          if (!s.ground) for (let k = 0; k < 3; k++) p[k] += vel[k] * dt;
          st.phase = s.phase; st.phaseTime = first ? Math.max(0, t1 - (frames - 1 - f) * dt) : st.phaseTime;
          st.pos = [...p]; st.quat = body; st.vel = vel; st.airspeed = V; st.bank = (s.bank ?? 0) * D; st.pressure = s.pressure ?? 0; st.canopy = s.canopy ?? 0; st.stall = s.stall ?? 0; st.canopyDamage = s.damage ?? 0; st.agl = s.agl ?? 300; st.turbulence = s.turbulence ?? 0.08; st.wind = s.ground ? rot(yaw, s.wind ?? [1.5, 0, 6]) : [0, 0, 0];
          Object.assign(st.controls, { roll: s.roll ?? 0, pitch: s.pitch ?? 0, tuck: s.tuck ?? 0 });
          const c = rot(path, s.cam), a = rot(path, s.look), d = [a[0] - c[0], a[1] - c[1], a[2] - c[2]], L = Math.hypot(...d);
          w.setCamera({ pos: [p[0] + c[0], p[1] + c[1], p[2] + c[2]], yaw: Math.atan2(d[0], -d[2]) / D, pitch: Math.asin(d[1] / L) / D, fovY: s.fov });
          st.camera.mode = s.mode ?? 'chase'; st.camera.cut = first && f === 0;
          await w.step(dt, 1);
        }
      }, { ...s }, i === 0, e, l, o.cut);
      const img = await app.grab(), file = writePng(path.join(dir, `${n}${o.seq > 1 ? '-' + i : ''}.png`), img);
      pics.push({ img, label: n }); console.log(file);
      if (o.stats) { await app.step(40); const m = (await app.stats())?.passes ?? {}; console.log('   ms: ' + Object.entries(m).filter(([k]) => /pilot|gbuffer|shadow/.test(k)).map(([k, v]) => k + ' ' + v.toFixed(3)).join(', ')); }
    }
  }
  if (o.sheet) console.log(writePng(path.join(dir, 'sheet.png'), contactSheet(pics, { cols: o.cols, maxWidth: 2000 })));
  return app.finish();
});
