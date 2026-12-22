// Plays the real game with real key presses and photographs every interface state over the live scene.
// usage: node tools/tests/ui/live.mjs --out <dir> [--line expert | --crash] [--size 1440x900] [--dpr 1] [--query "weather=flurries"]
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, parseArgs, run, sleep } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ui/live.mjs [options]', {
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  line: { type: 'str', arg: 'name', help: 'let a scripted flight do the flying (src/sim/lines.ts)' },
  crash: { type: 'bool', def: false, help: 'never steer, never open the parachute' },
  ...APP_OPTIONS,
});
/** Down from the Jungfrau, into the valley, then along it towards the village. x, z in metres. */
const WAY = [[-300, 200], [-1900, -1100], [-2000, -3300], [-1900, -5200]];

await run(async () => {
  if (!o['no-lock']) await lockShared('ui live.mjs');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'ui-live'), shots = [];
  const app = await openApp(o, { hud: true });
  const kb = app.page.keyboard;
  const take = async (name) => {
    const img = await app.screenshot();
    writePng(path.join(dir, `${name}.png`), img);
    shots.push({ img, label: name });
  };
  const look = () => app.ev('state', 5e3, () => {
    const s = window.__wing.state;
    return { phase: s.phase, t: s.phaseTime, pos: s.pos, vel: s.vel, agl: s.agl, near: s.proximity, hint: s.hint, kmh: s.airspeed * 3.6, bank: s.bank };
  });
  const press = async (key) => (await kb.press(key), await app.step(2));

  await app.call('freeze', true);
  await app.settle(15);
  // The interface runs on its own clock while loading, so give it real time.
  for (let i = 0; i < 12; i++) (await app.step(10), await sleep(300));
  await take('title');
  await press('ArrowRight');
  await sleep(500);
  await app.step(40);
  await take('title-next-exit');
  await press('ArrowRight');
  await press('ArrowUp');
  await press('ArrowUp');
  await sleep(600);
  await app.step(40);
  await take('title-third-exit');
  await press('ArrowRight');
  await app.step(20);
  if (o.line) await app.call('playAutopilot', o.line);
  else await press('Space');
  if ((await look()).phase === 'countdown') for (const n of [3, 2, 1]) (await app.step(24), await take(`count-${n}`), await app.step(35));

  let way = 0, held = '', done = new Set(), frames = 0;
  const hold = async (key) => {
    if (key === held) return;
    if (held) await kb.up(held);
    if ((held = key)) await kb.down(key);
  };
  const once = async (name, when) => when && !done.has(name) && (done.add(name), await take(name));
  let s = await look();
  while (frames < 60 * 200) {
    await app.step(8, 1 / 30);
    frames += 16;
    s = await look();
    if (s.phase === 'landed' || s.phase === 'crashed') break;
    await once('jump', s.phase === 'exit' && s.t > 0.4);
    await once('exit', s.phase === 'exit' && s.t > 2.4);
    await once('flight-1', s.phase === 'flight' && s.t > 3);
    await once('flight-2', s.phase === 'flight' && s.t > 14);
    await once('flight-3', s.phase === 'flight' && s.t > 28);
    await once('flight-4', s.phase === 'flight' && s.t > 45);
    await once('canopy', s.phase === 'canopy' && s.t > 3);
    await once('hint', s.hint === 'deploy');
    if (o.crash || o.line) continue;
    if (s.phase === 'flight') {
      const [tx, tz] = WAY[way], dx = tx - s.pos[0], dz = tz - s.pos[2];
      if (Math.hypot(dx, dz) < 500 && way < WAY.length - 1) way++;
      let turn = Math.atan2(dx, -dz) - Math.atan2(s.vel[0], -s.vel[2]);
      turn = Math.atan2(Math.sin(turn), Math.cos(turn));
      await hold(Math.abs(turn) < 0.1 ? '' : turn > 0 ? 'KeyD' : 'KeyA');
      if (s.hint === 'deploy' || (s.agl < 230 && s.pos[1] < 1300)) {
        await hold('');
        await sleep(450);
        await take('hint-parachute');
        await press('Space');
      }
    } else await hold(s.phase === 'canopy' && s.agl < 5 ? 'KeyS' : '');
  }
  await hold('');
  note(`${s.phase} after ${(frames / 60).toFixed(0)} s at ${s.pos.map(Math.round).join(', ')}`);
  await take(`${s.phase}-first`);
  for (let i = 0; i < 8; i++) (await app.step(15), await sleep(260));
  await take(`${s.phase}-end`);
  await press('Escape');
  await sleep(300);
  await press('KeyR');
  await app.step(30);
  await sleep(300);
  await take('again');
  const sheet = path.join(dir, 'sheet.png');
  writePng(sheet, contactSheet(shots));
  console.log(sheet);
  return app.finish();
});
