// Many terrain views in one page load, small by default, with a contact sheet.
//   node tools/tests/terrain/look.mjs --set wall --name streaks            one of the sets below, or --view a,b with any known camera
//   node tools/tests/terrain/look.mjs --set wall --app                     the same in the real game instead of the bench
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { S, TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const MINE = {
  west300: { pos: [-1900, 1150, 300], yaw: 285, pitch: 2, fov: 62 },
  west1000: { pos: [-1450, 1500, 900], yaw: 300, pitch: -10, fov: 62 },
  west30: { pos: [-2452, 1180, 60], yaw: 282, pitch: 4, fov: 65 },
  ledge4: { pos: [-2478, 1215, 40], yaw: 300, pitch: -18, fov: 65 },
  exit: { pos: [2250, 4085, 2590], yaw: 300, pitch: -28, fov: 75 },
  northface: { pos: [1500, 3300, 1100], yaw: 150, pitch: 8, fov: 60 },
  glacier200: { pos: [1500, 3350, 2150], yaw: 20, pitch: -35, fov: 65 },
  snow2: { pos: [2150, 0, 2870], above: 2, yaw: 330, pitch: -14, fov: 65 },
  scree: { pos: [-2260, 0, 420], above: 4, yaw: 280, pitch: 6, fov: 65 },
  meadow2: { pos: [-2531, 0, 1726], above: 2, yaw: 60, pitch: -12, fov: 65 },
  rottal: { pos: [500, 3000, 3600], yaw: 90, pitch: 0, fov: 65 },
  schwarzmoench: { pos: [-900, 1900, 1200], yaw: 95, pitch: 2, fov: 65 },
  staub300: { pos: [-1950, 1080, -2700], yaw: 270, pitch: 2, fov: 65 },
  staub60: { pos: [-2140, 1060, -2720], yaw: 285, pitch: 6, fov: 65 },
  'staub-side': { pos: [-2190, 1120, -2560], yaw: 330, pitch: -4, fov: 70 },
  ice30: { pos: [1600, 0, 3904], above: 30, yaw: 200, pitch: -28, fov: 65 },
  ice3: { pos: [1600, 0, 3904], above: 3, yaw: 250, pitch: -14, fov: 65 },
  faceclose: { pos: [2235, 0, 2935], above: 6, yaw: 140, pitch: -25, fov: 65 },
  thun: { pos: [2192, 4300, 2923], yaw: 312, pitch: -3, fov: 22 },
  river: { pos: [-2330, 880, 1500], yaw: 200, pitch: -20, fov: 65 },
};
const SETS = {
  close: ['ice30', 'ice3', 'faceclose', 'snow2', 'thun', 'muerren-air'],
  staub: ['staub300', 'staub60', 'staub-side', 'staubbach'],
  wall: ['west300', 'west-wall-15m', 'west30', 'rock-5m', 'ledge4', 'valley-flight'],
  high: ['exit', 'summit-n', 'northface', 'glacier-close', 'glacier200', 'snow2', 'rottal', 'summit-e'],
  ground: ['meadow2', 'scree', 'river', 'landing-meadow', 'muerren-air', 'down-1500m'],
  all: ['west300', 'west-wall-15m', 'rock-5m', 'valley-flight', 'exit', 'northface', 'glacier-close', 'snow2', 'summit-e', 'scree', 'meadow2', 'down-1500m'],
};
const o = parseArgs('node tools/tests/terrain/look.mjs --set wall', {
  view: { type: 'str', help: 'views' }, set: { type: 'str', help: Object.keys(SETS).join(', ') }, name: { type: 'str', def: 'look', help: 'folder below $S/shots/terrain' },
  app: { type: 'bool', def: false, help: 'use the real game' }, frames: { type: 'num', def: 24, help: 'frames per view' }, ...APP_OPTIONS, size: { ...APP_OPTIONS.size, def: [1152, 745] },
});
await run(async () => {
  await lockShared('terrain look');
  const all = { ...JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views, ...MINE };
  const app = await openApp(o.app ? o : { ...o, page: '/tools/tests/terrain/index.html' });
  const dir = path.join(S, 'shots/terrain', o.name);
  fs.mkdirSync(dir, { recursive: true });
  const shots = [];
  for (const name of o.view ? o.view.split(',') : SETS[o.set ?? 'wall']) {
    app.log.where = name;
    const v = { fov: 65, ...all[name], ...(o.sun ? { sun: o.sun } : {}) };
    // Cameras of this file are typed by hand: lift the ones that ended up inside a mountain.
    const ground = MINE[name] && !v.exact ? await app.ev('ground', 5e3, (x, z) => window.__wing.engine.world.heightAt(x, z), v.pos[0], v.pos[2]) : -1e9;
    if (ground + 2 > v.pos[1]) v.pos = [v.pos[0], ground + (v.above ?? 25), v.pos[2]];
    await app.apply(v);
    await app.step(o.frames);
    const img = await app.grab();
    writePng(path.join(dir, `${name}.png`), img);
    shots.push({ img, label: name, sub: '' });
  }
  writePng(path.join(dir, 'sheet.png'), contactSheet(shots));
  console.log(dir);
  return app.finish();
});
