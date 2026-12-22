// Screenshots of the game from any camera, with every console, WebGPU and WGSL error. See docs/TOOLS.md.
import path from 'node:path';
import { APP_OPTIONS, gpuSession } from './lib/app.mjs';
import { PageError, UserError, green, note, outDir, overallTimeout, parseArgs, red, run, sleep, table, warn } from './lib/common.mjs';
import { contactSheet, decodePng, fromCanvas, quickStats, writePng, writePngAsync } from './lib/img.mjs';
import { loadViews, viewsByName } from './lib/views.mjs';

const USAGE = `
node tools/shot/shot.mjs [options]

Takes screenshots. Exit code 0 means no errors, 1 means the page had errors (they are printed), 2 means the tool failed.
  node tools/shot/shot.mjs --view jungfrau-exit,wall-15m --sheet
  node tools/shot/shot.mjs --pos -2300,1100,300 --yaw 270 --pitch -5
  node tools/shot/shot.mjs --view valley-flight --weather all --sheet
`;
const o = parseArgs(USAGE, {
  view: { type: 'str', arg: 'a,b', help: 'views from views.json: names, "all", a pattern like "summit*" or a set like @quick' },
  pos: { type: 'vec', len: 3, arg: 'x,y,z', help: 'camera position in world metres' },
  yaw: { type: 'num', arg: 'deg', help: 'clockwise from north (0 N, 90 E, 180 S, 270 W); with --view it overrides the view' },
  pitch: { type: 'num', arg: 'deg', help: 'up is positive' },
  fov: { type: 'num', arg: 'deg', help: 'vertical field of view' },
  at: { type: 'vec', arg: 't1,t2', help: 'with --auto: shots at these seconds of the scripted flight' },
  frames: { type: 'num', def: 48, arg: 'n', help: 'frames to render before the shot so that temporal effects converge' },
  out: { type: 'str', arg: 'dir', help: 'output directory, default $S/shots/<time>' },
  name: { type: 'str', arg: 'text', help: 'file name for --pos and default shots' },
  sheet: { type: 'bool', def: false, help: 'also write sheet.png with all shots and labels' },
  hud: { type: 'bool', def: false, help: 'screenshot of the whole page with HUD instead of the bare frame' },
  wait: { type: 'num', def: 2, arg: 's', help: 'with --hud: real seconds to wait before the shot, so that fades are over' },
  settle: { type: 'num', def: 20, arg: 's', help: 'longest wait for streaming per view' },
  json: { type: 'bool', def: false, help: 'print the result as JSON on stdout' },
  list: { type: 'bool', def: false, help: 'list all views and quit' },
  ...APP_OPTIONS,
  weather: { ...APP_OPTIONS.weather, arg: 'a,b|all', help: 'weather presets, every view is shot in each: sunny, broken, flurries, snow, storm, clearing, golden' },
});

function pickViews() {
  const list = o.view ? viewsByName(o.view) : [];
  if (o.pos) list.push({ name: o.name ?? 'pos', pos: o.pos, yaw: 0, pitch: 0, fov: 65 });
  const over = {};
  for (const k of ['yaw', 'pitch', 'fov']) if (o[k] !== undefined) over[k] = o[k];
  return list.map((v) => ({ fov: 65, ...v, ...over, ...(o.sun ? { sun: o.sun } : {}), ...(o.phase ? { phase: o.phase } : {}) }));
}

await run(async () => {
  if (o.list) {
    console.log(table([['view', 'x', 'y', 'z', 'yaw', 'pitch', 'fov', 'what'], ...Object.entries(loadViews().views).map(([k, v]) => [k, ...v.pos, v.yaw, v.pitch, v.fov ?? 65, v.what ?? ''])]));
    console.log(`\nsets: ${Object.entries(loadViews().sets).map(([k, v]) => `@${k} (${v.length})`).join(', ')}`);
    return 0;
  }
  const picked = pickViews();
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots'), shots = [], writing = [];
  let taken = [];

  /** Raw pixels to PNG file and numbers. Runs after the page is closed, others need the GPU. */
  const develop = () => {
    for (const { name, raw, ...extra } of taken.splice(0)) {
      const img = raw.png ? decodePng(raw.png) : fromCanvas(raw), s = quickStats(img), file = path.join(dir, `${name.replace(/[^\w.-]+/g, '_')}.png`);
      writing.push(writePngAsync(file, img));
      shots.push({ name, file, w: img.w, h: img.h, img, stats: s, ...extra });
      const flags = [s.flat ? red('one single colour, probably broken') : '', s.alpha > 0.001 ? 'alpha is not 1' : '', img.hdr ? `HDR peak ${img.hdr.peak.toFixed(2)}, ${(img.hdr.above * 100).toFixed(1)}% above SDR white` : ''].filter(Boolean).join(', ');
      console.error(`${s.flat ? red('!!') : green('ok')} ${name.padEnd(18)} ${img.w}x${img.h}  mean ${s.mean.toFixed(3)}  median ${s.p50}  white ${(s.white * 100).toFixed(1)}%  black ${(s.black * 100).toFixed(1)}%  ${flags}`);
    }
  };

  const { app, error } = await gpuSession(o, { hud: o.hud, still: true }, async (app) => {
    taken = [];
    note(`ready after ${(app.readyMs / 1000).toFixed(1)} s, ${app.url}`);
    let views = picked;
    if (o.weather && /,|^all$/.test(o.weather)) {
      const known = (await app.ev('weather presets', 20e3, () => window.__wingTools.weathers())) ?? ['sunny', 'broken', 'flurries', 'snow', 'storm', 'clearing', 'golden'], list = o.weather === 'all' ? known : o.weather.split(',');
      if (!views.length) throw new UserError('several weathers need a --view or --pos');
      views = list.flatMap((w) => views.map((v) => ({ ...v, name: `${v.name}-${w}`, weather: w }))); // weather changes last: it needs time to settle
    } else if (o.weather) views = views.map((v) => ({ ...v, weather: o.weather }));

    const take = async (name, extra = {}) => {
      if (o.hud) await sleep(o.wait * 1000); // CSS transitions run in real time, not in stepped time
      taken.push({ name, raw: o.hud ? await app.screenshot(true) : await app.grab(true), ...extra });
      if (taken.reduce((s, t) => s + (t.raw.data ?? t.raw.png).length, 0) > 3e9) develop(); // rather that than running out of memory
    };
    /** A page that throws costs one shot, not the whole run, and must not hide the errors that led to it. */
    const attempt = async (name, fn) => {
      app.log.where = name;
      try { await fn(); } catch (e) {
        if (!(e instanceof PageError)) throw e;
        console.error(`${red('--')} ${name}: no picture`);
        app.log.add('app', 'error', e.message);
      }
    };

    if (o.at) {
      // Stills along a scripted flight, stepped with a fixed time step.
      if (o.auto) await app.auto(o.auto);
      await app.call('freeze', true);
      let t = 0;
      for (const at of [...o.at].sort((a, b) => a - b)) await attempt(`${o.auto ?? 'flight'}-${String(at).padStart(3, '0')}s`, async () => {
        await app.step(Math.max(1, Math.round((at - t) * 60))); t = at;
        await take(app.log.where);
      });
    } else if (!views.length) await attempt(o.name ?? (o.debug ? `start-${o.debug}` : 'start'), async () => {
      if (o.sun || o.phase) await app.apply({ sun: o.sun, phase: o.phase, weather: o.weather, freeze: false });
      if ((await app.settle(o.settle)) < 0) warn(`still loading after ${o.settle} s`);
      await app.step(o.frames);
      await take(app.log.where);
    });
    for (const v of views) await attempt(v.name + (o.debug ? `-${o.debug}` : ''), async () => {
      const r = await app.apply(v);
      if ((await app.settle(o.settle)) < 0) warn(`${v.name}: still loading after ${o.settle} s, the picture may be incomplete`);
      await app.step(o.frames);
      await take(app.log.where, { view: { pos: r.pos, yaw: r.yaw, pitch: r.pitch, fov: r.fov } });
    });
  });
  develop();
  await Promise.all(writing);

  let sheet;
  if (o.sheet && shots.length) {
    sheet = path.join(dir, 'sheet.png');
    writePng(sheet, contactSheet(shots.map((s) => ({ img: s.img, label: s.name, bad: s.stats.flat, sub: s.view ? `${s.view.pos.map(Math.round).join(',')} yaw ${Math.round(s.view.yaw)} pitch ${Math.round(s.view.pitch)}` : '' }))));
  }
  const code = app.report();
  if (error) throw error;
  if (o.json) console.log(JSON.stringify({ code, dir, sheet, errors: app.log.errors, shots: shots.map(({ img, stats: { hist, ...stats }, ...s }) => ({ ...s, stats })) }, null, 1));
  else { for (const s of shots) console.log(s.file); if (sheet) console.log(sheet); }
  if (code) console.error(red(`${app.log.errors.length} error(s), exit code 1`));
  return code;
});
