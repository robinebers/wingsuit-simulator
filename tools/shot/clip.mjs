// Records a flight frame by frame with a fixed time step into an mp4, and optionally a filmstrip. See docs/TOOLS.md.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { APP_OPTIONS, gpuSession } from './lib/app.mjs';
import { UserError, note, onEnd, outDir, overallTimeout, parseArgs, red, run, sleep, table, warn } from './lib/common.mjs';
import { contactSheet, fromCanvas, quickStats, resize, writePng, writePngAsync } from './lib/img.mjs';
import { flightPoses, record } from './lib/record.mjs';
import { loadViews, viewsByName } from './lib/views.mjs';

const USAGE = `
node tools/shot/clip.mjs [options]

Deterministic: the same code gives the same frames, however busy the machine is. What moves the camera:
  --auto name     the game's own autopilot (the real simulation with camera, sound events and HUD state)
  --fly name      a camera path from views.json, works without the simulation. --list shows them
  --view name     a fixed camera, for water, clouds, grass

  node tools/shot/clip.mjs --fly wall --seconds 4 --strip 15
  node tools/shot/clip.mjs --auto base --from 20 --seconds 10 --strip 30 --audio mix.wav
`;
const o = parseArgs(USAGE, {
  fly: { type: 'str', arg: 'name', help: 'camera path from views.json' },
  view: { type: 'str', arg: 'name', help: 'fixed camera' },
  speed: { type: 'num', arg: 'm/s', help: 'speed on the camera path, default as in views.json' },
  seconds: { type: 'num', def: 6, arg: 's', help: 'length of the clip' },
  from: { type: 'num', def: 0, arg: 's', help: 'start here; everything before is simulated but not recorded' },
  fps: { type: 'num', def: 60, arg: 'n', help: 'frames per second, also the time step' },
  strip: { type: 'num', def: 0, arg: 'n', help: 'also a filmstrip image of every nth frame' },
  png: { type: 'num', def: 0, arg: 'n', help: 'also every nth frame as full PNG in frames/ (for diff.mjs)' },
  audio: { type: 'str', arg: 'file', help: 'sound track to add' },
  'audio-from': { type: 'num', def: 0, arg: 's', help: 'start inside the sound file' },
  codec: { type: 'str', def: 'h264', arg: 'h264|hevc', help: 'hevc uses the hardware encoder, good for 4K' },
  crf: { type: 'num', def: 16, arg: 'n', help: 'h264 quality, lower is better' },
  'no-video': { type: 'bool', def: false, help: 'only the filmstrip or PNGs' },
  out: { type: 'str', arg: 'dir', help: 'output directory, default $S/clips/<time>' },
  name: { type: 'str', arg: 'text', help: 'file name without extension' },
  list: { type: 'bool', def: false, help: 'list the camera paths and quit' },
  ...APP_OPTIONS,
  timeout: { ...APP_OPTIONS.timeout, def: 900 },
});

const CLIP_BACKLOG = 4e9; // bytes of frames that may wait for the encoder before the page has to wait too

/**
 * Feeds raw frames to ffmpeg at its own pace. The page does not wait for it: frames pile up in memory and the rest is encoded
 * after the page is closed.
 */
function encoder(file, { w, h, format }) {
  const pix = format === 'bgra8unorm' ? 'bgra' : 'rgba';
  const sound = o.audio ? ['-ss', String(o['audio-from']), '-i', o.audio] : [];
  const video = o.codec === 'hevc' ? ['-c:v', 'hevc_videotoolbox', '-q:v', '68', '-tag:v', 'hvc1'] : ['-c:v', 'libx264', '-preset', 'fast', '-crf', String(o.crf), '-threads', '6'];
  const p = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', pix, '-s', `${w}x${h}`, '-r', String(o.fps), '-i', '-', ...sound,
    '-vf', 'crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    ...video, ...(sound.length ? ['-c:a', 'aac', '-b:a', '256k', '-shortest'] : []), '-movflags', '+faststart', file], { stdio: ['pipe', 'inherit', 'pipe'] });
  p.stderr.on('data', (d) => { const t = String(d).split('\n').filter((l) => l.trim() && !l.includes('Truncating packet')).join('\n'); if (t) console.error(t); }); // that line is harmless, all frames arrive complete
  onEnd(() => p.kill());
  let dead = null, waiting = 0;
  const exit = new Promise((ok) => p.on('close', (code) => { if (code) dead ??= new UserError(`ffmpeg stopped with code ${code}`); ok(); }));
  p.on('error', (e) => { dead = new UserError(`ffmpeg: ${e.message}`); });
  p.stdin.on('error', () => {});
  return {
    get backlog() { return waiting; },
    write(b) { if (dead) throw dead; waiting += b.length; p.stdin.write(b, () => { waiting -= b.length; }); },
    finish: async () => { p.stdin.end(); await exit; if (dead) throw dead; },
    abort: () => p.kill(),
  };
}

await run(async () => {
  const flights = loadViews().flights ?? {};
  if (o.list) { console.log(table([['path', 'm/s', 'seconds', 'what'], ...Object.entries(flights).map(([k, f]) => [k, f.speed, flightPoses(f, 1, 60).duration.toFixed(1), f.what])])); return 0; }
  if (o.fly && !flights[o.fly]) throw new UserError(`no camera path "${o.fly}". Known: ${Object.keys(flights).join(', ')}`);
  if (o.audio && !fs.existsSync(o.audio)) throw new UserError(`no such file: ${o.audio}`);
  if (!['h264', 'hevc'].includes(o.codec)) throw new UserError('--codec must be h264 or hevc');
  const view = o.view ? viewsByName(o.view)[0] : null;
  const n = Math.round(o.seconds * o.fps), skip = Math.round(o.from * o.fps), dt = 1 / o.fps;

  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'clips'), name = o.name ?? o.fly ?? o.auto ?? view?.name ?? 'clip', file = path.join(dir, `${name}.mp4`);
  let enc = null, kept = [], crc = 0, size, secs = 0;

  const { app, error } = await gpuSession(o, { still: true }, async (app) => {
    enc?.abort();
    enc = null; kept = []; crc = 0;
    note(`ready after ${(app.readyMs / 1000).toFixed(1)} s, ${app.url}`);
    let poses = null;
    const start = { sun: o.sun, phase: o.phase, weather: o.weather };
    if (o.fly) {
      const f = { ...flights[o.fly], ...(o.speed ? { speed: o.speed } : {}) }, all = flightPoses(f, skip + n, o.fps);
      if ((skip + n) / o.fps > all.duration + 0.1) warn(`the path "${o.fly}" is only ${all.duration.toFixed(1)} s long, the camera flies straight on after that`);
      poses = all.poses.slice(skip);
      await app.apply({ ...poses[0], ...start });
      if ((await app.settle()) < 0) warn('still loading at the start of the clip');
      await app.step(30, dt);
    } else if (view) {
      await app.apply({ ...view, ...(o.sun ? { sun: o.sun } : {}), ...(o.weather ? { weather: o.weather } : {}), phase: o.phase });
      if ((await app.settle()) < 0) warn('still loading at the start of the clip');
      await app.step(60 + skip, dt);
    } else {
      if (o.sun || o.phase || o.weather) await app.apply(start);
      if (o.auto) await app.auto(o.auto);
      await app.call('freeze', true);
      if (skip) await app.step(skip, dt);
      if ((await app.settle()) < 0) warn('still loading at the start of the clip');
    }
    const t0 = Date.now();
    let said = t0;
    await record(app, { frames: n, dt, poses }, async (i, raw) => {
      size ??= [raw.w, raw.h];
      const own = raw.format === 'rgba16float' || raw.space !== 'srgb', pick = (every) => every > 0 && i % every === 0;
      crc = zlib.crc32(raw.data, crc);
      // ffmpeg reads the same bytes, so everything that changes them works on a copy
      if (pick(o.strip) || pick(o.png) || i % 30 === 0) kept.push({ i, raw, strip: pick(o.strip), png: pick(o.png) });
      if (!o['no-video']) {
        enc ??= encoder(file, own ? { ...raw, format: 'rgba8unorm' } : raw);
        enc.write(own ? fromCanvas({ ...raw, data: Buffer.from(raw.data) }).data : raw.data);
        while (enc.backlog > CLIP_BACKLOG) await sleep(20);
      }
      if (Date.now() - said > 15000) { said = Date.now(); note(`${i + 1} of ${n} frames, ${((i + 1) / ((said - t0) / 1000)).toFixed(0)} per second`); }
    });
    secs = (Date.now() - t0) / 1000;
  });
  if (error) { enc?.abort(); app.report(); throw error; }

  // The page is closed and the GPU slot is free. Now the slow part for the CPU.
  const strip = [], writing = [];
  let flat = 0;
  for (const k of kept) {
    const img = fromCanvas({ ...k.raw, data: Buffer.from(k.raw.data) });
    if (k.i % 30 === 0 && quickStats(img).flat) flat++;
    if (k.strip) strip.push({ img: resize(img, Math.min(img.w, 640), Math.round((img.h * Math.min(img.w, 640)) / img.w)), label: `${(o.from + k.i / o.fps).toFixed(2)}s`, sub: `frame ${k.i}` });
    if (k.png) writing.push(writePngAsync(path.join(dir, 'frames', `${String(k.i).padStart(5, '0')}.png`), img, 2));
    if (writing.length >= 8) await Promise.all(writing.splice(0));
  }
  await Promise.all([enc?.finish(), ...writing]);
  const code = app.report();
  if (flat) console.error(red(`${flat} of ${Math.ceil(n / 30)} checked frames are one single colour, something is broken`));

  if (!o['no-video']) console.log(file);
  if (strip.length) console.log(writePng(path.join(dir, `${name}-strip.png`), contactSheet(strip, { title: `${name}  ${o.fps} fps, every ${o.strip}. frame` })));
  if (o.png) console.log(path.join(dir, 'frames'));
  note(`${n} frames ${size.join('x')} rendered in ${secs.toFixed(1)} s (${(n / secs).toFixed(0)} per second), checksum ${(crc >>> 0).toString(16).padStart(8, '0')}`);
  if (code) console.error(red('the page had errors, see above'));
  return code;
});
