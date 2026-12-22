// Checks the tools themselves against the mock page and against pictures with known answers. About 25 s.
//   node tools/shot/selftest.mjs [part of a name] [--show] [--no-perf]
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { S, TOOLS, green, onEnd, red, run, sleep } from './lib/common.mjs';
import { compare } from './lib/compare.mjs';
import { fillRect, newImage, readImage, writePng } from './lib/img.mjs';
import { withGpuSlot } from './lib/lock.mjs';

const show = process.argv.includes('--show'), filter = process.argv.slice(2).find((a) => !a.startsWith('--')) ?? '';
const dir = path.join(S, 'tmp', `selftest-${process.pid}`), at = (...p) => path.join(dir, ...p);
const mock = ['--mock', '--timeout', '100'], soon = ['--ready-timeout', '4']; // only where running into the limit is the test: the machine may be busy
const shot = ['shot.mjs', ...mock, '--frames', '6', '--size', '800x500', '--out', dir];

/** Runs a tool. Resolves with { code, out, pid }. */
function tool([name, ...args], env = {}) {
  return new Promise((ok) => {
    const p = spawn('node', [path.join(TOOLS, name), ...args], { env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '';
    p.stdout.on('data', (d) => (out += d)); p.stderr.on('data', (d) => (out += d));
    p.on('close', (code) => ok({ code, out, pid: p.pid }));
  });
}
let bad = 0;
function result(name, ok, text, out = '') {
  if (!ok) bad++;
  console.log(`${ok ? green('pass') : red('FAIL')} ${name.padEnd(14)} ${text}`);
  if (show || !ok) console.log(out.split('\n').filter((l) => l && !l.startsWith('/')).map((l) => '     ' + l.slice(0, 300)).slice(0, 18).join('\n'));
}
const wanted = (n) => n.includes(filter);

// Kinds of page errors: name, extra options, expected exit code, text that must appear
const boom = 1 + fs.readFileSync(path.join(TOOLS, 'mock/mock.js'), 'utf8').split('\n').findIndex((l) => l.includes('null.boom'));
const PAGES = [
  ['clean', [], 0, 'ok start'],
  ['views', ['--view', 'jungfrau-exit,rock-*', '--sheet'], 0, 'sheet.png'],
  ['hud', ['--hud'], 0, 'ok start'],
  ['flight', ['--auto', 'base', '--at', '2,5'], 0, 'base-005s.png'],
  ['validation', ['--query', 'bug=validation'], 1, 'ERROR webgpu'],
  ['shader', ['--query', 'bug=shader'], 1, 'shader "mock terrain" line'],
  ['exception', ['--query', 'bug=exception'], 1, `mock.js:${boom}:`],
  ['reject', ['--query', 'bug=reject'], 1, 'init failed on purpose'],
  ['404', ['--query', 'bug=404'], 1, 'does-not-exist.bin'],
  ['console', ['--query', 'bug=console'], 1, 'something went wrong'],
  ['noready', [...soon, '--query', 'bug=noready'], 1, 'did not resolve'],
  ['without-some', ['--query', 'without=step,capture,stats,freeze'], 0, 'does not implement'],
  ['without-all', [...soon, '--query', 'without=all'], 1, '__wing does not exist'],
  ['lost', ['--query', 'bug=lost'], 1, 'destroyed its GPU device'],
  ['gpu-timeout', ['--query', 'bug=timeout'], 0, 'Trying the whole run once more'],
  ['hang', [...soon, '--query', 'bug=hang'], 2, 'timed out'],
  ['bad-option', ['--vew', 'x'], 2, 'did you mean --view'],
  ['bad-view', ['--view', 'nowhere'], 2, 'no view "nowhere"'],
];

const chromes = () => execFileSync('/bin/ps', ['-axo', 'pid=,ppid=,command='], { encoding: 'utf8', maxBuffer: 1 << 26 }).split('\n').filter((l) => /Google Chrome.*--remote-debugging-pipe/.test(l) && !/--type=/.test(l)).map((l) => l.trim().split(/\s+/).slice(0, 2).map(Number));

const OTHER = {
  /** Killed in every possible way, Chrome must go too. kill -9 may leave a lock entry, which the next tool removes. */
  async kill() {
    await withGpuSlot('selftest kill', () => Promise.all(['SIGINT', 'SIGTERM', 'SIGKILL'].map(async (sig) => {
      const env = { ...process.env, WING_SCRATCH: at(`kill-${sig}`) };
      const p = spawn('node', [path.join(TOOLS, 'shot.mjs'), '--mock', '--frames', '1000000'], { stdio: 'ignore', env }), gone = new Promise((r) => p.on('close', r));
      let mine = [];
      for (let i = 0; i < 100 && !mine.length; i++) { await sleep(100); mine = chromes().filter(([, pp]) => pp === p.pid); }
      await sleep(1200);
      p.kill(sig);
      await gone;
      const alive = () => mine.filter(([pid]) => { try { process.kill(pid, 0); return true; } catch { return false; } }).length;
      for (let i = 0; i < 50 && alive(); i++) await sleep(100);
      const locks = fs.readdirSync(path.join(env.WING_SCRATCH, 'locks/shared')).length;
      result(sig, mine.length === 1 && !alive() && locks === (sig === 'SIGKILL' ? 1 : 0), `Chrome started ${mine.length}, left over ${alive()}, lock entries left ${locks}`);
    })));
  },

  /** Never more jobs than slots, in order of arrival, and a killed holder gives its slot back. */
  async slots() {
    const env = { WING_SCRATCH: at('slots') }, log = at('slots.txt'), job = (n, s) => tool(['lock.mjs', '--', 'sh', '-c', `echo ${n}+ >> ${log}; sleep ${s}; echo ${n}- >> ${log}`], env);
    await tool(['lock.mjs', '--slots', '3'], env);
    const jobs = [];
    for (const n of 'abcdefg') { jobs.push(job(n, 1.6)); await sleep(300); }
    await Promise.all(jobs);
    let now = 0, max = 0, order = '';
    for (const l of fs.readFileSync(log, 'utf8').trim().split('\n')) { if (l[1] === '+') { order += l[0]; max = Math.max(max, ++now); } else now--; }
    await tool(['lock.mjs', '--slots', '1'], env);
    const p = spawn('node', [path.join(TOOLS, 'lock.mjs'), '--', 'sleep', '3'], { env: { ...process.env, ...env }, stdio: 'ignore' });
    await sleep(700);
    p.kill('SIGKILL');
    const t = Date.now(), r = await job('z', 0);
    result('slots', max === 3 && order === 'abcdefg' && r.code === 0 && Date.now() - t < 2500, `7 jobs, 3 slots: at most ${max} at once, order ${order}, slot of a killed job free again after ${((Date.now() - t) / 1000).toFixed(1)} s`);
  },

  /** An exclusive owner waits for shared ones and keeps new ones out; the lock of a dead process does not count. */
  async lock() {
    const env = { WING_SCRATCH: at('lock') }, log = at('lock.txt'), t0 = Date.now(), L = (mode, name, s) => tool(['lock.mjs', ...mode, '--', 'sh', '-c', `echo ${name}+ >> ${log}; sleep ${s}; echo ${name}- >> ${log}`], env);
    fs.mkdirSync(at('lock/locks/exclusive'), { recursive: true });
    fs.writeFileSync(at('lock/locks/exclusive/owner.json'), JSON.stringify({ pid: 999999, started: 'long ago', what: 'dead', since: '2026-01-01T00:00:00.000Z' }));
    const a = L([], 'a', 1.5); await sleep(700);
    const b = L(['--exclusive'], 'X', 0.8); await sleep(700);
    const c = L([], 'c', 0.1);
    await Promise.all([a, b, c]);
    const order = fs.readFileSync(log, 'utf8').trim().split('\n').join(' ');
    result('lock', order === 'a+ a- X+ X- c+ c-', `order ${order}, ${((Date.now() - t0) / 1000).toFixed(1)} s, stale lock was removed`);
  },

  /** The same flight twice gives the same frames, and the video has all of them. */
  async clip() {
    const go = (n) => tool(['clip.mjs', ...mock, '--fly', 'wall', '--seconds', '1', '--size', '800x500', '--strip', '20', '--out', at(n)]);
    const [a, b] = await Promise.all([go('c1'), go('c2')]), sum = (r) => /checksum (\w+)/.exec(r.out)?.[1];
    const n = a.code === 0 ? execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', at('c1/wall.mp4')], { encoding: 'utf8' }).trim() : 0;
    result('clip', a.code === 0 && b.code === 0 && sum(a) !== undefined && sum(a) === sum(b) && Number(n) === 60, `checksums ${sum(a)} ${sum(b)}, ${n} frames in the mp4`, a.out);
  },

  /** Noise in the left half of the picture must be found there and nowhere else. */
  async flicker() {
    const go = (q) => tool(['diff.mjs', 'flicker', ...mock, '--view', 'valley-flight', '--frames', '20', '--warm', '4', '--size', '800x500', '--out', at('fl'), ...(q ? ['--query', q] : [])]);
    const [still, noisy] = await Promise.all([go(''), go('noise=0.05')]), row = (r) => /valley-flight\s+([\d.]+)\s.*%\s+(.*)$/m.exec(r.out) ?? []; // shimmer and worst regions
    const cols = (row(noisy)[2] ?? '').split(', ').map((s) => s[0]);
    result('flicker', row(still)[1] === '0.00' && Number(row(noisy)[1]) > 0.5 && cols.length === 4 && cols.every((c) => c >= 'A' && c <= 'F'), `still ${row(still)[1]}, noise in the left half ${row(noisy)[1]} in regions ${row(noisy)[2]}`, noisy.out);
  },

  async images() {
    const a = newImage(1200, 600, [118, 118, 118]), b = { ...a, data: Buffer.from(a.data) }, c = { ...a, data: Buffer.from(a.data) };
    fillRect(b, 100, 100, 100, 100, [138, 138, 138]);
    fillRect(c, 0, 0, 300, 300, [255, 255, 255]); fillRect(c, 900, 450, 300, 150, [0, 0, 0]);
    writePng(at('a.png'), a); writePng(at('b.png'), b); writePng(at('c.png'), c);
    const [d, i] = await Promise.all([tool(['diff.mjs', at('a.png'), at('b.png'), '--fail', '0.1', '--out', at('d')]), tool(['inspect.mjs', at('a.png'), at('c.png'), '--json'])]);
    result('diff', d.code === 1 && /a\s+0\.28\s+40\.68\s+20\s/.test(d.out) && /B2 13, B3 13/.test(d.out), 'a square that is 20 brighter: mean 0.28, 40.68 dB, in B2 and B3', d.out);
    const [g, k] = JSON.parse(i.out);
    result('inspect', Math.abs(g.ev) < 0.02 && Math.abs(g.neutral.K - 6500) < 40 && k.white === 0.125 && k.black === 0.0625, `grey card ${g.ev.toFixed(3)} EV ${Math.round(g.neutral.K)} K, clipped ${k.white} ${k.black}`, i.out);
  },

  /** Float and P3 canvases: our conversion to sRGB must match what Chrome itself shows on an sRGB screen. */
  async canvases() {
    await Promise.all(['srgb', 'p3', 'hdr'].map(async (k) => {
      const go = (name, ...more) => tool(['shot.mjs', ...mock, '--view', 'valley-flight', '--frames', '4', '--size', '800x500', '--out', at(`cv-${k}`), '--name', name, '--query', `canvas=${k}&nohud`, ...more]);
      const a = await go('tap'), A = readImage(at(`cv-${k}`, 'valley-flight.png')), b = await go('page', '--hud'), B = readImage(at(`cv-${k}`, 'valley-flight.png'));
      const d = compare(A, B), peak = /HDR peak ([\d.]+), ([\d.]+)%/.exec(a.out);
      result(`canvas ${k}`, a.code === 0 && b.code === 0 && d.mean < 0.6 && d.over8 < 0.001 && (k !== 'hdr' || (peak?.[1] === '2.50' && Math.abs(peak[2] - 10) < 0.3)), `differs from Chrome's screenshot by ${d.mean.toFixed(3)}, ${(d.over8 * 100).toFixed(2)}% of pixels by more than 8${peak ? `, ${peak[0]}` : ''}`, a.out + b.out);
    }));
  },

  async cameras() {
    const { views, flights, sets } = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')), wrong = Object.entries(views).filter(([, v]) => !(v.agl >= 1.9) || v.pos.some((n) => !Number.isFinite(n))).map(([k]) => k);
    const unknown = Object.values(sets).flat().filter((n) => !views[n]);
    result('cameras', !wrong.length && !unknown.length && Object.keys(views).length >= 16, `${Object.keys(views).length} views, ${Object.keys(flights).length} paths, too low: ${wrong.join(' ') || 'none'}, unknown in sets: ${unknown.join(' ') || 'none'}`);
  },
};

/** Twice the work must take twice the time. Needs the machine for itself, so it runs first. */
async function perf() {
  const go = async (load) => { const r = await tool(['perf.mjs', '--mock', '--seconds', '2', '--view', 'valley-flight', '--query', `load=${load}`]); return { r, gpu: Number(/^valley-flight(?:\s+[\d.]+){3}\s+([\d.]+)/m.exec(r.out)?.[1]), frame: Number(/^valley-flight\s+([\d.]+)/m.exec(r.out)?.[1]) }; };
  const a = await go(2), b = await go(4), q = b.gpu / a.gpu;
  result('perf', q > 1.7 && q < 2.3 && b.frame > b.gpu && b.frame < b.gpu * 1.35, `load 2: ${a.gpu} ms, load 4: ${b.gpu} ms (x${q.toFixed(2)}), frame ${b.frame} ms`, b.r.out);
}

await run(async () => {
  fs.mkdirSync(dir, { recursive: true });
  onEnd(() => fs.rmSync(dir, { recursive: true, force: true }));
  if (wanted('perf') && !process.argv.includes('--no-perf')) await perf();
  const jobs = [
    ...Object.entries(OTHER).filter(([k]) => wanted(k)).map(([, f]) => f),
    ...PAGES.filter((c) => wanted(c[0])).map(([name, args, code, text]) => async () => { const r = await tool([...shot, ...args]); result(name, r.code === code && r.out.includes(text), `exit ${r.code}${r.code === code ? '' : ` (expected ${code})`}`, r.out); }),
  ];
  await Promise.all(Array.from({ length: 5 }, async () => { for (let j; (j = jobs.shift());) await j(); }));
  console.log(bad ? red(`${bad} failed`) : green('all good'));
  return bad ? 1 : 0;
});
