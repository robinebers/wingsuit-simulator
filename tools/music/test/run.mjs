// Drives src/audio/music.ts in real, muted Chrome.
//   node tools/music/test/run.mjs offline <out-dir> [scenario ...]   simulated flights through an OfflineAudioContext, saved as WAV
//   node tools/music/test/run.mjs realtime                           jump latency on a live AudioContext
//   node tools/music/test/run.mjs decode <wav-dir>                   decoded chunks and cues against the renderer's WAVs
// MUSIC_DIR=<dir> tests an encoded set that is not in public/music yet.
import { createWriteStream, existsSync, mkdirSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { createServer } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const [cmd, ...args] = process.argv.slice(2);
const wavDir = args[0];

const vite = await createServer({
  root, logLevel: 'error', clearScreen: false, configFile: false, cacheDir: join(process.env.TMPDIR ?? '/tmp', 'music-test-vite'),
  server: { port: 0, host: '127.0.0.1', hmr: false, watch: null, fs: { strict: false } },
  plugins: [{
    name: 'files',
    configureServer(s) {
      if (process.env.MUSIC_DIR) s.middlewares.use('/music/', (q, r) => { const f = join(process.env.MUSIC_DIR, decodeURIComponent(q.url.split('?')[0].slice(1))); if (existsSync(f)) r.end(readFileSync(f)); else r.writeHead(404).end(); });
      s.middlewares.use('/save/', (q, r) => {  // raw interleaved float samples -> WAV
        const n = Number(q.headers['content-length']), h = Buffer.alloc(44);
        h.write('RIFF', 0); h.writeUInt32LE(36 + n, 4); h.write('WAVEfmt ', 8); h.writeUInt32LE(16, 16); h.writeUInt16LE(3, 20); h.writeUInt16LE(2, 22);
        h.writeUInt32LE(48000, 24); h.writeUInt32LE(384000, 28); h.writeUInt16LE(8, 32); h.writeUInt16LE(32, 34); h.write('data', 36); h.writeUInt32LE(n, 40);
        const f = createWriteStream(join(wavDir, decodeURIComponent(q.url.slice(1)))); f.write(h); q.pipe(f); f.on('finish', () => r.end('ok'));
      });
      s.middlewares.use('/wav/', (q, r) => {  // /wav/name.wav?from=frames&n=frames
        const u = new URL(q.url, 'http://x'), file = join(wavDir, u.pathname.slice(1)), from = Number(u.searchParams.get('from') ?? 0), all = (statSync(file).size - 44) / 8;
        const n = Number(u.searchParams.get('n') ?? all), b = Buffer.alloc(n * 8), a = Math.max(0, from), e = Math.min(all, from + n);
        if (e > a) readSync(openSync(file, 'r'), b, (a - from) * 8, (e - a) * 8, 44 + a * 8);
        r.end(b);
      });
    },
  }],
});
await vite.listen();
const url = vite.resolvedUrls.local[0];
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--mute-audio', '--autoplay-policy=no-user-gesture-required'], protocolTimeout: 400e3 });
const problems = [];
const open = async () => {
  const p = await browser.newPage();
  p.on('console', (m) => ((m.type() === 'error' || m.type() === 'warn') && !m.text().startsWith('Failed to load resource') ? problems.push(m.text()) : 0));
  p.on('response', (q) => (q.status() >= 400 && !q.url().endsWith('favicon.ico') ? problems.push(`${q.status()} ${q.url()}`) : 0));
  p.on('pageerror', (e) => problems.push(String(e)));
  await p.goto(`${url}tools/music/test/page.html`);
  return p;
};

/** Scenario: [time, change] pairs. Events are raised in the frame that reaches the time. */
const FLY = { phase: 'flight', airspeed: 52, proximity: 60 };
const start = (t) => [[0, { phase: 'title' }], [t, { phase: 'countdown' }, ['countdown', 3]], [t + 1, {}, ['countdown', 2]], [t + 2, {}, ['countdown', 1]], [t + 3, { phase: 'exit', airspeed: 10, proximity: 30 }, ['jump']], [t + 7, FLY, ['pressurized']]];
const J = 13; // jump time when the countdown starts at 10 s
const scenarios = {
  // a whole flight with varied terrain, a cloud, parachute and landing: also the preview
  preview: { seconds: 316, steps: [...start(J - 3),
    [J + 26, { proximity: 14, airspeed: 60 }], [J + 34, { proximity: 90, airspeed: 50 }], [J + 48, { inCloud: 0.4 }], [J + 50, { inCloud: 1 }], [J + 55, { inCloud: 0.3 }], [J + 57, { inCloud: 0 }],
    [J + 62, { proximity: 16, airspeed: 64 }], [J + 84, { proximity: 40, airspeed: 58 }], [J + 92, { proximity: 11, airspeed: 66 }], [J + 104, { proximity: 120, airspeed: 48 }], [J + 138, { proximity: 24, airspeed: 58 }],
    [J + 149, { proximity: 12, airspeed: 70 }], [J + 192, { proximity: 18, airspeed: 60 }], [J + 208, { proximity: 60, airspeed: 54 }], [J + 222, { proximity: 13, airspeed: 64 }], [J + 233, { proximity: 80, airspeed: 45 }],
    [J + 236.2, { phase: 'deploy', airspeed: 40 }, ['deploy']], [J + 239.3, { phase: 'canopy', airspeed: 9 }, ['canopyOpen']], [J + 283, { phase: 'landed', airspeed: 0, proximity: 1 }, ['land', 2]]] },
  // C back into A, everything close and fast
  loop: { seconds: 90, from: 9, steps: [[0, { phase: 'flight', airspeed: 80, proximity: 5 }]] },
  crash: { seconds: 50, steps: [...start(5), [38.13, { phase: 'crashed', airspeed: 0 }, ['impact', 60]]] },
  // across the seams of the two loops
  title: { seconds: 50, steps: [[0, { phase: 'title' }]] },
  canopy: { seconds: 50, steps: [[0, { phase: 'canopy' }, ['canopyOpen']]] },
  pause: { seconds: 40, steps: [...start(4), [6.4, { paused: true }], [9.4, { paused: false }], [22, { paused: true }], [27, { paused: false }]], hold: [[6.4, 3]] },
};

try {
  if (cmd === 'offline') {
    mkdirSync(wavDir, { recursive: true });
    const names = args.slice(1).length ? args.slice(1) : Object.keys(scenarios);
    const unknown = names.filter((n) => !scenarios[n]);
    if (unknown.length) throw new Error(`no scenario ${unknown}, there are ${Object.keys(scenarios)}`);
    await Promise.all(names.map(async (name) => {
      const p = await open(), t0 = Date.now();
      const log = await p.evaluate(async (name, sc) => {
        const { createMusic } = await import('/src/audio/music.ts');
        const { createGameState } = await import('/src/game/state.ts');
        const fps = 60, n = Math.round(sc.seconds * 48000), ctx = new OfflineAudioContext(2, n, 48000), state = createGameState();
        const music = await createMusic(ctx, ctx.destination), log = [];
        const cues = ['crash', 'bloom', 'canopy', 'landed'];
        await Promise.all(cues.map((c) => music.lib.cue(c)));
        const keep = music.lib.keep.bind(music.lib);
        music.lib.keep = (k) => keep([...k, ...cues]);
        let i = 0, last = 0, t = 0;
        const steps = [...sc.steps].sort((a, b) => a[0] - b[0]);
        const frame = async () => {
          const now = ctx.currentTime;
          state.dt = 1 / fps, state.time = now, state.events = [];
          // the countdown clock stands still while paused; jump times in a scenario already include the pause
          while (steps.length && steps[0][0] <= t + 1e-6) {
            const [at, change, ev] = steps.shift();
            if (change.phase && change.phase !== state.phase) last = at;
            Object.assign(state, change);
            if (ev) state.events.push({ type: ev[0], value: ev[1] });
          }
          state.phaseTime = t - last;
          music.update(state);
          if (ev(state, 'jump') || ev(state, 'impact') || ev(state, 'countdown') || ev(state, 'canopyOpen') || ev(state, 'land')) log.push([now, state.events.map((e) => e.type + (e.value ?? '')).join(), music.origin]);
          if (music.next && music.next.at - now < 11 && !music.lib.ready(music.next.chunk)) await music.lib.chunk(music.next.chunk);
          if (!state.paused || !sc.hold) t += 1 / fps; else { const h = sc.hold[0]; if (h && state.phase === 'countdown') { h[2] = (h[2] ?? 0) + 1 / fps; if (h[2] >= h[1]) { state.paused = false; sc.hold = null; while (steps[0]?.[1].paused !== undefined) steps.shift(); } } else t += 1 / fps; }
        };
        const ev = (s, k) => s.events.some((e) => e.type === k);
        if (sc.from !== undefined) { await music.lib.chunk(sc.from); const f = music.toFlight.bind(music); music.toFlight = () => { f(); music.stopDeck(0, 0.001); music.next = { chunk: sc.from, bar: 0, at: ctx.currentTime + 0.05 }; music.origin = music.next.at; }; }
        let fail;
        const broken = new Promise((_, no) => (fail = no));
        const tick = async () => { try { const at = ++i / fps; if (at < sc.seconds - 0.01) void ctx.suspend(at).then(tick); await frame(); await ctx.resume(); } catch (e) { fail(e); } };
        void ctx.suspend(0).then(tick);
        const b = await Promise.race([ctx.startRendering(), broken]), L = b.getChannelData(0), R = b.getChannelData(1), x = new Float32Array(2 * n);
        for (let k = 0; k < n; k++) (x[2 * k] = L[k]), (x[2 * k + 1] = R[k]);
        await fetch(`/save/${name}.wav`, { method: 'POST', body: x.buffer });
        return log;
      }, name, scenarios[name]);
      console.log(`${name}: ${scenarios[name].seconds} s played in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
      for (const l of log) console.log('   ', l.map((v) => (typeof v === 'number' ? v.toFixed(4) : v)).join('  '));
      await p.close();
    }));
  } else if (cmd === 'realtime') {
    const p = await open();
    console.log(JSON.stringify(await p.evaluate(async () => {
      const { createMusic } = await import('/src/audio/music.ts');
      const { createGameState } = await import('/src/game/state.ts');
      const ctx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
      await ctx.resume();
      // reports the context time of the first loud sample after it was armed, per channel pair
      const code = `registerProcessor('ear', class extends AudioWorkletProcessor {
        constructor() { super(); this.on = false; this.port.onmessage = (e) => { this.on = e.data; }; }
        process([x]) { if (this.on && x[0]) for (let i = 0; i < 128; i++) if (Math.abs(x[0][i]) > this.on) { this.port.postMessage((currentFrame + i) / sampleRate); this.on = false; break; } return true; } });`;
      await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
      const ear = new AudioWorkletNode(ctx, 'ear', { numberOfOutputs: 0 }), bus = new GainNode(ctx);
      bus.connect(ear), bus.connect(ctx.destination);
      const music = await createMusic(ctx, bus), state = createGameState(), wait = (s) => new Promise((r) => setTimeout(r, s * 1000));
      const frames = []; let events = [], busy = 0, stop = false, t0 = performance.now();
      const loop = () => { state.time = (performance.now() - t0) / 1000, state.dt = 1 / 60, state.events = events, events = []; const e = state.events.some((x) => x.type === 'jump'); if (e) frames.push(ctx.currentTime); music.update(state); if (busy) { const u = performance.now() + busy; while (performance.now() < u); } if (!stop) setTimeout(loop, 1000 / 120); };
      loop();
      const jumps = [];
      for (let k = 0; k < 12; k++) {
        busy = k % 2 ? 6 : 0; // half of the time with a main thread under load
        state.phase = 'title', events.push({ type: 'reset' });
        await wait(0.45);
        const heard = new Promise((r) => (ear.port.onmessage = (e) => r(e.data)));
        await music.lib.chunk(0);
        // enter the countdown inside its silent beat and let the title die away, so the drop is the first loud thing
        state.phase = 'countdown', state.phaseTime = 2.72, events.push({ type: 'countdown', value: 1 });
        await wait(0.95);
        ear.port.postMessage(0.05);
        await wait(0.03);
        state.phase = 'exit', events.push({ type: 'jump' });
        const at = await heard;
        jumps.push(+(1000 * (at - frames.at(-1))).toFixed(2));
        await wait(0.3 + Math.random() * 0.02);
      }
      const out = { baseLatency: ctx.baseLatency, outputLatency: ctx.outputLatency, jumpToSoundMs: jumps, worst: Math.max(...jumps) };
      stop = true, music.dispose(); await ctx.close();
      return out;
    }), null, 1));
  } else if (cmd === 'decode') {
    const p = await open();
    const rows = await p.evaluate(async () => {
      const man = await (await fetch('/music/music.json')).json(), ctx = new OfflineAudioContext(2, 128, 48000), rows = [];
      const get = async (u) => (await fetch(u)).arrayBuffer();
      const cmp = async (file, wav, from, n) => {
        const d = await ctx.decodeAudioData(await get('/music/' + file)), s = new Float32Array(await get(`/wav/${wav}?from=${from}&n=${n}`));
        const L = d.getChannelData(0), R = d.getChannelData(1);
        let best = [0, -2];
        for (let lag = -40; lag <= 40; lag++) { let c = 0, a = 0, b = 0; for (let i = 60000; i < Math.min(n - 50, 200000); i += 3) { const x = s[2 * i] - s[2 * i - 2], y = (L[i + lag] ?? 0) - (L[i + lag - 1] ?? 0); c += x * y, a += x * x, b += y * y; } c /= Math.sqrt(a * b) + 1e-20; if (c > best[1]) best = [lag, c]; }
        let e = 0, p = 0; for (let i = 0; i < Math.min(n, d.length); i++) e += (s[2 * i] - L[i]) ** 2 + (s[2 * i + 1] - R[i]) ** 2, p += s[2 * i] ** 2 + s[2 * i + 1] ** 2;
        rows.push({ file, samples: d.length, expected: n, lag: best[0], match: +best[1].toFixed(4), snr: +(10 * Math.log10(p / (e + 1e-20))).toFixed(1) });
      };
      for (const [k, c] of man.chunks.entries()) if (k % 3 === 0 || k === man.chunks.length - 1) for (const [i, s] of man.stems.entries()) await cmp(c.files[i], `flight_${s}.wav`, c.bar * 64000 - 4800, c.bars * 64000 + 9600);
      for (const [n, c] of Object.entries(man.cues)) await cmp(c.file, `${n}.wav`, 0, Math.round(c.seconds * 48000));
      return rows;
    });
    const bad = rows.filter((r) => r.samples !== r.expected || r.lag !== 0);
    for (const r of rows) console.log(`${r.file.padEnd(26)} ${r.samples} of ${r.expected}  lag ${r.lag}  match ${r.match}  SNR ${r.snr} dB`);
    console.log(bad.length ? `${bad.length} files are off` : `all ${rows.length} files exact in length and position`);
  }
} finally {
  await browser.close();
  await vite.close();
}
if (problems.length) console.log('page problems:\n  ' + [...new Set(problems)].slice(0, 12).join('\n  '));
process.exit(problems.length ? 1 : 0);
