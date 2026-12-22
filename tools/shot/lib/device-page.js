// Runs inside the page on somebody's own device (device.mjs) before any app code: flies by itself, times every frame, films, and reports
// back a little at a time, so that something is left even when the system closes the page. This function is serialised: it must not use
// anything from outside.
//   opt.line, opt.seconds   scripted flight to measure, and for how long
//   opt.film                seconds to film afterwards
export function devicePage(opt) {
  const id = Math.random().toString(36).slice(2, 8), raf = requestAnimationFrame.bind(window);
  const send = (kind, body) => fetch(`/__device?id=${id}&kind=${kind}`, { method: 'POST', body: body instanceof Blob ? body : JSON.stringify(body) }).catch(() => {});
  const wait = (s) => new Promise((r) => setTimeout(r, s * 1000));
  const problems = [];
  const problem = (kind, text) => { problems.push(`[${kind}] ${String(text).slice(0, 600)}`); };
  for (const level of ['error', 'warn']) { const f = console[level]; console[level] = (...a) => { problem(level, a.map((x) => x?.stack ?? x).join(' ')); f.apply(console, a); }; }
  addEventListener('error', (e) => problem('exception', `${e.message} ${e.filename}:${e.lineno}`));
  addEventListener('unhandledrejection', (e) => problem('rejection', e.reason?.stack ?? e.reason));

  let stage = 'loading', frames = [], last = 0;
  window.requestAnimationFrame = (f) => raf((t) => {
    const from = performance.now(), eng = window.__wing?.engine, index = eng?.index;
    f(t);
    const cpu = performance.now() - from;
    // Time stamp, CPU ms, whether a frame was drawn, render scale, chunks still missing.
    if (t === last && frames.length) frames.at(-1)[1] += cpu;
    else frames.push([+t.toFixed(2), cpu, eng && eng.index !== index ? 1 : 0, eng?.renderScale ?? 0, globalThis.__terrain?.wanted ?? 0]);
    last = t;
  });
  const flush = () => {
    const body = { stage, phase: window.__wing?.state?.phase, frames: frames.splice(0), problems: problems.splice(0), at: performance.now(), loaded: stage === 'loading' ? loaded() : undefined };
    return send('part', body);
  };
  const loaded = () => { const r = performance.getEntriesByType('resource').filter((e) => !e.name.includes('__device')); return { files: r.length, bytes: r.reduce((a, e) => a + (e.encodedBodySize || 0), 0), sent: r.reduce((a, e) => a + (e.transferSize || 0), 0) }; };

  const sign = document.createElement('div');
  sign.style.cssText = 'position:fixed;left:50%;bottom:max(12px,env(safe-area-inset-bottom));transform:translateX(-50%);z-index:99;padding:8px 14px;border-radius:12px;background:#000b;color:#fff;font:600 14px/1.3 system-ui;text-align:center;pointer-events:none;width:max-content;max-width:88vw';
  const say = (text) => { sign.textContent = text; };

  (async () => {
    while (!document.body || !window.__wing) await wait(0.01);
    document.body.append(sign);
    say('Test: this loads and flies by itself. Please leave the page open.');
    const info = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).then((a) => a && { ...Object.fromEntries(['vendor', 'architecture', 'device', 'description'].map((k) => [k, a.info?.[k]])), features: [...a.features].sort() }).catch((e) => ({ error: String(e) }));
    await send('start', { agent: navigator.userAgent, screen: [screen.width, screen.height], view: [innerWidth, innerHeight], dpr: devicePixelRatio, hdr: matchMedia('(dynamic-range: high)').matches, cores: navigator.hardwareConcurrency, gpu: info ?? null, query: location.search });
    const beat = setInterval(flush, 3000);
    await window.__wing.ready;
    const ready = performance.now(), first = loaded();
    stage = 'start';
    await send('ready', { ready, first, error: window.__wing.error });
    if (window.__wing.error) return say(`The game did not start: ${window.__wing.error}`);
    void window.__wing.complete?.then(() => send('complete', { complete: performance.now(), all: loaded() }));
    const { state, engine, stats, playAutopilot } = window.__wing;
    const report = (name) => send('stats', { stage: name, size: engine.displaySize, render: engine.renderSize, ...stats() });

    // As a player starts it: title, jump, and nobody steers.
    await wait(4);
    window.dispatchEvent(new CustomEvent('wing-action', { detail: { start: true } }));
    await wait(0.5);
    if (state.phase === 'title') for (const type of ['keydown', 'keyup']) window.dispatchEvent(new KeyboardEvent(type, { code: 'Space', key: ' ' })); // versions without touch controls
    await wait(17.5);
    await report('start');
    stage = 'line';
    playAutopilot(opt.line);
    await wait(opt.seconds);
    await report('line');
    await flush();

    if (opt.film && window.MediaRecorder && engine.canvas.captureStream) {
      stage = 'film';
      say('Filming a short flight now ...');
      playAutopilot(opt.line);
      const type = ['video/mp4;codecs=avc1.640033', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
      const film = new MediaRecorder(engine.canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 24e6 });
      const sends = [];
      film.ondataavailable = (e) => { if (e.data.size) sends.push(send(`film&type=${encodeURIComponent(type)}`, e.data)); };
      const over = new Promise((r) => { film.onstop = r; film.onerror = (e) => { problem('film', e.error); r(); }; });
      film.start();
      await wait(opt.film);
      film.stop();
      await over;
      await Promise.all(sends);
    } else if (opt.film) problem('film', 'this browser cannot record a canvas');
    clearInterval(beat);
    await flush();
    await send('done', { phase: state.phase, loaded: loaded() });
    say('Done, thank you. You can close this page.');
  })().catch((e) => { problem('tool', e.stack ?? e); void flush(); say(`The test stopped: ${e.message ?? e}`); });
}
