// Runs inside the page before any app code (evaluateOnNewDocument). Reports WebGPU errors that Chrome would swallow or
// print without context, keeps track of GPU memory, taps the finished frame and wraps window.__wing so that missing
// parts never break a tool. This function is serialised: it must not use anything from outside.
//   opt.ingest  URL that takes finished frames
//   opt.tap     keep a copy of every frame that goes to the canvas (off while measuring)
//   opt.seed    makes Math.random repeatable, so that two runs give the same picture
//   opt.pace    allows T.measure() to run the app's own loop at full speed
export function inpage(opt) {
  if (window.__wingTools) return;
  const T = (window.__wingTools = { missing: {}, mem: { textures: 0, buffers: 0, peak: 0 }, live: new Map(), notes: [] });
  const say = (kind, msg) => console.error(`[${kind}] ${msg}`);
  if (opt.seed) {
    let a = opt.seed >>> 0;
    Math.random = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ------------------------------------------------------------------------------------------- WebGPU errors
  const FORMAT = [
    [/^(r8|stencil8)/, 1], [/^(rg8|r16|depth16)/, 2], [/^(rgba8|bgra8|rgb10|rg11|rgb9|rg16|r32|depth24plus$|depth32float$)/, 4],
    [/^(depth24plus-stencil8|depth32float-stencil8)/, 8], [/^(rgba16|rg32)/, 8], [/^rgba32/, 16],
    [/^(bc1|bc4|etc2-rgb8|eac-r11)/, 0.5], [/^(bc|etc2-rgba8|eac-rg11|astc-4x4)/, 1],
  ];
  const dims = (s) => [s.width ?? s[0] ?? s, s.height ?? s[1] ?? 1, s.depthOrArrayLayers ?? s[2] ?? 1];
  const texBytes = (d) => {
    const [w, h, z] = dims(d.size);
    let bpp = FORMAT.find(([r]) => r.test(d.format))?.[1] ?? 4;
    const astc = /^astc-(\d+)x(\d+)/.exec(d.format);
    if (astc) bpp = 16 / (astc[1] * astc[2]);
    let n = 0;
    for (let m = 0; m < (d.mipLevelCount ?? 1); m++) n += Math.max(1, w >> m) * Math.max(1, h >> m) * (d.dimension === '3d' ? Math.max(1, z >> m) : z);
    return n * bpp * (d.sampleCount ?? 1);
  };
  const reg = new FinalizationRegistry(({ ref, kind, bytes }) => { if (T.live.delete(ref)) T.mem[kind] -= bytes; });
  const track = (obj, kind, bytes, d) => {
    const ref = new WeakRef(obj);
    T.live.set(ref, { kind, bytes, label: d.label || '(no label)', what: kind === 'textures' ? `${d.format} ${dims(d.size).join('x')}` : 'buffer' });
    T.mem[kind] += bytes;
    T.mem.peak = Math.max(T.mem.peak, T.mem.textures + T.mem.buffers);
    const { destroy } = obj;
    obj.destroy = function () { if (T.live.delete(ref)) T.mem[kind] -= bytes; return destroy.call(this); };
    reg.register(obj, { ref, kind, bytes });
  };

  // A texture whose handle is gone still lives while a view or bind group of it does: tie their lifetimes together.
  const uses = new WeakMap();

  const gpu = Boolean(navigator.gpu && window.GPUAdapter);
  let createTexture, createBuffer, submit;
  if (gpu) {
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (d) {
      const dev = await requestDevice.call(this, d);
      if (!dev) return dev;
      dev.addEventListener('uncapturederror', (e) => { e.preventDefault(); say('webgpu', `${e.error.constructor.name}: ${e.error.message}`); });
      dev.lost.then((i) => say('webgpu', i.reason === 'destroyed' ? 'the app destroyed its GPU device' : `device lost: ${i.message}`)).catch(() => {});
      T.device = dev;
      return dev;
    };
    const D = GPUDevice.prototype, { createShaderModule, createBindGroup } = D, { createView } = GPUTexture.prototype;
    GPUTexture.prototype.createView = function (d) { const v = createView.call(this, d); uses.set(v, this); return v; };
    D.createBindGroup = function (d) { const g = createBindGroup.call(this, d); uses.set(g, d.entries); return g; };
    ({ createTexture, createBuffer } = D);
    submit = GPUQueue.prototype.submit;
    D.createShaderModule = function (d) {
      const m = createShaderModule.call(this, d);
      m.getCompilationInfo().then((info) => {
        for (const c of info.messages) {
          if (c.type === 'info') continue;
          const src = d.code.split('\n'), near = [];
          for (let l = Math.max(1, c.lineNum - 1); l <= Math.min(src.length, c.lineNum + 1); l++) near.push(`    ${l === c.lineNum ? '>' : ' '} ${String(l).padStart(4)} | ${src[l - 1]}`);
          const text = `${d.label ? `shader "${d.label}"` : 'shader without label'} line ${c.lineNum}:${c.linePos}: ${c.message}\n${near.join('\n')}`;
          if (c.type === 'error') say('wgsl', text); else console.warn(`[wgsl] ${text}`);
        }
      }).catch(() => {});
      return m;
    };
    D.createTexture = function (d) { const t = createTexture.call(this, d); try { track(t, 'textures', texBytes(d), d); } catch { /* invalid descriptor, reported as validation error */ } return t; };
    D.createBuffer = function (d) { const b = createBuffer.call(this, d); try { track(b, 'buffers', d.size, d); } catch { /* same */ } return b; };
  } else say('webgpu', 'navigator.gpu is missing in this browser');

  T.memory = (top = 12) => {
    const sum = new Map();
    for (const e of T.live.values()) { const k = `${e.label} | ${e.what}`; const o = sum.get(k) ?? { label: e.label, what: e.what, bytes: 0, count: 0 }; o.bytes += e.bytes; o.count++; sum.set(k, o); }
    return { ...T.mem, count: T.live.size, top: [...sum.values()].sort((a, b) => b.bytes - a.bytes).slice(0, top) };
  };

  // ------------------------------------------------------------------------------------------------ frame tap
  // Right after the app submits work while it holds the canvas texture, that texture is copied. This is the frame the
  // player sees, bit by bit, without rendering again and without colour conversion.
  const tap = { tex: null, cfg: null, keep: null, frames: 0 };
  if (gpu && opt.tap && window.GPUCanvasContext) {
    const C = GPUCanvasContext.prototype, { configure, getCurrentTexture } = C;
    const area = (c) => c.width * c.height;
    let main = null;
    C.configure = function (c) {
      if (!main || area(this.canvas) >= area(main.canvas)) { main = this; tap.cfg = { format: c.format, colorSpace: c.colorSpace ?? 'srgb', hdr: c.toneMapping?.mode === 'extended' }; }
      return configure.call(this, { ...c, usage: (c.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC });
    };
    const over = new MessageChannel();
    over.port1.onmessage = () => { tap.tex = null; }; // the canvas texture is only valid inside the task that asked for it
    C.getCurrentTexture = function () {
      const t = getCurrentTexture.call(this);
      if (this === main) { tap.tex = t; over.port2.postMessage(0); }
      return t;
    };
    GPUQueue.prototype.submit = function (list) {
      submit.call(this, list);
      const t = tap.tex, dev = T.device;
      if (!t || this !== dev?.queue) return;
      if (tap.keep?.width !== t.width || tap.keep?.height !== t.height || tap.keep?.format !== t.format) {
        tap.keep?.destroy();
        tap.keep = createTexture.call(dev, { label: 'tool: kept frame', size: [t.width, t.height], format: t.format, usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC });
      }
      dev.pushErrorScope('validation');
      const e = dev.createCommandEncoder({ label: 'tool: keep frame' });
      e.copyTextureToTexture({ texture: t }, { texture: tap.keep }, [t.width, t.height]);
      submit.call(this, [e.finish()]);
      dev.popErrorScope().catch(() => {});
      tap.frames++;
    };
  }

  const pool = [];
  /** Reads the kept frame back. Returns tightly packed bytes in the canvas format. */
  const readKept = async () => {
    const dev = T.device, k = tap.keep, w = k.width, h = k.height, bpp = k.format === 'rgba16float' ? 8 : 4, row = Math.ceil((w * bpp) / 256) * 256;
    let b = pool.pop();
    if (b && b.size !== row * h) { b.destroy(); b = null; }
    b ??= createBuffer.call(dev, { label: 'tool: readback', size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = dev.createCommandEncoder({ label: 'tool: readback' });
    e.copyTextureToBuffer({ texture: k }, { buffer: b, bytesPerRow: row }, [w, h]);
    submit.call(dev.queue, [e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(b.getMappedRange());
    let px;
    if (row === w * bpp) px = src.slice(); else { px = new Uint8Array(w * h * bpp); for (let y = 0; y < h; y++) px.set(src.subarray(y * row, y * row + w * bpp), y * w * bpp); }
    b.unmap(); pool.push(b);
    return { w, h, px, format: k.format, space: tap.cfg?.colorSpace ?? 'srgb' };
  };

  /** The page without a usable tap: capture() from the contract, or the largest canvas. */
  const readBitmap = async () => {
    let src = T.has('capture') ? await window.__wing.capture() : null;
    if (!src) {
      T.missing.capture = true;
      const c = [...document.querySelectorAll('canvas')].sort((a, b) => b.width * b.height - a.width * a.height)[0];
      if (!c) throw new Error('no frame reached a WebGPU canvas, and the page has neither capture() nor a canvas');
      await raf();
      src = await createImageBitmap(c);
    }
    if (src instanceof Blob) src = await createImageBitmap(src, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const w = src.width, h = src.height;
    if (!T.cv || T.cv.width !== w || T.cv.height !== h) { T.cv = new OffscreenCanvas(w, h); T.cx = T.cv.getContext('2d', { willReadFrequently: true }); }
    T.cx.globalCompositeOperation = 'copy';
    T.cx.drawImage(src, 0, 0);
    src.close?.();
    return { w, h, px: T.cx.getImageData(0, 0, w, h).data, format: 'rgba8unorm', space: 'srgb' };
  };

  /**
   * Hands a frame to the tool. Bodies are Blobs because Chrome is ten times slower with plain buffers. Chrome keeps at most
   * 512 MB of Blobs and the garbage collector does not see their size, so we collect ourselves in time.
   */
  let sent = 0;
  const send = async (path, { w, h, px, format, space }) => {
    sent += px.byteLength;
    if (sent > 120e6 && window.gc) { sent = 0; window.gc(); }
    const body = new Blob([px]);
    for (let n = 1; ; n++) {
      try {
        const r = await fetch(`${opt.ingest}/${path}&w=${w}&h=${h}&format=${format}&space=${space}`, { method: 'POST', body });
        if (r.ok) return;
        throw new Error(`the tool answered ${r.status}`);
      } catch (e) {
        if (n === 4) throw new Error(`could not hand over a frame (${path}): ${e.message}`);
        T.notes.push(`upload ${path} failed (${e.message}), tried again`);
        await new Promise((r) => setTimeout(r, 50 * n));
      }
    }
  };

  /** Sends the final frame to the tool. */
  T.grab = async (id) => {
    await send(`frame?id=${id}`, tap.keep ? await readKept() : await readBitmap());
  };

  /** Steps `frames` frames with a fixed dt, optionally moving the camera, and streams every finished frame to the tool. */
  T.record = async ({ frames, dt, poses, inflight }) => {
    const busy = new Set();
    let failed = null;
    for (let i = 0; i < frames && !failed; i++) {
      if (poses) await T.setCamera(poses[i], false);
      await T.step(dt, 1);
      // The readback is queued behind this frame and before the next one, so several can be under way at once.
      const read = tap.keep ? readKept() : readBitmap();
      if (!tap.keep) await read;
      const job = read.then((f) => send(`stream?i=${i}`, f)).catch((e) => { failed ??= e; }).finally(() => busy.delete(job));
      busy.add(job);
      while (busy.size >= inflight) await Promise.race(busy);
    }
    await Promise.all(busy);
    if (failed) throw failed;
  };

  // ------------------------------------------------------------------------------------------------ contract
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  const deg = Math.PI / 180;
  T.raf = raf;
  T.has = (name) => typeof window.__wing?.[name] === 'function';
  /** Calls window.__wing[name] if it exists, else remembers that it is missing. */
  T.call = async (name, ...a) => { if (T.has(name)) { await window.__wing[name](...a); return true; } T.missing[name] = true; return false; };
  /** Starts a scripted flight. Says 'missing' or 'unknown' instead of quietly filming something else. */
  T.auto = async (name) => {
    if (!T.has('playAutopilot')) { T.missing.playAutopilot = true; return 'missing'; }
    const r = await window.__wing.playAutopilot(name), st = window.__wing.state;
    return r === false || (r === undefined && st && 'autopilot' in st && !st.autopilot) ? 'unknown' : 'ok';
  };
  T.weathers = async () => { try { return (await import('/src/game/weather.ts')).createWeather('sunny').presets.map((p) => p.id); } catch { return null; } };
  T.step = async (dt, frames) => {
    if (frames <= 0) return;
    if (T.has('step')) await window.__wing.step(dt, frames);
    else { T.missing.step = true; for (let i = 0; i < frames; i++) await raf(); }
  };

  // Angles go out in degrees. We read the state back (it is always in radians) and switch to radians if the app took
  // the number as it is.
  let fovUnit = null, sunUnit = null;
  const near = (a, b) => Math.abs(a - b) <= 1e-3 * Math.max(1, Math.abs(b));
  T.setSun = async (azDeg, elDeg) => {
    const send = (u) => T.call('setTime', u === 'deg' ? { sunAzimuth: azDeg, sunElevation: elDeg } : { sunAzimuth: azDeg * deg, sunElevation: elDeg * deg });
    await send(sunUnit ?? 'deg');
    if (!sunUnit && T.has('setTime')) {
      const st = window.__wing.state;
      if (st?.sunAzimuth === undefined) return;
      sunUnit = near(st.sunAzimuth, azDeg) && near(st.sunElevation, elDeg) && Math.abs(azDeg) + Math.abs(elDeg) > 0.1 ? 'rad' : 'deg';
      if (sunUnit === 'rad') { await send('rad'); T.notes.push('setTime takes radians in this app'); }
    }
  };
  /** cut false keeps temporal history, for a camera that moves. */
  T.setCamera = async (v, cut = true) => {
    const cam = (u) => ({ pos: v.pos, yaw: v.yaw, pitch: v.pitch, fovY: u === 'rad' ? v.fov * deg : v.fov });
    await T.call('setCamera', cam(fovUnit ?? 'deg'));
    if (!fovUnit && T.has('setCamera')) {
      await T.step(1 / 60, 1);
      const f = window.__wing.state?.camera?.fovY;
      fovUnit = f !== undefined && near(f, v.fov) && v.fov > 4 ? 'rad' : 'deg';
      if (fovUnit === 'rad') { await T.call('setCamera', cam('rad')); T.notes.push('setCamera takes fovY in radians in this app'); }
    }
    if (!cut && window.__wing?.state?.camera) window.__wing.state.camera.cut = false;
  };

  /** Work that is still to be done for the current camera: `pending` of every module (number or function), the terrain's mesh chunks, and what loads after the first picture. */
  T.pending = () => T.waitingFor().reduce((n, [, left]) => n + left, 0);
  /** The same by name. */
  T.waitingFor = () => [
    ['chunks', (window.__terrain?.wanted ?? 0) + (window.__terrain?.busy ?? 0)],
    ['files', window.__pending?.().length ?? 0],
    ...(window.__wing?.engine?.modules ?? []).map((m) => [m.name, (typeof m.pending === 'function' ? m.pending() : m.pending) || 0]),
  ].filter(([, left]) => left > 0);
  /**
   * Steps until nothing is pending or `ms` are over. Results of GPU and worker jobs arrive between frames, so it lets them in.
   * How many frames that takes depends on the machine. So the clock hardly moves meanwhile and is then set back, and the frame counter,
   * which drives jitter and noise, continues from the same number each time: two runs give the same picture.
   */
  T.settle = async (ms) => {
    const end = performance.now() + ms, breathe = new MessageChannel();
    const st = window.__wing?.state, time = st?.time, drift = [...(st?.weather?.drift ?? [])];
    let frames = 0, calm = 0;
    while (performance.now() < end) {
      await T.step(1e-6, 1);
      frames++;
      await new Promise((r) => { breathe.port1.onmessage = r; breathe.port2.postMessage(0); });
      calm = T.pending() > 0 ? 0 : calm + 1;
      if (calm >= 4) break;
    }
    if (time !== undefined) st.time = time;
    if (drift.length) st.weather.drift = drift;
    const eng = window.__wing?.engine;
    if (typeof eng?.index === 'number') eng.index = 4096;
    // One more cut: exposure and temporal history must not start from a picture that was still incomplete.
    if (window.__wing?.state?.camera) window.__wing.state.camera.cut = true;
    T.clean();
    return { frames, pending: T.pending(), waitingFor: T.waitingFor() };
  };

  /**
   * Forgets what earlier shots left behind, or a picture would depend on the ones before it: fog and drops on the camera
   * glass dry slowly. Any module may have a reset() for such state.
   */
  T.clean = () => {
    for (const m of window.__wing?.engine?.modules ?? []) { try { m.reset?.(); m.surface?.clear?.(); } catch (e) { say('tools', `reset of module ${m.name} threw: ${e.message}`); } }
  };

  /** Applies a view: phase, weather, sun, frozen simulation, camera. Angles may be the word "sun". Returns the resolved view. */
  T.applyView = async (v) => {
    if (v.phase) await T.call('setPhase', v.phase);
    // A preset brings its own sun, set at the next frame. Views without weather after one with weather get the default back.
    if (v.weather !== T.weather && (v.weather || T.weather)) { if (await T.call('setWeather', v.weather ?? 'auto:0', true)) { await T.call('freeze', true); await T.step(1 / 60, 1); } T.weather = v.weather; T.start = null; }
    if (v.sun) await T.setSun(v.sun[0], v.sun[1]);
    const st = window.__wing?.state;
    // Every view starts at the same moment, with the clouds in the same place: its picture does not depend on the views before it.
    if (st?.weather?.drift) { T.start ??= { time: st.time, drift: [...st.weather.drift] }; st.time = T.start.time; st.weather.drift = [...T.start.drift]; }
    const az = v.sun?.[0] ?? (st?.sunAzimuth ?? 128 * deg) / deg, el = v.sun?.[1] ?? (st?.sunElevation ?? 36 * deg) / deg;
    const out = { ...v, yaw: v.yaw === 'sun' ? az + (v.yawOffset ?? 0) : v.yaw, pitch: v.pitch === 'sun' ? el + (v.pitchOffset ?? 0) : v.pitch };
    if (v.freeze !== false) await T.call('freeze', true);
    if (v.pos) await T.setCamera(out);
    T.clean();
    return out;
  };

  T.stats = () => { try { const s = window.__wing?.stats?.(); return s ? JSON.parse(JSON.stringify(s)) : null; } catch (e) { say('tools', `stats() threw: ${e.message}`); return null; } };

  // --------------------------------------------------------------------------------------------- measuring
  // Headless Chrome has no display that slows the page down: without help it either runs at 60 Hz or queues frames without
  // limit. While pacing is on we run the app's own requestAnimationFrame callbacks ourselves: a new frame starts as soon
  // as fewer than `depth` frames are on the GPU. The interval between finished frames is then max(CPU, GPU), as on a
  // display that is always fast enough, and the GPU stays at full clock.
  const pace = { on: false, depth: 2, inflight: 0, done: [], cpu: [], tex: null, mark: null };
  T.pace = pace;
  if (opt.pace && gpu) {
    // Raw begin and end time of every pass of every frame, on the GPU's own clock. Passes that already write timestamps
    // keep their query set and we resolve it too; all others get ours. At the end of a frame comes a marker: a one-texel
    // compute pass that reads the canvas texture, so it cannot run before the frame's last pass is done.
    const C = GPUCanvasContext.prototype, { configure, getCurrentTexture } = C;
    C.configure = function (c) { return configure.call(this, { ...c, usage: (c.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.TEXTURE_BINDING }); };
    C.getCurrentTexture = function () { return (pace.tex = getCurrentTexture.call(this)); };
    const PER = 256, FRAMES = 12000; // timestamps per frame, frames per measurement
    let own = 0, passes = [];
    const E = GPUCommandEncoder.prototype, { beginRenderPass, beginComputePass } = E;
    const timed = (begin, kind) => function (d) {
      const m = pace.mark;
      if (!pace.on || !m) return begin.call(this, d);
      let w = d?.timestampWrites;
      if (!w && own + 2 <= PER - 2) { w = { querySet: m.set, beginningOfPassWriteIndex: own++, endOfPassWriteIndex: own++ }; d = { ...d, timestampWrites: w }; }
      if (w && w.beginningOfPassWriteIndex !== undefined && w.endOfPassWriteIndex !== undefined) passes.push({ label: d.label || `${kind} pass without label`, set: w.querySet, a: w.beginningOfPassWriteIndex, b: w.endOfPassWriteIndex });
      return begin.call(this, d);
    };
    E.beginRenderPass = timed(beginRenderPass, 'render');
    E.beginComputePass = timed(beginComputePass, 'compute');
    const setup = () => {
      const dev = T.device;
      if (!dev.features.has('timestamp-query')) return null;
      const module = dev.createShaderModule({ label: 'tool: marker', code: '@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var<storage, read_write> o: f32; @compute @workgroup_size(1) fn m() { o = textureLoad(t, vec2i(0), 0).r; }' });
      const use = GPUBufferUsage;
      return {
        frames: [], set: dev.createQuerySet({ type: 'timestamp', count: PER }), pipe: dev.createComputePipeline({ layout: 'auto', compute: { module } }),
        out: createBuffer.call(dev, { size: 4, usage: use.STORAGE }), tmp: createBuffer.call(dev, { size: 8192 * 8, usage: use.QUERY_RESOLVE | use.COPY_SRC }),
        all: createBuffer.call(dev, { size: PER * 8 * FRAMES, usage: use.COPY_DST | use.COPY_SRC }),
      };
    };
    pace.begin = () => { pace.mark ??= setup(); own = 0; passes = []; if (pace.mark) pace.mark.frames = []; };
    pace.end = () => {
      const m = pace.mark, dev = T.device, f = m?.frames.length, list = passes;
      own = 0; passes = [];
      if (!m || !pace.tex || f >= FRAMES) return;
      const e = dev.createCommandEncoder({ label: 'tool: marker' });
      const p = beginComputePass.call(e, { timestampWrites: { querySet: m.set, endOfPassWriteIndex: PER - 1 } });
      p.setPipeline(m.pipe);
      p.setBindGroup(0, dev.createBindGroup({ layout: m.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: pace.tex.createView() }, { binding: 1, resource: { buffer: m.out } }] }));
      p.dispatchWorkgroups(1); p.end();
      // Collect this frame's timestamps from every query set that was used, packed one behind the other.
      const at = f * PER * 8, kept = [];
      let n = 1;
      e.resolveQuerySet(m.set, PER - 1, 1, m.tmp, 0); e.copyBufferToBuffer(m.tmp, 0, m.all, at, 8);
      for (const set of new Set(list.map((l) => l.set))) {
        const mine = list.filter((l) => l.set === set), lo = Math.min(...mine.map((l) => l.a)), hi = Math.max(...mine.map((l) => l.b)), c = hi - lo + 1;
        if (n + c > PER) continue;
        e.resolveQuerySet(set, lo, c, m.tmp, 256); e.copyBufferToBuffer(m.tmp, 256, m.all, at + n * 8, c * 8);
        for (const l of mine) kept.push([l.label, n + l.a - lo, n + l.b - lo]);
        n += c;
      }
      m.frames.push(kept);
      submit.call(dev.queue, [e.finish()]);
      pace.tex = null;
    };
    /** { ends: ms of every frame's end, passes: { label: [ms per frame] }, busy: [ms per frame] }. */
    pace.times = async () => {
      const m = pace.mark, dev = T.device, F = m?.frames.length ?? 0;
      if (!F) return null;
      const size = F * PER * 8, b = createBuffer.call(dev, { size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = dev.createCommandEncoder(); e.copyBufferToBuffer(m.all, 0, b, 0, size); submit.call(dev.queue, [e.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(b.getMappedRange()), t0 = t[0], ms = (i) => Number(t[i] - t0) / 1e6;
      const ends = [], busy = [], per = {};
      for (let f = 0; f < F; f++) {
        const o = f * PER;
        ends.push(ms(o));
        // On a tile renderer a pass "begins" with its vertex stage, long before its pixels run. Overlapping passes are
        // therefore charged one after the other in the order in which they end: the sum is the real busy time.
        const list = m.frames[f].map(([label, a, z]) => ({ label, a: ms(o + a), b: ms(o + z) })).filter((p) => p.b > p.a).sort((p, q) => p.b - q.b);
        const sum = {};
        let done = f ? ends[f - 1] : -Infinity, total = 0;
        for (const p of list) { const d = Math.max(0, p.b - Math.max(p.a, done)); done = Math.max(done, p.b); sum[p.label] = (sum[p.label] ?? 0) + d; total += d; }
        for (const k in sum) (per[k] ??= []).push(sum[k]);
        busy.push(total);
      }
      b.destroy();
      return { ends, busy, passes: per };
    };
    const native = window.requestAnimationFrame.bind(window), nativeCancel = window.cancelAnimationFrame.bind(window);
    const waiting = new Map(), wake = new MessageChannel();
    let id = 1e9;
    const pump = () => {
      if (!waiting.size || pace.inflight >= pace.depth) return;
      const list = [...waiting.values()]; waiting.clear();
      const t0 = performance.now();
      pace.inflight++;
      pace.before?.(t0);
      for (const cb of list) { try { cb(t0); } catch (e) { reportError(e); } }
      pace.cpu.push(performance.now() - t0);
      pace.end();
      T.device.queue.onSubmittedWorkDone().then(() => { pace.inflight--; pace.done.push(performance.now()); pump(); }, () => {});
      if (waiting.size && pace.inflight < pace.depth) wake.port2.postMessage(0);
    };
    wake.port1.onmessage = pump;
    window.requestAnimationFrame = (cb) => {
      if (!pace.on || !T.device) return native(cb);
      waiting.set(++id, cb); wake.port2.postMessage(0);
      return id;
    };
    window.cancelAnimationFrame = (n) => { if (!waiting.delete(n)) nativeCancel(n); };
    pace.stop = () => { pace.on = false; for (const cb of waiting.values()) native(cb); waiting.clear(); };
  }

  /** Runs the app's own loop at full speed for `seconds` after `warm` seconds, optionally along poses at 60 per second. Times are in ms. */
  T.measure = async (seconds, warm = 0.5, poses = null) => {
    pace.on = true;
    const wait = (s) => new Promise((r) => setTimeout(r, s * 1000));
    await wait(warm);
    const start = performance.now();
    pace.before = poses && ((t) => T.setCamera(poses[Math.min(poses.length - 1, Math.floor((t - start) * 0.06))], false));
    pace.done.length = pace.cpu.length = 0;
    pace.begin?.();
    const samples = [], t0 = performance.now();
    while (performance.now() - t0 < seconds * 1000) { await wait(0.05); const s = T.stats(); if (s) samples.push(s); }
    const cpu = pace.cpu.slice(), done = pace.done.slice();
    pace.stop(); pace.before = null;
    await T.device.queue.onSubmittedWorkDone();
    const exact = await pace.times?.();
    return { ...(exact ?? { ends: done, busy: [], passes: {} }), exact: Boolean(exact), cpu, samples, heapMB: (performance.memory?.usedJSHeapSize ?? 0) / 1e6 };
  };
}
