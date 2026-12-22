/** GLB parsing, failures, progress, and everything at once. */
import * as assets from '../../../src/engine/assets';
import { errors, makeDevice, StallMeter, type TestResult, trackMemory } from './harness';

const D = '/testdata/';

/** The same numbers as summary() in make_glb.py. */
function summary(a: ArrayLike<number>) {
  let sum = 0, wsum = 0, min = Infinity, max = -Infinity;
  for (let i = 0; i < a.length; i++) { const v = a[i]; sum += v; wsum += v * ((i % 251) + 1); if (v < min) min = v; if (v > max) max = v; }
  return { n: a.length, sum, wsum, min, max };
}

export const tests = {
  /** Every array of two files against numbers that Python worked out on its own. */
  async glb(): Promise<TestResult> {
    const out: Record<string, unknown> = {}, bad: string[] = [];
    for (const name of ['synthetic', 'blender']) {
      const want = await assets.loadJSON<Record<string, ReturnType<typeof summary>>>(`${name}.json`, { base: D });
      const t0 = performance.now(), g = await assets.loadGLB(`${name}.glb`, { base: D }), ms = Math.round(performance.now() - t0);
      const got: Record<string, ArrayLike<number>> = {};
      g.meshes.forEach((m, i) => m.primitives.forEach((p, k) => {
        for (const key of ['positions', 'normals', 'tangents', 'uv0', 'uv1', 'colors', 'joints', 'weights', 'indices'] as const) if (p[key]) got[`meshes.${i}.${k}.${key}`] = p[key]!;
        p.morphs.forEach((t, j) => { for (const key of ['positions', 'normals', 'tangents'] as const) if (t[key]) got[`meshes.${i}.${k}.morph${j}.${key}`] = t[key]!; });
      }));
      g.skins.forEach((s, i) => { got[`skins.${i}`] = s.inverseBind; });
      g.animations.forEach((a, i) => a.channels.forEach((c, k) => { got[`animations.${i}.${k}.times`] = c.times; got[`animations.${i}.${k}.values`] = c.values; }));
      g.images.forEach((x, i) => { got[`images.${i}`] = x.data; });
      for (const k of new Set([...Object.keys(want), ...Object.keys(got)])) {
        if (!want[k] || !got[k]) { bad.push(`${name} ${k} only in ${want[k] ? 'Python' : 'parser'}`); continue; }
        const a = summary(got[k]), b = want[k];
        for (const f of ['n', 'sum', 'wsum', 'min', 'max'] as const) if (Math.abs(a[f] - b[f]) > 1e-5 * (1 + Math.abs(b[f]))) bad.push(`${name} ${k} ${f}: ${a[f]} instead of ${b[f]}`);
      }
      out[name] = { arrays: Object.keys(got).length, ms, nodes: g.nodes.map((n) => `${n.name}<${n.parent}${n.mesh >= 0 ? ` mesh ${n.mesh}` : ''}${n.skin >= 0 ? ` skin ${n.skin}` : ''}`), roots: g.roots, targets: g.meshes[0].targets, joints: g.skins[0].joints, animations: g.animations.map((a) => `${a.name} ${a.duration.toFixed(2)} s: ${a.channels.map((c) => `${c.path} ${c.interpolation}`).join(', ')}`), materials: g.materials.map((m) => ({ name: m.name, roughness: m.roughness, alphaMode: m.alphaMode, baseColor: m.images.baseColor })), extras: g.nodes.find((n) => n.extras)?.extras };
      if (name === 'blender') { // the image has to be a real picture
        const b = await createImageBitmap(new Blob([g.images[0].data], { type: g.images[0].mime }));
        out.image = `${b.width} x ${b.height} ${g.images[0].mime}`;
        if (b.width !== 64) bad.push('image');
      }
      if (name === 'synthetic' && (g.nodes[0].matrix?.[12] !== 4 || g.animations[0].duration !== 1.25 || g.nodes[4].parent !== 3)) bad.push('nodes');
    }
    for (const [what, data] of Object.entries({ 'not a glb': new Uint8Array(64), 'cut off': new Uint8Array(await assets.loadBytes('synthetic.glb', { base: D })).slice(0, 9000) })) {
      const url = URL.createObjectURL(new Blob([data]));
      await assets.loadGLB(url).then(() => bad.push(`${what} accepted`), (e) => { out[what] = e.message.replace(/blob:\S+/, 'blob)'); });
    }
    return { ok: !bad.length, bad: bad.slice(0, 12), out };
  },

  /** What can go wrong, and that nothing stays behind on the GPU. */
  async failures(): Promise<TestResult> {
    const device = await makeDevice(), out: Record<string, unknown> = {}, bad: string[] = [];
    const m = await assets.loadJSON<any>('test.json', { base: D });
    const l0 = m.height.L0 as assets.HeightLevelInfo, color = m.color.L0 as assets.TileLevel;
    const memory = trackMemory(device);
    const blob = (d: BlobPart) => URL.createObjectURL(new Blob([d]));
    const four = (files: string[]) => files.map((file, i) => ({ tx: i & 1, ty: i >> 1, file, bytes: 1 }));
    /** Runs something that must fail, checks the message, the url and that no GPU memory stays. */
    const fails = async (name: string, run: () => Promise<unknown>, expect: RegExp, url?: string, within = 4000) => {
      const before = memory.live, t0 = performance.now();
      try { await run(); bad.push(`${name}: did not fail`); return; } catch (e: any) {
        const ms = Math.round(performance.now() - t0);
        out[name] = `${e.name}: ${String(e.message).replace(/blob:[^)\s]+/g, 'blob')} [${ms} ms]`;
        if (!expect.test(e.message)) bad.push(`${name}: message`);
        if (url && !(e instanceof assets.AssetError && e.url.includes(url))) bad.push(`${name}: url is ${e.url}`);
        if (ms > within) bad.push(`${name}: took ${ms} ms`);
      }
      await device.queue.onSubmittedWorkDone();
      if (memory.live !== before) bad.push(`${name}: ${((memory.live - before) / 1e6).toFixed(1)} MB left, ${memory.left().slice(-3)}`);
    };
    // A server that fails twice and then works.
    const t0 = performance.now(), flaky = await assets.loadBytes('flaky/exact_rgba.bin', { base: D });
    out['two 503 answers, then fine'] = `${flaky.byteLength} bytes [${Math.round(performance.now() - t0)} ms]`;
    if (flaky.byteLength !== 262144) bad.push('flaky');
    await fails('missing file', () => assets.loadBytes('nothing.bin', { base: D }), /HTTP 404/, 'nothing.bin', 500);
    await fails('dev server answers with its start page', () => assets.loadBytes('/world/nothing.hz'), /web page instead/, 'nothing.hz', 500);
    await fails('connection drops half way, every time', () => assets.loadBytes('mat_dh_0.png?cut=1', { base: D }), /gave up after 4 attempts/, 'mat_dh_0.png');
    await fails('missing image', () => assets.loadTexture(device, 'nothing.png', { base: D }), /404/, 'nothing.png', 500);
    await fails('file is not an image', () => assets.loadTexture(device, 'test.json', { base: D }), /Cannot decode this image/, 'test.json', 500);
    await fails('damaged gzip', () => assets.loadGzip(blob(new Uint8Array([0x1f, 0x8b, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))), /Cannot decode this gzip file: (?!Failed to fetch)/, 'blob');
    const packed = new Uint8Array(await new Response(new Blob(['abc'.repeat(100000)]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
    const plain = await assets.loadGzip(blob(packed)), sized = await assets.loadGzip(blob(packed), { size: 300000 }), open = await assets.loadGzip(blob('not packed'));
    if (plain.length !== 300000 || sized.length !== 300000 || plain.some((v, i) => v !== 97 + (i % 3)) || new TextDecoder().decode(open) !== 'not packed') bad.push('gzip');
    await fails('gzip of another size', () => assets.loadGzip(blob(packed), { size: 300001 }), /unpacks to 300000 bytes instead of 300001/, 'blob');
    await fails('height tile with the wrong size', () => assets.loadHeightLevel(device, { size: 1024, tile: 1024, min: 0, max: 1, tiles: [{ tx: 0, ty: 0, file: 'height_L0_0_0.bin', bytes: 1 }] }, undefined, { base: D }), /is damaged/, 'height_L0_0_0.bin');
    await fails('one height tile missing', () => assets.loadHeightLevel(device, { ...l0, tiles: l0.tiles.map((t, i) => (i === 9 ? { ...t, file: 'gone.bin' } : t)) }, undefined, { base: D }), /HTTP 404/, 'gone.bin');
    await fails('manifest without a tile', () => assets.loadHeightLevel(device, { ...l0, tiles: l0.tiles.slice(1) }, undefined, { base: D }), /lists 15 tiles, a complete 4 x 4 grid has 16/);
    await fails('one colour tile missing', () => assets.loadColorLevel(device, { ...color, tiles: color.tiles.map((t, i) => (i === 30 ? { ...t, file: 'gone.webp' } : t)) }, { base: D }), /HTTP 404/, 'gone.webp');
    await fails('colour tile with the wrong size', () => assets.loadColorLevel(device, { size: 4096, tile: 2048, tiles: four(['color_L0_0_0.webp', 'color_L0_1_0.webp', 'exact_rgb.webp', 'color_L0_1_1.webp']) }, { base: D }), /256 x 256 pixels instead of 2048 x 2048/, 'exact_rgb.webp');
    await fails('layer with the wrong size', () => assets.loadLayerArray(device, ['mat_dh_0.png', 'exact_rgba.png'], { kind: 'detail-height', base: D }), /256 x 256 pixels instead of 2048/, 'exact_rgba.png');
    const stop = new AbortController();
    setTimeout(() => stop.abort(), 150);
    await fails('aborted by the caller', () => assets.loadColorLevel(device, color, { base: D, signal: stop.signal }), /abort/i, undefined, 900);
    // The pool and the memory budget must still work after all that.
    const t = await assets.loadLayerArray(device, ['mat_dh_0.png'], { kind: 'detail-height', base: D });
    if (t.depthOrArrayLayers !== 1 || assets.temporaryMemory.used !== 0) bad.push(`afterwards: ${assets.temporaryMemory.used} bytes still reserved`);
    return { ok: !bad.length && !errors.length, expectErrors: true, bad, errors, out };
  },

  async progress(): Promise<TestResult> {
    const bad: string[] = [], p = new assets.AssetProgress();
    const a = p.task('a', 3e6), b = p.task('b', 1e6);
    if (p.fraction !== 0 || p.totalBytes !== 4e6) bad.push('start');
    a(1.5e6, 3e6);
    if (Math.abs(p.fraction - 0.375) > 1e-9) bad.push(`share ${p.fraction}`);
    a(0, 3e6); // a repeated download must not move the bar back
    if (Math.abs(p.fraction - 0.375) > 1e-9) bad.push('went back');
    const c = p.task('late', 4e6);
    if (p.fraction < 0.375) bad.push('a late job moved it back');
    const shown: number[] = [];
    for (let i = 0; i < 30; i++) shown.push(p.tick(1 / 60));
    a(1, 1); b(1, 1); c(1, 1);
    for (let i = 0; i < 90; i++) shown.push(p.tick(1 / 60));
    if (shown.some((v, i) => i && v < shown[i - 1]) || shown.at(-1) !== 1 || shown[29] > 0.376) bad.push('display');
    const jump = Math.max(...shown.map((v, i) => (i ? v - shown[i - 1] : 0)));
    if (jump > 0.1) bad.push(`jump of ${jump}`);
    await p.watch('x', 1, async () => { throw new assets.AssetError('/x.bin', 'Broken'); }).catch(() => {});
    if (p.errors[0]?.url !== '/x.bin') bad.push('errors');
    return { ok: !bad.length, bad, largestStep: +jump.toFixed(3), pending: p.pending.map((t) => t.name) };
  },

  /** All loaders at the same time, the way the game starts. */
  async everything(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice(), memory = trackMemory(device);
    const [m, h, far] = await Promise.all([assets.loadJSON<any>('test.json', { base: D }), assets.loadJSON<any>('heights.json'), assets.loadJSON<any>('far.json')]);
    const progress = new assets.AssetProgress();
    const bytes = (l: assets.TileLevel) => l.tiles.reduce((s, t) => s + t.bytes, 0);
    const meter = new StallMeter(), t0 = performance.now(), done: Record<string, number> = {};
    if (!p.has('quiet')) meter.start();
    const go = <T>(name: string, size: number, f: (r: assets.ProgressFn) => Promise<T>) => progress.watch(name, size, f).then((r) => { done[name] = Math.round(performance.now() - t0); return r; });
    const L = far.levels, { L0, L1 } = h.levels;
    const nested = () => {
      const finer = go('height L0', L0.bytes, (r) => assets.loadHeightLevel(device, L0, r, { half: L1 }));
      return Promise.all([finer, go('height L1', L1.bytes, (r) => assets.loadHeightLevel(device, L1, r, { finer }))]);
    };
    await Promise.all([
      nested(),
      ...['L2', 'L3'].map((l) => go(`height ${l}`, L[l].height.bytes, (r) => assets.loadHeightLevel(device, L[l].height, r))),
      go('color L0', bytes(m.color.L0), (onProgress) => assets.loadColorLevel(device, m.color.L0, { base: D, onProgress })),
      // L1 is not there yet, a second 8192² level stands in for it.
      ...['L2', 'L2', 'L3'].map((l, i) => go(`color ${['L1', 'L2', 'L3'][i]}`, L[l].color.bytes, (onProgress) => assets.loadColorLevel(device, L[l].color, { onProgress }))),
      go('surface L0', bytes(m.surf.L0), (r) => assets.loadSurfaceLevel(device, m.surf.L0, r, { base: D })),
      go('normals', 6e7, (onProgress) => assets.loadLayerArray(device, [0, 1, 2, 3, 0, 1, 2, 3].map((i) => `real_nra_${i}.png`), { kind: 'normal-rough-ao', base: D, onProgress })),
      go('detail', 6e7, (onProgress) => assets.loadLayerArray(device, [0, 1, 2, 3, 0, 1, 2, 3].map((i) => `real_dh_${i}.png`), { kind: 'detail-height', base: D, onProgress })),
    ]);
    await device.queue.onSubmittedWorkDone();
    const ms = Math.round(performance.now() - t0), stall = meter.stop();
    return { ok: !errors.length && progress.fraction > 0.999 && assets.temporaryMemory.used === 0, errors, ms, megabytes: Math.round(progress.totalBytes / 1e6), stall, done, residentMB: Math.round(memory.live / 1e6), reservedPeakMB: Math.round(assets.temporaryMemory.peak / 1e6) };
  },
};
