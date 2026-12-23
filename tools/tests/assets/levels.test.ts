/** The world raster loaders against independent references. */
import * as assets from '../../../src/engine/assets';
import { classIn } from '../../../src/engine/assets/decode';
import { loadStrips } from '../../../src/engine/assets/finer';
import { buildPyramid } from '../../../src/sim/world';
import { compare, psnrOf } from './measure';
import { errors, makeDevice, readTexture, StallMeter, type TestResult, trackMemory } from './harness';

type Tile = assets.TileRef & { sum?: number; wsum?: number };
type Level = Omit<assets.HeightLevelInfo, 'tiles'> & { tiles: Tile[] };

/** Is a part of this tile made from the finer level? Its checksum is about the file alone. */
const mixed = ({ inner, tile }: Level, { tx, ty }: Tile) => !!inner && [[tx, inner.x], [ty, inner.y]].every(([t, a]) => (t + 1) * tile > a && t * tile < a + inner.size);

/** Test tiles by default, `src=real` for the project's own files in public/world. */
async function manifest(kind: 'height' | 'surf' | 'color', p: URLSearchParams): Promise<{ level: Level; base: string }> {
  const real = p.get('src') === 'real', name = p.get('level') ?? 'L0';
  if (!real) return { level: (await assets.loadJSON<any>('test.json', { base: '/testdata/' }))[kind][name], base: '/testdata/' };
  // The same places where src/engine/world.ts looks.
  for (const file of ['heights.json', 'imagery.json', 'far.json']) {
    const entry = (await assets.loadJSON<any>(file).catch(() => null))?.levels?.[name];
    const level = entry?.[kind] ?? (kind === 'height' && entry?.tiles ? entry : undefined);
    if (level) return { level, base: '/world/' };
  }
  throw new Error(`no manifest in public/world has ${kind} ${name}`);
}

export const tests = {
  async height(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const { level, base } = await manifest('height', p);
    const memory = trackMemory(device);
    if (p.has('warm') && !level.inner) await assets.loadHeightLevel(device, level, undefined, { base }).then((h) => { h.texture.destroy(); h.minmax.destroy(); });
    const seen: number[] = [];
    const meter = new StallMeter().start();
    const finer = level.inner && assets.loadHeightLevel(device, (await assets.loadJSON<any>('heights.json')).levels.L0, undefined, { half: level });
    await finer;
    const t0 = performance.now();
    const h = await assets.loadHeightLevel(device, level, (a, b) => seen.push(a / b), { base, finer });
    const ms = performance.now() - t0;
    await device.queue.onSubmittedWorkDone();
    const gpuDone = performance.now() - t0;
    const stall = meter.stop();
    const n = h.size, T = level.tile, bad: string[] = [];
    if (p.has('fast')) return { ok: !errors.length, errors, ms: Math.round(ms), gpuDone: Math.round(gpuDone), stall, gpuMB: Math.round(memory.live / 1e6) };

    // 1. CPU samples against the checksums that the Python producer wrote into the manifest.
    for (const t of level.tiles) {
      if (mixed(level, t)) continue;
      let sum = 0, wsum = 0;
      for (let y = 0, k = 0; y < T; y++) for (let x = 0, i = (t.ty * T + y) * n + t.tx * T; x < T; x++, i++, k++) {
        sum = (sum + h.cpu[i]) >>> 0;
        wsum = (wsum + Math.imul(h.cpu[i], (k % 65521) + 1)) >>> 0;
      }
      if (sum !== t.sum || wsum !== t.wsum) bad.push(`checksum of ${t.file}`);
    }
    // 2. Every GPU mip against the mean computed here from the mip above it.
    const mipErrors: number[] = [];
    let above: Uint16Array = new Uint16Array(0);
    for (let mip = 0; mip < h.texture.mipLevelCount; mip++) {
      const w = n >> mip, got = new Uint16Array((await readTexture(device, h.texture, 2, { mip })).buffer);
      let worst = 0;
      for (let y = 0, i = 0; y < w; y++) for (let x = 0; x < w; x++, i++) {
        const want = mip ? (above[2 * y * 2 * w + 2 * x] + above[2 * y * 2 * w + 2 * x + 1] + above[(2 * y + 1) * 2 * w + 2 * x] + above[(2 * y + 1) * 2 * w + 2 * x + 1]) / 4 : h.cpu[i];
        const d = Math.abs(got[i] - want);
        if (d > worst) worst = d;
      }
      mipErrors.push(worst);
      above = got;
    }
    if (mipErrors[0] !== 0 || mipErrors.some((e) => e > 0.51)) bad.push('mips');
    // 3. Bounds: blocks with their ring, then every further level.
    const boundErrors: number[] = [];
    let lower: Uint16Array = new Uint16Array(0);
    for (let mip = 0; mip < h.minmax.mipLevelCount; mip++) {
      const w = h.minmax.width >> mip, got = new Uint16Array((await readTexture(device, h.minmax, 4, { mip })).buffer);
      let wrong = 0;
      for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) {
        let lo = 65535, hi = 0;
        if (!mip) {
          for (let b = Math.max(0, y * 16 - 1); b <= Math.min(n - 1, y * 16 + 16); b++) for (let a = Math.max(0, x * 16 - 1); a <= Math.min(n - 1, x * 16 + 16); a++) { const v = h.cpu[b * n + a]; if (v < lo) lo = v; if (v > hi) hi = v; }
        } else for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const k = ((2 * y + b) * 2 * w + 2 * x + a) * 2; lo = Math.min(lo, lower[k]); hi = Math.max(hi, lower[k + 1]); }
        if (got[(y * w + x) * 2] !== lo || got[(y * w + x) * 2 + 1] !== hi) wrong++;
      }
      boundErrors.push(wrong);
      lower = got;
    }
    if (boundErrors.some(Boolean)) bad.push('bounds');
    // 4. Peaks against the function of the simulation that they replace.
    const t1 = performance.now(), own = buildPyramid({ data: h.cpu, width: n, height: n }), simMs = Math.round(performance.now() - t1);
    if (String(own.widths) !== String(h.peaks.widths) || String(own.heights) !== String(h.peaks.heights) || own.mips.some((m, i) => m.length !== h.peaks.mips[i].length || m.some((v, k) => v !== h.peaks.mips[i][k]))) bad.push('peaks');
    if (seen.some((v, i) => i && v < seen[i - 1]) || seen.at(-1) !== 1) bad.push('progress');
    return { ok: !bad.length && !errors.length, bad, errors, ms: Math.round(ms), gpuDone: Math.round(gpuDone), stall, gpuMB: Math.round(memory.live / 1e6), megabytesLoaded: +(level.tiles.reduce((s, t) => s + t.bytes, 0) / 1e6).toFixed(1), largestMipError: mipErrors, wrongBounds: boundErrors, peaks: { sizes: h.peaks.widths.join(' '), simulationWouldTakeMs: simMs }, topMip: h.min + (above[0] / 65535) * (h.max - h.min) };
  },

  async surface(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const { level, base } = await manifest('surf', p);
    const meter = new StallMeter().start(), t0 = performance.now();
    const finer = level.inner && assets.loadSurfaceLevel(device, (await assets.loadJSON<any>('imagery.json')).levels.L0.surf, undefined, { half: true });
    const s = await assets.loadSurfaceLevel(device, level, undefined, { base, finer });
    await device.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0, stall = meter.stop();
    const got = await readTexture(device, s.texture, 1);
    let wrong = 0;
    for (let i = 0; i < got.length; i++) if (got[i] !== s.cpu[i]) wrong++;
    const T = level.tile, badSums = level.tiles.filter((t) => {
      if (t.sum === undefined || mixed(level, t)) return false;
      let sum = 0;
      for (let y = 0; y < T; y++) for (let x = 0, i = (t.ty * T + y) * s.size + t.tx * T; x < T; x++, i++) sum += classIn(s.cpu, i);
      return sum % 4294967296 !== t.sum;
    }).length;
    return { ok: !wrong && !badSums && !errors.length, errors, ms: Math.round(ms), stall, wrong, badSums };
  },

  /** Time, stalls and memory of a colour level. Then quality against an uncompressed reference of the whole level. */
  async color(p: URLSearchParams): Promise<TestResult> {
    const device = await makeDevice();
    const { level, base } = await manifest('color', p);
    const memory = trackMemory(device);
    // slow=ms stretches every GPU wait, so that the memory sampler sees each phase.
    if (p.has('slow')) { const q = device.queue, done = q.onSubmittedWorkDone.bind(q); q.onSubmittedWorkDone = async () => { await done(); await new Promise((r) => setTimeout(r, +p.get('slow')!)); }; }
    if (p.has('idle')) await new Promise((r) => setTimeout(r, +p.get('idle')!));
    if (p.has('warm')) await assets.loadColorLevel(device, level, { base }).then((t) => t.destroy());
    const seen: number[] = [];
    memory.reset();
    // The meter's own garbage adds more than 200 MB to the renderer. Leave it out (quiet=1) when measuring memory.
    const meter = new StallMeter(), t0 = performance.now();
    if (!p.has('quiet')) meter.start();
    const tex = await assets.loadColorLevel(device, level, { base, onProgress: (a, b) => seen.push(a / b) });
    const ms = Math.round(performance.now() - t0), stall = meter.stop();
    const resident = memory.live, head = { ms, stall, residentMB: Math.round(resident / 1e6), peakTemporaryMB: Math.round((memory.peak - resident) / 1e6), left: memory.left().slice(0, 4), megabytesLoaded: +(level.tiles.reduce((s, t) => s + (t.small ?? t).bytes, 0) / 1e6).toFixed(1) };
    if (p.has('fast')) return { ok: !errors.length, errors, ...head };

    // Tiles that began at half the resolution, completed as the game does it.
    const later = assets.laterTiles(level, tex, base);
    if (later.length) {
      const encoder = await assets.GradualEncoder.create(device, later[0].options);
      for (const t of later) {
        const done = encoder.add(await loadStrips(t.url, t.options.size), t.texture, t.to);
        await Promise.all([encoder.finish(), done]);
      }
      encoder.destroy();
    }

    const n = level.size, T = level.tile;
    const ref = device.createTexture({ label: 'reference', format: 'rgba8unorm-srgb', size: [n, n], mipLevelCount: tex.mipLevelCount, usage: 0x1f & ~8 });
    let mse = 0, worstTile = 1e9;
    for (const t of level.tiles) {
      const b = await createImageBitmap(await (await fetch(base + t.file)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      device.queue.copyExternalImageToTexture({ source: b }, { texture: ref, origin: [t.tx * T, t.ty * T] }, [T, T]);
      b.close();
      const at: [number, number] = [t.tx * T, t.ty * T];
      const view = (x: GPUTexture) => x.createView({ baseMipLevel: 0, mipLevelCount: 1 });
      const r = await compare(device, view(ref), view(tex), [T, T], at, at, [true, true]);
      mse += r.mse / level.tiles.length;
      worstTile = Math.min(worstTile, r.psnr);
    }
    await assets.generateMips(device, ref);
    const problems: string[] = [];
    // Mips as a whole, and separately only the texels around tile borders.
    const mips: Record<string, unknown> = {};
    for (let mip = 1; mip < tex.mipLevelCount; mip++) {
      const w = n >> mip, v = (x: GPUTexture) => x.createView({ baseMipLevel: mip, mipLevelCount: 1 });
      const all = await compare(device, v(ref), v(tex), [w, w], [0, 0], [0, 0], [true, true]);
      const step = T >> mip;
      /** Error in bands of 4 texels along lines that lie `shift` texels away from every tile border. */
      const along = async (shift: number) => {
        let sum = 0, count = 0;
        for (let b = step + shift; b < w; b += step) for (const [o, s] of [[[b - 2, 0], [4, w]], [[0, b - 2], [w, 4]]] as [[number, number], [number, number]][]) { sum += (await compare(device, v(ref), v(tex), s, o, o, [true, true])).mse; count++; }
        return psnrOf(sum / count);
      };
      mips[mip] = { psnr: all.psnr };
      if (step >= 32 && n > T) {
        // The same bands at four other places say how much such a number varies with the picture. For information only: on
        // L3 the border runs through the highest Alps and is a little worse for that reason. The proof is the test `seams`.
        const at = await along(0), others = [await along(-step / 4), await along(step / 4), await along(-step / 2 + 4), await along(-8)];
        mips[mip] = { psnr: all.psnr, atBorders: at, elsewhere: `${Math.min(...others)}..${Math.max(...others)}` };
      }
    }
    if (seen.some((v, i) => i && v < seen[i - 1]) || Math.abs(seen.at(-1)! - 1) > 1e-9) problems.push('progress');
    return { ok: !errors.length && !problems.length && psnrOf(mse) >= 42, problems, errors, ...head, psnr: psnrOf(mse), worstTile, mips };
  },

  /** The same picture as 1, 4 and 16 tiles has to give the same texels in every mip. Then there cannot be a seam. */
  async seams(): Promise<TestResult> {
    const device = await makeDevice(), base = '/testdata/', out: Record<string, unknown> = {};
    const load = (tile: number) => assets.loadColorLevel(device, { size: 4096, tile, tiles: Array.from({ length: (4096 / tile) ** 2 }, (_, i) => { const n = 4096 / tile, tx = i % n, ty = (i / n) | 0; return { tx, ty, file: `seam_${tile}_${tx}_${ty}.png`, bytes: 1 }; }) }, { base });
    const whole = await load(4096);
    let ok = true;
    for (const tile of [2048, 1024]) {
      const cut = await load(tile), different: number[] = [];
      for (let mip = 0; mip < whole.mipLevelCount; mip++) {
        const w = 4096 >> mip, v = (t: GPUTexture) => t.createView({ baseMipLevel: mip, mipLevelCount: 1 });
        different.push((await compare(device, v(whole), v(cut), [w, w], [0, 0], [0, 0], [true, true])).maxDiff);
      }
      out[`${tile} px tiles, largest difference per mip`] = different.map((d) => +d.toFixed(3));
      if (different.some((d) => d > 0)) ok = false;
      cut.destroy();
    }
    return { ok: ok && !errors.length, errors, out };
  },
};
