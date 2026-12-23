import type { Engine, FrameInfo, Module, Shared } from '../../engine/engine';
import { Kernel } from './kernel';

// Sizes. The WGSL constants with the same meaning are in atmosphere.wgsl and common.wgsl.
const NX = 384, NZ = 48; // light volume
const GAP_RUN = 32; // cells per group of the distance passes, RUN in volume.wgsl
const MAP = 768; // warped 2D maps
const SHADOW = 1024;
const AIR = [160, 100, 72] as const;
const SKYVIEW = [160, 160] as const;
const MULTI = [1024, 38] as const;
/** Linear sRGB illuminance of the sun outside the atmosphere in klux: solar spectrum ASTM G-173, CIE 1931 observer. */
const TRUE_SUN = [144.8, 129.4, 127.2] as const;
/**
 * The clouds' light volume is rebuilt in these steps, each in as many parts as make them cost about the same: 0.2, 1.1, 1.5, 0.7 and 1.3 ms
 * on an M1. Every frame does one part. With more than 30 frames per second there are more and smaller parts, so a round takes 0.7 s anyway.
 */
const BUILD = { env: 1, shape: 6, occupy: 1, gap: 1, light: 12 };
type Step = keyof typeof BUILD;
const steps = (finer: number) =>
  (Object.keys(BUILD) as Step[]).flatMap((name) => {
    const parts = BUILD[name] > 1 ? BUILD[name] * finer : 1;
    return Array.from({ length: parts }, (_, part) => ({ name, part, parts }));
  });
type Part = ReturnType<typeof steps>[number];
/** The cloud shadow map (with 30 frames per second) and the sky view follow over this many frames, the tables behind them over TABLE_FRAMES when the haze has changed. */
const SHADOW_FRAMES = 32, VIEW_FRAMES = 4, TABLE_FRAMES = 8;
const U_BYTES = 16 * 9;
/** Lowest value (1st percentile) and width (to the 99th) of the raw noise channels, measured with tools/tests/sky/noise.mjs. */
const NOISE_RANGE = { SG: 0.443, WG: 0.502, SB: 0.439, WB: 0.506, SA: 0.318, WA: 0.666, DR: 0.443, VR: 0.475, DG: 0.408, VG: 0.517, DB: 0.463, VB: 0.462 };

export default function createSky(): Module & { readonly debug: Record<string, unknown>; readonly skip: Set<string> } {
  const skip = new Set<string>();
  let k: Record<'trans' | 'multi' | 'skyview' | 'feat' | 'env' | 'shape' | 'mips' | 'occupy' | 'gap' | 'light' | 'shadow' | 'air' | 'dirs' | 'sum' | 'trace' | 'composite' | 'camera' | 'tiles' | 'shadowMean' | 'shapeNoise' | 'detailNoise' | 'noiseMip' | 'cirrus' | 'cirrusMip', Kernel>;
  let uniform: GPUBuffer;
  const u = new Float32Array(U_BYTES / 4);
  const ui = new Uint32Array(u.buffer);

  // Resources that live as long as the module.
  let trans: GPUTexture, multi: GPUTexture, skyview: GPUTexture, air: GPUTexture, skyFix: GPUTexture, shadow: GPUTexture, shadowMean: GPUTexture, cirrus: GPUTexture;
  let shapeNoise: GPUTexture, detailNoise: GPUTexture, feat: GPUTexture, meanVol: GPUTexture;
  let gap: GPUTexture[], volA: GPUTexture[], volB: GPUTexture[], env: GPUTexture[];
  let sh: GPUBuffer, rays: GPUBuffer, camBuf: GPUBuffer, numbers: GPUBuffer[];
  let tile: GPUSampler;
  let g: Record<string, GPUBindGroup> = {};
  let cloudGroup: GPUBindGroup[] = [];
  const reads: { buf: GPUBuffer; busy: boolean }[] = [];

  // Resources that depend on the resolution.
  let traceColor: GPUTexture, traceDist: GPUTexture, tiles: GPUTexture[] = [], hist: { color: GPUTexture; dist: GPUTexture }[] = [];

  let front = 0; // light volume in use
  let round: Part[] = [];
  let phase = -1; // its next part, -1 = everything must be built at once
  let finer = 1; // how many times as many parts as at 30 frames per second
  let haze = -1;
  let table = TABLE_FRAMES; // part of the haze tables that comes next
  let elevation = 9; // of the sun in the sky view
  let heights: GPUTexture[] = [];
  let shadowKey: unknown[] = [];
  let buildY = [0, 1, 2, 3, 0, 1];
  let sunKey = '';
  let drift = [0, 0]; // of the air in the last frame
  let inCloud = 0;
  let block = 3, inside = false, sinceCut = 0;
  let drawn: [number, number] = [1, 1]; // render size of the last frame
  const readY = [[0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 0, 1]];

  const view = (t: GPUTexture, mip?: number) => (mip === undefined ? t.createView() : t.createView({ baseMipLevel: mip, mipLevelCount: 1 }));

  const run = (name: keyof typeof k, ...args: Parameters<Kernel['run']>) => {
    if (!skip.has(name)) k[name].run(...args);
  };

  /** Altitude range and slice layout of the light volume for the weather of this moment. */
  const layout = (w: FrameInfo['state']['weather']) => {
    const tower = w.storm * w.storm * 5200;
    const lo = Math.min(1150, w.cloudBase - 400);
    const a = w.cloudBase - 260 * w.storm - 130;
    const b = Math.max(w.cloudTop, w.cloudBase + 150) + 160;
    return [lo, a, b, b + 120 + tower * 1.15, 7 / NZ, 1 - (3 + Math.round(17 * Math.min(1, tower / 2500))) / NZ];
  };

  const makeStatic = async (eng: Engine) => {
    const d = eng.device;
    const t3 = (label: string, size: [number, number, number], format: GPUTextureFormat, mips = 1) =>
      eng.texture(`sky ${label}`, size, format, 0, { dimension: '3d', mipLevelCount: mips });
    trans = eng.texture('sky transmittance', [256, 64], 'rgba16float');
    multi = eng.texture('sky multiple scattering', [MULTI[0], MULTI[1]], 'rgba16float');
    skyview = eng.texture('sky view', [SKYVIEW[0], SKYVIEW[1] * 2], 'rgba16float');
    air = t3('air', [AIR[0], AIR[1], AIR[2] * 3], 'rgba16float');
    skyFix = eng.texture('sky fix', [AIR[0], AIR[1]], 'rgba16float');
    shadow = eng.texture('sky cloud shadow', [SHADOW, SHADOW], 'rgba16float');
    shadowMean = eng.texture('sky cloud shadow mean', [SHADOW / 8, SHADOW / 8], 'rgba16float');
    cirrus = eng.texture('sky cirrus', [1024, 1024], 'rgba8unorm', 0, { mipLevelCount: 8 });
    shapeNoise = t3('shape noise', [128, 128, 128], 'rgba8unorm', 7);
    detailNoise = t3('detail noise', [128, 128, 128], 'rgba8unorm', 7);
    feat = eng.texture('sky terrain features', [MAP, MAP], 'rgba16float');
    env = [0, 1].map((i) => eng.texture(`sky environment ${i}`, [MAP, MAP], 'rgba16float'));
    meanVol = t3('mean extinction', [NX, NX, NZ], 'rg8unorm', 4);
    gap = [0, 1].map((i) => t3(`gap ${i}`, [NX / 2, NX / 2, NZ / 2], 'r32float'));
    volA = [0, 1].map((i) => t3(`light a${i}`, [NX, NX, NZ], 'rgba8unorm'));
    volB = [0, 1].map((i) => t3(`light b${i}`, [NX, NX, NZ], 'rgba8unorm'));
    tile = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });
    sh = eng.buffer('sky irradiance', 144, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    rays = eng.buffer('sky probe rays', 256 * 32, GPUBufferUsage.STORAGE);
    numbers = Array.from({ length: 16 }, (_, i) => eng.buffer(`sky number ${i}`, new Uint32Array([i, 0, 0, 0]), GPUBufferUsage.UNIFORM));
    camBuf = eng.buffer('sky camera probe', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    for (let i = 0; i < 3; i++) reads.push({ buf: d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), busy: false });
    uniform = eng.buffer('sky uniform', U_BYTES, GPUBufferUsage.UNIFORM);
    await loadPhase(eng, multi);
  };

  /** Lorenz-Mie phase functions go below the multiple scattering table, each row three texels high. */
  const loadPhase = async (eng: Engine, target: GPUTexture) => {
    const res = await fetch('/sky/phase.bin');
    if (!res.ok) throw new Error('public/sky/phase.bin is missing (tools/tests/sky/mie.py makes it)');
    const data = await res.arrayBuffer();
    for (let row = 0; row < 2; row++)
      for (let y = 0; y < 3; y++)
        eng.queue.writeTexture({ texture: target, origin: [0, 32 + row * 3 + y] }, new Uint8Array(data, row * 1024 * 8, 1024 * 8), { bytesPerRow: 1024 * 8 }, [1024, 1]);
  };

  /** Large jobs go to the GPU one by one: a submission that keeps it too long costs the page its device. */
  const alone = (eng: Engine, label: string, work: (pass: GPUComputePassEncoder) => void) => {
    const enc = eng.device.createCommandEncoder({ label });
    const pass = enc.beginComputePass({ label });
    work(pass);
    pass.end();
    eng.queue.submit([enc.finish()]);
  };

  /** Tiling noise and its mips, once. */
  const bakeNoise = (eng: Engine) => {
    const { noiseMip: km, cirrus: kc, cirrusMip: kcm } = k;
    for (const [bake, t] of [[k.shapeNoise, shapeNoise], [k.detailNoise, detailNoise]] as const) {
      for (const part of numbers) alone(eng, 'sky noise', (pass) => bake.run(pass, [128, 128, 8], bake.group({ dst: view(t, 0), part }), undefined, [4, 4, 4]));
      alone(eng, 'sky noise mips', (pass) => {
        for (let m = 1; m < 7; m++) km.run(pass, [128 >> m, 128 >> m, 128 >> m], km.group({ src: view(t, m - 1), dst: view(t, m) }), undefined, [4, 4, 4]);
      });
    }
    alone(eng, 'sky cirrus', (pass) => {
      kc.run(pass, [1024, 1024], kc.group({ dst: view(cirrus, 0) }));
      for (let m = 1; m < 8; m++) kcm.run(pass, [1024 >> m, 1024 >> m], kcm.group({ src: view(cirrus, m - 1), dst: view(cirrus, m) }));
    });
  };

  const makeGroups = () => {
    const base = { skyU: uniform };
    g = {
      trans: k.trans.group({ ...base, outTex: view(trans) }),
      multi: k.multi.group({ ...base, outTex: view(multi), transTex: view(trans) }),
      skyview: k.skyview.group({ ...base, outTex: view(skyview), transTex: view(trans), multiTex: view(multi) }),
      feat: k.feat.group({ ...base, outTex: view(feat) }),
      shape: k.shape.group({ ...base, outTex: view(meanVol, 0) }),
      occupy: k.occupy.group({ ...base, volTex: view(meanVol, 0), outTex: view(gap[0]) }),
      shadow: k.shadow.group({ ...base, outTex: view(shadow) }),
      shadowMean: k.shadowMean.group({ ...base, srcTex: view(shadow), outTex: view(shadowMean) }),
      dirs: k.dirs.group({ ...base, rays }),
      sum: k.sum.group({ ...base, rays, sh, skyTex: view(skyview), transTex: view(trans) }),
      camera: k.camera.group({ ...base, result: camBuf }),
    };
    for (let i = 0; i < 2; i++) {
      g[`env${i}`] = k.env.group({ ...base, featTex: view(feat), outTex: view(env[i]) });
      g[`light${i}`] = k.light.group({ ...base, volTex: view(meanVol), gapTex: view(gap[1]), outA: view(volA[i]), outB: view(volB[i]) });
      g[`mips${i + 1}`] = k.mips.group({ ...base, srcTex: view(meanVol, i), dstTex: view(meanVol, i + 1) });
    }
    for (let i = 0; i < 3; i++) g[`gap${i}`] = k.gap.group({ ...base, inTex: view(gap[i % 2]), outTex: view(gap[1 - (i % 2)]), axis: numbers[i] });
    g.mips3 = k.mips.group({ ...base, srcTex: view(meanVol, 2), dstTex: view(meanVol, 3) });
    const noise = { shapeTex: view(shapeNoise), detailTex: view(detailNoise), sTile: tile };
    cloudGroup = [0, 1].map((i) => k.trace.group({ ...noise, envTex: view(env[i]), lightA: view(volA[i]), lightB: view(volB[i]) }, 3));
    g.build0 = k.shape.group({ ...noise, envTex: view(env[0]) }, 3);
    g.build1 = k.shape.group({ ...noise, envTex: view(env[1]) }, 3);
  };

  /** One part in the making of the clouds' light volume, see BUILD. The uniform tells which rows. */
  const build = (pass: GPUComputePassEncoder, { name, parts }: Part, back: number) => {
    const rows = 1 / parts;
    const wg = [4, 4, 4], half = [NX / 2, NX / 2, NZ / 2];
    if (name === 'env') run('env', pass, [MAP, MAP * rows], g[`env${back}`]);
    if (name === 'shape') run('shape', pass, [NX, NX * rows, NZ], g.shape, g[`build${back}`], wg);
    if (name === 'occupy') run('occupy', pass, half, g.occupy, undefined, wg);
    if (name === 'gap') {
      for (let i = 0; i < 3; i++) run('gap', pass, i < 2 ? half : [half[2], half[0], half[1]], g[`gap${i}`], undefined, [GAP_RUN, 1, 1]);
      for (let m = 1; m < 4; m++) run('mips', pass, [NX >> m, NX >> m, NZ >> m], g[`mips${m}`], undefined, wg);
    }
    if (name === 'light') run('light', pass, [NX, NX * rows, NZ], g[`light${back}`], undefined, wg);
  };

  /** Ridge shadows and the distances of the picture come from the lighting module, which may replace its textures. */
  const airGroup = (eng: Engine) => {
    const s: Shared = eng.shared;
    const key = [s.terrainShadowL1, s.terrainShadowL2, eng.targets.farthest];
    if (g.air && key.every((v, i) => v === shadowKey[i])) return g.air;
    shadowKey = key;
    return (g.air = k.air.group({ skyU: uniform, outTex: view(air), outSky: view(skyFix), transTex: view(trans), multiTex: view(multi), cloudTex: view(shadow), cloudMeanTex: view(shadowMean), shadowL1: s.terrainShadowL1, shadowL2: s.terrainShadowL2, featTex: view(feat), sh, farTex: view(eng.targets.farthest) }));
  };

  const writeUniform = (eng: Engine, f: FrameInfo) => {
    // One ray per 3x3 pixels, a different one each frame. Inside a cloud one per 4x4: fog and speed hide the difference.
    // Right after a cut there is no history yet: one per 2x2 for a few frames.
    if (inside ? inCloud < 0.08 : inCloud > 0.3) inside = !inside;
    sinceCut = f.cut ? 0 : sinceCut + 1;
    block = sinceCut < 4 ? 2 : inside ? 4 : 3;
    const [tw, th] = [Math.ceil(eng.renderSize[0] / block), Math.ceil(eng.renderSize[1] / block)];
    // Steps of 4 in 9 and 7 in 16 visit every pixel of the block and keep neighbours in time far apart.
    const n = block * block, i = (f.index * (block === 4 ? 7 : block === 3 ? 4 : 1)) % n;
    const order = [i % block, Math.floor(i / block)];
    const r = readY[front], b = buildY;
    const scale = TRUE_SUN.map((v, i) => v / eng.sunIlluminance[i]);
    u.set([...scale, block, tw, th, order[0], order[1], r[0], r[1], r[2], r[3], r[4], r[5], ...drawn, b[0], b[1], b[2], b[3], b[4], b[5], 0, 0], 0);
    eng.skyParams.set([...scale, 0], 0);
    drawn = eng.renderSize;
  };

  return {
    name: 'sky',
    /** The first frame builds everything at once. */
    get pending() { return phase < 0 ? 1 : 0; },
    /** Passes the test bench switches off to measure them. */
    skip,
    /** For the test bench. */
    get debug() { return { shapeNoise, detailNoise, env, feat, volA, volB, meanVol, gap, shadow, trans, multi, skyview, air, skyFix, traceColor, traceDist, hist, sh, cirrus, camBuf, front, inCloud, block, uniform, cloudGroup: cloudGroup[front], cloudLayout: k.trace.layouts[1] }; },

    async pipelines(eng) {
      const NV = { NX, NZ, NO_LIGHT_VOLUME: true };
      const vol = 'render/sky/volume.wgsl', luts = 'render/sky/luts.wgsl';
      const make = async <T extends Record<string, Promise<Kernel>>>(o: T) =>
        Object.fromEntries(await Promise.all(Object.entries(o).map(async ([n, p]) => [n, await p]))) as { [K in keyof T]: Kernel };
      k = await make({
        trans: Kernel.create(eng, luts, { TRANSMITTANCE: true }), multi: Kernel.create(eng, luts, { MULTI: true }), skyview: Kernel.create(eng, luts, { SKYVIEW: true }),
        feat: Kernel.create(eng, 'render/sky/terrain_features.wgsl'), env: Kernel.create(eng, 'render/sky/env_map.wgsl'),
        shape: Kernel.create(eng, vol, { ...NV, SHAPE: true }), mips: Kernel.create(eng, vol, { ...NV, MIPS: true }), occupy: Kernel.create(eng, vol, { ...NV, OCCUPY: true }),
        gap: Kernel.create(eng, vol, { ...NV, GAP: true }),
        light: Kernel.create(eng, vol, { ...NV, LIGHT: true }), shadow: Kernel.create(eng, 'render/sky/cloud_shadow.wgsl'), shadowMean: Kernel.create(eng, 'render/sky/cloud_shadow.wgsl', { MEAN: true }), air: Kernel.create(eng, 'render/sky/air.wgsl', {}, ['shadowL1', 'shadowL2', 'farTex']),
        dirs: Kernel.create(eng, 'render/sky/probe.wgsl', { DIRS: true }), sum: Kernel.create(eng, 'render/sky/probe.wgsl', { SUM: true }),
        trace: Kernel.create(eng, 'render/sky/trace.wgsl'), tiles: Kernel.create(eng, 'render/sky/tiles.wgsl'), composite: Kernel.create(eng, 'render/sky/composite.wgsl'), camera: Kernel.create(eng, 'render/sky/camera_probe.wgsl'),
        shapeNoise: Kernel.create(eng, 'render/sky/noise3d.wgsl', { SHAPE: true, ...NOISE_RANGE }), detailNoise: Kernel.create(eng, 'render/sky/noise3d.wgsl', { DETAIL: true, ...NOISE_RANGE }), noiseMip: Kernel.create(eng, 'render/sky/noise3d.wgsl', { MIP: true }),
        cirrus: Kernel.create(eng, 'render/sky/cirrus.wgsl'), cirrusMip: Kernel.create(eng, 'render/sky/cirrus.wgsl', { MIP: true }),
      });
    },

    async init(eng, compiled) {
      await Promise.all([makeStatic(eng), compiled]);
      bakeNoise(eng);
      makeGroups();

      eng.setShared('transmittanceLut', view(trans));
      eng.setShared('multiScatterLut', view(multi));
      eng.setShared('skyViewLut', view(skyview));
      eng.setShared('aerialLut', view(air));
      eng.setShared('cloudShadow', view(shadow));
      eng.setShared('skySH', sh);
    },

    resize(eng) {
      for (const t of [traceColor, traceDist, ...tiles, ...hist.flatMap((h) => [h.color, h.dist])]) t?.destroy();
      const { width: w, height: h } = eng.targets.hdr;
      const half: [number, number] = [Math.ceil(w / 2), Math.ceil(h / 2)];
      traceColor = eng.texture('sky trace', half, 'rgba16float');
      traceDist = eng.texture('sky trace distance', half, 'rg16float');
      tiles = [0, 1].map((i) => eng.texture(`sky tiles ${i}`, [Math.ceil(half[0] / 8), Math.ceil(half[1] / 8)], 'rgba32float'));
      hist = [0, 1].map((i) => ({ color: eng.texture(`sky history ${i}`, [w, h], 'rgba16float'), dist: eng.texture(`sky history distance ${i}`, [w, h], 'rg16float') }));
      const t = eng.targets;
      g.trace = k.trace.group({ skyU: uniform, gDepth: view(t.depth), outColor: view(traceColor), outDist: view(traceDist), cirrusTex: view(cirrus), tilesA: view(tiles[0]), tilesB: view(tiles[1]) });
      g.tiles = k.tiles.group({ skyU: uniform, gDepth: view(t.depth), outA: view(tiles[0]), outB: view(tiles[1]) });
      for (let i = 0; i < 2; i++)
        g[`composite${i}`] = k.composite.group({
          skyU: uniform, gDepth: view(t.depth), hdr: view(t.hdr), traceColor: view(traceColor), traceDist: view(traceDist), skyFix: view(skyFix), tilesA: view(tiles[0]),
          histColor: view(hist[1 - i].color), histDist: view(hist[1 - i].dist), outColor: view(hist[i].color), outDist: view(hist[i].dist),
        });
    },

    update(eng, f) {
      f.state.inCloud = inCloud;
      writeUniform(eng, f);
    },

    prepare(eng, f) {
      const w = f.state.weather;
      // New height data: look at the terrain again and rebuild everything that depends on it.
      if (eng.world.height.some((t, i) => t !== heights[i])) {
        heights = [...eng.world.height];
        alone(eng, 'sky terrain features', (pass) => run('feat', pass, [MAP, MAP], g.feat));
        phase = -1;
      }
      // A camera cut or a jump of the sun must not show stale clouds. A new run starts under another piece of sky.
      const key = `${f.state.sunAzimuth.toFixed(2)},${f.state.sunElevation.toFixed(2)},${w.preset}`;
      if ((f.cut && key !== sunKey) || Math.hypot(w.drift[0] - drift[0], w.drift[1] - drift[1]) > 300) phase = -1;
      drift = [w.drift[0], w.drift[1]];
      if (phase < 0) sunKey = key;

      const back = 1 - front;
      const full = phase < 0;
      const step = full ? 0 : phase;
      if (step === 0) {
        finer = full || f.dt > 0.021 ? 1 : f.dt > 0.011 ? 2 : 4;
        round = steps(finer);
        buildY = layout(w);
        u.set([w.drift[0], w.drift[1], f.state.time, 0], 24);
        u.set(buildY.slice(0, 4), 16);
        u.set(buildY.slice(4), 20);
      }
      const jump = haze < 0 || Math.abs(haze - w.haze) > 0.05 * haze;
      if (jump) table = TABLE_FRAMES;
      if (jump || (table === TABLE_FRAMES && Math.abs(haze - w.haze) > 0.004 * haze)) {
        haze = w.haze;
        table = 0;
      }
      const allView = full || jump || f.cut || Math.abs(f.state.sunElevation - elevation) > 0.004;
      const turn = f.index % VIEW_FRAMES;
      if (allView || turn === 0) elevation = f.state.sunElevation;
      // Two parts for the transmittance, then six for the multiple scattering.
      const first = jump ? 0 : table < 2 ? table * 32 : (table - 2) * 8;
      const shadowParts = full ? 1 : SHADOW_FRAMES * finer;
      const describe = ({ part, parts }: Part) => {
        ui.set([part, f.index % shadowParts, allView ? 0 : (turn * SKYVIEW[0]) / VIEW_FRAMES, 0, parts, shadowParts, 0, first], 28);
        eng.queue.writeBuffer(uniform, 0, u);
      };
      if (full)
        for (const s of round) {
          describe(s);
          alone(eng, 'sky light volume', (pass) => build(pass, s, back));
        }
      describe(round[step]);

      const pass = f.encoder.beginComputePass({ label: 'sky tables', timestampWrites: eng.profiler.pass('sky tables') });
      if (jump) {
        run('trans', pass, [256, 64], g.trans);
        run('multi', pass, [48, 32], g.multi);
        table = TABLE_FRAMES;
      } else if (table < TABLE_FRAMES) {
        if (table < 2) run('trans', pass, [256, 32], g.trans);
        else run('multi', pass, [8, 32], g.multi);
        table++;
      }
      run('skyview', pass, [allView ? SKYVIEW[0] : SKYVIEW[0] / VIEW_FRAMES, SKYVIEW[1]], g.skyview);

      if (!full && w.cloudCover > 0) build(pass, round[step], back);
      phase = full ? 0 : phase + 1;
      if (full || phase >= round.length) {
        phase = 0;
        front = back;
        readY[front] = buildY;
        if (full) {
          // The uniform of this frame still describes the old volume; write the new layout for the passes below.
          u.set(buildY.slice(0, 4), 8);
          u.set(buildY.slice(4), 12);
          eng.queue.writeBuffer(uniform, 0, u);
        }
      }
      pass.end();

      const p2 = f.encoder.beginComputePass({ label: 'sky light', timestampWrites: eng.profiler.pass('sky light') });
      run('shadow', p2, [SHADOW, SHADOW / shadowParts], g.shadow, cloudGroup[front]);
      run('shadowMean', p2, [SHADOW / 8, SHADOW / (full ? 8 : 64)], g.shadowMean);
      run('dirs', p2, [256], g.dirs, cloudGroup[front], [64]);
      run('sum', p2, [1], g.sum, undefined, [64]);
      run('camera', p2, [1], g.camera, cloudGroup[front], [1]);
      p2.end();
      const r = reads.find((x) => !x.busy);
      if (r) {
        f.encoder.copyBufferToBuffer(camBuf, 0, r.buf, 0, 16);
        r.busy = true;
        // Mapping must wait until this frame has been submitted.
        queueMicrotask(() => void r.buf.mapAsync(GPUMapMode.READ).then(() => {
          inCloud = new Float32Array(r.buf.getMappedRange())[0];
          r.buf.unmap();
        }).catch(() => {}).finally(() => (r.busy = false)));
      }
    },

    shade(eng, f) {
      const a = f.encoder.beginComputePass({ label: 'sky air', timestampWrites: eng.profiler.pass('sky air') });
      run('air', a, AIR, airGroup(eng), cloudGroup[front], [8, 8, AIR[2]]);
      a.end();
      const size = [Math.ceil(eng.renderSize[0] / block), Math.ceil(eng.renderSize[1] / block)];
      const p = f.encoder.beginComputePass({ label: 'clouds', timestampWrites: eng.profiler.pass('clouds') });
      run('tiles', p, [size[0] / 8, size[1] / 8], g.tiles, cloudGroup[front]);
      run('trace', p, size, g.trace, cloudGroup[front]);
      p.end();
      const i = f.index % 2;
      const c = f.encoder.beginComputePass({ label: 'sky composite', timestampWrites: eng.profiler.pass('sky composite') });
      run('composite', c, eng.renderSize, g[`composite${i}`]);
      c.end();
    },
  };
}
