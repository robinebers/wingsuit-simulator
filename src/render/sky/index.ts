import type { Engine, FrameInfo, Module, Shared } from '../../engine/engine';
import { Kernel } from './kernel';

// Sizes. The WGSL constants with the same meaning are in atmosphere.wgsl and common.wgsl.
const NX = 384, NZ = 48; // light volume
const MAP = 768; // warped 2D maps
const SHADOW = 1024;
const AIR = [160, 100, 72] as const;
const SKYVIEW = [160, 160] as const;
const MULTI = [1024, 38] as const;
const MIRROR = 128, MIRROR_MIPS = 7; // octahedral reflection map
/** Linear sRGB illuminance of the sun outside the atmosphere in klux: solar spectrum ASTM G-173, CIE 1931 observer. */
const TRUE_SUN = [144.8, 129.4, 127.2] as const;
/** The clouds' light volume is rebuilt over this many frames. */
const BUILD_FRAMES = 14;
const U_BYTES = 16 * 9;
/** Lowest value (1st percentile) and width (to the 99th) of the raw noise channels, measured with tools/tests/sky/noise.mjs. */
const NOISE_RANGE = { SG: 0.443, WG: 0.502, SB: 0.439, WB: 0.506, SA: 0.318, WA: 0.666, DR: 0.443, VR: 0.475, DG: 0.408, VG: 0.517, DB: 0.463, VB: 0.462 };

export default function createSky(): Module & { readonly debug: Record<string, unknown>; readonly skip: Set<string> } {
  const skip = new Set<string>();
  let k: Record<'trans' | 'multi' | 'skyview' | 'feat' | 'env' | 'shape' | 'mips' | 'occupy' | 'gapX' | 'gapY' | 'gapZ' | 'light' | 'shadow' | 'air' | 'dirs' | 'sum' | 'trace' | 'composite' | 'camera' | 'mirror' | 'tiles' | 'shadowMean' | 'shapeNoise' | 'detailNoise' | 'noiseMip' | 'cirrus' | 'cirrusMip', Kernel>;
  let blur: Kernel[] = [];
  let uniform: GPUBuffer;
  const u = new Float32Array(U_BYTES / 4);
  const ui = new Uint32Array(u.buffer);

  // Resources that live as long as the module.
  let trans: GPUTexture, multi: GPUTexture, skyview: GPUTexture, air: GPUTexture, skyFix: GPUTexture, shadow: GPUTexture, shadowMean: GPUTexture, cirrus: GPUTexture;
  let shapeNoise: GPUTexture, detailNoise: GPUTexture, feat: GPUTexture, meanVol: GPUTexture;
  let gap: GPUTexture[], volA: GPUTexture[], volB: GPUTexture[], env: GPUTexture[];
  let mirror: GPUTexture[];
  let sh: GPUBuffer, rays: GPUBuffer, camBuf: GPUBuffer;
  let tile: GPUSampler;
  let g: Record<string, GPUBindGroup> = {};
  let cloudGroup: GPUBindGroup[] = [];
  const reads: { buf: GPUBuffer; busy: boolean }[] = [];

  // Resources that depend on the resolution.
  let traceColor: GPUTexture, traceDist: GPUTexture, tiles: GPUTexture[] = [], hist: { color: GPUTexture; dist: GPUTexture }[] = [];
  let velocityPipe: GPURenderPipeline, velocityLayout: GPUBindGroupLayout, velocityBind: GPUBindGroup[] = [];

  let front = 0; // light volume in use
  let phase = -1; // build step, -1 = everything must be built at once
  let haze = -1;
  let heights: GPUTexture[] = [];
  let shadowKey: unknown[] = [];
  let buildY = [0, 1, 2, 3, 0, 1];
  let sunKey = '';
  let inCloud = 0;
  let block = 3, inside = false, sinceCut = 0;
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
    mirror = [eng.texture('sky mirror view', [MIRROR, MIRROR], 'rgba16float'), eng.texture('sky mirror', [MIRROR, MIRROR], 'rgba16float', 0, { mipLevelCount: MIRROR_MIPS })];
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

  /** Tiling noise and its mips, once. */
  const bakeNoise = (eng: Engine) => {
    const enc = eng.device.createCommandEncoder({ label: 'sky noise' });
    const { shapeNoise: ks, detailNoise: kd, noiseMip: km, cirrus: kc, cirrusMip: kcm } = k;
    const pass = enc.beginComputePass({ label: 'sky noise' });
    ks.run(pass, [128, 128, 128], ks.group({ dst: view(shapeNoise, 0) }), undefined, [4, 4, 4]);
    kd.run(pass, [128, 128, 128], kd.group({ dst: view(detailNoise, 0) }), undefined, [4, 4, 4]);
    for (const t of [shapeNoise, detailNoise])
      for (let m = 1; m < 7; m++) km.run(pass, [128 >> m, 128 >> m, 128 >> m], km.group({ src: view(t, m - 1), dst: view(t, m) }), undefined, [4, 4, 4]);
    kc.run(pass, [1024, 1024], kc.group({ dst: view(cirrus, 0) }));
    for (let m = 1; m < 8; m++) kcm.run(pass, [1024 >> m, 1024 >> m], kcm.group({ src: view(cirrus, m - 1), dst: view(cirrus, m) }));
    pass.end();
    eng.queue.submit([enc.finish()]);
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
      gapX: k.gapX.group({ ...base, inTex: view(gap[0]), outTex: view(gap[1]) }),
      gapY: k.gapY.group({ ...base, inTex: view(gap[1]), outTex: view(gap[0]) }),
      gapZ: k.gapZ.group({ ...base, inTex: view(gap[0]), outTex: view(gap[1]) }),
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
    // The view is written to a copy that is not in the light group, then level 0 is copied over and the others are filtered.
    g.mirror = k.mirror.group({ ...base, envIn: view(mirror[1], 0), envOut: view(mirror[0]) });
    blur.forEach((b, i) => (g[`blur${i}`] = b.group({ ...base, srcTex: view(mirror[0]), dstTex: view(mirror[1], i + 1) })));
    g.mips3 = k.mips.group({ ...base, srcTex: view(meanVol, 2), dstTex: view(meanVol, 3) });
    const noise = { shapeTex: view(shapeNoise), detailTex: view(detailNoise), sTile: tile };
    cloudGroup = [0, 1].map((i) => k.trace.group({ ...noise, envTex: view(env[i]), lightA: view(volA[i]), lightB: view(volB[i]) }, 3));
    g.build0 = k.shape.group({ ...noise, envTex: view(env[0]) }, 3);
    g.build1 = k.shape.group({ ...noise, envTex: view(env[1]) }, 3);
  };

  /** Ridge shadows come from the lighting module, which may replace its textures. */
  const airGroup = (eng: Engine) => {
    const s: Shared = eng.shared;
    const key = [s.terrainShadowL1, s.terrainShadowL2];
    if (g.air && key.every((v, i) => v === shadowKey[i])) return g.air;
    shadowKey = key;
    return (g.air = k.air.group({ skyU: uniform, outTex: view(air), outSky: view(skyFix), transTex: view(trans), multiTex: view(multi), cloudTex: view(shadow), cloudMeanTex: view(shadowMean), shadowL1: s.terrainShadowL1, shadowL2: s.terrainShadowL2, featTex: view(feat), sh }));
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
    u.set([...scale, block, tw, th, order[0], order[1], r[0], r[1], r[2], r[3], r[4], r[5], 0, 0, b[0], b[1], b[2], b[3], b[4], b[5], 0, 0], 0);
    eng.skyParams.set([...scale, 0], 0);
  };

  return {
    name: 'sky',
    /** Passes the test bench switches off to measure them. */
    skip,
    /** For the test bench. */
    get debug() { return { shapeNoise, detailNoise, env, feat, volA, volB, meanVol, gap, shadow, trans, multi, skyview, air, skyFix, traceColor, traceDist, hist, sh, cirrus, camBuf, mirror, front, inCloud, block, uniform, cloudGroup: cloudGroup[front], cloudLayout: k.trace.layouts[1] }; },

    async pipelines(eng) {
      const NV = { NX, NZ, NO_LIGHT_VOLUME: true };
      const vol = 'render/sky/volume.wgsl', luts = 'render/sky/luts.wgsl';
      const make = async <T extends Record<string, Promise<Kernel>>>(o: T) =>
        Object.fromEntries(await Promise.all(Object.entries(o).map(async ([n, p]) => [n, await p]))) as { [K in keyof T]: Kernel };
      const tex = (binding: number) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' as const } });
      velocityLayout = eng.device.createBindGroupLayout({ entries: [tex(0), tex(1)] });
      const module = eng.shader('render/sky/velocity.wgsl');
      [k, blur, velocityPipe] = await Promise.all([
        make({
          trans: Kernel.create(eng, luts, { TRANSMITTANCE: true }), multi: Kernel.create(eng, luts, { MULTI: true }), skyview: Kernel.create(eng, luts, { SKYVIEW: true }),
          feat: Kernel.create(eng, 'render/sky/terrain_features.wgsl'), env: Kernel.create(eng, 'render/sky/env_map.wgsl'),
          shape: Kernel.create(eng, vol, { ...NV, SHAPE: true }), mips: Kernel.create(eng, vol, { ...NV, MIPS: true }), occupy: Kernel.create(eng, vol, { ...NV, OCCUPY: true }),
          gapX: Kernel.create(eng, vol, { ...NV, GAP: true, AXIS: 0 }), gapY: Kernel.create(eng, vol, { ...NV, GAP: true, AXIS: 1 }), gapZ: Kernel.create(eng, vol, { ...NV, GAP: true, AXIS: 2 }),
          light: Kernel.create(eng, vol, { ...NV, LIGHT: true }), shadow: Kernel.create(eng, 'render/sky/cloud_shadow.wgsl'), shadowMean: Kernel.create(eng, 'render/sky/cloud_shadow.wgsl', { MEAN: true }), air: Kernel.create(eng, 'render/sky/air.wgsl'),
          dirs: Kernel.create(eng, 'render/sky/probe.wgsl', { DIRS: true }), sum: Kernel.create(eng, 'render/sky/probe.wgsl', { SUM: true }),
          trace: Kernel.create(eng, 'render/sky/trace.wgsl'), tiles: Kernel.create(eng, 'render/sky/tiles.wgsl'), composite: Kernel.create(eng, 'render/sky/composite.wgsl'), camera: Kernel.create(eng, 'render/sky/camera_probe.wgsl'),
          mirror: Kernel.create(eng, 'render/sky/environment.wgsl', { VIEW: true }),
          shapeNoise: Kernel.create(eng, 'render/sky/noise3d.wgsl', { SHAPE: true, ...NOISE_RANGE }), detailNoise: Kernel.create(eng, 'render/sky/noise3d.wgsl', { DETAIL: true, ...NOISE_RANGE }), noiseMip: Kernel.create(eng, 'render/sky/noise3d.wgsl', { MIP: true }),
          cirrus: Kernel.create(eng, 'render/sky/cirrus.wgsl'), cirrusMip: Kernel.create(eng, 'render/sky/cirrus.wgsl', { MIP: true }),
        }),
        Promise.all(Array.from({ length: MIRROR_MIPS - 1 }, (_, i) => Kernel.create(eng, 'render/sky/environment.wgsl', { PREFILTER: true, MIP: i + 1 }))),
        eng.device.createRenderPipelineAsync({ label: 'sky velocity', layout: eng.pipelineLayout(eng.layouts.frame, velocityLayout), vertex: { module }, fragment: { module, targets: [{ format: 'rg16float' }] } }),
      ]);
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
      eng.setShared('skySpecular', view(mirror[1]));
    },

    resize(eng) {
      for (const t of [traceColor, traceDist, ...tiles, ...hist.flatMap((h) => [h.color, h.dist])]) t?.destroy();
      const [w, h] = eng.renderSize;
      const half: [number, number] = [Math.ceil(w / 2), Math.ceil(h / 2)];
      traceColor = eng.texture('sky trace', half, 'rgba16float');
      traceDist = eng.texture('sky trace distance', half, 'rg32float');
      tiles = [0, 1].map((i) => eng.texture(`sky tiles ${i}`, [Math.ceil(half[0] / 8), Math.ceil(half[1] / 8)], 'rgba32float'));
      hist = [0, 1].map((i) => ({ color: eng.texture(`sky history ${i}`, [w, h], 'rgba16float'), dist: eng.texture(`sky history distance ${i}`, [w, h], 'rg32float') }));
      const t = eng.targets;
      g.trace = k.trace.group({ skyU: uniform, gDepth: view(t.depth), outColor: view(traceColor), outDist: view(traceDist), cirrusTex: view(cirrus), tilesA: view(tiles[0]), tilesB: view(tiles[1]) });
      g.tiles = k.tiles.group({ skyU: uniform, gDepth: view(t.depth), outA: view(tiles[0]), outB: view(tiles[1]) });
      for (let i = 0; i < 2; i++)
        g[`composite${i}`] = k.composite.group({
          skyU: uniform, gDepth: view(t.depth), hdr: view(t.hdr), traceColor: view(traceColor), traceDist: view(traceDist), skyFix: view(skyFix), tilesA: view(tiles[0]),
          histColor: view(hist[1 - i].color), histDist: view(hist[1 - i].dist), outColor: view(hist[i].color), outDist: view(hist[i].dist),
        });
      velocityBind = [0, 1].map((i) => eng.device.createBindGroup({ layout: velocityLayout, entries: [{ binding: 0, resource: view(hist[i].color) }, { binding: 1, resource: view(hist[i].dist) }] }));
    },

    update(eng, f) {
      f.state.inCloud = inCloud;
      writeUniform(eng, f);
    },

    prepare(eng, f) {
      const w = f.state.weather;
      const pass = f.encoder.beginComputePass({ label: 'sky tables', timestampWrites: eng.profiler.pass('sky tables') });

      // New height data: look at the terrain again and rebuild everything that depends on it.
      if (eng.world.height.some((t, i) => t !== heights[i])) {
        heights = [...eng.world.height];
        run('feat', pass, [MAP, MAP], g.feat);
        phase = -1;
      }
      if (haze < 0 || Math.abs(haze - w.haze) > 0.004 * haze) {
        haze = w.haze;
        run('trans', pass, [256, 64], g.trans);
        run('multi', pass, [48, 32], g.multi);
      }
      run('skyview', pass, SKYVIEW, g.skyview);

      // A camera cut or a jump of the sun must not show stale clouds.
      const key = `${f.state.sunAzimuth.toFixed(2)},${f.state.sunElevation.toFixed(2)},${w.preset}`;
      if (f.cut && key !== sunKey) phase = -1;
      if (phase < 0) sunKey = key;

      const back = 1 - front;
      const full = phase < 0;
      const step = full ? 0 : phase;
      const SHAPE_STEPS = 4, LIGHT_STEPS = BUILD_FRAMES - SHAPE_STEPS - 1;
      if (step === 0) {
        buildY = layout(w);
        u.set([w.drift[0], w.drift[1], f.state.time, 0], 24);
        u.set(buildY.slice(0, 4), 16);
        u.set(buildY.slice(4), 20);
      }
      const slices = (n: number, i: number, of: number) => [Math.floor((i * n) / of / 4) * 4, Math.ceil(((i + 1) * n) / of / 4) * 4];
      const [s0, s1] = full ? [0, NZ] : slices(NZ, Math.min(step, SHAPE_STEPS - 1), SHAPE_STEPS);
      const [l0, l1] = full ? [0, NZ] : slices(NZ, Math.max(0, step - SHAPE_STEPS - 1), LIGHT_STEPS);
      const strip = SHADOW / 32;
      const row = full ? 0 : (f.index % 32) * strip;
      ui.set([s0, l0, row, 0], 28);
      eng.queue.writeBuffer(uniform, 0, u);

      if (w.cloudCover > 0 || full) {
        if (step === 0) run('env', pass, [MAP, MAP], g[`env${back}`]);
        if (full || step < SHAPE_STEPS) run('shape', pass, [NX, NX, s1 - s0], g.shape, g[`build${back}`], [4, 4, 4]);
        if (full || step === SHAPE_STEPS) {
          for (let m = 1; m < 4; m++) run('mips', pass, [NX >> m, NX >> m, NZ >> m], g[`mips${m}`], undefined, [4, 4, 4]);
          const half = [NX / 2, NX / 2, NZ / 2];
          run('occupy', pass, half, g.occupy, undefined, [4, 4, 4]);
          run('gapX', pass, half, g.gapX, undefined, [4, 4, 4]);
          run('gapY', pass, half, g.gapY, undefined, [4, 4, 4]);
          run('gapZ', pass, half, g.gapZ, undefined, [4, 4, 4]);
        }
        if (full || step > SHAPE_STEPS) run('light', pass, [NX, NX, l1 - l0], g[`light${back}`], undefined, [4, 4, 4]);
      }
      phase = full ? 0 : phase + 1;
      if (full || phase >= BUILD_FRAMES) {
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

      const p2 = f.encoder.beginComputePass({ label: 'sky air', timestampWrites: eng.profiler.pass('sky air') });
      run('shadow', p2, [SHADOW, full ? SHADOW : strip], g.shadow, cloudGroup[front]);
      if (full || f.index % 8 === 0) run('shadowMean', p2, [SHADOW / 8, SHADOW / 8], g.shadowMean);
      run('dirs', p2, [256], g.dirs, cloudGroup[front], [64]);
      run('sum', p2, [1], g.sum, undefined, [1]);
      run('air', p2, AIR, airGroup(eng), cloudGroup[front], [8, 8, AIR[2]]);
      run('camera', p2, [1], g.camera, cloudGroup[front], [1]);
      run('mirror', p2, [MIRROR, MIRROR], g.mirror, cloudGroup[front]);
      for (let m = 0; m < blur.length; m++) if (full || f.cut || f.index % blur.length === m) blur[m].run(p2, [MIRROR >> (m + 1), MIRROR >> (m + 1)], g[`blur${m}`]);
      p2.end();
      f.encoder.copyTextureToTexture({ texture: mirror[0] }, { texture: mirror[1] }, [MIRROR, MIRROR]);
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
      const size = [Math.ceil(eng.renderSize[0] / block), Math.ceil(eng.renderSize[1] / block)];
      const p = f.encoder.beginComputePass({ label: 'clouds', timestampWrites: eng.profiler.pass('clouds') });
      run('tiles', p, [size[0] / 8, size[1] / 8], g.tiles, cloudGroup[front]);
      run('trace', p, size, g.trace, cloudGroup[front]);
      p.end();
      const i = f.index % 2;
      const c = f.encoder.beginComputePass({ label: 'sky composite', timestampWrites: eng.profiler.pass('sky composite') });
      run('composite', c, eng.renderSize, g[`composite${i}`]);
      c.end();
      if (skip.has('velocity')) return;
      const v = f.encoder.beginRenderPass({ label: 'sky velocity', timestampWrites: eng.profiler.pass('sky velocity'), colorAttachments: [{ view: view(eng.targets.velocity), loadOp: 'load', storeOp: 'store' }] });
      v.setPipeline(velocityPipe);
      v.setBindGroup(0, eng.bind.frame);
      v.setBindGroup(1, velocityBind[i]);
      v.draw(3);
      v.end();
    },
  };
}
