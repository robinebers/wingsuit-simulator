/**
 * The pilot: suit, gear and helmet as one skinned mesh.
 *
 * public/pilot/pilot.bin.gz suit, gear, head and visor in three levels, clips, shapes of the cloth. See docs/assets/pilot.md
 * public/pilot/*_color.avif albedo + sheen, *_nra.avif tangent normal xy, roughness, occlusion. Layer 0 suit, layer 1 gear.
 */
import { type FinerSet, finerSampler, finerSet, loadLayerArray, loadPacked } from '../../engine/assets';
import { worn } from './worn';
import type { Figure } from '../../engine/assets/packed/figure';
import { DEPTH_FORMAT, type Engine, type FrameInfo, GBUFFER_FORMATS, type Module, OPAQUE_DEPTH, SHADOW_FORMAT } from '../../engine/engine';
import { quat, smoothstep, v3 } from '../../engine/math';
import type { GameState, Quat, Vec3 } from '../../game/state';
import { Animator } from './anim';
import { Footing } from './footing';
import { CanopyState, MAX_SEGMENTS, SEGMENT_WORDS } from './canopy';

/** See prevShift. Root frame, metres. */
const HANG_VIEW: Vec3 = [0, -0.06, -0.27];
const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, C = GPUShaderStage.COMPUTE;

interface Range { first: number; count: number }
type Group = 'body' | 'head' | 'visor';

class Pilot implements Module {
  readonly name = 'pilot';
  private anim!: Animator;
  private suitCount = 0;
  /** Suit and harness: vertices that follow the cloth shapes. */
  private softCount = 0;
  private footing = new Footing();
  /** Helmet view under the parachute: the body sits a little further forward in the picture, so hands and risers frame it. */
  private prevShift: Vec3 = [0, 0, 0];
  private prevAxes: [Vec3, Vec3, Vec3] = [[1, 0, 0], [0, 1, 0], [0, 0, -1]];
  private total = 0;
  private ranges: Record<Group, Range[]> = { body: [], head: [], visor: [] };
  private index!: GPUBuffer;
  private params!: GPUBuffer;
  private root!: GPUBuffer;
  private bones!: GPUBuffer;
  private layouts!: Record<'skin' | 'draw' | 'shadow' | 'shape' | 'line', GPUBindGroupLayout>;
  private skinPipe!: GPUComputePipeline;
  private framePipe!: GPUComputePipeline;
  private drawPipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private skinBind: GPUBindGroup[] = [];
  private drawBind: GPUBindGroup[] = [];
  private shadowBind: GPUBindGroup[] = [];
  private flip = 0;
  private fresh = true;
  private prevPos: Vec3 = [0, 0, 0];
  private prevQuat: Quat = [0, 0, 0, 1];
  private prevCam: Vec3 = [0, 0, 0];
  private ready = false;
  private visible = true;
  private helmet = false;
  private p = new ArrayBuffer(128);
  /** Phases of the wind-driven ripples, integrated so that a change of wind never makes them jump. */
  private ripple: [number, number] = [0, 0];
  private lastTime = 0;
  // Parachute.
  flight?: Promise<void>;
  private canopy: CanopyState | undefined;
  private canopyParams!: GPUBuffer;
  private canopyIndex!: GPUBuffer;
  private canopyCount = 0;
  private canopyRoot!: GPUBuffer;
  private segments!: GPUBuffer;
  private shapePipe!: GPUComputePipeline;
  private canopyFrames!: GPUComputePipeline;
  private linePipe!: GPURenderPipeline;
  private lineShadow!: GPURenderPipeline;
  private shapeBind: GPUBindGroup[] = [];
  private canopyBind: GPUBindGroup[] = [];
  private canopyShadow: GPUBindGroup[] = [];
  private lineBind!: GPUBindGroup;
  private canopyFresh = true;
  private clock = 0;
  private standing = false;
  private grounded = false;

  async pipelines(eng: Engine) {
    const d = eng.device;
    const ro: GPUBufferBindingLayout = { type: 'read-only-storage' };
    const skinLayout = d.createBindGroupLayout({
      label: 'pilot skin',
      entries: [
        { binding: 0, visibility: C, buffer: {} },
        ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: C, buffer: ro })),
        ...[5, 6].map((binding) => ({ binding, visibility: C, buffer: { type: 'storage' as const } })),
      ],
    });
    const drawLayout = d.createBindGroupLayout({
      label: 'pilot draw',
      entries: [
        { binding: 0, visibility: V, buffer: {} },
        ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: V, buffer: ro })),
        ...[5, 6].map((binding) => ({ binding, visibility: F, texture: { viewDimension: '2d-array' as const } })),
        { binding: 7, visibility: F, sampler: {} },
      ],
    });
    const shadowLayout = d.createBindGroupLayout({ label: 'pilot shadow', entries: [{ binding: 0, visibility: V, buffer: {} }, { binding: 1, visibility: V, buffer: ro }] });
    const shapeLayout = d.createBindGroupLayout({ label: 'canopy shape', entries: [{ binding: 0, visibility: C, buffer: {} }, ...[1, 2, 3].map((binding) => ({ binding, visibility: C, buffer: ro })), ...[4, 5].map((binding) => ({ binding, visibility: C, buffer: { type: 'storage' as const } }))] });
    const lineLayout = d.createBindGroupLayout({ label: 'canopy lines', entries: [{ binding: 0, visibility: V, buffer: {} }, { binding: 1, visibility: V, buffer: ro }] });
    this.layouts = { skin: skinLayout, draw: drawLayout, shadow: shadowLayout, shape: shapeLayout, line: lineLayout };
    const empty = d.createBindGroupLayout({ entries: [] });
    const skinModule = eng.shader('render/pilot/skin.wgsl');
    const draw = eng.shader('render/pilot/draw.wgsl');
    const shadow = eng.shader('render/pilot/shadow.wgsl');
    const compute = (entryPoint: string) => d.createComputePipelineAsync({ label: `pilot ${entryPoint}`, layout: eng.pipelineLayout(skinLayout), compute: { module: skinModule, entryPoint } });
    const canopy = this.canopyPipelines(eng, lineLayout, shapeLayout, empty);
    [this.skinPipe, this.framePipe, this.drawPipe, this.shadowPipe] = await Promise.all([
      compute('skin'), compute('frames'),
      d.createRenderPipelineAsync({
        label: 'pilot', layout: eng.pipelineLayout(eng.layouts.frame, empty, drawLayout),
        vertex: { module: draw }, fragment: { module: draw, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { ...OPAQUE_DEPTH, format: DEPTH_FORMAT },
      }),
      d.createRenderPipelineAsync({
        label: 'pilot shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, shadowLayout),
        vertex: { module: shadow }, primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { ...OPAQUE_DEPTH, format: SHADOW_FORMAT },
      }),
    ]);
    await canopy;
  }

  private async canopyPipelines(eng: Engine, lineLayout: GPUBindGroupLayout, shapeLayout: GPUBindGroupLayout, empty: GPUBindGroupLayout) {
    const d = eng.device;
    const module = eng.shader('render/pilot/canopy.wgsl'), lines = eng.shader('render/pilot/lines.wgsl', { SHADOW: false }), lineShadow = eng.shader('render/pilot/lines.wgsl', { SHADOW: true });
    const compute = (entryPoint: string) => d.createComputePipelineAsync({ label: `canopy ${entryPoint}`, layout: eng.pipelineLayout(shapeLayout), compute: { module, entryPoint } });
    [this.shapePipe, this.canopyFrames, this.linePipe, this.lineShadow] = await Promise.all([
      compute('shape'), compute('frames'),
      d.createRenderPipelineAsync({
        label: 'canopy lines', layout: eng.pipelineLayout(eng.layouts.frame, empty, lineLayout), vertex: { module: lines }, fragment: { module: lines, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
        primitive: { topology: 'triangle-list' }, depthStencil: { ...OPAQUE_DEPTH, format: DEPTH_FORMAT },
      }),
      d.createRenderPipelineAsync({
        label: 'canopy line shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, lineLayout), vertex: { module: lineShadow },
        primitive: { topology: 'triangle-list' }, depthStencil: { ...OPAQUE_DEPTH, format: SHADOW_FORMAT },
      }),
    ]);
  }

  async init(eng: Engine, compiled: Promise<void>) {
    const d = eng.device;
    const base = { base: '/pilot/' };
    // The first picture does not wait for the parachute, the start of a flight does.
    this.flight = this.loadCanopy(eng, compiled).catch((e) => console.error('[parachute] could not be loaded:', e));
    const finer = finerSet(13.5, 2);
    const [body, color, nra] = await Promise.all([
      loadPacked('figure', 'pilot.bin.gz', base),
      loadLayerArray(d, ['suit_color.avif', 'gear_color.avif'], { ...base, kind: 'detail-height', size: 4096, srgb: true, wrap: false, label: 'pilot colour', finer }),
      loadLayerArray(d, ['suit_nra.avif', 'gear_nra.avif'], { ...base, kind: 'normal-rough-ao', size: 4096, wrap: false, label: 'pilot normals', finer }),
    ]);
    this.anim = new Animator(body);
    this.suitCount = body.cloth;
    this.softCount = body.soft;
    this.total = body.vertices;
    this.ranges = body.about.ranges;

    const st = GPUBufferUsage.STORAGE;
    const verts = eng.buffer('pilot vertices', body.verts, st), morphs = eng.buffer('pilot morphs', body.morphs, st), links = eng.buffer('pilot links', body.links, st);
    this.index = eng.buffer('pilot indices', body.indices, GPUBufferUsage.INDEX);
    const pos = [0, 1].map((i) => eng.buffer(`pilot positions ${i}`, this.total * 16, st));
    const frames = eng.buffer('pilot frames', this.total * 8, st);
    this.params = eng.buffer('pilot params', this.p.byteLength, GPUBufferUsage.UNIFORM);
    this.root = eng.buffer('pilot root', 160, GPUBufferUsage.UNIFORM);
    this.bones = eng.buffer('pilot bones', this.anim.skin, st);
    const b = (buffer: GPUBuffer) => ({ buffer });
    for (const i of [0, 1]) {
      this.skinBind.push(d.createBindGroup({ layout: this.layouts.skin, entries: [this.params, verts, morphs, links, this.bones, pos[i], frames].map((x, binding) => ({ binding, resource: b(x) })) }));
      this.shadowBind.push(d.createBindGroup({ layout: this.layouts.shadow, entries: [this.root, pos[i]].map((x, binding) => ({ binding, resource: b(x) })) }));
    }
    this.drawBind = this.drawGroups(eng, finer, [this.root, verts, pos, frames, color, nra], (g) => { this.drawBind = g; });
    await compiled;
    this.ready = true;
  }

  private async loadCanopy(eng: Engine, compiled: Promise<void>) {
    const d = eng.device;
    const base = { base: '/pilot/', rank: 1 };
    const finer = finerSet(40, 2);
    const [wing, color, nra] = await Promise.all([
      loadPacked('figure', 'canopy.bin.gz', base),
      loadLayerArray(d, ['canopy_color.avif'], { ...base, kind: 'detail-height', size: 2048, srgb: true, wrap: false, label: 'canopy colour', finer }),
      loadLayerArray(d, ['canopy_nra.avif'], { ...base, kind: 'normal-rough-ao', size: 2048, wrap: false, label: 'canopy normals', finer }),
    ]);
    await compiled;
    this.initCanopy(eng, wing, color, nra, finer);
  }

  /** The bind groups for both sets of positions, now and whenever finer mips may be used. */
  private drawGroups(eng: Engine, finer: FinerSet, [root, verts, pos, frames, color, nra]: [GPUBuffer, GPUBuffer, GPUBuffer[], GPUBuffer, GPUTexture, GPUTexture], changed: (g: GPUBindGroup[]) => void) {
    const { device } = eng;
    const make = (mip: number) => [0, 1].map((i) => device.createBindGroup({
      layout: this.layouts.draw,
      entries: [
        ...[root, verts, pos[i], pos[1 - i], frames].map((buffer) => ({ buffer })),
        ...[color, nra].map((t) => t.createView({ dimension: '2d-array' })), finerSampler(device, mip, { maxAnisotropy: 8 }),
      ].map((resource, binding) => ({ binding, resource })),
    }));
    finer.onFiner = (mip) => changed(make(mip));
    return make(finer.mip);
  }

  private initCanopy(eng: Engine, wing: Figure, color: GPUTexture, nra: GPUTexture, finer: FinerSet) {
    const d = eng.device, st = GPUBufferUsage.STORAGE, n = wing.vertices;
    const canopy = new CanopyState(wing);
    const verts = eng.buffer('canopy vertices', wing.verts, st), links = eng.buffer('canopy links', wing.links, st);
    const shapes = eng.buffer('canopy shapes', wing.morphs, st), pos = [0, 1].map((i) => eng.buffer(`canopy positions ${i}`, n * 16, st)), frames = eng.buffer('canopy frames', n * 8, st);
    this.canopyParams = eng.buffer('canopy params', canopy.params.byteLength, GPUBufferUsage.UNIFORM);
    this.canopyRoot = eng.buffer('canopy root', 160, GPUBufferUsage.UNIFORM);
    this.segments = eng.buffer('canopy lines', MAX_SEGMENTS * SEGMENT_WORDS * 4, st);
    this.canopyIndex = eng.buffer('canopy indices', wing.indices, GPUBufferUsage.INDEX);
    this.canopyCount = wing.indices.length;
    const group = (l: GPUBindGroupLayout, list: (GPUBuffer | GPUTextureView)[]) => d.createBindGroup({ layout: l, entries: list.map((x, binding) => ({ binding, resource: x instanceof GPUBuffer ? { buffer: x } : x })) });
    for (const i of [0, 1]) {
      this.shapeBind.push(group(this.layouts.shape, [this.canopyParams, verts, shapes, links, pos[i], frames]));
      this.canopyShadow.push(group(this.layouts.shadow, [this.canopyRoot, pos[i]]));
    }
    this.canopyBind = this.drawGroups(eng, finer, [this.canopyRoot, verts, pos, frames, color, nra], (g) => { this.canopyBind = g; });
    this.lineBind = group(this.layouts.line, [this.canopyRoot, this.segments]);
    this.canopy = canopy;
  }

  update(eng: Engine, f: FrameInfo) {
    if (!this.ready) return;
    const s = f.state, cam = f.view;
    // On the helmet, whichever camera mode says so: within reach of the head the head itself must not be in the picture.
    const head = v3.add(quat.rotate(s.quat, this.anim.carry('head', [0, 0.115, -0.69])), s.pos), onHead = v3.length(v3.sub(head, cam.pos)) < 0.42;
    this.helmet = (onHead || (s.camera.mode === 'helmet' && s.phase !== 'countdown')) && s.phase !== 'title' && s.phase !== 'landed' && s.phase !== 'crashed';
    // Nobody wants to watch a body tumble: after a crash pilot, parachute and their shadows are gone.
    this.visible = s.phase !== 'loading' && s.phase !== 'crashed';
    worn.visible = this.visible && !this.helmet;
    if (!this.visible) { this.fresh = true; return; }
    const sdt = Math.min(s.dt, 0.1) * (s.timeScale || 1);
    // 60 s hold a whole number of every wave in skin.wgsl.
    this.clock = (this.clock + sdt) % 60;
    // The highlight film jumps through time: then nothing may blend or smear from one shot into the next.
    const step = s.time - this.lastTime;
    this.lastTime = s.time;
    const jump = step < 0 || step > s.dt + 0.25;
    if (jump) this.fresh = true;
    this.anim.pack(this.canopy?.empty ?? 0, this.canopy?.handleOnPack ?? true);
    const stood = this.standing, atExit = s.phase === 'title' || s.phase === 'countdown';
    this.standing = atExit || (s.phase === 'landed' && s.canopy > 0);
    const moved = jump || !stood || v3.length(v3.sub(s.pos, this.prevPos)) > 5; // to another exit
    if (!this.standing || moved) this.footing.reset(atExit ? s.pos : undefined);
    // The first answer at an exit puts him on the ground at once. That is no movement and must not streak.
    if (atExit && this.footing.height && !this.grounded) this.fresh = true;
    this.grounded = !!this.footing.height;
    this.anim.ground(this.footing.height, s.pos[1], moved);
    this.anim.pov = this.helmet;
    this.anim.update(s, Math.min(s.dt, 0.1), jump);
    eng.queue.writeBuffer(this.bones, 0, this.anim.skin);
    const pack = this.anim.bones.indexOf('pack') * 12;
    worn.pack.set(this.anim.skin.subarray(pack, pack + 12));
    this.writeParams(eng, s, sdt);

    // Root transform now and before, each relative to the camera of its own frame.
    if (f.cut || this.fresh) { this.prevPos = [...s.pos]; this.prevQuat = [...s.quat]; this.prevCam = [...cam.pos]; }
    const r = new Float32Array(40);
    const hang = this.helmet ? (s.phase === 'canopy' ? 1 : s.phase === 'deploy' ? smoothstep(0.35, 0.9, s.canopy) : 0) : 0;
    const shift = v3.scale(quat.rotate(s.quat, HANG_VIEW), hang);
    if (f.cut || this.fresh) this.prevShift = shift;
    rows(r, 0, s.quat, v3.add(v3.sub(s.pos, cam.pos), shift));
    rows(r, 12, this.prevQuat, v3.add(v3.sub(this.prevPos, this.prevCam), this.prevShift));
    this.prevShift = shift;
    if (f.cut || this.fresh) this.prevAxes = [cam.right, cam.up, cam.fwd];
    this.prevAxes.forEach((q, i) => r.set(q, 28 + i * 4));
    this.prevAxes = [[...cam.right], [...cam.up], [...cam.fwd]];
    r[25] = this.helmet ? 1 - hang : 0;
    r[24] = 489; // ripstop squares of 5.5 mm across the suit atlas (2.69 m)
    eng.queue.writeBuffer(this.root, 0, r);
    const { canopy } = this;
    if (canopy) {
      r[25] = 0;
      r[26] = this.helmet ? 0 : 1; // the parachute never covers an outside camera
      r[24] = 1354; // and across the canopy atlas (7.45 m)
      eng.queue.writeBuffer(this.canopyRoot, 0, r);
      const A = this.anim, base = canopy.riserBase;
      this.canopyFresh = f.cut || this.fresh || !canopy.visible;
      canopy.update(s, sdt, { left: A.palm('L'), right: A.palm('R') }, [A.carry('spine2', base[0]), A.carry('spine2', base[1])], A.brakes, this.canopyFresh);
      if (canopy.visible) {
        eng.queue.writeBuffer(this.canopyParams, 0, canopy.params);
        eng.queue.writeBuffer(this.segments, 0, canopy.segments, 0, Math.max(1, canopy.count) * SEGMENT_WORDS);
      }
    }
    this.prevPos = [...s.pos]; this.prevQuat = [...s.quat]; this.prevCam = [...cam.pos];
  }

  private writeParams(eng: Engine, s: GameState, sdt: number) {
    const u = new Uint32Array(this.p), f = new Float32Array(this.p), m = this.anim.morph;
    const on = [...m].map((w, i) => [i, w]).filter(([, w]) => Math.abs(w) > 0.002).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 8);
    u.set([this.suitCount, this.total, on.length, this.softCount]);
    on.forEach(([i, w], k) => { u[4 + k] = i; f[12 + k] = w; });
    const flying = s.phase === 'exit' || s.phase === 'flight' || s.phase === 'deploy', q = Math.min((s.airspeed / 60) ** 2, 2.2);
    const back = quat.conjugate(s.quat), wind = quat.rotate(back, flying ? [0, 0, 0] : v3.sub(s.wind, s.vel));
    f.set([this.clock, flying ? q : 0, flying ? 1 - s.pressure : 0, Math.min(2.4, s.turbulence + 1.9 * s.stall)], 20);
    f.set([...wind, flying ? 0 : 1], 24);
    const w = v3.length(wind), turn = 2 * Math.PI;
    this.ripple = [(this.ripple[0] + (4.84 + 1.21 * w) * sdt) % turn, (this.ripple[1] + (7.8 + 2.08 * w) * sdt) % turn];
    f.set(this.ripple, 28);
    eng.queue.writeBuffer(this.params, 0, this.p);
  }

  prepare(eng: Engine, f: FrameInfo) {
    if (!this.ready || !this.visible) return;
    this.flip ^= 1;
    if (this.standing) this.footing.ask(eng, f.encoder, this.anim.soles.map((p) => v3.add(quat.rotate(f.state.quat, p), f.state.pos)));
    const dispatch = (bind: GPUBindGroup) => {
      const pass = f.encoder.beginComputePass({ label: 'pilot skin', timestampWrites: eng.profiler.pass('pilot skin') });
      pass.setBindGroup(0, bind);
      pass.setPipeline(this.skinPipe);
      pass.dispatchWorkgroups(Math.ceil(this.total / 64));
      pass.setPipeline(this.framePipe);
      pass.dispatchWorkgroups(Math.ceil(this.suitCount / 64));
      pass.end();
    };
    // After a cut both position buffers hold this frame's shape, so nothing streaks.
    if (f.cut || this.fresh) dispatch(this.skinBind[this.flip ^ 1]);
    dispatch(this.skinBind[this.flip]);
    this.fresh = false;
    if (!this.canopy?.visible) return;
    const n = this.canopy.total;
    const shape = (bind: GPUBindGroup) => {
      const pass = f.encoder.beginComputePass({ label: 'canopy shape', timestampWrites: eng.profiler.pass('pilot skin') });
      pass.setBindGroup(0, bind);
      pass.setPipeline(this.shapePipe);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.setPipeline(this.canopyFrames);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
    };
    if (this.canopyFresh) shape(this.shapeBind[this.flip ^ 1]);
    shape(this.shapeBind[this.flip]);
  }

  shadow(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder, cascade: number) {
    if (!this.ready || !this.visible) return;
    if (cascade > 1) return;
    pass.setPipeline(this.shadowPipe);
    pass.setBindGroup(2, this.shadowBind[this.flip]);
    pass.setIndexBuffer(this.index, 'uint32');
    const lod = cascade === 0 ? 0 : 1, a = this.ranges.body[lod], c = this.ranges.visor[lod];
    pass.drawIndexed(c.first + c.count - a.first, 1, a.first);
    if (!this.canopy?.visible) return;
    pass.setBindGroup(2, this.canopyShadow[this.flip]);
    pass.setIndexBuffer(this.canopyIndex, 'uint32');
    pass.drawIndexed(this.canopyCount);
    pass.setPipeline(this.lineShadow);
    pass.setBindGroup(2, this.lineBind);
    pass.draw(6, this.canopy.count);
  }

  gbuffer(eng: Engine, f: FrameInfo, pass: GPURenderPassEncoder) {
    if (!this.ready || !this.visible) return;
    const dist = v3.length(v3.sub(f.state.pos, f.view.pos));
    const px = (1.8 / Math.max(dist, 0.1)) / (2 * Math.tan(f.view.fovY / 2)) * eng.displaySize[1] * eng.maxScale; // not of the present render scale: the change would show
    const lod = px > 260 ? 0 : px > 60 ? 1 : 2;
    pass.setPipeline(this.drawPipe);
    pass.setBindGroup(2, this.drawBind[this.flip]);
    pass.setIndexBuffer(this.index, 'uint32');
    const a = this.ranges.body[lod], c = this.ranges.visor[lod];
    pass.drawIndexed(this.helmet ? a.count : c.first + c.count - a.first, 1, a.first);
    if (!this.canopy?.visible) return;
    pass.setBindGroup(2, this.canopyBind[this.flip]);
    pass.setIndexBuffer(this.canopyIndex, 'uint32');
    pass.drawIndexed(this.canopyCount);
    pass.setPipeline(this.linePipe);
    pass.setBindGroup(2, this.lineBind);
    pass.draw(6, this.canopy.count);
  }
}

/** Rotation and translation as three rows of four. */
function rows(out: Float32Array, o: number, q: Quat, t: Vec3) {
  const X = quat.rotate(q, [1, 0, 0]), Y = quat.rotate(q, [0, 1, 0]), Z = quat.rotate(q, [0, 0, 1]);
  for (let k = 0; k < 3; k++) out.set([X[k], Y[k], Z[k], t[k]], o + k * 4);
}

export default function create(): Module {
  return new Pilot();
}
