import type { Engine, FrameInfo } from '../../engine/engine';
import { LEAN } from '../../engine/lean';
import { LEVELS } from '../../engine/world';
import type { Vec3 } from '../../game/state';
import { REACH } from './cascades';
import { cliffDefines, type CliffFloor } from './cliffFloor';
import { Slots, store, tex } from './slots';

const SUN_RADIUS = 0.00465;
/** Texels per side of the maps: 4 m over L1, 8 m on phones, and one per sample over L2. Below the L1 map lies a tile of half that size for far ridges. */
const SIZES = { 1: LEAN ? 2048 : 4096, 2: LEVELS[2].samples };
/** Ridges nearer than this share of the cascades' reach are left out of the far tile, so that both overlap a little. */
const FAR_FROM = 0.75;
const GROUP = 64;

interface Map {
  level: 1 | 2;
  texture: GPUTexture;
  carry: GPUBuffer;
  bind: GPUBindGroup;
}

/** Elevation of the shadow edge over the whole region, swept along the sun direction (terrain_shadow.wgsl). */
export class TerrainShadows {
  /** Sun direction the finished maps belong to. */
  sun: Vec3 | null = null;
  /** Counts finished updates, so that others can follow. */
  version = 0;
  private maps!: Map[];
  private slots: Slots;
  private layouts = {} as Record<1 | 2, GPUBindGroupLayout>;
  private pipes = {} as Record<1 | 2, GPUComputePipeline>;
  private job: { sun: Vec3; map: number; row: number } | null = null;

  constructor(private eng: Engine) {
    this.slots = new Slots(eng, 'terrain shadow jobs', 64);
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const make = async (level: 1 | 2) => {
      const layout = this.layouts[level] = d.createBindGroupLayout({
        entries: [
          Slots.layout,
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          store(2, 'rg16unorm'),
          ...(level === 1 ? [tex(3, 'unfilterable-float'), tex(4, 'unfilterable-float')] : []),
        ],
      });
      const defines = await cliffDefines();
      this.pipes[level] = await d.createComputePipelineAsync({
        label: `terrain shadow L${level}`,
        layout: eng.pipelineLayout(eng.layouts.frame, layout),
        compute: { module: eng.shader('render/lighting/terrain_shadow.wgsl', { LEVEL: level, FROM_L2: level === 1, ...defines }) },
      });
    };
    await Promise.all([make(2), make(1)]);
  }

  init(floor: CliffFloor) {
    const { eng } = this;
    const d = eng.device;
    const make = (level: 1 | 2, parent?: GPUTexture): Map => {
      const texture = eng.texture(`terrain shadow L${level}`, [SIZES[level], level === 1 ? SIZES[1] * 1.5 : SIZES[2]], 'rg16unorm');
      // Two lines per invocation, and up to twice as many lines as texels when the sun shines along the diagonal.
      const carry = eng.buffer(`terrain shadow carry L${level}`, (LEVELS[level].samples * 2 + 64) * 64, GPUBufferUsage.STORAGE);
      const bind = d.createBindGroup({
        layout: this.layouts[level],
        entries: [
          { binding: 0, resource: this.slots.resource },
          { binding: 1, resource: { buffer: carry } },
          { binding: 2, resource: texture.createView() },
          ...(parent ? [{ binding: 3, resource: parent.createView() }, { binding: 4, resource: floor.texture.createView() }] : []),
        ],
      });
      return { level, texture, carry, bind };
    };
    const far = make(2);
    this.maps = [far, make(1, far.texture)];
    eng.setShared('terrainShadowL2', far.texture.createView());
    eng.setShared('terrainShadowL1', this.maps[1].texture.createView());
  }

  get pending() {
    return this.sun && !this.job ? 0 : 1;
  }

  /** Forget the maps, for example after a finer height raster arrived. */
  invalidate() {
    this.sun = null;
    this.job = null;
  }

  /**
   * Nothing to do while the sun stands still. A slowly moving sun is followed a few hundred rows per frame; a jump is
   * computed at once, in several submissions: one that keeps the GPU too long costs the page its device.
   */
  encode(f: FrameInfo, sun: Vec3) {
    this.slots.begin();
    const angle = (a: Vec3) => Math.hypot(a[0] - sun[0], a[1] - sun[1], a[2] - sun[2]);
    const latest = this.job?.sun ?? this.sun;
    if (!this.sun || angle(latest!) > 0.006) {
      this.job = { sun: [...sun], map: 0, row: 0 };
      while (this.job) {
        const e = this.eng.device.createCommandEncoder({ label: 'terrain shadow' });
        this.run(e, 2048);
        this.eng.queue.submit([e.finish()]);
      }
    } else if (!this.job && angle(this.sun) > 0.0002) {
      this.job = { sun: [...sun], map: 0, row: 0 };
    }
    if (this.job) this.run(f.encoder, 512, true);
  }

  private run(encoder: GPUCommandEncoder, rows: number, timed = false) {
    const { eng } = this;
    const pass = encoder.beginComputePass({ label: 'terrain shadow', timestampWrites: timed ? eng.profiler.pass('terrain shadow') : undefined });
    pass.setBindGroup(0, eng.bind.frame);
    while (this.job && rows > 0) {
      const { job } = this;
      const map = this.maps[job.map];
      const raster = eng.world.rasters[map.level];
      const size = raster?.samples ?? 0;
      if (raster) {
        const take = Math.min(rows, size - job.row);
        const { params, lines } = this.params(map.level, size, job.sun, job.row, job.row + take);
        const offset = this.slots.push(params, [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        pass.setPipeline(this.pipes[map.level]);
        pass.setBindGroup(1, map.bind, [offset]);
        pass.dispatchWorkgroups(Math.ceil(lines / GROUP));
        job.row += take;
        rows -= take;
      }
      if (job.row >= size) {
        job.map++;
        job.row = 0;
        if (job.map === this.maps.length) {
          this.sun = job.sun;
          this.job = null;
          this.version++;
        }
      }
    }
    pass.end();
  }

  private params(level: 1 | 2, size: number, sun: Vec3, row0: number, row1: number) {
    const flat = Math.hypot(sun[0], sun[2]) || 1e-6;
    const elevation = Math.atan2(sun[1], flat);
    const x = sun[0] / flat;
    const z = sun[2] / flat;
    const alongZ = Math.abs(z) >= Math.abs(x);
    const major = alongZ ? z : x;
    const minor = alongZ ? x : z;
    const shift = -minor / Math.abs(major);
    const span = shift * (size - 1);
    const first = Math.floor(-Math.max(0, span)) - 1;
    const last = Math.ceil(size - 1 + Math.max(0, -span));
    const lines = last - first + 1;
    const slope = (e: number) => Math.tan(Math.min(Math.max(e, 0.0005), 1.55));
    const step = LEVELS[level].size / size / Math.abs(major);
    const params = [
      x, z, slope(elevation + SUN_RADIUS), slope(elevation - SUN_RADIUS),
      shift, step, first, lines,
      size, Math.max(1, Math.round(size / SIZES[level])), alongZ ? 1 : 0, major > 0 ? -1 : 1,
      row0, row1, SIZES[level], Math.max(4, Math.round((FAR_FROM * REACH * flat) / step)),
    ];
    return { params, lines };
  }
}
