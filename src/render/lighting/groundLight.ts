import type { Engine, FrameInfo } from '../../engine/engine';
import { cliffDefines, type CliffFloor } from './cliffFloor';
import { Slots, store, tex } from './slots';

/** Heights for the horizon map: L1 at 4 m and L2 at 32 m. Only their coarser half stays, at 16 and 64 m, for the bounce light. */
const FINE = [4096, 2048];
const PYR = [1024, 1024];
const ATLAS: [number, number] = [1024, 2048];
const ATLAS_MIPS = 8;
const STAGING: [number, number] = [1024, 128];
const HORIZON: [number, number] = [2048, 3072];

/** Every round adds one bounce. Most of what leaves the ground meets the sky, so six are plenty even for fresh snow. */
const ROUNDS = 6;

/** One tile of the bounce atlas (see api.wgsl) and the piece of it that is computed per frame while nothing special happens. */
interface Tile {
  kind: 'outgoing' | 'gather';
  level: 1 | 2;
  size: number;
  x: number;
  y: number;
  columns: number;
  rows: number;
}
const TILES: Tile[] = [
  { kind: 'outgoing', level: 1, size: 1024, x: 0, y: 0, columns: 512, rows: 32 },
  { kind: 'outgoing', level: 2, size: 512, x: 0, y: 1536, columns: 512, rows: 32 },
  { kind: 'gather', level: 1, size: 512, x: 0, y: 1024, columns: 256, rows: 16 },
  { kind: 'gather', level: 2, size: 256, x: 512, y: 1536, columns: 256, rows: 16 },
];

/** Horizon map (once per set of height rasters) and the light bouncing between the landscape (a little every frame). */
export class GroundLight {
  private slots: Slots;
  private horizon: GPUTexture;
  private atlas: GPUTexture;
  private staging: GPUTexture;
  private pyr: GPUTexture[];
  private pipes!: Record<'base' | 'mip' | 'horizon' | 'outgoing' | 'gather' | 'atlasMip', GPUComputePipeline>;
  private layouts!: Record<'base' | 'mip' | 'horizon' | 'work' | 'atlasMip', GPUBindGroupLayout>;
  private work!: GPUBindGroup;
  private mipBinds!: { bind: GPUBindGroup; w: number; h: number }[];
  /** Position in the endless round over TILES. */
  private at = { tile: 0, row: 0, column: 0 };
  private fullIn: number[] = [];
  /** Rounds left until the light has gone back and forth often enough. */
  pending = ROUNDS;
  private floor!: CliffFloor;

  constructor(private eng: Engine) {
    this.slots = new Slots(eng, 'ground light jobs', 128);
    this.horizon = eng.texture('horizon map', HORIZON, 'rgba8unorm');
    this.atlas = eng.texture('bounce atlas', ATLAS, 'rgba16float', 0, { mipLevelCount: ATLAS_MIPS });
    this.staging = eng.texture('bounce staging', STAGING, 'rgba16float');
    this.pyr = PYR.map((n, i) => pyramid(eng, `height pyramid L${i + 1}`, n));
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const L = (...entries: GPUBindGroupLayoutEntry[]) => d.createBindGroupLayout({ entries });
    this.layouts = {
      base: L(Slots.layout, store(1, 'r32float'), tex(2, 'unfilterable-float')),
      mip: L(Slots.layout, store(1, 'r32float'), tex(2, 'unfilterable-float')),
      horizon: L(Slots.layout, store(1, 'rgba8unorm'), tex(2), tex(3)),
      work: L(Slots.layout, store(1, 'rgba16float'), tex(2), tex(3)),
      atlasMip: L(store(0, 'rgba16float'), tex(1)),
    };
    const { frame, light } = eng.layouts;
    const defines = await cliffDefines();
    const pipe = (label: string, file: string, define: string, ...groups: GPUBindGroupLayout[]) =>
      d.createComputePipelineAsync({ label, layout: eng.pipelineLayout(...groups), compute: { module: eng.shader(`render/lighting/${file}.wgsl`, { [define]: true, ...defines }) } });
    const [base, mip, horizon, outgoing, gather, atlasMip] = await Promise.all([
      pipe('height pyramid base', 'horizon', 'BASE', frame, this.layouts.base),
      pipe('height pyramid mip', 'horizon', 'MIP', frame, this.layouts.mip),
      pipe('horizon map', 'horizon', 'HORIZON', frame, this.layouts.horizon),
      pipe('bounce outgoing', 'bounce', 'OUTGOING', frame, light, this.layouts.work),
      pipe('bounce gather', 'bounce', 'GATHER', frame, light, this.layouts.work),
      pipe('bounce mip', 'bounce', 'MIP', this.layouts.atlasMip),
    ]);
    this.pipes = { base, mip, horizon, outgoing, gather, atlasMip };
  }

  init(floor: CliffFloor) {
    const { eng } = this;
    const d = eng.device;
    this.floor = floor;
    this.work = d.createBindGroup({
      layout: this.layouts.work,
      entries: [
        { binding: 0, resource: this.slots.resource }, { binding: 1, resource: this.staging.createView() },
        { binding: 2, resource: this.pyr[0].createView() }, { binding: 3, resource: this.pyr[1].createView() },
      ],
    });
    this.mipBinds = Array.from({ length: ATLAS_MIPS - 1 }, (_, i) => ({
      bind: d.createBindGroup({ layout: this.layouts.atlasMip, entries: [{ binding: 0, resource: level(this.atlas, i + 1) }, { binding: 1, resource: level(this.atlas, i) }] }),
      w: ATLAS[0] >> (i + 1), h: ATLAS[1] >> (i + 1),
    }));
    eng.setShared('horizon', this.horizon.createView());
    eng.setShared('bounce', this.atlas.createView());
  }

  /** Height rasters changed: rebuild everything that depends on the shape of the land. */
  rebuild() {
    const { eng } = this;
    const d = eng.device;
    this.slots.begin();
    const fine = FINE.map((n, i) => pyramid(eng, `heights for the horizon L${i + 1}`, n));
    const enc = d.createCommandEncoder({ label: 'horizon' });
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, eng.bind.frame);
    const none = this.slots.push([0]);
    fine.forEach((t, i) => {
      const groups = FINE[i] / 8;
      pass.setPipeline(this.pipes.base);
      pass.setBindGroup(1, d.createBindGroup({ layout: this.layouts.base, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: level(t, 0) }, { binding: 2, resource: this.floor.texture.createView() }] }), [this.slots.push([i + 1, 0, FINE[i], 0], [0, 1, 2, 3])]);
      pass.dispatchWorkgroups(groups, groups);
      pass.setPipeline(this.pipes.mip);
      for (let m = 1; m < t.mipLevelCount; m++) {
        pass.setBindGroup(1, d.createBindGroup({ layout: this.layouts.mip, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: level(t, m) }, { binding: 2, resource: level(t, m - 1) }] }), [none]);
        const n = Math.ceil(groups / 2 ** m);
        pass.dispatchWorkgroups(n, n);
      }
    });
    pass.end();
    this.pyr.forEach((t, i) => {
      const skip = Math.log2(FINE[i] / PYR[i]);
      for (let m = 0; m < t.mipLevelCount; m++) enc.copyTextureToTexture({ texture: fine[i], mipLevel: m + skip }, { texture: t, mipLevel: m }, [PYR[i] >> m, PYR[i] >> m]);
    });
    eng.queue.submit([enc.finish()]);

    // Several short submissions, so that the browser stays responsive.
    const bind = d.createBindGroup({
      layout: this.layouts.horizon,
      entries: [
        { binding: 0, resource: this.slots.resource }, { binding: 1, resource: this.horizon.createView() },
        { binding: 2, resource: fine[0].createView() }, { binding: 3, resource: fine[1].createView() },
      ],
    });
    for (const [lv, size] of [[1, 2048], [2, 1024]])
      for (let y = 0; y < size; y += 128) {
        const e = d.createCommandEncoder({ label: 'horizon' });
        const p = e.beginComputePass();
        p.setPipeline(this.pipes.horizon);
        p.setBindGroup(0, eng.bind.frame);
        p.setBindGroup(1, bind, [this.slots.push([lv, y, size, 0], [0, 1, 2, 3])]);
        p.dispatchWorkgroups(size / 8, 128 / 8);
        p.end();
        eng.queue.submit([e.finish()]);
      }
    fine.forEach((t) => t.destroy());
    this.refresh();
  }

  /** The light changed abruptly: compute whole rounds now, and again once the sky tables have caught up. */
  refresh() {
    this.fullIn = [0, 2, 3];
    this.pending = ROUNDS;
  }

  /** `whole` computes a whole round while any are pending, for frames that may take long. */
  encode(f: FrameInfo, slices = 1, whole = false) {
    this.slots.begin();
    this.fullIn = this.fullIn.map((n) => n - 1);
    if (this.fullIn.some((n) => n < 0) || (whole && this.pending)) {
      this.fullIn = this.fullIn.filter((n) => n >= 0);
      this.at = { tile: 0, row: 0, column: 0 };
      do this.advance(f, true);
      while (this.at.tile !== 0 || this.at.row !== 0);
      return;
    }
    for (let i = 0; i < slices; i++) this.advance(f);
  }

  /** Computes the next piece into the staging texture and copies it into the atlas. `all` takes as much at once as fits there. */
  private advance(f: FrameInfo, all = false) {
    const { eng, at } = this;
    const t = TILES[at.tile];
    const columns = all ? t.size : t.columns;
    const rows = all ? STAGING[1] : t.rows;
    const pass = f.encoder.beginComputePass({ label: 'bounce', timestampWrites: all ? undefined : eng.profiler.pass('bounce') });
    pass.setPipeline(this.pipes[t.kind]);
    pass.setBindGroup(0, eng.bind.frame);
    pass.setBindGroup(1, eng.bind.light);
    pass.setBindGroup(2, this.work, [this.slots.push([t.level, at.row, t.size, rows, at.column, columns], [0, 1, 2, 3, 4, 5])]);
    pass.dispatchWorkgroups(columns / 8, rows / 8);
    pass.end();
    // The gather step writes two tiles side by side.
    for (let i = 0; i < (t.kind === 'gather' ? 2 : 1); i++)
      f.encoder.copyTextureToTexture({ texture: this.staging, origin: [i * columns, 0] }, { texture: this.atlas, origin: [t.x + i * t.size + at.column, t.y + at.row] }, [columns, rows]);
    at.column += columns;
    if (at.column < t.size) return;
    at.column = 0;
    at.row += rows;
    if (at.row < t.size) return;
    at.row = 0;
    at.tile = (at.tile + 1) % TILES.length;
    if (at.tile === 0 && this.pending) this.pending--;
    // The gather step reads the mips of the outgoing light.
    if (TILES[at.tile].kind === 'gather' && t.kind === 'outgoing') this.mips(f);
  }

  private mips(f: FrameInfo) {
    const pass = f.encoder.beginComputePass({ label: 'bounce mips' });
    pass.setPipeline(this.pipes.atlasMip);
    for (const m of this.mipBinds) {
      pass.setBindGroup(0, m.bind);
      pass.dispatchWorkgroups(Math.ceil(m.w / 8), Math.ceil(m.h / 8));
    }
    pass.end();
  }
}

const level = (t: GPUTexture, i: number) => t.createView({ baseMipLevel: i, mipLevelCount: 1 });
const pyramid = (eng: Engine, label: string, size: number) => eng.texture(label, [size, size], 'r32float', 0, { mipLevelCount: Math.log2(size) + 1 });
