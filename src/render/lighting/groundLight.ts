import type { Engine, FrameInfo } from '../../engine/engine';
import { LEAN } from '../../engine/lean';
import { cliffDefines, type CliffFloor } from './cliffFloor';
import { Slots, store, tex } from './slots';

const PYR = 2048;
/** The upper part of the horizon map: 4 m per texel over L1, 8 m on phones. */
const FINE = LEAN ? 2048 : 4096;
const ATLAS: [number, number] = [2048, 4096];
const ATLAS_MIPS = 9;
const STAGING_ROWS = 256;
const HORIZON: [number, number] = [FINE, FINE * 1.25];

/** Every round adds one bounce. Most of what leaves the ground meets the sky, so six are plenty even for fresh snow. */
const ROUNDS = 6;

/** One tile of the bounce atlas (see api.wgsl). `rows` per frame while nothing special happens. */
interface Tile {
  kind: 'outgoing' | 'gather';
  level: 1 | 2;
  size: number;
  /** Width of the staging area in texels: the gather step writes two tiles side by side. */
  width: number;
  x: number;
  y: number;
  rows: number;
}
const TILES: Tile[] = [
  { kind: 'outgoing', level: 1, size: 2048, width: 2048, x: 0, y: 0, rows: 64 },
  { kind: 'outgoing', level: 2, size: 1024, width: 1024, x: 0, y: 3072, rows: 64 },
  { kind: 'gather', level: 1, size: 1024, width: 2048, x: 0, y: 2048, rows: 8 },
  { kind: 'gather', level: 2, size: 512, width: 1024, x: 1024, y: 3072, rows: 16 },
];

/** Horizon map (once per set of height rasters) and the light bouncing between the landscape (a little every frame). */
export class GroundLight {
  private slots: Slots;
  private horizon: GPUTexture;
  private atlas: GPUTexture;
  private staging: GPUTexture;
  private pyr: GPUTexture[];
  private pipes!: Record<'base' | 'mip' | 'horizon' | 'soften' | 'outgoing' | 'gather' | 'atlasMip', GPUComputePipeline>;
  private layouts!: Record<'base' | 'mip' | 'horizon' | 'soften' | 'work' | 'atlasMip', GPUBindGroupLayout>;
  private work!: GPUBindGroup;
  private mipBinds!: GPUBindGroup[];
  /** Position in the endless round over TILES. */
  private at = { tile: 0, row: 0 };
  private fullIn: number[] = [];
  /** Whole rounds left until the light has gone back and forth often enough. In flight only those of refresh() count, the rest comes slice by slice. */
  pending = ROUNDS;
  private floor!: CliffFloor;

  constructor(private eng: Engine) {
    this.slots = new Slots(eng, 'ground light jobs', 256);
    this.horizon = eng.texture('horizon map', HORIZON, 'rgba8unorm');
    this.atlas = eng.texture('bounce atlas', ATLAS, 'rgba16float', 0, { mipLevelCount: ATLAS_MIPS });
    this.staging = eng.texture('bounce staging', [2048, STAGING_ROWS], 'rgba16float');
    this.pyr = [1, 2].map((l) => eng.texture(`height pyramid L${l}`, [PYR, PYR], 'r32float', 0, { mipLevelCount: Math.log2(PYR) + 1 }));
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const L = (...entries: GPUBindGroupLayoutEntry[]) => d.createBindGroupLayout({ entries });
    this.layouts = {
      base: L(Slots.layout, store(1, 'r32float'), tex(2, 'unfilterable-float')),
      mip: L(Slots.layout, store(1, 'r32float'), tex(2, 'unfilterable-float')),
      horizon: L(Slots.layout, store(1, 'rgba8unorm'), tex(2), tex(3), tex(4)),
      soften: L(Slots.layout, store(1, 'rgba8unorm'), tex(2)),
      work: L(Slots.layout, store(1, 'rgba16float'), tex(2), tex(3)),
      atlasMip: L(Slots.layout, store(1, 'rgba16float'), tex(2)),
    };
    const { frame, light } = eng.layouts;
    const defines = await cliffDefines();
    const pipe = (label: string, file: string, define: string, ...groups: GPUBindGroupLayout[]) =>
      d.createComputePipelineAsync({ label, layout: eng.pipelineLayout(...groups), compute: { module: eng.shader(`render/lighting/${file}.wgsl`, { [define]: true, ...defines }) } });
    const [base, mip, horizon, soften, outgoing, gather, atlasMip] = await Promise.all([
      pipe('height pyramid base', 'horizon', 'BASE', frame, this.layouts.base),
      pipe('height pyramid mip', 'horizon', 'MIP', frame, this.layouts.mip),
      pipe('horizon map', 'horizon', 'HORIZON', frame, this.layouts.horizon),
      pipe('horizon soften', 'horizon', 'SOFTEN', frame, this.layouts.soften),
      pipe('bounce outgoing', 'bounce', 'OUTGOING', frame, light, this.layouts.work),
      pipe('bounce gather', 'bounce', 'GATHER', frame, light, this.layouts.work),
      pipe('bounce mip', 'bounce', 'MIP', this.layouts.atlasMip),
    ]);
    this.pipes = { base, mip, horizon, soften, outgoing, gather, atlasMip };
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
    const level = (t: GPUTexture, i: number) => t.createView({ baseMipLevel: i, mipLevelCount: 1 });
    this.mipBinds = Array.from({ length: ATLAS_MIPS - 1 }, (_, i) =>
      d.createBindGroup({ layout: this.layouts.atlasMip, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: level(this.atlas, i + 1) }, { binding: 2, resource: level(this.atlas, i) }] }));
    eng.setShared('horizon', this.horizon.createView());
    eng.setShared('bounce', this.atlas.createView());
  }

  /** Height rasters changed: rebuild everything that depends on the shape of the land. */
  rebuild() {
    const { eng } = this;
    const d = eng.device;
    this.slots.begin();
    const level = (t: GPUTexture, i: number) => t.createView({ baseMipLevel: i, mipLevelCount: 1 });
    const fine = eng.texture('heights 4 m', [FINE, FINE], 'r32float');
    const enc = d.createCommandEncoder({ label: 'horizon' });
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, eng.bind.frame);
    const base = (t: GPUTexture, lv: number, size: number) => {
      pass.setPipeline(this.pipes.base);
      pass.setBindGroup(1, d.createBindGroup({ layout: this.layouts.base, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: level(t, 0) }, { binding: 2, resource: this.floor.texture.createView() }] }), [this.slots.push([lv, 0, size, 0], [0, 1, 2, 3])]);
      pass.dispatchWorkgroups(size / 8, size / 8);
    };
    base(fine, 1, FINE);
    this.pyr.forEach((t, i) => {
      base(t, i + 1, PYR);
      pass.setPipeline(this.pipes.mip);
      const none = this.slots.push([0]);
      for (let m = 1; m < t.mipLevelCount; m++) {
        pass.setBindGroup(1, d.createBindGroup({ layout: this.layouts.mip, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: level(t, m) }, { binding: 2, resource: level(t, m - 1) }] }), [none]);
        const n = Math.ceil((PYR >> m) / 8);
        pass.dispatchWorkgroups(n, n);
      }
    });
    pass.end();
    eng.queue.submit([enc.finish()]);

    // Several short submissions, so that the browser stays responsive.
    const raw = eng.texture('horizon raw', HORIZON, 'rgba8unorm');
    const bind = d.createBindGroup({
      layout: this.layouts.horizon,
      entries: [
        { binding: 0, resource: this.slots.resource }, { binding: 1, resource: raw.createView() },
        { binding: 2, resource: this.pyr[0].createView() }, { binding: 3, resource: this.pyr[1].createView() }, { binding: 4, resource: fine.createView() },
      ],
    });
    const slice = (lv: number, size: number, y0: number, rows: number) => {
      const e = d.createCommandEncoder({ label: 'horizon' });
      const p = e.beginComputePass();
      p.setPipeline(this.pipes.horizon);
      p.setBindGroup(0, eng.bind.frame);
      p.setBindGroup(1, bind, [this.slots.push([lv, y0, size, 0], [0, 1, 2, 3])]);
      p.dispatchWorkgroups(size / 8, rows / 8);
      p.end();
      eng.queue.submit([e.finish()]);
    };
    for (let y = 0; y < FINE; y += 64) slice(1, FINE, y, 64);
    for (let y = 0; y < FINE / 4; y += 256) slice(2, FINE / 4, y, 256);

    const soften = d.createCommandEncoder({ label: 'horizon soften' });
    const p = soften.beginComputePass();
    p.setPipeline(this.pipes.soften);
    p.setBindGroup(0, eng.bind.frame);
    const both = d.createBindGroup({ layout: this.layouts.soften, entries: [{ binding: 0, resource: this.slots.resource }, { binding: 1, resource: this.horizon.createView() }, { binding: 2, resource: raw.createView() }] });
    for (const [lv, size] of [[1, FINE], [2, FINE / 4]]) {
      p.setBindGroup(1, both, [this.slots.push([lv, 0, size, 0], [0, 1, 2, 3])]);
      p.dispatchWorkgroups(size / 8, size / 8);
    }
    p.end();
    eng.queue.submit([soften.finish()]);
    fine.destroy();
    raw.destroy();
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
    if (!whole) this.pending = Math.min(this.pending, this.fullIn.length);
    this.fullIn = this.fullIn.map((n) => n - 1);
    if (this.fullIn.some((n) => n < 0) || (whole && this.pending)) {
      this.fullIn = this.fullIn.filter((n) => n >= 0);
      this.at = { tile: 0, row: 0 };
      // Each part on its own: a submission that keeps the GPU too long costs the page its device.
      do {
        const e = this.eng.device.createCommandEncoder({ label: 'bounce' });
        this.advance(e, STAGING_ROWS);
        this.eng.queue.submit([e.finish()]);
      } while (this.at.tile !== 0 || this.at.row !== 0);
      return;
    }
    for (let i = 0; i < slices; i++) this.advance(f.encoder);
  }

  /** Computes the next slice into the staging texture and copies it into the atlas. */
  private advance(encoder: GPUCommandEncoder, rows?: number) {
    const { eng, at } = this;
    const t = TILES[at.tile];
    const n = Math.min(rows ?? t.rows, t.size - at.row);
    const pass = encoder.beginComputePass({ label: 'bounce', timestampWrites: rows ? undefined : eng.profiler.pass(`bounce ${t.kind}`) });
    pass.setPipeline(this.pipes[t.kind]);
    pass.setBindGroup(0, eng.bind.frame);
    pass.setBindGroup(1, eng.bind.light);
    pass.setBindGroup(2, this.work, [this.slots.push([t.level, at.row, t.size, n], [0, 1, 2, 3])]);
    pass.dispatchWorkgroups(t.size / 8, Math.ceil(n / 8));
    pass.end();
    encoder.copyTextureToTexture({ texture: this.staging }, { texture: this.atlas, origin: [t.x, t.y + at.row] }, [t.width, n]);
    if (t.kind === 'outgoing') this.mips(encoder, t, at.row, n);
    at.row += n;
    if (at.row < t.size) return;
    at.row = 0;
    at.tile = (at.tile + 1) % TILES.length;
    if (at.tile === 0 && this.pending) this.pending--;
  }

  /** The gather step reads the mips of the outgoing light: those of the rows just finished, the smallest ones with the last rows. */
  private mips(encoder: GPUCommandEncoder, t: Tile, row: number, rows: number) {
    const last = row + rows === t.size;
    const pass = encoder.beginComputePass({ label: 'bounce mips' });
    pass.setPipeline(this.pipes.atlasMip);
    this.mipBinds.forEach((bind, i) => {
      const m = i + 1;
      const whole = rows >> m === 0;
      if (whole && !last) return;
      const [y, n] = whole ? [0, t.size >> m] : [row >> m, rows >> m];
      pass.setBindGroup(0, bind, [this.slots.push([t.level, (t.y >> m) + y, t.size >> m, n], [0, 1, 2, 3])]);
      pass.dispatchWorkgroups(Math.ceil((t.size >> m) / 8), Math.ceil(n / 8));
    });
    pass.end();
  }
}
