import {
  type AssetProgress,
  type HeightLevelInfo,
  loadColorLevel,
  loadHeightLevel,
  loadJSON,
  loadSurfaceLevel,
  type Peaks,
  type TileLevel,
} from './assets';
import type { ExitFile } from '../game/exits';
import { GradualEncoder } from './assets/gradual';
import { Photo, PHOTO } from './photo';

/**
 * World rasters: heights, aerial colour and surface classes at four nested levels, on the GPU and partly on the CPU.
 * See docs/BRIEF.md for the frame and extents.
 */
export interface LevelDesc {
  name: 'L0' | 'L1' | 'L2' | 'L3';
  /** abs x, z of the north-west corner. */
  x0: number;
  z0: number;
  /** Extent in metres. */
  size: number;
  /** Height raster cell size and sample count per side. */
  cell: number;
  samples: number;
}

export const LEVELS: readonly LevelDesc[] = [
  { name: 'L0', x0: -4608, z0: -4096, size: 8192, cell: 1, samples: 8192 },
  { name: 'L1', x0: -8192, z0: -8192, size: 16384, cell: 2, samples: 8192 },
  { name: 'L2', x0: -32768, z0: -32768, size: 65536, cell: 16, samples: 4096 },
  { name: 'L3', x0: -131072, z0: -131072, size: 262144, cell: 64, samples: 4096 },
];

export interface HeightRaster {
  /** Row-major u16 samples, row 0 north. */
  data: Uint16Array;
  samples: number;
  min: number;
  max: number;
  /** Highest sample per block, ready for SimWorld. */
  peaks?: Peaks;
}

/** One raster in a manifest under public/world/. */
type Raster<T = TileLevel> = T & { bytes: number };
/** heights.json, imagery.json and far.json: levels.<name>.<kind>. vectors.json adds `overlay`. */
interface Manifest {
  levels?: Record<string, { height?: Raster<HeightLevelInfo>; color?: Raster; surf?: Raster }>;
}
interface OverlayManifest {
  overlay?: { levels: Record<string, TileLevel> };
}

/** Class 255 in an overlay raster leaves the class below untouched. */
const NO_OVERRIDE = 255;

export class World {
  height: GPUTexture[];
  /** Level 0 is the atlas of `photo`. */
  color: GPUTexture[];
  photo?: Photo;
  surf: GPUTexture[];
  /** Lowest and highest height per block, see HeightLevel.minmax in ./assets/heights.ts. Null until loaded. */
  bounds: (GPUTexture | null)[] = [null, null, null, null];
  /** CPU copies for physics and culling. */
  rasters: (HeightRaster | null)[] = [null, null, null, null];
  classes: (Uint8Array | null)[] = [null, null, null, null];
  private begin!: () => void;
  /** Resolves when load() has asked for its files. */
  readonly asked = new Promise<void>((done) => (this.begin = done));

  constructor(private device: GPUDevice) {
    const one = (label: string, format: GPUTextureFormat, data: ArrayBufferView<ArrayBuffer>, bytesPerRow: number) => {
      const t = device.createTexture({ label, size: [1, 1], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      device.queue.writeTexture({ texture: t }, data, { bytesPerRow }, [1, 1]);
      return t;
    };
    this.height = LEVELS.map((l) => one(`height ${l.name} default`, 'r32float', new Float32Array([0]), 4));
    this.color = LEVELS.map((l) => one(`color ${l.name} default`, 'rgba8unorm-srgb', new Uint8Array([110, 115, 100, 255]), 4));
    this.surf = LEVELS.map((l) => one(`surf ${l.name} default`, 'r8uint', new Uint8Array([0]), 4));
  }

  /** Loads everything the manifests list. A missing manifest leaves its levels empty. */
  async load(progress: AssetProgress): Promise<void> {
    const [heights, imagery, far, vectors] = await Promise.all([
      manifest<Manifest>('heights.json'), manifest<Manifest>('imagery.json'), manifest<Manifest>('far.json'), manifest<OverlayManifest>('vectors.json'),
    ]);
    const find = <K extends 'height' | 'color' | 'surf'>(level: string, kind: K) => {
      for (const m of [heights, imagery, far]) {
        const entry = m?.levels?.[level];
        if (entry?.[kind]) return entry[kind];
        // heights.json describes its only raster directly on the level.
        if (kind === 'height' && entry && 'tiles' in entry) return entry as unknown as Raster<HeightLevelInfo>;
      }
      return undefined;
    };
    const jobs: Promise<unknown>[] = [];
    LEVELS.forEach((l, i) => {
      const h = find(l.name, 'height');
      if (h) jobs.push(progress.watch(`height ${l.name}`, h.bytes, (p) => loadHeightLevel(this.device, h, p, { label: `height ${l.name}` }).then((r) => {
        this.height[i] = r.texture;
        this.bounds[i] = r.minmax;
        this.rasters[i] = { data: r.cpu, samples: r.size, min: r.min, max: r.max, peaks: r.peaks };
      })));
      const c = find(l.name, 'color');
      if (c && !i) jobs.push(Promise.all([GradualEncoder.create(this.device, { format: 'bc7-opaque', srgb: true, size: PHOTO.texels, mips: PHOTO.mips }), loadJSON<ExitFile>('exits.json').catch(() => null)]).then(([encoder, exits]) => {
        this.photo = new Photo(this.device, c, encoder);
        this.color[0] = this.photo.texture;
        const first = exits?.exits.find((e) => e.id === exits.start);
        if (first) this.photo.expect([first.x, first.y, first.z]);
      }));
      else if (c) jobs.push(progress.watch(`color ${l.name}`, c.bytes, (onProgress) => loadColorLevel(this.device, c, { onProgress, label: `color ${l.name}` }).then((t) => { this.color[i] = t; })));
      const s = find(l.name, 'surf');
      if (s) jobs.push(progress.watch(`surface ${l.name}`, s.bytes, (p) => this.loadSurface(i, s, vectors?.overlay?.levels[l.name], p)));
    });
    this.begin();
    await Promise.all(jobs);
  }

  /** Surface classes with roads, water and buildings drawn over them. */
  private async loadSurface(level: number, base: TileLevel, overlay: TileLevel | undefined, onProgress: (a: number, b: number) => void) {
    const label = `surface ${LEVELS[level].name}`;
    const [s, o] = await Promise.all([
      loadSurfaceLevel(this.device, base, onProgress, { label }),
      overlay && loadSurfaceLevel(this.device, overlay, undefined, { label: `${label} overlay` }),
    ]);
    if (o) {
      const rows = 256;
      for (let y = 0; y < s.size; y += rows) {
        const from = y * s.size;
        const to = Math.min(s.cpu.length, from + rows * s.size);
        for (let i = from; i < to; i++) if (o.cpu[i] !== NO_OVERRIDE) s.cpu[i] = o.cpu[i];
        this.device.queue.writeTexture({ texture: s.texture, origin: [0, y] }, s.cpu.subarray(from, to) as Uint8Array<ArrayBuffer>, { bytesPerRow: s.size }, [s.size, (to - from) / s.size]);
        await new Promise((r) => setTimeout(r));
      }
      o.texture.destroy();
    }
    this.surf[level] = s.texture;
    this.classes[level] = s.cpu;
  }

  /** Packs array<WorldLevel, 4> into the frame uniform. */
  writeLevels(a: Float32Array, offset: number) {
    LEVELS.forEach((l, i) => {
      const r = this.rasters[i];
      a.set([l.x0, l.z0, 1 / l.size, r ? l.size / r.samples : l.cell, r ? r.min : 0, r ? r.max - r.min : 0, r ? 1 : 0, l.size], offset + i * 8);
    });
  }

  /** Bilinear ground elevation on the CPU from the finest level that covers the point. */
  heightAt(x: number, z: number): number {
    for (let i = 0; i < LEVELS.length; i++) {
      const r = this.rasters[i];
      if (!r) continue;
      const l = LEVELS[i];
      const n = r.samples;
      const u = ((x - l.x0) / l.size) * n - 0.5;
      const v = ((z - l.z0) / l.size) * n - 0.5;
      if (u < 0 || v < 0 || u >= n - 1 || v >= n - 1) continue;
      const iu = Math.floor(u);
      const iv = Math.floor(v);
      const fu = u - iu;
      const fv = v - iv;
      const k = iv * n + iu;
      const d = r.data;
      const h = (d[k] * (1 - fu) + d[k + 1] * fu) * (1 - fv) + (d[k + n] * (1 - fu) + d[k + n + 1] * fu) * fv;
      return r.min + (h / 65535) * (r.max - r.min);
    }
    return 0;
  }
}

/** Null when the file is missing: its levels stay empty and the rest still works. */
async function manifest<T>(file: string): Promise<T | null> {
  try {
    return await loadJSON<T>(file);
  } catch {
    return null;
  }
}
