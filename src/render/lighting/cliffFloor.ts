import type { Engine } from '../../engine/engine';
import { LEVELS } from '../../engine/world';

/** Air under a roof counts from this height on. Smaller notches and pockets stay solid. */
const GAP = 4;
/** Marks cells where the height raster is right. */
export const NO_FLOOR = -1e5;

interface Manifest {
  sdf?: { file: string; cell: number; samples: number; stride: number; range: number; i0: number; k0: number; nx: number; nz: number; slots: number; count: number };
}
interface Place { x: number; y: number; w: number; h: number; sdf: NonNullable<Manifest['sdf']> }
/** Without cliff data the floor lies outside the raster. */
const NOWHERE = -1e6;
/** Constants of cliff_floor.wgsl. */
export const cliffDefines = async () => {
  const place = await CliffFloor.place();
  return { CLIFF_X: place?.x ?? NOWHERE, CLIFF_Y: place?.y ?? NOWHERE };
};

/**
 * The height raster knows one height per point, so an overhanging wall hangs like a curtain in front of the real rock and would
 * keep sun and sky off it. This holds the lowest ground of every column at the laser-scanned walls (the slab under the roof,
 * not the plateau above) on the L1 raster grid, taken from the coarse field of docs/assets/cliffs.md. The roof itself is in
 * the shadow cascades, as real geometry.
 */
export class CliffFloor {
  private constructor(
    /** First cell and size of the covered part of the L1 raster. */
    readonly x: number,
    readonly y: number,
    readonly width: number,
    readonly height: number,
    readonly data: Float32Array<ArrayBuffer>,
    readonly texture: GPUTexture,
  ) {}

  private static manifest?: Promise<Place | null>;
  /** Where the floor lies on the L1 raster, a constant of the shaders. */
  static place(): Promise<Place | null> {
    return (this.manifest ??= (async () => {
      const res = await fetch('/world/cliffs.json');
      const sdf = res.ok && res.headers.get('content-type')?.includes('json') ? ((await res.json()) as Manifest).sdf : undefined;
      if (!sdf) return null;
      const l = LEVELS[1];
      const brick = sdf.stride * sdf.cell;
      const cell = l.size / l.samples;
      const first = (from: number, origin: number) => Math.ceil((from - origin) / cell - 0.5);
      const x = first(sdf.i0 * brick, l.x0);
      const y = first(sdf.k0 * brick, l.z0);
      return { x, y, w: first((sdf.i0 + sdf.nx) * brick, l.x0) - x, h: first((sdf.k0 + sdf.nz) * brick, l.z0) - y, sdf };
    })().catch(() => null));
  }

  /** Without cliff data the result covers nothing, and everything falls back to the raster. */
  static async load(eng: Engine): Promise<CliffFloor> {
    const upload = (x: number, y: number, w: number, h: number, data: Float32Array<ArrayBuffer>) => {
      const t = eng.texture('cliff floor', [w, h], 'r32float', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
      eng.queue.writeTexture({ texture: t }, data, { bytesPerRow: w * 4 }, [w, h]);
      return new CliffFloor(x, y, w, h, data, t);
    };
    const place = await this.place();
    const none = () => upload(place?.x ?? NOWHERE, place?.y ?? NOWHERE, 1, 1, new Float32Array([NO_FLOOR]));
    try {
      if (!place) return none();
      const { x, y, w, h, sdf: m } = place;
      const packed = await fetch(`/world/${m.file}`);
      if (!packed.ok || !packed.body) return none();
      const raw = await gunzip(await packed.arrayBuffer());
      const l = LEVELS[1];
      const cell = l.size / l.samples;
      const data = new Float32Array(w * h);
      const floor = columnFloor(raw, m);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) data[j * w + i] = floor(l.x0 + (x + i + 0.5) * cell, l.z0 + (y + j + 0.5) * cell);
      return upload(x, y, w, h, data);
    } catch (e) {
      console.warn('[lighting] no cliff floor:', e);
      return none();
    }
  }

  /** Lowest ground at a point, or null where the height raster is right. */
  at(px: number, pz: number): number | null {
    const l = LEVELS[1];
    const cell = l.size / l.samples;
    const i = Math.floor((px - l.x0) / cell) - this.x;
    const j = Math.floor((pz - l.z0) / cell) - this.y;
    if (i < 0 || j < 0 || i >= this.width || j >= this.height) return null;
    const v = this.data[j * this.width + i];
    return v > NO_FLOOR ? v : null;
  }
}

/** The server may already have unpacked the file (Content-Encoding), so look at the bytes instead of trusting the name. */
async function gunzip(data: ArrayBuffer): Promise<ArrayBuffer> {
  const head = new Uint8Array(data, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return data;
  return new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

/** Climbs a column of the coarse distance field from below until rock ends and at least GAP metres of air follow. */
function columnFloor(raw: ArrayBuffer, m: NonNullable<Manifest['sdf']>) {
  const c = m.nx * m.nz;
  const column = new Uint32Array(raw, 0, c + 1);
  const lowest = new Int32Array(raw, 4 * (c + 1), c);
  const slot = new Int32Array(raw, 4 * (2 * c + 1), m.slots);
  const samples = new Int8Array(raw, 4 * (2 * c + 1 + m.slots));
  const n = m.samples;
  const brick = m.stride * m.cell;
  const scale = m.range / 127;

  return (x: number, z: number): number => {
    const i = Math.floor(x / brick);
    const k = Math.floor(z / brick);
    const col = (k - m.k0) * m.nx + (i - m.i0);
    if (i < m.i0 || k < m.k0 || i >= m.i0 + m.nx || k >= m.k0 + m.nz) return NO_FLOOR;
    const from = column[col];
    const count = column[col + 1] - from;
    if (!count) return NO_FLOOR;
    const u = (x - i * brick) / m.cell;
    const w = (z - k * brick) / m.cell;
    const a = Math.min(Math.floor(u), n - 2);
    const f = Math.min(Math.floor(w), n - 2);
    const fu = u - a;
    const fw = w - f;
    let before = -m.range;
    let ground = NO_FLOOR;
    // Returns true when the ground is settled: enough air above it.
    const step = (y: number, d: number): boolean => {
      if (d >= 0 && before < 0) ground = y - (m.cell * d) / Math.max(d - before, 1e-6);
      else if (d < 0) ground = NO_FLOOR;
      before = d;
      return ground > NO_FLOOR && y - ground >= GAP;
    };
    for (let q = 0; q < count; q++) {
      const y0 = (lowest[col] + q) * brick;
      const b = slot[from + q];
      for (let v = q ? 1 : 0; v < n; v++) {
        let d = b === -1 ? m.range : -m.range;
        if (b >= 0) {
          const o = b * n * n * n + a + n * (v + n * f);
          const p = o + n * n;
          d = ((samples[o] * (1 - fu) + samples[o + 1] * fu) * (1 - fw) + (samples[p] * (1 - fu) + samples[p + 1] * fu) * fw) * scale;
        }
        if (step(y0 + v * m.cell, d)) return ground;
      }
    }
    // Everything above the last brick is air.
    return ground > NO_FLOOR ? ground : (lowest[col] + count) * brick;
  };
}
