/** Loads public/world/hydro.json (docs/assets/vectors.md) and turns it into the tables the water shaders read. */
import type { Vec3 } from '../../game/state';

const STRIDE = 10;
/** Rows per fall in the table over height. Keep in sync with FALL_ROWS in common.wgsl. */
export const FALL_ROWS = 128;
/** vec4f per row of the static table. */
export const FALL_VECS = 3;

interface FallMeta {
  id: number; name: string | null; cls: number; flow: number; drop: number;
  lip: Vec3; foot: Vec3; out: [number, number]; start: number; count: number;
}
interface StreamMeta {
  id: number; name: string | null; kind: string; cls: number; flow: number; dry: boolean; start: number; count: number;
}
export interface Lake { name: string | null; y: number; area: number; rings: [number, number][][] }

export interface Burst { pos: Vec3; v: number; speed: number; width: number }
export interface Fall {
  id: number;
  name: string | null;
  flow: number;
  cls: number;
  lip: Vec3;
  foot: Vec3;
  drop: number;
  /** Bounding sphere for culling. */
  center: Vec3;
  radius: number;
  widthFoot: number;
  /** Seconds a parcel needs from the lip to the foot. */
  time: number;
  /** Where falling water hits rock, strongest first. The foot is always in it. */
  bursts: Burst[];
}

export interface Hydro {
  falls: Fall[];
  /** falls x FALL_ROWS x FALL_VECS vec4f: (x, z, radius, time) (fell, freeTime, standoff, speed) (nx, nz, free, y) */
  fallTable: Float32Array<ArrayBuffer>;
  segments: Segments;
  lakes: Lake[];
}

export interface Range { first: number; count: number }

/** Stream pieces, three vec4f per point so that a piece is point i and i + 1. */
export interface Segments {
  /** x, y, z, width | speed, slope, distance, flow class + 8 * river + 16 * end of line | flow direction x, z, wave phase, foam phase */
  points: Float32Array<ArrayBuffer>;
  /** Runs of points that are close together, for culling. */
  chunks: { fine: Range; coarse: Range; min: Vec3; max: Vec3; width: number; river: boolean }[];
}

async function bytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok || r.headers.get('content-type')?.includes('text/html')) throw new Error(`${url} is missing (HTTP ${r.status})`);
  const b = await r.arrayBuffer();
  const h = new Uint8Array(b, 0, 2);
  // Some servers unpack .gz on the way, some do not.
  if (h[0] !== 0x1f || h[1] !== 0x8b) return b;
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
export const loadBytes = bytes;

export async function loadHydro(): Promise<Hydro> {
  const meta = JSON.parse(new TextDecoder().decode(await bytes('/world/hydro.json'))) as {
    stride: number; bin: string; falls: FallMeta[]; streams: StreamMeta[]; lakes: Lake[];
  };
  if (meta.stride !== STRIDE) throw new Error(`hydro.json has stride ${meta.stride}, expected ${STRIDE}`);
  const data = new Float32Array(await bytes(`/world/${meta.bin}`));
  const fallTable = new Float32Array(meta.falls.length * FALL_ROWS * FALL_VECS * 4);
  const falls = meta.falls.map((f, i) => buildFall(f, data, fallTable.subarray(i * FALL_ROWS * FALL_VECS * 4)));
  return { falls, fallTable, segments: buildSegments(meta.streams, data), lakes: meta.lakes };
}

function buildFall(m: FallMeta, data: Float32Array, out: Float32Array): Fall {
  const n = m.count;
  const P = (i: number, c: number) => data[(m.start + i) * STRIDE + c];
  // Height, metres fallen and seconds flown since the water last touched rock.
  const y = new Float64Array(n), fell = new Float64Array(n), air = new Float64Array(n);
  const bursts: Burst[] = [];
  y[0] = P(0, 1);
  let radius = 0;
  for (let i = 1; i < n; i++) {
    y[i] = Math.min(P(i, 1), y[i - 1] - 1e-4);
    const free = P(i, 7) > 0.5;
    const dt = Math.max(P(i, 6) - P(i - 1, 6), 0);
    fell[i] = free ? fell[i - 1] + y[i - 1] - y[i] : Math.max(fell[i - 1] - 2.5 * dt * P(i, 4), 0);
    air[i] = free ? air[i - 1] + dt : Math.max(air[i - 1] - 3 * dt, 0);
    if (!free && P(i - 1, 7) > 0.5 && P(i - 1, 4) > 5 && fell[i - 1] > 4)
      bursts.push({ pos: [P(i, 0), P(i, 1), P(i, 2)], v: 0, speed: P(i - 1, 4), width: P(i - 1, 3) });
  }
  const last = n - 1;
  const top = y[0];
  const drop = Math.max(top - y[last], 1);
  // The foot bursts too, unless the water already ran out on a slope.
  bursts.push({ pos: [P(last, 0), P(last, 1), P(last, 2)], v: 1, speed: Math.max(P(last, 4) * (P(last, 7) > 0.5 || fell[last] > 3 ? 1 : 0.6), 3), width: P(last, 3) });
  for (const b of bursts) b.v = Math.min((top - b.pos[1]) / drop, 1);
  bursts.sort((a, b) => b.speed * b.speed * b.width - a.speed * a.speed * a.width);

  // Which way the wall faces, averaged over a third of the height: at the foot the ground turns every way.
  const face = (i: number): [number, number] => {
    let x = m.out[0], z = m.out[1];
    for (let j = 0; j < n; j++) {
      const w = Math.exp(-(((y[j] - y[i]) / (0.17 * drop)) ** 2)) * (P(j, 7) > 0.5 && P(j, 5) > 12 ? 0.05 : 1) * (3 / n);
      x += P(j, 8) * w;
      z += P(j, 9) * w;
    }
    const l = Math.hypot(x, z) || 1;
    return [x / l, z / l];
  };
  const faces = Array.from({ length: n }, (_, i) => face(i));
  let k = 1;
  for (let r = 0; r < FALL_ROWS; r++) {
    const h = top - (r / (FALL_ROWS - 1)) * drop;
    while (k < last && y[k] > h) k++;
    const a = Math.min(Math.max((y[k - 1] - h) / (y[k - 1] - y[k]), 0), 1);
    const mix = (c: number) => P(k - 1, c) * (1 - a) + P(k, c) * a;
    const lerp = (s: Float64Array) => s[k - 1] * (1 - a) + s[k] * a;
    out.set([mix(0), mix(2), mix(3) / 2, mix(6), lerp(fell), lerp(air), mix(5), mix(4),
      faces[k - 1][0] * (1 - a) + faces[k][0] * a, faces[k - 1][1] * (1 - a) + faces[k][1] * a, mix(7), h], r * FALL_VECS * 4);
    radius = Math.max(radius, Math.hypot(mix(0) - (P(0, 0) + P(last, 0)) / 2, h - (top - drop / 2), mix(2) - (P(0, 2) + P(last, 2)) / 2) + mix(3));
  }
  return {
    id: m.id, name: m.name, flow: m.flow, cls: m.cls, lip: m.lip, foot: m.foot, drop,
    center: [(P(0, 0) + P(last, 0)) / 2, top - drop / 2, (P(0, 2) + P(last, 2)) / 2], radius: radius + 12,
    widthFoot: P(last, 3), time: P(last, 6), bursts: bursts.slice(0, 3),
  };
}

/** Length of a standing wave in metres, 2 pi v^2 / g with the surface 1.75 times faster than the mean. Same as in layer.wgsl. */
const waveLength = (speed: number) => Math.min(Math.max(0.64 * (1.75 * speed) ** 2, 0.4), 7);
/** Size of one tile of the foam pattern in metres. Same as in layer.wgsl. */
const foamSize = (width: number) => Math.min(Math.max(width * 0.5, 0.9), 3.4);

function buildSegments(streams: StreamMeta[], data: Float32Array): Segments {
  const pts: number[] = [];
  const chunks: Segments['chunks'] = [];
  // Where the bigger waters run, in cells of 8 m: a brook ends at the edge of the river it flows into.
  const cells = new Map<number, number[]>();
  const cell = (x: number, z: number) => Math.floor(x / 8) * 100003 + Math.floor(z / 8);
  const inBigger = (x: number, z: number) => {
    for (let i = -2; i <= 2; i++)
      for (let j = -2; j <= 2; j++)
        for (const k of cells.get(cell(x + i * 8, z + j * 8)) ?? []) {
          const o = k * STRIDE;
          if (Math.hypot(data[o] - x, data[o + 2] - z) < data[o + 3] * 0.42) return true;
        }
    return false;
  };
  for (const s of [...streams].sort((a, b) => Number(b.kind === 'river') - Number(a.kind === 'river') || b.flow - a.flow)) {
    if (s.dry && s.flow < 0.02) continue;
    const river = s.kind === 'river';
    const swallowed = new Uint8Array(s.count);
    for (let i = 0; i < s.count; i++) swallowed[i] = inBigger(data[(s.start + i) * STRIDE], data[(s.start + i) * STRIDE + 2]) ? 1 : 0;
    // The last points of some brooks were snapped onto the river they join: they jump to and fro and have its width.
    for (let i = 1; i < s.count; i++) {
      const a = (s.start + i - 1) * STRIDE, b = a + STRIDE, c = (s.start + Math.max(i - 14, 0)) * STRIDE;
      const jump = Math.hypot(data[b] - data[a], data[b + 2] - data[a + 2]) > 9;
      const swollen = i > s.count - 24 && data[b + 3] > 2.2 * Math.max(data[c + 3], 0.8);
      if (jump || swollen) swallowed[i] = swallowed[i - 1] = 1;
    }
    const P = (i: number, c: number) => data[(s.start + i) * STRIDE + c];
    // Patterns change their size along the stream with speed and width. Their phase is the integral of 1 / size: dividing
    // the distance itself by a varying size would tear them apart.
    const wave = new Float64Array(s.count), foam = new Float64Array(s.count);
    for (let i = 1; i < s.count; i++) {
      const ds = Math.max(P(i, 6) - P(i - 1, 6), 0);
      wave[i] = wave[i - 1] + (ds / 2) * (1 / waveLength(P(i, 4)) + 1 / waveLength(P(i - 1, 4)));
      foam[i] = foam[i - 1] + (ds / 2) * (1 / foamSize(P(i, 3)) + 1 / foamSize(P(i - 1, 3)));
    }
    // Open water only: culverts and the parts that fall through the air are left out.
    let i = 0;
    while (i < s.count) {
      while (i < s.count && (P(i, 7) > 0.5 || swallowed[i])) i++;
      let e = i;
      while (e + 1 < s.count && P(e + 1, 7) < 0.5 && !swallowed[e + 1]) e++;
      if (e > i) addRun(i, e);
      i = e + 1;
    }
    if (Math.max(P(0, 3), P(s.count - 1, 3)) > 2)
      for (let k = 0; k < s.count; k++) {
        const c = cell(P(k, 0), P(k, 2));
        (cells.get(c) ?? cells.set(c, []).get(c)!).push(s.start + k);
      }
    function addRun(a: number, b: number) {
      const CH = 160; // about 160 to 640 m of stream, cut at the same places for both levels of detail
      for (let c = a; c < b; c += CH) {
        const end = Math.min(c + CH, b);
        const min: Vec3 = [1e9, 1e9, 1e9], max: Vec3 = [-1e9, -1e9, -1e9];
        let width = 0;
        for (let j = c; j <= end; j++) {
          const w = P(j, 3);
          width = Math.max(width, w);
          for (let d = 0; d < 3; d++) {
            min[d] = Math.min(min[d], P(j, d) - w - 3);
            max[d] = Math.max(max[d], P(j, d) + w + 3);
          }
        }
        chunks.push({ fine: line(c, end, river ? 6 : 10, 0.12, 0.2), coarse: line(c, end, 60, 0.7, 0.55), min, max, width, river });
      }
    }
    /** Adds points a .. b without those on straight, even reaches. Returns the range of the pieces between them. */
    function line(a: number, b: number, longest: number, aside: number, tall: number): Range {
      const first = pts.length / 12;
      const put = (j: number, last: boolean) =>
        pts.push(P(j, 0), P(j, 1), P(j, 2), P(j, 3), P(j, 4), P(j, 5), P(j, 6), s.cls + (river ? 8 : 0) + (last ? 16 : 0), P(j, 8), P(j, 9), wave[j], foam[j]);
      put(a, false);
      let from = a;
      for (let j = a + 1; j < b; j++) {
        // Would the straight line from the last point to the next one leave out something?
        let bad = P(j + 1, 6) - P(from, 6) > longest;
        for (let k = from + 1; k <= j && !bad; k++) {
          const t = (P(k, 6) - P(from, 6)) / Math.max(P(j + 1, 6) - P(from, 6), 1e-3);
          const off = Math.hypot(P(k, 0) - P(from, 0) - (P(j + 1, 0) - P(from, 0)) * t, P(k, 2) - P(from, 2) - (P(j + 1, 2) - P(from, 2)) * t);
          bad = off > aside * Math.max(P(k, 3), 1) || Math.abs(P(k, 1) - P(from, 1) - (P(j + 1, 1) - P(from, 1)) * t) > tall;
        }
        if (bad) {
          put(j, false);
          from = j;
        }
      }
      put(b, true);
      return { first, count: pts.length / 12 - first - 1 };
    }
  }
  return { points: new Float32Array(pts), chunks };
}
