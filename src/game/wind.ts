/**
 * The wind for physics and sound, the same field that bends trees, grass, fabric and snow on the GPU: windAt() and
 * openWindAt() in src/render/weather/api.wgsl. Change both together (tools/tests/weather/twins.mjs compares them).
 */
import type { Vec3, WeatherState } from './state';

/** Elevation of the ground at the raster sample nearest to a point. */
export type GroundSample = (x: number, z: number) => number;

interface Raster {
  data: Uint16Array;
  samples: number;
  min: number;
  max: number;
}
/** Extent in metres and west/north edge of the levels that shape the wind, see docs/BRIEF.md. */
const L2 = { origin: -32768, size: 65536 };
const L1 = { origin: -8192, size: 16384 };

/** Takes eng.world. The 16 m level shapes the wind, the outer level stands in until it is loaded. */
export function windGround(world: { rasters: (Raster | null)[] }): GroundSample {
  return (x, z) => {
    const r = world.rasters[2] ?? world.rasters[1];
    if (!r) return 0;
    const l = world.rasters[2] ? L2 : L1;
    const last = r.samples - 1;
    const i = Math.min(last, Math.max(0, Math.floor(((x - l.origin) / l.size) * r.samples)));
    const j = Math.min(last, Math.max(0, Math.floor(((z - l.origin) / l.size) * r.samples)));
    return r.min + (r.data[j * r.samples + i] / 65535) * (r.max - r.min);
  };
}

const VALLEY_X = 0.0905;
const VALLEY_Z = -0.9959;
const FETCH = 230;

const ease = (a: number, b: number, x: number) => {
  const t = (x - a) / (b - a);
  return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

const gust: Vec3 = [0, 0, 0];
const n1: Vec3 = [0, 0, 0];
const n2: Vec3 = [0, 0, 0];
const here: Vec3 = [0, 0, 0];
const before: Vec3 = [0, 0, 0];

/**
 * Air velocity in m/s in the open, before the terrain bends it. The pattern rides on weather.drift, which moves once per
 * frame, so `time` is not needed. The parameter keeps the signature of the sim's WindField.
 */
export function openWindAt(x: number, y: number, z: number, _time: number, w: Readonly<WeatherState>, out: Vec3): Vec3 {
  gusts(x, z, 0, w);
  const speed = w.windSpeed * Math.max(0.05, 1 + gust[0]) * mix(0.42 + 0.33 * w.storm, 1, ease(1200, 2700, y));
  const dx = -Math.sin(w.windFrom);
  const dz = Math.cos(w.windFrom);
  const c = Math.cos(gust[1]);
  const s = Math.sin(gust[1]);
  out[0] = (dx * c - dz * s) * speed;
  out[1] = gust[2] * speed;
  out[2] = (dx * s + dz * c) * speed;
  return out;
}

/** Air velocity in m/s at a point, bent by the terrain. `sun` is the unit vector towards the sun. */
export function windAt(x: number, y: number, z: number, w: Readonly<WeatherState>, sun: Readonly<Vec3>, ground: GroundSample, out: Vec3): Vec3 {
  const dx = -Math.sin(w.windFrom);
  const dz = Math.cos(w.windFrom);
  shape(x, z, ground, here);
  shape(x - dx * FETCH, z - dz * FETCH, ground, before);
  const [h, gx, gz] = here;
  const agl = Math.max(y - h, 0);
  const near = Math.exp(-agl / 160);

  // The valley shelters and steers the air along its axis, a storm reaches down into it.
  const rim = ease(1200, 2700, y);
  const along = dx * VALLEY_X + dz * VALLEY_Z;
  const hx = mix(dx, VALLEY_X * along, 0.8 * (1 - rim));
  const hz = mix(dz, VALLEY_Z * along, 0.8 * (1 - rim));
  let speed = w.windSpeed * mix(0.42 + 0.33 * w.storm, 1, rim) * (0.5 + 0.5 * ease(0, 45, agl));

  // Faster over crests, slow and unsteady behind them.
  const climb = gx * dx + gz * dz;
  const lee = ease(0.08, 0.75, (before[0] - y) / FETCH);
  const crest = ease(0.08, 0.5, (h - before[0]) / FETCH) * (1 - ease(0.05, 0.45, climb)) * near;
  speed *= (1 + 0.5 * crest) * (1 - 0.7 * lee);

  gusts(x, z, 0.5 * Math.min(agl, 300), w);
  speed *= Math.max(0.05, 1 + gust[0]);
  const turn = gust[1] * (1 + lee);
  const c = Math.cos(turn);
  const s = Math.sin(turn);

  // Close to the ground the air follows it, up the windward side and half as much down the other.
  const level = 1 / Math.sqrt(1 + climb * climb);
  const flat = speed * mix(1, level, near);
  out[0] = (hx * c - hz * s) * flat;
  out[1] = speed * (climb * level * near * (climb > 0 ? 0.6 : 0.35) + gust[2]);
  out[2] = (hx * s + hz * c) * flat;

  // Sun: warm air climbs the slopes it shines on, and a breeze blows up the valley.
  const warm = Math.min(Math.max(sun[1] * 3, 0), 1) * (1 - 0.85 * w.cloudCover);
  const steep = gx * gx + gz * gz;
  const lit = Math.max(sun[1] - gx * sun[0] - gz * sun[2], 0) / Math.sqrt(1 + steep);
  const thermal = (1.9 * warm * lit * ease(0.01, 0.35, steep) * Math.exp(-agl / 60)) / Math.sqrt(steep * (1 + steep) + 1e-4);
  const breeze = 1.7 * warm * (1 - rim) * (0.4 + 0.6 * ease(0, 45, agl));
  out[0] += gx * thermal - VALLEY_X * breeze;
  out[1] += steep * thermal;
  out[2] += gz * thermal - VALLEY_Z * breeze;
  return out;
}

/** Relative gusts into `gust`: along the wind, turn in radians, up. */
function gusts(x: number, z: number, lift: number, w: Readonly<WeatherState>): void {
  const qx = x - Math.sin(w.windFrom) * lift;
  const qz = z + Math.cos(w.windFrom) * lift;
  noise3((qx - w.drift[0]) / 61, (qz - w.drift[1]) / 61, n1);
  noise3((qx - 1.27 * w.drift[0]) / 13 + 7.3, (qz - 1.27 * w.drift[1]) / 13 + 7.3, n2);
  const front = n1[0] * (1.5 - 0.5 * n1[0] * n1[0]); // steep flanks: a gust hits and then holds
  gust[0] = w.gust * (0.78 * front + 0.3 * n2[0]);
  gust[1] = w.gust * (0.34 * n1[1] + 0.3 * n2[1]);
  gust[2] = w.gust * (0.12 * n1[2] + 0.18 * n2[2]);
}

/** Shape of the ground on a 16 m grid: elevation, slope along x, slope along z. */
function shape(x: number, z: number, ground: GroundSample, out: Vec3): void {
  const s = x / 16 - 0.5;
  const t = z / 16 - 0.5;
  const i = Math.floor(s);
  const j = Math.floor(t);
  const fx = s - i;
  const fz = t - j;
  const ax = (i + 0.5) * 16;
  const az = (j + 0.5) * 16;
  const h00 = ground(ax, az);
  const h10 = ground(ax + 16, az);
  const h01 = ground(ax, az + 16);
  const h11 = ground(ax + 16, az + 16);
  const top = mix(h00, h10, fx);
  const low = mix(h01, h11, fx);
  out[0] = mix(top, low, fz);
  out[1] = mix(h10 - h00, h11 - h01, fz) / 16;
  out[2] = (low - top) / 16;
}

/** Three independent smooth values -1 .. 1, wxNoise3 in api.wgsl. */
function noise3(x: number, z: number, out: Vec3): void {
  const i = Math.floor(x);
  const j = Math.floor(z);
  const fx = x - i;
  const fz = z - j;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = lattice(i, j);
  const b = lattice(i + 1, j);
  const c = lattice(i, j + 1);
  const d = lattice(i + 1, j + 1);
  for (let k = 0; k < 3; k++) {
    const shift = 10 * k;
    const top = mix((a >>> shift) & 1023, (b >>> shift) & 1023, ux);
    const low = mix((c >>> shift) & 1023, (d >>> shift) & 1023, ux);
    out[k] = (mix(top, low, uz) * 2) / 1023 - 1;
  }
}
function lattice(i: number, j: number): number {
  let v = Math.imul(i, 0x27d4eb2d) ^ Math.imul(j, 0x165667b1);
  v = Math.imul(v ^ (v >>> 15), 0x2c1b3c6d);
  return v ^ (v >>> 13);
}
