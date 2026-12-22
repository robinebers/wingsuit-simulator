import type { GameState, Vec3 } from '../../game/state';
import { clamp, saturate, smoothstep, v3 } from '../../engine/math';

/**
 * What lands on the cover glass of the camera: cloud mist, rain, spray and snow.
 *
 * Coordinates are heights of the picture, origin in the centre, y down. Air that hits a camera head-on stops in one point and
 * flows outwards from there, faster towards the rim. Small drops hold on to the glass; bigger ones are torn loose, run
 * outwards, leave beads behind and are gone. Without wind gravity takes over: beads collect, get heavy and run down.
 */
export const MAX_DROPS = 240;
export const DROP_FLOATS = 12;

interface Drop {
  x: number; y: number;
  r: number;
  vx: number; vy: number;
  /** 1 fresh flake .. 0 water. */
  snow: number;
  /** How well it holds on, around 1. */
  grip: number;
  seed: number;
  age: number;
  trail: number;
  /** Seconds until a flake lets go. */
  hold: number;
}

export class LensSurface {
  readonly drops: Drop[] = [];
  /** Instances for lens.wgsl: x, y, r, half length | direction x, y, water, snow | seed, age, 0, 0 */
  readonly data = new Float32Array(MAX_DROPS * DROP_FLOATS);
  count = 0;
  /** 0 .. 1 condensation on the glass. */
  fog = 0;
  /** Tests can force these. */
  force: { rain?: number; snow?: number; mist?: number; fog?: number; speed?: number } = {};

  private seed = 1234567;
  private debt = { rain: 0, snow: 0, mist: 0 };
  private glassTemp: number | null = null;

  private rand() {
    this.seed = (this.seed + 0x6d2b79f5) | 0;
    let t = Math.imul(this.seed ^ (this.seed >>> 15), 1 | this.seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Room for new arrivals: the smallest bead goes unnoticed. */
  private dropSmallest() {
    let k = 0;
    for (let i = 1; i < this.drops.length; i++) if (this.drops[i].r < this.drops[k].r) k = i;
    this.drops[k] = this.drops[this.drops.length - 1];
    this.drops.pop();
  }

  clear() {
    this.drops.length = 0;
    this.count = 0;
    this.fog = 0;
    this.glassTemp = null;
  }

  /**
   * After a cut the picture comes from another place or another camera. Its glass has had time to take on the temperature of
   * the air there, and if it rains it is already wet: run the last two seconds in advance.
   */
  cut(...args: Parameters<LensSurface['update']>) {
    this.clear();
    const w = args[0].weather;
    if (Math.max(args[0].inCloud, w.precipHere, args[8]) < 0.02) return;
    args[1] = 0.05;
    for (let i = 0; i < 40; i++) this.update(...args);
  }

  /** True when there is something to draw. */
  get active() {
    return this.count > 0 || this.fog > 0.004;
  }

  /**
   * @param spray 0..1 water in the air that is neither rain nor cloud (waterfalls)
   * @param right,up,fwd camera axes in the world
   */
  update(state: GameState, dt: number, aspect: number, tanY: number, right: Vec3, up: Vec3, fwd: Vec3, exposure: number, spray: number) {
    const w = state.weather;
    const step = Math.min(dt, 0.05) * clamp(state.timeScale, 0.05, 1);
    const air = v3.sub(state.camera.vel, state.wind);
    const speed = this.force.speed ?? v3.length(air);
    const heading = speed > 0.5 && this.force.speed === undefined ? v3.normalize(air) : fwd;
    const facing = v3.dot(heading, fwd);
    const front = saturate(facing) * speed;
    const inCloud = this.force.mist ?? state.inCloud;

    // Weather at this height. The snow line is not a line: flakes get wet and turn to rain over about 350 m.
    const above = state.camera.pos[1] - w.freezingLevel;
    const frozen = smoothstep(-230, 120, above);
    const fall = saturate(w.precipHere);
    const rain = this.force.rain ?? fall * (1 - frozen);
    const snow = this.force.snow ?? fall * frozen;

    // Condensation: the glass follows the air temperature slowly. Diving from cold into warm damp air fogs it.
    const airTemp = -0.0065 * above;
    const spread = 7.5 * (1 - Math.max(inCloud, 0.85 * rain, 0.7 * snow, spray, 0.4 * w.fog));
    this.glassTemp ??= airTemp + 2;
    this.glassTemp += (airTemp + 2.2 - this.glassTemp) * (1 - Math.exp((-step * (1 + speed / 25)) / 40));
    const damp = airTemp - spread - this.glassTemp;
    this.fog = saturate(this.fog + (damp > 0 ? damp * 0.05 : damp * 0.03 * (0.5 + speed / 45)) * step);
    if (this.force.fog !== undefined) this.fog = this.force.fog;

    // New arrivals. A lens that looks away from the wind stays dry.
    // Rain and snow also fall onto a lens that stands still.
    const catchRate = 0.26 + front / 28;
    const spawn = (kind: 'rain' | 'snow' | 'mist', perSecond: number, make: () => void) => {
      this.debt[kind] += perSecond * step;
      while (this.debt[kind] >= 1) {
        this.debt[kind] -= 1;
        if (this.drops.length > MAX_DROPS - 8) this.dropSmallest();
        make();
      }
    };
    const place = () => [(this.rand() - 0.5) * aspect * 1.04, (this.rand() - 0.5) * 1.04] as const;
    const add = (x: number, y: number, r: number, isSnow: number, hold = 0) =>
      this.drops.push({ x, y, r, vx: 0, vy: 0, snow: isSnow, grip: 0.55 + 1.1 * this.rand(), seed: this.rand(), age: 0, trail: 0, hold });

    spawn('rain', (rain + spray * 0.8) * 13 * catchRate, () => {
      const [x, y] = place();
      const size = 0.0095 - Math.log(1 - this.rand() * 0.985) * 0.0086;
      add(x, y, size, 0);
      // A hard hit bursts: a few small ones around the big one.
      const burst = front > 20 ? Math.floor(this.rand() * 5) : 0;
      for (let i = 0; i < burst && this.drops.length < MAX_DROPS; i++) {
        const a = this.rand() * Math.PI * 2;
        const d = size * (1.6 + 3 * this.rand());
        add(x + Math.cos(a) * d, y + Math.sin(a) * d, size * (0.2 + 0.28 * this.rand()), 0);
      }
    });
    spawn('mist', Math.max(inCloud, spray) * 26 * Math.min(catchRate, 1.6), () => {
      const [x, y] = place();
      add(x, y, 0.0018 + 0.0036 * this.rand() ** 2, 0);
    });
    spawn('snow', snow * 7 * catchRate, () => {
      const [x, y] = place();
      add(x, y, 0.008 + 0.02 * this.rand() ** 1.6, 1, 0.25 + 1.5 * this.rand() * (1.3 - saturate(front / 70)));
    });

    // Movement.
    const sx = clamp((v3.dot(heading, right) / Math.max(facing, 0.35) / tanY) * 0.5, -0.9, 0.9);
    const sy = clamp((-v3.dot(heading, up) / Math.max(facing, 0.35) / tanY) * 0.5, -0.9, 0.9);
    const gx = -right[1];
    const gy = up[1]; // world down in the picture plane, y down
    const melting = 0.25 + Math.max(0, this.glassTemp) * 0.12;
    const drying = (1 - Math.max(inCloud, rain, spray)) * (0.0009 + speed * 0.00005);
    const drops = this.drops;
    for (const d of drops) {
      d.age += step;
      const rx = d.x - sx;
      const ry = d.y - sy;
      const dist = Math.hypot(rx, ry) + 1e-4;
      const flow = front * Math.min(1.25, 0.22 + 1.5 * dist);

      if (d.snow > 0) {
        d.hold -= step * (0.4 + flow / 45);
        d.snow -= step * melting * (0.35 + 0.012 / d.r);
        if (d.hold < 0) {
          // Lets go in one piece.
          d.vx += (rx / dist) * flow * 1.6 * step * 60 * 0.05;
          d.vy += (ry / dist) * flow * 1.6 * step * 60 * 0.05;
        }
        if (d.snow <= 0) {
          d.snow = 0;
          d.r *= 0.42; // a flake is mostly air
          d.vx = d.vy = 0;
        }
      } else {
        // It takes a moment until the air has worked a fresh drop loose.
        const tear = ((d.r * (flow / 42) ** 2) / (0.0125 * d.grip)) * Math.min(1, 0.45 + d.age * 1.6);
        const weight = (d.r / (0.019 * d.grip)) ** 2;
        let tx = 0;
        let ty = 0;
        if (tear > 1) {
          const v = Math.min(2.6, 0.03 * flow * Math.min(3, tear - 1) ** 0.7) * (0.45 + 1.1 * Math.abs(Math.sin(d.seed * 40 + d.trail * 60)));
          tx += (rx / dist) * v;
          ty += (ry / dist) * v;
        }
        if (weight > 1 && flow < 25) {
          const v = Math.min(0.9, 0.16 * (weight - 1)) * (0.25 + 1.3 * Math.sin(d.seed * 17 + d.trail * 28) ** 2);
          const sway = Math.sin(d.seed * 90 + d.trail * 34) * 0.35;
          tx += (gx + gy * sway) * v;
          ty += (gy - gx * sway) * v;
        }
        const k = 1 - Math.exp(-step * 22);
        d.vx += (tx - d.vx) * k;
        d.vy += (ty - d.vy) * k;
        d.r -= step * (drying + (d.r < 0.005 ? speed * 0.00012 : 0));
      }
      const go = Math.hypot(d.vx, d.vy) * step;
      d.x += d.vx * step;
      d.y += d.vy * step;
      d.trail += go;
      // A running drop leaves small beads and gets smaller.
      if (d.snow === 0 && go > 0 && d.r > 0.007 && this.rand() < go * 7 && drops.length < MAX_DROPS - 8) {
        const bead = d.r * (0.2 + 0.2 * this.rand());
        add(d.x - d.vx * step * 2, d.y - d.vy * step * 2 + (this.rand() - 0.5) * d.r * 0.5, bead, 0);
        d.r = Math.cbrt(Math.max(d.r ** 3 - bead ** 3 * 2.5, 1e-9));
      }
    }
    // Drops that touch become one.
    for (let i = 0; i < drops.length; i++) {
      const a = drops[i];
      if (a.r <= 0 || a.snow > 0) continue;
      for (let j = i + 1; j < drops.length; j++) {
        const b = drops[j];
        const reach = (a.r + b.r) * 0.82;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        if (b.r <= 0 || b.snow > 0 || Math.abs(dx) > reach || dx * dx + dy * dy > reach * reach) continue;
        const ma = a.r ** 3;
        const mb = b.r ** 3;
        const m = ma + mb;
        a.x = (a.x * ma + b.x * mb) / m;
        a.y = (a.y * ma + b.y * mb) / m;
        a.vx = (a.vx * ma + b.vx * mb) / m;
        a.vy = (a.vy * ma + b.vy * mb) / m;
        a.r = Math.min(0.045, Math.cbrt(m));
        b.r = 0;
      }
    }
    const lx = aspect * 0.5 + 0.06;
    for (let i = drops.length - 1; i >= 0; i--) {
      const d = drops[i];
      if (d.r < 0.0013 || Math.abs(d.x) > lx || Math.abs(d.y) > 0.56) {
        drops[i] = drops[drops.length - 1];
        drops.pop();
      }
    }

    // Instances.
    this.count = drops.length;
    drops.forEach((d, i) => {
      const v = Math.hypot(d.vx, d.vy);
      // Shutter time, plus the wet tail that a running drop drags behind it.
      const smear = v * exposure * 0.5 + (d.snow > 0 ? 0 : Math.min(v * 0.045, d.r * 3.4));
      const fresh = saturate(d.age * 30);
      const o = i * DROP_FLOATS;
      this.data[o] = d.x - (v > 0 ? (d.vx / v) * smear * 0.5 : 0);
      this.data[o + 1] = d.y - (v > 0 ? (d.vy / v) * smear * 0.5 : 0);
      this.data[o + 2] = d.r * (v > 0.2 ? 1 / (1 + smear * 6) : 1);
      this.data[o + 3] = d.r + smear;
      this.data[o + 4] = v > 1e-3 ? d.vx / v : 1;
      this.data[o + 5] = v > 1e-3 ? d.vy / v : 0;
      this.data[o + 6] = fresh * (1 - d.snow * 0.8);
      this.data[o + 7] = fresh * d.snow;
      this.data[o + 8] = d.seed;
      this.data[o + 9] = d.age;
    });
  }
}
