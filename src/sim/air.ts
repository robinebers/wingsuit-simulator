import type { Vec3, WeatherState } from '../game/state';
import { windAt } from '../game/wind';
import { clamp, saturate, smoothstep } from './math';
import { noise3 } from './noise';
import type { SimWorld } from './world';

export const G = 9.80665;

/** Air density of the standard atmosphere, kg/m3. */
export const airDensity = (y: number) => 1.225 * Math.pow(1 - 2.25577e-5 * clamp(y, -500, 11000), 4.2559);

/** Air velocity in m/s at a world position with its gusts, bent by ridges, lee sides and sunny slopes. See game/wind.ts. */
export type WindField = (x: number, y: number, z: number, weather: Readonly<WeatherState>, sun: Readonly<Vec3>, out: Vec3) => void;

/** What the air needs to know about the place of the pilot. */
export interface Place {
  /** Height above the ground below. */
  agl: number;
  /** Closest surface: distance and unit vector towards it. */
  near: number;
  dir: Readonly<Vec3>;
  /** 0 .. 1 how deep inside a cloud. */
  cloud: number;
}

/**
 * The air the pilot flies through: the shared wind field, plus what only somebody in the middle of it notices. Nothing
 * blows through a wall, the head-on part turns up along it. And the air is rough: more with wind, near rock, over crests,
 * in the lee, in cloud and in storms. Eddies are a function of place and drift, so they do not depend on the frame rate.
 */
export class Air {
  /** m/s in world axes. */
  readonly wind: Vec3 = [0, 0, 0];
  /** 0 .. 1 */
  turbulence = 0;
  /** Rolling gust, rad/s. Positive rolls right. */
  roll = 0;
  /** 0 .. 1 scales all moving air. Low at the push-off: nobody jumps into a gust. Tests may use 0. */
  strength = 1;
  field: WindField;
  /** Towards the sun. It heats the slopes that face it. */
  readonly sun: Vec3 = [0.638, 0.588, 0.498];
  private world: SimWorld;
  private a = [0, 0, 0];
  private b = [0, 0, 0];
  private c = [0, 0, 0];

  constructor(world: SimWorld) {
    this.world = world;
    this.field = (x, y, z, w, sun, out) => windAt(x, y, z, w, sun, (p, q) => world.ground(p, q), out);
  }

  update(x: number, y: number, z: number, at: Readonly<Place>, weather: Readonly<WeatherState>): void {
    const g = this.world, u = this.wind, k = this.strength;
    if (k === 0) {
      u[0] = u[1] = u[2] = this.turbulence = this.roll = 0;
      return;
    }
    this.field(x, y, z, weather, this.sun, u);
    // Against a full storm no glide reaches the valley. Only half of the wind above 8 m/s pushes the pilot: still a fight,
    // but one that can be won.
    const full = Math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (full > 8) for (let i = 0; i < 3; i++) u[i] *= (8 + (full - 8) * 0.5) / full;
    const speed = Math.sqrt(u[0] * u[0] + u[2] * u[2]);
    // Close to a wall the last part of the head-on flow turns up along it.
    const on = (u[0] * at.dir[0] + u[1] * at.dir[1] + u[2] * at.dir[2]) * Math.exp(-at.near / 18);
    if (on > 0) {
      u[0] -= at.dir[0] * on;
      u[1] += (0.6 * Math.sqrt(Math.max(0, 1 - at.dir[1] * at.dir[1])) - at.dir[1]) * on;
      u[2] -= at.dir[2] * on;
    }

    // Roughness, from the shape of the ground on the scale that makes eddies.
    const s = 60, h = g.ground(x, z), e = g.ground(x + s, z), w = g.ground(x - s, z), so = g.ground(x, z + s), no = g.ground(x, z - s);
    const gx = (e - w) / (2 * s), gz = (so - no) / (2 * s), steep = Math.sqrt(gx * gx + gz * gz);
    const lee = saturate(-(u[0] * gx + u[2] * gz) / 9) * Math.exp(-at.agl / 140);
    const crest = smoothstep(5, 45, h - (e + w + so + no) / 4) * Math.exp(-at.agl / 90);
    const rock = Math.exp(-at.near / 32) * (0.35 + 0.65 * smoothstep(0.4, 1.6, steep));
    const blow = saturate(speed / 16);
    const I = saturate(
      0.05 + 0.16 * weather.gust * blow + rock * (0.1 + 0.6 * blow) + (0.5 * crest + 0.6 * lee) * blow +
      at.cloud * (0.22 + 0.4 * weather.storm) + 0.22 * weather.storm,
    );
    // Three eddy sizes drifting with the wind. At 50 m/s they arrive about every 2.6, 0.9 and 0.3 seconds.
    const dx = x - weather.drift[0] * 0.4, dz = z - weather.drift[1] * 0.4;
    noise3(dx / 130, y / 130 + 7, dz / 130, this.a);
    noise3(dx / 45, y / 45 + 31, dz / 45, this.b);
    noise3(dx / 15, y / 15 + 77, dz / 15, this.c);
    const big = 4.4 * I, mid = 3.4 * I, small = 1.8 * I * I, { a, b, c } = this;
    u[0] = k * (u[0] + big * a[0] + mid * b[0] + small * c[0]);
    u[1] = k * (u[1] + 0.85 * (big * a[1] + mid * b[1]) + small * c[1]);
    u[2] = k * (u[2] + big * a[2] + mid * b[2] + small * c[2]);
    this.roll = k * I * (1.2 * b[0] * c[2] + 0.6 * c[1]);
    this.turbulence = k * I;
  }
}
