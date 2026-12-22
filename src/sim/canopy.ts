import type { Vec3 } from '../game/state';
import { airDensity, G } from './air';
import { clamp, lerp, saturate, smoothstep, vcross, vdot, vnorm, vset } from './math';
import type { SuitState } from './wingsuit';

/**
 * Parachute: a seven-cell BASE canopy of 22 m2 on a point-mass pilot. The pilot hangs on the lines as a damped pendulum,
 * and the root's +Y points along the lines to the canopy. Inflation needs distance, not time, so a fast opening is a
 * hard one, and an opening close to the ground may not finish.
 */
export const CANOPY = {
  mass: 90,
  area: 22,
  /** Full glide: 41 km/h, sinking 4 m/s, about 2.7:1. */
  cl0: 0.52,
  cd0: 0.19,
  /** What full brakes add. */
  clBrake: 0.75,
  cdBrake: 0.24,
  /** Seconds until the pilot chute has pulled the canopy out. */
  extract: 1.0,
  /** Metres of air the canopy needs to fill. */
  fill: 54,
  /** Openings above this load (in g) tear cells. */
  hardLoad: 7,
  lines: 5.5,
} as const;

export interface CanopyState {
  /** Seconds since the pilot chute was thrown. */
  time: number;
  /** 0 packed .. 1 open. */
  open: number;
  damage: number;
  /** Which way a damaged canopy turns: -1 or 1. */
  side: number;
  /** Highest load during the opening, g. */
  peak: number;
  /** Unit vector from the pilot to the canopy, and its rate of change. */
  up: Vec3;
  upRate: Vec3;
  heading: number;
  turn: number;
  bank: number;
  /** Toggle positions, 0 hands up .. 1 fully pulled. */
  left: number;
  right: number;
  /** 0 .. 1 */
  stall: number;
}
export const createCanopy = (): CanopyState => ({
  time: 0, open: 0, damage: 0, side: 1, peak: 0, up: [0, 1, 0], upRate: [0, 0, 0], heading: 0, turn: 0, bank: 0, left: 0, right: 0, stall: 0,
});

const F: Vec3 = [0, 0, 0], U: Vec3 = [0, 0, 0], X: Vec3 = [0, 0, 0], Z: Vec3 = [0, 0, 0];

/** One fixed step from the moment the pilot chute leaves the hand. `pitch` -1 flares, `roll` turns. */
export function stepCanopy(c: CanopyState, s: SuitState, pitch: number, roll: number, wind: Readonly<Vec3>, dt: number): void {
  c.time += dt;
  const vx = s.vel[0] - wind[0], vy = s.vel[1] - wind[1], vz = s.vel[2] - wind[2];
  const V = Math.max(0.5, Math.sqrt(vx * vx + vy * vy + vz * vz));
  const fx = vx / V, fy = vy / V, fz = vz / V;
  const rho = airDensity(s.pos[1]), q = 0.5 * rho * V * V;
  s.airspeed = V;
  s.q = q;
  s.pressure *= Math.exp(-dt / 0.8);

  // Inflation: the slider holds the canopy back while the flow is fast.
  const filling = c.time > CANOPY.extract;
  if (filling && c.open < 1) c.open = Math.min(1, c.open + (Math.max(V, 7) / CANOPY.fill) * dt * (0.55 + 0.45 * c.open));
  const o = c.open, fly = smoothstep(0.55, 1, o);

  // Toggles.
  const both = saturate(-pitch), hand = (want: number, now: number) => now + clamp(want - now, -dt * 3.2, dt * 3.2);
  c.left = hand(saturate(both + Math.max(0, -roll) * (1 - 0.5 * both)) * fly, c.left);
  c.right = hand(saturate(both + Math.max(0, roll) * (1 - 0.5 * both)) * fly, c.right);
  const brake = Math.min(c.left, c.right), turnIn = c.right - c.left + c.damage * 0.5 * c.side;
  const push = Math.max(0, pitch);
  // Holding both brakes down too long stalls the canopy.
  const slow = 1 - smoothstep(18, 34, q);
  c.stall += ((brake > 0.9 ? slow : 0) - c.stall) * (1 - Math.exp(-dt / (brake > 0.9 ? 1.4 : 0.35)));

  const lost = 1 - 0.55 * c.damage;
  const cl = (CANOPY.cl0 + CANOPY.clBrake * brake - 0.1 * push) * lost * (1 - 0.4 * c.stall) * fly;
  const cdFull = CANOPY.cd0 + CANOPY.cdBrake * brake * brake + 0.07 * Math.abs(turnIn) + 0.18 * c.stall;
  // While it fills, the canopy is a bag that brakes with its open mouth.
  const cd = lerp(0.95 * Math.pow(o, 1.5), cdFull, fly) * (c.damage > 0 ? lerp(1, 0.85, c.damage) : 1);

  // Bank and heading.
  const bankWish = clamp(turnIn, -1, 1) * 0.78 * fly;
  c.bank += (bankWish - c.bank) * (1 - Math.exp(-dt / 0.55));
  const level = Math.max(1e-3, Math.sqrt(fx * fx + fz * fz)), hx = fx / level, hz = fz / level;
  const gamma = Math.atan2(fy, level), sg = Math.sin(gamma), cg = Math.cos(gamma);
  const cb = Math.cos(c.bank), sb = Math.sin(c.bank);
  // Lift: across the flow, leaning into the turn. right = (-hz, 0, hx).
  const lx = -sg * hx * cb - hz * sb, ly = cg * cb, lz = -sg * hz * cb + hx * sb;
  // Before the canopy takes over, the suit still carries some of the weight.
  const suitDrag = 0.55 * (1 - fly), suitLift = 0.45 * (1 - smoothstep(0, 0.25, o)) * smoothstep(1.6, 0.4, c.time);
  const L = q * (CANOPY.area * cl + suitLift), D = q * (CANOPY.area * cd + suitDrag), im = 1 / CANOPY.mass;
  vset(F, (L * lx - D * fx) * im, (L * ly - D * fy) * im, (L * lz - D * fz) * im);
  const load = Math.sqrt(vdot(F, F)) / G;
  vset(s.felt, F[0], F[1], F[2]);
  s.load = load;
  if (o < 1) {
    c.peak = Math.max(c.peak, load);
    if (c.peak > CANOPY.hardLoad) c.damage = Math.max(c.damage, saturate((c.peak - CANOPY.hardLoad) / 6));
  }

  // The pilot swings under the canopy: the line direction is pulled towards the force it carries.
  const along = vdot(F, c.up), ropes = Math.max(0.15, o);
  const w = Math.sqrt(Math.max(load, 0.5) * G / CANOPY.lines), damping = 2 * 0.32 * w;
  for (let i = 0; i < 3; i++) c.upRate[i] += ((F[i] - along * c.up[i]) / CANOPY.lines - damping * c.upRate[i]) * ropes * dt;
  const r = vdot(c.upRate, c.up);
  for (let i = 0; i < 3; i++) {
    c.upRate[i] -= r * c.up[i];
    c.up[i] += c.upRate[i] * dt;
  }
  vnorm(c.up, c.up);

  // The canopy keeps its own heading and flies where it points, so the flow heading follows with a small slip.
  const flow = Math.atan2(hx, -hz);
  let slip = flow - c.heading;
  slip = Math.atan2(Math.sin(slip), Math.cos(slip));
  const rate = (G * Math.tan(c.bank)) / Math.max(6, V) + turnIn * 0.35 * fly;
  c.turn += (rate + slip * 1.6 - c.turn) * (1 - Math.exp(-dt / 0.35));
  c.heading += c.turn * dt;

  s.gamma = gamma;
  s.heading = c.heading;
  s.bank = c.bank;
  s.alpha = 0;
  s.beta = slip;
  s.stall = c.stall;
  // Slip makes side force, which turns the path towards the heading.
  const side = -q * CANOPY.area * 0.35 * fly * Math.sin(slip) * im;
  const ax = F[0] - hz * side, ay = F[1] - G, az = F[2] + hx * side;
  const h2 = 0.5 * dt * dt;
  s.pos[0] += s.vel[0] * dt + ax * h2;
  s.pos[1] += s.vel[1] * dt + ay * h2;
  s.pos[2] += s.vel[2] * dt + az * h2;
  s.vel[0] += ax * dt;
  s.vel[1] += ay * dt;
  s.vel[2] += az * dt;
}

/** Orientation of the hanging pilot: +Y along the lines, -Z along the heading. Columns right, up, back. */
export function canopyAxes(c: Readonly<CanopyState>, right: Vec3, up: Vec3, back: Vec3): void {
  vset(U, c.up[0], c.up[1], c.up[2]);
  vset(Z, -Math.sin(c.heading), 0, Math.cos(c.heading));
  vcross(X, U, Z);
  vnorm(X, X);
  vcross(Z, X, U);
  vset(right, X[0], X[1], X[2]);
  vset(up, U[0], U[1], U[2]);
  vset(back, Z[0], Z[1], Z[2]);
}
