import type { Quat, Vec3 } from '../game/state';
import { airDensity, G } from './air';
import { clamp, DEG, lerp, qintegrate, qrot, qrotInv, saturate, smoothstep, vset } from './math';

/**
 * Wingsuit flight model. Six degrees of freedom: real forces from angle of attack, sideslip, air density and suit
 * pressure, and three rotational axes with inertia, aerodynamic damping and weathercock stability.
 *
 * The pilot is part of the loop, as in reality. A body cannot be flown without reflexes, so stick input does not move
 * surfaces: it sets the attitude the pilot holds (angle of attack from pitch, bank from roll) and the body gets there
 * with moments that grow with dynamic pressure. Slow means sluggish, fast means crisp. Everything else follows from
 * the forces: glide, dive, flare, stall, induced drag in turns.
 */
export const SUIT = {
  /** Pilot with gear, kg. */
  mass: 85,
  /** Planform with arms out and swept back, m2. */
  area: 2.0,
  areaTuck: 1.2,
  span: 1.85,
  /** Angle of zero lift. */
  alpha0: -3 * DEG,
  /** Attached lift of a low aspect ratio wing: potential and vortex part (Polhamus). */
  kp: 1.85,
  kv: 1.3,
  /** Angle where half of the flow has separated, and how sharply it does. */
  alphaStall: 39 * DEG,
  stallWidth: 2.2 * DEG,
  cd0: 0.0564,
  k: 0.4615,
  /** Fabric flutter and body drag at small angles, where the suit loses its shape. */
  cdFlutter: 0.06,
  cd0Tuck: 0.125,
  kTuck: 0.62,
  /** Side force and drag per radian of sideslip. */
  cy: 0.5,
  /** Hands off: 185 km/h at 2000 m, glide 3:1. */
  alphaTrim: 5.6 * DEG,
  alphaTrimTuck: 2.6 * DEG,
  alphaMax: 32 * DEG,
  alphaMin: 0,
  alphaMinTuck: -0.8 * DEG,
  bankMax: 72 * DEG,
  bankMaxTuck: 80 * DEG,
  /** Arms cannot hold more than this many g. */
  loadMax: 3.6,
} as const;

export interface Coefficients {
  /** Times dynamic pressure gives newtons: S * CL and S * CD. */
  lift: number;
  drag: number;
  /** 0 attached .. 1 separated. */
  stall: number;
}

/** Lift and drag areas in m2. `tuck` 0 .. 1, `pressure` 0 .. 1, `bridge` is the induced drag factor (ground effect). */
export function suitForces(alpha: number, tuck: number, pressure: number, bridge: number, out: Coefficients): Coefficients {
  const s = SUIT;
  const a = clamp(alpha - s.alpha0, -Math.PI / 2, Math.PI / 2);
  const sa = Math.sin(a), ca = Math.cos(a);
  const S = lerp(s.area, s.areaTuck, tuck);
  // A slack suit is a flapping sheet: little lift, more drag. Swept arms lose some of the lift slope.
  const shape = lerp(0.3, 1, pressure) * lerp(1, 0.8, tuck) * (a < 0 ? 0.7 : 1);
  const attached = (s.kp * sa * ca * ca + s.kv * ca * sa * Math.abs(sa)) * shape;
  const stall = 1 / (1 + Math.exp((s.alphaStall - Math.abs(alpha)) / s.stallWidth));
  // Separated flow: normal force of a plate.
  const sp = Math.sin(alpha), cn = (1.12 * sp) / (0.56 + 0.44 * Math.abs(sp));
  const cl = attached * (1 - stall) + cn * Math.cos(alpha) * stall;
  const low = saturate((6 * DEG - alpha) / (9 * DEG));
  const high = Math.max(0, Math.abs(alpha) - 16 * DEG);
  const cd0 = lerp(s.cd0, s.cd0Tuck, tuck) + s.cdFlutter * low * low + 0.09 * (1 - pressure) + 1.2 * high * high;
  const cdAttached = cd0 + lerp(s.k, s.kTuck, tuck) * bridge * attached * attached;
  const cdPlate = 0.06 + cn * sp;
  out.lift = S * cl;
  out.drag = S * (cdAttached * (1 - stall) + Math.max(cdPlate, cdAttached) * stall);
  out.stall = stall;
  return out;
}

/** What the pilot asks for, already smoothed. */
export interface Stick {
  /** -1 pull up .. +1 dive. */
  pitch: number;
  /** -1 left .. +1 right. */
  roll: number;
  tuck: number;
}

/** The attitude the pilot tries to hold. Stick, mouse aim and autopilot all end up here. */
export interface Command {
  /** Angle of attack, radians. */
  alpha: number;
  /** Bank, radians, right positive. */
  bank: number;
  tuck: number;
}

export interface SuitState {
  pos: Vec3;
  vel: Vec3;
  quat: Quat;
  /** Body rates in the root frame, rad/s. */
  omega: Vec3;
  /** 0 .. 1 suit inflation. */
  pressure: number;
  // Results of the last step.
  airspeed: number;
  alpha: number;
  beta: number;
  bank: number;
  /** Flight path angle through the air, radians, negative down. */
  gamma: number;
  heading: number;
  load: number;
  stall: number;
  /** Specific force (acceleration without gravity), world axes, m/s2. */
  felt: Vec3;
  /** Low-passed path angle, the reference for the porpoising damper. */
  gammaSlow: number;
  /** Dynamic pressure, Pa. */
  q: number;
}

export const createSuit = (): SuitState => ({
  pos: [0, 0, 0], vel: [0, 0, 0], quat: [0, 0, 0, 1], omega: [0, 0, 0], pressure: 0, airspeed: 0, alpha: 0, beta: 0,
  bank: 0, gamma: 0, heading: 0, load: 1, stall: 0, felt: [0, G, 0], gammaSlow: -0.32, q: 0,
});

/** Back to a pilot at rest. Keeps the arrays, others hold references to them. */
export function resetSuit(s: SuitState): void {
  const z = createSuit();
  vset(s.pos, 0, 0, 0);
  vset(s.vel, 0, 0, 0);
  vset(s.omega, 0, 0, 0);
  vset(s.felt, 0, G, 0);
  s.quat[0] = s.quat[1] = s.quat[2] = 0;
  s.quat[3] = 1;
  Object.assign(s, { ...z, pos: s.pos, vel: s.vel, quat: s.quat, omega: s.omega, felt: s.felt });
}

const co: Coefficients = { lift: 0, drag: 0, stall: 0 };
const va: Vec3 = [0, 0, 0], vb: Vec3 = [0, 0, 0], X: Vec3 = [0, 0, 0], Y: Vec3 = [0, 0, 0];
const pathRate: Vec3 = [0, 0, 0], pathBody: Vec3 = [0, 0, 0];

/** Seconds since the feet left the rock while the start still needs help (about 15 s), or -1 in normal flight. */
export interface ExitHelp {
  time: number;
}

const startHelp = (e: ExitHelp) => (e.time >= 0 ? 1 - smoothstep(12, 15, e.time) : 0);

/** Angle of attack that gives a lift coefficient in attached flow. */
export function alphaForLift(cl: number): number {
  const s = SUIT;
  let a = clamp(cl / 2, -0.3, 0.6);
  for (let i = 0; i < 3; i++) {
    const sa = Math.sin(a), ca = Math.cos(a);
    const f = s.kp * sa * ca * ca + s.kv * ca * sa * Math.abs(sa) - cl;
    const d = s.kp * (ca * ca * ca - 2 * sa * sa * ca) + s.kv * (2 * ca * ca * Math.abs(sa) - sa * sa * Math.abs(sa));
    a = clamp(a - f / Math.max(0.5, d), -0.3, 0.65);
  }
  return a + s.alpha0;
}

/** Angle of attack of hands-off flight right now. */
export function trimAlpha(s: Readonly<SuitState>, tuck: number): number {
  // The pilot holds a little more angle when slow and a little less when fast, which settles the speed.
  const slow = 1320 / Math.max(50, s.q), settle = clamp(Math.pow(slow, slow > 1 ? 0.85 : 0.55), 0.75, 1.75);
  return SUIT.alpha0 + (lerp(SUIT.alphaTrim, SUIT.alphaTrimTuck, tuck) - SUIT.alpha0) * lerp(settle, 1, tuck);
}

/** Turns stick positions into an attitude, with the reflexes every wingsuit pilot has. */
export function stickCommand(s: Readonly<SuitState>, stick: Readonly<Stick>, exit: ExitHelp, out: Command): Command {
  const { pitch, tuck } = stick;
  const trim = trimAlpha(s, tuck);
  let a: number;
  if (pitch < 0) a = lerp(trim, SUIT.alphaMax * lerp(1, 0.75, tuck), -pitch * lerp(0.55, 1, -pitch));
  else a = lerp(trim, lerp(SUIT.alphaMin, SUIT.alphaMinTuck, tuck), pitch * lerp(0.8, 1, pitch));
  // In a bank part of the lift is spent on turning, so hold more of it. Not all: turns cost height.
  a += (a - SUIT.alpha0) * 0.72 * (1 / Math.max(0.36, Math.cos(s.bank)) - 1);
  // Reflex against porpoising: push a little while the path rises faster than its own average, pull while it drops.
  a -= 0.22 * clamp(s.gamma - s.gammaSlow, -0.5, 0.5) * (1 - Math.abs(pitch));
  // Start arc: while still dropping off the wall, hold a high angle to bend the path outwards as early as possible.
  a += 19 * DEG * smoothstep(-17 * DEG, -46 * DEG, s.gamma) * startHelp(exit) * (1 - Math.max(tuck, pitch, 0));
  out.alpha = a;
  out.bank = stick.roll * lerp(SUIT.bankMax, SUIT.bankMaxTuck, tuck);
  out.tuck = tuck;
  return out;
}

/**
 * One fixed step. `wind` is the air velocity, `rollGust` a rolling gust in rad/s, `agl` the height above ground.
 */
export function stepSuit(s: SuitState, cmd: Readonly<Command>, wind: Readonly<Vec3>, rollGust: number, agl: number, exit: ExitHelp, dt: number): void {
  const m = SUIT.mass, q4 = s.quat;
  vset(va, s.vel[0] - wind[0], s.vel[1] - wind[1], s.vel[2] - wind[2]);
  const V = Math.max(0.5, Math.sqrt(va[0] * va[0] + va[1] * va[1] + va[2] * va[2]));
  const fx = va[0] / V, fy = va[1] / V, fz = va[2] / V;
  const rho = airDensity(s.pos[1]);
  const q = 0.5 * rho * V * V;
  qrotInv(vb, q4, va);
  const alpha = Math.atan2(-vb[1], -vb[2]);
  const beta = Math.asin(clamp(vb[0] / V, -1, 1));
  s.airspeed = V;
  s.q = q;
  s.alpha = alpha;
  s.beta = beta;

  // The ram-air inlets fill the suit within a second or two once there is flow.
  const fill = smoothstep(35, 270, q);
  s.pressure += (fill - s.pressure) * (1 - Math.exp(-dt / (fill > s.pressure ? 0.6 : 0.5)));

  // Heading and the two directions across the path: `up` in the vertical plane, `right` level.
  const level = Math.sqrt(fx * fx + fz * fz);
  qrot(X, q4, vset(X, 1, 0, 0));
  qrot(Y, q4, vset(Y, 0, 1, 0));
  let hx: number, hz: number;
  if (level > 0.12) {
    hx = fx / level;
    hz = fz / level;
  } else {
    // Falling straight down: keep the heading of the body.
    hx = X[2];
    hz = -X[0];
    const l = Math.sqrt(hx * hx + hz * hz) || 1;
    hx /= l;
    hz /= l;
  }
  const gamma = Math.atan2(fy, fx * hx + fz * hz);
  const sg = Math.sin(gamma), cg = Math.cos(gamma);
  const ux = -sg * hx, uy = cg, uz = -sg * hz;
  const rx = -hz, rz = hx;
  s.gamma = gamma;
  s.heading = Math.atan2(hx, -hz);
  s.gammaSlow += (gamma - s.gammaSlow) * (1 - Math.exp(-dt / 3.2));
  const bank = Math.atan2(Y[0] * rx + Y[2] * rz, Y[0] * ux + Y[1] * uy + Y[2] * uz);
  s.bank = bank;

  // Forces ------------------------------------------------------------------------------------------------------------
  const h16 = (16 * Math.max(0.25, agl)) / SUIT.span, bridge = (h16 * h16) / (1 + h16 * h16);
  suitForces(alpha, cmd.tuck, s.pressure, bridge, co);
  s.stall = co.stall;
  // Lift acts across the flow, away from the belly: right axis x flow.
  let lx = X[1] * fz - X[2] * fy, ly = X[2] * fx - X[0] * fz, lz = X[0] * fy - X[1] * fx;
  const ll = Math.sqrt(lx * lx + ly * ly + lz * lz) || 1;
  lx /= ll;
  ly /= ll;
  lz /= ll;
  const L = q * co.lift;
  const D = q * (co.drag + 0.9 * beta * beta);
  const C = -q * SUIT.cy * SUIT.area * beta * lerp(0.5, 1, s.pressure);
  const im = 1 / m;
  const ax = (L * lx - D * fx + C * X[0]) * im;
  const ay = (L * ly - D * fy + C * X[1]) * im;
  const az = (L * lz - D * fz + C * X[2]) * im;
  vset(s.felt, ax, ay, az);
  s.load = (ax * Y[0] + ay * Y[1] + az * Y[2]) / G;

  // Limits --------------------------------------------------------------------------------------------------------------
  const tuck = cmd.tuck;
  // Arms give in above the load limit.
  const clMax = (SUIT.loadMax * m * G) / (q * lerp(SUIT.area, SUIT.areaTuck, tuck));
  let aCmd = Math.min(cmd.alpha, SUIT.alpha0 + clMax / 2.1);
  // Soft stall protection. With speed in hand the arms may pull to the edge of the stall, which is what makes a flare. Slow,
  // a high angle only sinks faster, so the body settles at the angle that sinks least. Not while dropping off the exit.
  const fast = Math.max(startHelp(exit), smoothstep(560, 1300, q));
  aCmd = Math.min(aCmd, lerp(18.5 * DEG, SUIT.alphaMax + 1 * DEG, fast));

  // Attitude ------------------------------------------------------------------------------------------------------------
  // The path itself turns. The body follows that turn, and the rates below are measured against it.
  const gx = ax, gy = ay - G, gz = az;
  vset(pathRate, (fy * gz - fz * gy) / V, (fz * gx - fx * gz) / V, (fx * gy - fy * gx) / V);
  const wl = Math.sqrt(pathRate[0] ** 2 + pathRate[1] ** 2 + pathRate[2] ** 2), lim = wl > 2 ? 2 / wl : 1;
  qrotInv(pathBody, q4, pathRate);
  const follow = saturate(V / 14) * lim;
  const ox = s.omega[0] - pathBody[0] * follow, oy = s.omega[1] - pathBody[1] * follow, oz = s.omega[2] - pathBody[2] * follow;
  // Flow direction and lift direction in the body frame: the roll and yaw axes of the airflow.
  const sa = Math.sin(alpha), ca = Math.cos(alpha);
  const p = -oy * sa - oz * ca, r = oy * ca - oz * sa;

  const live = lerp(0.55, 1, s.pressure);
  // Pitch: spring towards the held angle of attack.
  const wa = 0.14 * Math.sqrt(rho) * V * live;
  let dq = wa * wa * clamp(aCmd - alpha, -0.7, 0.7) - 1.7 * wa * ox;
  // Roll: damping is aerodynamic, and the wanted roll rate is limited by the wings.
  const rollMax = 0.056 * V * live * lerp(1, 0.85, tuck);
  let err = cmd.bank - bank;
  if (err > Math.PI) err -= 2 * Math.PI;
  else if (err < -Math.PI) err += 2 * Math.PI;
  const pCmd = clamp(4.2 * err, -rollMax, rollMax) + rollGust;
  let dp = (0.19 * rho * V * live + 1.2) * (pCmd - p);
  // Yaw: the tail wing keeps the nose in the wind.
  const wb = 0.1 * Math.sqrt(rho) * V * live;
  let dr = -wb * wb * beta - 1.5 * wb * r;
  // Separated flow is unsteady: wings drop, the nose hunts.
  if (co.stall > 0.05) dp += co.stall * 14 * rollGust;

  if (exit.time >= 0) {
    // Off the rock the air cannot turn the body yet. The pilot does, with the momentum of the push and the limbs:
    // topple forward, look down the wall, then let the suit take over as the flow builds up.
    const w = 1 - smoothstep(140, 420, q);
    if (w > 0) {
      qrot(vb, q4, vset(vb, 0, 0, -1));
      const pitch = Math.asin(clamp(vb[1], -1, 1));
      const wish = -52 * DEG * smoothstep(0.1, 1.7, exit.time);
      const kE = 14, cE = 6.4;
      dq = lerp(dq, kE * (wish - pitch) - cE * s.omega[0], w);
      dp = lerp(dp, -8 * bank - 4.5 * p, w);
      dr = lerp(dr, -3 * r, w);
    }
  }
  // Back to body axes: roll about the flow, pitch about the right wing, yaw about the lift direction.
  s.omega[0] += dq * dt;
  s.omega[1] += (-dp * sa + dr * ca) * dt;
  s.omega[2] += (-dp * ca - dr * sa) * dt;
  const om = Math.sqrt(s.omega[0] ** 2 + s.omega[1] ** 2 + s.omega[2] ** 2);
  if (om > 7) for (let i = 0; i < 3; i++) s.omega[i] *= 7 / om;
  qintegrate(q4, s.omega[0], s.omega[1], s.omega[2], dt);

  // Motion --------------------------------------------------------------------------------------------------------------
  const hdt = 0.5 * dt * dt;
  s.pos[0] += s.vel[0] * dt + ax * hdt;
  s.pos[1] += s.vel[1] * dt + (ay - G) * hdt;
  s.pos[2] += s.vel[2] * dt + az * hdt;
  s.vel[0] += ax * dt;
  s.vel[1] += (ay - G) * dt;
  s.vel[2] += az * dt;
}
