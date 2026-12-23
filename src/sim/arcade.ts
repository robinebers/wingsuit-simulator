/**
 * How it flies when a person has the controls: after the wingsuit of Riders Republic. The stick points the path directly, and the wings have
 * three shapes: swept back (fast), normal and spread wide (slow). The body still takes the attitude that such a path would need, so it looks
 * right, but the path no longer waits for the forces. Scripted flights and SimOptions without `arcade` keep the real model of wingsuit.ts.
 */
import type { Flow, GameEvent, TrickName, Vec3 } from '../game/state';
import { G } from './air';
import { clamp, damp, lerp, saturate, smoothstep, vlen, vset } from './math';
import { pullCommand } from './pilot';
import type { Command, Stick, SuitState } from './wingsuit';

/** Cruise speed, m/s, path angle hands off, pulled and pushed, radians, and sideways acceleration, m/s2. */
interface Shape { speed: number; glide: number; up: number; dive: number; side: number }
const NORMAL: Shape = { speed: 57, glide: -0.23, up: 0.3, dive: -0.95, side: 37 };
const SWEPT: Shape = { speed: 88, glide: -0.33, up: 0.24, dive: -1.2, side: 36 };
const SPREAD: Shape = { speed: 33, glide: -0.2, up: 0.24, dive: -0.75, side: 36 };
/** Extra speed of a full multiplier. */
const RUSH = 20;
/** Extra speed right after a ring, and how long the kick lasts, seconds. */
const KICK = 24, KICK_TIME = 1.3;
/** The jet: extra speed, push, m/s2, and seconds a full tank lasts. */
const JET = 48, THRUST = 34, TANK = 5;
/** What a ring puts back into the tank, and one through the middle. */
const REFILL = 0.07, REFILL_MIDDLE = 0.14;
/** A roll: seconds, and how hard it jumps sideways, m/s2. */
const ROLL_TIME = 0.62, ROLL_JUMP = 58;

/** Surfaces closer than this feed the combo, metres. */
const CLOSE = 30;
/** Seconds a combo survives in open air. */
const HOLD = 4;
export const MOST = 10;

export const createFlow = (): Flow => ({ on: false, score: 0, run: 0, mult: 1, heat: 0, left: 0, rush: 0, spread: 0, fuel: 1, burn: 0, spin: 0 });

const path: Vec3 = [0, 0, 0];

export class Arcade {
  readonly flow = createFlow();
  /** Acceleration of the path, gravity included, m/s2. */
  readonly acc: Vec3 = [0, 0, 0];
  /** 0 real forces .. 1 arcade. */
  on = 0;
  private spread = 0;
  private rollAt = 9;
  private rollTo = 1;
  private kick = 0;

  private readonly emit: (e: GameEvent) => void;

  constructor(emit: (e: GameEvent) => void) {
    this.emit = emit;
  }

  reset(): void {
    Object.assign(this.flow, createFlow());
    this.on = this.spread = this.kick = 0;
    this.rollAt = 9;
  }

  /** Starts a barrel roll. False while one is going on. */
  roll(side: number): boolean {
    if (this.rollAt < ROLL_TIME + 0.12) return false;
    this.rollAt = 0;
    this.rollTo = side < 0 ? -1 : 1;
    return true;
  }

  /** What the pilot holds in this step. `danger`: extra load in g that would clear the ground ahead, see Sim.watch(). */
  fly(s: Readonly<SuitState>, stick: Readonly<Stick>, spread: number, jet: number, danger: number, dt: number, out: Command): Command {
    const v = s.vel, V = Math.max(8, vlen(v)), flat = Math.hypot(v[0], v[2]);
    this.on += (1 - this.on) * damp(1.8, dt);
    this.spread += (spread - this.spread) * damp(7, dt);
    this.rollAt += dt;
    this.kick = Math.max(0, this.kick - dt / KICK_TIME);
    const flow = this.flow, want = flow.fuel > 0 ? jet : 0;
    flow.burn += (want - flow.burn) * damp(want ? 9 : 5, dt);
    if (want) flow.fuel = Math.max(0, flow.fuel - (jet * dt) / TANK);
    const burn = flow.burn;
    const p = stick.pitch, fast = stick.tuck, slow = this.spread * (1 - fast);
    const of = (k: keyof Shape) => lerp(lerp(NORMAL[k], SWEPT[k], fast), SPREAD[k], slow);

    // Path angle. Pulling up lasts as long as the speed does: a dive buys the climb after it.
    const now = Math.atan2(v[1], flat), glide = lerp(of('glide'), -0.02, burn) - 0.07 * Math.abs(stick.roll);
    const lift = smoothstep(lerp(34, 22, slow), lerp(54, 36, slow), V);
    let wish = p < 0 ? lerp(glide, lerp(glide - 0.12, lerp(of('up'), 0.95, burn), Math.max(lift, burn)), -p) : lerp(glide, of('dive'), p);
    wish = lerp(-0.6, wish, smoothstep(14, 26, V));
    let bend = V * clamp((wish - now) * 3.2, -1.15, 1.25);
    // Nobody flies into the ground without wanting to.
    if (danger > 0 && p < 0.12) bend = Math.max(bend, danger * 1.3 * G);
    bend = clamp(bend, -48, 55);

    // Speed: every shape has its own, height is traded for more.
    const cruise = of('speed') + RUSH * this.flow.rush + KICK * this.kick + JET * burn, goal = cruise + lerp(50, 22, burn) * (Math.sin(-now) - Math.sin(-glide));
    const push = clamp((goal - V) * 0.45, lerp(-9, -20, slow), lerp(11, 18, fast) + 22 * this.kick + THRUST * burn);

    const jump = this.rollAt < 0.34 ? ROLL_JUMP * this.rollTo * Math.sin((Math.PI * this.rollAt) / 0.34) : 0;
    const side = clamp(of('side') * stick.roll, -1.3 * V, 1.3 * V) + jump;

    const f = 1 / V, level = flat > 1 ? 1 / flat : 0;
    const hx = level ? v[0] * level : Math.sin(s.heading), hz = level ? v[2] * level : -Math.cos(s.heading);
    const sn = Math.sin(now), cs = Math.cos(now);
    vset(this.acc, v[0] * f * push - sn * hx * bend - hz * side, v[1] * f * push + cs * bend, v[2] * f * push - sn * hz * bend + hx * side);
    vset(path, -sn * hx * bend - hz * (side - jump), cs * bend, -sn * hz * bend + hx * (side - jump));
    pullCommand(s, path[0], path[1], path[2], 0.35 * fast, out);
    return out;
  }

  /** Puts the path of the arcade model in place of what the forces did in this step. */
  steer(s: SuitState, from: Readonly<Vec3>, vel: Readonly<Vec3>, dt: number): void {
    const k = this.on;
    for (let i = 0; i < 3; i++) {
      const a = lerp((s.vel[i] - vel[i]) / dt, this.acc[i], k);
      s.vel[i] = vel[i] + a * dt;
      s.pos[i] = from[i] + vel[i] * dt + 0.5 * a * dt * dt;
    }
  }

  /** Angle of the roll in progress, radians, right positive. */
  private angle(): number {
    const t = saturate(this.rollAt / ROLL_TIME);
    return this.rollTo * 2 * Math.PI * (t * t * (3 - 2 * t));
  }

  /** Points for being close, 60 times a second. */
  score(near: number, speed: number, tuck: number, dt: number): void {
    const f = this.flow;
    f.on = this.on > 0.3;
    f.spread = this.spread;
    f.spin = this.rollAt < ROLL_TIME ? this.angle() : 0;
    const want = saturate((0.75 * (f.mult - 1)) / (MOST - 1) + 0.45 * tuck + 0.4 * this.kick + 0.55 * f.burn);
    f.rush += (want - f.rush) * damp(want > f.rush ? 2.2 : 1.1, dt);
    if (!f.on) return;
    const close = near < CLOSE ? Math.pow(1 - near / CLOSE, 1.3) * smoothstep(20, 45, speed) : 0;
    if (close > 0.02) {
      f.run += close * (90 + 5 * speed) * dt;
      f.left = Math.min(1, f.left + 4 * dt);
      this.warm((0.1 + 0.75 * close) * dt);
    } else if (f.run > 0) {
      f.left -= dt / HOLD;
      if (f.left <= 0) this.bank();
    }
  }

  private warm(heat: number): void {
    const f = this.flow;
    f.heat += heat;
    while (f.heat >= 1) {
      if (f.mult >= MOST) { f.heat = 1; return; }
      f.heat -= 1;
      f.mult++;
      this.emit({ type: 'combo', value: f.mult });
    }
  }

  trick(name: TrickName, value: number, heat: number): void {
    const f = this.flow;
    if (!f.on) return;
    f.run += value;
    f.left = 1;
    this.emit({ type: 'trick', name, value: value * f.mult });
    this.warm(heat);
  }

  /** Through a ring: points, one more on the multiplier and a kick forwards. */
  ring(middle: boolean, streak: number): number {
    const f = this.flow, value = (middle ? 500 : 250) + 25 * Math.min(streak, 20);
    f.run += value;
    f.left = 1;
    f.fuel = Math.min(1, f.fuel + (middle ? REFILL_MIDDLE : REFILL));
    this.kick = middle ? 1.25 : 0.9;
    this.warm(middle ? 1 : 0.65);
    return value * f.mult;
  }

  /** A ring went by: two steps down. */
  missed(): void {
    const f = this.flow;
    f.mult = Math.max(1, f.mult - 2);
    f.heat = 0;
  }

  /** The combo is safe: everything in it counts. */
  bank(): void {
    const f = this.flow, value = Math.round(f.run * f.mult);
    f.score += value;
    Object.assign(f, { run: 0, mult: 1, heat: 0, left: 0 });
    if (value > 0) this.emit({ type: 'bank', value });
  }

  /** The multiplier is gone, the bare points stay. */
  drop(): void {
    this.flow.mult = 1;
    this.flow.heat = 0;
  }
}
