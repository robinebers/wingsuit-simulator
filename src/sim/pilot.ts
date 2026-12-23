import type { Vec3 } from '../game/state';
import { G } from './air';
import { clamp, damp, DEG, lerp, saturate, smoothstep, vset, wrap } from './math';
import { alphaForLift, stickCommand, SUIT, type Command, type ExitHelp, type Stick, type SuitState } from './wingsuit';

/** What an input device reports once per frame. Everything is already dead-zoned and curved, nothing is smoothed. */
export interface InputFrame {
  /** -1 pull up .. +1 dive, -1 left .. +1 right, 0 .. 1. */
  pitch: number;
  roll: number;
  tuck: number;
  /** 0 .. 1 wings spread wide to go slow, -1 or 1 for a barrel roll since the last frame. Only with SimOptions.arcade. */
  spread: number;
  /** 0 .. 1 the jet. Only with SimOptions.arcade. */
  jet: number;
  trick: number;
  /** How fast the sticks may move, 1/s: about 7 for keys, 16 for analogue sticks. */
  rate: number;
  /** Mouse or trackpad travel since the last frame, radians: right and up are positive. */
  aimX: number;
  aimY: number;
  /** Free look, radians: right and up are positive. */
  lookYaw: number;
  lookPitch: number;
  /** Pressed since the last frame. */
  start: boolean;
  /** Parachute. With SimOptions.arcade `start` no longer opens it. */
  chute: boolean;
  camera: boolean;
  restart: boolean;
  pause: boolean;
  mute: boolean;
  /** Back to the title, to choose another place or weather. */
  title: boolean;
  /** A click while the pointer was free: carry on when paused. */
  resume: boolean;
  /** Camera distance: natural logarithm of the wanted change since the last frame, positive is further away. */
  zoom: number;
  /** -1 or 1 to choose another exit or another weather on the title. */
  exit: number;
  weather: number;
}
export const idleInput = (): InputFrame => ({
  pitch: 0, roll: 0, tuck: 0, spread: 0, jet: 0, trick: 0, rate: 16, aimX: 0, aimY: 0, lookYaw: 0, lookPitch: 0,
  start: false, chute: false, camera: false, restart: false, pause: false, mute: false, title: false, resume: false, zoom: 0, exit: 0, weather: 0,
});

const up: Vec3 = [0, 0, 0];

/**
 * The attitude that bends the path with acceleration `a` (m/s2, world axes, across the path): gravity is carried on top,
 * the sum gives bank and lift, and lift gives the angle of attack.
 */
export function pullCommand(s: Readonly<SuitState>, ax: number, ay: number, az: number, tuck: number, out: Command): Command {
  const sg = Math.sin(s.gamma), cg = Math.cos(s.gamma), hx = Math.sin(s.heading), hz = -Math.cos(s.heading);
  vset(up, -sg * hx, cg, -sg * hz);
  const lift = Math.max(ax * up[0] + (ay + G) * up[1] + az * up[2], 0.25 * G);
  const side = -ax * hz + az * hx;
  const bankMax = lerp(SUIT.bankMax, SUIT.bankMaxTuck, tuck);
  out.bank = clamp(Math.atan2(side, lift), -bankMax, bankMax);
  const area = lerp(SUIT.area, SUIT.areaTuck, tuck) * lerp(1, 0.8, tuck) * lerp(0.3, 1, s.pressure);
  const cl = (Math.sqrt(lift * lift + side * side) * SUIT.mass) / (Math.max(120, s.q) * area);
  out.alpha = Math.min(alphaForLift(cl), SUIT.alphaMax);
  out.tuck = tuck;
  return out;
}

/**
 * Turns device input into the attitude the pilot holds. Runs in the fixed step, so feel never depends on the frame rate.
 *
 * Mouse and trackpad: sideways travel points where to go, and the pilot banks until the path gets there. Up and down pulls
 * or pushes and springs back by itself, so a swipe is a gesture and nothing has to be held.
 */
export class Pilot {
  readonly stick: Stick = { pitch: 0, roll: 0, tuck: 0 };
  readonly cmd: Command = { alpha: 0, bank: 0, tuck: 0 };
  /** Extra load in g that would just clear the ground ahead. Set by the sim, 0 when the way is free. */
  danger = 0;
  private flinch = 0;
  /** Heading the mouse points at, radians, while `aiming`. */
  private toward = 0;
  private aiming = false;
  /** -1 push .. 1 pull from the mouse. */
  private pull = 0;
  private quiet = 0;
  private raw: InputFrame = idleInput();

  reset(): void {
    this.stick.pitch = this.stick.roll = this.stick.tuck = 0;
    this.pull = this.danger = this.flinch = 0;
    this.aiming = false;
    this.quiet = 9;
  }

  /** Once per frame: mouse travel moves the target. `heading` is the way the pilot goes over the ground. */
  look(f: Readonly<InputFrame>, heading: number): void {
    if (!f.aimX && !f.aimY) return;
    if (!this.aiming) this.toward = heading;
    this.aiming = true;
    this.quiet = 0;
    this.toward = heading + clamp(wrap(this.toward + f.aimX - heading), -80 * DEG, 80 * DEG);
    this.pull = clamp(this.pull + f.aimY * 3.2, -1, 1);
  }

  private move(f: Readonly<InputFrame>, roll: number, pitch: number, dt: number): void {
    const s = this.stick, k = damp(f.rate, dt), out = damp(f.rate * 1.25, dt);
    s.pitch += (pitch - s.pitch) * (Math.abs(pitch) < Math.abs(s.pitch) ? out : k);
    s.roll += (roll - s.roll) * (Math.abs(roll) < Math.abs(s.roll) || roll * s.roll < 0 ? out : k);
    s.tuck += (f.tuck - s.tuck) * damp(5, dt);
  }

  /** Springs the mouse pull back and lets go of the heading once it is reached. */
  private settle(heading: number, dt: number): number {
    this.quiet += dt;
    // A dive is held a little longer than a pull: nobody stalls because of a forgotten swipe.
    if (this.quiet > 0.12) this.pull *= Math.exp(-dt / (this.pull > 0 ? 0.9 : 1.7));
    const off = wrap(this.toward - heading);
    if (this.aiming && this.quiet > 0.8 && Math.abs(off) < 0.3 * DEG && Math.abs(this.pull) < 0.03) this.aiming = false;
    return off;
  }

  /** Suit: returns the attitude to hold in this step. `turn` is the turn rate of the path, rad/s. */
  fly(f: Readonly<InputFrame>, s: Readonly<SuitState>, exit: ExitHelp, heading: number, turn: number, dt: number): Command {
    let roll = f.roll, pitch = f.pitch;
    const off = this.settle(heading, dt);
    if (Math.abs(f.roll) > 0.05) this.aiming = false; // keys and sticks win
    if (this.aiming) {
      // Small corrections are quick, large turns gentle: a hard bank costs height.
      const time = lerp(0.95, 1.9, smoothstep(8 * DEG, 45 * DEG, Math.abs(off)));
      const bank = Math.atan((s.airspeed * (off - turn * 0.45)) / (time * G));
      roll = clamp(bank / lerp(SUIT.bankMax, SUIT.bankMaxTuck, this.stick.tuck), -0.85, 0.85);
    }
    if (Math.abs(f.pitch) < 0.05) pitch = -this.pull * (this.pull > 0 ? 0.85 : 1);
    this.move(this.aiming || this.pull ? ((this.raw.rate = Math.max(f.rate, 11)), (this.raw.tuck = f.tuck), this.raw) : f, roll, pitch, dt);
    const c = stickCommand(s, this.stick, exit, this.cmd);
    // Nobody flies into the ground without pulling. Unless the player pushes, the body flares for the last obstacle: just
    // as much as it needs, and only what speed and arms can give.
    const scared = saturate(this.danger / 0.35) * (1 - saturate(Math.max(pitch, f.tuck * 0.7) * 5));
    this.flinch += (scared - this.flinch) * damp(scared > this.flinch ? 9 : 4, dt);
    if (this.flinch > 0.01 && s.q > 250) {
      const cl = (this.danger * 1.15 * G * SUIT.mass) / (s.q * SUIT.area * Math.max(0.4, Math.cos(s.bank)));
      c.alpha = Math.max(c.alpha, Math.min(c.alpha + this.flinch * cl * 0.52, 29 * DEG));
    }
    return c;
  }

  /** Canopy: the stick becomes the toggles. */
  steerCanopy(f: Readonly<InputFrame>, heading: number, turn: number, dt: number): Stick {
    const off = this.settle(heading, dt);
    if (Math.abs(f.roll) > 0.05) this.aiming = false;
    const roll = this.aiming ? clamp(off * 1.5 - turn * 0.6, -1, 1) : f.roll;
    const pitch = Math.abs(f.pitch) < 0.05 ? -this.pull : f.pitch;
    this.raw.rate = this.aiming || this.pull ? 11 : f.rate;
    this.raw.tuck = 0;
    this.move(this.raw, roll, pitch, dt);
    return this.stick;
  }
}
