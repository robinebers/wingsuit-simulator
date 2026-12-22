import { clamp, lerp, quat, smoothstep, v3 } from '../engine/math';
import type { GameState, Quat, Vec3 } from '../game/state';
import { windLevel } from './dsp/util';
import { P, PARAM_COUNT } from './params';
import type { ListenerWorld } from './places';

/** Where the pilot is at the mercy of the air. */
const AIRBORNE = new Set(['exit', 'flight', 'deploy', 'canopy']);
/** How much of each reverb the surroundings give, 0 .. 1. */
export interface Spaces {
  summit: number;
  valley: number;
  rock: number;
}

/** A direction in the listener's head: x right, y up, f forward. */
export type HeadDir = [x: number, y: number, f: number];

/** 0 what falls at the camera is rain .. 1 it is snow. Sleet lives in between. */
const frozen = (s: GameState): number =>
  smoothstep(s.weather.freezingLevel - 260, s.weather.freezingLevel + 160, s.camera.pos[1]);

/** Turns the game state into what the ears, the body and the fear of the pilot would report. */
export class Senses {
  /** The control block for the audio thread. */
  readonly values = new Float32Array(PARAM_COUNT);
  readonly spaces: Spaces = { summit: 1, valley: 0, rock: 0 };
  /** 0 calm .. 1 mortal fear. Rises in a second, takes half a minute to fade. */
  arousal = 0.12;
  airborne = false;
  /** 0 clear .. 1 the world behind cotton wool: fog, falling snow, the inside of a cloud. */
  hush = 0;
  surfaceAt: ListenerWorld['surfaceAt'];
  groundAt: ListenerWorld['groundAt'];
  /** Seconds in the current flight, 0 on the ground. */
  private aloft = 0;
  private lastRoll = 0;
  private lastPitch = 0;
  private work = 0;
  private suitOn = 0;
  private toHead: Quat = [0, 0, 0, 1];
  /** Where the pilot stood when the flight began. */
  readonly exit: Vec3 = [0, 0, 0];

  /** World direction or offset to head frame. */
  head(v: Vec3): HeadDir {
    const h = quat.rotate(this.toHead, v);
    return [h[0], h[1], -h[2]];
  }

  startle(amount: number): void {
    this.arousal = Math.min(1, this.arousal + amount);
  }

  update(s: GameState, dt: number): void {
    const v = this.values;
    const cam = s.camera;
    this.toHead = quat.conjugate(cam.quat);
    this.airborne = AIRBORNE.has(s.phase);
    this.aloft = this.airborne ? this.aloft + dt * s.timeScale : 0;
    if (s.phase === 'title' || s.phase === 'countdown') {
      this.exit[0] = s.pos[0];
      this.exit[1] = s.pos[1];
      this.exit[2] = s.pos[2];
    }

    // A camera that does not fly along hears its own wind and the pilot from outside.
    const outside = cam.mode === 'cinematic' && this.airborne;
    const carrier = outside ? cam.vel : s.vel;
    const air = v3.sub(carrier, s.wind);
    const relative = v3.length(air);
    const speed = outside ? relative : Math.max(s.airspeed, 0);
    v[P.speed] = this.airborne || s.sliding ? speed : 0;
    if (relative > 0.5) {
      const from = this.head(v3.scale(air, 1 / relative));
      v[P.flowX] = from[0];
      v[P.flowY] = from[1];
      v[P.flowF] = from[2];
    } else {
      v[P.flowX] = 0;
      v[P.flowY] = 0;
      v[P.flowF] = 1;
    }
    v[P.bank] = s.bank;
    v[P.rollRate] = -s.angVel[2];
    // Flat on the air after the exit, the flow is as separated as in a stall.
    v[P.separation] = this.airborne && s.canopy < 0.5 ? Math.max(s.stall, smoothstep(0.62, 1, Math.abs(s.aoa))) : 0;
    v[P.pressure] = s.pressure;
    v[P.turbulence] = s.turbulence;
    v[P.shake] = cam.shake;
    v[P.tuck] = s.controls.tuck;
    v[P.helmet] = cam.mode === 'helmet' ? 1 : cam.mode === 'chase' ? 0.5 : 0;
    this.suitOn += ((this.airborne && !outside ? 1 : 0) - this.suitOn) * Math.min(1, dt * 12);
    v[P.suit] = this.suitOn;

    const ground = v3.length(s.vel);
    const flying = this.airborne && !outside;
    v[P.proxDist] = flying ? s.proximity : 250;
    const p = this.head(s.proximityDir);
    v[P.proxX] = p[0];
    v[P.proxY] = p[1];
    v[P.proxF] = p[2];
    // Needles and leaves scatter, rock and roofs throw the sound straight back. Grass and snow lie in between.
    const flat = -s.proximityDir[1];
    v[P.proxSoft] = s.proximityKind === 'tree' ? 1 : s.proximityKind === 'terrain' ? 0.35 * smoothstep(0.75, 0.97, flat) : 0;
    v[P.groundSpeed] = ground;

    v[P.canopy] = outside ? 0 : s.canopy;
    v[P.damage] = s.canopyDamage;
    v[P.slide] = s.sliding ? smoothstep(0.5, 22, ground) : 0;
    v[P.slideGrit] = 1 - smoothstep(2000, 2500, s.pos[1]);
    v[P.timeScale] = clamp(s.timeScale, 0.05, 1);
    v[P.cloud] = s.inCloud;

    const rollRate = Math.abs(s.controls.roll - this.lastRoll) / dt;
    const pitchRate = Math.abs(s.controls.pitch - this.lastPitch) / dt;
    this.lastRoll = s.controls.roll;
    this.lastPitch = s.controls.pitch;
    const pull = clamp(0.5 * Math.abs(s.controls.roll) + 0.6 * Math.max(-s.controls.pitch, 0) + 0.22 * (rollRate + pitchRate), 0, 1);
    this.work += (pull - this.work) * Math.min(1, dt * (pull > this.work ? 14 : 3));
    v[P.toggles] = this.work;

    v[P.flybyLevel] = 0;
    if (outside) {
      const to = v3.sub(s.pos, cam.pos);
      const range = Math.max(v3.length(to), 1);
      const dir = v3.scale(to, 1 / range);
      const at = this.head(dir);
      v[P.flybyLevel] = windLevel(s.airspeed) * (1 - 0.8 * s.canopy);
      v[P.flybyX] = at[0];
      v[P.flybyY] = at[1];
      v[P.flybyF] = at[2];
      v[P.flybyDist] = range;
      v[P.flybyClosing] = -v3.dot(v3.sub(s.vel, cam.vel), dir);
    }

    this.feel(s, dt, outside);
    this.weather(s, v3.length(s.wind), outside);
    this.surroundings(s);
    v[P.awake] = s.phase === 'loading' || s.paused ? 0 : 1;
  }

  /** Breath and heart. */
  private feel(s: GameState, dt: number, outside: boolean): void {
    const v = this.values;
    const near = clamp(1 - s.proximity / 40, 0, 1) ** 1.4;
    const danger = this.airborne && s.canopy < 0.5 ? near * smoothstep(20, 50, s.airspeed) : 0;
    let aim: number;
    switch (s.phase) {
      case 'countdown':
        aim = 0.55;
        break;
      case 'exit':
        aim = 1;
        break;
      case 'flight':
        aim = clamp(0.42 + 0.3 * smoothstep(45, 75, s.airspeed) + 0.5 * danger + 0.25 * s.stall, 0, 1);
        break;
      case 'deploy':
        aim = 0.8;
        break;
      case 'canopy':
        aim = lerp(0.62, 0.34, smoothstep(0, 45, s.phaseTime));
        break;
      case 'landed':
        aim = lerp(0.5, 0.12, smoothstep(0, 35, s.phaseTime));
        break;
      case 'crashed':
        aim = 0.3;
        break;
      default:
        aim = 0.14;
    }
    const pace = aim > this.arousal ? 0.9 : 0.11;
    this.arousal += (aim - this.arousal) * (1 - Math.exp(-dt * pace));
    const a = this.arousal;
    const load = Math.max(0, Math.abs(s.gLoad) - 1.7);
    v[P.breathRate] = 11 + 23 * a;
    v[P.breathEffort] = clamp(a ** 1.15 + 0.22 * load, 0, 1);
    v[P.heartRate] = 66 + 104 * a;

    const closeness = s.camera.mode === 'helmet' ? 1 : s.camera.mode === 'chase' ? 0.62 : 0.34;
    // Bone conducts breath to the ear, so it stays there under the roar, only just.
    const over = 1 + 0.9 * smoothstep(18, 58, v[P.speed]) * (1 - s.canopy);
    v[P.breathLevel] = outside || s.phase === 'crashed' ? 0 : closeness * over;
    const tension = s.phase === 'countdown' ? 0.85 : s.phase === 'title' ? 0.16 : s.phase === 'crashed' ? 0.7 : 0.2 + 0.7 * danger;
    v[P.heartLevel] = outside ? 0 : closeness * tension * (0.6 + 0.8 * a);
  }

  /** Wind, rain and snow at the head and on the land around. */
  private weather(s: GameState, wind: number, outside: boolean): void {
    const v = this.values;
    const w = s.weather;
    const ear = s.camera.pos;
    // Hanging under the canopy, half of the air that passes is the glide and half of it is felt behind the visor.
    const hanging = s.phase === 'canopy' ? 0.3 * s.airspeed + 0.35 * wind : 0;
    v[P.gale] = this.airborne && !outside ? hanging : wind;
    v[P.gusty] = clamp(0.35 * w.gust + s.turbulence, 0, 1);

    const ice = frozen(s);
    const fall = lerp(7.5, 1.5, ice);
    v[P.shower] = w.precipHere;
    v[P.ice] = ice;
    v[P.impact] = Math.hypot(this.airborne ? v[P.speed] : wind, fall);
    // Snow lands without a sound. Rain on grass and leaves is heard from a few hundred metres up.
    const height = Math.max(s.agl, 0);
    const wetGround = 1 - smoothstep(w.freezingLevel - 260, w.freezingLevel + 60, ear[1] - height);
    v[P.downpour] = (w.precipHere ** 0.8 * wetGround) / (1 + (height / 70) ** 1.6);
    v[P.downpourNear] = 1 / (1 + height / 16);
    const below = this.surfaceAt?.(ear[0], ear[2]);
    v[P.leaves] = below === undefined ? (s.proximityKind === 'tree' ? 0.8 : 0.3) : below === 5 ? 1 : 0.15;

    const mist = w.fog * (1 - smoothstep(1000, 1500, ear[1]));
    this.hush = clamp(Math.max(0.85 * s.inCloud, 0.6 * mist, 0.75 * w.precipHere * ice, 0.3 * w.precipHere), 0, 1);
  }

  private surroundings(s: GameState): void {
    const { spaces } = this;
    const w = s.weather;
    spaces.valley = 1 - smoothstep(1500, 2700, s.pos[1]);
    const bare = s.proximityKind === 'tree' ? 0.35 : 1;
    const close = 1 - smoothstep(4, 34, s.proximity);
    // Standing on it does not count as being close to a wall.
    const upright = this.airborne ? 1 : 0.4;
    spaces.rock = close * bare * upright * (1 - 0.7 * smoothstep(0.8, 0.98, -s.proximityDir[1]));
    spaces.summit = 1 - spaces.valley;
    // A low ceiling of cloud closes the valley like a hall. Falling and fresh snow drink the echo.
    const under = s.pos[1] < w.cloudBase ? w.cloudCover * (1 - smoothstep(120, 1100, w.cloudBase - s.pos[1])) : 0;
    const snow = Math.max(w.precipHere * frozen(s), s.pos[1] > w.snowLine ? 0.6 * w.freshSnow : 0);
    const wet = (1 + 1.1 * under) * (1 - 0.55 * snow);
    spaces.valley = (spaces.valley + 0.3 * under * spaces.summit) * wet;
    spaces.summit *= wet;
  }
}
