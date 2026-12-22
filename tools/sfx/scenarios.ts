import { clamp, quat, smoothstep } from '../../src/engine/math';
import { createGameState, type GameState, type Phase, type Vec3 } from '../../src/game/state';

/**
 * Scripted flights for listening tests. They fake the sim: each one moves a GameState through time the way the real
 * game would, so the sound engine cannot tell the difference.
 */
export interface Scenario {
  seconds: number;
  /** What to listen for. */
  about: string;
  start(s: GameState): void;
  step(s: GameState, t: number, dt: number): void;
}

type Keys = readonly (readonly [time: number, value: number])[];

/** Smooth curve through the given points. */
export function curve(keys: Keys, t: number): number {
  if (t <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) {
    const [t1, v1] = keys[i];
    const [t0, v0] = keys[i - 1];
    if (t < t1) return v0 + (v1 - v0) * smoothstep(t0, t1, t);
  }
  return keys[keys.length - 1][1];
}

const EXIT: Vec3 = [2050, 3962, 3010];
const VALLEY: Vec3 = [-2320, 1250, 900];
const MEADOW: Vec3 = [-1980, 812, -2700];

function enter(s: GameState, phase: Phase): void {
  s.phase = phase;
  s.phaseTime = 0;
}
/** True in the one frame that crosses time `at`. */
const crossing = (t: number, dt: number, at: number): boolean => t >= at && t - dt < at;

interface Attitude {
  /** Heading in degrees clockwise from north, flight path angle and bank in degrees. */
  heading?: number;
  path?: number;
  bank?: number;
  aoa?: number;
}

/** Points the pilot and the camera along a flight path and moves them. */
function fly(s: GameState, speed: number, dt: number, a: Attitude = {}): void {
  const { heading = 0, path = -22, bank = 0, aoa = 6 } = a;
  const h = (heading * Math.PI) / 180;
  const g = (path * Math.PI) / 180;
  const roll = (bank * Math.PI) / 180;
  const wasBank = s.bank;
  s.airspeed = speed;
  s.vel = [Math.sin(h) * Math.cos(g) * speed + s.wind[0], Math.sin(g) * speed + s.wind[1], -Math.cos(h) * Math.cos(g) * speed + s.wind[2]];
  s.bank = roll;
  s.aoa = (aoa * Math.PI) / 180;
  s.angVel = [0, 0, -(roll - wasBank) / dt];
  s.gLoad = clamp(1 / Math.max(Math.cos(roll), 0.3), 0.2, 3.5);
  s.quat = quat.fromYawPitchRoll(h, g + s.aoa * 0.9, roll);
  for (let i = 0; i < 3; i++) s.pos[i] += s.vel[i] * dt * s.timeScale;
  s.camera.vel = [...s.vel];
  s.camera.pos = [...s.pos];
  s.camera.quat = quat.fromYawPitchRoll(h + s.controls.lookYaw, g + 0.05, roll * 0.6);
}

/** Direction to a wall on one side of the flight path, in world axes. */
function side(s: GameState, toRight: number, down = 0): Vec3 {
  const r = quat.rotate(s.camera.quat, [toRight, -down, -0.1]);
  const l = Math.hypot(r[0], r[1], r[2]);
  return [r[0] / l, r[1] / l, r[2] / l];
}

function airborne(s: GameState, at: Vec3, camera: GameState['camera']['mode'] = 'helmet'): void {
  enter(s, 'flight');
  s.pos = [...at];
  s.pressure = 1;
  s.agl = 400;
  s.proximity = 250;
  s.proximityKind = 'terrain';
  s.turbulence = 0.1;
  s.wind = [2, 0, 0.5];
  s.camera.mode = camera;
}

export const SCENARIOS: Record<string, Scenario> = {
  exit: {
    seconds: 32,
    about: 'Silence and breeze on the summit, beeps, a breath, the push, the swell over four seconds, the suit slamming taut.',
    start(s) {
      enter(s, 'title');
      s.pos = [...EXIT];
      s.camera.mode = 'cinematic';
      s.camera.pos = [EXIT[0] + 3, EXIT[1] + 1, EXIT[2] + 2];
      s.wind = [3.4, 0.3, -1];
      s.proximity = 1;
      s.agl = 1;
      s.proximityKind = 'terrain';
      s.turbulence = 0.15;
    },
    step(s, t, dt) {
      if (crossing(t, dt, 9)) {
        enter(s, 'countdown');
        s.camera.mode = 'helmet';
        s.camera.cut = true;
        s.camera.pos = [...EXIT];
      }
      for (const n of [3, 2, 1] as const) if (crossing(t, dt, 12.2 - n)) s.events.push({ type: 'countdown', value: n });
      if (crossing(t, dt, 12.2)) {
        enter(s, 'exit');
        s.events.push({ type: 'jump' });
      }
      const f = t - 12.2;
      if (f < 0) return;
      // Drag eats into free fall: 9, 18, 26, 33 m/s after one to four seconds.
      const speed = f < 6 ? 45 * Math.tanh((9.4 * f) / 45) : curve([[6, 38.3], [13, 52], [20, 53]], f);
      s.pressure = smoothstep(10, 26, speed);
      const path = curve([[0, -80], [3, -78], [7, -42], [12, -24]], f);
      fly(s, speed, dt, { heading: -40, path, aoa: curve([[0, 88], [1.4, 60], [3.4, 24], [6, 9], [10, 6]], f), bank: curve([[0, 0], [9, 0], [12, 22], [15, -14], [18, 0]], f) });
      s.stall = 1 - smoothstep(0.55, 0.85, 1.5 - s.aoa);
      s.proximity = curve([[0, 1], [1, 6], [3, 14], [6, 45], [9, 250]], f);
      s.proximityDir = side(s, 0.2, 1);
      s.agl = 20 + f * 40;
      s.turbulence = curve([[0, 0.5], [4, 0.4], [8, 0.12]], f);
      s.camera.shake = curve([[0, 0.1], [3, 0.6], [7, 0.3], [12, 0.15]], f);
      if (crossing(f, dt, 3.55)) s.events.push({ type: 'pressurized' });
      if (crossing(f, dt, 5)) enter(s, 'flight');
    },
  },

  dive: {
    seconds: 34,
    about: 'Cruise at 185 km/h, arms back into a dive to 290 km/h, and out again. Level, brightness and flutter must follow.',
    start: (s) => airborne(s, [-600, 2700, 1200]),
    step(s, t, dt) {
      const speed = curve([[0, 51], [7, 51], [15, 80], [23, 80], [29, 50], [34, 47]], t);
      s.controls.tuck = curve([[6, 0], [8, 1], [23, 1], [25, 0]], t);
      s.controls.pitch = curve([[6, 0], [8, 0.8], [22, 0.6], [25, -0.5], [30, 0]], t);
      s.turbulence = curve([[0, 0.1], [15, 0.2], [23, 0.2], [30, 0.1]], t);
      s.camera.shake = curve([[0, 0.12], [15, 0.6], [23, 0.6], [30, 0.12]], t);
      fly(s, speed, dt, { heading: -50, path: curve([[0, -19], [10, -42], [22, -40], [29, -12]], t), bank: 6 * Math.sin(t * 0.7) });
      s.gLoad = curve([[0, 1], [8, 0.6], [12, 1], [23, 1], [25.5, 3.1], [29, 1]], t);
    },
  },

  wall: {
    seconds: 34,
    about: 'A limestone wall closes in on the left to 5 m, stays, two near misses, then treetops from the right.',
    start: (s) => airborne(s, VALLEY),
    step(s, t, dt) {
      const left = curve([[0, 90], [4, 60], [9, 9], [11, 5], [16, 5.5], [21, 60]], t);
      const right = curve([[20, 90], [25, 14], [27, 4], [28, 6], [30, 3.4], [34, 40]], t);
      const onLeft = left < right;
      const gap = Math.min(left, right);
      fly(s, 56 + 2 * Math.sin(t), dt, { heading: 5, path: -16, bank: curve([[0, -8], [9, -20], [16, 12], [21, 25], [27, 18], [34, 0]], t) });
      s.proximity = Math.min(250, gap * (1 + 0.16 * Math.sin(t * 7.3) + 0.1 * Math.sin(t * 17)));
      s.proximityDir = side(s, onLeft ? -1 : 1, onLeft ? 0.05 : 0.7);
      s.proximityKind = onLeft ? 'terrain' : 'tree';
      s.turbulence = 0.1 + 0.55 * Math.exp(-gap / 32);
      s.camera.shake = 0.12 + 0.4 * Math.exp(-gap / 20);
      for (const [at, d] of [[11.4, 4.2], [14.8, 4.6], [27.1, 3.2], [30.05, 2.6]] as const) {
        if (crossing(t, dt, at)) s.events.push({ type: 'nearMiss', value: d, dir: s.proximityDir });
      }
    },
  },

  stall: {
    seconds: 22,
    about: 'Nose up until the wing lets go: the roar fades into violent flogging, then the suit bites again.',
    start: (s) => airborne(s, [-1500, 2100, 2400]),
    step(s, t, dt) {
      const speed = curve([[0, 48], [4, 46], [9, 23], [11, 21], [16, 44], [22, 50]], t);
      const aoa = curve([[3, 6], [8, 42], [11, 48], [13, 20], [16, 6]], t);
      fly(s, speed, dt, { heading: 10, path: curve([[0, -18], [8, 6], [11, -30], [15, -48], [22, -20]], t), aoa, bank: 9 * Math.sin(t * 2.3) * smoothstep(7, 9, t) * (1 - smoothstep(12, 14, t)) });
      s.stall = 1 / (1 + Math.exp((39 - aoa) / 2.2));
      s.pressure = curve([[0, 1], [9, 0.75], [11, 0.55], [14, 1]], t);
      s.turbulence = 0.12 + 0.3 * s.stall;
      s.camera.shake = 0.12 + 0.6 * s.stall;
      s.controls.pitch = curve([[2, 0], [6, -1], [10, -1], [12, 0.6], [16, 0]], t);
    },
  },

  canopy: {
    seconds: 64,
    about: 'Pilot chute, lines, crack with echoes from both walls, then sudden quiet: river, falls, bells, birds. Toggles. Touchdown.',
    start: (s) => airborne(s, [-2250, 1180, -1050]),
    step(s, t, dt) {
      if (crossing(t, dt, 4)) {
        enter(s, 'deploy');
        s.events.push({ type: 'deploy' });
      }
      if (crossing(t, dt, 6.7)) {
        enter(s, 'canopy');
        s.events.push({ type: 'canopyOpen' });
      }
      const landing = 46;
      if (crossing(t, dt, landing)) {
        enter(s, 'landed');
        s.events.push({ type: 'land', value: 4.5 });
        s.airspeed = 0;
        s.vel = [0, 0, 0];
        s.camera.vel = [0, 0, 0];
      }
      if (t >= landing) {
        s.canopy = curve([[landing, 1], [landing + 1.5, 0]], t);
        s.wind = [0.4, 0, 1.6];
        s.gLoad = 1;
        s.controls.roll = s.controls.pitch = 0;
        return;
      }
      s.canopy = curve([[4.9, 0], [5.6, 0.2], [6.5, 0.7], [6.75, 1]], t);
      const turn = curve([[14, 0], [16, 0.7], [20, 0.7], [22, 0], [28, 0], [29, -0.9], [33, -0.9], [34.5, 0]], t);
      s.controls.roll = turn;
      s.controls.pitch = curve([[43.6, 0], [45, -1]], t);
      const speed = curve([[0, 50], [5, 47], [6.6, 30], [8, 12], [44, 11.5], [46, 5]], t);
      const path = t < 5 ? -20 : curve([[5, -20], [7, -60], [9, -20]], t);
      fly(s, speed, dt, { heading: curve([[0, 5], [16, 5], [22, 95], [28, 95], [34, -10]], t), path, bank: turn * 25 });
      s.pressure = curve([[6, 1], [8, 0]], t);
      s.gLoad = t > 5.6 && t < 8 ? 1 + 2.6 * Math.sin(((t - 5.6) / 2.4) * Math.PI) : 1 + 0.4 * Math.abs(turn);
      s.agl = Math.max(MEADOW[1] < s.pos[1] ? (landing - t) * 5.4 : 0, 0);
      s.proximity = Math.min(250, s.agl + 1);
      s.proximityDir = [0, -1, 0];
      s.turbulence = 0.12;
      s.camera.shake = curve([[0, 0.12], [5.5, 0.5], [6.8, 1], [9, 0.05]], t);
    },
  },

  crash: {
    seconds: 18,
    about: 'Mid-roar into the ground: everything is cut at once, a thud without treble, ringing, a slow return.',
    start: (s) => airborne(s, [-2100, 1100, 300]),
    step(s, t, dt) {
      const hit = 5;
      if (crossing(t, dt, hit)) {
        enter(s, 'crashed');
        s.events.push({ type: 'impact', value: 58 });
        s.airspeed = 0;
        s.vel = [0, 0, 0];
        s.camera.vel = [0, 0, 0];
      }
      if (t >= hit) return;
      fly(s, curve([[0, 54], [5, 60]], t), dt, { heading: 0, path: -30 });
      s.proximity = Math.max(1.5, (hit - t) * 26);
      s.proximityDir = side(s, 0, 1);
      s.agl = s.proximity;
      s.turbulence = 0.3;
    },
  },

  cloud: {
    seconds: 24,
    about: 'Into a cloud: treble dulls, ice ticks on the visor. Then two seconds of slow motion.',
    start: (s) => airborne(s, [-900, 2300, 1500], 'chase'),
    step(s, t, dt) {
      s.inCloud = curve([[4, 0], [5, 1], [10, 1], [11, 0]], t);
      if (crossing(t, dt, 4.2)) s.events.push({ type: 'cloudEnter' });
      if (crossing(t, dt, 10.8)) s.events.push({ type: 'cloudExit' });
      s.timeScale = curve([[14.6, 1], [15, 0.25], [17.6, 0.25], [18.2, 1]], t);
      s.turbulence = 0.12 + 0.4 * s.inCloud;
      s.camera.shake = 0.15 + 0.2 * s.inCloud;
      fly(s, 55, dt, { heading: -20, path: -20, bank: 20 * Math.sin(t * 0.6) });
    },
  },

  ledge: {
    seconds: 46,
    about: 'Waiting on the edge in a storm: gusts to 24 m/s and lulls, snow ticking on the helmet, thunder from 6 km, 450 m and 11 km.',
    start(s) {
      enter(s, 'title');
      s.pos = [...EXIT];
      s.camera.mode = 'helmet';
      s.camera.pos = [EXIT[0], EXIT[1] + 1.7, EXIT[2]];
      s.proximity = 1;
      s.agl = 1;
      s.proximityKind = 'terrain';
      Object.assign(s.weather, { storm: 0.8, cloudCover: 0.95, cloudBase: 3500, cloudTop: 6000, precipitation: 0.7, precipHere: 0.55, windSpeed: 15, gust: 0.9, freshSnow: 0.6 });
    },
    step(s, t, dt) {
      const blow = curve([[0, 8], [4, 15], [6, 7], [9, 6], [13, 21], [16, 24], [19, 9], [24, 5], [28, 5], [33, 18], [36, 11], [41, 22], [46, 12]], t);
      const from = 5.2 + 0.4 * Math.sin(t * 0.5);
      const gust = blow * (1 + 0.1 * Math.sin(t * 3.1) + 0.07 * Math.sin(t * 7.7));
      s.wind = [-Math.sin(from) * gust, 0.12 * gust, Math.cos(from) * gust];
      s.turbulence = clamp(blow / 30, 0, 1);
      s.weather.precipHere = curve([[0, 0.3], [12, 0.75], [22, 0.25], [30, 0.3], [40, 0.8]], t);
      s.controls.lookYaw = curve([[8, 0], [10, 1.1], [22, 1.1], [24, 0]], t);
      s.camera.quat = quat.fromYawPitchRoll(-0.7 + s.controls.lookYaw, -0.1, 0);
      const flash = (at: number, pos: Vec3, energy: number): void => {
        if (crossing(t, dt, at)) s.events.push({ type: 'lightning', pos, energy });
      };
      flash(1, [EXIT[0] - 4800, 2100, EXIT[2] - 3600], 0.9);
      flash(24.5, [EXIT[0] - 380, 3480, EXIT[2] - 250], 1);
      flash(25.5, [EXIT[0] + 9000, 5000, EXIT[2] + 6500], 1);
    },
  },

  rain: {
    seconds: 62,
    about: 'Into a shower at 200 km/h (patter turns to a hard hiss), parachute, rain drumming on the nylon, forest and meadow rising, thunder in the valley, a wet landing.',
    start(s) {
      airborne(s, [-2250, 1700, -300]);
      Object.assign(s.weather, { storm: 0.6, cloudCover: 0.9, cloudBase: 1900, cloudTop: 4500, precipitation: 0.8, freezingLevel: 2700, wetness: 0.8, windSpeed: 7, gust: 0.6, fog: 0.5 });
    },
    step(s, t, dt) {
      SCENARIOS.canopy.step(s, clamp(t - 12, 0.001, 60), dt);
      if (t < 13) {
        enter(s, 'flight');
        fly(s, curve([[0, 48], [6, 56], [12, 50]], t), dt, { heading: 5, path: -20 });
        s.canopy = 0;
        s.pressure = 1;
      }
      s.weather.precipHere = curve([[1.5, 0], [6, 0.85], [24, 0.8], [40, 0.6], [62, 0.7]], t);
      s.agl = Math.max(0, (58 - t) * 5.6);
      s.wind = [0.8 + Math.sin(t * 0.7), 0.2, 2.6 + 1.6 * Math.sin(t * 0.43)];
      if (crossing(t, dt, 29)) s.events.push({ type: 'lightning', pos: [-3600, 1500, 1400], energy: 1 });
    },
  },

  sleet: {
    seconds: 24,
    about: 'Down through the freezing level at 210 km/h: needles of snow, rattling ice pellets, then rain.',
    start(s) {
      airborne(s, [-400, 3150, 1800]);
      Object.assign(s.weather, { storm: 0.4, cloudCover: 0.7, cloudBase: 3400, precipitation: 0.8, precipHere: 0.8, freezingLevel: 2600 });
    },
    step(s, t, dt) {
      fly(s, 58, dt, { heading: -45, path: -48, bank: 8 * Math.sin(t) });
      s.weather.precipHere = 0.75 + 0.15 * Math.sin(t * 0.9);
    },
  },

  ears: {
    seconds: 36,
    about: 'Steady 190 km/h while the head turns left and right, then sideslip, then banks. Each ear must have its own story.',
    start: (s) => airborne(s, [-600, 2700, 1200]),
    step(s, t, dt) {
      s.controls.lookYaw = curve([[3, 0], [5, -1.2], [8, -1.2], [11, 1.2], [14, 1.2], [16, 0]], t);
      fly(s, 53, dt, { heading: -50, path: -19, bank: curve([[26, 0], [27.5, 60], [30, 60], [32, -60], [34, -60], [35.5, 0]], t) });
      // Slip: the body flies a little sideways through the air.
      const slip = curve([[17, 0], [18.5, 0.3], [21, 0.3], [23, -0.3], [25, -0.3], [26, 0]], t);
      s.sideslip = slip;
      s.camera.quat = quat.mul(quat.fromAxisAngle([0, 1, 0], slip), s.camera.quat);
    },
  },

  flyby: {
    seconds: 16,
    about: 'Standing camera: the pilot tears past from left to right with Doppler, 25 m away.',
    start(s) {
      airborne(s, [-2300, 1000, 0], 'cinematic');
    },
    step(s, t, dt) {
      fly(s, 58, dt, { heading: 0, path: -8 });
      // Overwrite the camera: it stands beside the path and looks across it.
      s.camera.mode = 'cinematic';
      s.camera.pos = [-2325, 1000 - 8 * 7.5, -58 * 7.5];
      s.camera.vel = [0, 0, 0];
      s.camera.quat = quat.fromYawPitchRoll(Math.PI / 2, 0, 0);
    },
  },
};

/** A flight of the real sim, as recorded by tools/tests/audio/record.mjs. */
export interface Recording {
  fps: number;
  frames: (Partial<GameState> & { events: GameState['events'] })[];
}

/** Adds a recorded flight to the list, frame by frame what the game would have handed to the sound engine. */
export function addRecording(name: string, r: Recording): void {
  let shown = -1;
  const show = (s: GameState, i: number): void => {
    const { events, weather, camera, ...rest } = structuredClone(r.frames[i]);
    Object.assign(s, rest);
    Object.assign(s.weather, weather);
    Object.assign(s.camera, camera);
    s.events.push(...events);
  };
  SCENARIOS[name] = {
    seconds: r.frames.length / r.fps,
    about: 'A recorded flight of the real sim.',
    start(s) {
      shown = 0;
      show(s, 0);
    },
    step(s, t, dt) {
      const time = s.time;
      const now = Math.min(Math.floor(t * r.fps), r.frames.length - 1);
      // Audio frames and game frames do not line up, so events of skipped frames must not get lost.
      while (shown < now) show(s, ++shown);
      s.time = time;
      s.dt = dt;
    },
  };
}

/** A fresh state at the start of a scripted flight. */
export function begin(name: string): GameState {
  const s = createGameState();
  SCENARIOS[name].start(s);
  return s;
}

/** Moves a scripted flight to time t, dt after the last call. Clears the events of the frame before. */
export function advance(name: string, s: GameState, t: number, dt: number): void {
  s.events.length = 0;
  s.camera.cut = false;
  s.dt = dt;
  s.time += dt;
  s.phaseTime += dt;
  SCENARIOS[name].step(s, t, dt);
}
