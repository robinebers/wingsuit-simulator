/**
 * The one per-frame state object. The sim writes it, everything else (renderer, audio, HUD) only reads it.
 *
 * World frame: metres, x east, y up (elevation above sea level), z south. Positions are JS doubles.
 *
 * Pilot root frame: -Z is the facing / flight direction, +Y is up, +X is right. In flight the pilot lies prone along
 * -Z (head towards -Z, belly towards -Y). Standing, the pilot stands along +Y and faces -Z. Animation clips move
 * between those poses inside the same root frame.
 */

export type Vec3 = [number, number, number];
/** x, y, z, w. Rotates root/camera space into world space. */
export type Quat = [number, number, number, number];

export type Phase =
  | 'loading'
  | 'title' // standing on the exit point, slow cinematic camera
  | 'countdown' // 3, 2, 1
  | 'exit' // pushing off and falling, suit pressurising (first ~4 s)
  | 'flight'
  | 'deploy' // parachute coming out (~3 s)
  | 'canopy' // under parachute
  | 'landed'
  | 'crashed';

export type CameraMode = 'chase' | 'helmet' | 'cinematic';

export type GameEvent =
  | { type: 'countdown'; value: 3 | 2 | 1 }
  | { type: 'jump' }
  | { type: 'pressurized' }
  | { type: 'nearMiss'; value: number; dir: Vec3 } // closest distance in metres
  | { type: 'trick'; name: TrickName; value: number } // points, multiplier included
  | { type: 'ring'; value: number; kind: RingKind; middle: boolean; streak: number } // points, multiplier included
  | { type: 'ringMissed'; value: number } // how many went by
  | { type: 'courseDone'; value: number } // rings taken
  | { type: 'combo'; value: number } // the new multiplier
  | { type: 'bank'; value: number } // points that are safe now
  | { type: 'jet'; value: 0 | 1 } // ignition, or the tank has just run dry
  | { type: 'scrape'; value: number } // bounced off the ground, m/s into it
  | { type: 'cloudEnter' }
  | { type: 'cloudExit' }
  | { type: 'deploy' }
  | { type: 'canopyOpen' }
  | { type: 'land'; value: number } // touchdown speed, m/s
  | { type: 'impact'; value: number } // impact speed, m/s
  | { type: 'lightning'; pos: Vec3; energy: number } // flash now, thunder arrives with the speed of sound
  | { type: 'reset' }
  | { type: 'cameraMode'; value: CameraMode };

export type TrickName = 'roll' | 'close' | 'wild' | 'insane' | 'trees' | 'roof' | 'wire';

export interface Ring {
  pos: Vec3;
  /** Direction of flight through it. */
  dir: Vec3;
  /** Radius, metres. */
  r: number;
  /** `gold` is small and pays three times, `turbo` fills the tank and shoots forwards, `moving` swings by `sway` to both sides. */
  kind: RingKind;
  sway?: Vec3;
}
export type RingKind = 'gate' | 'moving' | 'gold' | 'turbo' | 'finish';

/** The rings of a flight by hand, see src/sim/course.ts. Empty for scripted flights. */
export interface Course {
  rings: readonly Ring[];
  /** Seconds since the last reset without pauses: moving rings and `at` count in it. */
  clock: number;
  /** What became of each: 0 still ahead, 1 taken, 2 through the middle, 3 missed. And when. */
  marks: number[];
  at: number[];
  /** The ring to take now, `rings.length` after the last. */
  next: number;
  got: number;
  /** Rings in a row. */
  streak: number;
  /** Seconds from the jump to the last ring. */
  time: number;
}

/** The combo of a flight by hand, see src/sim/arcade.ts. */
export interface Flow {
  /** The arcade wings have the controls. */
  on: boolean;
  /** Points that are safe, and those of the running combo before `mult`. */
  score: number;
  run: number;
  mult: number;
  /** 0 .. 1 towards the next multiplier, and how much time the combo has left. */
  heat: number;
  left: number;
  /** 0 .. 1 how wild it is: speed, camera and streaks follow. */
  rush: number;
  /** 0 .. 1 wings spread wide to go slow. */
  spread: number;
  /** 0 .. 1 what is left for the jet, and how hard it burns now. */
  fuel: number;
  burn: number;
  /** Angle of a barrel roll in progress, radians, right positive. */
  spin: number;
}

export interface Controls {
  /** -1 pull up / flare .. +1 push into a dive. Smoothed. */
  pitch: number;
  /** -1 bank left .. +1 bank right. Smoothed. */
  roll: number;
  /** 0 .. 1, arms swept back for speed. */
  tuck: number;
  /** Free look offsets in radians, yaw and pitch. */
  lookYaw: number;
  lookPitch: number;
}

export interface CameraState {
  mode: CameraMode;
  pos: Vec3;
  quat: Quat;
  /** Vertical field of view in radians of the rectilinear render. */
  fovY: number;
  /** True only on a frame where the camera jumped. Temporal history must be dropped. */
  cut: boolean;
  /** 0 .. 1 how violently the camera is buffeted. */
  shake: number;
  /** World velocity of the camera, m/s. */
  vel: Vec3;
}

export interface FlightStats {
  airtime: number;
  distance: number;
  verticalDrop: number;
  /** m/s */
  maxSpeed: number;
  /** metres, smallest distance to terrain, trees or buildings in flight */
  minProximity: number;
}

/**
 * The weather right now. Written by src/game/weather.ts (owner: weather), read by everyone: sky draws the clouds and haze,
 * the sim blows the pilot around, audio plays wind, rain and thunder, surfaces get wet or snowy. Values change smoothly.
 */
export interface WeatherState {
  /** Id of the preset the weather is moving towards. */
  preset: string;
  /** 0 .. 1 share of the sky covered by the low cloud layer. */
  cloudCover: number;
  /** 0 fair-weather clouds .. 1 dark towering storm cells. */
  storm: number;
  /** Cloud layer in metres above sea level. */
  cloudBase: number;
  cloudTop: number;
  /** 0 .. 1 high thin ice clouds. */
  cirrus: number;
  /** Aerosol multiplier: 1 is a crisp alpine morning, 4 is milky. */
  haze: number;
  /** 0 .. 1 mist lying in the valley. */
  fog: number;
  /** 0 .. 1 overall shower strength. precipHere is what falls at the camera. */
  precipitation: number;
  precipHere: number;
  /** Metres above sea level: snow falls above, rain below, sleet around it. */
  freezingLevel: number;
  /** 0 .. 1 new snow on surfaces above snowLine (metres above sea level). */
  freshSnow: number;
  snowLine: number;
  /** 0 .. 1 how wet surfaces are below the snow line. */
  wetness: number;
  /** Azimuth the wind comes from, radians clockwise from north, and its mean speed at ridge height in m/s. */
  windFrom: number;
  windSpeed: number;
  /** 0 .. 1 gustiness. */
  gust: number;
  /** Metres the air mass has moved since the start (x, z). Clouds and showers drift by this. */
  drift: [number, number];
  /** 0 .. 1 brightness of a lightning flash in this frame, and where it is. */
  lightning: number;
  lightningPos: Vec3;
}

export interface GameState {
  phase: Phase;
  /** Seconds since the phase began. */
  phaseTime: number;
  /** Seconds since the app started, and the length of this frame. Both are real time, not slowed. */
  time: number;
  dt: number;
  /** Simulation speed. 1 is real time, smaller is slow motion. */
  timeScale: number;
  paused: boolean;

  // Pilot
  pos: Vec3;
  quat: Quat;
  /** World velocity in m/s. */
  vel: Vec3;
  /** Angular velocity in the root frame, rad/s. */
  angVel: Vec3;
  /** Speed relative to the air, m/s. This is what the HUD shows and the wind sound follows. */
  airspeed: number;
  /** Angle of attack, sideslip and bank in radians. */
  aoa: number;
  sideslip: number;
  bank: number;
  /** Felt load factor, 1 is level flight. */
  gLoad: number;
  /** 0 collapsed fabric .. 1 fully pressurised suit. */
  pressure: number;
  /** 0 packed .. 1 fully open parachute. */
  canopy: number;
  controls: Controls;

  // Surroundings
  /** Height above the ground straight below, metres. */
  agl: number;
  /** Distance to the nearest surface in any direction, metres, capped at 250. */
  proximity: number;
  /** Unit vector from the pilot to that surface. */
  proximityDir: Vec3;
  /** 0 .. 1 strength of the air turbulence right now. */
  turbulence: number;
  /** 0 .. 1 how deep inside a cloud the camera is. */
  inCloud: number;
  /** Air movement at the pilot, m/s. */
  wind: Vec3;

  /** Sun direction: azimuth in radians clockwise from north, elevation above the horizon. */
  sunAzimuth: number;
  sunElevation: number;

  weather: WeatherState;

  camera: CameraState;
  stats: FlightStats;
  /** Events raised this frame. Cleared at the start of the next frame. */
  events: GameEvent[];

  // Added by the sim ---------------------------------------------------------------------------------------------------
  /** Id of the exit point in use, see public/world/exits.json. */
  exitId: string;
  /** Name of the scripted flight that has the controls, '' when a person flies. */
  autopilot: string;
  /** Toggled with M. Audio is silent while true. */
  muted: boolean;
  /** 0 attached flow .. 1 fully stalled suit (or canopy). */
  stall: number;
  /** True while the body slides over snow or grass. */
  sliding: boolean;
  /** What the nearest surface is. */
  proximityKind: 'none' | 'terrain' | 'tree' | 'building' | 'cable';
  /** 0 .. 1 parachute damage from an opening at too much speed. */
  canopyDamage: number;
  /** The one key worth suggesting right now, '' for none. 'wait': the start was pressed, but the trees and houses are still on their way. */
  hint: '' | 'start' | 'wait' | 'deploy' | 'flare' | 'restart';
  flow: Flow;
  course: Course;
}

export function createGameState(): GameState {
  return {
    phase: 'loading',
    phaseTime: 0,
    time: 0,
    dt: 1 / 60,
    timeScale: 1,
    paused: false,
    pos: [0, 0, 0],
    quat: [0, 0, 0, 1],
    vel: [0, 0, 0],
    angVel: [0, 0, 0],
    airspeed: 0,
    aoa: 0,
    sideslip: 0,
    bank: 0,
    gLoad: 1,
    pressure: 0,
    canopy: 0,
    controls: { pitch: 0, roll: 0, tuck: 0, lookYaw: 0, lookPitch: 0 },
    agl: 0,
    proximity: 250,
    proximityDir: [0, -1, 0],
    turbulence: 0,
    inCloud: 0,
    wind: [0, 0, 0],
    sunAzimuth: (128 * Math.PI) / 180,
    sunElevation: (36 * Math.PI) / 180,
    weather: {
      preset: 'broken', cloudCover: 0.5, storm: 0.1, cloudBase: 2550, cloudTop: 3150, cirrus: 0.3, haze: 1, fog: 0.15,
      precipitation: 0, precipHere: 0, freezingLevel: 2600, freshSnow: 0, snowLine: 2600, wetness: 0,
      windFrom: (300 * Math.PI) / 180, windSpeed: 8, gust: 0.4, drift: [0, 0], lightning: 0, lightningPos: [0, 3000, 0],
    },
    camera: { mode: 'chase', pos: [0, 0, 0], quat: [0, 0, 0, 1], fovY: 1.1, cut: true, shake: 0, vel: [0, 0, 0] },
    stats: { airtime: 0, distance: 0, verticalDrop: 0, maxSpeed: 0, minProximity: 250 },
    events: [],
    exitId: '',
    autopilot: '',
    muted: false,
    stall: 0,
    sliding: false,
    proximityKind: 'none',
    canopyDamage: 0,
    hint: '',
    flow: { on: false, score: 0, run: 0, mult: 1, heat: 0, left: 0, rush: 0, spread: 0, fuel: 1, burn: 0, spin: 0 },
    course: { rings: [], clock: 0, marks: [], at: [], next: 0, got: 0, streak: 0, time: 0 },
  };
}

/** Unit vector pointing from the ground towards the sun, in world axes. */
export function sunDirection(azimuth: number, elevation: number): Vec3 {
  const c = Math.cos(elevation);
  return [Math.sin(azimuth) * c, Math.sin(elevation), -Math.cos(azimuth) * c];
}
