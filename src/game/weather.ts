/**
 * The weather: what the air over the Jungfrau does during one flight.
 *
 * A preset is a physically consistent set of targets. 'auto' tells one of several stories per run: it starts in one
 * preset and develops while the pilot flies. Showers are cells that drift with the wind, so where and when it snows or
 * rains follows from the position. Everything is a function of a seed and the elapsed flight time, so replays match.
 *
 * The shower field at the bottom has a twin in src/render/weather/api.wgsl. Change both together.
 */
import type { GameState, Phase, Vec3, WeatherState } from './state';

export interface WeatherPreset {
  id: string;
  /** Short label for the title screen. */
  label: string;
  /** Sun azimuth and elevation in degrees that suit it. Set once when the preset starts at once, never during a flight. */
  sun: readonly [azimuth: number, elevation: number];
}

export interface WeatherController {
  readonly presets: readonly WeatherPreset[];
  /** Seed of the current run. The same seed and the same flight give the same weather. */
  readonly seed: number;
  /** Move to a preset, smoothly or at once. 'auto' lets the weather decide, 'auto:7' does so with seed 7. */
  set(id: string, immediate?: boolean): void;
  /** Called once per frame before the sim. Writes state.weather and raises lightning events. */
  update(state: GameState, dt: number): void;
}

// Presets --------------------------------------------------------------------------------------------------------------

type Climate = Omit<WeatherState, 'preset' | 'precipHere' | 'drift' | 'lightning' | 'lightningPos'>;

const DEG = Math.PI / 180;
/** Late morning in summer: west wall, falls and valley floor in the sun, and behind a pilot who leaves the ledge. */
const NOON = [128, 36] as const;

const PRESETS: Record<string, { label: string; sun: readonly [number, number]; climate: Climate }> = {
  // North-westerly behind a front: polished air, a few torn cumulus, spindrift on every ridge.
  sunny: {
    label: 'Sunny and windy', sun: [234, 41],
    climate: {
      cloudCover: 0.14, storm: 0, cloudBase: 2850, cloudTop: 3250, cirrus: 0.22, haze: 0.75, fog: 0.02,
      precipitation: 0, freezingLevel: 3000, freshSnow: 0.25, snowLine: 2900, wetness: 0,
      windFrom: 312 * DEG, windSpeed: 15, gust: 0.75,
    },
  },
  broken: {
    label: 'Broken cloud', sun: NOON,
    climate: {
      cloudCover: 0.42, storm: 0.06, cloudBase: 2450, cloudTop: 3000, cirrus: 0.32, haze: 1, fog: 0.16,
      precipitation: 0, freezingLevel: 2900, freshSnow: 0.2, snowLine: 2850, wetness: 0.06,
      windFrom: 295 * DEG, windSpeed: 7, gust: 0.4,
    },
  },
  // Ice crystals from thin high cloud fall through sunshine onto the summit, showers below the broken deck.
  flurries: {
    label: 'Sunlit flurries', sun: NOON,
    climate: {
      cloudCover: 0.36, storm: 0.12, cloudBase: 2350, cloudTop: 2850, cirrus: 0.42, haze: 0.85, fog: 0.24,
      precipitation: 0.34, freezingLevel: 2250, freshSnow: 0.6, snowLine: 2250, wetness: 0.45,
      windFrom: 318 * DEG, windSpeed: 8.5, gust: 0.5,
    },
  },
  snow: {
    label: 'Snow showers', sun: NOON,
    climate: {
      cloudCover: 0.84, storm: 0.34, cloudBase: 2050, cloudTop: 3700, cirrus: 0.25, haze: 1.25, fog: 0.34,
      precipitation: 0.82, freezingLevel: 1700, freshSnow: 0.95, snowLine: 1780, wetness: 0.6,
      windFrom: 330 * DEG, windSpeed: 11, gust: 0.62,
    },
  },
  // Cold front in summer: warm air ahead, towers behind, a strip of clear light under the anvil.
  storm: {
    label: 'Storm front', sun: [238, 24],
    climate: {
      cloudCover: 0.86, storm: 1, cloudBase: 2150, cloudTop: 3350, cirrus: 0.55, haze: 1.7, fog: 0.16,
      precipitation: 0.95, freezingLevel: 2900, freshSnow: 0.4, snowLine: 2850, wetness: 0.8,
      windFrom: 262 * DEG, windSpeed: 16, gust: 1,
    },
  },
  clearing: {
    label: 'Clearing after rain', sun: NOON,
    climate: {
      cloudCover: 0.36, storm: 0.18, cloudBase: 1950, cloudTop: 2550, cirrus: 0.18, haze: 0.65, fog: 0.62,
      precipitation: 0.42, freezingLevel: 2500, freshSnow: 0.7, snowLine: 2450, wetness: 1,
      windFrom: 322 * DEG, windSpeed: 5.5, gust: 0.35,
    },
  },
  golden: {
    label: 'Golden evening', sun: [272, 11],
    climate: {
      cloudCover: 0.3, storm: 0, cloudBase: 2600, cloudTop: 3000, cirrus: 0.6, haze: 2.1, fog: 0.3,
      precipitation: 0, freezingLevel: 3300, freshSnow: 0.12, snowLine: 3150, wetness: 0,
      windFrom: 255 * DEG, windSpeed: 3.5, gust: 0.25,
    },
  },
};

const LIST: readonly WeatherPreset[] = Object.entries(PRESETS).map(([id, p]) => ({ id, label: p.label, sun: p.sun }));

// Stories --------------------------------------------------------------------------------------------------------------

/** Something the shower field should do: about `value` of precipitation at a place, `t` seconds into the flight. */
type Wish = readonly [t: number, place: Vec3, value: number];

interface Story {
  /** Preset and the second of the flight at which it is reached. Between two entries the weather blends. */
  path: readonly (readonly [t: number, preset: string])[];
  /** Chooses the piece of sky that drifts over the mountains. */
  wishes: readonly Wish[];
  /** When and from where a rainbow should be seen. */
  bow?: readonly [t: number, eye: Readonly<Vec3>];
}

const SUMMIT: Vec3 = [2270, 4080, 2580];
const MIDWAY: Vec3 = [200, 3000, 1900];
const VALLEY: Vec3 = [-2400, 1500, 1200];
const MEADOW: Vec3 = [-2530, 900, 1700];
const NORTH: Vec3 = [-2300, 1300, -4600];
const WEST: Vec3 = [-6500, 1800, 1500];
/** Just below the clouds, turning down the valley with the sun behind the right shoulder: a rainbow stands before the west wall. */
const TURN = [107, [-2080, 1660, 20]] as const satisfies readonly [number, Readonly<Vec3>];

/** The first one is the first impression. Neighbours in the list differ a lot, because runs follow each other. */
const STORIES: readonly Story[] = [
  // Glittering snow in the sun on the summit, sunshine below the first ridge, a lit shower with a rainbow down the valley.
  { path: [[0, 'flurries'], [55, 'flurries'], [120, 'clearing']], wishes: [[45, MIDWAY, 0], [120, NORTH, 0.3], [190, MEADOW, 0]], bow: TURN },
  { path: [[0, 'broken'], [100, 'storm'], [300, 'storm']], wishes: [[0, SUMMIT, 0], [0, WEST, 0.3], [110, VALLEY, 0.6], [150, NORTH, 0.2]] },
  { path: [[0, 'sunny'], [240, 'broken']], wishes: [] },
  { path: [[0, 'snow'], [60, 'snow'], [190, 'clearing']], wishes: [[0, SUMMIT, 0.1], [50, MIDWAY, 0.16], [120, VALLEY, 0], [130, NORTH, 0.35]] },
  { path: [[0, 'golden']], wishes: [] },
  { path: [[0, 'clearing'], [140, 'clearing'], [260, 'sunny']], wishes: [[0, SUMMIT, 0], [190, MEADOW, 0]], bow: TURN },
  { path: [[0, 'storm'], [80, 'storm'], [200, 'clearing']], wishes: [[0, SUMMIT, 0.08], [70, MIDWAY, 0.4], [160, VALLEY, 0.02]] },
  { path: [[0, 'broken'], [150, 'flurries']], wishes: [[0, SUMMIT, 0], [120, VALLEY, 0.12], [160, NORTH, 0.3]] },
];
/** What a preset wants when it was chosen by hand. */
const WANTED: Record<string, Omit<Story, 'path'>> = {
  flurries: STORIES[0],
  snow: STORIES[3],
  storm: { wishes: [[0, SUMMIT, 0.08], [0, WEST, 0.6], [0, NORTH, 0.3], [0, MEADOW, 0.15], [90, VALLEY, 0.6]] },
  clearing: STORIES[5],
};

// Controller -----------------------------------------------------------------------------------------------------------

/** Seconds in which a value covers about two thirds of the way to its target. */
const PACE: Record<Exclude<keyof Climate, 'freshSnow' | 'wetness' | 'snowLine'>, number> = {
  cloudCover: 22, storm: 20, cloudBase: 32, cloudTop: 28, cirrus: 34, haze: 24, fog: 26, precipitation: 14,
  freezingLevel: 36, windFrom: 22, windSpeed: 9, gust: 9,
};
const KEYS = Object.keys(PACE) as (keyof typeof PACE)[];
/** Phases in which a story moves on. On the title screen it waits for the jump. */
const ALOFT = new Set<Phase>(['exit', 'flight', 'deploy', 'canopy', 'landed', 'crashed']);
const RUNS_KEY = 'wing.weather.runs';

export function createWeather(initial?: string): WeatherController {
  let story: Story;
  let seed = 0;
  let auto = false;
  let clock = 0;
  let presetId = 'broken';
  /** Set when state.weather must jump to the start of the story at the next update. */
  let jump = true;
  let lastPhase: Phase = 'loading';
  let rand = random(1);
  const climate: Climate = { ...PRESETS.broken.climate };
  const target: Climate = { ...climate };
  const storms = new Lightning();

  const begin = (id: string, s: number) => {
    seed = s;
    rand = random(s * 7919 + 17);
    auto = id === 'auto';
    story = auto ? storyFor(s) : { ...(WANTED[id] ?? { wishes: [] }), path: [[0, id]] };
    clock = 0;
  };

  /** Blends the two presets around the clock into `target` and returns the id of the one ahead. */
  const aim = (): string => {
    const { path } = story;
    let i = 0;
    while (i < path.length - 1 && clock >= path[i + 1][0]) i++;
    const [t0, from] = path[i];
    const [t1, to] = path[Math.min(i + 1, path.length - 1)];
    const k = t1 > t0 ? smooth((clock - t0) / (t1 - t0)) : 0;
    blend(target, PRESETS[from].climate, PRESETS[to].climate, k);
    return k > 0.02 ? to : from;
  };

  const c: WeatherController = {
    presets: LIST,
    get seed() {
      return seed;
    },
    set(id, immediate = false) {
      const [name, number] = id.split(':');
      if (name !== 'auto' && !PRESETS[name]) {
        console.warn(`[weather] unknown preset "${id}"`);
        return;
      }
      begin(name, number ? Math.abs(Math.floor(Number(number))) || 0 : seed);
      jump ||= immediate;
    },
    update(state, dt) {
      const w = state.weather;
      // A new run starts when the pilot is back on the ledge.
      if (ALOFT.has(lastPhase) && !ALOFT.has(state.phase)) {
        if (auto) begin('auto', countRun(seed));
        else clock = 0;
        jump = true;
      }
      lastPhase = state.phase;
      const step = state.paused ? 0 : Math.min(dt, 0.1) * state.timeScale;
      if (ALOFT.has(state.phase)) clock += step;
      presetId = aim();

      if (jump) {
        Object.assign(climate, target);
        const turn = auto ? (rand() - 0.5) * 24 * DEG : 0;
        climate.windFrom += turn;
        Object.assign(w, climate);
        w.preset = presetId;
        w.drift = chooseSky(story, w, rand);
        storms.reset(random(seed * 104729 + 5));
        const [az, el] = PRESETS[story.path[0][1]].sun;
        state.sunAzimuth = az * DEG;
        state.sunElevation = el * DEG;
      } else {
        for (const k of KEYS) {
          const f = 1 - Math.exp(-step / PACE[k]);
          climate[k] += (k === 'windFrom' ? turnTo(climate[k], target[k]) : target[k] - climate[k]) * f;
        }
        settle(climate, target, step);
        Object.assign(w, climate);
        w.preset = presetId;
      }

      // The air never blows evenly: slow swells of the mean wind, on top of the gusts in windAt. Before a strike it rises.
      const swell = Math.sin(w.drift[0] / 610) * 0.6 + Math.sin(w.drift[1] / 270 + 1.7) * 0.4;
      const { tension } = storms;
      w.windSpeed = climate.windSpeed * (1 + 0.14 * climate.gust * swell + 0.35 * tension);
      w.precipitation = Math.min(1, climate.precipitation * (1 + 0.12 * tension));
      // Thicker cloud above darkens the valley. Nobody may see it grow, so only from below.
      w.cloudTop = climate.cloudTop + 900 * tension * ramp(150, -150, state.camera.pos[1] - climate.cloudBase);
      w.drift[0] -= Math.sin(w.windFrom) * w.windSpeed * step;
      w.drift[1] += Math.cos(w.windFrom) * w.windSpeed * step;

      const [x, y, z] = state.camera.pos;
      const here = Math.max(precipitationAt(w, x, y, z), glitterAt(w, x, y, z));
      w.precipHere = jump || state.camera.cut ? here : w.precipHere + (here - w.precipHere) * (1 - Math.exp(-dt / 0.35));
      storms.update(state, step);
      jump = false;
    },
  };
  const [name, number] = (initial ?? 'auto').split(':');
  begin(PRESETS[name] || name === 'auto' ? name : 'broken', number ? Math.abs(Math.floor(Number(number))) || 0 : name === 'auto' ? firstRun() : 0);
  return c;
}

/** Seeds count upwards. The first stories come in their order, later ones are drawn, never the same twice in a row. */
function storyFor(seed: number): Story {
  if (seed < STORIES.length) return STORIES[seed];
  const pick = (s: number): number => (s < STORIES.length ? s : Math.floor(random(s * 31 + 7)() * STORIES.length));
  const i = pick(seed);
  return STORIES[i === pick(seed - 1) ? (i + 1) % STORIES.length : i];
}

/** The first visit always gets the first story. Whoever comes back finds other weather. */
function firstRun(): number {
  try {
    return Math.max(0, Math.floor(Number(localStorage.getItem(RUNS_KEY) ?? 0))) || 0;
  } catch {
    return 0;
  }
}
function countRun(seed: number): number {
  try {
    localStorage.setItem(RUNS_KEY, String(seed + 1));
  } catch {
    /* private window: the weather then starts from the beginning next time */
  }
  return seed + 1;
}

function blend(out: Climate, a: Climate, b: Climate, k: number): void {
  for (const key of Object.keys(a) as (keyof Climate)[]) out[key] = key === 'windFrom' ? a[key] + turnTo(a[key], b[key]) * k : a[key] + (b[key] - a[key]) * k;
}

/** New snow and water gather while it falls and go again in sun and wind, both faster than in nature. */
function settle(c: Climate, target: Climate, dt: number): void {
  const fall = c.precipitation;
  const dry = (0.4 + 0.6 * (1 - c.cloudCover)) * (0.6 + c.windSpeed / 14);
  const move = (now: number, to: number, up: number, down: number) => now + (to - now) * (1 - Math.exp(-dt / (to > now ? up : down)));
  c.wetness = move(c.wetness, target.wetness, 45 / (0.15 + fall), 130 / dry);
  c.freshSnow = move(c.freshSnow, target.freshSnow, 60 / (0.15 + fall), 260 / dry);
  // The snow line sinks with falling snow and climbs only while it thaws.
  c.snowLine = move(c.snowLine, target.snowLine, 200 / dry, 70 / (0.15 + fall));
}

/** Tries pieces of the endless shower field and keeps the one that comes closest to the wishes of the story. */
function chooseSky({ path, wishes, bow }: Story, w: WeatherState, rand: () => number): [number, number] {
  const scene = (t: number) => {
    const climate: WeatherState = { ...w, drift: [0, 0] };
    let k = 0;
    while (k < path.length - 1 && t >= path[k + 1][0]) k++;
    const [t0, from] = path[k];
    const [t1, to] = path[Math.min(k + 1, path.length - 1)];
    blend(climate, PRESETS[from].climate, PRESETS[to].climate, t1 > t0 ? smooth((t - t0) / (t1 - t0)) : 0);
    climate.windFrom = w.windFrom;
    const moved = w.windSpeed * t;
    const at = (x: number, z: number): WeatherState => {
      climate.drift[0] = x - Math.sin(w.windFrom) * moved;
      climate.drift[1] = z + Math.cos(w.windFrom) * moved;
      return climate;
    };
    return at;
  };
  // The ledge counts most: that is where every run begins.
  const scenes = wishes.map(([t, place, value], i) => ({ at: scene(t), place, value, weight: i === 0 ? 3 : 1 }));
  const arch = bow && { at: scene(bow[0]), eye: bow[1], sun: PRESETS[path[0][1]].sun };
  let best: [number, number] = [(rand() - 0.5) * 60000, (rand() - 0.5) * 60000];
  let bestCost = scenes.length ? Infinity : 0;
  for (let i = 0; i < 1500 && bestCost > 0.004; i++) {
    const x = (rand() - 0.5) * 60000;
    const z = (rand() - 0.5) * 60000;
    let cost = 0;
    for (const s of scenes) {
      cost += s.weight * (precipitationAt(s.at(x, z), ...s.place) - s.value) ** 2;
      if (cost >= bestCost) break;
    }
    if (arch && cost < bestCost) cost += 8 * Math.max(0, 0.45 - sunlitRain(arch.at(x, z), arch.eye, arch.sun)) ** 2;
    if (cost < bestCost) {
      bestCost = cost;
      best = [x, z];
    }
  }
  return best;
}

/**
 * Optical depth of the rain that the sun reaches on the northern leg of the rainbow, 42 degrees around the point opposite the
 * sun. About 0.3 makes a bright bow.
 */
function sunlitRain(w: WeatherState, eye: Readonly<Vec3>, sun: readonly [number, number]): number {
  const az = sun[0] * DEG;
  const el = sun[1] * DEG;
  const sx = Math.sin(az);
  const sz = -Math.cos(az);
  let sum = 0;
  for (const turn of [-40, -58, -76, -94]) {
    // Direction on the ring: opposite the sun, tilted 42 degrees away from it.
    const c = Math.cos(42 * DEG);
    const up = Math.sin(42 * DEG) * Math.cos(turn * DEG);
    const out = Math.sin(42 * DEG) * Math.sin(turn * DEG);
    const along = -c * Math.cos(el) - up * Math.sin(el);
    const dx = sx * along - sz * out;
    const dy = up * Math.cos(el) - c * Math.sin(el);
    const dz = sz * along + sx * out;
    for (let r = 150; r < 3600; r += 300) {
      const x = eye[0] + dx * r;
      const y = eye[1] + dy * r;
      const z = eye[2] + dz * r;
      if (y < (groundAt?.(x, z) ?? 950)) break;
      // Light slips in under the cloud: where does its way go through the base?
      const reach = (w.cloudBase - y) / Math.tan(el);
      if (reach <= 0 || showerAt(w, x + sx * reach, z + sz * reach) > 0.2) continue;
      sum += precipitationAt(w, x, y, z) * 1.2e-3 * 300;
    }
  }
  return sum / 4;
}

// Lightning ------------------------------------------------------------------------------------------------------------

let groundAt: ((x: number, z: number) => number) | null = null;
/** The renderer hands over the terrain once it is loaded. Strikes then prefer places that the camera can see. */
export function setWeatherGround(heightAt: (x: number, z: number) => number): void {
  groundAt = heightAt;
}

/** 0 .. 1 how much of a channel between the ground and the cloud base can be seen from a point. */
function inSight(from: Readonly<Vec3>, x: number, z: number, base: number): number {
  if (!groundAt) return 0.5;
  const foot = groundAt(x, z);
  let seen = 0;
  for (const share of [0.12, 0.4, 0.7]) {
    const y = foot + (base - foot) * share;
    let clear = y > foot;
    for (let i = 1; i < 18 && clear; i++) {
      const t = (i / 18) ** 1.4;
      clear = groundAt(from[0] + (x - from[0]) * t, from[2] + (z - from[2]) * t) < from[1] + (y - from[1]) * t + 4;
    }
    if (clear) seen += 1 / 3;
  }
  return seen;
}

interface Stroke {
  /** Seconds after the flash began, peak brightness and share of the current that keeps flowing. */
  t: number;
  peak: number;
  glow: number;
}

/**
 * Lightning is rare: 12 to 40 seconds of quiet, then one flash or a cluster of two or three, mostly 3 to 10 km away. One in
 * eight strikes close by, always alone. Seconds before it the storm gathers itself: the wind rises, the light goes, and after
 * the flash it lets go again.
 *
 * Each flash has one to six strokes 30 to 90 ms apart, a few glow on, which is the flicker everybody knows. A position at or
 * below the cloud base is a strike to the ground and gets a visible channel, a higher one is a flash inside the cloud.
 */
class Lightning {
  /** 0 .. 1 how close the next strike is. */
  tension = 0;
  private rand = random(3);
  /** Seconds of full storm until the next flash, how many follow it at once, and whether it is a close one. */
  private left = 9;
  private more = 0;
  private close = false;
  private age = Infinity;
  private strokes: Stroke[] = [];

  reset(rand: () => number): void {
    this.rand = rand;
    this.left = 7 + 6 * rand();
    this.more = 0;
    this.close = false;
    this.tension = 0;
    this.age = Infinity;
    this.strokes = [];
  }

  update(state: GameState, dt: number): void {
    const w = state.weather;
    const power = Math.min(1, Math.max(0, (w.storm - 0.45) / 0.45)) * Math.min(1, w.precipitation * 1.6);
    this.left -= dt * power;
    if (this.left <= 0 && power > 0.05 && this.age > 0.6) {
      this.strike(state);
      if (this.more > 0) {
        this.more--;
        this.left = 0.8 + 2.6 * this.rand();
      } else {
        this.left = 12 + 28 * this.rand();
        const kind = this.rand();
        this.close = kind < 0.125;
        this.more = kind > 0.87 ? 2 : kind > 0.64 ? 1 : 0;
      }
    }
    const gather = smooth(1 - this.left / 8) * power * (this.close ? 1 : 0.6);
    this.tension += (gather - this.tension) * (1 - Math.exp(-dt / (gather > this.tension ? 0.5 : 2.4)));

    if (this.age === Infinity) {
      w.lightning = 0;
      return;
    }
    const t0 = this.age;
    this.age += dt;
    w.lightning = Math.min(1, this.brightness(t0, Math.max(this.age, t0 + 1e-4)));
    const last = this.strokes[this.strokes.length - 1];
    if (this.age > (last?.t ?? 0) + 1.2) this.age = Infinity;
  }

  private strike(state: GameState): void {
    const { rand } = this;
    const w = state.weather;
    const eye = state.camera.pos;
    const [x, y, z, q] = state.camera.quat;
    const heading = Math.atan2(-2 * (x * z + y * q), 1 - 2 * (x * x + y * y));
    const range = this.close ? 450 + 750 * rand() : 3000 + 7000 * rand() ** 1.3;
    const inside = !this.close && rand() < 0.4;
    // Most flashes happen somewhere in front of the camera, out of the strongest showers and in plain sight.
    let at: [number, number] = [eye[0], eye[2]];
    let best = -1;
    for (let i = 0; i < 16; i++) {
      const a = heading + (rand() < 0.9 ? (rand() + rand() - 1) * 0.62 : rand() * 2 * Math.PI);
      const r = range * (0.8 + 0.4 * rand());
      const px = eye[0] + Math.sin(a) * r;
      const pz = eye[2] - Math.cos(a) * r;
      const score = showerAt(w, px, pz) + 0.2 * rand() + (inside ? 0 : 1.3 * inSight(eye, px, pz, w.cloudBase));
      if (score > best) {
        best = score;
        at = [px, pz];
      }
    }
    w.lightningPos = [at[0], inside ? w.cloudBase + (w.cloudTop - w.cloudBase) * (0.2 + 0.35 * rand()) : w.cloudBase, at[1]];
    this.strokes = [];
    const count = 1 + Math.floor(rand() * rand() * 6.5);
    let t = 0;
    const energy = inside ? 0.35 + 0.35 * rand() : 0.6 + 0.4 * rand();
    for (let i = 0; i < count; i++) {
      this.strokes.push({ t, peak: energy * (i === 0 ? 1 : 0.35 + 0.6 * rand()), glow: inside ? 0.45 : rand() < 0.35 ? 0.3 : 0.07 });
      t += 0.028 + 0.075 * rand() ** 1.5;
    }
    this.age = 0;
    state.events.push({ type: 'lightning', pos: [...w.lightningPos], energy });
  }

  /** Mean brightness between two moments, so that a stroke never falls between two frames. */
  private brightness(a: number, b: number): number {
    let sum = 0;
    for (const s of this.strokes) {
      if (b <= s.t) continue;
      const u = Math.max(a - s.t, 0);
      const v = b - s.t;
      const part = (tau: number) => tau * (Math.exp(-u / tau) - Math.exp(-v / tau));
      sum += s.peak * (part(0.016) * (1 - s.glow) + part(0.11) * s.glow);
    }
    // One stroke at its peak fills a 60 Hz frame with about its peak brightness.
    return (sum / (b - a)) * 1.6;
  }
}

// Shower field, twin of api.wgsl ---------------------------------------------------------------------------------------

const smooth = (x: number) => {
  const t = x < 0 ? 0 : x > 1 ? 1 : x;
  return t * t * (3 - 2 * t);
};
const ramp = (a: number, b: number, x: number) => smooth((x - a) / (b - a));

/** Smooth noise on an integer lattice, -1 .. 1. Exactly the same numbers as wxNoise in api.wgsl. */
export function weatherNoise(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = lattice(ix, iz);
  const b = lattice(ix + 1, iz);
  const c = lattice(ix, iz + 1);
  const d = lattice(ix + 1, iz + 1);
  const top = a + (b - a) * ux;
  return (top + (c + (d - c) * ux - top) * uz) * 2 - 1;
}
function lattice(i: number, j: number): number {
  let v = Math.imul(i, 0x27d4eb2d) ^ Math.imul(j, 0x165667b1);
  v = Math.imul(v ^ (v >>> 15), 0x2c1b3c6d);
  v ^= v >>> 13;
  return (v >>> 8) / 16777216;
}

/**
 * 0 .. 1 strength of the shower whose cloud is over a ground position. Cells are 1 to 3 km wide, stand in groups with
 * gaps between them and drift with the air. `precipitation` sets how many there are and how hard they fall.
 */
export function showerAt(w: WeatherState, x: number, z: number): number {
  const p = w.precipitation;
  if (p <= 0) return 0;
  const qx = x - w.drift[0];
  const qz = z - w.drift[1];
  const n = 0.62 * weatherNoise((qx + 0.35 * qz) / 3300, (1.2 * qz - 0.2 * qx) / 3300)
    + 0.38 * weatherNoise(qx / 1250 + 31, qz / 1250 + 17);
  const edge = 0.42 - 0.8 * p;
  return ramp(edge, edge + 0.5, n) * Math.min(1, 0.3 + 0.8 * p) * Math.min(1, p * 12);
}

/**
 * Ice crystals that sink out of thin high cloud into the sunshine above the layer. Far too few to dim a view, so they are
 * not part of precipitationAt, but against the light every one of them sparkles.
 */
function glitterAt(w: WeatherState, x: number, y: number, z: number): number {
  const p = Math.min(1, w.precipitation * 2.5) * Math.min(1, w.cirrus * 2.4) * (1 - ramp(0.5, 0.9, w.storm));
  if (p <= 0 || y < w.cloudTop - 300) return 0;
  const n = 0.5 + 0.5 * weatherNoise((x - w.drift[0]) / 1900 + 3, (z - w.drift[1]) / 1900 + 8);
  return 0.055 * p * (0.45 + 0.55 * ramp(0.2, 0.7, n)) * ramp(-300, 250, y - w.cloudTop) * ramp(-150, 250, y - w.freezingLevel);
}

/** 0 .. 1 density of falling snow or rain at a point, proportional to how much light it takes away. */
export function precipitationAt(w: WeatherState, x: number, y: number, z: number): number {
  if (w.precipitation <= 0) return 0;
  // What falls below the base lags behind the cloud that drops it.
  const lag = 0.32 * Math.min(Math.max(w.cloudBase - y, -400), 2200);
  const px = x - Math.sin(w.windFrom) * lag;
  const pz = z + Math.cos(w.windFrom) * lag;
  const s = showerAt(w, px, pz);
  if (s <= 0) return 0;
  const qx = px - w.drift[0] * 1.06;
  const qz = pz - w.drift[1] * 1.06;
  const shafts = 0.64 + 0.36 * weatherNoise(qx / 520, qz / 520) + 0.12 * weatherNoise(qx / 210 + 5, qz / 210 + 9);
  // Storm cells tower far above the layer.
  const top = w.cloudTop + 2600 * w.storm * s;
  const high = 1 - 0.45 * ramp(w.cloudBase, top, y);
  const above = Math.exp(-Math.max(y - top, 0) / 260);
  // Weak showers dry up on their way down.
  const virga = 1 - (1 - ramp(0.1, 0.45, s)) * ramp(300, 1500, w.cloudBase - y);
  return Math.min(1, 1.1 * s * s * Math.max(shafts, 0.1) * high * above * virga);
}

// Helpers --------------------------------------------------------------------------------------------------------------

/** Shortest way from one angle to another. */
function turnTo(from: number, to: number): number {
  const d = (to - from) % (2 * Math.PI);
  return d > Math.PI ? d - 2 * Math.PI : d < -Math.PI ? d + 2 * Math.PI : d;
}

function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
