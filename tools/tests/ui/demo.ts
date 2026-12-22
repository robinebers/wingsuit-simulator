/**
 * Plays the interface with a scripted GameState over still pictures. No renderer, no sim.
 *
 *   ?at=<name>     one fixed moment from MOMENTS (for screenshots)
 *   ?play          the whole flight in real time (add &crash to end against a wall, &skip=12 to start later)
 *   ?bg=<url dir>  folder with the pictures from backdrops.py; without it a painted stand-in is used
 *   ?pic=<name>    overrides the picture of a moment
 */
import { createUI, type Exit, type Weather } from '../../../src/ui/index';
import { createGameState, type GameState, type Phase } from '../../../src/game/state';

const q = new URLSearchParams(location.search);
const view = document.getElementById('view') as HTMLImageElement;
const dir = q.get('bg');

const EXITS: Exit[] = [
  { id: 'jungfrau', name: 'Jungfrau', y: 4039.6 },
  { id: 'silberhorn', name: 'Silberhorn', y: 3694.2 },
  { id: 'muerren', name: 'Mürren wall', y: 1589.6 },
];
const WEATHERS: Weather[] = [
  { id: 'auto', label: 'Auto' },
  { id: 'clear', label: 'Clear morning' },
  { id: 'flurries', label: 'Sunlit flurries' },
];

/** Stand-in when there are no pictures: a bright upper half, a dark lower half and noise. */
function paint(): string {
  const c = document.createElement('canvas');
  c.width = 1600;
  c.height = 1000;
  const g = c.getContext('2d')!;
  g.fillStyle = '#e9ebee';
  g.fillRect(0, 0, 1600, 1000);
  for (let i = 0; i < 9000; i++) {
    const y = 380 + Math.random() * 620;
    g.fillStyle = `hsl(${100 + Math.random() * 60} ${20 + Math.random() * 20}% ${8 + Math.random() * 26}%)`;
    g.fillRect(Math.random() * 1600, y, 4 + Math.random() * 60, 3 + Math.random() * 14);
  }
  return c.toDataURL('image/jpeg');
}
const cache = new Map<string, Promise<string>>();
/** Loads a picture completely before it is shown, so that quick changes never flash. */
const load = (name: string) => {
  let p = cache.get(name);
  if (!p) {
    const img = new Image();
    img.src = dir ? `${dir}/${name}.jpg` : '';
    p = img.decode().then(() => img.src, paint);
    cache.set(name, p);
  }
  return p;
};
let wanted = '';
const picture = async (name: string) => {
  wanted = name;
  const src = await load(name);
  if (wanted === name) view.src = src;
  await view.decode().catch(() => {});
};

const state = createGameState();
state.camera.fovY = 1.2;
const ui = createUI(document.getElementById('ui')!);
state.exitId = 'jungfrau';
ui.setExits(EXITS, 0);
ui.setWeathers(WEATHERS, 2);

const enter = (phase: Phase) => {
  state.phase = phase;
  state.phaseTime = 0;
};
/** One simulated frame. */
const tick = (dt: number, change?: (s: GameState) => void) => {
  state.dt = dt;
  state.time += dt;
  state.phaseTime += dt;
  change?.(state);
  ui.update(state);
  state.events.length = 0;
};
/** Runs a fixed state long enough for every smoothed value to arrive. */
const settle = (set: Partial<GameState>, frames = 240) => {
  Object.assign(state, set);
  for (let i = 0; i < frames; i++) tick(1 / 60);
};
const kmh = (v: number) => v / 3.6;
const stats = { airtime: 222, distance: 9640, verticalDrop: 3176, maxSpeed: kmh(247), minProximity: 4.2 };

interface Moment {
  pic: string;
  run(): void;
}
const fly = (v: number, agl: number, more: Partial<GameState> = {}) => () => {
  enter('flight');
  settle({ airspeed: kmh(v), agl, proximity: 250, pos: [0, 2400, 0], ...more });
};
/** Against a wall; `after` seconds later. */
const die = (after: number) => {
  fly(226, 231)();
  state.events.push({ type: 'nearMiss', value: 2.8, dir: [-1, 0, 0] });
  tick(1 / 60);
  Object.assign(state.stats, { airtime: 96, distance: 5210, verticalDrop: 2684, maxSpeed: kmh(261), minProximity: 0 });
  enter('crashed');
  settle({}, Math.round(after * 60));
};

const MOMENTS: Record<string, Moment> = {
  'loading-start': { pic: 'ledge', run: () => ui.setLoading(0.02, 'Terrain') },
  loading: { pic: 'ledge', run: () => ui.setLoading(0.62, 'Glaciers and rock') },
  title: { pic: 'ledge', run: () => (enter('title'), tick(1 / 60)) },
  'title-2': { pic: 'ledge', run: () => (enter('title'), tick(1 / 60), settle({ exitId: 'silberhorn' })) },
  'title-3': { pic: 'air-snow', run: () => (enter('title'), tick(1 / 60), settle({ exitId: 'muerren' })) },
  'title-snow': { pic: 'ledge-snow', run: () => (enter('title'), tick(1 / 60)) },
  'title-white': { pic: 'cloud-snow', run: () => (enter('title'), tick(1 / 60)) },
  'count-3': { pic: 'ledge', run: () => (enter('countdown'), state.events.push({ type: 'countdown', value: 3 }), tick(1 / 60)) },
  'count-2': { pic: 'ledge', run: () => (enter('countdown'), state.events.push({ type: 'countdown', value: 2 }), tick(1 / 60)) },
  'count-1': { pic: 'ledge', run: () => (enter('countdown'), state.events.push({ type: 'countdown', value: 1 }), tick(1 / 60)) },
  exit: { pic: 'ledge', run: () => (enter('exit'), settle({ airspeed: kmh(64), agl: 38, proximity: 9 }, 60)) },
  'flight-snow': { pic: 'glacier', run: fly(178, 412) },
  'flight-flurries': { pic: 'glacier-snow', run: fly(186, 640) },
  'flight-cloud': { pic: 'cloud', run: fly(204, 866) },
  'flight-cloud-snow': { pic: 'cloud-snow', run: fly(204, 866) },
  'flight-rim': { pic: 'rim', run: fly(231, 1180) },
  'flight-wall': { pic: 'wall', run: fly(217, 231) },
  'flight-forest': { pic: 'forest', run: fly(248, 60) },
  'flight-village': { pic: 'village', run: fly(196, 130) },
  hint: { pic: 'meadow', run: fly(188, 250, { pos: [0, 1130, 0], hint: 'deploy' }) },
  canopy: { pic: 'meadow', run: () => (enter('canopy'), settle({ airspeed: kmh(34), agl: 75, pos: [0, 928, 0] })) },
  landed: { pic: 'landed', run: () => (enter('canopy'), settle({ airspeed: 0, agl: 0 }, 5), Object.assign(state.stats, stats), enter('landed'), settle({}, 200)) },
  'died-first': {
    pic: 'wall',
    run: () => die(1.4),
  },
  died: { pic: 'wall', run: () => die(4) },
  paused: { pic: 'wall', run: () => (fly(217, 231)(), (state.paused = true), tick(1 / 60)) },
  muted: { pic: 'wall', run: () => (fly(217, 231)(), (state.muted = true), tick(1 / 60)) },
  error: { pic: 'ledge', run: () => ui.showError('This needs WebGPU', 'Open it in desktop Chrome on an Apple Silicon Mac, M3 or newer.') },
};

// ---------- the scripted flight ----------
const lerp = (a: number, b: number, t: number) => a + (b - a) * Math.min(1, Math.max(0, t));
let clock = 0;
async function play() {
  const crash = q.has('crash');
  const skip = Number(q.get('skip') ?? 0);
  let t = 0;
  let last = performance.now();
  let shown = '';
  const pic = (n: string) => n !== shown && ((shown = n), void picture(n));
  const at = (time: number, dt: number) => t >= time && t - dt < time;
  pic('ledge');
  const frame = (now: number) => {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    step(dt);
    requestAnimationFrame(frame);
  };
  const step = (dt: number) => {
    clock = t += dt;
    if (t < 4) ui.setLoading(Math.floor((t / 3.6) * 9) / 9, ['Terrain', 'Aerial image', 'Forest', 'Clouds'][Math.min(3, Math.floor(t))]);
    if (at(4, dt)) enter('title');
    if (at(8, dt)) state.exitId = 'silberhorn';
    if (at(9.4, dt)) state.exitId = 'jungfrau';
    if (at(10, dt)) ui.setWeathers(WEATHERS, 1);
    if (at(11, dt)) enter('countdown');
    for (const n of [3, 2, 1] as const) if (at(14 - n, dt)) state.events.push({ type: 'countdown', value: n });
    if (at(14, dt)) (enter('exit'), state.events.push({ type: 'jump' }));
    if (at(18, dt)) enter('flight');
    const f = t - 14;
    if (f > 0 && t < 44) {
      const fall = lerp(0, 1, f / 28);
      state.pos = [0, lerp(4040, 1100, fall), 0];
      state.hint = state.agl < 380 && f > 20 ? 'deploy' : '';
      state.camera.pos = [0, state.pos[1] + 1.2, 6];
      state.airspeed = kmh(f < 4 ? lerp(0, 128, f / 4) : 178 + 52 * Math.sin(f * 0.42) + 9 * Math.sin(f * 1.7));
      state.agl = Math.max(4, f < 3 ? 60 * f * f : 520 + 330 * Math.sin(f * 0.55) - f * 8);
      if (at(29.05, dt)) state.events.push({ type: 'nearMiss', value: 3.4, dir: [-0.95, 0.05, -0.2] });
      if (f > 22) (state.agl = lerp(420, 190, (f - 22) / 8)), (state.airspeed = kmh(188));
      pic(f < 5 ? 'glacier' : f < 9 ? 'cloud' : f < 13 ? 'rim' : f < 20 ? 'wall' : 'forest');
    }
    if (crash && at(40, dt)) (Object.assign(state.stats, { airtime: 96, distance: 5210, verticalDrop: 2684, maxSpeed: kmh(261), minProximity: 0 }), enter('crashed'));
    if (!crash) {
      if (at(44, dt)) enter('deploy');
      if (at(47, dt)) enter('canopy');
      if (t > 44 && t < 58) (state.airspeed = kmh(lerp(188, 34, (t - 44) / 3))), (state.agl = lerp(190, 0, (t - 44) / 13.6)), pic('meadow');
      if (at(58, dt)) (Object.assign(state.stats, stats), (state.airspeed = 0), enter('landed'), pic('landed'));
    }
    state.dt = dt;
    state.time += dt;
    state.phaseTime += dt;
    ui.update(state);
    state.events.length = 0;
  };
  while (t < skip) step(1 / 60);
  last = performance.now();
  requestAnimationFrame(frame);
}

declare global {
  interface Window {
    demo: { ready: Promise<void>; ui: typeof ui; state: GameState; tick: typeof tick; moments: string[]; time(): number };
  }
}
const ready = (async () => {
  await document.fonts.load('600 40px "Special Gothic UI"');
  const at = q.get('at');
  if (at && MOMENTS[at]) {
    await picture(q.get('pic') ?? MOMENTS[at].pic);
    if (!at.startsWith('loading') && at !== 'error') {
      // Get past the loading screen first, as the game does.
      enter('countdown');
      tick(1 / 60);
    }
    MOMENTS[at].run();
  } else if (!q.has('bare')) await play();
})();
window.demo = { ready, ui, state, tick, moments: Object.keys(MOMENTS), time: () => clock };
