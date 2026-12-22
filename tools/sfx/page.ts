import { createAudio } from '../../src/audio';
import { BUS, type BusName } from '../../src/audio/params';
import { quat } from '../../src/engine/math';
import { createGameState, type CameraMode, type GameEvent, type GameState, type Phase, type Vec3 } from '../../src/game/state';
import { SCENARIOS, advance, begin } from './scenarios';

/** Manual test bench for the sound engine. Run `pnpm dev` and open /tools/sfx/. */
const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const DEG = Math.PI / 180;

const audio = createAudio();
let state = createGameState();
let playing: { name: string; time: number } | null = null;
const queue: GameEvent[] = [];

// ---- Sliders ---------------------------------------------------------------------------------------------------------
type Slider = [label: string, from: number, to: number, value: number, unit: string];
const FLIGHT = {
  speed: ['Air speed', 0, 95, 0, 'm/s'],
  aoa: ['Angle of attack', -5, 90, 6, '°'],
  slip: ['Sideslip', -40, 40, 0, '°'],
  bank: ['Bank', -80, 80, 0, '°'],
  tuck: ['Arms back', 0, 1, 0, ''],
  pressure: ['Suit pressure', 0, 1, 1, ''],
  stall: ['Stall', 0, 1, 0, ''],
  canopy: ['Parachute', 0, 1, 0, ''],
  toggle: ['Toggles', -1, 1, 0, ''],
  load: ['Load', 0, 4, 1, 'g'],
  time: ['Time scale', 0.1, 1, 1, ''],
} satisfies Record<string, Slider>;
const AROUND = {
  gap: ['Nearest surface', 0.8, 90, 90, 'm'],
  side: ['It is at', -180, 180, -90, '°'],
  altitude: ['Elevation', 700, 4100, 4040, 'm'],
  agl: ['Above ground', 0, 800, 1, 'm'],
  east: ['East', -5000, 3500, 2160, 'm'],
  south: ['South', -5000, 5000, 2586, 'm'],
  look: ['Look', -120, 120, 0, '°'],
  turbulence: ['Turbulence', 0, 1, 0.15, ''],
  shake: ['Camera shake', 0, 1, 0.1, ''],
  cloud: ['Inside cloud', 0, 1, 0, ''],
} satisfies Record<string, Slider>;
const WEATHER = {
  wind: ['Wind', 0, 28, 4, 'm/s'],
  gust: ['Gustiness', 0, 1, 0.4, ''],
  rain: ['Falling here', 0, 1, 0, ''],
  freezing: ['Snow above', 500, 4500, 2600, 'm'],
  base: ['Cloud base', 900, 5000, 2550, 'm'],
  cover: ['Cloud cover', 0, 1, 0.5, ''],
  fog: ['Valley fog', 0, 1, 0.1, ''],
  fresh: ['New snow', 0, 1, 0, ''],
  wet: ['Wet ground', 0, 1, 0, ''],
  bolt: ['Lightning at', 100, 12000, 900, 'm'],
} satisfies Record<string, Slider>;

type Values<T> = Record<keyof T, number>;
function sliders<T extends Record<string, Slider>>(parent: string, spec: T): Values<T> {
  const values = {} as Values<T>;
  for (const [key, [label, from, to, value, unit]] of Object.entries(spec) as [keyof T, Slider][]) {
    const row = document.createElement('label');
    row.className = 'row';
    const input = Object.assign(document.createElement('input'), { type: 'range', min: String(from), max: String(to), step: String((to - from) / 400) });
    input.value = String(value);
    const show = document.createElement('output');
    const read = (): void => {
      values[key] = Number(input.value);
      show.textContent = `${Math.abs(to) > 20 ? Math.round(values[key]) : values[key].toFixed(2)}${unit && ` ${unit}`}`;
    };
    input.addEventListener('input', read);
    read();
    row.append(label, input, show);
    $(parent).append(row);
  }
  return values;
}
const flight = sliders('flight', FLIGHT);
const around = sliders('around', AROUND);
const weather = sliders('weather', WEATHER);

/** Small group of buttons of which one is on. */
function choice<T extends string>(parent: string, options: readonly T[], start: T, pick: (v: T) => void): void {
  const group = options.map((name) => {
    const b = document.createElement('button');
    b.textContent = name;
    b.setAttribute('aria-pressed', String(name === start));
    b.addEventListener('click', () => {
      for (const o of group) o.setAttribute('aria-pressed', String(o === b));
      pick(name);
    });
    return b;
  });
  $(parent).append(...group);
}
const enter = (phase: Phase): void => {
  state.phase = phase;
  state.phaseTime = 0;
};
let mode: CameraMode = 'helmet';
let kind: GameState['proximityKind'] = 'terrain';
choice('situation', ['title', 'countdown', 'exit', 'flight', 'deploy', 'canopy', 'landed'] as const, 'title', enter);
choice('situation', ['helmet', 'chase', 'cinematic'] as const, 'helmet', (m) => (mode = m));
choice('situation', ['terrain', 'tree', 'building'] as const, 'terrain', (k) => (kind = k));
choice('situation', ['running', 'sliding', 'paused'] as const, 'running', (v) => {
  state.sliding = v === 'sliding';
  state.paused = v === 'paused';
});
enter('title');

const wallSide = (): Vec3 => quat.rotate(state.camera.quat, [Math.sin(around.side * DEG), -0.1, -Math.cos(around.side * DEG)]);
const EVENTS: Record<string, () => GameEvent> = {
  'Beep 3': () => ({ type: 'countdown', value: 3 }),
  'Beep 2': () => ({ type: 'countdown', value: 2 }),
  'Beep 1': () => ({ type: 'countdown', value: 1 }),
  Jump: () => ({ type: 'jump' }),
  'Suit inflates': () => ({ type: 'pressurized' }),
  'Near miss': () => ({ type: 'nearMiss', value: around.gap, dir: wallSide() }),
  'Into cloud': () => ({ type: 'cloudEnter' }),
  'Out of cloud': () => ({ type: 'cloudExit' }),
  'Throw pilot chute': () => ({ type: 'deploy' }),
  'Canopy opens': () => ({ type: 'canopyOpen' }),
  Touchdown: () => ({ type: 'land', value: 5 }),
  Crash: () => ({ type: 'impact', value: 55 }),
  Lightning: () => ({ type: 'lightning', energy: 0.9, pos: [state.pos[0] - weather.bolt * 0.8, weather.base, state.pos[2] - weather.bolt * 0.6] }),
  'Camera button': () => ({ type: 'cameraMode', value: mode }),
  Reset: () => ({ type: 'reset' }),
};
for (const [name, make] of Object.entries(EVENTS)) {
  const b = document.createElement('button');
  b.textContent = name;
  b.addEventListener('click', () => queue.push(make()));
  $('events').append(b);
}

/** Writes the sliders into the state the way the sim would. */
function fromSliders(s: GameState, dt: number): void {
  s.dt = dt;
  s.time += dt;
  s.phaseTime += dt;
  s.timeScale = flight.time;
  s.airspeed = flight.speed;
  s.aoa = flight.aoa * DEG;
  s.sideslip = flight.slip * DEG;
  const bank = flight.bank * DEG;
  s.angVel = [0, 0, -(bank - s.bank) / dt];
  s.bank = bank;
  s.gLoad = flight.load;
  s.pressure = flight.pressure;
  s.stall = flight.stall;
  s.canopy = flight.canopy;
  s.controls = { pitch: 0, roll: flight.toggle, tuck: flight.tuck, lookYaw: around.look * DEG, lookPitch: 0 };
  s.pos = [around.east, around.altitude, around.south];
  s.wind = [-weather.wind * 0.8, 0, weather.wind * 0.6];
  const slip = flight.slip * DEG;
  s.vel = [Math.sin(slip) * flight.speed + s.wind[0], -0.3 * flight.speed, -Math.cos(slip) * flight.speed + s.wind[2]];
  s.agl = around.agl;
  s.camera.mode = mode;
  s.camera.pos = [...s.pos];
  s.camera.vel = [...s.vel];
  s.camera.quat = quat.fromYawPitchRoll(around.look * DEG, -0.2, bank * 0.6);
  s.camera.shake = around.shake;
  s.proximity = around.gap;
  s.proximityKind = kind;
  s.proximityDir = wallSide();
  s.turbulence = around.turbulence;
  s.inCloud = around.cloud;
  Object.assign(s.weather, {
    windSpeed: weather.wind, gust: weather.gust, precipitation: weather.rain, precipHere: weather.rain, freezingLevel: weather.freezing,
    cloudBase: weather.base, cloudCover: weather.cover, fog: weather.fog, freshSnow: weather.fresh, wetness: weather.wet,
  });
}

// ---- Scripted flights ------------------------------------------------------------------------------------------------
const list = $<HTMLSelectElement>('flights');
for (const [name, s] of Object.entries(SCENARIOS)) list.append(new Option(`${name}: ${s.about}`, name));
$('play').addEventListener('click', () => {
  queue.push({ type: 'reset' });
  playing = { name: list.value, time: 0 };
  state = begin(list.value);
  state.time = performance.now() / 1000;
});
$('stop').addEventListener('click', () => {
  playing = null;
  state = createGameState();
  enter('title');
  queue.push({ type: 'reset' });
});

// ---- Desk, meters, spectrogram ---------------------------------------------------------------------------------------
const meters = new Map<BusName, HTMLMeterElement>();
const faders = new Map<BusName, { gain: number; muted: boolean }>();
let solo: BusName | null = null;
const applyDesk = (): void => {
  for (const [name, f] of faders) {
    const open = solo ? solo === name : !f.muted;
    audio.graph?.buses[name].gain.setTargetAtTime(open ? f.gain : 0, audio.graph.ctx.currentTime, 0.02);
  }
};
for (const name of Object.keys(BUS) as BusName[]) {
  faders.set(name, { gain: 1, muted: false });
  const row = document.createElement('div');
  row.className = 'bus';
  const meter = Object.assign(document.createElement('meter'), { min: -70, max: 0, low: -30, high: -12, optimum: -50, value: -70 });
  meters.set(name, meter);
  const fader = Object.assign(document.createElement('input'), { type: 'range', min: '-24', max: '12', step: '0.5' });
  fader.value = '0';
  fader.setAttribute('aria-label', `${name} level`);
  fader.addEventListener('input', () => {
    faders.get(name)!.gain = 10 ** (Number(fader.value) / 20);
    applyDesk();
  });
  const button = (label: string, press: () => void): HTMLButtonElement => {
    const b = document.createElement('button');
    b.textContent = label;
    b.addEventListener('click', () => {
      press();
      applyDesk();
      for (const o of document.querySelectorAll<HTMLButtonElement>('[data-solo]')) o.setAttribute('aria-pressed', String(solo === o.dataset.solo));
    });
    return b;
  };
  const off = button('mute', () => {
    const f = faders.get(name)!;
    f.muted = !f.muted;
    off.setAttribute('aria-pressed', String(f.muted));
  });
  const only = button('solo', () => (solo = solo === name ? null : name));
  only.dataset.solo = name;
  row.append(name, meter, fader, off, only);
  $('desk').append(row);
}

const canvas = $<HTMLCanvasElement>('spectrum');
const pen = canvas.getContext('2d', { willReadFrequently: true })!;
let ears: AnalyserNode[] = [];
/** One new column per frame, left ear in the upper half. */
function drawSpectrum(): void {
  if (ears.length === 0) return;
  const { width, height } = canvas;
  pen.drawImage(canvas, -2, 0);
  const half = height / 2;
  const column = pen.createImageData(2, height);
  ears.forEach((a, e) => {
    const bins = new Float32Array(a.frequencyBinCount);
    a.getFloatFrequencyData(bins);
    for (let y = 0; y < half; y++) {
      const f = 20 * 1000 ** (1 - y / half);
      const v = Math.min(Math.max((bins[Math.min(Math.round((f / 24000) * bins.length), bins.length - 1)] + 105) / 80, 0), 1);
      for (let x = 0; x < 2; x++) {
        const i = ((e * half + y) * 2 + x) * 4;
        column.data[i] = 255 * Math.min(1, v * 1.7);
        column.data[i + 1] = 255 * Math.max(0, v * 1.8 - 0.75);
        column.data[i + 2] = 255 * (0.35 * Math.sin(v * 5.5) + 0.35 * v);
        column.data[i + 3] = 255;
      }
    }
  });
  pen.putImageData(column, width - 2, 0);
}

$('start').addEventListener('click', async () => {
  $('status').textContent = 'Painting sounds…';
  await audio.init();
  const { graph } = audio;
  $('status').textContent = graph ? '' : 'No sound, see the console.';
  if (!graph) return;
  const split = new ChannelSplitterNode(graph.ctx, { numberOfOutputs: 2 });
  graph.master.connect(split);
  ears = [0, 1].map((i) => {
    const a = new AnalyserNode(graph.ctx, { fftSize: 8192, smoothingTimeConstant: 0 });
    split.connect(a, i);
    return a;
  });
  graph.onMeter((m) => {
    for (const [name, meter] of meters) meter.value = 20 * Math.log10(m.buses[BUS[name]] + 1e-6);
    $('loud').textContent = `Momentary ${m.momentary.toFixed(1)} LUFS, short-term ${m.shortTerm.toFixed(1)} LUFS, limiter ${m.limiter.toFixed(1)} dB, governor ${m.governor.toFixed(1)} dB`;
  });
  applyDesk();
});
$('mute').addEventListener('click', () => {
  audio.setMuted(!audio.muted);
  $('mute').setAttribute('aria-pressed', String(audio.muted));
});

declare global {
  interface Window {
    bench: { audio: typeof audio };
  }
}
/** For the console and for automated checks. */
window.bench = { audio };

let last = performance.now();
function frame(now: number): void {
  const dt = Math.min(Math.max((now - last) / 1000, 0.001), 0.1);
  last = now;
  if (playing) {
    playing.time += dt;
    advance(playing.name, state, playing.time, dt);
    if (playing.time > SCENARIOS[playing.name].seconds) playing = null;
  } else {
    state.events.length = 0;
    fromSliders(state, dt);
  }
  state.events.push(...queue.splice(0));
  audio.update(state);
  drawSpectrum();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
