/** Every word the player reads. `{Key}` is set in the heavier key style. */

export const PROMPT = {
  title: 'Press {Space} to jump',
  parachute: 'Press {F} to open the parachute',
  paused: '{Esc} resume\u2003{R} restart\u2003{T} change spot',
  landed: '{R} go again\u2003{T} change spot',
  died: '{R} try again\u2003{T} change spot',
};

export const PAD_PROMPT = {
  title: 'Press {A} to jump',
  parachute: 'Press {D-pad down} to open the parachute',
  paused: '{Start} resume\u2003{B} restart\u2003{X} change spot',
  landed: '{B} go again\u2003{X} change spot',
  died: '{B} try again\u2003{X} change spot',
};

export const TOUCH = {
  title: 'Tap to jump',
  pause: 'Pause',
  paused: 'Resume',
  restart: 'Restart',
  landed: 'Go again',
  died: 'Try again',
  change: 'Change spot',
  fast: 'Fast',
  slow: 'Slow',
  boost: 'Boost',
  roll: 'Roll',
  parachute: 'Parachute',
  deploy: 'Open now',
  flare: 'Drag down to flare',
  camera: 'Camera: ',
  cameras: { chase: 'Chase', helmet: 'Helmet', cinematic: 'Cinematic' },
  distance: 'Pinch to zoom',
};

/** Instead of the prompt when the start was pressed before everything was there. */
export const WAIT = 'Loading the valley';

export const HEAD = { paused: 'Paused', landed: 'Landed', died: 'You died' };

export const LABEL = {
  speed: 'Top speed',
  airtime: 'Airtime',
  closest: 'Closest pass',
  distance: 'Distance',
  drop: 'Vertical drop',
  flown: 'Height flown',
  rings: 'Rings',
  best: 'Best',
  record: 'New best score',
};

/** What a player needs to know before the jump. All keys: src/sim/input.ts. */
export const CONTROLS = ['{W A S D} steer', '{Space} boost', '{Shift} fast', '{X} slow', '{Q E} roll', '{F} parachute'];
export const PAD_CONTROLS = ['{Left stick} steer', '{A} boost', '{RT} fast', '{LT} slow', '{X} roll', '{D-pad down} parachute'];
export const TOUCH_CONTROLS = ['{Drag} to steer', '{↓} pull up', '{↑} dive', '{Boost} for the jet'];

export const COMBO = {
  rings: 'Rings',
  score: 'Score',
  ring: 'Ring',
  middle: 'Perfect',
  gold: 'Gold',
  turbo: 'Turbo',
  missed: 'Missed',
  scrape: 'Ouch',
  done: 'Course done, rings:',
  tricks: { roll: 'Barrel roll', close: 'Close', wild: 'Wild', insane: 'Insane', trees: 'Treetops', roof: 'Rooftop', wire: 'Under the wire' },
};

export const SOUND = { on: 'Sound on', off: 'Sound off' };

export const WEATHER = 'Weather';

/** Everybody whose data the world is made of. The full notices are in docs/credits/. Whoever adds a source adds it here. */
export const CREDITS = '© swisstopo, OpenStreetMap contributors, ESA WorldCover 2021, DLR/Airbus. Contains modified Copernicus Sentinel data 2023–2026';

export const NO_WEBGPU = {
  title: 'This needs WebGPU',
  detail: 'Open it in the latest Chrome or Safari on a Mac with Apple Silicon.',
};

export const GPU_LOST = {
  title: 'Out of memory',
  detail: 'The browser took back the graphics memory. Close other tabs or apps, then reload this page.',
};

export const NO_MOBILE_GPU = {
  title: 'Can’t run here',
  browser: 'This game needs WebGPU. Try the latest version of Safari on iPhone or iPad, or Chrome on a computer.',
  features: 'Try a newer device or update your browser. Missing graphics features:',
};
