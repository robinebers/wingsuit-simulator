/** Every word the player reads. `{Key}` is set in the heavier key style. */

export const PROMPT = {
  title: 'Press {Space} to jump',
  parachute: 'Press {Space} to open the parachute',
  paused: '{Esc} resume\u2003{R} restart\u2003{T} change spot',
  landed: '{R} go again\u2003{T} change spot',
  died: '{R} try again\u2003{T} change spot',
};

export const HEAD = { paused: 'Paused', landed: 'Landed', died: 'You died' };

export const LABEL = {
  speed: 'Top speed',
  airtime: 'Airtime',
  closest: 'Closest pass',
  distance: 'Distance',
  drop: 'Vertical drop',
  flown: 'Height flown',
};

/** What a player needs to know before the jump. All keys: src/sim/input.ts. */
export const CONTROLS = ['{W A S D} steer', '{Shift} go faster', '{Space} parachute'];

export const SOUND = { on: 'Sound on', off: 'Sound off' };

export const WEATHER = 'Weather';

/** Everybody whose data the world is made of. The full notices are in docs/credits/. Whoever adds a source adds it here. */
export const CREDITS = '© swisstopo, OpenStreetMap contributors, ESA WorldCover 2021, DLR/Airbus. Contains modified Copernicus Sentinel data 2023–2026';

export const NO_WEBGPU = {
  title: 'This needs WebGPU',
  detail: 'Open it in desktop Chrome on an Apple Silicon Mac, M3 or newer.',
};
