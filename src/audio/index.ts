import type { GameState } from '../game/state';
import { Painter } from './bank';
import { Cues } from './cues';
import { Graph } from './graph';
import type { ListenerWorld } from './places';
import { Scene } from './scene';
import { Senses } from './sense';

export type { ListenerWorld } from './places';

export interface Audio {
  /** Builds the sounds and loads the start of the music, which browsers allow at any time. Safe to call again. */
  prepare(): Promise<void>;
  /** Call from the first key press or click: browsers only allow sound after one. Safe to call again. */
  init(): Promise<void>;
  /** Once per frame, after the sim and before events are cleared. Never throws. */
  update(state: GameState): void;
  setMuted(muted: boolean): void;
  readonly muted: boolean;
  /** Real places of waterfalls, rivers, bells and herds. The parsed falls.json can be passed as it is. */
  setListenerWorld(data: ListenerWorld): void;
  dispose(): void;
  /** Null until init() has finished. For tests and the mixing page. */
  readonly graph: Graph | null;
}

/** What we use of the soundtrack. It is made elsewhere and may be missing. */
type Music = Partial<import('./music').Music>;
type MusicModule = { createMusic?(ctx: BaseAudioContext, bus: AudioNode): Music | Promise<Music> };
const musicModule = import.meta.glob<MusicModule>('./music.ts');

export interface AudioOptions {
  /** An offline context for tests. By default init() creates a real one. */
  context?: BaseAudioContext;
  music?: boolean;
}

export function createAudio({ context, music: withMusic = true }: AudioOptions = {}): Audio {
  const senses = new Senses();
  // Phones with the silent switch on let only media sound through, and Safari takes a page for media only when it says so.
  const { audioSession } = navigator as Navigator & { audioSession?: { type: string } };
  if (audioSession && !context) audioSession.type = 'playback';
  // Opening the sound device holds up the page for a fifth of a second. Better now than in the first jump.
  const ctx: BaseAudioContext = context ?? new AudioContext({ sampleRate: 48000, latencyHint: 0.02 });
  const live = ctx instanceof AudioContext ? ctx : null;
  let painter: Painter | null = null;
  let graph: Graph | null = null;
  let scene: Scene | null = null;
  let cues: Cues | null = null;
  let music: Music | null = null;
  let world: ListenerWorld = {};
  let starting: Promise<void> | null = null;
  let muted = false;
  let silenced = false;
  let disposed = false;
  let lastTime = -1;
  let failures = 0;

  /** One broken frame must not stop the game, and sixty broken frames a second must not flood the console. */
  const guard = (what: string, run: () => void): void => {
    try {
      run();
    } catch (e) {
      if (failures++ < 5) console.error(`[audio] ${what}:`, e);
    }
  };

  const onVisibility = (): void => {
    if (document.hidden) void live?.suspend();
    else void live?.resume();
  };

  const applyMute = (): void => graph?.toMaster({ type: 'muted', value: muted || silenced });

  const applyWorld = (): void => {
    scene?.setWorld(world);
    senses.surfaceAt = world.surfaceAt;
    senses.groundAt = world.groundAt;
  };

  /** Nobody told us where the water falls, so look it up. Without the file the built-in list has to do. */
  const loadFalls = async (): Promise<void> => {
    try {
      const { falls } = (await (await fetch(`${import.meta.env.BASE_URL}world/falls.json`)).json()) as ListenerWorld;
      if (!world.falls && falls) world = { ...world, falls };
      applyWorld();
    } catch (e) {
      console.warn('[audio] falls.json:', e);
    }
  };

  const start = async (): Promise<void> => {
    // A phone call or another app took the sound.
    live?.addEventListener('statechange', () => { if (live.state === 'interrupted') window.dispatchEvent(new Event('wing-interrupted')); });
    painter = new Painter();
    const g = await Graph.create(ctx, painter);
    if (disposed) return g.dispose();
    scene = new Scene(g, senses);
    cues = new Cues(g, senses);
    graph = g;
    applyWorld();
    applyMute();
    if (live) document.addEventListener('visibilitychange', onVisibility);
    if (!world.falls) void loadFalls();
    const load = withMusic ? musicModule['./music.ts'] : undefined;
    if (!load) return;
    try {
      const made = (await load()).createMusic?.(ctx, g.buses.music);
      music = (await made) ?? null;
      if (disposed) music?.dispose?.();
    } catch (e) {
      console.error('[audio] no music:', e);
    }
  };

  const prepare = (): Promise<void> => {
    if (disposed) return Promise.resolve();
    return (starting ??= start().catch((e) => {
      console.error('[audio] no sound:', e);
    }));
  };

  return {
    prepare,
    init() {
      if (!disposed) void live?.resume();
      return prepare();
    },

    update(state) {
      if (!graph || !scene || !cues || disposed || (live && live.state !== 'running')) return;
      if (state.time === lastTime) return;
      const dt = Math.min(Math.max(state.dt, 1 / 1000), 0.1);
      lastTime = state.time;
      if ((state.muted ?? false) !== silenced) {
        silenced = state.muted;
        applyMute();
      }
      const g = graph;
      guard('senses', () => senses.update(state, dt));
      if (state.events.some((e) => e.type === 'reset')) {
        guard('reset', () => {
          cues?.reset();
          scene?.reset();
        });
      }
      // Paused, the landscape and the events stand still too.
      if (!state.paused) {
        guard('scene', () => scene?.update(state, dt));
        guard('cues', () => cues?.update(state, dt));
      }
      guard('graph', () => {
        g.send({ type: 'params', values: senses.values });
        g.setSpaces(senses.spaces);
        g.turn((v) => senses.head(v));
        g.setTimeScale(state.timeScale);
      });
      if (music?.update) guard('music', () => music?.update?.(state));
    },

    setMuted(value) {
      muted = value;
      applyMute();
    },
    get muted() {
      return muted || silenced;
    },

    setListenerWorld(data) {
      world = { ...world, ...data };
      applyWorld();
    },

    dispose() {
      disposed = true;
      document.removeEventListener('visibilitychange', onVisibility);
      guard('music', () => music?.dispose?.());
      graph?.dispose();
      graph = null;
      painter?.dispose();
      void live?.close();
    },

    get graph() {
      return graph;
    },
  };
}
