import { clamp } from './math';
import { idleInput, type InputFrame } from './pilot';
import type { InputSource } from './sim';

const PRESS: Record<string, 'start' | 'camera' | 'restart' | 'pause' | 'mute' | 'title'> = {
  Space: 'start', Enter: 'start', KeyC: 'camera', KeyR: 'restart', KeyP: 'pause', Escape: 'pause', KeyM: 'mute', KeyT: 'title',
};
const HELD = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight']);

/** Zoom per pixel of wheel or two-finger scroll, per pixel of a pinch, and per second of a held key. */
const SCROLL = 0.0014, PINCH = 0.011, ZOOM_KEY = 1.3;
const ZOOM: Record<string, number> = { '+': -1, '=': -1, '-': 1, _: 1 };

/** Small deflections stay precise, the rim still gives everything. */
const stickCurve = (v: number) => {
  const a = Math.abs(v), d = 0.12;
  if (a < d) return 0;
  const t = Math.min(1, (a - d) / (1 - d));
  return Math.sign(v) * (0.45 * t + 0.55 * t * t * t);
};

/** Deflection of a key that has been down for `t` seconds. */
export const keyRamp = (t: number) => Math.min(1, 0.5 + 0.35 * Math.min(1, t / 1.1) + 0.15 * Math.max(0, Math.min(1, (t - 1.4) / 0.8)));

/** Keyboard and gamepad. Wheel, scroll and pinch zoom. */
export function createInput(target: HTMLElement): InputSource {
  const held = new Set<string>();
  const since: Record<string, number> = {};
  /** Zoom keys that are down, by physical key: the sign on the cap depends on the layout. */
  const zooming = new Map<string, number>();
  let zoom = 0;
  const next = idleInput();
  let before: boolean[] = [];
  let clock = 0, stickAt = 0, pausedAt = -9;

  const pause = () => {
    if (clock - pausedAt < 0.35) return;
    pausedAt = clock;
    next.pause = true;
  };
  const down = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const action = PRESS[e.code];
    if (action || HELD.has(e.code)) e.preventDefault();
    if (e.repeat) return;
    if (HELD.has(e.code)) {
      held.add(e.code);
      since[e.code] = clock;
    }
    if (ZOOM[e.key]) zooming.set(e.code, ZOOM[e.key]);
    if (action === 'pause') pause();
    else if (action) next[action] = true;
    if (e.code === 'ArrowLeft' || e.code === 'KeyA') next.exit = -1;
    if (e.code === 'ArrowRight' || e.code === 'KeyD') next.exit = 1;
    if (e.code === 'ArrowUp') next.weather = 1;
    if (e.code === 'ArrowDown') next.weather = -1;
  };
  const upKey = (e: KeyboardEvent) => {
    held.delete(e.code);
    zooming.delete(e.code);
  };
  // Mouse wheel, two-finger scroll and pinch. The browser reports a pinch as a wheel with ctrlKey and would zoom the page.
  const wheel = (e: WheelEvent) => {
    e.preventDefault();
    const px = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    zoom += clamp(px, -240, 240) * (e.ctrlKey ? PINCH : SCROLL);
  };
  /** The mouse stays free: it neither steers nor turns the camera. A click only ends a pause. */
  const press = () => {
    next.resume = true;
  };
  const blur = () => {
    held.clear();
    zooming.clear();
  };
  const on = [
    [window, 'keydown', down], [window, 'keyup', upKey], [window, 'blur', blur],
    [target, 'mousedown', press],
  ] as unknown as [EventTarget, string, EventListener][];
  for (const [t, n, f] of on) t.addEventListener(n, f);
  window.addEventListener('wheel', wheel, { passive: false });

  /** A tap is a small correction, holding the key asks for everything. */
  const key = (codes: string[]) => {
    let v = 0;
    for (const c of codes) if (held.has(c)) v = Math.max(v, keyRamp(clock - since[c]));
    return v;
  };

  const pad = (f: InputFrame) => {
    const p = navigator.getGamepads?.().find((g) => g?.connected && g.mapping === 'standard');
    if (!p) return;
    const b = p.buttons.map((x) => x.pressed), hit = (i: number) => b[i] && !before[i];
    const x = stickCurve(p.axes[0] ?? 0), y = stickCurve(p.axes[1] ?? 0);
    const t = Math.max(p.buttons[7]?.value ?? 0, p.buttons[6]?.value ?? 0);
    if (x || y || t > 0.05) stickAt = clock;
    if (clock - stickAt < 0.5) f.rate = 16;
    // Stick forward dives, stick back pulls up.
    if (x) f.roll = x;
    if (y) f.pitch = -y;
    f.tuck = Math.max(f.tuck, t);
    f.start ||= hit(0);
    f.camera ||= hit(3) || hit(5);
    f.restart ||= hit(1) || hit(8);
    f.pause ||= hit(9);
    f.title ||= hit(2);
    f.exit ||= hit(14) ? -1 : hit(15) ? 1 : 0;
    f.weather ||= hit(12) ? 1 : hit(13) ? -1 : 0;
    before = b;
  };

  return {
    poll(dt) {
      clock += dt;
      const f = idleInput();
      f.rate = 7;
      f.roll = key(['KeyD', 'ArrowRight']) - key(['KeyA', 'ArrowLeft']);
      f.pitch = key(['KeyW', 'ArrowUp']) - key(['KeyS', 'ArrowDown']);
      f.tuck = held.has('ShiftLeft') || held.has('ShiftRight') ? 1 : 0;
      for (const v of zooming.values()) zoom += v * ZOOM_KEY * dt;
      f.zoom = zoom;
      zoom = 0;
      for (const k of ['start', 'camera', 'restart', 'mute', 'pause', 'resume', 'title'] as const) f[k] = next[k];
      f.exit = next.exit;
      f.weather = next.weather;
      next.start = next.camera = next.restart = next.pause = next.mute = next.resume = next.title = false;
      next.exit = next.weather = 0;
      pad(f);
      return f;
    },
    dispose() {
      for (const [t, n, f] of on) t.removeEventListener(n, f);
      window.removeEventListener('wheel', wheel);
    },
  };
}
