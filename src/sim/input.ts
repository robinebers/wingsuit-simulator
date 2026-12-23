import { clamp } from './math';
import { idleInput, type InputFrame } from './pilot';
import type { InputSource } from './sim';

const PRESS: Record<string, 'start' | 'camera' | 'restart' | 'pause' | 'mute' | 'title' | 'chute'> = {
  Space: 'start', Enter: 'start', KeyC: 'camera', KeyR: 'restart', KeyP: 'pause', Escape: 'pause', KeyM: 'mute', KeyT: 'title', KeyF: 'chute',
};
const HELD = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight', 'Space', 'KeyX']);
/** Two taps on a direction within this many seconds are a barrel roll. */
const DOUBLE = 0.26;

/** Zoom per pixel of wheel or two-finger scroll, per pixel of a pinch, and per second of a held key. */
const SCROLL = 0.0014, PINCH = 0.011, ZOOM_KEY = 1.3;
const TRAVEL = 64;
const ZOOM: Record<string, number> = { '+': -1, '=': -1, '-': 1, _: 1 };

export type Device = 'keyboard' | 'gamepad' | 'touch';
export type TouchCommand = Partial<Pick<InputFrame, 'start' | 'pause' | 'resume' | 'restart' | 'title' | 'mute' | 'camera' | 'exit' | 'weather' | 'tuck' | 'spread' | 'jet' | 'trick' | 'chute'>>;

/** Small deflections stay precise, the rim still gives everything. */
const stickCurve = (v: number) => {
  const a = Math.abs(v), d = 0.12;
  if (a < d) return 0;
  const t = Math.min(1, (a - d) / (1 - d));
  return Math.sign(v) * (0.45 * t + 0.55 * t * t * t);
};

/** Deflection of a key that has been down for `t` seconds. */
export const keyRamp = (t: number) => Math.min(1, 0.5 + 0.35 * Math.min(1, t / 1.1) + 0.15 * Math.max(0, Math.min(1, (t - 1.4) / 0.8)));

/** A drag has its own centre wherever it starts. Beyond full travel the centre follows the thumb. */
function touchStick(target: HTMLElement, zoom: (delta: number) => void) {
  const fingers = new Map<number, { x: number; y: number; dx: number; dy: number }>();
  let pinching = false;
  const down = (e: PointerEvent) => {
    if (e.pointerType !== 'touch' || fingers.size === 2) return;
    e.preventDefault();
    target.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, dx: 0, dy: 0 });
  };
  const move = (e: PointerEvent) => {
    const p = fingers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX;
    p.y = e.clientY;
    p.dx = clamp(p.dx + dx, -TRAVEL, TRAVEL);
    p.dy = clamp(p.dy + dy, -TRAVEL, TRAVEL);
    if (fingers.size !== 2) return;
    for (const q of fingers.values()) {
      if (q === p) continue;
      const x = p.x - q.x, y = p.y - q.y;
      const span = Math.hypot(x, y);
      // Opposing strokes along the line between the fingers pinch. Parallel or perpendicular strokes steer.
      const a = x * p.dx + y * p.dy, b = x * q.dx + y * q.dy;
      if (a * b < 0 && Math.abs(a - b) > span * Math.max(10, 1.5 * Math.hypot(p.dx + q.dx, p.dy + q.dy))) pinching = true;
      if (pinching) zoom((Math.hypot(x - dx, y - dy) - span) * PINCH);
    }
  };
  const up = (e: PointerEvent) => {
    if (!fingers.delete(e.pointerId)) return;
    if (pinching) for (const p of fingers.values()) p.dx = p.dy = 0;
    pinching = false;
  };
  const clear = () => {
    fingers.clear();
    pinching = false;
  };
  const apply = (f: InputFrame) => {
    if (pinching || !fingers.size) return;
    for (const p of fingers.values()) {
      f.roll = clamp(f.roll + stickCurve(p.dx / TRAVEL), -1, 1);
      f.pitch = clamp(f.pitch - stickCurve(p.dy / TRAVEL), -1, 1);
    }
  };
  return { down, move, up, clear, apply };
}

/** Keyboard, gamepad and glass. Wheel, scroll and pinch zoom. */
export function createInput(target: HTMLElement): InputSource {
  const held = new Set<string>();
  const since: Record<string, number> = {};
  /** Zoom keys that are down, by physical key: the sign on the cap depends on the layout. */
  const zooming = new Map<string, number>();
  let zoom = 0;
  const next = idleInput();
  let before: boolean[] = [];
  let clock = 0, stickAt = 0, pausedAt = -9;
  const touch = touchStick(target, (delta) => (zoom += delta));
  let device: Device | undefined;
  const use = (next: Device) => {
    if (device === next) return;
    device = next;
    window.dispatchEvent(new CustomEvent('wing-device', { detail: next }));
  };
  const command = (e: CustomEvent<TouchCommand>) => Object.assign(next, e.detail);
  const pointer = (e: PointerEvent) => {
    if (e.pointerType === 'touch') use('touch');
  };

  const pause = () => {
    if (clock - pausedAt < 0.35) return;
    pausedAt = clock;
    next.pause = true;
  };
  const down = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const action = PRESS[e.code];
    if (action || HELD.has(e.code) || ZOOM[e.key] || e.code === 'KeyQ' || e.code === 'KeyE') {
      use('keyboard');
      e.preventDefault();
    }
    if (e.repeat) return;
    const side = e.code === 'KeyA' || e.code === 'ArrowLeft' ? -1 : e.code === 'KeyD' || e.code === 'ArrowRight' ? 1 : 0;
    if (side && clock - (since[e.code] ?? -9) < DOUBLE) next.trick = side;
    if (e.code === 'KeyQ') next.trick = -1;
    if (e.code === 'KeyE') next.trick = 1;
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
    touch.clear();
  };
  const on = [
    [window, 'keydown', down], [window, 'keyup', upKey], [window, 'blur', blur],
    [window, 'pointerdown', pointer], [window, 'wing-action', command], [window, 'resize', touch.clear],
    [target, 'pointerdown', touch.down], [target, 'pointermove', touch.move], [target, 'lostpointercapture', touch.up],
    [target, 'pointerup', touch.up], [target, 'pointercancel', touch.up],
    [document, 'visibilitychange', blur],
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
    const t = p.buttons[7]?.value ?? 0, wide = p.buttons[6]?.value ?? 0;
    if (x || y || t > 0.05) stickAt = clock;
    if (x || y || t > 0.05 || wide > 0.05 || b.some((_, i) => hit(i))) use('gamepad');
    if (clock - stickAt < 0.5) f.rate = 16;
    // Stick forward dives, stick back pulls up.
    if (x) f.roll = x;
    if (y) f.pitch = -y;
    f.tuck = Math.max(f.tuck, t);
    f.spread = Math.max(f.spread, wide);
    if (hit(2) || hit(4)) f.trick = x < 0 ? -1 : 1;
    f.start ||= hit(0);
    f.jet = Math.max(f.jet, b[0] ? 1 : 0);
    f.chute ||= hit(13);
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
      f.rate = device === 'touch' ? 16 : 7;
      f.roll = key(['KeyD', 'ArrowRight']) - key(['KeyA', 'ArrowLeft']);
      f.pitch = key(['KeyW', 'ArrowUp']) - key(['KeyS', 'ArrowDown']);
      f.tuck = held.has('ShiftLeft') || held.has('ShiftRight') ? 1 : next.tuck;
      f.spread = held.has('KeyX') ? 1 : next.spread;
      f.jet = held.has('Space') ? 1 : next.jet;
      f.trick = next.trick;
      next.trick = 0;
      for (const v of zooming.values()) zoom += v * ZOOM_KEY * dt;
      f.zoom = zoom;
      zoom = 0;
      for (const k of ['start', 'camera', 'restart', 'mute', 'pause', 'resume', 'title', 'chute'] as const) f[k] = next[k];
      f.exit = next.exit;
      f.weather = next.weather;
      next.start = next.camera = next.restart = next.pause = next.mute = next.resume = next.title = next.chute = false;
      next.exit = next.weather = 0;
      pad(f);
      touch.apply(f);
      // The Roll button goes the way the thumb steers.
      if (device === 'touch' && f.trick && f.roll < 0) f.trick = -1;
      if (f.pause || f.restart || f.title || f.resume) touch.clear();
      return f;
    },
    dispose() {
      for (const [t, n, f] of on) t.removeEventListener(n, f);
      window.removeEventListener('wheel', wheel);
    },
  };
}
