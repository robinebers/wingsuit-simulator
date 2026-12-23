import type { TouchCommand } from '../sim/input';

export const command = (detail: TouchCommand) => window.dispatchEvent(new CustomEvent('wing-action', { detail }));

/** A second thumb must still work while the first one steers. Browsers only click for the primary pointer. */
export function button(action: () => void, ...children: (Node | string)[]) {
  const b = document.createElement('button');
  b.type = 'button';
  b.append(...children);
  let x = 0, y = 0;
  b.onpointerdown = (e) => {
    e.preventDefault();
    x = e.clientX;
    y = e.clientY;
  };
  b.onpointerup = (e) => {
    if (Math.hypot(e.clientX - x, e.clientY - y) < 16) action();
  };
  b.onclick = (e) => {
    if (!e.detail) action();
  };
  return b;
}

/** On as long as a thumb rests on it. */
export function hold(change: (on: boolean) => void, text: string) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = text;
  let on = false;
  const set = (next: boolean) => {
    if (next === on) return;
    on = next;
    b.toggleAttribute('data-held', on);
    change(on);
  };
  b.onpointerdown = (e) => {
    e.preventDefault();
    b.setPointerCapture(e.pointerId);
    set(true);
  };
  b.onpointerup = b.onpointercancel = b.onlostpointercapture = () => set(false);
  return { el: b, release: () => set(false) };
}

/** Losing the screen never resumes a paused flight, even if both blur and visibilitychange fire. */
export function screenGuard() {
  let flying = false;
  let lock: WakeLockSentinel | undefined;
  const interrupt = () => {
    if (flying) command({ pause: true });
  };
  const visibility = () => {
    if (document.hidden) interrupt();
  };
  const edge = (e: TouchEvent) => {
    const x = e.changedTouches[0].clientX;
    if (e.cancelable && (x < 24 || x > innerWidth - 24)) e.preventDefault();
  };
  const events = new AbortController();
  const { signal } = events;
  document.addEventListener('visibilitychange', visibility, { signal });
  window.addEventListener('blur', interrupt, { signal });
  window.addEventListener('pagehide', interrupt, { signal });
  window.addEventListener('wing-interrupted', interrupt, { signal });
  document.addEventListener('touchstart', edge, { signal, passive: false });
  document.addEventListener('gesturestart', (e) => e.preventDefault(), { signal });
  const set = (active: boolean) => {
    if (flying === active) return;
    flying = active;
    if (!active) {
      void lock?.release();
      lock = undefined;
    } else if (document.hidden) interrupt();
    else if (navigator.wakeLock) {
      void navigator.wakeLock.request('screen').then((held) => {
        if (flying && !lock) lock = held;
        else void held.release();
      }).catch(() => {});
    }
  };
  return {
    set,
    dispose() {
      set(false);
      events.abort();
    },
  };
}
