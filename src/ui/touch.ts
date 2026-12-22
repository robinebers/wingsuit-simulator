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
  const prevent = (e: Event) => e.preventDefault();
  document.addEventListener('visibilitychange', visibility);
  window.addEventListener('blur', interrupt);
  window.addEventListener('pagehide', interrupt);
  document.addEventListener('touchstart', edge, { passive: false });
  document.addEventListener('gesturestart', prevent);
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
      document.removeEventListener('visibilitychange', visibility);
      window.removeEventListener('blur', interrupt);
      window.removeEventListener('pagehide', interrupt);
      document.removeEventListener('touchstart', edge);
      document.removeEventListener('gesturestart', prevent);
    },
  };
}
