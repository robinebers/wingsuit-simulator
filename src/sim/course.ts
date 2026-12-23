import type { Course, Ring, RingKind, Vec3 } from '../game/state';
import { RINGS } from './rings';

/** Inside this share of the radius a ring counts as hit in the middle. */
export const MIDDLE = 0.42;
/** Metres behind a ring at which it is gone for good. */
const GONE = 14;

const KINDS: readonly RingKind[] = ['gate', 'moving', 'gold', 'turbo', 'finish'];
/** Seconds a moving ring takes there and back. */
const SWING = 6;

const COURSES = new Map<string, readonly Ring[]>();

export function ringsOf(exit: string): readonly Ring[] {
  let rings = COURSES.get(exit);
  if (!rings) {
    rings = (RINGS[exit] ?? []).map(([x, y, z, a, b, c, r, kind, sx, sy, sz]) => ({ pos: [x, y, z], dir: [a, b, c], r, kind: KINDS[kind], ...(sx === undefined ? {} : { sway: [sx, sy, sz] as Vec3 }) }));
    COURSES.set(exit, rings);
  }
  return rings;
}

export function resetCourse(c: Course, exit: string): void {
  c.rings = ringsOf(exit);
  c.marks = c.rings.map(() => 0);
  c.at = c.rings.map(() => 0);
  c.next = c.got = c.streak = c.time = c.clock = 0;
}

/** Where a ring is at a time of the course's clock. */
export function ringAt(r: Ring, clock: number, out: Vec3): Vec3 {
  const k = r.sway ? Math.sin((2 * Math.PI * clock) / SWING + r.pos[0]) : 0;
  for (let i = 0; i < 3; i++) out[i] = r.pos[i] + (r.sway ? r.sway[i] * k : 0);
  return out;
}

const at: Vec3 = [0, 0, 0];
const behind = (r: Ring, p: Readonly<Vec3>) => (p[0] - at[0]) * r.dir[0] + (p[1] - at[1]) * r.dir[1] + (p[2] - at[2]) * r.dir[2];

/** Where the way from `a` to `b` goes through the ring, as a share of its radius, or Infinity. */
function through(r: Ring, a: Readonly<Vec3>, b: Readonly<Vec3>, clock: number): number {
  ringAt(r, clock, at);
  const from = behind(r, a), to = behind(r, b);
  if (from >= 0 || to < 0) return Infinity;
  const t = from / (from - to);
  const d = Math.hypot(a[0] + (b[0] - a[0]) * t - at[0], a[1] + (b[1] - a[1]) * t - at[1], a[2] + (b[2] - a[2]) * t - at[2]) / r.r;
  return d <= 1.06 ? d : Infinity;
}

/** Somebody takes over in the middle of a scripted flight: what lies behind does not count as missed on the way. */
export function joinCourse(c: Course, p: Readonly<Vec3>): void {
  while (c.next < c.rings.length) {
    ringAt(c.rings[c.next], c.clock, at);
    if (behind(c.rings[c.next], p) < 0) return;
    c.marks[c.next++] = 3;
  }
}

/** Follows the pilot through the course. `hit` gets how far from the middle it was, 0 .. 1, `miss` how many went by. */
export function followCourse(c: Course, a: Readonly<Vec3>, b: Readonly<Vec3>, hit: (off: number, ring: Ring) => void, miss: (count: number) => void): void {
  const pass = (i: number, mark: number) => {
    c.marks[i] = mark;
    c.at[i] = c.clock;
  };
  // Whoever cuts a corner may take a later ring; the ones before it are gone.
  for (let i = c.next; i < Math.min(c.next + 4, c.rings.length); i++) {
    const off = through(c.rings[i], a, b, c.clock);
    if (off === Infinity) continue;
    const skipped = i - c.next;
    for (let k = c.next; k < i; k++) pass(k, 3);
    pass(i, off < MIDDLE ? 2 : 1);
    c.next = i + 1;
    c.got++;
    if (skipped) miss(skipped);
    hit(off, c.rings[i]);
    return;
  }
  const next = c.rings[c.next];
  if (!next) return;
  ringAt(next, c.clock, at);
  if (behind(next, b) > GONE) {
    pass(c.next++, 3);
    miss(1);
  }
}
