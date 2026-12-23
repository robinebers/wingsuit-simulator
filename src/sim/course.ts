import type { Course, Ring, Vec3 } from '../game/state';
import { RINGS } from './rings';

/** Inside this share of the radius a ring counts as hit in the middle. */
export const MIDDLE = 0.42;
/** Metres behind a ring at which it is gone for good. */
const GONE = 14;

const COURSES = new Map<string, readonly Ring[]>();

export function ringsOf(exit: string): readonly Ring[] {
  let rings = COURSES.get(exit);
  if (!rings) {
    rings = (RINGS[exit] ?? []).map(([x, y, z, a, b, c, r]) => ({ pos: [x, y, z], dir: [a, b, c], r }));
    COURSES.set(exit, rings);
  }
  return rings;
}

export function resetCourse(c: Course, exit: string): void {
  c.rings = ringsOf(exit);
  c.marks = c.rings.map(() => 0);
  c.at = c.rings.map(() => 0);
  c.next = c.got = c.streak = c.time = 0;
}

const behind = (r: Ring, p: Readonly<Vec3>) => (p[0] - r.pos[0]) * r.dir[0] + (p[1] - r.pos[1]) * r.dir[1] + (p[2] - r.pos[2]) * r.dir[2];

/** Where the way from `a` to `b` goes through the ring, as a share of its radius, or Infinity. */
function through(r: Ring, a: Readonly<Vec3>, b: Readonly<Vec3>): number {
  const from = behind(r, a), to = behind(r, b);
  if (from >= 0 || to < 0) return Infinity;
  const t = from / (from - to);
  const d = Math.hypot(a[0] + (b[0] - a[0]) * t - r.pos[0], a[1] + (b[1] - a[1]) * t - r.pos[1], a[2] + (b[2] - a[2]) * t - r.pos[2]) / r.r;
  return d <= 1.06 ? d : Infinity;
}

/** Follows the pilot through the course. `hit` gets how far from the middle it was, 0 .. 1, `miss` how many went by. */
export function followCourse(c: Course, a: Readonly<Vec3>, b: Readonly<Vec3>, time: number, hit: (off: number) => void, miss: (count: number) => void): void {
  const pass = (i: number, mark: number) => {
    c.marks[i] = mark;
    c.at[i] = time;
  };
  // Whoever cuts a corner may take a later ring; the ones before it are gone.
  for (let i = c.next; i < Math.min(c.next + 4, c.rings.length); i++) {
    const off = through(c.rings[i], a, b);
    if (off === Infinity) continue;
    const skipped = i - c.next;
    for (let k = c.next; k < i; k++) pass(k, 3);
    pass(i, off < MIDDLE ? 2 : 1);
    c.next = i + 1;
    c.got++;
    if (skipped) miss(skipped);
    hit(off);
    return;
  }
  if (c.next < c.rings.length && behind(c.rings[c.next], b) > GONE) {
    pass(c.next++, 3);
    miss(1);
  }
}
