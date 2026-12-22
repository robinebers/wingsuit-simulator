/**
 * Corrects what the laser survey gets wrong about trees next to cliffs. Pure, so that physics and renderer can share it.
 *
 * Tree height is surface minus ground. Beside a vertical edge the surface belongs to the rock above, and a bush at the foot of a wall
 * becomes a 58 m spruce. Measured on the survey: up to 70 degrees tree heights are those of normal forest (median 12.5 m), on steeper
 * ground the median jumps to 29 m and then 45 m.
 */

/** Greatest believable height by species, metres: spruce, larch, broadleaf, shrub. */
const TALLEST = [45, 42, 38, 5.5];
/** Metres to the four points around the stem that give the slope. */
const REACH = 4;
const STEEP = Math.tan((55 * Math.PI) / 180);
const WALL = Math.tan((70 * Math.PI) / 180);
/** What still grows on ledges of a wall, and on the steepest forested slopes. */
const ON_LEDGE = 7;
const ON_STEEP = 14;

/**
 * Changes heights and crowns in `raw` (12-byte records, see docs/assets/heights.md) in place. A height of 0 means: there is no tree.
 * `ground` gives the elevation at (x, z). Returns how many records it changed and dropped.
 */
export function cleanSurvey(raw: Uint8Array<ArrayBuffer>, count: number, ground: (x: number, z: number) => number) {
  const f = new Float32Array(raw.buffer, raw.byteOffset, count * 3);
  let capped = 0;
  let dropped = 0;
  for (let i = 0; i < count; i++) {
    const o = i * 12 + 8;
    const h = raw[o] * 0.25;
    const x = f[i * 3];
    const z = f[i * 3 + 1];
    const e = ground(x + REACH, z), w = ground(x - REACH, z), s = ground(x, z + REACH), n = ground(x, z - REACH);
    const slope = Math.hypot(e - w, s - n) / (2 * REACH);
    let top = TALLEST[raw[o + 2]] ?? 40;
    if (slope > STEEP) {
      const t = Math.min(1, (slope - STEEP) / (WALL - STEEP));
      top = Math.min(top, 30 + (ON_STEEP - 30) * t);
      if (slope > WALL) {
        // Only where the wall steps back: the ground right at the stem has to be much flatter than the wall.
        const near = Math.hypot(ground(x + 1, z) - ground(x - 1, z), ground(x, z + 1) - ground(x, z - 1)) / 2;
        top = near < 1.2 && h < 25 ? ON_LEDGE : 0;
      }
    }
    if (h <= top) continue;
    if (top === 0) {
      raw[o] = raw[o + 1] = 0;
      dropped++;
      continue;
    }
    // Neighbours of the same height would look like a clipped hedge, so the limit varies with the seed of the tree.
    const capH = top * (0.72 + (0.28 * raw[o + 3]) / 255);
    raw[o + 1] = Math.min(raw[o + 1], Math.round(10 * (0.5 + 0.2 * capH)));
    raw[o] = Math.round(capH * 4);
    capped++;
  }
  return { capped, dropped };
}
