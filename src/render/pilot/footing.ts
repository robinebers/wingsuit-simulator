/** The visible ground below the shoes. The terrain displaces the raster, so it has to be asked for what it draws there. */
import type { Engine } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import type { TerrainModule } from '../terrain';

export class Footing {
  /** Elevations above sea level: right heel, right ball, left heel, left ball. Null before the first answer. */
  height: number[] | null = null;
  /** The last answer for every exit. The next run starts on it instead of waiting for a new one in mid-air. */
  private known = new Map<string, number[]>();
  private exit = '';

  /** The pilot has left the ground, or stands somewhere else now: at the exit `at`, if it is one. */
  reset(at?: Vec3) {
    this.exit = at ? at.map((x) => x.toFixed(2)).join() : '';
    this.height = this.known.get(this.exit) ?? null;
  }

  /** Call in every prepare() with the four contact points in world space. */
  ask(eng: Engine, encoder: GPUCommandEncoder, points: Vec3[]) {
    const heights = (eng.module('terrain') as TerrainModule | undefined)?.heights(points, encoder);
    if (!heights) return;
    this.height = heights;
    if (this.exit) this.known.set(this.exit, heights);
  }
}
