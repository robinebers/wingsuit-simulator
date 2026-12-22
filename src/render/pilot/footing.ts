/** The visible ground below the shoes. The terrain displaces the raster, so it has to be asked for what it draws there. */
import type { Engine } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import type { TerrainModule } from '../terrain';

export class Footing {
  /** Elevation above sea level: right heel, right ball, left heel, left ball. */
  readonly height = new Float32Array(4);
  /** Frames since the last answer, or Infinity before the first one. */
  age = Infinity;

  reset() { this.age = Infinity; }

  /** Call every frame with the four contact points in world space. */
  ask(eng: Engine, points: Vec3[]) {
    this.age++;
    const heights = (eng.modules.find((m) => m.name === 'terrain') as TerrainModule | undefined)?.heights(points);
    if (!heights) return;
    this.height.set(heights);
    this.age = 0;
  }
}
