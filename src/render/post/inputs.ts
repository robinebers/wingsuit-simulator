import type { GameState } from '../../game/state';
import { lerp, smoothstep, v3 } from '../../engine/math';
import type { LensState } from './lens';

/** Values other modules can hand to post-processing. Everything is optional. */
export const postInputs = {
  /** 0 .. 1 water in the air at the camera that is neither rain nor cloud (waterfall spray). Owner: water. */
  spray: 0,
  /** Multiplies the exposure time. 1 is the shipped look, 0 switches motion blur off. For a settings menu. */
  blurAmount: 1,
};

/**
 * Seconds the shutter is open. Everything that draws its own streaks (rain, snow, spray, birds) must use this, so that it
 * matches the motion blur of the picture: streak = velocity relative to the camera * exposureTime(state).
 *
 * Measured in real seconds, so slow motion shortens streaks like a high-speed recording does. Speed opens the shutter a
 * little further than a real camera would, which is where the rush comes from.
 */
export function exposureTime(state: GameState): number {
  const speed = v3.length(state.camera.vel);
  const rush = smoothstep(12, 72, speed) * smoothstep(0.35, 1, state.timeScale);
  return lerp(1 / 60, 1 / 38, rush) * postInputs.blurAmount;
}

let current: LensState | null = null;
export function setCurrentLens(l: LensState) {
  current = l;
}

/**
 * Where a point of the rectilinear picture ends up on screen after the lens. Both in NDC (x right, y up). HUD elements that
 * are tied to something in the world need this, everything else can ignore it.
 */
export function lensProject(x: number, y: number): [number, number] {
  if (!current) return [x, y];
  return current.project([x * current.srcT[0], y * current.srcT[1], -1]) ?? [x, y];
}
