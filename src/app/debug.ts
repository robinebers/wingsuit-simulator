import { clamp, DEG, quat, v3 } from '../engine/math';
import type { GameState, Vec3 } from '../game/state';

/** Yaw in degrees clockwise from north, pitch in degrees up, vertical field of view in degrees. */
export interface DebugCamera {
  pos: Vec3;
  yaw: number;
  pitch: number;
  fovY?: number;
}

/**
 * A camera that overrides the game's: for tools (window.__wing.setCamera) and, without a simulation, to fly around freely
 * (drag to look, WASD and QE to move, Shift for speed).
 */
export function installDebug(state: GameState, canvas: HTMLCanvasElement, initial: DebugCamera | null) {
  let cam = initial;
  const keys = new Set<string>();
  window.addEventListener('keydown', (e) => cam && keys.add(e.code));
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  canvas.addEventListener('mousemove', (e) => {
    if (!cam || !(e.buttons & 1)) return;
    cam.yaw += e.movementX * 0.15;
    cam.pitch = clamp(cam.pitch - e.movementY * 0.15, -89, 89);
  });
  const axis = (a: string, b: string) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0);

  return {
    setCamera(c: DebugCamera | null) {
      cam = c && { ...c };
      keys.clear();
      state.camera.cut = true;
    },
    update(dt: number) {
      if (!cam) return;
      const q = quat.fromYawPitchRoll(cam.yaw * DEG, cam.pitch * DEG);
      const speed = keys.has('ShiftLeft') ? 600 : 80;
      const move = v3.scale(quat.rotate(q, [axis('KeyD', 'KeyA'), axis('KeyE', 'KeyQ'), axis('KeyS', 'KeyW')]), speed);
      cam.pos = v3.addScaled(cam.pos, move, dt);
      state.camera.pos = [...cam.pos];
      state.camera.quat = q;
      state.camera.fovY = (cam.fovY ?? 62) * DEG;
      state.camera.vel = move;
    },
  };
}
