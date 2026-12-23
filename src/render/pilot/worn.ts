/** Where the parachute pack is, for things that are worn on it: written by the pilot module every frame. */
export const worn = {
  /** Neutral flying pose to root frame, three rows of rotation and place. */
  pack: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
  /** False when the body is not in the picture or only seen from the helmet. */
  visible: false,
};
