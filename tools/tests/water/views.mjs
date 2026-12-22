// Cameras for judging water.
/** pos, yaw, pitch, fov, and optionally vel in m/s: the camera flies on while the frames are taken. */
export const VIEWS = {
  valley: { pos: [-1960, 798.5, -2820], yaw: 292.8, pitch: 39.6, fov: 65 },
  mid: { pos: [-2070, 990, -2900], yaw: 286, pitch: -4, fov: 65 },
  near20: { pos: [-2209, 1010, -2938], yaw: 250, pitch: -4, fov: 70 },
  lip: { pos: [-2190, 1112, -2900], yaw: 312, pitch: -12, fov: 60 },
  shelf: { pos: [-2160, 915, -2925], yaw: 287, pitch: -3, fov: 65 },
  foot: { pos: [-2160, 838, -2925], yaw: 292, pitch: 24, fov: 75 },
  bow: { pos: [-2080, 868, -2944], yaw: 270, pitch: -8, fov: 60 },
  /** From above Wengernalp across the valley, 3 km away, with a clear line to the whole fall. */
  far3km: { pos: [36, 2154, -1300], yaw: 306, pitch: -20, fov: 65 },
  far3kmzoom: { pos: [36, 2154, -1300], yaw: 306, pitch: -22.4, fov: 14 },
  inside: { pos: [-2226, 960, -2948], yaw: 200, pitch: 0, fov: 80 },
  murren: { pos: [-2600, 1150, 950], yaw: 280, pitch: -3, fov: 65 },
  summit: { pos: [2150, 4166, 2960], yaw: 40, pitch: -4, fov: 70 },
  plumesun: { pos: [2080, 4150, 2850], yaw: 128, pitch: 12, fov: 60 },
  ridgefar: { pos: [1500, 3900, 1700], yaw: 150, pitch: 6, fov: 50 },
  river2m: { pos: [-2641, 886.6, 1712], yaw: 20, pitch: -9, fov: 70 },
  riverbank: { pos: [-2627, 887.2, 1700], yaw: 285, pitch: -14, fov: 65 },
  river300: { pos: [-2560, 1190, 1500], yaw: 330, pitch: -52, fov: 60 },
  valleyriver: { pos: [-2300, 1150, 900], yaw: 350, pitch: -24, fov: 70 },
  grauseeli: { pos: [-6560, 2562, 420], yaw: 215, pitch: -22, fov: 65 },
  fallboden: { pos: [2560, 2205, -1650], yaw: 220, pitch: -28, fov: 65 },
  sulsseeli: { pos: [-5100, 2080, -5700], yaw: 215, pitch: -26, fov: 60 },
  /** Straight through the falling water, 95 m below the lip. It is reached after 2.4 s. */
  through: { pos: [-2221, 1012, -2830], yaw: 356.4, pitch: -12, fov: 85, vel: [-3, -14, -48] },
  /** Air life at flying speed: over the meadows towards the sun, and low over the ice. */
  airvalley: { pos: [-2575, 901, 1690], yaw: 128, pitch: 10, fov: 85, vel: [47, 0, 37] },
  airglacier: { pos: [1950, 3346, 1900], yaw: 160, pitch: 2, fov: 80, vel: [15, 8, 42] },
  /** Sunlit snow, 6 m up, towards the light. */
  airsnow: { pos: [2700, 3773, 3300], yaw: 100, pitch: 0, fov: 85, vel: [30, -9, 6] },
  /** Inside a cloud. */
  aircloud: { pos: [-900, 2500, 600], yaw: 320, pitch: -10, fov: 85, vel: [-30, -18, -36] },
  meadow: { pos: [-2531, 893.3, 1726], yaw: 120, pitch: 12, fov: 60 },
  /** Hero shot 8 of the art direction. */
  hero8: { pos: [-2060, 985, -2870], yaw: 293, pitch: 0, fov: 80 },
  flyby: { pos: [-2195, 1020, -2830], yaw: 345, pitch: -8, fov: 85, vel: [-3, -14, -48] },
};
