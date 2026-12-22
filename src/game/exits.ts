// The places to jump from and to land on. The data lives in public/world/exits.json.

/** A slow camera move around the standing pilot. Pairs are start and end values. */
export interface ExitView {
  /** Degrees around the pilot: 0 is in front, 90 to the pilot's right, 180 behind. */
  azimuth: [number, number];
  /** Metres. Height is measured from the pilot's hips. */
  radius: [number, number];
  height: [number, number];
  /** Vertical field of view in degrees. */
  fov: [number, number];
  seconds: number;
  /** Where the pilot stands in the frame, -1 left edge .. 1 right edge. */
  x: number;
}
export interface ExitPoint {
  id: string;
  /** Short name for the title. */
  name: string;
  /** One line about the place. */
  about: string;
  /** Where the feet stand: x, z in metres and the ground elevation. */
  x: number;
  z: number;
  y: number;
  /** Jump direction, degrees clockwise from north. */
  heading: number;
  /** Title cameras, played in turn. The first one also opens the countdown from closer up. */
  views: ExitView[];
}
export interface LandingZone {
  id: string;
  name: string;
  x: number;
  z: number;
  y: number;
  /** Free radius in metres. */
  radius: number;
}
export interface ExitFile {
  version: 1;
  /** Id of the exit the game starts with. */
  start: string;
  exits: ExitPoint[];
  landings: LandingZone[];
}
