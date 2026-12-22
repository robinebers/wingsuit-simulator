#include "shaders/light.wgsl"
#include "shaders/weather.wgsl"

// Shared by all water shaders: the module's uniform, the tables of the falls and how spray is lit. No bindings above group 2.

const FALL_ROWS = 128u;   // rows over the height of a fall, keep in sync with hydro.ts
const MAX_FALLS = 96u;    // falls drawn per frame, keep in sync with falls.ts

struct WaterU {
  time: f32,       // the water's clock in seconds. Unlike frame.time it follows slow motion
  dt: f32,         // its step this frame
  shutter: f32,    // real seconds of movement that one exposure shows
  swell: f32,      // flow compared with a dry summer day
  turbid: f32,     // 0 glacial milk .. 1 brown flood
  falls: u32,      // falls drawn this frame
  comets: u32,     // comet slots per fall
  grounded: f32,   // 0 dry air .. 1 rain or snow: pollen and insects stay down
}

struct FallInfo {
  lip: vec3f,  drop: f32,
  foot: vec3f, flow: f32,                  // m3/s
  seed: f32, cls: f32, time: f32, widthFoot: f32,
  burst: array<vec4f, 3>,                  // where water hits rock: height 0..1, speed, width, elevation
}

struct Visible { id: u32, comets: u32, dist: f32, steps: f32 }

struct Comet {
  head: vec3f, size: f32,                  // rel, scale of the 6 x 24 m sprite, 0 = unused
  axis: vec3f, stage: f32,                 // towards the tail
  sun: vec3f, gain: f32,                   // klux with shadows, optical depth factor
  amb: vec3f, look: f32,                   // mean radiance around, variant 0..8 + slimness 0..1, negative = mirrored
}

/** 0 near .. 1 far: how much of a fall at this distance is painted onto the wall instead of drawn in front of it. */
fn farShare(dist: f32) -> f32 { return smoothstep(300.0, 450.0, dist); }   // keep in sync with falls.ts

/** Metres of fall that count for how torn the water is. Hitting a ledge does not turn spray back into a smooth jet. */
fn torn(fell: f32, belowLip: f32) -> f32 { return max(fell, 0.55 * belowLip); }

/** Water in the air now. Rain feeds trickles more than big streams. */
fn swollen(flow: f32, swell: f32) -> f32 { return flow * (1.0 + (swell - 1.0) * (1.0 + 0.10 / (flow + 0.04))); }

/** Colour of water full of silt compared with clean spray. */
fn silt(turbid: f32) -> vec3f { return mix(vec3f(1.0), vec3f(0.90, 0.80, 0.65), turbid); }

/**
 * Radiance that lit spray sends to the camera per unit of coverage (1 - transmittance).
 * phase: single scattering per steradian towards the camera; sun: klux; around: mean radiance of the surroundings;
 * toSun: optical depth between this point and the sun; thick: optical depth of the whole cloud here.
 */
fn sprayRadiance(phase: vec3f, sun: vec3f, around: vec3f, toSun: f32, thick: f32) -> vec3f {
  // Two-stream reflectance of a slab of drops. Torn, wobbling drops and the air between them send far more light back than
  // spheres do. Set so that the Staubbach is about as bright as the sunlit limestone beside it, as in photographs.
  let k = 0.17 * max(thick, 0.02);
  let many = k / (1.0 + k) / (1.0 - exp(-max(thick, 0.02)));
  // Behind the first drops of thick spray light has bounced many times and forgotten where it came from.
  let direct = 0.7 * phase * exp(-0.55 * toSun) / (1.0 + 0.30 * thick) + 0.5 * many * (0.62 + 0.38 * exp(-0.3 * toSun)) / PI;
  return sun * direct + around * 0.6;
}
