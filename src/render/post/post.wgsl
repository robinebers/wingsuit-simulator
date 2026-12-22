#include "shaders/frame.wgsl"
enable f16;

// Shared by all post passes. Group 2 belongs to post: binding 0 is this uniform, binding 1 the exposure state, the rest is
// different in every pass.
//
// Two image spaces:
//   source  the rectilinear picture the engine renders (uv 0..1, y down, render resolution, jittered)
//   output  what the action camera records: barrel distortion, rolling shutter and vibration applied. History, motion blur,
//           bloom and everything after the upscaler live here.
// The upscaler reconstructs output pixels directly from jittered source samples, so the lens costs no extra resampling.

struct PostUniform {
  prevViewProj: mat4x4f,   // like frame.prevViewProj but also valid right after a change of render scale
  camDelta: vec3f,         // the same for frame.camDelta
  lambda: f32,             // division model: source = d / (1 + lambda * |d|^2), in units of tan(angle)
  prevFwd: vec3f,
  prevLambda: f32,
  srcT: vec2f,             // half size of the source image in tan units
  outS: vec2f,             // half size of the output image in lens units
  prevSrcT: vec2f,
  prevOutS: vec2f,
  prevRenderSize: vec2f,
  ratio: f32,              // output pixels per source pixel in the image centre
  historyValid: f32,       // 0 after a cut
  mbSize: vec2f,           // motion blur, bloom and glare resolution
  invMbSize: vec2f,
  shutter: f32,            // exposure time / frame time
  maxBlur: f32,            // longest half streak in motion blur pixels
  hold: f32,               // 1 while time stands still: keep last frame's blur
  staticMotion: f32,       // 1: ignore the G-buffer velocity and derive it from depth
  frames: f32,             // upscaler: how many frames of history to keep
  dt: f32,
  time: f32,
  fade: f32,
  blurMode: u32,
  debugMode: u32,
  outMode: u32,            // 0 SDR sRGB, 1 SDR Display P3, 2 HDR extended Display P3
  tick: u32,               // frame counter for noise
  grade: array<vec4f, 4>,
  lens: array<vec4f, 4>,
  sun: array<vec4f, 4>,
  rows: array<vec4f, 18>,     // camera rotation (camera space, radians) at 17 rows from top to bottom of the sensor
  prevRows: array<vec4f, 18>,
}
@group(2) @binding(0) var<uniform> post: PostUniform;

/** Exposure state, written once per frame. See exposure.wgsl. */
struct Exposure {
  now: f32,        // multiplier for this frame's picture: kcd/m2 to exposed light, 1 is where a sensor clips, 0.10 is mid grey
  taa: f32,        // multiplier that was used to encode the history written in the same frame
  velocity: f32,   // d(log2 exposure)/dt
  metered: f32,    // log2 of the metered luminance
  target_: f32,
  highlight: f32,
  gain: f32,       // stops above the exposure of a sunny scene: how much the sensor has to amplify
  valid: f32,
  sunVisible: f32,   // 0..1 part of the disc that is not covered
  sunColor: vec3f,   // klux at the lens after atmosphere and clouds
  veilVisible: f32,
  _pad: vec3f,
}

/** An unjittered source point is found at uv * renderSize + jitterPx(). */
fn jitterPx() -> vec2f { return frame.jitter * vec2f(0.5, -0.5) * frame.renderSize; }

// Lens ---------------------------------------------------------------------------------------------------------------

fn sensorRow(y: f32) -> vec3f {
  let t = clamp(y, 0.0, 1.0) * 16.0;
  let i = u32(t);
  return mix(post.rows[i].xyz, post.rows[i + 1u].xyz, t - f32(i));
}
fn prevSensorRow(y: f32) -> vec3f {
  let t = clamp(y, 0.0, 1.0) * 16.0;
  let i = u32(t);
  return mix(post.prevRows[i].xyz, post.prevRows[i + 1u].xyz, t - f32(i));
}
/** How a small camera rotation r (x pitch up, y yaw left, z roll left) shifts the point seen at u (tan units, y down). */
fn rotationShift(u: vec2f, r: vec3f) -> vec2f {
  let k = -r.x * u.y - r.y * u.x;
  return vec2f(-r.y + r.z * u.y, -r.x - r.z * u.x) + u * k;
}

/** Output uv to source uv (without jitter). */
fn outputToSource(uv: vec2f) -> vec2f {
  let d = (uv * 2.0 - 1.0) * post.outS;
  var u = d / (1.0 + post.lambda * dot(d, d));
  u += rotationShift(u, sensorRow(uv.y));
  return u / post.srcT * 0.5 + 0.5;
}
/** Source uv of the previous frame to output uv of the previous frame. rowGuess is roughly where it ends up vertically. */
fn sourceToPrevOutput(uvSrc: vec2f, rowGuess: f32) -> vec2f {
  var u = (uvSrc * 2.0 - 1.0) * post.prevSrcT;
  u -= rotationShift(u, prevSensorRow(rowGuess));
  let d = u * (2.0 / (1.0 + sqrt(max(1.0 - 4.0 * post.prevLambda * dot(u, u), 0.0))));
  return d / post.prevOutS * 0.5 + 0.5;
}
/** Source uv to output uv in this frame, without rolling shutter and vibration. For sun, HUD and effects. */
fn sourceToOutput(uvSrc: vec2f) -> vec2f {
  let u = (uvSrc * 2.0 - 1.0) * post.srcT;
  let d = u * (2.0 / (1.0 + sqrt(max(1.0 - 4.0 * post.lambda * dot(u, u), 0.0))));
  return d / post.outS * 0.5 + 0.5;
}

// Motion without the G-buffer ----------------------------------------------------------------------------------------

/** Motion vector of a world point that does not move, uv units, current minus previous. */
fn staticVelocity(rel: vec3f) -> vec2f {
  let c = frame.viewProjNoJitter * vec4f(curve(rel), 1.0);
  let p = post.prevViewProj * vec4f(curve(rel + post.camDelta), 1.0);
  return (c.xy / c.w - p.xy / max(p.w, 1e-4)) * vec2f(0.5, -0.5);
}
/** The same for the sky: only camera rotation counts. uv is without jitter. */
fn skyVelocity(uv: vec2f) -> vec2f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let dir = frame.camFwd + frame.camRight * ndc.x * frame.tanHalfFov.x + frame.camUp * ndc.y * frame.tanHalfFov.y;
  let p = post.prevViewProj * vec4f(dir, 0.0);
  return (ndc - p.xy / max(p.w, 1e-4)) * vec2f(0.5, -0.5);
}

// Working space of the upscaler: exposed colour, compressed to 0..1, as YCoCg ------------------------------------------

fn compress(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }
fn expand(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1.0 / 2048.0); }
fn toYCoCg(c: vec3f) -> vec3f { return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), 0.5 * (c.r - c.b), dot(c, vec3f(-0.25, 0.5, -0.25))); }
fn fromYCoCg(c: vec3f) -> vec3f { let t = c.x - c.z; return vec3f(t + c.y, c.x + c.z, t - c.y); }
/** Scene colour (kcd/m2) to the space in which history is kept. */
fn encodeColor(c: vec3f, exposure: f32) -> vec3f { return toYCoCg(compress(clamp(c * exposure, vec3f(0.0), vec3f(4000.0)))); }
/** Back to exposed linear colour. */
fn decodeColor(c: vec3f) -> vec3f { return expand(max(fromYCoCg(c), vec3f(0.0))); }

fn luminance(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

/** Four independent blue noise values, 0..1, different every frame, still blue in space and evenly spread in time. */
fn blueNoise(px: vec2u, offset: u32) -> vec4f {
  let o = vec2u(offset * 37u, offset * 73u);
  return fract(textureLoad(blueNoiseTex, (px + o) & vec2u(127u), 0) + f32(post.tick % 1024u) * vec4f(0.61803399, 0.7548776662, 0.5698402910, 0.8191725134));
}
