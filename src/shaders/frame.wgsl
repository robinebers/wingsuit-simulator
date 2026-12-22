// Bind group 0: everything that is constant for the frame and safe to bind in every pass.
//
// Positions called `rel` are camera-relative (world axes, camera at the origin). `abs` = rel + frame.camPos.
// Light units: illuminance in kilolux, radiance in kilocandela per square metre.

struct WorldLevel {
  origin: vec2f,  // abs x, z of the north-west corner
  invSize: f32,   // 1 / extent in metres
  cell: f32,      // height raster cell size in metres
  hMin: f32,
  hRange: f32,    // metres = hMin + unorm * hRange
  valid: f32,     // 1 when the level is loaded
  size: f32,      // extent in metres
}

/** Same meaning as WeatherState in src/game/state.ts. */
struct Weather {
  cloudCover: f32,
  storm: f32,
  cloudBase: f32,
  cloudTop: f32,
  cirrus: f32,
  haze: f32,
  fog: f32,
  precipitation: f32,
  freezingLevel: f32,
  freshSnow: f32,
  snowLine: f32,
  wetness: f32,
  windDir: vec2f,       // unit vector the air moves TOWARDS (x, z)
  windSpeed: f32,
  gust: f32,
  lightningPos: vec3f,  // abs
  lightning: f32,
  drift: vec2f,         // metres the air mass has moved (x, z)
  precipHere: f32,
  _pad: f32,
}

struct Frame {
  viewProj: mat4x4f,         // jittered, takes rel positions
  viewProjNoJitter: mat4x4f,
  prevViewProj: mat4x4f,     // last frame, no jitter, takes positions relative to LAST frame's camera
  invViewProj: mat4x4f,      // clip (jittered) to rel
  view: mat4x4f,             // rotation only
  camPos: vec3f,             // abs
  time: f32,
  camDelta: vec3f,           // camPos - previous camPos. Static points: prevRel = rel + camDelta
  dt: f32,
  camRight: vec3f,
  near: f32,
  camUp: vec3f,
  _pad0: f32,
  camFwd: vec3f,
  index: u32,
  renderSize: vec2f,         // internal resolution
  invRenderSize: vec2f,
  displaySize: vec2f,        // output resolution
  invDisplaySize: vec2f,
  jitter: vec2f,             // NDC offset inside viewProj this frame
  prevJitter: vec2f,
  tanHalfFov: vec2f,
  pixelAngle: f32,           // radians covered by one render pixel at the image centre
  mipBias: f32,              // negative when rendering below display resolution
  sunDir: vec3f,             // towards the sun
  sunAngularRadius: f32,
  sunIlluminance: vec3f,     // klux at the top of the atmosphere
  cut: f32,                  // 1 on camera cuts: drop history
  wind: vec3f,               // m/s near the pilot
  timeScale: f32,
  pilotRel: vec3f,
  airspeed: f32,
  pilotVel: vec3f,
  inCloud: f32,
  pilotQuat: vec4f,
  phase: u32,                // 0 loading 1 title 2 countdown 3 exit 4 flight 5 deploy 6 canopy 7 landed 8 crashed
  shake: f32,
  canopy: f32,
  pressure: f32,
  levels: array<WorldLevel, 4>,
  weather: Weather,
  photo: array<vec4u, 8>,    // tiles of the 0.5 m photo, two per word, see src/engine/photo.ts
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var sLinearClamp: sampler;
@group(0) @binding(2) var sLinearRepeat: sampler;  // trilinear, 8x anisotropic
@group(0) @binding(3) var sAnisoClamp: sampler;    // trilinear, 8x anisotropic
@group(0) @binding(4) var sNearest: sampler;
@group(0) @binding(5) var sShadow: sampler_comparison; // reverse-Z: greater-equal means lit
@group(0) @binding(6) var blueNoiseTex: texture_2d<f32>; // 128x128 rgba8unorm, tiling
// Heights are r16unorm and NOT filterable: read them through shaders/world.wgsl (or textureLoad).
@group(0) @binding(7) var heightL0: texture_2d<f32>;
@group(0) @binding(8) var heightL1: texture_2d<f32>;
@group(0) @binding(9) var heightL2: texture_2d<f32>;
@group(0) @binding(10) var heightL3: texture_2d<f32>;
@group(0) @binding(11) var photoTiles: texture_2d_array<f32>; // level 0: some of its 64 tiles, read them with groundColor()
@group(0) @binding(12) var colorL1: texture_2d<f32>;
@group(0) @binding(13) var colorL2: texture_2d<f32>;
@group(0) @binding(14) var colorL3: texture_2d<f32>;
@group(0) @binding(15) var surfL0: texture_2d<u32>;
@group(0) @binding(16) var surfL1: texture_2d<u32>;
@group(0) @binding(17) var surfL2: texture_2d<u32>;
@group(0) @binding(18) var surfL3: texture_2d<u32>;

const PI = 3.14159265358979;

/** Earth curvature with standard refraction: 1 / (2 * 7320 km). */
const CURVE = 6.8306e-8;

/** Apply to every rel position right before projecting it. */
fn curve(rel: vec3f) -> vec3f { return vec3f(rel.x, rel.y - dot(rel.xz, rel.xz) * CURVE, rel.z); }
/** Undo it after reconstructing a position from depth. */
fn uncurve(rel: vec3f) -> vec3f { return vec3f(rel.x, rel.y + dot(rel.xz, rel.xz) * CURVE, rel.z); }

fn saturate1(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }

/** Motion in UV units (current minus previous, no jitter) of a point given both rel positions, before curve(). */
fn motionVector(rel: vec3f, prevRel: vec3f) -> vec2f {
  let c = frame.viewProjNoJitter * vec4f(curve(rel), 1.0);
  let p = frame.prevViewProj * vec4f(curve(prevRel), 1.0);
  return (c.xy / c.w - p.xy / p.w) * vec2f(0.5, -0.5);
}
fn staticMotion(rel: vec3f) -> vec2f { return motionVector(rel, rel + frame.camDelta); }

/** Camera-relative position from UV (0..1, y down) and reverse-Z depth. Depth 0 is the sky. */
fn relFromDepth(uv: vec2f, depth: f32) -> vec3f {
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(depth, 1e-9), 1.0);
  let p = frame.invViewProj * ndc;
  return uncurve(p.xyz / p.w);
}
/** View direction through a UV. */
fn rayDir(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - frame.jitter;
  return normalize(frame.camFwd + frame.camRight * ndc.x * frame.tanHalfFov.x + frame.camUp * ndc.y * frame.tanHalfFov.y);
}
/** Distance along the view axis from depth. */
fn linearDepth(depth: f32) -> f32 { return frame.near / max(depth, 1e-9); }
