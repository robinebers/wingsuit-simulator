#include "shaders/frame.wgsl"
#include "shaders/noise.wgsl"

// Bind group 2 of every ground compute pass: the module's uniform, the turf clipmap and the wind.
//
// Turf clipmap: three world-anchored windows of 256 x 256 cells (0.25 m, 1 m, 4 m) around the camera that hold everything a
// plant or a stone needs to know about its spot. Only cells that scroll into a window are computed (turf.wgsl).

struct Ground {
  camLo: vec3f,             // the part of the camera position that f32 loses
  reach: f32,               // scales every view distance; drops with speed
  planes: array<vec4f, 5>,  // view frustum in rel space, normals inside
  pilot: vec4f,             // feet of the pilot, rel; w = how hard the ground is pressed 0..1
  wash: vec4f,              // flight direction x, z of a low pass, strength, last frame's strength
  pressOrigin: vec4i,       // first cell of the trample window, this frame and last frame
  pixels: f32,              // pixels per radian at the image centre
  density: f32,             // 0..1 share of the small plants that are drawn
  pressCell: f32,
  _pad: f32,
}

@group(2) @binding(0) var<uniform> ground: Ground;
@group(2) @binding(1) var turfHeight: texture_2d_array<f32>; // abs elevation
@group(2) @binding(2) var turfColor: texture_2d_array<f32>;  // rgb sqrt(albedo), a grass cover
@group(2) @binding(3) var turfShape: texture_2d_array<f32>;  // rg normal.xz * 0.5 + 0.5, b grass height / 0.64 m, a roughness of the sward (0 lawn, 1 wild)
@group(2) @binding(4) var turfMood: texture_2d_array<f32>;   // r flowers, g wetness, b shade, a dryness
@group(2) @binding(8) var turfWoody: texture_2d_array<f32>;  // share of alpenrose, bilberry, fern, dead wood (above 2200 m: old snow)
@group(2) @binding(9) var turfStone: texture_2d_array<f32>;  // r cover of loose rock, g typical size (stoneSize()), b roundness, a snow chunks
@group(2) @binding(5) var windField: texture_2d<f32>;        // xy bend this frame, zw last frame; 128 cells of 2 m, tiling
@group(2) @binding(6) var pressTex: texture_2d<f32>;         // trampled grass: xy direction * strength, tiling window
@group(2) @binding(7) var pressOld: texture_2d<f32>;

const TURF_SIZE = 256.0;
const WIND_CELL = 2.0;
const WIND_SIZE = 128.0;
const PRESS_SIZE = 128.0;

fn turfCell(l: u32) -> f32 { return 0.25 * f32(1u << (2u * l)); }

/** Camera-relative position of a world-anchored point, without f32 jitter. */
fn relOf(world: vec3f) -> vec3f { return (world - frame.camPos) - ground.camLo; }

struct Turf {
  y: f32, cover: f32,
  albedo: vec3f, tall: f32,
  normal: vec3f, wild: f32,
  flowers: f32, wet: f32, shade: f32, dry: f32,
}

/** Which window to read for a point `away` metres (largest axis) from the camera. `r` dithers the change per plant. */
fn turfLevel(away: f32, r: f32) -> u32 { return select(select(2u, 1u, away < 124.0 - 14.0 * r), 0u, away < 30.0 - 5.0 * r); }

/** Metres from the 0..1 value in turfStone.g: 4 cm to 4 m. */
fn stoneSize(v: f32) -> f32 { return 0.04 * exp2(v * 6.64); }

fn turfAt(p: vec2f, l: u32) -> Turf {
  let uv = p / (TURF_SIZE * turfCell(l));
  let c = textureSampleLevel(turfColor, sLinearRepeat, uv, l, 0.0);
  let s = textureSampleLevel(turfShape, sLinearRepeat, uv, l, 0.0);
  let m = textureSampleLevel(turfMood, sLinearRepeat, uv, l, 0.0);
  let n = s.rg * 2.0 - 1.0;
  var t: Turf;
  t.y = textureSampleLevel(turfHeight, sLinearRepeat, uv, l, 0.0).r;
  t.cover = c.a; t.albedo = c.rgb * c.rgb;
  t.normal = vec3f(n.x, sqrt(max(1.0 - dot(n, n), 0.0)), n.y);
  t.tall = s.b * 0.64; t.wild = s.a;
  t.flowers = m.r; t.wet = m.g; t.shade = m.b; t.dry = m.a;
  return t;
}

/** Wind bend this frame (xy) and last frame (zw), roughly 0..1 long. */
fn swayAt(p: vec2f) -> vec4f { return textureSampleLevel(windField, sLinearRepeat, p / (WIND_CELL * WIND_SIZE), 0.0); }

/** Trampled direction * strength this frame (xy) and last frame (zw). */
fn pressAt(p: vec2f) -> vec4f {
  let e = PRESS_SIZE * ground.pressCell;
  let a = p / ground.pressCell - vec2f(ground.pressOrigin.xy);
  if (any(a < vec2f(1.5)) || any(a > vec2f(PRESS_SIZE - 1.5))) { return vec4f(0.0); }
  return vec4f(textureSampleLevel(pressTex, sLinearRepeat, p / e, 0.0).xy, textureSampleLevel(pressOld, sLinearRepeat, p / e, 0.0).xy);
}

fn sphereVisible(rel: vec3f, r: f32) -> bool {
  for (var i = 0u; i < 5u; i++) { if (dot(ground.planes[i].xyz, rel) + ground.planes[i].w < -r) { return false; } }
  return true;
}

/** Four independent random numbers for an integer cell. */
fn rand4(c: vec2i, salt: u32) -> vec4f {
  var v = vec4u(bitcast<u32>(c.x), bitcast<u32>(c.y), salt, bitcast<u32>(c.x) ^ (bitcast<u32>(c.y) << 16u));
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return vec4f(v >> vec4u(8u)) * (1.0 / 16777216.0);
}
