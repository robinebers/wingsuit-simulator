#include "shaders/frame.wgsl"
// Uniform shared by all sky passes, written by index.ts.
struct SkyU {
  sunScale: vec4f,    // rgb: true solar illuminance / frame.sunIlluminance, a: pixels per side of a block that shares one cloud ray
  trace: vec4f,       // number of cloud rays across and down, pixel inside each block that is traced this frame
  volY: vec4f,        // altitudes of the light volume that is being read: bottom, layer start, layer end, top
  volW: vec4f,        // their texture coordinates: x = layer start, y = layer end. zw: size of the picture in the history
  bakeY: vec4f,       // the same for the volume that is being built
  bakeW: vec4f,
  bakeDrift: vec4f,   // xy: air mass offset frozen for this build, z: time
  turn: vec4u,        // which set of rows this frame computes: light volume, cloud shadow. z: first column of the sky view
  every: vec4u,       // number of such sets, w: first row or column of the transmittance and multiple scattering tables
}
@group(2) @binding(0) var<uniform> skyU: SkyU;

/**
 * Row of a map that is built over several frames. A frame takes every n-th group of rows instead of one strip, so that each gets the same
 * mix of clouds and clear air and costs the same.
 */
fn spreadRow(y: u32, group: u32, turn: u32, every: u32) -> u32 { return (y / group * every + turn) * group + y % group; }

// Horizontal mapping of all sky maps and volumes: fine around the flight corridor, coarser outside, 65 km each way.
const WARP_C = vec2f(-500.0, 900.0);
const WARP_A = 1950.0;
const WARP_B = 4.2;
fn warp(p: vec2f) -> vec2f { return 0.5 + (0.5 / WARP_B) * asinh((p - WARP_C) / WARP_A); }
fn unwarp(uv: vec2f) -> vec2f { return WARP_C + WARP_A * sinh((uv * 2.0 - 1.0) * WARP_B); }
/** Metres per texel of a warped map with n texels. */
fn warpCell(p: vec2f, n: f32) -> f32 {
  let q = max(abs(p.x - WARP_C.x), abs(p.y - WARP_C.y)) / WARP_A;
  return 2.0 * WARP_A * WARP_B / n * sqrt(1.0 + q * q);
}
/** Altitude to texture coordinate and back, piecewise linear. */
fn volumeW(y: f32, Y: vec4f, W: vec4f) -> f32 {
  let a = (y - Y.x) / (Y.y - Y.x) * W.x;
  let b = W.x + (y - Y.y) / (Y.z - Y.y) * (W.y - W.x);
  let c = W.y + (y - Y.z) / (Y.w - Y.z) * (1.0 - W.y);
  return select(select(c, b, y < Y.z), a, y < Y.y);
}
fn volumeY(w: f32, Y: vec4f, W: vec4f) -> f32 {
  let a = Y.x + w / W.x * (Y.y - Y.x);
  let b = Y.y + (w - W.x) / (W.y - W.x) * (Y.z - Y.y);
  let c = Y.z + (w - W.y) / (1.0 - W.y) * (Y.w - Y.z);
  return select(select(c, b, w < W.y), a, w < W.x);
}

const FARTHEST = 65504.0;        // largest distance in the ray and history textures (half floats): the sky
const GAP_CELLS = 192.0;         // horizontal cells of the empty-space field
const TAU_K = 0.11;              // optical depths are stored as exp(-TAU_K tau)
const DIFFUSE_K = 0.145;         // 1 - g: optical depth to scaled depth for multiple scattering
const EXT_SCALE = 0.24;          // extinction (1/m) stored as 1 in the volumes
