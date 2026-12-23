// Builds the tiling 3D noise of the clouds and their mips, once at start.
//   SHAPE  128^3: r = Perlin fBm, g = large round cells, b = billows, a = small billows
//   DETAIL 128^3: r = billows over three octaves, g = finer billows, b = curled wisps, a = Perlin fBm
#include "shaders/noise.wgsl"

#if MIP
@group(2) @binding(0) var src: texture_3d<f32>;
@group(2) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  var s = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) { s += textureLoad(src, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0); }
  textureStore(dst, id, s * 0.125);
}
#else
@group(2) @binding(0) var dst: texture_storage_3d<rgba8unorm, write>;
@group(2) @binding(1) var<uniform> part: vec4u;   // x = which sixteenth of the slices

fn cellHash(c: vec3i, per: i32, seed: u32) -> vec3f {
  let w = ((c % per) + per) % per;
  var h = hashU(u32(w.x) + seed * 7919u);
  h = hashU(h + u32(w.y) * 2654435u);
  h = hashU(h + u32(w.z) * 1013904u);
  let a = hashU(h + 1u);
  let b = hashU(h + 2u);
  return vec3f(f32(h & 0xffffu), f32(a & 0xffffu), f32(b & 0xffffu)) / 65535.0;
}
/** 1 at the feature points, falling to 0 between them. p in 0..1, `per` cells per tile. */
fn cells(p: vec3f, per: i32, seed: u32) -> f32 {
  let q = p * f32(per);
  let i = vec3i(floor(q));
  let f = fract(q);
  var d = 9.0;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let r = vec3f(o) + 0.03 + 0.94 * cellHash(i + o, per, seed) - f;
    d = min(d, dot(r, r));
  } } }
  return clamp(1.0 - d * 0.95, 0.0, 1.0); // squared distance: round heads, sharp creases between them
}
/** The same with soft valleys between the heads: big cloud bodies melt together instead of meeting along flat faces. */
fn softCells(p: vec3f, per: i32, seed: u32) -> f32 {
  let q = p * f32(per);
  let i = vec3i(floor(q));
  let f = fract(q);
  var s = 0.0;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let r = vec3f(o) + 0.03 + 0.94 * cellHash(i + o, per, seed) - f;
    s += exp(-9.0 * dot(r, r));
  } } }
  return clamp(1.0 + log(s + 1e-5) / 9.0, 0.0, 1.0);
}
fn grad(c: vec3i, per: i32, seed: u32, f: vec3f) -> f32 { return dot(normalize(cellHash(c, per, seed) * 2.0 - 1.0 + 1e-4), f); }
fn perlin(p: vec3f, per: i32, seed: u32) -> f32 {
  let q = p * f32(per);
  let i = vec3i(floor(q));
  let f = fract(q);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var r = array<f32, 8>();
  for (var k = 0; k < 8; k++) { let o = vec3i(k & 1, (k >> 1u) & 1, k >> 2u); r[k] = grad(i + o, per, seed, f - vec3f(o)); }
  return mix(mix(mix(r[0], r[1], u.x), mix(r[2], r[3], u.x), u.y), mix(mix(r[4], r[5], u.x), mix(r[6], r[7], u.x), u.y), u.z);
}
fn perlinFbm(p: vec3f, per: i32, oct: i32, seed: u32) -> f32 {
  var s = 0.0; var a = 0.5; var n = per;
  for (var i = 0; i < oct; i++) { s += a * perlin(p, n, seed + u32(i)); a *= 0.5; n *= 2; }
  return s;
}
fn cellFbm(p: vec3f, per: i32, seed: u32) -> f32 {
  return cells(p, per, seed) * 0.58 + cells(p, per * 2, seed + 1u) * 0.27 + cells(p, per * 4, seed + 2u) * 0.15;
}
fn curlAt(p: vec3f, per: i32, seed: u32) -> vec3f {
  const e = 0.004;
  let dx = vec3f(e, 0.0, 0.0); let dy = vec3f(0.0, e, 0.0); let dz = vec3f(0.0, 0.0, e);
  let a = perlin(p + dy, per, seed) - perlin(p - dy, per, seed) - perlin(p + dz, per, seed + 9u) + perlin(p - dz, per, seed + 9u);
  let b = perlin(p + dz, per, seed + 17u) - perlin(p - dz, per, seed + 17u) - perlin(p + dx, per, seed) + perlin(p - dx, per, seed);
  let c = perlin(p + dx, per, seed + 9u) - perlin(p - dx, per, seed + 9u) - perlin(p + dy, per, seed + 17u) + perlin(p - dy, per, seed + 17u);
  return vec3f(a, b, c) / (2.0 * e * f32(per));
}

@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(0u, 0u, part.x * 8u);
  let p = (vec3f(id) + 0.5) / 128.0;
#if SHAPE
  let bend = vec3f(perlin(p, 5, 201u), perlin(p, 5, 211u), perlin(p, 5, 221u)) * 0.085 + vec3f(perlin(p, 11, 231u), perlin(p, 11, 241u), perlin(p, 11, 251u)) * 0.034;
  let w = p + bend;
  // Each channel is stretched so that 1 % to 99 % of its values fill 0..1.
  let v = (vec4f(
    0.5 + 0.85 * perlinFbm(p, 3, 4, 11u),
    softCells(w, 4, 21u) * 0.62 + softCells(w, 9, 22u) * 0.38,
    cells(w, 13, 31u) * 0.62 + cells(w, 26, 32u) * 0.38,
    cells(w, 34, 41u)) - vec4f(0.28, @{SG}, @{SB}, @{SA})) / vec4f(0.45, @{WG}, @{WB}, @{WA});
#else
  let c = curlAt(p, 4, 71u) * 0.055 + curlAt(p, 9, 91u) * 0.018;
  let v = (vec4f(
    cellFbm(p + c * 0.5, 4, 51u),
    cells(p, 16, 61u) * 0.6 + cells(p, 32, 62u) * 0.4,
    cellFbm(p + c, 5, 81u),
    0.5 + 0.85 * perlinFbm(p, 4, 4, 101u)) - vec4f(@{DR}, @{DG}, @{DB}, 0.31)) / vec4f(@{VR}, @{VG}, @{VB}, 0.40);
#endif
  textureStore(dst, id, clamp(v, vec4f(0.0), vec4f(1.0)));
}
#endif
