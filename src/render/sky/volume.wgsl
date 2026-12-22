// Builds the light volume of the low clouds in slices spread over several frames, on the warped grid.
//   SHAPE  mean extinction (r) and depth inside the smooth body (g)
//   OCCUPY, GAP  occupancy at half resolution, then three passes of a distance transform in metres
//   LIGHT  optical depth towards the sun, away from it, up and down, terrain shadow, packed for the view rays
#if LIGHT
#include "shaders/light.wgsl"
#endif
#if SHAPE
#include "render/sky/clouds.wgsl"
#else
#include "render/sky/common.wgsl"
#endif

const SIZE = vec3f(@{NX}.0, @{NX}.0, @{NZ}.0);
/** World position of a voxel centre of the volume under construction. */
fn voxel(c: vec3f, size: vec3f) -> vec3f {
  let t = (c + 0.5) / size;
  let xz = unwarp(t.xy);
  return vec3f(xz.x, volumeY(t.z, skyU.bakeY, skyU.bakeW), xz.y);
}

#if SHAPE
@group(2) @binding(1) var outTex: texture_storage_3d<rg8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(0u, 0u, skyU.bakeZ.x);
  let p = voxel(vec3f(id), SIZE);
  let e = envAt(p.xz);
  let cell = warpCell(p.xz, SIZE.x);
  let ext = cloudMean(p, e, skyU.bakeDrift.xy, cell * 0.6);
  let s = max(cloudShape(p, e, skyU.bakeDrift.xy, 0.0), wispShape(p, e, skyU.bakeDrift.xy));
  textureStore(outTex, id, vec4f(ext / EXT_SCALE, saturate(0.5 + s / 800.0), 0.0, 1.0));
}
#endif

#if OCCUPY
@group(2) @binding(1) var volTex: texture_3d<f32>;
@group(2) @binding(2) var outTex: texture_storage_3d<r32float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  // A cell is occupied when cloud touches it or one of its neighbours at full resolution.
  let hi = vec3i(SIZE) - 1;
  var m = 0.0;
  for (var z = -1; z <= 2; z++) { for (var y = -1; y <= 2; y++) { for (var x = -1; x <= 2; x++) {
    m = max(m, textureLoad(volTex, clamp(vec3i(id) * 2 + vec3i(x, y, z), vec3i(0), hi), 0).g);
  } } }
  // The shape is only known at voxel centres: cloud may reach half a voxel further.
  let cell = warpCell(voxel(vec3f(id), SIZE * 0.5).xz, SIZE.x);
  textureStore(outTex, id, vec4f(select(1e5, 0.0, m > 0.5 - min(0.50 * cell, 390.0) / 800.0)));
}
#endif

#if GAP
@group(2) @binding(1) var inTex: texture_3d<f32>;
@group(2) @binding(2) var outTex: texture_storage_3d<r32float, write>;
fn along(c: vec3i, size: vec3f) -> f32 {
  let p = voxel(vec3f(c), size);
  return select(select(p.y, p.z, AXIS == 1), p.x, AXIS == 0);
}
const AXIS = @{AXIS};
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = SIZE * 0.5;
  let step = vec3i(vec3f(f32(AXIS == 0), f32(AXIS == 1), f32(AXIS == 2)));
  let c = vec3i(id);
  let here = along(c, size);
  var d = textureLoad(inTex, c, 0).r;
  // Chebyshev distance: moving by d in any direction stays inside the empty box. Less than two reaches are searched.
  for (var k = 1; k <= 14; k++) {
    for (var s = -1; s <= 1; s += 2) {
      let q = c + step * k * s;
      let lim = vec3i(size);
      if (any(q < vec3i(0)) || any(q >= lim)) { continue; }
      // Less one cell: an occupied cell reaches half a cell towards us, and the result is interpolated between cells.
      let edge = abs(along(q - step * s, size) - here);
      d = min(d, max(textureLoad(inTex, q, 0).r, edge));
    }
  }
  let reach = min(abs(along(c + step * 14, size) - here), abs(here - along(c - step * 14, size)));
  textureStore(outTex, id, vec4f(min(d, reach)));
}
#endif

#if LIGHT
@group(2) @binding(1) var volTex: texture_3d<f32>;
@group(2) @binding(2) var gapTex: texture_3d<f32>;
@group(2) @binding(3) var outA: texture_storage_3d<rgba8unorm, write>;
@group(2) @binding(4) var outB: texture_storage_3d<rgba8unorm, write>;

/** Mean optical depth inside a cone, with steps and footprint that grow along the way. */
fn coneDepth(p: vec3f, dir: vec3f, first: f32, steps: i32, grow: f32) -> f32 {
  var t = 0.0;
  var ds = first;
  var tau = 0.0;
  for (var i = 0; i < steps; i++) {
    let q = p + dir * (t + 0.5 * ds);
    if (q.y > skyU.bakeY.w || q.y < skyU.bakeY.x) { break; }
    let uvw = vec3f(warp(q.xz), volumeW(q.y, skyU.bakeY, skyU.bakeW));
    let lod = log2(max(1.0, 0.5 * ds / warpCell(q.xz, SIZE.x)));
    tau += textureSampleLevel(volTex, sLinearClamp, uvw, lod).r * EXT_SCALE * ds;
    t += ds;
    ds *= grow;
  }
  return tau;
}
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(0u, 0u, skyU.bakeZ.y);
  let p = voxel(vec3f(id), SIZE);
  let uvw = (vec3f(id) + 0.5) / SIZE;
  let gap = max(0.0, textureSampleLevel(gapTex, sLinearClamp, uvw, 0.0).r - 12.0);
  let ga = gap / (gap + 400.0);
  let here = textureSampleLevel(volTex, sLinearClamp, uvw, 0.0).r;
  if (gap > 400.0) {
    textureStore(outA, id, vec4f(1.0, 1.0, 1.0, ga));
    textureStore(outB, id, vec4f(1.0, 0.0, 1.0, 1.0));
    return;
  }
  let sun = coneDepth(p, frame.sunDir, 26.0, 16, 1.28);
  let anti = coneDepth(p, -frame.sunDir, 30.0, 10, 1.42);
  let up = coneDepth(p, vec3f(0.0, 1.0, 0.0), 26.0, 12, 1.40);
  let down = coneDepth(p, vec3f(0.0, -1.0, 0.0), 30.0, 8, 1.45);
  textureStore(outA, id, vec4f(exp(-TAU_K * vec3f(sun, anti, up)), ga));
  textureStore(outB, id, vec4f(terrainSunVisibility(p), here, exp(-TAU_K * down), 1.0));
}
#endif

#if MIPS
@group(2) @binding(1) var srcTex: texture_3d<f32>;
@group(2) @binding(2) var dstTex: texture_storage_3d<rg8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  var s = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) { s += textureLoad(srcTex, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0); }
  textureStore(dstTex, id, s * 0.125);
}
#endif
