// Builds the light volume of the low clouds in portions spread over several frames, on the warped grid.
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
  let id = vec3u(id0.x, spreadRow(id0.y, 4u, skyU.turn.x, skyU.every.x), id0.z);
  let p = voxel(vec3f(id), SIZE);
  let e = envAt(p.xz);
  let cell = warpCell(p.xz, SIZE.x);
  let shape = vec2f(cloudShape(p, e, skyU.bakeDrift.xy, 0.0), wispShape(p, e, skyU.bakeDrift.xy));
  let ext = cloudMean(p, e, shape, cell * 0.6);
  let s = max(shape.x, shape.y);
  textureStore(outTex, id, vec4f(ext / EXT_SCALE, saturate(0.5 + s / 800.0), 0.0, 1.0));
}
#endif

#if OCCUPY
@group(2) @binding(1) var volTex: texture_3d<f32>;
@group(2) @binding(2) var outTex: texture_storage_3d<r32float, write>;
/** The 10x10x10 voxels that the 4x4x4 cells of a group look at. */
var<workgroup> body: array<f32, 1000>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let hi = vec3i(SIZE) - 1;
  for (var i = li; i < 1000u; i += 64u) {
    let q = vec3i(group * 8u + vec3u(i % 10u, i / 10u % 10u, i / 100u)) - 1;
    body[i] = textureLoad(volTex, clamp(q, vec3i(0), hi), 0).g;
  }
  workgroupBarrier();
  // A cell is occupied when cloud touches it or one of its neighbours at full resolution.
  var m = 0.0;
  let start = lid.x * 2u + lid.y * 20u + lid.z * 200u;
  for (var z = 0u; z < 4u; z++) { for (var y = 0u; y < 4u; y++) { for (var x = 0u; x < 4u; x++) { m = max(m, body[start + x + y * 10u + z * 100u]); } } }
  // The shape is only known at voxel centres: cloud may reach half a voxel further.
  let cell = warpCell(voxel(vec3f(id), SIZE * 0.5).xz, SIZE.x);
  textureStore(outTex, id, vec4f(select(1e5, 0.0, m > 0.5 - min(0.50 * cell, 390.0) / 800.0)));
}
#endif

#if GAP
@group(2) @binding(1) var inTex: texture_3d<f32>;
@group(2) @binding(2) var outTex: texture_storage_3d<r32float, write>;
@group(2) @binding(3) var<uniform> axis: vec4u;   // x = 0, 1, 2: the direction of this pass in the texture
const RUN = 32;     // cells of a line that one group computes
const SIDE = 14;    // cells that each of them looks at on both sides
const HELD = 60;    // RUN + 2 * SIDE
/** A piece of a line: distance found so far, position in metres. */
var<workgroup> line: array<vec2f, HELD>;
fn cellOf(k: i32, other: vec2i) -> vec3i { return select(select(vec3i(other, k), vec3i(other.x, k, other.y), axis.x == 1u), vec3i(k, other), axis.x == 0u); }

@compute @workgroup_size(RUN) fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) li: u32) {
  let size = SIZE * 0.5;
  let count = i32(size[axis.x]);
  let first = i32(group.x) * RUN - SIDE;
  for (var i = i32(li); i < HELD; i += RUN) {
    let k = first + i;
    let q = cellOf(k, vec2i(group.yz));
    let p = voxel(vec3f(q), size);
    var d = 1e9;
    if (k >= 0 && k < count) { d = textureLoad(inTex, q, 0).r; }
    line[i] = vec2f(d, select(select(p.y, p.z, axis.x == 1u), p.x, axis.x == 0u));
  }
  workgroupBarrier();
  let at = i32(li) + SIDE;
  if (first + at >= count) { return; }
  let here = line[at].y;
  var d = line[at].x;
  // Chebyshev distance: moving by d in any direction stays inside the empty box. Less than two reaches are searched. Less one
  // cell: an occupied cell reaches half a cell towards us, and the result is interpolated between cells.
  for (var k = 1; k <= SIDE; k++) {
    d = min(d, max(line[at + k].x, abs(line[at + k - 1].y - here)));
    d = min(d, max(line[at - k].x, abs(line[at - k + 1].y - here)));
  }
  let reach = min(abs(line[at + SIDE].y - here), abs(here - line[at - SIDE].y));
  textureStore(outTex, cellOf(first + at, vec2i(group.yz)), vec4f(min(d, reach)));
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
  let id = vec3u(id0.x, spreadRow(id0.y, 4u, skyU.turn.y, skyU.every.y), id0.z);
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
