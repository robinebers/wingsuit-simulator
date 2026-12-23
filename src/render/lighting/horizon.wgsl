// Runs when height rasters change (normally once): height pyramids for long marches, and the horizon map.
#include "shaders/world.wgsl"

struct Job { level: u32, y0: u32, size: u32, _a: u32 }
@group(1) @binding(0) var<uniform> job: Job;

#if BASE
// Pyramid base from a raster: L1 at 8 m (or 4 m for the fine map), L2 at 32 m. Averages the raster samples inside a texel.
@group(1) @binding(1) var outTex: texture_storage_2d<r32float, write>;
@group(1) @binding(2) var cliffTex: texture_2d<f32>;
#include "render/lighting/cliff_floor.wgsl"
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(job.size))) { return; }
  let l = frame.levels[job.level];
  var h = -500.0;
  if (l.valid > 0.5) {
    let n = max(1, i32(round(l.size / f32(job.size) / l.cell)));
    var s = 0.0;
    for (var j = 0; j < n; j++) { for (var i = 0; i < n; i++) {
      let c = vec2i(id.xy) * n + vec2i(i, j);
      if (job.level == 1u) { s += underCurtain(c, l.hMin + textureLoad(heightL1, c, 0).r * l.hRange); }
      else { s += l.hMin + textureLoad(heightL2, c, 0).r * l.hRange; }
    } }
    h = s / f32(n * n);
  }
  textureStore(outTex, id.xy, vec4f(h));
}
#endif

#if MIP
@group(1) @binding(1) var outTex: texture_storage_2d<r32float, write>;
@group(1) @binding(2) var inTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(outTex))) { return; }
  let c = id.xy * 2u;
  textureStore(outTex, id.xy, vec4f(0.25 * (textureLoad(inTex, c, 0).r + textureLoad(inTex, c + vec2u(1, 0), 0).r
    + textureLoad(inTex, c + vec2u(0, 1), 0).r + textureLoad(inTex, c + vec2u(1, 1), 0).r)));
}
#endif

#if HORIZON
@group(1) @binding(1) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(2) var pyr1: texture_2d<f32>;   // L1, 8 m, mips
@group(1) @binding(3) var pyr2: texture_2d<f32>;   // L2, 32 m, mips
@group(1) @binding(4) var fine: texture_2d<f32>;   // L1, 4 m

fn farHeight(p: vec2f, foot: f32) -> f32 {
  let u = levelUv(1u, p);
  if (all(u > vec2f(0.002)) && all(u < vec2f(0.998))) { return textureSampleLevel(pyr1, sLinearClamp, u, log2(foot * 0.125)).r; }
  let w = levelUv(2u, p);
  if (all(w > vec2f(0.0)) && all(w < vec2f(1.0))) { return textureSampleLevel(pyr2, sLinearClamp, w, log2(foot * 0.03125)).r; }
  return -1e4;
}

const DIRS = 16;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.xy + vec2u(0u, job.y0);
  if (any(id >= vec2u(job.size))) { return; }
  let fineLevel = job.level == 1u;
  let cell = frame.levels[job.level].size / f32(job.size);
  let p = frame.levels[job.level].origin + (vec2f(id) + 0.5) * cell;
  var h0: f32;
  if (fineLevel) { h0 = textureLoad(fine, id, 0).r; } else { h0 = farHeight(p, cell); }

  var f = vec3f(0.0);
  var relief = 0.0;
  var hidden = 0.0;
  for (var d = 0; d < DIRS; d++) {
    let phi = (f32(d) + 0.5) * (2.0 * PI / f32(DIRS));
    let dir = vec2f(cos(phi), sin(phi));
    var best = 0.0;        // tangent of the horizon, the sky starts at the horizontal
    var top = 0.0;
    var t = cell;
    for (var s = 0; s < 27; s++) {
      let q = p + dir * t;
      let foot = max(t * 0.12, cell);
      var h: f32;
      if (fineLevel && t < 40.0) { h = textureSampleLevel(fine, sLinearClamp, levelUv(1u, q), 0.0).r; } else { h = farHeight(q, foot); }
      let rise = h - h0 - t * t * CURVE;
      if (rise > best * t) { best = rise / t; top = rise; }
      if (h0 + best * t > 4400.0) { break; }
      t *= 1.36;
    }
    // Integral of the open sky in this sector over direction, split into up and outward parts.
    let e = atan(best);
    let c = cos(e);
    let up = 0.5 * c * c;
    let side = 0.5 * (0.5 * PI - e) - 0.25 * sin(2.0 * e);
    f += vec3f(dir.x * side, up, dir.y * side);
    let w = 1.0 - c * c;
    relief += top * w;
    hidden += w;
  }
  f *= 2.0 / f32(DIRS);
  let r = select(3000.0, relief / max(hidden, 1e-4), hidden > 1e-3);
  let base = select(vec2u(0u, textureDimensions(outTex).x), vec2u(0u), fineLevel);
  textureStore(outTex, base + id, vec4f(f.x * 0.5 + 0.5, f.y, f.z * 0.5 + 0.5, sqrt(clamp(r / 3000.0, 0.0, 1.0))));
}
#endif

#if SOFTEN
// One sample per 4 m texel aliases on steep walls, where neighbouring texels lie at very different heights. A small tent
// filter inside each tile turns the resulting teeth into even gradients.
@group(1) @binding(1) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(2) var inTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = i32(job.size);
  let c = vec2i(gid.xy);
  if (any(c >= vec2i(size))) { return; }
  let base = select(vec2i(0, i32(textureDimensions(outTex).x)), vec2i(0), job.level == 1u);
  var s = vec4f(0.0);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let w = f32((2 - abs(i)) * (2 - abs(j)));
    s += w * textureLoad(inTex, base + clamp(c + vec2i(i, j), vec2i(0), vec2i(size - 1)), 0);
  } }
  textureStore(outTex, base + c, s / 16.0);
}
#endif
