// Light that the landscape throws back. Two steps, repeated a little every frame, so that every round adds one bounce and
// follows the sun, the clouds and newly loaded colours:
//   OUTGOING  radiance leaving the lit ground, plus its elevation
//   GATHER    what arrives from it at each spot: mean radiance of the visible surroundings and where the bright part is
#if MIP
@group(0) @binding(0) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var inTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(outTex))) { return; }
  let c = id.xy * 2u;
  textureStore(outTex, id.xy, 0.25 * (textureLoad(inTex, c, 0) + textureLoad(inTex, c + vec2u(1, 0), 0)
    + textureLoad(inTex, c + vec2u(0, 1), 0) + textureLoad(inTex, c + vec2u(1, 1), 0)));
}
#else
#include "shaders/light.wgsl"
#include "shaders/world.wgsl"
#include "shaders/weather.wgsl"

struct Job {
  level: u32,   // 1 or 2
  y0: u32,      // first row of this slice
  size: u32,    // tile resolution
  rows: u32,
  x0: u32,      // first column and number of columns
  columns: u32,
}
@group(2) @binding(0) var<uniform> job: Job;
@group(2) @binding(1) var staging: texture_storage_2d<rgba16float, write>;
@group(2) @binding(2) var pyr1: texture_2d<f32>;
@group(2) @binding(3) var pyr2: texture_2d<f32>;

fn farHeight(p: vec2f, foot: f32) -> f32 {
  let u = levelUv(1u, p);
  if (all(u > vec2f(0.002)) && all(u < vec2f(0.998))) { return textureSampleLevel(pyr1, sLinearClamp, u, log2(foot * 0.0625)).r; }
  let w = levelUv(2u, p);
  if (all(w > vec2f(0.0)) && all(w < vec2f(1.0))) { return textureSampleLevel(pyr2, sLinearClamp, w, log2(foot * 0.015625)).r; }
  return -500.0;
}
fn farNormal(p: vec2f, e: f32) -> vec3f {
  return normalize(vec3f(farHeight(p - vec2f(e, 0.0), e) - farHeight(p + vec2f(e, 0.0), e), 2.0 * e,
                         farHeight(p - vec2f(0.0, e), e) - farHeight(p + vec2f(0.0, e), e)));
}

#if OUTGOING
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= job.columns || gid.y >= job.rows) { return; }
  let cell = frame.levels[job.level].size / f32(job.size);
  let p = frame.levels[job.level].origin + (vec2f(gid.xy + vec2u(job.x0, job.y0)) + 0.5) * cell;
  let valid = frame.levels[job.level].valid > 0.5;
  let h = select(700.0, farHeight(p, cell), valid);
  let n = select(vec3f(0.0, 1.0, 0.0), farNormal(p, cell), valid);
  let abs_ = vec3f(p.x, h + 1.0, p.y);
  // New snow and wet ground change what the land throws back.
  var s = defaultSurface();
  s.albedo = select(vec3f(0.12, 0.15, 0.10), min(groundColor(p, cell), vec3f(0.9)), valid);
  s.normal = n;
  applyWeather(&s, abs_, 1000.0);
  let albedo = s.albedo;
  let sun = sunLight(abs_) * (max(dot(n, frame.sunDir), 0.0) * ltGroundSunVisibility(abs_, n));
  let e = sun + ambientLight(abs_, n);
  textureStore(staging, gid.xy, vec4f(albedo * e / PI, h - LT_HEIGHT_ZERO));
}
#endif

#if GATHER
const DIRS = 16;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= job.columns || gid.y >= job.rows) { return; }
  let cell = frame.levels[job.level].size / f32(job.size);
  let p = frame.levels[job.level].origin + (vec2f(gid.xy + vec2u(job.x0, job.y0)) + 0.5) * cell;
  let h0 = farHeight(p, cell) + 0.1 * cell;
  let n = farNormal(p, cell);
  let near = ltGround(p, cell).rgb;

  var color = vec3f(0.0); var colorW = 1e-4;       // seen by the ground itself
  var m0 = 1e-4; var m1 = vec3f(0.0);              // brightness and its centroid
  var w0 = 1e-4; var w1 = vec3f(0.0);              // the same for evenly lit surroundings
  for (var d = 0; d < DIRS; d++) {
    let phi = (f32(d) + 0.5) * (2.0 * PI / f32(DIRS));
    let dir = vec2f(cos(phi), sin(phi));
    var low = -0.5 * PI;
    var sinLow = -1.0;
    var best = -1e9;
    var t = 0.75 * cell;
    for (var s = 0; s < 19; s++) {
      let q = p + dir * t;
      let foot = max(t * 0.28, cell * 0.5);
      let rise = (farHeight(q, foot) - h0) / t - t * CURVE;
      if (rise > best) {
        best = rise;
        let e = atan(rise);
        let sinE = sin(e);
        let mid = 0.5 * (low + e);
        let w = vec3f(dir.x * cos(mid), sin(mid), dir.y * cos(mid));
        let solid = sinE - sinLow;
        var c = near;
        if (s > 0) { c = ltGround(q, foot).rgb; }
        let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
        let facing = solid * (max(dot(w, n), 0.0) + 0.08);
        color += c * facing; colorW += facing;
        m0 += lum * solid; m1 += lum * solid * w;
        w0 += solid; w1 += solid * w;
        low = e; sinLow = sinE;
      }
      t *= 1.45;
    }
  }
  textureStore(staging, gid.xy, vec4f(color / colorW, 0.0));
  textureStore(staging, gid.xy + vec2u(job.columns, 0u), vec4f(m1 / m0 - w1 / w0, 0.0));
}
#endif
#endif
