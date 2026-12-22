#include "shaders/frame.wgsl"

// Smooth ground from the height rasters. Uniform cubic B-spline: no facets, continuous curvature and, unlike interpolating
// cubics, no overshoot, which matters where neighbouring samples differ by a hundred metres. Needs only bind group 0.

fn bsplineW(f: f32) -> vec4f {
  let g = 1.0 - f;
  return vec4f(g * g * g, (3.0 * f - 6.0) * f * f + 4.0, (3.0 * g - 6.0) * g * g + 4.0, f * f * f) / 6.0;
}
fn bsplineD(f: f32) -> vec4f {
  let g = 1.0 - f;
  return vec4f(-g * g, (3.0 * f - 4.0) * f, (4.0 - 3.0 * g) * g, f * f) * 0.5;
}

fn levelUvOf(l: u32, p: vec2f) -> vec2f { return (p - frame.levels[l].origin) * frame.levels[l].invSize; }

/** Mip of raster `l` that suits a mesh or footprint of `s` metres. One mip finer than the spacing keeps ridges sharp. */
fn rasterMip(l: u32, s: f32, mips: u32) -> i32 {
  return clamp(i32(floor(log2(max(s, 1e-3) / frame.levels[l].cell) - 0.99)), 0, i32(mips) - 1);
}

/** Elevation in metres and its slope along x and z from raster `l`, filtered for `s` metres. */
fn splineTexture(t: texture_2d<f32>, l: u32, p: vec2f, s: f32) -> vec3f {
  let level = rasterMip(l, s, textureNumLevels(t));
  let dim = vec2i(textureDimensions(t, level));
  let st = levelUvOf(l, p) * vec2f(dim) - 0.5;
  let base = floor(st);
  let f = st - base;
  let wx = bsplineW(f.x); let wy = bsplineW(f.y);
  let dx = bsplineD(f.x); let dy = bsplineD(f.y);
  let o = vec2i(base) - 1;
  let top = dim - 1;
  var h = 0.0; var hx = 0.0; var hy = 0.0;
  for (var j = 0; j < 4; j++) {
    let y = clamp(o.y + j, 0, top.y);
    let row = vec4f(
      textureLoad(t, vec2i(clamp(o.x, 0, top.x), y), level).r, textureLoad(t, vec2i(clamp(o.x + 1, 0, top.x), y), level).r,
      textureLoad(t, vec2i(clamp(o.x + 2, 0, top.x), y), level).r, textureLoad(t, vec2i(clamp(o.x + 3, 0, top.x), y), level).r);
    let a = dot(row, wx);
    h += a * wy[j];
    hx += dot(row, dx) * wy[j];
    hy += a * dy[j];
  }
  let range = frame.levels[l].hRange;
  let perMetre = vec2f(dim) * frame.levels[l].invSize * range;
  return vec3f(frame.levels[l].hMin + h * range, hx * perMetre.x, hy * perMetre.y);
}

/** 0 at the edge of a level, 1 further inside than `margin` metres. Levels that are not loaded give 0. */
fn levelWeight(l: u32, p: vec2f, margin: f32) -> f32 {
  let q = p - frame.levels[l].origin;
  let r = vec2f(frame.levels[l].size) - q;
  let d = min(min(q.x, q.y), min(r.x, r.y)) - 2.0 * frame.levels[l].cell;
  return smoothstep(0.0, margin, d) * frame.levels[l].valid;
}
const LEVEL_MARGIN = vec4f(96.0, 192.0, 1500.0, 1.0);

/** Elevation and slope of the smooth raster, blended across the borders of the nested levels. `s`: filter size, 0 = finest. */
fn groundAt(p: vec2f, s: f32) -> vec3f {
  var r = vec3f(0.0);
  let far = frame.levels[3].valid > 0.5;
  let w0 = levelWeight(0u, p, LEVEL_MARGIN.x);
  if (w0 < 1.0) {
    var w1 = levelWeight(1u, p, LEVEL_MARGIN.y);
    if (!far) { w1 = 1.0; }
    if (w1 < 1.0) {
      let w2 = levelWeight(2u, p, LEVEL_MARGIN.z);
      if (w2 < 1.0) { r = splineTexture(heightL3, 3u, p, s); }
      if (w2 > 0.0) { r = mix(r, splineTexture(heightL2, 2u, p, s), w2); }
    }
    if (w1 > 0.0) { r = mix(r, splineTexture(heightL1, 1u, p, s), w1); }
  }
  if (w0 > 0.0) { r = mix(r, splineTexture(heightL0, 0u, p, s), w0); }
  return r;
}
