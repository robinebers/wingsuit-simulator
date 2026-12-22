#include "render/terrain/surface.wgsl"
#include "shaders/noise.wgsl"

// What grows and what lies at a spot, from the surface classes, the aerial photo and the shape of the terrain.

const ROCK = 0u; const SCREE = 1u; const SNOW = 2u; const ICE = 3u; const GRASS = 4u; const FOREST = 5u;
const DIRT = 6u; const PAVED = 7u; const WATER = 8u; const BUILDING = 9u; const RIVER = 10u;

alias ClassMix = array<f32, 11>;

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

/** 0 grey or brown stone .. 1 clearly vegetation. */
fn greenness(c: vec3f) -> f32 { return smoothstep(0.05, 0.24, (c.g - 0.5 * (c.r + c.b)) / max(c.g, 1e-3)); }

/** Class from photo, slope and height, for places without a class raster. */
fn guessClass(p: vec2f) -> u32 {
  let c = groundColor(p, 1.5);
  let h = groundHeight(p);
  let ny = groundNormal(p, 4.0).y;
  let l = luma(c);
  let green = greenness(c);
  if (h > 2300.0 && l > 0.36 && c.b > c.r * 0.86) { return SNOW; }
  if (green > 0.4) { return select(GRASS, FOREST, l < 0.045 && h < 2050.0); }
  if (ny < 0.68) { return ROCK; }
  if (h < 1200.0 && ny > 0.965) { return select(DIRT, PAVED, l < 0.2); }
  return SCREE;
}

fn classOf(l: u32, q: vec2i) -> u32 {
  switch (l) {
    case 0u: { return textureLoad(surfL0, clamp(q, vec2i(0), vec2i(textureDimensions(surfL0)) - 1), 0).r; }
    case 1u: { return textureLoad(surfL1, clamp(q, vec2i(0), vec2i(textureDimensions(surfL1)) - 1), 0).r; }
    default: { return textureLoad(surfL2, clamp(q, vec2i(0), vec2i(textureDimensions(surfL2)) - 1), 0).r; }
  }
}
fn classSamples(l: u32) -> f32 {
  switch (l) {
    case 0u: { return f32(textureDimensions(surfL0).x); }
    case 1u: { return f32(textureDimensions(surfL1).x); }
    default: { return f32(textureDimensions(surfL2).x); }
  }
}

/** Finest class level that covers p, or 3 when there is none. */
fn classLevel(p: vec2f) -> u32 {
  for (var l = 0u; l < 3u; l++) { if (insideLevel(l, p) && classSamples(l) > 1.0) { return l; } }
  return 3u;
}

fn classAt(p: vec2f) -> u32 {
  let l = classLevel(p);
  if (l == 3u) { return guessClass(p); }
  return classOf(l, vec2i(floor(levelUv(l, p) * classSamples(l))));
}

/** Share of every class around p, bilinear, so that borders are soft. */
fn classMix(p: vec2f) -> ClassMix {
  var w: ClassMix;
  let l = classLevel(p);
  if (l == 3u) { w[guessClass(p)] = 1.0; return w; }
  let t = levelUv(l, p) * classSamples(l) - 0.5;
  let i = vec2i(floor(t)); let f = fract(t);
  w[min(classOf(l, i), 10u)] += (1.0 - f.x) * (1.0 - f.y);
  w[min(classOf(l, i + vec2i(1, 0)), 10u)] += f.x * (1.0 - f.y);
  w[min(classOf(l, i + vec2i(0, 1)), 10u)] += (1.0 - f.x) * f.y;
  w[min(classOf(l, i + vec2i(1, 1)), 10u)] += f.x * f.y;
  return w;
}

/** Share of `a` or `b` among eight spots on a circle. */
fn ring(p: vec2f, r: f32, a: u32, b: u32) -> f32 {
  var s = 0.0;
  for (var i = 0; i < 8; i++) {
    let t = f32(i) * 0.785398 + 0.3;
    let c = classAt(p + vec2f(cos(t), sin(t)) * r);
    if (c == a || c == b) { s += 0.125; }
  }
  return s;
}
