#include "shaders/world.wgsl"
#include "render/terrain/raster.wgsl"

// The ground as the terrain draws it, for everything that stands on it: trees, grass, stones, houses. p is abs (x, z). Needs only
// bind group 0. This is the smooth surface through the survey raster (physics collides with the same raster, joined by straight
// lines, a few centimetres apart). Steep bare rock is displaced on top of it by up to 0.5 m outwards and 3 m inwards and is not
// covered here, nothing should stand on it.
// 16 texture loads each. If you need both, call surfaceAt once.

/** Elevation in metres and its slope along x and z. */
fn surfaceAt(p: vec2f) -> vec3f { return groundAt(p, 0.0); }
fn surfaceHeight(p: vec2f) -> f32 { return groundAt(p, 0.0).x; }
fn surfaceNormal(p: vec2f) -> vec3f { let g = groundAt(p, 0.0); return normalize(vec3f(-g.y, 1.0, -g.z)); }
