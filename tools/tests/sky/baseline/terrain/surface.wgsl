#include "shaders/world.wgsl"
// The visible ground for everything that stands on it (trees, grass, rocks, buildings). p is abs (x, z).
// BASELINE: the bare raster. The terrain owner keeps the signatures and adds its displacement.
fn surfaceHeight(p: vec2f) -> f32 { return groundHeight(p); }
fn surfaceNormal(p: vec2f) -> vec3f { return groundNormal(p, 2.0); }
