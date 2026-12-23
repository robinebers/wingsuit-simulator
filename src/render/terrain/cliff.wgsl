#include "render/terrain/resources.wgsl"

// Valley walls measured with a laser from the air, as a signed distance in metres (docs/assets/cliffs.md): bricks of 4 m with a
// sample every metre, only near the surface. A hash table finds the brick. Where there is none, the height raster is right about
// inside and outside.

fn cliffKey(c: vec3i) -> u32 { return u32(c.x + 1152) | (u32(c.z + 1024) << 11u) | (u32(c.y) << 22u); }

/** x distance, positive in the air, reliable within 2 m of the surface. y 1 when there is a brick at p. */
fn cliffDistance(p: vec3f) -> vec2f {
  let c = vec3i(floor(p * 0.25));
  let key = cliffKey(c);
  let size = textureDimensions(cliffTable);
  let slots = size.x * size.y;
  var h = key * 2654435769u;
  h = (h ^ (h >> 15u)) & (slots - 1u);
  for (var i = 0u; i < 24u; i++) {
    let e = textureLoad(cliffTable, vec2u(h % size.x, h / size.x), 0).rg;
    if (e.r < 0.0) { break; }
    let rest = u32(e.g);
    if (u32(e.r) == (key & 0xffffffu) && (rest >> 16u) == (key >> 24u)) {
      let index = rest & 0xffffu;
      let atlas = textureDimensions(cliffBricks);
      let n = atlas.x / 5u;
      let brick = vec3u(index % n, (index / n) % n, index / (n * n));
      let at = (vec3f(brick * 5u) + (p - vec3f(c) * 4.0) + 0.5) / vec3f(atlas);
      return vec2f(textureSampleLevel(cliffBricks, sLinearClamp, at, 0.0).r * 3.0, 1.0);
    }
    h = (h + 1u) & (slots - 1u);
  }
  return vec2f(0.0);
}

/** 0 height raster .. 1 laser field, smooth in the overlap. p is abs (x, z). */
fn cliffShare(p: vec2f) -> f32 {
  let uv = (p - frame.levels[0].origin) * frame.levels[0].invSize;
  if (textureDimensions(cliffMask).x < 8u || any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 0.0; }
  return textureSampleLevel(cliffMask, sLinearClamp, uv, 0.0).r;
}
