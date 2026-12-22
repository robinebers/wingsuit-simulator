#if FIELD
#include "render/terrain/field.wgsl"
#else
#include "render/terrain/surface.wgsl"
#endif
// Height of the visible ground under both shoes (heel and ball), read back a few frames later for the leg IK.
@group(1) @binding(0) var<uniform> points: array<vec4f, 4>;   // abs x, z
@group(1) @binding(1) var<storage, read_write> height: array<f32, 4>;

#if FIELD
/** Steep rock is displaced away from the survey surface: walk down the column until the terrain's own solid begins. */
fn visibleGround(p: vec2f) -> f32 {
  let c = columnAt(p);
  if (c.rock < 0.004) { return c.h; }
  let top = c.h + ROCK_HIGHEST / c.k;
  let step = (ROCK_HIGHEST - ROCK_DEEPEST) / c.k / 88.0;
  for (var i = 1; i <= 88; i++) {
    let y = top - step * f32(i);
    if (fieldInColumn(vec3f(p.x, y, p.y), c) < 0.0) {
      var a = y + step;
      var b = y;
      for (var k = 0; k < 5; k++) {
        let m = 0.5 * (a + b);
        if (fieldInColumn(vec3f(p.x, m, p.y), c) < 0.0) { b = m; } else { a = m; }
      }
      return 0.5 * (a + b);
    }
  }
  return c.h;
}
#else
fn visibleGround(p: vec2f) -> f32 { return surfaceHeight(p); }
#endif

@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3u) { height[id.x] = visibleGround(points[id.x].xy); }
