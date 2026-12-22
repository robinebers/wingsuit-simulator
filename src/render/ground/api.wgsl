#include "shaders/frame.wgsl"
// For the terrain shader: how the ground looks where grass blades stand on it. Close to the camera the photo's colour belongs
// to the blades and the soil between them is dark; further out the photo already shows both.
//
//   let u = underGrass(rel, grassShare);  s.albedo *= u.rgb;  s.occlusion *= u.a;
//
// rel is the camera-relative position, grassShare the 0..1 share of grass in the surface.

/** Distance that counts for the look of grass: from above, the floor shows sooner than along the ground. */
fn grassDistance(rel: vec3f) -> f32 { let d = length(rel); return d + 1.4 * max(-rel.y, 0.0); }

fn underGrass(rel: vec3f, share: f32) -> vec4f {
  let k = share * (1.0 - smoothstep(4.0, 20.0, grassDistance(rel)));
  return mix(vec4f(1.0), vec4f(0.50, 0.38, 0.40, 0.35), k);
}
