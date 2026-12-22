#include "render/trees/common.wgsl"
#include "shaders/gbuffer.wgsl"
#include "shaders/noise.wgsl"
// Light on tree crowns, fitted against path traced references (tools/blender/trees/fit_light.py).
//
// A crown is a cloud of small leaves turned every which way, so its brightness does not follow N.L. It is
//   albedo * sun / pi * leafPhase(angle between sun and viewer) * (how much sun gets through the crown to this point).
// The second factor comes from a cone of open sky stored per vertex and texel: its axis and the open share of the sphere.

/** Sun that reaches a point through its own crown. nl = dot(open direction, sun), open = open share of the sphere. */
fn crownSun(nl: f32, open: f32, phase: f32) -> f32 {
  let x = clamp((nl - (1.1 - 2.0 * open)) / 1.4 + 0.5, 0.0, 1.0);   // tools/blender/trees/fit_cone.py
  let t = x * x * (3.0 - 2.0 * x);
  // Seen from the sun one only sees lit leaves: the bright spot around the shadow of the viewer.
  let spot = saturate1((phase - 0.32) / 0.147);
  return mix(t, sqrt(t), spot * spot * 0.9);
}

/** Light that the neighbours leave at relative height t. shade: relative height at which they close. x sky, y sun. */
fn standLight(t: f32, shade: f32) -> vec2f {
  let k = saturate1(shade * 2.6);
  let depth = clamp(0.46 * frame.sunDir.y / max(length(frame.sunDir.xz), 0.05), 0.10, 0.9);
  return mix(vec2f(1.0), vec2f(0.05 + 0.95 * smoothstep(shade - 0.55, shade + 0.10, t), smoothstep(shade - depth, shade + 0.04, t)), k);
}

/** Sky light on a leaf cloud with this open share of the sphere, as occlusion for the irradiance on the open direction. */
fn crownSky(open: f32) -> f32 { return min(open, 0.45 + 0.1 * open); }

/** direct: share of the sun (own shadow, neighbours and leaf phase included). sky: see crownSky. */
fn packCrown(albedo: vec3f, open: vec3f, direct: f32, sky: f32, velocity: vec2f) -> GBuffer {
  var s = defaultSurface();
  s.albedo = albedo;
  s.normal = open;
  s.roughness = 0.85;
  s.occlusion = saturate1(sky);
  s.shade = SHADE_CANOPY;
  s.translucency = 0.0;
  s.custom = saturate1(direct);
  s.velocity = velocity;
  return packGBuffer(s);
}

fn velocityOf(cur: vec3f, old: vec3f) -> vec2f { return (cur.xy / cur.z - old.xy / old.z) * vec2f(0.5, -0.5); }

/** True where a fading tree leaves the pixel to its other level. fade: see cull.wgsl. */
fn dithered(px: vec2f, fade: u32) -> bool {
  let n = ign(floor(px), frame.index);
  let f = f32(fade & 127u) / 127.0;
  return select((n >= f), (n < f), (fade >= 128u));
}
