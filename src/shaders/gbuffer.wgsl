#include "shaders/frame.wgsl"

// G-buffer. Render targets, in order:
//   0 albedo   rgba8unorm-srgb  rgb linear albedo, a = small-scale occlusion (1 = open)
//   1 normal   rg16snorm        octahedral world normal
//   2 material rgba8unorm       r = perceptual roughness, g = shading model id, b = translucency, a = custom
//   3 velocity rg16float        motionVector() in UV units
//   depth32float, reverse-Z, cleared to 0

const SHADE_DEFAULT = 0u;   // dielectric. custom = F0 scale, 0.5 means F0 0.04
const SHADE_SNOW = 1u;      // translucency = subsurface strength, custom = sparkle
const SHADE_FOLIAGE = 2u;   // two-sided, translucency = light passing through
const SHADE_CLOTH = 3u;     // suit and parachute fabric. translucency = thinness, custom = sheen
const SHADE_WATER = 4u;     // smooth, reflective, albedo = scattering colour
const SHADE_ICE = 5u;
const SHADE_METAL = 6u;     // albedo is F0
const SHADE_GLASS = 7u;     // visor, windows: dark, strong reflection
const SHADE_EMISSIVE = 8u;  // custom * 8 kcd/m2 * albedo on top of normal shading
const SHADE_CANOPY = 9u;    // tree crowns. custom = share of direct sun (0..1) already solved by the trees, the normal is only for sky light, snow and wetness
const SHADE_TERRAIN = 16u;  // from here on: ground that render/terrain/terrain.wgsl still has to give its material, never seen by lighting

struct GBuffer {
  @location(0) albedo: vec4f,
  @location(1) normal: vec2f,
  @location(2) material: vec4f,
  @location(3) velocity: vec2f,
}

struct Surface {
  albedo: vec3f,
  normal: vec3f,
  roughness: f32,
  occlusion: f32,
  shade: u32,
  translucency: f32,
  custom: f32,
  velocity: vec2f,
}

fn defaultSurface() -> Surface {
  return Surface(vec3f(0.5), vec3f(0.0, 1.0, 0.0), 0.8, 1.0, SHADE_DEFAULT, 0.0, 0.5, vec2f(0.0));
}

fn octEncode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let s = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select((1.0 - abs(p.yx)) * s, p, n.z >= 0.0);
}
fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn packGBuffer(s: Surface) -> GBuffer {
  var g: GBuffer;
  g.albedo = vec4f(s.albedo, s.occlusion);
  g.normal = octEncode(normalize(s.normal));
  g.material = vec4f(s.roughness, f32(s.shade) / 255.0, s.translucency, s.custom);
  g.velocity = s.velocity;
  return g;
}

/** The id is stored exactly on a unorm8 step; rounding here makes the round trip safe. */
fn shadeId(material: vec4f) -> u32 { return u32(material.g * 255.0 + 0.5); }
