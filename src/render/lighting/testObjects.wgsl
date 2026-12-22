// Test shapes for the lighting, only drawn with ?lighttest (testObjects.ts).
struct Shape {
  rel: vec3f, yaw: f32,
  prevRel: vec3f, occlusion: f32,
  scale: vec3f, rough: f32,
  albedo: vec3f, shade: f32,
  translucency: f32, custom: f32, bumps: f32, pilot: f32,
  part: vec3f, _pad: f32,       // offset inside the pilot's own frame
}
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#include "shaders/noise.wgsl"
#endif
@group(2) @binding(0) var<storage, read> shapes: array<Shape>;

fn turn(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(c * p.x + s * p.z, p.y, c * p.z - s * p.x); }
fn turnQ(p: vec3f, q: vec4f) -> vec3f { let t = 2.0 * cross(q.xyz, p); return p + q.w * t + cross(q.xyz, t); }
fn place(s: Shape, p: vec3f) -> vec3f { if (s.pilot > 0.5) { return turnQ(p * s.scale + s.part, frame.pilotQuat); } return turn(p * s.scale, s.yaw); }
fn placeNormal(s: Shape, n: vec3f) -> vec3f { if (s.pilot > 0.5) { return turnQ(n / s.scale, frame.pilotQuat); } return turn(n / s.scale, s.yaw); }

#if SHADOW
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  let s = shapes[i];
  return cascade.viewProj * vec4f(s.rel + place(s, p), 1.0);
}
#else
struct VOut { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) prev: vec3f, @location(2) n: vec3f, @location(3) local: vec3f, @location(4) @interpolate(flat) id: u32 }
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) i: u32) -> VOut {
  let s = shapes[i];
  let q = place(s, p);
  let rel = s.rel + q;
  return VOut(frame.viewProj * vec4f(curve(rel), 1.0), rel, s.prevRel + q, placeNormal(s, n), p * s.scale, i);
}
@fragment fn fs(v: VOut) -> GBuffer {
  let s = shapes[v.id];
  var o = defaultSurface();
  o.albedo = s.albedo;
  o.normal = normalize(v.n);
  if (s.bumps > 0.0) {
    let k = 9.0;
    o.normal = normalize(o.normal + s.bumps * vec3f(vnoise3(v.local * k), vnoise3(v.local * k + 31.0), vnoise3(v.local * k + 77.0)));
  }
  o.roughness = s.rough;
  o.occlusion = s.occlusion;
  o.shade = u32(s.shade);
  o.translucency = s.translucency;
  o.custom = s.custom;
  o.velocity = motionVector(v.rel, v.prev);
  return packGBuffer(o);
}
#endif
