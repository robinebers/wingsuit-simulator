#if FORWARD
#include "shaders/light.wgsl"
#include "shaders/brdf.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif
#include "shaders/noise.wgsl"

// Ropes and wires. Each segment is a strip that faces the camera and never gets thinner than about one pixel. Where the real
// rope covers more than a pixel it is opaque in the G-buffer (with motion vectors), where it covers less it is blended in the
// transparent pass with its true coverage. So it stays visible, keeps its weight and does not crawl.

@group(2) @binding(0) var<storage, read> origins: array<vec4f>;   // of each line, relative to the camera

struct In {
  @location(0) a: vec3f,
  @location(1) radius: f32,
  @location(2) b: vec3f,
  @location(3) info: u32,       // line, role << 16
}
struct Out {
  @builtin(position) clip: vec4f,
  @location(0) rel: vec3f,
  @location(1) side: f32,       // -1 .. 1 across the drawn width
  @location(2) along: f32,
  @location(3) cover: f32,      // rope width in pixels
  @location(4) @interpolate(flat) dir: vec3f,
  @location(5) @interpolate(flat) info: vec2f,   // radius, role
}

const MIN_WIDTH = 1.15;         // pixels

@vertex fn vs(i: In, @builtin(vertex_index) vi: u32) -> Out {
  let o = origins[i.info & 0xffffu].xyz;
  let t = f32(vi >> 1u); let s = f32(vi & 1u) * 2.0 - 1.0;
  let a = i.a + o; let b = i.b + o;
  let p = mix(a, b, t);
  let dir = normalize(b - a);
  let dist = length(p);
  let across = normalize(cross(dir, -p / dist) + vec3f(1e-6, 0.0, 0.0));
  let px = dist * frame.pixelAngle;
  let half = max(i.radius, 0.5 * MIN_WIDTH * px);
  var v: Out;
  v.rel = p + across * s * half + dir * (t * 2.0 - 1.0) * half * 0.5;
  v.side = s; v.along = t * distance(a, b);
  v.cover = 2.0 * i.radius / px;
  v.dir = dir; v.info = vec2f(i.radius, f32(i.info >> 16u));
  v.clip = frame.viewProj * vec4f(curve(v.rel), 1.0);
  return v;
}

struct Look { albedo: vec3f, rough: f32, n: vec3f }
fn look(v: Out) -> Look {
  let toCam = normalize(-v.rel);
  let across = normalize(cross(v.dir, toCam));
  let up = normalize(cross(across, v.dir));
  var n = across * v.side + up * sqrt(max(1.0 - v.side * v.side, 0.0));
  // wires laid around the core, only when they are bigger than a pixel
  let lay = (v.along + v.side * v.info.x * 1.6) / (v.info.x * 0.9);
  let see = saturate1(v.cover / 14.0 - 0.3);
  let wire = abs(fract(lay) - 0.5) * 2.0;
  n = normalize(n + v.dir * (wire - 0.5) * 0.5 * see);
  // greased steel for ropes, dull aluminium for power lines
  let steel = select(vec3f(0.085, 0.08, 0.075), vec3f(0.27, 0.275, 0.28), v.info.y > 2.5);
  return Look(steel * (1.0 - 0.45 * see * smoothstep(0.7, 1.0, wire)), 0.42, n);
}

#if FORWARD
@fragment fn fs(v: Out) -> @location(0) vec4f {
  // a little stronger than the true coverage: a pilot has to see them
  let alpha = pow(min(v.cover, 1.0), 0.82) * smoothstep(0.012, 0.05, v.cover);
  // the two passes swap over between 1 and 1.3 pixels
  if (v.cover > 1.15 || alpha < 0.012) { discard; }
  let l = look(v);
  let world = v.rel + frame.camPos;
  let view = normalize(-v.rel);
  let nl = max(dot(l.n, frame.sunDir), 0.0);
  let up = normalize(vec3f(0.0, 1.0, 0.0) - v.dir * v.dir.y);
  // the whole cross-section is inside one pixel: light a cylinder, not a point on it
  let cyl = sqrt(max(1.0 - pow(dot(v.dir, frame.sunDir), 2.0), 0.0)) * 0.42;
  let sun = sunLight(world) * terrainSunVisibility(world);
  var c = l.albedo * (sun * cyl + ambientLight(world, up)) / BRDF_PI;
  let h = normalize(view + frame.sunDir); let th = dot(h, v.dir);
  c += sun * 0.012 * pow(max(1.0 - th * th, 0.0), 40.0);
  return vec4f(applyAtmosphere(c, v.rel) * alpha, alpha);
}
#else
@fragment fn fs(v: Out) -> GBuffer {
  if (v.cover <= 1.15) { discard; }
  let l = look(v);
  var s = defaultSurface();
  s.albedo = l.albedo; s.normal = l.n; s.roughness = l.rough; s.occlusion = 1.0;
  s.velocity = staticMotion(v.rel);
  return packGBuffer(s);
}
#endif
