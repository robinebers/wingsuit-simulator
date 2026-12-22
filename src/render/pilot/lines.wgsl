// Suspension lines, risers and bridle: camera-facing strips from CPU segments. Lines thinner than a pixel are drawn one pixel
// wide and dithered by their real coverage, which temporal AA turns into a smooth thin line.
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#include "shaders/noise.wgsl"
#endif
#include "render/pilot/common.wgsl"
struct Segment { a: vec3f, radius: f32, b: vec3f, color: u32, pa: vec3f, _p: f32, pb: vec3f, _q: f32 }
@group(2) @binding(0) var<uniform> root: PilotRoot;
@group(2) @binding(1) var<storage, read> segs: array<Segment>;

struct V2F {
  @builtin(position) clip: vec4f,
  @location(0) across: f32,
  @location(1) rel: vec3f,
  @location(2) prevRel: vec3f,
  @location(3) side: vec3f,
  @location(4) @interpolate(flat, either) color: u32,
  @location(5) cover: f32,
}
const CORNER = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(1.0, -1.0));

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V2F {
  let s = segs[k];
  let c = CORNER[i];
  let a = vec4f(s.a, 1.0) * root.now;
  let b = vec4f(s.b, 1.0) * root.now;
  let p = mix(a, b, c.x);
  var o: V2F;
#if SHADOW
  let e = normalize(cross(b - a, cascade.sunDir) + vec3f(1e-6));
  o.clip = cascade.viewProj * vec4f(p + e * c.y * max(s.radius, cascade.texel * 0.5), 1.0);
#else
  let e = normalize(cross(b - a, p) + vec3f(1e-6));
  let px = length(p) * frame.pixelAngle * 0.62;
  let r = max(s.radius, px);
  o.cover = s.radius / r * mix(1.0, smoothstep(1.5, 3.2, length(p)), root.cloth.z);
  o.rel = p + e * c.y * r;
  o.prevRel = mix(vec4f(s.pa, 1.0) * root.prev, vec4f(s.pb, 1.0) * root.prev, c.x) + e * c.y * r;
  o.clip = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.side = e;
  o.across = c.y;
  o.color = s.color;
#endif
  return o;
}
#if !SHADOW
@fragment fn fs(i: V2F) -> GBuffer {
  if (i.cover < 0.999 && ign(i.clip.xy, frame.index) > i.cover) { discard; }
  let v = normalize(-i.rel);
  var s = defaultSurface();
  s.normal = normalize(i.side * i.across * 0.9 + v * sqrt(max(1.0 - 0.81 * i.across * i.across, 0.05)));
  let c = unpack4x8unorm(i.color).rgb;
  s.albedo = c * c;
  s.roughness = 0.62;
  s.shade = SHADE_CLOTH;
  s.custom = 0.35;
  s.velocity = motionVector(i.rel, i.prevRel);
  return packGBuffer(s);
}
#endif
