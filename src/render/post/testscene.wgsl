#include "shaders/gbuffer.wgsl"

// Test objects for motion blur and temporal anti-aliasing, only with ?posttest=. See testscene.ts.

struct Box { centre: vec3f, group: f32, rotation: vec4f, half_: vec3f, _pad: f32, color: vec4f }
struct Groups { originRel: vec4f, prevOriginRel: vec4f, pilotRel: vec4f, prevPilotRel: vec4f, pilotQuat: vec4f, prevPilotQuat: vec4f }
@group(2) @binding(0) var<uniform> groups: Groups;
@group(2) @binding(1) var<storage, read> boxes: array<Box>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) prevRel: vec3f,
  @location(2) normal: vec3f,
  @location(3) @interpolate(flat) i: u32,
}
fn rotate(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VOut {
  let b = boxes[i];
  // Six faces of two triangles.
  let face = v / 6u;
  let k = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u)[v % 6u];
  let axis = face / 2u;
  let side = f32(face & 1u) * 2.0 - 1.0;
  var p = vec3f(0.0);
  var n = vec3f(0.0);
  p[axis] = side;
  n[axis] = side;
  p[(axis + 1u) % 3u] = f32(k & 1u) * 2.0 - 1.0;
  p[(axis + 2u) % 3u] = f32(k >> 1u) * 2.0 - 1.0;
  let local = b.centre + rotate(b.rotation, p * b.half_);
  let ln = rotate(b.rotation, n);
  var o: VOut;
  if (b.group > 0.5) {
    o.rel = groups.pilotRel.xyz + rotate(groups.pilotQuat, local);
    o.prevRel = groups.prevPilotRel.xyz + rotate(groups.prevPilotQuat, local);
    o.normal = rotate(groups.pilotQuat, ln);
  } else {
    o.rel = groups.originRel.xyz + local;
    o.prevRel = groups.prevOriginRel.xyz + local;
    o.normal = ln;
  }
  o.pos = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.i = i;
  return o;
}

@fragment fn fs(in: VOut) -> GBuffer {
  var s = defaultSurface();
  let b = boxes[in.i];
  s.albedo = b.color.rgb;
  s.normal = normalize(in.normal);
  s.roughness = 0.6;
  s.velocity = motionVector(in.rel, in.prevRel);
  return packGBuffer(s);
}
