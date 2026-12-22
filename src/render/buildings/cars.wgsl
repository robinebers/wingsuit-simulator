#if DEPTH
#include "shaders/shadowpass.wgsl"
#else
#include "render/buildings/data.wgsl"
#endif

// Cable car cabins with hanger and carriage. One mesh per type (cabins.ts), windows and doors are painted here.

struct In {
  @location(0) p: vec3f,          // metres, origin at the rope, -z forward
  @location(1) n: vec3f,
  @location(2) part: u32,         // 0 shell, 1 steel, 2 dark steel
  @location(3) uv: vec2f,         // shell: metres around the cabin from the middle of the front, 0..1 height
  @location(4) rel: vec4f,        // instance: position relative to the camera, yaw
  @location(5) prev: vec4f,       // the same last frame, relative to last frame's camera
  @location(6) look: vec4u,       // colour below, colour stripe, type, flags
  @location(7) swing: vec2f,
}
fn place(p: vec3f, yaw: f32, swing: vec2f) -> vec3f {
  // plumb line with a little swing, then heading
  var q = p; q.x += p.y * swing.x; q.z += p.y * swing.y;
  let c = cos(yaw); let s = sin(yaw);
  return vec3f(c * q.x - s * q.z, q.y, s * q.x + c * q.z);
}

#if DEPTH
@vertex fn vs(i: In) -> @builtin(position) vec4f { return cascade.viewProj * vec4f(place(i.p, i.rel.w, i.swing) + i.rel.xyz, 1.0); }
#else
struct Out {
  @builtin(position) clip: vec4f,
  @location(0) rel: vec3f,
  @location(1) prev: vec3f,
  @location(2) n: vec3f,
  @location(3) uv: vec2f,
  @location(4) @interpolate(flat) look: vec4u,
  @location(5) @interpolate(flat) part: u32,
}
@vertex fn vs(i: In) -> Out {
  var o: Out;
  o.rel = place(i.p, i.rel.w, i.swing) + i.rel.xyz;
  o.prev = place(i.p, i.prev.w, i.swing) + i.prev.xyz;
  o.n = place(i.n, i.rel.w, vec2f(0.0));
  o.uv = i.uv; o.look = i.look; o.part = i.part;
  o.clip = frame.viewProj * vec4f(curve(o.rel), 1.0);
  return o;
}
@fragment fn fs(i: Out) -> GBuffer {
  let fw = (abs(dpdx(i.uv)) + abs(dpdy(i.uv))) * exp2(frame.mipBias);
  var s = defaultSurface();
  s.normal = normalize(i.n);
  s.velocity = motionVector(i.rel, i.prev);
  if (i.part == 0u) {
    let big = i.look.z == 0u;
    let lo = select(0.2, 0.4, big); let hi = select(0.88, 0.84, big);
    let post = select(0.8, 1.15, big);
    let frameLine = stripes(i.uv.x / post + 0.5 * 0.055 / post, 0.055 / post, fw.x / post);
    let pane = pulse(i.uv.y, 0.5 * (lo + hi), 0.5 * (hi - lo), fw.y) * (1.0 - frameLine);
    let paint = linearColor(i.look.x); let stripe = linearColor(i.look.y);
    var c = mix(paint, stripe, pulse(i.uv.y, lo - 0.05, 0.022, fw.y));
    c = mix(c, vec3f(0.025), pulse(i.uv.y, 0.02, 0.03, fw.y));
    // door joints in the middle of the long sides
    c *= 1.0 - 0.6 * pulse(abs(i.uv.x), i.uv.x * 0.0 + f32(i.look.w) * 0.1, 0.008, fw.x);
    s.albedo = c; s.roughness = 0.28; s.custom = 0.6;
    if (pane > 0.5) { s.albedo = vec3f(0.02, 0.022, 0.025); s.roughness = 0.04; s.shade = SHADE_GLASS; s.custom = 0.5; }
    s.occlusion = mix(0.7, 1.0, smoothstep(0.0, 0.12, i.uv.y));
  } else {
    s.albedo = select(vec3f(0.3, 0.31, 0.32), vec3f(0.035), i.part == 2u);
    s.roughness = 0.45;
  }
  return packGBuffer(s);
}
#endif
