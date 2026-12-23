// Rings to fly through: tubes of light that always face the camera, with a turning row of dashes inside the next one. See rings.ts.
#include "shaders/light.wgsl"

struct Ring {
  at: vec3f, r: f32,        // rel
  dir: vec3f, mark: f32,    // 0 ahead, 1 taken, 2 through the middle, 3 missed
  order: f32,               // 0 the next one, 1 the one after it ..
  since: f32,               // seconds since it was passed
  _p0: f32, _p1: f32,
}
@group(2) @binding(0) var<uniform> rings: array<Ring, 12>;
const SEGMENTS = 96u;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) across: f32,
  @location(1) around: f32,
  @location(2) @interpolate(flat) color: vec4f,
  @location(3) @interpolate(flat) inner: f32,
}

@vertex fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) id: u32) -> VOut {
  let ring = rings[id / 2u];
  let inner = f32(id & 1u);
  let next = ring.mark == 0.0 && ring.order < 0.5;
  let q = k % 6u;
  let step_ = k / 6u + select(0u, 1u, q == 1u || q == 2u || q == 4u);
  let side = select(-1.0, 1.0, q == 2u || q == 4u || q == 5u);
  let a = f32(step_ % SEGMENTS) / f32(SEGMENTS) * 2.0 * PI;
  let x = normalize(cross(ring.dir, vec3f(0.0, 1.0, 0.0)));
  let y = cross(x, ring.dir);
  let gone = select(0.0, clamp(ring.since / select(0.7, 1.3, ring.mark > 2.5), 0.0, 1.0), ring.mark > 0.0);
  let burst = select(0.0, 1.0 - pow(1.0 - gone, 3.0), ring.mark > 0.0 && ring.mark < 2.5);
  let beat = select(0.0, 0.035 * sin(frame.time * 9.0), next);
  let r = ring.r * mix(1.0 + beat, 0.42 + 2.0 * beat, inner) * (1.0 + burst * mix(0.9, 2.4, inner));
  let spoke = x * cos(a) + y * sin(a);
  let along = y * cos(a) - x * sin(a);
  let p = ring.at + spoke * r;
  let d = length(p);
  // Five times the tube, the rest is glow. Never thinner than what the eye finds from far away.
  let w = max(mix(0.42, 0.2, inner) * select(0.8, 1.0, next), 1.3 * d * frame.pixelAngle) * 5.0;
  var o: VOut;
  o.pos = frame.viewProj * vec4f(curve(p + normalize(cross(along, p)) * (side * w)), 1.0);
  o.across = side;
  o.around = f32(step_) / f32(SEGMENTS);
  o.inner = inner;
  var hue = vec3f(0.1, 0.95, 2.4);
  if (next) { hue = vec3f(3.3, 0.85, 0.03); }
  if (ring.mark == 1.0) { hue = vec3f(0.35, 2.6, 0.75); }
  if (ring.mark == 2.0) { hue = vec3f(3.4, 2.3, 0.35); }
  if (ring.mark == 3.0) { hue = vec3f(2.6, 0.12, 0.1); }
  let light = (ambientLight(frame.camPos, vec3f(0.0, 1.0, 0.0)) + 0.5 * sunLight(frame.camPos)) / PI;
  let shown = select(0.0, 1.0, inner < 0.5 || next || ring.mark == 2.0) * (1.0 - gone) * smoothstep(1.0, 5.0, d) * select(exp(-0.22 * ring.order), 1.0, ring.mark > 0.0);
  o.color = vec4f(hue * (0.4 * light + 0.6 * dot(light, vec3f(0.3, 0.5, 0.2))), shown);
  if (shown <= 0.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let x = abs(in.across) * 5.0;
  let tube = 1.0 - smoothstep(0.65, 1.15, x);
  var glow = 0.34 * exp(-0.85 * x) * (1.0 - smoothstep(3.6, 5.0, x));
  var on = in.color.a;
  if (in.inner > 0.5) { on *= smoothstep(0.42, 0.5, abs(fract(in.around * 12.0 + frame.time * 0.5) - 0.5) * 2.0); }
  let core = mix(in.color.rgb, vec3f(dot(in.color.rgb, vec3f(0.45))), 0.55 * (1.0 - smoothstep(0.0, 0.5, x)));
  return vec4f((core * tube * 1.5 + in.color.rgb * glow) * on, tube * on);
}
