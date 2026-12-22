// Condensation trails of two airliners far above everything: one still being drawn, one old and drifting apart. Pure light added
// to the sky, dimmed by whatever air and cloud lies in front.
#include "shaders/light.wgsl"
#include "shaders/noise.wgsl"

struct Trail {
  head: vec3f,      // rel, where the trail begins (the aircraft, or the young end of an old trail)
  length: f32,
  dir: vec3f,       // unit vector towards the older end
  age: f32,         // seconds since the young end was made
  strength: f32,
  seed: f32,
  speed: f32,       // m/s of the aircraft that drew it: turns distance into age
  _p: f32,
}
@group(2) @binding(0) var<uniform> trails: array<Trail, 2>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) uv: vec2f,                 // across -1..1, metres from the young end
  @location(2) @interpolate(flat) id: u32,
  @location(3) light: vec3f,              // sunlit ice as it arrives at the camera
}
const SEGMENTS = 48u;

fn halfWidth(age: f32) -> f32 { return 14.0 + 9.0 * pow(max(age, 0.0), 0.62); }

@vertex fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> VOut {
  let t = trails[i];
  let q = k % 6u;
  let far = q == 1u || q == 2u || q == 4u;
  let u = (f32(k / 6u) + select(0.0, 1.0, far)) / f32(SEGMENTS);
  let side = select(-1.0, 1.0, q == 2u || q == 4u || q == 5u);
  let along = t.length * u * u;                                     // finer near the aircraft
  var rel = t.head + t.dir * along;
  let w = halfWidth(t.age + along / t.speed) * 1.6;
  rel += normalize(cross(t.dir, normalize(rel))) * (side * w);
  var o: VOut;
  o.rel = rel;
  o.uv = vec2f(side * 1.6, along);
  o.id = i;
  // Beyond the curved horizon the plain projection is good enough; the curvature drop would only lower it by a few pixels.
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  let c = dot(normalize(rel), frame.sunDir);
  let g = 0.80;
  let phase = 0.72 * (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)) + 0.28 / (4.0 * PI);
  let through = clamp(applyAtmosphere(vec3f(100.0), rel) - applyAtmosphere(vec3f(0.0), rel), vec3f(0.0), vec3f(100.0)) * 0.01;
  o.light = frame.sunIlluminance * vec3f(0.95, 0.93, 0.90) * (0.03 + phase) * smoothstep(-0.05, 0.05, frame.sunDir.y) * through;
  if (t.strength <= 0.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let t = trails[in.id];
  let age = t.age + in.uv.y / t.speed;
  let w = halfWidth(age);
  // Two engine trails merge in the first seconds, later the wind pulls the whole thing into puffs and curtains.
  let split = exp(-age / 9.0);
  let x = in.uv.x;
  let twin = mix(exp(-x * x * 2.6), 0.5 * (exp(-pow((abs(x) - 0.5) * 4.0, 2.0)) * 2.0), split);
  let s = in.uv.y / 420.0 + t.seed * 97.0;
  let puff = 0.62 + 0.38 * vnoise2(vec2f(s * 1.3, x * 1.2 + t.seed * 9.0)) + 0.30 * vnoise2(vec2f(s * 3.7, x * 2.6)) * smoothstep(20.0, 160.0, age);
  let ends = smoothstep(0.0, 70.0, in.uv.y) * (1.0 - smoothstep(0.55, 1.0, in.uv.y / t.length));
  // The same ice spread over an ever wider band.
  let depth = 0.85 * twin * max(puff, 0.0) * ends * t.strength / (1.0 + pow(w / 110.0, 1.15));
  return vec4f(in.light * (1.0 - exp(-depth)), 0.0);
}
