// The light of the gates: a glowing strip along the inside that shows from far away, and the confetti of a gate that was taken. The gates
// themselves are in props.wgsl.
#include "shaders/light.wgsl"

struct Ring {
  at: vec3f, r: f32,        // rel
  dir: vec3f, mark: f32,    // 0 ahead, 1 taken, 2 through the middle, 3 missed
  order: f32,               // 0 the next one, 1 the one after it ..
  since: f32,               // seconds since it was passed
  kind: f32,                // as in props.wgsl
  _p1: f32,
}
@group(2) @binding(0) var<uniform> rings: array<Ring, 12>;
const SEGMENTS = 96u;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) across: vec2f,
  @location(1) @interpolate(flat) color: vec4f,
  @location(2) @interpolate(flat) solid: f32,
}
fn lit() -> vec3f { return (ambientLight(frame.camPos, vec3f(0.0, 1.0, 0.0)) + 0.5 * sunLight(frame.camPos)) / PI; }
fn hue(kind: f32) -> vec3f {
  switch (u32(kind + 0.5)) {
    case 1u: { return vec3f(1.1, 2.6, 0.05); }
    case 2u: { return vec3f(3.2, 1.7, 0.1); }
    case 3u: { return vec3f(0.05, 1.1, 3.2); }
    case 4u: { return vec3f(2.4, 2.4, 2.4); }
    default: { return vec3f(3.3, 0.8, 0.03); }
  }
}

@vertex fn vs(@builtin(vertex_index) k: u32, @builtin(instance_index) id: u32) -> VOut {
  let ring = rings[id];
  let next = ring.mark == 0.0 && ring.order < 0.5;
  let q = k % 6u;
  let step_ = k / 6u + select(0u, 1u, q == 1u || q == 2u || q == 4u);
  let side = select(-1.0, 1.0, q == 2u || q == 4u || q == 5u);
  let a = f32(step_ % SEGMENTS) / f32(SEGMENTS) * 2.0 * PI;
  let x = normalize(cross(ring.dir, vec3f(0.0, 1.0, 0.0)));
  let y = cross(x, ring.dir);
  let taken = ring.mark == 1.0 || ring.mark == 2.0;
  let gone = select(0.0, clamp(ring.since / 0.8, 0.0, 1.0), ring.mark > 0.0);
  let spoke = x * cos(a) + y * sin(a);
  let along = y * cos(a) - x * sin(a);
  let p = ring.at + spoke * ring.r;
  let d = length(p);
  let beat = select(1.0, 1.0 + 0.25 * sin(frame.time * 9.0), next);
  let w = max(0.09, select(1.0, 1.9, next) * d * frame.pixelAngle) * 5.0;
  var o: VOut;
  o.pos = frame.viewProj * vec4f(curve(p + normalize(cross(along, p)) * (side * w)), 1.0);
  o.across = vec2f(side, 0.0);
  var c = hue(ring.kind);
  if (ring.mark == 3.0) { c = vec3f(2.6, 0.1, 0.08); }
  let light = lit();
  let shown = select(exp(-0.2 * ring.order) * 0.8, 1.0, next || ring.mark > 0.0) * beat * (1.0 - gone) * smoothstep(1.0, 5.0, d);
  o.color = vec4f(c * select(1.0, 2.0, taken) * (0.4 * light + 0.6 * dot(light, vec3f(0.3, 0.5, 0.2))), shown);
  return o;
}

fn hash3(n: f32) -> vec3f { return fract(sin(vec3f(n, n + 17.3, n + 41.7)) * vec3f(43758.5453, 22578.1459, 19642.3490)); }

/** Blown out of the hoop in the direction of flight, so the pilot is in the middle of it. */
@vertex fn confetti(@builtin(vertex_index) k: u32, @builtin(instance_index) id: u32) -> VOut {
  let ring = rings[id / 220u];
  let h = hash3(f32(id % 220u) + ring.r * 7.0 + ring.dir.x * 31.0);
  let g = hash3(f32(id % 220u) * 1.7 + 5.0);
  let t = ring.since;
  let x = normalize(cross(ring.dir, vec3f(0.0, 1.0, 0.0)));
  let y = cross(x, ring.dir);
  let a = h.x * 2.0 * PI;
  let spoke = x * cos(a) + y * sin(a);
  // Air stops paper quickly: speed fades with a time constant of 0.7 s, then it sinks and flutters.
  let run = 0.7 * (1.0 - exp(-t / 0.7));
  var p = ring.at + spoke * ring.r * 0.95 + (ring.dir * mix(70.0, 150.0, h.y) - spoke * mix(4.0, 26.0, h.z)) * run;
  p += vec3f(sin(t * 5.0 + g.x * 9.0) * 0.4, -1.6 * t, cos(t * 4.0 + g.y * 9.0) * 0.4);
  let q = k % 6u;
  let c = vec2f(select(-1.0, 1.0, q == 1u || q == 2u || q == 4u), select(-1.0, 1.0, q == 2u || q == 4u || q == 5u));
  let spin = t * mix(6.0, 16.0, g.z) + g.x * 6.0;
  let u = normalize(vec3f(cos(spin), sin(spin * 0.7), sin(spin)));
  let v = normalize(cross(u, normalize(h - 0.5 + vec3f(1e-3, 2e-3, 1e-3))));
  let d = length(p);
  let size = max(mix(0.05, 0.12, g.y), 0.8 * d * frame.pixelAngle);
  let shown = select(0.0, 1.0, ring.mark == 1.0 || ring.mark == 2.0) * smoothstep(0.0, 0.03, t) * (1.0 - smoothstep(1.5, 2.3, t)) * smoothstep(0.6, 1.6, d);
  var o: VOut;
  o.pos = frame.viewProj * vec4f(curve(p + u * c.x * size + v * c.y * size * 0.55), 1.0);
  o.across = vec2f(0.0);
  let palette = array<vec3f, 5>(hue(ring.kind) * 0.3, vec3f(0.9), vec3f(0.9, 0.5, 0.02), vec3f(0.85, 0.05, 0.15), vec3f(0.03, 0.3, 0.85));
  o.color = vec4f(palette[u32(g.z * 4.99)] * lit() * (0.5 + 0.9 * abs(dot(cross(u, v), frame.sunDir))), shown);
  o.solid = 1.0;
  if (shown <= 0.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  if (in.solid > 0.5) { return vec4f(in.color.rgb * in.color.a, in.color.a); }
  let x = abs(in.across.x) * 5.0;
  let tube = 1.0 - smoothstep(0.65, 1.15, x);
  let glow = 0.3 * exp(-0.85 * x) * (1.0 - smoothstep(3.6, 5.0, x));
  let on = min(in.color.a, 1.0);
  return vec4f((in.color.rgb * tube * 1.3 + in.color.rgb * glow) * on, tube * on);
}
