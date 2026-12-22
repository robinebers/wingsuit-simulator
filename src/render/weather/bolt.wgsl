// The channel of a lightning strike: short straight pieces, each a ribbon that faces the camera.
#include "shaders/light.wgsl"

struct Bolt {
  origin: vec3f,     // foot of the strike relative to the camera
  flash: f32,        // frame.weather.lightning
  branches: f32,     // how much the side branches still glow
  _a: f32, _b: f32, _c: f32,
}
struct Piece { a: vec3f, wa: f32, b: vec3f, wb: f32 }  // relative to the foot. Strength, negative in side branches
@group(2) @binding(0) var<uniform> bolt: Bolt;
@group(2) @binding(1) var<storage, read> pieces: array<Piece>;

const CORE = 0.8;     // metres: the channel is a few centimetres wide, but so bright that the air around it glows
const PEAK = 12000.0;   // kcd/m2 across the core at the peak of a strong stroke

struct V {
  @builtin(position) pos: vec4f,
  @location(0) at: vec2f,                         // pixels: along, across
  @location(1) @interpolate(flat) shape: vec2f,   // length, half width of the core in pixels
  @location(2) light_: vec3f,
}

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> V {
  let p = pieces[n];
  var o: V;
  let relA = p.a + bolt.origin;
  let relB = p.b + bolt.origin;
  let a = frame.viewProj * vec4f(curve(relA), 1.0);
  let b = frame.viewProj * vec4f(curve(relB), 1.0);
  if (min(a.w, b.w) < 1.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); return o; }
  let half_ = 0.5 * frame.renderSize;
  let sa = a.xy / a.w * half_;
  let sb = b.xy / b.w * half_;
  let len = length(sb - sa);
  let dir = select(vec2f(0.0, 1.0), (sb - sa) / max(len, 1e-4), len > 1e-3);
  let side = vec2f(-dir.y, dir.x);
  let end = (i & 1u) == 1u;
  let c = select(a, b, end);
  let strength = select(p.wa, p.wb, end);
  let real = CORE * sqrt(abs(strength)) / (c.w * frame.pixelAngle);
  let core = max(real, 0.9);
  let pad = core * 5.0 + 1.0;
  let across = (f32(i >> 1u) * 2.0 - 1.0) * pad;
  let along = select(-pad, len + pad, end);
  let px = sa + dir * along + side * across;
  // Rain, haze and cloud in front swallow part of it.
  let rel = select(relA, relB, end);
  let clear = applyAtmosphere(vec3f(1.0), rel) - applyAtmosphere(vec3f(0.0), rel);
  let glow = bolt.flash * abs(strength) * select(1.0, bolt.branches, strength < 0.0);
  o.pos = vec4f(px / half_, c.z / c.w, 1.0);
  o.at = vec2f(along, across);
  o.shape = vec2f(len, core);
  // Thinner than a pixel: the same light spread over the pixel, but never so little that the line breaks up.
  o.light_ = PEAK * glow * max(real / core, 0.16) * max(clear, vec3f(0.0)) * vec3f(0.86, 0.92, 1.12);
  return o;
}

@fragment fn fs(in: V) -> @location(0) vec4f {
  let over = max(max(-in.at.x, in.at.x - in.shape.x), 0.0);
  let d = length(vec2f(over, in.at.y)) / in.shape.y;
  let core = exp(-d * d * 1.4);
  let halo = 0.035 / (1.0 + d * d);
  return vec4f(in.light_ * (core + halo * smoothstep(5.0, 2.0, d)), 0.0);
}
