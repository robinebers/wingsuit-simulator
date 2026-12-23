// What fast air leaves behind when a person flies: a ribbon from each wingtip and streaks that rush past. See wake.ts.
#include "shaders/light.wgsl"

const POINTS = 48u;
struct Wake {
  tips: array<vec4f, 96>,   // rel and strength, youngest first, left wing then right
  box: vec3f,               // camera position modulo BOX
  streaks: f32,
  heat: f32,                // 0 white .. 1 glowing
  _p0: f32, _p1: f32, _p2: f32,
  jet: vec3f,               // rel, the nozzles
  burn: f32,
  blast: vec3f,             // the way the flame points
  _p3: f32,
}
@group(2) @binding(0) var<uniform> wake: Wake;

const BOX = 46.0;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) across: f32,
  @location(1) color: vec4f,
  @location(2) round: f32,
  @location(3) thin: f32,   // 0 covers what is behind it, 1 only adds light
}

fn corner(k: u32) -> vec2f {
  let q = k % 6u;
  return vec2f(select(0.0, 1.0, q == 1u || q == 2u || q == 4u), select(-1.0, 1.0, q == 2u || q == 4u || q == 5u));
}
fn lit() -> vec3f {
  return (ambientLight(frame.camPos, vec3f(0.0, 1.0, 0.0)) + 0.4 * sunLight(frame.camPos)) / PI;
}
fn tint() -> vec3f { return mix(vec3f(1.0), vec3f(2.0, 0.85, 0.2), wake.heat); }

@vertex fn ribbon(@builtin(vertex_index) k: u32, @builtin(instance_index) wing: u32) -> VOut {
  let c = corner(k);
  let i = min(k / 6u + u32(c.x), POINTS - 1u);
  let o = wing * POINTS;
  let p = wake.tips[o + i];
  let along = wake.tips[o + select(i - 1u, 0u, i == 0u)].xyz - wake.tips[o + min(i + 1u, POINTS - 1u)].xyz;
  let t = f32(i) / f32(POINTS - 1u);
  let d = length(p.xyz);
  let w = max(mix(0.014, 0.045, sqrt(t)), 0.8 * d * frame.pixelAngle);
  let rel = p.xyz + normalize(cross(along + vec3f(1e-5, 2e-5, 1e-5), p.xyz)) * (c.y * w);
  var v: VOut;
  v.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  v.across = c.y;
  v.color = vec4f(lit() * tint(), p.w * pow(1.0 - t, 1.4) * smoothstep(0.7, 2.4, d));
  return v;
}

@vertex fn streak(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> VOut {
  let c = corner(k);
  let n = f32(i) + 1.0;
  let home = fract(n * vec3f(0.8191725, 0.6710436, 0.5497005)) * BOX;
  let at = home - wake.box;
  let p = at - floor(at / BOX) * BOX - BOX * 0.5;
  let way = frame.pilotVel / max(length(frame.pilotVel), 1.0);
  let off = p - frame.pilotRel;
  // The middle, where the pilot looks, stays clear.
  let wide = length(off - way * dot(off, way));
  let d = length(p);
  let rel = p + frame.pilotVel * (0.024 * c.x);
  let w = max(0.007, 0.7 * d * frame.pixelAngle);
  var v: VOut;
  v.pos = frame.viewProj * vec4f(curve(rel + normalize(cross(way + vec3f(1e-5), rel)) * (c.y * w)), 1.0);
  v.across = c.y;
  v.color = vec4f(lit() * tint(), 0.42 * wake.streaks * smoothstep(3.0, 9.0, wide) * smoothstep(1.5, 5.0, d) * (1.0 - smoothstep(0.32, 0.5, d / BOX)) * c.x);
  return v;
}

/** Two flames along the legs, then a round glow for whoever looks into the nozzles from behind. */
@vertex fn flame(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> VOut {
  let c = corner(k);
  let flicker = 0.82 + 0.18 * sin(frame.time * 71.0 + f32(i) * 2.1) * sin(frame.time * 43.0);
  let side = normalize(cross(wake.blast, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4, 0.0, 0.0)) * select(-0.15, 0.15, (i & 1u) == 1u);
  var v: VOut;
  v.across = c.y;
  v.thin = 0.85;
  let sun = lit();
  if (i < 2u) {
    let base = wake.jet + side;
    let long = 1.9 * wake.burn * flicker;
    let rel = base + wake.blast * (long * c.x);
    v.pos = frame.viewProj * vec4f(rel + normalize(cross(wake.blast, rel) + vec3f(1e-5)) * (c.y * mix(0.075, 0.12, c.x)), 1.0);
    v.color = vec4f(sun * mix(vec3f(6.0, 4.6, 2.6), vec3f(4.5, 0.9, 0.05), sqrt(c.x)), wake.burn * (1.0 - c.x));
  } else {
    let r = 0.24 * wake.burn * flicker;
    let u = c.x * 2.0 - 1.0;
    v.pos = frame.viewProj * vec4f(wake.jet + side + wake.blast * 0.1 + (frame.camRight * u + frame.camUp * c.y) * r, 1.0);
    v.color = vec4f(sun * vec3f(5.0, 2.2, 0.5), wake.burn);
    v.round = u;
  }
  return v;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let edge = max(1.0 - in.across * in.across - in.round * in.round, 0.0);
  let a = clamp(in.color.a * edge * mix(1.0, edge * edge, in.thin), 0.0, 1.0);
  return vec4f(in.color.rgb * a, a * (1.0 - in.thin));
}
