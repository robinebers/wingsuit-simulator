// What fast air leaves behind when a person flies: a ribbon from each wingtip and streaks that rush past. See wake.ts.
#include "shaders/light.wgsl"

const POINTS = 48u;
struct Wake {
  tips: array<vec4f, 96>,   // rel and strength, youngest first, left wing then right
  box: vec3f,               // camera position modulo BOX
  streaks: f32,
  heat: f32,                // 0 white .. 1 glowing
  _p0: f32, _p1: f32, _p2: f32,
  nozzle: array<vec4f, 2>,  // rel
  blast: vec3f,             // the way the flames point
  burn: f32,
  smoke: array<vec4f, 12>,  // per point of the ribbons how hard the jet burned there
}
@group(2) @binding(0) var<uniform> wake: Wake;

const BOX = 46.0;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) across: f32,
  @location(1) color: vec4f,
  @location(2) round: f32,
  @location(3) thin: f32,   // 0 covers what is behind it, 1 only adds light
  @location(4) along: f32,
  @location(5) @interpolate(flat) diamonds: f32,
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

/** Per nozzle a hot blue core with its shock diamonds, a longer orange afterburner around it, and a small glow for whoever looks into it. */
@vertex fn flame(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> VOut {
  let c = corner(k);
  let base = wake.nozzle[i & 1u].xyz;
  let flicker = 0.88 + 0.12 * sin(frame.time * 83.0 + f32(i) * 2.1) * sin(frame.time * 57.0 + f32(i));
  let what = i / 2u;
  let burn = wake.burn;
  var v: VOut;
  v.across = c.y;
  v.thin = 0.9;
  let sun = lit();
  if (what < 2u) {
    let long = select(1.7, 0.95, what == 0u) * burn * flicker;
    let rel = base + wake.blast * (long * c.x);
    let wide = select(mix(0.07, 0.1, c.x), mix(0.05, 0.022, c.x), what == 0u);
    v.pos = frame.viewProj * vec4f(rel + normalize(cross(wake.blast, rel) + vec3f(1e-5)) * (c.y * wide), 1.0);
    v.along = c.x;
    v.diamonds = select(0.0, 1.0, what == 0u);
    v.color = select(vec4f(sun * vec3f(3.4, 0.95, 0.12), 0.75 * burn), vec4f(sun * vec3f(2.2, 3.0, 5.5), burn), what == 0u);
  } else {
    let r = 0.13 * burn * flicker;
    let u = c.x * 2.0 - 1.0;
    v.pos = frame.viewProj * vec4f(base + wake.blast * 0.05 + (frame.camRight * u + frame.camUp * c.y) * r, 1.0);
    v.color = vec4f(sun * vec3f(4.0, 2.2, 0.9), burn);
    v.round = u;
  }
  return v;
}

/** What the turbines leave in the air: thin grey vapour that spreads. Follows the ribbons, whose points sit left and right of it. */
@vertex fn vapour(@builtin(vertex_index) k: u32, @builtin(instance_index) wing: u32) -> VOut {
  let c = corner(k);
  let i = min(k / 6u + u32(c.x), POINTS - 1u);
  let mid = mix(wake.tips[i].xyz, wake.tips[POINTS + i].xyz, select(0.36, 0.64, wing == 1u));
  let j = min(i + 1u, POINTS - 1u);
  let h = select(i - 1u, 0u, i == 0u);
  let along = wake.tips[h].xyz - wake.tips[j].xyz;
  let t = f32(i) / f32(POINTS - 1u);
  let d = length(mid);
  let rel = mid + normalize(cross(along + vec3f(1e-5, 2e-5, 1e-5), mid)) * (c.y * mix(0.05, 0.75, sqrt(t)));
  var v: VOut;
  v.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  v.across = c.y;
  v.color = vec4f(lit() * 0.85, 0.3 * wake.smoke[i / 4u][i & 3u] * smoothstep(0.0, 0.05, t) * (1.0 - t) * smoothstep(1.5, 5.0, d));
  return v;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let edge = max(1.0 - in.across * in.across - in.round * in.round, 0.0);
  // Bright knots where the shock waves of the jet cross, weaker with every one.
  let knots = mix(1.0, 0.35 + 1.5 * pow(0.5 + 0.5 * cos(in.along * 2.0 * PI * 5.0), 4.0), in.diamonds);
  let a = clamp(in.color.a * edge * mix(1.0, edge * edge, in.thin) * (1.0 - in.along) * knots, 0.0, 1.0);
  return vec4f(in.color.rgb * a, a * (1.0 - in.thin));
}
