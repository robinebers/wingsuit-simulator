// Two small fields that bend everything that grows: `wind` samples the shared gusts on a 2 m grid and adds the wash of a low
// pass, `press` remembers where somebody stood or slid.
#include "shaders/weather.wgsl"
#include "render/ground/common.wgsl"

@group(3) @binding(0) var outWind: texture_storage_2d<rgba16float, write>;

/** How far the shared gust field (shaders/weather.wgsl) bends soft plants: 0 calm .. 1 flat. Grass stands in the slow air near the ground. */
fn bend(p: vec3f, time: f32) -> vec2f {
  let v = windAt(p, time).xz;
  let s = length(v);
  return v / max(s, 0.01) * (s * s / (s * s + 70.0) + 0.02);
}

/** The pressure wave a wingsuit drags over the meadow when it passes a few metres above it. */
fn wash(p: vec3f, strength: f32) -> vec2f {
  if (strength <= 0.0) { return vec2f(0.0); }
  let v = ground.wash.xy;
  let r = p.xz - ground.pilot.xz;
  let behind = -dot(r, v);
  let side = dot(r, vec2f(-v.y, v.x));
  let w = 2.2 + max(behind, 0.0) * 0.07;
  let k = strength * exp(-(side * side) / (w * w)) * smoothstep(-3.0, 1.0, behind) * exp(-max(behind, 0.0) / 22.0);
  return (v * 0.7 + vec2f(-v.y, v.x) * sign(side) * min(abs(side), 1.0) * 0.8) * k;
}

@compute @workgroup_size(8, 8) fn windMain(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(floor(frame.camPos.xz / WIND_CELL)) - 64 + vec2i(id.xy);
  let p = (vec2f(c) + 0.5) * WIND_CELL;
  let rel = vec3f(p.x - frame.camPos.x, 0.0, p.y - frame.camPos.z);
  let at = vec3f(p.x, frame.camPos.y, p.y);
  let now = bend(at, frame.time) + wash(rel, ground.wash.z);
  let old = bend(at, frame.time - frame.dt) + wash(rel, ground.wash.w);
  textureStore(outWind, vec2u(c & vec2i(127)), vec4f(now, old));
}

@compute @workgroup_size(8, 8) fn pressMain(@builtin(global_invocation_id) id: vec3u) {
  let c = ground.pressOrigin.xy + vec2i(id.xy);
  let at = vec2u(c & vec2i(127));
  let p = (vec2f(c) + 0.5) * ground.pressCell;
  var s = textureLoad(pressOld, at, 0).xy;
  // Cells that just scrolled into the window hold somebody else's past.
  let o = c - ground.pressOrigin.zw;
  if (any(o < vec2i(0)) || any(o > vec2i(127))) { s = vec2f(0.0); }
  s *= exp(-frame.dt * 0.12); // grass takes many seconds to stand up again
  let r = p - frame.camPos.xz - ground.pilot.xz;
  let d = length(r);
  let k = ground.pilot.w * (1.0 - smoothstep(0.22, 0.62, d + 0.08 * vnoise2(p * 5.0)));
  if (k > length(s)) {
    let drift = frame.pilotVel.xz * 0.35;
    let away = r / max(d, 0.05) + drift;
    s = mix(s, away / max(length(away), 1e-3) * k, 1.0 - exp(-frame.dt * 14.0));
  }
  textureStore(outWind, at, vec4f(s, 0.0, 0.0));
}
