#include "shaders/weather.wgsl"

// Alpine lakes: clear to milky green water, smooth in calm air, ruffled where gusts touch it. Lighting adds the reflections.

struct WaterU {
  time: f32, dt: f32, shutter: f32, swell: f32,
  turbid: f32, falls: u32, comets: u32, grounded: f32,
}
@group(2) @binding(0) var<uniform> water: WaterU;

struct LakeIn { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) @interpolate(flat) size: f32 }

@vertex fn vsLake(@location(0) v: vec4f) -> LakeIn {
  // Over the noise of the survey, and with distance further towards the camera, because the terrain gets coarser there.
  var rel = v.xyz - frame.camPos + vec3f(0.0, 0.10, 0.0);
  rel.y += min(length(rel) * 0.0012, 3.0);
  return LakeIn(frame.viewProj * vec4f(curve(rel), 1.0), rel, v.w);
}

/** Slope of wind waves with crests across the wind. */
fn ripples(p: vec2f, dir: vec2f, t: f32, foot: f32) -> vec2f {
  var g = vec2f(0.0);
  var len = 2.6;
  var amp = 0.5;
  var d = dir;
  for (var i = 0; i < 6; i++) {
    let k = 6.2831853 / len;
    let x = dot(p, d) * k - sqrt(9.81 * k) * t + 2.2 * vnoise2(p / (len * 3.1) + f32(i) * 5.3);
    g += d * (cos(x) * amp * (1.0 - smoothstep(0.15, 0.6, foot / len)));
    len *= 0.58;
    amp *= 0.86;
    let c = cos(1.9 + f32(i)); let s = sin(1.9 + f32(i));
    d = normalize(dir + 0.7 * vec2f(c, s));
  }
  return g;
}

@fragment fn fsLake(in: LakeIn) -> GBuffer {
  let abs_ = in.rel + frame.camPos;
  let foot = length(in.rel) * frame.pixelAngle;
  let wind = windAt(abs_ + vec3f(0.0, 2.0, 0.0), frame.time);
  let speed = length(wind.xz);
  // Cat's paws: gusts darken and roughen the surface in moving patches. Small lakes hardly build up waves.
  let rough = clamp(speed / 9.0, 0.0, 1.0) * clamp(in.size / 90.0, 0.35, 1.0);
  let g = ripples(abs_.xz, normalize(wind.xz + vec2f(1e-3, 0.0)), water.time, foot) * 0.11 * rough;
  var s = defaultSurface();
  let deep = mix(vec3f(0.018, 0.060, 0.058), vec3f(0.110, 0.200, 0.180), 0.35 + 0.35 * vnoise2(abs_.xz / 70.0));
  s.albedo = mix(deep, vec3f(0.17, 0.135, 0.09), water.turbid * 0.6);
  s.normal = normalize(vec3f(-g.x, 1.0, -g.y));
  s.roughness = 0.04 + 0.22 * rough * smoothstep(0.05, 1.2, foot) + 0.05 * rough;
  s.shade = SHADE_WATER;
  s.velocity = staticMotion(in.rel);
  return packGBuffer(s);
}
