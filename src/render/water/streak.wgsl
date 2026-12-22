#include "render/water/draw.wgsl"

// Small things that fly past fast enough to draw a line on the sensor. Every kind has its own vertex shader that finds out
// where the particle is now and how it moved relative to the camera while the shutter was open; the line between the two is
// a soft capsule. All positions follow from the instance number and the clock, nothing is simulated or stored.

struct StreakIn {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(linear) uv: vec2f,       // x along the line, y across, -1..1
  @location(1) @interpolate(flat) light: vec4f,      // premultiplied colour, coverage
  @location(2) @interpolate(flat) blunt: f32,        // share of the length that is round end
  @location(3) rel: vec3f,
}

fn nothing() -> StreakIn { var o: StreakIn; o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }

/** Real-time speed of the camera, m/s. */
fn cameraVelocity() -> vec3f { return select(frame.camDelta / max(frame.dt, 1e-3), vec3f(0.0), frame.cut > 0.5); }

/**
 * Corner `vi` of the line that a particle at `rel` leaves. velocity: m/s in water time. size: width in metres.
 * body: own length in metres along its path. light: radiance per unit of coverage. cover: coverage when it does not move.
 * floor_: a moving speck covers at least this share of its line. Real dust would vanish at 60 m/s; what the eye remembers of
 * a fast flight does not.
 */
fn streak(vi: u32, rel: vec3f, velocity: vec3f, size: f32, body: f32, light: vec3f, cover: f32, floor_: f32) -> StreakIn {
  let pace = water.dt / max(frame.dt, 1e-3);           // slow motion
  let run = (velocity * pace - cameraVelocity()) * water.shutter;
  let len = length(run);
  let dir = select(vec3f(0.0, -1.0, 0.0), run / len, len > 1e-4);
  var a = rel + dir * (0.5 * body);
  var b = rel - run - dir * (0.5 * body);
  // Clip to the near plane so that lines that pass the lens stay lines.
  let za = dot(a, frame.camFwd); let zb = dot(b, frame.camFwd);
  let near = 0.12;
  if (za < near && zb < near) { return nothing(); }
  if (za < near) { a = mix(a, b, (near - za) / (zb - za)); }
  if (zb < near) { b = mix(b, a, (near - zb) / (za - zb)); }
  let ca = frame.viewProj * vec4f(curve(a), 1.0);
  let cb = frame.viewProj * vec4f(curve(b), 1.0);
  let half_ = frame.renderSize * 0.5;
  let pa = ca.xy / ca.w * half_; let pb = cb.xy / cb.w * half_;
  let end = vi >> 1u; let side = f32(vi & 1u) * 2.0 - 1.0;
  let w = select(ca.w, cb.w, end == 1u);
  let real = size * 0.5 / (frame.pixelAngle * w);      // half width in pixels
  let wide = max(real, 0.75) + 0.35;
  let across = pa - pb;
  let l = length(across);
  let t = select(vec2f(0.0, 1.0), across / l, l > 1e-3);
  let n = vec2f(-t.y, t.x);
  var o: StreakIn;
  let sign_ = select(1.0, -1.0, end == 1u);
  let p = select(pa, pb, end == 1u) + n * side * wide + t * sign_ * wide;
  o.pos = vec4f(p / half_ * w, select(ca.z, cb.z, end == 1u), w);
  o.uv = vec2f(sign_, side);
  o.blunt = wide * 2.0 / (l + wide * 2.0);
  o.rel = select(a, b, end == 1u);
  // The same light, spread over the length of the line and at least one pixel of width.
  let own = max(body, size);
  let c = cover * max(own / (own + len), floor_) * mix(min(real / 0.75, 1.0), 1.0, min(floor_ * 4.0, 1.0));
  o.light = vec4f(light * c, c);
  return o;
}

@fragment fn fsStreak(in: StreakIn) -> @location(0) vec4f {
  let e = max((abs(in.uv.x) - 1.0 + in.blunt) / in.blunt, 0.0);
  let d = in.uv.y * in.uv.y + e * e;
  // Thinner towards both ends: a drop is a little out of focus for most of its way past the lens.
  let a = max(1.0 - d, 0.0) * (1.0 - 0.75 * in.uv.x * in.uv.x);
  let gap = linearDepth(textureLoad(sceneDepth, vec2i(in.pos.xy), 0).x) - dot(in.rel, frame.camFwd);
  return in.light * (a * a * clamp(gap * 4.0, 0.0, 1.0));
}
