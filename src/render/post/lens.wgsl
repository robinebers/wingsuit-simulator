#include "render/post/post.wgsl"
#include "shaders/noise.wgsl"
#include "shaders/fullscreen.wgsl"

// Paints what sticks to the cover glass into a small texture that final.wgsl looks through:
//   rg = where to look instead (uv offset, premultiplied), b = white snow in front, a = how blurred the view is (water, fog)
// The glass sits a few millimetres in front of the lens, far inside the closest focus, so every edge is soft.
//
//   post.lens[0] = fog, picture aspect, 1 if anything is on the glass, 0

struct Drop { a: vec4f, b: vec4f, c: vec4f }
@group(2) @binding(1) var<storage, read> drops: array<Drop>;

@fragment fn fog(in: FsIn) -> @location(0) vec4f {
  // Condensation starts at the cold rim and in patches. Fine droplets scatter, they do not refract as a whole.
  let p = (in.uv - 0.5) * vec2f(post.lens[0].y, 1.0);
  let r = length(p * vec2f(0.8, 1.0));
  let n = fbm2(p * 3.1 + 7.0, 3) * 0.6 + fbm2(p * 9.0 - 3.0, 2) * 0.25;
  let f = post.lens[0].x;
  let edge = smoothstep(0.95 - f * 1.05, 1.15 - f * 0.55, r + n * 0.55 + 0.28);
  return vec4f(0.0, 0.0, 0.0, saturate(edge * (0.25 + 0.6 * f)) * smoothstep(0.0, 0.04, f));
}

struct Vary {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,                              // drop space, 1 is the rim
  @location(1) @interpolate(flat) i: u32,
}

@vertex fn vsDrop(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Vary {
  let d = drops[i];
  let q = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0) * 1.45;
  let along = d.b.xy;
  let across = vec2f(-along.y, along.x);
  let p = d.a.xy + along * q.x * d.a.w + across * q.y * d.a.z;
  var o: Vary;
  o.pos = vec4f(p.x * 2.0 / post.lens[0].y, -p.y * 2.0, 0.0, 1.0);
  o.q = q;
  o.i = i;
  return o;
}

@fragment fn fsDrop(in: Vary) -> @location(0) vec4f {
  let d = drops[in.i];
  let s = d.c.x * 6.2832;
  let a = atan2(in.q.y, in.q.x);
  let round_ = clamp(d.a.z / d.a.w, 0.0, 1.0);        // streaks have clean flanks
  var rim = 1.0 + round_ * (0.10 * sin(2.0 * a + s) + 0.07 * sin(3.0 * a + s * 5.0) + 0.04 * sin(5.0 * a + s * 11.0));
  if (d.b.w > 0.0) {
    // Flakes are ragged: branches at irregular angles.
    rim *= 0.82 + 0.24 * sin(6.0 * a + s * 3.0) * d.b.w + 0.12 * sin(13.0 * a + s * 7.0) * d.b.w;
  }
  let r = length(in.q) / rim;

  // Water: a small convex lens. It shows the scene upside down and very wide, brighter below and darker on top.
  let water = smoothstep(1.18, 0.5, r) * d.b.z;
  let along = d.b.xy;
  let across = vec2f(-along.y, along.x);
  let strength = 0.3 * smoothstep(0.001, 0.012, d.a.z);
  let bend = 0.35 + 0.65 * r * r;
  let look = -(along * in.q.x * mix(0.2, 1.0, round_) + across * in.q.y) * bend * strength;
  let uvOffset = look / vec2f(post.lens[0].y, 1.0);

  // Snow: scatters light, thicker in the middle.
  let snow = smoothstep(1.2, 0.35, r) * d.b.w * 0.82;
  let cover = max(water, snow * 0.7);
  return vec4f(uvOffset * water, snow, cover);
}
