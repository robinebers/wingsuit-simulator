// Grows 32 snowflakes once at start: 8 single crystals, then 24 clumps of tangled, tilted crystals, 64 x 64 texels each.
#include "shaders/noise.wgsl"

@group(0) @binding(0) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var inTex: texture_2d<f32>;

fn segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let d = b - a;
  return length(p - a - d * clamp(dot(p - a, d) / dot(d, d), 0.0, 1.0));
}

/** Opacity of a six-armed crystal of radius 1. `soft` is the width of a texel. */
fn crystal(p0: vec2f, seed: u32, soft: f32) -> f32 {
  let r = length(p0);
  if (r > 1.15) { return 0.0; }
  let sixth = 1.0471976;
  let a = abs(fract(atan2(p0.y, p0.x) / sixth + 0.5) - 0.5) * sixth;
  let p = r * vec2f(cos(a), sin(a));
  let rough = 0.02 + 0.02 * hashUf(seed + 9u);
  var d = segment(p, vec2f(0.0), vec2f(0.96, 0.0)) - rough;
  // Side branches at 60 degrees, longest in the middle of the arm.
  for (var i = 0u; i < 5u; i++) {
    let x = 0.2 + 0.16 * f32(i) + 0.05 * hashUf(seed + 20u + i);
    let l = (0.36 - 0.42 * abs(x - 0.52)) * (0.35 + 0.9 * hashUf(seed + 40u + i));
    d = min(d, segment(p, vec2f(x, 0.0), vec2f(x + l * 0.5, l * 0.866)) - rough * 0.85);
  }
  // A plate in the middle.
  let plate = r * cos(a) - (0.1 + 0.26 * hashUf(seed + 3u));
  let arms = smoothstep(soft, -soft, d) * 0.92;
  return max(arms, smoothstep(soft, -soft, plate) * 0.6);
}

@compute @workgroup_size(8, 8) fn grow(@builtin(global_invocation_id) id: vec3u) {
  let cell = id.xy / 64u;
  let n = cell.y * 8u + cell.x;
  var clear = 0.0;
  for (var s = 0u; s < 4u; s++) {
    let sub = vec2f(f32(s & 1u), f32(s >> 1u)) * 0.5 + 0.25;
    let p = ((vec2f(id.xy % 64u) + sub) / 64.0 * 2.0 - 1.0) * 1.14;
    var open = 1.0;
    if (n < 8u) {
      open = 1.0 - crystal(p, n * 131u + 7u, 0.045);
    } else {
      // Clump: crystals of all sizes stuck to each other at random angles, denser in the middle.
      let base = n * 977u;
      let count = 9u + u32(9.0 * hashUf(base));
      let long_ = vec2f(1.0, 0.62 + 0.38 * hashUf(base + 1u));
      let turn = 6.2832 * hashUf(base + 2u);
      let q0 = vec2f(p.x * cos(turn) + p.y * sin(turn), p.y * cos(turn) - p.x * sin(turn));
      for (var i = 0u; i < count; i++) {
        let k = base + 100u + i * 17u;
        let size = mix(0.24, 0.52, hashUf(k) * hashUf(k + 1u));
        let ang = 6.2832 * hashUf(k + 2u);
        let c = vec2f(cos(ang), sin(ang)) * (1.0 - size) * sqrt(hashUf(k + 3u)) * long_;
        var q = (q0 - c) / size;
        // Seen at a slant.
        let tilt = 6.2832 * hashUf(k + 4u);
        let e = vec2f(cos(tilt), sin(tilt));
        q += e * dot(q, e) * (0.15 + 1.5 * hashUf(k + 5u));
        open *= 1.0 - 0.8 * crystal(q, k + 6u, 0.04 / size);
      }
      let r = length(q0 / long_);
      open *= 1.0 - 0.45 * smoothstep(0.75, 0.1, r + 0.25 * vnoise2(q0 * 5.0 + f32(n)));
    }
    clear += 0.25 * open;
  }
  textureStore(outTex, id.xy, vec4f(vec3f(1.0 - clear), 1.0));
}

@compute @workgroup_size(8, 8) fn shrink(@builtin(global_invocation_id) id: vec3u) {
  var s = 0.0;
  for (var i = 0u; i < 4u; i++) { s += 0.25 * textureLoad(inTex, id.xy * 2u + vec2u(i & 1u, i >> 1u), 0).r; }
  textureStore(outTex, id.xy, vec4f(vec3f(s), 1.0));
}
