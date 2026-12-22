#include "render/post/post.wgsl"
#include "shaders/fullscreen.wgsl"

// ?debug=<name> views of the intermediate results. The order of the names is in index.ts (DEBUG).

struct Tile { longest: vec2f, shortest: f32, aligned: f32 }
@group(2) @binding(1) var<storage, read> exposure: Exposure;
@group(2) @binding(2) var image: texture_2d<f32>;
@group(2) @binding(3) var motion: texture_2d<f32>;
@group(2) @binding(4) var streak: texture_2d<f32>;
@group(2) @binding(5) var streaks: texture_2d<f32>;
@group(2) @binding(6) var glare: texture_2d<f32>;
@group(2) @binding(7) var glass: texture_2d<f32>;
@group(2) @binding(8) var<storage, read> reach: array<u32>;
@group(2) @binding(9) var<storage, read> tiles: array<Tile>;
@group(2) @binding(10) var moments: texture_2d<f32>;

fn wheel(v: vec2f, scale: f32) -> vec3f {
  let a = atan2(v.y, v.x) / 6.2832 + 0.5;
  let c = clamp(abs(fract(a + vec3f(0.0, 0.667, 0.333)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
  return c * (1.0 - exp(-length(v) * scale));
}

@fragment fn fs(in: FsIn) -> @location(0) vec4f {
  let uv = in.uv;
  let src = vec2i(clamp(outputToSource(uv) * frame.renderSize + jitterPx(), vec2f(0.0), frame.renderSize - 1.0));
  let mo = textureLoad(motion, src, 0);
  let sharp = textureLoad(image, vec2i(in.pos.xy), 0);
  let picture = pow(decodeColor(sharp.rgb) / (1.0 + decodeColor(sharp.rgb)), vec3f(1.0 / 2.2));
  let mb = vec2i(uv * post.mbSize);
  switch (post.debugMode) {
    case 1u: { return vec4f(wheel(mo.xy * frame.displaySize, 0.05), 1.0); }
    case 2u: { return vec4f(vec3f(sharp.a / 64.0, sharp.a / 16.0, select(0.0, 1.0, sharp.a < 1.5)), 1.0); }
    case 3u: {
      let n = (vec2u(post.mbSize) + 15u) / 16u;
      let t = vec2u(mb) / 16u;
      let i = t.y * n.x + t.x;
      let r = f32(reach[i] >> 16u) / 64.0;
      return vec4f(picture * 0.4 + vec3f(r / 80.0, tiles[i].shortest / 80.0, 1.0 - tiles[i].aligned) * 0.8, 1.0);
    }
    case 4u: { let s = textureSampleLevel(streaks, sLinearClamp, uv, 0.0); return vec4f(vec3f(s.a), 1.0); }
    case 5u: { let g = textureSampleLevel(glare, sLinearClamp, uv, 0.0).rgb; return vec4f(pow(g / (1.0 + g), vec3f(1.0 / 2.2)), 1.0); }
    case 6u: { let g = textureSampleLevel(glass, sLinearClamp, uv, 0.0); return vec4f(g.a, g.b, 0.5 + g.r * 4.0, 1.0); }
    case 7u: { return vec4f(select(vec3f(max(mo.z, 0.0) * 6.0), vec3f(1.0, 0.0, 0.0), mo.z < 0.0), 1.0); }
    case 8u: {
      // Bars: metered luminance, goal and current exposure on a scale of -8 .. +8 stops.
      let x = uv.x * 16.0 - 8.0;
      var c = picture * 0.5;
      if (uv.y > 0.90 && uv.y < 0.92 && x < exposure.metered) { c = vec3f(1.0, 1.0, 0.2); }
      if (uv.y > 0.93 && uv.y < 0.95 && x < exposure.target_) { c = vec3f(0.2, 1.0, 0.3); }
      if (uv.y > 0.96 && uv.y < 0.98 && x < log2(exposure.now)) { c = vec3f(0.3, 0.6, 1.0); }
      return vec4f(c, 1.0);
    }
    default: { return vec4f(picture, 1.0); }
  }
}
