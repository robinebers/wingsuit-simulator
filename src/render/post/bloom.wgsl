#include "render/post/post.wgsl"

// Light that a real lens scatters. No threshold: every point spreads a few percent of its light with the long-tailed profile
// of small wide lenses, built from seven blur levels, the widest covering the whole picture.

@group(2) @binding(1) var input: texture_2d<f32>;      // first: sharp picture. down, up: the finer / coarser level
@group(2) @binding(2) var other: texture_2d<f32>;      // first: motion blur layer (premultiplied). up: this level of the down chain
@group(2) @binding(3) var output: texture_storage_2d<rgba16float, write>;

fn at(uv: vec2f) -> vec3f { return textureSampleLevel(input, sLinearClamp, uv, 0.0).rgb; }

/** Sharp picture and streaks together, half size. */
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(output));
  if (any(vec2f(id.xy) >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / size;
  let e = post.invMbSize;
  var c = vec3f(0.0);
  for (var i = 0; i < 4; i++) {
    let p = uv + (vec2f(f32(i & 1), f32(i >> 1)) * 2.0 - 1.0) * e;
    let s = textureSampleLevel(other, sLinearClamp, p, 0.0);
    c += at(p) * (1.0 - s.a) + s.rgb;
  }
  textureStore(output, id.xy, vec4f(min(c * 0.25, vec3f(8000.0)), 1.0));
}

/** 13 taps that do not shimmer when small bright things move. */
@compute @workgroup_size(8, 8) fn down(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(output));
  if (any(vec2f(id.xy) >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / size;
  let e = 1.0 / vec2f(textureDimensions(input));
  var c = at(uv) * 0.125;
  c += (at(uv + e * vec2f(-1.0, -1.0)) + at(uv + e * vec2f(1.0, -1.0)) + at(uv + e * vec2f(-1.0, 1.0)) + at(uv + e * vec2f(1.0, 1.0))) * 0.125;
  c += (at(uv + e * vec2f(0.0, -2.0)) + at(uv + e * vec2f(-2.0, 0.0)) + at(uv + e * vec2f(2.0, 0.0)) + at(uv + e * vec2f(0.0, 2.0))) * 0.0625;
  c += (at(uv + e * vec2f(-2.0, -2.0)) + at(uv + e * vec2f(2.0, -2.0)) + at(uv + e * vec2f(-2.0, 2.0)) + at(uv + e * vec2f(2.0, 2.0))) * 0.03125;
  textureStore(output, id.xy, vec4f(c, 1.0));
}

/** Every doubling of the radius carries this share of the light of the one before. */
const FALLOFF = 0.72;

/** This level mixed with the tent-filtered sum of the coarser ones, so that the result keeps the brightness of the picture. */
@compute @workgroup_size(8, 8) fn up(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(output));
  if (any(vec2f(id.xy) >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / size;
  let e = 1.0 / vec2f(textureDimensions(input));
  var c = at(uv) * 0.25;
  c += (at(uv + e * vec2f(1.0, 0.0)) + at(uv + e * vec2f(-1.0, 0.0)) + at(uv + e * vec2f(0.0, 1.0)) + at(uv + e * vec2f(0.0, -1.0))) * 0.125;
  c += (at(uv + e * vec2f(1.0, 1.0)) + at(uv + e * vec2f(-1.0, 1.0)) + at(uv + e * vec2f(1.0, -1.0)) + at(uv + e * vec2f(-1.0, -1.0))) * 0.0625;
  textureStore(output, id.xy, vec4f(mix(textureLoad(other, id.xy, 0).rgb, c, FALLOFF), 1.0));
}
