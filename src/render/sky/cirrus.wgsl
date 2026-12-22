// Tiling texture of high ice clouds, once at start. r fibrous streaks, g large patches, b a veil for halos, a unused.
#include "shaders/noise.wgsl"
#if MIP
@group(2) @binding(0) var src: texture_2d<f32>;
@group(2) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = id.xy * 2u;
  textureStore(dst, id.xy, 0.25 * (textureLoad(src, p, 0) + textureLoad(src, p + vec2u(1u, 0u), 0) + textureLoad(src, p + vec2u(0u, 1u), 0) + textureLoad(src, p + vec2u(1u, 1u), 0)));
}
#else
@group(2) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
fn h2(c: vec2i, per: vec2i, seed: u32) -> f32 { let w = ((c % per) + per) % per; return hashUf(u32(w.x) + 4099u * u32(w.y) + seed * 65537u); }
fn tileNoise(p: vec2f, per: vec2i, seed: u32) -> f32 {
  let q = p * vec2f(per); let i = vec2i(floor(q)); let f = fract(q); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i, per, seed), h2(i + vec2i(1, 0), per, seed), u.x), mix(h2(i + vec2i(0, 1), per, seed), h2(i + vec2i(1, 1), per, seed), u.x), u.y);
}
fn fbmT(p: vec2f, per: vec2i, oct: i32, seed: u32) -> f32 {
  var s = 0.0; var a = 0.5; var n = per;
  for (var i = 0; i < oct; i++) { s += a * tileNoise(p, n, seed + u32(i)); a *= 0.5; n *= 2; }
  return s;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec2f(id.xy) + 0.5) / 1024.0;
  let patches = fbmT(p, vec2i(3, 4), 5, 1u);
  // Ice falls out of small heads and is drawn into long hooks by the wind shear: strongly stretched noise, bent by a slow swirl.
  let bent = p + 0.055 * vec2f(fbmT(p, vec2i(4, 4), 3, 20u) - 0.45, fbmT(p, vec2i(4, 4), 3, 30u) - 0.45);
  var fib = 0.0;
  for (var i = 0; i < 5; i++) {
    let s = f32(i) * 0.006;
    let q = bent + vec2f(s * 3.0, s * s * 9.0);
    fib += fbmT(vec2f(q.x, q.y + 0.35 * q.x), vec2i(5, 56), 4, 40u) * (1.0 - 0.15 * f32(i));
  }
  fib = smoothstep(0.30, 0.78, fib / 3.5);
  let heads = smoothstep(0.42, 0.75, fbmT(bent, vec2i(9, 9), 4, 60u));
  textureStore(dst, id.xy, vec4f(saturate(fib * (0.35 + 0.9 * heads)), patches, fbmT(p, vec2i(5, 5), 3, 80u), 1.0));
}
#endif
