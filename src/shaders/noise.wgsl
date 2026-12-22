// Hashes and noise shared by all modules. No bindings, include freely.

fn hash11(p: f32) -> f32 { var x = fract(p * 0.1031); x *= x + 33.33; x *= x + x; return fract(x); }
fn hash12(p: vec2f) -> f32 { var q = fract(vec3f(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn hash13(p: vec3f) -> f32 { var q = fract(p * 0.1031); q += dot(q, q.zyx + 31.32); return fract((q.x + q.y) * q.z); }
fn hash22(p: vec2f) -> vec2f { var q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
fn hash33(p: vec3f) -> vec3f { var q = fract(p * vec3f(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yxx) * q.zyx); }

/** Integer hash with good distribution, for seeds. */
fn hashU(x: u32) -> u32 { var v = x * 747796405u + 2891336453u; v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (v >> 22u) ^ v; }
fn hashUf(x: u32) -> f32 { return f32(hashU(x)) * 2.3283064365386963e-10; }

/** Interleaved gradient noise, animated per frame. Good for dithering that temporal AA resolves. */
fn ign(pixel: vec2f, index: u32) -> f32 {
  let p = pixel + 5.588238 * f32(index % 64u);
  return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

/** Value noise, -1..1. */
fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = mix(mix(hash13(i), hash13(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 0.0)), hash13(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y);
  let b = mix(mix(hash13(i + vec3f(0.0, 0.0, 1.0)), hash13(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 1.0)), hash13(i + vec3f(1.0)), u.x), u.y);
  return mix(a, b, u.z) * 2.0 - 1.0;
}
fn vnoise2(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), u.x), mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0)), u.x), u.y) * 2.0 - 1.0;
}
fn fbm3(p: vec3f, octaves: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p;
  for (var i = 0; i < octaves; i++) { s += a * vnoise3(q); q = q * 2.03 + vec3f(17.1, 9.2, 5.7); a *= 0.5; }
  return s;
}
fn fbm2(p: vec2f, octaves: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p;
  for (var i = 0; i < octaves; i++) { s += a * vnoise2(q); q = q * 2.03 + vec2f(17.1, 9.2); a *= 0.5; }
  return s;
}
