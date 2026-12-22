// Tiling 3D noise for spray, made once at start. x and y run across the fall, z along the time the water left the lip.
// Every channel is spread evenly over 0..1 (tools/tests/water/noise_stats.mjs), so a threshold t keeps the share 1 - t.
//   r = falling clumps: hundreds of comets of three sizes, blunt below (small z), feathered above
//   g = billows for mist, same scale in all directions when z is sampled 4x denser
//   b = fine streaks
//   a = ragged holes that eat into the clumps
#if MIP
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(dst))) { return; }
  var s = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) { s += textureLoad(src, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0); }
  textureStore(dst, id, s / 8.0);
}
#else
@group(0) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;

fn h3(p: vec3i, period: vec3i, seed: u32) -> vec3f {
  let q = vec3u(((p % period) + period) % period);
  var x = (q.x * 1597334677u) ^ (q.y * 3812015801u) ^ (q.z * 2798796415u) ^ (seed * 2246822519u);
  x = (x ^ (x >> 15u)) * 2246822519u; x = (x ^ (x >> 13u)) * 3266489917u; x ^= x >> 16u;
  let y = x * 1664525u + 1013904223u;
  let z = y * 1664525u + 1013904223u;
  return vec3f(vec3u(x, y, z) >> vec3u(8u)) / 16777215.0;
}
/** Gradient noise, about -1..1, tiling after `freq` cells. */
fn pnoise(p: vec3f, freq: vec3f, seed: u32) -> f32 {
  let s = p * freq; let i = vec3i(floor(s)); let f = fract(s); let per = vec3i(freq);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var c: array<f32, 8>;
  for (var k = 0; k < 8; k++) {
    let o = vec3i(k & 1, (k >> 1) & 1, k >> 2);
    c[k] = dot(h3(i + o, per, seed) * 2.0 - 1.0, f - vec3f(o));
  }
  return 1.35 * mix(mix(mix(c[0], c[1], u.x), mix(c[2], c[3], u.x), u.y), mix(mix(c[4], c[5], u.x), mix(c[6], c[7], u.x), u.y), u.z);
}
/** Distance to the nearest random point, 0..1, tiling. */
fn worley(p: vec3f, freq: vec3f, seed: u32) -> f32 {
  let s = p * freq; let i = vec3i(floor(s)); let f = fract(s);
  var d = 9.0;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let v = vec3f(o) + h3(i + o, vec3i(freq), seed) - f;
    d = min(d, dot(v, v));
  } } }
  return sqrt(d);
}

/** Sum of comets, one per cell. The head is at the low end of z, the tail widens and thins out towards high z. */
fn clumps(p: vec3f, freq: vec3f, seed: u32) -> f32 {
  let s = p * freq; let i = vec3i(floor(s)); let f = fract(s);
  var d = 0.0;
  for (var z = -3; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let r = h3(i + o, vec3i(freq), seed);
    let k = h3(i + o, vec3i(freq), seed + 71u);
    if (k.x < 0.22) { continue; }
    let v = f - vec3f(o) - r;                      // from the head to here, in cells
    let along = v.z;
    let run = 1.1 + 1.5 * k.y;                     // tail length
    let wide = (0.12 + 0.15 * k.z) * (1.0 + 0.75 * max(along, 0.0));
    let lat = dot(v.xy, v.xy) / (wide * wide);
    let nose = smoothstep(-0.16, 0.05, along - 0.10 * lat);
    let tail = pow(clamp(1.0 - along / run, 0.0, 1.0), 1.7);
    d += nose * tail * exp(-lat) * (0.45 + 0.75 * k.x);
  } } }
  return d;
}

@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let dim = vec3f(textureDimensions(dst));
  let p = (vec3f(id) + 0.5) / dim;
  // Neighbouring strands wander around each other.
  let warp = vec3f(pnoise(p, vec3f(3.0, 3.0, 9.0), 11u), pnoise(p, vec3f(3.0, 3.0, 9.0), 12u), pnoise(p, vec3f(4.0, 4.0, 6.0), 13u));
  let q = p + warp * vec3f(0.055, 0.055, 0.012);

  // Threads inside the tails come from combing the sideways coordinates with noise that hardly changes along the fall.
  let comb = vec3f(pnoise(p, vec3f(13.0, 13.0, 9.0), 14u), pnoise(p, vec3f(13.0, 13.0, 9.0), 15u), 0.0) * 0.016;
  let big = clumps(q + comb, vec3f(4.0, 4.0, 5.0), 21u);
  let mid = clumps(q + comb * 1.4, vec3f(9.0, 9.0, 10.0), 22u);
  let small = clumps(q + comb, vec3f(19.0, 19.0, 19.0), 23u);
  let r = 1.0 - exp(-(big * 0.95 + mid * 0.60 * (0.35 + big) + small * 0.45 * (0.25 + 0.7 * big + 0.4 * mid)));

  let w = (1.0 - worley(p, vec3f(4.0, 4.0, 16.0), 41u)) * 0.62 + (1.0 - worley(p, vec3f(8.0, 8.0, 32.0), 42u)) * 0.26 + (1.0 - worley(p, vec3f(16.0, 16.0, 64.0), 43u)) * 0.12;
  let g = clamp((w - 0.28 + 0.22 * pnoise(p, vec3f(3.0, 3.0, 12.0), 44u)) * 1.75, 0.0, 1.0);

  let f1 = pnoise(q, vec3f(16.0, 16.0, 14.0), 51u);
  let f2 = pnoise(q, vec3f(29.0, 29.0, 22.0), 52u);
  let b = clamp(0.5 + 0.75 * f1 + 0.45 * f2, 0.0, 1.0);

  let a = clamp(worley(q, vec3f(7.0, 7.0, 13.0), 61u) * 0.7 + worley(q, vec3f(15.0, 15.0, 31.0), 62u) * 0.4 - 0.08, 0.0, 1.0);
  textureStore(dst, id, vec4f(1.0 - exp(-r / 0.17), g, b, a));
}
#endif
