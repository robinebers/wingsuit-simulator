// Surface response for every shading model of shaders/gbuffer.wgsl. No bindings of its own.
#include "shaders/brdf.wgsl"

/**
 * Rough diffuse that keeps its energy (EON, Portsmouth, Kutz and Hill 2024), without N.L. Rock, scree and meadows look flat
 * with the sun behind the camera instead of darkening towards their edges like a billiard ball.
 */
fn eonAlbedo(mu: f32, r: f32) -> f32 {
  let c = 1.0 - mu;
  let g = c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)));
  return (1.0 + r * g) / (1.0 + 0.2877934 * r);
}
fn diffuseEon(rho: vec3f, r: f32, nl: f32, nv: f32, lv: f32) -> vec3f {
  let s = lv - nl * nv;
  let t = select(s, s / max(max(nl, nv), 1e-3), s > 0.0);
  let af = 1.0 / (1.0 + 0.2877934 * r);
  let single = rho * (af * (1.0 + r * t) / BRDF_PI);
  let avg = af * (1.0 + 0.0724882 * r);
  let ms = rho * rho * avg / (1.0 - rho * (1.0 - avg));
  let k = max(1.0 - eonAlbedo(nv, r), 0.0) * max(1.0 - eonAlbedo(nl, r), 0.0) / max(1.0 - avg, 1e-4);
  return single + ms * (k / BRDF_PI);
}

/** Interreflection inside creases: bright surfaces stay bright in their own shade (Jimenez et al. 2016). */
fn bouncedAo(ao: f32, albedo: vec3f) -> vec3f {
  let a = 2.0404 * albedo - 0.3324;
  let b = -4.7951 * albedo + 0.6417;
  let c = 2.7552 * albedo + 0.6903;
  return max(vec3f(ao), ((ao * a + b) * ao + c) * ao);
}

fn specularOcclusion(nv: f32, ao: f32, rough: f32) -> f32 {
  return clamp(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

/** Fuzz of woven fabric (Estevez and Kulla 2017). */
fn sheenLobe(nh: f32, nl: f32, nv: f32, r: f32) -> f32 {
  let inv = 1.0 / max(r * r, 0.05);
  let sin2 = max(1.0 - nh * nh, 0.008);
  return (2.0 + inv) * pow(sin2, inv * 0.5) / (2.0 * BRDF_PI) / (4.0 * (nl + nv - nl * nv) + 0.05);
}

// Snow crystals ----------------------------------------------------------------------------------------------------------

fn snowHash(c: vec3i) -> vec4f {
  var h = vec3u(c) * vec3u(1597334677u, 3812015801u, 2798796415u);
  var x = h.x ^ h.y ^ h.z;
  x = (x ^ (x >> 15u)) * 2246822519u;
  let a = x ^ (x >> 13u);
  let b = (a * 3266489917u) ^ (a >> 16u);
  let c2 = (b * 668265263u) ^ (b >> 15u);
  let d = (c2 * 374761393u) ^ (c2 >> 13u);
  return vec4f(vec4u(a, b, c2, d) >> vec4u(8u)) * (1.0 / 16777216.0);
}

/**
 * Mirror flashes of single crystals. Every cell of a grid fixed to the snow holds one crystal with its own tilt. Cells are
 * always one to two pixels wide, whatever the distance, and a flash lasts for about a degree of movement, so that
 * temporal AA sees the same flash for several frames instead of single-pixel noise.
 */
fn snowSparkle(abs_: vec3f, h: vec3f, n: vec3f, footprint: f32) -> f32 {
  let level = log2(max(footprint * 1.6, 0.004));
  let l0 = floor(level);
  var sum = 0.0;
  for (var k = 0; k < 2; k++) {
    let cell = exp2(l0 + f32(k));
    let q = abs_ / cell;
    let i = floor(q);
    let r = snowHash(vec3i(i));
    let d = length(q - i - 0.25 - 0.5 * r.xyz);
    let r2 = snowHash(vec3i(i) + vec3i(17, 59, 83));
    // Crystal faces scatter widely around the surface normal.
    let tilt = normalize(n + (r2.xyz * 2.0 - 1.0) * 0.9);
    let flash = smoothstep(0.9975, 0.9997, dot(tilt, h));
    let weight = select(level - l0, 1.0 - (level - l0), k == 0);
    sum += flash * smoothstep(0.75, 0.25, d) * weight;
  }
  return sum;
}
