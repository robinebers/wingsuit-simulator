// The low cloud field: one procedural function of position, terrain and weather. Everything that needs clouds (light volume,
// view rays, shadows, probes) evaluates it here, so they always agree. All lengths in metres, extinction in 1/m.
#include "render/sky/common.wgsl"

@group(3) @binding(0) var shapeTex: texture_3d<f32>;
@group(3) @binding(1) var detailTex: texture_3d<f32>;
@group(3) @binding(2) var envTex: texture_2d<f32>;    // warped: r cover threshold, g base, b top, a wisp potential
@group(3) @binding(3) var sTile: sampler;
#if !NO_LIGHT_VOLUME
@group(3) @binding(4) var lightA: texture_3d<f32>;    // exp(-k tau) towards the sun, away from it, upwards; a = distance to the nearest cloud
@group(3) @binding(5) var lightB: texture_3d<f32>;    // r terrain sun visibility, g mean extinction, b exp(-k tau) downwards, a sky openness
#endif

const SHAPE_TILE = 5200.0;
const DETAIL_TILE = 384.0;       // billows of 96, 48 and 24 m
const FINE_TILE = 53.0;          // 13, 7 and 3 m
const CLOSE_TILE = 7.3;          // 1.8, 0.9 and 0.5 m
const EXT_MAX = 0.13;            // fresh cloud tops: about 30 m visibility
const EROSION = 62.0;            // how deep the creases between the billows cut, metres
const EROSION_FINE = 9.0;
const EROSION_CLOSE = 1.6;

struct Env { threshold: f32, base: f32, top: f32, wisp: f32 }
fn envAt(p: vec2f) -> Env {
  let e = textureSampleLevel(envTex, sLinearClamp, warp(p), 0.0);
  return Env(e.r, e.g, e.b, e.a);
}

/** Turned out of the axes of the noise lattice, so that cells never line up in rows along x or z. */
fn shapeDomain(p: vec3f, drift: vec2f) -> vec3f {
  let q = p.xz - drift;
  return vec3f(0.829 * q.x + 0.559 * q.y + 0.13 * p.y, 1.13 * p.y - 0.09 * q.x + 0.06 * q.y, 0.829 * q.y - 0.559 * q.x + 0.21 * p.y);
}
/** Even distribution 0..1 out of the bell-shaped noise mix, so that a threshold equals a share of the sky. */
fn evenOut(m: f32) -> f32 { return smoothstep(0.29, 0.812, m); }

/**
 * Depth inside the smooth cloud body in metres (negative outside), before detail erosion.
 * `drift` is the air mass offset, `lod` the mip of the shape noise.
 */
fn cloudShape(p: vec3f, e: Env, drift: vec2f, lod: f32) -> f32 {
  let n = textureSampleLevel(shapeTex, sTile, shapeDomain(p, drift) / SHAPE_TILE, lod);
  let u = evenOut(n.r * 0.35 + n.g * 0.37 + n.b * 0.19 + n.a * 0.09);
  // Small billows only grow on larger bodies, never as single round puffs.
  let parent = (n.r * 0.45 + n.g * 0.55 - 0.40 + 0.46 * (1.0 - e.threshold)) * 900.0;
  let hr = (p.y - e.base) / max(e.top - e.base, 50.0);
  let h = max(hr, 0.0);
  // Domes: a column reaches as high as its noise value exceeds the threshold.
  let side = (u - e.threshold - (1.0 - e.threshold) * h * h * (0.55 + 0.45 * h)) * 620.0;
  // Flat, slightly ragged base.
  let floor_ = (p.y - e.base + 60.0 * (n.a - 0.35)) * 1.1;
  return min(min(side, floor_), parent);
}

/** Torn low cloud along the valley walls below the main layer. Most places have none and say so without reading any noise. */
fn wispShape(p: vec3f, e: Env, drift: vec2f) -> f32 {
  if (p.y > e.base + 60.0) { return -1000.0; }
  if (e.wisp < 0.22) { return -260.0; }
  // Long shreds along the valley, flat and stretched, not round puffs.
  let r = p.xz - drift * 0.55;
  let q = vec3f((r.x * 0.996 + r.y * 0.09) / 1500.0, p.y / 780.0, (r.y * 0.996 - r.x * 0.09) / 4100.0);
  let n = textureSampleLevel(shapeTex, sTile, q, 0.0);
  let u = evenOut(n.r * 0.52 + n.g * 0.33 + n.b * 0.15);
  return (u - 1.0 + 0.44 * e.wisp) * 300.0;
}

/** Liquid water grows with height above the base; storm cells are denser. */
fn coreExtinction(p: vec3f, e: Env) -> f32 {
  let h = clamp((p.y - e.base) / 380.0, 0.0, 1.0);
  return EXT_MAX * mix(0.30, 1.0, h) * (1.0 + 0.6 * frame.weather.storm);
}

struct CloudPoint {
  ext: f32,     // extinction, 1/m
  depth: f32,   // metres inside the surface, negative outside
  core: f32,    // extinction of the undisturbed cloud around the point
  lump: f32,    // 0..1 slow variation over some 50 m, moist and dry parcels
  bump: f32,    // 0 in the creases between billows .. 1 on their heads
}

/** The smooth cloud body right now: x main layer, y low wisps, metres inside (negative outside). One or two texture reads. */
fn cloudBody(p: vec3f, e: Env, foot: f32) -> vec2f {
  let drift = frame.weather.drift;
  return vec2f(cloudShape(p, e, drift, max(0.0, log2(foot / (SHAPE_TILE / 128.0)))), wispShape(p, e, drift));
}

/** Step for one ray outside the cloud. The bodies change by up to 3 m per metre of way, thin wisps by more. */
fn clearStep(shape: vec2f) -> f32 { return min(-0.42 * shape.x, -0.20 * shape.y); }

/** Extinction with detail. `foot` is the size of a pixel at the sample in metres; smaller ones add finer texture. */
fn cloudAt(p: vec3f, e: Env, foot: f32) -> CloudPoint { return cloudDetail(p, e, foot, cloudBody(p, e, foot)); }

fn cloudDetail(p: vec3f, e: Env, foot: f32, shape: vec2f) -> CloudPoint {
  let drift = frame.weather.drift;
  let body = shape.x;
  let wisp = shape.y;
  var s = max(body, wisp);
  if (s <= 0.0) { return CloudPoint(0.0, s, 0.0, 0.5, 0.5); }
  let hr = clamp((p.y - e.base) / max(e.top - e.base, 50.0), 0.0, 1.0);
  // Detail rides with the wind and rises slowly inside the cloud.
  let q = vec3f(p.x - drift.x, p.y - frame.time * 0.7, p.z - drift.y);
  let a = textureSampleLevel(detailTex, sTile, q / DETAIL_TILE, max(log2(max(foot, 1e-3) / (DETAIL_TILE / 128.0)), 0.0));
  // Billows on the flanks and tops; bases, low wisps and thin edges tear into curls.
  let torn = min(saturate(1.0 - hr * 2.6) * 0.8 + select(0.0, 1.0, wisp > body), 1.0);
  let crease = mix((1.0 - a.r) * 0.80 + (1.0 - a.g) * 0.20, a.b * 1.05, torn);
  s -= crease * sqrt(crease) * EROSION * 1.35;
  if (s <= 0.0) { return CloudPoint(0.0, s, 0.0, 0.5, 0.5); }
  var lump = a.a;
  var bump = mix(a.r * 0.75 + a.g * 0.25, 1.0 - a.b, torn);
  if (foot < 7.0) {
    // Turned a little against the coarse octaves, so that the tiles never line up.
    let r = vec3f(q.x * 0.8 + q.z * 0.6, q.y, q.z * 0.8 - q.x * 0.6);
    let b = textureSampleLevel(detailTex, sTile, r / FINE_TILE, max(log2(max(foot, 1e-3) / (FINE_TILE / 128.0)), 0.0));
    let w = smoothstep(7.0, 2.0, foot);
    s -= mix(0.45, mix(1.0 - b.r, b.b, torn), w) * EROSION_FINE;
    lump = mix(lump, a.a * 0.55 + b.a * 0.45, w);
    bump = mix(bump, bump * 0.62 + mix(b.r, 1.0 - b.b, torn) * 0.38, w);
    if (foot < 0.8 && s > 0.0 && s < 25.0) {
      let c = textureSampleLevel(detailTex, sTile, r.zxy / CLOSE_TILE, max(log2(max(foot, 1e-3) / (CLOSE_TILE / 128.0)), 0.0));
      s -= mix(1.0 - c.r, c.b, torn) * EROSION_CLOSE * smoothstep(0.8, 0.3, foot);
    }
  } else { s -= 0.45 * EROSION_FINE; }
  // Torn edges are made of threads: fold a finer curl noise into the thin rim.
  if (torn > 0.05 && foot < 2.2 && s > 0.0 && s < 46.0) {
    let r = vec3f(q.z * 0.62 - q.x * 0.35, q.y * 1.35, q.x * 0.62 + q.z * 0.35);
    let c = textureSampleLevel(detailTex, sTile, r / 29.0 + a.b * 0.12, max(log2(max(foot, 1e-3) / (29.0 / 128.0)), 0.0));
    s -= (c.b * 0.65 + (1.0 - c.a) * 0.35) * 17.0 * torn * smoothstep(2.2, 0.9, foot);
  }
  if (s <= 0.0) { return CloudPoint(0.0, s, 0.0, 0.5, 0.5); }
  // Entrained dry air: cloud water varies strongly over tens of metres.
  var water = mix(1.0, 0.25 + 1.4 * smoothstep(0.10, 0.85, lump), 0.8);
  // Around the camera the interior is torn into sheets and threads with holes between them. They are fixed in the moving air, so
  // that they rush past, a few metres thick and flattened by the shear.
  let near = smoothstep(0.42, 0.16, foot);
  if (near > 0.0) {
    let u = vec3f(q.x * 0.52 + q.z * 0.30, q.y * 1.55 + q.x * 0.10, q.z * 0.52 - q.x * 0.30);
    let c = textureSampleLevel(detailTex, sTile, u / 41.0, 0.0);
    let d = textureSampleLevel(detailTex, sTile, u.zyx / 11.3 + c.a * 0.10, 0.0);
    let hole = smoothstep(0.26, 0.60, a.a * 0.72 + c.a * 0.28);
    let sheet = smoothstep(0.30, 0.86, c.b * 0.68 + d.b * 0.32);
    water = mix(water, 0.02 + hole * (0.12 + 3.0 * sheet * sheet), near);
  }
  let edge = smoothstep(0.0, mix(7.0, 24.0, torn), s);
  let thin = select(1.0, 0.25, wisp > body);
  let core = coreExtinction(p, e) * thin;
  return CloudPoint(core * edge * water, s, core, a.a, bump);
}

/** Cheap version for volumes: the mean effect of the detail on a body (main layer, wisps), softened to the voxel size. */
fn cloudMean(p: vec3f, e: Env, shape: vec2f, soft: f32) -> f32 {
  let body = shape.x - EROSION * 0.40;
  let wisp = shape.y - EROSION * 0.45;
  let w = 18.0 + soft;
  return coreExtinction(p, e) * max(smoothstep(-0.4 * soft, w, body), 0.25 * smoothstep(-0.4 * soft, w, wisp)) * 0.82;
}

#if !NO_LIGHT_VOLUME
fn volumeUvw(p: vec3f) -> vec3f { return vec3f(warp(p.xz), volumeW(p.y, skyU.volY, skyU.volW)); }
/** Distance in metres that is certainly free of cloud. */
fn decodeGap(a: f32) -> f32 { return 400.0 * a / max(1.0 - a, 1e-3); }
fn decodeTau(e: vec3f) -> vec3f { return -log2(max(e, vec3f(0.0025))) * (0.6931471805599453 / TAU_K); }
fn decodeTau1(e: f32) -> f32 { return -log2(max(e, 0.0025)) * (0.6931471805599453 / TAU_K); }
#endif
