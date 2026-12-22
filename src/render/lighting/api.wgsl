// Owner: lighting. Included through shaders/light.wgsl only. Everything here works in any shader stage.
// Names starting with `lt` are internal to the lighting module; use the four functions at the bottom.
//
// Textures behind it (docs/assets/lighting.md):
//   terrainShadowL1/L2  r = elevation below which even the sun's upper edge is hidden, minus LT_SHADOW_ZERO, g = how much higher
//                       its lower edge comes out.
//                       L1 is 4096 x 6144: all ridges at 4 m on top, only those beyond the cascades' reach at 8 m below
//   horizonTex          rgb = vector sky visibility F: integral of the visible sky directions / pi, |F| = 1 in the open.
//                       a = sqrt(relief / 3000 m), how high the surroundings rise above this texel
//                       2048 x 3072: L1 at 8 m on top, L2 at 64 m in the lower left
//   bounceTex           1024 x 2048 atlas with mips, see ltGround() and ltAround()

const LT_HEIGHT_ZERO = 2400.0;   // bounceTex.a stores elevation minus this, to keep half floats precise
const LT_SUN_TAN = 0.00465;      // tangent of the sun's angular radius
#include "render/lighting/shadow_zero.wgsl"

// Terrain-scale sun shadow ---------------------------------------------------------------------------------------------

/** Part of the solar disc above a straight edge, t = 0 hidden .. 1 free. */
fn ltDisc(t: f32) -> f32 { let x = clamp(t, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }

fn ltEdge(uv: vec2f) -> f32 { return min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y)); }

/** Shadow elevation of the sun's upper edge over the ground position p, and the height of the penumbra above it. */
fn ltShadowHeights(p: vec2f) -> vec2f {
  let uv1 = (p - frame.levels[1].origin) * frame.levels[1].invSize;
  let e1 = ltEdge(uv1) * 64.0;
  var s = vec2f(-1e4, 0.0);
  if (e1 < 1.0) {
    let uv2 = (p - frame.levels[2].origin) * frame.levels[2].invSize;
    if (ltEdge(uv2) > 0.0) { s = textureSampleLevel(terrainShadowL2, sLinearClamp, uv2, 0.0).rg; }
  }
  if (e1 > 0.0) { s = mix(s, textureSampleLevel(terrainShadowL1, sLinearClamp, vec2f(uv1.x, min(uv1.y, 0.99987) * 0.6666667), 0.0).rg, min(e1, 1.0)); }
  return vec2f(s.x + LT_SHADOW_ZERO, s.y);
}

/**
 * The same for a point on the ground outside the cascades. The visible rock may lie a few metres behind the height raster, so
 * the look-up happens off the surface, further off on walls.
 */
fn ltGroundSunVisibility(abs_: vec3f, n: vec3f) -> f32 {
  let uv1 = (abs_.xz - frame.levels[1].origin) * frame.levels[1].invSize;
  let q = abs_ + n * select(14.0, mix(7.5, 3.5, clamp(n.y * 1.4, 0.0, 1.0)), ltEdge(uv1) > 0.0);
  let s = ltShadowHeights(q.xz);
  return ltDisc((q.y - s.x) / max(s.y, 0.05));
}

/** Sun visibility past all ridges that are too far away for the cascades. 1 where only L2 has data. */
fn ltFarSunVisibility(abs_: vec3f) -> f32 {
  let uv1 = (abs_.xz - frame.levels[1].origin) * frame.levels[1].invSize;
  if (ltEdge(uv1) <= 0.0) { return 1.0; }
  let uv = clamp(uv1, vec2f(0.00025), vec2f(0.99975)) * vec2f(0.5, 0.3333333) + vec2f(0.0, 0.6666667);
  let s = textureSampleLevel(terrainShadowL1, sLinearClamp, uv, 0.0).rg;
  return ltDisc((abs_.y + 0.5 - LT_SHADOW_ZERO - s.x) / max(s.y, 0.05));
}

// Cascades -------------------------------------------------------------------------------------------------------------

/** Two random numbers for a pixel, blue in space and well spread over time. */
fn ltNoise(px: vec2f) -> vec2f {
  let b = textureLoad(blueNoiseTex, vec2u(px) & vec2u(127u), 0).rg;
  return fract(b + f32(frame.index % 1024u) * vec2f(0.7548776662, 0.5698402910));
}

fn ltVogel(i: f32, invSqrtN: f32, rot: f32) -> vec2f {
  let a = i * 2.39996323 + rot;
  return vec2f(cos(a), sin(a)) * (sqrt(i + 0.5) * invSqrtN);
}

/**
 * Sun visibility from the shadow cascades with a penumbra that grows with the distance to the caster.
 * n = geometric normal. For foliage and other things without a clean surface: the sun direction, scaled by how many
 * texels to step towards the light.
 * x = visibility, y = 1 when a cascade covers the point.
 */
fn ltCascadeVisibility(rel: vec3f, n: vec3f, rnd: vec2f) -> vec2f {
  if (light.shadowParams.x < 0.5) { return vec2f(1.0, 0.0); }
  let l = frame.sunDir;
  let nl = dot(n, l);
  let slope = sqrt(clamp(1.0 - nl * nl, 0.0, 1.0));
  for (var i = 0u; i < 4u; i++) {
    let texel = light.cascadeTexel[i];
    if (texel <= 0.0) { continue; }
    let m = light.cascadeViewProj[i];
    let c = (m * vec4f(rel + n * (texel * (0.5 + 1.5 * slope)), 1.0)).xyz;
    // The hand-over to the next cascade is dithered, temporal AA turns it into a blend.
    if (max(abs(c.x), abs(c.y)) > 1.0 - 0.08 * rnd.x || c.z <= 0.0 || c.z >= 1.0) { continue; }

    let rowU = vec3f(m[0].x, m[1].x, m[2].x);
    let rowV = vec3f(m[0].y, m[1].y, m[2].y);
    let perU = length(rowU);                                    // clip units per metre
    let perV = length(rowV);
    let perZ = length(vec3f(m[0].z, m[1].z, m[2].z));           // depth units per metre
    let toUv = vec2f(0.5 * perU, -0.5 * perV);
    let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
    // Depth of the receiver plane under each sample, so that wide kernels do not shadow a tilted surface.
    let g = clamp(-vec2f(dot(n, rowU) / perU, dot(n, rowV) / perV) / max(nl, 0.12), vec2f(-4.0), vec2f(4.0)) * perZ;
    let bias = texel * 0.35 * perZ;
    let rot = rnd.y * 6.2831853;

    // Most points are far from any shadow edge. Sixteen comparisons spread over the cone towards the sun disc tell which.
    // Trees and houses stand within 75 m of their shadow, only the pilot is further away: a tighter cone is much faster.
    let widest = select(0.35, 2.0, i == 0u && light.shadowParams.y > 0.5);
    let search = clamp(min(LT_SUN_TAN * (1.0 - c.z) / perZ, widest), 1.6 * texel, 0.12 / perU);
    var seen = 0.0;
    for (var k = 0; k < 4; k++) {
      let o = ltVogel(f32(k) + 0.35, 0.5, rot) * search;
      seen += dot(textureGatherCompare(shadowCascades, sShadow, uv + o * toUv, i, c.z + dot(g, o) + bias), vec4f(0.0625));
    }
    if (seen > 0.999) { return vec2f(1.0, 1.0); }
    if (seen < 0.001) { return vec2f(0.0, 1.0); }
    if (search < 2.6 * texel) { return vec2f(seen, 1.0); }   // the penumbra is no wider than these samples

    // Near an edge: how far away are the blockers? That sets the width of the penumbra.
    var sum = 0.0;
    var hits = 0.0;
    for (var k = 0; k < 6; k++) {
      let o = ltVogel(f32(k), 0.40824829, rot) * search;
      let d = textureLoad(shadowCascades, vec2i((uv + o * toUv) * 2048.0), i, 0);
      let ref_ = c.z + dot(g, o) + bias;
      if (d > ref_) { sum += d - ref_; hits += 1.0; }
    }
    if (hits == 0.0) { return vec2f(1.0, 1.0); }
    let radius = clamp(LT_SUN_TAN * (sum / hits) / perZ, 1.15 * texel, search);

    // More samples for the wide, soft shadows (the pilot high above the ground).
    let taps = clamp(i32(radius / texel), 8, 26);
    let inv = inverseSqrt(f32(taps));
    var lit = 0.0;
    for (var k = 0; k < taps; k++) {
      let o = ltVogel(f32(k), inv, rot) * radius;
      lit += textureSampleCompareLevel(shadowCascades, sShadow, uv + o * toUv, i, c.z + dot(g, o) + bias);
    }
    return vec2f(lit / f32(taps), 1.0);
  }
  return vec2f(1.0, 0.0);
}

/**
 * Everything between a surface and the sun except clouds. Near the camera the cascades hold all geometry within their reach and
 * the far tile adds the ridges beyond it; elsewhere the terrain map does everything. n = normal for the terrain map,
 * nb = normal for the cascades.
 */
fn ltSunVisibility(rel: vec3f, abs_: vec3f, n: vec3f, nb: vec3f, rnd: vec2f) -> f32 {
  let far = ltFarSunVisibility(abs_);
  if (far <= 0.0) { return 0.0; }
  let near = ltCascadeVisibility(rel, nb, rnd);
  if (near.y > 0.5) { return min(far, near.x); }
  return ltGroundSunVisibility(abs_, n);
}

// Terrain light: sky openness and light from the surroundings ------------------------------------------------------------

/**
 * Lit terrain around p averaged over about `foot` metres: rgb = radiance leaving it (kcd/m2), a = elevation (m).
 * Atlas: L1 at 16 m in the upper half, L2 at 128 m in the lower left quarter.
 */
fn ltGround(p: vec2f, foot: f32) -> vec4f {
  let uv1 = (p - frame.levels[1].origin) * frame.levels[1].invSize;
  var uv: vec2f;
  var lod: f32;
  if (ltEdge(uv1) > 0.0) {
    lod = clamp(log2(foot * 0.0625), 0.0, 7.0);
    let pad = exp2(ceil(lod)) * (0.5 / 1024.0);
    uv = clamp(uv1, vec2f(pad), vec2f(1.0 - pad)) * vec2f(1.0, 0.5);
  } else {
    let uv2 = (p - frame.levels[2].origin) * frame.levels[2].invSize;
    lod = clamp(log2(foot * 0.0078125), 0.0, 6.0);
    let pad = exp2(ceil(lod)) * (0.5 / 512.0);
    uv = clamp(uv2, vec2f(pad), vec2f(1.0 - pad)) * vec2f(0.5, 0.25) + vec2f(0.0, 0.75);
  }
  return textureSampleLevel(bounceTex, sLinearClamp, uv, lod) + vec4f(0.0, 0.0, 0.0, LT_HEIGHT_ZERO);
}

struct LtAround {
  sky: vec3f,       // vector sky visibility F at the point
  radiance: vec3f,  // mean radiance of the surroundings that hide the rest of the sky
  dir: vec3f,       // where the bright part of them is, 0 = evenly lit
}

/** Openness and lit surroundings at any point on or above the ground. */
fn ltAround(abs_: vec3f, n: vec3f) -> LtAround {
  let uv1 = (abs_.xz - frame.levels[1].origin) * frame.levels[1].invSize;
  var hz: vec4f;
  var guv: vec2f;    // gather tile, mean radiance
  var gdx: f32;      // offset to the directional tile
  if (ltEdge(uv1) > 0.0) {
    hz = textureSampleLevel(horizonTex, sLinearClamp, clamp(uv1, vec2f(0.00025), vec2f(0.99975)) * vec2f(1.0, 0.6666667), 0.0);
    guv = clamp(uv1, vec2f(0.001), vec2f(0.999)) * vec2f(0.5, 0.25) + vec2f(0.0, 0.5);
    gdx = 0.5;
  } else {
    let uv2 = (abs_.xz - frame.levels[2].origin) * frame.levels[2].invSize;
    hz = textureSampleLevel(horizonTex, sLinearClamp, clamp(uv2, vec2f(0.0005), vec2f(0.9995)) * vec2f(0.5, 0.3333333) + vec2f(0.0, 0.6666667), 0.0);
    guv = clamp(uv2, vec2f(0.002), vec2f(0.998)) * vec2f(0.25, 0.125) + vec2f(0.5, 0.75);
    gdx = 0.25;
  }
  let mean = textureSampleLevel(bounceTex, sLinearClamp, guv, 0.0);
  let dir = textureSampleLevel(bounceTex, sLinearClamp, guv + vec2f(gdx, 0.0), 0.0);
  let ground = ltGround(abs_.xz, 8.0);
  let h = max(abs_.y - ground.a, 0.0);

  var r: LtAround;
  // Rising above the ground opens the sky.
  let t = clamp(h / max(hz.a * hz.a * 3000.0, 20.0), 0.0, 1.0);
  r.sky = mix(vec3f(hz.r * 2.0 - 1.0, hz.g, hz.b * 2.0 - 1.0), vec3f(0.0, 1.0, 0.0), t * (2.0 - t));
  r.radiance = mean.rgb;
  r.dir = dir.xyz;
  // High up the surroundings are the landscape below, seen over a footprint that grows with height.
  let air = smoothstep(15.0, 90.0, h);
  if (air > 0.0) {
    r.radiance = mix(mean.rgb, ltGround(abs_.xz + n.xz * h * 0.8, max(h, 16.0)).rgb, air);
    r.dir *= 1.0 - air;
  }
  return r;
}

/** Cosine-weighted part of the hemisphere around n that sees the sky. Exact for open ground and for convex slopes. */
fn ltSkyFraction(sky: vec3f, n: vec3f) -> f32 {
  let l = length(sky);
  let c = dot(sky, n);
  let k = mix(0.76, 1.0, smoothstep(0.70, 0.98, l));
  return clamp(max(c, k * (l * l + c) / (l + 1.0)), 0.0, 1.0);
}

fn ltAmbient(a: LtAround, n: vec3f) -> vec3f {
  let v = ltSkyFraction(a.sky, n);
  // The narrower the opening, the more the light comes from its middle: a deep valley is lit by the dark blue zenith.
  let nb = normalize(n + a.sky * (1.0 - length(a.sky)) * 4.0 + vec3f(0.0, 0.01, 0.0));
  let sky = skyIrradiance(nb) / max(0.5 + 0.5 * nb.y, 0.05);
  let around = a.radiance * clamp(1.0 + 2.2 * dot(a.dir, n), 0.4, 2.5);
  return sky * v + around * (PI * (1.0 - v));
}

// Interface --------------------------------------------------------------------------------------------------------------

/** 0..1 direct sun visibility at a point: near cascades plus terrain-scale shadow. n is the geometric normal. */
fn sunVisibility(rel: vec3f, n: vec3f, viewDepth: f32) -> f32 {
  let c = frame.viewProj * vec4f(curve(rel), 1.0);
  let px = abs(c.xy / max(abs(c.w), 1e-4) * vec2f(0.5, -0.5) + 0.5) * frame.renderSize;
  return ltSunVisibility(rel, rel + frame.camPos, n, n, ltNoise(min(px, vec2f(65000.0))));
}

/** Sun visibility from the terrain alone, cheap, works for any point in the air (fog, clouds, particles). */
fn terrainSunVisibility(abs_: vec3f) -> f32 {
  let s = ltShadowHeights(abs_.xz);
  return ltDisc((abs_.y - s.x) / max(s.y, 0.05));
}

/** Diffuse irradiance (klux) from sky and lit surroundings, already reduced by large-scale terrain occlusion. */
fn ambientLight(abs_: vec3f, n: vec3f) -> vec3f { return ltAmbient(ltAround(abs_, n), n); }

/** Reflected radiance (kcd/m2) from the environment. */
fn environment(abs_: vec3f, dir: vec3f, roughness: f32) -> vec3f {
  // Sky, blurred towards its average as the lobe widens. skyRadiance() is the cloudless sky, while the irradiance knows the
  // clouds: below a closed layer only the average is right.
  let up = normalize(vec3f(dir.x, max(dir.y, 0.02), dir.z));
  let wide = roughness * roughness;
  let clouds = frame.weather.cloudCover * (1.0 - smoothstep(frame.weather.cloudBase, frame.weather.cloudTop, abs_.y));
  var sky = skyRadiance(up);
  let blur = max(smoothstep(0.0, 0.7, wide), smoothstep(0.15, 0.85, clouds));
  if (blur > 0.0) { sky = mix(sky, skyIrradiance(up) / (PI * max(0.5 + 0.5 * up.y, 0.05)), blur); }
  // A cone through the terrain: soft reflections of valley walls and snow fields that are not on the screen.
  let spread = 0.05 + 0.5 * wide;
  var t = 5.0;
  var left = 1.0;
  var c = vec3f(0.0);
  for (var i = 0; i < 13; i++) {
    let p = abs_ + dir * t;
    if (p.y > 4400.0 && dir.y > 0.0) { break; }
    let foot = max(t * spread, 8.0);
    let s = ltGround(p.xz, foot);
    let a = left * smoothstep(0.35 * foot, -0.65 * foot, p.y - s.a);
    c += s.rgb * a;
    left -= a;
    if (left < 0.02) { break; }
    t *= 1.8;
  }
  return c + sky * left;
}
