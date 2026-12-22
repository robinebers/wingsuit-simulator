#include "render/sky/atmosphere.wgsl"
// Owner: sky. Included through shaders/light.wgsl. Works in every shader stage. Units: klux and kcd/m2. See docs/assets/sky.md.

/** Sun illuminance (klux) at abs in clear air. */
fn skyClearSun(abs_: vec3f) -> vec3f {
  return clearSun(transmittanceLut, sLinearClamp, abs_.y * 0.001, frame.sunDir.y);
}

/** The same at the camera, from the probe: one value for the whole frame. */
fn sunAtCamera() -> vec3f { return vec3f(skySH[6].w, skySH[7].w, skySH[8].w); }

/** 0..1 sunlight left after passing the clouds. */
fn cloudShadow(abs_: vec3f) -> f32 { return exp(-SHADOW_THIN * cloudShadowDepth(cloudShadowTex, sLinearClamp, abs_)); }

/** Sun illuminance (klux) reaching abs, after the atmosphere and clouds. Terrain and cascade shadows are separate. */
fn sunLight(abs_: vec3f) -> vec3f { return skyClearSun(abs_) * cloudShadow(abs_); }

/** Sky radiance (kcd/m2) in a direction, no sun disc, no clouds. */
fn skyRadiance(dir: vec3f) -> vec3f {
  let uv = (skyViewUv(frame.camPos.y * 0.001, dir, frame.sunDir) * (SKY_SIZE - 1.0) + 0.5) / vec2f(SKY_SIZE.x, SKY_SIZE.y * 2.0);
  let air = textureSampleLevel(skyViewLut, sLinearClamp, uv, 0.0).rgb;
  let dust = textureSampleLevel(skyViewLut, sLinearClamp, uv + vec2f(0.0, 0.5), 0.0).rgb;
  return air + dust * phaseAerosol(dot(dir, frame.sunDir));
}

/** Irradiance (klux) of the unobstructed sky on a surface facing n, average clouds included. No light from the ground. */
fn skyIrradiance(n: vec3f) -> vec3f {
  let e = skySH[0].rgb + skySH[1].rgb * n.y + skySH[2].rgb * n.z + skySH[3].rgb * n.x
    + skySH[4].rgb * (n.x * n.y) + skySH[5].rgb * (n.y * n.z) + skySH[6].rgb * (3.0 * n.z * n.z - 1.0)
    + skySH[7].rgb * (n.x * n.z) + skySH[8].rgb * (n.x * n.x - n.y * n.y);
  return max(e, vec3f(0.0));
}

/** Screen position of a camera-relative point for the air volume. */
fn airScreen(rel: vec3f) -> vec2f {
  let c = frame.viewProjNoJitter * vec4f(curve(rel), 1.0);
  return c.xy / max(c.w, 1e-4) * vec2f(0.5, -0.5) + 0.5;
}

/** Colour of sunlit rain in a view direction per unit of rain on the way: the two rainbows and the bright inside of the bow. */
fn rainbow(dir: vec3f) -> vec3f { return BOW_LIFT * phaseMie(multiScatterLut, sLinearClamp, dot(dir, frame.sunDir), 1.0); }

/** Adds air, haze, fog, rain and clouds between the camera and rel. */
fn applyAtmosphere(color: vec3f, rel: vec3f) -> vec3f {
  let d = length(rel);
  let uv = airScreen(rel);
  let s = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, d, 0.0), 0.0);
  let t = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, d, 1.0), 0.0).rgb;
  let c = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, d, 2.0), 0.0);
  var bow = vec3f(0.0);
  if (s.a > 0.0) { bow = s.a * rainbow(rel / max(d, 1e-3)) * sunAtCamera(); }
  return (color * t + s.rgb + bow) * c.a + c.rgb;
}
