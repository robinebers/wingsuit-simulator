#include "shaders/frame.wgsl"
// Physical model of the clear atmosphere. Tables are passed in, so look-up passes and the public api share it.
//
// Lengths in kilometres, altitudes above sea level. Air is computed at four wavelengths (440, 510, 560, 620 nm) and converted to
// linear sRGB klux at the end by AIR_RGB, which also holds the solar spectrum. Wavelengths and matrix are fitted to a 48-band
// model (tools/tests/sky/spectral.py): 0.1 % rms error for sky light, 0.7 % for sunlight down to 3 degrees elevation.
// 320 DU ozone and clean alpine aerosol: optical depth 0.085 at sea level, 0.05 in the valley, almost none at 4,000 m.
// frame.weather.haze multiplies the aerosol.

const ATM_PI = 3.14159265358979;
const ATM_GROUND = 6360.0;
const ATM_TOP = 6460.0;
const ATM_HR = 8.0;
const ATM_HM = 1.35;
const RAY4 = vec4f(3.3100e-2, 1.8338e-2, 1.2615e-2, 8.396e-3);
const MIE4 = vec4f(8.4153e-2, 6.9457e-2, 6.1505e-2, 5.3882e-2);
const OZO4 = vec4f(9.07e-5, 9.183e-4, 2.4454e-3, 2.1439e-3);
const MIE_ALBEDO = 0.94;
const AIR_RGB = mat4x3f(vec3f(10.3576, -10.8009, 110.0049), vec3f(-62.2170, 61.8234, 39.5911), vec3f(40.2236, 83.7758, -18.6905), vec3f(156.3978, -5.3587, -3.9765));
// Extinction per sRGB channel, for dimming the colour of things seen through the air.
const RAY_EXT = vec3f(6.681e-3, 1.5474e-2, 3.2118e-2);
const MIE_EXT = vec3f(5.371e-2, 6.147e-2, 8.974e-2);
const OZO_EXT = vec3f(2.668e-3, 1.406e-3, 0.0);
const ATM_ALBEDO = 0.20;

struct Air { rayleigh: f32, mie: f32, ozone: f32 }
fn airAt(h: f32) -> Air {
  let y = max(h, 0.0);
  return Air(exp(-y / ATM_HR), exp(-y / ATM_HM) * frame.weather.haze, max(0.0, 1.0 - abs(y - 25.0) / 15.0));
}
fn airExtinction4(a: Air) -> vec4f { return RAY4 * a.rayleigh + MIE4 * a.mie + OZO4 * a.ozone; }
fn airExtinction(a: Air) -> vec3f { return RAY_EXT * a.rayleigh + MIE_EXT * a.mie + OZO_EXT * a.ozone; }
/** Radiometric result at the four wavelengths to linear sRGB, for sunlight outside the atmosphere = 1. klux or kcd/m2. */
fn airRgb(v: vec4f) -> vec3f { return max(AIR_RGB * v, vec3f(0.0)); }

fn phaseRayleigh(c: f32) -> f32 { return 3.0 / (16.0 * ATM_PI) * (1.0 + c * c); }
fn henyey(c: f32, g: f32) -> f32 { let k = max(1.0 + g * g - 2.0 * g * c, 1e-6); return (1.0 - g * g) / (4.0 * ATM_PI * k * sqrt(k)); }
/** Fine aerosol plus a little coarse dust, which makes the bright aureole around the sun. */
fn phaseAerosol(c: f32) -> f32 { return 0.94 * henyey(c, 0.68) + 0.06 * henyey(c, 0.93); }

/** Distance along a ray to the ground or, when it misses, to the top of the atmosphere. r is the distance to the centre. */
fn atmDistance(r: f32, mu: f32) -> vec2f {
  let c = r * r * (mu * mu - 1.0);
  let g = c + ATM_GROUND * ATM_GROUND;
  if (mu < 0.0 && g >= 0.0) { return vec2f(max(0.0, -r * mu - sqrt(g)), 1.0); }
  return vec2f(max(0.0, -r * mu + sqrt(max(0.0, c + ATM_TOP * ATM_TOP))), 0.0);
}

// Transmittance table, Bruneton's mapping: x from the zenith angle, y from the altitude.
fn transmittanceUv(h: f32, mu: f32) -> vec2f {
  let r = ATM_GROUND + max(h, 0.0005);
  let hh = sqrt(ATM_TOP * ATM_TOP - ATM_GROUND * ATM_GROUND);
  let rho = sqrt(max(0.0, r * r - ATM_GROUND * ATM_GROUND));
  let d = max(0.0, -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + ATM_TOP * ATM_TOP)));
  let dMin = ATM_TOP - r;
  return vec2f((d - dMin) / (rho + hh - dMin), rho / hh);
}
/** Inverse of transmittanceUv: altitude and cosine of the zenith angle. */
fn transmittanceParams(uv: vec2f) -> vec2f {
  let hh = sqrt(ATM_TOP * ATM_TOP - ATM_GROUND * ATM_GROUND);
  let rho = hh * uv.y;
  let r = sqrt(rho * rho + ATM_GROUND * ATM_GROUND);
  let dMin = ATM_TOP - r;
  let d = dMin + uv.x * (rho + hh - dMin);
  let mu = select((hh * hh - rho * rho - d * d) / (2.0 * r * d), 1.0, d == 0.0);
  return vec2f(r - ATM_GROUND, clamp(mu, -1.0, 1.0));
}
const TRANS_SIZE = vec2f(256.0, 64.0);
/** Transmittance (at the four wavelengths) from altitude h towards the zenith angle, with a planetary shadow edge half a sun wide. */
fn transmittance(t: texture_2d<f32>, s: sampler, h: f32, mu: f32) -> vec4f {
  let r = ATM_GROUND + max(h, 0.0);
  let horizon = -sqrt(max(0.0, 1.0 - (ATM_GROUND / r) * (ATM_GROUND / r)));
  let uv = transmittanceUv(h, max(mu, horizon));
  return textureSampleLevel(t, s, (uv * (TRANS_SIZE - 1.0) + 0.5) / TRANS_SIZE, 0.0) * smoothstep(-0.0047, 0.0047, mu - horizon);
}

// Multiple scattering table (Hillaire 2020): x from the sun's zenith angle, y from the altitude.
// The same texture carries the measured-by-theory phase functions of cloud droplets and rain (tools/tests/sky/mie.py) below it.
const MS_SIZE = vec2f(48.0, 32.0);
const MS_ATLAS = vec2f(1024.0, 38.0);
fn multiUv(h: f32, mu: f32) -> vec2f { return (vec2f(clamp((mu + 0.3) / 1.3, 0.0, 1.0), sqrt(clamp(h / 100.0, 0.0, 1.0))) * (MS_SIZE - 1.0) + 0.5) / MS_ATLAS; }
/**
 * Lorenz-Mie phase function (1/sr) at the cosine of the scattering angle. row 0: cloud droplets, row 1: rain.
 * The table is exact. Its users lift the glory and the rainbow a little (GLORY_LIFT, BOW_LIFT): eyes and cameras pick such faint
 * rings out by local contrast, which a tone curve flattens.
 */
fn phaseMie(t: texture_2d<f32>, s: sampler, c: f32, row: f32) -> vec3f {
  let a = acos(clamp(c, -1.0, 1.0)) / ATM_PI;
  return textureSampleLevel(t, s, vec2f((a * 1023.0 + 0.5) / MS_ATLAS.x, (34.0 + row * 3.0) / MS_ATLAS.y), 0.0).rgb;
}
fn multiScatter(t: texture_2d<f32>, s: sampler, h: f32, mu: f32) -> vec4f { return textureSampleLevel(t, s, multiUv(h, mu), 0.0); }
/** Sun illuminance in klux at altitude h (km) in clear air. */
fn clearSun(t: texture_2d<f32>, s: sampler, h: f32, mu: f32) -> vec3f { return airRgb(transmittance(t, s, h, mu)); }

// Sky view table. x: azimuth from the sun (the sky is symmetric), y: elevation, dense around the horizon.
// Upper half of the texture: light without the aerosol peak. Lower half: aerosol light, to be multiplied with phaseAerosol().
const SKY_SIZE = vec2f(160.0, 160.0);
fn horizonAngle(h: f32) -> f32 { return -acos(ATM_GROUND / (ATM_GROUND + max(h, 0.0005))); }
fn skyViewUv(h: f32, dir: vec3f, sunDir: vec3f) -> vec2f {
  let el = asin(clamp(dir.y, -1.0, 1.0));
  let hz = horizonAngle(h);
  let up = sqrt(max(0.0, el - hz) / (0.5 * ATM_PI - hz));
  let down = sqrt(max(0.0, hz - el) / (0.5 * ATM_PI + hz));
  let v = select(0.5 - 0.5 * down, 0.5 + 0.5 * up, el >= hz);
  let a = normalize(dir.xz + vec2f(1e-6, 0.0));
  let b = normalize(sunDir.xz + vec2f(1e-6, 0.0));
  return vec2f(acos(clamp(dot(a, b), -1.0, 1.0)) / ATM_PI, v);
}

const GLORY_LIFT = 2.3;
const BOW_LIFT = 4.0;
fn gloryLift(c: f32) -> f32 { return 1.0 + GLORY_LIFT * smoothstep(-0.9925, -0.9975, c); }

// Air perspective volume -------------------------------------------------------------------------------------------------
// One 3D texture with three sections along z, each AIR_SLICES deep; slice k ends at AIR_FAR * (k / (AIR_SLICES - 1))^4 metres.
//   0  rgb light scattered into the view ray (kcd/m2), a = sunlit rain on the way (for the rainbow)
//   1  rgb transmittance of air, haze, fog and rain
//   2  rgb light of the low clouds, a = their transmittance (coarse, for forward shaded things)
const AIR_SIZE = vec2f(160.0, 100.0);
const AIR_SLICES = 72.0;
const AIR_FAR = 160000.0;
fn airSlice(dist: f32) -> f32 { return sqrt(sqrt(clamp(dist / AIR_FAR, 0.0, 1.0))); }
fn airUvw(uv: vec2f, dist: f32, section: f32) -> vec3f {
  let xy = (clamp(uv, vec2f(0.0), vec2f(1.0)) * (AIR_SIZE - 1.0) + 0.5) / AIR_SIZE;
  return vec3f(xy, (section * AIR_SLICES + 0.5 + airSlice(dist) * (AIR_SLICES - 1.0)) / (3.0 * AIR_SLICES));
}

// Cloud shadow map -------------------------------------------------------------------------------------------------------
// Warped like all sky maps, over the plane y = SHADOW_REF seen along the sun's rays.
//   r optical depth through the whole layer, g and b elevation where a ray enters and leaves the cloud
const SHADOW_REF = 2600.0;
const SHADOW_THIN = 0.32;  // droplets scatter mostly forwards: that light still arrives as sunlight
/** Horizontal metres per metre of height along the sun's rays. */
fn sunSlope() -> vec2f { return frame.sunDir.xz / max(frame.sunDir.y, 0.05); }
fn cloudShadowUv(p: vec3f) -> vec2f {
  let q = p.xz + sunSlope() * (SHADOW_REF - p.y);
  return 0.5 + (0.5 / 4.2) * asinh((q - vec2f(-500.0, 900.0)) / 1950.0);
}
fn cloudShadowDepth(t: texture_2d<f32>, s: sampler, p: vec3f) -> f32 {
  let m = textureSampleLevel(t, s, cloudShadowUv(p), 0.0);
  return m.r * clamp((m.g - p.y) / max(m.g - m.b, 20.0), 0.0, 1.0);
}
