// Look-up tables of the clear atmosphere: transmittance and multiple scattering when the haze changes, the sky view all the time,
// each in parts.
#include "render/sky/common.wgsl"
#include "render/sky/atmosphere.wgsl"

@group(2) @binding(1) var outTex: texture_storage_2d<rgba16float, write>;
#if !TRANSMITTANCE
@group(2) @binding(2) var transTex: texture_2d<f32>;
#endif

#if TRANSMITTANCE
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(0u, skyU.every.w, 0u);
  let p = transmittanceParams(vec2f(id.xy) / (TRANS_SIZE - 1.0));
  let r = ATM_GROUND + p.x;
  let d = atmDistance(r, p.y).x;
  var od = vec4f(0.0);
  const N = 80.0;
  for (var i = 0.0; i < N; i += 1.0) {
    let a = i / N; let b = (i + 1.0) / N;
    let t0 = d * a * a; let t1 = d * b * b; // short steps in the dense air at the start
    let t = 0.5 * (t0 + t1);
    od += airExtinction4(airAt(sqrt(r * r + t * t + 2.0 * r * p.y * t) - ATM_GROUND)) * (t1 - t0);
  }
  textureStore(outTex, id.xy, exp(-od));
}

#endif

#if MULTI
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(skyU.every.w, 0u, 0u);
  if (any(vec2f(id.xy) >= MS_SIZE)) { return; }
  let uv = vec2f(id.xy) / (MS_SIZE - 1.0);
  let mus = uv.x * 1.3 - 0.3;
  let h = max(uv.y * uv.y * 100.0, 0.001);
  let r = ATM_GROUND + h;
  let sun = vec3f(sqrt(max(0.0, 1.0 - mus * mus)), mus, 0.0);
  var light = vec4f(0.0);
  var transfer = vec4f(0.0);
  const DIRS = 128.0;
  const STEPS = 32.0;
  for (var k = 0.5; k < DIRS; k += 1.0) {
    let ct = 1.0 - 2.0 * k / DIRS;
    let st = sqrt(1.0 - ct * ct);
    let ph = k * 10.166407384630519;
    let dir = vec3f(st * cos(ph), ct, st * sin(ph));
    let hit = atmDistance(r, dir.y);
    var tp = vec4f(1.0);
    for (var i = 0.0; i < STEPS; i += 1.0) {
      let a = i / STEPS; let b = (i + 1.0) / STEPS;
      let t0 = hit.x * a * a; let t1 = hit.x * b * b;
      let p = vec3f(0.0, r, 0.0) + dir * (0.5 * (t0 + t1));
      let rr = length(p);
      let air = airAt(rr - ATM_GROUND);
      let sca = RAY4 * air.rayleigh + MIE4 * MIE_ALBEDO * air.mie;
      let ext = airExtinction4(air);
      let seg = exp(-ext * (t1 - t0));
      let w = tp * sca * (1.0 - seg) / max(ext, vec4f(1e-9));
      light += w * transmittance(transTex, sLinearClamp, rr - ATM_GROUND, dot(p, sun) / rr) / (4.0 * ATM_PI);
      transfer += w;
      tp *= seg;
    }
    if (hit.y > 0.5) {
      let p = normalize(vec3f(0.0, r, 0.0) + dir * hit.x);
      light += tp * ATM_ALBEDO / ATM_PI * max(dot(p, sun), 0.0) * transmittance(transTex, sLinearClamp, 0.0, dot(p, sun));
    }
  }
  textureStore(outTex, id.xy, light / DIRS / (1.0 - transfer / DIRS));
}

#endif

#if SKYVIEW
@group(2) @binding(3) var multiTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = id0 + vec3u(skyU.turn.w, 0u, 0u);
  let uv = vec2f(id.xy) / (SKY_SIZE - 1.0);
  let h = max(frame.camPos.y * 0.001, 0.0005);
  let r = ATM_GROUND + h;
  let hz = horizonAngle(h);
  let k = uv.y * 2.0 - 1.0;
  // Texels exactly on the horizon belong to the sky.
  let el = select(hz + k * k * (0.5 * ATM_PI - hz), hz - k * k * (0.5 * ATM_PI + hz), k < 0.0);
  let az = uv.x * ATM_PI;
  let dir = vec3f(cos(el) * cos(az), sin(el), cos(el) * sin(az));
  let sun = vec3f(sqrt(max(0.0, 1.0 - frame.sunDir.y * frame.sunDir.y)), frame.sunDir.y, 0.0);
  let pr = phaseRayleigh(dot(dir, sun));
  let hit = atmDistance(r, dir.y);
  var lum = vec4f(0.0);
  var mie = vec4f(0.0);
  var tp = vec4f(1.0);
  const N = 40.0;
  for (var i = 0.0; i < N; i += 1.0) {
    let a = i / N; let b = (i + 1.0) / N;
    let t0 = hit.x * a * a; let t1 = hit.x * b * b;
    let p = vec3f(0.0, r, 0.0) + dir * (0.5 * (t0 + t1));
    let rr = length(p);
    let air = airAt(rr - ATM_GROUND);
    let ext = airExtinction4(air);
    let seg = exp(-ext * (t1 - t0));
    let w = tp * (1.0 - seg) / max(ext, vec4f(1e-9));
    let mus = dot(p, sun) / rr;
    let ts = transmittance(transTex, sLinearClamp, rr - ATM_GROUND, mus);
    let ms = multiScatter(multiTex, sLinearClamp, rr - ATM_GROUND, mus);
    lum += w * (RAY4 * air.rayleigh * (pr * ts + ms) + MIE4 * MIE_ALBEDO * air.mie * ms);
    mie += w * MIE4 * MIE_ALBEDO * air.mie * ts;
    tp *= seg;
  }
  if (hit.y > 0.5) {
    let n = normalize(vec3f(0.0, r, 0.0) + dir * hit.x);
    let mus = dot(n, sun);
    lum += tp * ATM_ALBEDO / ATM_PI * (max(mus, 0.0) * transmittance(transTex, sLinearClamp, 0.0, mus) + ATM_PI * multiScatter(multiTex, sLinearClamp, 0.0, mus));
  }
  textureStore(outTex, id.xy, vec4f(airRgb(lum), 1.0));
  textureStore(outTex, id.xy + vec2u(0u, u32(SKY_SIZE.y)), vec4f(airRgb(mie), 1.0));
}
#endif
