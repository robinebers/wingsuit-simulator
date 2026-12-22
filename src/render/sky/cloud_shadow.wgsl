// Optical depth of the low clouds along the sun's rays, a part of the rows per frame. Read by cloudShadow() in api.wgsl.
//   MEAN  average light that passes over 8 x 8 texels, an eighth per frame: for haze samples that stand for kilometres of air
#if MEAN
#include "render/sky/common.wgsl"
#include "render/sky/atmosphere.wgsl"
@group(2) @binding(1) var srcTex: texture_2d<f32>;
@group(2) @binding(2) var outTex: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = vec2u(id0.x, id0.y + skyU.turn.z % 8u * (textureDimensions(outTex).y / 8u));
  var s = 0.0;
  for (var i = 0u; i < 16u; i++) { s += exp(-SHADOW_THIN * textureLoad(srcTex, id * 8u + vec2u(i & 3u, i >> 2u) * 2u + 1u, 0).r); }
  textureStore(outTex, id, vec4f(s / 16.0, 0.0, 0.0, 1.0));
}
#else
#include "render/sky/clouds.wgsl"
#include "render/sky/atmosphere.wgsl"
@group(2) @binding(1) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = vec2u(id0.x, spreadRow(id0.y, 8u, skyU.turn.z, skyU.every.z));
  let size = vec2f(textureDimensions(outTex));
  let q = unwarp((vec2f(id) + 0.5) / size);
  let slope = sunSlope();
  let sinEl = max(frame.sunDir.y, 0.05);
  let foot = max(warpCell(q, size.x), 14.0);
  let bottom = skyU.volY.y;
  var y = skyU.volY.w;
  var tau = 0.0;
  var front = -1.0;
  var back = frame.weather.cloudBase;
  for (var i = 0; i < 72; i++) {
    if (y <= bottom) { break; }
    let p = vec3f(q.x - slope.x * (SHADOW_REF - y), y, q.y - slope.y * (SHADOW_REF - y));
    let gap = decodeGap(textureSampleLevel(lightA, sLinearClamp, volumeUvw(p), 0.0).a);
    let dy = max(24.0, (skyU.volY.w - bottom) / 60.0);
    if (gap > 30.0) { y -= max(gap * sinEl, dy * 0.5); continue; }
    let ext = cloudAt(p, envAt(p.xz), foot).ext;
    if (ext > 0.0) {
      if (front < 0.0) { front = y + dy * 0.5; }
      back = y - dy * 0.5;
      tau += ext * dy / sinEl;
    }
    y -= dy;
  }
  if (front < 0.0) { front = frame.weather.cloudTop; back = frame.weather.cloudBase; }
  textureStore(outTex, id, vec4f(min(tau, 400.0), front, back, 1.0));
}
#endif
