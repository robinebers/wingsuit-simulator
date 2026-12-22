// skySpecular: what a mirror near the camera sees. Octahedral map over the whole sphere (y up), mips hold wider reflections.
//   VIEW     one of 16 interleaved sets of texels per frame: sky, coarse clouds, and the landscape as lit, hazy colour
//   PREFILTER  GGX lobes of growing width. Mip m is meant for perceptual roughness m / 6
#include "render/sky/common.wgsl"

/** Octahedral coordinates with y as the pole. The same functions are in api.wgsl for readers. */
fn octDir(uv: vec2f) -> vec3f {
  let e = uv * 2.0 - 1.0;
  var n = vec3f(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  let t = max(-n.y, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.z += select(t, -t, n.z >= 0.0);
  return normalize(n);
}

#if VIEW
#include "shaders/light.wgsl"
#include "shaders/world.wgsl"
#include "render/sky/cloud_light.wgsl"
@group(2) @binding(1) var envIn: texture_2d<f32>;
@group(2) @binding(2) var envOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(envOut));
  let old = textureLoad(envIn, id.xy, 0);
  let turn = (id.x & 3u) + 4u * (id.y & 3u);
  let all = frame.cut > 0.5 || old.a <= 0.0;
  if (!all && turn != (frame.index * 7u) % 16u) { textureStore(envOut, id.xy, old); return; }
  let dir = octDir((vec2f(id.xy) + 0.5) / size);
  let c = dot(dir, frame.sunDir);

  // Landscape: walk along the height raster with growing steps.
  var hit = -1.0;
  if (dir.y < 0.35) {
    var t = 30.0;
    for (var i = 0; i < 30; i++) {
      let p = frame.camPos + dir * t;
      if (p.y > 4400.0 && dir.y >= 0.0) { break; }
      let h = groundHeightLod(p.xz, max(t * 0.05, 16.0));
      if (p.y - t * t * CURVE < h) { hit = t; break; }
      t += max((p.y - h) * 0.7, t * 0.06 + 10.0);
      if (t > 60000.0) { break; }
    }
  }
  var lum = skyRadiance(dir);
  if (hit > 0.0) {
    let p = frame.camPos + dir * hit;
    let n = groundNormal(p.xz, max(hit * 0.04, 24.0));
    let g = vec3f(p.x, groundHeightLod(p.xz, 24.0) + 6.0, p.z);
    let albedo = groundColor(p.xz, max(hit * 0.04, 8.0));
    let lit = sunLight(g) * terrainSunVisibility(g) * max(dot(n, frame.sunDir), 0.0) + ambientLight(g, n);
    let air = airAt(0.0005 * (p.y + frame.camPos.y));
    let tr = exp(-airExtinction(air) * hit * 0.001);
    lum = albedo * lit / PI * tr + skyRadiance(normalize(vec3f(dir.x, max(dir.y, 0.03), dir.z))) * (1.0 - tr);
  } else if (dir.y < 0.0) {
    lum = skyRadiance(normalize(vec3f(dir.x, 0.0, dir.z)));
  }

  // Clouds from the light volume.
  var l: CloudSky;
  l.sun = skyClearSun(vec3f(0.0, 2950.0, 0.0));
  l.up = vec3f(skySH[0].w, skySH[1].w, skySH[2].w);
  l.down = vec3f(skySH[3].w, skySH[4].w, skySH[5].w);
  l.peak = min(phaseMie(multiScatterLut, sLinearClamp, c, 0.0), vec3f(4.0));
  l.broad = henyey(c, 0.62) * 0.75 + henyey(c, -0.12) * 0.25;
  var tr = 1.0;
  var cloud = vec3f(0.0);
  if (frame.weather.cloudCover > 0.0) {
    let far = select(30000.0, hit, hit > 0.0);
    var t = 0.0;
    var ds = 20.0;
    for (var k = 0; k < 34; k++) {
      let p = frame.camPos + dir * (t + ds * 0.5);
      if (t > far || tr < 0.01 || (dir.y > 0.0 && p.y > skyU.volY.w) || (dir.y < 0.0 && p.y < skyU.volY.x)) { break; }
      if (p.y < skyU.volY.w && p.y > skyU.volY.x) {
        let uvw = volumeUvw(p);
        let e = textureSampleLevel(lightB, sLinearClamp, uvw, 0.0);
        if (e.g > 0.002) {
          let seg = exp(-e.g * EXT_SCALE * ds);
          cloud += tr * (1.0 - seg) * (cloudRadiance(l, decodeTau(textureSampleLevel(lightA, sLinearClamp, uvw, 0.0).rgb), -log(max(e.b, 0.0025)) / TAU_K, e.r, 0.6, 2.0) + flashRadiance(p));
          tr *= seg;
        }
      }
      t += ds;
      ds *= 1.16;
    }
  }
  let now = cloud + lum * tr;
  textureStore(envOut, id.xy, vec4f(select(mix(old.rgb, now, 0.5), now, all), 1.0));
}
#endif

#if PREFILTER
@group(2) @binding(1) var srcTex: texture_2d<f32>;
@group(2) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
fn octUv(n: vec3f) -> vec2f {
  let p = n.xz / (abs(n.x) + abs(n.y) + abs(n.z));
  let s = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select((1.0 - abs(p.yx)) * s, p, n.y >= 0.0) * 0.5 + 0.5;
}
const MIP = @{MIP}.0;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = octDir((vec2f(id.xy) + 0.5) / vec2f(textureDimensions(dstTex)));
  let rough = MIP / 6.0;
  let a2 = pow(rough, 4.0);
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
  let tx = normalize(cross(up, n));
  let ty = cross(n, tx);
  var sum = vec3f(0.0);
  var w = 0.0;
  // The view is the normal, as usual for prefiltered maps. The source is the unfiltered map.
  for (var i = 0; i < 48; i++) {
    let u = (f32(i) + 0.5) / 48.0;
    let ph = f32(i) * 2.39996323;
    let ch = sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u));
    let sh = sqrt(max(0.0, 1.0 - ch * ch));
    let h = tx * (cos(ph) * sh) + ty * (sin(ph) * sh) + n * ch;
    let r = 2.0 * ch * h - n;
    let nl = dot(n, r);
    if (nl > 0.0) { sum += textureSampleLevel(srcTex, sLinearClamp, octUv(r), 0.0).rgb * nl; w += nl; }
  }
  textureStore(dstTex, id.xy, vec4f(sum / max(w, 1e-3), 1.0));
}
#endif
