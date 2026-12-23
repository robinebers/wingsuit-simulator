// Fills the air volume: one ray per column through air, valley haze, fog, rain or snow and (coarsely) the low clouds, with
// shadows of ridges and clouds, which makes the light shafts. Layout in atmosphere.wgsl.
#include "shaders/weather.wgsl"
#include "render/sky/cloud_light.wgsl"
#include "render/lighting/shadow_edges.wgsl"

@group(2) @binding(1) var outTex: texture_storage_3d<rgba16float, write>;
@group(2) @binding(2) var outSky: texture_storage_2d<rgba16float, write>;  // correction of the sky view for haze and shadows
@group(2) @binding(3) var transTex: texture_2d<f32>;
@group(2) @binding(4) var multiTex: texture_2d<f32>;
@group(2) @binding(5) var cloudTex: texture_2d<f32>;
@group(2) @binding(6) var shadowL1: texture_2d<f32>;
@group(2) @binding(7) var shadowL2: texture_2d<f32>;
@group(2) @binding(8) var featTex: texture_2d<f32>;
@group(2) @binding(9) var<storage, read> sh: array<vec4f, 9>;
@group(2) @binding(10) var cloudMeanTex: texture_2d<f32>;
@group(2) @binding(11) var farTex: texture_2d<f32>;     // eng.targets.farthest

/**
 * Terrain shadow in the air from the lighting owner's shadow height maps (r: sun fully hidden below, g: fully free above).
 * `soft` widens the edge to the size of the piece of air that the sample stands for, otherwise it blinks while the camera moves.
 */
fn ridgeShadow(p: vec3f, soft: f32) -> f32 {
  let uv1 = (p.xz - frame.levels[1].origin) * frame.levels[1].invSize;
  let uv2 = (p.xz - frame.levels[2].origin) * frame.levels[2].invSize;
  let e1 = min(min(uv1.x, uv1.y), min(1.0 - uv1.x, 1.0 - uv1.y)) * 40.0;
  let e2 = min(min(uv2.x, uv2.y), min(1.0 - uv2.x, 1.0 - uv2.y)) * 20.0;
  var s = vec2f(-1e4);
  if (e1 < 1.0 && e2 > 0.0) { s = mix(s, shadowEdges(shadowL2, uv2), min(e2, 1.0)); }
  if (e1 > 0.0) { s = mix(s, shadowEdges(shadowL1, uv1), min(e1, 1.0)); }
  let half_ = max(0.5 * (s.y - s.x), soft);
  return smoothstep(-half_, half_, p.y - 0.5 * (s.x + s.y));
}

/** The last slice that a pixel around the column can ask for: behind the farthest surface there nothing is seen. */
fn lastSlice(id: vec2u, cosine: f32) -> u32 {
  let cell = frame.renderSize / (AIR_SIZE - 1.0);
  let at = vec2f(id) * cell;
  let lo = vec2u(max(at - cell - 1.0, vec2f(0.0)) / 16.0);
  let hi = vec2u(min(at + cell + 1.0, frame.renderSize - 1.0) / 16.0);
  var far = 0.0;
  for (var y = lo.y; y <= hi.y; y++) {
    for (var x = lo.x; x <= hi.x; x++) {
      let z = textureLoad(farTex, vec2u(x, y), 0).r;
      far = max(far, select(z, 1e6, z == 0.0));
    }
  }
  return min(u32(AIR_SLICES) - 1u, u32(ceil(airSlice(far / cosine) * (AIR_SLICES - 1.0))) + 1u);
}

struct Haze { dry: f32, mist: f32, ground: f32 }
/** Scattering coefficients (1/m) of valley haze and of fog droplets. */
fn hazeAt(p: vec3f, foot: f32) -> Haze {
  let f = textureSampleLevel(featTex, sLinearClamp, warp(p.xz), 0.0);
  let up = max(p.y - f.b, 0.0);                                     // above the valley floor
  if (up > 1500.0) { return Haze(0.0, 0.0, f.r); }
  let valley = smoothstep(150.0, 900.0, f.g - f.b);
  let q = vec3f(p.x - frame.weather.drift.x * 0.35, p.y * 1.7, p.z - frame.weather.drift.y * 0.35);
  let n = textureSampleLevel(shapeTex, sTile, q / 2600.0, max(0.0, log2(foot / 20.0)));
  // Overnight moisture trapped below the inversion: densest at the bottom, thinning out around 700 m above the floor.
  let pool = exp(-up / 330.0) * (0.55 + 0.9 * n.r) + 0.35 * exp(-up / 90.0);
  let dry = 3.4e-5 * mix(0.45, 1.0, valley) * pool * (0.55 + 0.45 * frame.weather.haze) * smoothstep(1500.0, 700.0, up);
  // Mist: a shallow sheet that follows the valley floor, breaking up at its top.
  let fog = frame.weather.fog;
  var mist = 0.0;
  let deep = 22.0 + 330.0 * fog * fog;
  if (fog > 0.0 && up < deep * 2.3) {
    let ground = p.y - f.r;
    let lump = textureSampleLevel(shapeTex, sTile, q * vec3f(1.0, 1.6, 1.0) / 760.0, max(0.0, log2(foot / 6.0)));
    let ceil_ = deep * (0.35 + 1.3 * lump.r) - up * 0.75 - max(ground, 0.0) * 0.25;
    mist = smoothstep(0.0, 0.45 * deep, ceil_) * (0.25 + 1.1 * lump.b) * valley * (2.2e-4 + 5.5e-3 * fog * fog);
  }
  return Haze(dry, mist, f.r);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec2f(id.xy) >= AIR_SIZE)) { return; }
  let ndc = vec2f(id.xy) / (AIR_SIZE - 1.0) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
  let dir = normalize(frame.camFwd + frame.camRight * ndc.x * frame.tanHalfFov.x + frame.camUp * ndc.y * frame.tanHalfFov.y);
  let bend = CURVE * dot(dir.xz, dir.xz);
  let c = dot(dir, frame.sunDir);
  let pr = phaseRayleigh(c);
  let pm = phaseAerosol(c);
  let ph = henyey(c, 0.72) * 0.75 + henyey(c, -0.15) * 0.25;
  let skyUp = vec3f(sh[0].w, sh[1].w, sh[2].w);
  let skyDown = vec3f(sh[3].w, sh[4].w, sh[5].w);
  let calm = 0.5 * (skyUp + skyDown);

  var l: CloudSky;
  l.up = skyUp;
  l.down = skyDown;
  l.peak = min(phaseMie(multiTex, sLinearClamp, c, 0.0), vec3f(8.0));
  l.broad = henyey(c, 0.62) * 0.75 + henyey(c, -0.12) * 0.25;
  l.sun = clearSun(transTex, sLinearClamp, 2.95, frame.sunDir.y);

  // Below a closed cloud deck the air is lit by what the clouds let through.
  let w = frame.weather;
  let deck = w.cloudCover * w.cloudCover * (3.0 - 2.0 * w.cloudCover);
  let thick = (w.cloudTop - w.cloudBase) * 0.045 * (1.0 + 2.5 * w.storm) * DIFFUSE_K;
  let under = mix(1.0, min(1.0, 2.4 * 0.71 / (thick + 1.42)), deck);

  var s4 = vec4f(0.0);         // air at the four wavelengths, with shadows and dimmed by haze
  var tp4 = vec4f(1.0);
  var clear = vec4f(0.0);      // clean air without shadows, what the sky view table contains
  var tpClear = vec4f(1.0);
  var s3 = vec3f(0.0);         // light from haze, fog and precipitation
  var tp = vec3f(1.0);
  var all = vec3f(0.0);        // s plus clouds
  var tc = 1.0;
  var rain = 0.0;
  var tHaze = 1.0;
  var t0 = 0.0;
  let depth = u32(AIR_SLICES);
  textureStore(outTex, vec3u(id.xy, 0u), vec4f(0.0));
  textureStore(outTex, vec3u(id.xy, depth), vec4f(1.0));
  textureStore(outTex, vec3u(id.xy, 2u * depth), vec4f(0.0, 0.0, 0.0, 1.0));
  var buried = 0;
  let last = lastSlice(id.xy, dot(dir, frame.camFwd));
  for (var k = 1u; k < depth; k++) {
    let a = f32(k) / (AIR_SLICES - 1.0);
    let t1 = AIR_FAR * a * a * a * a;
    let full = t1 - t0;
    // Several samples where shadow edges cross the slice; one where the air is plain: far away and high up.
    let top = frame.camPos.y + dir.y * t0 + bend * t0 * t0;
    var sub = select(clamp(i32(full / 170.0) + 1, 1, 3), 1, t0 > 45000.0 || top > 6500.0);
    // Two slices below the ground or behind all surfaces nothing is seen any more: keep the last values, for things that reach out from there.
    if (buried > 2 || k > last) { sub = 0; }
    let dt = full / f32(sub);
    for (var j = 0; j < sub; j++) {
      let t = t0 + (f32(j) + 0.5) * dt;
      let p = vec3f(frame.camPos.x + dir.x * t, frame.camPos.y + dir.y * t + bend * t * t, frame.camPos.z + dir.z * t);
      let h = p.y * 0.001;
      let air = airAt(h);
      let ext = airExtinction(air) * 1e-3;
      let ext4 = airExtinction4(air) * 1e-3;
      let ts = transmittance(transTex, sLinearClamp, h, frame.sunDir.y);
      let ms = multiScatter(multiTex, sLinearClamp, h, frame.sunDir.y);
      let ray = RAY4 * air.rayleigh * 1e-3;
      let mie = MIE4 * MIE_ALBEDO * air.mie * 1e-3;

      let segClear = exp(-ext4 * dt);
      clear += tpClear * (1.0 - segClear) / ext4 * ((ray * pr + mie * pm) * ts + (ray + mie) * ms);
      tpClear *= segClear;

      var vis = 1.0;
      if (p.y < 9000.0) {
        let wide = smoothstep(120.0, 900.0, dt);
        var cloudVis = 1.0;
        if (wide < 1.0) { cloudVis = exp(-SHADOW_THIN * cloudShadowDepth(cloudTex, sLinearClamp, p)); }
        if (wide > 0.0) {
          let mean = textureSampleLevel(cloudMeanTex, sLinearClamp, cloudShadowUv(p), 0.0).r;
          cloudVis = mix(cloudVis, mix(mean, 1.0, smoothstep(w.cloudBase, w.cloudTop, p.y)), wide);
        }
        vis = ridgeShadow(p, 0.10 * dt) * cloudVis;
      }
      let low = mix(under, 1.0, smoothstep(w.cloudBase - 100.0, w.cloudTop, p.y));
      var haze = Haze(0.0, 0.0, -1000.0);
      if (p.y < 4400.0 && t < 60000.0) { haze = hazeAt(p, max(t * 0.006, 4.0)); }
      if (j == sub - 1 && p.y < haze.ground - 60.0 - t * 0.02) { buried++; }
      var wet = 0.0;
      if (w.precipitation > 0.0 && t < 40000.0 && p.y < 5800.0) {
        // Above the deck only a few flakes drift in the sun, and none where there is no cloud left to drop them.
        wet = precipitationAt(p) * mix(1.0, 0.05, smoothstep(0.0, 450.0, p.y - w.cloudTop)) * smoothstep(5800.0, 4700.0, p.y);
      }
      let snow = frozenAt(p.y);
      let fall = wet * mix(1.1e-3, 7.0e-3, snow);

      let dryTint = vec3f(0.86, 0.98, 1.16);
      let add = haze.dry * dryTint + haze.mist + fall;
      let total = ext + add;
      let grey = dot(add, vec3f(0.333));
      let total4 = ext4 + grey;
      let seg4 = exp(-total4 * dt);
      let air4 = tp4 * (1.0 - seg4) / total4 * ((ray * pr + mie * pm) * ts * vis + (ray + mie) * ms * low);
      let direct = airRgb(ts) * vis;
      let soft = calm * low;
      var src = direct * ((haze.dry * dryTint) * pm + haze.mist * ph + fall * precipitationPhase(c, snow)) + (haze.dry * dryTint + haze.mist * 1.1 + fall) * soft;
      if (w.lightning > 0.0) { src += flashRadiance(p) * (add + ext) * 0.35; }
      let seg = exp(-total * dt);
      let more = tp * (1.0 - seg) / total * src;
      s4 += air4;
      s3 += more;
      rain += dot(tp, vec3f(0.333)) * vis * wet * (1.0 - snow) * 1.1e-3 * dt;

      // The clouds as smooth volumes, only to veil things that are drawn after them.
      var segCloud = 1.0;
      var cloud = vec3f(0.0);
      if (w.cloudCover > 0.0 && p.y > skyU.volY.x && p.y < skyU.volY.w && tc > 0.002) {
        let uvw = volumeUvw(p);
        let e = textureSampleLevel(lightB, sLinearClamp, uvw, 0.0);
        let ce = e.g * EXT_SCALE;
        if (ce > 1e-4) {
          let la = textureSampleLevel(lightA, sLinearClamp, uvw, 0.0);
          segCloud = exp(-ce * dt);
          cloud = cloudRadiance(l, decodeTau(la.rgb), -log(max(e.b, 0.0025)) / TAU_K, e.r, 0.6, 2.0) + flashRadiance(p);
        }
      }
      all += tc * (airRgb(air4) + more + tp * (1.0 - segCloud) * cloud);
      tc *= segCloud;
      tp *= seg;
      tp4 *= seg4;
      tHaze *= exp(-grey * dt);
    }
    t0 = t1;
    let s = airRgb(s4) + s3;
    textureStore(outTex, vec3u(id.xy, k), vec4f(s, rain));
    textureStore(outTex, vec3u(id.xy, depth + k), vec4f(tp, 1.0));
    textureStore(outTex, vec3u(id.xy, 2u * depth + k), vec4f(max(all - s * tc, vec3f(0.0)), tc));
  }
  textureStore(outSky, id.xy, vec4f(AIR_RGB * (s4 - tHaze * clear) + s3, tHaze));
}
