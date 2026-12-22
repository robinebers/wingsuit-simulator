// Deferred lighting: turns the G-buffer into radiance (kcd/m2). Alpha is free for the sky, see composite.wgsl.
#include "shaders/light.wgsl"
#include "shaders/weather.wgsl"
#include "render/lighting/shading.wgsl"

@group(2) @binding(0) var gAlbedo: texture_2d<f32>;
@group(2) @binding(1) var gNormal: texture_2d<f32>;
@group(2) @binding(2) var gMaterial: texture_2d<f32>;
@group(2) @binding(3) var gDepth: texture_depth_2d;
@group(2) @binding(4) var aoTex: texture_2d<f32>;
@group(2) @binding(5) var hdrOut: texture_storage_2d<rgba16float, write>;

fn unpackSurface(px: vec2u) -> Surface {
  let a = textureLoad(gAlbedo, px, 0);
  let m = textureLoad(gMaterial, px, 0);
  return Surface(a.rgb, octDecode(textureLoad(gNormal, px, 0).rg), m.r, a.a, shadeId(m), m.b, m.a, vec2f(0.0));
}

fn viewZ(c: vec2i) -> f32 {
  return linearDepth(textureLoad(gDepth, clamp(c, vec2i(0), vec2i(frame.renderSize) - 1), 0));
}

/**
 * Ambient visibility from the half-resolution buffer, taken only from neighbours at the same distance. Freshly uncovered
 * pixels have collected few frames yet and borrow from a wider ring.
 */
fn ambientOcclusion(uv: vec2f, z: f32) -> f32 {
  let size = ceil(frame.renderSize * 0.5);
  let st = uv * size - 0.5;
  let b = floor(st);
  let f = st - b;
  var sum = 0.0;
  var w = 0.0;
  var frames = 0.0;
  for (var i = 0; i < 4; i++) {
    let o = vec2f(f32(i & 1), f32(i >> 1));
    let s = textureLoad(aoTex, vec2u(clamp(b + o, vec2f(0.0), size - 1.0)), 0);
    let k = (mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y) + 0.02) / (0.004 + abs(s.g - z) / z);
    sum += s.r * k;
    w += k;
    frames = max(frames, s.b);
  }
  if (frames < 8.0) {
    let c = floor(uv * size);
    let share = w * (8.0 - frames) * 0.04;
    for (var i = 0; i < 8; i++) {
      let o = array<vec2f, 8>(vec2f(-2, -1), vec2f(1, -2), vec2f(2, 1), vec2f(-1, 2), vec2f(-3, 1), vec2f(-1, -3), vec2f(3, -1), vec2f(1, 3))[i];
      let s = textureLoad(aoTex, vec2u(clamp(c + o, vec2f(0.0), size - 1.0)), 0);
      let k = share * 0.004 / (0.004 + abs(s.g - z) / z);
      sum += s.r * k;
      w += k;
    }
  }
  return sum / w;
}

/** Walks the depth buffer towards the sun: finest shadows close by, and those of trees and houses beyond the cascades. */
fn contactShadow(relC: vec3f, z: f32, ng: vec3f, len: f32, rnd: f32, thick: f32) -> f32 {
  let a = relC + ng * (z * frame.pixelAngle * 1.6);
  let ca = frame.viewProj * vec4f(a, 1.0);
  let cb = frame.viewProj * vec4f(a + frame.sunDir * len, 1.0);
  if (cb.w < frame.near) { return 1.0; }
  let pa = vec3f((ca.xy / ca.w * vec2f(0.5, -0.5) + 0.5) * frame.renderSize, ca.z / ca.w);
  let pb = vec3f((cb.xy / cb.w * vec2f(0.5, -0.5) + 0.5) * frame.renderSize, cb.z / cb.w);
  for (var i = 0; i < 8; i++) {
    let q = mix(pa, pb, (f32(i) + rnd) / 8.0);
    if (any(q.xy < vec2f(0.0)) || any(q.xy >= frame.renderSize)) { break; }
    let d = textureLoad(gDepth, vec2u(q.xy), 0);
    if (d > q.z * 1.0008) {
      let behind = frame.near / q.z - frame.near / d;
      if (behind < thick) { return smoothstep(0.6, 1.0, (f32(i) + rnd) / 8.0); }
    }
  }
  return 1.0;
}

/** 1 when no ridge stands between a point and the lightning. A few steps through the coarse landscape do for a flash. */
fn flashClear(abs_: vec3f, rnd: f32) -> f32 {
  let to = frame.weather.lightningPos - abs_;
  let d = length(to);
  var clear = 1.0;
  for (var i = 0; i < 7; i++) {
    let t = d * pow((f32(i) + 0.4 + 0.6 * rnd) / 7.0, 1.7);
    let p = abs_ + to * (t / max(d, 1.0));
    clear = min(clear, smoothstep(-0.06, 0.06, (p.y - ltGround(p.xz, max(t * 0.08, 12.0)).a) / max(t, 30.0)));
  }
  return clear;
}

/** Radiance seen in a screen-space reflection, lit again from the G-buffer. a = 1 on a hit. */
fn screenReflection(relC: vec3f, dir: vec3f, z: f32, rnd: f32) -> vec4f {
  // Away from the camera a ray runs on to the horizon: steps are even on the screen, so distant peaks cost nothing extra.
  var len = 2.0e4;
  let toward = dot(dir, frame.camFwd);
  if (toward < 0.02) { len = min(z * 1.5 + 30.0, 0.9 * (z - frame.near) / max(-toward, 1e-3)); }
  let ca = frame.viewProj * vec4f(relC + dir * z * 0.002, 1.0);
  let cb = frame.viewProj * vec4f(relC + dir * len, 1.0);
  let pa = vec3f((ca.xy / ca.w * vec2f(0.5, -0.5) + 0.5) * frame.renderSize, ca.z / ca.w);
  let pb = vec3f((cb.xy / cb.w * vec2f(0.5, -0.5) + 0.5) * frame.renderSize, cb.z / cb.w);
  var lo = 0.0;
  for (var i = 0; i < 36; i++) {
    let s = pow((f32(i) + rnd) / 36.0, 1.35);
    let q = mix(pa, pb, s);
    if (any(q.xy < vec2f(0.0)) || any(q.xy >= frame.renderSize)) { break; }
    let d = textureLoad(gDepth, vec2u(q.xy), 0);
    if (d > q.z) {
      let behind = frame.near / q.z - frame.near / d;
      if (behind < 0.12 * frame.near / q.z + 2.0) {
        var hi = s;
        for (var k = 0; k < 6; k++) {
          let m = 0.5 * (lo + hi);
          let c = mix(pa, pb, m);
          if (textureLoad(gDepth, vec2u(c.xy), 0) > c.z) { hi = m; } else { lo = m; }
        }
        let c = vec2u(mix(pa, pb, hi).xy);
        let hitZ = linearDepth(textureLoad(gDepth, c, 0));
        if (hitZ > 1e5) { return vec4f(0.0); }
        let hs = unpackSurface(c);
        let hr = uncurve(rayTo(vec2f(c) + 0.5) * hitZ);
        let ha = hr + frame.camPos;
        let sun = sunLight(ha) * (max(dot(hs.normal, frame.sunDir), 0.0) * ltGroundSunVisibility(ha, hs.normal));
        let border = min(min(vec2f(c) * frame.invRenderSize, 1.0 - vec2f(c) * frame.invRenderSize), vec2f(0.08)) / 0.08;
        return vec4f(hs.albedo * (sun + ambientLight(ha, hs.normal) * hs.occlusion) / PI, border.x * border.y);
      }
    }
    lo = s;
  }
  return vec4f(0.0);
}

/** View ray through a pixel position with length 1 along the view axis. */
fn rayTo(px: vec2f) -> vec3f {
  let uv = px * frame.invRenderSize;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - frame.jitter;
  return frame.camFwd + frame.camRight * (ndc.x * frame.tanHalfFov.x) + frame.camUp * (ndc.y * frame.tanHalfFov.y);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let px = id.xy;
  if (any(px >= vec2u(frame.renderSize))) { return; }
  let depth = textureLoad(gDepth, px, 0);
  if (depth == 0.0) { textureStore(hdrOut, px, vec4f(0.0)); return; }

  let ray = rayTo(vec2f(px) + 0.5);
  let z = linearDepth(depth);
  let relC = ray * z;
  let rel = uncurve(relC);
  let abs_ = rel + frame.camPos;
  let dist = length(rel);
  let v = -normalize(rel);
  let l = frame.sunDir;
  let rnd = ltNoise(vec2f(px));

  var s = unpackSurface(px);
  applyWeather(&s, abs_, dist);
  let n = s.normal;
  let rough = clamp(s.roughness, 0.03, 1.0);

  let leafy = s.shade == SHADE_FOLIAGE || s.shade == SHADE_CANOPY;
  let through = select(0.0, s.translucency, s.shade == SHADE_FOLIAGE || s.shade == SHADE_CLOTH);
  let nlRaw = dot(n, l);
  let sunny = nlRaw > 0.0 || through > 0.0 || s.shade == SHADE_CANOPY;

  // Face normal from the depth buffer, along the smoother side in each direction. Only sunlight and the debug views need it.
  var ng = n;
  if (!leafy && (sunny || @{DEBUG})) {
    let c = vec2i(px);
    let zl = viewZ(c - vec2i(1, 0)); let zr = viewZ(c + vec2i(1, 0));
    let zu = viewZ(c - vec2i(0, 1)); let zd = viewZ(c + vec2i(0, 1));
    let rx = frame.camRight * (2.0 * frame.tanHalfFov.x * frame.invRenderSize.x);
    let ry = frame.camUp * (-2.0 * frame.tanHalfFov.y * frame.invRenderSize.y);
    let dx = select(ray * (z - zl) + rx * zl, ray * (zr - z) + rx * zr, abs(zr - z) < abs(z - zl));
    let dy = select(ray * (z - zu) + ry * zu, ray * (zd - z) + ry * zd, abs(zd - z) < abs(z - zu));
    let cr = cross(dy, dx);
    ng = normalize(select(-cr, cr, dot(cr, v) > 0.0) + n * 1e-20);
  }

  let nl = max(nlRaw, 0.0);
  let nv = max(dot(n, v), 1e-3);
  let h = normalize(v + l);
  let nh = max(dot(n, h), 0.0);
  let lv = dot(l, v);

  // Sun visibility. Light that comes through a leaf or a fabric is tested on its far side.
  var sun = vec3f(0.0);
  if (sunny) {
    var nb = ng;
    if (leafy) { nb = l * 3.0; } else if (nlRaw < 0.0) { nb = -ng; }
    // Bumps on a face that is turned away from the sun do not catch its light.
    let turned = select(1.0, smoothstep(-0.25, 0.06, dot(ng, l)), !leafy && through == 0.0);
    var vis = 0.0;
    if (turned > 0.0) {
      vis = ltSunVisibility(rel, abs_, normalize(ng + n), nb, rnd) * turned;
      if (vis > 0.0 && nlRaw > 0.0 && s.shade != SHADE_CANOPY) { vis *= contactShadow(relC, z, ng, z * 0.032, rnd.y, 0.012 * z + 0.02); }
    }
    if (vis > 0.0) { sun = sunLight(abs_) * vis; }
  }

  // Light from everywhere else.
  let ao = ambientOcclusion((vec2f(px) + 0.5) * frame.invRenderSize, z) * s.occlusion;
  let around = ltAround(abs_, n);
  var ambient = ltAmbient(around, n);
  var flash = Flash(vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  if (frame.weather.lightning > 0.001) {
    flash = lightningAt(abs_);
    // The whole cloud base lights up with it, and that glow casts no shadow.
    ambient += flash.klux * (0.45 * ltSkyFraction(around.sky, n));
    flash.klux *= flashClear(abs_, rnd.x);
  }

  let so = specularOcclusion(nv, ao, rough);
  let creased = bouncedAo(ao, s.albedo);
  var under = vec3f(0.0);
  if (through > 0.0) { under = ltAmbient(around, -n); }

  // Every model says what it needs of the expensive terms. They follow once, behind the switch: a copy in every case would make
  // the shader several times as long.
  var c = vec3f(0.0);
  var base = s.albedo;            // diffuseEon(): albedo, roughness and factor
  var matt = rough;
  var eon = vec3f(0.0);
  var f0 = vec3f(0.04);           // specularGGX(): reflectance, roughness, factor and limit
  var gloss = rough;
  var shine = 1.0;
  var peak = 1e9;
  var flashShine = 0.0;           // the same for lightning
  var flashGloss = 0.1;
  var mirror = vec3f(0.0);        // factor for environment()
  switch (s.shade) {
    case SHADE_SNOW: {
      // Thin snow answers like any rough ground, so that the edge of a snow patch is never a line. With growing strength grains
      // scatter light deep into the pack: a little brighter and bluer under a low sun, and a forward lobe when looking
      // towards the sun at a flat angle.
      let deep = smoothstep(0.15, 0.9, s.translucency);
      f0 = vec3f(mix(0.04, 0.02, deep));
      gloss = max(rough, 0.35);
      let low = deep * (1.0 - nl) * (1.0 - nl);
      let lobe = 1.0 + 0.12 * low + 1.1 * deep * pow(max(-lv, 0.0), 3.0) * pow(1.0 - nv, 2.0) * (1.0 - nl);
      matt = mix(rough, 0.3, deep);
      eon = mix(vec3f(1.0), vec3f(0.88, 0.95, 1.0), low) * (nl * lobe);
      if (dist < 90.0 && s.custom > 0.0) {
        let k = snowSparkle(abs_, h, n, dist * frame.pixelAngle) * s.custom * smoothstep(90.0, 40.0, dist);
        c += sun * (k * 1.6 * smoothstep(0.0, 0.1, nlRaw));
      }
      c += s.albedo * ambient * creased / PI + ambient * envBrdf(f0, rough, nv) * (so / PI);
      c += s.albedo * flash.klux * (max(dot(n, flash.dir), 0.0) / PI);
    }
    case SHADE_FOLIAGE: {
      // Needles and leaves: light arrives from both sides, what passes through is yellower and thrown forward.
      let leaf = pow(max(s.albedo, vec3f(0.001)), vec3f(0.75)) * vec3f(0.95, 1.12, 0.42);
      let front = clamp((nlRaw + 0.35) / 1.35, 0.0, 1.0);
      let back = clamp((0.4 - nlRaw) / 1.4, 0.0, 1.0);
      let glow = 0.35 + 2.6 * pow(max(-lv, 0.0), 5.0);
      c = sun * (s.albedo * front * front * (1.0 - 0.35 * through) + leaf * (through * back * glow)) / PI;
      f0 = vec3f(0.035);
      gloss = max(rough, 0.4);
      shine = 0.6;
      c += (s.albedo * ambient + leaf * under * (0.5 * through)) * creased / PI;
      c += s.albedo * flash.klux * (max(dot(n, flash.dir) + 0.3, 0.0) / 1.3 / PI);
    }
    case SHADE_CANOPY: {
      // The trees have solved leaf scattering and self-shadowing inside the crown, `custom` is what is left of the sun.
      c = sun * s.albedo * (s.custom / PI);
      shine = 0.0;
      c += s.albedo * ambient * creased / PI;
      c += s.albedo * flash.klux * ((0.3 + 0.2 * dot(n, flash.dir)) / PI);
    }
    case SHADE_CLOTH: {
      let front = max(nlRaw + 0.12, 0.0) / 1.12;
      let back = max(-nlRaw, 0.0) * (0.55 + 1.2 * pow(max(-lv, 0.0), 4.0));
      let hue = s.albedo * (0.35 + 0.65 * s.albedo / max(max(s.albedo.r, max(s.albedo.g, s.albedo.b)), 0.01));
      c = sun * (s.albedo * front * (1.0 - 0.5 * through) + hue * (through * back)) / PI;
      let fuzz = s.custom * 0.35;
      c += sun * (fuzz * sheenLobe(nh, nl, nv, max(rough, 0.3)) * nl);
      gloss = max(rough, 0.2);
      c += (s.albedo * ambient * (1.0 - 0.4 * through) + hue * under * (0.6 * through)) * creased / PI;
      c += ambient * (fuzz * 0.5 * pow(1.0 - nv, 3.0) * ao / PI);
      mirror = envBrdf(f0, rough, nv) * so;
      c += s.albedo * flash.klux * (max(dot(n, flash.dir), 0.0) / PI);
    }
    case SHADE_WATER: {
      let f = 0.02 + 0.98 * pow(1.0 - nv, 5.0) * (1.0 - 0.6 * rough);
      c = s.albedo * (sun * nl + ambient * ao) / PI * (1.0 - f);
      mirror = vec3f(f);
      f0 = vec3f(0.02);
      gloss = max(rough, 0.05);
      peak = 40.0;
      flashShine = 1.0;
    }
    case SHADE_ICE: {
      // Clear blue depth under a wet, uneven surface.
      let deep = s.translucency;
      base = pow(max(s.albedo, vec3f(0.01)), vec3f(1.0) + deep * vec3f(0.7, 0.2, 0.0));
      let low = deep * (1.0 - nl) * (1.0 - nl);
      matt = mix(rough, 0.2, deep);
      eon = vec3f(nl * (1.0 + 0.15 * low));
      c = base * ambient * creased / PI;
      f0 = vec3f(0.02);
      gloss = max(rough, 0.08);
      mirror = envBrdf(f0, rough, nv) * so;
      c += base * flash.klux * (max(dot(n, flash.dir), 0.0) / PI);
    }
    case SHADE_METAL: {
      f0 = s.albedo;
      gloss = max(rough, 0.06);
      mirror = envBrdf(f0, rough, nv) * so;
      flashShine = 1.0;
    }
    case SHADE_GLASS: {
      // A pane or a visor: both faces reflect, and albedo is what lies behind it (a curtain, a dark room, a face).
      let one = 0.05 + 0.95 * pow(1.0 - nv, 5.0);
      let f = 2.0 * one / (1.0 + one);
      c = s.albedo * (sun * nl + ambient * ao) * (0.85 * (1.0 - f) / PI);
      // Occlusion around a recessed window means the frame is mirrored instead of the sky, not that the pane goes black.
      mirror = vec3f(f * mix(1.0, so, 0.35));
      f0 = vec3f(0.08);
      gloss = max(rough, 0.04);
      peak = 60.0;
      flashShine = 1.0;
      flashGloss = 0.08;
    }
    default: {
      f0 = vec3f(0.08 * s.custom);
      eon = vec3f(nl);
      gloss = max(rough, 0.05);
      c = s.albedo * ambient * creased / PI;
      let dull = smoothstep(0.35, 0.55, rough);
      let k = envBrdf(f0, rough, nv) * so;
      c += ambient * k * (dull / PI);
      mirror = k * (1.0 - dull);
      c += s.albedo * flash.klux * (max(dot(n, flash.dir), 0.0) / PI);
      flashShine = 1.0;
      flashGloss = 0.15;
      if (s.shade == SHADE_EMISSIVE) { c += s.albedo * (s.custom * 8.0); }
    }
  }
  if (nl > 0.0 && any(sun > vec3f(0.0))) {
    c += sun * (diffuseEon(base, matt, nl, nv, lv) * eon + min(specularGGX(n, v, l, gloss, f0) * shine, vec3f(peak)));
  }
  if (frame.weather.lightning > 0.001 && flashShine > 0.0) { c += flash.klux * specularGGX(n, v, flash.dir, max(rough, flashGloss), f0); }
  if (any(mirror > vec3f(0.0))) {
    let water = s.shade == SHADE_WATER;
    var r = reflect(-v, n);
    if (water) { r = normalize(vec3f(r.x, max(r.y, 0.01), r.z)); }
    var seen = environment(abs_, r, rough);
    if (water && rough < 0.4) {
      let hit = screenReflection(relC, r, z, rnd.x);
      seen = mix(seen, hit.rgb, hit.a * (1.0 - smoothstep(0.15, 0.4, rough)));
    }
    c += seen * mirror;
  }
#if DEBUG
  c = debugView(px, c, s, n, ng, sun, ambient, ao, rel, z, around, rnd);
#endif
  textureStore(hdrOut, px, vec4f(clamp(c, vec3f(0.0), vec3f(60000.0)), 0.0));
}

#if DEBUG
fn debugView(px: vec2u, c: vec3f, s: Surface, n: vec3f, ng: vec3f, sun: vec3f, ambient: vec3f, ao: f32, rel: vec3f, z: f32, around: LtAround, rnd: vec2f) -> vec3f {
  let abs_ = rel + frame.camPos;
  switch (u32(light.shadowParams.z)) {
    case 1: { return vec3f(ao) * 12.0; }
    case 2: { return sun / 8.0; }
    case 3: { return ambient / 3.0; }
    case 4: { return (n * 0.5 + 0.5) * 12.0; }
    case 5: { return (ng * 0.5 + 0.5) * 12.0; }
    case 6: { return s.albedo * 20.0; }
    case 7: { // which cascade
      for (var i = 0u; i < 4u; i++) {
        if (light.cascadeTexel[i] <= 0.0) { continue; }
        let q = (light.cascadeViewProj[i] * vec4f(rel, 1.0)).xyz;
        if (max(abs(q.x), abs(q.y)) < 1.0 && q.z > 0.0 && q.z < 1.0) {
          let t = floor((q.xy * 0.5 + 0.5) * 64.0);
          let check = 0.75 + 0.25 * f32((i32(t.x) + i32(t.y)) & 1);
          return array<vec3f, 4>(vec3f(1.0, 0.25, 0.2), vec3f(0.3, 1.0, 0.3), vec3f(0.25, 0.45, 1.0), vec3f(1.0, 0.9, 0.2))[i] * check * (2.0 + 0.1 * dot(c, vec3f(0.33)) * 3.0);
        }
      }
      return c * 0.4;
    }
    case 8: { return around.radiance * 2.0; }
    case 9: { return vec3f(ltSkyFraction(around.sky, n)) * 12.0; }
    case 10: { return vec3f(ltGroundSunVisibility(abs_, n)) * 12.0; }
    case 11: { return vec3f(ltSunVisibility(rel, abs_, n, ng, rnd)) * 12.0; }
    case 12: { return ltGround(abs_.xz, 8.0).rgb; }
    case 13: { return environment(abs_, reflect(normalize(rel), n), 0.05); }
    case 14: { return vec3f(0.8) * (sun * max(dot(n, frame.sunDir), 0.0) + ambient * ao) / PI; } // white clay
    case 15: { // shading model: grey default, white snow, green foliage, orange cloth, blue water, cyan ice, yellow metal, black glass, red emissive, olive canopy
      return array<vec3f, 10>(vec3f(0.35), vec3f(1.0), vec3f(0.1, 0.6, 0.1), vec3f(1.0, 0.45, 0.1), vec3f(0.1, 0.25, 1.0), vec3f(0.2, 0.9, 1.0),
        vec3f(1.0, 0.9, 0.2), vec3f(0.02), vec3f(1.0, 0.05, 0.05), vec3f(0.35, 0.4, 0.05))[min(s.shade, 9u)] * (4.0 + 8.0 * s.translucency);
    }
    default: { return c; }
  }
}
#endif
