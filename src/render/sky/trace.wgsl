// View rays through the low clouds and the cirrus, one per block of 3x3 pixels (4x4 inside a cloud), another pixel every frame.
#include "shaders/light.wgsl"
#include "render/sky/cloud_light.wgsl"
#include "shaders/noise.wgsl"
#include "render/sky/ray_layer.wgsl"

@group(2) @binding(1) var gDepth: texture_depth_2d;
@group(2) @binding(2) var outColor: texture_storage_2d<rgba16float, write>; // premultiplied light, a = transmittance
@group(2) @binding(3) var outDist: texture_storage_2d<rg16float, write>;    // mean cloud distance, scene distance
@group(2) @binding(4) var cirrusTex: texture_2d<f32>;
@group(2) @binding(5) var tilesA: texture_2d<f32>;   // where this ray can meet cloud, see tiles.wgsl
@group(2) @binding(6) var tilesB: texture_2d<f32>;

const MAX_STEPS = 110;

/** Shadow of the pilot on the cloud, with the penumbra of a real sun: sharp up close, gone after a few hundred metres. */
fn pilotShadow(rel: vec3f) -> f32 {
  let v = rel - frame.pilotRel;
  let along = -dot(v, frame.sunDir);
  if (along < 1.0 || along > 600.0) { return 1.0; }
  let off = length(v + frame.sunDir * along);
  let r = 0.95;
  let blur = along * frame.sunAngularRadius;
  let dark = min(1.0, (r * r) / max(blur * blur, 1e-4));
  return 1.0 - dark * smoothstep(r + blur, max(r - blur, 0.0) * 0.8, off);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec2f(id.xy) >= skyU.trace.xy)) { return; }
  let block = skyU.sunScale.w;
  let px = min(id.xy * u32(block) + vec2u(skyU.trace.zw), vec2u(frame.renderSize) - 1u);
  let uv = (vec2f(px) + 0.5) * frame.invRenderSize;
  let depth = textureLoad(gDepth, px, 0);
  let dir = rayDir(uv);
  let scene = select(linearDepth(depth) / max(dot(dir, frame.camFwd), 1e-3), 1e6, depth == 0.0);
  let bn = textureLoad(blueNoiseTex, id.xy & vec2u(127u), 0).r;
  let rnd = fract(bn + f32(frame.index % 1024u) * 0.61803398875);

  let bend = CURVE * dot(dir.xz, dir.xz);
  let span = layerSpan(frame.camPos.y, dir.y, max(bend, 1e-12), skyU.volY.x, skyU.volY.w);
  let end = min(min(span.y, scene), REACH);

  let c = dot(dir, frame.sunDir);
  var l: CloudSky;
  l.sun = clearSun(transmittanceLut, sLinearClamp, 2.95, frame.sunDir.y);
  l.up = vec3f(skySH[0].w, skySH[1].w, skySH[2].w);
  l.down = vec3f(skySH[3].w, skySH[4].w, skySH[5].w);
  l.peak = min(phaseMie(multiScatterLut, sLinearClamp, c, 0.0), vec3f(60.0)) * gloryLift(c);
  l.broad = henyey(c, 0.62) * 0.75 + henyey(c, -0.12) * 0.25;

  var light_ = vec3f(0.0);
  var tr = 1.0;
  var far = 0.0;
  var weight = 0.0;
  var steps = 0; var dense = 0; var leaps = 0;
  let ta = textureLoad(tilesA, id.xy / 8u, 0);
  let tb = textureLoad(tilesB, id.xy / 8u, 0);
  let stretch = array<vec2f, 4>(ta.xy, ta.zw, tb.xy, tb.zw);
  if (span.x < end && ta.x < end) {
    var part = 0;
    var t = max(span.x, stretch[0].x);
    let footK = frame.pixelAngle * 0.8 * block;
    var into = 0.0;                    // metres of cloud passed since the last clear stretch
    var src = vec3f(0.0);
    var stale = 1.0;                   // optical depth since the light was last computed
    for (var i = 0; i < MAX_STEPS; i++) {
      if (tr < 0.012) { break; }
      if (t > stretch[part].y) {
        part++;
        if (part > 3) { break; }
        t = max(t, stretch[part].x);
        into = 0.0;
      }
      if (t >= end) { break; }
      steps++;
      // Fine enough to resolve the surface of the cloud, coarser in the distance.
      let fine = max(t * 0.0030 * (1.0 + t / 6000.0), 1.4);
      // Steps grow with the depth inside the cloud, where less and less light comes from.
      let ds = min(max(fine, into * 0.07) * (1.0 + 1.5 * (1.0 - tr)), end - t + 0.01);
      let ts = t + ds * rnd;
      let rel = dir * ts;
      let p = vec3f(frame.camPos.x + rel.x, frame.camPos.y + rel.y + bend * ts * ts, frame.camPos.z + rel.z);
      let e = envAt(p.xz);
      let foot = max(ts * footK, 0.05);
      let body = cloudBody(p, e, foot);
      let inside = max(body.x, body.y);
      if (inside <= 0.0) {
        // The shape says roughly how far its surface is.
        t += max(ds * 1.5, clearStep(body) * (1.0 + 0.6 * saturate(t / 16000.0)));
        into = 0.0;
        continue;
      }
      let cl = cloudDetail(p, e, foot, body);
      if (cl.ext <= 0.0) { t += max(ds, -0.45 * cl.depth); leaps++; continue; }
      t += ds;
      into += ds;
      dense++;
      let od = cl.ext * ds;
      let seg = exp(-od);
      let w = tr * (1.0 - seg);
      stale += od;
      if (stale > 0.22 && w > 0.003) {
        stale = 0.0;
        // Sunlight: samples of the real density close by, the light volume beyond them.
        let uvw = volumeUvw(p);
        let near = clamp(ts * 0.010, 8.0, 60.0);
        let coarse = max(foot * 2.0, 7.0);
        var nearTau: f32;
        if (ts < 1400.0) {
          let d1 = cloudAt(p + frame.sunDir * near * 0.45, e, select(coarse, 1.2, ts < 260.0)).ext;
          let d2 = cloudAt(p + frame.sunDir * near * 1.5, e, coarse).ext;
          nearTau = (cl.ext * 0.15 + d1 * 0.75 + d2 * 1.3) * near;
        } else {
          nearTau = (cl.ext * 0.4 + cloudAt(p + frame.sunDir * near * 1.1, e, coarse).ext * 1.8) * near;
        }
        let beyond = textureSampleLevel(lightA, sLinearClamp, volumeUvw(p + frame.sunDir * near * 2.2), 0.0);
        let extra = textureSampleLevel(lightB, sLinearClamp, uvw, 0.0);
        let tau = decodeTau(beyond.rgb);
        let below = -log(max(extra.b, 0.0025)) / TAU_K;
        var shade = extra.r;
        if (c < -0.5) { shade *= pilotShadow(rel); }
        let toSun = tau.x + nearTau;
        // The angle of incidence shapes the lit surface; deep inside the light has forgotten it.
        let mu = mix(clamp((0.30 + cl.core * cl.depth) / (0.30 + toSun), 0.10, 1.0), 0.64, smoothstep(3.0, 16.0, toSun));
        src = cloudRadiance(l, vec3f(toSun, tau.y, tau.z), below, shade, mu, nearTau + max(tau.x - 1.8, 0.0)) + flashRadiance(p);
        // Inside, each thread shades the next one a little: the sheets get a bright and a dark side.
        let close_ = smoothstep(240.0, 70.0, ts);
        if (close_ > 0.0) { src *= mix(1.0, (0.50 + 1.05 * exp(-1.6 * nearTau)) * (0.45 + 1.10 * cl.lump), close_); }
        // Less light reaches the creases between the billows, on the shaded side too.
        src *= mix(0.62, 1.16, cl.bump);
      }
      light_ += src * w;
      far += ts * w;
      weight += w;
      tr *= seg;
    }
    if (tr < 0.012) { tr = 0.0; }
  }
  if (tr > 0.0 && depth == 0.0 && dir.y > 0.02 && frame.weather.cirrus > 0.0) {
    let ci = cirrusLight(dir, c, l.sun);
    light_ += ci.rgb * tr;
    let hit = 9300.0 / max(dir.y, 0.03);
    far += hit * tr * (1.0 - ci.a);
    weight += tr * (1.0 - ci.a);
    tr *= ci.a;
  }
#if COUNT_STEPS
  textureStore(outColor, id.xy, vec4f(f32(steps), f32(dense), f32(leaps), tr));
#else
  textureStore(outColor, id.xy, vec4f(light_, tr));
#endif
  textureStore(outDist, id.xy, vec4f(select(min(scene, 60000.0), far / max(weight, 1e-6), weight > 1e-4), min(scene, FARTHEST), 0.0, 0.0));
}

/** Thin ice clouds at 9.3 km. rgb = light (premultiplied), a = transmittance. */
fn cirrusLight(dir: vec3f, c: f32, sun: vec3f) -> vec4f {
  let h = 9300.0 - frame.camPos.y;
  let bend = CURVE * dot(dir.xz, dir.xz);
  let t = (-dir.y + sqrt(dir.y * dir.y + 4.0 * bend * h)) / (2.0 * max(bend, 1e-12));
  let p = frame.camPos.xz + dir.xz * t - frame.weather.drift * 2.6;
  let foot = t * frame.pixelAngle * 2.0 / max(dir.y, 0.05);
  let lod = log2(max(foot / (42000.0 / 1024.0), 1.0));
  let a = textureSampleLevel(cirrusTex, sTile, p / 42000.0, lod);
  let b = textureSampleLevel(cirrusTex, sTile, p.yx / 17000.0 + 0.37, lod + 1.3);
  let w = frame.weather.cirrus;
  let field = a.g * 0.65 + b.g * 0.35;
  let cover = smoothstep(1.02 - w * 0.95, 1.45 - w * 0.75, field + 0.35);
  let tau = cover * (0.12 + 0.75 * a.r * (0.5 + b.r)) * (0.35 + 0.65 * w) / max(dir.y, 0.12) * 0.42;
  let phase = 0.62 * henyey(c, 0.78) + 0.38 * henyey(c, 0.12) + 0.010 * exp(-pow((c - 0.9272) / 0.0028, 2.0)) * smoothstep(0.55, 0.95, a.b);
  let tr = exp(-tau);
  return vec4f(sun * 1.05 * (phase + 0.012) * (1.0 - tr) * smoothstep(0.02, 0.09, dir.y), mix(1.0, tr, smoothstep(0.02, 0.09, dir.y)));
}
