// Puts sky, sun, air and clouds over the lit image. Cloud rays arrive for one pixel of every block; the history fills in the
// others, and where it is missing a depth-aware upsample does.
//
// Alpha of the lit image: 0, or the distance of the cloud that covers a surface. prep.wgsl moves such a pixel with the cloud.
#include "shaders/light.wgsl"
#include "render/sky/common.wgsl"

@group(2) @binding(1) var gDepth: texture_depth_2d;
@group(2) @binding(2) var hdr: texture_storage_2d<rgba16float, read_write>;
@group(2) @binding(3) var traceColor: texture_2d<f32>;
@group(2) @binding(4) var traceDist: texture_2d<f32>;
@group(2) @binding(5) var histColor: texture_2d<f32>;
@group(2) @binding(6) var histDist: texture_2d<f32>;
@group(2) @binding(7) var outColor: texture_storage_2d<rgba16float, write>;
@group(2) @binding(8) var outDist: texture_storage_2d<rg16float, write>;
@group(2) @binding(9) var skyFix: texture_2d<f32>;
@group(2) @binding(10) var tilesA: texture_2d<f32>;

/**
 * The cloud of a neighbouring ray as this pixel would see it. The ray ended on a surface `d.g` metres away and met its cloud at `d.r` on
 * average. When this pixel's surface is closer, only the part of the cloud in front of it counts; the cloud is taken as evenly
 * spread around its mean distance.
 */
fn adapt(c: vec4f, d: vec2f, here: f32) -> vec4f {
  if (here >= d.g || c.a > 0.999) { return c; }
  let first = max(2.0 * d.r - d.g, 0.0);
  let part = saturate((here - first) / max(d.g - first, 1.0));
  if (part >= 1.0) { return c; }
  let t = exp(log(max(c.a, 0.001)) * part);
  return vec4f(c.rgb / max(1.0 - c.a, 1e-4) * (1.0 - t), t);
}
/** Rays that ended on something nearer than this pixel's surface say nothing about the air behind it. */
fn trustRay(c: vec4f, d: vec2f, here: f32) -> f32 {
  return select(0.02 + 0.10 * d.g / here, 1.0, d.g >= here * 0.96 - 2.0 || c.a < 0.03);
}

/** Limb-darkened solar disc in kcd/m2, clipped to what the target can hold. */
fn sunDisc(dir: vec3f) -> vec3f {
  let a = frame.sunAngularRadius;
  let off = length(dir - frame.sunDir);
  let edge = frame.pixelAngle;
  if (off > a + edge) { return vec3f(0.0); }
  let r = min(off / a, 1.0);
  let mu = sqrt(1.0 - r * r);
  // Limb darkening per channel (Hestroffer and Magnan), normalised to keep the total illuminance.
  let limb = pow(vec3f(max(mu, 0.02)), vec3f(0.42, 0.50, 0.63)) * vec3f(1.21, 1.25, 1.315);
  return limb * smoothstep(a + edge * 0.5, a - edge * 0.5, off) / (PI * a * a);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(frame.renderSize))) { return; }
  let uv = (vec2f(id.xy) + 0.5) * frame.invRenderSize;
  let depth = textureLoad(gDepth, id.xy, 0);
  let dir = rayDir(uv);
  let scene = select(linearDepth(depth) / max(dot(dir, frame.camFwd), 1e-3), 1e6, depth == 0.0);
  let here = min(scene, FARTHEST);

  // Clouds of this frame from the four rays around the pixel, plus the range they span.
  let block = skyU.sunScale.w;
  let f = (vec2f(id.xy) - skyU.trace.zw) / block;
  let i0 = vec2i(floor(f));
  let fr = f - floor(f);
  let hi = vec2i(skyU.trace.xy) - 1;
  // Tiles without low cloud, and no cirrus behind the pixel: nothing to do.
  let tile = vec2i(id.xy) / i32(8.0 * block);
  let last = vec2i(ceil(skyU.trace.xy / 8.0)) - 1;
  let inTile = vec2f(id.xy) / (8.0 * block) - vec2f(tile);
  let side = vec2i(select(vec2f(-1.0), vec2f(1.0), inTile > vec2f(0.5)));
  let reachable = min(min(textureLoad(tilesA, tile, 0).x, textureLoad(tilesA, clamp(tile + side, vec2i(0), last), 0).x),
    min(textureLoad(tilesA, clamp(tile + vec2i(side.x, 0), vec2i(0), last), 0).x, textureLoad(tilesA, clamp(tile + vec2i(0, side.y), vec2i(0), last), 0).x));
  var cloud = vec4f(0.0, 0.0, 0.0, 1.0);
  var dist = min(scene, 60000.0);
  if (reachable < scene * 1.2 || (depth == 0.0 && dir.y > 0.0 && frame.weather.cirrus > 0.0)) {
  var sum = vec4f(0.0);
  dist = 0.0;
  var wsum = 0.0;
  var lo = vec4f(1e9);
  var up = vec4f(-1e9);
  var bestK = 0.0;
  let cen = vec2i(round(f));
  for (var y = -1; y != 2; y++) { for (var x = -1; x != 2; x++) {   // not written out by unroll.ts: that would be slower
    let q = clamp(cen + vec2i(x, y), vec2i(0), hi);
    let d = textureLoad(traceDist, q, 0).rg;
    let raw = textureLoad(traceColor, q, 0);
    let c = adapt(raw, d, here);
    let k = trustRay(raw, d, here);
    let off = abs(vec2f(cen + vec2i(x, y)) - f);
    let w = (max(0.0, 1.0 - off.x) * max(0.0, 1.0 - off.y) + 0.002) * k;
    sum += c * w; dist += min(d.r, scene) * w; wsum += w;
    if (k > 0.5) { lo = min(lo, c); up = max(up, c); }
    bestK = max(bestK, k);
  } }
  cloud = sum / wsum;
  dist /= wsum;
  let matched = bestK > 0.5;
  if (!matched) { lo = cloud; up = cloud; }

  // History, followed along the mean cloud distance.
  // The view ray is straight on the screen, where the earth's curvature is already applied: take it out before projecting again.
  let rel = uncurve(dir * min(dist, 60000.0));
  let drift = vec3f(frame.weather.windDir.x, 0.0, frame.weather.windDir.y) * frame.weather.windSpeed * frame.dt;
  let pc = frame.prevViewProj * vec4f(curve(rel + frame.camDelta - drift), 1.0);
  let prevUv = pc.xy / pc.w * vec2f(0.5, -0.5) + 0.5 + frame.prevJitter * vec2f(0.5, -0.5);
  let mine = all(vec2i(id.xy) == clamp(cen, vec2i(0), hi) * i32(block) + vec2i(skyU.trace.zw));
  if (frame.cut < 0.5 && pc.w > 0.0 && all(prevUv > vec2f(0.0)) && all(prevUv < vec2f(1.0))) {
    let at = min(prevUv * skyU.volW.zw, skyU.volW.zw - 0.5) / vec2f(textureDimensions(histColor));
    let hd = textureSampleLevel(histDist, sLinearClamp, at, 0.0).rg;
    let hidden = hd.g < min(scene, dist) * 0.9 - 1.0;
    if (!hidden && matched) {
      var h = textureSampleLevel(histColor, sLinearClamp, at, 0.0);
      let speed = length((prevUv - uv) * frame.renderSize);
      // Does the history show the same thing? What it shows at another distance moves differently over the screen: a cloud that
      // has just uncovered the sky, for example. Such history is clamped hard, everything else keeps its smooth edges.
      let po = frame.prevViewProj * vec4f(curve(uncurve(dir * hd.r) + frame.camDelta - drift), 1.0);
      let apart = length((po.xy / po.w - pc.xy / pc.w) * 0.5 * frame.renderSize);
      let strict = max(smoothstep(0.12, 0.6, apart), smoothstep(3.0, 14.0, speed));
      let pad = (up - lo) * 0.25 + mix(vec4f(2.0, 2.0, 2.0, 0.20), vec4f(0.02, 0.02, 0.02, 0.002), strict);
      h = clamp(h, lo - pad, up + pad);
      // Close to the camera the texture streams past: trust the new frame, motion blur hides the grain.
      let rush = smoothstep(260.0, 60.0, dist) * saturate(length(frame.camDelta) * 2.0);
      let fresh = max(mix(select(0.035, 0.20, mine), 0.45, saturate(speed / 60.0)), rush * 0.62);
      cloud = mix(h, cloud, fresh);
      dist = 1.0 / mix(1.0 / max(hd.r, 0.5), 1.0 / max(dist, 0.5), max(fresh, strict));
    }
  }
  }
  textureStore(outColor, id.xy, cloud);
  textureStore(outDist, id.xy, vec4f(dist, here, 0.0, 0.0));

  // Background with the air in front of it.
  var c: vec3f;
  let far = min(scene, AIR_FAR);
  let s = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, far, 0.0), 0.0);
  let t = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, far, 1.0), 0.0).rgb;
  var bow = vec3f(0.0);
  if (s.a > 0.0) { bow = rainbow(dir) * sunAtCamera(); }
  if (depth == 0.0) {
    let fix_ = textureSampleLevel(skyFix, sLinearClamp, (uv * (AIR_SIZE - 1.0) + 0.5) / AIR_SIZE, 0.0);
    c = max(skyRadiance(dir) * fix_.a + fix_.rgb, vec3f(0.0));
    let disc = sunDisc(dir);
    if (disc.g > 0.0) { c += disc * clearSun(transmittanceLut, sLinearClamp, frame.camPos.y * 0.001, dir.y) * fix_.a; }
  } else {
    c = textureLoad(hdr, id.xy).rgb * t + s.rgb;
  }
  c += s.a * bow;

  // Clouds, seen through the air in front of them.
  if (cloud.a < 0.9995) {
    let cd = min(dist, AIR_FAR);
    let cs = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, cd, 0.0), 0.0);
    let ct = textureSampleLevel(aerialLut, sLinearClamp, airUvw(uv, cd, 1.0), 0.0).rgb;
    c = c * cloud.a + (1.0 - cloud.a) * (cs.rgb + cs.a * bow) + cloud.rgb * ct;
  }
  textureStore(hdr, id.xy, vec4f(min(c, vec3f(60000.0)), select(0.0, dist, depth > 0.0 && cloud.a <= 0.5)));
}
