// One wide cone per 8x8 cloud rays: finds up to four stretches of distance where the rays of the tile can meet low cloud, so that
// no pixel wastes steps on empty air. Output: start and end of stretch 1 and 2, and of 3 and 4. An unused stretch starts at 1e9.
//
// A tile that misses a cloud would blink as a whole block. So nothing here looks at the cloud noise, whose thin shreds are easily
// stepped over: only the empty-space field decides, which holds cloud from half a voxel away (gaps.mjs checks it).
#include "render/sky/clouds.wgsl"
#include "render/sky/ray_layer.wgsl"
@group(2) @binding(1) var gDepth: texture_depth_2d;
@group(2) @binding(2) var outA: texture_storage_2d<rgba32float, write>;
@group(2) @binding(3) var outB: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = ceil(skyU.trace.xy / 8.0);
  if (any(vec2f(id.xy) >= size)) { return; }
  var list = array<f32, 8>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
  let block = skyU.sunScale.w;
  let corner = id.xy * u32(8.0 * block);
  // The farthest surface in the tile limits the search. A 4x4 grid of samples plus a margin is enough.
  var scene = 0.0;
  for (var y = 0u; y < 4u; y++) { for (var x = 0u; x < 4u; x++) {
    let d = textureLoad(gDepth, min(corner + vec2u(vec2f(f32(x), f32(y)) * 2.55 * block), vec2u(frame.renderSize) - 1u), 0);
    scene = max(scene, select(linearDepth(d), 1e6, d == 0.0));
  } }
  let dir = rayDir((vec2f(corner) + 4.0 * block) * frame.invRenderSize);
  scene = scene / max(dot(dir, frame.camFwd), 1e-3) * 1.15 + 50.0;
  let spread = 6.5 * block * frame.pixelAngle;
  let bend = max(CURVE * dot(dir.xz, dir.xz), 1e-12);
  // The rays at the rim of the tile enter the layer a little earlier or later than the middle one.
  let wide = layerSpan(frame.camPos.y, dir.y - spread, bend, skyU.volY.x, skyU.volY.w);
  let mid = layerSpan(frame.camPos.y, dir.y, bend, skyU.volY.x, skyU.volY.w);
  let high = layerSpan(frame.camPos.y, dir.y + spread, bend, skyU.volY.x, skyU.volY.w);
  var t = 1e9;
  var end = -1.0;
  if (wide.x < wide.y) { t = min(t, wide.x); end = max(end, wide.y); }
  if (mid.x < mid.y) { t = min(t, mid.x); end = max(end, mid.y); }
  if (high.x < high.y) { t = min(t, high.x); end = max(end, high.y); }
  end = min(min(end, scene), REACH);
  var n = 0;
  var open = false;
  if (frame.weather.cloudCover > 0.0) {
    for (var i = 0; i < 160; i++) {
      if (t >= end) { break; }
      let q = dir * t;
      let p = vec3f(frame.camPos.x + q.x, frame.camPos.y + q.y + bend * t * t, frame.camPos.z + q.z);
      let r = spread * t + 3.0;
      let free = decodeGap(textureSampleLevel(lightA, sLinearClamp, volumeUvw(p), 0.0).a);
      if (free > r * 1.3) {
        if (open) { list[n * 2 + 1] = t; n++; open = false; if (n >= 4) { break; } }
        t += free - r;
      } else {
        if (!open) { list[n * 2] = max(t - r, 0.0); open = true; if (n == 3) { list[7] = end; n = 4; open = false; break; } }
        t += max(r * 0.8, 25.0);
      }
    }
    // Out of steps or at the end inside a stretch: it lasts to the end.
    if (open) { list[n * 2 + 1] = end; }
    else if (t < end && n < 4) { list[n * 2] = t; list[n * 2 + 1] = end; }
  }
  textureStore(outA, id.xy, vec4f(list[0], list[1], list[2], list[3]));
  textureStore(outB, id.xy, vec4f(list[4], list[5], list[6], list[7]));
}
