#include "render/post/post.wgsl"

// Runs on the lit opaque image, before anything transparent is drawn. For every source pixel:
//   - dilated motion: the velocity of the nearest surface in 3x3, so that edges travel with the object in front,
//   - sky motion and, right after a change of resolution, motion rebuilt from depth,
//   - is the history of this surface real, or was it hidden behind something last frame?
//   - mean and variance of its brightness over time. Thin things (tree tips, cables, parachute lines) and noisy foliage
//     flicker under sub-pixel jitter; the variance tells the upscaler how much of that flicker is normal.

@group(2) @binding(1) var<storage, read> exposure: Exposure;      // state of the last frame
@group(2) @binding(2) var gDepth: texture_depth_2d;
@group(2) @binding(3) var gVelocity: texture_2d<f32>;
@group(2) @binding(4) var hdr: texture_2d<f32>;                   // a = distance of a cloud in front of the surface, 0 = none
@group(2) @binding(5) var prevMoments: texture_2d<f32>;           // mean, mean of squares, frames, view depth
@group(2) @binding(6) var outMotion: texture_storage_2d<rgba16float, write>;   // velocity uv, sigma over time (-1: no history), luma
@group(2) @binding(7) var outMoments: texture_storage_2d<rgba16float, write>;
@group(2) @binding(8) var outNear: texture_storage_2d<r16float, write>;        // view depth of the nearest surface in 3x3
@group(2) @binding(9) var prevNear: texture_2d<f32>;                           // the same of the last frame
@group(2) @binding(10) var prevMotion: texture_2d<f32>;                        // outMotion of the last frame

const FAR = 65000.0;

/** Clouds travel with the wind. */
fn cloudVelocity(uv: vec2f, distance: f32) -> vec2f {
  let drift = vec3f(frame.weather.windDir.x, 0.0, frame.weather.windDir.y) * (frame.weather.windSpeed * frame.dt);
  let rel = uncurve(rayDir(uv) * distance);
  return motionVector(rel, rel + frame.camDelta - drift);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(frame.renderSize);
  let px = vec2i(id.xy);
  if (any(px >= size)) { return; }

  let depth = textureLoad(gDepth, px, 0);
  var nearest = depth;
  var at = px;
  for (var i = 0; i < 9; i++) {
    if (i == 4) { continue; }
    let q = clamp(px + vec2i(i % 3 - 1, i / 3 - 1), vec2i(0), size - 1);
    let d = textureLoad(gDepth, q, 0);
    if (d > nearest) { nearest = d; at = q; }
  }

  let jitterUv = jitterPx() * frame.invRenderSize;
  let uv = (vec2f(px) + 0.5) * frame.invRenderSize;
  let uvAt = (vec2f(at) + 0.5) * frame.invRenderSize;

  var velocity: vec2f;
  var expected: f32;       // view depth this surface had last frame
  let z = select(frame.near / max(nearest, 1e-9), FAR, nearest == 0.0);
  if (nearest == 0.0) {
    velocity = skyVelocity(uv - jitterUv);
    expected = FAR;
  } else {
    let rel = relFromDepth(uvAt, nearest);
    let still = staticVelocity(rel);
    velocity = textureLoad(gVelocity, at, 0).xy;
    let cloud = textureLoad(hdr, at, 0).a;
    if (cloud > 0.0) { velocity = cloudVelocity(uvAt, cloud); }
    let off = length((velocity - still) * frame.renderSize);
    let moving = post.staticMotion < 0.5 && off > 0.75 + 0.03 * length(still * frame.renderSize);
    if (post.staticMotion > 0.5) {
      // No motion vectors in this frame. The world stands still, the pilot travels with the camera.
      velocity = select(still, vec2f(0.0), distance(rel, frame.pilotRel) < 2.2);
    }
    // Things that move are the pilot and what belongs to the pilot. They keep their distance to the camera.
    expected = select(max(dot(rel + post.camDelta, post.prevFwd), 0.01), z, moving);
  }

  let own = select(min(frame.near / max(depth, 1e-9), FAR), FAR, depth == 0.0);
  let luma = encodeColor(textureLoad(hdr, px, 0).rgb, exposure.now).x;

  // History of the moments, and the disocclusion test: all four neighbours were clearly nearer than this surface.
  let prevUv = uv - jitterUv - velocity;
  let st = prevUv * post.prevRenderSize - 0.5;
  let prevLast = vec2i(post.prevRenderSize) - 1;
  let i = vec2i(floor(st));
  let f = st - floor(st);
  var m = vec4f(0.0);
  var farthest = 0.0;
  // History is also spoiled where something nearer went by with another motion: a cable, a branch, the soft edge around the
  // pilot. Comparing motions instead of depth alone keeps the edges of a still picture out of this.
  let speed = length(velocity * frame.renderSize);
  var spoiled = false;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let q = clamp(i + o, vec2i(0), prevLast);
    let s = textureLoad(prevMoments, q, 0);
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    m += s * w;
    farthest = max(farthest, s.w);
    if (textureLoad(prevNear, q, 0).r < expected * 0.9) {
      let v = textureLoad(prevMotion, q, 0).xy;
      let other = length((v - velocity) * frame.renderSize);
      spoiled = spoiled || other > max(0.06, 0.3 * max(speed, length(v * frame.renderSize)));
    }
  }
  let inside = all(prevUv > vec2f(0.0)) && all(prevUv < vec2f(1.0));
  // Right after a change of render scale there is no depth of the last frame at this resolution: trust the history.
  let rescaled = post.staticMotion > 0.5;
  let known = post.historyValid > 0.5 && inside && (rescaled || (!spoiled && farthest > min(expected, FAR) * 0.94 - 0.05));

  var n = 0.0;
  var mean = luma;
  var square = luma * luma;
  if (known && !rescaled) {
    n = min(m.z + 1.0, 24.0);
    // Exposure changes move all brightness values. Follow them roughly instead of calling them flicker.
    let k = clamp(exposure.now / max(exposure.taa, 1e-6), 0.5, 2.0);
    let g = mix(k, 1.0, m.x);
    let a = 1.0 / (n + 1.0);
    mean = mix(m.x * g, luma, a);
    square = mix(m.y * g * g, luma * luma, a);
  }
  let sigma = sqrt(max(square - mean * mean, 0.0));
  textureStore(outMotion, px, vec4f(velocity, select(-1.0, sigma, known), luma));
  textureStore(outMoments, px, vec4f(mean, square, n, own));
  textureStore(outNear, px, vec4f(z, 0.0, 0.0, 0.0));
}
