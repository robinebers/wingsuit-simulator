#include "render/post/post.wgsl"
#include "shaders/fullscreen.wgsl"

// Input of the motion blur at motion blur resolution: exposed linear colour with view depth, and half of the streak that a
// point draws while the shutter is open. Streaks are measured in output space, so they include lens distortion, vibration
// and rolling shutter like on a real sensor.

@group(2) @binding(1) var<storage, read> exposure: Exposure;
@group(2) @binding(2) var image: texture_2d<f32>;          // this frame's upscaled picture
@group(2) @binding(3) var motion: texture_2d<f32>;
@group(2) @binding(4) var nearDepth: texture_2d<f32>;      // depth of the surface that the dilated motion belongs to

struct Setup {
  @location(0) color: vec4f,    // a = 0 where the colour is not to be trusted
  @location(1) streak: vec4f,   // half streak (px), its length, view depth. Not written while time stands still
}

@fragment fn fs(in: FsIn) -> Setup {
  let uv = in.pos.xy * post.invMbSize;
  let c = decodeColor(textureSampleLevel(image, sLinearClamp, uv, 0.0).rgb);
  let src = outputToSource(uv);
  let q = clamp(vec2i(floor(src * frame.renderSize + jitterPx())), vec2i(0), vec2i(frame.renderSize) - 1);
  let z = textureLoad(nearDepth, q, 0).r;
  // Anti-aliasing mixes a little of a near object into the pixels around it. Next to the pilot such a pixel already belongs to
  // the background and would drag a trail of suit colour along its streak: it may receive blur, but not spread its colour.
  var around = z;
  for (var i = 0; i < 4; i++) {
    let o = vec2i(i & 1, i >> 1) * 2 - 1;
    around = min(around, textureLoad(nearDepth, clamp(q + o, vec2i(0), vec2i(frame.renderSize) - 1), 0).r);
  }
  let v = textureLoad(motion, q, 0).xy;
  var s = (uv - sourceToPrevOutput(src - v, uv.y - v.y)) * post.mbSize * (0.5 * post.shutter);
  let len = length(s);
  s *= min(1.0, post.maxBlur / max(len, 1e-4));
  return Setup(vec4f(c, select(1.0, 0.0, around < z * 0.88)), vec4f(s, min(len, post.maxBlur), z));
}
