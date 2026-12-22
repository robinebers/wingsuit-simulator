#include "render/post/post.wgsl"
#include "shaders/fullscreen.wgsl"

// Temporal anti-aliasing and upscaling in one step. Every output pixel looks up its place in the jittered source image
// (through the lens), adds the source samples that fall near its centre to its history and keeps the history honest.
// A render pass, because only render targets are compressed losslessly, and the history is read and written at full size.
//
// History: rgb = exposed, compressed colour as YCoCg; a = how many frames of samples are in it.

@group(2) @binding(1) var<storage, read> exposure: Exposure;   // state of the last frame: now = encode with this, taa = history used this
@group(2) @binding(2) var source: texture_2d<f32>;             // from encode.wgsl
@group(2) @binding(3) var motion: texture_2d<f32>;             // from prep.wgsl
@group(2) @binding(4) var history: texture_2d<f32>;

/** Catmull-Rom with five bilinear taps. Keeps history sharp when it moves by fractions of a pixel every frame. */
fn sampleHistory(pos: vec2f) -> vec4f {
  let c = floor(pos - 0.5) + 0.5;
  let f = pos - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t12 = (c + w2 / w12) * frame.invDisplaySize;
  let t0 = (c - 1.0) * frame.invDisplaySize;
  let t3 = (c + 2.0) * frame.invDisplaySize;
  let kc = w12.x * w12.y;
  let kl = w0.x * w12.y;
  let kr = w3.x * w12.y;
  let kt = w12.x * w0.y;
  let kb = w12.x * w3.y;
  let centre = textureSampleLevel(history, sLinearClamp, t12, 0.0);
  let sum = centre.rgb * kc
    + textureSampleLevel(history, sLinearClamp, vec2f(t0.x, t12.y), 0.0).rgb * kl
    + textureSampleLevel(history, sLinearClamp, vec2f(t3.x, t12.y), 0.0).rgb * kr
    + textureSampleLevel(history, sLinearClamp, vec2f(t12.x, t0.y), 0.0).rgb * kt
    + textureSampleLevel(history, sLinearClamp, vec2f(t12.x, t3.y), 0.0).rgb * kb;
  return vec4f(sum / (kc + kl + kr + kt + kb), centre.a);
}

@fragment fn fs(in: FsIn) -> @location(0) vec4f {
  let last = vec2i(frame.renderSize) - 1;
  let uvOut = in.pos.xy * frame.invDisplaySize;
  let src = outputToSource(uvOut);
  let p = src * frame.renderSize + jitterPx();
  let ip = vec2i(floor(p));
  let f = vec2h(p - floor(p) - 0.5);
  let mo = textureLoad(motion, clamp(ip, vec2i(0), last), 0);

  // History ------------------------------------------------------------------------------------------------------------
  var pos = sourceToPrevOutput(src - mo.xy, uvOut.y - mo.y) * frame.displaySize;
  let travel = pos - in.pos.xy;
  if (all(abs(travel) < vec2f(0.02))) { pos = in.pos.xy; }
  let speed = f16(length(travel));
  var hist = vec4h(0.0);
  let inside = all(pos > vec2f(0.0)) && all(pos < frame.displaySize);
  if (post.historyValid > 0.5 && inside && mo.z >= 0.0) {
    var s = sampleHistory(pos);
    if (abs(exposure.now - exposure.taa) > exposure.now * 1e-4) {
      s = vec4f(toYCoCg(compress(decodeColor(s.rgb) * (exposure.now / exposure.taa))), s.a);
    }
    hist = vec4h(s);
  }

  // This frame's samples. The kernel covers one output pixel once there is history, and one source pixel while there is none.
  let tune = vec4h(post.lens[3]);
  let narrow = f16(2.29 * post.ratio * post.ratio) * tune.x;
  let k = mix(2.6h, mix(narrow, 5.0h, smoothstep(3.0h, 20.0h, speed)), saturate(hist.a * 0.16h));
  var sum = vec3h(0.0);
  var weight = 0.0h;
  var m1 = vec3h(0.0);
  var m2 = vec3h(0.0);
  var total = 0.0h;
  var added = 0.0h;
  var least = 100.0h;
  // Both kernels are round Gaussians: products of one factor per column and one per row.
  let dx = vec3h(-1.0h, 0.0h, 1.0h) - f.x;
  let dy = vec3h(-1.0h, 0.0h, 1.0h) - f.y;
  let wx = exp(-k * dx * dx);
  let wy = exp(-k * dy * dy);
  let gx = exp(-0.9h * dx * dx);
  let gy = exp(-0.9h * dy * dy);
  for (var y = 0; y < 3; y++) {
    for (var x = 0; x < 3; x++) {
      let c = vec4h(textureLoad(source, clamp(ip + vec2i(x, y) - 1, vec2i(0), last), 0));
      let w = wx[x] * wy[y];
      sum += c.rgb * w;
      weight += w;
      let g = gx[x] * gy[y];
      m1 += c.rgb * g;
      m2 += c.rgb * c.rgb * g;
      total += g;
      added = max(added, c.a);
      least = min(least, c.a);
    }
  }
  let mean = m1 / total;
  let sd = sqrt(max(m2 / total - mean * mean, vec3h(0.0)));
  let now = select(mean, sum / max(weight, 1e-4h), weight > 1e-3h);
  let fresh = weight * k * 0.31831h;   // 1 on average

  // Rectification: history must stay within what this neighbourhood could look like.
  let still = 1.0h - saturate(speed * 0.7h);
  // Flakes, drops and spray are somewhere else in the next frame: they are shown as they are, and what they leave in the
  // history counts for almost nothing. Mist is smooth and may be drawn over everything, it must not switch the filter off.
  let reactive = saturate((added - least) * 16.0h + added * 2.5h - 0.08h);
  let limit = 64.0h * exp2(-8.6h * reactive);
  // Brightness that keeps changing in a still picture is sub-pixel detail coming and going. In fast motion nobody can see it
  // flicker, and room for it would only leave ghosts.
  let flicker = f16(max(mo.z, 0.0)) * (1.0h - reactive) * (1.0h - smoothstep(0.7h, 4.0h, speed));
  let half_ = sd * mix(tune.y, 1.9h, still) + vec3h(1.25h, 0.3h, 0.3h) * (flicker * tune.z) + 0.0015h;
  let kept = clamp(hist.rgb, mean - half_, mean + half_);
  let off = abs(kept.x - hist.x) / (half_.x + 0.02h);

  var frames = min(hist.a, mix(f16(post.frames), 64.0h, still));
  frames *= 1.0h / (1.0h + off * tune.w);
  frames = min(frames, limit);
  let a = fresh / max(frames + fresh, 1e-4h);
  let result = mix(kept, now, a);
  return vec4f(vec4h(result, min(frames + fresh, limit)));
}
