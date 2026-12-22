#include "render/post/post.wgsl"

// Auto exposure of a modern action camera, from a weighted histogram. Two answers are combined:
//   middle      what the mean brightness asks for, only partly compensated, so that snow stays bright and forest dark
//   highlights  what brings the brightest real part of the picture (not the sun or a glint) just below clipping. Counts in
//               bright light only: fog and sunlit snow come out white, but snow in the shade still looks like shade.
// The camera remembers sunlit parts for a few seconds after they leave the frame and opens up slowly, so that looking around
// between sun and shade does not pump. It closes quickly, and never swings past its goal. Only when it bursts out of a cloud
// it is caught out for a beat, and the world is too bright before it settles.
//
//   post.grade[0] = middle: log2 gain at 1.5 kcd/m2, share that is compensated, weight of the highlights, where they go
//   post.grade[1] = how far highlights may go beyond that (stops), highest gain (log2), exposure bias (stops), leaving a cloud 0..1

@group(2) @binding(1) var<storage, read> last: Exposure;
@group(2) @binding(2) var<storage, read_write> next: Exposure;
@group(2) @binding(3) var<storage, read_write> bins: array<atomic<u32>, 128>;
@group(2) @binding(4) var small: texture_2d<f32>;   // exposed linear colour, about 1/8 of the picture
@group(2) @binding(5) var glare: texture_2d<f32>;   // of the last frame: stray light of the sun reaches the meter, too

const LOWEST = -13.0;     // log2 kcd/m2 of the first bin
const PER_STOP = 5.0;

@compute @workgroup_size(8, 8) fn histogram(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(small);
  if (any(id.xy >= size)) { return; }
  let veil = textureSampleLevel(glare, sLinearClamp, (vec2f(id.xy) + 0.5) / vec2f(size), 0.0).rgb;
  let l = luminance(textureLoad(small, id.xy, 0).rgb * (1.0 - post.lens[2].x) + veil) / last.now;
  let bin = clamp((log2(max(l, 1e-6)) - LOWEST) * PER_STOP, 0.0, 127.0);
  let c = (vec2f(id.xy) + 0.5) / vec2f(size) * 2.0 - 1.0;
  // Centre-weighted, and the lower half counts more: cameras expose for the ground, not for the sky.
  let w = (0.35 + exp(-1.6 * dot(c, c))) * mix(0.75, 1.15, smoothstep(-0.7, 0.5, c.y));
  atomicAdd(&bins[u32(bin)], u32(w * 64.0));
}

fn stopsOf(bin: f32) -> f32 { return LOWEST + (bin + 0.5) / PER_STOP; }

@compute @workgroup_size(1) fn adapt() {
  var h: array<f32, 128>;
  var total = 0.0;
  for (var i = 0u; i < 128u; i++) { h[i] = f32(atomicExchange(&bins[i], 0u)); total += h[i]; }

  // Mean over the middle of the histogram in stops, and mean light of the brightest eight percent without the last bit.
  var sum = 0.0;
  var weight = 0.0;
  var light_ = 0.0;
  var lit = 0.0;
  var seen = 0.0;
  for (var i = 0u; i < 128u; i++) {
    let a = max(seen, total * 0.10);
    let b = min(seen + h[i], total * 0.98);
    if (b > a) { sum += (b - a) * stopsOf(f32(i)); weight += b - a; }
    let c = max(seen, total * 0.915);
    let d = min(seen + h[i], total * 0.994);
    if (d > c) { light_ += (d - c) * exp2(stopsOf(f32(i))); lit += d - c; }
    seen += h[i];
  }
  let metered = sum / max(weight, 1.0);
  let fresh = last.valid < 0.5 || post.historyValid < 0.5;
  let empty = total < 1.0;
  let flash = frame.weather.lightning > 0.015;   // a camera is far too slow to react to lightning: keep the old goal

  var bright = log2(max(light_ / max(lit, 1.0), 1e-5));
  // Inside a cloud there is nothing left to protect: it adapts at once and the fog is white.
  let fog = saturate(frame.inCloud * 1.5 - 0.2);
  if (!fresh) { bright = max(bright, last.highlight - mix(0.1, 3.0, fog) * post.dt); }
  let g = post.grade[0];
  let middle = g.x - g.y * (metered - 0.6);
  let highlights = log2(g.w) - bright;
  var goal = min(mix(middle, highlights, g.z * smoothstep(0.5, 3.0, bright)), highlights + post.grade[1].x);
  goal = clamp(goal, -8.0, post.grade[1].y) + post.grade[1].z;
  if ((flash || empty) && !fresh) { goal = last.target_; bright = last.highlight; }

  var e = log2(max(last.now, 1e-6));
  var v = last.velocity;
  if (fresh) {
    e = goal;
    v = 0.0;
  } else {
    let steps = max(ceil(post.dt * 240.0), 1.0);
    let dt = post.dt / steps;
    let closing = mix(4.6, 2.4, post.grade[1].w);
    for (var i = 0.0; i < steps && post.dt > 0.0; i += 1.0) {
      let miss = goal - e;
      let pull = sign(miss) * max(abs(miss) - 0.06, 0.0);   // small errors are ignored, otherwise the picture would pump
      let w = select(mix(1.5, 3.2, fog), closing, miss < 0.0);
      v += (w * w * pull - 2.0 * w * v) * dt;               // critically damped
      v = clamp(v, -4.0, mix(0.16, 2.0, fog));
      e += v * dt;
    }
  }
  next.now = exp2(e);
  next.taa = last.now;
  next.velocity = v;
  next.metered = metered;
  next.target_ = goal;
  next.highlight = bright;
  next.gain = e + 4.4;       // a sunny scene needs about 2^-4.4
  next.valid = select(1.0, 0.0, empty);
}
