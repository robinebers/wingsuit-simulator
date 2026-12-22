#include "render/post/post.wgsl"

// Motion blur in two stages that multiply: `fine` blurs every pixel over one WIDE-th of its streak, `wide` then adds WIDE of
// those next to each other. FINE * WIDE samples reach the picture for FINE + WIDE fetches, so that even streaks of several
// hundred pixels stay smooth, with the fine lines along the motion that real film smear has.
//
// The depth-aware versions keep two layers apart:
//   own     the pixel's own surface smearing along its own motion. Slower things in front (the pilot) never leak into it.
//   passing faster things in front that sweep over this pixel for part of the exposure. They cover it by that fraction.
//
// Output of `wide`: blurred colour, premultiplied with how much it replaces the sharp full-resolution picture.

const TILE = 16u;
const FINE = @{FINE};
const WIDE = @{WIDE};
const PASSING = @{PASSING};

@group(2) @binding(1) var color: texture_2d<f32>;          // fine: exposed colour, a = trusted. wide: result of fine
@group(2) @binding(2) var streak: texture_2d<f32>;         // half streak px, length, depth
@group(2) @binding(3) var<storage, read> reach: array<u32>;
@group(2) @binding(4) var<storage, read> lists: array<u32>;
@group(2) @binding(5) var outColor: texture_storage_2d<rgba16float, write>;

fn tileCount() -> vec2u { return (vec2u(post.mbSize) + TILE - 1u) / TILE; }
fn pixelOf(group: u32, lid: vec2u, kind: u32) -> vec2u {
  let n = tileCount();
  let t = lists[kind * (n.x * n.y) + group];
  return vec2u(t & 0xffffu, t >> 16u) * TILE + lid;
}
fn unpack(p: u32) -> vec2f {
  let angle = (f32(p & 0xffffu) / 65535.0 - 0.5) * 2.0 * PI;
  return vec2f(cos(angle), sin(angle)) * (f32(p >> 16u) / 64.0);
}
fn pixelAt(p: vec2f) -> vec2i { return vec2i(clamp(p, vec2f(0.0), post.mbSize - 1.0)); }

/** 1 when a surface at depth a is clearly in front of one at depth b. */
fn inFront(a: f32, b: f32) -> f32 { return saturate((1.0 - a / b) * 10.0 - 0.6); }
/** 1 when a streak of half length `len` reaches over a distance. */
fn reaches(len: f32, distance: f32) -> f32 { return saturate((len - distance) * 0.5 + 1.0); }

// Stage one -----------------------------------------------------------------------------------------------------------

@compute @workgroup_size(16, 16) fn fineCopy(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let px = pixelOf(g.x, lid.xy, 0u);
  textureStore(outColor, px, textureLoad(color, px, 0));
}

@compute @workgroup_size(16, 16) fn finePlain(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let px = pixelOf(g.x, lid.xy, 1u);
  if (any(vec2f(px) >= post.mbSize)) { return; }
  let p = vec2f(px) + 0.5;
  let s = textureLoad(streak, px, 0);
  let noise = blueNoise(px, 1u).x;
  var sum = vec3f(0.0);
  for (var i = 0; i < FINE; i++) {
    sum += textureSampleLevel(color, sLinearClamp, (p + s.xy * (((f32(i) + noise) * (2.0 / f32(FINE)) - 1.0) / f32(WIDE))) * post.invMbSize, 0.0).rgb;
  }
  textureStore(outColor, px, vec4f(sum / f32(FINE), 1.0));
}

@compute @workgroup_size(16, 16) fn fineLayered(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let px = pixelOf(g.x, lid.xy, 2u);
  if (any(vec2f(px) >= post.mbSize)) { return; }
  let p = vec2f(px) + 0.5;
  let s = textureLoad(streak, px, 0);
  let centre = textureLoad(color, px, 0);
  let noise = blueNoise(px, 1u).x;
  var sum = vec4f(centre.rgb, 1.0) * max(0.5 * centre.a, 0.001);
  if (s.z > 1.0) {
    for (var i = 0; i < FINE; i++) {
      let o = s.xy * (((f32(i) + noise) * (2.0 / f32(FINE)) - 1.0) / f32(WIDE));
      let at = pixelAt(p + o);           // whole pixels: filtering would mix the pilot into the background again
      let q = textureLoad(streak, at, 0);
      let w = 1.0 - inFront(q.w, s.w) * (1.0 - reaches(q.z, length(o)));
      let c = textureLoad(color, at, 0);
      sum += vec4f(c.rgb, 1.0) * (w * c.a);
    }
  }
  textureStore(outColor, px, vec4f(sum.rgb / sum.a, 1.0));
}

// Stage two -----------------------------------------------------------------------------------------------------------

/** How much of the sharp picture a streak of this half length replaces. Short streaks keep full-resolution detail. */
fn coverage(len: f32) -> f32 {
  let px = 2.0 * len * frame.displaySize.x * post.invMbSize.x;   // whole streak in output pixels
  return smoothstep(1.2, 6.0, px);
}

@compute @workgroup_size(16, 16) fn wideClear(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  textureStore(outColor, pixelOf(g.x, lid.xy, 0u), vec4f(0.0));
}

@compute @workgroup_size(16, 16) fn widePlain(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let px = pixelOf(g.x, lid.xy, 1u);
  if (any(vec2f(px) >= post.mbSize)) { return; }
  let p = vec2f(px) + 0.5;
  let s = textureLoad(streak, px, 0);
  let noise = mix(0.25, 0.75, blueNoise(px, 2u).y);
  var sum = vec3f(0.0);
  for (var i = 0; i < WIDE; i++) {
    sum += textureSampleLevel(color, sLinearClamp, (p + s.xy * ((f32(i) + noise) * (2.0 / f32(WIDE)) - 1.0)) * post.invMbSize, 0.0).rgb;
  }
  let a = coverage(s.z);
  textureStore(outColor, px, vec4f(sum * (a / f32(WIDE)), a));
}

@compute @workgroup_size(16, 16) fn wideLayered(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let px = pixelOf(g.x, lid.xy, 2u);
  if (any(vec2f(px) >= post.mbSize)) { return; }
  let p = vec2f(px) + 0.5;
  let s = textureLoad(streak, px, 0);
  let noise = blueNoise(px, 2u);
  let centre = textureLoad(color, px, 0).rgb;
  let n = tileCount();

  // Things passing in front, as far as they are faster than this surface. A tile knows only one direction, so every sample
  // asks another tile nearby: together they follow a crown of branches that smears in a fan, and tile borders never show.
  var passing = vec4f(0.0);
  var faster = 0.0;
  for (var i = 0; i < PASSING; i++) {
    let j = fract(noise.zw + f32(i) * vec2f(0.7548776662, 0.5698402910)) - 0.5;
    let t = min(vec2u(max(p + j * (1.4 * f32(TILE)), vec2f(0.0))) / TILE, n - 1u);
    let v = unpack(reach[t.y * n.x + t.x]);
    let len = length(v);
    let split = saturate((len - s.z) * 0.5);
    if (split <= 0.0) { continue; }
    faster += split;
    let o = v * ((f32(i) + noise.x) * (2.0 / f32(PASSING)) - 1.0);
    let at = pixelAt(p + o);
    let q = textureLoad(streak, at, 0);
    let w = split * inFront(q.w, s.w) * reaches(abs(dot(q.xy, v)) / len, length(o));
    if (w > 0.0) { passing += vec4f(textureLoad(color, at, 0).rgb, 1.0) * w; }
  }
  passing /= f32(PASSING);
  faster /= f32(PASSING);

  // Own streak. Fast things in front belong to it only as far as the loop above does not take care of them.
  var own = vec4f(centre, 1.0) * 0.25;
  if (s.z > 0.5) {
    for (var i = 0; i < WIDE; i++) {
      let o = s.xy * ((f32(i) + noise.y) * (2.0 / f32(WIDE)) - 1.0);
      let at = pixelAt(p + o);
      let q = textureLoad(streak, at, 0);
      let w = 1.0 - inFront(q.w, s.w) * (1.0 - reaches(q.z, length(o)) * (1.0 - faster));
      own += vec4f(textureLoad(color, at, 0).rgb, 1.0) * w;
    }
  }
  own /= own.a;

  let a = coverage(s.z);
  let covered = min(passing.a, 1.0);
  // Over: what passes in front hides the blurred surface behind it, sharp picture and all.
  textureStore(outColor, px, vec4f(own.rgb * a * (1.0 - covered) + passing.rgb, 1.0 - (1.0 - a) * (1.0 - covered)));
}
