// Draws the visible flakes and drops. Small or fast ones are a soft dot swept along its way, big slow ones show a crystal.
#include "shaders/frame.wgsl"
#include "render/weather/fall.wgsl"

@group(2) @binding(0) var<storage, read> drawn: array<Drawn>;
@group(2) @binding(1) var atlas: texture_2d<f32>;
@group(2) @binding(2) var gDepth: texture_2d<f32>;

struct V {
  @builtin(position) pos: vec4f,
  @location(0) at: vec2f,                              // pixels from the middle, x along the streak
  @location(1) @interpolate(flat) shape: vec4f,        // streak length, sigma, area, view distance
  @location(2) @interpolate(flat) light_: vec3f,
  @location(3) @interpolate(flat) kind: u32,
  @location(4) @interpolate(flat) toFlake: vec4f,      // pixels to picture coordinates
  @location(5) @interpolate(flat) lod: f32,
}

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> V {
  let d = drawn[n];
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let picture = d.kind != 0xffffu;
  let sigma = max(0.36 * d.size, 0.52);
  let pad = select(2.3 * sigma, 0.75 * d.size + 1.0, picture);
  let at = corner * vec2f(0.5 * d.len + pad, pad);
  let side = vec2f(-d.axis.y, d.axis.x);
  let px = d.axis * at.x + side * at.y;
  var o: V;
  o.pos = vec4f(d.centre + px * 2.0 * frame.invRenderSize + frame.jitter, d.depth, 1.0);
  o.at = at;
  o.shape = vec4f(d.len, sigma, d.area, frame.near / d.depth);
  o.light_ = d.light;
  o.kind = d.kind;
  if (picture) {
    // Inverse of the flake's axes on screen, in the turned frame of the streak.
    let r = 0.5 * d.size;
    let a = vec2f(dot(d.spanA, d.axis), dot(d.spanA, side)) * r;
    let b = vec2f(dot(d.spanB, d.axis), dot(d.spanB, side)) * r;
    var det = a.x * b.y - a.y * b.x;
    det = select(-1.0, 1.0, det >= 0.0) * max(abs(det), 0.16 * r * r);
    o.toFlake = vec4f(b.y, -b.x, -a.y, a.x) / det;
    o.lod = max(0.0, log2(64.0 / max(d.size, 1.0)));
  }
  return o;
}

/** Share of a bell curve below x, in units of sigma. */
fn below(x: f32) -> f32 { return smoothstep(-2.1, 2.1, x); }

@fragment fn fs(in: V) -> @location(0) vec4f {
  let len = in.shape.x;
  let sigma = in.shape.y;
  var cover: f32;
  if (in.kind == 0xffffu) {
    let across = exp(-0.5 * in.at.y * in.at.y / (sigma * sigma)) / (2.5066 * sigma);
    let l = max(len, 0.05 * sigma);
    let along = (below((in.at.x + 0.5 * l) / sigma) - below((in.at.x - 0.5 * l) / sigma)) / l;
    cover = in.shape.z * across * along;
  } else {
    // The picture, smeared along the way it went.
    let cell = vec2f(f32(in.kind & 7u), f32(in.kind >> 3u));
    let steps = i32(clamp(len / 2.0, 1.0, 6.0));
    var sum = 0.0;
    for (var i = 0; i < steps; i++) {
      let q = vec2f(in.at.x - len * ((f32(i) + 0.5) / f32(steps) - 0.5), in.at.y);
      let uv = vec2f(dot(in.toFlake.xy, q), dot(in.toFlake.zw, q));
      let inside = f32(all(abs(uv) < vec2f(1.0)));
      sum += inside * textureSampleLevel(atlas, sLinearClamp, (cell + 0.5 + 0.48 * uv) / vec2f(8.0, 4.0), in.lod).r;
    }
    let r2 = 2.778 * sigma;   // diameter
    cover = sum / f32(steps) * min(1.0, 1.6 * in.shape.z / (0.7854 * r2 * r2 + len * r2 * 0.55));
  }
  // Soft where it meets the ground.
  let scene = linearDepth(textureLoad(gDepth, vec2i(in.pos.xy), 0).x);
  let a = min(cover, 0.94) * saturate1((scene - in.shape.w) * 3.0);
  return vec4f(in.light_ * a, a);
}
