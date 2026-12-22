// BC4 (one channel, 8 bytes per block) and BC5 (two channels, 16 bytes). Khronos Data Format Specification 1.3, section 19.
//
// A channel is two 8 bit ends and a 3 bit index per texel. With end0 > end1 the other six values lie evenly between the
// ends. Otherwise only four do and the last two are exactly 0 and 1. Both ways are fitted by least squares and then
// improved by trying the neighbouring ends, judged with the values the decoder really produces.

struct Params {
  src: vec2u,     // first texel in the source view
  blocks: vec2u,  // size of the job in blocks
  last: vec2u,    // last valid texel, edge texels repeat beyond it
  dst: u32,       // first block in the output buffer
  stride: u32,    // blocks per output row
}
@group(0) @binding(0) var src: texture_2d<f32>;
#if TWO
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;
#else
@group(0) @binding(1) var<storage, read_write> dst: array<vec2u>;
#endif
@group(0) @binding(2) var<uniform> U: Params;

alias M = mat4x4<f32>;

struct Fit { err: f32, bits: vec2u, sw: f32, sww: f32, sv: f32, swv: f32, n: f32 }

/** Error, indices and least squares sums for one pair of ends. */
fn judge(X: M, e0: f32, e1: f32) -> Fit {
  let eight = e0 > e1;
  let steps = select(5.0, 7.0, eight);
  let span = e1 - e0;
  let inv = select(0.0, steps / span, span != 0.0);
  var f: Fit;
  var idx = array<u32, 4>();
  for (var j = 0; j < 4; j++) {
    let x = X[j];
    let i = clamp(floor((x - e0) * inv + 0.5), vec4f(0), vec4f(steps)); // 0 is end0, steps is end1
    let w = i / steps;
    let d = x - (e0 + span * w);
    var err = d * d;
    // Order in the block: end0, end1, then the values in between.
    var code = select(select(vec4u(i) + 1u, vec4u(1), i == vec4f(steps)), vec4u(0), i == vec4f(0));
    var inside = vec4f(1);
    if (!eight) {
      let low = x * x < err;
      let high = (255.0 - x) * (255.0 - x) < min(err, x * x);
      err = min(err, min(x * x, (255.0 - x) * (255.0 - x)));
      code = select(select(code, vec4u(6), low), vec4u(7), high);
      inside = select(vec4f(1), vec4f(0), low | high);
    }
    f.err += dot(err, vec4f(1));
    f.n += dot(inside, vec4f(1));
    f.sw += dot(inside, w);
    f.sww += dot(inside * w, w);
    f.sv += dot(inside, x);
    f.swv += dot(inside * w, x);
    let s = code << vec4u(0, 3, 6, 9);
    idx[j] = s.x | s.y | s.z | s.w;
  }
  f.bits = vec2u(u32(e0) | (u32(e1) << 8u) | (idx[0] << 16u) | (idx[1] << 28u), (idx[1] >> 4u) | (idx[2] << 8u) | (idx[3] << 20u));
  return f;
}

/** Least squares ends for the indices behind f. */
fn refit(f: Fit, e: vec2f) -> vec2f {
  let a = f.n - 2.0 * f.sw + f.sww;
  let b = f.sw - f.sww;
  let det = a * f.sww - b * b;
  if (det < 1e-3) { return e; }
  let z = f.sv - f.swv;
  return clamp(vec2f(z * f.sww - f.swv * b, f.swv * a - z * b) / det, vec2f(0), vec2f(255));
}

fn encode(X: M) -> vec2u {
  // Range of all texels, and of those that are not at the two extremes.
  var lo = 255.0;
  var hi = 0.0;
  var lo2 = 255.0;
  var hi2 = 0.0;
  for (var j = 0; j < 4; j++) {
    let x = X[j];
    let up = select(x, vec4f(255), x < vec4f(1));
    let down = select(x, vec4f(0), x > vec4f(254));
    lo = min(lo, min(min(x.x, x.y), min(x.z, x.w)));
    hi = max(hi, max(max(x.x, x.y), max(x.z, x.w)));
    lo2 = min(lo2, min(min(up.x, up.y), min(up.z, up.w)));
    hi2 = max(hi2, max(max(down.x, down.y), max(down.z, down.w)));
  }
  var best: Fit;
  best.err = 1e30;
  // The second way only pays when some texels are at 0 or 255.
  for (var way = 0; way < select(1, 2, lo < 1.0 || hi > 254.0); way++) {
    let steps = select(5.0, 7.0, way == 0);
    let first = select(min(lo2, hi2), lo, way == 0);
    let last = select(max(lo2, hi2), hi, way == 0);
    var here: Fit;
    here.err = 1e30;
    var at = vec2f(0);
    // Texels on an even grid may fill only some of the steps, then the best ends lie outside of their range. So start
    // from ranges in which the texels take all steps, all but one or all but two, wherever the free ones are.
    for (var spare = 0; spare < 3; spare++) { for (var below = 0; below <= spare; below++) {
      let step = (last - first) / (steps - f32(spare));
      let a = clamp(first - step * f32(below), 0.0, 255.0);
      let b = clamp(last + step * f32(spare - below), 0.0, 255.0);
      var e = select(vec2f(a, b), vec2f(b, a), way == 0);
      for (var round = 0; round < 3; round++) {
        e = floor(e + 0.5);
        // Equal ends would mean the second way. One step apart still has both values exactly.
        if (way == 0 && e.x <= e.y) { e = select(vec2f(e.x, e.x - 1.0), vec2f(e.x + 1.0, e.x), e.x < 255.0); }
        if (way == 1 && e.x > e.y) { e = e.yx; }
        let f = judge(X, e.x, e.y);
        if (f.err < here.err) { here = f; at = e; }
        e = refit(f, e);
      }
    } }
    // Neighbouring ends of the best result.
    for (var round = 0; round < 3; round++) {
      let c = at;
      for (var k = 0; k < 25; k++) {
        let t = clamp(c + vec2f(f32(k % 5) - 2.0, f32(k / 5) - 2.0), vec2f(0), vec2f(255));
        if (k == 12 || (t.x > t.y) != (way == 0)) { continue; }
        let f = judge(X, t.x, t.y);
        if (f.err < here.err) { here = f; at = t; }
      }
      if (all(c == at)) { break; }
    }
    if (here.err < best.err) { best = here; }
  }
  return best.bits;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= U.blocks)) { return; }
  var X: M;
  var Y: M;
  for (var y = 0u; y < 4u; y++) { for (var x = 0u; x < 4u; x++) {
    let c = textureLoad(src, min(U.src + id.xy * 4u + vec2u(x, y), U.last), 0) * 255.0;
#if BLUE_ALPHA
    X[y][x] = c.b;
    Y[y][x] = c.a;
#else
    X[y][x] = c.r;
    Y[y][x] = c.g;
#endif
  } }
  let at = U.dst + id.y * U.stride + id.x;
#if TWO
  dst[at] = vec4u(encode(X), encode(Y));
#else
  dst[at] = encode(X);
#endif
}
