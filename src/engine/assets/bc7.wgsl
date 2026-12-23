// BC7 encoder, one invocation per 4x4 block. Built from the Khronos Data Format Specification 1.3, section 20.1.
//
// ALPHA off:  mode 6, one line through all texels with 16 steps.
// ALPHA on:   mode 6 against modes 4 and 5, where one channel has a line of its own. Which channel, and who gets the finer steps, is
//             guessed from the covariance of the block; the best SPLITS guesses are tried. Blocks with alpha 255 decode to exactly 255.
//
// The modes with two or three lines through parts of a block (0 to 3 and 7) are left out: searching their 64 partitions took 80 to
// 90 % of the time and gained 0.1 to 0.5 dB, and 0.9 dB at 50 dB for opaque photos.
//
// Every mode is a set of independent lines, so one routine, fitLine, does all the work: principal axis -> indices -> least
// squares endpoints -> both endpoints and the p-bits rounded together by the exact quadratic form of the least squares problem ->
// new indices, judged with the decoder's integer arithmetic.
//
// The 16 texels of a channel live in one mat4x4 (column = row of the block). That keeps everything in whole vectors
// without dynamic indexing. Texels are stored as f16 to save registers and widened to f32 for the arithmetic.
//
// With ALPHA the channels can count differently: U.weight are factors for the squared error of r, g, b and a, in tenths.
//
// Preprocessor names: ALPHA, SPLITS (only with ALPHA), FREE_P (without ALPHA: alpha may decode to 254, which gives colour more
// freedom), CHECK (tests: also writes the error the encoder believes it made).
enable f16;

alias H = mat4x4<f16>;
#if ALPHA
alias V = vec4f;
alias C = mat4x4f;
#else
alias V = vec3f;
alias C = mat3x3f;
#endif

struct Params {
  src: vec2u,     // first texel in the source view
  blocks: vec2u,  // size of the job in blocks
  last: vec2u,    // last valid texel, edge texels repeat beyond it
  dst: u32,       // first block in the output buffer
  stride: u32,    // blocks per output row
  weight: vec4u,  // see above
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;
@group(0) @binding(2) var<uniform> U: Params;
#if CHECK
@group(0) @binding(3) var<storage, read_write> check: array<vec4f>;
#endif

struct Texels {
  r: H, g: H, b: H,
#if ALPHA
  a: H,
#endif
  sum: V,
  spread: C,  // covariance times 16
}

fn sum4(v: vec4f) -> f32 { return dot(v, vec4f(1)); }
fn min4(v: vec4f) -> f32 { return min(min(v.x, v.y), min(v.z, v.w)); }
fn max4(v: vec4f) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }
#if ALPHA
fn largest(v: V) -> f32 { return max4(v); }
fn diagonal(m: C) -> V { return V(m[0].x, m[1].y, m[2].z, m[3].w); }
#else
fn largest(v: V) -> f32 { return max(max(v.x, v.y), v.z); }
fn diagonal(m: C) -> V { return V(m[0].x, m[1].y, m[2].z); }
#endif

// ---------------------------------------------------------------------------------------------------------------------
// One line

/** How the endpoints of a mode are stored: `top` is the largest value per channel, p-bit included as its lowest bit. */
struct Format {
  steps: f32,    // 3, 7 or 15: the number of indices minus one
  top: f32,      // 31, 63, 127 or 255
  pbits: u32,    // 0 none, 2 one for each end, 3 both fixed at 1
  weight: V,     // how much the squared error of each channel counts, 0 for channels that are not part of the line
}

struct Line {
  err: f32,
  q0: V, q1: V,  // stored endpoint values, p-bit included
  idx: vec2u,    // 4 bits per texel
}

/** Principal axis of a covariance. */
fn axis(m: C) -> V {
  var v = diagonal(m) + 1e-6;
  for (var i = 0; i < 6; i++) {
    v = m * (v / max(largest(abs(v)), 1e-12));
  }
  let l = dot(v, v);
  return select(V(0.57735), v * inverseSqrt(max(l, 1e-30)), l > 1e-20);
}

/** Endpoint value as the decoder expands it to 8 bits: the top bits are repeated below. */
fn expand(v: V, top: f32) -> V { return floor(v * (256.0 / (top + 1.0))) + floor(v * (256.0 / ((top + 1.0) * (top + 1.0)))); }

struct Ends { q0: V, q1: V }

/**
 * Best representable endpoints near the least squares optimum (u0, u1). Moving off the optimum by (d0, d1) costs
 * a d0² + 2 b d0 d1 + c d1² per channel, so floor and ceil of both ends are compared as pairs, not one by one.
 */
fn roundEnds(u0: V, u1: V, a: f32, b: f32, c: f32, f: Format) -> Ends {
  let t0 = u0 * (f.top / 255.0);
  let t1 = u1 * (f.top / 255.0);
  let step = select(2.0, 1.0, f.pbits == 0u);
  var r: Ends;
  var least = 1e30;
  for (var k = 0u; k < 4u; k++) {
    let p0 = f32(k & 1u);
    let p1 = f32(k >> 1u);
    if ((f.pbits == 0u && k > 0u) || (f.pbits == 3u && k < 3u)) { continue; }
    let hi = f.top + 1.0 - step;
    let l0 = clamp(floor((t0 - p0) / step) * step, V(0), V(hi)) + p0;
    let l1 = clamp(floor((t1 - p1) / step) * step, V(0), V(hi)) + p1;
    let h0 = min(l0 + step, V(hi + p0));
    let h1 = min(l1 + step, V(hi + p1));
    let dl0 = l0 - t0; let dh0 = h0 - t0;
    let dl1 = l1 - t1; let dh1 = h1 - t1;
    let ll = a * dl0 * dl0 + 2.0 * b * dl0 * dl1 + c * dl1 * dl1;
    let lh = a * dl0 * dl0 + 2.0 * b * dl0 * dh1 + c * dh1 * dh1;
    let hl = a * dh0 * dh0 + 2.0 * b * dh0 * dl1 + c * dl1 * dl1;
    let hh = a * dh0 * dh0 + 2.0 * b * dh0 * dh1 + c * dh1 * dh1;
    let cl = min(ll, lh);
    let ch = min(hl, hh);
    let up0 = ch < cl;
    let up1 = select(lh < ll, hh < hl, up0);
    let cost = dot(min(cl, ch), f.weight);
    if (cost < least) {
      least = cost;
      r.q0 = select(l0, h0, up0);
      r.q1 = select(l1, h1, up1);
    }
  }
  return r;
}

/** Fits a line to the texels. */
fn fitLine(X: Texels, f: Format, iterations: i32) -> Line {
  let mean = X.sum / 16.0;
  // In coordinates scaled by the root of the weights, the best line is the ordinary principal axis.
  let root = sqrt(f.weight);
  var cov = X.spread;
  cov[0] *= root * root.x;
  cov[1] *= root * root.y;
  cov[2] *= root * root.z;
#if ALPHA
  cov[3] *= root * root.w;
#endif
  let v = axis(cov) * root;
  let v0 = dot(v, mean);
  var w: mat4x4f; // interpolation weight of every texel, 0..1
  var lo = 1e9;
  var hi = -1e9;
  for (var j = 0; j < 4; j++) {
    var t = vec4f(X.r[j]) * v.x + vec4f(X.g[j]) * v.y + vec4f(X.b[j]) * v.z - v0;
#if ALPHA
    t += vec4f(X.a[j]) * v.w;
#endif
    lo = min(lo, min4(t));
    hi = max(hi, max4(t));
    w[j] = t;
  }
  let scale = f.steps / max(hi - lo, 1e-6);
  for (var j = 0; j < 4; j++) { w[j] = clamp(floor((w[j] - lo) * scale + 0.5), vec4f(0), vec4f(f.steps)) / f.steps; }

  var best: Line;
  best.err = 1e30;
  for (var it = 0; it < iterations; it++) {
    var sw = 0.0;
    var sww = 0.0;
    var Y = V(0);
    for (var j = 0; j < 4; j++) {
      let k = w[j];
      sw += sum4(k);
      sww += dot(k, k);
#if ALPHA
      Y += V(dot(k, vec4f(X.r[j])), dot(k, vec4f(X.g[j])), dot(k, vec4f(X.b[j])), dot(k, vec4f(X.a[j])));
#else
      Y += V(dot(k, vec4f(X.r[j])), dot(k, vec4f(X.g[j])), dot(k, vec4f(X.b[j])));
#endif
    }
    let a = 16.0 - 2.0 * sw + sww;
    let b = sw - sww;
    let det = a * sww - b * b;
    var u0 = mean;
    var u1 = mean;
    if (det > 1e-3) {
      let Z = X.sum - Y;
      u0 = (Z * sww - Y * b) / det;
      u1 = (Y * a - Z * b) / det;
    }
    let q = roundEnds(u0, u1, a, b, sww, f);

    // Indices and error with the arithmetic of the decoder.
    let e0 = expand(q.q0, f.top);
    let d = expand(q.q1, f.top) - e0;
    let dw = d * f.weight;
    let dd = dot(d, dw);
    let s = select(V(0), dw * (f.steps / max(dd, 1e-9)), dd > 0.0);
    let c = 0.5 - dot(e0, s);
    var err = 0.0;
    var ix: vec4u;
    for (var j = 0; j < 4; j++) {
      let r = vec4f(X.r[j]);
      let g = vec4f(X.g[j]);
      let bl = vec4f(X.b[j]);
      var t = r * s.x + g * s.y + bl * s.z + c;
#if ALPHA
      let al = vec4f(X.a[j]);
      t += al * s.w;
#endif
      let i = floor(clamp(t, vec4f(0.5), vec4f(f.steps + 0.5)));
      // The decoder's weights are 64 i / steps, rounded, in 64ths.
      let k = floor((i * 64.0 + floor(f.steps * 0.5)) / f.steps + 1e-3) * (1.0 / 64.0);
      let x = floor(e0.x + d.x * k + 0.5) - r;
      let y = floor(e0.y + d.y * k + 0.5) - g;
      let z = floor(e0.z + d.z * k + 0.5) - bl;
      err += dot(x, x) * f.weight.x + dot(y, y) * f.weight.y + dot(z, z) * f.weight.z;
#if ALPHA
      let o = floor(e0.w + d.w * k + 0.5) - al;
      err += dot(o, o) * f.weight.w;
#endif
      w[j] = k;
      let iu = vec4u(i) << vec4u(0, 4, 8, 12);
      ix[j] = iu.x | iu.y | iu.z | iu.w;
    }
    if (err < best.err) {
      best = Line(err, q.q0, q.q1, vec2u(ix.x | (ix.y << 16u), ix.z | (ix.w << 16u)));
    }
  }
  return best;
}

#if ALPHA
// ---------------------------------------------------------------------------------------------------------------------
// Which channel gets a line of its own

/** Rotation r gives it to channel r - 1, rotation 0 to alpha. */
fn aloneIn(rotation: u32) -> V { return V(vec4u(1, 2, 3, 0) == vec4u(rotation)); }

/**
 * Expected errors of the splits, index = rotation * 4 + kind. Kind 0 is mode 5 (4 steps for both lines), 1 is mode 4 with the 8 steps for
 * the single channel, 2 with the 8 steps for the others. A line through three channels loses what lies beside it, and steps along a
 * line of variance v lose v / steps². The short endpoints of mode 4 cost a little more.
 */
fn guessSplits(X: Texels, weight: V) -> array<f32, 16> {
  let d = diagonal(X.spread) * weight;
  let short = 45.0 * dot(weight, V(1));
  var e: array<f32, 16>;
  for (var rotation = 0u; rotation < 4u; rotation++) {
    let alone = aloneIn(rotation);
    let on = (1.0 - alone) * sqrt(weight);
    var v = on * (d + 1e-3);
    for (var i = 0; i < 4; i++) { v = on * (X.spread * (on * v)); v /= max(max4(abs(v)), 1e-9); }
    let along = dot(v * on, X.spread * (v * on)) / max(dot(v, v), 1e-9);
    let own = dot(d, alone);
    let beside = max(dot(d, V(1)) - own - along, 0.0);
    e[rotation * 4u] = beside + (along + own) / 9.0;
    e[rotation * 4u + 1u] = beside + along / 9.0 + own / 49.0 + short;
    e[rotation * 4u + 2u] = beside + along / 49.0 + own / 9.0 + short;
    e[rotation * 4u + 3u] = 1e30;
  }
  return e;
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Packing

/** The chosen encoding. Modes 4 and 5 have a second line for the single channel. */
struct Block {
  err: f32,
  mode: u32,
  split: u32,  // index in guessSplits
  line: Line,
#if ALPHA
  single: Line,
#endif
}

/** Appends the low `count` bits of v. */
fn put(o: ptr<function, vec4u>, at: ptr<function, u32>, v: u32, count: u32) {
  let i = *at >> 5u;
  let s = *at & 31u;
  (*o)[i] |= v << s;
  if (s + count > 32u) { (*o)[i + 1u] |= v >> (32u - s); }
  *at += count;
}

fn nibble(i: vec2u, k: u32) -> u32 { return (select(i.x, i.y, k >= 8u) >> ((k & 7u) * 4u)) & 15u; }

/** The top bit of the first index is not stored. Turning the line around makes it zero. */
fn anchorLine(l: Line, top: u32) -> Line {
  if (nibble(l.idx, 0u) <= (top >> 1u)) { return l; }
  return Line(l.err, l.q1, l.q0, vec2u(top * 0x11111111u) - l.idx);
}

fn packBlock(b: Block) -> vec4u {
  var o = vec4u(0);
  var at = 0u;
  put(&o, &at, 1u << b.mode, b.mode + 1u);
#if ALPHA
  if (b.mode != 6u) {
    let four = b.mode == 4u;
    let rotation = b.split >> 2u;
    let wide = b.split & 3u;
    let cbits = select(2u, 3u, wide == 2u);
    let sbits = select(2u, 3u, wide == 1u);
    let c = anchorLine(b.line, (1u << cbits) - 1u);
    let s = anchorLine(b.single, (1u << sbits) - 1u);
    let alone = aloneIn(rotation);
    put(&o, &at, rotation, 2u);
    if (four) { put(&o, &at, wide - 1u, 1u); }
    // Alpha takes the place of the single channel.
    let c0 = mix(c.q0, V(c.q0.w), alone);
    let c1 = mix(c.q1, V(c.q1.w), alone);
    for (var k = 0; k < 3; k++) {
      put(&o, &at, u32(c0[k]), select(7u, 5u, four));
      put(&o, &at, u32(c1[k]), select(7u, 5u, four));
    }
    put(&o, &at, u32(dot(s.q0, alone)), select(8u, 6u, four));
    put(&o, &at, u32(dot(s.q1, alone)), select(8u, 6u, four));
    // The 2 bit indices come first, whoever they belong to.
    let first = select(c.idx, s.idx, cbits == 3u);
    let second = select(s.idx, c.idx, cbits == 3u);
    for (var k = 0u; k < 16u; k++) { put(&o, &at, nibble(first, k), 2u - u32(k == 0u)); }
    let bits = max(cbits, sbits);
    for (var k = 0u; k < 16u; k++) { put(&o, &at, nibble(second, k), bits - u32(k == 0u)); }
    return o;
  }
  let l = anchorLine(b.line, 15u);
  let q0 = vec4u(l.q0);
  let q1 = vec4u(l.q1);
#else
  let l = anchorLine(b.line, 15u);
  let q0 = vec4u(vec3u(l.q0), 255u);
  let q1 = vec4u(vec3u(l.q1), 255u);
#endif
  for (var c = 0; c < 4; c++) { put(&o, &at, q0[c] >> 1u, 7u); put(&o, &at, q1[c] >> 1u, 7u); }
  put(&o, &at, q0.x & 1u, 1u);
  put(&o, &at, q1.x & 1u, 1u);
  o.z |= ((l.idx.x & 7u) << 1u) | (l.idx.x & 0xfffffff0u);
  o.w = l.idx.y;
  return o;
}

// ---------------------------------------------------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= U.blocks)) { return; }
  var X: Texels;
  let o = U.src + id.xy * 4u;
  for (var y = 0u; y < 4u; y++) {
    let c = transpose(mat4x4f(
      textureLoad(src, min(o + vec2u(0, y), U.last), 0), textureLoad(src, min(o + vec2u(1, y), U.last), 0),
      textureLoad(src, min(o + vec2u(2, y), U.last), 0), textureLoad(src, min(o + vec2u(3, y), U.last), 0))) * 255.0;
    X.r[y] = vec4<f16>(c[0]);
    X.g[y] = vec4<f16>(c[1]);
    X.b[y] = vec4<f16>(c[2]);
#if ALPHA
    X.a[y] = vec4<f16>(c[3]);
    X.sum += V(sum4(c[0]), sum4(c[1]), sum4(c[2]), sum4(c[3]));
#else
    X.sum += V(sum4(c[0]), sum4(c[1]), sum4(c[2]));
#endif
  }
  for (var y = 0; y < 4; y++) {
    let r = vec4f(X.r[y]) - X.sum.x / 16.0;
    let g = vec4f(X.g[y]) - X.sum.y / 16.0;
    let b = vec4f(X.b[y]) - X.sum.z / 16.0;
    let rg = dot(r, g); let rb = dot(r, b); let gb = dot(g, b);
#if ALPHA
    let a = vec4f(X.a[y]) - X.sum.w / 16.0;
    let ra = dot(r, a); let ga = dot(g, a); let ba = dot(b, a);
    X.spread += C(V(dot(r, r), rg, rb, ra), V(rg, dot(g, g), gb, ga), V(rb, gb, dot(b, b), ba), V(ra, ga, ba, dot(a, a)));
#else
    X.spread += C(V(dot(r, r), rg, rb), V(rg, dot(g, g), gb), V(rb, gb, dot(b, b)));
#endif
  }
  // Mode 6 stores alpha with the p-bit as its lowest bit, so only p = 1 decodes to exactly 255.
#if ALPHA
  let weights = vec4f(U.weight) / 10.0;
  let p6 = select(2u, 3u, X.sum.w > 4079.5);
#else
  let weights = V(1);
#if FREE_P
  let p6 = 2u;
#else
  let p6 = 3u;
#endif
#endif
  var best: Block;
  best.mode = 6u;
  best.line = fitLine(X, Format(15.0, 255.0, p6, weights), 3);
  best.err = best.line.err;

#if ALPHA
  if (best.err > 1.0) {
    var guess = guessSplits(X, weights);
    // Not n++, so that unroll.ts leaves it alone: written out, this loop takes a quarter longer in Safari.
    for (var n = 0; n < SPLITS; n = n + 1) {
      var i = 0u;
      for (var k = 1u; k < 16u; k++) { if (guess[k] < guess[i]) { i = k; } }
      guess[i] = 1e30;
      let kind = i & 3u;
      let alone = aloneIn(i >> 2u);
      let c = fitLine(X, Format(select(3.0, 7.0, kind == 2u), select(31.0, 127.0, kind == 0u), 0u, weights * (1.0 - alone)), 2);
      if (c.err >= best.err) { continue; }
      let s = fitLine(X, Format(select(3.0, 7.0, kind == 1u), select(63.0, 255.0, kind == 0u), 0u, weights * alone), 2);
      if (c.err + s.err < best.err) { best = Block(c.err + s.err, select(4u, 5u, kind == 0u), i, c, s); }
    }
  }
#endif
  let at = U.dst + id.y * U.stride + id.x;
  dst[at] = packBlock(best);
#if CHECK
  check[at] = vec4f(best.err, f32(best.mode), f32(best.split), 0.0);
#endif
}
