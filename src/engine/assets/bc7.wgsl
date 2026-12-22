// BC7 encoder, one invocation per 4x4 block. Built from the Khronos Data Format Specification 1.3, section 20.1.
//
// ALPHA off:  mode 6 (one line, 16 steps) against modes 1 and 3 (two lines) on the best partitions.
// ALPHA on:   mode 6, modes 4 and 5 (one channel gets its own indices, all four rotations) and two lines: mode 7, or
//             modes 1 and 3 where the whole block has alpha 255. Such blocks always decode to exactly 255.
//
// Every mode is a set of independent lines through some texels, so one routine, fitLine, does all the work:
// principal axis -> indices -> least squares endpoints -> both endpoints and the p-bits rounded together by the exact
// quadratic form of the least squares problem -> new indices, judged with the decoder's integer arithmetic.
//
// The 16 texels of a channel live in one mat4x4 (column = row of the block). That keeps everything in whole vectors
// without dynamic indexing. Texels are stored as f16 to save registers and widened to f32 for the arithmetic.
//
// Channels can count differently: WEIGHTS (only with ALPHA) are factors for the squared error of r, g, b and a.
//
// Preprocessor names: ALPHA, WEIGHTS, FREE_P (without ALPHA: alpha may decode to 254, which gives colour more freedom), TOP
// (partitions tried in full, 4 or 8), CHECK (tests: also writes the error the encoder believes it made).
enable f16;

alias M = mat4x4<f32>;
alias H = mat4x4<f16>;
#if ALPHA
alias V = vec4f;
#else
alias V = vec3f;
#endif

struct Params {
  src: vec2u,     // first texel in the source view
  blocks: vec2u,  // size of the job in blocks
  last: vec2u,    // last valid texel, edge texels repeat beyond it
  dst: u32,       // first block in the output buffer
  stride: u32,    // blocks per output row
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;
@group(0) @binding(2) var<uniform> U: Params;
#if CHECK
@group(0) @binding(3) var<storage, read_write> check: array<vec4f>;
#endif

// Bit i of a pattern is the subset of texel i. ANCHOR is the texel of subset 1 whose index is stored without its top bit.
const PATTERN = array<u32, 64>(
  0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
  0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
  0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
  0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22);
const ANCHOR = array<u32, 64>(
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
  15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15);

struct Texels {
  r: H, g: H, b: H,
#if ALPHA
  a: H,
#endif
}

fn sum4(v: vec4f) -> f32 { return dot(v, vec4f(1)); }
fn min4(v: vec4f) -> f32 { return min(min(v.x, v.y), min(v.z, v.w)); }
fn max4(v: vec4f) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }
fn maskRow(bits: u32, row: u32) -> vec4u { return (vec4u(bits >> (row * 4u)) >> vec4u(0, 1, 2, 3)) & vec4u(1); }
fn maskOf(bits: u32) -> H {
  return H(vec4<f16>(maskRow(bits, 0u)), vec4<f16>(maskRow(bits, 1u)), vec4<f16>(maskRow(bits, 2u)), vec4<f16>(maskRow(bits, 3u)));
}

// ---------------------------------------------------------------------------------------------------------------------
// One line

/** How the endpoints of a mode are stored: `top` is the largest value per channel, p-bit included as its lowest bit. */
struct Format {
  steps: f32,    // 3, 7 or 15: the number of indices minus one
  top: f32,      // 31, 63, 127 or 255
  pbits: u32,    // 0 none, 1 one p-bit for both ends, 2 one for each end, 3 both fixed at 1
  weight: V,     // how much the squared error of each channel counts, 0 for alpha in modes that do not store it
}

struct Line {
  err: f32,
  q0: V, q1: V,  // stored endpoint values, p-bit included
  idx: vec2u,    // 4 bits per texel, only meaningful inside the mask
}

/** Principal axis of a symmetric matrix given by its columns. */
#if ALPHA
fn axis(m: mat4x4f) -> V {
  let d = vec4f(m[0].x, m[1].y, m[2].z, m[3].w);
  let top = max4(d);
  var v = select(select(select(m[3], m[2], d.z == top), m[1], d.y == top), m[0], d.x == top);
#else
fn axis(m: mat3x3f) -> V {
  let d = vec3f(m[0].x, m[1].y, m[2].z);
  let top = max(max(d.x, d.y), d.z);
  var v = select(select(m[2], m[1], d.y == top), m[0], d.x == top);
#endif
  for (var i = 0; i < 6; i++) {
    let a = abs(v);
#if ALPHA
    v = m * (v / max(max4(a), 1e-12));
#else
    v = m * (v / max(max(a.x, max(a.y, a.z)), 1e-12));
#endif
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
    if ((f.pbits == 0u && k > 0u) || (f.pbits == 1u && p0 != p1) || (f.pbits == 3u && k < 3u)) { continue; }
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

/** Fits one line to the texels where K is 1. */
fn fitLine(X: Texels, K: H, f: Format, iterations: i32) -> Line {
  var count = 0.0;
  var S = V(0);
  for (var j = 0; j < 4; j++) {
    let k = vec4f(K[j]);
    count += sum4(k);
#if ALPHA
    S += V(dot(k, vec4f(X.r[j])), dot(k, vec4f(X.g[j])), dot(k, vec4f(X.b[j])), dot(k, vec4f(X.a[j])));
#else
    S += V(dot(k, vec4f(X.r[j])), dot(k, vec4f(X.g[j])), dot(k, vec4f(X.b[j])));
#endif
  }
  let mean = S / count;
  // In coordinates scaled by the root of the weights, the best line is the ordinary principal axis.
  let root = sqrt(f.weight);
#if ALPHA
  var cov = mat4x4f();
#else
  var cov = mat3x3f();
#endif
  for (var j = 0; j < 4; j++) {
    let k = vec4f(K[j]);
    let r = k * (vec4f(X.r[j]) - mean.x) * root.x;
    let g = k * (vec4f(X.g[j]) - mean.y) * root.y;
    let b = k * (vec4f(X.b[j]) - mean.z) * root.z;
    let rg = dot(r, g); let rb = dot(r, b); let gb = dot(g, b);
#if ALPHA
    let a = k * (vec4f(X.a[j]) - mean.w) * root.w;
    let ra = dot(r, a); let ga = dot(g, a); let ba = dot(b, a);
    cov += mat4x4f(vec4f(dot(r, r), rg, rb, ra), vec4f(rg, dot(g, g), gb, ga), vec4f(rb, gb, dot(b, b), ba), vec4f(ra, ga, ba, dot(a, a)));
#else
    cov += mat3x3f(vec3f(dot(r, r), rg, rb), vec3f(rg, dot(g, g), gb), vec3f(rb, gb, dot(b, b)));
#endif
  }
  let v = axis(cov) * root;
  let v0 = dot(v, mean);
  var w: M; // interpolation weight of every texel, 0..1
  var lo = 1e9;
  var hi = -1e9;
  for (var j = 0; j < 4; j++) {
    var t = vec4f(X.r[j]) * v.x + vec4f(X.g[j]) * v.y + vec4f(X.b[j]) * v.z - v0;
#if ALPHA
    t += vec4f(X.a[j]) * v.w;
#endif
    let out = (1.0 - vec4f(K[j])) * 1e9;
    lo = min(lo, min4(t + out));
    hi = max(hi, max4(t - out));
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
      let kw = vec4f(K[j]) * w[j];
      sw += sum4(kw);
      sww += dot(kw, w[j]);
#if ALPHA
      Y += V(dot(kw, vec4f(X.r[j])), dot(kw, vec4f(X.g[j])), dot(kw, vec4f(X.b[j])), dot(kw, vec4f(X.a[j])));
#else
      Y += V(dot(kw, vec4f(X.r[j])), dot(kw, vec4f(X.g[j])), dot(kw, vec4f(X.b[j])));
#endif
    }
    let a = count - 2.0 * sw + sww;
    let b = sw - sww;
    let det = a * sww - b * b;
    var u0 = mean;
    var u1 = mean;
    if (det > 1e-3) {
      let Z = S - Y;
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
      let wj = floor((i * 64.0 + floor(f.steps * 0.5)) / f.steps + 1e-3) * (1.0 / 64.0);
      let k = vec4f(K[j]);
      let x = floor(e0.x + d.x * wj + 0.5) - r;
      let y = floor(e0.y + d.y * wj + 0.5) - g;
      let z = floor(e0.z + d.z * wj + 0.5) - bl;
      err += dot(k, x * x * f.weight.x + y * y * f.weight.y + z * z * f.weight.z);
#if ALPHA
      let o = floor(e0.w + d.w * wj + 0.5) - al;
      err += dot(k, o * o) * f.weight.w;
#endif
      w[j] = wj;
      let iu = vec4u(i) << vec4u(0, 4, 8, 12);
      ix[j] = iu.x | iu.y | iu.z | iu.w;
    }
    if (err < best.err) {
      best = Line(err, q.q0, q.q1, vec2u(ix.x | (ix.y << 16u), ix.z | (ix.w << 16u)));
    }
  }
  return best;
}

// ---------------------------------------------------------------------------------------------------------------------
// Which partitions are worth fitting

#if ALPHA
alias HV = vec4<f16>;
alias HC = mat4x4<f16>;
#else
alias HV = vec3<f16>;
alias HC = mat3x3<f16>;
#endif

/** What the best line through a subset leaves over, plus the loss from having only a few steps along it. */
fn leftover(m: HC, keep: f16) -> f16 {
#if ALPHA
  let d = HV(m[0].x, m[1].y, m[2].z, m[3].w);
  let top = max(max(d.x, d.y), max(d.z, d.w));
  var v = select(select(select(m[3], m[2], d.z == top), m[1], d.y == top), m[0], d.x == top);
#else
  let d = HV(m[0].x, m[1].y, m[2].z);
  let top = max(max(d.x, d.y), d.z);
  var v = select(select(m[2], m[1], d.y == top), m[0], d.x == top);
#endif
  for (var i = 0; i < 3; i++) {
    let a = abs(v);
#if ALPHA
    v = v / max(max(max(a.x, a.y), max(a.z, a.w)), 1e-4h);
#else
    v = v / max(max(a.x, max(a.y, a.z)), 1e-4h);
#endif
    if (i < 2) { v = m * v; }
  }
  return max(dot(d, HV(1)) - dot(v, m * v) / max(dot(v, v), 1e-3h) * keep, 0.0h);
}

struct Candidates { err: array<vec4<f16>, 2>, id: array<vec4u, 2> }

fn searchPartitions(X: Texels, weight: V, keep: f16) -> Candidates {
  // Centre and scale to -1..1 so that f16 sums neither overflow nor lose small contrasts.
  let root = sqrt(weight);
  var mean = V(0);
  for (var j = 0; j < 4; j++) {
#if ALPHA
    mean += V(sum4(vec4f(X.r[j])), sum4(vec4f(X.g[j])), sum4(vec4f(X.b[j])), sum4(vec4f(X.a[j]))) / 16.0;
#else
    mean += V(sum4(vec4f(X.r[j])), sum4(vec4f(X.g[j])), sum4(vec4f(X.b[j]))) / 16.0;
#endif
  }
  var peak = vec4f(1e-3);
  for (var j = 0; j < 4; j++) {
    peak = max(peak, max(max(abs(vec4f(X.r[j]) - mean.x), abs(vec4f(X.g[j]) - mean.y)), abs(vec4f(X.b[j]) - mean.z)));
#if ALPHA
    peak = max(peak, abs(vec4f(X.a[j]) - mean.w));
#endif
  }
  let sc = root / max4(peak);
  var Y: Texels;
  var all = HC();
  for (var j = 0; j < 4; j++) {
    let r = vec4<f16>((vec4f(X.r[j]) - mean.x) * sc.x);
    let g = vec4<f16>((vec4f(X.g[j]) - mean.y) * sc.y);
    let b = vec4<f16>((vec4f(X.b[j]) - mean.z) * sc.z);
    Y.r[j] = r; Y.g[j] = g; Y.b[j] = b;
#if ALPHA
    let a = vec4<f16>((vec4f(X.a[j]) - mean.w) * sc.w);
    Y.a[j] = a;
    all += HC(HV(dot(r, r), dot(r, g), dot(r, b), dot(r, a)), HV(dot(r, g), dot(g, g), dot(g, b), dot(g, a)),
              HV(dot(r, b), dot(g, b), dot(b, b), dot(b, a)), HV(dot(r, a), dot(g, a), dot(b, a), dot(a, a)));
#else
    all += HC(HV(dot(r, r), dot(r, g), dot(r, b)), HV(dot(r, g), dot(g, g), dot(g, b)), HV(dot(r, b), dot(g, b), dot(b, b)));
#endif
  }
  var c: Candidates;
  c.err[0] = vec4<f16>(6e4h);
  c.err[1] = vec4<f16>(6e4h);
  for (var part = 0u; part < 64u; part++) {
    let bits = PATTERN[part];
    var s = HV(0);
    var m = HC();
    for (var j = 0u; j < 4u; j++) {
      let k = vec4<f16>(maskRow(bits, j));
      let r = k * Y.r[j]; let g = k * Y.g[j]; let b = k * Y.b[j];
      let rg = dot(r, g); let rb = dot(r, b); let gb = dot(g, b);
      let one = vec4<f16>(1);
#if ALPHA
      let a = k * Y.a[j];
      let ra = dot(r, a); let ga = dot(g, a); let ba = dot(b, a);
      s += HV(dot(r, one), dot(g, one), dot(b, one), dot(a, one));
      m += HC(HV(dot(r, r), rg, rb, ra), HV(rg, dot(g, g), gb, ga), HV(rb, gb, dot(b, b), ba), HV(ra, ga, ba, dot(a, a)));
#else
      s += HV(dot(r, one), dot(g, one), dot(b, one));
      m += HC(HV(dot(r, r), rg, rb), HV(rg, dot(g, g), gb), HV(rb, gb, dot(b, b)));
#endif
    }
    // The block mean is zero, so the other subset has the sum -s.
    let n1 = f16(countOneBits(bits));
    let q1 = s / n1;
    let q0 = s / (16.0h - n1);
#if ALPHA
    let o1 = HC(s * q1.x, s * q1.y, s * q1.z, s * q1.w);
    let o0 = HC(s * q0.x, s * q0.y, s * q0.z, s * q0.w);
#else
    let o1 = HC(s * q1.x, s * q1.y, s * q1.z);
    let o0 = HC(s * q0.x, s * q0.y, s * q0.z);
#endif
    let e = leftover(m - o1, keep) + leftover(all - m - o0, keep);
    // Take the place of the worst candidate kept so far.
    let w0 = max(max(c.err[0].x, c.err[0].y), max(c.err[0].z, c.err[0].w));
    let w1 = select(0.0h, max(max(c.err[1].x, c.err[1].y), max(c.err[1].z, c.err[1].w)), TOP > 4);
    let j = select(0, 1, w1 > w0);
    let worst = max(w0, w1);
    if (e < worst) {
      let q = c.err[j];
      let i = select(select(select(3, 2, q.z == worst), 1, q.y == worst), 0, q.x == worst);
      c.err[j][i] = e;
      c.id[j][i] = part;
    }
  }
  return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Packing

/** The chosen encoding. Lines 0 and 1 are the two subsets, or the colour and the scalar part of modes 4 and 5. */
struct Block {
  err: f32,
  mode: u32,
  part: u32,   // partition, or rotation | index selector << 2
  l0: Line,
  l1: Line,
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

/** The top bit of the anchor index is not stored. Turning the line around makes it zero. */
fn anchorLine(l: Line, anchor: u32, top: u32) -> Line {
  if (nibble(l.idx, anchor) <= (top >> 1u)) { return l; }
  return Line(l.err, l.q1, l.q0, vec2u(top * 0x11111111u) - l.idx);
}

fn packBlock(b: Block) -> vec4u {
  var o = vec4u(0);
  var at = 0u;
  put(&o, &at, 1u << b.mode, b.mode + 1u);
  if (b.mode == 6u) {
    let l = anchorLine(b.l0, 0u, 15u);
#if ALPHA
    let q0 = vec4u(l.q0);
    let q1 = vec4u(l.q1);
#else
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
#if ALPHA
  if (b.mode == 4u || b.mode == 5u) {
    // Line 0 is the colour part, line 1 the scalar in its x channel.
    let wide = b.part >> 2u; // mode 4: 1 when the colour part has the 3 bit indices
    let cbits = select(2u, 3u, b.mode == 4u && wide == 1u);
    let sbits = select(2u, 3u, b.mode == 4u && wide == 0u);
    let c = anchorLine(b.l0, 0u, (1u << cbits) - 1u);
    let s = anchorLine(b.l1, 0u, (1u << sbits) - 1u);
    put(&o, &at, b.part & 3u, 2u);
    if (b.mode == 4u) { put(&o, &at, wide, 1u); }
    for (var k = 0; k < 3; k++) {
      put(&o, &at, u32(c.q0[k]), select(7u, 5u, b.mode == 4u));
      put(&o, &at, u32(c.q1[k]), select(7u, 5u, b.mode == 4u));
    }
    put(&o, &at, u32(s.q0.x), select(8u, 6u, b.mode == 4u));
    put(&o, &at, u32(s.q1.x), select(8u, 6u, b.mode == 4u));
    // The 2 bit indices come first, whoever they belong to.
    let first = select(c.idx, s.idx, cbits == 3u);
    let second = select(s.idx, c.idx, cbits == 3u);
    for (var k = 0u; k < 16u; k++) { put(&o, &at, nibble(first, k), 2u - u32(k == 0u)); }
    let bits2 = max(cbits, sbits);
    for (var k = 0u; k < 16u; k++) { put(&o, &at, nibble(second, k), bits2 - u32(k == 0u)); }
    return o;
  }
#endif
  let pattern = PATTERN[b.part];
  let anchor = ANCHOR[b.part];
  let ib = select(2u, 3u, b.mode == 1u);
  let cb = select(select(5u, 7u, b.mode == 3u), 6u, b.mode == 1u);
  let l0 = anchorLine(b.l0, 0u, (1u << ib) - 1u);
  let l1 = anchorLine(b.l1, anchor, (1u << ib) - 1u);
  put(&o, &at, b.part, 6u);
  for (var c = 0; c < select(3, 4, b.mode == 7u); c++) {
    put(&o, &at, u32(l0.q0[c]) >> 1u, cb);
    put(&o, &at, u32(l0.q1[c]) >> 1u, cb);
    put(&o, &at, u32(l1.q0[c]) >> 1u, cb);
    put(&o, &at, u32(l1.q1[c]) >> 1u, cb);
  }
  put(&o, &at, u32(l0.q0.x) & 1u, 1u);
  if (b.mode != 1u) { put(&o, &at, u32(l0.q1.x) & 1u, 1u); }
  put(&o, &at, u32(l1.q0.x) & 1u, 1u);
  if (b.mode != 1u) { put(&o, &at, u32(l1.q1.x) & 1u, 1u); }
  for (var k = 0u; k < 16u; k++) {
    let i = nibble(select(l0.idx, l1.idx, ((pattern >> k) & 1u) == 1u), k);
    put(&o, &at, i, ib - u32(k == 0u || k == anchor));
  }
  return o;
}

// ---------------------------------------------------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= U.blocks)) { return; }
  var X: Texels;
  let o = U.src + id.xy * 4u;
  for (var y = 0u; y < 4u; y++) {
    let c0 = textureLoad(src, min(o + vec2u(0, y), U.last), 0) * 255.0;
    let c1 = textureLoad(src, min(o + vec2u(1, y), U.last), 0) * 255.0;
    let c2 = textureLoad(src, min(o + vec2u(2, y), U.last), 0) * 255.0;
    let c3 = textureLoad(src, min(o + vec2u(3, y), U.last), 0) * 255.0;
    X.r[y] = vec4<f16>(vec4f(c0.r, c1.r, c2.r, c3.r));
    X.g[y] = vec4<f16>(vec4f(c0.g, c1.g, c2.g, c3.g));
    X.b[y] = vec4<f16>(vec4f(c0.b, c1.b, c2.b, c3.b));
#if ALPHA
    X.a[y] = vec4<f16>(vec4f(c0.a, c1.a, c2.a, c3.a));
#endif
  }
  // Mode 6 stores alpha with the p-bit as its lowest bit, so only p = 1 decodes to exactly 255.
#if ALPHA
  let low = min(min(X.a[0], X.a[1]), min(X.a[2], X.a[3]));
  let solid = min(min(low.x, low.y), min(low.z, low.w)) > 254.5h;
  let p6 = select(2u, 3u, solid);
#else
#if FREE_P
  let p6 = 2u;
#else
  let p6 = 3u;
#endif
#endif
  let whole = maskOf(0xffffu);
#if ALPHA
  let weights = WEIGHTS;
#else
  let weights = V(1);
#endif
  var best: Block;
  best.mode = 6u;
  best.l0 = fitLine(X, whole, Format(15.0, 255.0, p6, weights), 4);
  best.err = best.l0.err;

#if ALPHA
  if (best.err > 1.0) {
    // One channel on its own. Rotation r exchanges alpha with channel r - 1.
    for (var rot = 0u; rot < 4u; rot++) {
      var C = X;
      var L: Texels;
      for (var j = 0; j < 4; j++) {
        let c = array(X.a[j], X.r[j], X.g[j], X.b[j]);
        L.r[j] = c[rot];
        if (rot == 1u) { C.r[j] = X.a[j]; }
        if (rot == 2u) { C.g[j] = X.a[j]; }
        if (rot == 3u) { C.b[j] = X.a[j]; }
        C.a[j] = vec4<f16>(0);
      }
      // The scalar line has its channel in x, and the colour line has alpha in place of it.
      var wc = vec4f(weights.xyz, 0.0);
      if (rot > 0u) { wc[rot - 1u] = weights.w; }
      let wl = vec4f(array(weights.w, weights.x, weights.y, weights.z)[rot], 0.0, 0.0, 0.0);
      for (var kind = 0u; kind < 3u; kind++) {
        // Mode 5 with 2 + 2 bit indices, mode 4 with 2 + 3 and with 3 + 2.
        let c = fitLine(C, whole, Format(select(3.0, 7.0, kind == 2u), select(31.0, 127.0, kind == 0u), 0u, wc), 2);
        if (c.err >= best.err) { continue; }
        let l = fitLine(L, whole, Format(select(3.0, 7.0, kind == 1u), select(63.0, 255.0, kind == 0u), 0u, wl), 3);
        if (c.err + l.err < best.err) {
          best = Block(c.err + l.err, select(4u, 5u, kind == 0u), rot | (select(0u, 1u, kind == 2u) << 2u), c, l);
        }
      }
    }
  }
#endif

  if (best.err > 1.0) {
    var Y = X;
    var keep = 48.0h / 49.0h;
    var weight = weights;
#if ALPHA
    if (solid) { Y.a = H(); weight.w = 0.0; } else { keep = 8.0h / 9.0h; }
#endif
    let c = searchPartitions(Y, weight, keep);
    for (var n = 0; n < TOP; n++) {
      let part = c.id[n >> 2u][n & 3];
      let second = maskOf(PATTERN[part]);
      let first = maskOf(~PATTERN[part]);
      for (var k = 0u; k < 2u; k++) {
        var mode = 1u;
        var f = Format(7.0, 127.0, 1u, weight);
        if (k == 1u) { mode = 3u; f = Format(3.0, 255.0, 2u, weight); }
#if ALPHA
        if (!solid) {
          if (k == 1u) { break; }
          mode = 7u;
          f = Format(3.0, 63.0, 2u, weight);
        }
#endif
        let l0 = fitLine(Y, first, f, 2);
        if (l0.err >= best.err) { continue; }
        let l1 = fitLine(Y, second, f, 2);
        if (l0.err + l1.err < best.err) { best = Block(l0.err + l1.err, mode, part, l0, l1); }
      }
    }
  }
  let at = U.dst + id.y * U.stride + id.x;
  dst[at] = packBlock(best);
#if CHECK
  check[at] = vec4f(best.err, f32(best.mode), f32(best.part), 0.0);
#endif
}
