// Paraglider canopies and their lines. The mesh is smooth; ballooning cells, seams, panels and light through the fabric are
// worked out here from the canopy coordinates, so that every level of detail looks the same.
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif
#include "shaders/noise.wgsl"

struct Wing {
  q: vec4f,
  rel: vec3f,         // origin between the pilot's carabiners
  scale: f32,
  pq: vec4f,
  prel: vec3f,        // last frame, relative to last frame's camera
  design: u32,
  brake: vec4f,       // metres the trailing edge is pulled down: left, right, and the same last frame
  air: vec4f,         // time for the fabric's movement now and last frame, 0..1 roughness of the air, seed
  color: array<vec4f, 3>,
}
struct Line {
  a: vec3f, radius: f32,
  b: vec3f, color: f32,
  uvA: vec3f, _p: f32, // span, chord, share of the canopy's movement
  uvB: vec3f, _q: f32,
}
@group(2) @binding(0) var<storage, read> wings: array<Wing>;
@group(2) @binding(1) var<storage, read> list: array<u32>;
@group(2) @binding(2) var<storage, read> lines: array<Line>;

const ARC = 1.3264502;       // slope at the tips, same as in tools/blender/life/models/canopy.py
const BULGE = 0.105;

fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

/** Unit vector along the span at u, in the wing frame. */
fn spanDir(u: f32) -> vec3f { let t = ARC * pow(abs(u), 1.22); return vec3f(cos(t), -sin(t) * sign(u), 0.0); }

/** How the canopy moves: brakes, breathing, a restless trailing edge and tips. */
fn flex(u: f32, v: f32, brake: vec2f, t: f32, rough: f32, seed: f32) -> vec3f {
  let a = abs(u);
  let s = spanDir(u);
  let up = vec3f(-s.y, s.x, 0.0);
  let pull = select(brake.x, brake.y, u > 0.0) * smoothstep(0.02, 0.28, a) * (1.0 - smoothstep(0.80, 0.99, a));
  let tail = pow(smoothstep(0.66, 1.0, v), 1.5);
  var d = up * (-pull * tail) + vec3f(0.0, 0.0, -0.4 * pull * tail);
  // The whole arc breathes with the load, the tips lag behind.
  let slow = t * 1.7 + seed * 40.0;
  d.y += (0.012 + 0.045 * rough) * sin(slow + a * 1.4) * (0.3 + a);
  d.x += sign(u) * a * a * (0.02 + 0.09 * rough) * sin(slow * 0.83 + 1.3 + sign(u) * 0.8);
  d.z += a * a * a * (0.02 + 0.07 * rough) * sin(slow * 1.21 + sign(u));
  // Trailing edge.
  let edge = smoothstep(0.86, 1.0, v);
  d += up * edge * (0.004 + 0.012 * rough) * (sin(t * 21.0 + u * 63.0 + seed * 9.0) + sin(t * 34.0 - u * 41.0));
  // A soft collapse travelling through the tip cells now and then.
  d -= up * a * a * a * a * 0.10 * rough * smoothstep(0.55, 1.0, sin(t * 0.9 + seed * 77.0 + u * 2.0)) * (1.0 - v) * 1.5;
  return d;
}

struct VIn {
  @location(0) p: vec4f,
  @location(1) n: vec2f,
  @location(2) uv: vec2f,
  @location(3) cell: f32,
  @location(4) layer: f32,
}

#if SHADOW
@vertex fn vs(v: VIn, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  let w = wings[list[i]];
  let p = v.p.xyz * @{SCALE} + flex(v.uv.x, v.uv.y, w.brake.xy, w.air.x, w.air.z, w.air.w);
  // The canopy itself is lit through its fabric. Its shadow starts a little below, for the pilot and everything further down.
  let rel = w.rel + qrot(w.q, p * w.scale) - cascade.sunDir * (0.35 * w.scale + 2.5 * cascade.texel);
  return cascade.viewProj * vec4f(rel, 1.0);
}
#else

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) prel: vec3f,
  @location(2) n: vec3f,
  @location(3) s: vec3f,        // along the span
  @location(4) uv: vec4f,       // span, chord, cell, layer
  @location(5) @interpolate(flat) wing: u32,
}

@vertex fn vs(v: VIn, @builtin(instance_index) i: u32) -> VOut {
  let id = list[i];
  let w = wings[id];
  let base = v.p.xyz * @{SCALE};
  let p = base + flex(v.uv.x, v.uv.y, w.brake.xy, w.air.x, w.air.z, w.air.w);
  let q = base + flex(v.uv.x, v.uv.y, w.brake.zw, w.air.y, w.air.z, w.air.w);
  var o: VOut;
  o.rel = w.rel + qrot(w.q, p * w.scale);
  o.prel = w.prel + qrot(w.pq, q * w.scale);
  o.pos = frame.viewProj * vec4f(curve(o.rel), 1.0);
  // Normal of the pulled-down trailing edge.
  let pull = select(w.brake.x, w.brake.y, v.uv.x > 0.0) * smoothstep(0.02, 0.28, abs(v.uv.x)) * smoothstep(0.7, 1.0, v.uv.y);
  let n = octDecode(v.n);
  o.n = qrot(w.q, normalize(n + vec3f(0.0, 0.0, 1.2 * pull * select(1.0, -1.0, v.layer > 0.5 && v.layer < 2.5))));
  o.s = qrot(w.q, spanDir(v.uv.x));
  o.uv = vec4f(v.uv, v.cell, v.layer);
  o.wing = id;
  return o;
}

/** Soft step that never aliases: `w` is the width of a pixel in the same units. */
fn aa(edge: f32, x: f32, w: f32) -> f32 { return clamp((x - edge) / max(w, 1e-5) + 0.5, 0.0, 1.0); }
/** 1 on a thin line of the given half width around 0, fading out as it gets thinner than a pixel. */
fn hair(x: f32, half_: f32, w: f32) -> f32 { return clamp((half_ + 0.5 * w - abs(x)) / max(w, 1e-5), 0.0, 1.0) * min(1.0, 2.0 * half_ / max(w, 1e-5) + 0.0); }

/** Weights of the second and third colour: the sewn panels. Seams run along ribs and in smooth sweeps across them. */
fn panels(design: u32, u: f32, v: f32, cell: f32, upper: bool, wu: f32, wv: f32) -> vec2f {
  let a = abs(u);
  let w = wu + wv;
  let k = floor(abs(cell - 24.0) + 0.0001);      // cell number from the middle
  switch (design) {
    case 0u: {
      // Coloured nose, sweeping back towards the tips, with a narrow stripe behind it.
      let line = 0.16 + 0.55 * a * a;
      return vec2f(1.0 - aa(line, v, w), aa(line, v, w) * (1.0 - aa(line + 0.055, v, w)));
    }
    case 1u: {
      // Tips in the second colour, cut diagonally; third colour as a wedge.
      let d = a - 0.52 - 0.26 * (v - 0.5);
      let e = a - 0.44 - 0.42 * (v - 0.35);
      return vec2f(aa(0.0, d, w), aa(0.0, e, w) * (1.0 - aa(0.0, d, w)));
    }
    case 2u: {
      // One big wave from the left nose to the right tail.
      let d = v - 0.5 - 0.62 * u + 0.16 * sin(u * 5.2);
      return vec2f(aa(0.0, d, w), aa(-0.13, d, w) * (1.0 - aa(0.0, d, w)));
    }
    case 3u: {
      // Two rays from the middle of the nose.
      let r1 = aa(0.10 + 0.55 * v, a, w) * (1.0 - aa(0.22 + 0.72 * v, a, w));
      let r2 = aa(0.34 + 0.75 * v, a, w) * (1.0 - aa(0.40 + 0.86 * v, a, w));
      return vec2f(r1, r2);
    }
    case 4u: {
      // Cell-wise colour block: a wide centre section, accents on single cells.
      let c = 1.0 - aa(11.0, abs(cell - 24.0), wu * 24.0);
      let acc = select(0.0, 1.0, k == 13.0 || k == 15.0);
      return vec2f(c, acc * (1.0 - c));
    }
    default: {
      // Quiet school wing: one colour, darker tail and a contrasting nose stripe.
      return vec2f(aa(0.78 - 0.1 * a, v, w), 1.0 - aa(0.075, v, w));
    }
  }
}

@fragment fn fs(in: VOut, @builtin(front_facing) front: bool) -> GBuffer {
  let w = wings[in.wing];
  let u = in.uv.x; let v = in.uv.y; let cell = in.uv.z;
  let inside = in.uv.w > 1.5 && in.uv.w < 2.5;
  let upper = in.uv.w < 0.5;
  let wc = fwidth(cell); let wu = fwidth(u); let wv = fwidth(v);
  let dist = length(in.rel);

  // Ballooning: the skin leans away from the middle of the cell, with a crease at every rib.
  let f = fract(cell);
  let show = 1.0 - smoothstep(0.35, 0.9, wc);
  let depth = select(0.78, 1.0, upper) * pow(clamp(1.12 - v, 0.0, 1.0), 0.6);
  var n = normalize(in.n);
  let s = normalize(in.s);
  // Fine wrinkles, along the chord near the tail, at an angle where the lines pull on the lower skin.
  let near = 1.0 - smoothstep(25.0, 70.0, dist);
  let wr = vnoise2(vec2f(cell * 7.0 + 3.0 * sin(v * 9.0), v * 9.0 + floor(cell) * 3.7)) * (0.35 + 0.65 * smoothstep(0.45, 1.0, v));
  n = normalize(n + s * (4.0 * BULGE * (2.0 * f - 1.0) * depth * show + 0.10 * wr * near));
  let view = -in.rel / max(dist, 1e-3);
  if (!front) { n = -n; }

  let pw = panels(w.design, u, v, cell, upper, wu, wv);
  var c = mix(mix(w.color[0].rgb, w.color[1].rgb, pw.x), w.color[2].rgb, pw.y);
  // The lower skin is usually simpler: the main colour with light cloth in the middle.
  if (!upper && w.color[0].a > 0.5) {
    let q = aa(0.30 + 0.45 * abs(u), v, wu + wv);
    c = mix(c, vec3f(0.74, 0.75, 0.74), q * 0.92);
  }

  // Seams and the tape over the ribs.
  let width = 11.6 * w.scale / 48.0;                                         // metres per cell
  let rib = hair((f - select(0.0, 1.0, f > 0.5)) * width, 0.006, wc * width);
  c *= 1.0 - 0.35 * rib;
  let hem = hair((1.0 - v) * 2.6, 0.012, wv * 2.6);
  c *= 1.0 - 0.3 * hem;

  // Light through the fabric. Before it reaches the far side of the wing it passes the other skin and every rib in between:
  // that draws the ribs as crisp shadows that shift with the sun.
  let sunS = dot(frame.sunDir, s);
  let sunN = dot(frame.sunDir, normalize(in.n));
  let thick = 0.17 * 2.6 * w.scale * 2.3 * sqrt(max(v, 0.0)) * (1.0 - v) + 0.01;
  let shift = clamp(sunS / max(abs(sunN), 0.15), -6.0, 6.0) * thick / width;
  let x0 = cell; let x1 = cell - shift * select(1.0, -1.0, upper);
  var ribs = abs(floor(x1) - floor(x0));
  let soft = clamp(wc * 1.5 + abs(shift) * 0.01, 0.0, 1.0);
  ribs = mix(ribs, abs(shift), smoothstep(0.15, 0.7, soft));
  var thin = select(0.30, 0.42, upper) * pow(0.62, min(ribs, 5.0));
  thin *= 1.0 - 0.6 * rib;

  var g = defaultSurface();
  g.albedo = c;
  g.occlusion = 1.0;
  g.shade = SHADE_CLOTH;
  g.roughness = 0.52;
  g.custom = 0.45;
  if (inside) {
    // Looking into a cell: dim, tinted by the light that comes through the upper skin.
    g.albedo = c * 0.55;
    g.occlusion = 0.35;
    thin = 0.22;
  }
  g.translucency = thin;
  g.normal = n;
  g.velocity = motionVector(in.rel, in.prel);
  return packGBuffer(g);
}

// Lines ------------------------------------------------------------------------------------------------------------------

struct LOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) prel: vec3f,
  @location(2) @interpolate(flat) color: vec4f,  // a = coverage
  @location(3) @interpolate(flat) n: vec3f,
}
const LINE_COLORS = array<vec3f, 7>(
  vec3f(0.42, 0.05, 0.04), vec3f(0.45, 0.30, 0.03), vec3f(0.04, 0.12, 0.30), vec3f(0.05, 0.22, 0.09), vec3f(0.30, 0.30, 0.29), vec3f(0.50, 0.40, 0.04), vec3f(0.03, 0.03, 0.035));

@vertex fn vsLine(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> LOut {
  let w = wings[list[i / @{LINES}u]];
  let l = lines[i % @{LINES}u];
  let a0 = l.a + l.uvA.z * flex(l.uvA.x, l.uvA.y, w.brake.xy, w.air.x, w.air.z, w.air.w);
  let b0 = l.b + l.uvB.z * flex(l.uvB.x, l.uvB.y, w.brake.xy, w.air.x, w.air.z, w.air.w);
  let a1 = l.a + l.uvA.z * flex(l.uvA.x, l.uvA.y, w.brake.zw, w.air.y, w.air.z, w.air.w);
  let b1 = l.b + l.uvB.z * flex(l.uvB.x, l.uvB.y, w.brake.zw, w.air.y, w.air.z, w.air.w);
  let end = (k == 1u || k == 2u || k == 4u);
  let side = select(-1.0, 1.0, k == 2u || k == 4u || k == 5u);
  let ra = w.rel + qrot(w.q, a0 * w.scale); let rb = w.rel + qrot(w.q, b0 * w.scale);
  var rel = select(ra, rb, end);
  var prel = select(w.prel + qrot(w.pq, a1 * w.scale), w.prel + qrot(w.pq, b1 * w.scale), end);
  let dist = max(length(rel), 0.2);
  let pixel = dist * frame.pixelAngle;
  let r = l.radius * 1.25;
  let half_ = max(r, 0.55 * pixel);
  let across = normalize(cross(rb - ra, rel) + vec3f(1e-6));
  rel += across * side * half_;
  prel += across * side * half_;
  var o: LOut;
  o.rel = rel;
  o.prel = prel;
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  let cover = r / half_;
  // Far away a line is far thinner than a pixel. Let it fade instead of sparkle.
  o.color = vec4f(LINE_COLORS[u32(l.color)], cover * smoothstep(0.018, 0.06, cover));
  o.n = normalize(cross(across, normalize(rb - ra)));
  if (o.color.a < 0.01) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}

@fragment fn fsLine(in: LOut) -> GBuffer {
  if (in.color.a < ign(in.pos.xy, frame.index)) { discard; }
  var g = defaultSurface();
  g.albedo = in.color.rgb;
  g.normal = select(in.n, -in.n, dot(in.n, in.rel) > 0.0);
  g.roughness = 0.6;
  g.custom = 0.4;
  g.velocity = motionVector(in.rel, in.prel);
  return packGBuffer(g);
}
#endif
