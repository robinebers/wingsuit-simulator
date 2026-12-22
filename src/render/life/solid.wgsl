// People, animals, birds, trains and cars: one vertex format, one instance format, materials by number.
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif
#include "shaders/noise.wgsl"
#if !SHADOW
#include "render/terrain/surface.wgsl"
#endif

struct Thing {
  q: vec4f,
  rel: vec3f,        // for things on the ground y is added from `ground`
  scale: f32,
  pq: vec4f,
  prel: vec3f,       // last frame, relative to last frame's camera
  meshScale: f32,
  palette: u32,      // first bone of this frame, 0xffffffff for a rigid mesh
  prevPalette: u32,
  seed: f32,
  flags: u32,        // 1 stands on the ground, 4 cow of the brown breed
  tint: vec4u,       // four colours, unorm4x8, linear
}
struct Bone { q: vec4f, t: vec4f }
@group(2) @binding(0) var<storage, read> things: array<Thing>;
@group(2) @binding(1) var<storage, read> list: array<u32>;
@group(2) @binding(2) var<storage, read> bones: array<Bone>;
@group(2) @binding(3) var<storage, read> ground: array<vec4f>;   // per thing: height relative to the camera, slope x, slope z

struct VIn {
  @location(0) p: vec4f,
  @location(1) n: vec2f,
  @location(2) color: vec4f,
  @location(3) mat: vec4u,
  @location(4) j: vec4u,
  @location(5) w: vec4f,
}

fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

fn posed(p: vec3f, j: vec4u, w: vec4f, base: u32) -> vec3f {
  if (base == 0xffffffffu) { return p; }
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    if (w[k] <= 0.0) { continue; }
    let b = bones[base + j[k]];
    r += w[k] * (qrot(b.q, p) + b.t.xyz);
  }
  return r;
}

/** Feet follow the slope, the body follows it lengthways only and stays upright sideways. */
fn onSlope(d: vec3f, q: vec4f, g: vec4f, h: f32) -> f32 {
  let fwd = qrot(q, vec3f(0.0, 0.0, -1.0));
  let side = vec3f(-fwd.z, 0.0, fwd.x);
  let a = dot(d.xz, fwd.xz); let b = dot(d.xz, side.xz);
  let ga = dot(g.yz, fwd.xz); let gb = dot(g.yz, side.xz);
  return a * ga + b * gb * (1.0 - 0.8 * smoothstep(0.25, 0.9, h));
}

fn place(i: u32, p: vec3f, prev: bool) -> vec3f {
  let t = things[i];
  let q = select(t.q, t.pq, prev);
  let d = qrot(q, p * t.scale);
  var rel = select(t.rel, t.prel, prev) + d;
  if ((t.flags & 1u) != 0u) {
    let g = ground[i];
    rel.y += g.x + onSlope(d, q, g, p.y * t.scale);
  }
  return rel;
}

#if SHADOW
@vertex fn vs(v: VIn, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  if (v.mat.y == 11u) { return vec4f(0.0, 0.0, 2.0, 1.0); }      // the painted patch under a vehicle casts no shadow
  let i = list[k];
  let rel = place(i, posed(v.p.xyz * things[i].meshScale, v.j, v.w, things[i].palette), false);
  return cascade.viewProj * vec4f(rel, 1.0);
}
#else

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) prel: vec3f,
  @location(2) n: vec3f,
  @location(3) rest: vec3f,          // place on the unposed body, for patterns
  @location(4) color: vec4f,
  @location(5) @interpolate(flat) mat: vec4u,
  @location(6) @interpolate(flat) id: u32,
}

@vertex fn vs(v: VIn, @builtin(instance_index) k: u32) -> VOut {
  let i = list[k];
  let t = things[i];
  let p = v.p.xyz * t.meshScale;
  var a = p; var b = p;
  var n = octDecode(v.n);
  if (t.palette != 0xffffffffu) {
    a = posed(p, v.j, v.w, t.palette); b = posed(p, v.j, v.w, t.prevPalette);
    var m = vec3f(0.0);
    for (var q = 0u; q < 4u; q++) { m += v.w[q] * qrot(bones[t.palette + v.j[q]].q, n); }
    n = m;
  }
  var o: VOut;
  o.rel = place(i, a, false);
  o.prel = place(i, b, true);
  if (v.mat.y == 11u && (t.flags & 1u) != 0u) {
    // The dark patch under a vehicle lies on the road, whatever shape that has.
    o.rel.y = surfaceHeight(o.rel.xz + frame.camPos.xz) - frame.camPos.y + 0.02 + 0.0006 * length(o.rel);
    o.prel.y = o.rel.y + frame.camDelta.y;
  }
  o.pos = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.n = qrot(t.q, normalize(n));
  o.rest = p;
  o.color = v.color;
  o.mat = v.mat;
  o.id = i;
  return o;
}
fn fbm(p: vec3f) -> f32 { return 0.55 * vnoise3(p) + 0.28 * vnoise3(p * 2.1 + 7.3) + 0.17 * vnoise3(p * 4.4 + 3.1); }

/** Coat of a Swiss dairy cow. `mask` is painted on the model: r white face and legs, g dark skin (nose, hooves, eyes), b back. */
fn coat(rest: vec3f, mask: vec3f, seed: f32, brown: bool, px: f32) -> vec3f {
  let s = vec3f(seed * 91.7, seed * 33.1, seed * 57.9);
  var hair = 1.0;
  if (px < 0.016) { hair += 0.10 * vnoise3(rest * vec3f(160.0, 60.0, 90.0)) * (1.0 - px * 60.0); }
  if (brown) {
    // Braunvieh: grey-brown, darker head and neck, pale back line, belly, inner legs and muzzle ring.
    let shade = mix(vec3f(0.088, 0.064, 0.044), vec3f(0.190, 0.155, 0.118), fract(seed * 7.3));
    var c = shade * (1.0 + 0.18 * fbm(rest * 2.2 + s));
    c = mix(c, shade * 0.55, smoothstep(-0.55, -1.15, rest.z) * 0.8);
    c = mix(c, vec3f(0.36, 0.31, 0.245), clamp(mask.r * 0.55 + mask.b * 0.35, 0.0, 1.0));
    return c * hair;
  }
  // Simmental: white face, legs, belly and tail; red to fawn patches with crisp, slightly ragged edges.
  let red = mix(vec3f(0.180, 0.050, 0.017), vec3f(0.330, 0.140, 0.052), pow(fract(seed * 5.1), 1.7));
  let white = vec3f(0.56, 0.53, 0.47);
  let cover = mix(0.32, -0.45, fract(seed * 3.7));             // how much of the body is coloured
  var edge = fbm(rest * vec3f(1.7, 1.5, 1.35) + s) * 1.5;
  if (px < 0.05) { edge += 0.12 * vnoise3(rest * 14.0) + 0.05 * vnoise3(rest * 47.0); }
  var patch_ = smoothstep(-0.03 - px * 1.5, 0.03 + px * 1.5, edge - cover + mask.b * 0.25 - mask.r * 2.2);
  let tone = 0.12 * vnoise3(rest * 4.0 + s);
  return mix(white * (1.0 - tone), red * (1.0 + tone), patch_) * hair;
}

/** Colours that belong to the figure and not to its clothes: 1 backpack, 2 hair, 3 cap. */
fn personal(kind: u32, seed: f32) -> vec3f {
  let k = u32(fract(seed * 61.7 + f32(kind) * 0.37) * 6.0);
  switch (kind) {
    case 1u: { return array<vec3f, 6>(vec3f(0.42, 0.04, 0.03), vec3f(0.03, 0.035, 0.04), vec3f(0.03, 0.10, 0.24), vec3f(0.10, 0.14, 0.06), vec3f(0.55, 0.24, 0.03), vec3f(0.14, 0.15, 0.16))[k]; }
    case 2u: { return array<vec3f, 6>(vec3f(0.030, 0.018, 0.011), vec3f(0.075, 0.042, 0.022), vec3f(0.17, 0.10, 0.045), vec3f(0.012, 0.010, 0.009), vec3f(0.26, 0.17, 0.085), vec3f(0.22, 0.21, 0.20))[k]; }
    default: { return array<vec3f, 6>(vec3f(0.60, 0.59, 0.56), vec3f(0.03, 0.035, 0.045), vec3f(0.40, 0.04, 0.03), vec3f(0.06, 0.10, 0.20), vec3f(0.35, 0.30, 0.20), vec3f(0.10, 0.12, 0.07))[k]; }
  }
}

@fragment fn fs(in: VOut) -> GBuffer {
  let t = things[in.id];
  let dist = length(in.rel);
  let px = dist * frame.pixelAngle;               // metres per pixel
  var g = defaultSurface();
  var n = normalize(in.n);
  var c = in.color.rgb * in.color.rgb;            // stored with gamma 2
  if (in.mat.x > 0u) { c *= unpack4x8unorm(t.tint[in.mat.x - 1u]).rgb; }
  if (in.mat.w > 0u) { c *= personal(in.mat.w, t.seed); }
  g.occlusion = in.color.a;
  g.roughness = 0.75;
  let detail = clamp(1.0 - px * 90.0, 0.0, 1.0);    // fine grain, up to about 8 m
  switch (in.mat.y) {
    case 1u: { // cloth of clothes and harness: matt, a little fuzzy, creased
      let k = fbm(in.rest * vec3f(11.0, 7.0, 11.0) + t.seed * 31.0);
      c *= 1.0 + 0.16 * k;
      g.roughness = 0.88;
      g.shade = SHADE_CLOTH; g.translucency = 0.0; g.custom = 0.5;
      if (detail > 0.0) { n = normalize(n + detail * 0.35 * vec3f(vnoise3(in.rest * vec3f(38.0, 13.0, 38.0)), 0.0, vnoise3(in.rest * vec3f(38.0, 13.0, 38.0) + 9.0))); }
    }
    case 2u: { g.roughness = 0.48; g.custom = 0.45; g.translucency = 0.0; }                      // skin
    case 3u: { g.roughness = 0.62; c *= 1.0 + 0.25 * vnoise3(in.rest * vec3f(90.0, 25.0, 90.0)) * detail; } // hair
    case 4u: { g.roughness = 0.38; g.custom = 0.5; }                                             // smooth plastic, helmets
    case 5u: { g.roughness = 0.28; g.custom = 0.6; }                                             // car and train paint
    case 6u: { g.shade = SHADE_GLASS; g.roughness = 0.06; g.custom = 0.5; }                      // windows
    case 7u: { g.shade = SHADE_METAL; g.roughness = 0.42; }                                      // bare metal
    case 8u: { // coat of a cow
      let dark = in.color.g;
      let mask = vec3f(in.color.r, 0.0, in.color.b);
      c = coat(in.rest, mask, t.seed, (t.flags & 4u) != 0u, px);
      c = mix(c, vec3f(0.045, 0.032, 0.028), smoothstep(0.35, 0.65, dark));
      g.roughness = mix(0.72, 0.4, dark);
      if (detail > 0.0) { n = normalize(n + detail * 0.12 * vec3f(vnoise3(in.rest * 60.0), vnoise3(in.rest * 60.0 + 5.0), vnoise3(in.rest * 60.0 + 9.0))); }
    }
    case 9u: { // feathers: black with a cold sheen, or plain brown
      g.shade = SHADE_CLOTH;
      g.roughness = 0.80; g.custom = 0.05; g.translucency = 0.30;
    }
    case 10u: { g.roughness = 0.9; g.custom = 0.35; }                                            // rubber, underframes, dirt
    case 11u: { // the dark patch under a vehicle: dithered, only close by
      let a = in.color.a * (1.0 - smoothstep(60.0, 110.0, dist));
      if (a <= ign(in.pos.xy, frame.index)) { discard; }
      g.occlusion = 0.2; g.roughness = 1.0; g.custom = 0.0;
      n = vec3f(0.0, 1.0, 0.0);
    }
    default: {}
  }
  // Paint and roofs collect dust from the wheels up.
  if (in.mat.z == 1u) {
    let low = smoothstep(1.5, 0.2, in.rest.y);
    c = mix(c, vec3f(0.12, 0.10, 0.08), low * (0.30 + 0.25 * fbm(in.rest * vec3f(1.5, 3.0, 1.5))));
    g.roughness = mix(g.roughness, 0.75, low * 0.7);
  }
  if (dot(n, in.rel) > 0.0) { n = normalize(n - in.rel * (dot(n, in.rel) / (dist * dist)) * 1.02); }
  g.albedo = max(c, vec3f(0.004));
  g.normal = n;
  g.velocity = motionVector(in.rel, in.prel);
  return packGBuffer(g);
}
#endif
