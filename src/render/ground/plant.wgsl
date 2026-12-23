// Draws the plant meshes of public/ground/plants.bin.gz and, far away, flowers as coloured dots.
#include "render/ground/instance.wgsl"
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif

@group(2) @binding(0) var<storage, read> plants: array<Inst>;

struct VIn {
  @location(0) pos: vec4f,     // xyz in units of the mesh size, w tint
  @location(1) normal: vec4f,  // w occlusion
  @location(2) color: vec4f,   // sqrt(albedo), w translucency
}

struct Bent { rel: vec3f, old: vec3f, c: f32, s: f32 }

/** The mesh bends as a whole: every vertex follows the curve of the stem at its height. */
fn bent(v: VIn, b: Inst) -> Bent {
  let len = lengthOf(b.shape);
  let side = sideOf(b.shape);
  let local = v.pos.xyz * (f32(b.shape >> 21u) * 0.001);
  let at = vec2f(local.x * side.x - local.z * side.z, local.x * side.z + local.z * side.x);
  let t = clamp(local.y / max(len, 1e-3), 0.0, 1.0);
  let g = unpack4x8unorm(b.misc).xy * 2.0 - 1.0;
  let slope = -dot(at, g) / sqrt(max(1.0 - dot(g, g), 0.1)); // stand on the slope
  let base = b.rel + vec3f(at.x, local.y - t * len + slope, at.y);
  return Bent(base + curveAt(t, len, unpack2x16float(b.tip)).at, base + curveAt(t, len, unpack2x16float(b.old)).at, side.x, side.z);
}

#if SHADOW
@vertex fn vs(v: VIn, @builtin(instance_index) i: u32) -> @builtin(position) vec4f { return cascade.viewProj * vec4f(bent(v, plants[i]).rel, 1.0); }
#else
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,   // rgb albedo, a occlusion
  @location(1) normal: vec4f,  // xyz, a translucency
  @location(2) motion: vec2f,
}

@vertex fn vs(v: VIn, @builtin(instance_index) i: u32) -> VOut {
  let b = plants[i];
  let p = bent(v, b);
  let info = unpack4x8unorm(b.misc);
  let g = info.xy * 2.0 - 1.0;
  let leaf = unpack4x8unorm(b.color).rgb;
  let own = v.color.rgb * v.color.rgb;
  var n = vec3f(v.normal.x * p.c - v.normal.z * p.s, v.normal.y, v.normal.x * p.s + v.normal.z * p.c);
  n = normalize(mix(normalize(n), vec3f(g.x, 0.9, g.y), 0.6 * info.z));
  var out: VOut;
  out.pos = frame.viewProj * vec4f(curve(p.rel), 1.0);
  out.color = vec4f(mix(own, own * 2.0 * leaf * leaf, v.pos.w), mix(v.normal.w, 1.0, 0.5 * info.z));
  out.normal = vec4f(n, v.color.a);
  out.motion = motionVector(p.rel, p.old + frame.camDelta);
  return out;
}

@fragment fn fs(in: VOut, @builtin(front_facing) front: bool) -> GBuffer {
  var s = defaultSurface();
  s.albedo = in.color.rgb;
  s.occlusion = in.color.a;
  // Leaves are modelled once; the side we look at is the side that is lit.
  let n = normalize(in.normal.xyz);
  s.normal = n;
  s.translucency = in.normal.w;
  s.roughness = 0.55;
  s.shade = SHADE_FOLIAGE;
  s.velocity = in.motion;
  return packGBuffer(s);
}

/** A bloom of a few pixels: a diamond that faces the camera, lit like the ground. */
@vertex fn vsDot(@builtin(vertex_index) vi: u32) -> VOut {
  let b = plants[@{DOT_BASE}u + vi / 6u];
  let len = lengthOf(b.shape);
  let half = f32(b.shape >> 21u) * 0.0001;
  let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(0.0, -0.8), vec2f(0.0, 0.8), vec2f(0.0, 0.8), vec2f(0.0, -0.8), vec2f(1.0, 0.0))[vi % 6u];
  let g = unpack4x8unorm(b.misc).xy * 2.0 - 1.0;
  let at = b.rel + frame.camRight * (c.x * half) + frame.camUp * (c.y * half);
  let col = unpack4x8unorm(b.color);
  let rel = at + curveAt(1.0, len, unpack2x16float(b.tip)).at;
  var out: VOut;
  out.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  out.color = vec4f(col.rgb * col.rgb, 1.0);
  out.normal = vec4f(normalize(vec3f(g.x, 0.95, g.y)), 0.3);
  out.motion = motionVector(rel, at + curveAt(1.0, len, unpack2x16float(b.old)).at + frame.camDelta);
  return out;
}
#endif
