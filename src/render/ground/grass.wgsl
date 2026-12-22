// Draws the blades of grow.wgsl as curved triangle strips with 2 * segs + 1 vertices. Camera draws are not instanced: the index
// buffer repeats the strip, which costs Apple GPUs half as much as thousands of tiny instances. An index holds the vertex in the
// lowest 4 bits, then the blade, then the level of detail from bit 24. The first blade of a level comes in through baseVertex.
#include "render/ground/instance.wgsl"
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif

@group(2) @binding(0) var<storage, read> blades: array<Inst>;

struct Point { t: f32, x: f32, w: f32 }

/** Position along and across the blade. kind 1 is a stalk with a seed head. */
fn pointOf(v: u32, segs: u32, kind: u32) -> Point {
  let last = v == 2u * segs;
  var t = select(f32(v >> 1u) / f32(segs), 1.0, last);
  let x = select(f32(v & 1u) * 2.0 - 1.0, 0.0, last);
  var w = sqrt(max(1.0 - t * t * t, 0.0)) * min(0.72 + t * 1.6, 1.0);
  if (kind == 1u) {
    // Most vertices go into the panicle.
    t = select(0.72 + 0.28 * (t - 0.34) / 0.66, t * 2.1, t < 0.34);
    let e = saturate((t - 0.72) / 0.28);
    w = 0.5 + 1.9 * sin(3.14159 * pow(e, 0.8)) * step(0.72, t);
  }
  return Point(t, x, w);
}

#if SHADOW
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  let b = blades[(vi >> 4u) + i * @{STEP}u];
  let len = f32((b.shape >> 10u) & 2047u) * 0.001;
  let p = pointOf(vi & 15u, 2u, 0u);
  let c = curveAt(p.t, len, unpack2x16float(b.tip));
  let half = max(f32(b.shape >> 21u) * 0.0001 * @{STEP}.0, cascade.texel * 0.55);
  return cascade.viewProj * vec4f(b.rel + c.at + sideOf(b.shape) * (p.x * p.w * half), 1.0);
}
#else
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,   // rgb albedo, a occlusion
  @location(1) normal: vec4f,  // xyz, a translucency
  @location(2) motion: vec3f,  // xy, z roughness
}

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let b = blades[(vi >> 4u) & 0xfffffu];
  let len = f32((b.shape >> 10u) & 2047u) * 0.001;
  let half = f32(b.shape >> 21u) * 0.0001;
  let kind = (b.misc >> 24u) & 15u;
  let p = pointOf(vi & 15u, 6u - 2u * (vi >> 24u), kind);
  let c = curveAt(p.t, len, unpack2x16float(b.tip));
  let o = curveAt(p.t, len, unpack2x16float(b.old));
  let side = sideOf(b.shape);
  let across = side * (p.x * p.w * half);
  let rel = b.rel + c.at + across;
  let old = b.rel + frame.camDelta + o.at + across;

  let info = unpack4x8unorm(b.misc);
  let flatness = info.z;
  let gxz = info.xy * 2.0 - 1.0;
  let groundN = vec3f(gxz.x, sqrt(max(1.0 - dot(gxz, gxz), 0.0)), gxz.y);
  var n = normalize(cross(side, c.tangent));
  if (dot(n, rel) > 0.0) { n = -n; }
  // The leaf is folded along its middle, so its halves face apart.
  n = normalize(n + side * (p.x * 0.55));
  n = normalize(mix(n, groundN, 0.18 + 0.82 * flatness));

  let base = unpack4x8unorm(b.color);
  let depthIn = 1.0 - p.t;
  var col = base.rgb * base.rgb;
  let root = mix(vec3f(0.50, 0.44, 0.40), vec3f(1.0), flatness);
  col *= mix(vec3f(1.0), root, depthIn * depthIn) * mix(1.0, 1.0 + 0.22 * p.t, 1.0 - flatness);
  let open = mix(mix(1.0, 0.22, depthIn * depthIn * smoothstep(0.02, 0.1, len)), 1.0, flatness);

  var out: VOut;
  out.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  out.color = vec4f(col, open);
  out.normal = vec4f(n, base.a * mix(0.35 + 0.65 * p.t, 0.25, flatness));
  out.motion = vec3f(motionVector(rel, old), mix(0.46, 0.88, flatness));
  return out;
}

/** Far blades are one triangle each, drawn without instancing: root left, root right, tip. */
@vertex fn vsTiny(@builtin(vertex_index) vi: u32) -> VOut {
  let b = blades[vi / 3u];
  let v = vi % 3u;
  let len = f32((b.shape >> 10u) & 2047u) * 0.001;
  let info = unpack4x8unorm(b.misc);
  let base = unpack4x8unorm(b.color);
  let side = sideOf(b.shape);
  let tip = unpack2x16float(b.tip);
  let gxz = info.xy * 2.0 - 1.0;
  let h = sqrt(1.0 - 0.8 * min(dot(tip, tip), 0.97));
  var n = normalize(vec3f(-side.z, dot(tip, vec2f(side.z, -side.x)) + 0.25, side.x));
  n = select(n, vec3f(-n.x, n.y, -n.z), dot(n.xz, b.rel.xz) > 0.0);
  n = normalize(mix(n, vec3f(gxz.x, 0.95, gxz.y), 0.18 + 0.82 * info.z));
  var at = side * (f32(v) * 2.0 - 1.0) * f32(b.shape >> 21u) * 0.0001;
  var old = at;
  var col = base.rgb * base.rgb;
  var open = mix(0.22, 1.0, info.z);
  if (v == 2u) {
    let o = unpack2x16float(b.old);
    at = vec3f(tip.x, h, tip.y) * len;
    old = vec3f(o.x, sqrt(1.0 - 0.8 * min(dot(o, o), 0.97)), o.y) * len;
    col *= 1.22 - 0.22 * info.z;
    open = 1.0;
  } else {
    col *= mix(vec3f(0.50, 0.44, 0.40), vec3f(1.0), info.z);
  }
  let rel = b.rel + at;
  var out: VOut;
  out.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  out.color = vec4f(col, open);
  out.normal = vec4f(n, base.a * mix(select(0.35, 1.0, v == 2u), 0.25, info.z));
  out.motion = vec3f(motionVector(rel, b.rel + frame.camDelta + old), mix(0.46, 0.88, info.z));
  return out;
}

@fragment fn fs(in: VOut) -> GBuffer {
  var s = defaultSurface();
  s.albedo = in.color.rgb;
  s.occlusion = in.color.a;
  s.normal = in.normal.xyz;
  s.translucency = in.normal.w;
  s.roughness = in.motion.z;
  s.shade = SHADE_FOLIAGE;
  s.velocity = in.motion.xy;
  return packGBuffer(s);
}
#endif
