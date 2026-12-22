// Draws stones. All levels of a shape share octahedral maps that are looked up by direction from the centre: object-space
// normal with occlusion, and colour relative to the mean. No UVs, no tangents, and the shading does not change with the level.
#include "render/ground/rockinst.wgsl"
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#include "shaders/noise.wgsl"
@group(2) @binding(1) var normalMaps: texture_2d_array<f32>;
@group(2) @binding(2) var colorMaps: texture_2d_array<f32>;
@group(2) @binding(4) var scans: sampler;
override FADES: bool = false;
#endif

@group(2) @binding(0) var<storage, read> rocks: array<Rock>;
@group(2) @binding(3) var<uniform> shape: vec4u; // layer

fn turn(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn rotation(r: Rock) -> vec4f { return normalize(vec4f(unpack2x16snorm(r.rot.x), unpack2x16snorm(r.rot.y))); }
fn halfSize(r: Rock) -> f32 { return unpack2x16float(r.size & 0xffffu).x; }

#if SHADOW
@vertex fn vs(@location(0) p: vec4f, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  let r = rocks[i];
  return cascade.viewProj * vec4f(r.rel + turn(rotation(r), p.xyz * 1.2 * halfSize(r)), 1.0);
}
#else
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f,
  @location(1) rel: vec3f,
  @location(2) @interpolate(flat) id: u32,
}

@vertex fn vs(@location(0) p: vec4f, @builtin(instance_index) i: u32) -> VOut {
  let r = rocks[i];
  let rel = r.rel + turn(rotation(r), p.xyz * 1.2 * halfSize(r));
  return VOut(frame.viewProj * vec4f(curve(rel), 1.0), p.xyz, rel, i);
}

fn octUv(d: vec3f) -> vec2f {
  let p = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
  let s = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  let e = select((1.0 - abs(p.yx)) * s, p, d.z >= 0.0);
  return (e * 0.5 + 0.5) * (1.0 - 16.0 / 1024.0) + 8.0 / 1024.0;
}

@fragment fn fs(in: VOut) -> GBuffer {
  let r = rocks[in.id];
  let info = unpack4x8unorm(r.info);
  if (FADES) { if (info.w < 0.995 && ign(in.pos.xy, frame.index) >= info.w) { discard; } }
  let half = halfSize(r);
  let uv = octUv(normalize(in.local));
  let d = length(in.rel);
  // The mip follows from size and distance: derivatives of uv jump at the folds of the map.
  let lod = max(log2(d * frame.pixelAngle * 1024.0 / (half * 3.4)) + frame.mipBias + 0.35, 0.0);
  let nt = textureSampleLevel(normalMaps, scans, uv, shape.x, lod);
  let ct = textureSampleLevel(colorMaps, scans, uv, shape.x, max(lod - 1.0, 0.0));
  let tint = unpack4x8unorm(r.tint);
  let g = info.xy * 2.0 - 1.0;
  let gn = vec3f(g.x, sqrt(max(1.0 - dot(g, g), 0.0)), g.y);
  let q = rotation(r);
  let snowBlock = ((r.size >> 24u) & 1u) == 1u;

  var s = defaultSurface();
  var n = normalize(turn(q, nt.xyz * 2.0 - 1.0));
  var c = tint.rgb * tint.rgb * min(ct.rgb * 2.0, vec3f(1.9));
  var ao = nt.a;
  s.roughness = clamp(ct.a, 0.55, 0.95);
  let abs_ = in.rel + frame.camPos;

  // Close to a big block the map runs out of detail: add grain.
  let near = 1.0 - smoothstep(0.5, 5.0, d * frame.pixelAngle * 1400.0);
  if (near > 0.01 && !snowBlock) {
    let f = 70.0;
    let e = vec3f(vnoise3(abs_ * f), vnoise3(abs_ * f + 31.0), vnoise3(abs_ * f + 57.0));
    n = normalize(n + e * 0.20 * near);
    c *= 1.0 + 0.16 * near * vnoise3(abs_ * 190.0);
  }

  // Where it touches the ground: soil and shade creep up.
  let up = dot(in.rel - r.rel, gn) + half * 0.45;
  let contact = smoothstep(0.0, 0.55 * half, up);
  ao *= mix(0.45, 1.0, contact);
  c *= mix(0.72, 1.0, contact);

  let patches = vnoise3(abs_ * 2.6) * 0.5 + vnoise3(abs_ * 11.0) * 0.35;
  let moss = tint.a * smoothstep(0.15, 0.75, n.y * 0.75 + patches + 0.1);
  c = mix(c, vec3f(0.052, 0.074, 0.018) * (0.75 + 0.6 * ct.g), moss * 0.9);
  s.roughness = mix(s.roughness, 0.95, moss);
  let cap = info.z * smoothstep(0.50, 0.72, n.y + patches * 0.22);
  if (snowBlock || cap > 0.5) {
    s.shade = SHADE_SNOW; s.translucency = 0.6; s.custom = 0.5; s.roughness = 0.7;
    c = select(vec3f(0.80, 0.82, 0.85), c, snowBlock);
    ao = mix(ao, 1.0, 0.5);
  }
  s.albedo = c;
  s.normal = n;
  s.occlusion = ao;
  s.velocity = staticMotion(in.rel);
  return packGBuffer(s);
}
#endif
